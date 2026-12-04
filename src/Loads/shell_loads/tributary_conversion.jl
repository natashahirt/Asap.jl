# =============================================================================
# Shell to Tributary Load Conversion (Internal)
# =============================================================================

"""Internal: Main implementation for shell-to-tributary conversion."""
function _shell_to_tributary_loads(
    shells::Vector{<:ShellElement},
    beams::Vector{<:FrameElement},
    pressure::Quantity;
    axis::Union{Nothing, Vector{Float64}} = nothing,
    direction::NTuple{3, Float64} = (0.0, 0.0, -1.0),
    tol::Float64 = 1e-6,
    panel_id::Union{Symbol, Nothing} = nothing,
    interior_beams::Vector{<:FrameElement} = FrameElement[]
)::Vector{TributaryLoad}
    isempty(shells) && return TributaryLoad[]
    isempty(beams) && return TributaryLoad[]
    
    # Extract the panel boundary in the slab's own plane (pressure acts per true area)
    filtered = isnothing(panel_id) ? shells : filter(s -> s.id == panel_id, shells)
    isempty(filtered) && error("Could not extract panel boundary from shells")
    plane = _slab_plane(filtered, tol)
    boundary = _get_shell_panel_boundary(filtered; plane=plane)
    isempty(boundary) && error("Could not extract panel boundary from shells")
    
    # If interior beams specified, split polygon and compute sub-panel tributaries
    if !isempty(interior_beams)
        return _shell_to_tributary_loads_with_interior(
            boundary, beams, interior_beams, pressure;
            axis=axis, direction=direction, tol=tol, plane=plane
        )
    end
    
    loads, touched = _pieces_to_tributary_loads([boundary], beams, pressure;
        axis=axis, direction=direction, ltol=_partition_length_tol(boundary, tol), plane=plane)
    if !all(touched)
        beam_ids = [b.id for (b, t) in zip(beams, touched) if !t]
        error("Beams do not match any panel edge: $beam_ids. " *
              "Ensure all beams lie on the shell panel boundary, " *
              "or specify interior_beams for beams inside the panel.")
    end
    return loads
end

"""
Internal: Handle tributary computation with interior beams.
Splits the polygon along interior beam lines and computes tributary for each sub-panel.
Interior beams receive load from both sides.
"""
function _shell_to_tributary_loads_with_interior(
    boundary::Vector{NTuple{2, Float64}},
    beams::Vector{<:FrameElement},
    interior_beams::Vector{<:FrameElement},
    pressure::Quantity;
    axis::Union{Nothing, Vector{Float64}} = nothing,
    direction::NTuple{3, Float64} = (0.0, 0.0, -1.0),
    tol::Float64 = 1e-6,
    plane::_SlabPlane = _PLAN
)::Vector{TributaryLoad}
    sub_polygons = _split_polygon_by_beams(boundary, interior_beams; tol=tol, plane=plane)
    loads, _ = _pieces_to_tributary_loads(sub_polygons, beams, pressure;
        axis=axis, direction=direction, ltol=_partition_length_tol(boundary, tol), plane=plane)
    return loads
end

"""
Internal: the tributary loads of floor pieces on the beams along their edges.

`pieces` are polygons in the coordinates of the slab plane `plane` (plan
coordinates for a level slab), where the beams are mapped too
([`_beam_ends_xy`](@ref)), so depths and the conserved area are true ones. A
one-way `axis` is given in plan and is refused on an inclined slab.

Each piece edge's load profile (from `get_tributary_polygons`) goes to the beams
that lie along it ([`_edge_on_beam`](@ref), within `ltol`): a beam may cover
several collinear piece edges, and an edge may be covered by several beams end
to end. Each beam takes the part of the profile it covers, in its own direction.

Throws when a piece edge's load is not carried exactly once (part of it under
no beam, or under two), naming the edge, and unless the beams' loads sum to the
pieces' area. The tolerance is that of [`assert_tributary_balance`](@ref).
Returns the loads, in `beams` order, and which beams carry a piece edge.
"""
function _pieces_to_tributary_loads(
    pieces::Vector{Vector{NTuple{2, Float64}}},
    beams::Vector{<:FrameElement},
    pressure::Quantity;
    axis::Union{Nothing, Vector{Float64}} = nothing,
    direction::NTuple{3, Float64} = (0.0, 0.0, -1.0),
    ltol::Float64,
    plane::_SlabPlane = _PLAN
)
    plane.level || isnothing(axis) || throw(ArgumentError(
        "A one-way axis $(Tuple(axis)) is given in plan, and its direction in an inclined " *
        "slab's plane is not defined. Only two-way distribution (axis = nothing) is " *
        "supported on an inclined slab."))
    ends = [_beam_ends_xy(b, plane) for b in beams]
    contributions = [Tuple{Vector{Float64}, Vector{Float64}}[] for _ in beams]
    net_area = 0.0
    for piece in pieces
        pts = [Point(p[1]*u"m", p[2]*u"m") for p in piece]
        tribs = isnothing(axis) ? get_tributary_polygons(pts) : get_tributary_polygons(pts; axis=axis)
        piece_area = abs(_polygon_area(piece))
        net_area += piece_area
        atol = 1e-6 * max(piece_area, 1.0)
        n = length(piece)
        for t in tribs
            i = t.local_edge_idx
            P, Q = piece[i], piece[mod1(i + 1, n)]
            σs, ws = _extract_depth_profile(t)
            ws = max.(ws, 0.0)
            carried = 0.0
            for (k, (A, B)) in enumerate(ends)
                on = _edge_on_beam(P, Q, A, B, ltol)
                isnothing(on) && continue
                sP, sQ, lo, hi, Lb = on
                prof = _profile_on_beam(σs, ws, sP, sQ, lo, hi)
                push!(contributions[k], prof)
                carried += Lb * _trapezoid(prof...)
            end
            abs(carried - t.area) <= atol || throw(ArgumentError(
                "Panel edge $P→$Q carries $(t.area) m² of floor but the beams along it take " *
                "$carried m²: " * (carried < t.area ? "part of the edge has no beam under it" :
                                   "beams overlap along the edge") * ", so its load would be " *
                (carried < t.area ? "lost." : "counted twice.")))
        end
    end

    loads = TributaryLoad[]
    touched = falses(length(beams))
    total = 0.0
    for (k, beam) in enumerate(beams)
        isempty(contributions[k]) && continue
        touched[k] = true
        positions, depths = _sum_profiles(contributions[k])
        A, B = ends[k]
        total += hypot(B[1] - A[1], B[2] - A[2]) * _trapezoid(positions, depths)
        push!(loads, TributaryLoad(beam, positions, [d * u"m" for d in depths], pressure, direction))
    end
    abs(total - net_area) <= 1e-6 * max(net_area, 1.0) || throw(ArgumentError(
        "Beam tributary loads sum to $total m² on a floor of $net_area m²."))
    return loads, touched
end

# =============================================================================
# The cached split of an AreaLoad (Register A-36)
# =============================================================================

"""
    _tributary_split!(load::AreaLoad) -> Vector{TributaryLoad}

The tributary split of an `AreaLoad` distributed to frame elements, for the current
geometry. The split is cached on the load with the geometry it was built from (the
exact node positions of its shells, beams and interior beams, the identities of those
elements and nodes, and the load's direction and axis); every use compares that record
exactly against the current geometry and rebuilds the split on any difference, so a
load held only in a load-case vector cannot keep the split of an old geometry
(Register A-36; A-30 was the same defect for loads in `model.loads`).

The split's member loads take their length from their frame elements, so a rebuild
throws when a beam's nodes have moved since the element was processed: run
`update!(model; geometry = true)` or `process!(model)` first.
"""
function _tributary_split!(load::AreaLoad)
    split = load._tributary_loads
    split !== nothing && _split_matches(load) && return split
    return _build_split!(load)
end

function _build_split!(load::AreaLoad)
    beams, interior = load.distribute_to, load.interior_beams
    _check_beams_processed(load, beams)
    _check_beams_processed(load, interior)
    axis_vec = isnothing(load.axis) ? nothing : [load.axis[1], load.axis[2]]
    split = _shell_to_tributary_loads(load.shells, beams, load.pressure;
        axis = axis_vec, direction = load.direction, interior_beams = interior)
    pos, refs = Float64[], Any[]
    _record_split_geometry!(pos, refs, load.shells)
    _record_split_geometry!(pos, refs, beams)
    _record_split_geometry!(pos, refs, interior)
    load._split_pos = pos
    load._split_refs = refs
    load._split_dir = load.direction
    load._split_axis = load.axis
    load._tributary_loads = split
    return split
end

# The split itself depends on node positions only; its member loads are read against
# the element's stored length. A beam that was processed (nonzero stored length) and
# whose nodes have since moved is stale, so the split is refused rather than paired
# with the old length. A never-processed beam (length 0) has no stored length to
# disagree with; recovery on it is refused elsewhere (the model must be processed).
function _check_beams_processed(load::AreaLoad, beams::AbstractVector{<:FrameElement})
    for b in beams
        iszero(b.length) && continue
        length(b) == b.length || throw(ArgumentError(
            "AreaLoad :$(load.id) (loadID $(load.loadID)): its frame element :$(b.id) " *
            "(elementID $(b.elementID)) has length $(b.length) but its nodes are " *
            "$(length(b)) apart. The nodes moved since the element was processed; run " *
            "update!(model; geometry = true) or process!(model) before using the load."))
    end
end

_split_nodes(sh::ShellElement) = sh.nodes
_split_nodes(el::FrameElement) = (el.nodeStart, el.nodeEnd)

function _record_split_geometry!(pos::Vector{Float64}, refs::Vector{Any}, elements)
    for el in elements
        push!(refs, el)
        for n in _split_nodes(el)
            push!(refs, n)
            p = n.position
            push!(pos, p[1], p[2], p[3])
        end
    end
end

# Exact comparison of the current geometry against the record (no hash; plain Float64
# `==`). Returns false on the first difference.
function _split_matches(load::AreaLoad)
    load.direction == load._split_dir || return false
    load.axis == load._split_axis || return false
    return _match_split_geometry(load._split_pos, load._split_refs, load.shells,
                                 load.distribute_to, load.interior_beams)
end

# Function barrier: the load's element vectors are abstractly typed fields, so one
# dynamic call (returning a Bool) and concrete loops below.
function _match_split_geometry(pos::Vector{Float64}, refs::Vector{Any}, shells, beams,
                               interior)
    i, k = _match_split_geometry(pos, refs, 0, 0, shells)
    i < 0 && return false
    i, k = _match_split_geometry(pos, refs, i, k, beams)
    i < 0 && return false
    i, k = _match_split_geometry(pos, refs, i, k, interior)
    return i == length(refs) && k == length(pos)
end

# `i` counts the refs matched so far and `k` the positions. Returns (-1, -1) on the
# first mismatch.
function _match_split_geometry(pos::Vector{Float64}, refs::Vector{Any}, i::Int, k::Int,
                               elements)
    for el in elements
        i += 1
        (i <= length(refs) && refs[i] === el) || return (-1, -1)
        for n in _split_nodes(el)
            i += 1
            (i <= length(refs) && refs[i] === n && k + 3 <= length(pos)) || return (-1, -1)
            p = n.position
            (pos[k + 1] == p[1] && pos[k + 2] == p[2] && pos[k + 3] == p[3]) || return (-1, -1)
            k += 3
        end
    end
    return (i, k)
end
