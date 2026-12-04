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
