
# =============================================================================
# Shell Panel Boundary Extraction (Internal)
# =============================================================================

"""
Internal: the plane the tributary partition of a slab works in (Register A-31).

An `AreaLoad`'s pressure acts per true area, so the slab is partitioned in its own
plane. A level slab (shell node elevations within `ltol` of each other) keeps plan
coordinates `(x, y)` exactly. Any other slab is mapped to `(u, v) = ((p - o)·e1,
(p - o)·e2)`: `n` is the unit normal of the slab, `e1 = ẑ × n / |ẑ × n|` the
horizontal direction in its plane, `e2 = n × e1`. The map is an isometry of the
plane, so lengths and areas in `(u, v)` are true lengths and areas.
"""
struct _SlabPlane
    level::Bool
    o::NTuple{3, Float64}
    e1::NTuple{3, Float64}
    e2::NTuple{3, Float64}
    n::NTuple{3, Float64}
    ltol::Float64
end

"""Internal: plan coordinates, the frame of a level slab."""
const _PLAN = _SlabPlane(true, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.0)

# `_dot3`, `_cross3` and `_unit3` are the floor condensation's (floor_condensation.jl).
_sub3(a, b) = (a[1] - b[1], a[2] - b[2], a[3] - b[3])

"""
Internal: the [`_SlabPlane`](@ref) of `shells`.

The length tolerance is `tol` times the diagonal of the shell nodes' bounding box
(at least 1 m). The normal is the sum of the shells' Newell normals, each turned to
the side of the first. Throws an `ArgumentError` when a shell node lies farther than
the tolerance from that plane: the shells of one tributary split must be coplanar.
"""
function _slab_plane(shells::AbstractVector{<:ShellElement}, tol::Float64 = 1e-6)
    lo = [Inf, Inf, Inf]
    hi = [-Inf, -Inf, -Inf]
    for shell in shells, node in shell.nodes, k in 1:3
        lo[k] = min(lo[k], node.position[k])
        hi[k] = max(hi[k], node.position[k])
    end
    ltol = tol * max(hypot(hi[1] - lo[1], hi[2] - lo[2], hi[3] - lo[3]), 1.0)
    hi[3] - lo[3] <= ltol && return _PLAN

    nsum = (0.0, 0.0, 0.0)
    ref = (0.0, 0.0, 0.0)
    for shell in shells
        m = length(shell.nodes)
        ns = (0.0, 0.0, 0.0)
        for i in 1:m
            a = shell.nodes[i].position
            b = shell.nodes[mod1(i + 1, m)].position
            ns = (ns[1] + (a[2] - b[2]) * (a[3] + b[3]),
                  ns[2] + (a[3] - b[3]) * (a[1] + b[1]),
                  ns[3] + (a[1] - b[1]) * (a[2] + b[2]))
        end
        ref == (0.0, 0.0, 0.0) && (ref = ns)
        sgn = _dot3(ns, ref) < 0 ? -1.0 : 1.0
        nsum = (nsum[1] + sgn * ns[1], nsum[2] + sgn * ns[2], nsum[3] + sgn * ns[3])
    end
    n = _unit3(nsum)
    o = shells[1].nodes[1].position
    for shell in shells, node in shell.nodes
        d = abs(_dot3(_sub3(node.position, o), n))
        d <= ltol || throw(ArgumentError(
            "The shells of an area load distributed to frame elements are not coplanar: node " *
            "at $(node.position) is $d m off their plane. Give each plane its own AreaLoad."))
    end
    h = _cross3((0.0, 0.0, 1.0), n)
    e1 = _unit3(h)
    e2 = _cross3(n, e1)
    return _SlabPlane(false, o, e1, e2, n, ltol)
end

"""Internal: coordinates (m) of the point `p` in the slab plane."""
function _plane_xy(pl::_SlabPlane, p::NTuple{3, Float64})
    pl.level && return (p[1], p[2])
    d = _sub3(p, pl.o)
    return (_dot3(d, pl.e1), _dot3(d, pl.e2))
end

"""Internal: Extract outer boundary polygon from shell elements, in the slab plane `plane`."""
function _get_shell_panel_boundary(
    shells::Vector{<:ShellElement};
    panel_id::Union{Symbol, Nothing} = nothing,
    plane::Union{_SlabPlane, Nothing} = nothing
)::Vector{NTuple{2, Float64}}
    # Filter by panel_id if specified
    filtered = isnothing(panel_id) ? shells : filter(s -> s.id == panel_id, shells)
    isempty(filtered) && return NTuple{2, Float64}[]
    pl = plane === nothing ? _slab_plane(filtered) : plane
    
    # Collect all edges (as sorted node position pairs to identify shared edges)
    # Edge format: ((x1,y1), (x2,y2)) with (x1,y1) < (x2,y2) lexicographically
    edge_count = Dict{Tuple{NTuple{2,Float64}, NTuple{2,Float64}}, Int}()
    edge_to_original = Dict{Tuple{NTuple{2,Float64}, NTuple{2,Float64}}, NTuple{2, NTuple{2,Float64}}}()
    
    for shell in filtered
        nodes = shell.nodes
        n_nodes = length(nodes)
        
        for i in 1:n_nodes
            j = mod1(i + 1, n_nodes)
            n1, n2 = nodes[i], nodes[j]
            
            p1 = _plane_xy(pl, n1.position)
            p2 = _plane_xy(pl, n2.position)
            
            # Create canonical edge key (sorted)
            key = p1 < p2 ? (p1, p2) : (p2, p1)
            original = (p1, p2)  # Keep original orientation
            
            edge_count[key] = get(edge_count, key, 0) + 1
            if !haskey(edge_to_original, key)
                edge_to_original[key] = original
            end
        end
    end
    
    # Keep only boundary edges (count == 1)
    boundary_edges = [(edge_to_original[k], k) for (k, count) in edge_count if count == 1]
    isempty(boundary_edges) && return NTuple{2, Float64}[]
    
    # Chain edges into a polygon
    # Build adjacency: point → list of edges starting/ending there
    point_to_edges = Dict{NTuple{2,Float64}, Vector{Int}}()
    edges = [e[1] for e in boundary_edges]  # Original orientation
    
    for (idx, (p1, p2)) in enumerate(edges)
        push!(get!(point_to_edges, p1, Int[]), idx)
        push!(get!(point_to_edges, p2, Int[]), idx)
    end
    
    # Walk the boundary starting from first edge
    polygon = NTuple{2, Float64}[]
    used = Set{Int}()
    
    current_edge_idx = 1
    current_point = edges[1][1]
    push!(polygon, current_point)
    push!(used, 1)
    current_point = edges[1][2]
    push!(polygon, current_point)
    
    while length(used) < length(edges)
        # Find next edge that shares current_point
        found = false
        for edge_idx in get(point_to_edges, current_point, Int[])
            if edge_idx ∉ used
                push!(used, edge_idx)
                p1, p2 = edges[edge_idx]
                # Move to the other end of this edge
                next_point = (p1 == current_point) ? p2 : p1
                push!(polygon, next_point)
                current_point = next_point
                found = true
                break
            end
        end
        !found && break
    end
    
    # Remove duplicate last point if it matches first
    if length(polygon) > 1 && polygon[end] == polygon[1]
        pop!(polygon)
    end
    
    # Ensure CCW orientation
    if _polygon_area(polygon) < 0
        reverse!(polygon)
    end
    
    return polygon
end
