
# ============================================================================
# Internal helpers
# ============================================================================

"""
Create a Node with the specified fixity.
"""
function _create_node_with_fixity(pos, fixity::Symbol, id::Symbol)
    return Node(pos, fixity, id)
end

function _create_node_with_fixity(pos, fixity::Vector{Bool}, id::Symbol)
    @assert length(fixity) == 6 "Custom fixity must be a 6-element Bool vector"
    node = Node(pos, :free, id)
    node.dof .= fixity
    return node
end

"""
    _level_z(corners) -> Float64

z of every generated node: the mean corner z. The mesher builds a flat surface, so
the corners must be level: throws unless all corner z lie within 1e-3 m (1 mm) of
each other. Below that the mean moves no node more than 1 mm.
"""
function _level_z(corners)
    lo, hi = extrema(nd.position[3] for nd in corners)
    hi - lo <= 1e-3 || throw(ArgumentError(
        "shell corners are not level: z = $([nd.position[3] for nd in corners]) m " *
        "(spread $(hi - lo) m > 1e-3 m); the mesher only builds a flat surface"))
    return sum(nd.position[3] for nd in corners) / length(corners)
end

"""
Check if a point is on any boundary edge.
"""
function _is_on_boundary_edge(pt::Tuple{Float64, Float64}, boundary_pts::Vector{Tuple{Float64, Float64}}, tol::Float64)
    nc = length(boundary_pts)
    for i in 1:nc
        p1 = boundary_pts[i]
        p2 = boundary_pts[mod1(i+1, nc)]
        if _point_on_segment(pt, p1, p2, tol)
            return true
        end
    end
    return false
end

"""
Check if a point lies on a line segment.
"""
function _point_on_segment(pt::Tuple{Float64, Float64}, p1::Tuple{Float64, Float64}, p2::Tuple{Float64, Float64}, tol::Float64)
    # Check if pt is collinear with p1-p2 and within the segment bounds
    dx, dy = p2[1] - p1[1], p2[2] - p1[2]
    len = hypot(dx, dy)
    if len < tol
        return hypot(pt[1] - p1[1], pt[2] - p1[2]) < tol
    end
    
    # Project pt onto line
    t = ((pt[1] - p1[1]) * dx + (pt[2] - p1[2]) * dy) / (len * len)
    
    # Check if within segment
    if t < -tol/len || t > 1 + tol/len
        return false
    end
    
    # Check distance from line
    proj_x = p1[1] + t * dx
    proj_y = p1[2] + t * dy
    dist = hypot(pt[1] - proj_x, pt[2] - proj_y)
    
    return dist < tol
end

"""
Create shells from triangulation and node map.
"""
function _create_shells_from_tri(
    tri::DT.Triangulation,
    node_map::Dict{Int, Node},
    section::ShellSection,
    id::Symbol
)
    shells = ShellTri3[]
    
    for triangle in DT.each_solid_triangle(tri)
        i, j, k = triangle
        push!(shells, ShellTri3(
            (node_map[i], node_map[j], node_map[k]), 
            section.thickness, 
            section.E, 
            section.ν; 
            ρ=section.ρ,
            id=id
        ))
    end

    # A collinear boundary emits a triangle with no area. Drop it here, and
    # weld corners that are the same point, before any model is assembled.
    collapse_degenerate_shells!(shells)
    return shells
end

"""
Put interior Node `nd` on mesh point `k`. Throws if `k` already holds a different
Node: two Nodes closer than 1e-6 m share one mesh point, and the second would be
left out of the mesh (not connected to the shell).
"""
function _place_interior_node!(node_map::Dict{Int, Node}, k::Int, nd::Node)
    old = get(node_map, k, nd)
    if old !== nd
        d = hypot(nd.position[1] - old.position[1], nd.position[2] - old.position[2])
        throw(ArgumentError("interior node at $(nd.position) is $d m from the node at " *
                            "$(old.position); nodes closer than 1e-6 m share a mesh point, " *
                            "so pass one Node"))
    end
    node_map[k] = nd
    return node_map
end

"""
Throw if a caller's Node (a corner or an interior Node) is a corner of none of
`shells`. Such a Node is left out of the mesh, not connected to the shell: an
interior Node outside the boundary or inside a hole, one on a boundary edge that
the triangulation leaves outside, or one welded away with corners closer than
1e-4 m (`collapse_degenerate_shells!`, which can chain through refinement
slivers).
"""
function _check_nodes_kept(shells, corners, interior_nodes::Vector{Node})
    kept = Base.IdSet{Node}(nd for el in shells for nd in el.nodes)
    for nd in Iterators.flatten((corners, interior_nodes))
        nd in kept || throw(ArgumentError(
            "node at $(nd.position) is in no mesh triangle (outside the shell boundary, " *
            "inside a hole, or welded to a node within 1e-4 m); the shell would not be " *
            "connected to it"))
    end
    return nothing
end

"""
Generate mesh points including interior nodes.
Returns (all_points, interior_node_point_indices).

The second return value maps input interior node index → output point index,
allowing the caller to reuse actual Node objects instead of creating new ones.
An interior node within `tol` of a corner or an earlier interior node maps to
that point; the caller places it with `_place_interior_node!`, which allows it
only when it is the same Node. Nodes outside the boundary are not mapped; the
caller's `_check_nodes_kept` names them.
"""
function _generate_mesh_points(
    boundary_pts::Vector{Tuple{Float64, Float64}}, 
    n::Int,
    interior_node_pts::Vector{Tuple{Float64, Float64}} = Tuple{Float64, Float64}[],
    constrained_lines::Vector{Vector{Tuple{Float64, Float64}}} = Vector{Tuple{Float64, Float64}}[]
)
    # Points closer than tol (m) merge into the first one added: boundary corners,
    # then interior nodes, then edge subdivisions and grid points.
    tol = 1e-6

    # Auto-generated points (grid, edge subdivisions) within tol of a constrained
    # line are dropped: on a segment interior DT would split the constrained edge
    # there, and next to a vertex the vertex must keep its exact coordinates.
    # Boundary corners and interior nodes are exempt.
    _excluded(pt) = !isempty(constrained_lines) &&
        _near_constrained_line(pt, constrained_lines, tol)

    points = copy(boundary_pts)
    grid = _merge_grid(points, tol)
    interior_node_map = Dict{Int, Int}()  # input idx → point idx
    for (idx, pt) in enumerate(interior_node_pts)
        _point_in_polygon(pt, boundary_pts) || _is_on_boundary_edge(pt, boundary_pts, tol) || continue
        k = _within(grid, pt, tol)  # a node closer than tol shares that point
        interior_node_map[idx] = k > 0 ? k : _push!(grid, pt)
    end
    n <= 1 && return points, interior_node_map

    nc = length(boundary_pts)
    xmin = minimum(p[1] for p in boundary_pts)
    xmax = maximum(p[1] for p in boundary_pts)
    ymin = minimum(p[2] for p in boundary_pts)
    ymax = maximum(p[2] for p in boundary_pts)
    dx = (xmax - xmin) / n
    dy = (ymax - ymin) / n

    # Edge subdivision points
    for i in 1:nc
        p1 = boundary_pts[i]
        p2 = boundary_pts[mod1(i+1, nc)]
        for k in 1:n-1
            t = k / n
            pt = (p1[1] * (1-t) + p2[1] * t, p1[2] * (1-t) + p2[2] * t)
            _within(grid, pt, tol) == 0 && !_excluded(pt) && _push!(grid, pt)
        end
    end

    # Interior grid points
    for j in 1:n-1, i in 1:n-1
        pt = (xmin + i * dx, ymin + j * dy)
        _point_in_polygon(pt, boundary_pts) && !_excluded(pt) &&
            _within(grid, pt, tol) == 0 && _push!(grid, pt)
    end

    return points, interior_node_map
end

"""Clockwise loop, so a hole boundary has the solid region on its left."""
function _as_hole_loop(raw)
    loop = Tuple{Float64, Float64}[(Float64(p[1]), Float64(p[2])) for p in raw]
    length(loop) > 1 && loop[end] == loop[1] && pop!(loop)
    length(loop) < 3 && return Tuple{Float64, Float64}[]
    area = 0.0
    n = length(loop)
    for i in 1:n
        p = loop[i]
        q = loop[i == n ? 1 : i + 1]
        area += p[1] * q[2] - q[1] * p[2]
    end
    area > 0 && reverse!(loop)
    return loop
end

"""False when `pt` is strictly inside a hole. A point on the hole edge stays."""
function _outside_holes(pt, holes)
    for h in holes
        _point_in_polygon(pt, h) && !_is_on_boundary_edge(pt, h, 1e-7) && return false
    end
    return true
end

"""Drop mesh points that landed inside a hole. The first `nc` boundary points stay."""
function _drop_hole_interior(points, nc, holes)
    isempty(holes) && return points, Dict(i => i for i in eachindex(points))
    remap = Dict{Int, Int}()
    out = Tuple{Float64, Float64}[]
    for (i, p) in enumerate(points)
        if i <= nc || _outside_holes(p, holes)
            push!(out, p)
            remap[i] = length(out)
        end
    end
    return out, remap
end

"""
Outer boundary plus one clockwise curve per hole.

Each hole curve runs through every point within 1e-6 m of its edges, in order
along the edge, at the point's own coordinates. The outer curve does so on each
edge that holds a caller's Node (point index in `node_pts`): that Node, up to
1e-6 m off the outline, is then a boundary vertex and not cut away with the
exterior, and the edge's other points stay on the boundary next to it. Other
outer edges run corner to corner (DelaunayTriangulation splits them at points
exactly on them).

`DelaunayTriangulation` reads a `Vector{Vector{Int}}` as one curve and a
`Vector{Vector{Vector{Int}}}` as several. Holes are the extra curves.
"""
function _boundary_curves!(points, nc, holes, node_pts)
    outer = _curve_through!(points, collect(1:nc); only_with = node_pts)
    isempty(holes) && return Any[outer]
    curves = Vector{Vector{Vector{Int}}}()
    push!(curves, [outer])
    for h in holes
        # Reuse a seed point already on the hole (a wall node, a corner) so
        # the slab and the wall are the same Node.
        push!(curves, [_hole_curve_indices!(points, h)])
    end
    return curves
end

"""Indices of `loop` in `points`, closed, with existing points on each edge inserted."""
function _hole_curve_indices!(points, loop; tol::Float64 = 1e-6)
    function locate(p)
        for (i, q) in enumerate(points)
            hypot(q[1] - p[1], q[2] - p[2]) <= tol && return i
        end
        push!(points, (Float64(p[1]), Float64(p[2])))
        return length(points)
    end
    return _curve_through!(points, [locate(p) for p in loop]; tol = tol)
end

"""
Closed curve through point indices `corners`, with every other point within `tol`
of an edge inserted in order along that edge. With `only_with`, only on an edge
where one of those points is in `only_with`.
"""
function _curve_through!(points, corners::Vector{Int}; tol::Float64 = 1e-6, only_with = nothing)
    ids = Int[]
    n = length(corners)
    for i in 1:n
        a = corners[i]
        b = corners[mod1(i + 1, n)]
        push!(ids, a)
        pa, pb = points[a], points[b]
        abx, aby = pb[1] - pa[1], pb[2] - pa[2]
        len2 = abx * abx + aby * aby
        len2 == 0 && continue
        mids = Tuple{Float64, Int}[]
        for (k, q) in enumerate(points)
            (k == a || k == b) && continue
            s = ((q[1] - pa[1]) * abx + (q[2] - pa[2]) * aby) / len2
            (0 < s < 1) || continue
            hypot(q[1] - (pa[1] + s * abx), q[2] - (pa[2] + s * aby)) <= tol || continue
            push!(mids, (s, k))
        end
        only_with === nothing || any(m -> m[2] in only_with, mids) || continue
        sort!(mids)
        for (_, k) in mids
            push!(ids, k)
        end
    end
    push!(ids, ids[1])
    return ids
end

_on_hole_edge(pt, holes, tol) = any(h -> _is_on_boundary_edge(pt, h, tol), holes)

function _remap_pairs(pairs, remap)
    out = Set{Tuple{Int, Int}}()
    for (i, j) in pairs
        haskey(remap, i) && haskey(remap, j) && push!(out, (remap[i], remap[j]))
    end
    return out
end

# ============================================================================
# Structured mesh → ShellTri3 elements
# ============================================================================

"""
    _create_shells_from_structured(xs, ys, corners, boundary_pts, interior_nodes,
                                    section, id, edge_support_type)

Build ShellTri3 elements from a structured rectangular grid via `_t3blockx`.
Maps grid nodes to Asap `Node`s with appropriate fixities.
"""
function _create_shells_from_structured(
    xs::Vector{Float64},
    ys::Vector{Float64},
    corners,
    boundary_pts::Vector{Tuple{Float64, Float64}},
    interior_nodes::Vector{Node},
    section::ShellSection,
    id::Symbol,
    edge_support_type::Union{Symbol, Vector{Bool}}
)
    # Generate structured mesh
    mesh_pts, mesh_conn = _t3blockx(xs, ys)
    
    z_val = _level_z(corners)
    
    # Grid points within tol of a corner (first) or an interior node take that Node.
    tol = 1e-6
    own = vcat(Node[nd for nd in corners], interior_nodes)
    grid = _merge_grid([(nd.position[1], nd.position[2]) for nd in own], tol)

    node_array = Vector{Node}(undef, length(mesh_pts))
    for (i, pt) in enumerate(mesh_pts)
        k = _within(grid, pt, tol)
        if k > 0
            node_array[i] = own[k]
        else
            pos = [pt[1], pt[2], z_val]  # m
            is_edge = _is_on_boundary_edge(pt, boundary_pts, tol)
            fixity = is_edge ? edge_support_type : :free
            node_array[i] = _create_node_with_fixity(pos, fixity, id)
        end
    end
    
    # Create shell elements
    shells = ShellTri3[]
    for (i, j, k) in mesh_conn
        push!(shells, ShellTri3(
            (node_array[i], node_array[j], node_array[k]),
            section.thickness,
            section.E,
            section.ν;
            ρ=section.ρ,
            id=id
        ))
    end
    
    return shells
end

# ============================================================================
