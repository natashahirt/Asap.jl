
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
    id::Symbol;
    protected = (),
    loops = nothing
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
    collapse_degenerate_shells!(shells; protected, loops)
    return _check_counterclockwise(shells)
end

"""
    _check_counterclockwise(shells) -> shells

Throw unless every triangle of a plan mesh is counter-clockwise seen from +Z: the
z-component of `(p₂ − p₁) × (p₃ − p₁)` is positive. The winding is the shell normal
(`docs/conventions.md` §4.1), so a reversed triangle flips the sign of its moments,
shears and local `w` (register C-6). Every mesher's output passes through here; the
error names the triangle.
"""
function _check_counterclockwise(shells::Vector{ShellTri3})
    for (e, s) in pairs(shells)
        twice_area = _plan_twice_area(s)
        twice_area > 0 || throw(ArgumentError(
            "mesher output triangle $e with nodes at $([n.position for n in s.nodes]) m is not counter-clockwise " *
            "seen from +Z (signed area $(twice_area / 2) m²); its normal would point down"))
    end
    return shells
end

"""Twice the signed plan (x, y) area of a triangle: positive when its nodes run
counter-clockwise seen from +Z."""
function _plan_twice_area(s::ShellTri3)
    p, q, r = s.nodes[1].position, s.nodes[2].position, s.nodes[3].position
    return (q[1] - p[1]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[1] - p[1])
end

"""Plan (x, y) centroid of a triangle."""
function _plan_centroid(s::ShellTri3)
    p, q, r = s.nodes[1].position, s.nodes[2].position, s.nodes[3].position
    return ((p[1] + q[1] + r[1]) / 3, (p[2] + q[2] + r[2]) / 3)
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
interior Node outside the boundary or inside a hole, or one on a boundary edge
that the triangulation leaves outside (a Node welded away throws earlier, in
[`collapse_degenerate_shells!`](@ref)). The error names the nearest mesh
outline loop and the slab's width there ([`_gap_context`](@ref), `loops`).
"""
function _check_nodes_kept(shells, corners, interior_nodes::Vector{Node}, loops)
    kept = Base.IdSet{Node}(nd for el in shells for nd in el.nodes)
    for nd in Iterators.flatten((corners, interior_nodes))
        nd in kept || throw(ArgumentError(
            "node at $(nd.position) is in no mesh triangle (outside the shell boundary, " *
            "inside a hole, or in a gap the mesh does not fill)" *
            _gap_context((nd.position[1], nd.position[2]), loops) *
            "; the shell would not be connected to it"))
    end
    return nothing
end

"""
    _gap_context(p, loops) -> String

Where plan point `p` (m) sits in the mesh outline `loops = (outer, holes)`: the
nearest loop edge (`outer edge k` or `hole i edge k`) and its distance `d₁`, the
nearest edge of another loop (or, with one loop, of the same loop sharing no
vertex with the first) and its distance `d₂`, and the slab's width through
`p`, `d₁ + d₂` (exact between two parallel edges with `p` on the line joining
them). Empty for `loops === nothing`.
"""
function _gap_context(p::NTuple{2,Float64}, loops)
    loops === nothing && return ""
    outer, holes = loops
    all_loops = [outer, holes...]
    name(l, k) = l == 1 ? "outer edge $k" : "hole $(l - 1) edge $k"
    dist(l, k) = (L = all_loops[l]; _point_segment_distance(p, L[k], L[mod1(k + 1, length(L))]))
    edges = [(l, k) for l in eachindex(all_loops) for k in eachindex(all_loops[l])]
    l1, k1 = edges[argmin([dist(e...) for e in edges])]
    n1 = length(all_loops[l1])
    other = [(l, k) for (l, k) in edges if l != l1 ||
             (length(all_loops) == 1 && mod(k - k1, n1) ∉ (0, 1, n1 - 1))]
    isempty(other) && return "; nearest: $(name(l1, k1)) at $(dist(l1, k1)) m"
    l2, k2 = other[argmin([dist(e...) for e in other])]
    d1, d2 = dist(l1, k1), dist(l2, k2)
    return "; nearest: $(name(l1, k1)) at $d1 m and $(name(l2, k2)) at $d2 m, " *
           "a gap of $(d1 + d2) m there"
end

"""
    _refine_point_estimate(area, nseed, npts, len, A_far, A_near, r) -> Float64

Points Ruppert refinement needs to meet the area limit of `Shell`'s size field,
`A(d) = A_near + clamp(d / r, 0, 1) (A_far - A_near)` at distance `d` from the
nearest refinement target, on a plan of area `area` (m²) seeded with `nseed`
points, when no feature of the outline is narrower than the size asked for. The
targets are `npts` points and polylines (a polyline's two end caps make one disk)
of total length `len` (m).

Triangles: `T = area / A_far` plus, for each target, the extra triangles of its disk
of radius `r`, plus those of the band of half-width `r` along the lines (overlaps are
counted twice, so this is an upper estimate):
disk `∫₀ʳ 2πd (1/A(d) - 1/A_far) dd = 2π [r/b - (a/b²) ln(A_far/A_near)] - π r²/A_far`,
band per unit length `2 ∫₀ʳ (1/A(d) - 1/A_far) dd = 2 [(1/b) ln(A_far/A_near) - r/A_far]`,
`a = A_near`, `b = (A_far - A_near)/r` (zero when `A_near ≥ A_far`). A planar
triangulation has about `T/2` vertices, so the estimate is `nseed + T/2`. With region
far sizes the caller passes the smallest far size as `A_far` (an upper estimate).
"""
function _refine_point_estimate(area::Float64, nseed::Int, npts::Int, len::Float64,
                                A_far::Float64, A_near::Float64, r::Float64)
    T = area / A_far
    if A_near < A_far
        a, b = A_near, (A_far - A_near) / r
        T += npts * (2π * (r / b - (a / b^2) * log(A_far / A_near)) - π * r^2 / A_far)
        T += len * 2 * (log(A_far / A_near) / b - r / A_far)
    end
    return nseed + T / 2
end

# =============================================================================
# The size field (0033 D206): refinement targets (points and lines) and region
# far sizes
# =============================================================================

"""
Index of the refinement targets' segments (a point target is a zero-length segment) in
square cells of side `cell` (the transition radius `r`): a segment is listed in every
cell it may pass through, so every segment within `r` of a point is in the 3 × 3 cells
around it.
"""
struct _SegmentGrid
    segs::Vector{NTuple{2, NTuple{2, Float64}}}
    cell::Float64
    buckets::Dict{NTuple{2, Int}, Vector{Int}}
end

function _SegmentGrid(lines::Vector{Vector{NTuple{2, Float64}}}, cell::Float64)
    segs = NTuple{2, NTuple{2, Float64}}[]
    for l in lines
        length(l) == 1 ? push!(segs, (l[1], l[1])) :
            append!(segs, ((l[k], l[k + 1]) for k in 1:(length(l) - 1)))
    end
    buckets = Dict{NTuple{2, Int}, Vector{Int}}()
    for (k, (a, b)) in enumerate(segs)
        i0, i1 = floor(Int, min(a[1], b[1]) / cell), floor(Int, max(a[1], b[1]) / cell)
        j0, j1 = floor(Int, min(a[2], b[2]) / cell), floor(Int, max(a[2], b[2]) / cell)
        for i in i0:i1, j in j0:j1
            # A segment through a cell passes within half its diagonal (√2/2 · cell) of
            # the centre; the filter tests `cell`, so rounding never drops a target on a
            # cell corner (critic, B2 Gate A1). The filter only prunes; distances are exact.
            _point_segment_distance(((i + 0.5) * cell, (j + 0.5) * cell), a, b) <= cell || continue
            push!(get!(() -> Int[], buckets, (i, j)), k)
        end
    end
    return _SegmentGrid(segs, cell, buckets)
end

"""Distance from `(x, y)` to the nearest target, or `g.cell` when none is nearer (beyond
the transition radius the size field no longer depends on it)."""
function _target_dist(g::_SegmentGrid, x::Float64, y::Float64)
    ix, iy = floor(Int, x / g.cell), floor(Int, y / g.cell)
    best = g.cell
    for dx in -1:1, dy in -1:1
        bucket = get(g.buckets, (ix + dx, iy + dy), nothing)
        bucket === nothing && continue
        for k in bucket
            a, b = g.segs[k]
            best = min(best, _point_segment_distance((x, y), a, b))
        end
    end
    return best
end

"""
    _refinement_lines(targets) -> Vector{Vector{NTuple{2,Float64}}}

`Shell`'s explicit `refinement_targets` as polylines in plan (m): a `Node` is a
one-point polyline at its `(x, y)`, a vector of `(x, y)` points a polyline. Throws,
naming the target, for an empty polyline, a non-finite coordinate or another type.
"""
function _refinement_lines(targets::AbstractVector)
    lines = Vector{NTuple{2, Float64}}[]
    for (k, t) in enumerate(targets)
        l = t isa Node ? [(Float64(t.position[1]), Float64(t.position[2]))] :
            t isa AbstractVector && all(p -> p isa Tuple && length(p) == 2, t) ?
                NTuple{2, Float64}[(Float64(p[1]), Float64(p[2])) for p in t] :
            throw(ArgumentError("Shell: refinement target $k is a $(typeof(t)); a target is a " *
                                "Node or a polyline (a vector of (x, y) points in m)"))
        isempty(l) && throw(ArgumentError("Shell: refinement target $k is an empty polyline"))
        all(p -> isfinite(p[1]) && isfinite(p[2]), l) || throw(ArgumentError(
            "Shell: refinement target $k has a non-finite point: $l"))
        push!(lines, l)
    end
    return lines
end

"""
    _sized_regions(sizes, regions) -> Vector{Tuple{ShellRegion, Float64}}

`Shell`'s `region_edge_length` (region id => far size in m) resolved against `regions`.
Throws, naming the id, for an id given twice, an id no region has or two regions have,
and a size that is not finite and positive.
"""
function _sized_regions(sizes::AbstractVector{<:Pair}, regions::Vector{ShellRegion})
    out = Tuple{ShellRegion, Float64}[]
    seen = Symbol[]
    for (id, h) in sizes
        id isa Symbol || throw(ArgumentError("Shell: region_edge_length key $id is not a region id (a Symbol)"))
        id in seen && throw(ArgumentError("Shell: region_edge_length gives region :$id twice"))
        push!(seen, id)
        (h isa Real && isfinite(h) && h > 0) || throw(ArgumentError(
            "Shell: region_edge_length for region :$id is $h; it must be a finite length > 0 in m"))
        hits = filter(r -> r.id === id, regions)
        length(hits) == 1 || throw(ArgumentError(
            "Shell: region_edge_length names region :$id, which $(isempty(hits) ? "is not in `regions`" :
            "is the id of $(length(hits)) regions")"))
        push!(out, (hits[1], Float64(h)))
    end
    return out
end

"""
    _far_size(sized, h_far, p, tol) -> Float64

The size field's far size at `p`: the smallest size of the sized regions that contain
`p` (the outline and hole edges within `tol` count as inside, so a point on the seam
of two sized regions takes the finer one), else `h_far`. On the seam between a sized
region and an unsized part the sized region's size is used, also when it is the coarser;
the area law on the unsized side's triangles then refines the seam to `h_far`.
"""
function _far_size(sized::Vector{Tuple{ShellRegion, Float64}}, h_far::Float64,
                   p::NTuple{2, Float64}, tol::Float64)
    h = Inf
    for (r, hr) in sized
        hr < h || continue
        on_edge = _is_on_boundary_edge(p, r.vertices, tol) || any(l -> _is_on_boundary_edge(p, l, tol), r.holes)
        (on_edge || (_point_in_polygon(p, r.vertices) &&
                     !any(l -> _point_in_polygon(p, l), r.holes))) && (h = hr)
    end
    return isfinite(h) ? h : h_far
end

"""
    _refine_point_cap(estimate) -> Int

`max_points` for Ruppert refinement: `_REFINE_POINT_MARGIN` times
[`_refine_point_estimate`](@ref). Refinement that would pass it is refused
before it starts ([`_check_refine_prediction`](@ref)); the cap stays as the
backstop for what the prediction misses, since Ruppert's termination proof
needs no small input angles and no near-touching features.

Margin `_REFINE_POINT_MARGIN = 100`, measured (10 Dec 2026): the meshes of the
Asap suite end at most 3.4 times the estimate, the legacy flat-plate meshes
at most 1.4 times (the 30° angle bound makes triangles smaller than the area
limit). A narrow slot needs more points than the size field says, about
`L/w` along a slot of length `L` and width `w`: a 1.5 m slot in a 6 × 4 m slab
ends at 20 times the estimate at w = 1 mm and 38 times at 0.3 mm, both of
which mesh.
"""
_refine_point_cap(estimate::Float64) = ceil(Int, _REFINE_POINT_MARGIN * estimate)

const _REFINE_POINT_MARGIN = 100.0

"""
    _check_refine_prediction(points, curves, segments, estimate, cap, loops)

Throw before refinement when the outline's local feature size asks for more
than `cap` points. Ruppert refinement spaces points along a constrained
segment at about the local feature size `f(x)`: the distance from `x` to the
nearest segment that shares no endpoint with it, or the nearest seed point
other than its ends. The prediction is `estimate` (the size field's points,
[`_refine_point_estimate`](@ref)) plus `∫ dx / f(x)` along every segment of the
boundary `curves` (closed index chains into `points`, as passed to
`DT.triangulate`) and the constrained `segments`. The integral is summed in
steps of `f/2`, within which `f` (1-Lipschitz) changes by at most half, and
stops as soon as the prediction passes `cap`, so a µm gap costs at most about
`2 cap` distance scans. The error names where `f` is smallest, the outline
loops there and the gap ([`_gap_context`](@ref), `loops`), and the predicted
against the allowed point count.

Measured (10 Dec 2026): refinement ends at 0.68 to 2.2 times this prediction
across the Asap suite, the snapshot and the legacy flat-plate meshes, whose
predictions stay under 1.2 % of the cap (a 1 mm slot: 26 %). The scan takes
under a millisecond on those meshes and 2 to 3 ms to refuse a µm gap.
"""
function _check_refine_prediction(points, curves, segments, estimate::Float64, cap::Int, loops)
    segs = Tuple{Int, Int}[]
    for c in curves, chain in (c isa AbstractVector{<:Integer} ? (c,) : c), k in 1:(length(chain) - 1)
        push!(segs, (chain[k], chain[k + 1]))
    end
    append!(segs, segments)
    pt(i) = (Float64(points[i][1]), Float64(points[i][2]))
    tol = _geom_length_tol((loops[1],))
    # An acute corner is a sliver: the segments meeting there count as features.
    acute(v, p, q) = (pt(p)[1] - pt(v)[1]) * (pt(q)[1] - pt(v)[1]) +
                     (pt(p)[2] - pt(v)[2]) * (pt(q)[2] - pt(v)[2]) > 0
    predicted, fmin, at = estimate, Inf, (0.0, 0.0)
    for (a, b) in segs
        pa, pb = pt(a), pt(b)
        L = hypot(pb[1] - pa[1], pb[2] - pa[2])
        s = 0.0
        while s < L
            x = (pa[1] + s / L * (pb[1] - pa[1]), pa[2] + s / L * (pb[2] - pa[2]))
            f = Inf
            for (c, d) in segs
                (c, d) == (a, b) && continue
                shared = c == a || c == b ? c : d == a || d == b ? d : 0
                shared == 0 || acute(shared, shared == a ? b : a, shared == c ? d : c) || continue
                g = _point_segment_distance(x, pt(c), pt(d))
                g > 0 && (f = min(f, g))              # 0: the same line, not a gap
            end
            for i in eachindex(points)
                (i == a || i == b) && continue
                g = hypot(x[1] - points[i][1], x[2] - points[i][2])
                g > 0 && (f = min(f, g))
            end
            f < fmin && ((fmin, at) = (f, x))
            f = max(f, tol)                           # lengths under tol are zero
            h = min(f / 2, L - s)
            predicted += h / f
            s += h
            predicted > cap && throw(ArgumentError(
                "mesh refinement would need more than $cap points: the mesh outline comes " *
                "within $fmin m of itself at $at" * _gap_context(at, loops) *
                ", and points along it are spaced at that width (predicted over " *
                "$(floor(Int, predicted)) points, $(ceil(Int, estimate)) for the requested size alone)"))
        end
    end
    return predicted
end

"""
Throw if Ruppert refinement stopped at its point cap `cap` instead of meeting
its size and angle targets: names the cap, the smallest triangle, where it is,
and the nearest outline loops and gap there ([`_gap_context`](@ref)).
"""
function _check_refine_cap(tri, cap::Int, loops)
    np = DT.num_solid_vertices(tri)          # what `max_points` counts
    np < cap && return nothing
    best, at = Inf, (0.0, 0.0)
    for T in DT.each_solid_triangle(tri)
        i, j, k = DT.triangle_vertices(T)
        p, q, r = DT.get_point(tri, i, j, k)
        A = abs(DT.triangle_area(p, q, r))
        A < best && ((best, at) = (A, ((p[1] + q[1] + r[1]) / 3, (p[2] + q[2] + r[2]) / 3)))
    end
    throw(ArgumentError(
        "mesh refinement reached its cap of $cap points ($np points) without meeting the " *
        "requested size; its smallest triangle ($best m²) is at $at" * _gap_context(at, loops) *
        ". Refinement does not end in a gap narrower than the mesh can resolve"))
end

"""
    _generate_mesh_points(boundary_pts, interior_node_pts) -> (points, interior_node_map)

The Ruppert seed: the outline's points, then the interior Nodes' positions.
`interior_node_map` maps input interior node index → point index. An interior
node within 1e-6 m of a corner or an earlier interior node maps to that point;
the caller places it with `_place_interior_node!`, which allows it only when it is
the same Node. Nodes outside the boundary are not mapped; the caller's
`_check_nodes_kept` names them.
"""
function _generate_mesh_points(boundary_pts::Vector{Tuple{Float64, Float64}},
                               interior_node_pts::Vector{Tuple{Float64, Float64}})
    tol = 1e-6
    points = copy(boundary_pts)
    grid = _merge_grid(points, tol)
    interior_node_map = Dict{Int, Int}()  # input idx → point idx
    for (idx, pt) in enumerate(interior_node_pts)
        _point_in_polygon(pt, boundary_pts) || _is_on_boundary_edge(pt, boundary_pts, tol) || continue
        k = _within(grid, pt, tol)  # a node closer than tol shares that point
        interior_node_map[idx] = k > 0 ? k : _push!(grid, pt)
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

Each curve runs through every point within 1e-6 m of its edges, in order along
the edge, at the point's own coordinates: a caller's Node or a generated edge
point a hair outside the outline is a boundary vertex, not cut away with the
exterior.

`DelaunayTriangulation` reads a `Vector{Vector{Int}}` as one curve and a
`Vector{Vector{Vector{Int}}}` as several. Holes are the extra curves.
"""
function _boundary_curves!(points, nc, holes)
    outer = _curve_through!(points, collect(1:nc))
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
of an edge inserted in order along that edge. A point within `tol` of two edges
(next to a corner) goes on the nearer one only: listed twice, it would make the
curve cross itself.
"""
function _curve_through!(points, corners::Vector{Int}; tol::Float64 = 1e-6)
    n = length(corners)
    mids = [Tuple{Float64, Int}[] for _ in 1:n]   # (position along edge i, point)
    for (k, q) in enumerate(points)
        k in corners && continue
        best, edge, along = Inf, 0, 0.0
        for i in 1:n
            pa, pb = points[corners[i]], points[corners[mod1(i + 1, n)]]
            abx, aby = pb[1] - pa[1], pb[2] - pa[2]
            len2 = abx * abx + aby * aby
            len2 == 0 && continue
            s = ((q[1] - pa[1]) * abx + (q[2] - pa[2]) * aby) / len2
            (0 < s < 1) || continue
            d = hypot(q[1] - (pa[1] + s * abx), q[2] - (pa[2] + s * aby))
            d <= tol && d < best && ((best, edge, along) = (d, i, s))
        end
        edge > 0 && push!(mids[edge], (along, k))
    end
    ids = Int[]
    for i in 1:n
        push!(ids, corners[i])
        for (_, k) in sort!(mids[i])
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
    
    return _check_counterclockwise(shells)
end

# ============================================================================
