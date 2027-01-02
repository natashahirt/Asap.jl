# ============================================================================
# ShellPatch - stiffened region within a shell mesh
# ============================================================================

"""
    ShellPatch(vertices, section; id=:patch)
    ShellPatch(cx, cy, c1, c2, section; id=:patch)
    ShellPatch(vertices, center, section; id=:patch)

A stiffened region within a shell mesh, typically representing a column footprint.

The polygon perimeter becomes **constrained edges** in the Delaunay triangulation,
ensuring element boundaries align with the patch boundary. Triangles whose centroids
fall inside the polygon receive `section` instead of the main shell section.

# From polygon vertices (any simple polygon, e.g. a circular approximation)
`vertices` is a vector of `(x, y)` pairs of any `Real` in m, either orientation (stored as
`Float64`); `center` is its area centroid.
```julia
stiff = ShellSection(; t = 0.5, E = 200e9, ν = 0.3, ρ = 7850.0)
patch = ShellPatch([(2.75, 2.75), (3.25, 2.75), (3.25, 3.25), (2.75, 3.25)], stiff)
```

# From center + dimensions (rectangular shorthand, plain numbers of any `Real` in m)
```julia
patch = ShellPatch(3.0, 3.0, 0.5, 0.5, stiff)             # meters
```

# Use with Shell()
```julia
shells = Shell(corners, section; edge_support_type=:pinned, interior_patches=[patch])
```
"""
struct ShellPatch
    vertices::Vector{Tuple{Float64, Float64}}  # polygon vertices (m)
    center::Tuple{Float64, Float64}             # centroid (m)
    section::ShellSection
    id::Symbol

    function ShellPatch(
        vertices::Vector{Tuple{Float64, Float64}},
        center::Tuple{Float64, Float64},
        section::ShellSection;
        id::Symbol = :patch
    )
        length(vertices) >= 3 || throw(ArgumentError(
            "ShellPatch requires at least 3 vertices; got $(length(vertices))."))
        return new(vertices, center, section, id)
    end
end

# Constructor from polygon vertices (m, any Real: 0067 U-f); the center is the polygon's area centroid
function ShellPatch(vertices::AbstractVector{<:NTuple{2, Real}}, section::ShellSection; id::Symbol = :patch)
    vertices = Tuple{Float64, Float64}[(Float64(p[1]), Float64(p[2])) for p in vertices]
    length(vertices) >= 3 || throw(ArgumentError(
        "ShellPatch $id needs at least 3 vertices; got $(length(vertices))"))
    center = _poly_centroid(vertices)
    all(isfinite, center) || throw(ArgumentError(
        "ShellPatch $id: the polygon $vertices has zero area or a non-finite vertex, so it has no centroid"))
    return ShellPatch(vertices, center, section; id)
end

# Constructor from center + dimensions (rectangular, m, any Real: 0067 U-f)
function ShellPatch(
    cx::Real, cy::Real, c1::Real, c2::Real,
    section::ShellSection;
    id::Symbol = :patch
)
    cx, cy, c1, c2 = Float64(cx), Float64(cy), Float64(c1), Float64(c2)
    verts = [
        (cx - c1/2, cy - c2/2),
        (cx + c1/2, cy - c2/2),
        (cx + c1/2, cy + c2/2),
        (cx - c1/2, cy + c2/2),
    ]
    return ShellPatch(verts, (cx, cy), section; id)
end

"""
    ShellRegion(vertices; id, family, holes = [])

A design region of a shell mesh (0037 D220): a column or middle strip, a panel, a bay,
a cell, a column face or head outline, a d/2 critical section, the slab edge band. A
polygon in plan (m, either orientation) with optional holes, an `id`, and the `family`
it tiles with (`:strips`, `:panels`, …). Pass regions to [`Shell`](@ref) (or
[`remesh_region`](@ref)) and their outlines become mesh edges, as patch outlines do;
[`region_triangles`](@ref) gives each family's region of every triangle and checks
D220's four assertions. A region changes no section.

A family tiles the slab, so a family of head zones includes the rest of the slab as
one region with the heads as its holes, and every region over a slab hole has that
hole as a region hole.

Vertices are matched by coordinates, not by id as D220's text has it: an outline vertex
within the snap tolerance of the slab outline or of another line is moved onto it
(`_snap_line_vertices`, 1e-7 × the outline's diagonal; user, 12 Dec 2026, area D Q1).
"""
struct ShellRegion
    vertices::Vector{Tuple{Float64, Float64}}
    holes::Vector{Vector{Tuple{Float64, Float64}}}
    id::Symbol
    family::Symbol
    function ShellRegion(vertices::Vector{NTuple{2, Float64}}; id::Symbol, family::Symbol,
                         holes::Vector = Vector{NTuple{2, Float64}}[])
        loops = vcat([vertices], [Tuple{Float64, Float64}[(Float64(p[1]), Float64(p[2])) for p in h] for h in holes])
        for (k, l) in enumerate(loops)
            x0, y0 = minimum(first, l), minimum(last, l)
            _check_polygon([(p[1] - x0, p[2] - y0) for p in l],
                           k == 1 ? "ShellRegion $id ($family)" : "ShellRegion $id ($family) hole $(k - 1)")
        end
        return new(vertices, loops[2:end], id, family)
    end
end

"""Every closed loop of a region: its outline, then its holes."""
_region_loops(r::ShellRegion) = vcat([r.vertices], r.holes)

"""
    _outline_lines(loops, boundary_pts, holes) -> Vector{Vector{Tuple{Float64,Float64}}}

The part of every closed loop of `loops` (patch outlines, region outlines and their
holes) that lies inside the slab, as two-point polylines for
the constrained-line path. Each outline edge is cut where it crosses the outer boundary
or a hole edge; a piece is kept when its midpoint is strictly inside the slab (not on
the boundary, not in or on a hole). With these pieces as mesh edges, every triangle is
wholly inside or wholly outside each patch, so `_apply_patches!`'s centroid test tags
exactly the patch area (register A-59: without them the tagged area was 0–1.33 × the
patch on a column-head mesh).
"""
function _outline_lines(
    outlines::Vector{Vector{Tuple{Float64, Float64}}},
    boundary_pts::Vector{Tuple{Float64, Float64}},
    holes::Vector;
    tol::Float64 = 1e-6
)
    loops = vcat([boundary_pts], holes)
    out = Vector{Tuple{Float64, Float64}}[]
    for v in outlines
        n = length(v)
        for i in 1:n
            a, b = v[i], v[mod1(i + 1, n)]
            L = hypot(b[1] - a[1], b[2] - a[2])
            L > tol || continue
            ts = [0.0, 1.0]
            for loop in loops, j in eachindex(loop)
                t = _segment_crossing_t(a, b, loop[j], loop[mod1(j + 1, length(loop))])
                0.0 < t < 1.0 && push!(ts, t)
            end
            sort!(ts)
            at(t) = (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
            for k in 1:(length(ts) - 1)
                (ts[k + 1] - ts[k]) * L > tol || continue
                m = at((ts[k] + ts[k + 1]) / 2)
                inside = _point_in_polygon(m, boundary_pts) &&
                         !_is_on_boundary_edge(m, boundary_pts, tol) &&
                         all(h -> !_point_in_polygon(m, h) && !_is_on_boundary_edge(m, h, tol), holes)
                inside && push!(out, [at(ts[k]), at(ts[k + 1])])
            end
        end
    end
    return out
end

"""
    _segment_crossing_t(a, b, c, d) -> Float64

Parameter t along a→b where it meets segment c–d (c–d inclusive of its ends), or NaN
when they are parallel or do not meet.
"""
function _segment_crossing_t(a, b, c, d)
    rx, ry = b[1] - a[1], b[2] - a[2]
    sx, sy = d[1] - c[1], d[2] - c[2]
    den = rx * sy - ry * sx
    abs(den) <= 1e-14 * hypot(rx, ry) * hypot(sx, sy) && return NaN
    qx, qy = c[1] - a[1], c[2] - a[2]
    t = (qx * sy - qy * sx) / den
    u = (qx * ry - qy * rx) / den
    return 0.0 <= u <= 1.0 ? t : NaN
end

"""
    _split_at_crossings(patch_lines, lines) -> (patch_lines, lines)

Both sets with a vertex added wherever two constrained segments cross at a point
interior to either: a patch outline piece and a line (a beam line through a column or
one of its corners), two patches' pieces (overlapping patches), or two lines. The
constrained triangulation needs a vertex at every crossing of two constrained
segments; without one, two caller lines crossing lost part or all of one of them
from the mesh (area D: 0 of 4.47 m with refinement).
"""
function _split_at_crossings(
    patch_lines::Vector{Vector{Tuple{Float64, Float64}}},
    lines::Vector{Vector{Tuple{Float64, Float64}}};
    tol::Float64 = 1e-9
)
    all_lines = vcat(patch_lines, lines)
    np = length(patch_lines)
    cuts = [[Float64[] for _ in 1:(length(l) - 1)] for l in all_lines]
    for i in eachindex(all_lines), si in 1:(length(all_lines[i]) - 1)
        a, b = all_lines[i][si], all_lines[i][si + 1]
        for j in i:length(all_lines), sj in (j == i ? si + 1 : 1):(length(all_lines[j]) - 1)
            c, d = all_lines[j][sj], all_lines[j][sj + 1]     # a polyline crossing itself too
            t = _segment_crossing_t(a, b, c, d)
            u = _segment_crossing_t(c, d, a, b)
            # Each side is cut on its own: a crossing at one segment's end (a line
            # through a patch corner) still needs a vertex inside the other.
            tol < t < 1 - tol && push!(cuts[i][si], t)
            tol < u < 1 - tol && push!(cuts[j][sj], u)
        end
    end
    out = map(eachindex(all_lines)) do k
        l = all_lines[k]
        pts = [l[1]]
        for s in 1:(length(l) - 1)
            a, b = l[s], l[s + 1]
            for t in sort!(cuts[k][s])
                push!(pts, (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])))
            end
            push!(pts, b)
        end
        pts
    end
    return out[1:np], out[(np + 1):end]
end

"""
    _snap_line_vertices(lines, loops) -> Vector{Vector{Tuple{Float64,Float64}}}

`lines` with every vertex within `tol = _geom_length_tol(loops)` of the boundary or
of another constrained segment moved exactly onto it. In order of preference: onto a
vertex of a boundary loop (`loops`: the outer loop and the holes); else onto a loop
edge; else onto every segment of `lines` within `tol` that does not end within `tol`
of it, each of which is split there so all share the vertex (at a crossing, both
segments). "Onto an edge" is the orthogonal foot, exact on an axis-aligned edge (the
coordinate along it is kept, the other copied from the edge); onto several segments,
the feet are taken in turn, so a vertex on a horizontal and a vertical segment takes
its x from one and its y from the other. On a skewed edge no Float64 point need lie
on the line, and the foot is within about one ulp of it.

Input points within `tol` of each other are one point (a seam end 1e-16 m from the
next seam's start is one vertex), placed where the smallest of them (lexicographic)
snaps, so the result does not depend on the order of `lines`.

`tol` is 1e-7 × the outline's bounding-box diagonal ([`_GEOM_RTOL`](@ref)): seam
ends computed by arithmetic are off by about 1e-16 × the model size, nine orders
below it, and it is 2.4 µm on a 24 m floor, far under anything built.

Why (register A-61): a seam ending on another seam 4e-16 m short of it (a T) has no
shared vertex, so Ruppert refinement sees two constrained segments 4e-16 m apart,
splits down to that gap and DelaunayTriangulation throws ("set must be non-empty"
in `_split_subsegment_piecewise_linear!`). A vertex 1e-16 m off a boundary edge
puts a 1e-16 m kink into the boundary curve ([`_curve_through!`](@ref) inserts it
at its own coordinates); snapped, the boundary stays straight.

Throws when two input points more than `tol` apart snap to the same location, which
would weld them silently or collapse the segment between them to zero length.
"""
function _snap_line_vertices(lines::Vector{Vector{Tuple{Float64, Float64}}}, loops)
    isempty(lines) && return lines
    tol = _geom_length_tol(loops)
    # Foot of v on segment a–b: (position along it, point, distance).
    function foot(v, a, b)
        dx, dy = b[1] - a[1], b[2] - a[2]
        s = ((v[1] - a[1]) * dx + (v[2] - a[2]) * dy) / (dx * dx + dy * dy)
        p = (dy == 0 ? v[1] : a[1] + s * dx, dx == 0 ? v[2] : a[2] + s * dy)
        return s, p, hypot(v[1] - p[1], v[2] - p[2])
    end
    near(v, w) = hypot(v[1] - w[1], v[2] - w[2]) <= tol
    cuts = [[Tuple{Float64, Float64}[] for _ in 1:(length(l) - 1)] for l in lines]
    function snap(v)
        for loop in loops, c in loop
            near(v, c) && return c
        end
        best, at = Inf, v
        for loop in loops, i in eachindex(loop)
            s, p, d = foot(v, loop[i], loop[mod1(i + 1, length(loop))])
            0 < s < 1 && d <= min(best, tol) && ((best, at) = (d, p))
        end
        best <= tol && return at
        hits = Tuple{Int, Int}[]
        for (i, l) in enumerate(lines), k in 1:(length(l) - 1)
            a, b = l[k], l[k + 1]
            (near(v, a) || near(v, b)) && continue
            s, p, d = foot(v, a, b)
            0 < s < 1 && d <= tol && (push!(hits, (i, k)); at = foot(at, a, b)[2])
        end
        for (i, k) in hits
            push!(cuts[i][k], at)
        end
        return at
    end
    # Group the input points: a point within tol of a group's first point joins it.
    # Each group is placed where its smallest point (lexicographic) snaps, so the
    # result does not depend on the order of `lines`.
    firsts, smallest = Tuple{Float64, Float64}[], Tuple{Float64, Float64}[]
    group(v) = findfirst(w -> near(v, w), firsts)
    for l in lines, v in l
        g = group(v)
        g === nothing ? (push!(firsts, v); push!(smallest, v)) : (smallest[g] = min(smallest[g], v))
    end
    order = sortperm(smallest)
    loc = Vector{Tuple{Float64, Float64}}(undef, length(firsts))
    for g in order
        loc[g] = snap(smallest[g])
    end
    for (i, g) in enumerate(order), h in order[(i + 1):end]
        v, w = smallest[g], smallest[h]
        loc[g] == loc[h] && throw(ArgumentError(
            "constrained-line points $v and $w, $(hypot(v[1] - w[1], v[2] - w[2])) m " *
            "apart (more than tol = $tol m), both snap to $(loc[g]) on the shell boundary or a " *
            "constrained line; there they would be one point (welded, or a segment of " *
            "zero length). Pass one point"))
    end
    placed = [[loc[group(v)] for v in l] for l in lines]
    return map(eachindex(lines)) do i
        pts = [placed[i][1]]
        for k in 1:(length(lines[i]) - 1)
            a = lines[i][k]
            append!(pts, unique!(sort!(cuts[i][k]; by = p -> hypot(p[1] - a[1], p[2] - a[2]))))
            push!(pts, placed[i][k + 1])
        end
        pts
    end
end

"""
    _check_shell_input(outline, holes, lines, patches, tol; what = "Shell")

Throw an `ArgumentError` naming the input when the geometry given to `Shell` or
[`remesh_region`](@ref) (`what`, which starts each message) is not one the
mesher meshes as given (register A-66: before, some died on a bare
DelaunayTriangulation error and some were meshed wrong without an error). In plan
coordinates (m), `tol` the snap tolerance ([`_geom_length_tol`](@ref)):

- a non-finite coordinate in a line or patch (a hole's is caught by
  [`_check_polygon`](@ref), a Node's by its constructor);
- a hole that is not a simple polygon, or that is not inside the outline (a hole
  crossing the outline was ignored; one wholly outside died in `DT`);
- two holes that overlap or nest (their union was not removed);
- a constrained line not inside the slab: a piece outside the outline or inside a
  hole (its vertices outside were dropped and the line broken there);
- a patch with no part inside the slab.

A hole or line may touch the outline or a hole edge.
"""
function _check_shell_input(outline, holes, lines, patches, tol::Float64; what::String = "Shell")
    finite(p) = isfinite(p[1]) && isfinite(p[2])
    for (k, l) in enumerate(lines), v in l
        finite(v) || throw(ArgumentError("$what: constrained line $k has a non-finite vertex: $l"))
    end
    for pa in patches, v in pa.vertices
        finite(v) || throw(ArgumentError("$what: patch $(pa.id) has a non-finite vertex: $(pa.vertices)"))
    end
    on(p, loop) = _is_on_boundary_edge(p, loop, tol)
    in_or_on(p, loop) = _point_in_polygon(p, loop) || on(p, loop)
    strictly_in(p, loop) = _point_in_polygon(p, loop) && !on(p, loop)
    in_slab(p) = in_or_on(p, outline) && !any(h -> strictly_in(p, h), holes)
    loops = vcat([outline], holes)
    pieces(a, b) = _piece_midpoints(a, b, loops)
    for (i, h) in enumerate(holes)
        x0, y0 = minimum(first, h), minimum(last, h)
        _check_polygon([(p[1] - x0, p[2] - y0) for p in h], "$what hole $i")
        for j in eachindex(h), m in pieces(h[j], h[mod1(j + 1, length(h))])
            in_or_on(m, outline) || throw(ArgumentError(
                "$what: hole $i is not inside the outline (its edge passes $m m, outside): $h"))
            for (k, g) in enumerate(holes)
                k != i && strictly_in(m, g) && throw(ArgumentError(
                    "$what: holes $i and $k overlap (hole $i's edge passes $m m, inside hole $k); " *
                    "pass their union as one hole"))
            end
        end
    end
    for (k, l) in enumerate(lines), s in 1:(length(l) - 1), m in pieces(l[s], l[s + 1])
        in_slab(m) || throw(ArgumentError(
            "$what: constrained line $k, segment $(l[s]) → $(l[s + 1]) m, leaves the slab " *
            "(it passes $m m, outside the outline or inside a hole)"))
    end
    for pa in patches
        isempty(_outline_lines([pa.vertices], outline, holes)) &&
            !_point_in_polygon(outline[1], pa.vertices) && throw(ArgumentError(
            "$what: patch $(pa.id) has no part inside the slab: $(pa.vertices)"))
    end
    return nothing
end

"""
    _piece_midpoints(a, b, loops) -> Vector{Tuple{Float64,Float64}}

Midpoints of the pieces of segment a–b between its crossings with the edges of the
closed `loops`. Each piece is wholly inside, wholly outside or along each loop, so
its midpoint classifies it.
"""
function _piece_midpoints(a, b, loops)
    ts = [0.0, 1.0]
    for loop in loops, j in eachindex(loop)
        t = _segment_crossing_t(a, b, loop[j], loop[mod1(j + 1, length(loop))])
        0 < t < 1 && push!(ts, t)
    end
    sort!(ts)
    return [(a[1] + (ts[i] + ts[i + 1]) / 2 * (b[1] - a[1]), a[2] + (ts[i] + ts[i + 1]) / 2 * (b[2] - a[2]))
            for i in 1:(length(ts) - 1)]
end

"""
    _check_patch_nesting(patches)

Throw, naming both, when two patches overlap without one containing the other (some
of one's outline strictly inside the other and some strictly outside), or are the
same polygon. Nested and disjoint patches (touching allowed) pass: a triangle in
several takes the smallest ([`_apply_patches!`](@ref)). User decision, 12 Dec 2026
(area D, A-65(a)).
"""
function _check_patch_nesting(patches::Vector{ShellPatch})
    for i in eachindex(patches), j in eachindex(patches)
        i == j && continue
        a, b = patches[i].vertices, patches[j].vertices
        tol = _geom_length_tol((a, b))
        ins = outs = 0
        for k in eachindex(a), m in _piece_midpoints(a[k], a[mod1(k + 1, length(a))], (b,))
            _is_on_boundary_edge(m, b, tol) && continue
            _point_in_polygon(m, b) ? (ins += 1) : (outs += 1)
        end
        ins > 0 && outs > 0 && throw(ArgumentError(
            "patches $(patches[i].id) and $(patches[j].id) overlap without one containing the other " *
            "($(patches[i].vertices) and $(patches[j].vertices)); a triangle in both would have no " *
            "one section. Nest them or keep them apart"))
        i < j && ins == outs == 0 && throw(ArgumentError(
            "patches $(patches[i].id) and $(patches[j].id) are the same polygon $(patches[i].vertices)"))
    end
    return nothing
end

"""
    _split_lines_at_points(lines, pts, tol) -> lines

`lines` with a vertex inserted, at the point's own coordinates, wherever a point of
`pts` (the caller's Nodes) is within `tol` of a segment's interior. A Node is never
moved; the line takes a kink of at most `tol`. Without it a Node 1e-9 m off a
constrained segment made Ruppert refinement split down to that gap and
DelaunayTriangulation died ("set must be non-empty", register A-66).
"""
function _split_lines_at_points(lines::Vector{Vector{Tuple{Float64, Float64}}}, pts, tol::Float64)
    isempty(pts) && return lines
    return map(lines) do l
        out = [l[1]]
        for s in 1:(length(l) - 1)
            a, b = l[s], l[s + 1]
            dx, dy = b[1] - a[1], b[2] - a[2]
            L2 = dx * dx + dy * dy
            hits = Tuple{Float64, Tuple{Float64, Float64}}[]
            for p in pts
                L2 > 0 || break
                t = ((p[1] - a[1]) * dx + (p[2] - a[2]) * dy) / L2
                d = hypot(p[1] - a[1] - t * dx, p[2] - a[2] - t * dy)
                d <= tol && hypot(p[1] - a[1], p[2] - a[2]) > tol &&
                    hypot(p[1] - b[1], p[2] - b[2]) > tol && 0 < t < 1 && push!(hits, (t, p))
            end
            append!(out, last.(sort!(hits)))
            push!(out, b)
        end
        out
    end
end

"""
    _canonical_lines(lines) -> Vector{Vector{Tuple{Float64,Float64}}}

`lines` each run from its smaller end (lexicographic) and sorted, so the mesh does
not depend on their order or direction: the points cut along a segment
(`_split_constrained_lines`) are computed from its first end, and points within the
merge tolerance keep the first one added.
"""
_canonical_lines(lines::Vector{Vector{Tuple{Float64, Float64}}}) =
    sort!([l[end] < l[1] ? reverse(l) : l for l in lines])

"""
    _add_constrained_line_geometry!(all_points, lines, boundary_pts) -> Set{Tuple{Int,Int}}

Add interior constrained-line polyline vertices to the mesh point list and
return constrained segment index pairs for `DT.triangulate(...; segments=...)`.

Each entry of `lines` is an **open** polyline `[(x1,y1), (x2,y2), ...]`; segments
connect consecutive vertices only (no wrap-around edge). The returned tuples are `(min(a,b), max(a,b))` index
pairs indexing into `all_points`.

Vertices outside the boundary polygon (and not on its edge) are dropped; the
polyline is simply broken there (the two segments touching a dropped vertex are
omitted). Callers must ensure no other mesh point lies on a segment interior, or
`DT.triangulate` will split the constrained edge at that point.

Constrained vertices outrank generated points (the callers drop those within tol of a
line). A vertex within tol of a point already in `all_points` (a corner, an interior
Node or a patch vertex) maps onto that point.
"""
function _add_constrained_line_geometry!(
    all_points::Vector{Tuple{Float64, Float64}},
    lines::Vector{Vector{Tuple{Float64, Float64}}},
    boundary_pts::Vector{Tuple{Float64, Float64}}
)
    tol = 1e-6
    grid = _merge_grid(all_points, tol)

    segments = Set{Tuple{Int, Int}}()

    for line in lines
        # Resolve each vertex to a point index (add if missing & inside/on boundary).
        # Index 0 is a sentinel for a vertex dropped as outside the domain.
        vertex_indices = Int[]
        for v in line
            k = _within(grid, v, tol)
            if k > 0
                push!(vertex_indices, k)
            elseif _point_in_polygon(v, boundary_pts) ||
                   _is_on_boundary_edge(v, boundary_pts, tol)
                push!(vertex_indices, _push!(grid, v))
            else
                push!(vertex_indices, 0)
            end
        end

        # Constrained segments between consecutive in-domain vertices
        for i in 1:(length(vertex_indices) - 1)
            a, b = vertex_indices[i], vertex_indices[i + 1]
            (a == 0 || b == 0 || a == b) && continue
            push!(segments, (min(a, b), max(a, b)))
        end
    end

    return segments
end

"""
    _drop_boundary_segments(segments, points, loops; tol = 1e-6) -> segments

`segments` (index pairs into `points`) without those that run along the shell boundary:
both ends and the midpoint of every piece between crossings with the `loops` (outline
and holes) within `tol` of a loop edge. Such a segment is already boundary edges: its
end points stay in `points`, and the boundary curve runs through them
([`_curve_through!`](@ref), same `tol`), so the mesh keeps every vertex and the line is
still mesh edges. Passed to the triangulation, it spans boundary vertices that are off
its line by round-off, and refinement threw "set must be non-empty" (register A-267: a
column zone clipped to a slab edge whose outline vertices are 4e-16 m off collinear).
`segments` itself is returned when none runs along the boundary.
"""
function _drop_boundary_segments(segments::Set{Tuple{Int, Int}}, points, loops; tol::Float64 = 1e-6)
    on(p) = any(l -> _is_on_boundary_edge(p, l, tol), loops)
    along((i, j)) = on(points[i]) && on(points[j]) && all(on, _piece_midpoints(points[i], points[j], loops))
    return any(along, segments) ? filter(!along, segments) : segments
end

"""
    _near_constrained_line(pt, lines, tol) -> Bool

True if `pt` lies within `tol` of a vertex or a segment of any polyline in `lines`.
Used to drop auto-generated mesh points: one on a segment would force
`DT.triangulate` to split the constrained edge, and one next to a vertex would
take the vertex's place or leave a sliver beside it.
"""
function _near_constrained_line(
    pt::Tuple{Float64, Float64},
    lines::Vector{Vector{Tuple{Float64, Float64}}},
    tol::Float64
)
    for line in lines
        for v in line
            hypot(pt[1] - v[1], pt[2] - v[2]) < tol && return true
        end
        for i in 1:(length(line) - 1)
            _point_on_segment(pt, line[i], line[i + 1], tol) && return true
        end
    end
    return false
end

"""
    _split_constrained_lines(lines, h) -> Vector{Vector{Tuple{Float64,Float64}}}

Each polyline with every segment cut into equal pieces no longer than `h` (a number, or
the size field's far size at the segment's midpoint when `h` is a function of a point,
0033 D206: a line's spacing follows the region it lies in), so the
mesh (`Shell`'s Ruppert seed; `remesh_region`'s grid, which drops grid points near a
constrained segment) has nodes along the line and not only at its vertices. A segment within 1e-9·h of a whole
number of `h` is not cut again, so a line the caller already sampled at `h` is
returned unchanged.
"""
function _split_constrained_lines(lines::Vector{Vector{Tuple{Float64, Float64}}}, h)
    out = Vector{Tuple{Float64, Float64}}[]
    for line in lines
        isempty(line) && continue
        pts = [line[1]]
        for i in 1:(length(line) - 1)
            a, b = line[i], line[i + 1]
            hs = h isa Real ? h : h(((a[1] + b[1]) / 2, (a[2] + b[2]) / 2))
            m = max(1, ceil(Int, hypot(b[1] - a[1], b[2] - a[2]) / hs - 1e-9))
            for k in 1:(m - 1)
                t = k / m
                push!(pts, (a[1] * (1 - t) + b[1] * t, a[2] * (1 - t) + b[2] * t))
            end
            push!(pts, b)
        end
        push!(out, pts)
    end
    return out
end

"""
    _apply_patches!(shells, patches)

Give each triangle inside a patch that patch's section and id; a triangle inside
nested patches takes the smallest (a column patch inside a drop panel), whatever the
order of `patches` (user decision, 12 Dec 2026, area D, A-65(a): it was the first
listed, so a column listed after its drop panel got the drop panel's section).
Partly overlapping patches throw ([`_check_patch_nesting`](@ref)). A triangle's centroid
decides, which is exact because patch outlines are mesh edges.
"""
function _apply_patches!(shells::Vector{ShellTri3}, patches::Vector{ShellPatch})
    isempty(patches) && return shells
    _check_patch_nesting(patches)
    by_size = sort(patches; by = p -> abs(_polygon_area(p.vertices)))
    for shell in shells
        c = _plan_centroid(shell)
        k = findfirst(p -> _point_in_polygon(c, p.vertices), by_size)
        k === nothing && continue
        patch = by_size[k]
        shell.section = patch.section
        shell.id = patch.id
    end
    return shells
end


"""Side of plan point `p` of the polygon `loops` (an outline, then its holes): 0 on a
loop edge (within `tol`), 1 inside the outline and in no hole, −1 otherwise."""
_plan_side(p, loops, tol) = any(l -> _is_on_boundary_edge(p, l, tol), loops) ? 0 :
    (_point_in_polygon(p, loops[1]) && !any(h -> _point_in_polygon(p, h), loops[2:end])) ? 1 : -1

"""Whether triangle `s` is inside, by `side(p) ∈ (−1, 0, 1)` of its vertices, else of its centroid
when all three are on the outline (0037 D220). Calls `crossing()` (it throws) when one is in, one out."""
function _triangle_inside(s::ShellTri3, side, crossing)
    sides = map(n -> side((n.position[1], n.position[2])), s.nodes)
    any(==(1), sides) && any(==(-1), sides) && crossing()
    return any(==(1), sides) || (all(==(0), sides) && side(_plan_centroid(s)) == 1)
end

"""
    region_triangles(shells, regions::Vector{ShellRegion}) -> Dict{Symbol, Vector{Int}}

For each region family, the region of every triangle: `out[family][e]` is the index
in `regions` of the family's region holding `shells[e]`. Re-runnable after nodes move
or a zone is remeshed. A triangle is classified by its three vertices, not its centroid
(0037 D220): inside when one vertex is strictly inside the region, outside when one is
strictly outside, and by its centroid only when all three are on the region's outline
(then, with no crossing, the centroid is strictly on one side).

Throws an `ArgumentError` naming the region and family unless 0037 D220's four
assertions hold, each to 1e-9 relative (D220) plus the snap allowance below:

1. the region's outline (and holes) is a chain of mesh edges: the mesh edges on it
   total its perimeter. Checked first: it means no outline passes through a triangle,
   which is what makes the vertex classification exact (a triangle with two vertices
   on the outline and one outside can still overlap the region when the outline is
   not a mesh edge);
2. no triangle crosses it (a vertex strictly inside and another strictly outside).
   On a conforming mesh this follows from 1; it guards a non-conforming input;
3. its triangles' area equals its polygon area;
4. its family tiles the mesh: every triangle is in exactly one of the family's regions.

Vertices are matched by coordinates, not by id as D220's text has it (user, 12 Dec 2026,
area D Q1), within the snap tolerance [`_GEOM_RTOL`](@ref) × the mesh's plan diagonal,
the same tolerance by which [`Shell`](@ref) moved region vertices onto the slab outline,
other lines and caller Nodes. So assertions 1 and 3 also allow what that snap can move:
2·tol per outline edge on the perimeter, perimeter × tol on the area. Plan coordinates:
the mesh is a level floor.

A family tiles the *slab*: where the slab has a hole, the family's regions have it too
(as a region hole), or assertion 3 fails.
"""
function region_triangles(shells::AbstractVector{ShellTri3}, regions::Vector{ShellRegion})
    isempty(shells) && throw(ArgumentError("region_triangles: no shells"))
    xy(n) = (n.position[1], n.position[2])
    tol = _mesh_plan_tol(shells)
    # Distinct mesh edges.
    seen = Set{Tuple{UInt, UInt}}()
    edges = Tuple{NTuple{2, Float64}, NTuple{2, Float64}}[]
    for s in shells, (i, j) in ((1, 2), (2, 3), (3, 1))
        k = minmax(objectid(s.nodes[i]), objectid(s.nodes[j]))
        k in seen || (push!(seen, k); push!(edges, (xy(s.nodes[i]), xy(s.nodes[j]))))
    end
    out = Dict{Symbol, Vector{Int}}()
    for (ri, r) in enumerate(regions)
        loops = _region_loops(r)
        name = "region_triangles: region $(r.id) (family $(r.family))"
        on(p) = any(l -> _is_on_boundary_edge(p, l, tol), loops)
        side(p) = _plan_side(p, loops, tol)
        bx = (minimum(first, loops[1]) - tol, maximum(first, loops[1]) + tol)
        by = (minimum(last, loops[1]) - tol, maximum(last, loops[1]) + tol)
        outside_box(p) = !(bx[1] <= p[1] <= bx[2] && by[1] <= p[2] <= by[2])
        perimeter = sum(l -> sum(k -> hypot(l[mod1(k + 1, length(l))][1] - l[k][1], l[mod1(k + 1, length(l))][2] - l[k][2]),
                                 eachindex(l)), loops)
        L = 0.0
        for (a, b) in edges
            (outside_box(a) || outside_box(b)) && continue
            on(a) && on(b) && on(((a[1] + b[1]) / 2, (a[2] + b[2]) / 2)) && (L += hypot(b[1] - a[1], b[2] - a[2]))
        end
        nedges = sum(length, loops)
        abs(L - perimeter) <= 1e-9 * perimeter + 2 * nedges * tol || throw(ArgumentError(
            "$name: mesh edges on its outline total $L m, its outline $perimeter m; the outline is not " *
            "a chain of mesh edges (assertion 1)"))
        fam = get!(() -> zeros(Int, length(shells)), out, r.family)
        A = 0.0
        for (e, s) in enumerate(shells)
            any(n -> outside_box(xy(n)), s.nodes) && all(n -> outside_box(xy(n)) || side(xy(n)) < 0, s.nodes) && continue
            _triangle_inside(s, side, () -> throw(ArgumentError("$name: triangle $e with nodes at " *
                "$([n.position for n in s.nodes]) m crosses the region's outline (assertion 2)"))) || continue
            fam[e] == 0 || throw(ArgumentError(
                "$name: triangle $e is also in region $(regions[fam[e]].id) of the same family; " *
                "a family's regions may not overlap (assertion 4)"))
            fam[e] = ri
            A += abs(_plan_twice_area(s)) / 2
        end
        target = abs(_polygon_area(loops[1])) - sum(h -> abs(_polygon_area(h)), loops[2:end]; init = 0.0)
        abs(A - target) <= 1e-9 * target + perimeter * tol || throw(ArgumentError(
            "$name: its triangles cover $A m², its polygon $target m² (assertion 3)"))
    end
    for (family, fam) in out
        e = findfirst(==(0), fam)
        e === nothing || throw(ArgumentError(
            "region_triangles: family $family does not tile the mesh: triangle $e with nodes at " *
            "$([n.position for n in shells[e].nodes]) m is in none of its regions (assertion 4)"))
    end
    return out
end

"""
    footprint_links(shells, column, outline; id = :footprint, release = :none) -> Vector{RigidLink}

The rigid column footprint (0002 D34 item 3; M2 plan A1): a fully rigid
[`RigidLink`](@ref) from the column Node `column` (master) to every other node of
`shells` inside or on the plan polygon `outline` (m), in the order the nodes first
appear in `shells`. Put them in the model, `append!(model.links, …)`, then
`update!(model; values_only = true)` (proposal 0061); the column's stiffness
is a grounded [`Spring`](@ref) on `column` (4EI/L from the columns above and below is the
caller's).

A column resize (A-190): after the footprint zone's nodes move to the new outline, call
`footprint_links` again for the new outline and replace the column's links in
`model.links` with them, then `update!`. Order: zone move, re-link, `update!`. A factor
from before the re-link refuses until `refactor!`, which reads the new links. What Asap
cannot know: links from the first build left in place leave the nodes the column grew over
untied, a softer support and lower face moments, with no error. A change of the spring alone (the same outline) is a value change on the same
factor pattern (`update!(model; values_only = true)` then `refactor!`, or `changed_solve`).

`outline` must be on mesh edges (a `ShellPatch` or `ShellRegion` outline given to
[`Shell`](@ref) is). Throws `ArgumentError`, naming the footprint, when `column` is not a
node of `shells` or not inside `outline`, when a triangle crosses the outline, and when
the triangles inside do not cover the polygon's area (to 1e-9 relative plus perimeter ×
tol), so a footprint the mesh does not conform to is refused, never approximated. A node
is on the outline within the mesh's snap tolerance (`_GEOM_RTOL` × the mesh's plan
diagonal, as [`region_triangles`](@ref)). Plan coordinates: the mesh is a level floor.

`release` picks the DOFs each link ties (proposal 0120 D-0120-2):
- `:none` (default): all six, the fully rigid footprint above.
- `:in_plane`: only the out-of-plane block, u_z, θ_x and θ_y (`RigidLink` `release =
  (true, true, false, false, false, true)`). **It requires a diaphragm**: the in-plane block
  (u_x, u_y, θ_z) of the column node and of every footprint node must be tied to one master
  by other links ([`diaphragm_links`](@ref)). `process!` refuses the model otherwise, naming
  the link, since the shells' membrane and drilling stiffness would hold the footprint
  in-plane and it would be flexible in sway and twist with no error. With
  every offset r = x_slave − x_column in the column's plane (r_z = 0), `u_B = u_A + θ_A × r`
  splits into the two blocks with no coupling (`rigid_link_transformation`), so this link
  plus a rigid diaphragm link on the column node and on every footprint node gives exactly
  the six-DOF footprint, without a chained link (a master DOF that is a tied slave). Where
  some r_z ≠ 0 the blocks couple (u_x takes θ_y·r_z, u_y takes −θ_x·r_z), so `:in_plane`
  is refused, `ArgumentError` naming the footprint and the node: |r_z| above 1e-12 times
  the mesh's plan diagonal. Any other `release` is refused by name.
"""
function footprint_links(shells::AbstractVector{ShellTri3}, column::Node, outline::Vector{NTuple{2, Float64}};
                         id::Symbol = :footprint, release::Symbol = :none)
    name = "footprint_links ($id at $(column.position) m)"
    rel = release === :none ? (false, false, false, false, false, false) :
          release === :in_plane ? (true, true, false, false, false, true) :
          throw(ArgumentError("$name: release = :$release; it is :none (all six DOFs tied) or :in_plane (u_z, θ_x, θ_y tied)"))
    isempty(shells) && throw(ArgumentError("$name: no shells"))
    x0, y0 = minimum(first, outline), minimum(last, outline)
    _check_polygon([(p[1] - x0, p[2] - y0) for p in outline], name)
    tol = _mesh_plan_tol(shells)
    side(p) = _plan_side(p, (outline,), tol)
    any(s -> any(n -> n === column, s.nodes), shells) || throw(ArgumentError(
        "$name: the column Node is not a node of the shells"))
    side((column.position[1], column.position[2])) == 1 || throw(ArgumentError("$name: the column Node is not inside the outline $outline m"))
    tied = Node[]
    seen = Base.IdSet{Node}((column,))
    A = 0.0
    for (e, s) in enumerate(shells)
        _triangle_inside(s, side, () -> throw(ArgumentError("$name: triangle $e with nodes at " *
            "$([n.position for n in s.nodes]) m crosses the outline; mesh the footprint outline as a " *
            "patch or region outline"))) || continue
        A += abs(_plan_twice_area(s)) / 2
        for n in s.nodes
            n in seen || (push!(seen, n); push!(tied, n))
        end
    end
    perimeter = sum(k -> hypot(outline[mod1(k + 1, length(outline))][1] - outline[k][1],
                               outline[mod1(k + 1, length(outline))][2] - outline[k][2]), eachindex(outline))
    target = abs(_polygon_area(outline))
    abs(A - target) <= 1e-9 * target + perimeter * tol || throw(ArgumentError(
        "$name: the triangles inside cover $A m², the outline $target m²; the outline is not on mesh edges"))
    if release === :in_plane
        rztol = 1e-12 * (tol / _GEOM_RTOL)                      # 1e-12 × the mesh's plan diagonal
        for n in tied
            rz = n.position[3] - column.position[3]
            abs(rz) <= rztol || throw(ArgumentError(
                "$name: release = :in_plane needs every footprint node in the column's plane, but the node at " *
                "$(n.position) m is $rz m off it (r_z ≠ 0 couples the in-plane and out-of-plane blocks)"))
        end
    end
    return [RigidLink(column, n; release = rel, id) for n in tied]
end
