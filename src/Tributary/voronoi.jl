# Voronoi Vertex Tributary Computation
#
# Computes tributary areas for vertices (column locations): each column's
# tributary is the set of floor points closer to it than to any other column,
# i.e. its Voronoi cell intersected with the floor.

import DelaunayTriangulation as DT
import Meshes
using Unitful: ustrip, @u_str

"""
    VertexTributary

Tributary area result for a single vertex (column location).

# Fields
- `vertex_idx::Int`: Index of the vertex in the source geometry
- `polygon::Vector{NTuple{2, Float64}}`: Tributary polygon vertices (CCW, meters)
- `area::Float64`: Tributary area in m²
- `position::Symbol`: where the column sits on the floor, within the
  on-boundary tolerance (`1e-9 ×` the floor's bounding-box size): `:corner` at a floor
  vertex where the boundary turns (convex or re-entrant; a vertex where the
  boundary runs straight on is not a corner), `:edge` elsewhere on the
  boundary, `:interior` strictly inside. A re-entrant corner is `:corner`;
  a reader that treats it differently must test the turn itself.
"""
struct VertexTributary
    vertex_idx::Int
    polygon::Vector{NTuple{2, Float64}}
    area::Float64
    position::Symbol
end

"""
    compute_voronoi_tributaries(vertices; floor_boundary=nothing) -> Vector{VertexTributary}

Voronoi tributary of each column: the floor points closer to that column than
to any other column (the column's Voronoi cell ∩ floor).

Each tributary is computed directly as the floor polygon clipped by the
half-planes `{x : |x - pᵢ| ≤ |x - pⱼ|}` for every other column `j`. Clipping a
polygon by a half-plane (Sutherland-Hodgman, one line) is exact for any simple
polygon, convex or not: the output loop has the input's winding number inside
the half-plane and zero outside, so its shoelace area is the area of the
intersection. The cells of all columns tile the plane, so the tributary areas
sum to the floor area up to round-off. No Delaunay triangulation is needed, so
two columns or a collinear row of columns are handled like any other set.

When a cell meets the floor in several pieces (a concave floor), `polygon` is
one loop that joins the pieces by zero-width edges along the cell boundary;
its area is still exact.

# Arguments
- `vertices`: Column positions (m) as a Vector of NTuple{2, Float64}
- `floor_boundary`: Floor polygon vertices (Vector of tuples, or a Meshes
  geometry), either orientation, convex or not. If omitted, the floor is the
  convex hull of the columns (so every column is on or inside it); this needs
  at least 3 non-collinear columns.

# Errors (`ArgumentError`, naming the entity)
- a degenerate floor boundary (non-finite, < 3 distinct vertices, zero area,
  or self-intersecting: edges that cross, touch or overlap),
  or, without `floor_boundary`, fewer than 3 non-collinear columns;
- a column outside the floor: no slab connects it to this floor, so giving it
  the floor points nearest to it would move load onto a column that cannot
  carry it. Columns on the boundary (within `1e-9 ×` the floor's
  bounding-box size) are edge or corner columns and get their correct cell;
- two columns closer than that tolerance (their bisector is undefined).

# Returns
Vector of `VertexTributary` in the same order as input vertices.
"""
function compute_voronoi_tributaries(
    vertices::Vector{NTuple{2, Float64}};
    floor_boundary = nothing
)
    isempty(vertices) && return VertexTributary[]
    n = length(vertices)

    for (i, p) in enumerate(vertices)
        all(isfinite, p) ||
            throw(ArgumentError("column $i has a non-finite coordinate: $p"))
    end

    # Work in a local frame with its origin at the floor's bounding-box
    # minimum, so every tolerance and shoelace sum scales with the floor's own
    # size, not with how far the floor sits from the global origin.
    raw, what = if isnothing(floor_boundary)
        (n >= 3 ? vertices[DT.get_vertices(DT.convex_hull(vertices))[1:end-1]] : vertices,
         "convex hull of the columns (no floor_boundary given)")
    else
        (_extract_boundary_points(floor_boundary), "floor boundary")
    end
    all(v -> isfinite(v[1]) && isfinite(v[2]), raw) ||
        throw(ArgumentError("$what has a non-finite vertex coordinate: $raw"))
    o = (minimum(first, raw), minimum(last, raw))
    shift(v) = (v[1] - o[1], v[2] - o[2])
    unshift(v) = (v[1] + o[1], v[2] + o[2])
    floor = _ensure_ccw(_check_polygon(map(shift, raw), what))
    cols = map(shift, vertices)

    tol = 1e-9 * _coordinate_extent(floor)
    for (i, p) in enumerate(cols)
        _on_polygon_boundary(p, floor, tol) || _point_in_polygon(p, floor) ||
            throw(ArgumentError("column $i at $(vertices[i]) lies outside the floor boundary"))
    end
    for i in 1:n, j in (i + 1):n
        hypot(cols[j][1] - cols[i][1], cols[j][2] - cols[i][2]) > tol ||
            throw(ArgumentError("columns $i and $j coincide (at $(vertices[i]) and " *
                                "$(vertices[j])); their tributaries are undefined"))
    end

    tributaries = Vector{VertexTributary}(undef, n)
    for i in 1:n
        cell = _voronoi_cell_in_polygon(cols, i, floor)
        poly_verts = map(unshift, _drop_repeated_vertices(cell, tol))
        area = abs(_polygon_area(cell))
        tributaries[i] = VertexTributary(i, poly_verts, area, _column_position(cols[i], floor, tol))
    end
    return tributaries
end

"""
    _voronoi_cell_in_polygon(sites, i, poly) -> Vector{NTuple{2,Float64}}

`poly` clipped to the Voronoi cell of `sites[i]`: successive half-plane clips
against every other site, nearest first. A site `j` with
`|pⱼ - pᵢ| ≥ 2R`, where `R` is the largest distance from `pᵢ` to a vertex of
the current loop, cannot cut it (every loop point is within `R` of `pᵢ`, and a
point cut off by `j` would need `|pⱼ - pᵢ| < 2|x - pᵢ|`), nor can any farther
site, so the loop stops there. This pruning is exact.
"""
function _voronoi_cell_in_polygon(sites::Vector{NTuple{2,Float64}}, i::Int,
                                  poly::Vector{NTuple{2,Float64}})
    pᵢ = sites[i]
    dist(q) = hypot(q[1] - pᵢ[1], q[2] - pᵢ[2])
    others = sort!([j for j in eachindex(sites) if j != i]; by = j -> dist(sites[j]))
    cell = poly
    for j in others
        isempty(cell) && break
        dist(sites[j]) >= 2 * maximum(dist, cell) && break
        cell = _clip_halfplane_closer(cell, pᵢ, sites[j])
    end
    return cell
end

"""
    _clip_halfplane_closer(poly, p, q) -> Vector{NTuple{2,Float64}}

Sutherland-Hodgman clip of the closed loop `poly` to the half-plane of points
at least as close to `p` as to `q`: `s(x) = (x - m)·(q - p) ≤ 0`, `m` the
midpoint. Valid for non-convex loops (see `compute_voronoi_tributaries`).
"""
function _clip_halfplane_closer(poly::Vector{NTuple{2,Float64}},
                                p::NTuple{2,Float64}, q::NTuple{2,Float64})
    mx, my = (p[1] + q[1]) / 2, (p[2] + q[2]) / 2
    dx, dy = q[1] - p[1], q[2] - p[2]
    s(x) = (x[1] - mx) * dx + (x[2] - my) * dy
    out = NTuple{2,Float64}[]
    m = length(poly)
    for k in 1:m
        a, b = poly[k], poly[mod1(k + 1, m)]
        sa, sb = s(a), s(b)
        sa <= 0 && push!(out, a)
        if (sa <= 0) != (sb <= 0)
            t = sa / (sa - sb)  # signs differ, so sa ≠ sb
            push!(out, (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])))
        end
    end
    return out
end

"""
    _check_polygon(verts, what) -> Vector{NTuple{2,Float64}}

Refuse a polygon that would make every area derived from it meaningless:
`ArgumentError` naming `what` for non-finite coordinates, fewer than 3
distinct vertices, zero enclosed area (collinear or self-cancelling), or a
self-intersecting loop. Returns the loop with consecutive repeated vertices
(e.g. a closing copy of the first vertex) removed.

Self-intersection is an O(m²) test over edge pairs with tolerance
`1e-9 × extent`: non-adjacent edges may not cross or touch; adjacent edges
share their common endpoint and may not overlap (fold back on each other).
A shoelace area of a self-crossing loop is a signed sum, not the floor area.
"""
function _check_polygon(verts::Vector{NTuple{2, Float64}}, what::AbstractString)
    all(v -> isfinite(v[1]) && isfinite(v[2]), verts) ||
        throw(ArgumentError("$what has a non-finite vertex coordinate: $verts"))
    n_distinct = length(unique(verts))
    n_distinct >= 3 ||
        throw(ArgumentError("$what has $n_distinct distinct vertices; a polygon needs at least 3: $verts"))
    # `extent` is the bounding-box size. Shoelace round-off is
    # ~ n·eps·X² with X the largest |coordinate|; the caller passes the loop in
    # a local frame (origin at its bounding-box minimum) so X = extent, giving
    # ≈ 1e-14·extent² for n ≤ 100. 1e-12·extent² is above that and far below
    # any real slab or cell.
    extent = max(maximum(first, verts) - minimum(first, verts),
                 maximum(last, verts) - minimum(last, verts))
    abs(_polygon_area(verts)) > 1e-12 * extent^2 ||
        throw(ArgumentError("$what encloses zero area (collinear or self-cancelling vertices): $verts"))
    tol = 1e-9 * extent
    loop = _drop_repeated_vertices(verts, tol)
    m = length(loop)
    edge(k) = (loop[k], loop[mod1(k + 1, m)])
    orient(a, b, c) = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
    for k in 1:m, l in (k + 1):m
        (a, b), (c, d) = edge(k), edge(l)
        bad = if l == k + 1              # share b == c
            _point_segment_distance(a, c, d) <= tol || _point_segment_distance(d, a, b) <= tol
        elseif k == 1 && l == m          # share a == d
            _point_segment_distance(b, c, d) <= tol || _point_segment_distance(c, a, b) <= tol
        else
            (orient(a, b, c) * orient(a, b, d) < 0 && orient(c, d, a) * orient(c, d, b) < 0) ||
            _point_segment_distance(a, c, d) <= tol || _point_segment_distance(b, c, d) <= tol ||
            _point_segment_distance(c, a, b) <= tol || _point_segment_distance(d, a, b) <= tol
        end
        bad && throw(ArgumentError("$what is self-intersecting: edge $k ($a → $b) and " *
                                   "edge $l ($c → $d) cross, touch or overlap"))
    end
    return loop
end

"""
Largest absolute coordinate over all given point sets. Applied to a floor in
its local frame (origin at its bounding-box minimum) this is the floor's own
bounding-box size, which sets the round-off scale.
"""
_coordinate_extent(sets...) =
    maximum(maximum(v -> max(abs(v[1]), abs(v[2])), pts) for pts in sets)

"""Distance from `p` to the segment `a`–`b`."""
function _point_segment_distance(p::NTuple{2,Float64}, a::NTuple{2,Float64}, b::NTuple{2,Float64})
    ex, ey = b[1] - a[1], b[2] - a[2]
    len2 = ex^2 + ey^2
    t = len2 == 0 ? 0.0 : clamp(((p[1] - a[1]) * ex + (p[2] - a[2]) * ey) / len2, 0.0, 1.0)
    return hypot(p[1] - (a[1] + t * ex), p[2] - (a[2] + t * ey))
end

"""True when `p` is within `tol` of an edge of the closed loop `poly`."""
function _on_polygon_boundary(p::NTuple{2,Float64}, poly::Vector{NTuple{2,Float64}}, tol::Float64)
    m = length(poly)
    return any(k -> _point_segment_distance(p, poly[k], poly[mod1(k + 1, m)]) <= tol, 1:m)
end

"""
`:corner`, `:edge` or `:interior` for a column at `p` on the floor loop
`poly` (see `VertexTributary`). A vertex counts as a corner only where the
boundary turns: its distance to the line through its neighbours exceeds `tol`.
"""
function _column_position(p::NTuple{2,Float64}, poly::Vector{NTuple{2,Float64}}, tol::Float64)
    m = length(poly)
    for k in 1:m
        u, v, w = poly[mod1(k - 1, m)], poly[k], poly[mod1(k + 1, m)]
        hypot(p[1] - v[1], p[2] - v[2]) <= tol || continue
        ex, ey = w[1] - u[1], w[2] - u[2]
        turn = abs(ex * (v[2] - u[2]) - ey * (v[1] - u[1])) / hypot(ex, ey)
        turn > tol && return :corner
    end
    return _on_polygon_boundary(p, poly, tol) ? :edge : :interior
end

"""Drop consecutive vertices (cyclically) within `tol` of each other."""
function _drop_repeated_vertices(poly::Vector{NTuple{2,Float64}}, tol::Float64)
    near(a, b) = hypot(a[1] - b[1], a[2] - b[2]) <= tol
    out = NTuple{2,Float64}[]
    for v in poly
        (isempty(out) || !near(out[end], v)) && push!(out, v)
    end
    while length(out) > 1 && near(out[end], out[1])
        pop!(out)
    end
    return out
end

"""
    _extract_boundary_points(boundary) -> Vector{NTuple{2,Float64}}

The floor's single outer ring as (x, y) tuples in meters. Accepted: a vector
of tuples, a `Meshes.Ring`, or a `Meshes.Polygon` with exactly one ring
(`Ngon`, `PolyArea`/`Pgon` without holes; the same types in Meshes 0.57 and
0.60). A polygon with holes is refused: its rings cannot be merged into one
loop without changing the area, and the tributary clip handles one loop.
Any other type is refused. Both errors are `ArgumentError`s naming the type.
"""
function _extract_boundary_points(boundary)
    boundary isa Vector{NTuple{2, Float64}} && return boundary
    boundary isa Vector{<:Tuple} && return [(Float64(p[1]), Float64(p[2])) for p in boundary]
    ring = if boundary isa Meshes.Ring
        boundary
    elseif boundary isa Meshes.Polygon
        rs = Meshes.rings(boundary)
        length(rs) == 1 ||
            throw(ArgumentError("floor boundary $(nameof(typeof(boundary))) has $(length(rs) - 1) " *
                                "inner ring(s) (holes); only a single-ring floor is supported"))
        only(rs)
    else
        throw(ArgumentError("floor boundary of type $(typeof(boundary)) is not supported; pass a " *
                            "vector of (x, y) tuples, a Meshes.Ring or a single-ring Meshes.Polygon"))
    end
    return [(_to_float_meters(Meshes.coords(v).x), _to_float_meters(Meshes.coords(v).y))
            for v in Meshes.vertices(ring)]
end

"""Convert coordinate to Float64 meters."""
function _to_float_meters(x)
    if x isa Unitful.Quantity
        return Float64(ustrip(u"m", x))
    else
        return Float64(x)
    end
end
