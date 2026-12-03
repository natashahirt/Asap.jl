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
- `area::Float64`: Tributary area in m²: the sum of the tributary's pieces,
  which tile the floor (areas conserve to round-off). Where pieces are merged
  into `polygon`, vertices closer than the on-boundary tolerance
  `tol = 1e-9 ×` the floor's bounding-box size are joined, each moving at
  most `tol`, so
  `polygon` lies within `tol` of the pieces' union and its enclosed area
  differs from `area` by at most `tol ×` its perimeter.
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

Geodesic Voronoi tributary of each column: the floor points whose shortest
path *within the slab* (the floor polygon) leads to that column rather than to
any other column. On a concave floor (L, U, C) the slab path bends around
re-entrant (reflex) corners, so a column never collects floor across a void.

# Method
The geodesic distance from the nearest column is `d(x) = min_s W_s + |x − s|`
over the sources `s` visible from `x`: every column (`W = 0`) and every reflex
floor vertex `v`, with `W_v` its geodesic distance from its nearest column
(multi-source Dijkstra over the visibility graph; `v` then belongs to that
column). A reflex source can be the last bend of a shortest path only inside
its shadow wedge (between the extension of the incoming path and the floor
edge at `v`), so it is used only there. Each tributary is the set of points
where one of its column's sources attains `d`.

The floor is cut into convex pieces in which the set of usable sources is
fixed: a convex decomposition at the reflex vertices, then every visibility
window (the extension of a source–reflex-vertex sightline past the vertex).
In each piece the cells are the lower envelope of the sources, computed by
Sutherland–Hodgman clipping with `ψ_s(x) = d_s(x)² − |x|²`, which is linear in
`x` for a column, so two columns are separated by their straight bisector as
before. For a reflex source the norm `|x − v|` is replaced in each sector of a
fan of rays from `v` by the polygonal gauge that is exact on the sector's two
rays and linear between them (`≥ |x − v|`), one continuous function over the
whole wedge. A piece is cut by a fan ray only where the cut matters: where
sources of more than one column can still be nearest (pruned exactly, see
`_candidates`) and the gauge of one of them is not yet linear. Every piece is
then partitioned exactly by linear inequalities, so the tributary areas sum
to the floor area up to round-off.

Where a path bends, the boundary between two columns is a hyperbola branch.
With the gauge its vertices on the fan rays are exact and it runs straight
between them. The fan is refined (rays added where a boundary segment fails
its check) until every boundary segment involving a reflex source passes:
at five points along the segment (both ends, quarters, middle) the exact
curve crosses the segment's normal within `δ/2`, `δ = 1e-6 ×` the floor's
bounding-box size. This is a sampled check, not a proven bound: between the
sample points the deviation is not bounded by the method. A floor without
reflex vertices takes the plain path (one piece, no fan, no check), which is
exactly the straight-line half-plane clipping of the plain Voronoi cell.

`polygon` is the union of the column's pieces: one simple counter-clockwise
loop containing the column (each is checked with `_check_polygon`), within
`tol` of the pieces (see `VertexTributary`). `area` is the sum of the piece
areas.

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
- two columns closer than that tolerance (their bisector is undefined);
- a tributary that does not come out as one simple loop around its column, or
  a boundary that does not pass its check within `_GEO_MAX_PASSES` refinement
  passes and `_GEO_MAX_RAYS` added fan rays (internal failures, reported
  loudly naming the column).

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

    pieces = _geodesic_voronoi_pieces(cols, floor, tol)
    tributaries = Vector{VertexTributary}(undef, n)
    for i in 1:n
        label = lazy"tributary of column $i at $(vertices[i])"
        isempty(pieces[i]) && throw(ArgumentError("$label has no floor area"))
        loop, area = if length(pieces[i]) == 1
            cell = only(pieces[i])
            (_drop_repeated_vertices(cell, tol), abs(_polygon_area(cell)))
        else
            (_merge_pieces(pieces[i], label, tol), sum(p -> abs(_polygon_area(p)), pieces[i]))
        end
        _check_polygon(loop, label)
        (_point_in_polygon(cols[i], loop) || _on_polygon_boundary(cols[i], loop, tol)) ||
            throw(ArgumentError("$label does not contain its column"))
        tributaries[i] = VertexTributary(i, map(unshift, loop), area, _column_position(cols[i], floor, tol))
    end
    return tributaries
end

# =============================================================================
# Geodesic Voronoi cells
# =============================================================================
#
# All geometry below works in the floor's local frame (see
# `compute_voronoi_tributaries`), in meters. `tol = 1e-9 × extent` is the
# on-boundary / coincidence tolerance; `δ = _GEO_REL_TOL × extent` is the
# tolerance on curved (bent-path) cell boundaries.

"""Boundary tolerance for bent-path (hyperbolic) cell boundaries, × floor extent."""
const _GEO_REL_TOL = 1e-6
"""Refinement passes allowed before a boundary that misses `δ` is reported."""
const _GEO_MAX_PASSES = 40
"""Fan rays allowed in all, beyond the initial fans, before refinement is reported as failing."""
const _GEO_MAX_RAYS = 20_000

const _Pt = NTuple{2, Float64}

@inline _vsub(a::_Pt, b::_Pt) = (a[1] - b[1], a[2] - b[2])
@inline _vdot(a::_Pt, b::_Pt) = a[1] * b[1] + a[2] * b[2]
@inline _vcross(a::_Pt, b::_Pt) = a[1] * b[2] - a[2] * b[1]
@inline _vlen(a::_Pt) = hypot(a[1], a[2])

"""
    _GeoSources

Sources of the geodesic distance to the nearest column,
`d(x) = min_s W[s] + |x − pos[s]|` over the sources visible from `x`:
the columns `1:ncol` (`W = 0`, `owner = ` itself) followed by the reflex floor
vertices that bend a shortest path, each with `W` its geodesic distance from
its nearest column `owner`. A reflex source is used only in its shadow wedge:
the directions `rotate(d, σφ)` for `φ ∈ [0, φmax]` (`d` the direction of the
incoming path, `σ = ±1`, `φmax < π`).
"""
struct _GeoSources
    ncol::Int
    pos::Vector{_Pt}
    W::Vector{Float64}
    owner::Vector{Int}
    d::Vector{_Pt}
    σ::Vector{Float64}
    φmax::Vector{Float64}
end

"""Whether source `s` is a reflex floor vertex (not a column)."""
@inline _isreflex(S::_GeoSources, s::Int) = s > S.ncol

"""Unit direction of the ray at wedge angle `φ` of reflex source `s`."""
function _ray_dir(S::_GeoSources, s::Int, φ::Float64)
    d = S.d[s]; c = cos(φ); sn = S.σ[s] * sin(φ)
    return (c * d[1] - sn * d[2], c * d[2] + sn * d[1])
end

"""Wedge angle of the point `x` as seen from reflex source `s` (0 along `d`)."""
function _local_angle(S::_GeoSources, s::Int, x::_Pt)
    y = _vsub(x, S.pos[s]); d = S.d[s]
    return atan(S.σ[s] * _vcross(d, y), _vdot(d, y))
end

"""
Indices of the reflex vertices of the counter-clockwise loop `poly`: the
vertex lies inside the chord between its neighbours by more than `tol`.
"""
function _reflex_vertex_indices(poly::Vector{_Pt}, tol::Float64)
    m = length(poly)
    out = Int[]
    for k in 1:m
        a, v, b = poly[mod1(k - 1, m)], poly[k], poly[mod1(k + 1, m)]
        e = _vsub(b, a)
        _vcross(e, _vsub(v, a)) > tol * _vlen(e) && push!(out, k)
    end
    return out
end

"""
    _ray_exit(v, u, poly, tol, tmax = Inf) -> Float64

Length of the part of the ray `v + t·u` (`u` unit, `v` on or in `poly`) that
stays in the closed floor before first leaving it, or a value `≥ tmax` once it
has stayed in that far. The ray is cut where it crosses an edge
(`ray_segment_intersection`) and at every floor vertex within `tol` of it; each
piece between cuts then crosses no edge and has no vertex on it, so it is
wholly inside, on the boundary or outside, which its midpoint decides. A ray
that grazes a vertex or runs along an edge stays in.
"""
function _ray_exit(v::_Pt, u::_Pt, poly::Vector{_Pt}, tol::Float64, tmax::Float64 = Inf)
    m = length(poly)
    ts = Float64[]
    for k in 1:m
        a, b = poly[k], poly[mod1(k + 1, m)]
        ta = _vdot(_vsub(a, v), u)
        abs(_vcross(u, _vsub(a, v))) <= tol && ta > tol && push!(ts, ta)
        t = ray_segment_intersection(v, u, a, b)
        t === nothing || t <= tol || push!(ts, t)
    end
    sort!(ts)
    prev = 0.0
    for t in ts
        prev >= tmax && break
        t - prev <= tol && continue
        tm = (prev + t) / 2
        x = (v[1] + tm * u[1], v[2] + tm * u[2])
        (_point_in_polygon(x, poly) || _on_polygon_boundary(x, poly, tol)) || return prev
        prev = t
    end
    return prev
end

"""
    _segment_in_polygon(p, q, poly, tol) -> Bool

Whether the segment `p`–`q` (`p` on or in `poly`) lies in the closed polygon
`poly` (the slab connects its ends in a straight line): the ray from `p`
towards `q` stays in the floor to within `tol` of `q` (`_ray_exit`).
"""
function _segment_in_polygon(p::_Pt, q::_Pt, poly::Vector{_Pt}, tol::Float64)
    pq = _vsub(q, p); len = _vlen(pq)
    len <= tol && return true
    return _ray_exit(p, (pq[1] / len, pq[2] / len), poly, tol, len) >= len - tol
end

"""
    _shadow_wedge(p, k, poly, tol) -> (ok, d, σ, φmax)

Whether the sightline from `p` through floor vertex `k` (reflex) continues
into the floor past it, hiding a shadow behind the vertex. `d` is the unit
sightline direction; the shadow wedge at the vertex runs from `d`, rotating
by `σ = ±1` (towards the side of both neighbouring edges), to the nearer
neighbouring edge at angle `φmax < π`. Not ok when the neighbours lie on
opposite sides (the sightline enters the void at the vertex) or a neighbour
lies on the sightline ahead (the boundary runs on along it: no shadow). A
neighbour on the sightline behind the vertex (`p` looks along that edge) is
ignored.
"""
function _shadow_wedge(p::_Pt, k::Int, poly::Vector{_Pt}, tol::Float64)
    m = length(poly); v = poly[k]
    dv = _vsub(v, p); ld = _vlen(dv)
    ld <= tol && return (false, dv, 0.0, 0.0)
    d = (dv[1] / ld, dv[2] / ld)
    σ = 0.0; φmax = Inf
    for w in (poly[mod1(k - 1, m)], poly[mod1(k + 1, m)])
        e = _vsub(w, v); le = _vlen(e)
        off = _vcross(d, e)                   # signed distance of w from the sightline
        if abs(off) <= tol
            _vdot(d, e) > 0 && return (false, d, 0.0, 0.0)
            continue
        end
        s = sign(off)
        (σ == 0 || σ == s) || return (false, d, 0.0, 0.0)
        σ = s
        φmax = min(φmax, atan(σ * off / le, _vdot(d, e) / le))
    end
    σ == 0 && return (false, d, 0.0, 0.0)
    return (true, d, σ, φmax)
end

"""
    _geodesic_sources(cols, floor, R, tol) -> _GeoSources

Columns, then the reflex vertices `floor[R]` with their geodesic distance
`W` from the nearest column: multi-source Dijkstra over the visibility graph
(column → vertex and vertex → vertex sightlines). Ties keep the lower column
or vertex index. A vertex holding a column is that column (`W = 0`, no extra
source); a vertex whose incoming sightline has no shadow behind it never ends
a shortest path's last bend and is not a source.
"""
function _geodesic_sources(cols::Vector{_Pt}, floor::Vector{_Pt}, R::Vector{Int}, tol::Float64)
    n = length(cols); nr = length(R)
    W = fill(Inf, nr); own = zeros(Int, nr); pred = fill((NaN, NaN), nr); at = zeros(Int, nr)
    for (r, k) in enumerate(R)
        v = floor[k]
        for i in 1:n
            if _vlen(_vsub(cols[i], v)) <= tol
                at[r] = i; W[r] = 0.0; own[r] = i
                break
            end
        end
        at[r] > 0 && continue
        for i in 1:n
            dd = _vlen(_vsub(v, cols[i]))
            if dd < W[r] && _segment_in_polygon(cols[i], v, floor, tol)
                W[r] = dd; own[r] = i; pred[r] = cols[i]
            end
        end
    end
    vis = [r != q && _segment_in_polygon(floor[R[r]], floor[R[q]], floor, tol) for r in 1:nr, q in 1:nr]
    done = falses(nr)
    for _ in 1:nr
        r = 0
        for q in 1:nr
            !done[q] && (r == 0 || W[q] < W[r]) && (r = q)
        end
        (r == 0 || !isfinite(W[r])) && break
        done[r] = true
        for q in 1:nr
            (done[q] || !vis[r, q]) && continue
            w = W[r] + _vlen(_vsub(floor[R[q]], floor[R[r]]))
            if w < W[q]
                W[q] = w; own[q] = own[r]; pred[q] = floor[R[r]]
            end
        end
    end
    pos = copy(cols); Ws = zeros(n); owner = collect(1:n)
    ds = fill((0.0, 0.0), n); σs = zeros(n); φs = zeros(n)
    for r in 1:nr
        isfinite(W[r]) ||
            throw(ArgumentError("floor vertex $(floor[R[r]]) (local frame) is reached by no column"))
        at[r] > 0 && continue
        ok, d, σ, φmax = _shadow_wedge(pred[r], R[r], floor, tol)
        ok || continue
        push!(pos, floor[R[r]]); push!(Ws, W[r]); push!(owner, own[r])
        push!(ds, d); push!(σs, σ); push!(φs, φmax)
    end
    return _GeoSources(n, pos, Ws, owner, ds, σs, φs)
end

"""
Visibility windows `(v, u, len)`: for every source `p` and reflex vertex `v`
it sees with a shadow behind (`_shadow_wedge`), the segment from `v` along
the sightline direction `u` to where it leaves the floor. These segments, with
the floor edges, bound every source's visible region.
"""
function _visibility_windows(src::_GeoSources, floor::Vector{_Pt}, R::Vector{Int}, tol::Float64)
    wins = Tuple{_Pt, _Pt, Float64}[]
    for p in src.pos, k in R
        v = floor[k]
        _vlen(_vsub(v, p)) <= tol && continue
        ok, d, _, _ = _shadow_wedge(p, k, floor, tol)
        (ok && _segment_in_polygon(p, v, floor, tol)) || continue
        any(w -> w[1] == v && abs(_vcross(w[2], d)) <= 1e-15 && _vdot(w[2], d) > 0, wins) && continue
        len = _ray_exit(v, d, floor, tol)
        len > tol && push!(wins, (v, d, len))
    end
    return wins
end

"""Cyclic sub-loop `P[i], P[i+1], …, P[j]`."""
_loop_between(P::Vector{_Pt}, i::Int, j::Int) = i <= j ? P[i:j] : [P[i:end]; P[1:j]]

"""
    _convex_decomposition(poly, tol) -> Vector{Vector{_Pt}}

Convex counter-clockwise pieces tiling `poly`: repeatedly cut a polygon from
a reflex vertex along its interior-angle bisector to the first boundary point
the ray meets (`ray_segment_intersection`). The cut halves the reflex angle,
so each cut removes one reflex vertex and adds none.
"""
function _convex_decomposition(poly::Vector{_Pt}, tol::Float64)
    out = Vector{Vector{_Pt}}()
    stack = [poly]
    while !isempty(stack)
        P = pop!(stack)
        rv = _reflex_vertex_indices(P, tol)
        if isempty(rv)
            push!(out, P)
            continue
        end
        m = length(P); k = rv[1]; v = P[k]
        e1 = _vsub(P[mod1(k - 1, m)], v); e2 = _vsub(P[mod1(k + 1, m)], v)
        l1 = _vlen(e1); l2 = _vlen(e2)
        u = (-(e1[1] / l1 + e2[1] / l2), -(e1[2] / l1 + e2[2] / l2))
        u = (u[1] / _vlen(u), u[2] / _vlen(u))
        best = Inf; bj = 0
        for j in 1:m
            (j == k || mod1(j + 1, m) == k) && continue
            t = ray_segment_intersection(v, u, P[j], P[mod1(j + 1, m)])
            if t !== nothing && t > tol && t < best
                best = t; bj = j
            end
        end
        bj == 0 && throw(ArgumentError("floor boundary: no chord from reflex vertex $v (local frame)"))
        H = (v[1] + best * u[1], v[2] + best * u[2])
        a, b = P[bj], P[mod1(bj + 1, m)]
        ab = _vsub(b, a); τ = _vdot(_vsub(H, a), ab) / _vdot(ab, ab)
        h = if τ <= 0 || _vlen(_vsub(H, a)) <= tol
            bj
        elseif τ >= 1 || _vlen(_vsub(H, b)) <= tol
            mod1(bj + 1, m)
        else
            P = [P[1:bj]; [H]; P[(bj + 1):end]]
            k > bj && (k += 1)
            bj + 1
        end
        push!(stack, _loop_between(P, k, h), _loop_between(P, h, k))
    end
    return out
end

"""
    _split_by_line(P, v, u, tol) -> nothing | (left, right, tlo, thi)

Cut the convex loop `P` by the line through `v` with unit direction `u`.
Vertices within `tol` of the line count as on it and go to both halves; the
crossing points are computed once and shared, so the halves tile `P`
exactly. `nothing` when `P` does not reach more than `tol` past both sides.
`[tlo, thi]` is the chord's extent along `u` from `v`.
"""
function _split_by_line(P::Vector{_Pt}, v::_Pt, u::_Pt, tol::Float64)
    m = length(P)
    s = Vector{Float64}(undef, m)
    for k in 1:m
        sk = _vcross(u, _vsub(P[k], v))
        s[k] = abs(sk) <= tol ? 0.0 : sk
    end
    (maximum(s) > 0 && minimum(s) < 0) || return nothing
    L = _Pt[]; Rt = _Pt[]; tlo = Inf; thi = -Inf
    for k in 1:m
        a, b = P[k], P[mod1(k + 1, m)]
        sa, sb = s[k], s[mod1(k + 1, m)]
        sa >= 0 && push!(L, a)
        sa <= 0 && push!(Rt, a)
        if sa == 0
            t = _vdot(_vsub(a, v), u); tlo = min(tlo, t); thi = max(thi, t)
        elseif (sa > 0 && sb < 0) || (sa < 0 && sb > 0)
            τ = sa / (sa - sb)
            X = (a[1] + τ * (b[1] - a[1]), a[2] + τ * (b[2] - a[2]))
            push!(L, X); push!(Rt, X)
            t = _vdot(_vsub(X, v), u); tlo = min(tlo, t); thi = max(thi, t)
        end
    end
    return (L, Rt, tlo, thi)
end

"""Area centroid of a convex loop (strictly inside it)."""
function _poly_centroid(P::Vector{_Pt})
    o = P[1]; A = 0.0; cx = 0.0; cy = 0.0
    for k in 2:(length(P) - 1)
        a = _vsub(P[k], o); b = _vsub(P[k + 1], o)
        w = _vcross(a, b)
        A += w; cx += w * (a[1] + b[1]); cy += w * (a[2] + b[2])
    end
    return (o[1] + cx / (3A), o[2] + cy / (3A))
end

"""Distance from `x` to the closed convex loop `P` (0 inside)."""
_dist_to_polygon(x::_Pt, P::Vector{_Pt}) = _point_in_polygon(x, P) ? 0.0 :
    minimum(k -> _point_segment_distance(x, P[k], P[mod1(k + 1, length(P))]), eachindex(P))

"""
    _visible_sources(K, src, floor, tol) -> Vector{Int}

Sources usable in the convex piece `K`: visible from it and, for a reflex
source, inside its shadow wedge. `K` lies on one side of every window and
wedge edge, so its centroid decides.
"""
function _visible_sources(K::Vector{_Pt}, src::_GeoSources, floor::Vector{_Pt}, tol::Float64)
    c = _poly_centroid(K)
    act = Int[]
    for s in eachindex(src.pos)
        if _isreflex(src, s)
            φ = _local_angle(src, s, c)
            0.0 <= φ <= src.φmax[s] || continue
        end
        _segment_in_polygon(src.pos[s], c, floor, tol) && push!(act, s)
    end
    isempty(act) && throw(ArgumentError("floor point $c (local frame) is reached by no column"))
    return act
end

"""
    _base_pieces(src, floor, R, tol) -> (pieces, visible sources of each)

Convex pieces of `floor` in which the usable sources are fixed: the convex
decomposition cut by every visibility window, each with `_visible_sources`.
"""
function _base_pieces(src::_GeoSources, floor::Vector{_Pt}, R::Vector{Int}, tol::Float64)
    bases = _convex_decomposition(floor, tol)
    for (v, u, len) in _visibility_windows(src, floor, R, tol)
        nxt = Vector{Vector{_Pt}}()
        for K in bases
            sp = _split_by_line(K, v, u, tol)
            if sp !== nothing && sp[4] > tol && sp[3] < len - tol
                push!(nxt, sp[1], sp[2])
            else
                push!(nxt, K)
            end
        end
        bases = nxt
    end
    return (bases, [_visible_sources(K, src, floor, tol) for K in bases])
end

"""Index `k` of the fan sector `[fan[k], fan[k + 1]]` holding wedge angle `φ` (clamped to the fan)."""
_fan_sector(fan::Vector{Float64}, φ::Float64) = clamp(searchsortedlast(fan, φ), 1, length(fan) - 1)

"""
Gauge of reflex source `s` in its fan sector `k`: the sector's unit
mid-direction `m` and `1/cos(h)` (`2h` the sector angle), so that
`ν(y) = (y·m)/cos(h)` equals `|y|` on the sector's two rays and exceeds it
between them.
"""
function _sector_gauge(src::_GeoSources, fans::Vector{Vector{Float64}}, s::Int, k::Int)
    fan = fans[s]
    return (_ray_dir(src, s, (fan[k] + fan[k + 1]) / 2), 1 / cos((fan[k + 1] - fan[k]) / 2))
end

"""
Gauge distance `g_s(x)` of source `s`: `|x − p|` for a column,
`√(W² + 2W·ν(x − v) + |x − v|²)` for a reflex source (`ν` its fan gauge in the
sector holding `x`; `g ≥ W + |x − v|`, with equality on the fan rays).
"""
function _gauge_dist(src::_GeoSources, fans::Vector{Vector{Float64}}, s::Int, x::_Pt)
    y = _vsub(x, src.pos[s])
    _isreflex(src, s) || return _vlen(y)
    mv, ic = _sector_gauge(src, fans, s, _fan_sector(fans[s], _local_angle(src, s, x)))
    Wd = src.W[s]
    return sqrt(max(0.0, Wd^2 + 2Wd * ic * _vdot(y, mv) + _vdot(y, y)))
end

"""
Linear form `(α, β)` of `ψ_s(x) = g_s(x)² − |x|² = α + β·x` of source `s` in
the fan sector holding `x0` (exact on that sector; for a column everywhere):
`|p|² − 2x·p` for a column, `W² + |v|² − 2x·v + 2W·ν(x − v)` for a reflex
source, with `ν(y) = (y·m)/cos(h)` that sector's gauge. Over the whole wedge
`ν` is the largest of its sector functions (each sector's chord bounds the
convex fan polygon), so `ψ_s ≥ α + β·x` everywhere and `ψ_s` is convex.
"""
function _sector_linear(src::_GeoSources, fans::Vector{Vector{Float64}}, s::Int, x0::_Pt)
    p = src.pos[s]
    _isreflex(src, s) || return (_vdot(p, p), (-2p[1], -2p[2]))
    mv, ic = _sector_gauge(src, fans, s, _fan_sector(fans[s], _local_angle(src, s, x0)))
    Wd = src.W[s]
    return (Wd^2 + _vdot(p, p) - 2Wd * ic * _vdot(p, mv), (2Wd * ic * mv[1] - 2p[1], 2Wd * ic * mv[2] - 2p[2]))
end

"""`ψ_s(x)`, in the fan sector holding `x` (`_sector_linear`)."""
function _psi(src::_GeoSources, fans::Vector{Vector{Float64}}, s::Int, x::_Pt)
    α, β = _sector_linear(src, fans, s, x)
    return α + _vdot(β, x)
end

"""
    _candidates(S, act, src, fans) -> (near, cand)

The sources of `act` that can be nearest somewhere in the convex piece `S` by
the gauge distances `g` that `_envelope!` compares (`cand`), the others
dropped by two exact tests:
1. `near`: `g_b ≥ W_b + dist(p_b, S)` on `S` and `g²` is convex (its largest
   value over `S` is at a vertex), so a source whose `W + dist(p, S)` exceeds
   the smallest such largest value is nowhere nearest. This bound does not
   depend on the source's own fan, and refining a fan only lowers `g`, so a
   source dropped here stays dropped.
2. `cand`: with `a` the nearest source at the centroid, `b` is nowhere below
   `a` when `ψ_a − λ_b < 0` at every vertex of `S` (`λ_b ≤ ψ_b` the linear form
   of `b`'s sector at the centroid, `_sector_linear`; `ψ_a − λ_b` is convex).
"""
function _candidates(S::Vector{_Pt}, act::Vector{Int}, src::_GeoSources, fans::Vector{Vector{Float64}})
    minU = minimum(s -> maximum(x -> _gauge_dist(src, fans, s, x), S), act)
    near = filter(s -> src.W[s] + _dist_to_polygon(src.pos[s], S) <= minU, act)
    length(near) == 1 && return (near, near)
    c = _poly_centroid(S)
    a = near[argmin([_gauge_dist(src, fans, s, c) for s in near])]
    cand = filter(near) do b
        b == a && return true
        α, β = _sector_linear(src, fans, b, c)
        return any(x -> _psi(src, fans, a, x) - (α + _vdot(β, x)) >= 0, S)
    end
    return (near, cand)
end

"""
Smallest and largest wedge angle of `S`'s vertices seen from reflex source
`s` (vertices within `tol` of the source skipped).
"""
function _angle_range(S::Vector{_Pt}, s::Int, src::_GeoSources, tol::Float64)
    lo = Inf; hi = -Inf
    for x in S
        _vlen(_vsub(x, src.pos[s])) > tol || continue
        φ = _local_angle(src, s, x)
        lo = min(lo, φ); hi = max(hi, φ)
    end
    return (lo, hi)
end

"""
    _geodesic_voronoi_pieces(cols, floor, tol) -> Vector{Vector{Vector{_Pt}}}

Convex pieces (counter-clockwise loops) of each column's geodesic tributary;
together they tile `floor`. See `compute_voronoi_tributaries` for the method.
Without reflex vertices there is one piece per column: the floor clipped by
the straight bisectors.
"""
function _geodesic_voronoi_pieces(cols::Vector{_Pt}, floor::Vector{_Pt}, tol::Float64)
    n = length(cols)
    δ = _GEO_REL_TOL * _coordinate_extent(floor)
    R = _reflex_vertex_indices(floor, tol)
    src = _geodesic_sources(cols, floor, R, tol)
    pieces = [Vector{_Pt}[] for _ in 1:n]
    if isempty(R)
        cells = Tuple{Int, Vector{_Pt}}[]
        _envelope!(cells, Tuple{Int, Float64}[], floor, collect(1:n), src, Vector{Float64}[], δ, tol)
        for (o, P) in cells
            push!(pieces[o], P)
        end
        return pieces
    end
    bases, vis = _base_pieces(src, floor, R, tol)
    # Fan of each reflex source: sorted wedge angles, both wedge edges included.
    fans = [_isreflex(src, s) ?
            collect(range(0.0, src.φmax[s]; length = max(2, ceil(Int, src.φmax[s] / (π / 16))) + 1)) :
            Float64[] for s in eachindex(src.pos)]
    nrays0 = sum(length, fans)
    results = [Tuple{Int, Vector{_Pt}}[] for _ in bases]
    # (source, lo, hi): the wedge angles over which a base piece's cells use
    # that reflex source's gauge.
    deps = [Tuple{Int, Float64, Float64}[] for _ in bases]
    dirty = fill(true, length(bases))
    for pass in 1:_GEO_MAX_PASSES
        reqs = Tuple{Int, Float64}[]
        for b in eachindex(bases)
            dirty[b] || continue
            empty!(results[b]); empty!(deps[b])
            _piece_cells!(results[b], deps[b], reqs, bases[b], vis[b], src, fans, δ, tol)
            dirty[b] = false
        end
        isempty(reqs) && break
        failing() = sort!(unique(src.owner[first.(reqs)]))
        pass == _GEO_MAX_PASSES &&
            throw(ArgumentError("tributary boundaries of columns $(failing()) did not reach the " *
                                "$(δ) m tolerance in $(_GEO_MAX_PASSES) refinements"))
        # A piece is redone when a new ray splits a sector its cells use: the gauge changes.
        for (s, lo, hi) in _refine_fans!(fans, reqs, src, δ)
            for b in eachindex(bases)
                dirty[b] && continue
                any(t -> t[1] == s && t[2] < hi && t[3] > lo, deps[b]) && (dirty[b] = true)
            end
        end
        sum(length, fans) - nrays0 > _GEO_MAX_RAYS &&
            throw(ArgumentError("tributary boundaries of columns $(failing()) did not reach the " *
                                "$(δ) m tolerance within $(_GEO_MAX_RAYS) refinement rays"))
    end
    for res in results, (o, P) in res
        push!(pieces[o], P)
    end
    return pieces
end

"""
Cells of the base piece `K` (visible sources `act`), pushed onto `cells` as
`(owner column, loop)`, with refinement requests onto `reqs` and the wedge
angles over which each reflex source's gauge decides the result onto `deps`.
A sub-piece is cut only where the result needs it: its sources are first
pruned (`_candidates`); if those left all belong to one column the sub-piece
is that column's; otherwise it is halved by a fan ray of a candidate reflex
source that crosses it, until every candidate's gauge is linear on it, and
then partitioned by `_envelope!`. Each gauge is one continuous function of
position, so the cells of neighbouring sub-pieces meet without gaps or
overlaps however finely each side is cut.
"""
function _piece_cells!(cells, deps, reqs, K::Vector{_Pt}, act::Vector{Int}, src::_GeoSources,
                       fans::Vector{Vector{Float64}}, δ::Float64, tol::Float64)
    stack = [(K, act)]
    while !isempty(stack)
        S, a = pop!(stack)
        near, cand = _candidates(S, a, src, fans)
        o = src.owner[cand[1]]
        single = all(s -> src.owner[s] == o, cand)
        halves = single ? nothing : _fan_split(S, cand, src, fans, tol)
        if halves !== nothing
            push!(stack, (halves[1], near), (halves[2], near))
            continue
        end
        # Any source of `near` whose gauge is refined over S may change S's cells.
        if !all(s -> src.owner[s] == o, near)
            for s in near
                _isreflex(src, s) || continue
                lo, hi = _angle_range(S, s, src, tol)
                k = findfirst(t -> t[1] == s, deps)
                k === nothing ? push!(deps, (s, lo, hi)) :
                                (deps[k] = (s, min(deps[k][2], lo), max(deps[k][3], hi)))
            end
        end
        single ? push!(cells, (o, S)) : _envelope!(cells, reqs, S, cand, src, fans, δ, tol)
    end
    return nothing
end

"""
Halves of `S` cut by the middle fan ray (of those crossing `S` by more than
`tol` on both sides) of the first reflex source in `cand` that has one, or
`nothing` when every candidate's gauge is linear on `S`.
"""
function _fan_split(S::Vector{_Pt}, cand::Vector{Int}, src::_GeoSources,
                    fans::Vector{Vector{Float64}}, tol::Float64)
    for s in cand
        _isreflex(src, s) || continue
        lo, hi = _angle_range(S, s, src, tol)
        fan = fans[s]
        i = searchsortedlast(fan, lo) + 1; j = searchsortedfirst(fan, hi) - 1
        i <= j || continue
        mid = (i + j) ÷ 2
        for k in Iterators.flatten((mid, i:j))
            sp = _split_by_line(S, src.pos[s], _ray_dir(src, s, fan[k]), tol)
            sp === nothing || return (sp[1], sp[2])
        end
    end
    return nothing
end

"""
    _envelope!(cells, reqs, S, cand, src, fans, δ, tol)

Cells of the lower envelope of the sources `cand` in the convex sub-piece `S`
(inside one fan sector of every reflex candidate). Each source is compared by
`ψ(x) = g(x)² − |x|²` with `g` its gauge distance (`_gauge_dist`), linear on
`S` (`_sector_linear`), so each cell is `S` clipped by half-planes
(`_clip_halfplane`) and the cells tile `S`. Two columns are cut by their
straight bisector, exactly as the plain Voronoi cell.

Per-cell stop rule, exact for these functions: source `b` cannot cut `a`'s
current cell once `W_b + |p_b − p_a| ≥ U_a + R_a` (`U_a`, `R_a` the largest
`g_a` and `|x − p_a|` over the cell, since `g_b(x) ≥ W_b + |p_b − p_a| − |x − p_a|`);
keys grow, so the loop stops there. For two columns this is the old rule
`|p_b − p_a| ≥ 2R`.
"""
function _envelope!(cells, reqs, S::Vector{_Pt}, cand::Vector{Int}, src::_GeoSources,
                    fans::Vector{Vector{Float64}}, δ::Float64, tol::Float64)
    m = length(cand)
    anyreflex = any(s -> _isreflex(src, s), cand)
    α = Vector{Float64}(undef, anyreflex ? m : 0); β = Vector{_Pt}(undef, anyreflex ? m : 0)
    if anyreflex
        c = _poly_centroid(S)
        for (j, s) in enumerate(cand)
            α[j], β[j] = _sector_linear(src, fans, s, c)
        end
    end
    for ja in 1:m
        a = cand[ja]; pa = src.pos[a]
        others = [jb for jb in 1:m if jb != ja]
        dkey = [src.W[cand[jb]] + _vlen(_vsub(src.pos[cand[jb]], pa)) for jb in others]
        order = sortperm(dkey)        # stable: ties keep index order, as sort! did
        cell = S
        for o in order
            jb = others[o]
            isempty(cell) && break
            Ra = maximum(x -> _vlen(_vsub(x, pa)), cell)
            Ua = _isreflex(src, a) ? maximum(x -> _gauge_dist(src, fans, a, x), cell) : Ra
            dkey[o] >= Ua + Ra && break
            b = cand[jb]
            cell = if _isreflex(src, a) || _isreflex(src, b)
                # ψ_a − ψ_b = c0 + g·x ≤ 0, through the point m = −c0·g/|g|² of its line
                g = _vsub(β[ja], β[jb]); c0 = α[ja] - α[jb]; gg = _vdot(g, g)
                gg > 0 ? _clip_halfplane(cell, (-c0 * g[1] / gg, -c0 * g[2] / gg), g) :
                         (c0 <= 0 ? cell : _Pt[])
            else
                pb = src.pos[b]
                _clip_halfplane(cell, ((pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2), _vsub(pb, pa))
            end
        end
        abs(_polygon_area(cell)) > 0 || continue
        push!(cells, (src.owner[a], cell))
        anyreflex && _check_boundaries!(reqs, cell, ja, cand, α, β, src, δ, tol)
    end
    return nothing
end

"""
Check every edge of `cell` (source `cand[ja]`) that lies on its bisector line
with a source `b` of another column, one of the two reflex: at five points
along the edge the exact bisector `W_a + |x − p_a| = W_b + |x − p_b|` must
cross the edge's normal within `δ/2`. Failures push refinement requests.
"""
function _check_boundaries!(reqs, cell::Vector{_Pt}, ja::Int, cand::Vector{Int},
                            α::Vector{Float64}, β::Vector{_Pt}, src::_GeoSources, δ::Float64, tol::Float64)
    a = cand[ja]; m = length(cell)
    ext = δ / _GEO_REL_TOL
    for k in 1:m
        p, q = cell[k], cell[mod1(k + 1, m)]
        _vlen(_vsub(q, p)) <= tol && continue
        for (jb, b) in enumerate(cand)
            (jb == ja || src.owner[b] == src.owner[a] || !(_isreflex(src, a) || _isreflex(src, b))) && continue
            gv = _vsub(β[ja], β[jb]); gn = _vlen(gv)
            gn > 0 || continue
            c0 = α[ja] - α[jb]
            thr = tol * gn + 64 * eps() * ext^2
            (abs(c0 + _vdot(gv, p)) <= thr && abs(c0 + _vdot(gv, q)) <= thr) || continue
            x = _bisector_miss(p, q, a, b, src, δ)
            x === nothing || _push_refinement!(reqs, x, a, b, src)
        end
    end
    return nothing
end

"""
First of five points along `p`–`q` where the exact bisector of sources `a`
and `b` does not cross the segment's normal within `δ/2`, or `nothing`.
"""
function _bisector_miss(p::_Pt, q::_Pt, a::Int, b::Int, src::_GeoSources, δ::Float64)
    e = _vsub(q, p); le = _vlen(e); nrm = (-e[2] / le, e[1] / le)
    pa, pb, Wa, Wb = src.pos[a], src.pos[b], src.W[a], src.W[b]
    f(x) = (Wa + _vlen(_vsub(x, pa))) - (Wb + _vlen(_vsub(x, pb)))
    h = δ / 2
    for t in (0.0, 0.25, 0.5, 0.75, 1.0)
        x = (p[1] + t * e[1], p[2] + t * e[2])
        f((x[1] - h * nrm[1], x[2] - h * nrm[2])) * f((x[1] + h * nrm[1], x[2] + h * nrm[2])) <= 0 ||
            return x
    end
    return nothing
end

"""
Request fan rays through `x` from the reflex source(s) among `a`, `b`. For
two reflex sources, also the ray of the other through the exact bisector
point on the new ray, so both gauges are exact at that boundary vertex.
"""
function _push_refinement!(reqs, x::_Pt, a::Int, b::Int, src::_GeoSources)
    for (r, o) in ((a, b), (b, a))
        _isreflex(src, r) || continue
        φ = clamp(_local_angle(src, r, x), 0.0, src.φmax[r])
        push!(reqs, (r, φ))
        _isreflex(src, o) || continue
        # W_r + t = W_o + |p_r + t·u − p_o|  ⇒  t = (|w|² − A²) / (2(A − w·u))
        u = _ray_dir(src, r, φ)
        w = _vsub(src.pos[r], src.pos[o]); A = src.W[r] - src.W[o]
        den = 2 * (A - _vdot(w, u))
        den == 0 && continue
        t = (_vdot(w, w) - A^2) / den
        (t > 0 && A + t >= 0) || continue
        P = (src.pos[r][1] + t * u[1], src.pos[r][2] + t * u[2])
        φo = _local_angle(src, o, P)
        0.0 <= φo <= src.φmax[o] && push!(reqs, (o, φo))
    end
    return nothing
end

"""
Insert the requested rays into the fans; returns `(source, lo, hi)` for each
sector split (its pieces need new gauges). A request
within 5% of a sector's width from an existing ray bisects that sector
instead. Requests closer than 1e-9 rad to one already taken are dropped.
"""
function _refine_fans!(fans::Vector{Vector{Float64}}, reqs::Vector{Tuple{Int, Float64}},
                       src::_GeoSources, δ::Float64)
    sort!(reqs)
    added = Tuple{Int, Float64, Float64}[]
    for (i, (s, φ)) in enumerate(reqs)
        i > 1 && reqs[i - 1][1] == s && φ - reqs[i - 1][2] < 1e-9 && continue
        fan = fans[s]
        k = _fan_sector(fan, φ)
        lo, hi = fan[k], fan[k + 1]; w = hi - lo
        w > 1e-9 || throw(ArgumentError("tributary boundary of column $(src.owner[s]) around the floor " *
                                        "vertex at $(src.pos[s]) (local frame) did not reach the " *
                                        "$(δ) m tolerance"))
        φn = (φ - lo < 0.05w || hi - φ < 0.05w) ? (lo + hi) / 2 : φ
        insert!(fan, k + 1, φn)
        push!(added, (s, lo, hi))
    end
    return added
end

"""
    _merge_pieces(pieces, what, tol) -> Vector{_Pt}

The union of a tributary's convex pieces as one counter-clockwise loop.
Vertices within `tol` of each other are merged, each moving at most `tol`
(the on-boundary tolerance, the same scale at which `_check_polygon` refuses
a loop as touching itself: pieces cut separately place one point of a
boundary differently by up to about `tol / sin` of the angle between the
cuts meeting there, and a cut can leave a sub-tolerance edge inside one
piece; either would read as a self-intersection). Then
every edge is split at the vertices within `tol` of it, edges shared by two
pieces (traversed both ways) cancel, and the remaining edges must chain into a
single loop through vertices of out-degree one; otherwise `ArgumentError`
naming `what`. Round-off collinear vertices are dropped
(`_drop_collinear_vertices`).
"""
function _merge_pieces(pieces::Vector{Vector{_Pt}}, what::AbstractString, tol::Float64)
    snap = tol
    pts = _Pt[]; loops = Vector{Vector{Int}}()
    for P in pieces
        push!(loops, collect((length(pts) + 1):(length(pts) + length(P))))
        append!(pts, P)
    end
    N = length(pts)
    ε = 64 * eps() * _coordinate_extent(pts)   # round-off, for `_drop_collinear_vertices`
    parent = collect(1:N); members = [[k] for k in 1:N]
    function root(k)
        while parent[k] != k
            k = parent[k]
        end
        return k
    end
    # Clusters merge only while every member stays within `snap` of the
    # cluster's first point, which all members move to: no vertex moves
    # more than `snap`.
    near(r, q) = all(l -> _vlen(_vsub(pts[l], pts[r])) <= snap, members[q])
    order = sortperm(pts; by = first)
    for ii in 1:N
        i = order[ii]
        for jj in (ii + 1):N
            j = order[jj]
            pts[j][1] - pts[i][1] > snap && break
            abs(pts[j][2] - pts[i][2]) <= snap || continue
            ri, rj = root(i), root(j)
            (ri == rj || !near(ri, rj)) && continue
            parent[rj] = ri; append!(members[ri], members[rj]); empty!(members[rj])
        end
    end
    comp = zeros(Int, N); id = zeros(Int, N); cpts = _Pt[]
    for k in 1:N
        r = root(k)
        if comp[r] == 0
            push!(cpts, pts[r]); comp[r] = length(cpts)
        end
        id[k] = comp[r]
    end
    corder = sortperm(cpts; by = first); cx = [cpts[c][1] for c in corder]
    E = Tuple{Int, Int}[]
    for L in loops, k in eachindex(L)
        a = id[L[k]]; b = id[L[mod1(k + 1, length(L))]]
        a == b && continue
        A, B = cpts[a], cpts[b]; e = _vsub(B, A); le2 = _vdot(e, e)
        mids = Tuple{Float64, Int}[]
        for c in corder[searchsortedfirst(cx, min(A[1], B[1]) - snap):searchsortedlast(cx, max(A[1], B[1]) + snap)]
            (c == a || c == b) && continue
            t = _vdot(_vsub(cpts[c], A), e) / le2
            0 < t < 1 && _point_segment_distance(cpts[c], A, B) <= snap && push!(mids, (t, c))
        end
        sort!(mids)
        prev = a
        for (_, c) in mids
            push!(E, (prev, c)); prev = c
        end
        push!(E, (prev, b))
    end
    sort!(E)
    keep = Tuple{Int, Int}[]
    for (i, e) in enumerate(E)
        i > 1 && E[i - 1] == e && continue
        net = length(searchsorted(E, e)) - length(searchsorted(E, (e[2], e[1])))
        for _ in 1:net
            push!(keep, e)
        end
    end
    isempty(keep) && throw(ArgumentError("$what has no boundary"))
    nxt = zeros(Int, length(cpts))
    for (k, (a, _)) in enumerate(keep)
        nxt[a] == 0 || throw(ArgumentError("$what is not one simple loop: its boundary " *
                                           "touches itself at $(cpts[a]) (local frame)"))
        nxt[a] = k
    end
    loop = Int[]; k = 1
    while true
        a, b = keep[k]
        push!(loop, a)
        b == keep[1][1] && break
        (nxt[b] == 0 || length(loop) > length(keep)) &&
            throw(ArgumentError("$what is not one closed loop near $(cpts[b]) (local frame)"))
        k = nxt[b]
    end
    length(loop) == length(keep) ||
        throw(ArgumentError("$what comes out as more than one loop ($(length(keep) - length(loop)) " *
                            "boundary edges are not on the loop)"))
    return _drop_collinear_vertices(cpts[loop], ε)
end

"""
    _drop_collinear_vertices(P, ε) -> Vector{_Pt}

Drop the vertices of the loop `P` that are round-off copies of a straight
run: a vertex goes when the loop continues forward through it (an exact
fold-back is kept for `_check_polygon` to refuse) and it, with every vertex
already dropped beside it, lies within `ε` of the chord between its kept
neighbours. `ε` is round-off (`64 eps × extent`), so curved-boundary vertices
(≥ about `δ` off their chord) and genuine sub-tolerance vertices stay, and
the enclosed area changes only at round-off.

Not `simplify_collinear_polygon`: that tests an absolute cross-product in one
pass against each vertex's original neighbours (so a densely sampled curve
can lose a whole arc), has no fold-back guard, and its caller (the isotropic
slab input) must stay unchanged.
"""
function _drop_collinear_vertices(P::Vector{_Pt}, ε::Float64)
    out = copy(P)
    gap = [_Pt[] for _ in out]        # vertices dropped between out[k] and out[k + 1]
    k = 1
    while length(out) > 3 && k <= length(out)
        m = length(out)
        kp = mod1(k - 1, m); kn = mod1(k + 1, m)
        a, v, b = out[kp], out[k], out[kn]
        e1 = _vsub(v, a); e2 = _vsub(b, v)
        if _vdot(e1, e2) > 0 && _point_segment_distance(v, a, b) <= ε &&
           all(x -> _point_segment_distance(x, a, b) <= ε, gap[kp]) &&
           all(x -> _point_segment_distance(x, a, b) <= ε, gap[k])
            append!(gap[kp], [v; gap[k]])
            deleteat!(out, k); deleteat!(gap, k)
            k = max(k - 1, 1)
        else
            k += 1
        end
    end
    return out
end

"""
    _clip_halfplane(poly, m, g) -> Vector{NTuple{2,Float64}}

Sutherland-Hodgman clip of the closed loop `poly` to the half-plane
`s(x) = (x − m)·g ≤ 0` (`m` a point of its boundary line, `g` its outward
normal). For the points at least as close to `p` as to `q`, `m` is the
midpoint and `g = q − p`. Valid for non-convex loops.
"""
function _clip_halfplane(poly::Vector{NTuple{2,Float64}}, m::NTuple{2,Float64}, g::NTuple{2,Float64})
    mx, my = m
    dx, dy = g
    s(x) = (x[1] - mx) * dx + (x[2] - my) * dy
    out = NTuple{2,Float64}[]
    n = length(poly)
    for k in 1:n
        a, b = poly[k], poly[mod1(k + 1, n)]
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
