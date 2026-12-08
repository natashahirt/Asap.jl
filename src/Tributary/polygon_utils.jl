# =============================================================================
# Polygon Utility Functions
# =============================================================================
#
# General-purpose polygon geometry utilities.
#
# =============================================================================

"""
    is_convex_polygon(vertices) -> Bool

Check if a polygon (given as ordered vertices) is convex.

Uses the cross-product test: all cross products of consecutive edge pairs
must have the same sign for a convex polygon. A turn with |sin θ| ≤ 1e-10 is
collinear; the test is relative, so it does not depend on the length unit.
Vertices are read by [`_plain_loop`](@ref): `(x, y)` tuples or 2-vectors of plain
numbers in m (a `Unitful` quantity is refused). With Meshes loaded, `AsapMeshesExt`
also reads `Meshes.Point`s, in m.

# Arguments
- `vertices`: Vector of coordinates:
  - Tuples: `[(0.0, 0.0), (1.0, 0.0), ...]`
  - Vectors: `[[0.0, 0.0], [1.0, 0.0], ...]`

# Returns
- `true` if polygon is convex, `false` if concave

# Examples
```julia
# Square (convex)
is_convex_polygon([(0, 0), (1, 0), (1, 1), (0, 1)])  # true

# L-shape (concave)
is_convex_polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])  # false
```
"""
function is_convex_polygon(vertices::Vector)
    pts = _plain_loop(vertices, "is_convex_polygon")
    n = length(pts)
    n < 3 && return true  # Degenerate cases are "convex"
    
    sign_pos = 0
    sign_neg = 0
    
    for i in 1:n
        p1 = pts[i]
        p2 = pts[mod1(i + 1, n)]
        p3 = pts[mod1(i + 2, n)]
        
        # Edge vectors
        dx1 = p2[1] - p1[1]
        dy1 = p2[2] - p1[2]
        dx2 = p3[1] - p2[1]
        dy2 = p3[2] - p2[2]
        
        # Cross product (z-component), compared with the edge lengths so the test is
        # scale-free: a turn counts when |sin θ| > 1e-10 (A-23).
        cross = dx1 * dy2 - dy1 * dx2
        tol = 1e-10 * hypot(dx1, dy1) * hypot(dx2, dy2)
        
        if cross > tol
            sign_pos += 1
        elseif cross < -tol
            sign_neg += 1
        end
        # Collinear points (|sin θ| ≤ 1e-10) and repeated vertices don't affect convexity
    end
    
    # Convex if all cross products have same sign (or are zero)
    return sign_pos == 0 || sign_neg == 0
end

"""
Area centroid of a closed loop, either orientation. The signed fan from `P[1]` sums
to the exact area and first moment of any simple polygon, convex or not; for a convex
loop the centroid is strictly inside it. A zero-area loop gives non-finite values.
"""
function _poly_centroid(P::Vector{NTuple{2,T}}) where {T <: Real}
    o = P[1]; A = zero(T); cx = zero(T); cy = zero(T)
    for k in 2:(length(P) - 1)
        a = (P[k][1] - o[1], P[k][2] - o[2]); b = (P[k + 1][1] - o[1], P[k + 1][2] - o[2])
        w = a[1] * b[2] - a[2] * b[1]
        A += w; cx += w * (a[1] + b[1]); cy += w * (a[2] + b[2])
    end
    return (o[1] + cx / (3A), o[2] + cy / (3A))
end

"""Distance from `p` to the segment `a`–`b`."""
function _point_segment_distance(p::NTuple{2,Float64}, a::NTuple{2,Float64}, b::NTuple{2,Float64})
    ex, ey = b[1] - a[1], b[2] - a[2]
    len2 = ex^2 + ey^2
    t = len2 == 0 ? 0.0 : clamp(((p[1] - a[1]) * ex + (p[2] - a[2]) * ey) / len2, 0.0, 1.0)
    return hypot(p[1] - (a[1] + t * ex), p[2] - (a[2] + t * ey))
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
