# Tributary geometry utilities
#
# Polygons are plain coordinates: a `Vector{NTuple{2,Float64}}` of (x, y) in m.

"""`∫ w ds` over a piecewise-linear profile."""
function _trapezoid(pos::Vector{T}, w::Vector{T}) where {T <: Real}
    acc = zero(T)
    @inbounds for i in 1:(length(pos) - 1)
        acc += (w[i] + w[i + 1]) * 0.5 * (pos[i + 1] - pos[i])
    end
    return acc
end

"""x of every proper crossing between an edge of `p` and an edge of `q`.

Two edges are parallel, with no crossing, when each one's extent across the other's
direction is at most `ltol` (m): `|r × s| ≤ ltol·min(|r|, |s|)`. `strip_split` passes its
length tolerance; there a crossing this skips puts the end of one edge nearest it within
`ltol` of the other edge, which its gap test refuses. Collinear edges after a rotation
have `r × s` of rounding size, and `t`, `u` would be quotients of rounding residues."""
function _crossing_xs(p::Vector{NTuple{2,T}}, q::Vector{NTuple{2,T}}, ltol::Real) where {T <: Real}
    xs = T[]
    np, nq = length(p), length(q)
    for i in 1:np
        a = p[i]
        b = p[mod1(i + 1, np)]
        r = (b[1] - a[1], b[2] - a[2])
        for j in 1:nq
            c = q[j]
            d = q[mod1(j + 1, nq)]
            s = (d[1] - c[1], d[2] - c[2])
            den = r[1] * s[2] - r[2] * s[1]
            abs(den) <= ltol * min(hypot(r[1], r[2]), hypot(s[1], s[2])) && continue
            w = (c[1] - a[1], c[2] - a[2])
            t = (w[1] * s[2] - w[2] * s[1]) / den
            u = (w[1] * r[2] - w[2] * r[1]) / den
            (0.0 <= t <= 1.0 && 0.0 <= u <= 1.0) && push!(xs, a[1] + t * r[1])
        end
    end
    return xs
end

"""
    _point_in_polygon(pt, poly_pts) -> Bool

Check if a point is inside a polygon by ray casting (crossing number); a point on the
boundary may go either way.
False below 3 vertices. Generic in the coordinate types (`shell_tris_in_region` takes any
`Real` region).
"""
function _point_in_polygon(pt::NTuple{2,Real}, poly_pts::Vector{<:NTuple{2,Real}})::Bool
    n = length(poly_pts)
    n < 3 && return false
    
    inside = false
    j = n
    for i in 1:n
        xi, yi = poly_pts[i]
        xj, yj = poly_pts[j]
        
        if ((yi > pt[2]) != (yj > pt[2])) &&
           (pt[1] < (xj - xi) * (pt[2] - yi) / (yj - yi) + xi)
            inside = !inside
        end
        j = i
    end
    return inside
end

"""Shoelace formula for signed polygon area."""
function _polygon_area(pts::Vector{<:NTuple{2,Real}})
    n = length(pts)
    n < 3 && return 0.0
    sum(pts[i][1] * pts[mod1(i+1,n)][2] - pts[mod1(i+1,n)][1] * pts[i][2] for i in 1:n) / 2
end
