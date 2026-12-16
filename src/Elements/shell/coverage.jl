#=
Exact coverage: the area of a triangle that a polygon or a disc covers
======================================================================

Closed form, no sampling; generic in the number type (Float64, BigFloat, duals; the
polygon routine is exact in `Rational` arithmetic) and allocation-free. Plan coordinates:
every point is an `NTuple{2}`. For the use (a column footprint over shell triangles),
see the hand-back of the ShellSection work (16 Dec 2026).
=#

"""
    _tri_polygon_overlap(a, b, c, poly) -> area

Area of triangle `abc` ∩ the simple polygon `poly` (a vector of `NTuple{2}` vertices,
either orientation, convex or not, not closed: the last vertex joins the first).

Signed fan from `poly[1]`: the indicator of a simple polygon is, almost everywhere, the
signed sum of the indicators of the triangles (p₁, pᵢ, pᵢ₊₁), sign = their orientation
times the polygon's. So the overlap is the signed sum of triangle ∩ triangle areas, each
a convex clip of `abc` by the three half-planes of the fan triangle
([`_tri_tri_overlap`](@ref)), and is exact up to the arithmetic. A self-crossing loop
gives ∫ winding number over `abc`, not an area: `poly` must be simple (not checked).
"""
function _tri_polygon_overlap(a::NTuple{2, Real}, b::NTuple{2, Real}, c::NTuple{2, Real},
                              poly::AbstractVector{<:NTuple{2, Real}})
    n = length(poly)
    n >= 3 || throw(ArgumentError("_tri_polygon_overlap: the polygon has $n vertices (at least 3)."))
    _coverage_finite(a, b, c) && all(p -> all(isfinite, p), poly) ||
        throw(ArgumentError("_tri_polygon_overlap: a coordinate is not finite."))
    T = _divtype(promote_type(_ct(a), _ct(b), _ct(c), _ct(eltype(poly))))
    A, B, C = _pt(T, a), _pt(T, b), _pt(T, c)
    p1 = _pt(T, poly[1])
    s = zero(T)
    sp = zero(T)                   # twice the polygon's signed area (its orientation)
    @inbounds for i in 2:(n - 1)
        pi, pj = _pt(T, poly[i]), _pt(T, poly[i + 1])
        o = _cross2(pi .- p1, pj .- p1)
        sp += o
        iszero(o) && continue
        s += o > 0 ? _tri_tri_overlap(A, B, C, p1, pi, pj) : -_tri_tri_overlap(A, B, C, p1, pj, pi)
    end
    iszero(sp) && throw(ArgumentError("_tri_polygon_overlap: the polygon has zero area."))
    return sp > 0 ? s : -s
end

"""
    _tri_tri_overlap(a, b, c, p, q, r) -> area

Area of triangle `abc` ∩ triangle `pqr`, `pqr` counter-clockwise (positive area): `abc`
(either orientation) clipped by the three closed half-planes left of p→q, q→r, r→p
(Sutherland–Hodgman), then the shoelace area. A convex polygon clipped by a half-plane
gains at most one vertex, so 3 + 3 = 6 vertices bound every stage: fixed-size tuples,
no heap.
"""
function _tri_tri_overlap(a::NTuple{2, T}, b::NTuple{2, T}, c::NTuple{2, T},
                          p::NTuple{2, T}, q::NTuple{2, T}, r::NTuple{2, T}) where {T}
    z = (zero(T), zero(T))
    P = (a, b, c, z, z, z)
    n = 3
    P, n = _clip_left(P, n, p, q)
    P, n = _clip_left(P, n, q, r)
    P, n = _clip_left(P, n, r, p)
    n < 3 && return zero(T)
    s = zero(T)
    @inbounds for i in 1:n
        s += _cross2(P[i], P[i == n ? 1 : i + 1])
    end
    return abs(s) / 2
end

"""The convex polygon `P[1:n]` (6-tuple buffer) clipped to the closed half-plane left of
the directed line u→v: (new buffer, new count)."""
@inline function _clip_left(P::NTuple{6, NTuple{2, T}}, n::Int, u::NTuple{2, T}, v::NTuple{2, T}) where {T}
    z = (zero(T), zero(T))
    Q = (z, z, z, z, z, z)
    m = 0
    n == 0 && return Q, m
    e = v .- u
    @inbounds for i in 1:n
        x, y = P[i], P[i == n ? 1 : i + 1]
        sx, sy = _cross2(e, x .- u), _cross2(e, y .- u)
        if sx >= 0
            m += 1; Q = Base.setindex(Q, x, m)
        end
        if (sx > 0 && sy < 0) || (sx < 0 && sy > 0)
            t = sx / (sx - sy)
            m += 1; Q = Base.setindex(Q, x .+ t .* (y .- x), m)
        end
    end
    m <= 6 || error("_clip_left: more than 6 vertices (a non-convex input; internal error).")
    return Q, m
end

"""
    _tri_circle_overlap(a, b, c, center, r) -> area

Area of triangle `abc` ∩ the disc of radius `r > 0` about `center`. Fan from the centre:
the signed sum over the edges u→v of the area of disc ∩ triangle(centre, u, v)
([`_disc_wedge`](@ref)), times the triangle's orientation. Closed form.
"""
function _tri_circle_overlap(a::NTuple{2, Real}, b::NTuple{2, Real}, c::NTuple{2, Real},
                             center::NTuple{2, Real}, r::Real)
    _coverage_finite(a, b, c) && all(isfinite, center) ||
        throw(ArgumentError("_tri_circle_overlap: a coordinate is not finite."))
    (isfinite(r) && r > 0) || throw(ArgumentError("_tri_circle_overlap: r = $r must be finite and > 0."))
    T = float(promote_type(_ct(a), _ct(b), _ct(c), _ct(center), typeof(r)))
    o = _pt(T, center)
    A, B, C = _pt(T, a) .- o, _pt(T, b) .- o, _pt(T, c) .- o
    R = T(r)
    s = _disc_wedge(A, B, R) + _disc_wedge(B, C, R) + _disc_wedge(C, A, R)
    return _cross2(B .- A, C .- A) >= 0 ? s : -s
end

"""
    _disc_wedge(p, q, r) -> signed area

Signed area of the disc |x| ≤ r ∩ the triangle (0, p, q) (positive if 0, p, q is
counter-clockwise). The segment p→q meets the circle at the roots t₁ ≤ t₂ of
|p + t(q − p)|² = r², clamped to [0, 1]: the part of the segment inside the disc gives the
triangle ½·(P₁ × P₂), the parts outside give the sectors ½·r²·∠(p, P₁) and ½·r²·∠(P₂, q),
with ∠(u, v) = atan(u × v, u·v) ∈ (−π, π] (the angle a straight segment sweeps seen from
the centre is below π). No crossing (or a tangent: discriminant ≤ 0) means the segment is
outside: the sector ½·r²·∠(p, q). Roots by the cancellation-free form of the quadratic.
"""
function _disc_wedge(p::NTuple{2, T}, q::NTuple{2, T}, r::T) where {T}
    d = q .- p
    A2 = _dot2(d, d)
    iszero(A2) && return zero(T)
    B = 2 * _dot2(p, d)
    C = _dot2(p, p) - r^2
    disc = B^2 - 4 * A2 * C
    disc <= 0 && return r^2 * _angle2(p, q) / 2
    w = -(B + copysign(sqrt(disc), B)) / 2
    t1, t2 = w / A2, C / w
    t1 > t2 && ((t1, t2) = (t2, t1))
    t1, t2 = clamp(t1, zero(T), one(T)), clamp(t2, zero(T), one(T))
    P1, P2 = p .+ t1 .* d, p .+ t2 .* d
    return (r^2 * (_angle2(p, P1) + _angle2(P2, q)) + _cross2(P1, P2)) / 2
end

_ct(p::Tuple) = _ct(typeof(p))
_ct(::Type{Tuple{X, Y}}) where {X, Y} = promote_type(X, Y)       # a point's coordinate type
_divtype(::Type{S}) where {S} = typeof(one(S) / one(S))   # Int → Float64, Rational stays
@inline _pt(::Type{T}, p) where {T} = (T(p[1]), T(p[2]))
@inline _cross2(u, v) = u[1] * v[2] - u[2] * v[1]
@inline _dot2(u, v) = u[1] * v[1] + u[2] * v[2]
@inline _angle2(u, v) = atan(_cross2(u, v), _dot2(u, v))
@inline _coverage_finite(a, b, c) = all(isfinite, a) && all(isfinite, b) && all(isfinite, c)
