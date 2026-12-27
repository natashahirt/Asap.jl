#=
The exact beam-column element (proposal 0062, register A-460)
=============================================================

The stiffness of a prismatic, linear elastic frame member as an exact function of its
axial force N (tension positive): the exact static condensation, onto the end DOFs, of
the energy that A-95 fixed (the Engesser form),

    Π(v, ψ) = ½∫ EI ψ′² + ½∫ S (v′ − ψ)² + ½ N ∫ v′²      per bending plane,

S = G·A_s (∞ for a Bernoulli–Euler section). Nothing is interpolated, so one element per
member is exact at any N below the member's own clamped buckling loads.

ENGINEERING JUDGMENT: the stability functions below (compression, tension, shear) rest on
the hand derivation of proposal 0062, Appendix A (A.2–A.8), checked against two
independent BigFloat solves of the boundary-value problem; no published source for the
shear-flexible functions was available (0062 §13, P1–P3). The tests tie them to the
published numbers that exist (McGuire, Gallagher & Ziemian 2e, Ex. 8.3–8.4; AISC 360-16
Table C-A-7.1 and Figs. C-C2.2–C-C2.3; 0062 §9).
=#

# -----------------------------------------------------------------------------
# f, h, g: the scalar stability functions of z
# -----------------------------------------------------------------------------

"""Bernoulli numbers B₀ … B_{2n} as exact rationals (B_m = −1/(m+1) Σ_{k<m} C(m+1, k) B_k)."""
function _bernoulli_numbers(m::Int)
    B = Vector{Rational{BigInt}}(undef, m + 1)
    B[1] = 1
    for j in 1:m
        s = zero(Rational{BigInt})
        for k in 0:(j - 1)
            s += binomial(BigInt(j + 1), BigInt(k)) * B[k + 1]
        end
        B[j + 1] = -s / (j + 1)
    end
    return B
end

"""
The coefficients c₂ … c₁₈ of `f(z) = √z cot √z = Σ cₙ zⁿ`, `cₙ = (−4)ⁿ B₂ₙ/(2n)!`, correctly
rounded to Float64 from exact rationals. Source: Abramowitz & Stegun (1964), **4.3.70**,
PDF p. 42 (book p. 75): `cot x = 1/x − Σ_{n≥1} (−1)^{n−1} 2^{2n} B_{2n} x^{2n−1}/(2n)!`,
|x| < π; multiply by x and put x = √z (B₀ = 1). Truncation after z¹⁸ on |z| ≤ 1 is below
Float64 ε for f, h and g (0062 §2.4, from 4.3.91 on the same page: cₙ = −2ζ(2n)/π²ⁿ).
c₀ = 1 and c₁ = −1/3 are written out in [`_stability_fhg`](@ref).
"""
const _STAB_G_COEFFS = let B = _bernoulli_numbers(36)
    ntuple(i -> (n = i + 1; Float64(big(-4)^n * B[2n + 1] / factorial(big(2n)))), 17)
end

"""The coefficients of g′(z) = Σ_{n≥3} (n − 2) cₙ z^{n−3} (the derivative of the g series)."""
const _STAB_DG_COEFFS = ntuple(j -> j * _STAB_G_COEFFS[j + 1], 16)

"""Series branch of [`_stability_fhg`](@ref): |z| ≤ 1."""
const _STAB_SERIES_RADIUS = 1.0

"""
    _stability_fhg(z) -> (f, h, g)

The stability functions of the signed parameter `z` (compression positive), any number
type (dual numbers: both branches are smooth):

    f(z) = √z cot √z  (z > 0),   1  (z = 0),   √(−z) coth √(−z)  (z < 0)
    h(z) = (1 − f)/z,             g(z) = (1/3 − h)/z

For |z| ≤ 1 from the series of A&S 4.3.70 (`g = Σ_{n≥2} cₙ z^{n−2}`, `h = 1/3 − z g`,
`f = 1 − z h`: no cancellation, g(0) = −1/45, h(0) = 1/3, f(0) = 1). For |z| > 1 the
closed forms. The poles (z = (mπ)², the D_s poles of A.8) are not guarded here.
"""
@inline function _stability_fhg(z)
    if abs(z) <= _STAB_SERIES_RADIUS
        g = evalpoly(z, _STAB_G_COEFFS)
        h = 1 / 3 - z * g            # −(c₁ + z g), c₁ = −1/3
        f = 1 - z * h
    else
        if z > 0
            t = sqrt(z)
            s, c = sincos(t)
            f = t * c / s
        else
            τ = sqrt(-z)
            f = τ / tanh(τ)
        end
        h = (1 - f) / z
        g = (1 / 3 - h) / z
    end
    return f, h, g
end

"""
    _stability_fhg_dz(z, f, h, g) -> (f′, h′)

The z-derivatives of [`_stability_fhg`](@ref), from its values: on the series branch from
the differentiated series (`g′` by Horner, `h′ = −g − z g′`, `f′ = −h − z h′`); beyond it from
`f′ = (f − f² − z)/(2z)` (d(t cot t)/dz with t = √z, the same for z < 0), `h′ = −(f′ + h)/z`.
f′(0) = −1/3, h′(0) = 1/45.
"""
@inline function _stability_fhg_dz(z, f, h, g)
    if abs(z) <= _STAB_SERIES_RADIUS
        g′ = evalpoly(z, _STAB_DG_COEFFS)
        h′ = -g - z * g′
        f′ = -h - z * h′
    else
        f′ = (f - f^2 - z) / (2z)
        h′ = -(f′ + h) / z
    end
    return f′, h′
end

# -----------------------------------------------------------------------------
# One bending plane
# -----------------------------------------------------------------------------

"""
    _stability_plane(EI, L, Φ, N) -> (D_s, D_a)

The natural bending stiffnesses of one plane of a member of length `L` (m), bending
stiffness `EI` (N·m²) and Timoshenko parameter `Φ = 12EI/(S L²)` (0 for Bernoulli–Euler,
[`_shear_params`](@ref)) under the axial force `N` (N, tension positive) (0062 §2.2;
Appendix A.4–A.5):

    z = −N L²/(4 EI (1 + N/S)),   c = Φ/3,   N/S = N Φ L²/(12 EI)
    D_s = (EI/L) f,   D_a = (EI/L)/(h + c)

Their increments over N = 0 are [`_plane_increments`](@ref)'s. ENGINEERING JUDGMENT (0062
Appendix A, P1–P3).
The caller checks the Engesser range 1 + N/S > 0 first ([`_engesser_ratio`](@ref)).
"""
@inline function _stability_plane(EI, L, Φ, N)
    c = Φ / 3
    r = _engesser_ratio(EI, L, Φ, N)
    z = -N * L^2 / (4 * EI * r)
    f, h, g = _stability_fhg(z)
    k = EI / L
    return (k * f, k / (h + c))
end

"""`1 + N/S` of one plane, `N/S = N Φ L²/(12 EI)` (exactly 1 for Bernoulli–Euler, Φ = 0)."""
@inline _engesser_ratio(EI, L, Φ, N) = 1 + N * Φ * L^2 / (12 * EI)

# -----------------------------------------------------------------------------
# The 12×12 local increment ΔK(N) and its N-derivative
# -----------------------------------------------------------------------------

"""
    _plane_increments(R, EI, L, Φ, N, deriv) -> (c_s, c_a, c_κ)

The natural coefficients of one plane of [`_local_ΔK!`](@ref): for `FixedFixed` the
increments `(ΔD_s, ΔD_a, 0)`, for one end released `(0, 0, Δκ)`; with `deriv = true` their
N-derivatives instead (analytic, from [`_stability_fhg_dz`](@ref):
`dD_s/dN = (EI/L) f′ z′`, `dD_a/dN = −(EI/L) h′ z′/(h + c)²`,
`dκ/dN = (D_a² dD_s + D_s² dD_a)/(D_s + D_a)²`, `z′ = dz/dN = −L²/(4 EI (1 + N/S)²)`).
"""
@inline function _plane_increments(::Type{R}, EI, L, Φ, N, deriv::Bool) where {R<:Release}
    c = Φ / 3
    r = _engesser_ratio(EI, L, Φ, N)
    z = -N * L^2 / (4 * EI * r)
    f, h, g = _stability_fhg(z)
    k = EI / L
    hc = h + c
    if deriv
        f′, h′ = _stability_fhg_dz(z, f, h, g)
        z′ = -L^2 / (4 * EI * r^2)
        dDs = k * f′ * z′
        dDa = -k * h′ * z′ / hc^2
        R === FixedFixed && return (dDs, dDa, zero(dDs))
        Ds, Da = k * f, k / hc
        return (zero(dDs), zero(dDs), (Da^2 * dDs + Ds^2 * dDa) / (Ds + Da)^2)
    end
    ΔDs = -k * z * h
    ΔDa = k * z * g / (hc * (1 / 3 + c))
    R === FixedFixed && return (ΔDs, ΔDa, zero(ΔDs))
    Ds, Da = k * f, k / hc
    Ds0, Da0 = k, 3 * k / (1 + Φ)          # D_s, D_a at N = 0 (`natural_stiffness!`)
    Δκ = (Ds * Ds0 * ΔDa + Da * Da0 * ΔDs) / ((Ds0 + Da0) * (Ds + Da))
    return (zero(ΔDs), zero(ΔDs), Δκ)
end

"""
    _local_ΔK!(K, R, L, N, EI, Φ, who; deriv = false) -> K

The exact local stiffness change of a frame member with end release `R` under the axial
force `N` (N, tension positive), `ΔK(N) = K(N) − K(0)`, written into the 12×12 `K` (any
number type); with `deriv = true` its derivative `∂K/∂N` at `N` instead (analytic, so the
production paths need no dual numbers). `EI = (E·Iz, E·Iy)` and `Φ = (Φy, Φz)` per plane,
x–y then x–z (Iz pairs with Ay and Φy; [`_shear_params`](@ref)). `who` names the element
in the range error.

Per plane, on (v₁, ψ₁, v₂, ψ₂) with ψ = s·θ (s = +1 for (v, θz), −1 for (w, θy)), with the
natural deformations `a = ψ₁ − ψ₂`, `b = ψ₁ + ψ₂ − 2(v₂ − v₁)/L` (the rows of
`local_cartesian_to_natural!`) and the chord form `C` on (v₁, v₂) (0062 §2.2, A.3):

- `FixedFixed`: `ΔD_s a aᵀ + ΔD_a b bᵀ + (N/L) C`.
- One end's rotations released (A.3, by condensing the released ψ out of `D_s a aᵀ + D_a b bᵀ`,
  pivot `D_s + D_a`): `κ e eᵀ` with `κ = D_s D_a/(D_s + D_a)`, `e = a ± b` restricted to the
  retained DOFs (`a + b` for end 2 released, `b − a` for end 1); the increment is
  `Δκ e eᵀ + (N/L) C`, `Δκ = (D_s D_s⁰ ΔD_a + D_a D_a⁰ ΔD_s)/((D_s⁰ + D_a⁰)(D_s + D_a))`, the exact
  difference written without cancellation (zero at N = 0 exactly). No dust rule.
- Both ends released (`FreeFree`, `Joist`): the chord form `(N/L) C` alone, exactly (A.3).

Torsion and axial terms are zero (no N term). The range 1 + N/S > 0 is checked in each plane;
past it the state is past every clamped buckling load of the member (A.8) and the kernel
throws `AsapAnalysisError(:indefinite)` naming `who`. ENGINEERING JUDGMENT (0062 App. A).

`border[p] = (b₁, b₂)` marks plane p's terms that the exact frame solve borders (0066 §9c.3):
term 1 the `D_s a aᵀ` (FixedFixed) or `κ e eᵀ` (one end released) term, term 2 the
`D_a b bᵀ` term. A marked term writes `−D⁰ v vᵀ` in place of its increment (`D_s⁰ = EI/L`,
`D_a⁰ = 3(EI/L)/(1 + Φ)`, `κ⁰ = D_s⁰D_a⁰/(D_s⁰ + D_a⁰)`, the N = 0 term S carries), so that
`S + ΔK` holds no part of it, and 0 with `deriv`.
"""
function _local_ΔK!(K::AbstractMatrix, ::Type{R}, L, N, EI::Tuple, Φ::Tuple, who;
                    deriv::Bool = false,
                    border::NTuple{2, NTuple{2, Bool}} = ((false, false), (false, false))) where {R<:Release}
    fill!(K, zero(eltype(K)))
    nL = deriv ? one(N) / L : N / L
    for (v1, θ1, v2, θ2, s, p) in ((2, 6, 8, 12, 1, 1), (3, 5, 9, 11, -1, 2))
        EIp, Φp = EI[p], Φ[p]
        _engesser_ratio(EIp, L, Φp, N) > 0 || _throw_engesser_range(who, N, EIp, L, Φp)
        # chord form on (v1, v2): every release
        K[v1, v1] += nL; K[v2, v2] += nL; K[v1, v2] -= nL; K[v2, v1] -= nL
        R <: Union{FreeFree, Joist} && continue
        cs, ca, cκ = _plane_increments(R, EIp, L, Φp, N, deriv)
        if border[p][1] || border[p][2]
            k = EIp / L
            Ds0, Da0 = k, 3 * k / (1 + Φp)
            R === FixedFixed && border[p][1] && (cs = deriv ? zero(cs) : -Ds0 + zero(cs))
            R === FixedFixed && border[p][2] && (ca = deriv ? zero(ca) : -Da0 + zero(ca))
            R === FixedFixed || border[p][1] && (cκ = deriv ? zero(cκ) : -Ds0 * Da0 / (Ds0 + Da0) + zero(cκ))
        end
        d = (v1, θ1, v2, θ2)
        sg = (1, s, 1, s)
        if R === FixedFixed
            a, b = _plane_vector(R, L, 1), _plane_vector(R, L, 2)
            @inbounds for j in 1:4, i in 1:4
                K[d[i], d[j]] += sg[i] * sg[j] * (cs * a[i] * a[j] + ca * b[i] * b[j])
            end
        else
            e = _plane_vector(R, L, 1)
            @inbounds for j in 1:4, i in 1:4
                K[d[i], d[j]] += sg[i] * sg[j] * cκ * e[i] * e[j]
            end
        end
    end
    return K
end

"""
    _plane_vector(R, L, term) -> NTuple{4}

The natural vector of term `term` of one plane on (v₁, ψ₁, v₂, ψ₂) (0062 §2.2, A.3;
[`_local_ΔK!`](@ref)): `FixedFixed` term 1 `a = ψ₁ − ψ₂`, term 2 `b = ψ₁ + ψ₂ − 2(v₂ − v₁)/L`;
one end released, term 1 `e = a ± b` (zero at the released rotation: `b − a` for end 1
released, `a + b` for end 2). One number type: no Union per index.
"""
@inline function _plane_vector(::Type{R}, L, term::Int) where {R<:Release}
    if R === FixedFixed
        return term == 1 ? (zero(L), one(L), zero(L), -one(L)) : (2 / L, one(L), -2 / L, one(L))
    end
    return R <: _FreeFixedBending ? (-2 / L, zero(L), 2 / L, -2 * one(L)) : (2 / L, 2 * one(L), -2 / L, zero(L))
end

"""
    _member_J0(R, L, N, EI, Φ) -> Int

The number of the member's own buckling loads below the axial force `N` with its retained
end DOFs held (0062 §4.2; Wittrick & Williams 1971, eq. (19) p. 273 and, for the released
rotations as the member's internal DOFs, eq. (29) p. 282): per plane in compression, with
`t = √z`, `m = ⌊t/π⌋`, `c = Φ/3` (Appendix A.8, ENGINEERING JUDGMENT),

    n_s = m,    n_a = 0 if m = 0, else m − 1 + [(−1)^m G(t) > 0],   G(t) = (1 + c t²) sin t − t cos t,

plus the negative released pivots: `[D_s + D_a < 0]` for one end released, `[D_s < 0] +
[D_a < 0]` for both. Zero in tension. A state with J₀ > 0 is past buckling even where
`S + ΔK` factors (§3).
"""
function _member_J0(::Type{R}, L, N, EI::Tuple, Φ::Tuple) where {R<:Release}
    (a, b) = _member_J0_parts(R, L, N, EI, Φ)
    return sum(a) + sum(b)
end

"""
    _member_J0_parts(R, L, N, EI, Φ) -> ((n_s, n_a, n₁, n₂), (…))

The terms of [`_member_J0`](@ref), per plane: `n_s`, `n_a` and the released pivots, `n₁ =
[D_s + D_a < 0]`, `n₂ = 0` for one end released, `n₁ = [D_s < 0]`, `n₂ = [D_a < 0]` for both.
All zero in tension. A member root is where one term rises and the total with it
([`_member_root_h`](@ref)); a term can also step at a pole of a pivot, with another stepping
back at the same N (the total does not move there).
"""
function _member_J0_parts(::Type{R}, L, N, EI::Tuple, Φ::Tuple) where {R<:Release}
    N < 0 || return ((0, 0, 0, 0), (0, 0, 0, 0))
    return ntuple(Val(2)) do p
        EIp, Φp = EI[p], Φ[p]
        c = Φp / 3
        z = -N * L^2 / (4 * EIp * _engesser_ratio(EIp, L, Φp, N))
        t = sqrt(z)
        m = floor(Int, t / π)
        ns, na = 0, 0
        if m > 0
            G = (1 + c * t^2) * sin(t) - t * cos(t)
            ns, na = m, (m - 1) + Int((iseven(m) ? G : -G) > 0)
        end
        R === FixedFixed && return (ns, na, 0, 0)
        Ds, Da = _stability_plane(EIp, L, Φp, N)
        R <: Union{FreeFree, Joist} ? (ns, na, Int(Ds < 0), Int(Da < 0)) : (ns, na, Int(Ds + Da < 0), 0)
    end
end

"""
    _member_root_h(R, L, N, EI, Φ, p, term, m) -> h

The scalar condition h(N) = 0 of a member root (0062 §5.3) for term `term` of plane `p` of
[`_member_J0_parts`](@ref), generic in the number type (its derivatives by dual numbers):
`term` 1 `t − mπ` (`t = √z`), 2 `G(t)`, 3 `D_s + D_a` (one end released) or `D_s` (both),
4 `D_a`. ENGINEERING JUDGMENT: these are the functions whose sign the count reads (A.8).
"""
function _member_root_h(::Type{R}, L, N, EI::Tuple, Φ::Tuple, p::Int, term::Int, m::Int) where {R<:Release}
    EIp, Φp = EI[p], Φ[p]
    t = sqrt(-N * L^2 / (4 * EIp * _engesser_ratio(EIp, L, Φp, N)))
    term == 1 && return t - m * π
    term == 2 && return (1 + Φp / 3 * t^2) * sin(t) - t * cos(t)
    Ds, Da = _stability_plane(EIp, L, Φp, N)
    term == 3 && return R <: Union{FreeFree, Joist} ? Ds : Ds + Da
    return Da
end

@noinline _throw_engesser_range(who, N, EI, L, Φ) = throw(AsapAnalysisError(:indefinite,
    "frame element $who: axial force N = $N N is at or past the member's shear " *
    "stiffness S = $(12 * EI / (Φ * L^2)) N (−N ≥ S), past every clamped buckling load of " *
    "the member (proposal 0062 §2.2, Appendix A.8); the state is past buckling.", (;)))
