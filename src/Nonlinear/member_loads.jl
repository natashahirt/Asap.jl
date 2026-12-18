#=
Exact fixed-end forces and in-span field of the beam-column element (0062 §2.6, §2.7)
====================================================================================

Per bending plane, in ψ-form end data (v₁, ψ₁, v₂, ψ₂) (ψ the section rotation; x–y plane
ψ = θz, x–z plane ψ = −θy), at a constant axial force N (tension positive):

- Fixed-end forces by reciprocity (A.9): Q_i(N) = −∫ [q H_v,i + m H_ψ,i] dx, point force F at
  a: −F H_v,i(a). H_i are the exact shapes of A.9 for a unit end value i. Element end forces
  are K(N) d + Q(N).
- Released ends: condensation of the same K(N) (zero end moment at each released rotation).
- In-span field: the deflection at a station x is the displacement of a node at x of the
  member split there into two exact elements (each with its own K(N) and Q(N) of the loads on
  it), condensed from the member's end values. The exact element is exact for any split, so
  this is the stationary field of A.10, D(x) = H_v(x; N)u_e + w_q(x; N).

The shapes (A.9; ξ = x − L/2 = (L/2)η, z = t² = k²L²/4, α = 1 + cz, c = Φ/3):

    v̂_s = α(cos kξ − cos t)/(k sin t)        ψ̂_s = −sin kξ/sin t
    v̂_a = αÃ(sin kξ/k − ξ sin t/t)            ψ̂_a = Ã(cos kξ − α sin t/t),  Ã = 1/(cos t − α sin t/t)

are evaluated through the Stumpff functions c_n(w) = Σ_j (−w)^j/(2j + n)!, entire in w and
even in k (tension is w < 0), with G_n(η) := ηⁿ c_n(zη²) (G_n′ = G_{n−1}):

    v̂_s = α(L/2)(c₂(z) − G₂)/c₁(z)           ψ̂_s = −G₁/c₁(z)
    v̂_a = −α(L/2)(η c₃(z) − G₃)/D             ψ̂_a = 1 − (c₂(z) − G₂)/D,   D = c₂ − c₃ + c·c₁ = c₁(h + c)

(cos u = 1 − u²c₂, sin u/u = c₁, Ã = −1/(zD)): no division by z or k, so N → 0 is regular
and gives the cubic (Timoshenko) shapes. The integrals of a linear load against them are
G_{n+1}, G_{n+2} at the segment ends (no quadrature). ENGINEERING JUDGMENT: Appendix A.9 of
0062 (the reciprocity derivation) and this file's rewriting in c_n; tested against the
BigFloat ODE oracle (T10), the A.9 uniform-load closed form and the first-order kernels at
N → 0.
=#

# -----------------------------------------------------------------------------
# Stumpff functions
# -----------------------------------------------------------------------------

"""1/(2j + n)! for n = 0…5 (rows) and j = 0…11: the series of `_stumpff`."""
const _STUMPFF_COEFFS = ntuple(n -> ntuple(j -> 1 / factorial(big(2(j - 1) + n - 1)) |> Float64, 12), 6)

"""|w| at or below which `_stumpff` sums the series (|w| = 4: twelve terms reach 1e-20 of
c₅; above it the closed form loses at most a factor ~6 to cancellation in c₅)."""
const _STUMPFF_SERIES_RADIUS = 4.0

"""
    _stumpff(w) -> (c₀, c₁, c₂, c₃, c₄, c₅)

The Stumpff functions c_n(w) = Σ_j (−w)^j/(2j + n)! (c₀ = cos√w, c₁ = sin√w/√w; w < 0: cosh,
sinh), by the series for |w| ≤ 4, else the closed forms of c₀, c₁ and c_{n+2} = (1/n! − c_n)/w.
Generic in the number type (dual numbers pass through).
"""
@inline function _stumpff(w)
    if abs(w) <= _STUMPFF_SERIES_RADIUS
        x = -w
        return ntuple(n -> evalpoly(x, _STUMPFF_COEFFS[n]), 6)
    end
    if w > 0
        s = sqrt(w)
        c0, c1 = cos(s), sin(s) / s
    else
        s = sqrt(-w)
        c0, c1 = cosh(s), sinh(s) / s
    end
    c2 = (1 - c0) / w
    c3 = (1 - c1) / w
    return (c0, c1, c2, c3, (1 / 2 - c2) / w, (1 / 6 - c3) / w)
end

"""G₀…G₅ at η: G_n = ηⁿ c_n(zη²)."""
@inline function _stumpff_G(z, η)
    c = _stumpff(z * η^2)
    η2 = η * η
    return (c[1], η * c[2], η2 * c[3], η2 * η * c[4], η2 * η2 * c[5], η2 * η2 * η * c[6])
end

# -----------------------------------------------------------------------------
# One plane at N
# -----------------------------------------------------------------------------

"""
    _load_plane(EI, L, Φ, N) -> (L, α, z, c₁, c₂, c₃, D)

The constants of the A.9 shapes of one bending plane of length `L` at the axial force `N`:
α = 1/(1 + N/S), z = −NL²/(4EI(1 + N/S)), c_n = c_n(z), D = c₂ − c₃ + (Φ/3)c₁. The caller
checks the Engesser range first ([`_engesser_ratio`](@ref)).
"""
@inline function _load_plane(EI, L, Φ, N)
    r = _engesser_ratio(EI, L, Φ, N)
    z = -N * L^2 / (4 * EI * r)
    c = _stumpff(z)
    return (L = L, α = 1 / r, z = z, c1 = c[2], c2 = c[3], c3 = c[4],
            D = c[3] - c[4] + Φ / 3 * c[2])
end

"""H_v,1…4 at η ∈ [−1, 1] (the deflection of the four unit end values, A.9)."""
@inline function _plane_Hv(p, η)
    G = _stumpff_G(p.z, η)
    S2 = p.c2 - G[3]
    A3 = η * p.c3 - G[4]
    vs = p.α * p.L / 2 * S2 / p.c1          # v̂_s
    va = -p.α * p.L / 2 * A3 / p.D          # v̂_a
    return ((1 - η) / 2 + va / p.L, (vs + va) / 2, (1 + η) / 2 - va / p.L, (va - vs) / 2)
end

"""
    _plane_segment_Q(p, ηm, h, ya, yb, couple::Bool) -> NTuple{4}

`−∫ w H_{v or ψ},i dx` over η ∈ [ηm − h, ηm + h] of the plane `p` (midpoint and half-length
given, so a short segment's length is not rounded through its ends) for an intensity linear
in η from `ya` to `yb`: a transverse force along +v (N/m; `couple = false`) or a couple in the sense of
ψ (N·m/m; `couple = true`). About the segment midpoint ηm, with u = η − ηm ∈ [−h, h],
w = w̄ + w′u and the addition theorem of the G_n (from G₀(ηm + u) = G₀g₀ − zG₁g₁ and
G_n′ = G_{n−1}; g_j(u) = uʲc_j(zu²), G_n at ηm):

    G₁(ηm + u) = G₁g₀ + G₀g₁,   G₂(ηm + u) = G₂ + G₁g₁ + G₀g₂,   G₃(ηm + u) = G₃ + G₂u + G₁g₂ + G₀g₃

so ∫ w G_n dη is a sum of products of G_n(ηm) and local terms in h (the odd parts vanish):

    ∫wG₁ = 2w̄G₁g₁ + 2w′G₀h³(c₂ − c₃),   ∫wG₂ = 2w̄(G₂h + G₀g₃) + 2w′G₁h³(c₂ − c₃),
    ∫wG₃ = 2w̄(G₃h + G₁g₃) + w′((2/3)G₂h³ + 2G₀h⁵(c₄ − c₅))

(c_j at zh²). No difference G(ηb) − G(ηa) is formed, so a short segment loses nothing.
"""
@inline function _plane_segment_Q(p, ηm, h, ya, yb, couple::Bool)
    w̄ = (ya + yb) / 2
    w′ = (yb - ya) / (2h)
    G = _stumpff_G(p.z, ηm)                      # G₀…G₃ at ηm (indices 1…4)
    g = _stumpff(p.z * h^2)                      # c_j(zh²)
    h3 = h^3
    g1, g3 = h * g[2], h3 * g[4]
    d23 = h3 * (g[3] - g[4])                     # h g₂(h) − g₃(h)
    I0 = 2h * w̄                                  # ∫ w dη
    I1 = 2h * w̄ * ηm + w′ * 2h3 / 3              # ∫ w η dη
    S2 = 2w̄ * (h * (p.c2 - G[3]) - G[1] * g3) - 2w′ * G[2] * d23   # ∫ w (c₂(z) − G₂) dη
    J = p.L / 2                                  # dx = (L/2) dη
    if couple
        G1 = 2w̄ * G[2] * g1 + 2w′ * G[1] * d23       # ∫ w G₁ dη
        return (J * S2 / (p.D * p.L),
                -J * (I0 - G1 / p.c1 - S2 / p.D) / 2,
                -J * S2 / (p.D * p.L),
                -J * (I0 + G1 / p.c1 - S2 / p.D) / 2)
    end
    A3 = 2w̄ * (h * (ηm * p.c3 - G[4]) - G[2] * g3) +           # ∫ w (η c₃(z) − G₃) dη
         w′ * (2h3 / 3 * (p.c3 - G[3]) - 2 * G[1] * h3 * h^2 * (g[5] - g[6]))
    k = p.α / 2
    return (-J * ((I0 - I1) / 2 - k * A3 / p.D),
            -J * k * p.L / 2 * (S2 / p.c1 - A3 / p.D),
            -J * ((I0 + I1) / 2 + k * A3 / p.D),
            J * k * p.L / 2 * (A3 / p.D + S2 / p.c1))
end

# -----------------------------------------------------------------------------
# Loads as pieces in the two planes
# -----------------------------------------------------------------------------

"""`R3·v` (local components of a global 3-vector or 3-tuple)."""
@inline _rot3(R3, v) = (R3[1, 1] * v[1] + R3[1, 2] * v[2] + R3[1, 3] * v[3],
                       R3[2, 1] * v[1] + R3[2, 2] * v[2] + R3[2, 3] * v[3],
                       R3[3, 1] * v[1] + R3[3, 2] * v[2] + R3[3, 3] * v[3])

"""
    _foreach_load_piece(f, load, L, R3, mag = _load_magnitude(load))

Calls `f(kind, xa, xb, ya, yb, za, zb)` for each piece of `load` with data `mag` (the form of
[`_load_magnitude`](@ref); dual numbers in the sensitivities) on a member of length `L`
(direction cosines `R3`), in member coordinates (m from the start): `kind = 0` a point force
at `xa = xb` with components `ya` along local +y and `za` along +z (N); `kind = 1` a force
linear from `(ya, za)` at `xa` to `(yb, zb)` at `xb` (N/m); `kind = 2` a couple linear over
`[xa, xb]` in the sense of ψ of each plane (`y` entries: m_z for the x–y plane, `z` entries:
−m_y for the x–z plane; N·m/m). Axial loads and torques are not pieces (their fixed-end
forces do not depend on N).
"""
function _foreach_load_piece(f, load::PointLoad, L, R3, mag = _load_magnitude(load))
    v = _rot3(R3, mag)
    a = load.position * L
    f(0, a, a, v[2], v[2], v[3], v[3])
end

function _foreach_load_piece(f, load::LineLoad, L, R3, mag = _load_magnitude(load))
    w = _rot3(R3, mag)
    f(1, zero(L), L, w[2], w[2], w[3], w[3])
end

function _foreach_load_piece(f, load::TributaryLoad, L, R3, mag = _load_magnitude(load))
    d = _rot3(R3, load.direction)
    w = mag.widths .* mag.pressure
    pos = mag.positions
    for i in 1:(length(pos) - 1)
        pos[i + 1] - pos[i] < 1e-12 && continue      # as `_q_local_trib`
        f(1, pos[i] * L, pos[i + 1] * L, w[i] * d[2], w[i + 1] * d[2], w[i] * d[3], w[i + 1] * d[3])
    end
    mpos = mag.moment_positions
    for k in 1:(length(mpos) - 1)
        _, y0, z0 = _local_moment(R3, mag.moments, k, mag.pressure)
        _, y1, z1 = _local_moment(R3, mag.moments, k + 1, mag.pressure)
        f(2, mpos[k] * L, mpos[k + 1] * L, z0, z1, -y0, -y1)
    end
    return nothing
end

"""The number type of a load's data ([`_load_magnitude`](@ref)): dual in the sensitivities."""
_mag_type(m::Union{AbstractVector, Tuple}) = eltype(m)   # values are tuples since 0060
_mag_type(m::NamedTuple) = promote_type(typeof(m.pressure), eltype(m.positions), eltype(m.widths),
                                        eltype(m.moment_positions), eltype(eltype(m.moments)))

"""
    _window_Q(pl, loads, L, R3, x0, x1, closed_start, mags = map(_load_magnitude, loads)) -> (Qy, Qz)

The fixed-fixed `Q` (ψ-form, 4 per plane) of the parts of `loads` on the window `[x0, x1]` of
the member (a sub-member when the window is not `[0, L]`), from the planes `pl = (py, pz)` of
that window ([`_load_plane`](@ref)). A point force on `x0` counts only when `closed_start`
(so a point force on a split is in one window). Segments are clipped to the window, their
intensities interpolated. `mags` the loads' data ([`_foreach_load_piece`](@ref)).
"""
function _window_Q(pl, loads, L, R3, x0, x1, closed_start::Bool, mags = map(_load_magnitude, loads))
    T = promote_type(typeof(pl[1].z), typeof(pl[2].z), typeof(x0), typeof(x1), typeof(L), eltype(R3),
                     map(_mag_type, mags)...)
    Qy = Ref(ntuple(_ -> zero(T), 4))                # Refs, not reassigned captures (no Core.Box)
    Qz = Ref(ntuple(_ -> zero(T), 4))
    ℓ = x1 - x0
    η(x) = 2 * (x - x0) / ℓ - 1
    for (load, mag) in zip(loads, mags)
        _foreach_load_piece(load, L, R3, mag) do kind, xa, xb, ya, yb, za, zb
            if kind == 0
                (xa > x0 || (closed_start && xa == x0)) && xa <= x1 || return nothing
                Hy = _plane_Hv(pl[1], η(xa))
                Hz = _plane_Hv(pl[2], η(xa))
                Qy[] = Qy[] .- ya .* Hy
                Qz[] = Qz[] .- za .* Hz
                return nothing
            end
            a, b = max(xa, x0), min(xb, x1)
            b > a || return nothing
            ta, tb = (a - xa) / (xb - xa), (b - xa) / (xb - xa)
            yA, yB = ya + (yb - ya) * ta, ya + (yb - ya) * tb
            zA, zB = za + (zb - za) * ta, za + (zb - za) * tb
            ηm, h = (a + b - 2x0) / ℓ - 1, (b - a) / ℓ
            Qy[] = Qy[] .+ _plane_segment_Q(pl[1], ηm, h, yA, yB, kind == 2)
            Qz[] = Qz[] .+ _plane_segment_Q(pl[2], ηm, h, zA, zB, kind == 2)
            return nothing
        end
    end
    return Qy[], Qz[]
end

# -----------------------------------------------------------------------------
# Plane stiffness and the release condensation
# -----------------------------------------------------------------------------

"""The 4×4 ψ-form plane stiffness `K(N) = D_s aaᵀ + D_a bbᵀ + (N/ℓ)·chord` (A.3; a = (0, 1, 0, −1),
b = (2/ℓ, 1, −2/ℓ, 1)), entry (i, j), from `D_s`, `D_a` of [`_stability_plane`](@ref)."""
@inline function _plane_K(Ds, Da, N, ℓ, i, j)
    a = (0, 1, 0, -1)
    b = (2 / ℓ, 1, -2 / ℓ, 1)
    ch = (1, 0, -1, 0)
    return Ds * a[i] * a[j] + Da * b[i] * b[j] + N / ℓ * ch[i] * ch[j]
end

"""
    _released_rotations(::Type{R}, Q, Ds, Da, N, L, d) -> d

End data `d` (ψ-form 4-tuple) of one plane with the released rotations of release `R`
replaced by those of zero end moment: K(N)d + Q = 0 in the released rows (one row, or the
2×2 of both). `Q` the plane's fixed-fixed fixed-end forces at N.
"""
@inline function _released_rotations(::Type{R}, Q, Ds, Da, N, L, d) where {R}
    s = R <: Union{_FreeFixedBending, FreeFree, Joist}
    e = R <: Union{_FixedFreeBending, FreeFree, Joist}
    K(i, j) = _plane_K(Ds, Da, N, L, i, j)
    r(i) = -(K(i, 1) * d[1] + K(i, 3) * d[3] + Q[i])
    if s && e
        k22, k24, k44 = K(2, 2), K(2, 4), K(4, 4)
        det = k22 * k44 - k24^2
        r2, r4 = r(2), r(4)
        return (d[1], (k44 * r2 - k24 * r4) / det, d[3], (k22 * r4 - k24 * r2) / det)
    elseif s
        return (d[1], (r(2) - K(2, 4) * d[4]) / K(2, 2), d[3], d[4])
    elseif e
        return (d[1], d[2], d[3], (r(4) - K(4, 2) * d[2]) / K(4, 4))
    end
    return d
end

"""
    _condense_plane_Q(::Type{R}, Q, Ds, Da, N, L) -> Q

The fixed-end forces of one plane with the rotations released by `R` condensed out with the
same K(N) (0062 §2.6): the end rotations that make the released moments zero under the load,
`d_r = −K_rr⁻¹Q_r`, give `Q + K[:, r]d_r`, with the released entries exactly zero.
"""
@inline function _condense_plane_Q(::Type{R}, Q, Ds, Da, N, L) where {R}
    R === FixedFixed && return Q
    z0 = zero(eltype(Q))
    d = _released_rotations(R, Q, Ds, Da, N, L, (z0, z0, z0, z0))
    K(i, j) = _plane_K(Ds, Da, N, L, i, j)
    out = ntuple(i -> Q[i] + K(i, 2) * d[2] + K(i, 4) * d[4], 4)
    rel2 = R <: Union{_FreeFixedBending, FreeFree, Joist}
    rel4 = R <: Union{_FixedFreeBending, FreeFree, Joist}
    return (out[1], rel2 ? z0 : out[2], out[3], rel4 ? z0 : out[4])
end

# -----------------------------------------------------------------------------
# Element-level: local fixed-end forces at N, the P-Δ load shift, the in-span field
# -----------------------------------------------------------------------------

"""The two planes of a member of length `ℓ` (x–y with E·Iz, Φy; x–z with E·Iy, Φz) at `N`,
`Φ` the shear parameters at the element's length `L` (scaled by (L/ℓ)² for a sub-member),
and their `(D_s, D_a)`."""
@inline function _member_planes(EI, Φ, L, ℓ, N)
    s = (L / ℓ)^2
    pl = (_load_plane(EI[1], ℓ, Φ[1] * s, N), _load_plane(EI[2], ℓ, Φ[2] * s, N))
    D = (_stability_plane(EI[1], ℓ, Φ[1] * s, N), _stability_plane(EI[2], ℓ, Φ[2] * s, N))
    return pl, ((D[1][1], D[1][2]), (D[2][1], D[2][2]))
end

"""
    _exact_q(load::ElementLoad{R}, N) -> Vector (12)

Local fixed-end forces of a member load at the axial force `N` (0062 §2.6), on the member
line, in the slots of [`q`](@ref): bending by reciprocity with the exact shapes and the
released rotations condensed with K(N); axial and torsion as the first-order kernel (they do
not depend on N).
"""
function _exact_q(load::ElementLoad{R}, N::Real) where {R}
    el = load.element
    return _exact_q_local(R, load, el.length, view(el.R, 1:3, 1:3), _shear_params(el),
                          _frame_EI(el), N, _load_magnitude(load), q(load))
end

"""
    _exact_q_local(R, load, L, R3, Φ, EI, N, mag, q1) -> Vector (12)

The kernel of [`_exact_q`](@ref) on explicit data (generic in the number type, so the
sensitivities pass dual geometry, section, load data `mag` and N): `q1` the first-order
fixed-end forces of the same data, whose axial and torsion slots are kept.
"""
function _exact_q_local(::Type{R}, load, L, R3, Φ, EI, N, mag, q1) where {R}
    pl, D = _member_planes(EI, Φ, L, L, N)
    Qy, Qz = _window_Q(pl, (load,), L, R3, zero(L), L, true, (mag,))
    Qy = _condense_plane_Q(R, Qy, D[1]..., N, L)
    Qz = _condense_plane_Q(R, Qz, D[2]..., N, L)
    q = [q1[1], Qy[1], Qz[1], q1[4], -Qz[2], Qy[2], q1[7], Qy[3], Qz[3], q1[10], -Qz[4], Qy[4]]
    all(isfinite, q) || throw(ArgumentError(
        "fixed-end forces at N = $N N of element (id :$(load.element.id), elementID " *
        "$(load.element.elementID)) are not finite (the stability functions overflow at " *
        "this tension)"))
    return q
end

"""
    _load_q_shift!(dq, element, loads, N) -> dq

`dq = Σ Rᵀ Teᵀ (q(load; N) − q(load))` over `loads` (global, 12): the change of the
element's fixed-end forces from the first-order ones it carries in `element.Q` to those at
the axial force `N` ([`_exact_q`](@ref)). Zero for no loads.
"""
function _load_q_shift!(dq::AbstractVector{Float64}, element::Element, loads, N::Float64)
    fill!(dq, 0.0)
    isempty(loads) && return dq
    d = zeros(12)
    for load in loads
        load isa ElementLoad || continue
        d .+= _offset_q(element, _exact_q(load, N)) .- _offset_q(element, q(load))
    end
    return mul!(dq, transpose(element.R), d)
end

"""
    _pdelta_load_shift!(model, end_forces::Bool) -> dPf

The second-order member-load part of a P-Δ state (0062 §3): for every frame element with
member loads, at its axial force `N` ([`_element_axial_force`](@ref) of the end forces
written for this state), `dq` of [`_load_q_shift!`](@ref) is scattered into the returned
global vector `dPf` (nDOFs), so `Pf + dPf` is `Pf(N)`; with `end_forces`, `R·dq` is also
added to the element's end forces, which are then `R·((K + ΔK_e)u_e + Q_e(N))`.
"""
function _pdelta_load_shift!(model::Model, end_forces::Bool)
    dPf = zeros(model.nDOFs)
    eloads = get_elemental_loads(model)
    dq = Vector{Float64}(undef, 12)
    for element in model.frame_elements
        element isa Element || continue
        loads = eloads[element.elementID]
        isempty(loads) && continue
        _load_q_shift!(dq, element, loads, _element_axial_force(element.forces))
        end_forces && mul!(element.forces, element.R, dq, 1.0, 1.0)
        @inbounds for i in 1:12
            dPf[element.globalID[i]] += dq[i]
        end
    end
    return dPf
end

"""
    _load_q_shift_dN(element, loads, N) -> Vector (12)

∂/∂N of [`_load_q_shift!`](@ref) (global, 12): the P-Δ Jacobian's ∂Q_e/∂N (0062 §3), by one
dual evaluation of the exact kernel in N.
"""
function _load_q_shift_dN(element::Element, loads, N::Float64)
    d = zeros(12)
    Nd = _tangent_number(N, 1.0)
    for load in loads
        load isa ElementLoad || continue
        d .+= _tangent_part.(_offset_q(element, _exact_q(load, Nd)))
    end
    return transpose(element.R) * d
end

"""
    _exact_q_shift_global(load::ElementLoad, xs, xe, mag, props, N) -> 12-vector

`Rᵀ Teᵀ (q(N) − q)` of a member load from explicit end positions, load data, section
properties (as [`_element_load_global`](@ref)) and axial force, generic in the number type:
its tangent part is ∂_p of the P-Δ load shift at fixed u (the change of N with p carried by
the dual `N`).
"""
function _exact_q_shift_global(load::ElementLoad{R}, xs::AbstractVector, xe::AbstractVector,
                               mag, props, N) where {R}
    el = load.element
    L, LCS, Λ = _frame_geometry(xs, xe, el.Ψ)
    R3 = [Λ[1] Λ[2] Λ[3]; Λ[4] Λ[5] Λ[6]; Λ[7] Λ[8] Λ[9]]
    E, G, _, Iz, Iy, _, Ay, Az = props
    Φ = _shear_params(E, G, Iz, Iy, Ay, Az, L)
    q1 = collect(_q_release(R, _q_local_of(load, L, LCS, R3, mag), L, Φ, _couple_total_of(load, L, R3, mag)))
    d = _offset_q(el, _exact_q_local(R, load, L, R3, Φ, (E * Iz, E * Iy), N, mag, q1) .- q1)
    # Rᵀd, R = blockdiag(R3, R3, R3, R3) with R3 = [Λ₁ Λ₂ Λ₃; Λ₄ Λ₅ Λ₆; Λ₇ Λ₈ Λ₉] (`_fill_R12!`)
    Rt(i) = (Λ[1] * d[i] + Λ[4] * d[i + 1] + Λ[7] * d[i + 2],
             Λ[2] * d[i] + Λ[5] * d[i + 1] + Λ[8] * d[i + 2],
             Λ[3] * d[i] + Λ[6] * d[i + 1] + Λ[9] * d[i + 2])
    return [Rt(1)..., Rt(4)..., Rt(7)..., Rt(10)...]
end

"""
    _deflections_exact!(out, element, u_e, loads, xs, ws, N) -> out

[`_deflections!`](@ref) on a second-order state at the axial force `N` (0062 §2.7, A.10): the
axial `Dx` as the first-order kernel (it does not depend on N); `Dy`, `Dz` the exact field. The
released end rotations are those of zero moment under K(N) and the loads; the deflection at a
station `0 < x < L` is the displacement of a node at `x` of the member split there into two
exact elements, condensed from the end values. `ws.a` holds the member-line end displacements,
as after `_deflections!`. Generic in the number type, as `_deflections!`: the P-Δ demand
derivatives ([`pdelta_demand_tangent`](@ref)) pass `u_e`, `N`, the rotation `Rm`, the
properties `ep` and `magof` (each load's data) in dual numbers.
"""
function _deflections_exact!(out, element::Element{R}, u_e::AbstractVector, loads,
                             xs::AbstractVector, ws, N, Rm::AbstractMatrix = element.R,
                             ep = ElementProps(element), magof = _load_magnitude) where {R}
    _deflections!(out, element, u_e, loads, xs, ws, Rm, ep, magof)
    ul = ws.a
    L = ep.L
    R3 = view(Rm, 1:3, 1:3)
    EI, Φ = (ep.E * ep.Iz, ep.E * ep.Iy), _shear_params(ep)
    mags = map(magof, loads)
    pl, D = _member_planes(EI, Φ, L, L, N)
    Q = _window_Q(pl, loads, L, R3, zero(L), L, true, mags)
    d = ntuple(2) do p
        iv1, iψ1, iv2, iψ2, s = p == 1 ? (2, 6, 8, 12, 1.0) : (3, 5, 9, 11, -1.0)
        _released_rotations(R, Q[p], D[p]..., N, L, (ul[iv1], s * ul[iψ1], ul[iv2], s * ul[iψ2]))
    end
    for (j, x) in enumerate(xs)
        if x <= 0
            out.Dy[j], out.Dz[j] = d[1][1], d[2][1]
        elseif x >= L
            out.Dy[j], out.Dz[j] = d[1][3], d[2][3]
        else
            out.Dy[j], out.Dz[j] = _split_deflection(EI, Φ, L, N, loads, R3, x, d, mags)
        end
    end
    return out
end

"""The deflections `(v, w)` at `x` (0 < x < L): the node at `x` of the member split into
`[0, x]` and `[x, L]`, from the end data `d` (ψ-form, per plane) and the loads, by the 2×2
condensation per plane (K_L,end + K_R,start)·d_x = −(K_L,end-start d_start + K_R,start-end d_end
+ Q_L,end + Q_R,start); `mags` the loads' data (`_window_Q`)."""
function _split_deflection(EI, Φ, L, N, loads, R3, x, d, mags)
    plL, DL = _member_planes(EI, Φ, L, x, N)
    plR, DR = _member_planes(EI, Φ, L, L - x, N)
    QL = _window_Q(plL, loads, L, R3, zero(x), x, true, mags)
    QR = _window_Q(plR, loads, L, R3, x, L, false, mags)
    return ntuple(2) do p
        KL(i, j) = _plane_K(DL[p]..., N, x, i, j)
        KR(i, j) = _plane_K(DR[p]..., N, L - x, i, j)
        e = d[p]
        a11 = KL(3, 3) + KR(1, 1); a12 = KL(3, 4) + KR(1, 2); a22 = KL(4, 4) + KR(2, 2)
        r1 = -(KL(3, 1) * e[1] + KL(3, 2) * e[2] + KR(1, 3) * e[3] + KR(1, 4) * e[4] + QL[p][3] + QR[p][1])
        r2 = -(KL(4, 1) * e[1] + KL(4, 2) * e[2] + KR(2, 3) * e[3] + KR(2, 4) * e[4] + QL[p][4] + QR[p][2])
        (a22 * r1 - a12 * r2) / (a11 * a22 - a12^2)
    end
end
