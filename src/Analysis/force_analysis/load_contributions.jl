# =============================================================================
# accumulate_force!  —  TributaryLoad
# =============================================================================

"""
    _tributary_end_moments(element, mA, mB) -> (eA, eB)

End moments of a load whose fixed-fixed end moment magnitudes are `mA` and
`mB`, after the element's releases. The carry-over is the one
[`q`](@ref) applies to the fixed-end forces, so the recovered field and the
assembled load vector describe the same member.
"""
_tributary_end_moments(::Element{FixedFixed}, mA, mB) = (mA, mB)
_tributary_end_moments(::Element{FreeFixed}, mA, mB) = (0.0, mB + mA / 2)
_tributary_end_moments(::Element{FixedFree}, mA, mB) = (mA + mB / 2, 0.0)
_tributary_end_moments(::Element{FreeFree}, mA, mB) = (0.0, 0.0)
_tributary_end_moments(::Element{Joist}, mA, mB) = (0.0, 0.0)

"""
    _segment_partial_integrals(a, b, wa, wb, x) -> (F, Fm)

For `w(ξ)` linear from `wa` at `a` to `wb` at `b`, the integrals up to station
`x`: `F = ∫ w dξ` and `Fm = ∫ w (x - ξ) dξ`, both over `[a, min(x, b)]`.
"""
@inline function _segment_partial_integrals(a, b, wa, wb, x)
    x <= a && return (0.0, 0.0)
    k = (wb - wa) / (b - a)
    T = min(x, b) - a
    D = x - a
    F = wa * T + k * T^2 / 2
    Fm = wa * (D * T - T^2 / 2) + k * (D * T^2 / 2 - T^3 / 3)
    return (F, Fm)
end

"""
Accumulate the internal forces caused by a TributaryLoad to the current element.
`magof(load)` is the load's profile and pressure in the form of [`_load_magnitude`](@ref)
(the load's own by default; the demand tangent passes a function giving it in dual numbers).

The load is piecewise linear in intensity. Each segment is integrated exactly:
the simple-span field `Ra x - ∫ w (x - ξ) dξ`, minus the end moments of the
element's release, interpolated linearly. The fixed-fixed end moments are the
same integrals as the fixed-end forces ([`_fem_uniform_partial`](@ref),
[`_fem_triangular_partial`](@ref)). Sign conventions match the `LineLoad`
method: a uniform tributary load gives the same field as the equal `LineLoad`. The
load's distributed moment, if any, adds its field ([`_accumulate_couple!`](@ref)),
including the torque `T`.
"""
function accumulate_force!(load::TributaryLoad,
    xvals::AbstractVector,
    P::AbstractVector,
    My::AbstractVector,
    Vy::AbstractVector,
    Mz::AbstractVector,
    Vz::AbstractVector,
    T::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude)

    mag = magof(load)
    L = ep.L
    d1, d2, d3 = load.direction
    ux, uy, uz = _rotate_to_local(ep.Rv, d1, d2, d3)
    w = mag.widths .* mag.pressure
    positions = mag.positions
    z = zero(promote_type(typeof(L), eltype(w), eltype(positions)))

    # Start reaction of the simple span and fixed-fixed end moment magnitudes,
    # per unit load direction.
    Ra = z
    mA = z
    mB = z
    for i in 1:(length(positions) - 1)
        a = positions[i] * L
        b = positions[i + 1] * L
        ℓ = b - a
        ℓ < 1e-12 && continue
        wa, wb = w[i], w[i + 1]
        k = (wb - wa) / ℓ
        Ra += (wa * ℓ + k * ℓ^2 / 2) -
              (wa * (a * ℓ + ℓ^2 / 2) + k * (a * ℓ^2 / 2 + ℓ^3 / 3)) / L
        u = _fem_uniform_partial(L, a, b, wa)
        t = _fem_triangular_partial(L, a, b, wb - wa)
        mA -= u.M_A + t.M_A
        mB += u.M_B + t.M_B
    end
    eA, eB = _tributary_end_moments(load.element, mA, mB)
    Vend = (eA - eB) / L

    @inbounds for (j, x) in enumerate(xvals)
        F = z
        Fm = z
        for i in 1:(length(positions) - 1)
            a = positions[i] * L
            b = positions[i + 1] * L
            (b - a) < 1e-12 && continue
            Fi, Fmi = _segment_partial_integrals(a, b, w[i], w[i + 1], x)
            F += Fi
            Fm += Fmi
        end
        M = Ra * x - Fm - (eA * (1 - x / L) + eB * x / L)
        V = Ra - F + Vend
        P[j]  += ux * (Ra - F)
        My[j] += uy * M
        Vy[j] += uy * V
        Mz[j] += uz * M
        Vz[j] += uz * V
    end
    isempty(mag.moment_positions) || _accumulate_couple!(load, xvals, My, Vy, Mz, Vz, T, ep, mag)
    return nothing
end

"""
    _accumulate_couple!(load::TributaryLoad, xvals, My, Vy, Mz, Vz, T, ep, mag)

Add the internal forces of the load's distributed moment (`mag.moments .* mag.pressure`
at `mag.moment_positions`, [`_load_magnitude`](@ref)) (`_fem_couple!`, whose
derivation this follows) at the stations `xvals`.

- Torque: `T(x) = T_A′ − ∫₀ˣ t`, `T_A′` the start share after the release.
- Bending: the moment is that of the equivalent transverse loads (`_couple_piece`) on
  the simple span less the released end moments, as for the force part above. The
  shear is `V = V_eq − m(x)` (plane x–y; `+ m_y` in x–z). The equivalent load up to `x`
  is `F(x) = ∫₀ˣ g = ∓m(x⁻)` (it integrates m′), so `V_eq − m = Ra + Vend`: a couple
  carries no transverse force, so the shear is constant along the member.

Signs as the force part: the code's `Vy`, `My` (`Vz`, `Mz`) are −1 × the field of a
unit load along local +y (+z), so a load `Δ` along +y adds `−Δ ×` its field.
"""
function _accumulate_couple!(load::TributaryLoad{R}, xvals, My, Vy, Mz, Vz, T, ep::ElementProps,
                             mag) where {R}
    L, R3 = ep.L, ep.Rv
    mpos, ms, p = mag.moment_positions, mag.moments, mag.pressure
    n = length(mpos)
    z = zero(promote_type(typeof(L), eltype(R3), eltype(mpos), eltype(eltype(ms)), typeof(p)))
    # Simple-span start reactions, fixed-fixed end moment magnitudes, end torques.
    Ray = Raz = mAy = mBy = mAz = mBz = TA = TB = z
    for k in 0:n
        a, b, Δy, Δz, ta, tb = _couple_piece(R3, mpos, ms, p, L, k)
        c = (a + b) / 2
        Ray += Δy * (L - c) / L
        Raz += Δz * (L - c) / L
        _, _, MA, MB = _spread_fem(L, a, b, Δy)
        mAy -= MA; mBy += MB
        _, _, MA, MB = _spread_fem(L, a, b, Δz)
        mAz -= MA; mBz += MB
        NA, NB = _fem_axial_partial(L, a, b, ta, tb - ta, 0.0)
        TA += NA; TB += NB
    end
    eAy, eBy = _tributary_end_moments(load.element, mAy, mBy)
    eAz, eBz = _tributary_end_moments(load.element, mAz, mBz)
    # The start torque after the release, read from the rule assembly applies (`_q_release`).
    tq = zeros(typeof(z), 12); tq[4] = -TA; tq[10] = -TB
    TA′ = -_q_release(R, tq, L)[4]
    Vy0 = Ray + (eAy - eBy) / L
    Vz0 = Raz + (eAz - eBz) / L
    @inbounds for (j, x) in enumerate(xvals)
        # ∫₀ˣ g (x − ξ) dξ of each equivalent load (a piece at a counts for x > a), ∫₀ˣ t.
        Fmy = Fmz = Tx = z
        for k in 0:n
            a, b, Δy, Δz, ta, tb = _couple_piece(R3, mpos, ms, p, L, k)
            x > a || continue
            φ = b > a ? min((x - a) / (b - a), 1.0) : 1.0
            arm = x - (a + min(x, b)) / 2
            Fmy += φ * Δy * arm
            Fmz += φ * Δz * arm
            b - a < 1e-12 || (Tx += _segment_partial_integrals(a, b, ta, tb, x)[1])
        end
        My[j] -= Ray * x - Fmy - (eAy * (1 - x / L) + eBy * x / L)
        Mz[j] -= Raz * x - Fmz - (eAz * (1 - x / L) + eBz * x / L)
        Vy[j] -= Vy0
        Vz[j] -= Vz0
        T[j] += TA′ - Tx
    end
    return nothing
end


# =============================================================================
# accumulate_force!  —  LineLoad
# =============================================================================

"""
Accumulate the internal forces caused by a LineLoad of global intensity `magof(load)` (N/m;
the load's `value` by default) to the current element.
"""
function accumulate_force!(load::LineLoad,
    xvals::AbstractVector,
    P::AbstractVector,
    My::AbstractVector,
    Vy::AbstractVector,
    Mz::AbstractVector,
    Vz::AbstractVector,
    T::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude)

    mag = magof(load)
    L = ep.L

    v1 = mag[1]
    v2 = mag[2]
    v3 = mag[3]
    wx, wy, wz = _rotate_to_local(ep.Rv, v1, v2, v3)

    @inbounds for (j, x) in enumerate(xvals)
        P[j]  += PLine(wx, L, x)
        My[j] += MLine(load.element, wy, L, x)
        Vy[j] += VLine(load.element, wy, L, x)
        Mz[j] += MLine(load.element, wz, L, x)
        Vz[j] += VLine(load.element, wz, L, x)
    end
end


# =============================================================================
# accumulate_force!  —  PointLoad
# =============================================================================

"""
Accumulate the internal forces caused by a PointLoad of global force `magof(load)` (N; the
load's `value` by default) at its `position` to the current element.
"""
function accumulate_force!(load::PointLoad,
    xvals::AbstractVector,
    P::AbstractVector,
    My::AbstractVector,
    Vy::AbstractVector,
    Mz::AbstractVector,
    Vz::AbstractVector,
    T::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude)

    mag = magof(load)
    L = ep.L
    frac = load.position

    v1 = mag[1]
    v2 = mag[2]
    v3 = mag[3]
    px, py, pz = _rotate_to_local(ep.Rv, v1, v2, v3)

    @inbounds for (j, x) in enumerate(xvals)
        P[j]  += PPoint(px, L, x, frac)
        My[j] += MPoint(load.element, py, L, x, frac)
        Vy[j] += VPoint(load.element, py, L, x, frac)
        Mz[j] += MPoint(load.element, pz, L, x, frac)
        Vz[j] += VPoint(load.element, pz, L, x, frac)
    end
end


# =============================================================================
# accumulate_force!  —  GravityLoad
# =============================================================================

"""
Accumulate the internal forces caused by a GravityLoad (self-weight) to the current element.
GravityLoad applies a distributed load equal to ρ * A * g in the global -Z direction, with
A = `ep.A` and g = `magof(load)` (the load's `factor` by default).
"""
function accumulate_force!(load::GravityLoad,
    xvals::AbstractVector,
    P::AbstractVector,
    My::AbstractVector,
    Vy::AbstractVector,
    Mz::AbstractVector,
    Vz::AbstractVector,
    T::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude)

    element = load.element
    L = ep.L

    ρ = element.section.ρ
    A = ep.A
    g = magof(load)
    w_mag = ρ * A * g

    wx, wy, wz = _rotate_to_local(ep.Rv, 0.0, 0.0, -w_mag)

    @inbounds for (j, x) in enumerate(xvals)
        P[j]  += PLine(wx, L, x)
        My[j] += MLine(element, wy, L, x)
        Vy[j] += VLine(element, wy, L, x)
        Mz[j] += MLine(element, wz, L, x)
        Vz[j] += VLine(element, wz, L, x)
    end
end
