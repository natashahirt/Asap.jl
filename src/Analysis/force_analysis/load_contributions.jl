# =============================================================================
# accumulate_force!  —  TributaryLoad
# =============================================================================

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
    _trib_span(L, positions, w, z) -> (Ra, mA, mB)

For a load of intensity `w[i]` (linear between the normalized breakpoints `positions`)
on a member of length `L`: the start reaction `Ra` of the simple span and the magnitudes
`mA`, `mB` of the Bernoulli–Euler fixed-fixed end moments (`_fem_linear_partial`), in
the form of the fields here (a load along local −y or −z). `z` is the zero of the
number type.
"""
function _trib_span(L, positions, w, z)
    Ra = mA = mB = z
    for i in 1:(length(positions) - 1)
        a = positions[i] * L
        b = positions[i + 1] * L
        ℓ = b - a
        ℓ < 1e-12 && continue
        wa, wb = w[i], w[i + 1]
        k = (wb - wa) / ℓ
        Ra += (wa * ℓ + k * ℓ^2 / 2) -
              (wa * (a * ℓ + ℓ^2 / 2) + k * (a * ℓ^2 / 2 + ℓ^3 / 3)) / L
        _, _, MA, MB = _fem_linear_partial(L, a, b, wa, wb)
        mA -= MA
        mB += MB
    end
    return Ra, mA, mB
end

"""`(F, Fm)` of the load of [`_trib_span`](@ref) up to station `x`: `∫₀ˣ w` and
`∫₀ˣ w (x − ξ) dξ` (`_segment_partial_integrals`, summed over the segments)."""
@inline function _trib_partials(L, positions, w, x, z)
    F = Fm = z
    for i in 1:(length(positions) - 1)
        a = positions[i] * L
        b = positions[i + 1] * L
        (b - a) < 1e-12 && continue
        Fi, Fmi = _segment_partial_integrals(a, b, w[i], w[i + 1], x)
        F += Fi
        Fm += Fmi
    end
    return F, Fm
end

"""
    _field_end_moments(R, mA, mB, L, Φ) -> (eA_y, eB_y, eA_z, eB_z)

End moments of the internal-force field of a transverse load whose Bernoulli–Euler
fixed-fixed end moments have magnitudes `mA` (start) and `mB` (end), in the form of the
fields here (a unit load along local −y or −z, `_to_local_flip_yz`), after the shear
correction and the release of a member with shear parameters `Φ = (Φy, Φz)`, by the rule
the assembly applies (`_q_release`): for a load along y (plane x–y) and along z (plane
x–z). The slots hold the fixed-end moments as `_fem_linear_segment!` writes them: start
−mA, end mB in 6/12; the opposite sign in 5/11.
"""
@inline function _field_end_moments(::Type{R}, mA, mB, L, Φ) where {R}
    z = zero(promote_type(typeof(mA), typeof(mB)))
    qr = _q_release(R, (z, z, z, z, mA, -mA, z, z, z, z, -mB, mB), L, Φ, (z, z))
    return -qr[6], qr[12], qr[5], -qr[11]
end

"""
    _add_shear_field!(xvals, Mz, Vy, My, Vz, R, mA, mB, wy, wz, L, Φ)

Add to the fields of a line or point load (whose closed forms in `force_functions.jl` are
Bernoulli–Euler) the change that shear deformation makes on a Timoshenko member: the
simple-span part is statics and does not change; the end moments do
([`_field_end_moments`](@ref) at `Φ` minus at zero), so the moment changes linearly
between them and the shear by their constant slope. `mA`, `mB`: the fixed-fixed end
moment magnitudes per unit load; `wy`, `wz` the load in the form of `_to_local_flip_yz`.
"""
@inline function _add_shear_field!(xvals, Mz, Vy, My, Vz, ::Type{R}, mA, mB, wy, wz, L, Φ) where {R}
    eAy, eBy, eAz, eBz = _field_end_moments(R, mA, mB, L, Φ)
    bAy, bBy, bAz, bBz = _field_end_moments(R, mA, mB, L, (zero(Φ[1]), zero(Φ[2])))
    dAy, dBy, dAz, dBz = eAy - bAy, eBy - bBy, eAz - bAz, eBz - bBz
    @inbounds for (j, x) in enumerate(xvals)
        Mz[j] -= wy * (dAy * (1 - x / L) + dBy * x / L)
        Vy[j] += wy * (dAy - dBy) / L
        My[j] -= wz * (dAz * (1 - x / L) + dBz * x / L)
        Vz[j] += wz * (dAz - dBz) / L
    end
    return nothing
end

"""
Accumulate the internal forces caused by a TributaryLoad to the current element.
`magof(load)` is the load's profile and pressure in the form of [`_load_magnitude`](@ref)
(the load's own by default; the demand tangent passes a function giving it in dual numbers).

The load is piecewise linear in intensity. Each segment is integrated exactly:
the simple-span field `Ra x - ∫ w (x - ξ) dξ`, minus the end moments of the
element's release and shear deformation (per plane, [`_field_end_moments`](@ref)),
interpolated linearly. The fixed-fixed end moments are the
same integrals as the fixed-end forces ([`_fem_linear_partial`](@ref)). Sign conventions match the `LineLoad`
method: a uniform tributary load gives the same field as the equal `LineLoad`. The
load's distributed moment, if any, adds its field ([`_accumulate_couple!`](@ref)),
including the torque `T`.
"""
function accumulate_force!(load::TributaryLoad{R},
    xvals::AbstractVector,
    P::AbstractVector,
    Mz::AbstractVector,
    Vy::AbstractVector,
    My::AbstractVector,
    Vz::AbstractVector,
    T::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude) where {R}

    mag = magof(load)
    L = ep.L
    d1, d2, d3 = load.direction
    ux, uy, uz = _to_local_flip_yz(ep.Rv, d1, d2, d3)
    w = mag.widths .* mag.pressure
    positions = mag.positions
    z = zero(promote_type(typeof(L), eltype(w), eltype(positions)))

    Ra, mA, mB = _trib_span(L, positions, w, z)
    # End moments after the shear correction and the element's release, by the rule the
    # assembly applies (`_q_release`), so the recovered field and the assembled load
    # vector describe the same member. Per plane, from the same magnitudes:
    eAy, eBy, eAz, eBz = _field_end_moments(R, mA, mB, L, _shear_params(ep))
    Vendy = (eAy - eBy) / L
    Vendz = (eAz - eBz) / L

    @inbounds for (j, x) in enumerate(xvals)
        F, Fm = _trib_partials(L, positions, w, x, z)
        M0 = Ra * x - Fm
        V0 = Ra - F
        P[j]  += ux * (Ra - F)
        Mz[j] += uy * (M0 - (eAy * (1 - x / L) + eBy * x / L))
        Vy[j] += uy * (V0 + Vendy)
        My[j] += uz * (M0 - (eAz * (1 - x / L) + eBz * x / L))
        Vz[j] += uz * (V0 + Vendz)
    end
    isempty(mag.moment_positions) || _accumulate_couple!(load, xvals, Mz, Vy, My, Vz, T, ep, mag)
    return nothing
end

"""
    _couple_ends(R, R3, mpos, ms, p, L, Φ, z) -> (Ray, Raz, eAy, eBy, eAz, eBz, TA′)

For the moment profile `ms .* p` at `mpos` on a member of length `L` (direction cosines
`R3`, release `R`, shear parameters `Φ`): the simple-span start reactions of its
equivalent loads along +y and +z (`_couple_piece`), the end moments of the y and z fields
after the shear correction and the release, and the start torque, by the rule the
assembly applies (`_q_release`). The slots hold the fixed-end moments of `_fem_spread!`:
the loads along y (plane x–y) in 6/12 as start −mA, end mB; those along z (plane x–z) in
5/11 with the opposite sign; with the couple's totals (`_couple_total`).
"""
function _couple_ends(::Type{R}, R3, mpos, ms, p, L, Φ, z) where {R}
    Ray = Raz = mAy = mBy = mAz = mBz = TA = TB = z
    for k in 0:length(mpos)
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
    qr = _q_release(R, (z, z, z, -TA, mAz, -mAy, z, z, z, -TB, -mBz, mBy), L, Φ,
                    _couple_total(R3, mpos, ms, p, L))
    return Ray, Raz, -qr[6], qr[12], qr[5], -qr[11], -qr[4]
end

"""
    _accumulate_couple!(load::TributaryLoad, xvals, Mz, Vy, My, Vz, T, ep, mag)

Add the internal forces of the load's distributed moment (`mag.moments .* mag.pressure`
at `mag.moment_positions`, [`_load_magnitude`](@ref)) (`_fem_couple!`, whose
derivation this follows) at the stations `xvals`.

- Torque: `T(x) = T_A′ − ∫₀ˣ t`, `T_A′` the start share after the release.
- Bending: the moment is that of the equivalent transverse loads (`_couple_piece`) on
  the simple span less the released end moments, as for the force part above. The
  shear is `V = V_eq − m(x)` (plane x–y; `+ m_y` in x–z). The equivalent load up to `x`
  is `F(x) = ∫₀ˣ g = ∓m(x⁻)` (it integrates m′), so `V_eq − m = Ra + Vend`: a couple
  carries no transverse force, so the shear is constant along the member.

Signs as the force part: the code's `Vy`, `Mz` (`Vz`, `My`) are −1 × the field of a
unit load along local +y (+z), so a load `Δ` along +y adds `−Δ ×` its field.
"""
function _accumulate_couple!(load::TributaryLoad{R}, xvals, Mz, Vy, My, Vz, T, ep::ElementProps,
                             mag) where {R}
    L, R3 = ep.L, ep.Rv
    mpos, ms, p = mag.moment_positions, mag.moments, mag.pressure
    n = length(mpos)
    z = zero(promote_type(typeof(L), eltype(R3), eltype(mpos), eltype(eltype(ms)), typeof(p)))
    Ray, Raz, eAy, eBy, eAz, eBz, TA′ = _couple_ends(R, R3, mpos, ms, p, L, _shear_params(ep), z)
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
        Mz[j] -= Ray * x - Fmy - (eAy * (1 - x / L) + eBy * x / L)
        My[j] -= Raz * x - Fmz - (eAz * (1 - x / L) + eBz * x / L)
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
the load's `value` by default) to the current element: the closed forms of
`force_functions.jl`, plus on a Timoshenko member the shear change ([`_add_shear_field!`](@ref)).
"""
function accumulate_force!(load::LineLoad{R},
    xvals::AbstractVector,
    P::AbstractVector,
    Mz::AbstractVector,
    Vy::AbstractVector,
    My::AbstractVector,
    Vz::AbstractVector,
    T::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude) where {R}

    mag = magof(load)
    L = ep.L
    el = load.element::Element{R}   # concrete: the release kernels dispatch statically

    v1 = mag[1]
    v2 = mag[2]
    v3 = mag[3]
    wx, wy, wz = _to_local_flip_yz(ep.Rv, v1, v2, v3)

    @inbounds for (j, x) in enumerate(xvals)
        P[j]  += PLine(wx, L, x)
        Mz[j] += MLine(el, wy, L, x)
        Vy[j] += VLine(el, wy, L, x)
        My[j] += MLine(el, wz, L, x)
        Vz[j] += VLine(el, wz, L, x)
    end
    Φ = _shear_params(ep)
    if !(iszero(Φ[1]) && iszero(Φ[2]))
        _, _, MA, MB = _fem_linear_partial(L, zero(L), L, one(L), one(L))
        _add_shear_field!(xvals, Mz, Vy, My, Vz, R, -MA, MB, wy, wz, L, Φ)
    end
    return nothing
end


# =============================================================================
# accumulate_force!  —  PointLoad
# =============================================================================

"""
Accumulate the internal forces caused by a PointLoad of global force `magof(load)` (N; the
load's `value` by default) at its `position` to the current element: the closed forms of
`force_functions.jl`, plus on a Timoshenko member the shear change ([`_add_shear_field!`](@ref)).
"""
function accumulate_force!(load::PointLoad{R},
    xvals::AbstractVector,
    P::AbstractVector,
    Mz::AbstractVector,
    Vy::AbstractVector,
    My::AbstractVector,
    Vz::AbstractVector,
    T::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude) where {R}

    mag = magof(load)
    L = ep.L
    frac = load.position
    el = load.element::Element{R}   # concrete: the release kernels dispatch statically

    v1 = mag[1]
    v2 = mag[2]
    v3 = mag[3]
    px, py, pz = _to_local_flip_yz(ep.Rv, v1, v2, v3)

    @inbounds for (j, x) in enumerate(xvals)
        P[j]  += PPoint(px, L, x, frac)
        Mz[j] += MPoint(el, py, L, x, frac)
        Vy[j] += VPoint(el, py, L, x, frac)
        My[j] += MPoint(el, pz, L, x, frac)
        Vz[j] += VPoint(el, pz, L, x, frac)
    end
    Φ = _shear_params(ep)
    if !(iszero(Φ[1]) && iszero(Φ[2]))
        _, _, MA, MB = _unit_point_fem(L, frac * L)
        _add_shear_field!(xvals, Mz, Vy, My, Vz, R, -MA, MB, py, pz, L, Φ)
    end
    return nothing
end

