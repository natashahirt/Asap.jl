"""
    _deflections!(out, element, u_e, loads, xs, ws) -> out

The one member-deflection kernel. Writes the local displacements of `element` at the
stations `xs` (m from the start node) into `out = (Dx, Dy, Dz)` (m), for the global
element displacement vector `u_e` (the 12 entries of `u` at `element.globalID`; m, rad)
and the member loads `loads` on the element. Reads no node or model field; `ws` is the
caller's [`_frame_scratch`](@ref).

1. End motion: `ũ = Te·R·u_e` (`Te` only on an eccentric element, so `ũ` is the motion
   of the member ends on the offset line; axial offsets throw, `_member_Te!`), masked
   by `etype2DOF`, with the released ends' rotations from [`release_end_rotations!`](@ref).
   Axial: linear between `ũ₁` and `ũ₇`. Transverse: [`_shape_sum`](@ref) (the Timoshenko
   interpolation; the Hermite cubic for Bernoulli–Euler) through
   `(v₁, θ₁, v₂, θ₂)`, in the local xy plane `(ũ₂, ũ₆, ũ₈, ũ₁₂)` and in the local xz
   plane `(ũ₃, −ũ₅, ũ₉, −ũ₁₁)`.
2. Span terms: each load's particular solution (`accumulatedisp!`), zero at both ends:
   the transverse sag, and the axial stretch `∫₀ˣ N/(EA)` of the load's axial field
   (axial ends are always fixed-fixed, so the axial field is the one the force kernel
   reports; register A-94).

Generic in the number type, as [`_internal_forces_Ku!`](@ref): `demand_tangent` passes
the rotation `Rm`, the properties `ep` and `magof` (each load's data, the form of
[`_load_magnitude`](@ref)) in dual numbers, with `u_e` fixed; `out`, `ws.a` are then dual.
"""
function _deflections!(out, element::Element, u_e::AbstractVector,
                       loads, xs::AbstractVector, ws, Rm::AbstractMatrix = element.R,
                       ep::ElementProps = ElementProps(element), magof = _load_magnitude)
    ul = mul!(ws.a, Rm, u_e)
    Te = _member_Te!(ws, element, "deflections")
    Te === nothing || lmul!(UnitUpperTriangular(Te), ul)
    mask = etype2DOF[typeof(element)]
    @inbounds for i in 1:12
        ul[i] *= mask[i]
    end
    L = ep.L
    Φy, Φz = _shear_params(ep)
    release_end_rotations!(ul, element, L, (Φy, Φz))

    uX1 = ul[1];  uX2 = ul[7]
    uY1 = ul[2];  uY2 = ul[6];  uY3 = ul[8];  uY4 = ul[12]
    uZ1 = ul[3];  uZ2 = -ul[5]; uZ3 = ul[9];  uZ4 = -ul[11]

    @inbounds for (i, x) in enumerate(xs)
        xL = x / L
        out.Dx[i] = (1 - xL) * uX1 + xL * uX2
        out.Dy[i] = _shape_sum(x, xL, L, Φy, uY1, uY2, uY3, uY4)
        out.Dz[i] = _shape_sum(x, xL, L, Φz, uZ1, uZ2, uZ3, uZ4)
    end

    for load in loads
        accumulatedisp!(load, xs, out.Dx, out.Dy, out.Dz, ep, magof)
    end
    return out
end

"""
    _shape_sum(x, xL, L, Φ, v₁, θ₁, v₂, θ₂) -> v(x)

Transverse displacement at `x` (`xL = x/L`) of a member loaded only at its ends, from
the end displacements `v` and section rotations `θ` of one plane, with shear parameter
`Φ` (0: the Hermite cubic). ENGINEERING JUDGMENT (derived here; the textbooks that
tabulate it, e.g. Przemieniecki, are not in the corpus), checked against split members
in `test/loads/test_timoshenko_fef.jl`: with no span load V is constant and M
linear, so θ is quadratic (θ′ = M/EI) and v cubic (v′ = θ + V/(G·As)). Fitting
v(0) = v₁, v(L) = v₂, θ(0) = θ₁, θ(L) = θ₂ gives, with μ = 1/(1 + Φ),
N₁ = μ(1 − 3ξ² + 2ξ³ + Φ(1 − ξ)),  N₂ = μ(x(1 − ξ)² + Φx(1 − ξ)/2),
N₃ = μ(3ξ² − 2ξ³ + Φξ),            N₄ = μ(x²/L·(ξ − 1) − Φx(1 − ξ)/2).
With Φ = 0 these are the Hermite functions exactly (μ = 1, the Φ terms 0).
"""
@inline function _shape_sum(x, xL, L, Φ, v1, θ1, v2, θ2)
    μ = 1 / (1 + Φ)
    s = Φ * x * (1 - xL) / 2
    n1 = μ * (1 - 3xL^2 + 2xL^3 + Φ * (1 - xL))
    n2 = μ * (x * (1 - xL)^2 + s)
    n3 = μ * (3xL^2 - 2xL^3 + Φ * xL)
    n4 = μ * (x^2/L * (-1 + xL) - s)
    return n1*v1 + n2*θ1 + n3*v2 + n4*θ2
end

"""
    _add_shear_sag!(xvals, Dy, Dz, R, mA, mB, Mss, wy, wz, ep, Φ)

Add to the span sag of a force load (whose closed forms are Bernoulli–Euler) the change
that shear deformation makes on a Timoshenko member, per plane (y: Φy, Iz, Ay;
z: Φz, Iy, Az). `mA`, `mB`: its Bernoulli–Euler fixed-fixed end-moment magnitudes per
unit load and `Mss(x)` its simple-span moment per unit load, in the form of the fields
(a unit load along local −y or −z); `wy`, `wz` the load in that form.

ENGINEERING JUDGMENT (derivation; checked against split members in
`test/loads/test_timoshenko_fef.jl`). With the ends held (v = 0 at both ends, θ = 0
at an unreleased end), per unit load: the moment is M = Mss − ē (ē linear between the end
moments e_A, e_B of [`_field_end_moments`](@ref)), the sag s = −v satisfies
s″ = −M/EI + (shear part) with the shear part of s′ equal to V/(G·As) = M′/(G·As).
Subtracting the Bernoulli–Euler sag (same Mss, end moments ē₀ at Φ = 0) and imposing
s(0) = s(L) = 0, the change is
    Δs(x) = Mss(x)/(G·As) + [Δe_A(x²/2 − x³/(6L)) + Δe_B x³/(6L) − (Δe_A L/3 + Δe_B L/6) x]/EI,
Δe = e(Φ) − e(0): the shear sag of the simple span (Mss(x) − Mss(0) − (Mss(L) − Mss(0))x/L
with Mss(0) = Mss(L) = 0, and the end-moment terms of M − M(0) are linear, so they cancel
against the chord) plus the bending sag of the end-moment change. The end slope at an
unreleased end comes out zero because the end moments are those of the exact fixed-end
forces (`_q_release`).
"""
@inline function _add_shear_sag!(xvals, Dy, Dz, ::Type{R}, mA, mB, Mss, wy, wz, ep, Φ) where {R}
    L = ep.L
    eAy, eBy, eAz, eBz = _field_end_moments(R, mA, mB, L, Φ)
    bAy, bBy, bAz, bBz = _field_end_moments(R, mA, mB, L, (zero(Φ[1]), zero(Φ[2])))
    dAy, dBy, dAz, dBz = eAy - bAy, eBy - bBy, eAz - bAz, eBz - bBz
    @inbounds for i in eachindex(xvals)
        x = xvals[i]
        m = Mss(x)
        Dy[i] -= wy * (m / (ep.G * ep.Ay) + _end_moment_sag(dAy, dBy, x, L) / (ep.E * ep.Iz))
        Dz[i] -= wz * (m / (ep.G * ep.Az) + _end_moment_sag(dAz, dBz, x, L) / (ep.E * ep.Iy))
    end
    return nothing
end

"""EI × the sag at `x` of a member of length `L` with v(0) = v(L) = 0 under the end
moments `−(a(1 − x/L) + b·x/L)` (the field's convention): the end-moment term of
[`_add_shear_sag!`](@ref)."""
@inline _end_moment_sag(a, b, x, L) =
    a * (x^2 / 2 - x^3 / (6L)) + b * x^3 / (6L) - (a * L / 3 + b * L / 6) * x

"""`_deflections!` output vectors `(Dx, Dy, Dz)` of length `n`."""
_deflections_out(n::Integer) = (Dx = Vector{Float64}(undef, n), Dy = Vector{Float64}(undef, n),
                                Dz = Vector{Float64}(undef, n))

# =============================================================================
# accumulatedisp!  —  LineLoad
# =============================================================================

"""
Add the span displacements of a line load on its element to `Dx` (axial), `Dy`, `Dz` (sag).
"""
function accumulatedisp!(
    load::LineLoad{R}, 
    xvals::AbstractVector, 
    Dx::AbstractVector,
    Dy::AbstractVector,
    Dz::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude) where {R}

    v1, v2, v3 = magof(load)
    wx, wy, wz = _to_local_flip_yz(ep.Rv, v1, v2, v3)
    el = load.element::Element{R}   # concrete: the release kernels dispatch statically

    @inbounds for i in eachindex(xvals)
        x = xvals[i]
        # Axial: N = PLine = wx(L/2 − x), u = ∫₀ˣ N/EA, zero at both ends.
        Dx[i] += wx * x * (ep.L - x) / (2 * ep.E * ep.A)
        Dy[i] -= DLine(el, wy, ep.L, xvals[i], ep.E, ep.Iz)
        Dz[i] -= DLine(el, wz, ep.L, xvals[i], ep.E, ep.Iy)
    end
    Φ = _shear_params(ep)
    if !(iszero(Φ[1]) && iszero(Φ[2]))
        L = ep.L
        _, _, MA, MB = _fem_linear_partial(L, zero(L), L, one(L), one(L))
        _add_shear_sag!(xvals, Dy, Dz, R, -MA, MB, x -> x * (L - x) / 2, wy, wz, ep, Φ)
    end
    return nothing
end


# =============================================================================
# accumulatedisp!  —  PointLoad
# =============================================================================

"""
Add the span displacements of a point load on its element to `Dx` (axial), `Dy`, `Dz` (sag).
"""
function accumulatedisp!(
    load::PointLoad{R}, 
    xvals::AbstractVector, 
    Dx::AbstractVector,
    Dy::AbstractVector,
    Dz::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude) where {R}

    frac = load.position
    v1, v2, v3 = magof(load)
    px, py, pz = _to_local_flip_yz(ep.Rv, v1, v2, v3)
    el = load.element::Element{R}   # concrete: the release kernels dispatch statically

    a = frac * ep.L
    @inbounds for i in eachindex(xvals)
        x = xvals[i]
        # Axial: N = PPoint = px(L − a)/L before the load, −px·a/L after; u = ∫₀ˣ N/EA.
        Dx[i] += px * (x <= a ? x * (ep.L - a) : a * (ep.L - x)) / (ep.L * ep.E * ep.A)
        Dy[i] -= DPoint(el, py, ep.L, xvals[i], frac, ep.E, ep.Iz)
        Dz[i] -= DPoint(el, pz, ep.L, xvals[i], frac, ep.E, ep.Iy)
    end
    Φ = _shear_params(ep)
    if !(iszero(Φ[1]) && iszero(Φ[2]))
        L = ep.L
        _, _, MA, MB = _unit_point_fem(L, a)
        _add_shear_sag!(xvals, Dy, Dz, R, -MA, MB, x -> x <= a ? (L - a) * x / L : a * (L - x) / L,
                        py, pz, ep, Φ)
    end
    return nothing
end


# =============================================================================
# accumulatedisp!  —  TributaryLoad
# =============================================================================

"""
Add the span displacements of a TributaryLoad on its element to `Dx` (axial: the
stretch of the axial field `ux(Ra − F)`), `Dy`, `Dz`.
TributaryLoad represents a piecewise linear distributed load based on tributary widths.
The release-specific point-load deflection [`DPoint`](@ref) is integrated
against the load intensity, so the result is exact for every segment. A distributed
moment adds the sag of its equivalent transverse loads (`_couple_piece`; exact,
derivation at `_fem_couple!`), spread over each piece or, for the jumps at the profile's
ends, at a point (Maxwell reciprocity); `DPoint` vanishes for a load at either member
end, so a jump there adds nothing. On a Timoshenko member, the shear change
([`_add_shear_sag!`](@ref); for the couple, the end-moment change only).
"""
function accumulatedisp!(
    load::TributaryLoad{R}, 
    xvals::AbstractVector, 
    Dx::AbstractVector,
    Dy::AbstractVector,
    Dz::AbstractVector,
    ep::ElementProps,
    magof = _load_magnitude) where {R}

    element = load.element::Element{R}
    L = ep.L
    mag = magof(load)

    d1, d2, d3 = load.direction
    ux, uy, uz = _to_local_flip_yz(ep.Rv, d1, d2, d3)
    w = mag.widths .* mag.pressure
    positions = mag.positions
    z = zero(promote_type(typeof(L), eltype(w), eltype(positions)))

    # Axial: N = ux(Ra − F(x)) (the force kernel's field), u = ∫₀ˣ N/EA = ux(Ra·x − Fm(x))/EA.
    if !iszero(ux)
        RxA, _, _ = _trib_span(L, positions, w, z)      # own name: `Ra` below is captured
        @inbounds for j in eachindex(xvals)
            x = xvals[j]
            Dx[j] += ux * (RxA * x - _trib_partials(L, positions, w, x, z)[2]) / (ep.E * ep.A)
        end
    end

    # The sag of a load linear on [a, b] from (ya, za) to (yb, zb): N/m times the load
    # direction's local y, z components (`uy·w`). DPoint is a polynomial in the load
    # position on each side of x: split there.
    function sag!(a, b, ya, yb, za, zb)
        @inbounds for j in eachindex(xvals)
            x = xvals[j]
            fy(ξ) = (ya + (yb - ya) * (ξ - a) / (b - a)) * DPoint(element, 1.0, L, x, ξ / L, ep.E, ep.Iz)
            fz(ξ) = (za + (zb - za) * (ξ - a) / (b - a)) * DPoint(element, 1.0, L, x, ξ / L, ep.E, ep.Iy)
            mid = clamp(x, a, b)
            Dy[j] -= _gauss3_integral(fy, a, mid, z) + _gauss3_integral(fy, mid, b, z)
            Dz[j] -= _gauss3_integral(fz, a, mid, z) + _gauss3_integral(fz, mid, b, z)
        end
    end
    for i in 1:(length(positions) - 1)
        a = positions[i] * L
        b = positions[i + 1] * L
        (b - a) < 1e-12 && continue
        wa, wb = w[i], w[i + 1]
        # A ~zero segment is skipped only if its derivative is zero too (`_nonzero_part`).
        ((abs(wa) + abs(wb)) < 1e-12 && !_nonzero_part(wa) && !_nonzero_part(wb)) && continue
        sag!(a, b, uy * wa, uy * wb, uz * wa, uz * wb)
    end
    Φ = _shear_params(ep)
    shear = !(iszero(Φ[1]) && iszero(Φ[2]))
    if shear
        Ra, mA, mB = _trib_span(L, positions, w, z)
        _add_shear_sag!(xvals, Dy, Dz, R, mA, mB, x -> Ra * x - _trib_partials(L, positions, w, x, z)[2],
                        uy, uz, ep, Φ)
    end
    mpos, ms, p = mag.moment_positions, mag.moments, mag.pressure
    isempty(mpos) && return nothing
    if shear
        # A couple carries a constant shear (V = V_eq ∓ m), whose shear sag is linear and
        # vanishes with v(0) = v(L) = 0; only the end-moment change bends the member. The
        # couple's fields are −1 × the form of `_add_shear_sag!` (`_accumulate_couple!`).
        zc = zero(promote_type(typeof(z), eltype(eltype(ms)), typeof(p), eltype(ep.Rv)))
        _, _, eAy, eBy, eAz, eBz, _ = _couple_ends(R, ep.Rv, mpos, ms, p, L, Φ, zc)
        _, _, bAy, bBy, bAz, bBz, _ = _couple_ends(R, ep.Rv, mpos, ms, p, L, (zero(Φ[1]), zero(Φ[2])), zc)
        @inbounds for j in eachindex(xvals)
            Dy[j] += _end_moment_sag(eAy - bAy, eBy - bBy, xvals[j], L) / (ep.E * ep.Iz)
            Dz[j] += _end_moment_sag(eAz - bAz, eBz - bBz, xvals[j], L) / (ep.E * ep.Iy)
        end
    end
    for k in 0:length(mpos)
        # `Δy` (`Δz`) adds `+Δ·DPoint` (the sign rules of `_fem_spread!`): direction −1.
        a, b, Δy, Δz, _, _ = _couple_piece(ep.Rv, mpos, ms, p, L, k)
        if b > a
            q = 1 / (b - a)
            sag!(a, b, -Δy * q, -Δy * q, -Δz * q, -Δz * q)
        else
            @inbounds for j in eachindex(xvals)
                Dy[j] += Δy * DPoint(element, 1.0, L, xvals[j], a / L, ep.E, ep.Iz)
                Dz[j] += Δz * DPoint(element, 1.0, L, xvals[j], a / L, ep.E, ep.Iy)
            end
        end
    end
    return nothing
end

"""
    _gauss3_integral(f, lo, hi, z = 0.0) -> typeof(z)

Three-point Gauss–Legendre integral of `f` over `[lo, hi]`; exact for a
polynomial of degree ≤ 5. `z`: the zero of `f`'s number type (dual in the tangents).
"""
@inline function _gauss3_integral(f, lo, hi, z = 0.0)
    hi - lo < 1e-15 && return z
    h = (hi - lo) / 2
    m = (hi + lo) / 2
    s = z
    @inbounds for k in 1:3
        s += _GAUSS3_W[k] * f(m + h * _GAUSS3_ξ[k])
    end
    return h * s
end


# =============================================================================
# ElementDisplacements
# =============================================================================

struct ElementDisplacements
    element::Element
    resolution::Integer
    x::Vector{Float64}
    ulocal::Matrix{Float64}
    uglobal::Matrix{Float64}
    basepositions::Matrix{Float64}
end

"""
    ElementDisplacements(element::Element, model; resolution = 20)

Local and global displacements of a frame element from a solved model (`model.u` and the
model's member loads on the element). On a second-order state (`solve_pdelta!`,
`model._reactions_from === :pdelta`) the in-span field is the exact one at the element's
axial force ([`_deflections_exact!`](@ref), 0062 §2.7), as the station moments of
`ElementInternalForces` (register A-718).
"""
function ElementDisplacements(element::AbstractElement, model::Model; resolution = 20)
    _check_solved(model, "ElementDisplacements")
    loads = get_elemental_loads(model)[element.elementID]
    N = model._reactions_from === :pdelta ? (_element_axial_force(element.forces),) : nothing
    return _element_displacements((element,), (loads,), resolution, resolution, N)
end

"""
    ElementDisplacements(element, model, loads; resolution = 20)

Local and global displacements of a frame element of `model` from its nodes'
`displacement` fields and the member loads `loads` ([`_deflections!`](@ref)). On a linear
state `loads` may be any subset of the element's loads. On a second-order state
(`solve_pdelta!`) the field is the exact one, as `ElementDisplacements(element, model)`,
and `loads` must be the element's solved loads; any other subset is refused, as for
`ElementInternalForces` (register A-707, A-718).
"""
function ElementDisplacements(element::AbstractElement, model::Model,
                              loads::AbstractVector{<:AbstractLoad}; resolution = 20)
    _check_solved(model, "ElementDisplacements")
    model._reactions_from === :pdelta ||
        return _element_displacements((element,), (loads,), resolution, resolution)
    _check_solved_loads(element, model, loads)
    return _element_displacements((element,), (loads,), resolution, resolution,
                                  (_element_axial_force(element.forces),))
end

"""
    _element_displacements(elements, el_loads, resolution, per_elem_res, N = nothing)

The displacements of the ordered `elements` of one physical member, `per_elem_res`
stations each, from their nodes' `displacement` fields and the member loads
`el_loads[i]` of `elements[i]` ([`_deflections!`](@ref)); with `N` (each element's axial
force on a second-order state), the exact field ([`_deflections_exact!`](@ref)).
"""
function _element_displacements(elements, el_loads, resolution::Integer, per_elem_res::Integer,
                                N::Union{Nothing, Tuple} = nothing)
    total_pts = per_elem_res * length(elements)
    xstore        = Vector{Float64}(undef, total_pts)
    ulocal_all    = Matrix{Float64}(undef, 3, total_pts)
    uglobal_all   = Matrix{Float64}(undef, 3, total_pts)
    basepoint_all = Matrix{Float64}(undef, 3, total_pts)
    D = _deflections_out(per_elem_res)
    ws = _frame_scratch()
    u_e = Vector{Float64}(undef, 12)
    k = 0

    for (i, element) in enumerate(elements)
        rng = range(0, element.length, per_elem_res)
        _fill_uglobal!(u_e, element)
        N === nothing ? _deflections!(D, element, u_e, el_loads[i], rng, ws) :
                        _deflections_exact!(D, element, u_e, el_loads[i], rng, ws, N[i])

        lx, ly, lz = element.LCS[1], element.LCS[2], element.LCS[3]
        px, py, pz = element.nodeStart.position
        x_offset = k > 0 ? xstore[k] : 0.0
        @inbounds for j in 1:per_elem_res
            k += 1
            xstore[k] = x_offset + rng[j]
            dx, dy, dz = D.Dx[j], D.Dy[j], D.Dz[j]
            ulocal_all[1,k] = dx
            ulocal_all[2,k] = dy
            ulocal_all[3,k] = dz
            # Rotate local → global using the LCS vectors
            uglobal_all[1,k] = dx*lx[1] + dy*ly[1] + dz*lz[1]
            uglobal_all[2,k] = dx*lx[2] + dy*ly[2] + dz*lz[2]
            uglobal_all[3,k] = dx*lx[3] + dy*ly[3] + dz*lz[3]
            # Base positions along the element axis
            basepoint_all[1,k] = px + lx[1] * rng[j]
            basepoint_all[2,k] = py + lx[2] * rng[j]
            basepoint_all[3,k] = pz + lx[3] * rng[j]
        end
    end

    return ElementDisplacements(elements[1], resolution, xstore, ulocal_all, uglobal_all, basepoint_all)
end

"""
    displacements(model, increment)

Get the displacements of all elements in a model.

# Arguments
- `model` - Structural model
- `increment` - Distance between sampling points, a plain number in m (SI; convert a `Unitful` length at the call site, naming the unit)
"""
function displacements(model::Model, increment::Real)
    _check_solved(model, "displacements")
    inc_m = Float64(increment)
    elements = model.frame_elements

    results = Vector{ElementDisplacements}()
    sizehint!(results, length(elements))
    for element in elements
        L = element.length
        n = max(Int(round(L / inc_m)), 2)

        push!(results, ElementDisplacements(element, model; resolution = n))
    end

    return results
end

# =============================================================================
# Vertical deflection from an arbitrary displacement vector and load case
# =============================================================================

"""
    deflection_axis_local(element) -> Union{Nothing, NTuple{2, Float64}}

Components `(n_y, n_z)`, along the element's local y and z axes, of the unit
vector `n` that is perpendicular to the element axis and lies in the vertical
plane containing it:

    n = (ẑ − (ẑ·x̂) x̂) / |ẑ − (ẑ·x̂) x̂|

with `ẑ` the global +Z axis and `x̂` the element axis. `n` depends only on the
element's direction, not on its roll angle Ψ, so a horizontal beam returns the
global vertical for the default Ψ = π/2 (local y vertical), for Ψ = 0 (local z
vertical), and for any other roll. Returns `nothing` for a vertical element,
which has no such plane.
"""
function deflection_axis_local(element::AbstractElement)
    lx, ly, lz = element.LCS[1], element.LCS[2], element.LCS[3]
    c = lx[3]
    nx = -c * lx[1]
    ny = -c * lx[2]
    nz = 1.0 - c * lx[3]
    nn = sqrt(nx^2 + ny^2 + nz^2)
    nn < 1e-6 && return nothing
    n_y = (nx * ly[1] + ny * ly[2] + nz * ly[3]) / nn
    n_z = (nx * lz[1] + ny * lz[2] + nz * lz[3]) / nn
    return (n_y, n_z)
end

"""
    element_deflection_profile(element, model, u, loads; resolution=20) -> Vector{Float64}

Transverse deflection (m) of `element`, a frame element of `model`, at `resolution`
evenly spaced stations from the start node to the end node, for the global
displacement vector `u` and the member loads `loads` that produced it. On a linear
state `u` is the caller's (any case). On a second-order state (`solve_pdelta!`) the
in-span field is the exact one at the element's axial force ([`_deflections_exact!`](@ref),
0062 §2.7), and only that state is accepted: `u` must be `model.u` and `loads` the
element's solved loads (register A-718, as A-707; [`_deflection_state_N`](@ref)).

Each station is the sum of
1. the Hermite cubic through the element's end translations and slopes, read
   from `u` after the `etype2DOF` mask and [`release_end_rotations!`](@ref) (on an
   eccentric element, of the member ends on the offset line), and
2. the member-load particular solution of every load in `loads`
   ([`accumulatedisp!`](@ref)), which is zero at both ends;

both from the one kernel [`_deflections!`](@ref).

Without part 2 a span modelled as one element reports no deflection from its own
load. `loads` must be the element loads of the same case as `u`, all on
`element`; a load on another element throws.

The returned value is the component along [`deflection_axis_local`](@ref): the
deflection in the vertical plane through the member, positive toward global +Z,
which is the deflection that span/δ serviceability limits measure. It is the
absolute displacement, so it includes movement of the member's end nodes. A
vertical element has no vertical plane; it returns the transverse magnitude
`√(Dy² + Dz²)` instead.
"""
function element_deflection_profile(element::AbstractElement, model::Model,
                                    u::AbstractVector{<:Real},
                                    loads::AbstractVector{<:AbstractLoad};
                                    resolution::Int = 20)
    who = "element_deflection_profile"
    _check_deflection_u(model, u, who)
    _is_model_frame_element(model, element) || throw(ArgumentError(
        "$who: element (id :$(element.id)) is not a frame element of this model."))
    N = _deflection_state_N(element, model, loads, _is_state_u(model, u), who)
    return _element_deflection_profile(element, u, loads, resolution, N)
end

"""Refuse an edit pending on `model` and a `u` of the wrong length (0060 §2.7a, amended)."""
function _check_deflection_u(model::Model, u::AbstractVector, who::String)
    _check_synced(model._log, _LOADS, who)   # u is the caller's (0060 §2.7a, amended 18 Dec 2026)
    length(u) == model.nDOFs || throw(DimensionMismatch(
        "$who: u has length $(length(u)), the model has $(model.nDOFs) DOFs"))
    return nothing
end

"""Whether `u` is the model's solved `u` (the same object, or equal)."""
_is_state_u(model::Model, u::AbstractVector) = u === model.u || u == model.u

"""
    _deflection_state_N(element, model, loads, is_state_u, who) -> Union{Nothing, Float64}

`nothing` on a linear state (the first-order field, any `u` and loads). On a
`solve_pdelta!` state the element's axial force (the exact field), after refusing any
`u` but the state's (`is_state_u`) and any loads but the element's solved ones
(`_check_solved_loads`): the field at N belongs to that state alone (register A-718).
"""
function _deflection_state_N(element::AbstractElement, model::Model,
                             loads::AbstractVector{<:AbstractLoad}, is_state_u::Bool, who::String)
    model._reactions_from === :pdelta || return nothing
    _check_solved(model, who)
    is_state_u || throw(ArgumentError("$who: the model holds a solve_pdelta! state, whose " *
        "member deflections exist for its own u (model.u) only; this u is another, and " *
        "second-order results do not superpose (register A-718)."))
    _check_solved_loads(element, model, loads)
    return _element_axial_force(element.forces)
end

"""The profile of [`element_deflection_profile`](@ref) after its checks; `N`: the exact
field at that axial force, or `nothing` for the first-order one."""
function _element_deflection_profile(element::AbstractElement, u::AbstractVector{<:Real},
                                     loads::AbstractVector{<:AbstractLoad}, resolution::Int,
                                     N::Union{Nothing, Float64})
    resolution >= 2 || throw(ArgumentError(
        "element_deflection_profile: resolution must be at least 2 (got $resolution)"))
    element.length > 0 || throw(ArgumentError(
        "element_deflection_profile: element $(element.elementID) has zero length"))
    for load in loads
        load.element === element || throw(ArgumentError(
            "element_deflection_profile: a load on element $(load.element.elementID) " *
            "was passed for element $(element.elementID)"))
    end
    u_e = Vector{Float64}(undef, 12)
    gid = element.globalID
    @inbounds for i in 1:12
        u_e[i] = u[gid[i]]
    end
    xs = range(0.0, element.length, resolution)
    D = N === nothing ?
        _deflections!(_deflections_out(resolution), element, u_e, loads, xs, _frame_scratch()) :
        _deflections_exact!(_deflections_out(resolution), element, u_e, loads, xs, _frame_scratch(), N)
    Dy, Dz = D.Dy, D.Dz

    axis = deflection_axis_local(element)
    out = Vector{Float64}(undef, resolution)
    if axis === nothing
        @inbounds for i in 1:resolution
            out[i] = hypot(Dy[i], Dz[i])
        end
    else
        n_y, n_z = axis
        @inbounds for i in 1:resolution
            out[i] = n_y * Dy[i] + n_z * Dz[i]
        end
    end
    return out
end

"""
    frame_loads_by_element(model, loads) -> Vector{Vector{AbstractLoad}}

Member loads in `loads`, grouped by frame element in model order
(`model.frame_elements`).
Loads are matched to elements by identity, not `elementID`. Nodal loads, area
loads and shell-element loads carry no member load and are skipped. A load on a frame element that is not in the model throws.
"""
function frame_loads_by_element(model::Model,
                                loads::AbstractVector{<:AbstractLoad})
    _check_synced(model._log, _LOADS, "frame_loads_by_element")
    elements = model.frame_elements
    index = IdDict{Any, Int}()
    for (i, el) in enumerate(elements)
        index[el] = i
    end
    out = [AbstractLoad[] for _ in elements]
    function add!(load)
        i = get(index, load.element, 0)
        i == 0 && throw(ArgumentError(
            "frame_loads_by_element: a $(nameof(typeof(load))) is on a frame element " *
            "that is not in the model"))
        push!(out[i], load)
    end
    for load in loads
        if hasproperty(load, :element) && load.element isa FrameElement
            add!(load)
        end
    end
    return out
end

"""
    element_deflection_profiles(model, u, loads; resolution=20) -> Vector{Vector{Float64}}

[`element_deflection_profile`](@ref) for every frame element, in model order,
for the displacement vector `u` of one load case and that case's `loads`.
Profiles of separate cases on the same stiffness add station by station.

`u` is the caller's: a `u` from `solve(f, F)` and `full_displacements` is accepted. Any edit of the model not followed by `update!`/`process!` is refused, and
`u` must have `model.nDOFs` entries (proposal 0060 §2.7a, amended: user, 18 Dec 2026).
On a `solve_pdelta!` state the profiles are the exact field, and only `u = model.u` with
the solved loads is accepted (register A-718).
"""
function element_deflection_profiles(model::Model,
                                     u::AbstractVector{<:Real},
                                     loads::AbstractVector{<:AbstractLoad};
                                     resolution::Int = 20)
    who = "element_deflection_profiles"
    _check_deflection_u(model, u, who)
    elements = model.frame_elements
    by_el = frame_loads_by_element(model, loads)
    is_state_u = model._reactions_from === :pdelta && _is_state_u(model, u)   # once, not per element
    return [_element_deflection_profile(el, u, by_el[i], resolution,
                                        _deflection_state_N(el, model, by_el[i], is_state_u, who))
            for (i, el) in enumerate(elements)]
end

"""
    element_max_deflections(model, u, loads; resolution=20) -> Dict{Int, Float64}

Largest absolute [`element_deflection_profile`](@ref) value (m) of each frame
element, keyed by `elementID` (the largest over elements that share an ID), for
the displacement vector `u` of one load case and that case's `loads`.

`u` can be any solved vector (service dead, live, or their sum) and the model is
not mutated. Pass the
loads of the same case: the member-load term is what gives a span modelled as
one element its own deflection. For the deflection of a sum of cases, add the
profiles from [`element_deflection_profiles`](@ref) before taking the maximum.
"""
function element_max_deflections(model::Model,
                                 u::AbstractVector{<:Real},
                                 loads::AbstractVector{<:AbstractLoad};
                                 resolution::Int = 20)
    elements = model.frame_elements
    profiles = element_deflection_profiles(model, u, loads; resolution = resolution)
    result = Dict{Int, Float64}()
    sizehint!(result, length(elements))
    for (i, el) in enumerate(elements)
        δ = maximum(abs, profiles[i])
        eid = el.elementID
        result[eid] = max(get(result, eid, 0.0), δ)
    end
    return result
end
