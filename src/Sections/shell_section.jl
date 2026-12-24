#=
ShellSection: the one shell section, in stiffness form
======================================================

A shell element reads only the section's resultant stiffnesses and inertias:

    [N]   [A  B] [ε₀]        Q = As·γ,        mass per area m, first mass moment S,
    [M] = [B  D] [κ ]                         rotary inertia per area I

N (N/m), M (N·m/m) and Q (N/m) are the resultants of `ShellInternalForces`, about the
reference surface; ε₀ the reference-surface strains [εxx, εyy, γxy], κ the curvatures
[κxx, κyy, κxy], γ the transverse shear strains [γxz, γyz], in the section's own axes:
1-axis, 2-axis and the normal z (up). A `ShellTri3` places them with its `material_axis`
and `reference_normal` (the section's z on the reference side, the 1-axis along the
projected material axis) and rotates A, B, D and As into its element axes; an isotropic
section with B = 0 and S = 0 needs neither (see [`ShellTri3`](@ref)).

Three constructors build it (user decision, 16 Dec 2026, `asap_audit_surface.md`):
isotropic keywords, a ply stack integrated once by classical laminate theory, and the
matrices directly. The section is immutable and fixed-size (no heap); a shell is moved
to another section by assigning `elem.section`.
=#

using StaticArrays: SMatrix, SVector, @SMatrix

"""
    ShellSection(; t, E, ν, ρ)
    ShellSection(plies; offset = 0.0)
    ShellSection(; A, B, D, As, m, S, I, t)

The resultant stiffness and inertia of a shell, every value a plain `Float64` in SI:

| field | size | unit | meaning |
|:--|:--|:--|:--|
| `A`  | 3×3 | N/m   | membrane stiffness, N = A·ε₀ + B·κ |
| `B`  | 3×3 | N     | membrane–bending coupling |
| `D`  | 3×3 | N·m   | bending stiffness, M = B·ε₀ + D·κ |
| `As` | 2×2 | N/m   | transverse shear stiffness, [Qxz, Qyz] = As·[γxz, γyz] |
| `m`  | –   | kg/m² | mass per area, ∫ρ dz |
| `S`  | –   | kg/m  | first mass moment per area about the reference surface, ∫ρz dz |
| `I`  | –   | kg    | rotary inertia per area about the reference surface, ∫ρz² dz |
| `t`  | –   | m     | thickness (volume and the mean membrane stress N/t) |

Keyword arguments take plain SI numbers only (units rule; a `Unitful` quantity is
refused): convert at the call site, e.g. `t = ustrip(u"m", h)`.

**Isotropic** `ShellSection(; t, E, ν, ρ)` (m, Pa, –, kg/m³): plane stress
Dps = E/(1−ν²)·[1 ν 0; ν 1 0; 0 0 (1−ν)/2], A = t·Dps, B = 0, D = (t³/12)·Dps,
As = (5/6)·G·t·I₂ with G = E/(2(1+ν)), m = ρt, S = 0, I = ρt³/12. The shear correction 5/6 is
the one `ShellTri3` has always used for a homogeneous plate (the default `κ = 5/6` of
Asap 0.6), so isotropic results are unchanged; it is also what the ply-stack layered shear
stiffness gives for one homogeneous ply. For another shear correction, build the
matrices and use the direct constructor. ν must be in (−1, 0.5).

**Ply stack** `ShellSection(plies; offset = 0.0)`: `plies` is a vector (or tuple) of
named tuples `(; t, E1, E2, G12, ν12, θ, ρ, G13 = G12, G23 = G12)`, first ply at the
bottom (z = −h/2, h the total thickness); `θ` (rad) is the angle, counter-clockwise about the
section's normal, from the section's 1-axis to the ply's fibre (1) axis. `offset` (m) is the distance from the stack's mid-plane up
to the reference surface: ply z-coordinates are measured from the reference surface,
z = −h/2 − offset at the bottom. Classical laminate theory, integrated once:
A, B, D = Σₖ Q̄ₖ·(zₖ − zₖ₋₁, (zₖ² − zₖ₋₁²)/2, (zₖ³ − zₖ₋₁³)/3), m = Σ ρₖ(zₖ − zₖ₋₁),
S = Σ ρₖ(zₖ² − zₖ₋₁²)/2 (taken as 0 when |S| ≤ 1e-12·Σ|ρₖ(zₖ² − zₖ₋₁²)/2|, the round-off of
its own sum: a stack symmetric about the reference surface has S = 0 exactly, so its
mass is the isotropic-section one bitwise), I = Σ ρₖ(zₖ³ − zₖ₋₁³)/3. As is the energy-consistent transverse shear stiffness of the
bonded layers, (∫τ dz)²/∫τ²/G dz in each bending direction, with τ the Jourawski shear stress
of the stack in cylindrical bending (register A-750, user decision 18 Dec 2026; derivation
and assumptions in [`_layered_shear`](@ref)): one homogeneous ply gives (5/6)·G·t, a CLT
layup gets the compliance of its soft cross layers in rolling shear, and As does not depend
on `offset`. It assumes full bond between plies (no interlayer slip). Every ply must be at
θ = 0 or π/2 (mod π/2): other angles are refused with an `ArgumentError` (interim guard,
register A-753); build such a section with the direct constructor. See `_ply_Qbar`,
`_ply_Qts_bar`.

**Direct** `ShellSection(; A, B, D, As, m, S, I, t)`: the matrices as given (any 3×3 / 2×2
real matrices, stored as `SMatrix`). `S` is required (0 for a section whose mass centre
is on the reference surface), so an offset section cannot lose its mass coupling by
omission.

All three check their input and throw an `ArgumentError` naming the field: every value
finite, `t > 0`, `m, I ≥ 0`, S² ≤ m·I (the mass per area of a through-thickness density,
by Cauchy–Schwarz; checked to a relative 1e-12 for the round-off of the ply sums), A, B,
D and As symmetric (exactly: a stiffness built from energy is), the 6×6 [A B; B D] and
As positive definite.

S couples translation and rotation in the shell mass (`local_mass(::ShellTri3)`): a
point at height z moves u + θ × (z·n), so the kinetic energy has the cross term
2S·u̇·(θ̇ × n) (register A-495, 16 Dec 2026).
"""
struct ShellSection
    A::SMatrix{3, 3, Float64, 9}    # membrane, N/m
    B::SMatrix{3, 3, Float64, 9}    # membrane–bending coupling, N
    D::SMatrix{3, 3, Float64, 9}    # bending, N·m
    As::SMatrix{2, 2, Float64, 4}   # transverse shear, N/m
    m::Float64                      # mass per area, kg/m²
    I::Float64                      # rotary inertia per area, kg
    S::Float64                      # first mass moment per area, kg/m
    t::Float64                      # thickness, m

    function ShellSection(; t = nothing, E = nothing, ν = nothing, ρ = nothing,
                          A = nothing, B = nothing, D = nothing, As = nothing,
                          m = nothing, S = nothing, I = nothing)
        given = (; t, E, ν, ρ, A, B, D, As, m, S, I)
        ks = Tuple(k for k in keys(given) if given[k] !== nothing)
        if _same_keys(ks, (:t, :E, :ν, :ρ))
            return _isotropic_section(t, E, ν, ρ)
        elseif _same_keys(ks, (:A, :B, :D, :As, :m, :S, :I, :t))
            A, B, D = _sec_matrix(3, A, "A"), _sec_matrix(3, B, "B"), _sec_matrix(3, D, "D")
            As = _sec_matrix(2, As, "As")
            m, I, t = _sec_scalar(m, "m", false), _sec_scalar(I, "I", false), _sec_scalar(t, "t", true)
            (S isa Real && isfinite(S)) || throw(ArgumentError(
                "ShellSection: S = $(repr(S)) must be a finite plain number in SI (kg/m)."))
            S = Float64(S)
            S^2 <= m * I * (1 + 1e-12) || throw(ArgumentError(
                "ShellSection: S² = $(S^2) exceeds m·I = $(m * I) (m = $m, S = $S, I = $I): no " *
                "through-thickness density has these moments."))
            for (M, f) in ((A, "A"), (B, "B"), (D, "D"), (As, "As"))
                M == transpose(M) || throw(ArgumentError("ShellSection: $f is not symmetric: $M."))
            end
            isposdef([Matrix(A) Matrix(B); Matrix(B) Matrix(D)]) || throw(ArgumentError(
                "ShellSection: [A B; B D] is not positive definite (A = $A, B = $B, D = $D)."))
            isposdef(Matrix(As)) || throw(ArgumentError("ShellSection: As = $As is not positive definite."))
            return new(A, B, D, As, m, I, S, t)
        end
        throw(ArgumentError("ShellSection: keywords $ks match no constructor; give " *
            "(t, E, ν, ρ) for an isotropic section or (A, B, D, As, m, S, I, t) for the matrices " *
            "(a ply stack is positional: ShellSection(plies; offset))."))
    end
end

_same_keys(ks, want) = length(ks) == length(want) && all(in(want), ks)

"""A finite SI number for field `f` (`> 0` if `positive`, else `≥ 0`); a Quantity or any
non-`Real` is refused (keywords take plain SI numbers)."""
function _sec_scalar(x, f::String, positive::Bool)
    x isa Real || throw(ArgumentError("ShellSection: $f = $(repr(x)) must be a plain number in SI."))
    _check_property("ShellSection", f, x, positive)
    return Float64(x)
end

"""An n×n matrix of finite reals for field `f`, as an `SMatrix`."""
function _sec_matrix(n::Int, M, f::String)
    (M isa AbstractMatrix{<:Real} && size(M) == (n, n)) || throw(ArgumentError(
        "ShellSection: $f must be a $n×$n matrix of plain numbers (SI); got $(repr(M))."))
    all(isfinite, M) || throw(ArgumentError("ShellSection: $f = $M has a non-finite entry."))
    return SMatrix{n, n, Float64}(M)
end

"""Isotropic section (see [`ShellSection`](@ref)). The arithmetic is operation for
operation that of `ShellTri3` in Asap 0.6 (`_plane_stress_D!`, `(t^3/12)·Dps`,
`t·(κG)` with κ = 5/6, `ρ·t`, `ρ·(t³/12)`), so the matrices are bitwise the same."""
function _isotropic_section(t, E, ν, ρ)
    t = _sec_scalar(t, "t", true)
    E = _sec_scalar(E, "E", true)
    ρ = _sec_scalar(ρ, "ρ", false)
    (ν isa Real && isfinite(ν) && -1 < ν < 0.5) || throw(ArgumentError(
        "ShellSection: ν = $(repr(ν)) must be a number in (−1, 0.5)."))
    ν = Float64(ν)
    c = E / (1.0 - ν^2)
    Dps = @SMatrix [c c*ν 0.0; c*ν c 0.0; 0.0 0.0 c*(1.0-ν)/2.0]
    G = E / (2.0 * (1.0 + ν))
    kG = (5.0 / 6.0) * G
    return ShellSection(; A = t .* Dps, B = zero(Dps), D = (t^3 / 12.0) .* Dps,
                        As = @SMatrix([t*kG 0.0; 0.0 t*kG]),
                        m = ρ * t, S = 0.0, I = ρ * (t^3 / 12.0), t = t)
end

const _PLY_KEYS = (:t, :E1, :E2, :G12, :ν12, :θ, :ρ, :G13, :G23)

function ShellSection(plies::Union{AbstractVector, Tuple}; offset::Real = 0.0)
    s = _ply_sums(plies, offset)
    return ShellSection(; A = s.A, B = s.B, D = s.D, As = _layered_shear(s.plies, s.t),
                        m = s.m, S = s.S, I = s.I, t = s.t)
end

"""
    _ply_sums(plies, offset) -> (; plies, A, B, D, m, S, I, t)

The classical-laminate sums of a ply stack (see [`ShellSection`](@ref)): A, B, D (symmetrised),
m, S, I, the total thickness `t` and the checked plies. Every ply angle is accepted; the
transverse shear stiffness is not formed here ([`_layered_shear`](@ref) does that, for 0/90
plies only). Tests and the snapshot build angle-ply sections from these sums with the direct
constructor and an As of their own.
"""
function _ply_sums(plies::Union{AbstractVector, Tuple}, offset::Real)
    isempty(plies) && throw(ArgumentError("ShellSection: the ply stack is empty."))
    isfinite(offset) || throw(ArgumentError("ShellSection: offset = $offset must be finite (m)."))
    ps = map(_check_ply, collect(plies), 1:length(plies))
    h = sum(p.t for p in ps)
    A = B = D = zero(SMatrix{3, 3, Float64, 9})
    m = S = Sabs = I = 0.0
    z = -h / 2 - offset            # reference-surface z
    for p in ps
        zb, zt = z, z + p.t
        Qb = _ply_Qbar(p)
        A += Qb .* (zt - zb)
        B += Qb .* ((zt^2 - zb^2) / 2)
        D += Qb .* ((zt^3 - zb^3) / 3)
        m += p.ρ * (zt - zb)
        S += p.ρ * (zt^2 - zb^2) / 2
        Sabs += abs(p.ρ * (zt^2 - zb^2) / 2)
        I += p.ρ * (zt^3 - zb^3) / 3
        z = zt
    end
    # Q̄ is symmetric in exact arithmetic; T \ (Q T̄) leaves round-off in the off-diagonal
    # pairs, so the sums are symmetrised (the mean of each pair) before the exact check.
    sym(M) = (M + transpose(M)) / 2
    abs(S) <= 1e-12 * Sabs && (S = 0.0)    # round-off of a symmetric stack's sum
    return (; plies = ps, A = sym(A), B = sym(B), D = sym(D), m, S, I, t = h)
end

"""
    _layered_shear(plies, h) -> SMatrix{2,2}

Transverse shear stiffness As of a stack of 0/90 plies (register A-750, method decided by
the user 18 Dec 2026), from the shear-stress distribution of the bonded layers in each
bending direction. ENGINEERING JUDGMENT: derived here from equilibrium; no source in the
corpus states it (the sources wanted are listed in the register row of the angle guard).

Direction x (y is the same with Q̄22, Q̄ts22). Cylindrical bending (∂/∂y = 0, εyy = κyy = 0),
plies perfectly bonded, Nx constant along x. A ply's stress is σxx = Q̄11(ε₀ + zκ) (Q̄16 = 0
for 0/90 plies), so Nx = A11ε₀ + B11κ and Mx = B11ε₀ + D11κ over the stack. Nx′ = 0 gives
ε₀′ = −(B11/A11)κ′; the neutral axis is z̄ = B11/A11. Equilibrium ∂σxx/∂x + ∂τxz/∂z = 0
with τxz = 0 on the bottom face gives Jourawski's
  τxz(z) = −κ′ ∫ Q̄11(ζ)(ζ − z̄) dζ  (from the bottom face to z),
and Qx = ∫τxz dz = −κ′(D11 − B11²/A11) = −κ′D̃ (τxz = 0 on the top face since Nx′ = 0). The
energy-consistent stiffness equates Qx²/(2·As11) to the complementary energy ∫τxz²/(2Gxz) dz:
  As11 = (∫τxz dz)² / ∫τxz²/Gxz dz = D̃² / Σₖ ∫ sₖ(u)²/Gₖ du,
sₖ(u) = cₖ + Q̄11ₖu²/2 on ply k (u = z − z̄ from uₖ₋₁ to uₖ), cₖ = s(uₖ₋₁) − Q̄11ₖuₖ₋₁²/2
carried from ply to ply (s = 0 at the bottom), so
  ∫ sₖ² du = cₖ²(uₖ − uₖ₋₁) + cₖQ̄11ₖ(uₖ³ − uₖ₋₁³)/3 + Q̄11ₖ²(uₖ⁵ − uₖ₋₁⁵)/20.
Gxz is the ply's Q̄ts11 ([`_ply_Qts_bar`](@ref)): G13 for a 0° ply, G23 (rolling shear in a
CLT cross layer) for a 90° ply. As12 = 0: the two directions do not couple for 0/90 plies.
z is measured from the mid-plane; z̄ moves with it, so As does not depend on the reference
offset. One homogeneous ply gives As = (5/6)·G·h exactly, and a stack of identical plies
gives the As of one ply of their total thickness (both tested).

Assumptions: full bond (no interlayer slip: mechanically jointed layers, such as nailed or
screwed panels, are not covered), cylindrical bending in each direction, linear elastic plies.
Plies at another angle are refused (an interim guard, register A-753: As12 of coupled
directions needs a source).
"""
function _layered_shear(ps, h::Float64)
    for (k, p) in pairs(ps)
        abs(sin(2 * p.θ)) <= 1e-12 || throw(ArgumentError(
            "ShellSection: ply $k θ = $(p.θ) rad is not 0 or π/2 (mod π/2). The layered transverse " *
            "shear stiffness (register A-750) is built for plies whose material axes are the " *
            "section axes; a stack with other angles is refused (interim guard, register A-753). " *
            "Give its As with ShellSection(; A, B, D, As, m, S, I, t)."))
    end
    As = ntuple(2) do d
        A = B = D = 0.0
        z = -h / 2
        for p in ps
            Q = _ply_Qbar(p)[d, d]
            zb, zt = z, z + p.t
            A += Q * (zt - zb)
            B += Q * (zt^2 - zb^2) / 2
            D += Q * (zt^3 - zb^3) / 3
            z = zt
        end
        zbar = B / A
        C = s = 0.0
        z = -h / 2
        for p in ps
            Q, G = _ply_Qbar(p)[d, d], _ply_Qts_bar(p)[d, d]
            ub, ut = z - zbar, z + p.t - zbar
            c = s - Q * ub^2 / 2
            C += (c^2 * (ut - ub) + c * Q * (ut^3 - ub^3) / 3 + Q^2 * (ut^5 - ub^5) / 20) / G
            s = c + Q * ut^2 / 2
            z += p.t
        end
        (D - B * zbar)^2 / C
    end
    return @SMatrix [As[1] 0.0; 0.0 As[2]]
end

"""Check ply `k` (a named tuple, keys `_PLY_KEYS`, G13 and G23 optional) and return it
with every value a `Float64` and the defaults filled."""
function _check_ply(p, k::Int)
    p isa NamedTuple || throw(ArgumentError("ShellSection: ply $k must be a named tuple " *
        "(; t, E1, E2, G12, ν12, θ, ρ[, G13, G23]); got $(repr(p))."))
    for key in keys(p)
        key in _PLY_KEYS || throw(ArgumentError("ShellSection: ply $k has an unknown key :$key " *
            "(keys: $(_PLY_KEYS))."))
    end
    for key in (:t, :E1, :E2, :G12, :ν12, :θ, :ρ)
        haskey(p, key) || throw(ArgumentError("ShellSection: ply $k has no :$key."))
    end
    f(key, positive) = _sec_scalar(p[key], "ply $k $key", positive)
    t, E1, E2, G12, ρ = f(:t, true), f(:E1, true), f(:E2, true), f(:G12, true), f(:ρ, false)
    G13 = haskey(p, :G13) ? f(:G13, true) : G12
    G23 = haskey(p, :G23) ? f(:G23, true) : G12
    ν12, θ = p.ν12, p.θ
    (ν12 isa Real && isfinite(ν12) && ν12^2 * E2 / E1 < 1) || throw(ArgumentError(
        "ShellSection: ply $k ν12 = $(repr(ν12)) must be finite with ν12²·E2/E1 < 1 (Q positive definite)."))
    # θ is in rad. A value past one turn is almost surely degrees: refused, not reduced.
    (θ isa Real && isfinite(θ) && abs(θ) <= 2π) || throw(ArgumentError(
        "ShellSection: ply $k θ = $(repr(θ)) must be an angle in rad with |θ| ≤ 2π."))
    return (; t, E1, E2, G12, ν12 = Float64(ν12), θ = Float64(θ), ρ, G13, G23)
end

"""
    _ply_Qbar(p) -> SMatrix{3,3}

Plane-stress stiffness of ply `p` in element axes, Q̄ = T⁻¹ Q T̄, with, in ply axes,
Q11 = E1/(1−ν12ν21), Q22 = E2/(1−ν12ν21), Q12 = ν12E2/(1−ν12ν21), Q66 = G12,
ν21 = ν12E2/E1, and the stress and strain (engineering shear) transformations
T = [m² n² 2mn; n² m² −2mn; −mn mn m²−n²], T̄ = [m² n² mn; n² m² −mn; −2mn 2mn m²−n²],
m = cos θ, n = sin θ (θ from the element x axis to the fibre axis).

Carried over unchanged from Asap 0.6 `Materials/layup.jl` (ported there from
FinEtoolsFlexStructures.jl, which cites Jones, "Mechanics of Composite Materials", 2nd
ed., 1999, and Barbero, "Introduction to Composite Materials Design", 3rd ed., 2015).
Neither book is in the corpus, so no page is cited: SOURCE UNVERIFIED (register A-494).
The tests check it against closed forms (one isotropic ply, cross-ply and angle-ply
couplings, parallel-axis offset) and against the 0.6 code.
"""
function _ply_Qbar(p)
    ν21 = p.ν12 * p.E2 / p.E1
    den = 1.0 - p.ν12 * ν21
    Q11, Q22, Q12 = p.E1 / den, p.E2 / den, p.ν12 * p.E2 / den
    Q = @SMatrix [Q11 Q12 0.0; Q12 Q22 0.0; 0.0 0.0 p.G12]
    return _rotate_plane_stiffness(Q, cos(p.θ), sin(p.θ))
end

"""
    _rotate_plane_stiffness(Q, m, n) -> SMatrix{3,3}

A 3×3 resultant stiffness (Voigt, engineering shear: A, B, D or a ply's Q) given in axes
whose 1-axis is at angle θ (counter-clockwise, m = cos θ, n = sin θ) from the target x
axis, expressed in the target axes: T⁻¹·Q·T̄ with T and T̄ of [`_ply_Qbar`](@ref). The one
in-plane rotation of a stiffness, for a ply's θ and for a shell's material axis
(`_element_section`). Generic in the number type.
"""
function _rotate_plane_stiffness(Q, m, n)
    T = @SMatrix [m^2 n^2 2*m*n; n^2 m^2 -2*m*n; -m*n m*n m^2-n^2]
    Tbar = @SMatrix [m^2 n^2 m*n; n^2 m^2 -m*n; -2*m*n 2*m*n m^2-n^2]
    return T \ (Q * Tbar)
end

"""
    _ply_Qts_bar(p) -> SMatrix{2,2}

Transverse shear stiffness of ply `p` in element axes, Tᵀ·diag(G13, G23)·T with
T = [m n; −n m]: (γxz, γyz) is an in-plane vector, so γ₁₃ = m·γxz + n·γyz,
γ₂₃ = −n·γxz + m·γyz, and equal energy gives Tᵀ Qts T (derivation from Asap 0.6
`layup.jl`, unchanged). [`_layered_shear`](@ref) reads its diagonal (G13 or G23 for a
0/90 ply).
"""
_ply_Qts_bar(p) = _rotate_shear_stiffness((@SMatrix [p.G13 0.0; 0.0 p.G23]), cos(p.θ), sin(p.θ))

"""
    _rotate_shear_stiffness(Qs, m, n) -> SMatrix{2,2}

A 2×2 transverse shear stiffness given in axes whose 1-axis is at angle θ from the target
x axis (m = cos θ, n = sin θ), in the target axes: Tᵀ·Qs·T, T = [m n; −n m] (see
[`_ply_Qts_bar`](@ref)). Generic in the number type.
"""
function _rotate_shear_stiffness(Qs, m, n)
    T = @SMatrix [m n; -n m]
    return transpose(T) * Qs * T
end
