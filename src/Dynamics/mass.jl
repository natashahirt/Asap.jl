#=
Mass Matrix Module for Asap.jl
==============================

Provides consistent and lumped mass matrix formulations for dynamic analysis.

Three formulation types are supported:
1. Consistent with rotational inertia (most accurate)
2. Consistent without rotational inertia: the Euler–Bernoulli consistent mass, for
   frames only (shells throw)
3. Lumped diagonal with rotational inertia
(`MASS_LUMPED_NO_ROTATION` was deleted, register A-21: its M is zero on every rotation,
so modal analysis of any model with a free rotation failed.)

Mathematical formulations based on:
- Dykstra's thesis (consistent mass matrices)
- FinEtoolsFlexStructures.jl by Petr Krysl - MIT License
- Cook, Malkus, Plesha "Concepts and Applications of FEA"

References:
[1] J.H. Argyris, P.C. Dunne, D.W. Scharpf, "On large displacement-small strain 
    analysis of structures with rotational DOFs", CMAME 14 (1978) 401-451
=#

using LinearAlgebra: mul!, Symmetric

export MassMatrixType
export MASS_CONSISTENT, MASS_CONSISTENT_NO_ROTATION, MASS_LUMPED
export local_mass, global_mass, global_mass!

# =============================================================================
# Mass Matrix Type Enumeration
# =============================================================================

"""
    MassMatrixType

Enumeration of available mass matrix formulations.

- `MASS_CONSISTENT`: Consistent mass with rotational inertia (most accurate)
- `MASS_CONSISTENT_NO_ROTATION`: the Euler–Bernoulli consistent mass (cubic-Hermite
  translational mass, no rotary inertia), for frames only. Shell elements
  throw an `ArgumentError`: their consistent mass without the rotational terms is zero on
  every rotation, so M is singular and modal analysis cannot run (register A-21).
- `MASS_LUMPED`: Lumped diagonal mass with rotational inertia

(Value 4, `MASS_LUMPED_NO_ROTATION`, was deleted, register A-21; the other values are
unchanged.)
"""
@enum MassMatrixType begin
    MASS_CONSISTENT = 1
    MASS_CONSISTENT_NO_ROTATION = 2
    MASS_LUMPED = 3
end

# =============================================================================
# Local Mass Matrices (in element local coordinate system)
# =============================================================================

"""
    local_mass_consistent!(M, A, I1, I2, I3, ρ, L)

Consistent mass matrix with rotational inertia.

Formulation from Dykstra's thesis, Eq. (3.38), (3.39).

# Arguments
- `M`: Output 12×12 mass matrix (modified in place)
- `A`: Cross-sectional area [m²]
- `I1`: Polar moment of inertia (torsional) [m⁴]
- `I2`: Moment of inertia about local y-axis [m⁴]  
- `I3`: Moment of inertia about local z-axis [m⁴]
- `ρ`: Mass density [kg/m³]
- `L`: Element length [m]
"""
function local_mass_consistent!(M::AbstractMatrix, A, I1, I2, I3, ρ, L)
    fill!(M, 0.0)
    
    # Translational and coupled terms
    c1 = ρ * A * L
    M[1, 1] = c1 * (1/3)
    M[1, 7] = c1 * (1/6)
    M[2, 2] = c1 * (13/35)
    M[2, 6] = c1 * (11*L/210)
    M[2, 8] = c1 * (9/70)
    M[2, 12] = c1 * (-13*L/420)
    M[3, 3] = c1 * (13/35)
    M[3, 5] = c1 * (-11*L/210)
    M[3, 9] = c1 * (9/70)
    M[3, 11] = c1 * (13*L/420)
    M[4, 4] = ρ * L * I1 / 3
    M[4, 10] = ρ * L * I1 / 6
    M[5, 5] = c1 * (L^2/105)
    M[5, 9] = c1 * (-13*L/420)
    M[5, 11] = c1 * (-L^2/140)
    M[6, 6] = c1 * (L^2/105)
    M[6, 8] = c1 * (13*L/420)
    M[6, 12] = c1 * (-L^2/140)
    M[7, 7] = c1 * (1/3)
    M[8, 8] = c1 * (13/35)
    M[8, 12] = c1 * (-11*L/210)
    M[9, 9] = c1 * (13/35)
    M[9, 11] = c1 * (11*L/210)
    M[10, 10] = ρ * L * I1 / 3
    M[11, 11] = c1 * (L^2/105)
    M[12, 12] = c1 * (L^2/105)
    
    # Rotary inertia: ρ·I·∫N'ᵢN'ⱼ dx over the cubic-Hermite slopes, with I the bending
    # inertia of the same plane as the stiffness block (K.jl: I3 = Iz with v/θz,
    # I2 = Iy with w/θy). Derived from the shape functions; plane consistency with K.jl.
    c2 = ρ / L
    M[2, 2] += c2 * (6/5 * I3)
    M[2, 6] += c2 * (L/10 * I3)
    M[2, 8] += c2 * (-6/5 * I3)
    M[2, 12] += c2 * (L/10 * I3)
    M[3, 3] += c2 * (6/5 * I2)
    M[3, 5] += c2 * (-L/10 * I2)
    M[3, 9] += c2 * (-6/5 * I2)
    M[3, 11] += c2 * (-L/10 * I2)
    M[5, 5] += c2 * (2*L^2/15 * I2)
    M[5, 9] += c2 * (L/10 * I2)
    M[5, 11] += c2 * (-L^2/30 * I2)
    M[6, 6] += c2 * (2*L^2/15 * I3)
    M[6, 8] += c2 * (-L/10 * I3)
    M[6, 12] += c2 * (-L^2/30 * I3)
    M[8, 8] += c2 * (6/5 * I3)
    M[8, 12] += c2 * (-L/10 * I3)
    M[9, 9] += c2 * (6/5 * I2)
    M[9, 11] += c2 * (L/10 * I2)
    M[11, 11] += c2 * (2*L^2/15 * I2)
    M[12, 12] += c2 * (2*L^2/15 * I3)
    
    # Complete lower triangle (symmetric matrix)
    _complete_symmetric!(M)
    
    return M
end

"""
    local_mass_consistent_no_rotation!(M, A, I1, I2, I3, ρ, L)

Consistent mass matrix without rotary inertia terms: the Euler–Bernoulli consistent mass
(cubic-Hermite translational mass; torsion keeps ρ·J·L/3, ρ·J·L/6).
"""
function local_mass_consistent_no_rotation!(M::AbstractMatrix, A, I1, I2, I3, ρ, L)
    fill!(M, 0.0)
    
    c1 = ρ * A * L
    M[1, 1] = c1 * (1/3)
    M[1, 7] = c1 * (1/6)
    M[2, 2] = c1 * (13/35)
    M[2, 6] = c1 * (11*L/210)
    M[2, 8] = c1 * (9/70)
    M[2, 12] = c1 * (-13*L/420)
    M[3, 3] = c1 * (13/35)
    M[3, 5] = c1 * (-11*L/210)
    M[3, 9] = c1 * (9/70)
    M[3, 11] = c1 * (13*L/420)
    M[4, 4] = ρ * L * I1 / 3
    M[4, 10] = ρ * L * I1 / 6
    M[5, 5] = c1 * (L^2/105)
    M[5, 9] = c1 * (-13*L/420)
    M[5, 11] = c1 * (-L^2/140)
    M[6, 6] = c1 * (L^2/105)
    M[6, 8] = c1 * (13*L/420)
    M[6, 12] = c1 * (-L^2/140)
    M[7, 7] = c1 * (1/3)
    M[8, 8] = c1 * (13/35)
    M[8, 12] = c1 * (-11*L/210)
    M[9, 9] = c1 * (13/35)
    M[9, 11] = c1 * (11*L/210)
    M[10, 10] = ρ * L * I1 / 3
    M[11, 11] = c1 * (L^2/105)
    M[12, 12] = c1 * (L^2/105)
    
    _complete_symmetric!(M)
    
    return M
end

"""
    local_mass_lumped!(M, A, I1, I2, I3, ρ, L)

Lumped diagonal mass matrix with rotational inertia.
"""
function local_mass_lumped!(M::AbstractMatrix, A, I1, I2, I3, ρ, L)
    fill!(M, 0.0)
    
    HLM = A * ρ * L / 2.0  # Half-length mass
    HLI1 = ρ * I1 * L / 2.0
    HLI2 = ρ * I2 * L / 2.0
    HLI3 = ρ * I3 * L / 2.0
    
    # Translational DOFs
    M[1, 1] = HLM
    M[2, 2] = HLM
    M[3, 3] = HLM
    M[7, 7] = HLM
    M[8, 8] = HLM
    M[9, 9] = HLM
    
    # Rotational DOFs (with inertia)
    M[4, 4] = HLI1
    M[5, 5] = HLI2
    M[6, 6] = HLI3
    M[10, 10] = HLI1
    M[11, 11] = HLI2
    M[12, 12] = HLI3
    
    return M
end

"""
Complete lower triangle of symmetric matrix (in-place).
"""
function _complete_symmetric!(M::AbstractMatrix)
    n = size(M, 1)
    for i in 2:n
        for j in 1:i-1
            M[i, j] = M[j, i]
        end
    end
    return M
end

# =============================================================================
# Main Interface Functions
# =============================================================================

"""
    local_mass(element::Element; type=MASS_CONSISTENT)

Compute the local mass matrix for a frame element.

# Arguments
- `element::Element`: Frame element
- `type::MassMatrixType`: Mass matrix formulation (default: `MASS_CONSISTENT`)

# Returns
- `Matrix{Float64}`: 12×12 mass matrix of the member in element local coordinates, on
  the member line (on an eccentric element, the offset line; `global_mass` applies `Te`)

# Example
```julia
M_local = local_mass(beam; type=MASS_LUMPED)
```
"""
function local_mass(element::Element; type::MassMatrixType = MASS_CONSISTENT)
    # Extract section properties
    sec = element.section
    A = sec.A
    I1 = sec.J   # Polar/torsional
    I2 = sec.Iy  # about local y (x–z plane)
    I3 = sec.Iz  # about local z (x–y plane)
    ρ = sec.ρ
    L = element.length
    
    return _frame_local_mass!(zeros(12, 12), type, A, I1, I2, I3, ρ, L)
end

"""
    _frame_local_mass!(M, type, A, I1, I2, I3, ρ, L) -> M

The local 12×12 frame mass of formulation `type` written into `M` (any number type):
the one dispatch over `MassMatrixType` for frames, used by `local_mass` and by the mass
derivative (register A-14). I1 = J, I2 = Iy, I3 = Iz.
"""
function _frame_local_mass!(M::AbstractMatrix, type::MassMatrixType, A, I1, I2, I3, ρ, L)
    if type == MASS_CONSISTENT
        local_mass_consistent!(M, A, I1, I2, I3, ρ, L)
    elseif type == MASS_CONSISTENT_NO_ROTATION
        local_mass_consistent_no_rotation!(M, A, I1, I2, I3, ρ, L)
    else
        local_mass_lumped!(M, A, I1, I2, I3, ρ, L)
    end
    return M
end

"""
    _frame_M_global(element::Element, xs, xe, A, Iz, Iy, J, type, ρ = element.section.ρ) -> Matrix

Global 12×12 mass of `element` from its end positions `xs`, `xe` (m) and section
properties (SI), generic in the number type: the steps of `global_mass` (`_frame_geometry`
for L and R, as `lcs!`/`R!`/`length!` store them, `_frame_local_mass!`,
`_member_line_congruence`). Ψ comes from the element, ρ from its section unless given.
Dual inputs give dM/dp.
"""
function _frame_M_global(element::Element, xs::AbstractVector, xe::AbstractVector,
                         A, Iz, Iy, J, type::MassMatrixType, ρ = element.section.ρ)
    L, _, Λ = _frame_geometry(xs, xe, element.Ψ)
    T = float(promote_type(typeof(L), eltype(Λ), typeof(A), typeof(Iz), typeof(Iy), typeof(J), typeof(ρ)))
    M = _frame_local_mass!(zeros(T, 12, 12), type, A, J, Iy, Iz, ρ, L)
    return _member_line_congruence(element, M, _fill_R12!(zeros(T, 12, 12), Λ), "mass")
end

"""
    global_mass(element::Element; type=MASS_CONSISTENT)

Compute the mass matrix in global coordinates: `Rᵀ M_local R`, and on an eccentric
element `Rᵀ Teᵀ M_local Te R` (`_member_line_global`, Register A-16). The member's mass
sits on the offset line, where its stiffness `Rᵀ Teᵀ K_l Te R` puts the member; a mass
offset by `e` from its node adds the parallel-axis inertia `m(|e|²I − e eᵀ)` and the
coupling `±m[e]×` at that node. Axial offsets (`e_start_f1`, `e_end_f1` ≠ 0) throw an
`ArgumentError`, as geometric stiffness and member loads do (A-46, A-41(d)).

# Arguments
- `element::Element`: Frame element (must have transformation matrix `R` computed)
- `type::MassMatrixType`: Mass matrix formulation

# Returns  
- `Matrix{Float64}`: 12×12 mass matrix in global coordinates
"""
function global_mass(element::Element; type::MassMatrixType = MASS_CONSISTENT)
    M_local = local_mass(element; type=type)
    return _member_line_global(element, M_local, "mass")
end

"""
    global_mass!(element::Element, M::Matrix{Float64}; type=MASS_CONSISTENT)

Compute the global mass matrix of [`global_mass`](@ref) into `M`.

# Arguments
- `element::Element`: Frame element
- `M::Matrix{Float64}`: Pre-allocated 12×12 output matrix
- `type::MassMatrixType`: Mass matrix formulation
"""
function global_mass!(element::Element, M::Matrix{Float64}; type::MassMatrixType = MASS_CONSISTENT)
    return copyto!(M, global_mass(element; type=type))
end

# =============================================================================
# Shell Element Mass Matrices
# =============================================================================
#
# Shell elements (ShellTri3) with 6 DOFs per node:
# [u, v, w, θx, θy, θz] at each of 3 nodes = 18 DOFs total
#
# Mass formulations:
# - Lumped: m/3 at each node for translational DOFs
# - Consistent: Uses shape function integration (more accurate)
#
# Reference: Cook et al., "Concepts and Applications of FEA"
# =============================================================================

"""Shell elements have no Euler–Bernoulli (no-rotation) consistent mass: without the
rotational terms M is zero on every rotation and singular (register A-21)."""
function _shell_no_rotation_error(element)
    throw(ArgumentError(
        "MASS_CONSISTENT_NO_ROTATION is not defined for $(nameof(typeof(element))) " *
        "elements (elementID $(element.elementID)): it is the Euler–Bernoulli consistent " *
        "mass for frames; a shell's mass without rotational terms is singular " *
        "on its rotations (register A-21). Use MASS_CONSISTENT or MASS_LUMPED."))
end

"""
    local_mass(element::ShellTri3; type=MASS_LUMPED)

Compute the mass matrix for a triangular shell element, in element axes, from its
section's mass per area `m` (kg/m²), first mass moment `S` (kg/m) and rotary inertia `I`
(kg) per area ([`ShellSection`](@ref)); `S` enters with the section's side
(`_section_side`: ±S as the section's z is ± the element normal).

# Mass formulations
- `MASS_LUMPED`: m·Ae/3 on each translation and I·Ae/3 on each rotation (diagonal when
  S = 0), S·Ae/3 coupling u–θy and −S·Ae/3 coupling v–θx at each node
- `MASS_CONSISTENT`: the same with the pattern (Ae/12)·[2 1 1; 1 2 1; 1 1 2] (full matrix)
- The drilling rotation θz gets the rotary inertia about the mass centre, I − S²/m (I when
  S = 0, the 0.6 value; see `_shell_local_mass`)
- `MASS_CONSISTENT_NO_ROTATION` throws an `ArgumentError` (no rotational mass: M singular)
"""
function local_mass(element::ShellTri3; type::MassMatrixType = MASS_LUMPED)
    type == MASS_CONSISTENT_NO_ROTATION && _shell_no_rotation_error(element)
    s = element.section
    return _shell_local_mass(s.m, s.I, _element_S(element, _stored_axes(element)[2], s.S),
                             element.area, type)
end

"""The section's first mass moment `S` in element axes, for element normal `ẑ`: S itself
when zero (no side needed, as for an isotropic section), else `_section_side`·S."""
_element_S(elem::ShellTri3, z, S) = iszero(S) ? S : _section_side(elem, z) * S

"""
    _shell_local_mass(m, I, S, A, type) -> Matrix

The 18×18 mass, in element axes, of a flat triangle of area `A` (m²), mass per area `m`
(kg/m²), rotary inertia per area `I` (kg) and first mass moment `S` (kg/m, along the
element normal), formulation `type` (`MASS_LUMPED` or `MASS_CONSISTENT`; the caller
refuses `MASS_CONSISTENT_NO_ROTATION`), generic in the number type:
`local_mass(::ShellTri3)` calls it with the section's fields, the mass derivative
(register A-14) with duals.

A point at height z above the reference surface moves u + θ × (z·ẑ), i.e.
(u + zθy, v − zθx, w) in element axes (right-hand rotations, as `rigid_link_transformation`),
so ∫ρ|u̇(z)|² dz = m(u̇² + v̇² + ẇ²) + 2S(u̇θ̇y − v̇θ̇x) + I(θ̇x² + θ̇y²). Linear shape functions
on a triangle, ∫NᵢNⱼ dA = A/12·(1 + δᵢⱼ): each coefficient times ∫NᵢNⱼ dA (consistent),
each row summed onto its node for the lumped mass (A/3 per node). The drilling rotation
θz has no inertia in this kinematics; it gets I − S²/m, the rotary inertia about the mass
centre (ENGINEERING JUDGMENT, register A-496: as θx, θy for S = 0, the 0.6 value, and
independent of where the reference surface is, as a rigid offset of the same plate gives).
For an isotropic section m = ρt, S = 0 and I = ρt³/12, the 0.6 values (there written
m·t²/12); S = 0 gives the 0.6 matrices bitwise.
"""
function _shell_local_mass(m, I, S, A, type::MassMatrixType)
    M = zeros(float(promote_type(typeof(m), typeof(I), typeof(S), typeof(A))), 18, 18)
    Iz = iszero(S) ? I : I - S^2 / m
    if type == MASS_LUMPED
        m_node = m * A / 3.0
        I_node = I * A / 3.0
        for base in (0, 6, 12), d in 1:3
            M[base + d, base + d] = m_node        # u, v, w
            M[base + 3 + d, base + 3 + d] = I_node  # θx, θy, θz
        end
        if !iszero(S)
            S_node = S * A / 3.0
            for base in (0, 6, 12)
                M[base + 6, base + 6] = Iz * A / 3.0
                M[base + 1, base + 5] = M[base + 5, base + 1] = S_node     # u–θy
                M[base + 2, base + 4] = M[base + 4, base + 2] = -S_node    # v–θx
            end
        end
    else
        c = m * A / 12.0
        cI = I * A / 12.0
        for i in 0:2, j in 0:2, d in 1:3
            w = i == j ? 2 : 1
            M[6i + d, 6j + d] = w * c
            M[6i + 3 + d, 6j + 3 + d] = w * cI
        end
        if !iszero(S)
            cS = S * A / 12.0
            cz = Iz * A / 12.0
            for i in 0:2, j in 0:2
                w = i == j ? 2 : 1
                M[6i + 6, 6j + 6] = w * cz
                M[6i + 1, 6j + 5] = M[6j + 5, 6i + 1] = w * cS       # u–θy
                M[6i + 2, 6j + 4] = M[6j + 4, 6i + 2] = -w * cS      # v–θx
            end
        end
    end
    return M
end

"""
    global_mass(element::ShellTri3; type=MASS_LUMPED)

Compute the shell mass matrix in global coordinates.

The lumped mass of a section without a first mass moment is diagonal with equal
entries on each node's translations and on its rotations, so it is the same in global
coordinates; otherwise the mass is transformed, Rᵀ M R.
"""
function global_mass(element::ShellTri3; type::MassMatrixType = MASS_LUMPED)
    M_local = local_mass(element; type=type)
    
    if type == MASS_LUMPED && iszero(element.section.S)
        # Lumped mass is diagonal - already in global coords
        return M_local
    else
        # Transform consistent mass to global coordinates
        # M_global = R' * M_local * R
        return element.R' * M_local * element.R
    end
end

"""
    _shell_M_global(elem::ShellTri3, X, type, m = elem.section.m, I = elem.section.I,
                    S = elem.section.S) -> Matrix

Global 18×18 mass of `elem` from its node coordinates `X` (3×3, row = node, m), generic
in the number type: the steps of `global_mass` (`_shell_frame` for the axes and area, as
`lcs!` stores them, `_shell_local_mass` with S on the section's side, and, for the consistent mass or a
first mass moment, `Rᵀ M R` with `_build_transformation!`). `m`, `I` and `S` come from the
section unless given. Dual inputs give dM/dp (register A-14).
"""
function _shell_M_global(elem::ShellTri3, X::AbstractMatrix, type::MassMatrixType,
                         m = elem.section.m, I = elem.section.I, S = elem.section.S)
    type == MASS_CONSISTENT_NO_ROTATION && _shell_no_rotation_error(elem)
    E_G, _, Ae = _shell_frame(X)
    Se = _element_S(elem, (E_G[1, 3], E_G[2, 3], E_G[3, 3]), S)
    M = _shell_local_mass(m, I, Se, Ae, type)
    type == MASS_LUMPED && iszero(Se) && return M
    R = zeros(promote_type(eltype(E_G), eltype(M)), 18, 18)
    _build_transformation!(R, E_G)
    return R' * M * R
end
