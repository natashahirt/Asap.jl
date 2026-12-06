#=
Mass Matrix Module for Asap.jl
==============================

Provides consistent and lumped mass matrix formulations for dynamic analysis.

Three formulation types are supported:
1. Consistent with rotational inertia (most accurate)
2. Consistent without rotational inertia: the Euler–Bernoulli consistent mass, for
   frames and trusses only (shells throw)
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
  translational mass, no rotary inertia), for frames and trusses only. Shell elements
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
    # inertia of the same plane as the stiffness block (K.jl: I3 = Ix with v/θz,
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
    I2 = sec.Iy  # Weak axis
    I3 = sec.Ix  # Strong axis
    ρ = sec.ρ
    L = element.length
    
    return _frame_local_mass!(zeros(12, 12), type, A, I1, I2, I3, ρ, L)
end

"""
    _frame_local_mass!(M, type, A, I1, I2, I3, ρ, L) -> M

The local 12×12 frame mass of formulation `type` written into `M` (any number type):
the one dispatch over `MassMatrixType` for frames, used by `local_mass` and by the mass
derivative (register A-14). I1 = J, I2 = Iy, I3 = Ix.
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
    _frame_M_global(element::Element, xs, xe, A, Ix, Iy, J, type) -> Matrix

Global 12×12 mass of `element` from its end positions `xs`, `xe` (m) and section
properties (SI), generic in the number type: the steps of `global_mass` (`_frame_geometry`
for L and R, as `lcs!`/`R!`/`length!` store them, `_frame_local_mass!`,
`_member_line_congruence`). ρ and Ψ come from the element. Dual inputs give dM/dp.
"""
function _frame_M_global(element::Element, xs::AbstractVector, xe::AbstractVector,
                         A, Ix, Iy, J, type::MassMatrixType)
    L, _, Λ = _frame_geometry(xs, xe, element.Ψ)
    T = float(promote_type(typeof(L), eltype(Λ), typeof(A), typeof(Ix), typeof(Iy), typeof(J)))
    M = _frame_local_mass!(zeros(T, 12, 12), type, A, J, Iy, Ix, element.section.ρ, L)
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
# Truss Element Mass
# =============================================================================

"""
    local_mass(element::TrussElement; type=MASS_LUMPED)

Compute the local mass matrix for a truss element.

For truss elements, only consistent and lumped formulations are available
(no rotational DOFs).
"""
function local_mass(element::TrussElement; type::MassMatrixType = MASS_LUMPED)
    sec = element.section
    A = sec.A
    ρ = sec.ρ
    L = element.length
    
    M = zeros(6, 6)
    HLM = A * ρ * L / 2.0
    
    if type == MASS_LUMPED
        # Lumped mass (diagonal)
        M[1, 1] = HLM
        M[2, 2] = HLM
        M[3, 3] = HLM
        M[4, 4] = HLM
        M[5, 5] = HLM
        M[6, 6] = HLM
    else
        # Consistent mass
        c = ρ * A * L
        M[1, 1] = c/3;  M[1, 4] = c/6
        M[2, 2] = c/3;  M[2, 5] = c/6
        M[3, 3] = c/3;  M[3, 6] = c/6
        M[4, 1] = c/6;  M[4, 4] = c/3
        M[5, 2] = c/6;  M[5, 5] = c/3
        M[6, 3] = c/6;  M[6, 6] = c/3
    end
    
    return M
end

function global_mass(element::TrussElement; type::MassMatrixType = MASS_LUMPED)
    M_local = local_mass(element; type=type)
    # Truss R is 2×6, need to expand for mass transformation
    # For diagonal lumped mass, transformation is trivial
    if type == MASS_LUMPED
        return M_local  # Already in global coords for diagonal
    else
        # Build full 6×6 transformation from element R
        R_full = zeros(6, 6)
        R_full[1:3, 1:3] = element.R[1:1, 1:3]' * element.R[1:1, 1:3] # This isn't quite right
        # For truss, the consistent mass is simpler - just transform the axial component
        return M_local  # Approximate for now
    end
end

# =============================================================================
# Shell Element Mass Matrices
# =============================================================================
#
# Shell elements (ShellTri3, CompositeShellTri3) with 6 DOFs per node:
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
        "mass for frames and trusses; a shell's mass without rotational terms is singular " *
        "on its rotations (register A-21). Use MASS_CONSISTENT or MASS_LUMPED."))
end

"""
    local_mass(element::ShellTri3; type=MASS_LUMPED)

Compute the mass matrix for a triangular shell element.

For shell elements with 6 DOFs per node (18 total), the mass is distributed
based on the element area and material density.

# Mass formulations
- `MASS_LUMPED`: 1/3 of element mass at each node (diagonal matrix)
- `MASS_CONSISTENT`: Shape function weighted distribution (full matrix)
- Both add rotational DOF mass terms (∝ t²/12)
- `MASS_CONSISTENT_NO_ROTATION` throws an `ArgumentError` (no rotational mass: M singular)
"""
function local_mass(element::ShellTri3; type::MassMatrixType = MASS_LUMPED)
    type == MASS_CONSISTENT_NO_ROTATION && _shell_no_rotation_error(element)
    # thickness (m), area (m²), density (kg/m³): Float64 SI fields
    return _shell_local_mass(element.thickness, element.area, element.ρ, type)
end

"""
    _shell_local_mass(t, A, ρ, type) -> Matrix

The 18×18 mass of a flat triangle of thickness `t` (m), area `A` (m²) and density `ρ`
(kg/m³), formulation `type` (`MASS_LUMPED` or `MASS_CONSISTENT`; the caller refuses
`MASS_CONSISTENT_NO_ROTATION`), generic in the number type: `local_mass(::ShellTri3)`
calls it with the element's fields, the mass derivative (register A-14) with duals.
"""
function _shell_local_mass(t, A, ρ, type::MassMatrixType)
    # Total element mass
    m_total = ρ * t * A
    
    M = zeros(float(promote_type(typeof(t), typeof(A), typeof(ρ))), 18, 18)
    
    if type == MASS_LUMPED
        # Lumped mass: 1/3 of total mass at each node
        m_node = m_total / 3.0
        
        # Translational DOFs (indices 1,2,3 for node 1, 7,8,9 for node 2, etc.)
        for node_idx in 0:2
            base = node_idx * 6
            M[base + 1, base + 1] = m_node  # u
            M[base + 2, base + 2] = m_node  # v
            M[base + 3, base + 3] = m_node  # w
        end
        
        # Rotational inertia (approximate)
        # I ≈ m * t² / 12 for a plate
        I_node = m_node * t^2 / 12.0
        for node_idx in 0:2
            base = node_idx * 6
            M[base + 4, base + 4] = I_node  # θx
            M[base + 5, base + 5] = I_node  # θy
            M[base + 6, base + 6] = I_node  # θz (drilling)
        end
        
    else
        # Consistent mass matrix using shape functions
        # For triangular element with linear shape functions:
        # M_ij = ∫∫ ρ*t*N_i*N_j dA
        #
        # For constant thickness and density:
        # M = (ρ*t*A/12) * [2 1 1; 1 2 1; 1 1 2] for each DOF
        
        c = ρ * t * A / 12.0
        
        # Pattern for consistent mass (3x3 blocks)
        # Diagonal blocks: 2*c, Off-diagonal: 1*c
        for dof in 1:3  # For each translational DOF (u, v, w)
            for i in 0:2  # Node i
                for j in 0:2  # Node j
                    row = i * 6 + dof
                    col = j * 6 + dof
                    if i == j
                        M[row, col] = 2 * c
                    else
                        M[row, col] = 1 * c
                    end
                end
            end
        end
        
        # Rotational inertia terms
        I_factor = c * t^2 / 12.0
        for dof in 4:6  # For each rotational DOF (θx, θy, θz)
            for i in 0:2
                for j in 0:2
                    row = i * 6 + dof
                    col = j * 6 + dof
                    if i == j
                        M[row, col] = 2 * I_factor
                    else
                        M[row, col] = 1 * I_factor
                    end
                end
            end
        end
    end
    
    return M
end

"""
    global_mass(element::ShellTri3; type=MASS_LUMPED)

Compute the shell mass matrix in global coordinates.

For shell elements, the lumped mass is already in global coordinates
(diagonal matrix). Consistent mass requires transformation.
"""
function global_mass(element::ShellTri3; type::MassMatrixType = MASS_LUMPED)
    M_local = local_mass(element; type=type)
    
    if type == MASS_LUMPED
        # Lumped mass is diagonal - already in global coords
        return M_local
    else
        # Transform consistent mass to global coordinates
        # M_global = R' * M_local * R
        return element.R' * M_local * element.R
    end
end

"""
    _shell_M_global(elem::ShellTri3, X, t, type) -> Matrix

Global 18×18 mass of `elem` from its node coordinates `X` (3×3, row = node, m) and
thickness `t` (m), generic in the number type: the steps of `global_mass` (`_shell_frame`
for the axes and area, as `lcs!` stores them, `_shell_local_mass`, and for the consistent
mass `Rᵀ M R` with `_build_transformation!`). ρ comes from the element. Dual inputs give
dM/dp (register A-14).
"""
function _shell_M_global(elem::ShellTri3, X::AbstractMatrix, t, type::MassMatrixType)
    type == MASS_CONSISTENT_NO_ROTATION && _shell_no_rotation_error(elem)
    E_G, _, Ae = _shell_frame(X)
    M = _shell_local_mass(t, Ae, elem.ρ, type)
    type == MASS_LUMPED && return M
    R = zeros(promote_type(eltype(E_G), eltype(M)), 18, 18)
    _build_transformation!(R, E_G)
    return R' * M * R
end

"""
    local_mass(element::CompositeShellTri3; type=MASS_LUMPED)

Compute the mass matrix for a composite shell element.

Uses the laminate's total areal density (sum of ply densities × thicknesses).
`MASS_CONSISTENT_NO_ROTATION` throws an `ArgumentError`, as for `ShellTri3`.
"""
function local_mass(element::CompositeShellTri3; type::MassMatrixType = MASS_LUMPED)
    type == MASS_CONSISTENT_NO_ROTATION && _shell_no_rotation_error(element)
    A = element.area  # m²
    
    # Get total thickness and areal mass from laminate
    total_thickness = thickness(element.laminate)
    
    # Calculate areal mass density from plies
    # Each ply has: thickness, density (from material)
    areal_mass = 0.0
    for ply in element.laminate.plies
        # Ply stores thickness and has material with density
        ply_t = ply.thickness
        ply_ρ = ply.ρ  # density stored in ply
        areal_mass += ply_ρ * ply_t
    end
    
    # Total element mass
    m_total = areal_mass * A
    
    M = zeros(18, 18)
    
    if type == MASS_LUMPED
        m_node = m_total / 3.0
        
        for node_idx in 0:2
            base = node_idx * 6
            M[base + 1, base + 1] = m_node
            M[base + 2, base + 2] = m_node
            M[base + 3, base + 3] = m_node
        end
        
        I_node = m_node * total_thickness^2 / 12.0
        for node_idx in 0:2
            base = node_idx * 6
            M[base + 4, base + 4] = I_node
            M[base + 5, base + 5] = I_node
            M[base + 6, base + 6] = I_node
        end
        
    else
        # Consistent mass
        c = areal_mass * A / 12.0
        
        for dof in 1:3
            for i in 0:2
                for j in 0:2
                    row = i * 6 + dof
                    col = j * 6 + dof
                    M[row, col] = (i == j) ? 2*c : c
                end
            end
        end
        
        I_factor = c * total_thickness^2 / 12.0
        for dof in 4:6
            for i in 0:2
                for j in 0:2
                    row = i * 6 + dof
                    col = j * 6 + dof
                    M[row, col] = (i == j) ? 2*I_factor : I_factor
                end
            end
        end
    end
    
    return M
end

function global_mass(element::CompositeShellTri3; type::MassMatrixType = MASS_LUMPED)
    M_local = local_mass(element; type=type)
    
    if type == MASS_LUMPED
        return M_local
    else
        return element.R' * M_local * element.R
    end
end