#=
Shell Internal Forces
=====================
Internal force recovery for shell elements (ShellTri3, CompositeShellTri3).

Attribution: Shell element formulation based on FinEtoolsFlexStructures.jl
by Petr Krysl (UC San Diego).

Shell resultants are given per unit length at the element centroid:
- Membrane forces: Nxx, Nyy, Nxy [N/m]
- Bending moments: Mxx, Myy, Mxy [N·m/m = N]  
- Transverse shear: Qxz, Qyz [N/m]

These are stress resultants integrated through the thickness.
=#

# Formatting helper
_fmt(x::Float64, decimals::Int=2) = string(round(x, digits=decimals))

# ============================================================================
# ShellForcesWorkspace — pre-allocated buffers for zero-alloc ShellInternalForces
# ============================================================================

"""
    ShellForcesWorkspace

Scratch for the shell-resultant kernel [`_shell_resultants!`](@ref), through
`ShellInternalForces(elem, u, ws)` and `bending_moments!(M, elem, u, ws)`, so repeated
calls do not allocate. One per task; never shared between tasks running at once.
"""
struct ShellForcesWorkspace
    u_elem::Vector{Float64}   # 18
    u_local::Vector{Float64}  # 18
    gradN_e::Matrix{Float64}  # 3×2
    Bm::Matrix{Float64}       # 3×18
    Bb::Matrix{Float64}       # 3×18
    DBb::Matrix{Float64}      # 3×18
    ε::Vector{Float64}        # 3
    κ::Vector{Float64}        # 3
    Dps::Matrix{Float64}      # 3×3
    Db::Matrix{Float64}       # 3×3 bending rigidity
    H::Matrix{Float64}        # 2×2 transverse shear rigidity
    σ::Vector{Float64}        # 3
    K20::Matrix{Float64}      # 20×20 MITC3+ bending and shear (bubble recovery)
    Bc::Matrix{Float64}       # 2×20
    DBc::Matrix{Float64}      # 2×20
    Bĉ::Matrix{Float64}       # 1×20
    r::Vector{Float64}        # 8: Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz
end

function ShellForcesWorkspace()
    ShellForcesWorkspace(
        zeros(18), zeros(18),
        zeros(3, 2), zeros(3, 18), zeros(3, 18), zeros(3, 18),
        zeros(3), zeros(3),
        zeros(3, 3), zeros(3, 3), zeros(2, 2), zeros(3),
        zeros(20, 20), zeros(2, 20), zeros(2, 20), zeros(1, 20), zeros(8),
    )
end

# ============================================================================
# ShellInternalForces
# ============================================================================

"""
    ShellInternalForces

Internal force resultants for a shell element evaluated at its centroid.

# Fields
- `element::ShellElement` - Reference to the shell element
- `Nxx::Float64` - Membrane force in local X direction [N/m]
- `Nyy::Float64` - Membrane force in local Y direction [N/m]
- `Nxy::Float64` - Membrane shear force [N/m]
- `Mxx::Float64` - Bending moment about local Y axis [N·m/m]
- `Myy::Float64` - Bending moment about local X axis [N·m/m]
- `Mxy::Float64` - Twisting moment [N·m/m]
- `Qxz::Float64` - Transverse shear in X-Z plane [N/m]
- `Qyz::Float64` - Transverse shear in Y-Z plane [N/m]
- `ply_stresses::Union{Nothing, Vector{Vector{Float64}}}` - Ply stresses [σ1, σ2, τ12] 
   in ply material coordinates for each ply (composites only, `nothing` for isotropic)

# Sign Convention
- Positive Mxx causes tension on +Z face
- Positive Qxz acts in +Z direction on +X face
"""
struct ShellInternalForces
    element::ShellElement
    Nxx::Float64
    Nyy::Float64
    Nxy::Float64
    Mxx::Float64
    Myy::Float64
    Mxy::Float64
    Qxz::Float64
    Qyz::Float64
    ply_stresses::Union{Nothing, Vector{Vector{Float64}}}
end

# Type stability
Base.eltype(::Type{Vector{ShellInternalForces}}) = ShellInternalForces

# ============================================================================
# ShellDisplacements
# ============================================================================

"""
    ShellDisplacements

Displacement results for a shell element: the mean of its three corner values, local axes.

# Fields
- `element::ShellElement` - Reference to the shell element
- `u::Float64` - Translation in local X at the centroid [m]
- `v::Float64` - Translation in local Y at the centroid [m]
- `w::Float64` - Translation in local Z (out-of-plane) at the centroid [m]
- `θx::Float64` - Mean of the corner rotations about local X, not the MITC3+ centroid rotation θ₄ [rad]
- `θy::Float64` - Mean of the corner rotations about local Y, not the MITC3+ centroid rotation θ₄ [rad]
- `θz::Float64` - Mean of the corner drilling rotations about local Z [rad]
"""
struct ShellDisplacements
    element::ShellElement
    u::Float64
    v::Float64
    w::Float64
    θx::Float64
    θy::Float64
    θz::Float64
end

# Type stability
Base.eltype(::Type{Vector{ShellDisplacements}}) = ShellDisplacements

