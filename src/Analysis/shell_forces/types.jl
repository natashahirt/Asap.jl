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

Scratch for the shell-resultant readers (`ShellInternalForces(elem, u, ws)`,
`bending_moments!(M, elem, u, ws)`), so repeated calls do not allocate. One per task;
never shared between tasks running at once.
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
    K20::Matrix{Float64}      # 20×20 MITC3+ bending and shear (laminate bubble)
    Bc::Matrix{Float64}       # 2×20
    DBc::Matrix{Float64}      # 2×20
    Bĉ::Matrix{Float64}       # 1×20
    Q::Matrix{Float64}        # 2×18 condensed shear map (laminate)
    r::Vector{Float64}        # 8: Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz
end

function ShellForcesWorkspace()
    ShellForcesWorkspace(
        zeros(18), zeros(18),
        zeros(3, 2), zeros(3, 18), zeros(3, 18), zeros(3, 18),
        zeros(3), zeros(3),
        zeros(20, 20), zeros(2, 20), zeros(2, 20), zeros(1, 20), zeros(2, 18), zeros(8),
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
- `Nxx::Float64`, `Nyy::Float64` - Membrane forces ∫σxx dz, ∫σyy dz [N/m], tension positive
- `Nxy::Float64` - Membrane shear ∫τxy dz [N/m]
- `Mxx::Float64` - Bending moment ∫z·σxx dz [N·m/m]: positive puts the +z face in tension
  along x; its vector on the +x face points along +y
- `Myy::Float64` - Bending moment ∫z·σyy dz [N·m/m]: positive puts the +z face in tension
  along y; its vector on the +y face points along −x
- `Mxy::Float64` - Twisting moment ∫z·τxy dz [N·m/m]: positive gives positive shear stress
  on the +z face
- `Qxz::Float64`, `Qyz::Float64` - Transverse shears ∫τxz dz, ∫τyz dz [N/m]: positive acts
  along +z on the +x (+y) face
- `ply_stresses::Union{Nothing, Vector{Vector{Float64}}}` - Ply stresses [σ1, σ2, τ12]
   in ply material coordinates for each ply (composites only, `nothing` for isotropic)

# Sign convention (docs/conventions.md §4.2; pinned by test_shell_resultant_signs.jl)
x, y, z are the element's own axes (x̂ along edge 1→2, ẑ the normal of the node winding),
so resultants of neighbouring elements are in different in-plane axes. z runs from the
reference surface towards the +z face. On a floor meshed counter-clockwise from +Z
(ẑ = +Z), shell moments are **hogging-positive**, the opposite of a beam's `My` with
local y = +Z (C-3, kept by U-6).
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

