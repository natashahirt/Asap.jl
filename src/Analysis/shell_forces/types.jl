#=
Shell Internal Forces
=====================
Internal force recovery for shell elements (ShellTri3).

Attribution: Shell element formulation based on FinEtoolsFlexStructures.jl
by Petr Krysl (UC San Diego).

Shell resultants are given per unit length at the element centroid:
- Membrane forces: Nxx, Nyy, Nxy [N/m]
- Bending moments: Mxx, Myy, Mxy [N·m/m = N]  
- Transverse shear: Qxz, Qyz [N/m]

These are stress resultants integrated through the thickness.
=#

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
    u_elem::Vector{Float64}   # 18 global DOFs of the element
    r::Vector{Float64}        # 8: Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz
end

ShellForcesWorkspace() = ShellForcesWorkspace(zeros(18), zeros(8))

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

# Sign convention (docs/conventions.md §4.2; pinned by test_shell_resultant_signs.jl)
x, y, z are the element's material frame (user decision 16 Dec 2026, register A-497;
`_material_frame`): x the element's `material_axis` (global X when none is given)
projected onto the element plane, z the element normal on the `reference_normal` side
(default +Z), y = z × x. The values do not depend on the node order or on which edge is
first, and neighbouring elements of a plane share axes. z runs from the reference surface
towards the +z face. On a floor with the defaults (x = X, y = Y, z = +Z) shell moments
are **hogging-positive**, the opposite of a beam's `Mz` with local y = +Z (C-3, kept by
U-6). An element whose frame is undefined (its normal within 1° of perpendicular to
`reference_normal`, or the axis within 1° of its normal: a wall with the defaults, say)
refuses, naming the keyword to pass.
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
end

