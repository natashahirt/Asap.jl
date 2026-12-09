# ============================================================================
# Helper: Extract element DOFs from global displacement vector
# ============================================================================

"""
    _extract_local_dofs(elem::ShellElement, u_global::Vector{Float64})

Extract and transform element DOFs from global displacement vector to local coordinates.
Returns the 18-element local displacement vector.
"""
function _extract_local_dofs(elem::ShellElement, u_global::Vector{Float64})
    u_elem = zeros(18)
    for (i, node) in enumerate(elem.nodes)
        for j in 1:6
            u_elem[(i-1)*6 + j] = u_global[node.globalID[j]]
        end
    end
    return elem.R * u_elem
end

"""
    _shell_dofs!(u_e, elem, u_global) -> u_e

The 18 global DOFs of `elem` (its nodes' `globalID`, node by node) gathered from
`u_global` into `u_e`.
"""
@inline function _shell_dofs!(u_e::Vector{Float64}, elem::ShellElement, u_global::AbstractVector{Float64})
    @inbounds for (i, node) in enumerate(elem.nodes)
        off = (i - 1) * 6
        for j in 1:6
            u_e[off + j] = u_global[node.globalID[j]]
        end
    end
    return u_e
end

"""
    _shell_resultants!(out, elem::ShellTri3, u_e) -> out

The shell-resultant kernel: the centroid resultants of `elem`,
`out = [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (N/m, N·m/m, N/m, local axes), for the
18-vector `u_e` of the element's global DOFs (m, rad; [`_shell_dofs!`](@ref)):
`out = elem.Br·u_e`. `Br` is built with the element's stiffness, from the same matrices
(`global_K!`, [`_shell_local_K`](@ref)), so the resultants belong to the stiffness the
model was solved with; a section edited after the last `process!`/`update!` reaches
neither. Linear in `u_e`, no load term.
"""
_shell_resultants!(out::AbstractVector{Float64}, elem::ShellTri3, u_e::AbstractVector{Float64}) =
    mul!(out, elem.Br, u_e)

"""
    ShellInternalForces(elem::ShellTri3, u_global[, ws::ShellForcesWorkspace])

Shell internal force resultants of a ShellTri3 element at its centroid
([`_shell_resultants!`](@ref)) from the global displacement vector `u_global` of a
solved model. Pass a workspace to avoid allocating one per call.

# Example
```julia
model = Model(nodes, [], shells, [load])
process!(model)
solve!(model)

sif = ShellInternalForces(shells[1], model.u)
println("Mx = \$(sif.Mxx) N·m/m")
```
"""
function ShellInternalForces(elem::ShellTri3, u_global::Vector{Float64},
                             ws::ShellForcesWorkspace = ShellForcesWorkspace())
    r = _shell_resultants!(ws.r, elem, _shell_dofs!(ws.u_elem, elem, u_global))
    return ShellInternalForces(elem, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], nothing)
end

"""
    bending_moments!(M, elem::ShellTri3, u_global[, ws::ShellForcesWorkspace]) -> M

Bending moments `[Mxx, Myy, Mxy]` (N·m/m, local axes) at the centroid of `elem`,
written into the 3-vector `M`: rows 4–6 of the shell-resultant kernel
[`_shell_resultants!`](@ref). Pass a workspace to avoid allocating one per call.
"""
function bending_moments!(M::AbstractVector{Float64}, elem::ShellTri3,
                          u_global::Vector{Float64}, ws::ShellForcesWorkspace = ShellForcesWorkspace())
    r = _shell_resultants!(ws.r, elem, _shell_dofs!(ws.u_elem, elem, u_global))
    M[1] = r[4]; M[2] = r[5]; M[3] = r[6]
    return M
end

"""
    bending_moments(elem::ShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Bending moments `[Mxx, Myy, Mxy]` in local coordinates ([`bending_moments!`](@ref)).
"""
bending_moments(elem::ShellTri3, u_global::Vector{Float64}) = bending_moments!(zeros(3), elem, u_global)

"""
    ShellInternalForces(elem::CompositeShellTri3, u_global[, ws::ShellForcesWorkspace])

Centroid resultants of a laminate element (design note docs/mitc3plus_plan.md §4.3, §6):
N = Aε₀ + Bκ, M = Bε₀ + Dκ (`laminate_stiffnesses`; ε₀ and κ the constant CST strains and
corner curvature, the bubble dropping out at the barycentre), and Q = H·γ_c
(`_condensed_shear!` on the MITC3+ kernel) with the laminate's D and H
(`laminate_transverse_shear_stiffness`), as its stiffness uses them. Also the ply
stresses at the middle of each ply (`ply_stresses`). N and M are about the laminate
reference surface (`Laminate.offset`); H, and so Q, do not depend on the offset.
"""
function ShellInternalForces(elem::CompositeShellTri3, u_global::Vector{Float64},
                             ws::ShellForcesWorkspace = ShellForcesWorkspace())
    mul!(ws.u_local, elem.R, _shell_dofs!(ws.u_elem, elem, u_global))
    _compute_gradN_Ae!(ws.gradN_e, elem.ecoords_e)
    mul!(ws.ε, _Bmmat!(ws.Bm, ws.gradN_e), ws.u_local)
    mul!(ws.κ, _Bbmat!(ws.Bb, ws.gradN_e), ws.u_local)
    A, B, D = laminate_stiffnesses(elem.laminate)
    N = A * ws.ε + B * ws.κ
    M = B * ws.ε + D * ws.κ
    K = fill!(ws.K20, 0.0)
    _add_mitc3plus_bending_shear!(K, ws.Bb, ws.DBb, ws.Bc, ws.DBc, ws.Bĉ, ws.gradN_e, elem.ecoords_e,
                                  elem.area, D, laminate_transverse_shear_stiffness(elem.laminate),
                                  MITC3PLUS_D)
    Q = mul!(view(ws.r, 7:8), _condensed_shear!(ws.Q, K, ws.DBc), ws.u_local)
    plies = [ply_stresses(elem, u_global, i; z_position = :middle) for i in eachindex(elem.laminate.plies)]
    return ShellInternalForces(elem, N[1], N[2], N[3], M[1], M[2], M[3], Q[1], Q[2], plies)
end

"""
    ShellInternalForces(model::Model)

Compute internal forces for all shell elements in a model.

# Returns
Vector of `ShellInternalForces`, one per shell element.
"""
function ShellInternalForces(model::Model)
    ws = ShellForcesWorkspace()
    [ShellInternalForces(elem, model.u, ws) for elem in model.shell_elements]
end

