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
    _shell_local!(ws, elem::ShellTri3, u_e) -> Ae

The state every shell resultant shares, written into `ws`: `ws.u_local = R·u_e`, the
shape-function gradients `ws.gradN_e` and the plane-stress matrix `ws.Dps`. Returns the
element area `Ae` (m²).
"""
@inline function _shell_local!(ws::ShellForcesWorkspace, elem::ShellTri3, u_e::AbstractVector{Float64})
    mul!(ws.u_local, elem.R, u_e)
    _, Ae = _compute_gradN_Ae!(ws.gradN_e, elem.ecoords_e)
    _plane_stress_D!(ws.Dps, elem.E, elem.ν)
    return Ae
end

"""Membrane forces `out[1:3] = t·D·Bm·ũ` (N/m), after [`_shell_local!`](@ref)."""
@inline function _shell_membrane!(out::AbstractVector{Float64}, elem::ShellTri3, ws::ShellForcesWorkspace)
    _Bmmat!(ws.Bm, ws.gradN_e)        # _Bmmat! calls fill! internally
    mul!(ws.ε, ws.Bm, ws.u_local)
    mul!(ws.σ, ws.Dps, ws.ε)
    t = elem.thickness
    out[1] = ws.σ[1] * t
    out[2] = ws.σ[2] * t
    out[3] = ws.σ[3] * t
    return out
end

"""Bending moments `out[4:6] = (t³/12)·D·Bb·ũ` (N·m/m), after [`_shell_local!`](@ref)."""
@inline function _shell_bending!(out::AbstractVector{Float64}, elem::ShellTri3, ws::ShellForcesWorkspace)
    _Bbmat!(ws.Bb, ws.gradN_e)         # _Bbmat! calls fill! internally
    mul!(ws.κ, ws.Bb, ws.u_local)
    fac = elem.thickness^3 / 12.0
    @inbounds for i in 4:6; out[i] = 0.0; end
    @inbounds for j in 1:3, i in 1:3
        out[3 + i] += fac * ws.Dps[i, j] * ws.κ[j]
    end
    return out
end

"""
    _shell_shear!(out, elem, Db, H, ws) -> out

Transverse shear `out[7:8] = H·γ_c` (N/m) at the centroid, after the state of
[`_shell_local!`](@ref) (`ws.u_local`, `ws.gradN_e`). `Db` (3×3) and `H` (2×2) are the
bending and transverse shear rigidities the element's stiffness uses (design note
docs/mitc3plus_plan.md §6, register A-45).

At the barycentre the linear part of the MITC3+ assumed shear, [2014] Eq. (17) (PDF
p. 4), vanishes (3s − 1 = 1 − 3r = 0), so γ_c is the constant part Eq. (15), `Bc` of
`_mitc3plus_shear_B!` on the 20 DOFs. Since ∫(3s − 1) dA = ∫(1 − 3r) dA = 0 it is also
the element mean of γ. The bubble (bx, by) is recovered from the corner DOFs as the
stiffness condensed it, b = −K_bb⁻¹K_bc·d₁₈ (no bubble load, note §3.3), with K_bb and
K_bc from the same kernel `_add_mitc3plus_bending_shear!` on the same `Db`, `H`, area
and tying distance (membrane, coupling and drilling do not reach the bubble). So
γ_c = S·d₁₈, S = Bc,corner − Bc,bubble·K_bb⁻¹K_bc (note Q9: recomputed here, no element
state).
"""
function _shell_shear!(out::AbstractVector{Float64}, elem::ShellElement, Db::AbstractMatrix{Float64},
                       H::AbstractMatrix{Float64}, ws::ShellForcesWorkspace)
    K, Bc, d = fill!(ws.K20, 0.0), ws.Bc, ws.u_local
    _add_mitc3plus_bending_shear!(K, ws.Bb, ws.DBb, Bc, ws.DBc, ws.Bĉ, ws.gradN_e,
                                  elem.ecoords_e, elem.area, Db, H, MITC3PLUS_D)
    # K_bc·d from the upper triangle (K[1:18, 19:20]), then b = −K_bb⁻¹(K_bc·d) with the
    # explicit 2×2 inverse of `_condense_bubble!`.
    k1 = 0.0; k2 = 0.0
    @inbounds for j in 1:18
        k1 += K[j, 19] * d[j]
        k2 += K[j, 20] * d[j]
    end
    p, q, r = K[19, 19], K[19, 20], K[20, 20]
    Δ = p * r - q * q
    b1 = -(r * k1 - q * k2) / Δ
    b2 = -(p * k2 - q * k1) / Δ
    γ1 = Bc[1, 19] * b1 + Bc[1, 20] * b2
    γ2 = Bc[2, 19] * b1 + Bc[2, 20] * b2
    @inbounds for j in 1:18
        γ1 += Bc[1, j] * d[j]
        γ2 += Bc[2, j] * d[j]
    end
    out[7] = H[1, 1] * γ1 + H[1, 2] * γ2
    out[8] = H[2, 1] * γ1 + H[2, 2] * γ2
    return out
end

"""
    _shell_resultants!(out, elem::ShellTri3, u_e, ws) -> out

The shell-resultant kernel. Writes the centroid resultants of `elem`,
`out = [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (N/m, N·m/m, N/m, local axes), for the
18-vector `u_e` of the element's global DOFs (m, rad; [`_shell_dofs!`](@ref)). Linear in
`u_e`, no load term. `ws` is the caller's [`ShellForcesWorkspace`](@ref). One formula per
quantity: [`_shell_membrane!`](@ref), [`_shell_bending!`](@ref), [`_shell_shear!`](@ref),
on the state from [`_shell_local!`](@ref). The shear takes the rigidities of
`_shell_local_K`: Db = (t³/12)·Dps and H = κGt·I with the element's κ.
"""
function _shell_resultants!(out::AbstractVector{Float64}, elem::ShellTri3,
                            u_e::AbstractVector{Float64}, ws::ShellForcesWorkspace)
    _shell_local!(ws, elem, u_e)
    _shell_membrane!(out, elem, ws)
    _shell_bending!(out, elem, ws)
    t = elem.thickness
    ws.Db .= (t^3 / 12.0) .* ws.Dps
    ws.H .= t .* _transverse_shear_D!(ws.H, elem.E, elem.ν, elem.κ)
    _shell_shear!(out, elem, ws.Db, ws.H, ws)
    return out
end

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
    r = _shell_resultants!(ws.r, elem, _shell_dofs!(ws.u_elem, elem, u_global), ws)
    return ShellInternalForces(elem, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], nothing)
end

"""
    bending_moments!(M, elem::ShellTri3, u_global[, ws::ShellForcesWorkspace]) -> M

Bending moments `[Mxx, Myy, Mxy]` (N·m/m, local axes) at the centroid of `elem`,
written into the 3-vector `M`: the bending part [`_shell_bending!`](@ref) of the
shell-resultant kernel [`_shell_resultants!`](@ref). Pass a workspace to avoid allocating one per call.
"""
function bending_moments!(M::AbstractVector{Float64}, elem::ShellTri3,
                          u_global::Vector{Float64}, ws::ShellForcesWorkspace = ShellForcesWorkspace())
    _shell_local!(ws, elem, _shell_dofs!(ws.u_elem, elem, u_global))
    r = _shell_bending!(ws.r, elem, ws)
    M[1] = r[4]; M[2] = r[5]; M[3] = r[6]
    return M
end

"""
    bending_moments(elem::ShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Bending moments `[Mxx, Myy, Mxy]` in local coordinates ([`bending_moments!`](@ref)).
"""
bending_moments(elem::ShellTri3, u_global::Vector{Float64}) = bending_moments!(zeros(3), elem, u_global)

"""
    membrane_forces(elem::ShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Membrane forces `[Nxx, Nyy, Nxy]` (N/m, local axes) at the centroid
([`ShellInternalForces`](@ref)).
"""
membrane_forces(elem::ShellTri3, u_global::Vector{Float64}) =
    (s = ShellInternalForces(elem, u_global); [s.Nxx, s.Nyy, s.Nxy])

"""
    ShellInternalForces(elem::CompositeShellTri3, u_global[, ws::ShellForcesWorkspace])

Centroid resultants of a laminate element (design note docs/mitc3plus_plan.md §4.3, §6):
N = Aε₀ + Bκ, M = Bε₀ + Dκ (`laminate_stiffnesses`; ε₀ and κ the constant CST strains and
corner curvature, the bubble dropping out at the barycentre), and Q = H·γ_c
([`_shell_shear!`](@ref)) with the laminate's D and H
(`laminate_transverse_shear_stiffness`), as its stiffness uses them. Also the ply
stresses at the middle of each ply (`ply_stresses`).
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
    Q = _shell_shear!(ws.r, elem, D, laminate_transverse_shear_stiffness(elem.laminate), ws)
    plies = [ply_stresses(elem, u_global, i; z_position = :middle) for i in eachindex(elem.laminate.plies)]
    return ShellInternalForces(elem, N[1], N[2], N[3], M[1], M[2], M[3], Q[7], Q[8], plies)
end

"""
    ShellInternalForces(model::AbstractModel)

Compute internal forces for all shell elements in a model.

# Returns
Vector of `ShellInternalForces`, one per shell element.
"""
function ShellInternalForces(model::ShellModel)
    ws = ShellForcesWorkspace()
    [ShellInternalForces(elem, model.u, ws) for elem in model.elements]
end

function ShellInternalForces(model::Model)
    ws = ShellForcesWorkspace()
    [ShellInternalForces(elem, model.u, ws) for elem in model.shell_elements]
end

