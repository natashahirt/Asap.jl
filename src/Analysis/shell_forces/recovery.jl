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

"""Transverse shear `out[7:8] = κ G t Bs·ũ` (N/m), `κ = 5/6`, `G = E/(2(1+ν))`, after
[`_shell_local!`](@ref) (which returns `Ae`)."""
@inline function _shell_shear!(out::AbstractVector{Float64}, elem::ShellTri3, Ae::Float64, ws::ShellForcesWorkspace)
    _Bsmat!(ws.Bs, elem.ecoords_e, Ae) # _Bsmat! fills internally
    mul!(ws.γ, ws.Bs, ws.u_local)
    G = elem.E / (2 * (1 + elem.ν))
    κ_shear = 5.0 / 6.0
    t = elem.thickness
    out[7] = κ_shear * G * t * ws.γ[1]
    out[8] = κ_shear * G * t * ws.γ[2]
    return out
end

"""
    _shell_resultants!(out, elem::ShellTri3, u_e, ws) -> out

The shell-resultant kernel. Writes the centroid resultants of `elem`,
`out = [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (N/m, N·m/m, N/m, local axes), for the
18-vector `u_e` of the element's global DOFs (m, rad; [`_shell_dofs!`](@ref)). Linear in
`u_e`, no load term. `ws` is the caller's [`ShellForcesWorkspace`](@ref). One formula per
quantity: [`_shell_membrane!`](@ref), [`_shell_bending!`](@ref), [`_shell_shear!`](@ref),
on the state from [`_shell_local!`](@ref).
"""
function _shell_resultants!(out::AbstractVector{Float64}, elem::ShellTri3,
                            u_e::AbstractVector{Float64}, ws::ShellForcesWorkspace)
    Ae = _shell_local!(ws, elem, u_e)
    _shell_membrane!(out, elem, ws)
    _shell_bending!(out, elem, ws)
    _shell_shear!(out, elem, Ae, ws)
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
    ShellInternalForces(elem::CompositeShellTri3, u_global::Vector{Float64})

Compute internal force resultants for a composite shell element.
Uses the laminate ABD matrix for proper coupling between membrane and bending.
Also computes ply stresses at the middle of each ply.
"""
function ShellInternalForces(elem::CompositeShellTri3, u_global::Vector{Float64})
    u_local = _extract_local_dofs(elem, u_global)
    
    # Compute gradient matrix and area
    gradN_e = zeros(3, 2)
    gradN_e, Ae = _compute_gradN_Ae!(gradN_e, elem.ecoords_e)
    
    # --- Membrane strains ---
    Bm = zeros(3, 18)
    _Bmmat!(Bm, gradN_e)
    ε0 = Bm * u_local
    
    # --- Curvatures ---
    Bb = zeros(3, 18)
    _Bbmat!(Bb, gradN_e)
    κ = Bb * u_local
    
    # Get laminate ABD matrix
    A, B, D = elem.laminate.A, elem.laminate.B, elem.laminate.D
    
    # Resultant forces and moments
    N = A * ε0 + B * κ
    M = B * ε0 + D * κ
    
    Nxx, Nyy, Nxy = N[1], N[2], N[3]
    Mxx, Myy, Mxy = M[1], M[2], M[3]
    
    # --- Transverse shear (effective properties) ---
    Bs = zeros(2, 18)
    _Bsmat!(Bs, elem.ecoords_e, Ae)
    γ = Bs * u_local
    
    h = elem.laminate.h
    G_eff = elem.laminate.E_eq / (2 * (1 + elem.laminate.ν_eq))
    κ_shear = 5.0 / 6.0
    
    Qxz = κ_shear * G_eff * h * γ[1]
    Qyz = κ_shear * G_eff * h * γ[2]
    
    # --- Compute ply stresses at middle of each ply ---
    n_plies = length(elem.laminate.plies)
    ply_stress_results = Vector{Vector{Float64}}(undef, n_plies)
    
    for i in 1:n_plies
        # Use the existing ply_stresses function from composite.jl
        ply_stress_results[i] = ply_stresses(elem, u_global, i; z_position=:middle)
    end
    
    return ShellInternalForces(elem, Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz, ply_stress_results)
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
    [elem isa ShellTri3 ? ShellInternalForces(elem, model.u, ws) : ShellInternalForces(elem, model.u)
     for elem in model.shell_elements]
end

