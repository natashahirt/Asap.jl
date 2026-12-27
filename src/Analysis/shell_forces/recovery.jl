"""
    _shell_dofs!(u_e, elem, u_global) -> u_e

The 18 global DOFs of `elem` (its nodes' `globalID`, node by node) gathered from
`u_global` into `u_e`. Refuses, naming the element, when a node has no 6 DOF numbers inside
`u_global` (an element whose nodes are not in the processed model that gave `u_global`,
A-705): checked once per node before the unchecked gather.
"""
@inline function _shell_dofs!(u_e::Vector{Float64}, elem::ShellElement, u_global::AbstractVector{Float64})
    for node in elem.nodes
        g = node.globalID
        (length(g) == 6 && checkbounds(Bool, u_global, g)) || _throw_shell_dofs(elem, length(u_global))
    end
    @inbounds for (i, node) in enumerate(elem.nodes)
        off = (i - 1) * 6
        for j in 1:6
            u_e[off + j] = u_global[node.globalID[j]]
        end
    end
    return u_e
end

@noinline _throw_shell_dofs(elem, n) = throw(ArgumentError(
    "$(nameof(typeof(elem))) (id :$(elem.id), nodes at $(join(_fmt_xyz.(elem.nodes), ", "))): " *
    "its nodes have no DOF numbers inside the displacement vector (length $n). Recover " *
    "resultants only for an element of the processed model that gave the displacements."))

"""
    _shell_resultants!(out, elem::ShellTri3, u_e) -> out

The shell-resultant kernel: the centroid resultants of `elem`,
`out = [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (N/m, N·m/m, N/m, the element's material
frame, [`ShellInternalForces`](@ref)), for the 18-vector `u_e` of the element's global
DOFs (m, rad; [`_shell_dofs!`](@ref)): `out = Tr·elem._Br·u_e`, `elem._Br` the element-axis
map and Tr = `_resultant_rotation` of `_material_frame` (throws, naming the element, where
the frame is undefined). `Br` is built with the element's stiffness, from the same matrices
(`global_K!`, [`_shell_local_K`](@ref)), so the resultants belong to the stiffness the
model was solved with; a section edited after the last `process!`/`update!` reaches
neither. Linear in `u_e`, no load term.
"""
function _shell_resultants!(out::AbstractVector{Float64}, elem::ShellTri3, u_e::AbstractVector{Float64})
    mul!(out, elem._Br, u_e)
    c, s, σ = _material_frame(elem, _stored_axes(elem)...)
    out .= _resultant_rotation(c, s, σ) * SVector{8, Float64}(out)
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
f = factor_stiffness(model)
u = full_displacements(f, solve(f, load_matrix(model, f, [model.loads])))[:, 1]

sif = ShellInternalForces(shells[1], u)
println("Mx = \$(sif.Mxx) N·m/m")
```
"""
function ShellInternalForces(elem::ShellTri3, u_global::Vector{Float64},
                             ws::ShellForcesWorkspace = ShellForcesWorkspace())
    _check_owner_synced(elem, "ShellInternalForces")
    r = _shell_resultants!(ws.r, elem, _shell_dofs!(ws.u_elem, elem, u_global))
    return ShellInternalForces(elem, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8])
end

"""
    bending_moments!(M, elem::ShellTri3, u_global[, ws::ShellForcesWorkspace]) -> M

Bending moments `[Mxx, Myy, Mxy]` (N·m/m, material frame) at the centroid of `elem`,
written into the 3-vector `M`: rows 4–6 of the shell-resultant kernel
[`_shell_resultants!`](@ref). Pass a workspace to avoid allocating one per call.
"""
function bending_moments!(M::AbstractVector{Float64}, elem::ShellTri3,
                          u_global::Vector{Float64}, ws::ShellForcesWorkspace = ShellForcesWorkspace())
    _check_owner_synced(elem, "bending_moments")
    r = _shell_resultants!(ws.r, elem, _shell_dofs!(ws.u_elem, elem, u_global))
    M[1] = r[4]; M[2] = r[5]; M[3] = r[6]
    return M
end

"""
    bending_moments(elem::ShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Bending moments `[Mxx, Myy, Mxy]` in the material frame ([`bending_moments!`](@ref)).
"""
bending_moments(elem::ShellTri3, u_global::Vector{Float64}) = bending_moments!(zeros(3), elem, u_global)

"""
    membrane_forces(elem::ShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Membrane forces `[Nxx, Nyy, Nxy]` (N/m, material frame) at the centroid of `elem`: rows 1–3
of the shell-resultant kernel [`_shell_resultants!`](@ref), N = A·ε₀ + B·κ.
"""
membrane_forces(elem::ShellTri3, u_global::Vector{Float64}) =
    _shell_resultants!(zeros(8), elem, _shell_dofs!(zeros(18), elem, u_global))[1:3]

"""
    ShellInternalForces(model::Model)

Compute internal forces for all shell elements in a model.

# Returns
Vector of `ShellInternalForces`, one per shell element.
"""
function ShellInternalForces(model::Model)
    _check_solved(model, "ShellInternalForces")
    ws = ShellForcesWorkspace()
    [ShellInternalForces(elem, model.u, ws) for elem in model.shell_elements]
end

