using LinearAlgebra: mul!

# =============================================================================
# Reactions
# =============================================================================

"""
    _restrained_rows!(out, model, r, G)

Write the support reactions into `out`: `(Gᵀ r)[d]` at every restrained DOF `d`, the
other entries untouched. `r` is the full-space residual `(S + K_G) u − F`.

`G` is the rigid-link reduction from `_build_rigidlink_reduction` (`u = G u_r`), or
`nothing` for no links (`G = I`). Why `Gᵀ`: the constrained equilibrium is
`S u − F = r_s + Cᵀλ`, with `r_s` the support forces and `Cᵀλ` the link forces, and
`C G = 0`, so `Gᵀ (S u − F) = Gᵀ r_s` (Bathe, "Finite Element Procedures" §4.4). A
restrained DOF is never a tied slave (`_build_rigidlink_reduction` leaves a fixed
slave DOF as a support), so its row of `G` is the identity and `(Gᵀ r_s)[d] = r_s[d]`.
At a supported master the projection adds the force each tied slave carries, moved
through the rigid offset; on a restrained row no link touches it is `r[d]` exactly.
"""
function _restrained_rows!(out::AbstractVector{Float64}, model::Model,
                           r::AbstractVector{Float64}, G)
    fixed = model.fixedDOFs
    if G === nothing
        out[fixed] = r[fixed]
    else
        out[fixed] = (transpose(G) * r)[fixed]
    end
    return out
end

"""
    reactions!(model; G = nothing, geometric_stiffness = nothing)

Populate the support reactions in `model.reactions` (N, N·m) from `model.u`: at
every restrained DOF `d`,

    reactions[d] = (Gᵀ ((S + K_G) u − (P − Pf)))[d],

zero elsewhere; the force the support applies to the node. `G` is the rigid-link
reduction the displacement was solved with (`solve!(model, links)` passes it); omit
it for an unlinked solve. `geometric_stiffness` is the `K_G` the displacement was
solved with (`solve_pdelta!` passes it): the reactions then balance the loads in the
deformed configuration. See `_restrained_rows!`.
"""
function reactions!(model::Model; G = nothing, geometric_stiffness = nothing)
    if length(model.reactions) == model.nDOFs
        fill!(model.reactions, 0.0)
    else
        model.reactions = zeros(model.nDOFs)
    end
    r = model.S * model.u
    geometric_stiffness === nothing || mul!(r, geometric_stiffness, model.u, 1.0, 1.0)
    # Same operation order as before A-40, so an unlinked first-order solve is bit-identical.
    r .= r .- model.P .+ model.Pf
    _restrained_rows!(model.reactions, model, r, G)
    return model.reactions
end

# =============================================================================
# Node Post-Processing
# =============================================================================

"""
    post_process_nodes!(model)

Populate nodal reaction and displacement fields as `Float64` SI values:
reactions in N (DOFs 1-3) and N·m (DOFs 4-6), displacements in m (DOFs 1-3) and
rad (DOFs 4-6), the units of `model.reactions` and `model.u`.
"""
function post_process_nodes!(model::Model)
    rxn = model.reactions
    u_vec = model.u
    for node in model.nodes
        gid = node.globalID
        node.reaction = rxn[gid]
        node.displacement = u_vec[gid]
    end
end

# =============================================================================
# Element Post-Processing
# =============================================================================

"""
    post_process_elements!(model)

The end-force kernel: `element.forces = R·(K·u_e + Q)` (local, at the nodes) for every
frame element, `u_e` the element's entries of `model.u`. Geometric stiffness reads
`element.forces[1]`. Shells have no `forces`.
"""
function post_process_elements!(model::Model)
    u_e  = Vector{Float64}(undef, 12)  # Element displacement buffer
    Ku_e = Vector{Float64}(undef, 12)  # K * u buffer
    @inbounds for element in model.frame_elements
        idx = element.globalID
        for i in 1:12; u_e[i] = model.u[idx[i]]; end
        mul!(Ku_e, element.K, u_e)
        for i in 1:12; Ku_e[i] += element.Q[i]; end
        mul!(element.forces, element.R, Ku_e)
    end
end

"""
    _add_geometric_end_forces!(model)

The second-order part of the end forces (register A-469): `element.forces += R·K_G,e·u_e`
for every frame element, after [`post_process_elements!`](@ref), with
`K_G,e = geometric_stiffness(element)` from the axial force `−forces[1]` that kernel just
wrote for this `u` (the K_G of the state, as `assemble_geometric_stiffness` builds it;
user decision 16 Dec 2026). The forces are then `R·((K + K_G,e)·u_e + Q)`, the forces of
the matrix solved, in the undeformed member axes: the shears carry the P·Δ/L share, and
the end forces of the members meeting at a node balance its load to the P-Δ residual.
`K_G,e` has no axial row, so `forces[1]`, and with it the next K_G, is unchanged. Its
own loop, so the linear kernel reaches no geometric stiffness; the buffers are made once,
so the loop allocates nothing per element (A-708).
"""
function _add_geometric_end_forces!(model::Model)
    u_e = Vector{Float64}(undef, 12)
    g = Vector{Float64}(undef, 12)
    Kg = Matrix{Float64}(undef, 12, 12)
    ws = _kg_scratch()
    for element in model.frame_elements
        _add_geometric_end_force!(element, model.u, u_e, g, Kg, ws)
    end
    return model
end

"""One element of [`_add_geometric_end_forces!`](@ref) (function barrier)."""
function _add_geometric_end_force!(element::FrameElement, u::Vector{Float64}, u_e::Vector{Float64},
                                   g::Vector{Float64}, Kg::Matrix{Float64}, ws)
    idx = element.globalID
    @inbounds for i in 1:12; u_e[i] = u[idx[i]]; end
    mul!(g, _frame_Kg_state!(Kg, element, ws), u_e)      # reads forces[1] = −N(u)
    mul!(element.forces, element.R, g, 1.0, 1.0)
    return nothing
end

# =============================================================================
# Main Post-Processing Entry Point
# =============================================================================

"""
    post_process!(model::Model; targets::Symbol = :all, G = nothing)

Post process a model after solving for displacements using `solve!(model)`.

# Target Symbols
- `:all`      — reactions + node result fields + element forces (default)
- `:elements` — element forces only (fastest for internal analysis like EFM)
- `:nodes`    — reactions + node result fields only
- `:none`     — skip all post-processing

`G` is the rigid-link reduction the displacement was solved with; it enters the
reactions only (see [`reactions!`](@ref)). A second-order state is post-processed by
`solve_pdelta!` itself (`_post_process_pdelta!`), with the K_G of the state in the
reactions and the element forces (register A-469).
"""
function post_process!(model::Model; targets::Symbol = :all, G = nothing)
    if targets ∈ (:all, :nodes)
        if G === nothing
            reactions!(model)
        else
            reactions!(model; G = G)
        end
        post_process_nodes!(model)
        model._reactions_from = :linear
    else
        model._reactions_from = :none     # `reactions` were not written for this `u`
    end
    if targets ∈ (:all, :elements)
        post_process_elements!(model)
    end
end
