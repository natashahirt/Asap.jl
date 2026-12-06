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
function _restrained_rows!(out::AbstractVector{Float64}, model::AbstractModel,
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
function reactions!(model::Union{FrameModel, Model}; G = nothing, geometric_stiffness = nothing)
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

"""
    reactions(model, u, F; links = nothing, geometric_stiffness = nothing) -> Vector{Float64}

Support reactions (N, N·m) for a displacement `u` and load vector `F = P − Pf`
(`create_F`) that are not the model's own, e.g. one column of the multi-case
`solve(model, cases, links)`: `(Gᵀ ((S + K_G) u − F))[d]` at every restrained DOF,
zero elsewhere. `links` are the rigid links `u` was solved with; `geometric_stiffness`
the `K_G` it was solved with. Writes nothing on the model. Same rows as
[`reactions!`](@ref).
"""
function reactions(model::Union{FrameModel, Model}, u::AbstractVector{<:Real},
                   F::AbstractVector{<:Real};
                   links::Union{Nothing, AbstractVector} = nothing,
                   geometric_stiffness = nothing)
    model.processed || throw(ArgumentError(
        "reactions: the model is not processed; its stiffness S is not assembled."))
    n = model.nDOFs
    (length(u) == n && length(F) == n) || throw(DimensionMismatch(
        "reactions: u has $(length(u)) and F has $(length(F)) entries; the model has $n DOFs."))
    r = model.S * u
    geometric_stiffness === nothing || mul!(r, geometric_stiffness, u, 1.0, 1.0)
    r .-= F
    G = (links === nothing || isempty(links)) ? nothing :
        first(_build_rigidlink_reduction(model, links))
    return _restrained_rows!(zeros(n), model, r, G)
end

"""
    reactions!(model::Union{ShellModel, TrussModel})

Support reactions `(S u − P)[d]` at every restrained DOF `d` (`_restrained_rows!` with
no links), zero elsewhere. The applied forces at supports are subtracted: an `AreaLoad`
distributes pressure to every node, supports included.
"""
function reactions!(model::Union{ShellModel, TrussModel})
    if length(model.reactions) == model.nDOFs
        fill!(model.reactions, 0.0)
    else
        model.reactions = zeros(model.nDOFs)
    end
    r = model.S * model.u
    r .-= model.P
    return _restrained_rows!(model.reactions, model, r, nothing)
end

# =============================================================================
# Node Post-Processing
# =============================================================================

"""
    _post_process_nodes_6dof!(model)

Shared 6-DOF node post-processing (Frame, Shell, Model).
Populate nodal reaction and displacement fields as `Float64` SI values:
reactions in N (DOFs 1-3) and N·m (DOFs 4-6), displacements in m (DOFs 1-3) and
rad (DOFs 4-6), the units of `model.reactions` and `model.u`.
"""
function _post_process_nodes_6dof!(model)
    rxn = model.reactions
    u_vec = model.u
    for node in model.nodes
        gid = node.globalID
        node.reaction = rxn[gid]
        node.displacement = u_vec[gid]
    end
end

post_process_nodes!(model::FrameModel) = _post_process_nodes_6dof!(model)
post_process_nodes!(model::ShellModel) = _post_process_nodes_6dof!(model)
post_process_nodes!(model::Model) = _post_process_nodes_6dof!(model)

function post_process_nodes!(model::TrussModel)
    rxn = model.reactions
    u_vec = model.u
    for node in model.nodes
        gid = node.globalID
        node.reaction = rxn[gid]    # N
        node.displacement = u_vec[gid]  # m
    end
end

# =============================================================================
# Element Post-Processing
# =============================================================================

"""
    post_process_elements!(model)

The end-force kernel: `element.forces = R·(K·u_e + Q)` (local, at the nodes) for every
frame element, `u_e` the element's entries of `model.u`. Geometric stiffness reads
`element.forces[1]`. A truss element has no `Q`; shells have no `forces`.
"""
function post_process_elements!(model::Union{FrameModel, Model})
    u_e  = Vector{Float64}(undef, 12)  # Element displacement buffer
    Ku_e = Vector{Float64}(undef, 12)  # K * u buffer
    @inbounds for element in _frame_elements(model)
        idx = element.globalID
        for i in 1:12; u_e[i] = model.u[idx[i]]; end
        mul!(Ku_e, element.K, u_e)
        for i in 1:12; Ku_e[i] += element.Q[i]; end
        mul!(element.forces, element.R, Ku_e)
    end
end

post_process_elements!(model::ShellModel) = nothing

function post_process_elements!(model::TrussModel)
    n_dof = 6  # 3 DOFs per node × 2 nodes for truss
    u_e  = Vector{Float64}(undef, n_dof)
    Ku_e = Vector{Float64}(undef, n_dof)
    @inbounds for element in model.elements
        idx = element.globalID
        for i in 1:n_dof; u_e[i] = model.u[idx[i]]; end
        mul!(Ku_e, element.K, u_e)
        mul!(element.forces, element.R, Ku_e)
    end
end

# =============================================================================
# Main Post-Processing Entry Point
# =============================================================================

"""
    post_process!(model::AbstractModel; targets::Symbol = :all)

Post process a model after solving for displacements using `solve!(model)`.

# Target Symbols
- `:all`      — reactions + node result fields + element forces (default)
- `:elements` — element forces only (fastest for internal analysis like EFM)
- `:nodes`    — reactions + node result fields only
- `:none`     — skip all post-processing

`G` (the rigid-link reduction) and `geometric_stiffness` (`K_G`) are the operators
the displacement was solved with; they enter the reactions only (see
[`reactions!`](@ref)). A model type whose `reactions!` takes neither (shell, truss)
raises a `MethodError` when they are given.
"""
function post_process!(model::AbstractModel; targets::Symbol = :all,
                       G = nothing, geometric_stiffness = nothing)
    if targets ∈ (:all, :nodes)
        if G === nothing && geometric_stiffness === nothing
            reactions!(model)
        else
            reactions!(model; G = G, geometric_stiffness = geometric_stiffness)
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
