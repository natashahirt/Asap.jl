using LinearAlgebra: mul!

# =============================================================================
# Reactions
# =============================================================================

"""
    _restrained_rows!(out, model, r, G)

Write the support reactions into `out`: `(Gᵀ r)[d]` at every restrained DOF `d`, the
other entries untouched. `r` is the full-space residual `(S + K_G) u − F`.

`G` is the model's rigid-link reduction (`model._T.G`, `u = G u_r`; proposal 0061), or
`nothing` for no links (`G = I`). Why `Gᵀ`: the constrained equilibrium is
`S u − F = r_s + Cᵀλ`, with `r_s` the support forces and `Cᵀλ` the link forces, and
`C G = 0`, so `Gᵀ (S u − F) = Gᵀ r_s` (Bathe, "Finite Element Procedures" §4.4). A
restrained DOF is never a tied slave (`_build_link_reduction` refuses a tied slave DOF
that is a support), so its row of `G` is the identity and `(Gᵀ r_s)[d] = r_s[d]`.
At a supported master the projection adds the force each tied slave carries, moved
through the rigid offset; on a restrained row no link touches it is `r[d]` exactly.
"""
function _restrained_rows!(out::AbstractVector{Float64}, model::Model,
                           r::AbstractVector{Float64}, G)
    fixed = model._fixedDOFs
    if G === nothing
        out[fixed] = r[fixed]
    else
        out[fixed] = (transpose(G) * r)[fixed]
    end
    return out
end

"""
    reactions!(model; geometric_stiffness = nothing)

Populate the support reactions in `model.reactions` (N, N·m) from `model.u`: at
every restrained DOF `d`,

    reactions[d] = (Gᵀ ((S + K_G) u − (P − Pf)))[d],

zero elsewhere; the force the support applies to the node. `G` is the model's rigid-link
reduction (`model._T`, proposal 0061), the one every solve of the model uses; the
identity when nothing is tied. `geometric_stiffness` is the `K_G` the displacement was
solved with (`solve_pdelta!` passes it): the reactions then balance the loads in the
deformed configuration. See `_restrained_rows!`. Without it on a `solve_pdelta!` state, the
state is post-processed again with its own K_G (`_post_process_pdelta!`; critic S1 of A-778).

The rows a near-rigid cluster owns (`model._recovery`, written by [`post_process!`](@ref);
proposal 0107 §4.3) are then overwritten by the cluster's 256-bit solve: every restrained DOF
whose `Gᵀ` row touches a flagged member's DOF. Never on a second-order state (no record is live
there; `solve_pdelta!` refuses a solved cluster, A-1086).
"""
function reactions!(model::Model; geometric_stiffness = nothing)
    geometric_stiffness === nothing && model._u_generation < 0 && (_post_process_pdelta!(model); return model.reactions)
    if length(model.reactions) == model.nDOFs
        fill!(model.reactions, 0.0)
    else
        model.reactions = zeros(model.nDOFs)
    end
    r = model.S * model.u
    geometric_stiffness === nothing || mul!(r, geometric_stiffness, model.u, 1.0, 1.0)
    # Same operation order as before A-40, so an unlinked first-order solve is bit-identical.
    r .= r .- model._P .+ model._Pf
    T = model._T
    _restrained_rows!(model.reactions, model, r, T === nothing ? nothing : T.G)
    rec = _live_recovery(model)
    rec === nothing || _route_reactions!(model.reactions, model, rec)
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
`element.forces[1]`. Shells have no `forces`. A member flagged near-rigid
(`model._recovery`, proposal 0107 §5.1) takes `K·u_e` from its cluster's 256-bit solve. On a
`solve_pdelta!` state the state is post-processed again with its own K_G
(`_post_process_pdelta!`; critic S1 of A-778), whose first step is this kernel
(`_post_process_elements!`).
"""
post_process_elements!(model::Model) =
    model._u_generation < 0 ? (_post_process_pdelta!(model); nothing) : _post_process_elements!(model)
function _post_process_elements!(model::Model)
    u_e  = Vector{Float64}(undef, 12)  # Element displacement buffer
    Ku_e = Vector{Float64}(undef, 12)  # K * u buffer
    @inbounds for element in model.frame_elements
        idx = element.globalID
        for i in 1:12; u_e[i] = model.u[idx[i]]; end
        mul!(Ku_e, element.K, u_e)
        for i in 1:12; Ku_e[i] += element.Q[i]; end
        mul!(element.forces, element.R, Ku_e)
    end
    rec = _live_recovery(model)
    rec === nothing || _route_member_forces!(model, rec)
    return nothing
end

"""
    _add_geometric_end_force!(forces, R, gid, u, u_e, g, Kg_e)

The second-order part of one frame element's end forces (register A-469):
`forces += R·K_G,e·u_e` (the element's `forces`, `R` and `globalID`; passed as fields, so the
call does not dispatch on the element), after [`post_process_elements!`](@ref), with `Kg_e` the
element's global `K_G,e` from the axial force `−forces[1]` that kernel just wrote for this
`u` (the K_G of the state; user decision 16 Dec 2026). Called from
[`_assemble_geometric_stiffness`](@ref) with the matrix it assembles, so each `K_G,e` is
built once (A-708). The forces are then `R·((K + K_G,e)·u_e + Q)`, the forces of the
matrix solved, in the undeformed member axes: the shears carry the P·Δ/L share, and the
end forces of the members meeting at a node balance its load to the P-Δ residual.
`K_G,e` has no axial row, so `forces[1]` is unchanged. `u_e`, `g` are 12-vector buffers.
"""
function _add_geometric_end_force!(forces::Vector{Float64}, R::Matrix{Float64}, gid::Vector{Int64},
                                   u::Vector{Float64}, u_e::Vector{Float64}, g::Vector{Float64},
                                   Kg_e::Matrix{Float64})
    @inbounds for i in 1:12; u_e[i] = u[gid[i]]; end
    mul!(g, Kg_e, u_e)
    mul!(forces, R, g, 1.0, 1.0)
    return nothing
end

# =============================================================================
# Main Post-Processing Entry Point
# =============================================================================

"""
    post_process!(model::Model; targets::Symbol = :all)

Post process a model from its displacements `model.u`.

# Target Symbols
- `:all`      — reactions + node result fields + element forces (default)
- `:elements` — element forces only (fastest for internal analysis like EFM)
- `:nodes`    — reactions + node result fields only
- `:none`     — write no results (the near-rigid record below is still written, so a later
                [`reactions!`](@ref) or [`post_process_elements!`](@ref) recovers)

First the near-rigid clusters of `model.u` are decided and solved (`model._recovery`,
proposal 0107 §3–§5.1), which [`reactions!`](@ref) and [`post_process_elements!`](@ref) then
route. Throws `AsapAnalysisError(:recovery)` past the work backstop.
The model's rigid links enter the reactions only (`Gᵀ`, see [`reactions!`](@ref)). A
second-order state is post-processed by
`solve_pdelta!` itself (`_post_process_pdelta!`), with the K_G of the state in the
reactions and the element forces (register A-469); `post_process!` on it, whatever
`targets`, post-processes it again the same way (all results, `:pdelta`; register A-778).
"""
function post_process!(model::Model; targets::Symbol = :all)
    _check_solved(model, "post_process!")
    model._u_generation > 0 || return (_post_process_pdelta!(model); nothing)   # A-778
    return _post_process!(model, targets, nothing)
end

"""`post_process!` with the factor `f` that produced `model.u` (`nothing`: factored only if a
member flags), which the near-rigid decision back-substitutes on (0107 §3)."""
function _post_process!(model::Model, targets::Symbol, f::Union{Nothing, StiffnessFactor})
    rec = _cluster_recovery(model, f)                # every target: later readers route it
    model._recovery = rec
    model._unflagged = rec === nothing ? (model._u_generation, _counts(model._log)) : _UNKNOWN_FLAGS
    if targets ∈ (:all, :nodes)
        reactions!(model)
        post_process_nodes!(model)
        model._reactions_from = :linear
    else
        model._reactions_from = :none     # `reactions` were not written for this `u`
    end
    if targets ∈ (:all, :elements)
        post_process_elements!(model)
    end
end
