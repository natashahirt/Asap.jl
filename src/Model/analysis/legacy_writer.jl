# =============================================================================
# The legacy writer (register L-3) and its state (register L-4)
# =============================================================================
#
# docs/solve_plan.md §5.2. This file is the mutating `solve!`, the `solve(model, …)`
# adapters returning full displacement vectors, the drift-participation and
# linear-response adapters `(model, …; links)`, `_writer_factor!` and the model's factor
# slot `model._factor`. It exists for legacy menegroth code and the viewer only, and is
# deleted under register row L-3 when (1) legacy is deleted from menegroth and (2) no
# non-legacy caller is left in Asap. New code (the engine, MenegrothAnalysis, and Asap
# tests written after A-8) must not call it: it uses the pure path,
# `factor_stiffness` / `load_matrix` / `solve(f, F)` / `full_displacements`
# (linear_solve.jl).
#
# L-4 writer state: the slot `model._factor`, and `model._elemental_loads` (relabelled
# under the writer). Written only here; reset to `nothing` (not written with content) by
# `process!`, a full `update!` and `with_releases` (on its copy). Calls into this file
# from elsewhere in `src/` are allowed only from the functions on the allow-list in
# test/integration_and_api/test_writer_allow_list.jl, which may only shrink.

"""
    _writer_factor!(model[, links]) -> StiffnessFactor

The factor the model-path solves use, from the model's slot `model._factor` (L-4). The
slot's factor is reused when it is of this model, of these links (the same objects, in
order) and of the plain variant (no `K_G`, shells kept): at an unchanged stiffness
generation after its record matches (`_check_factor_state` throws otherwise; nothing
refactors on a record mismatch), and after a generation change through
[`refactor!`](@ref) (symbolic reuse when the pattern holds). Otherwise a fresh
[`factor_stiffness`](@ref) replaces it.
"""
function _writer_factor!(model::AbstractModel, links::AbstractVector)
    f = model._factor
    if f !== nothing && f.model === model && !f.has_geometric && !f.exclude_shells &&
       _same_links(f.links, links)
        if f.generation == model._stiffness_generation
            _check_factor_state(f, model)
            return f
        end
        return refactor!(f, model)
    end
    f = factor_stiffness(model; links = links)
    model._factor = f
    return f
end
_writer_factor!(model::AbstractModel) = _writer_factor!(model, _NO_LINKS)

# =============================================================================
# The writer: solve!(model[, links]), solve!(model, L)
# =============================================================================

"""
    solve!(model; reprocess = false, postprocess = :all)

Solve a `FrameModel`, `Model`, `ShellModel` or `TrussModel` under its assembled loads and
write the result: `model.u` (m, rad), `model.compliance`, then [`post_process!`](@ref)
(`postprocess`: `:all`, `:elements`, `:nodes` or `:none`). `reprocess = true` (or an
unprocessed model) runs `process!` first (which zeroes the member fixed-end forces `Q`).

Legacy writer (register L-3): new code uses [`factor_stiffness`](@ref),
[`load_matrix`](@ref), `solve(f, F)` and [`full_displacements`](@ref).
"""
function solve!(model::AbstractModel; reprocess = false, postprocess::Symbol = :all)
    if !model.processed || reprocess
        process!(model)
    end
    return _writer_solve!(model, _writer_factor!(model, _NO_LINKS), postprocess)
end

"""
    solve!(model, links::AbstractVector{RigidLink}; reprocess = true, postprocess = :all)

Solve a model subject to rigid kinematic links by master/slave DOF reduction (Bathe
§4.4; Cook §6.3) and write the result. The factor (`_writer_factor!`) is of
`K = (Gᵀ S G)[dofs, dofs]`, `dofs` the free DOFs minus the tied slaves; the load is
`(Gᵀ (P − Pf))[dofs]`; slave displacements are recovered as `u = G·u_dofs`; element forces
use the full `S` and `u`, and reactions take the link force through `Gᵀ` (register A-40,
`reactions!`). Released DOFs (`release[i] == true`) stay ordinary free DOFs. With no
links, or links that tie nothing, this is [`solve!(model)`](@ref) on the same matrix.

Legacy writer (register L-3).
"""
function solve!(model::AbstractModel, links::AbstractVector{RigidLink};
                reprocess::Bool = true, postprocess::Symbol = :all)
    if !model.processed || reprocess
        process!(model)
    end
    f = _writer_factor!(model, isempty(links) ? _NO_LINKS : links)
    G = f.G
    G === nothing && return (_writer_solve!(model, f, postprocess); model)

    F = model.P .- model.Pf
    Fc = transpose(G) * F
    dofs = f.dofs
    Fr = Fc[dofs]
    Ur = f.factor \ Fr
    u = zeros(model.nDOFs)
    u[dofs] = Ur
    model.u = G * u                 # u_slave = T · u_master
    _mark_u_unsolved!(model)        # not the linear solve of model.P: sensitivities refuse it (A-41(b))
    model.compliance = dot(Ur, Fr)
    post_process!(model; targets = postprocess, G = G)
    return model
end

"""
    solve!(model, L::Vector{<:AbstractLoad})

Replace the model's loads with `L`, `process!` and solve (legacy writer, register L-3).
"""
function solve!(model::Union{FrameModel, Model, TrussModel}, L::Vector{<:AbstractLoad})
    model.loads = L
    process!(model)          # also resets the slot and the elemental-load cache
    solve!(model)
    post_process!(model)
end

"""The free-DOF solve on the factor `f` (no ties): today's operations, in today's
order, so the result is bitwise that of the pre-A-8 `solve!`."""
function _writer_solve!(model::AbstractModel, f::StiffnessFactor, postprocess::Symbol)
    idx = model.freeDOFs
    F = _free_load(model, idx)
    U = f.factor \ F
    model.compliance = dot(U, F)
    if length(model.u) == model.nDOFs; fill!(model.u, 0.0) else model.u = zeros(model.nDOFs) end
    model.u[idx] = U
    _mark_u_solved!(model)
    post_process!(model; targets = postprocess)
end

"""
    _free_load(model, idx) -> Vector{Float64}

The assembled load on the DOFs `idx`: `model.P[idx] - model.Pf[idx]` (N, N·m) element by
element in one allocation for models with member loads, `model.P[idx]` for shell and
truss models (CHOLMOD needs a materialised vector).
"""
function _free_load(model::Union{FrameModel, Model}, idx::AbstractVector{Int})
    P = model.P; Pf = model.Pf
    F = Vector{Float64}(undef, length(idx))
    for (k, i) in enumerate(idx)
        F[k] = P[i] - Pf[i]
    end
    return F
end
_free_load(model::Union{ShellModel, TrussModel}, idx::AbstractVector{Int}) = model.P[idx]

# =============================================================================
# The adapters: solve(model, L | cases[, links]; …) -> full displacement vectors
# =============================================================================

"""
    solve(model, L::Vector{<:AbstractLoad}) -> Vector{Float64}

The full displacement vector (m, rad; zero on fixed DOFs) of a `FrameModel`, `Model` or
`TrussModel` under the load set `L`, on the model's factor (`_writer_factor!`). Does not
write `model.u`. Legacy adapter (register L-3) over [`load_matrix`](@ref),
`solve(f, F)` and [`full_displacements`](@ref).
"""
function solve(model::Union{FrameModel, Model, TrussModel}, L::Vector{<:AbstractLoad})
    model.processed || process!(model)
    f = _writer_factor!(model, _NO_LINKS)
    F = load_matrix(model, f, [L])
    return full_displacements(f, reshape(solve(f, vec(F)), :, 1))[:, 1]
end

"""
    solve(model, cases::Vector{<:Vector{<:AbstractLoad}}) -> Vector{Vector{Float64}}

One full displacement vector per load case, from one factor and one multi-right-hand-side
back-substitution. Legacy adapter (register L-3); see `solve(model, L)`.
"""
solve(model::Union{FrameModel, Model}, cases::Vector{<:Vector{<:AbstractLoad}}) =
    _adapter_solve(model, cases, _NO_LINKS, nothing, false, nothing)

"""
    solve(model::Model, cases, links; geometric_stiffness = nothing, exclude_shells = false,
          factor = nothing) -> Vector{Vector{Float64}}

One full displacement vector per load case (m, rad; slaves included, `u = G·u_dofs`) on
the rigid-link reduced system `(Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]` (see
[`factor_stiffness`](@ref)). Does not write `model.u` and does not post-process.

- `geometric_stiffness`: a signed `nDOFs × nDOFs` `K_G` added to `S` (a story in
  compression passes a negative `K_G`; Wilson & Habibullah 1987, Eq. 2); no term on a
  tied slave DOF.
- `exclude_shells`: the shell stiffness is removed and the DOFs only a shell touches are
  held; diaphragm slaves stay tied; the numbering does not change.
- `factor`: a [`StiffnessFactor`](@ref) the caller holds for this variant (built by
  `factor_stiffness(model; links, geometric_stiffness, exclude_shells)`; it replaces
  `RigidLinkFactorCache`). It must be of this model, these links (the same objects) and
  this variant, else `ArgumentError`. With `geometric_stiffness` it is refactored on every
  call (`refactor!`, symbolic reuse when the pattern holds), since `K_G` is not part of
  the model's stiffness generation; without, it is reused at an unchanged generation
  (its record checked) and refactored after a change.
- Without `factor`: the plain variant uses the model's factor (`_writer_factor!`); the
  `K_G` and `exclude_shells` variants are factored afresh on every call.

Legacy adapter (register L-3).
"""
function solve(model::Model, cases::Vector{<:Vector{<:AbstractLoad}},
               links::AbstractVector{RigidLink};
               geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing,
               exclude_shells::Bool = false,
               factor::Union{Nothing, StiffnessFactor} = nothing)
    return _adapter_solve(model, cases, links, geometric_stiffness, exclude_shells, factor)
end

function _adapter_solve(model::AbstractModel, cases::AbstractVector,
                        links::AbstractVector, Kg::Union{Nothing, AbstractMatrix},
                        exclude_shells::Bool, factor::Union{Nothing, StiffnessFactor})
    model.processed || process!(model)
    isempty(cases) && return Vector{Float64}[]
    ls = isempty(links) ? _NO_LINKS : links
    f = _adapter_factor!(model, ls, Kg, exclude_shells, factor)
    X = full_displacements(f, solve(f, load_matrix(model, f, cases)))
    return [X[:, j] for j in axes(X, 2)]
end

"""The factor an adapter solves on (see `solve(model, cases, links; …)`)."""
function _adapter_factor!(model::AbstractModel, links::AbstractVector,
                          Kg::Union{Nothing, AbstractMatrix}, exclude_shells::Bool,
                          factor::Union{Nothing, StiffnessFactor})
    if factor === nothing
        (Kg === nothing && !exclude_shells) && return _writer_factor!(model, links)
        return factor_stiffness(model; links = links, geometric_stiffness = Kg,
                                exclude_shells = exclude_shells)
    end
    _check_no_hold(factor, "solve")
    factor.model === model || throw(ArgumentError(
        "solve: the StiffnessFactor passed as `factor` was factored from another model."))
    _same_links(factor.links, links) || throw(ArgumentError(
        "solve: the StiffnessFactor passed as `factor` was factored with other rigid " *
        "links (the same link objects, in order, are required)."))
    factor.exclude_shells == exclude_shells || throw(ArgumentError(
        "solve: the StiffnessFactor passed as `factor` has exclude_shells = " *
        "$(factor.exclude_shells); this call has $exclude_shells."))
    factor.has_geometric == (Kg !== nothing) || throw(ArgumentError(
        "solve: the StiffnessFactor passed as `factor` was built " *
        (factor.has_geometric ? "with" : "without") * " a geometric stiffness; this call " *
        "passes " * (Kg === nothing ? "none" : "one") * "."))
    # At an unchanged generation without K_G the factor is used as is; `load_matrix`
    # checks its record (`_check_factor_use`) before anything is solved.
    if Kg !== nothing || factor.generation != model._stiffness_generation
        refactor!(factor, model; geometric_stiffness = Kg)
    end
    return factor
end

# =============================================================================
# The drift-participation and linear-response adapters: (model, …; links) on the slot
# =============================================================================
#
# The core methods take the factor (and, for drift participation, the displacement)
# explicitly (drift_participation.jl). These keyword forms solve on the writer's slot
# (`_writer_factor!`, the factor `solve!` left) and read the written `model.u`.

"""The slot's factor for a drift or linear-response adapter: of `links` (`nothing` or
empty: no links), as the `solve!` that wrote `model.u` used."""
_drift_factor!(model::AbstractModel, links::Union{Nothing, AbstractVector}) =
    _writer_factor!(model, (links === nothing || isempty(links)) ? _NO_LINKS : links)

"""
    drift_participation(model, v::AbstractVector; links = nothing) -> DriftParticipation

[`drift_participation`](@ref)`(model, f, model.u, v)` on the model's factor (the one
`solve!(model[, links])` left; no refactorization at an unchanged stiffness). `model` must
already be solved; pass the `links` it was solved with. Legacy adapter (register L-3).
"""
function drift_participation(model::AbstractModel, v::AbstractVector{<:Real};
                             links::Union{Nothing, AbstractVector} = nothing)
    length(v) == model.nDOFs || error(
        "drift_participation: virtual load has length $(length(v)); expected " *
        "nDOFs = $(model.nDOFs).")
    length(model.u) == model.nDOFs || error(
        "drift_participation: model is not solved; call solve!(model) first.")
    return drift_participation(model, _drift_factor!(model, links), model.u, v)
end

"""
    drift_participation(model, dof::Integer; links = nothing) -> DriftParticipation

Participation of the absolute displacement at free DOF `dof` (virtual load = a unit
load at `dof`). Legacy adapter (register L-3).
"""
function drift_participation(model::AbstractModel, dof::Integer;
                             links::Union{Nothing, AbstractVector} = nothing)
    _require_free(model, Int(dof))
    return drift_participation(model, _unit_load(model, Int(dof)); links = links)
end

"""
    drift_participation(model, dof_top, dof_bottom; links = nothing) -> DriftParticipation

Participation of the **inter-story drift** `u[dof_top] − u[dof_bottom]` (virtual load =
+1 at `dof_top`, −1 at `dof_bottom`), the governing ASCE 7-22 §12.8.6 quantity.
`dof_bottom` may be a restrained base DOF (its virtual term then does no work);
`dof_top` must be free. Legacy adapter (register L-3).
"""
function drift_participation(model::AbstractModel, dof_top::Integer, dof_bottom::Integer;
                             links::Union{Nothing, AbstractVector} = nothing)
    _require_free(model, Int(dof_top))
    v = _unit_load(model, Int(dof_top))
    1 <= Int(dof_bottom) <= model.nDOFs || error(
        "drift_participation: dof_bottom $(dof_bottom) is out of range.")
    v[Int(dof_bottom)] -= 1.0
    return drift_participation(model, v; links = links)
end

"""
    drift_participation(model, node::Node, direction::Integer; links = nothing)

`direction` is the node's local DOF (1–3 translations, 4–6 rotations), e.g. `1` for
global-X story drift at a diaphragm master. Legacy adapter (register L-3).
"""
function drift_participation(model::AbstractModel, node::Node, direction::Integer;
                             links::Union{Nothing, AbstractVector} = nothing)
    1 <= direction <= 6 || error(
        "drift_participation: direction must be 1–6 (1–3 translation, 4–6 " *
        "rotation); got $direction.")
    return drift_participation(model, node.globalID[direction]; links = links)
end

"""
    drift_participation(model, V::AbstractMatrix; links = nothing) -> BatchedDriftParticipation

[`drift_participation`](@ref)`(model, f, model.u, V)` on the model's factor: the columns
of `V` in one multi-RHS back-substitution (the per-story multi-λ sizing path). Legacy
adapter (register L-3).
"""
function drift_participation(model::AbstractModel, V::AbstractMatrix{<:Real};
                             links::Union{Nothing, AbstractVector} = nothing)
    size(V, 1) == model.nDOFs || error(
        "drift_participation: virtual-load matrix has $(size(V, 1)) rows; " *
        "expected nDOFs = $(model.nDOFs).")
    length(model.u) == model.nDOFs || error(
        "drift_participation: model is not solved; call solve!(model) first.")
    return drift_participation(model, _drift_factor!(model, links), model.u, V)
end

"""
    linear_response(model, p::AbstractVector; links = nothing) -> Vector

[`linear_response`](@ref)`(model, f, p)` on the model's factor (the one `solve!(model[,
links])` left; one back-substitution, no refactorization at an unchanged stiffness).
`model` must already be solved. Sanity check: `linear_response(model, model.P .-
model.Pf) ≈ model.u`. Legacy adapter (register L-3).
"""
function linear_response(model::AbstractModel, p::AbstractVector{<:Real};
                         links::Union{Nothing, AbstractVector} = nothing)
    length(p) == model.nDOFs || error(
        "linear_response: load vector has length $(length(p)); expected " *
        "nDOFs = $(model.nDOFs).")
    length(model.u) == model.nDOFs || error(
        "linear_response: model is not solved; call solve!(model) first.")
    return linear_response(model, _drift_factor!(model, links), p)
end

"""A unit load at one DOF, as an `nDOFs`-vector."""
function _unit_load(model::AbstractModel, dof::Integer)
    v = zeros(model.nDOFs)
    v[dof] = 1.0
    return v
end

"""Throw when `dof` is not a free DOF (restrained or out of range), so a virtual load is
applied only where the structure can displace."""
function _require_free(model::AbstractModel, dof::Integer)
    (1 <= dof <= model.nDOFs && dof in model.freeDOFs) || error(
        "drift_participation: DOF $dof is not a free DOF (it may be restrained " *
        "or out of range). Query a free lateral DOF.")
    return nothing
end
