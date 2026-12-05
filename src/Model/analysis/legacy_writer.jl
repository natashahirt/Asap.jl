# =============================================================================
# The legacy writer (register L-3) and its state (register L-4)
# =============================================================================
#
# docs/solve_plan.md §5.2. This file is the mutating `solve!`, the `solve(model, …)`
# adapters returning full displacement vectors, `_writer_factor!` and the model's factor
# slot `model._factor`. It exists for legacy menegroth code and the viewer only, and is
# deleted under register row L-3 when (1) legacy is deleted from menegroth and (2) no
# non-legacy caller is left in Asap. New code (the engine, MenegrothAnalysis, and Asap
# tests written after A-8) must not call it: it uses the pure path,
# `factor_stiffness` / `load_matrix` / `solve(f, F)` / `full_displacements`
# (linear_solve.jl).
#
# L-4 writer state: the slot `model._factor`, and `model._elemental_loads` (relabelled
# under the writer). Written only here; reset to `nothing` (not written with content) by
# `process!`, a full `update!` and `_invalidate_parametric_caches!`. Calls into this file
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
        _N_FACTORIZATIONS[] += 1
        return refactor!(f, model)
    end
    _N_FACTORIZATIONS[] += 1
    f = factor_stiffness(model; links = links)
    model._factor = f
    return f
end
_writer_factor!(model::AbstractModel) = _writer_factor!(model, _NO_LINKS)

function _same_links(a::Vector{RigidLink}, b::AbstractVector)
    length(a) == length(b) || return false
    for i in eachindex(a, b)
        a[i] === b[i] || return false
    end
    return true
end

# =============================================================================
# The writer: solve!(model[, links]), solve!(model, L)
# =============================================================================

"""
    solve!(model; reprocess = false, postprocess = :all)

Solve a `FrameModel`, `Model`, `ShellModel` or `TrussModel` under its assembled loads and
write the result: `model.u` (m, rad), `model.compliance`, then [`post_process!`](@ref)
(`postprocess`: `:all`, `:elements`, `:nodes` or `:none`). `reprocess = true` (or an
unprocessed model) zeroes the member fixed-end forces `Q` and runs `process!` first.

Legacy writer (register L-3): new code uses [`factor_stiffness`](@ref),
[`load_matrix`](@ref), `solve(f, F)` and [`full_displacements`](@ref).
"""
function solve!(model::AbstractModel; reprocess = false, postprocess::Symbol = :all)
    if !model.processed || reprocess
        _reset_member_Q!(model)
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

"""Zero the fixed-end forces `Q` of every `Element` before a reprocess (they are
re-accumulated by the load assembly)."""
function _reset_member_Q!(model::Union{FrameModel, Model})
    for element in _frame_elements(model)
        if element isa Element
            element.Q = zero(element.Q)
        end
    end
    return nothing
end
_reset_member_Q!(::Union{ShellModel, TrussModel}) = nothing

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
