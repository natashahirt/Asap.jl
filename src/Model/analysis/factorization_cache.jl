# =============================================================================
# The model's factor slot (writer state; docs/solve_plan.md §5.2, register L-4)
# =============================================================================
#
# `model._factorization` holds the `StiffnessFactor` the model-path solves use. It is
# written here only, and reset to `nothing` by `process!`, a full `update!` and the
# parametric-topology commit. `factorize!`, `clear_factorization!`, `_get_factorization`
# and `_N_FACTORIZATIONS` are deleted in A-8 piece 1c; `_writer_factor!` moves into the
# legacy writer in piece 1b.

"""
    factorize!(model::AbstractModel)

Factor the model's free-DOF stiffness afresh (the full ladder, `:factor` event), store the
[`StiffnessFactor`](@ref) in the model's slot and return its factor. A slot already
holding this model's plain factor is refilled in place (`_refactor!` with no symbolic
reuse); otherwise a new [`factor_stiffness`](@ref) fills it.
"""
function factorize!(model::AbstractModel)
    f = model._factorization
    if f !== nothing && f.model === model && !f.has_geometric && !f.exclude_shells &&
       isempty(f.links)
        _refactor!(f, model, nothing, false)
    else
        f = factor_stiffness(model)
        model._factorization = f
    end
    return f.factor
end

"""
    clear_factorization!(model::AbstractModel)

Drop the model's stored factor; the next model-path solve factors afresh.
"""
function clear_factorization!(model::AbstractModel)
    model._factorization = nothing
    return model
end

# Factorisations and numeric refactorisations made through the model slot (deleted in
# A-8 piece 1c; the `:factor`/`:refactor` analysis events replace it).
const _N_FACTORIZATIONS = Ref(0)

"""
    _writer_factor!(model, links) -> StiffnessFactor

The factor the model-path solves use, from the model's slot. The slot's factor is
reused when it is of this model, of these links (the same objects, in order) and of the
plain variant (no `K_G`, shells kept): at an unchanged stiffness generation after its
record matches (`_check_factor_state` throws otherwise), after a generation change by
[`refactor!`](@ref) (symbolic reuse when the pattern holds). Otherwise a fresh
[`factor_stiffness`](@ref) replaces it.
"""
function _writer_factor!(model::AbstractModel, links::AbstractVector)
    f = model._factorization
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
    model._factorization = f
    return f
end

"""
    _current_slot_cholesky(model, links) -> factor or nothing

For the read-only reuse in `solve(model, cases, links)`: the slot's Cholesky factor
when it is of this model and these links, of the plain variant, at the current
stiffness generation, with its record matching the model; otherwise `nothing` (the
caller then factors afresh, as it did before A-8).
"""
function _current_slot_cholesky(model::AbstractModel, links::AbstractVector)
    f = model._factorization
    (f !== nothing && f.model === model && f.kind === :cholesky && !f.has_geometric &&
     !f.exclude_shells && _same_links(f.links, links) &&
     f.generation == model._stiffness_generation &&
     _factor_state_mismatch(f, model) === nothing) || return nothing
    return f.factor
end

function _same_links(a::Vector{RigidLink}, b::AbstractVector)
    length(a) == length(b) || return false
    for i in eachindex(a, b)
        a[i] === b[i] || return false
    end
    return true
end

"""
    _get_factorization(model) -> factor

The factor of the free-DOF stiffness (no links) from the model's slot,
[`_writer_factor!`](@ref)`(model, _NO_LINKS)`.
"""
_get_factorization(model::AbstractModel) = _writer_factor!(model, _NO_LINKS).factor

"""Key identifying the master/slave *reduced* sparsity pattern (`Krr`): the source
`S` object and nnz, the retained-free DOF set, and `Krr`'s own column/row structure.
Used by the caller-owned [`RigidLinkFactorCache`](@ref) (deleted in A-8 piece 1b)."""
_reduced_factor_pattern_key(model::AbstractModel, Krr::Symmetric,
                            retained_free::AbstractVector{Int}) =
    hash((objectid(model.S), nnz(model.S), retained_free,
          Krr.data.colptr, Krr.data.rowval))

# =============================================================================
# #7 phase 2b — Caller-owned reduced-factorization cache (lateral solves)
# =============================================================================

"""
    RigidLinkFactorCache()

Caller-owned cache for the reduced rigid-link factorization used by the
non-mutating [`solve`](@ref)`(model, cases, links; factor_cache=…)`.

The mutating `solve!`/plain-`solve` reuse path keeps a *single* factor in
`model._factorization`, which cannot serve the `geometric_stiffness` (P-Δ) or
`exclude_shells` (frame-only drift) variants: each builds a *different* reduced
matrix `Krr`, and the lateral stage interleaves them across many load cases and
gravity combinations. This cache holds one CHOLMOD symbolic factorization per
distinct reduced pattern (keyed by [`_reduced_factor_pattern_key`](@ref) plus
the solve variant), so a sweep that changes only *values* — the story geometric
stiffness `K_G` across gravity keys, or a section update between sizing
iterations — reuses the fill-reducing ordering via `cholesky!` instead of a
fresh symbolic analysis every call.

Pass it as the `factor_cache` keyword; omit it (or pass `nothing`) for the
previous fresh-every-call behaviour. The key folds in `objectid(model.S)` and
`nnz(model.S)`, so a remesh (new `S`) never matches a stale entry; still, the
owner should discard or clear the cache when the mesh/topology changes to avoid
holding dead factors. Only SPD Cholesky factors are cached — an indefinite
`Krr` (e.g. a buckling P-Δ system) falls back to LDLᵀ/LU every call, exactly as
the uncached path does.
"""
mutable struct RigidLinkFactorCache
    factors::Dict{UInt, SparseArrays.CHOLMOD.Factor}
end
RigidLinkFactorCache() = RigidLinkFactorCache(Dict{UInt, SparseArrays.CHOLMOD.Factor}())

"""Drop every cached factor (call when the mesh/topology changes)."""
clear!(cache::RigidLinkFactorCache) = (empty!(cache.factors); cache)

"""
    _cached_reduced_factor!(cache, model, Krr::Symmetric, retained_free, key) -> factor

Factor the reduced stiffness `Krr` using `cache`, reusing the cached CHOLMOD
symbolic analysis via `cholesky!` when an entry for `key` already exists. Like
[`refactor!`](@ref) this always recomputes the numerics from
the *current* `Krr`, so a reuse is bit-identical to factoring from scratch; only
the (pattern-only) fill-reducing ordering is reused. `key` must encode both the
reduced sparsity pattern and the solve variant so two matrices with coincident
patterns but different semantics (e.g. `S` vs `S + K_G`) never share a factor.
Only SPD factors are cached; an indefinite `Krr` falls back to LDLᵀ → LU and is
not stored, so the cache never holds a factor it cannot refresh in place.
"""
function _cached_reduced_factor!(cache::RigidLinkFactorCache, model::AbstractModel,
                                 Krr::Symmetric, retained_free::AbstractVector{Int},
                                 key::UInt)
    old = get(cache.factors, key, nothing)
    # Same reduced pattern + variant: in-place numeric refactorization from the
    # CURRENT `Krr`, reusing the cached fill-reducing ordering.
    if old !== nothing && key != 0
        cholesky!(old, Krr; check = false)
        if issuccess(old)
            log_analysis!(model, :refactor; n_free = length(retained_free))
            return old
        end
    end
    # Fresh symbolic analysis. Same SPD → LDLᵀ → LU ladder as the uncached path.
    # Like the rest of the non-mutating `solve`, this is invisible to
    # `_N_FACTORIZATIONS`; the `:factor`/`:refactor` log events are the reuse
    # signal.
    log_analysis!(model, :factor; n_free = length(retained_free))
    fact = cholesky(Krr; check = false)
    if issuccess(fact)
        key != 0 && (cache.factors[key] = fact)
        return fact
    end
    # Indefinite reduced stiffness (e.g. a buckling P-Δ system): do not cache a
    # factor we cannot `cholesky!`-refresh. Drop any stale SPD entry for `key`.
    delete!(cache.factors, key)
    @warn "RigidLink reduced stiffness not SPD — trying LDLᵀ"
    fact = ldlt(Krr; check = false)
    if !issuccess(fact)
        @warn "LDLᵀ failed — falling back to LU"
        fact = lu(Krr.data)
    end
    return fact
end

# =============================================================================
# Axis 3a — caller-owned cache for the static-condensation internal factor
# =============================================================================

"""
    RigidLinkCondensationCache()

Caller-owned cache for the internal-block factorization `K_II` built by
[`build_condensation`](@ref) (Axis 3a). Across a lateral stage the building's
sections change but the mesh/topology does not, so `K_II` keeps its sparsity
pattern and only its values change: an entry here lets each wall-stage pass
`cholesky!`-refactor the internal block in place, reusing the fill-reducing
symbolic ordering instead of a fresh symbolic analysis every pass — the same
reuse [`RigidLinkFactorCache`](@ref) gives the uncondensed lateral solves.

Keyed by the source `S` object and nnz, the internal DOF set, and `K_II`'s own
column/row structure, so a remesh (new `S`) or a changed master/internal
partition never matches a stale entry. Only SPD Cholesky factors are cached; an
indefinite `K_II` falls back to LDLᵀ/LU every call and is not stored. Pass it as
the `cache` keyword to [`build_condensation`](@ref); omit it for the previous
fresh-every-call behaviour, and discard or `clear!` it when the mesh changes.
"""
mutable struct RigidLinkCondensationCache
    factors::Dict{UInt, SparseArrays.CHOLMOD.Factor}
end
RigidLinkCondensationCache() = RigidLinkCondensationCache(Dict{UInt, SparseArrays.CHOLMOD.Factor}())

"""Drop every cached internal factor (call when the mesh/topology changes)."""
clear!(cache::RigidLinkCondensationCache) = (empty!(cache.factors); cache)

"""Pattern key for a condensation internal block: source `S`, its nnz, the
internal DOF set, and `K_II`'s own sparsity structure."""
_internal_factor_key(model::AbstractModel, K_II::Symmetric,
                     internal_dofs::AbstractVector{Int}) =
    hash((objectid(model.S), nnz(model.S), internal_dofs,
          K_II.data.colptr, K_II.data.rowval))

"""
    _cached_internal_factor!(cache, model, K_II::Symmetric, internal_dofs) -> factor

Factor the condensation internal block `K_II` using `cache`, reusing the cached
CHOLMOD symbolic analysis via `cholesky!` when an entry for this pattern already
exists. Always recomputes the numerics from the current `K_II`, so a reuse is
bit-identical to factoring from scratch; only the fill-reducing ordering is
reused. Only SPD factors are cached; an indefinite block falls back to LDLᵀ → LU
and is not stored, so the cache never holds a factor it cannot refresh in place.
"""
function _cached_internal_factor!(cache::RigidLinkCondensationCache, model::AbstractModel,
                                  K_II::Symmetric, internal_dofs::AbstractVector{Int})
    key = _internal_factor_key(model, K_II, internal_dofs)
    old = get(cache.factors, key, nothing)
    if old !== nothing && key != 0
        cholesky!(old, K_II; check = false)
        issuccess(old) && return old
    end
    fact = cholesky(K_II; check = false)
    if issuccess(fact)
        key != 0 && (cache.factors[key] = fact)
        return fact
    end
    # Indefinite internal block: do not cache a factor we cannot `cholesky!`.
    delete!(cache.factors, key)
    @warn "RigidLinkCondensation: internal block not SPD — trying LDLᵀ"
    fact = ldlt(K_II; check = false)
    if !issuccess(fact)
        @warn "LDLᵀ failed — falling back to LU"
        fact = lu(sparse(K_II))
    end
    return fact
end

