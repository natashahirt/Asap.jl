# =============================================================================
# The model's factor slot (writer state; docs/solve_plan.md §5.2, register L-4)
# =============================================================================
#
# `factorize!`, `clear_factorization!`, `_get_factorization` and `_N_FACTORIZATIONS`
# use the writer's slot `model._factor` (legacy_writer.jl, register L-4) and are deleted
# in A-8 piece 1c, with `RigidLinkCondensationCache` (the condensation moves onto
# `StiffnessFactor` there, docs/solve_plan.md §2.5).

"""
    factorize!(model::AbstractModel)

Factor the model's free-DOF stiffness afresh (the full ladder, `:factor` event), store the
[`StiffnessFactor`](@ref) in the model's slot and return its factor. A slot already
holding this model's plain factor is refilled in place (`_refactor!` with no symbolic
reuse); otherwise a new [`factor_stiffness`](@ref) fills it.
"""
function factorize!(model::AbstractModel)
    f = model._factor
    if f !== nothing && f.model === model && !f.has_geometric && !f.exclude_shells &&
       isempty(f.links)
        _refactor!(f, model, nothing, false)
    else
        f = factor_stiffness(model)
        model._factor = f
    end
    return f.factor
end

"""
    clear_factorization!(model::AbstractModel)

Drop the model's stored factor; the next model-path solve factors afresh.
"""
function clear_factorization!(model::AbstractModel)
    model._factor = nothing
    return model
end

# Factorisations and numeric refactorisations made through the model slot (deleted in
# A-8 piece 1c; the `:factor`/`:refactor` analysis events replace it).
const _N_FACTORIZATIONS = Ref(0)

"""
    _get_factorization(model) -> factor

The factor of the free-DOF stiffness (no links) from the model's slot,
[`_writer_factor!`](@ref)`(model, _NO_LINKS)`.
"""
_get_factorization(model::AbstractModel) = _writer_factor!(model, _NO_LINKS).factor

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
symbolic ordering instead of a fresh symbolic analysis every pass (the uncondensed
lateral solves hold a `StiffnessFactor` per variant instead).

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

