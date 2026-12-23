"""
    _ScatterMap

Position in `S.nzval` of every element-stiffness entry, in the COO order used by
`create_S!` (elements in assembly order, then `i` outer / `j` inner). Lets
`_update_S_values!` re-assemble `S` with direct array adds instead of a sparse
binary search per entry. Valid only while `model.S === S` and `nnz(S) == nnz`.
"""
struct _ScatterMap
    S::SparseMatrixCSC{Float64,Int64}
    nnz::Int
    idx::Vector{Int}
end

"""
    _LinkReduction

The model's rigid-link reduction (proposal 0061 §2.1), `model._T`: derived state built
from `model.links` by `process!` and every `update!` except `loads_only`
(`_build_link_reduction`, rigidlink.jl), `nothing` when no link ties a DOF.

- `G`: `nDOFs × nDOFs`, `u = G u` (the identity on retained DOFs; each tied slave DOF's
  row holds its master combination, Bathe §4.4). A factor's solve DOFs `d` give
  `T = G[:, d]`.
- `dependent`: the tied slave DOFs, ascending.
"""
struct _LinkReduction
    G::SparseMatrixCSC{Float64, Int}
    dependent::Vector{Int}
end

"""
    StiffnessFactor

A factor of a model's stiffness on its solve DOFs, with the model's edit counts at
factoring (proposal 0060 §2.8; docs/solve_plan.md §2.1, §2.3). Built by [`factor_stiffness`](@ref)
and refreshed by [`refactor!`](@ref) (src/Model/analysis/linear_solve.jl); defined here,
before `Model`, because the model's `_factor` slot holds one.

The factored matrix is `K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]`, with `G` the
rigid-link master/slave map, or `S[dofs, dofs]` when nothing is tied.

**Batch rule (A-9).** One model and one factor per stiffness state in use at the same
time. A factor reads its model's `S`, and a size change writes the model (`update!`), so
on one model `update!` → `refactor!` → solve run in sequence; load cases at the same
stiffness are more columns of one solve. Solves on one factor may run on many tasks
(they only read `factor`); `refactor!` may not run while any task solves on `f`.

Fields (underscored ones are internal and may change without notice, 0067 §5.5):

- `_factor`: the Cholesky factor (CHOLMOD), the only factorisation, with or without a
  geometric stiffness (A-10, A-82).
- `_model`: the `Model` it was factored from (compared with `===`; a strong reference).
  Typed `Any`: `StiffnessFactor` is defined before `Model` (whose `_factor` slot holds
  one), and the reads assert what they use.
- `_edits`: the model's edit-log counts at factoring (levels 1–5). Its users refuse it
  after an edit at levels 2–5 (anything that changes S, the DOF set or a link; load
  edits never change S).
- `_generation`: the model's `_stiffness_generation` at factoring; `-1` on a `deepcopy`
  (below), which no model generation ever equals.
- `_dofs`: the solve DOFs (free minus tied slaves minus held shell-only DOFs),
  ascending.
- `_G`: the model's link reduction at factoring (`model._T.G`, the master/slave map of
  `model.links`; proposal 0061), `nothing` when nothing is tied. A link edit is a
  value-level edit, so a factor is never used with links other than the ones it factored.
- `_hold`: DOFs held out of the solve DOFs besides the tied slaves and the held shell-only
  DOFs: the condensation masters of a [`build_condensation`](@ref) internal factor
  (`_factor_stiffness(…; hold)`, docs/solve_plan.md §2.1, S8); empty for every factor
  `factor_stiffness` builds. The demand path (`load_matrix`, `full_displacements`) and the
  factor's other consumers refuse a factor with a non-empty `hold`.
- `_exclude_shells`, `has_geometric`: the variant factored (shell stiffness removed;
  a caller's geometric stiffness added); `_Kg` a copy of that geometric stiffness
  (`nothing` without one), so the reaction and cut rows of `recovery_map` use the matrix
  that was solved, whatever the caller does to theirs afterwards.
- `_colptr`, `_rowval`: the sparsity pattern of `K` (symbolic reuse only when it matches).
"""
mutable struct StiffnessFactor
    _factor::SparseArrays.CHOLMOD.Factor{Float64, Int}
    _model::Any
    _edits::NTuple{5, Int}
    _generation::Int
    _dofs::Vector{Int}
    _G::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    _hold::Vector{Int}
    _exclude_shells::Bool
    has_geometric::Bool
    _Kg::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    _colptr::Vector{Int}
    _rowval::Vector{Int}
end

# A deepcopy must not share the CHOLMOD C memory: `deepcopy` of a CHOLMOD
# `Factor` copies its raw pointer and registers no finalizer on the copy. The copy keeps
# a reference to the original's factor object (never deep-copied, never used) and has
# generation -1, so it can never be used numerically: `solve(f, F)`, `load_matrix`,
# `full_displacements`, the drift-participation and linear-response core methods, the
# sensitivities and `solve_condensed` refuse it, and `refactor!` (or the writer,
# which refactors on a generation change) factors afresh instead of
# refactoring the shared factor in place. The model is deep-copied with it.
function Base.deepcopy_internal(f::StiffnessFactor, d::IdDict)
    haskey(d, f) && return d[f]::StiffnessFactor
    c = StiffnessFactor(f._factor, f._model, f._edits, -1, f._dofs, f._G, f._hold,
                        f._exclude_shells, f.has_geometric, f._Kg, f._colptr, f._rowval)
    d[f] = c
    for name in (:_model, :_dofs, :_G, :_hold, :_Kg, :_colptr, :_rowval)
        setfield!(c, name, Base.deepcopy_internal(getfield(f, name), d))
    end
    return c
end

# =============================================================================
# make_ids! - Assign sequential IDs to model components
# =============================================================================

function make_ids!(nodes::AbstractVector{Node})
    for (i, node) in enumerate(nodes)
        node.nodeID = i
    end
end

function make_ids!(loads::AbstractVector{<:AbstractLoad})
    for (i, load) in enumerate(loads)
        load.loadID = i
    end
end

