abstract type AbstractModel end
abstract type ElementModel <: AbstractModel end  # Models with single .elements field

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

# A rigid link's record in a `StiffnessFactor`: (master, slave, release). Link nodes are
# model nodes (`_check_link_nodes`), so their positions are in the factor's `positions`.
const _LinkState = Tuple{Node, Node, NTuple{6, Bool}}

"""
    StiffnessFactor

A factor of a model's stiffness on its solve DOFs, with an exact record of the state it
was factored from (docs/solve_plan.md §2.1, §2.3). Built by [`factor_stiffness`](@ref)
and refreshed by [`refactor!`](@ref) (src/Model/analysis/linear_solve.jl); defined here,
before the model types, because the models' `_factor` slot holds one.

The factored matrix is `K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]`, with `G` the
rigid-link master/slave map, or `S[dofs, dofs]` when nothing is tied.

**Batch rule (A-9).** One model and one factor per stiffness state in use at the same
time. A factor reads its model's `S`, and a size change writes the model (`update!`), so
on one model `update!` → `refactor!` → solve run in sequence; load cases at the same
stiffness are more columns of one solve. Solves on one factor may run on many tasks
(they only read `factor`); `refactor!` may not run while any task solves on `f`.

Fields:

- `factor`, `kind`: the factor and the ladder rung that produced it (`:cholesky`,
  `:ldlt` or `:lu`; only `:cholesky` without a geometric stiffness, A-10).
- `model`: the model it was factored from (compared with `===`; a strong reference).
- `positions`: every node position at factoring, an exact copy.
- `spring_k`: `spring.stiffness` of every spring of the model, concatenated (`FrameModel`,
  `Model`; empty otherwise).
- `sections`, `eccentricities`: every frame element's `section` and `eccentricity` at
  factoring, in `_frame_elements(model)` order (`FrameModel`, `Model`; empty otherwise),
  compared with `===` (both are isbits). Assigning either field changes the stiffness
  without touching S; `update!` or `process!` reassembles and bumps the generation.
- `generation`: the model's `_stiffness_generation` at factoring; `-1` on a `deepcopy`
  (below), which no model generation ever equals.
- `free`: `model.freeDOFs` at factoring; `dofs`: the solve DOFs (free minus tied
  slaves minus held shell-only DOFs), ascending.
- `links`, `link_state`: the rigid links and, per link, (master, slave, release) at
  factoring; `G` the master/slave map, `nothing` when
  nothing is tied.
- `hold`: DOFs held out of the solve DOFs besides the tied slaves and the held shell-only
  DOFs: the condensation masters of a [`build_condensation`](@ref) internal factor
  (`_factor_stiffness(…; hold)`, docs/solve_plan.md §2.1, S8); empty for every factor
  `factor_stiffness` builds. The demand path (`load_matrix`, `full_displacements`) and the
  factor's other consumers refuse a factor with a non-empty `hold`.
- `exclude_shells`, `has_geometric`: the variant factored (shell stiffness removed;
  a caller's geometric stiffness added).
- `colptr`, `rowval`: the sparsity pattern of `K` (symbolic reuse only when it matches).
"""
mutable struct StiffnessFactor
    factor::Union{SparseArrays.CHOLMOD.Factor{Float64, Int}, SparseArrays.UMFPACK.UmfpackLU{Float64, Int}}
    kind::Symbol
    model::AbstractModel
    positions::Vector{NTuple{3, Float64}}
    spring_k::Vector{Float64}
    sections::Vector{Section}
    eccentricities::Vector{NTuple{4, Float64}}
    generation::Int
    free::Vector{Int}
    dofs::Vector{Int}
    links::Vector{RigidLink}
    link_state::Vector{_LinkState}
    G::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    hold::Vector{Int}
    exclude_shells::Bool
    has_geometric::Bool
    colptr::Vector{Int}
    rowval::Vector{Int}
end

# A deepcopy must not share the CHOLMOD/UMFPACK C memory: `deepcopy` of a CHOLMOD
# `Factor` copies its raw pointer and registers no finalizer on the copy. The copy keeps
# a reference to the original's factor object (never deep-copied, never used) and has
# generation -1, so it can never be used numerically: `solve(f, F)`, `load_matrix`,
# `full_displacements`, the drift-participation and linear-response core methods, the
# sensitivities and `solve_condensed` refuse it, and `refactor!` (or the writer,
# which refactors on a generation change) runs the factor ladder afresh instead of
# refactoring the shared factor in place. The record is deep-copied with the model.
function Base.deepcopy_internal(f::StiffnessFactor, d::IdDict)
    haskey(d, f) && return d[f]::StiffnessFactor
    c = StiffnessFactor(f.factor, f.kind, f.model, f.positions, f.spring_k, f.sections,
                        f.eccentricities, -1, f.free,
                        f.dofs, f.links, f.link_state, f.G, f.hold, f.exclude_shells,
                        f.has_geometric, f.colptr, f.rowval)
    d[f] = c
    for name in (:model, :positions, :spring_k, :sections, :eccentricities, :free, :dofs, :links, :link_state, :G,
                 :hold, :colptr, :rowval)
        setfield!(c, name, Base.deepcopy_internal(getfield(f, name), d))
    end
    return c
end

# =============================================================================
# Shared Model Initialization
# =============================================================================

"""Default model state values for initializing any model type."""
function _default_model_state(n_dof::Int)
    (
        DOFs = Bool[],
        nDOFs = 0,
        freeDOFs = Int64[],
        fixedDOFs = Int64[],
        S = spzeros(Float64, n_dof, n_dof),
        P = zeros(n_dof),
        u = zeros(n_dof),
        reactions = zeros(n_dof),
        compliance = 0.0,
        tol = 1e-6,
        processed = false
    )
end

# =============================================================================
# make_ids! - Assign sequential IDs to model components
# =============================================================================

function make_ids!(nodes::Vector{<:AbstractNode})
    for (i, node) in enumerate(nodes)
        node.nodeID = i
    end
end

function make_ids!(elements::Vector{TrussElement})
    for (i, element) in enumerate(elements)
        element.elementID = i
    end
end

function make_ids!(elements::Vector{<:FrameElement})
    for (i, element) in enumerate(elements)
        element.elementID = i
    end
end

function make_ids!(elements::Vector{<:ShellElement})
    for (i, element) in enumerate(elements)
        element.elementID = i
    end
end

function make_ids!(loads::Vector{<:AbstractLoad})
    for (i, load) in enumerate(loads)
        load.loadID = i
    end
end

