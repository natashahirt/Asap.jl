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

# A rigid link's record in a `StiffnessFactor`: (master, slave, release, master position,
# slave position).
const _LinkState = Tuple{Node, Node, NTuple{6, Bool}, NTuple{3, Float64}, NTuple{3, Float64}}

"""
    StiffnessFactor

A factor of a model's stiffness on its solve DOFs, with an exact record of the state it
was factored from (docs/solve_plan.md §2.1, §2.3). Built by [`factor_stiffness`](@ref)
and refreshed by [`refactor!`](@ref) (src/Model/analysis/linear_solve.jl); defined here,
before the model types, because the models' `_factorization` slot holds one.

The factored matrix is `K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]`, with `G` the
rigid-link master/slave map, or `S[dofs, dofs]` when nothing is tied. Fields:

- `factor`, `kind`: the factor and the ladder rung that produced it (`:cholesky`,
  `:ldlt` or `:lu`).
- `model`: the model it was factored from (compared with `===`; a strong reference).
- `positions`: every node position at factoring, an exact copy.
- `spring_k`: `diag(spring.K)` of every spring of the model, concatenated (`FrameModel`,
  `Model`; empty otherwise).
- `generation`: the model's `_stiffness_generation` at factoring.
- `free`: `model.freeDOFs` at factoring; `dofs`: the solve DOFs (free minus tied
  slaves minus held shell-only DOFs), ascending.
- `links`, `link_state`: the rigid links and, per link, (master, slave, release, master
  position, slave position) at factoring; `G` the master/slave map, `nothing` when
  nothing is tied.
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
    generation::Int
    free::Vector{Int}
    dofs::Vector{Int}
    links::Vector{RigidLink}
    link_state::Vector{_LinkState}
    G::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    exclude_shells::Bool
    has_geometric::Bool
    colptr::Vector{Int}
    rowval::Vector{Int}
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

