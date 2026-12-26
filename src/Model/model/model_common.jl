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

