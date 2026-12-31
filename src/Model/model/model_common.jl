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
    _ClusterRecord

One cluster of near-rigid frame members of `model._recovery` (proposal 0107 §3–§4,
src/Model/cluster_recovery.jl).

- `members`: the flagged frame elements (positions in `model.frame_elements`), `β` theirs.
- `reactions`: the restrained DOFs whose `Gᵀ` row touches a member's DOF (§4.3).
- `solved`: the decision e_C > floor_C (§3); `e`, `floor`, `a`: e_C, floor_C and a_C over
  F_ref (forces) or M_ref (moments); `nU`: the unknowns of the solve (0 when skipped).
- `Ku`, `r` (solved only): each member's global `K̂_e u_e` (12 × members, N and N·m) and the
  reaction at each row of `reactions` (N, N·m), from the 256-bit solve, rounded once.
"""
struct _ClusterRecord
    members::Vector{Int}
    β::Vector{Float64}
    reactions::Vector{Int}
    solved::Bool
    e::Float64
    floor::Float64
    a::Float64
    nU::Int
    Ku::Matrix{Float64}
    r::Vector{Float64}
end

"""
    _ClusterRecovery

`model._recovery` (proposal 0107 §5.1): written by `post_process!` for the `u` it
post-processed when a frame member is flagged (§3), `nothing` otherwise. `routed`: the
members of the solved clusters (ascending), whose end forces and reaction rows come from
the 256-bit solve; `clusters`: every cluster, solved or skipped; `edits`: the model's edit
counts at writing: a reader treats a record whose counts differ from the live ones as no
record (`_live_recovery`).
"""
struct _ClusterRecovery
    routed::Vector{Int}
    clusters::Vector{_ClusterRecord}
    edits::NTuple{5, Int}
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

