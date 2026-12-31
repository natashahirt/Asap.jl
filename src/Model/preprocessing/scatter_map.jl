# =============================================================================
# Stiffness Matrix Assembly
# =============================================================================

"""
    _set_S!(model, I, J, V)

Assemble `model.S` from COO triplets and cache the `nzval` position of every
triplet so later value-only updates can skip the sparse search. Every `create_S!`
method ends here, so this is where they bump the stiffness generation.
"""
function _set_S!(model::Model, I::Vector{Int64}, J::Vector{Int64}, V::Vector{Float64})
    S, idx = _sparse_scatter(I, J, V, model.nDOFs)
    model.S = S
    model._scatter = _ScatterMap(S, nnz(S), idx)
    model._stiffness_generation += 1
    return S
end

"""
    _sparse_scatter(I, J, V, n) -> (S, idx)

`S = sparse(I, J, V, n, n)` and the position `idx[p]` in `S.nzval` of every triplet
`(I[p], J[p])`, built together in O(nnz + n). The result equals `sparse`'s bitwise, with
the same stored pattern: the slots of a column are its distinct rows in ascending order
(numerical zeros kept), and each stored value is the sum of its triplets' values in input
order, `(V[p₁] + V[p₂]) + …`, as `sparse` combines repeated entries. The triplets are
bucketed by row (stable, so in input order) and the rows walked in ascending order, so
each column receives its rows sorted; a repeated `(i, j)` is recognised by the last row
that wrote column `j`. Throws `ArgumentError` on an index outside `1:n`, as `sparse` does.
"""
function _sparse_scatter(I::Vector{Int64}, J::Vector{Int64}, V::Vector{Float64}, n::Int)
    N = length(I)
    (length(J) == N && length(V) == N) || throw(ArgumentError(
        "_sparse_scatter: I, J and V have lengths $N, $(length(J)) and $(length(V))."))
    rptr = zeros(Int, n + 1)                     # triplets per row, then row offsets
    @inbounds for p in 1:N
        i, j = I[p], J[p]
        (1 <= i <= n && 1 <= j <= n) || throw(ArgumentError(
            "_sparse_scatter: triplet $p, ($i, $j), lies outside the $n × $n matrix."))
        rptr[i + 1] += 1
    end
    rptr[1] = 1
    @inbounds for i in 1:n
        rptr[i + 1] += rptr[i]
    end
    byrow = Vector{Int}(undef, N)                # triplet positions, by row, in input order
    next = copy(rptr)
    @inbounds for p in 1:N
        i = I[p]
        byrow[next[i]] = p
        next[i] += 1
    end
    # Distinct entries per column (a repeat of (i, j) follows its first at the same row i).
    last = zeros(Int, n)                         # last row seen in each column
    colptr = zeros(Int, n + 1)
    @inbounds for i in 1:n, q in rptr[i]:(rptr[i + 1] - 1)
        j = J[byrow[q]]
        last[j] == i && continue
        last[j] = i
        colptr[j + 1] += 1
    end
    colptr[1] = 1
    @inbounds for j in 1:n
        colptr[j + 1] += colptr[j]
    end
    rowval = Vector{Int}(undef, colptr[n + 1] - 1)
    fill!(last, 0)
    slot = zeros(Int, n)                         # the slot of (last[j], j)
    copyto!(next, 1, colptr, 1, n)
    idx = Vector{Int}(undef, N)
    @inbounds for i in 1:n, q in rptr[i]:(rptr[i + 1] - 1)
        p = byrow[q]
        j = J[p]
        if last[j] != i
            last[j] = i
            slot[j] = next[j]
            rowval[next[j]] = i
            next[j] += 1
        end
        idx[p] = slot[j]
    end
    nzval = Vector{Float64}(undef, length(rowval))
    filled = falses(length(rowval))
    @inbounds for p in 1:N                       # input order: sparse's sum order
        k = idx[p]
        if filled[k]
            nzval[k] += V[p]
        else
            nzval[k] = V[p]
            filled[k] = true
        end
    end
    return SparseMatrixCSC(n, n, colptr, rowval, nzval), idx
end
