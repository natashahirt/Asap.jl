"""
    _coo_fill!(I, J, V, p, element) -> p

Write the element's `K` into the COO triplets after position `p`, row-major over its
`globalID` (entry `(i, j)` at `p + (i-1)n + j`), and return the last position written. A
function barrier: the model's element vectors are abstract, so the element type is
resolved once per element and the loop inside is concrete.
"""
function _coo_fill!(I::Vector{Int64}, J::Vector{Int64}, V::Vector{Float64}, p::Int, element)
    idx = element.globalID
    K = element.K
    n = length(idx)
    @inbounds for i = 1:n, j = 1:n
        p += 1
        I[p] = idx[i]
        J[p] = idx[j]
        V[p] = K[i, j]
    end
    return p
end

"""
    create_S!(model::FrameModel)

Assemble the global stiffness matrix S for a frame model: the elements, then the
stored springs (`_assemble_model_springs!`).
"""
function create_S!(model::FrameModel)
    nnz_tot = 144 * length(model.elements)  # 12×12 per frame element (exact)
    I = Vector{Int64}(undef, nnz_tot)
    J = Vector{Int64}(undef, nnz_tot)
    V = Vector{Float64}(undef, nnz_tot)

    pos = 0
    for element in model.elements
        pos = _coo_fill!(I, J, V, pos, element)::Int
    end

    _set_S!(model, I, J, V)
    _assemble_model_springs!(model)   # S is never written without its springs
    return model.S
end

"""
    create_S!(model::ShellModel)

Assemble the global stiffness matrix S for a shell model.
Thread-parallel: each element fills its own contiguous block of COO triplets.
"""
function create_S!(model::ShellModel)
    n_elem = length(model.elements)

    # Precompute per-element nnz and cumulative offsets
    elem_nnz = Vector{Int}(undef, n_elem)
    @inbounds for k in 1:n_elem
        elem_nnz[k] = length(model.elements[k].globalID)^2
    end
    offsets = Vector{Int}(undef, n_elem + 1)
    offsets[1] = 0
    @inbounds for k in 1:n_elem
        offsets[k + 1] = offsets[k] + elem_nnz[k]
    end
    nnz_tot = offsets[end]

    I = Vector{Int64}(undef, nnz_tot)
    J = Vector{Int64}(undef, nnz_tot)
    V = Vector{Float64}(undef, nnz_tot)

    Threads.@threads for k in 1:n_elem
        _coo_fill!(I, J, V, offsets[k], model.elements[k])
    end

    _set_S!(model, I, J, V)
end

"""
    create_S!(model::Model)

Assemble the global stiffness matrix S for a unified model.
Frame elements are filled sequentially (few elements), then shell elements
are filled in parallel (each element writes to its own contiguous COO block).
"""
function create_S!(model::Model)
    n_frame = length(model.frame_elements)
    n_shell = length(model.shell_elements)
    nnz_frame = 144 * n_frame

    # Precompute per-shell-element nnz and cumulative offsets
    shell_nnz = Vector{Int}(undef, n_shell)
    @inbounds for k in 1:n_shell
        shell_nnz[k] = length(model.shell_elements[k].globalID)^2
    end
    shell_offsets = Vector{Int}(undef, n_shell + 1)
    shell_offsets[1] = nnz_frame
    @inbounds for k in 1:n_shell
        shell_offsets[k + 1] = shell_offsets[k] + shell_nnz[k]
    end
    nnz_tot = shell_offsets[end]

    I = Vector{Int64}(undef, nnz_tot)
    J = Vector{Int64}(undef, nnz_tot)
    V = Vector{Float64}(undef, nnz_tot)

    # Frame elements — sequential (typically few)
    pos = 0
    for element in model.frame_elements
        pos = _coo_fill!(I, J, V, pos, element)::Int
    end

    # Shell elements — parallel COO fill
    Threads.@threads for k in 1:n_shell
        _coo_fill!(I, J, V, shell_offsets[k], model.shell_elements[k])
    end

    _set_S!(model, I, J, V)
    _assemble_model_springs!(model)   # S is never written without its springs
    return model.S
end

# =============================================================================
# General Assembly Functions (for direct element vectors)
# =============================================================================

"""
    assemble_stiffness(elements, n_dof) -> SparseMatrixCSC

Assemble global stiffness matrix from a vector of elements.
Works with any element type that has `globalID` and `K` fields.
"""
function assemble_stiffness(elements::Vector, n_dof::Int)
    nnz_tot = sum(length(e.globalID)^2 for e in elements; init=0)::Int
    I = Vector{Int64}(undef, nnz_tot)
    J = Vector{Int64}(undef, nnz_tot)
    V = Vector{Float64}(undef, nnz_tot)
    p = 0
    for elem in elements
        p = _coo_fill!(I, J, V, p, elem)::Int
    end
    return sparse(I, J, V, n_dof, n_dof)
end

