#=
Modal Analysis Module for Asap.jl
=================================

Provides eigenvalue analysis for natural frequencies and mode shapes.

Mathematical basis:
  (K - ω²M)φ = 0

where K is stiffness matrix, M is mass matrix, ω is natural frequency,
and φ is the mode shape vector.

References:
- Cook, Malkus, Plesha "Concepts and Applications of FEA"
- FinEtoolsFlexStructures.jl by Petr Krysl - MIT License
=#

using LinearAlgebra: eigen, Symmetric, I
using SparseArrays: sparse, SparseMatrixCSC

export modal_analysis, natural_frequencies, mode_shapes
export assemble_mass_matrix, assemble_mass_matrix!

"""
    _add_element_mass!(M, element, type)

Add the element's global mass (`global_mass`, formulation `type`) into `M` at its global
DOFs, entry by entry in the order the assembly always used. A function barrier: the
model's element vectors are abstract, so the element type is resolved once per element
here and the loop inside is concrete.
"""
function _add_element_mass!(M::AbstractMatrix{Float64}, element, type::MassMatrixType)
    M_global = global_mass(element; type=type)
    gid = element.globalID
    for (i, gi) in enumerate(gid)
        for (j, gj) in enumerate(gid)
            M[gi, gj] += M_global[i, j]
        end
    end
    return M
end

# =============================================================================
# Mass Matrix Assembly
# =============================================================================

"""
    assemble_mass_matrix(model; type=MASS_CONSISTENT)
    assemble_mass_matrix!(M, model; type=MASS_CONSISTENT)

Assemble the global mass matrix for a structural model (`assemble_mass_matrix!` adds
into `M`, sparse or dense, and returns it). Elements are added in model order (frame
elements, then shell elements).

# Arguments
- `model`: Processed structural model
- `type::MassMatrixType`: Mass matrix formulation (default: `MASS_CONSISTENT`)

# Returns
- `SparseMatrixCSC{Float64}`: Global mass matrix
"""
function assemble_mass_matrix(model::Model;
                              type::MassMatrixType = MASS_CONSISTENT)
    return assemble_mass_matrix!(spzeros(Float64, model.nDOFs, model.nDOFs), model; type=type)
end

function assemble_mass_matrix!(M::Union{SparseMatrixCSC{Float64}, Matrix{Float64}},
                               model::Model;
                               type::MassMatrixType = MASS_CONSISTENT)
    for element in model.frame_elements
        _add_element_mass!(M, element, type)
    end
    for element in model.shell_elements
        _add_element_mass!(M, element, type)
    end
    return M
end

# =============================================================================
# Modal Analysis Result
# =============================================================================

"""
    ModalResult

Result container for modal analysis.

# Fields
- `frequencies::Vector{Float64}`: Natural frequencies [Hz]
- `omegas::Vector{Float64}`: Angular frequencies [rad/s]
- `periods::Vector{Float64}`: Periods [s]
- `mode_shapes::Matrix{Float64}`: Mode shape vectors (columns)
- `n_modes::Int`: Number of computed modes
- `mass_type::MassMatrixType`: Mass formulation used
"""
struct ModalResult
    frequencies::Vector{Float64}   # Natural frequencies [Hz]
    omegas::Vector{Float64}        # Angular frequencies [rad/s]
    periods::Vector{Float64}       # Periods [s]
    mode_shapes::Matrix{Float64}   # Mode shapes (each column is a mode)
    n_modes::Int                   # Number of modes computed
    mass_type::MassMatrixType      # Mass formulation used
end

# =============================================================================
# Modal Analysis
# =============================================================================

"""
    modal_analysis(model; n_modes=6, mass_type=MASS_CONSISTENT)

Perform eigenvalue analysis to find natural frequencies and mode shapes.

# Arguments
- `model`: Processed structural model
- `n_modes::Int`: Number of modes to compute (default: 6)
- `mass_type::MassMatrixType`: Mass matrix formulation

# Returns
- `ModalResult`: Container with frequencies, mode shapes, etc.

Throws `ArgumentError` unless `1 ≤ n_modes ≤` the number of free DOFs, and an
[`AsapAnalysisError`](@ref) of kind `:mechanism` when any of the first `n_modes`
eigenvalues ω² is ≤ 1e-10 rad²/s² (a rigid-body mode or a negative stiffness) or a mode
carries no mass. It never returns fewer or other modes than asked (register F-2).

# Example
```julia
process!(model)
result = modal_analysis(model; n_modes=10)
println("First natural frequency: \$(result.frequencies[1]) Hz")
```
"""
function modal_analysis(model::Model; n_modes::Int = 6,
                        mass_type::MassMatrixType = MASS_CONSISTENT)
    if !model.processed
        error("Model must be processed before modal analysis. Call process!(model) first.")
    end
    _check_springs_assembled(model)
    
    n_free = length(model.freeDOFs)
    
    if n_free == 0
        error("No free DOFs in model - cannot perform modal analysis")
    end
    
    # F-2: never return fewer modes than asked.
    1 <= n_modes <= n_free || throw(ArgumentError(
        "modal_analysis: n_modes = $n_modes, but the model has $n_free free DOFs; ask for " *
        "1 to $n_free modes."))
    
    # Extract reduced stiffness matrix (free DOFs only)
    K_full = Matrix(model.S)
    K_ff = K_full[model.freeDOFs, model.freeDOFs]
    
    # Assemble and reduce mass matrix
    M_full = zeros(model.nDOFs, model.nDOFs)
    assemble_mass_matrix!(M_full, model; type=mass_type)
    M_ff = M_full[model.freeDOFs, model.freeDOFs]
    
    # Solve generalized eigenvalue problem: K*φ = ω²*M*φ
    # Make matrices symmetric (numerical symmetry)
    K_sym = Symmetric(0.5 * (K_ff + K_ff'))
    M_sym = Symmetric(0.5 * (M_ff + M_ff'))
    
    # Solve generalized eigenvalue problem
    eigvals, eigvecs = eigen(K_sym, M_sym)
    
    # F-2: a non-positive eigenvalue (ω² ≤ 1e-10 rad²/s²) among the first n_modes is a
    # rigid-body mode or a negative stiffness: the model is a mechanism, so throw rather
    # than skip it and return other modes in its place.
    nbad = count(λ -> !(λ > 1e-10), view(eigvals, 1:n_modes))
    nbad == 0 || throw(AsapAnalysisError(:mechanism,
        "modal_analysis: $nbad of the first $n_modes eigenvalues ω² are ≤ 1e-10 rad²/s² " *
        "(smallest $(eigvals[1])): the free stiffness is singular or indefinite, a mechanism " *
        "or rigid-body mode. factor_stiffness(model) names the DOFs.",
        (dofs = Int[], nodes = Int[], local_dofs = Int[])))
    mode_idx = 1:n_modes
    
    omega_sq = eigvals[mode_idx]
    omegas = sqrt.(omega_sq)               # Angular frequencies [rad/s]
    frequencies = omegas ./ (2π)           # Natural frequencies [Hz]
    periods = 1.0 ./ frequencies           # Periods [s]
    
    # Extract mode shapes and expand to full DOF vector
    mode_shapes_reduced = eigvecs[:, mode_idx]
    mode_shapes_full = zeros(model.nDOFs, n_modes)
    mode_shapes_full[model.freeDOFs, :] = mode_shapes_reduced
    
    # Normalize mode shapes (mass normalization: φᵀMφ = 1)
    for i in 1:n_modes
        φ = mode_shapes_full[:, i]
        mass_norm = sqrt(φ' * M_full * φ)
        mass_norm > 1e-10 || throw(AsapAnalysisError(:mechanism,
            "modal_analysis: mode $i has φᵀMφ = $(mass_norm^2) (≤ 1e-20): it carries no mass " *
            "and cannot be mass-normalised (F-2).", (dofs = Int[], nodes = Int[], local_dofs = Int[])))
        mode_shapes_full[:, i] ./= mass_norm
    end
    
    return ModalResult(frequencies, omegas, periods, mode_shapes_full, n_modes, mass_type)
end

# =============================================================================
# Convenience Functions
# =============================================================================

"""
    natural_frequencies(model; n_modes=6, mass_type=MASS_CONSISTENT)

Convenience function to get just the natural frequencies [Hz].
"""
function natural_frequencies(model::Model; 
                            n_modes::Int = 6,
                            mass_type::MassMatrixType = MASS_CONSISTENT)
    result = modal_analysis(model; n_modes=n_modes, mass_type=mass_type)
    return result.frequencies
end

"""
    mode_shapes(model; n_modes=6, mass_type=MASS_CONSISTENT)

Convenience function to get just the mode shape vectors.
"""
function mode_shapes(model::Model; 
                    n_modes::Int = 6,
                    mass_type::MassMatrixType = MASS_CONSISTENT)
    result = modal_analysis(model; n_modes=n_modes, mass_type=mass_type)
    return result.mode_shapes
end
