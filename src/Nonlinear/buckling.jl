#=
Linear Buckling Analysis
========================

Solves the eigenvalue problem: (K + λ·Kg)φ = 0

The eigenvalues λ are the buckling load factors - multipliers on the current
load level at which the structure becomes unstable.

Interpretation:
- λ > 1.0: Structure is stable under current loads
- λ < 1.0: Structure will buckle before reaching current load level
- λ = 1.0: Structure is at critical load

References:
- Cook et al. "Concepts and Applications of FEA" Ch. 14
- AISC 360-16 Appendix 7 (Direct Analysis Method)
=#

using LinearAlgebra: eigen, Symmetric, dot

"""
    _first_order_state!(model)

The first-order (linear) state that `solve_buckling!` and `solve_pdelta!` start from, on
the pure path (docs/solve_plan.md §5.2; register A-14): factor S on the free DOFs
(`factor_stiffness`, no links, shells kept), solve U = S⁻¹(P − Pf) by `solve(f, F)`, and
write `model.u` (m, rad), `model.compliance` and the post-processed element forces and
reactions, the operations of the writer's `solve!` in its order without the writer's
factor slot (`model._factor` is not filled). Processes the model first if needed.
"""
function _first_order_state!(model::AbstractModel)
    model.processed || process!(model)
    f = factor_stiffness(model)
    idx = model.freeDOFs
    F = _free_load(model, idx)
    U = solve(f, F)
    model.compliance = dot(U, F)
    if length(model.u) == model.nDOFs; fill!(model.u, 0.0) else model.u = zeros(model.nDOFs) end
    model.u[idx] = U
    _mark_u_solved!(model)
    post_process!(model)
    return nothing
end

# =============================================================================
# Core Eigenvalue Solve
# =============================================================================

"""
Internal helper to solve the buckling eigenvalue problem.
Returns (load_factors, mode_shapes_reduced, n_modes).
"""
function _solve_buckling_eigen(K_ff::Matrix{Float64}, Kg_ff::Matrix{Float64}, 
                                n_requested::Int, n_dofs::Int, free_dofs::Vector{Int})
    n_free = size(K_ff, 1)
    
    # Make symmetric (handle numerical asymmetry)
    K_sym = Symmetric(0.5 * (K_ff + K_ff'))
    Kg_sym = Symmetric(0.5 * (Kg_ff + Kg_ff'))
    
    # Solve buckling eigenvalue problem: (K + λ·Kg)φ = 0
    # Reformulate as standard eigenvalue problem: K⁻¹·(-Kg)·φ = (1/λ)·φ
    # Then λ = 1/eigenvalue
    
    # Form K^-1 * (-Kg); a singular K or a non-finite matrix throws (fail loudly).
    A = K_sym \ Matrix(-Kg_sym)
    
    # Solve standard eigenvalue problem
    eigresult = eigen(A)
    eigvals_raw = eigresult.values
    eigvecs_raw = eigresult.vectors
    
    # Convert: λ_buckling = 1/eigenvalue (for positive eigenvalues). The cutoff is
    # relative to the largest positive μ, so it does not depend on the size of the
    # reference load (an absolute cutoff dropped every mode of a small reference load),
    # and a large negative μ (a slender member in tension) cannot hide a compression mode.
    μ_cut = 1e-10 * maximum(real, eigvals_raw; init = 0.0)
    valid_eigvals = Float64[]
    valid_vecs = Vector{Float64}[]
    for i in eachindex(eigvals_raw)
        μ = real(eigvals_raw[i])
        if μ > μ_cut  # Positive eigenvalue → positive buckling factor
            push!(valid_eigvals, 1.0 / μ)
            push!(valid_vecs, real.(eigvecs_raw[:, i]))
        end
    end
    
    if isempty(valid_eigvals)
        @warn "No valid buckling modes found"
        return (Float64[], zeros(n_dofs, 0), 0)
    end
    
    # Sort by buckling factor (lowest first = most critical)
    perm = sortperm(valid_eigvals)
    eigvals = valid_eigvals[perm]
    eigvecs_sorted = hcat(valid_vecs[perm]...)
    
    n = min(n_requested, length(eigvals))
    eigvals = eigvals[1:n]
    eigvecs = eigvecs_sorted[:, 1:n]
    
    # Expand mode shapes to full DOF vector
    mode_shapes_full = zeros(n_dofs, n)
    mode_shapes_full[free_dofs, :] = eigvecs
    
    # Normalize mode shapes (unit max displacement)
    for i in 1:n
        max_val = mapreduce(abs, max, @view mode_shapes_full[:, i])
        if max_val > 1e-10
            mode_shapes_full[:, i] ./= max_val
        end
    end
    
    return (eigvals, mode_shapes_full, n)
end

# =============================================================================
# Buckling Analysis
# =============================================================================

"""
    solve_buckling!(model; n=6) -> BucklingResult

Perform linear buckling analysis to find critical load factors and mode shapes.

Solves the eigenvalue problem: (K + λ·Kg)φ = 0

# Arguments
- `model`: Structural model (FrameModel, Model, or TrussModel)
- `n::Int`: Number of buckling modes to compute (default: 6)

# Returns
- `BucklingResult`: Contains load factors, mode shapes, and summary methods

# Prerequisites
- Model must have loads applied
- Static analysis is automatically run to get internal forces for Kg

# Example
```julia
# Cantilever column under axial load
model = Model(nodes, columns, [NodeForce(top_node, [0, 0, -P])])
result = solve_buckling!(model; n=4)

# Check stability
if result.load_factors[1] > 1.0
    println("Column is stable under load P")
else
    println("Column will buckle at ", result.load_factors[1], " × P")
end

# Pretty print
print_buckling_summary(result)
```

# Notes
- Only positive eigenvalues are returned (compression buckling modes)
- Mode shapes are normalized to unit maximum
- For accuracy, use sufficient mesh refinement in slender members
"""
function solve_buckling!(model::FrameModel; n::Int = 6)
    # Ensure model is processed and solved
    if !model.processed
        process!(model)
    end
    
    # Linear static analysis first, for the internal forces (pure path)
    _first_order_state!(model)
    
    # Get stiffness matrices
    K = model.S
    Kg = assemble_geometric_stiffness(model)
    
    # Extract free DOFs
    idx = model.freeDOFs
    n_free = length(idx)
    
    if n_free == 0
        error("No free DOFs - cannot perform buckling analysis")
    end
    
    # Limit modes to available DOFs
    n = min(n, n_free)
    
    # Extract reduced matrices (free DOFs only)
    K_ff = Matrix(K[idx, idx])
    Kg_ff = Matrix(Kg[idx, idx])
    
    eigvals, mode_shapes, n_modes = _solve_buckling_eigen(K_ff, Kg_ff, n, model.nDOFs, idx)
    
    return BucklingResult(eigvals, mode_shapes, n_modes)
end

function solve_buckling!(model::Model; n::Int = 6)
    if !model.processed
        process!(model)
    end
    
    _first_order_state!(model)
    
    K = model.S
    Kg = assemble_geometric_stiffness(model)
    
    idx = model.freeDOFs
    n_free = length(idx)
    
    if n_free == 0
        error("No free DOFs - cannot perform buckling analysis")
    end
    
    n = min(n, n_free)
    
    K_ff = Matrix(K[idx, idx])
    Kg_ff = Matrix(Kg[idx, idx])
    
    eigvals, mode_shapes, n_modes = _solve_buckling_eigen(K_ff, Kg_ff, n, model.nDOFs, idx)
    
    return BucklingResult(eigvals, mode_shapes, n_modes)
end

function solve_buckling!(model::TrussModel; n::Int = 6)
    if !model.processed
        process!(model)
    end
    
    _first_order_state!(model)
    
    K = model.S
    Kg = assemble_geometric_stiffness(model)
    
    idx = model.freeDOFs
    n_free = length(idx)
    
    if n_free == 0
        error("No free DOFs - cannot perform buckling analysis")
    end
    
    n = min(n, n_free)
    
    K_ff = Matrix(K[idx, idx])
    Kg_ff = Matrix(Kg[idx, idx])
    
    eigvals, mode_shapes, n_modes = _solve_buckling_eigen(K_ff, Kg_ff, n, model.nDOFs, idx)
    
    return BucklingResult(eigvals, mode_shapes, n_modes)
end

"""
    solve_buckling!(model::ShellModel; n=6) -> BucklingResult

Perform linear buckling analysis for shell structures.

Solves the eigenvalue problem: (K + λ·Kg)φ = 0

# Shell Buckling Physics
For plates and shells under membrane (in-plane) forces:
- Compression forces cause destabilization → positive eigenvalues
- Tension forces add stiffness → negative eigenvalues (stable)

The critical buckling load for a simply supported square plate is:
    Ncr = k·π²·D/b² where D = Et³/12(1-ν²), k=4 for uniaxial compression

# Example
```julia
# Simply supported plate under edge compression
model = ShellModel(nodes, shells, [EdgeForce(...)])
result = solve_buckling!(model; n=4)

if result.load_factors[1] < 1.0
    println("Plate will buckle before reaching applied load")
end
```
"""
function solve_buckling!(model::ShellModel; n::Int = 6)
    if !model.processed
        process!(model)
    end
    
    _first_order_state!(model)
    
    K = model.S
    Kg = assemble_geometric_stiffness(model)
    
    idx = model.freeDOFs
    n_free = length(idx)
    
    if n_free == 0
        error("No free DOFs - cannot perform buckling analysis")
    end
    
    n = min(n, n_free)
    
    K_ff = Matrix(K[idx, idx])
    Kg_ff = Matrix(Kg[idx, idx])
    
    eigvals, mode_shapes, n_modes = _solve_buckling_eigen(K_ff, Kg_ff, n, model.nDOFs, idx)
    
    return BucklingResult(eigvals, mode_shapes, n_modes)
end

"""
    solve_buckling!(model::ShellModel, σ_uniform::Vector{Float64}; n=6) -> BucklingResult

Perform linear buckling analysis with prescribed uniform membrane forces.

This is useful for validation against analytical solutions where you know
the stress state (e.g., uniform compression).

# Arguments
- `model::ShellModel`: Processed shell model (must have BCs applied via node.dof)
- `σ_uniform::Vector{Float64}`: [Nxx, Nyy, Nxy] membrane forces [N/m]
  - Nxx < 0 for compression in x
  - Nyy < 0 for compression in y
- `n::Int`: Number of buckling modes to compute (default: 6)

# Returns
- `BucklingResult`: Contains load factors, mode shapes, and summary methods

# Example
```julia
# Simply supported square plate under uniform uniaxial compression
# Analytical Ncr = 4π²D/a² for square plate

D = E * t^3 / (12 * (1 - ν^2))
Ncr_analytical = 4 * π^2 * D / a^2

# Apply unit compression and find load factor
σ_unit = [-1.0, 0.0, 0.0]  # Unit compression in x
result = solve_buckling!(model, σ_unit; n=4)

# Critical load is λ * |σ_unit|
Ncr_computed = result.load_factors[1] * 1.0
```
"""
function solve_buckling!(model::ShellModel, σ_uniform::Vector{Float64}; n::Int = 6)
    if !model.processed
        process!(model)
    end
    
    K = model.S
    Kg = assemble_geometric_stiffness(model, σ_uniform)
    
    idx = model.freeDOFs
    n_free = length(idx)
    
    if n_free == 0
        error("No free DOFs - cannot perform buckling analysis")
    end
    
    n = min(n, n_free)
    
    K_ff = Matrix(K[idx, idx])
    Kg_ff = Matrix(Kg[idx, idx])
    
    eigvals, mode_shapes, n_modes = _solve_buckling_eigen(K_ff, Kg_ff, n, model.nDOFs, idx)
    
    return BucklingResult(eigvals, mode_shapes, n_modes)
end

# =============================================================================
# Utility Functions
# =============================================================================

"""
    critical_load_factor(model) -> Float64

Convenience function to get just the first (most critical) buckling load factor.
"""
function critical_load_factor(model::Union{FrameModel, Model, TrussModel, ShellModel})
    result = solve_buckling!(model; n=1)
    return result.n_modes > 0 ? result.load_factors[1] : Inf
end

"""
    is_stable(model) -> Bool

Check if structure is stable under current loading (λ_cr > 1.0).
"""
function is_stable(model::Union{FrameModel, Model, TrussModel, ShellModel})
    return critical_load_factor(model) > 1.0
end
