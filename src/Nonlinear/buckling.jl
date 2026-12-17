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
function _first_order_state!(model::Model)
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
Internal helper: solve the buckling eigenvalue problem of `model.S` and `Kg` on the free
DOFs for up to `n_requested` modes. Returns a `BucklingResult`.
"""
function _solve_buckling_eigen(model::Model, Kg::AbstractMatrix{Float64}, n_requested::Int)
    _check_geometry(model, "solve_buckling!")     # S and K_G hold the stored geometry (A-38)
    _check_springs_assembled(model)               # S holds the springs' stiffness (A-41(g))
    free_dofs = model.freeDOFs
    n_dofs = model.nDOFs
    n_free = length(free_dofs)
    n_free == 0 && error("No free DOFs - cannot perform buckling analysis")
    n_requested = min(n_requested, n_free)
    K_ff = Matrix(model.S[free_dofs, free_dofs])
    Kg_ff = Matrix(Kg[free_dofs, free_dofs])
    
    # Make symmetric (handle numerical asymmetry)
    K_sym = Symmetric(0.5 * (K_ff + K_ff'))
    Kg_sym = Symmetric(0.5 * (Kg_ff + Kg_ff'))
    
    # Solve buckling eigenvalue problem: (K + λ·Kg)φ = 0, as the symmetric-definite pencil
    # (−Kg)φ = μ·K·φ, μ = 1/λ (K positive definite on the free DOFs; real μ and φ). The
    # non-symmetric form eigen(K⁻¹(−Kg)) left eigenvector residuals up to ~1e-7 relative
    # (its eigenvectors are only K-orthogonal); this one is backward stable, ~1e-15. A K
    # that is not positive definite throws (fail loudly).
    eigresult = eigen(-Kg_sym, K_sym)
    eigvals_raw = eigresult.values
    eigvecs_raw = eigresult.vectors
    
    # Convert: λ_buckling = 1/eigenvalue (for positive eigenvalues). The cutoff is
    # relative to the largest positive μ, so it does not depend on the size of the
    # reference load (an absolute cutoff dropped every mode of a small reference load),
    # and a large negative μ (a slender member in tension) cannot hide a compression mode.
    μ_cut = 1e-10 * maximum(eigvals_raw; init = 0.0)
    valid_eigvals = Float64[]
    valid_vecs = Vector{Float64}[]
    for i in eachindex(eigvals_raw)
        μ = eigvals_raw[i]
        if μ > μ_cut  # Positive eigenvalue → positive buckling factor
            push!(valid_eigvals, 1.0 / μ)
            push!(valid_vecs, eigvecs_raw[:, i])
        end
    end
    
    if isempty(valid_eigvals)
        @warn "No valid buckling modes found"
        return BucklingResult(Float64[], zeros(n_dofs, 0), 0)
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
    
    return BucklingResult(eigvals, mode_shapes_full, n)
end

# =============================================================================
# Buckling Analysis
# =============================================================================

"""
    solve_buckling!(model; n=6) -> BucklingResult

Perform linear buckling analysis to find critical load factors and mode shapes.

Solves the eigenvalue problem: (K + λ·Kg)φ = 0

# Arguments
- `model`: Structural model
- `n::Int`: Number of buckling modes to compute (default: 6)

# Returns
- `BucklingResult`: Contains load factors and mode shapes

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

```

# Notes
- Only positive eigenvalues are returned (compression buckling modes)
- Mode shapes are normalized to unit maximum
- For accuracy, use sufficient mesh refinement in slender members
"""
function solve_buckling!(model::Model; n::Int = 6)
    _first_order_state!(model)  # processes the model first if needed
    # The pencil of the first-order geometric stiffness N·∂ΔK/∂N|₀ (the cubic K_G, 0062 §2.3).
    return _solve_buckling_eigen(model, _assemble_geometric_stiffness(model, false; first_order = true), n)
end

"""
    solve_buckling!(model::Model, σ_uniform::Vector{Float64}; n=6) -> BucklingResult

Perform linear buckling analysis with prescribed uniform membrane forces.

This is useful for validation against analytical solutions where you know
the stress state (e.g., uniform compression).

# Arguments
- `model::Model`: Processed shell-only model (must have BCs applied via node.dof; a frame
  element throws, see `assemble_geometric_stiffness(model, σ_uniform)`)
- `σ_uniform::Vector{Float64}`: [Nxx, Nyy, Nxy] membrane forces [N/m] in each element's
  material frame (x = `material_axis` or global X, projected; z on the `reference_normal`
  side; see [`ShellTri3`](@ref)), so the same state on every element of a plane
  - Nxx < 0 for compression in x
  - Nyy < 0 for compression in y
- `n::Int`: Number of buckling modes to compute (default: 6)

# Returns
- `BucklingResult`: Contains load factors and mode shapes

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
function solve_buckling!(model::Model, σ_uniform::Vector{Float64}; n::Int = 6)
    model.processed || process!(model)
    return _solve_buckling_eigen(model, assemble_geometric_stiffness(model, σ_uniform), n)
end

# =============================================================================
# Utility Functions
# =============================================================================

"""
    critical_load_factor(model) -> Float64

The first (most critical) buckling load factor, from [`solve_buckling!`](@ref)`(model; n = 1)`.

Overwrites the model's solution: `model.u`, the reactions and the element forces become the
first-order (linear) state, as `solve_buckling!` writes them. A P-Δ state from
`solve_pdelta!` is replaced; read it before calling this.
"""
function critical_load_factor(model::Model)
    result = solve_buckling!(model; n=1)
    return result.n_modes > 0 ? result.load_factors[1] : Inf
end

"""
    is_stable(model) -> Bool

Whether the structure is stable under its current loads (`critical_load_factor(model) > 1`).
Overwrites the model's solution with the first-order state, as
[`critical_load_factor`](@ref) does.
"""
function is_stable(model::Model)
    return critical_load_factor(model) > 1.0
end
