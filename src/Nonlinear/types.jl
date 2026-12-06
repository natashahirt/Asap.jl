#=
Result Types for Nonlinear Analysis
===================================

Container types for analysis results, following the pattern of ModalResult.
=#

"""
    BucklingResult

Result container for linear buckling analysis.

# Fields
- `load_factors::Vector{Float64}`: Critical load multipliers (λ)
- `mode_shapes::Matrix{Float64}`: Buckling mode shapes (columns are modes)
- `n_modes::Int`: Number of modes computed

# Interpretation
- `load_factors[1]` is the lowest buckling load multiplier
- If λ₁ > 1.0, structure won't buckle under current loads
- If λ₁ < 1.0, structure will buckle before reaching current load level

# Example
```julia
result = solve_buckling!(model; n=6)
println("Critical load factor: ", result.load_factors[1])
println("Structure is ", result.load_factors[1] > 1.0 ? "stable" : "UNSTABLE")
```
"""
struct BucklingResult
    load_factors::Vector{Float64}    # Critical load multipliers
    mode_shapes::Matrix{Float64}     # Buckling modes (columns)
    n_modes::Int                     # Number of modes computed
end

"""
    PDeltaResult

Result container for P-delta analysis.

# Fields
- `converged::Bool`: Did the iteration converge?
- `iterations::Int`: Number of iterations taken
- `amplification::Float64`: largest lateral (global X, Y) nodal translation of the
  second-order solution over that of the first-order one. Vertical translation,
  axial shortening and rotations are excluded. `NaN` when the first-order run
  has no sway (lateral ≤ √eps of the largest translation), where the ratio is
  undefined. This is a model-wide displacement ratio, not a code amplifier such
  as a storey B₂.

Storey drift is not reported here: it belongs to the engine's lateral pieces, per
storey and with its code clause (Register A-15).

# Example
```julia
result = solve_pdelta!(model; max_iter=10, tol=1e-3)
if result.converged
    println("Amplification factor: ", result.amplification)
end
```
"""
struct PDeltaResult
    converged::Bool
    iterations::Int
    amplification::Float64           # max lateral translation, 2nd / 1st order
end

# =============================================================================
# Pretty Printing
# =============================================================================

"""Print a formatted summary of buckling analysis results."""
function print_buckling_summary(result::BucklingResult)
    println("Buckling Analysis Summary")
    println("=" ^ 50)
    println("Number of modes: $(result.n_modes)")
    println()
    println("Mode | Load Factor (λ) | Status")
    println("-" ^ 50)
    for i in 1:result.n_modes
        λ = result.load_factors[i]
        status = λ > 1.0 ? "Stable" : "CRITICAL"
        λ_str = lpad(round(λ, digits=4), 14)
        println(" $(lpad(i, 3)) | $λ_str    | $status")
    end
    println()
    if result.load_factors[1] < 1.0
        println("⚠️  WARNING: Structure will buckle before reaching design load!")
    else
        println("✓  Structure is stable under current loading.")
    end
end

"""Print a formatted summary of P-delta analysis results."""
function print_pdelta_summary(result::PDeltaResult)
    println("P-Delta Analysis Summary")
    println("=" ^ 50)
    println("Converged: $(result.converged ? "Yes" : "No")")
    println("Iterations: $(result.iterations)")
    println("Amplification factor: $(round(result.amplification, digits=4))")
end

