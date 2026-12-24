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
- `members::Vector{Int}`: for each mode, the `elementID` of the frame element whose own
  buckling load it is (a member root, proposal 0062 §4.2: K(λ) stays nonsingular, the
  member's internal mode has zero nodal displacement, so that column of `mode_shapes` is
  zero); 0 for a mode with nodal displacement
- `bound::Float64`: the certified bound on the load factor, possibly `Inf` (proposal 0066
  §2.7)
- `count::Int`: the number of buckling load factors in (0, `bound`) (tension never counts),
  from an inertia (Sylvester's law), not from the factors returned

`count` factors lie in (0, `bound`). When `count == length(load_factors)` the result holds all
of them, none below `bound` missing; `count > length(load_factors)` means more lie below
`bound` than were returned (a cut cluster); `count < length(load_factors)` means some factors
returned are not factors of the problem (the round-off factors, 1e16 and up, the dense pencil
returns for a model in tension, register A-782, removed by proposal 0066 piece 1). The number of
modes is `length(load_factors)` (0067 D-6: the stored `n_modes` was dropped). When the asked
number was found, `bound` lies above the last factor: `λ_j(1 + 2·_EIG_CLUSTER_RTOL)` with `λ_j` the top of the last
factor's cluster for the pencil (shell-only and σ buckling), `λ_n(1 + 2·_EIG_CLUSTER_RTOL)`
for the exact frame solve (no gap is guaranteed there: `bound` may lie as little as about
1e-12 above λ_n); when fewer were found it is the search's limit (the pencil's
cutoff `1/μ_cut`, the frame solve's cap below `λmax`); `(Inf, 0)` when no factor exists.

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
    members::Vector{Int}             # elementID of a member root's member, else 0
    bound::Float64                   # certified bound on the load factor (0066 §2.7)
    count::Int                       # load factors in (0, bound)
end

"""
    PDeltaResult

Result container for P-delta analysis.

# Fields
- `iterations::Int`: Number of iterations taken (to convergence: [`solve_pdelta!`](@ref)
  throws `AsapAnalysisError(:nonconvergence)` otherwise)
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
result = solve_pdelta!(model; max_iter=10, tol=1e-3)   # throws if it does not converge
println("Amplification factor: ", result.amplification)
```
"""
struct PDeltaResult
    iterations::Int
    amplification::Float64           # max lateral translation, 2nd / 1st order
end
