#=
P-Delta Analysis
================

Iterative analysis that accounts for the second-order effect of gravity loads
acting through lateral displacements.

Algorithm:
1. Solve linear elastic: K·u₁ = F
2. Compute geometric stiffness Kg from internal forces
3. Solve: (K + Kg)·u₂ = F, on one StiffnessFactor of K + Kg (refactored per iteration)
4. Update Kg from new forces
5. Repeat until convergence: ||u_{n+1} - u_n|| / ||u_n|| < tolerance

Physical Interpretation:
- Gravity loads "P" acting through lateral displacement "Δ" create 
  additional overturning moment P·Δ
- This reduces effective lateral stiffness
- For stable structures: converges to amplified displacement
- For unstable structures: diverges (buckling)

Asap reports the analysis only. Code-level amplifiers and stability checks
(e.g. storey B₂, stability coefficient θ) belong to the design-code layer, with
their clause citations, not here.

References:
- McGuire, Gallagher, Ziemian "Matrix Structural Analysis" Ch. 10
=#

using LinearAlgebra: norm
using SparseArrays: SparseMatrixCSC

# =============================================================================
# P-Delta Solver
# =============================================================================

"""
    solve_pdelta!(model; max_iter=10, tol=1e-3, verbose=false) -> PDeltaResult

Perform P-delta analysis with iterative geometric stiffness update.

# Arguments
- `model`: Structural model (FrameModel or Model)
- `max_iter::Int`: Maximum iterations (default: 10)
- `tol::Float64`: Convergence tolerance on displacement (default: 1e-3)
- `verbose::Bool`: Print iteration info (default: false)

# Returns
- `PDeltaResult`: Contains convergence info, iterations, amplification
  (largest lateral translation, second order / first order; see `PDeltaResult`)

# Algorithm
1. Linear static analysis: K·u₁ = F
2. Compute Kg from internal forces  
3. Solve (K + Kg)·u = F
4. Update internal forces and Kg
5. Repeat until ||Δu||/||u|| < tol

Step 3 runs on one [`StiffnessFactor`](@ref) of `S + K_G` on the free DOFs, held by this
call (not the model's writer slot): `factor_stiffness(model; geometric_stiffness = Kg)`
at the first iteration, then `refactor!(f, model; geometric_stiffness = Kg)` with each
new `Kg` (symbolic reuse while the sparsity pattern holds; docs/solve_plan.md §5.1, Q7).
The load is the assembled `P − Pf` on the free DOFs, constant through the iterations.

# Example
```julia
model = Model(nodes, columns ∪ beams, gravity_loads ∪ lateral_loads)
result = solve_pdelta!(model; max_iter=10, tol=0.001)

if result.converged
    println("Converged in ", result.iterations, " iterations")
    println("Amplification factor: ", result.amplification)
else
    println("WARNING: Did not converge - structure may be unstable")
end
```

# Notes
- Final displacements and reactions are stored in nodes after analysis; the reactions
  include `K_G·u` at the supports (A-40, Register A-41(f))
- If diverging, check if structure is near buckling (solve_buckling!)
- Throws `ArgumentError` when `S + K_G` is not positive definite at any iteration (loads
  at or above the elastic critical load, or S not positive definite): no result is
  returned
"""
function solve_pdelta!(model::Union{FrameModel, Model}; 
                       max_iter::Int = 10, 
                       tol::Float64 = 1e-3,
                       verbose::Bool = false)
    
    # Initial linear solve
    if !model.processed
        process!(model)
    end
    solve!(model)
    
    idx = model.freeDOFs
    n_free = length(idx)
    
    if n_free == 0
        return PDeltaResult(true, 0, NaN)   # no free DOFs: no sway, ratio undefined
    end
    
    # Store first-order displacement for amplification calculation
    u_first = copy(model.u)
    u_prev = copy(model.u)
    
    # Get load vector (constant through iterations)
    F = _free_load(model, idx)
    
    converged = false
    iter = 0
    # From here on the reactions are P-Δ ones: `post_process!` writes them with the K_G
    # of each solve (A-40, Register A-41(f)), so they balance the loads in the deformed
    # configuration. `check_equilibrium` takes moments about undeformed positions and
    # refuses them, also when an iteration throws partway.
    model._reactions_from = :pdelta

    # Geometric stiffness from the first-order internal forces, and the one factor of
    # S + K_G on the free DOFs (no links, shells kept: `f.dofs == model.freeDOFs`).
    Kg = assemble_geometric_stiffness(model)
    f = factor_stiffness(model; geometric_stiffness = Kg)
    _check_pdelta_spd(f, 1)
    
    for i in 1:max_iter
        iter = i
        
        # From the second iteration: K_G from the current internal forces, refactored
        if i > 1
            Kg = assemble_geometric_stiffness(model)
            refactor!(f, model; geometric_stiffness = Kg)
            _check_pdelta_spd(f, i)
        end
        
        # Solve (S + K_G) u = F on the factor
        U = solve(f, F)
        # The factorisation ladder does not refuse a non-finite matrix (a Cholesky with NaN
        # pivots reports success), so a non-finite state (e.g. a NaN load, through the
        # first-order axial forces into K_G) is refused here, before it is written.
        all(isfinite, U) || throw(ArgumentError(
            "solve_pdelta!: iteration $i gave non-finite displacements; the loads or the " *
            "stiffness S + K_G are not finite."))
        
        # Update model displacement vector
        model.u = zeros(model.nDOFs)
        model.u[idx] = U
        # u is now the second-order solution: the linear sensitivities (displacement_tangent
        # and those built on it) must refuse it (register A-14).
        _mark_u_unsolved!(model)
        
        # Post-process to get new internal forces
        # Reactions with the K_G of this solve: equilibrium in the deformed configuration.
        post_process!(model; geometric_stiffness = Kg)
        model._reactions_from = :pdelta
        
        # Check convergence
        du = model.u - u_prev
        rel_change = norm(du) / max(norm(model.u), 1e-10)
        
        if verbose
            println("Iteration $i: rel_change = $(round(rel_change, sigdigits=4))")
        end
        
        if rel_change < tol
            converged = true
            break
        end
        
        # Check for divergence
        if norm(model.u) > 100 * norm(u_first) && norm(u_first) > 1e-10
            @warn "P-delta iteration diverging - structure may be unstable"
            break
        end
        
        u_prev = copy(model.u)
    end
    
    amplification = _lateral_amplification(u_first, model.u, model.nNodes)
    
    if verbose
        if converged
            println("Converged in $iter iterations")
        else
            println("Did not converge after $max_iter iterations")
        end
        println("Amplification factor: $(round(amplification, digits=4))")
    end
    
    return PDeltaResult(converged, iter, amplification)
end

# =============================================================================
# Utility Functions
# =============================================================================

"""
    _check_pdelta_spd(f, i)

A P-Δ iteration is meaningful only while `S + K_G` is positive definite. Above the
elastic critical load the factorisation ladder falls back to LDLᵀ or LU (`f.kind` not
`:cholesky`) and the iteration can "converge" to a state with no physical meaning, so
this throws an `ArgumentError` naming iteration `i` instead of returning a result.
"""
function _check_pdelta_spd(f::StiffnessFactor, i::Int)
    f.kind === :cholesky || throw(ArgumentError(
        "solve_pdelta!: iteration $i: S + K_G is not positive definite (factored by " *
        "$(f.kind), not Cholesky): the applied loads are at or above the elastic critical " *
        "load (buckling load factor λ₁ ≤ 1), or S itself is not positive definite. No " *
        "P-Δ result is returned."))
    return nothing
end

"""
    _lateral_amplification(u_first, u_final, n_nodes) -> Float64

Largest lateral (global X and Y) nodal translation of `u_final` over that of
`u_first`. Axial shortening, vertical translation and rotations are excluded:
they do not measure sway and need not amplify. Node DOFs are node-major, six
per node (ux, uy, uz, θx, θy, θz).

Returns `NaN` when the first-order run has no sway, so the ratio is undefined:
its largest lateral translation is at most √eps (≈ 1.5e-8) of its largest
translation in any direction. Round-off sway in a symmetric frame under gravity
only grows with model size and conditioning (1.4e-12 of the vertical
translation was measured on a 30-storey frame), so a tighter threshold returns
noise. `NaN`, not 1.0, so "no sway" cannot be read as "no P-Δ effect".
"""
function _lateral_amplification(u_first::AbstractVector, u_final::AbstractVector, n_nodes::Int)
    length(u_first) == length(u_final) == 6n_nodes ||
        throw(DimensionMismatch("expected 6 DOFs per node for $n_nodes nodes, got $(length(u_first)) and $(length(u_final))"))
    lat_first = 0.0
    lat_final = 0.0
    all_first = 0.0
    @inbounds for i in 1:n_nodes
        b = 6(i - 1)
        lat_first = max(lat_first, abs(u_first[b + 1]), abs(u_first[b + 2]))
        lat_final = max(lat_final, abs(u_final[b + 1]), abs(u_final[b + 2]))
        all_first = max(all_first, abs(u_first[b + 3]))
    end
    all_first = max(all_first, lat_first)
    return lat_first > sqrt(eps(Float64)) * all_first ? lat_final / lat_first : NaN
end
