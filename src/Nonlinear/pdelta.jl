#=
P-Delta Analysis
================

Iterative analysis that accounts for the second-order effect of gravity loads
acting through lateral displacements.

Algorithm:
1. Solve linear elastic: K·u₁ = F
2. Compute geometric stiffness Kg from internal forces
3. Solve: (K + Kg)·u₂ = F  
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
- Final displacements and reactions are stored in nodes after analysis
- If diverging, check if structure is near buckling (solve_buckling!)
"""
function solve_pdelta!(model::FrameModel; 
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
        return PDeltaResult(true, 0, NaN, 0.0)   # no free DOFs: no sway, ratio undefined
    end
    
    # Store first-order displacement for amplification calculation
    u_first = copy(model.u)
    u_prev = copy(model.u)
    
    # Get load vector (constant through iterations)
    F = model.P[idx] - model.Pf[idx]
    
    converged = false
    iter = 0
    # From here on the reactions are P-Δ ones: `post_process!` writes them with the K_G
    # of each solve (A-40, Register A-41(f)), so they balance the loads in the deformed
    # configuration. `check_equilibrium` takes moments about undeformed positions and
    # refuses them, also when an iteration throws partway.
    model._reactions_from = :pdelta
    
    for i in 1:max_iter
        iter = i
        
        # Assemble geometric stiffness from current internal forces
        Kg = assemble_geometric_stiffness(model)
        
        # Total tangent stiffness
        K_total = model.S + Kg
        
        # Solve with updated stiffness
        U = K_total[idx, idx] \ F
        
        # Update model displacement vector
        model.u = zeros(model.nDOFs)
        model.u[idx] = U
        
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
    
    # Calculate maximum drift ratio (simplified - assumes vertical columns)
    max_drift_ratio = compute_max_drift_ratio(model)
    
    if verbose
        if converged
            println("Converged in $iter iterations")
        else
            println("Did not converge after $max_iter iterations")
        end
        println("Amplification factor: $(round(amplification, digits=4))")
    end
    
    return PDeltaResult(converged, iter, amplification, max_drift_ratio)
end

function solve_pdelta!(model::Model; 
                       max_iter::Int = 10, 
                       tol::Float64 = 1e-3,
                       verbose::Bool = false)
    
    if !model.processed
        process!(model)
    end
    solve!(model)
    
    idx = model.freeDOFs
    n_free = length(idx)
    
    if n_free == 0
        return PDeltaResult(true, 0, NaN, 0.0)   # no free DOFs: no sway, ratio undefined
    end
    
    u_first = copy(model.u)
    u_prev = copy(model.u)
    
    F = model.P[idx] - model.Pf[idx]
    
    converged = false
    iter = 0
    # From here on the reactions are P-Δ ones: `post_process!` writes them with the K_G
    # of each solve (A-40, Register A-41(f)), so they balance the loads in the deformed
    # configuration. `check_equilibrium` takes moments about undeformed positions and
    # refuses them, also when an iteration throws partway.
    model._reactions_from = :pdelta
    
    for i in 1:max_iter
        iter = i
        
        Kg = assemble_geometric_stiffness(model)
        K_total = model.S + Kg
        
        U = K_total[idx, idx] \ F
        
        model.u = zeros(model.nDOFs)
        model.u[idx] = U
        
        # Reactions with the K_G of this solve: equilibrium in the deformed configuration.
        post_process!(model; geometric_stiffness = Kg)
        model._reactions_from = :pdelta
        
        du = model.u - u_prev
        rel_change = norm(du) / max(norm(model.u), 1e-10)
        
        if verbose
            println("Iteration $i: rel_change = $(round(rel_change, sigdigits=4))")
        end
        
        if rel_change < tol
            converged = true
            break
        end
        
        if norm(model.u) > 100 * norm(u_first) && norm(u_first) > 1e-10
            @warn "P-delta iteration diverging - structure may be unstable"
            break
        end
        
        u_prev = copy(model.u)
    end
    
    amplification = _lateral_amplification(u_first, model.u, model.nNodes)
    
    max_drift_ratio = compute_max_drift_ratio(model)
    
    if verbose
        if converged
            println("Converged in $iter iterations")
        else
            println("Did not converge after $max_iter iterations")
        end
        println("Amplification factor: $(round(amplification, digits=4))")
    end
    
    return PDeltaResult(converged, iter, amplification, max_drift_ratio)
end

# =============================================================================
# Utility Functions
# =============================================================================

"""
Compute maximum inter-story drift ratio (Δ/h) - simplified estimate.
"""
function compute_max_drift_ratio(model::AbstractModel)
    max_drift = 0.0
    
    # Get all node positions and displacements
    for node in model.nodes
        # Lateral displacement (X and Y), m
        dx = abs(node.displacement[1])
        dy = abs(node.displacement[2])
        
        # Height (Z coordinate)
        z = node.position[3]
        
        if z > 0.1  # Avoid division by very small heights
            drift_x = dx / z
            drift_y = dy / z
            max_drift = max(max_drift, drift_x, drift_y)
        end
    end
    
    return max_drift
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
