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
- `model`: Structural model
- `max_iter::Int`: Maximum iterations (default: 10)
- `tol::Float64`: Convergence tolerance on displacement (default: 1e-3)
- `verbose::Bool`: Print iteration info (default: false)

# Returns
- `PDeltaResult`: iterations and amplification (largest lateral translation, second order
  / first order; see `PDeltaResult`). Returned only on convergence. A model with no free
  DOFs throws `ArgumentError` (as `modal_analysis` and `solve_buckling!`; register A-955).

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
Through the model's rigid links (proposal 0061 §3.1) the factor is of `Tᵀ(S + K_G)T`, the
load `Tᵀ(P − Pf − dPf)` and the iterate `u = T u_r`; K_G and N come from the full `u`, and
K_G includes the links' own term at the state's link forces (`_link_kg`, 0061 Q2).
The load is `P − Pf(N)` on the free DOFs: the member loads' fixed-end forces at the axial
forces of the previous state (0062 §2.6, §3; `Pf` at the first-order state, then
`Pf + dPf` from [`_pdelta_load_shift!`](@ref)), so each iterate solves
`(S + ΔK(N(u_{i−1})))u_i = P − Pf(N(u_{i−1}))`.

# Example
```julia
model = Model(nodes, columns ∪ beams, gravity_loads ∪ lateral_loads)
result = solve_pdelta!(model; max_iter=10, tol=0.001)   # throws if it does not converge
println("Converged in ", result.iterations, " iterations")
println("Amplification factor: ", result.amplification)
```

# Notes
- Each iterate is written whole by `_post_process_pdelta!` with the K_G of that state
  (from its own axial forces N(u); user decision 16 Dec 2026): the reactions include
  `K_G·u` at the supports (A-40, Register A-41(f)), the element end forces are
  `R·((K + K_G,e)·u_e + Q)` and `ElementInternalForces(element, model)` adds the P-δ
  moment along each member (A-469), so the end forces meeting at a node balance its load
  and reaction to the P-Δ residual. That K_G is the one the next iteration solves with,
  so the iterates are those of solving with the previous state's K_G
- Throws `AsapAnalysisError` (kind `:nonconvergence`) when the iteration diverges (‖u‖ above
  100× the first-order ‖u‖) or `max_iter` iterations pass with ‖Δu‖/‖u‖ ≥ `tol`, naming
  which, the iteration count and the last relative change. The model is then put back in
  the first-order state the call starts from (a linear solve: `u`, reactions, element and
  node results, `_reactions_from = :linear`), so no reader takes an unconverged iterate.
  A diverging iteration usually means the loads are near buckling (`critical_load_factor`).
- Throws `AsapAnalysisError` (kind `:recovery`, naming the member and its β) when the
  first-order state has a near-rigid cluster that proposal 0107 re-solves (`model._recovery`;
  register A-1086, a scheduled interim guard): second-order recovery at such a member is not
  built. The model is left in its corrected first-order state.
- Throws `AsapAnalysisError` (kind `:indefinite`, naming the DOF and node of the first
  non-positive pivot) when `S + K_G` is not positive definite at any iteration: the loads
  are at or beyond the first elastic buckling load, and no result is returned (A-82;
  the factor is Cholesky only). The margin to buckling is `critical_load_factor(model)`
  (λ₁ from the first-order K_G); Asap applies no code limit to it
- Whatever throws once the iteration has started (`:indefinite`, `:nonconvergence`, a
  non-finite state), the model is first put back in the first-order state the call starts
  from, as for `:nonconvergence` above: no iterate is left written.
"""
function solve_pdelta!(model::Model; 
                       max_iter::Int = 10, 
                       tol::Float64 = 1e-3,
                       verbose::Bool = false)
    
    # Initial linear solve (pure path; processes the model if needed)
    _first_order_state!(model, "solve_pdelta!")
    # A near-rigid cluster solved at first order (0107 §6, A-1086, a scheduled interim guard):
    # refused before any iterate, in its corrected first-order state.
    _check_no_solved_cluster(model, "solve_pdelta!")
    
    isempty(model._freeDOFs) && throw(ArgumentError("solve_pdelta!: the model has no free DOFs " *
        "(every DOF is fixed); there is no second-order state."))   # 0067 R-2 (i), as modal_analysis (A-955)
    
    # Store first-order displacement for amplification calculation
    u_first = copy(model.u)
    u_prev = copy(model.u)
    
    # First-order load P − Pf (synced: `_first_order_state!`); each iterate subtracts dPf,
    # the change of Pf to Pf(N)
    F = model._P .- model._Pf
    
    iter = 0
    rel_change = NaN

    # Any throw from here on puts the model back in the first-order state above (0067):
    # no iterate is left written for a reader to take.
    try
    # Geometric stiffness from the first-order internal forces, and the one factor of
    # S + K_G on the free DOFs (shells kept; through the model's links, Tᵀ(S + K_G)T).
    Kg = _assemble_geometric_stiffness(model, false)
    dPf = _pdelta_load_shift!(model, false)
    Kg = _with_link_kg(model, Kg, dPf)        # the links' own term at this state's link forces
    f = factor_stiffness(model; geometric_stiffness = Kg)
    red = _reduction(f)                        # through the links' map (0061 §3.1), if any
    
    for i in 1:max_iter
        iter = i
        
        # From the second iteration: the K_G of the last state, refactored
        i > 1 && refactor!(f, model; geometric_stiffness = Kg)
        
        # Solve (S + K_G) u = F − dPf on the factor (through T with links: u = T u_r)
        U = solve(f, vec(_reduce(red, reshape(F .- dPf, :, 1))))
        model.u = vec(_expand(red, reshape(U, :, 1), model.nDOFs))
        # u is now the second-order solution: the linear sensitivities (displacement_tangent
        # and those built on it) must refuse it (register A-14).
        _mark_u_unsolved!(model)
        
        # Reactions and element forces with the K_G of this state, which is also the
        # next iteration's (A-40, Register A-41(f), A-469).
        Kg, dPf = _post_process_pdelta!(model)
        
        # Check convergence
        du = model.u - u_prev
        rel_change = norm(du) / max(norm(model.u), 1e-10)
        
        if verbose
            println("Iteration $i: rel_change = $(round(rel_change, sigdigits=4))")
        end
        
        if rel_change < tol
            amplification = _lateral_amplification(u_first, model.u, model.nNodes)
            if verbose
                println("Converged in $iter iterations")
                println("Amplification factor: $(round(amplification, digits=4))")
            end
            return PDeltaResult(iter, amplification)
        end
        
        # Check for divergence
        norm(model.u) > 100 * norm(u_first) && norm(u_first) > 1e-10 &&
            _throw_pdelta_nonconvergence(:diverged, iter, rel_change, max_iter, tol)
        
        u_prev = copy(model.u)
    end
    
    _throw_pdelta_nonconvergence(:max_iter, iter, rel_change, max_iter, tol)
    catch err
        err isa InterruptException || _first_order_state!(model, "solve_pdelta!")
        rethrow()
    end
end

"""Throw `AsapAnalysisError(:nonconvergence)` for `solve_pdelta!` (whose `catch` first puts the
model back in its first-order state)."""
@noinline function _throw_pdelta_nonconvergence(reason::Symbol, iter::Int, rel_change::Float64,
                                      max_iter::Int, tol::Float64)
    why = reason === :diverged ?
        "the iterate diverged (‖u‖ above 100× the first-order ‖u‖) at iteration $iter" :
        "it did not converge in max_iter = $max_iter iterations"
    throw(AsapAnalysisError(:nonconvergence,
        "solve_pdelta!: $why; last relative change ‖Δu‖/‖u‖ = $rel_change (tol = $tol). " *
        "The model is back in its first-order state. Near buckling? See critical_load_factor.",
        (; reason, iterations = iter, rel_change, max_iter, tol)))
end

# =============================================================================
# Utility Functions
# =============================================================================

"""`Kg + H`, H the links' own geometric stiffness ([`_link_kg`](@ref), proposal 0061 Q2,
register A-765) at the link forces of the state: the residual `(S + Kg)u − (P − Pf − dPf)`
at the tied slave rows, with the state's own `Kg` and `dPf` (A-469). `Kg` without links."""
function _with_link_kg(model::Model, Kg::SparseMatrixCSC{Float64, Int}, dPf::Vector{Float64})
    model._T === nothing && return Kg
    return Kg + _link_kg(model, (model.S + Kg) * model.u .- (model._P .- model._Pf .- dPf))::SparseMatrixCSC{Float64, Int}
end

"""
    _post_process_pdelta!(model) -> (Kg, dPf)

Write the second-order results of `model.u` and return `Kg`, the ΔK of this state
(`assemble_geometric_stiffness` from the axial forces N(u)) and, through rigid links, the links' own term at its link forces (`_with_link_kg`), and `dPf`, the change of the
fixed-end force vector to `Pf(N(u))` ([`_pdelta_load_shift!`](@ref), 0062 §2.6): element
forces `R·((K + ΔK_e)·u_e + Q_e(N))` (`post_process_elements!`,
`_assemble_geometric_stiffness`, `_pdelta_load_shift!`), reactions
`(S + ΔK)·u − (P − Pf − dPf)` and the node fields, all with that one state (user decision
16 Dec 2026, register A-469), so the member end forces at each node balance its load and
reaction to the P-Δ residual `‖(S + ΔK(N(u)))u − (P − Pf(N(u)))‖`. `model._reactions_from = :pdelta` marks the
state: [`ElementInternalForces`](@ref) then recovers with K_G, and `check_equilibrium`
refuses it.
"""
function _post_process_pdelta!(model::Model)
    _post_process_elements!(model)
    Kg = _assemble_geometric_stiffness(model, true)   # adds R·K_G,e·u_e to the end forces
    dPf = _pdelta_load_shift!(model, true)             # adds R·(Q_e(N) − Q_e) to them
    Kg = _with_link_kg(model, Kg, dPf)                 # the links' own term (0061 Q2, A-765)
    reactions!(model; geometric_stiffness = Kg)
    fx = model._fixedDOFs
    T = model._T                                       # r = Gᵀ((S + ΔK)u − P + Pf + dPf) (0061)
    model.reactions[fx] .+= T === nothing ? dPf[fx] : (transpose(T.G) * dPf)[fx]
    post_process_nodes!(model)
    model._reactions_from = :pdelta
    return Kg, dPf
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
