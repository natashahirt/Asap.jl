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
- `model`: a processed model (a model never processed is refused with an `ArgumentError`)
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
    # Break-it B1: the element ids are unassigned before process!, and the scatter writes through them
    model._processed || throw(ArgumentError(
        "assemble_mass_matrix!: the model was never processed; call process!(model) first."))
    _check_synced(model._log, _VALUES, "assemble_mass_matrix")   # 0060 §2.7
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
- `omegas::Vector{Float64}`: Angular frequencies ω [rad/s], ascending; one per mode
- `mode_shapes::Matrix{Float64}`: Mass-normalised mode shapes (columns), `nDOFs × length(omegas)`
- `mass_type::MassMatrixType`: Mass formulation used
- `bound::Float64`: the certified bound on ω² [rad²/s²], possibly `Inf` (proposal 0066 §2.7)
- `count::Int`: the number of eigenvalues ω² of the pencil in [0, `bound`); at least
  `length(omegas)`

`count` eigenvalues lie below `bound` and the result holds the lowest `length(omegas)` of
them, so none below `bound` is missing when `count == length(omegas)`. `bound` sits above
the cluster of the last mode (relative gap `_EIG_CLUSTER_RTOL`, `_eig_certificate`): when
`count == length(omegas)` the last mode's upper neighbour is more than that gap away.
`bound = Inf` when every mode of the pencil is in the result.

Frequencies and periods are not stored (0067 D-3): f = ω/2π in Hz (`omegas ./ (2π)`, what
[`natural_frequencies`](@ref) returns) and T = 1/f in s; the number of modes is
`length(omegas)`.
"""
struct ModalResult
    omegas::Vector{Float64}        # Angular frequencies [rad/s]
    mode_shapes::Matrix{Float64}   # Mode shapes (each column is a mode)
    mass_type::MassMatrixType      # Mass formulation used
    bound::Float64                 # certified bound on ω² [rad²/s²] (0066 §2.7)
    count::Int                     # eigenvalues ω² in [0, bound)
end

"""
    _eig_certificate(λ, k, λtop) -> (bound, count)

The certificate of the `k` lowest of the ascending eigenvalues `λ` (proposal 0066 §2.2
step 4, §2.7), `λ` holding every eigenvalue of the problem below `λtop`: `j` is the first
index ≥ `k` with `λ[j+1] ≥ λ[j](1 + 4·_EIG_CLUSTER_RTOL)`, and `bound = λ[j](1 +
2·_EIG_CLUSTER_RTOL)`, between `λ[j]` and `λ[j+1]`, `count = j` (exactly the eigenvalues
below `bound`). When the cluster of `λ[k]` runs to the end of `λ` (or `k = length(λ)`),
`(λtop, length(λ))`; so also for `k = 0` (nothing asked, or no eigenvalue).
"""
function _eig_certificate(λ::AbstractVector{Float64}, k::Int, λtop::Float64)
    0 <= k <= length(λ) || throw(ArgumentError("_eig_certificate: k = $k outside 0:$(length(λ))"))
    j = k
    while j >= 1 && j < length(λ) && λ[j + 1] < λ[j] * (1 + 4 * _EIG_CLUSTER_RTOL)
        j += 1
    end
    (j == 0 || j == length(λ)) && return λtop, length(λ)
    return λ[j] * (1 + 2 * _EIG_CLUSTER_RTOL), j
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
- `ModalResult`: the angular frequencies, the mode shapes, the mass formulation and the
  certificate (`bound`, `count`)

Throws `ArgumentError` unless `1 ≤ n_modes ≤` the number of free DOFs, and when the mass is
singular: a free DOF (not tied by a link) carries no mass, or a combination of them does
(the dense eigensolver needs it positive definite; the message names the mass's rank and the
massless DOFs where there are any; the sparse solver of proposal 0066, Asap 1.1, lifts this). Throws an
[`AsapAnalysisError`](@ref) of kind `:mechanism` when any of the first `n_modes`
eigenvalues ω² is ≤ 1e-10 rad²/s² (a rigid-body mode or a negative stiffness) or a mode
carries no mass. It never returns fewer or other modes than asked (register F-2).
Throws `ArgumentError` when an element's stored geometry differs from its nodes (a node
moved without `update!`/`process!`; register A-38): `S` and the mass would describe the
old geometry.

With rigid links in `model.links` (proposal 0061 §3.1) the pencil is the reduced
`(TᵀST, TᵀMT)` on the free DOFs that are not tied slaves (`_eigen_reduction`) and each mode
is `φ = Tφ_r`, so a slave moves with its master; `φᵀMφ = φ_rᵀ(TᵀMT)φ_r`. `n_modes` is then
bounded by the number of those DOFs.

# Example
```julia
process!(model)
result = modal_analysis(model; n_modes=10)
println("First natural frequency: \$(result.omegas[1] / 2π) Hz")
```
"""
function modal_analysis(model::Model; n_modes::Int = 6,
                        mass_type::MassMatrixType = MASS_CONSISTENT)
    if !model._processed
        throw(ArgumentError("modal_analysis: the model must be processed first; call process!(model)."))
    end
    _check_synced(model._log, _VALUES, "modal_analysis")   # S and the mass hold the inputs (0060)
    red = _eigen_reduction(model)                            # through the links (0061 §3.1)
    
    n_free = length(red.dofs)
    
    if n_free == 0
        throw(ArgumentError("modal_analysis: the model has no free DOFs (every DOF is fixed or tied); " *
                            "there are no modes."))   # 0067 R-2 (i): bad input
    end
    
    # F-2: never return fewer modes than asked.
    1 <= n_modes <= n_free || throw(ArgumentError(
        "modal_analysis: n_modes = $n_modes, but the model has $n_free free DOFs (not tied by a link); ask for " *
        "1 to $n_free modes."))
    
    # Reduced stiffness and mass (free DOFs, through the links)
    K_ff = Matrix(_reduce_pencil(red, model.S))
    M_full = zeros(model.nDOFs, model.nDOFs)
    assemble_mass_matrix!(M_full, model; type=mass_type)
    M_ff = _reduce_pencil(red, M_full)
    # 0066 §2.2 (0067 U-e): a singular mass gives the pencil only r finite eigenvalues, r the
    # rank of M_ff, and the dense solver below (a Cholesky of M_ff) needs M_ff positive
    # definite, so in 1.0 any massless free DOF is refused before the solve, whatever
    # n_modes (critic, 25 Dec 2026: n_modes ≤ r threw PosDefException). The massless DOFs
    # are the exactly-zero rows of M_ff (PSD: a zero diagonal entry zeroes its row), and r is
    # the count of the rest when their block is positive definite (its Cholesky), else below it.
    massless = [i for i in 1:n_free if all(iszero, view(M_ff, :, i))]
    if !isempty(massless)
        massive = setdiff(1:n_free, massless)
        nm = length(massive)
        exact = isempty(massive) || issuccess(cholesky(Symmetric(M_ff[massive, massive]); check = false))
        throw(ArgumentError("modal_analysis: the mass is singular: it has " *
            (exact ? "rank $nm" : "rank below $nm") * " on the $n_free free DOFs (not tied by a link), so the " *
            "pencil has at most $nm finite eigenvalues (0066 §2.2); massless DOFs $(red.dofs[massless]). " *
            "The dense eigensolver needs a positive-definite mass: give those DOFs mass, fix them or tie them " *
            "by a link. The sparse modal solver (proposal 0066, Asap 1.1) lifts this."))
    end
    
    # Solve generalized eigenvalue problem: K*φ = ω²*M*φ
    # Make matrices symmetric (numerical symmetry)
    K_sym = Symmetric(0.5 * (K_ff + K_ff'))
    M_sym = Symmetric(0.5 * (M_ff + M_ff'))
    # A mass singular with no massless DOF (a combination carries no mass to working precision,
    # e.g. a skewed member's torsion with J ≈ 0) fails the Cholesky eigen takes: refuse it by name.
    issuccess(cholesky(M_sym; check = false)) || throw(ArgumentError("modal_analysis: the mass is " *
        "singular on the $n_free free DOFs (not tied by a link): no DOF is massless, but a combination of " *
        "them carries no mass to working precision (its Cholesky fails), for example rotation about a " *
        "member's axis when J ≈ 0. The dense eigensolver needs a positive-definite mass. The sparse " *
        "modal solver (proposal 0066, Asap 1.1) lifts this."))
    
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
    
    # Extract mode shapes and expand to full DOF vector
    mode_shapes_full = _expand(red, eigvecs[:, mode_idx], model.nDOFs)   # φ = T φ_r
    
    # Normalize mode shapes (mass normalization: φᵀMφ = 1)
    for i in 1:n_modes
        φ = mode_shapes_full[:, i]
        mass_norm = sqrt(φ' * M_full * φ)
        mass_norm > 1e-10 || throw(AsapAnalysisError(:mechanism,
            "modal_analysis: mode $i has φᵀMφ = $(mass_norm^2) (≤ 1e-20): it carries no mass " *
            "and cannot be mass-normalised (F-2).", (dofs = Int[], nodes = Int[], local_dofs = Int[])))
        mode_shapes_full[:, i] ./= mass_norm
    end
    
    bound, cnt = _eig_certificate(eigvals, n_modes, Inf)   # every eigenvalue is known (dense)
    return ModalResult(omegas, mode_shapes_full, mass_type, bound, cnt)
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
    return result.omegas ./ (2π)
end

# =============================================================================
# Participation (area F, Q2; user decision 15 Dec 2026: exact rigid-body influence)
# =============================================================================

"""
    modal_participation(model, r::ModalResult) -> (; gamma, mass, total)

Participation factors and effective modal masses of the modes of `r` for a ground
translation along global X, Y and Z: `gamma[i, c] = Γᵢ = φᵢᵀ M r_c`, `mass[i, c] = Γᵢ²`
(kg; φ mass-normalised, as `modal_analysis` returns it), and `total[c]`, the sum of
`mass[:, c]` over every mode of the model, computed directly as
`(M_f· r_c)ᵀ M_ff⁻¹ (M_f· r_c)` (the 90 % participation of ASCE 7-22 §12.9.1 is measured
against it). With rigid links (proposal 0061 §3.1) `M_ff` is the reduced `TᵀMT` and
`M_f· r_c` is `Tᵀ M r_c` on the DOFs `modal_analysis` solved on. `M` is the mass of `r.mass_type`; `r_c` is 1 at the c-th translational DOF
of every node, restrained ones included (the exact rigid-body ground translation), so
`Γ = φ_fᵀ (M_ff r_f + M_fr r_r)` counts the mass coupled to the supports.

ENGINEERING JUDGMENT (user decision, 15 Dec 2026): Γ = φᵀMr is the usual definition,
but it is not in the corpus, and ASCE 7-22 §12.9.1 does not say which mass the 90 % is
measured against. Under a consistent mass, members next to a support couple
free DOFs to restrained ones (`M_fr ≠ 0`), so `total` differs from the hand-summed free
mass `r_fᵀ M_ff r_f` by `2 r_fᵀ M_fr r_r + (M_fr r_r)ᵀ M_ff⁻¹ (M_fr r_r)`: the shape
functions of those members give part of their mass to the free nodes. The translational
coupling terms of a consistent frame mass are positive, so `total` lies above the free
mass (and, in the tested columns, below the structure's mass: 305 kg against 300 kg
free and 314 kg in all, for a 0.3 m bottom member). Under a lumped (diagonal) mass
`M_fr = 0`, and `total` equals the free mass exactly. Hand check (`test_eigen_sensitivities.jl`): a one-element lumped
cantilever has `total = ρAL/2` along each axis.

Throws `ArgumentError` when the shapes are not mass-orthonormal or not eigenpairs of the
model as it is now (a result from another model state), or `M_ff` is not positive definite.
"""
function modal_participation(model::Model, r::ModalResult)
    M, B, F, red = _participation_state(model, r, "modal_participation")
    fr = model._freeDOFs                             # φ is zero on the supports
    Γ = transpose(r.mode_shapes[fr, :]) * B[fr, :]
    Br = _reduce(red, B)
    total = vec(sum(Br .* (F \ Br); dims = 1))
    return (; gamma = Γ, mass = Γ .^ 2, total = total)
end

"""The ground-translation influence vectors (nDOFs × 3), 1 at each node's c-th DOF."""
function _ground_influence(model::Model)
    Rg = zeros(model.nDOFs, 3)
    for n in model.nodes, c in 1:3
        Rg[n.globalID[c], c] = 1.0
    end
    return Rg
end

"""Checks of a participation call; returns the mass, `B = M·r` (nDOFs × 3), the
Cholesky factor of the reduced `M_ff` and the reduction (`_eigen_reduction`)."""
function _participation_state(model::Model, r::ModalResult, who::String)
    model._processed || throw(ArgumentError("$who: process! the model and run modal_analysis first."))
    _check_synced(model._log, _VALUES, who)   # the mass holds the inputs (0060 §2.7)
    size(r.mode_shapes) == (model.nDOFs, length(r.omegas)) || throw(DimensionMismatch(
        "$who: the result's mode shapes are $(size(r.mode_shapes)); the model has $(model.nDOFs) DOFs."))
    M = assemble_mass_matrix(model; type = r.mass_type)
    _check_m_orthonormal(r.mode_shapes, M, 1:length(r.omegas), who)
    red = _eigen_reduction(model)                   # through the links (0061 §3.1)
    Kf = _reduce_pencil(red, model.S); Mf = _reduce_pencil(red, M)   # a stiffness edit leaves M unchanged (0060 critic)
    nK = opnorm(Kf, 1); nM = opnorm(Mf, 1)
    for i in 1:length(r.omegas)
        _check_eigenpair(Kf, Mf, nK, nM, r.omegas[i]^2, r.mode_shapes[red.dofs, i], who, "mode", i)
    end
    F = cholesky(Symmetric(Matrix(Mf)); check = false)
    issuccess(F) || throw(ArgumentError(
        "$who: the free-DOF mass M_ff is not positive definite (a DOF without mass)."))
    return M, M * _ground_influence(model), F, red
end
