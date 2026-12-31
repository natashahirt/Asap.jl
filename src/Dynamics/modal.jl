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
    # The bang form's refusal text, which this call has always given (a test pins it).
    model._processed || throw(ArgumentError(
        "assemble_mass_matrix!: the model was never processed; call process!(model) first."))
    _check_synced(model._log, _VALUES, "assemble_mass_matrix")   # 0060 §2.7
    # Coordinate lists, then one `sparse`: bitwise `assemble_mass_matrix!` into `spzeros`
    # (the `+=` order kept, zeros skipped; see `_push_element_Kg!`), without the sparse
    # insertion per entry.
    I, J, V = _kg_contributions(144 * length(model.frame_elements) + 324 * length(model.shell_elements))
    _push_masses!(I, J, V, model.frame_elements, type)
    _push_masses!(I, J, V, model.shell_elements, type)
    return sparse(I, J, V, model.nDOFs, model.nDOFs)
end

"""Each element's `global_mass` pushed into the triplets (function barrier: one loop per
element type)."""
function _push_masses!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64},
                       elements::AbstractVector{E}, type::MassMatrixType) where {E}
    for element in elements
        _push_element_Kg!(I, J, V, element.globalID, global_mass(element; type = type))
    end
    return nothing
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
the cluster of the last mode (relative gap `_EIG_CLUSTER_RTOL`, `_certified_lowest`): when
`count == length(omegas)` the last mode's upper neighbour is more than that gap away.
`bound = Inf` when every mode of the pencil is in the result.

Accuracy (critic A-1 on 0066): 1/(16ε) ≈ 2.8e14 is the solve's count threshold, not an
accuracy threshold. A mode it returns has relative error in ω² of order ε·ω²ᵢ/ω²₁, which grows
with the spread of the spectrum (2.5e-4 measured at ω²ᵢ/ω²₁ = 8.4e13); asking for modes past
the threshold throws `:nonconvergence` with reason `:unresolved`.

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

The solve is sparse and certified (proposal 0066): Krylov–Schur on the stiffness factor,
and an inertia count of `K − bound·M` (SPRAL SSIDS) that proves `count` eigenvalues lie below
`bound` (the result's certificate). A lumped mass with massless DOFs (zero rotary inertia)
is accepted: the pencil then has r finite eigenvalues, r the number of reduced DOFs with
mass.

Throws `ArgumentError` unless `1 ≤ n_modes ≤ r` (r the free DOFs, less the massless ones),
an [`AsapAnalysisError`](@ref) of kind `:mechanism` when the free stiffness is singular
(the factor names the DOFs; its relative pivot test decides a mechanism, not the size of
ω²: 0066 §2.7), or a mode carries no mass, and of kind `:nonconvergence` when the solve cannot
certify its result. It never returns fewer or other modes than asked (register F-2).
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
    
    # The factor of the reduced stiffness (through the links; a mechanism throws, naming the
    # DOFs) and the reduced mass. Massless DOFs are the exactly-zero rows of M_r.
    f = factor_stiffness(model)
    K_r = _reduce_pencil(red, model.S)
    M_full = assemble_mass_matrix(model; type = mass_type)
    M_r = _reduce_pencil(red, M_full)
    massless = _massless_dofs(M_r)
    r_mass = n_free - length(massless)
    n_modes <= r_mass || throw(ArgumentError(
        "modal_analysis: n_modes = $n_modes, but only $r_mass of the $n_free free DOFs carry " *
        "mass (massless: global DOFs $(red.dofs[massless])), so the model has $r_mass modes; " *
        "ask for 1 to $r_mass."))

    # The certified solve (0066 §2.2): the n_modes lowest ω², certificate (bound, cnt).
    eigvals, Φ_r, bound, cnt = _certified_lowest(f._F, K_r, M_r, n_modes, Inf, r_mass,
                                                 "modal_analysis")

    # F-2, a mechanism, is decided by the stiffness factor above, not by the size of ω²
    # (0066 §2.7): `factor_stiffness` throws `:mechanism` unless every Cholesky pivot d of
    # K_r has d² ≥ PIVOT_RTOL·K_pp, a test free of the model's units and scale. With K_r
    # positive definite and M_r ⪰ 0, every mode that carries mass has
    # ω² = φᵀK_rφ / φᵀM_rφ > 0, however small (a soft, heavy model: seed 20261285783708,
    # ω² = 7e-17 rad²/s²). A computed ω² ≤ 0 would contradict the certified factor: throw.
    all(>(0), eigvals) || throw(AsapAnalysisError(:nonconvergence, "modal_analysis: ω² = " *
        "$(eigvals[1]) ≤ 0 although the stiffness factor is positive definite; the eigen " *
        "solve failed (0066 §2.7).", _eig_data(:nonpositive, count(>(0), eigvals), cnt, bound)))
    omegas = sqrt.(eigvals)                # Angular frequencies [rad/s]

    # Expand the mode shapes to the full DOF vector
    mode_shapes_full = _expand(red, Φ_r, model.nDOFs)   # φ = T φ_r
    
    # Normalize mode shapes (mass normalization: φᵀMφ = 1)
    for i in 1:n_modes
        φ = mode_shapes_full[:, i]
        # relative (0066 §2.7 D5): φᵀMφ against the size of its own terms, |φ|ᵀ|M||φ|, so a
        # stiff, light model's φᵀMφ = 1/ω² (K-orthonormal φ) is not taken for no mass. Each
        # term M_ij φ_i φ_j has the same units, so the test is unit-invariant (‖φ‖² would add
        # m² to rad²). A mode of finite ω² has φᵀMφ = φᵀKφ/ω² > 0 exactly, so this is a
        # backstop; for a lumped M, |φ|ᵀ|M||φ| = φᵀMφ and it rejects only zero.
        mass2 = φ' * M_full * φ
        terms = abs.(φ)' * abs.(M_full) * abs.(φ)
        mass2 > _EIG_GHOST * terms || throw(AsapAnalysisError(:mechanism,
            "modal_analysis: mode $i has φᵀMφ = $mass2, at or below $(_EIG_GHOST) of its terms' " *
            "size $terms: it carries no mass and cannot be mass-normalised (F-2).",
            (dofs = Int[], nodes = Int[], local_dofs = Int[])))
        mass_norm = sqrt(mass2)
        mode_shapes_full[:, i] ./= mass_norm
    end
    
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
model as it is now (a result from another model state), or the reduced mass on its DOFs with
mass is not positive definite. Massless DOFs (a lumped mass without rotary inertia) are
accepted: the total is `bᵀ M_r⁺ b` (proposal 0066 §5.2).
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

"""Checks of a participation call; returns the mass, `B = M·r` (nDOFs × 3), the solve with
the reduced mass (`_MassSolve`) and the reduction (`_eigen_reduction`)."""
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
    B = M * _ground_influence(model)
    return M, B, _MassSolve(Mf, _reduce(red, B), who), red
end

"""
    _MassSolve(M_r, B_r, who)

`S \\ X`: a solution `C` of `M_r C = X` for a positive semi-definite reduced mass `M_r` whose
singular part is its massless DOFs (exactly-zero rows; 0066 §5.2): zero there, the sparse
Cholesky solve on the rest. `X` must be zero on the massless rows, as `B_r = TᵀMr` is (a zero
diagonal entry of the PSD `TᵀMT` makes its row of `TᵀM` zero), so `XᵀC = XᵀM_r⁺X`: the
all-modes total. Throws when the massive block is not positive definite or its Cholesky
pivot ratio is below ε/`_EIG_RESULT_RTOL` (interim guards, 0066 §5.2; critic B2).
"""
struct _MassSolve{TF}
    massless::Vector{Int}
    keep::Vector{Int}
    F::TF
end
function _MassSolve(Mf::SparseMatrixCSC{Float64, Int}, Br::AbstractMatrix{Float64}, who::String)
    massless = _massless_dofs(Mf)
    keep = setdiff(1:size(Mf, 1), massless)
    all(iszero, view(Br, massless, :)) || throw(ArgumentError(
        "$who: the ground-motion load is nonzero on a massless DOF, which a positive " *
        "semi-definite mass excludes; the mass matrix is not positive semi-definite."))
    F = cholesky(Symmetric(Mf[keep, keep]); check = false)
    issuccess(F) || throw(ArgumentError(
        "$who: the reduced mass on its $(length(keep)) DOFs with mass is not positive " *
        "definite (only exactly massless DOFs are supported, 0066 §5.2)."))
    # a factor that succeeds with a tiny pivot gives an inaccurate total with no error
    # (critic B2): the pivot ratio bounds the accuracy, about ε/ratio, by the result rtol
    d = diag(sparse(F.L)) .^ 2
    ratio = minimum(d; init = Inf) / maximum(d; init = 0.0)
    ratio >= eps() / _EIG_RESULT_RTOL || throw(ArgumentError(
        "$who: the reduced mass on its DOFs with mass is nearly singular (Cholesky pivot " *
        "ratio $ratio < ε/$(_EIG_RESULT_RTOL)): the all-modes participation total would be " *
        "inaccurate. Only exactly massless DOFs are supported (0066 §5.2); give the nearly " *
        "massless DOFs zero mass or a real mass."))
    return _MassSolve(massless, keep, F)
end
function Base.:\(s::_MassSolve, X::AbstractMatrix{Float64})
    C = zeros(size(X))
    C[s.keep, :] = s.F \ X[s.keep, :]
    return C
end

"""Indices of the exactly-zero rows (= columns) of the symmetric sparse `M`: its massless
DOFs."""
_massless_dofs(M::SparseMatrixCSC{Float64, Int}) =
    Int[j for j in axes(M, 2) if all(iszero, view(nonzeros(M), nzrange(M, j)))]
