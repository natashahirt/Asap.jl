#=
Eigenvalue sensitivities: modes and linear buckling (register A-14)
===================================================================

Design: docs/a14_derivatives.md. Built on sensitivity.jl (`ParameterSeed`, the dual
element kernels `_dK_element`, `_dF_load`, `displacement_tangent`).

Modes, K φ = λ M φ with φᵀ M φ = 1 (λ = ω²):

    dλ/dp = φᵀ (dK − λ dM) φ

Buckling, K(λ) φ = (K + Σ_e ΔK_e(λN⁰_e)) φ = 0 as `solve_buckling!` solves it (proposal
0062 §4, N⁰ the first-order axial forces, tension positive); premultiplying the derivative
by φᵀ (K(λ) symmetric) gives, for a simple root and any normalisation of φ (0062 §5.3),

    dλ/dp = −φᵀ (dK + Σ_e d[ΔK_e(λN⁰_e)]) φ / (φᵀ K′(λ) φ)

where d[ΔK_e(λN⁰_e)] includes the change of every element's axial force N⁰ (the most
compressive end of −[R (K_e u_e + Q_e)]) with p: through L, R and K_e directly, through
Q_e (load seeds), and through u (du/dp = `displacement_tangent`, the one tangent solve).

Mode shapes (`mode_shape_tangent`, area F), Nelson's method: with dλ as above,

    (K − λM) v = −(dK − λ dM − dλ M) φ,   v_k = 0 at k = argmax |φ_k|,
    dφ = v + c φ,   c = −φᵀ M v − ½ φᵀ dM φ   (keeps φᵀ M φ = 1)

(R. B. Nelson, "Simplified calculation of eigenvector derivatives", AIAA J. 14(9), 1976).
Removing row and column k leaves (K − λM) nonsingular for a simple λ.

Both are derivatives of a simple eigenvalue. A mode whose eigenvalue is within
`_EIG_CLUSTER_RTOL` of a neighbour has none (the eigenvalue branches cross or coincide),
and asking for one throws an `ArgumentError` naming the modes.

References: R. L. Fox and M. P. Kapoor, "Rates of change of eigenvalues and
eigenvectors", AIAA J. 6(12), 1968; Haftka & Gürdal, "Elements of Structural
Optimization", 3rd ed., §7.3 (eigenvalue sensitivities, repeated eigenvalues).
=#

using LinearAlgebra: dot, norm, opnorm

"""Relative gap below which two adjacent eigenvalues are one cluster: |λᵢ₊₁ − λᵢ| ≤
1e-6·max(|λᵢ|, |λᵢ₊₁|), chained. ENGINEERING JUDGMENT (docs/a14_derivatives.md):
round-off splits an exactly repeated pair by about 1e-13 to 1e-10 relative (measured on
a square-section column: 1.1e-11, 2.0e-13, 5.7e-14), far below it; above it the
eigenvector mixing from the eigensolver (≈ eps·‖K‖/gap) is below about 1e-9, so a simple
derivative is accurate; below it a single eigenvalue's derivative holds only for steps
that move λ by less than about 1e-6 relative, smaller than any design or finite-difference
step, so it would mislead."""
const _EIG_CLUSTER_RTOL = 1e-6

"""Largest normwise backward error ‖(A − λB)φ‖ / ((‖A‖₁ + |λ|‖B‖₁)‖φ‖) on the free DOFs
accepted for an eigen-result passed to a derivative, and largest |φᵢᵀMφⱼ − δᵢⱼ| for modal
shapes. ENGINEERING JUDGMENT: a fresh result has a backward error of about 1e-16 (measured
on the test column: modal ≤ 2.2e-16, buckling ≤ 1.3e-17) and M-orthonormality to about
1e-15; a result from a model changed since, by more than about 1e-8 relative in a part
that the mode engages, fails."""
const _EIG_RESULT_RTOL = 1e-8

_eig_close(a, b) = abs(b - a) <= _EIG_CLUSTER_RTOL * max(abs(a), abs(b))

"""The range of the cluster that contains eigenvalue `i` of the sorted `λ[1:n]`. Throws
when it reaches the last computed eigenvalue and the result is not `complete` (the upper
neighbour is unknown)."""
function _eig_cluster(λ::AbstractVector{Float64}, i::Int, n::Int, complete::Bool,
                      who::String, what::String)
    lo = i
    while lo > 1 && _eig_close(λ[lo - 1], λ[lo])
        lo -= 1
    end
    hi = i
    while hi < n && _eig_close(λ[hi], λ[hi + 1])
        hi += 1
    end
    (hi == n && !complete) && throw(ArgumentError(
        "$who: $what $i reaches the last $what of the result ($n), whose upper neighbour " *
        "was not computed, so whether it is part of a repeated cluster cannot be checked. " *
        "Request at least one more $what."))
    return lo:hi
end

"""Throw unless eigenvalue `i` is simple (its cluster is itself)."""
function _check_simple(λ, i::Int, n::Int, complete::Bool, who::String, what::String)
    c = _eig_cluster(λ, i, n, complete, who, what)
    length(c) == 1 && return nothing
    throw(ArgumentError(
        "$who: $what $i is in a cluster of repeated or nearly repeated eigenvalues, " *
        "$(what)s $(first(c))–$(last(c)) (values $(λ[c]), relative gaps " *
        "$(diff(λ[c]) ./ λ[c][2:end]); a cluster is a relative gap ≤ $(_EIG_CLUSTER_RTOL)). " *
        "A single eigenvalue in a cluster has no derivative."))
end

"""Throw unless `modes` are valid indices into a result with `n` modes."""
function _check_mode_indices(modes, n::Int, who::String, what::String)
    n >= 1 || throw(ArgumentError("$who: the result has no $(what)s."))
    for i in modes
        1 <= i <= n || throw(ArgumentError("$who: $what $i is not in the result (1 to $n)."))
    end
    allunique(modes) || throw(ArgumentError("$who: a $what is listed more than once."))
    return nothing
end

"""Normwise backward error check of the eigenpair (λ, φ) of (A − λB)φ = 0 on the free
DOFs (`Af`, `Bf` restricted, their 1-norms `nA`, `nB`)."""
function _check_eigenpair(Af, Bf, nA, nB, λ::Float64, φ::AbstractVector{Float64},
                          who::String, what::String, i::Int)
    r = Af * φ .- λ .* (Bf * φ)
    η = norm(r) / ((nA + abs(λ) * nB) * norm(φ))
    η <= _EIG_RESULT_RTOL || throw(ArgumentError(
        "$who: $what $i of the result is not an eigenpair of the model as it is now " *
        "(backward error $η > $(_EIG_RESULT_RTOL)): the model changed after the analysis. " *
        "Re-process and re-run the analysis."))
    return nothing
end

"""Seeds of an eigenvalue derivative of the free vibration: no loads, no floor factor."""
function _check_modal_seed(s::ParameterSeed, who::String)
    isempty(s.loads) || throw(ArgumentError(
        "$who: a load seed; natural frequencies do not depend on the loads."))
    s.factor == 0 || throw(ArgumentError(
        "$who: `factor` (the floor membrane factor α) applies to condense_floor_tangent only."))
    return nothing
end

# -----------------------------------------------------------------------------
# dM_e/dp
# -----------------------------------------------------------------------------

"""
    _dM_element(el, idx, type) -> Matrix{Float64}

dM_e/dp of an element's global mass (formulation `type`), from one dual evaluation of the
generic mass kernel (`_frame_M_global`, `_shell_M_global`) at its dual end positions,
section and density (frames: A, Iz, Iy, J, ρ; shells: the section's m, I and S). E, G, Ay, Az do not
enter the mass; a `Spring` has none.
"""
function _dM_element(el::Element, idx::_SeedIndex, type::MassMatrixType)
    dpr = get(idx.frames, el, ntuple(_ -> 0.0, 9))
    pr = _frame_section_props(el)
    Xs, Xe = _frame_dual_ends(el, idx)
    Md = _frame_M_global(el, Xs, Xe, _tangent_number(pr[3], dpr[3]), _tangent_number(pr[4], dpr[4]),
                         _tangent_number(pr[5], dpr[5]), _tangent_number(pr[6], dpr[6]), type,
                         _tangent_number(el.section.ρ, dpr[9]))
    return _tangent_part.(Md)
end

function _dM_element(el::ShellTri3, idx::_SeedIndex, type::MassMatrixType)
    ds = get(idx.shells, el, _ZERO_SHELL_SEED)
    Md = _shell_M_global(el, _shell_dual_coords(el, idx), type, _tangent_number(el.section.m, ds.m),
                         _tangent_number(el.section.I, ds.I), _tangent_number(el.section.S, ds.S))
    return _tangent_part.(Md)
end

_dM_element(::Spring, ::_SeedIndex, ::MassMatrixType) = zeros(6, 6)

_dM_element(el::AbstractElement, ::_SeedIndex, ::MassMatrixType) = throw(ArgumentError(
    "modal sensitivity: the parameter moves a $(typeof(el)) (id :$(el.id)); mass " *
    "derivatives are implemented for Element and ShellTri3 only."))

# -----------------------------------------------------------------------------
# Modes
# -----------------------------------------------------------------------------

"""Checks of a modal derivative call; returns λ = ω² and the assembled mass."""
function _modal_state(model, r::ModalResult, modes, who::String)
    _require_tangent_backend()
    model.processed || throw(ArgumentError("$who: process! the model and run modal_analysis first."))
    _check_springs_assembled(model)                   # Kf below is read from S
    size(r.mode_shapes) == (model.nDOFs, r.n_modes) || throw(DimensionMismatch(
        "$who: the result's mode shapes are $(size(r.mode_shapes)); the model has " *
        "$(model.nDOFs) DOFs and the result $(r.n_modes) modes."))
    _check_mode_indices(modes, r.n_modes, who, "mode")
    λ = r.omegas .^ 2
    M = assemble_mass_matrix(model; type = r.mass_type)
    fr = model.freeDOFs
    Kf = model.S[fr, fr]; Mf = M[fr, fr]
    nK = opnorm(Kf, 1); nM = opnorm(Mf, 1)
    for i in modes
        _check_eigenpair(Kf, Mf, nK, nM, λ[i], r.mode_shapes[fr, i], who, "mode", i)
    end
    return λ, M
end

"""Throw unless the modes `modes` are M-orthonormal (|φᵢᵀMφⱼ − δᵢⱼ| ≤ `_EIG_RESULT_RTOL`)."""
function _check_m_orthonormal(Φ::AbstractMatrix{Float64}, M, modes, who::String)
    G = Φ[:, modes]' * (M * Φ[:, modes])
    for a in axes(G, 1), b in axes(G, 2)
        abs(G[a, b] - (a == b)) <= _EIG_RESULT_RTOL || throw(ArgumentError(
            "$who: the mode shapes $(modes[a]) and $(modes[b]) are not mass-orthonormal " *
            "(φᵀMφ = $(G[a, b])); the derivative formula needs φᵀMφ = I."))
    end
    return nothing
end

_modal_complete(model, r::ModalResult) = r.n_modes == length(model.freeDOFs)

"""
    modal_tangent(model, r::ModalResult, modes::AbstractVector{<:Integer},
                  seeds::AbstractVector{ParameterSeed}) -> Matrix{Float64}

Derivatives dλᵢ/dp_j of the eigenvalues λᵢ = ωᵢ² (rad²/s²) of the modes `modes` of a
`Model`, for the result `r = modal_analysis(model; mass_type)` (its mass
type is used): entry (a, j) is

    dλ/dp_j = φᵀ (dK/dp_j − λ dM/dp_j) φ,      φ = r.mode_shapes[:, modes[a]],

per unit of p_j. (dω/dp = (dλ/dp)/(2ω).) dK/dp and dM/dp are summed over the elements
seed j touches, each from one dual evaluation of its stiffness and mass kernels. Seeds:
node coordinates (K and M), frame E, G, Ay, Az (K), A, Iz, Iy, J (K and M) and ρ (M),
shell section A, B, D, As (K) and m, I (M), spring stiffness (K). Requires
`using ForwardDiff`.

Throws an `ArgumentError` for:
- a mode in a cluster of repeated or nearly repeated eigenvalues (relative gap ≤
  `_EIG_CLUSTER_RTOL`), naming the cluster; the last mode of `r` (its upper neighbour is
  unknown: request one more mode), unless `r` holds every mode of the model;
- a result that is not an eigenpair of the model now (backward error >
  `_EIG_RESULT_RTOL`) or whose shapes are not mass-orthonormal; a touched element whose
  stored stiffness differs from its current geometry and properties;
- load seeds, `factor`, seeds on objects not in the model, and elements without generic
  kernels.
"""
function modal_tangent(model::Model, r::ModalResult,
                       modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "modal_tangent"
    λ, M = _modal_state(model, r, modes, who)
    complete = _modal_complete(model, r)
    for i in modes
        _check_simple(λ, Int(i), r.n_modes, complete, who, "mode")
    end
    _check_m_orthonormal(r.mode_shapes, M, modes, who)
    return _modal_terms(model, r, λ, modes, seeds, who)
end

"""Entry (a, j): φᵢᵀ (dK/dp_j − λᵢ dM/dp_j) φᵢ for i = modes[a], each mode with its own
λᵢ, over the elements seed j touches (after the caller's checks)."""
function _modal_terms(model, r::ModalResult, λ::Vector{Float64}, modes, seeds, who::String)
    Φ = r.mode_shapes
    ctx = _SensContext(model.nodes, _sens_elements(model))
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    out = zeros(length(modes), length(seeds))
    for (j, s) in enumerate(seeds)
        _check_modal_seed(s, who)
        idx = _SeedIndex(s)
        for k in _touched_elements(ctx, s, "model")
            _modal_element_terms!(out, j, ctx.elems[k], idx, buf, r.mass_type, Φ, λ, modes)
        end
    end
    return out
end

"""One element's φᵢᵀ(dK_e − λᵢ dM_e)φᵢ added to column `j` of `out` (a function barrier:
the element type is resolved once per element)."""
function _modal_element_terms!(out::Matrix{Float64}, j::Int, el::AbstractElement, idx::_SeedIndex,
                               buf::_FrameKBuffers, type::MassMatrixType, Φ::Matrix{Float64},
                               λ::Vector{Float64}, modes)
    gid = el.globalID
    dK = Matrix{Float64}(_tangent_part.(_dK_element(el, idx, buf)))
    dM = _dM_element(el, idx, type)::Matrix{Float64}
    for (a, i) in enumerate(modes)
        φe = view(Φ, gid, i)
        out[a, j] += dot(φe, dK, φe) - λ[i] * dot(φe, dM, φe)
    end
    return nothing
end

"""
    modal_cluster_tangent(model, r::ModalResult, modes::UnitRange{Int},
                          seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}

Derivative of the sum of the eigenvalues λᵢ = ωᵢ² (rad²/s²) of the modes `modes`, entry j

    d(Σᵢ λᵢ)/dp_j = Σᵢ φᵢᵀ (dK/dp_j − λᵢ dM/dp_j) φᵢ = tr(Φᵀ dK Φ − Λ Φᵀ dM Φ),

with Φ the M-orthonormal shapes of the modes and Λ = diag(λᵢ), each mode with its own λᵢ
(user decision, 6 Dec 2026; for an exactly repeated cluster λᵢ = λ̄ and this is
tr(Φᵀ(dK − λ̄ dM)Φ)). The sum over a whole cluster is differentiable where the individual
eigenvalues are not (they coincide or cross), and it does not depend on which orthonormal
basis of the cluster the eigensolver returned. `modes` must be a union of whole clusters:
its first and last modes must be separated from their outer neighbours by more than
`_EIG_CLUSTER_RTOL`, and it may not end on the last mode of `r` (unless `r` holds every
mode). Inside, the modes may be repeated or distinct. Same inputs, seeds, checks and
errors as [`modal_tangent`](@ref) otherwise.
"""
function modal_cluster_tangent(model::Model, r::ModalResult,
                               modes::UnitRange{Int}, seeds::AbstractVector{ParameterSeed})
    who = "modal_cluster_tangent"
    isempty(modes) && throw(ArgumentError("$who: the mode range is empty."))
    λ, M = _modal_state(model, r, modes, who)
    complete = _modal_complete(model, r)
    lo = first(_eig_cluster(λ, first(modes), r.n_modes, complete, who, "mode"))
    hi = last(_eig_cluster(λ, last(modes), r.n_modes, complete, who, "mode"))
    (lo == first(modes) && hi == last(modes)) || throw(ArgumentError(
        "$who: modes $(first(modes))–$(last(modes)) split a cluster of repeated or nearly " *
        "repeated eigenvalues (the cluster spans modes $(lo)–$(hi); a cluster is a relative gap " *
        "≤ $(_EIG_CLUSTER_RTOL)). Give whole clusters."))
    _check_m_orthonormal(r.mode_shapes, M, modes, who)
    return vec(sum(_modal_terms(model, r, λ, modes, seeds, who); dims = 1))
end

"""
    mode_shape_tangent(model, r::ModalResult, modes::AbstractVector{<:Integer},
                       seeds::AbstractVector{ParameterSeed}) -> Array{Float64, 3}

Derivatives dφᵢ/dp_j of the mass-normalised mode shapes of `r`, `model.nDOFs ×
length(modes) × length(seeds)` (zero on restrained DOFs), by Nelson's method (see the
file header): each mode's `K − λM` with its largest-|φ| row and column removed is
factored once and reused for every seed; per seed, `dK·φ`, `dM·φ` and dλ come from one
pass over the elements it touches. The derivative keeps the sign of `r`'s φ and its mass
normalisation (2φᵀM dφ + φᵀ dM φ = 0). Seeds, requirements and errors as
[`modal_tangent`](@ref) (simple modes only; not the last mode of an incomplete result).
"""
function mode_shape_tangent(model::Model, r::ModalResult,
                            modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "mode_shape_tangent"
    λ, M = _modal_state(model, r, modes, who)
    complete = _modal_complete(model, r)
    for i in modes
        _check_simple(λ, Int(i), r.n_modes, complete, who, "mode")
    end
    _check_m_orthonormal(r.mode_shapes, M, modes, who)
    Φ = r.mode_shapes
    fr = model.freeDOFs
    Kf = model.S[fr, fr]; Mf = M[fr, fr]
    nm, ns = length(modes), length(seeds)
    MΦ = M * Φ[:, modes]
    # Per mode: k = argmax |φ| on the free DOFs, and the factor of (K − λM) without it.
    ks = Int[argmax(abs.(view(Φ, fr, i))) for i in modes]
    keeps = [deleteat!(collect(1:length(fr)), k) for k in ks]
    Fs = [lu((Kf .- λ[i] .* Mf)[keeps[a], keeps[a]]) for (a, i) in enumerate(modes)]
    ctx = _SensContext(model.nodes, _sens_elements(model))
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    dKΦ = zeros(model.nDOFs, nm); dMΦ = zeros(model.nDOFs, nm)
    out = zeros(model.nDOFs, nm, ns)
    for (j, s) in enumerate(seeds)
        _check_modal_seed(s, who)
        idx = _SeedIndex(s)
        fill!(dKΦ, 0.0); fill!(dMΦ, 0.0)
        for k in _touched_elements(ctx, s, "model")
            _modal_element_products!(dKΦ, dMΦ, ctx.elems[k], idx, buf, r.mass_type, Φ, modes)
        end
        for (a, i) in enumerate(modes)
            φ = view(Φ, :, i)
            dλ = dot(φ, view(dKΦ, :, a)) - λ[i] * dot(φ, view(dMΦ, :, a))
            rhs = (λ[i] .* view(dMΦ, fr, a)) .- view(dKΦ, fr, a) .+ dλ .* view(MΦ, fr, a)
            v = zeros(model.nDOFs)
            v[fr[keeps[a]]] = Fs[a] \ rhs[keeps[a]]
            c = -dot(view(MΦ, :, a), v) - 0.5 * dot(φ, view(dMΦ, :, a))
            @views out[:, a, j] .= v .+ c .* φ
        end
    end
    return out
end

"""
    modal_participation_tangent(model, r::ModalResult, modes, seeds) -> (; gamma, mass, total)

Derivatives of [`modal_participation`](@ref): `gamma[a, c, j] = dΓᵢ/dp_j` and
`mass[a, c, j] = 2Γᵢ dΓᵢ/dp_j` for i = `modes[a]` and ground direction c (X, Y, Z), and
`total[c, j]` the derivative of the all-modes total. With B = M r,

    dΓᵢ = dφᵢᵀ B + φᵢᵀ dM r,     d total = 2 yᵀ (dM r)_f − yᵀ dM_ff y,   y = M_ff⁻¹ B_f,

dφᵢ from [`mode_shape_tangent`](@ref) (whose checks and seeds apply) and `dM r`, `yᵀdM y`
from one pass over the elements each seed touches. dΓ keeps the sign of `r`'s φ.
"""
function modal_participation_tangent(model::Model, r::ModalResult,
                                     modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "modal_participation_tangent"
    dΦ = mode_shape_tangent(model, r, modes, seeds)
    _, B, F = _participation_state(model, r, who)
    fr = model.freeDOFs
    Rg = _ground_influence(model)
    Y = zeros(model.nDOFs, 3)
    Y[fr, :] = F \ B[fr, :]
    Γ = transpose(r.mode_shapes[:, modes]) * B
    nm, ns = length(modes), length(seeds)
    dΓ = zeros(nm, 3, ns); dtot = zeros(3, ns)
    ctx = _SensContext(model.nodes, _sens_elements(model))
    dMR = zeros(model.nDOFs, 3)
    for (j, s) in enumerate(seeds)
        idx = _SeedIndex(s)
        fill!(dMR, 0.0)
        for k in _touched_elements(ctx, s, "model")
            el = ctx.elems[k]; gid = el.globalID
            dM = _dM_element(el, idx, r.mass_type)::Matrix{Float64}
            @views dMR[gid, :] .+= dM * Rg[gid, :]
            for c in 1:3
                @views dtot[c, j] -= dot(Y[gid, c], dM, Y[gid, c])
            end
        end
        for c in 1:3
            dtot[c, j] += 2 * dot(view(Y, :, c), view(dMR, :, c))
            for (a, i) in enumerate(modes)
                dΓ[a, c, j] = dot(view(dΦ, :, a, j), view(B, :, c)) + dot(view(r.mode_shapes, :, i), view(dMR, :, c))
            end
        end
    end
    return (; gamma = dΓ, mass = 2 .* Γ .* dΓ, total = dtot)
end

"""One element's dK_e·φᵢ and dM_e·φᵢ added to columns `a` of `dKΦ`, `dMΦ` (function barrier)."""
function _modal_element_products!(dKΦ::Matrix{Float64}, dMΦ::Matrix{Float64}, el::AbstractElement,
                                  idx::_SeedIndex, buf::_FrameKBuffers, type::MassMatrixType,
                                  Φ::Matrix{Float64}, modes)
    gid = el.globalID
    dK = Matrix{Float64}(_tangent_part.(_dK_element(el, idx, buf)))
    dM = _dM_element(el, idx, type)::Matrix{Float64}
    for (a, i) in enumerate(modes)
        φe = view(Φ, gid, i)
        @views dKΦ[gid, a] .+= dK * φe
        @views dMΦ[gid, a] .+= dM * φe
    end
    return nothing
end

# -----------------------------------------------------------------------------
# Buckling
# -----------------------------------------------------------------------------

"""φᵢᵀ dK_e φᵢ of one element added to `num` (function barrier)."""
function _buckling_dK_terms!(num::Vector{Float64}, el::AbstractElement, idx::_SeedIndex,
                             buf::_FrameKBuffers, Φ::Matrix{Float64}, modes)
    dK = Matrix{Float64}(_tangent_part.(_dK_element(el, idx, buf)))
    for (a, i) in enumerate(modes)
        φe = view(Φ, el.globalID, i)
        num[a] += dot(φe, dK, φe)
    end
    return nothing
end

"""φᵢᵀ d[ΔK_e(λᵢN⁰_e)]/dp φᵢ of one frame element added to `num` (0062 §5.3): the exact
stiffness change at λᵢ times the dual axial force N⁰, N⁰ dual through R, K_e, Q_e (`dQe`)
and u_e + du_e·ε, the section and geometry dual (function barrier)."""
function _buckling_dKg_terms!(num::Vector{Float64}, el::Element, idx::_SeedIndex,
                              buf::_FrameKBuffers, u::Vector{Float64}, du::AbstractVector{Float64},
                              dQe::Union{Nothing, Vector{Float64}}, Φ::Matrix{Float64},
                              λ::Vector{Float64}, modes)
    gid = el.globalID
    ue = [_tangent_number(u[g], du[g]) for g in gid]
    N = _dual_axial_force(el, idx, ue, dQe, buf)
    Xs, Xe = _frame_dual_ends(el, idx)
    P = _frame_dual_props(el, idx)
    for (a, i) in enumerate(modes)
        dΔK = Matrix{Float64}(_tangent_part.(_frame_Kg_global(el, Xs, Xe, λ[i] * N, P...)))
        φe = view(Φ, gid, i)
        num[a] += dot(φe, dΔK, φe)
    end
    return nothing
end

"""Buckling and P-Δ derivatives: frame `Element`s only (the shell geometric stiffness has
no generic kernel)."""
function _check_frames_only(model::Model, who::String)
    isempty(model.shell_elements) || throw(ArgumentError(
        "$who: the model has shell elements. The shell geometric stiffness (from membrane " *
        "resultants, ShellInternalForces) has no generic kernel, so its derivative is not " *
        "implemented; frame-only models are supported."))
    for el in model.frame_elements
        el isa Element || throw(ArgumentError(
            "$who: frame element (id :$(el.id)) is a $(nameof(typeof(el))); derivatives are " *
            "implemented for Element only."))
    end
    return nothing
end

"""
    _dual_axial_force(el, idx, ue, dQe, buf) -> N

The axial force N = −[R (K_e u_e + Q_e)]₁ of a frame element (N, tension positive; what
`post_process_elements!` stores as `−forces[1]` and the geometric stiffness reads) with R
and K_e dual in the seed `idx` (`_dK_element`, which checks K_e), `ue` its displacements
(plain or dual) and Q_e carrying `dQe` (`nothing`: no load seed moves it). Its value must
match the stored `forces` (they were post-processed from the same u).
"""
function _dual_axial_force(el::Element, idx::_SeedIndex, ue::AbstractVector,
                           dQe::Union{Nothing, Vector{Float64}}, buf::_FrameKBuffers)
    Kd = _dK_element(el, idx, buf)            # buf.K; buf.Rm holds this evaluation's R
    Qd = dQe === nothing ? el.Q : _tangent_number.(el.Q, dQe)
    f = Kd * ue .+ Qd
    N1, N2 = -dot(view(buf.Rm, 1, :), f), dot(view(buf.Rm, 7, :), f)
    N = _tangent_value(N2) < _tangent_value(N1) ? N2 : N1   # most compressive end (0062 Q2)
    Nv = _tangent_value(N)
    uv = _plain_value.(ue)
    scale = norm(el.K) * norm(uv) + norm(el.Q)
    Ns = _element_axial_force(el.forces)
    abs(Nv - Ns) <= _SENS_PRIMAL_RTOL * scale || throw(ArgumentError(
        "sensitivity: the axial force of frame element (id :$(el.id)) from u ($(Nv) N) does " *
        "not match its stored forces ($(Ns) N): u is not the displacement the " *
        "element forces were post-processed from. Pass model.u of the solve."))
    return N
end

_plain_value(x::Float64) = x
_plain_value(x) = _tangent_value(x)

"""
    _dQ_by_element(lidx, s, idx) -> IdDict{Element, Vector{Float64}}

dQ_e/dp of each frame element's fixed-end vector Q_e (global, 12) under seed `s`, from
the element loads the seed moves (`_dF_load`, which reports dF = −dQ with the element).
"""
function _dQ_by_element(lidx::Union{_LoadIndex, Nothing}, s::ParameterSeed, idx::_SeedIndex)
    d = IdDict{Element, Vector{Float64}}()
    lidx === nothing && return d
    for k in _touched_loads(lidx, s)
        load = lidx.loads[k]
        _dF_load(load, idx, get(idx.loads, load, _ZERO_LOAD_SEED)) do _, v, el
            el === nothing || (get!(() -> zeros(12), d, el) .-= v)
        end
    end
    return d
end

"""
    buckling_tangent(model::Model, f::StiffnessFactor, u::Vector{Float64}, r::BucklingResult,
                     modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
        -> Matrix{Float64}

Derivatives dλᵢ/dp_j of the buckling load factors λᵢ = `r.load_factors[modes[a]]` of a
frame-only `Model`, for `r = solve_buckling!(model)`, `u = model.u` (the linear solution
that run left) and `f = factor_stiffness(model)`: entry (a, j) is

    dλ/dp_j = −φᵀ (dK/dp_j + Σ_e d[ΔK_e(λN⁰_e)]/dp_j) φ / (φᵀ K′(λ) φ),

per unit of p_j, for K(λ)φ = (K + Σ_e ΔK_e(λN⁰_e))φ = 0 as `solve_buckling!` solves it,
K′(λ) = Σ_e (∂ΔK_e/∂N)(λN⁰_e) N⁰_e (proposal 0062 §5.3; independent of the normalisation
of φ). d[ΔK_e(λN⁰_e)]/dp sums, over every frame element, one dual evaluation of its exact
stiffness change at λ times the dual axial force N⁰ (the most compressive end of
−[R (K_e u_e + Q_e)]), dual L, R and section, with
u + (du/dp)·ε from `displacement_tangent(model, f, u, seeds)` (its checks and errors
apply) and Q_e moved by the element loads the seed moves. Seeds: node coordinates, frame
section properties and load magnitudes (as `displacement_tangent`). Requires
`using ForwardDiff`.

Throws an `ArgumentError` for a mode in a cluster of nearly repeated load factors or the
last mode of `r` (request one more), a member root (`r.members[i] ≠ 0`: its derivative
comes from the member's scalar condition, not implemented), a result that is not a root of
the model now (backward error of K(λ)φ = 0 > `_EIG_RESULT_RTOL`), element forces not post-processed from `u`, a
model with shell elements or non-`Element` frames, and every error of
`displacement_tangent`.
"""
function buckling_tangent(model::Model, f::StiffnessFactor, u::Vector{Float64}, r::BucklingResult,
                          modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "buckling_tangent"
    _require_tangent_backend()
    model.processed || throw(ArgumentError("$who: process! the model and run solve_buckling! first."))
    _check_frames_only(model, who)
    size(r.mode_shapes) == (model.nDOFs, r.n_modes) || throw(DimensionMismatch(
        "$who: the result's mode shapes are $(size(r.mode_shapes)); the model has " *
        "$(model.nDOFs) DOFs and the result $(r.n_modes) modes."))
    _check_mode_indices(modes, r.n_modes, who, "buckling mode")
    λ = r.load_factors
    for i in modes
        _check_simple(λ, Int(i), r.n_modes, false, who, "buckling mode")
    end
    for i in modes
        r.members[i] == 0 || throw(ArgumentError(
            "$who: buckling mode $i is a member root of frame element $(r.members[i]) (0062 " *
            "§4.2); its derivative (from the member's scalar condition) is not implemented."))
    end
    du = displacement_tangent(model, f, u, seeds)
    prob = _BucklingProblem(model)                          # solve_buckling!'s K(λ)
    fr = model.freeDOFs
    Φ = r.mode_shapes
    den = zeros(length(modes))
    for (a, i) in enumerate(modes)
        Kλ = _buckling_K(prob, λ[i]); Kp = _buckling_K(prob, λ[i]; deriv = true)
        # the root as the pair (0, φ) of the linearisation K(λ) − δK′(λ) at δ = 0
        _check_eigenpair(Kλ, Kp, opnorm(Kλ, 1), opnorm(Kp, 1), 0.0, Φ[fr, i], who, "buckling mode", Int(i))
        den[a] = dot(view(Φ, fr, i), Kp, view(Φ, fr, i))
        den[a] != 0 || throw(ArgumentError("$who: buckling mode $i has φᵀK′(λ)φ = 0."))
    end
    ctx = _SensContext(model.nodes, _sens_elements(model))
    lidx = any(_may_touch_loads, seeds) ? _LoadIndex(model.loads) : nothing
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    out = zeros(length(modes), length(seeds))
    num = zeros(length(modes))
    for (j, s) in enumerate(seeds)
        fill!(num, 0.0)
        idx = _SeedIndex(s)
        for k in _touched_elements(ctx, s, "model")          # φᵀ dK φ
            _buckling_dK_terms!(num, ctx.elems[k], idx, buf, Φ, modes)
        end
        dQ = _dQ_by_element(lidx, s, idx)
        for el in model.frame_elements                       # φᵀ dΔK(λN⁰) φ, every element (N⁰ moves with u)
            _buckling_dKg_terms!(num, el, idx, buf, u, view(du, :, j), get(dQ, el, nothing), Φ, λ, modes)
        end
        for a in eachindex(modes)
            out[a, j] = -num[a] / den[a]
        end
    end
    return out
end
