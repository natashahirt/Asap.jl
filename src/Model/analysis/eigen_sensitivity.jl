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

# -----------------------------------------------------------------------------
# Modes
# -----------------------------------------------------------------------------

"""Checks of a modal derivative call; returns λ = ω², the assembled mass and the reduction
the modes were solved on (`_eigen_reduction`, through the model's links, 0061 §3.1)."""
function _modal_state(model, r::ModalResult, modes, who::String)
    _require_tangent_backend()
    model._processed || throw(ArgumentError("$who: process! the model and run modal_analysis first."))
    _check_synced(model._log, _LOADS, who)            # Kf below is read from S (0060)
    size(r.mode_shapes) == (model.nDOFs, length(r.omegas)) || throw(DimensionMismatch(
        "$who: the result's mode shapes are $(size(r.mode_shapes)); the model has " *
        "$(model.nDOFs) DOFs and the result $(length(r.omegas)) modes."))
    _check_mode_indices(modes, length(r.omegas), who, "mode")
    λ = r.omegas .^ 2
    M = assemble_mass_matrix(model; type = r.mass_type)
    red = _eigen_reduction(model)
    Kf = _reduce_pencil(red, model.S); Mf = _reduce_pencil(red, M)
    nK = opnorm(Kf, 1); nM = opnorm(Mf, 1)
    for i in modes
        _check_eigenpair(Kf, Mf, nK, nM, λ[i], r.mode_shapes[red.dofs, i], who, "mode", i)
    end
    return λ, M, red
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

"""Whether the last mode's upper neighbour is known to be outside its cluster: the certificate
counts no eigenvalue below `r.bound` beyond the modes returned, and `bound` lies more than
`_EIG_CLUSTER_RTOL` above the last mode (0066 §5.1, §2.7; `bound = Inf` when every mode is in
`r`)."""
_modal_complete(r::ModalResult) = r.count == length(r.omegas)

"""
    modal_tangent(model, r::ModalResult, modes::AbstractVector{<:Integer},
                  seeds::AbstractVector{ParameterSeed}) -> Matrix{Float64}

Derivatives dλᵢ/dp_j of the eigenvalues λᵢ = ωᵢ² (rad²/s²) of the modes `modes` of a
`Model`, for the result `r = modal_analysis(model; mass_type)` (its mass
type is used): entry (a, j) is

    dλ/dp_j = φᵀ (dK/dp_j − λ dM/dp_j) φ,      φ = r.mode_shapes[:, modes[a]],

per unit of p_j. (dω/dp = (dλ/dp)/(2ω).) dK/dp and dM/dp are summed over the elements
seed j touches, each from one dual evaluation of its stiffness and mass kernels. With rigid
links (proposal 0061 §4.2) a node seed that moves a link's slave relative to its master adds
`2δᵀ(K − λM)φ`, `δ = dT φ_r` (`θ_A × dr` on the slave's tied translations; `(K − λM)φ` is
the mode's link force there). Seeds:
node coordinates (K and M), frame E, G, Ay, Az (K), A, Iz, Iy, J (K and M) and ρ (M),
shell section A, B, D, As (K) and m, I (M), spring stiffness (K). Requires
`using ForwardDiff`.

Throws an `ArgumentError` for:
- a mode in a cluster of repeated or nearly repeated eigenvalues (relative gap ≤
  `_EIG_CLUSTER_RTOL`), naming the cluster; the last mode of `r` when its certificate counts
  more eigenvalues below `r.bound` than `r` holds (`r.count > length(r.omegas)`: its cluster
  was cut, request more modes);
- a result that is not an eigenpair of the model now (backward error >
  `_EIG_RESULT_RTOL`) or whose shapes are not mass-orthonormal; a touched element whose
  stored stiffness differs from its current geometry and properties;
- load seeds, `factor`, seeds on objects not in the model, and elements without generic
  kernels.
"""
function modal_tangent(model::Model, r::ModalResult,
                       modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "modal_tangent"
    λ, M, red = _modal_state(model, r, modes, who)
    complete = _modal_complete(r)
    for i in modes
        _check_simple(λ, Int(i), length(r.omegas), complete, who, "mode")
    end
    _check_m_orthonormal(r.mode_shapes, M, modes, who)
    return _modal_terms(model, r, λ, M, red, modes, seeds, who)
end

"""`(K − λᵢM)φᵢ` over all DOFs for i = `modes` (one column each): `Tᵀ` of it is zero; read at
the tied slave DOFs, the mode's link forces (0061 §4.2). `nothing` without links."""
_modal_link_forces(model, red, Φ, M, λ, modes) = red.G === nothing ? nothing :
    model.S * Φ[:, modes] .- (M * Φ[:, modes]) .* transpose(λ[modes])

"""Entry (a, j): φᵢᵀ (dK/dp_j − λᵢ dM/dp_j) φᵢ for i = modes[a], each mode with its own
λᵢ, over the elements seed j touches (after the caller's checks), plus `2δᵢᵀ(K − λᵢM)φᵢ`
for a seed that moves a link (0061 §4.2; the trace of the cluster matrix's Δ terms)."""
function _modal_terms(model, r::ModalResult, λ::Vector{Float64}, M, red, modes, seeds, who::String)
    Φ = r.mode_shapes
    ctx = _SensContext(model.nodes, _sens_elements(model))
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    out = zeros(length(modes), length(seeds))
    RΦ = _modal_link_forces(model, red, Φ, M, λ, modes)
    for (j, s) in enumerate(seeds)
        _check_modal_seed(s, who)
        idx = _SeedIndex(s)
        for k in _touched_elements(ctx, s, "model")
            _modal_element_terms!(out, j, ctx.elems[k], idx, buf, r.mass_type, Φ, λ, modes)
        end
        moves = _link_moves(model, red.G, s)
        for (a, i) in enumerate(modes)
            (isempty(moves) || RΦ === nothing) || (out[a, j] += 2 * _link_dot(model, moves, Φ, i, d -> RΦ[d, a]))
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
tr(Φᵀ(dK − λ̄ dM)Φ)); with rigid links and a seed that moves a link, the trace of the
cluster matrix `Φᵀ(dK − λdM)Φ + Δᵀ(K − λM)Φ + Φᵀ(K − λM)Δ`, `Δ = dT Φ_r` (0061 §4.2). The sum over a whole cluster is differentiable where the individual
eigenvalues are not (they coincide or cross), and it does not depend on which orthonormal
basis of the cluster the eigensolver returned. `modes` must be a union of whole clusters:
its first and last modes must be separated from their outer neighbours by more than
`_EIG_CLUSTER_RTOL`, and it may not end on the last mode of `r` when `r.count >
length(r.omegas)` (a cut cluster). Inside, the modes may be repeated or distinct. Same inputs, seeds, checks and
errors as [`modal_tangent`](@ref) otherwise.
"""
function modal_cluster_tangent(model::Model, r::ModalResult,
                               modes::UnitRange{Int}, seeds::AbstractVector{ParameterSeed})
    who = "modal_cluster_tangent"
    isempty(modes) && throw(ArgumentError("$who: the mode range is empty."))
    λ, M, red = _modal_state(model, r, modes, who)
    complete = _modal_complete(r)
    lo = first(_eig_cluster(λ, first(modes), length(r.omegas), complete, who, "mode"))
    hi = last(_eig_cluster(λ, last(modes), length(r.omegas), complete, who, "mode"))
    (lo == first(modes) && hi == last(modes)) || throw(ArgumentError(
        "$who: modes $(first(modes))–$(last(modes)) split a cluster of repeated or nearly " *
        "repeated eigenvalues (the cluster spans modes $(lo)–$(hi); a cluster is a relative gap " *
        "≤ $(_EIG_CLUSTER_RTOL)). Give whole clusters."))
    _check_m_orthonormal(r.mode_shapes, M, modes, who)
    return vec(sum(_modal_terms(model, r, λ, M, red, modes, seeds, who); dims = 1))
end

"""
    mode_shape_tangent(model, r::ModalResult, modes::AbstractVector{<:Integer},
                       seeds::AbstractVector{ParameterSeed}) -> Array{Float64, 3}

Derivatives dφᵢ/dp_j of the mass-normalised mode shapes of `r`, `model.nDOFs ×
length(modes) × length(seeds)` (zero on restrained DOFs), by Nelson's method (see the
file header): each mode's `K − λM` with its largest-|φ| row and column removed is
factored once and reused for every seed; per seed, `dK·φ`, `dM·φ` and dλ come from one
pass over the elements it touches. The derivative keeps the sign of `r`'s φ and its mass
normalisation (2φᵀM dφ + φᵀ dM φ = 0). With rigid links (proposal 0061 §4.2) Nelson's system
is the reduced one, `(K_r − λM_r) v_r = −Tᵀ(dK − λdM)φ − Tᵀ(K − λM)δ − dTᵀ(K − λM)φ + dλ TᵀMφ`
(`δ = dT φ_r`, nonzero for a seed that moves a link's slave relative to its master, and
then dλ gains `2δᵀ(K − λM)φ`), the normalisation `2φ_rᵀM_r dφ_r = −(φᵀdMφ + 2δᵀMφ)`, and
`dφ = T dφ_r + δ`. Seeds, requirements and errors as
[`modal_tangent`](@ref) (simple modes only; not the last mode of an incomplete result).
"""
function mode_shape_tangent(model::Model, r::ModalResult,
                            modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "mode_shape_tangent"
    λ, M, red = _modal_state(model, r, modes, who)
    complete = _modal_complete(r)
    for i in modes
        _check_simple(λ, Int(i), length(r.omegas), complete, who, "mode")
    end
    _check_m_orthonormal(r.mode_shapes, M, modes, who)
    Φ = r.mode_shapes
    fr = red.dofs                                   # the reduced DOFs (0061 §3.1)
    Kf = _reduce_pencil(red, model.S); Mf = _reduce_pencil(red, M)
    nm, ns = length(modes), length(seeds)
    MΦ = M * Φ[:, modes]
    RΦ = _modal_link_forces(model, red, Φ, M, λ, modes)
    # Per mode: k = argmax |φ_r| on the reduced DOFs, and the factor of (K_r − λM_r) without it.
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
        moves = _link_moves(model, red.G, s)
        for (a, i) in enumerate(modes)
            φ = view(Φ, :, i)
            dλ = dot(φ, view(dKΦ, :, a)) - λ[i] * dot(φ, view(dMΦ, :, a))
            if isempty(moves) || RΦ === nothing
                rhs = (λ[i] .* view(dMΦ, :, a)) .- view(dKΦ, :, a) .+ dλ .* view(MΦ, :, a)
                δ = nothing; φdMφ = dot(φ, view(dMΦ, :, a))
            else                                    # a seed that moves a link (0061 §4.2)
                δ = vec(_link_delta!(zeros(model.nDOFs, 1), model, moves, Φ[:, i:i]))
                dλ += 2 * dot(δ, view(RΦ, :, a))
                rhs = (λ[i] .* view(dMΦ, :, a)) .- view(dKΦ, :, a) .+ dλ .* view(MΦ, :, a) .-
                      (model.S * δ .- λ[i] .* (M * δ))                       # − (K − λM)δ
                _link_dGt!(reshape(rhs, :, 1), model, moves, (d, _) -> RΦ[d, a], -1.0)   # − dTᵀ(K − λM)φ
                φdMφ = dot(φ, view(dMΦ, :, a)) + 2 * dot(δ, view(MΦ, :, a))
            end
            rr = vec(_reduce(red, reshape(rhs, :, 1)))
            vr = zeros(length(fr))
            vr[keeps[a]] = Fs[a] \ rr[keeps[a]]
            v = vec(_expand(red, reshape(vr, :, 1), model.nDOFs))      # T v_r
            c = -dot(view(MΦ, :, a), v) - 0.5 * φdMφ
            @views out[:, a, j] .= v .+ c .* φ
            δ === nothing || (@views out[:, a, j] .+= δ)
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
from one pass over the elements each seed touches. dΓ keeps the sign of `r`'s φ. With rigid
links (proposal 0061) `y = T M_r⁻¹ TᵀB` and a seed that moves a link adds `2 δ_yᵀ(B − M y)`,
`δ_y = dT y_r` (the derivative of `TᵀB` and of `M_r`).
"""
function modal_participation_tangent(model::Model, r::ModalResult,
                                     modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "modal_participation_tangent"
    dΦ = mode_shape_tangent(model, r, modes, seeds)
    M, B, F, red = _participation_state(model, r, who)
    isempty(F.massless) || throw(ArgumentError(
        "$who: the model has massless DOFs (global $(red.dofs[F.massless])); the derivative of " *
        "the all-modes total is not available for a singular mass (interim guard, 0066 §5.2)."))
    Rg = _ground_influence(model)
    Y = _expand(red, F \ _reduce(red, B), model.nDOFs)       # y = T M_r⁻¹ Tᵀ B
    Bres = red.G === nothing ? nothing : B .- M * Y        # B − M y: zero on the reduced DOFs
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
        moves = _link_moves(model, red.G, s)
        for c in 1:3
            dtot[c, j] += 2 * dot(view(Y, :, c), view(dMR, :, c))
            (isempty(moves) || Bres === nothing) || (dtot[c, j] += 2 * _link_dot(model, moves, Y, c, d -> Bres[d, c]))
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

"""φᵢᵀ ∂_p[ΔK_e(λᵢN⁰_e)]φᵢ at fixed u of one frame element added to `num` (0062 §5.3): the
exact stiffness change at λᵢ times the dual axial force N⁰, N⁰ dual through R, K_e and Q_e
(`dQe`) at fixed u_e, the section and geometry dual (function barrier). The change of N⁰
through u is the adjoint term of [`buckling_tangent`](@ref)."""
function _buckling_dKg_terms!(num::Vector{Float64}, el::Element{R}, idx::_SeedIndex,
                              buf::_FrameKBuffers, u::Vector{Float64},
                              dQe::Union{Nothing, Vector{Float64}}, Φ::Matrix{Float64},
                              λ::Vector{Float64}, modes, at::NTuple{2, NTuple{2, Int}},
                              act::Vector{BitVector}, Y::Vector{Vector{Float64}}) where {R}
    gid = el.globalID
    N = _dual_axial_force(el, idx, view(u, gid), dQe, buf)
    Xs, Xe = _frame_dual_ends(el, idx)
    P = _frame_dual_props(el, idx)
    E, G, _, Iz, Iy, _, Ay, Az = P
    L, _, Λ = _frame_geometry(Xs, Xe, el.Ψ)
    Rm = _fill_R12!(zeros(eltype(Λ), 12, 12), Λ)
    Φs = _shear_params(E, G, Iz, Iy, Ay, Az, L)
    EI = (E * Iz, E * Iy)
    for (a, i) in enumerate(modes)
        on(s) = s > 0 && act[a][s]
        mask = ((on(at[1][1]), on(at[1][2])), (on(at[2][1]), on(at[2][2])))
        dΔK = Matrix{Float64}(_tangent_part.(_frame_Kg_global(el, Xs, Xe, λ[i] * N, P...; border = mask)))
        φe = view(Φ, gid, i)
        num[a] += dot(φe, dΔK, φe)
        # the bordered terms (0066 §9c.5): 2y(d(kv))ᵀφ + y²·dd, k = EI/L, v and d dual
        for p in 1:2, t in 1:2
            on(at[p][t]) || continue
            y = Y[a][at[p][t]]
            v = _border_vector(el, p, t, L, Rm)
            num[a] += _tangent_part(2 * y * (EI[p] / L) * dot(v, φe) +
                                    y^2 * _border_d(R, EI[p], L, Φs[p], λ[i] * N, t, false))
        end
    end
    return nothing
end

"""(∂N⁰/∂u_e)ᵀ = −(R K_e)[1, :]ᵀ of a frame element (global, 12): the axial force's change
with the element's displacements; the same at either end (`_pdelta_element!`)."""
_axial_force_du(el::Element) = -vec(el.R[1:1, :] * el.K)

"""Relative half-width of the bracket around λN⁰ in which [`_member_root_term`](@ref) reads
the member's count, and the bound on |h(λN⁰)| relative to |h′N| there. ENGINEERING JUDGMENT:
`solve_buckling!` brackets a member root to τ/8 = 1.25e-13 of λ (`_first_J0_jump`), so 1e-8
leaves five orders of margin; two of the member's conditions closer than that are refused."""
const _MEMBER_ROOT_BRACKET = 1e-8

"""
    _member_root_term(el, N, who, i) -> (p, term, m, h′)

The scalar condition of a member root of frame element `el` at its axial force `N` (λN⁰, 0062
§5.3): the one term of [`_member_J0_parts`](@ref) that rises across N(1 ∓ δ), terms whose
natural vector is free (`free[p][t]`, a border slot: a pole of K(λ), 0066 §9c.5) left out, δ =
`_MEMBER_ROOT_BRACKET` (plane `p`, `term`, `m` the symmetric count above the root), and
h′ = ∂h/∂N there ([`_member_root_h`](@ref)). Throws when no single term rises with no other
falling, or when h(N) is not zero to δ (a pole of a pivot, not a root).
"""
function _member_root_term(el::Element{R}, N::Float64, who::String, i::Int,
                           free::NTuple{2, NTuple{2, Bool}} = ((false, false), (false, false))) where {R}
    L, EI, Φ = el.length, _frame_EI(el), _shear_params(el)
    δ = _MEMBER_ROOT_BRACKET
    lo = _member_J0_parts(R, L, N * (1 - δ), EI, Φ)
    hi = _member_J0_parts(R, L, N * (1 + δ), EI, Φ)
    # a part whose term has a free v is a pole of K(λ), not this root (0066 §9c.5)
    isfree(p, k) = R === FixedFixed ? (k <= 2 && free[p][k]) : free[p][1]
    rises = [(p, k) for p in 1:2 for k in 1:4 if hi[p][k] > lo[p][k] && !isfree(p, k)]
    falls = any(hi[p][k] < lo[p][k] && !isfree(p, k) for p in 1:2 for k in 1:4)
    (length(rises) == 1 && !falls && hi[rises[1][1]][rises[1][2]] - lo[rises[1][1]][rises[1][2]] == 1) ||
        throw(ArgumentError("$who: buckling mode $i, a member root of frame element (id " *
            ":$(el.id)), is not one simple condition of the member at N = $N N (two of its " *
            "conditions within $(δ) of each other, or a pole); its derivative is not defined here."))
    p, k = rises[1]
    m = hi[p][1]
    h = _member_root_h(R, L, N, EI, Φ, p, k, m)
    h′ = _tangent_part(_member_root_h(R, L, _tangent_number(N, 1.0), EI, Φ, p, k, m))
    abs(h) <= δ * abs(h′ * N) || throw(ArgumentError(
        "$who: buckling mode $i of frame element (id :$(el.id)): the member's condition is " *
        "$h at N = $N N, not zero (a pole of its pivot, not a root)."))
    return (p, k, m, h′)
end

"""A nodal root's weight on u⁰ from one frame element added to `g` (function barrier):
`−(c/den)(∂N⁰_e/∂u_e)ᵀ`, c = λ(φ_eᵀ(∂K_r,e/∂N)(λN⁰_e)φ_e + Σ y_i² ∂d_i/∂N), `den` = wᵀB′w (0066
§9c.5: the element's slots `at`, those in A(λ) `act` bordered, with border vector `y`)."""
function _nodal_root_du!(g::AbstractVector{Float64}, el::Element, λ::Float64, N0::Float64,
                         φ::AbstractVector{Float64}, den::Float64, Kh::Matrix{Float64}, ws,
                         at::NTuple{2, NTuple{2, Int}}, act::BitVector, y::Vector{Float64})
    on(j) = j > 0 && act[j]
    mask = ((on(at[1][1]), on(at[1][2])), (on(at[2][1]), on(at[2][2])))
    φe = view(φ, el.globalID)
    c = dot(φe, _frame_Kg_global!(Kh, el, λ * N0, ws; deriv = true, border = mask), φe)
    for p in 1:2, t in 1:2
        on(at[p][t]) && (c += y[at[p][t]]^2 * _border_d(el, p, t, λ * N0, true))
    end
    c *= λ
    @views g[el.globalID] .-= (c / den) .* _axial_force_du(el)
    return nothing
end

"""The fixed-u part of a member root's dλ/dp (function barrier): `(dN_c − λ ∂N⁰_e/∂p|_u)/N⁰_e`,
dN_c = −∂_p h/h′ ([`_member_root_dh`](@ref)), ∂N⁰_e/∂p|_u by `_dual_axial_force` at plain u_e."""
function _member_root_explicit(el::Element, idx::_SeedIndex, u::Vector{Float64},
                               dQe::Union{Nothing, Vector{Float64}}, buf::_FrameKBuffers,
                               λ::Float64, N0::Float64, term::NTuple{3, Int}, h′::Float64)
    dN0 = _tangent_part(_dual_axial_force(el, idx, view(u, el.globalID), dQe, buf))
    dNc = -_member_root_dh(el, idx, λ * N0, term) / h′
    return (dNc - λ * dN0) / N0
end

"""∂_p of a member root's condition at fixed N: the tangent of h(N) with the member's
length and section dual in the seed."""
function _member_root_dh(el::Element{R}, idx::_SeedIndex, N::Float64, t::NTuple{3, Int}) where {R}
    Xs, Xe = _frame_dual_ends(el, idx)
    L = first(_frame_geometry(Xs, Xe, el.Ψ))
    E, G, _, Iz, Iy, _, Ay, Az = _frame_dual_props(el, idx)
    h = _member_root_h(R, L, N, (E * Iz, E * Iy), _shear_params(E, G, Iz, Iy, Ay, Az, L), t[1], t[2], t[3])
    return _tangent_part(h)
end

"""
    _border_y(B, u, who, i, scale) -> y

The border part of B(λ)'s null vector at a nodal root with u-part `u` (0066 §9c.5, critic F1):
three steps of inverse iteration on SSIDS's factor of B from (u, 0), scaled so that its u-part
is `u` in the least-squares sense. Not y = −k vᵀu/d, which loses all its digits where vᵀu and
d are both at rounding (a root orthogonal to v on the pole). Throws when B(λ) is singular.
"""
function _border_y(B::SparseMatrixCSC{Float64, Int}, u::Vector{Float64}, who::String, i::Int,
                   scale::Vector{Float64})
    nr = length(u)
    # an SSIDS failure on the frame search's B(λ) carries the search's shape (A-1061)
    return _with_inertia_data((reason = :inertia, bracket = nothing, steps = 0)) do
        F = _ssids_analyse(B, who, scale)
        try
            _ssids_factor!(F, B, true) >= 0 || throw(ArgumentError(
                "$who: buckling mode $i: B(λ) is singular to working precision; its border " *
                "vector is not defined."))
            w = [u; zeros(size(B, 1) - nr)]
            for _ in 1:3
                w = F \ w
                w ./= norm(w)
            end
            wu = view(w, 1:nr)
            (dot(wu, u) / dot(wu, wu)) .* w[(nr + 1):end]
        finally
            _ssids_free!(F)
        end
    end
end

"""Buckling and P-Δ derivatives: frame `Element`s only (the shell geometric stiffness has
no generic kernel)."""
function _check_frames_only(model::Model, who::String)
    isempty(model.shell_elements) || throw(ArgumentError(
        "$who: the model has shell elements. The shell geometric stiffness (from membrane " *
        "resultants, ShellInternalForces) has no generic kernel, so its derivative is not " *
        "implemented; frame-only models are supported."))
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
_plain_value(x::BigFloat) = Float64(x)                # 0107's 256-bit block (shell messages)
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

"""The links' own term of each buckling mode (0061 Q2, register A-765; `_link_kg`): with
φ the mode at a master's rotations, f, r its link's force and offset, ρ = r·r and
q = |(I − r̂r̂ᵀ)φ|² = φ·φ − (r·φ)²/ρ, `φᵀH(f)φ = −(f·r) q = Σ f·w`, w = −q r, and
∂(φᵀHφ)/∂r = v = −q f + (f·r)(2(r·φ)φ/ρ − 2(r·φ)² r/ρ²) (released components of f zero).
`ew[:, a]` holds w at the tied slave rows of mode `modes[a]`, so `φᵀH(dc)φ = ew·dc`; `v[a]`
one 3-tuple per link. f is c = S u − (P − Pf) of the first-order state `u`."""
function _link_kg_modes(model::Model, u::Vector{Float64}, Φ::AbstractMatrix{Float64},
                        modes::AbstractVector{<:Integer})
    c = model.S * u .- (model._P .- model._Pf)
    ew = zeros(model.nDOFs, length(modes))
    v = [NTuple{3, Float64}[] for _ in modes]
    for (a, i) in enumerate(modes), l in model.links
        f, r = _link_fr(l, c)
        gA, gB = l.nodeA.globalID, l.nodeB.globalID
        φ = ntuple(k -> Φ[gA[3 + k], i], 3)
        ρ, rφ, fr = _dot3(r, r), _dot3(r, φ), _dot3(f, r)
        ρ == 0 && (push!(v[a], (0.0, 0.0, 0.0)); continue)   # a zero-length link: H = 0
        q = _dot3(φ, φ) - rφ^2 / ρ
        for k in 1:3
            l.release[k] || (ew[gB[k], a] -= q * r[k])
        end
        push!(v[a], ntuple(k -> -q * f[k] + fr * (2 * rφ * φ[k] / ρ - 2 * rφ^2 * r[k] / ρ^2), 3))
    end
    return (ew = ew, v = v)
end

"""Add `λ φᵀ ∂_p H φ` at fixed u of seed `s` to the nodal roots' numerators `num`: the link
forces' explicit change `∂_p c = −(dF/dp − dS/dp u)` (`_foreach_rhs`) through `ew`, and the
offsets' change dr (the slave's seed less its master's) through `v` (`_link_kg_modes`)."""
function _link_kg_mode_terms!(num::Vector{Float64}, model::Model, lk, ctx, lidx, s::ParameterSeed,
                              idx::_SeedIndex, u::Vector{Float64}, buf, λ, modes, nodal)
    rhs = zeros(model.nDOFs)
    _foreach_rhs(ctx, lidx, s, u, buf) do gid, v, _
        @views rhs[gid] .+= v
    end
    for (b, a) in enumerate(nodal)
        t = -dot(rhs, view(lk.ew, :, a))
        for (k, l) in enumerate(model.links)
            dr = _link_dr(model, k, l, idx)                # refuses a zero-length link's move
            t += sum(lk.v[a][k][j] * dr[j] for j in 1:3)
        end
        num[b] += λ[modes[a]] * t
    end
    return num
end

"""
    buckling_tangent(model::Model, f::StiffnessFactor, r::BucklingResult,
                     modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
        -> Matrix{Float64}

Derivatives dλᵢ/dp_j of the buckling load factors λᵢ = `r.load_factors[modes[a]]` of a
frame-only `Model`, for `r = solve_buckling!(model)` and `f = factor_stiffness(model)`, at the
first-order state that run wrote (`model.u` and the element forces, its outputs;
there is no `u` argument, since any other u would give a wrong tangent): entry (a, j), per unit of p_j, for
K(λ)φ = (K + Σ_e ΔK_e(λN⁰_e))φ = 0 as `solve_buckling!` solves it (proposal 0062 §5.3):

- a nodal root: `dλ/dp = −φᵀ(dK/dp + Σ_e d[ΔK_e(λN⁰_e)]/dp)φ / (φᵀK′(λ)φ)`,
  K′(λ) = Σ_e (∂ΔK_e/∂N)(λN⁰_e) N⁰_e (independent of the normalisation of φ);
- a member root of element e (`r.members[i] = e`): from its scalar condition h(λN⁰_e) = 0
  ([`_member_root_term`](@ref)), `dλ/dp = (dN_c/dp − λ dN⁰_e/dp)/N⁰_e`, dN_c/dp = −∂_p h/∂_N h.

With rigid links (proposal 0061 §4.2) K(λ) is reduced by T, φ = Tφ_r and φᵀK′φ = φ_rᵀK′_rφ_r;
K(λ) holds the links' own term λH(c⁰) (0061 Q2, A-765), whose link forces c⁰ move with p and
with u⁰ (`_link_kg_modes`: the u⁰ part joins g, the explicit part and the offsets' move the
numerator);
a node seed that moves a link's slave relative to its master adds `2δᵀK(λ)φ` to a nodal
root's numerator, `δ = dT φ_r` (`K(λ)φ` the mode's link force at the tied slave DOFs), and
du/dp of the first-order state comes through the linked adjoint (`displacement_adjoint`).

dN⁰_e/dp = ∂N⁰_e/∂p|_u + (∂N⁰_e/∂u)·du/dp. The first is one dual evaluation per element the
seed touches (dual L, R, section and Q_e, `_buckling_dKg_terms!`); the second is contracted,
per mode, to one adjoint solve `K η = g` on `f`, g = Σ_e w_e (∂N⁰_e/∂u_e)ᵀ (w_e = λφ_eᵀ(∂ΔK_e/∂N)φ_e
over −φᵀK′φ for a nodal root, −λ/N⁰_e for a member root), by
[`displacement_adjoint`](@ref) (its checks and errors apply). Seeds: node coordinates, frame
section properties and load magnitudes (as `displacement_tangent`). Requires
`using ForwardDiff`.

Throws an `ArgumentError` for a mode in a cluster of nearly repeated load factors or the
last mode of `r` (request one more), a nodal root that is not a root of the model now
(backward error of K(λ)φ = 0 > `_EIG_RESULT_RTOL`), a member root that is not one simple
condition of its member, element forces not post-processed from `model.u`, a model never
solved or edited since its solve, a model whose last solve was `solve_pdelta!` (its `u` is
not the first-order state), a model with shell elements or non-`Element` frames, and every
error of `displacement_adjoint`.

**Accuracy limit: a short member** (0066 §2.7; the 0104 harness, register line). Through a
member of length l in a frame of extent L, a nodal root's derivative carries a rounding error
of order ε(L/l)²·λ/L for a coordinate of the member's end nodes, and ε(L/l)·λ/p for its own
section or material property p; absolute, not relative to dλ/dp, which can be far smaller.
Why (an order estimate, not a proven bound): the member's share of the numerator is its
deformation energy times ∂/∂l of its stiffness (≈ 3/l for bending), and its deformation
is the difference of two nodal displacements of size |φ| ≈ κL² (κ the mode's curvature), each
held to ε|φ|. The cross term 2φᵀK_e δφ then gives ≈ 6ε|φ|·EIκ/l² for a coordinate and
2ε|φ|·EIκ/(l E) for E, against a frame energy ≈ EIκ²L. Measured against the 192-bit shadow
(T9): l = 4.7e-6 m, L = 11.4 m, dλ/dx off by 2.7e-5 and 5e-5 of λ/L (estimate
6ε(L/l)² = 8e-3), dλ/dE₁ by 5e-10 of λ/E (estimate 2ε(L/l) = 1e-9); l = 3.9e-6 m, L = 13.3 m,
dλ/dx off by 2.3e-3 of λ/L (estimate 1.6e-2), 7 % of its own value. No cheap exact fix: the
digits are lost where φ is stored, in global nodal displacements.
"""
function buckling_tangent(model::Model, f::StiffnessFactor, r::BucklingResult,
                          modes::AbstractVector{<:Integer}, seeds::AbstractVector{ParameterSeed})
    who = "buckling_tangent"
    u = model.u                                             # solve_buckling!'s first-order state
    _require_tangent_backend()
    model._processed || throw(ArgumentError("$who: process! the model and run solve_buckling! first."))
    model._reactions_from === :linear || throw(ArgumentError(
        "$who: the model's state is not the first-order state solve_buckling! writes (" *
        (model._reactions_from === :pdelta ? "it holds a solve_pdelta! state" :
         "its reactions were not written for model.u") *
        "); the tangent would be taken at the wrong u. Run solve_buckling!(model) again."))
    _check_frames_only(model, who)
    nm = length(r.load_factors)
    size(r.mode_shapes) == (model.nDOFs, nm) || throw(DimensionMismatch(
        "$who: the result's mode shapes are $(size(r.mode_shapes)); the model has " *
        "$(model.nDOFs) DOFs and the result $nm modes."))
    _check_mode_indices(modes, nm, who, "buckling mode")
    λ = r.load_factors
    for i in modes
        _check_simple(λ, Int(i), nm, false, who, "buckling mode")
    end
    prob = _BucklingProblem(model)                          # solve_buckling!'s K(λ)
    fr = prob.dofs                                          # the reduced DOFs (0061 §3.1)
    Φ = r.mode_shapes
    els = model.frame_elements
    nm = length(modes)
    den = zeros(nm)                  # φᵀK′φ (nodal root), N⁰_e (member root)
    terms = fill((0, 0, 0), nm)      # a member root's condition (plane, term, m) and its ∂h/∂N
    hN = zeros(nm)
    g = zeros(model.nDOFs, nm)       # Σ_e w_e (∂N⁰_e/∂u_e)ᵀ: dλ/du⁰
    Kh, ws = Matrix{Float64}(undef, 12, 12), _kg_scratch()
    RΦ = prob.G === nothing ? nothing : zeros(model.nDOFs, nm)   # K(λ)φ: the link forces (0061 §4.2)
    lk = prob.G === nothing ? nothing : _link_kg_modes(model, u, Φ, modes)   # the links' own term (A-765)
    bd = prob.border
    nb = length(bd.elem)
    act = [falses(nb) for _ in 1:nm]          # A(λᵢ) (0066 §9c.3)
    Y = [zeros(nb) for _ in 1:nm]             # the border part y of B(λᵢ)'s null vector w = (u, y)
    hroot = zeros(Int, nm)                    # a member's own root: its element (h path)
    tc = _BUCKLING_TAU_CHECK
    for (a, i) in enumerate(modes)
        # the root's kind from the structure at λᵢ, never from r.members (0066 §9c.5, critic F2)
        zero, slots = _root_columns(prob, λ[i] * (1 - tc), λ[i] * (1 + tc))
        comb = _combined_roots(prob, slots)
        length(zero) + length(comb) <= 1 || throw(ArgumentError(
            "$who: buckling mode $i is $(length(zero) + length(comb)) member roots at one load " *
            "factor (a multiple root); its derivative is not defined here."))
        if length(zero) == 1                                # one member's own root (0062 §4.2)
            e = zero[1][1]
            hroot[a] = e
            den[a] = prob.N0[e]
            free = map(s -> map(>(0), s), bd.at[e])
            pl, tm, m, hN[a] = _member_root_term(els[e]::Element, λ[i] * den[a], who, Int(i), free)
            terms[a] = (pl, tm, m)
            @views g[els[e].globalID, a] .-= (λ[i] / den[a]) .* _axial_force_du(els[e])
            continue
        end
        # B(λ)'s simple root w = (u, y): a combined member root has u = 0 and y the null vector
        # of [k v] (0066 §9c.3); a nodal root u = φ, y from B's null vector when A ≠ ∅
        Bλ, _ = _buckling_B(prob, λ[i]); Bp, _ = _buckling_B(prob, λ[i]; deriv = true)
        act[a] = _border_state(prob, λ[i])[1]
        if length(comb) == 1
            all(s -> prob.pat[s], slots) || error(
                "$who: buckling mode $i is a combined member root on a slot outside B's pattern (0066 §9c.3).")
            ur = zeros(length(fr))
            for (j, s) in enumerate(slots)
                Y[a][s] += comb[1][j]
            end
        else
            ur = Φ[fr, i]
            rows = prob.rows                                   # B's border rows (§9c.3)
            # the scaling per mode, not hoisted: `_buckling_B` above appends rows to B (§9c.3)
            sc = _buckling_scale(prob)
            any(act[a]) && (Y[a][rows] = _border_y(Bλ, ur, who, Int(i), sc) .* act[a][rows])   # y = 0 off A exactly
        end
        w = [ur; Y[a][prob.rows]]
        _check_eigenpair(Bλ, Bp, opnorm(Bλ, 1), opnorm(Bp, 1), 0.0, w, who, "buckling mode", Int(i))
        den[a] = dot(w, Bp * w)
        den[a] != 0 || throw(ArgumentError("$who: buckling mode $i has wᵀB′(λ)w = 0."))
        φ = length(comb) == 1 ? zeros(model.nDOFs) : Φ[:, i]
        RΦ === nothing || (RΦ[prob.free, a] = _buckling_K_free(prob, λ[i]; act = act[a]) * φ[prob.free] .+
                                             bd.Vf * (bd.k .* Y[a]))
        for (k, el) in enumerate(els)
            _nodal_root_du!(view(g, :, a), el, λ[i], prob.N0[k], φ, den[a], Kh, ws, bd.at[k], act[a], Y[a])
        end
        lk === nothing || (g[:, a] .-= (λ[i] / den[a]) .* (model.S * view(lk.ew, :, a)))   # λφᵀH(S du)φ
    end
    out = zeros(nm, length(seeds))
    for a in 1:nm                                          # the response term, by adjoint
        out[a, :] .= displacement_adjoint(model, f, u, view(g, :, a), seeds)
    end
    nodal = [a for a in 1:nm if hroot[a] == 0]
    nmodes = modes[nodal]                          # with combined member roots (φ = 0)
    ctx = _SensContext(model.nodes, _sens_elements(model))
    lidx = any(_may_touch_loads, seeds) ? _LoadIndex(model.loads) : nothing
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    num = zeros(length(nodal))
    for (j, s) in enumerate(seeds)
        fill!(num, 0.0)
        idx = _SeedIndex(s)
        dQ = _dQ_by_element(lidx, s, idx)
        ks = _touched_elements(ctx, s, "model")
        for el in keys(dQ)
            push!(ks, ctx.elem_pos[el])
        end
        for k in unique!(sort!(ks))
            el = ctx.elems[k]
            _buckling_dK_terms!(num, el, idx, buf, Φ, nmodes)            # φᵀ dK φ
            el isa Element || continue
            _buckling_dKg_terms!(num, el, idx, buf, u, get(dQ, el, nothing), Φ, λ, nmodes,
                                 bd.at[k], act[nodal], Y[nodal])
        end
        moves = _link_moves(model, prob.G, s)
        lk === nothing || _link_kg_mode_terms!(num, model, lk, ctx, lidx, s, idx, u, buf, λ, modes, nodal)
        for (b, a) in enumerate(nodal)
            (isempty(moves) || RΦ === nothing) || (num[b] += 2 * _link_dot(model, moves, Φ, modes[a], d -> RΦ[d, a]))
            out[a, j] -= num[b] / den[a]
        end
        for (a, i) in enumerate(modes)                        # member roots, at fixed u
            e = hroot[a]
            e == 0 && continue
            el = els[e]::Element
            k = ctx.elem_pos[el]
            (k in ks) || continue
            out[a, j] += _member_root_explicit(el, idx, u, get(dQ, el, nothing), buf, λ[i], den[a], terms[a], hN[a])
        end
    end
    return out
end
