#=
P-Δ sensitivities: the derivative of the converged second-order state (register A-14)
====================================================================================

Design: docs/a14_derivatives.md. `solve_pdelta!` iterates to the state u that solves

    r(u, p) = (S(p) + Kg(N(u, p), p)) u − F(p) = 0,

with Kg = Σ_e L_eᵀ Kg_e L_e, Kg_e = N_e · K̂g_e(L_e, R_e) (linear in the axial force) and
N_e = −[R_e (K_e u_e + Q_e)]₁ (`post_process_elements!`, tension positive). The implicit
function theorem gives J du/dp = −∂r/∂p with the exact Jacobian

    J = ∂r/∂u = S + Kg + Σ_e L_eᵀ (K̂g_e u_e)(∂N_e/∂u_e)ᵀ L_e,   ∂N_e/∂u_e = −(R_e K_e)[1, :]ᵀ,

the last term being ∂Kg/∂N · dN/du. It is one rank-one 12×12 block per element (same
sparsity as S) and makes J non-symmetric, so it is factored by LU (UMFPACK) on the free
DOFs, once per call, with one multi-right-hand-side solve. The right-hand side is

    −∂r/∂p = (dF/dp − dS/dp u) − Σ_e L_eᵀ ∂_p(Kg_e) u_e,

the first part from `_foreach_rhs`, the second one dual evaluation per element whose
L, R, K_e or Q_e the seed moves, at fixed u.
=#

using LinearAlgebra: dot, norm, lu
using SparseArrays: sparse

"""Largest relative residual ‖(S + Kg(N(u)))u − F‖ / ‖F‖ on the free DOFs accepted as a
converged P-Δ state. ENGINEERING JUDGMENT: the derivative is of the exact fixed point, and
the state's error passes into it at about cond(J) times the residual, so the residual must
be far below the accuracy wanted from the derivative (1e-6 in the tests). Measured on the
portal frame of test_pdelta_sensitivities.jl (lateral amplification 1.5): `solve_pdelta!` with
tol = 1e-3 (the default) leaves 1.5e-7, tol = 1e-5 leaves 2.3e-10, tol = 1e-7 leaves
5.0e-13, tol = 1e-10 leaves 3.0e-15. So 1e-8 refuses the default and accepts tol ≤ 1e-5
there; a frame closer to its critical load converges more slowly and needs a smaller tol,
which the error message asks for."""
const _PDELTA_RESIDUAL_RTOL = 1e-8

"""
    _pdelta_jacobian(model::Model, u) -> (J, r, F)

On the free DOFs: the exact Jacobian J of the P-Δ residual at u (see the file header),
the residual r = (S + Kg(N(u)))u − F and the load F = P − Pf. N is computed from u, not
read from the stored forces.
"""
function _pdelta_jacobian(model::Model, u::Vector{Float64})
    n = model.nDOFs
    rows = Int[]; cols = Int[]; vals = Float64[]
    res = model.S * u
    for el in model.frame_elements
        _pdelta_element!(rows, cols, vals, res, el, u)
    end
    fr = model.freeDOFs
    J = (model.S + sparse(rows, cols, vals, n, n))[fr, fr]
    F = model.P[fr] .- model.Pf[fr]
    return J, res[fr] .- F, F
end

"""One frame element's part of `_pdelta_jacobian` (function barrier): its block
Kg_e + (K̂g_e u_e)(∂N_e/∂u_e)ᵀ appended to the triplets, Kg_e u_e added to `res`."""
function _pdelta_element!(rows::Vector{Int}, cols::Vector{Int}, vals::Vector{Float64},
                          res::Vector{Float64}, el::Element, u::Vector{Float64})
    gid = el.globalID
    ue = u[gid]
    RK1 = vec(el.R[1:1, :] * el.K)                   # (R K)[1, :]
    N = -(dot(RK1, ue) + dot(view(el.R, 1, :), el.Q))
    Kg = geometric_stiffness(el, N)
    g = geometric_stiffness(el, 1.0) * ue            # K̂g u_e: Kg per unit N times u_e
    B = Kg .- g * transpose(RK1)                     # Kg_e + (K̂g u_e)(∂N/∂u_e)ᵀ
    res[gid] .+= Kg * ue
    for b in 1:12, a in 1:12
        push!(rows, gid[a]); push!(cols, gid[b]); push!(vals, B[a, b])
    end
    return nothing
end

"""−∂_p(Kg_e) u_e of one frame element at fixed u, subtracted into column `j` of `rhs`
(function barrier)."""
function _pdelta_dKg_rhs!(rhs::Matrix{Float64}, j::Int, el::Element, idx::_SeedIndex,
                          u::Vector{Float64}, dQe::Union{Nothing, Vector{Float64}}, buf::_FrameKBuffers)
    gid = el.globalID
    ue = u[gid]
    N = _dual_axial_force(el, idx, ue, dQe, buf)
    Xs, Xe = _frame_dual_ends(el, idx)
    @views rhs[gid, j] .-= _tangent_part.(_frame_Kg_global(el, Xs, Xe, N) * ue)
    return nothing
end

"""
    pdelta_tangent(model::Model, u::Vector{Float64}, seeds::AbstractVector{ParameterSeed})
        -> Matrix{Float64}

Tangent-mode sensitivities du/dp of the converged P-Δ state of a frame-only `Model`:
column j is du/dp_j over all `nDOFs` (zero on fixed DOFs), for `u = model.u` after
`solve_pdelta!(model; tol)` with a tight `tol`, from

    J du/dp = dF/dp − dS/dp u − ∂_p(Kg) u,      J = S + Kg + ∂(Kg u)/∂N · ∂N/∂u,

the exact Jacobian of the P-Δ residual (non-symmetric; factored once by LU on the free
DOFs and solved for all seeds at once). Kg includes the change of each axial force with
p and with u. Seeds: node coordinates, frame section properties and load magnitudes (as
`displacement_tangent`). Requires `using ForwardDiff`.

Throws an `ArgumentError` when the state is not converged: the relative residual
‖(S + Kg(N(u)))u − F‖/‖F‖ exceeds `_PDELTA_RESIDUAL_RTOL` (rerun `solve_pdelta!` with a
smaller `tol`); when the loads changed after assembly, the element forces were not
post-processed from u, or a touched element's stored stiffness is stale; for a model
with shell elements or non-`Element` frames; and for the seed errors of
`displacement_tangent`.
"""
function pdelta_tangent(model::Model, u::Vector{Float64}, seeds::AbstractVector{ParameterSeed})
    who = "pdelta_tangent"
    _require_tangent_backend()
    model.processed || throw(ArgumentError("$who: process! the model and run solve_pdelta! first."))
    _check_frames_only(model, who)
    length(u) == model.nDOFs || throw(DimensionMismatch(
        "$who: u has length $(length(u)); the model has $(model.nDOFs) DOFs."))
    _check_load_record(model)
    _check_springs_assembled(model)                   # the Jacobian reads S
    J, res, F = _pdelta_jacobian(model, u)
    ρ = norm(res) / norm(F)
    ρ <= _PDELTA_RESIDUAL_RTOL || throw(ArgumentError(
        "$who: u is not a converged P-Δ state of the model as it is now: relative " *
        "residual ‖(S + Kg(N(u)))u − F‖/‖F‖ = $ρ > $(_PDELTA_RESIDUAL_RTOL). Rerun " *
        "solve_pdelta! with a smaller tol (e.g. tol = 1e-10) and pass its model.u."))
    ctx = _SensContext(model.nodes, _sens_elements(model))
    lidx = any(_may_touch_loads, seeds) ? _LoadIndex(model.loads) : nothing
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    rhs = zeros(model.nDOFs, length(seeds))
    for (j, s) in enumerate(seeds)
        _foreach_rhs(ctx, lidx, s, u, buf) do gid, v, _
            @views rhs[gid, j] .+= v                  # dF/dp − (dS/dp) u
        end
        idx = _SeedIndex(s)
        dQ = _dQ_by_element(lidx, s, idx)
        ks = _touched_elements(ctx, s, "model")
        for el in keys(dQ)
            push!(ks, ctx.elem_pos[el])
        end
        for k in unique!(sort!(ks))                   # − ∂_p(Kg_e) u_e at fixed u
            el = ctx.elems[k]::Element
            _pdelta_dKg_rhs!(rhs, j, el, idx, u, get(dQ, el, nothing), buf)
        end
    end
    fr = model.freeDOFs
    du = zeros(model.nDOFs, length(seeds))
    du[fr, :] = lu(J) \ rhs[fr, :]
    return du
end
