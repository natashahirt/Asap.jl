#=
P-Δ sensitivities: the derivative of the converged second-order state (register A-14)
====================================================================================

Design: docs/a14_derivatives.md. `solve_pdelta!` iterates to the state u that solves

    r(u, p) = (S(p) + Kg(N(u, p), p)) u − F(p) = 0,

with Kg = Σ_e L_eᵀ Kg_e L_e, Kg_e = ΔK_e(N_e) the exact stiffness change with axial force
(proposal 0062 §2, `stability_functions.jl`) and N_e the most compressive end of
−[R_e (K_e u_e + Q_e)]₁ and [R_e (K_e u_e + Q_e)]₇ (0062 Q2; tension positive). The two ends
differ by a constant in u, so ∂N_e/∂u_e is the same for either. The implicit function
theorem gives J du/dp = −∂r/∂p with the exact Jacobian

    r(u, p) = (S(p) + Kg(N(u, p), p)) u − (P − Pf(N(u, p), p)),

    J = ∂r/∂u = S + Kg + Σ_e L_eᵀ ((∂ΔK_e/∂N) u_e + ∂Q_e/∂N)(∂N_e/∂u_e)ᵀ L_e,   ∂N_e/∂u_e = −(R_e K_e)[1, :]ᵀ,

Pf(N) the member loads' fixed-end forces at each element's N (0062 §2.6, §3; Pf at N = 0
is the first-order Pf), the last term ∂(Kg u − F)/∂N · dN/du (∂ΔK_e/∂N analytic,
`_local_ΔK!(…; deriv = true)`; ∂Q_e/∂N by one dual evaluation of the exact kernel,
`_load_q_shift_dN`). It is one rank-one 12×12 block per element (same
sparsity as S) and makes J non-symmetric, so it is factored by LU (UMFPACK) on the free
DOFs, once per call, with one multi-right-hand-side solve. The right-hand side is

    −∂r/∂p = (dF/dp − dS/dp u) − Σ_e L_eᵀ (∂_p(Kg_e) u_e + ∂_p(Q_e(N) − Q_e)),

the first part from `_foreach_rhs` (dF/dp with the first-order Pf), the second one dual
evaluation per element whose L, R, K_e or Q_e the seed moves, at fixed u (N_e dual, so the
change of N with p is in both terms; `_exact_q_shift_global`).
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
    _pdelta_jacobian(model::Model, u) -> (J, r, F, Jn)

On the free DOFs: the exact Jacobian J of the P-Δ residual at u (see the file header),
the residual r = (S + Kg(N(u)))u − F and the load F = P − Pf(N(u)) (the member loads'
fixed-end forces at each element's N, 0062 §2.6); `Jn` the same Jacobian over all DOFs (its
restrained rows are the reactions' ∂/∂u). N is computed from u, not read from the stored
forces.
"""
function _pdelta_jacobian(model::Model, u::Vector{Float64})
    n = model.nDOFs
    rows = Int[]; cols = Int[]; vals = Float64[]
    res = model.S * u
    Kg, Kh, ws = Matrix{Float64}(undef, 12, 12), Matrix{Float64}(undef, 12, 12), _kg_scratch()
    eloads = get_elemental_loads(model)
    dq, dPf = Vector{Float64}(undef, 12), zeros(n)
    for el in model.frame_elements
        _pdelta_element!(rows, cols, vals, res, dPf, el, u, Kg, Kh, ws, eloads[el.elementID], dq)
    end
    fr = model.freeDOFs
    Jn = model.S + sparse(rows, cols, vals, n, n)
    F = model.P[fr] .- model.Pf[fr] .- dPf[fr]
    return Jn[fr, fr], res[fr] .- F, F, Jn
end

"""One frame element's part of `_pdelta_jacobian` (function barrier): its block
ΔK_e + ((∂ΔK_e/∂N) u_e + ∂Q_e/∂N)(∂N_e/∂u_e)ᵀ appended to the triplets, Kg_e u_e added to `res` and
Q_e(N) − Q_e (its member loads `loads`, [`_load_q_shift!`](@ref) into the 12-vector `dq`) to
`dPf`. `Kg`,
`Kh` (12×12) and the scratch `ws` ([`_kg_scratch`](@ref)) are the loop's buffers for the two
geometric stiffnesses (register A-709)."""
function _pdelta_element!(rows::Vector{Int}, cols::Vector{Int}, vals::Vector{Float64},
                          res::Vector{Float64}, dPf::Vector{Float64}, el::Element, u::Vector{Float64},
                          Kg::Matrix{Float64}, Kh::Matrix{Float64}, ws::_KgScratch, loads,
                          dq::Vector{Float64})
    gid = el.globalID
    ue = u[gid]
    RK1 = vec(el.R[1:1, :] * el.K)                   # (R K)[1, :]; (R K)[7, :] = −(R K)[1, :]
    N = min(-(dot(RK1, ue) + dot(view(el.R, 1, :), el.Q)),   # most compressive end (0062 Q2)
            dot(vec(el.R[7:7, :] * el.K), ue) + dot(view(el.R, 7, :), el.Q))
    _frame_Kg_global!(Kg, el, N, ws)                 # ΔK_e(N), geometric_stiffness(el, N)
    g = _frame_Kg_global!(Kh, el, N, ws; deriv = true) * ue   # (∂ΔK_e/∂N) u_e
    isempty(loads) || (g .+= _load_q_shift_dN(el, loads, N))   # + ∂Q_e/∂N (0062 §3)
    B = Kg .- g * transpose(RK1)                     # ΔK_e + ((∂ΔK_e/∂N) u_e + ∂Q_e/∂N)(∂N/∂u_e)ᵀ
    res[gid] .+= Kg * ue
    dPf[gid] .+= _load_q_shift!(dq, el, loads, N)
    for b in 1:12, a in 1:12
        push!(rows, gid[a]); push!(cols, gid[b]); push!(vals, B[a, b])
    end
    return nothing
end

"""−∂_p(Kg_e) u_e − ∂_p(Q_e(N) − Q_e) of one frame element at fixed u (its member loads
`loads`), subtracted into `r` (function barrier)."""
function _pdelta_dKg_rhs!(r::AbstractVector{Float64}, el::Element, idx::_SeedIndex,
                          u::Vector{Float64}, dQe::Union{Nothing, Vector{Float64}}, buf::_FrameKBuffers,
                          loads)
    gid = el.globalID
    ue = u[gid]
    N = _dual_axial_force(el, idx, ue, dQe, buf)
    Xs, Xe = _frame_dual_ends(el, idx)
    P = _frame_dual_props(el, idx)
    @views r[gid] .-= _tangent_part.(_frame_Kg_global(el, Xs, Xe, N, P...) * ue)
    for load in loads                                 # − ∂_p(Q_e(N) − Q_e), 0062 §3
        load isa ElementLoad || continue
        mag = _dual_magnitude(load, get(idx.loads, load, _ZERO_LOAD_SEED), idx)
        @views r[gid] .-= _tangent_part.(_exact_q_shift_global(load, Xs, Xe, mag, P, N))
    end
    return nothing
end

"""
    pdelta_tangent(model::Model, u::Vector{Float64}, seeds::AbstractVector{ParameterSeed})
        -> Matrix{Float64}

Tangent-mode sensitivities du/dp of the converged P-Δ state of a frame-only `Model`:
column j is du/dp_j over all `nDOFs` (zero on fixed DOFs), for `u = model.u` after
`solve_pdelta!(model; tol)` with a tight `tol`, from

    J du/dp = dF/dp − dS/dp u − ∂_p(Kg) u − ∂_p(Pf(N) − Pf),      J = S + Kg + ∂(Kg u + Pf(N))/∂N · ∂N/∂u,

the exact Jacobian of the P-Δ residual (non-symmetric; factored once by LU on the free
DOFs and solved for all seeds at once). Kg and the member loads' fixed-end forces Pf(N)
(0062 §3) include the change of each axial force with p and with u. Seeds: node coordinates, frame section properties and load magnitudes (as
`displacement_tangent`). Requires `using ForwardDiff`.

Throws an `ArgumentError` when the state is not converged: the relative residual
‖(S + Kg(N(u)))u − F‖/‖F‖ exceeds `_PDELTA_RESIDUAL_RTOL` (rerun `solve_pdelta!` with a
smaller `tol`); when the loads changed after assembly, the element forces were not
post-processed from u, or a touched element's stored stiffness is stale; for a model
with shell elements or non-`Element` frames; and for the seed errors of
`displacement_tangent`.
"""
function pdelta_tangent(model::Model, u::Vector{Float64}, seeds::AbstractVector{ParameterSeed})
    J, st = _pdelta_setup(model, u, seeds, "pdelta_tangent")
    rhs = zeros(model.nDOFs, length(seeds))
    for (j, s) in enumerate(seeds)
        _pdelta_rhs!(view(rhs, :, j), model, st, s, u)
    end
    fr = model.freeDOFs
    du = zeros(model.nDOFs, length(seeds))
    du[fr, :] = lu(J) \ rhs[fr, :]
    return du
end

"""
    pdelta_adjoint(model::Model, u::Vector{Float64}, dJdu::AbstractVector,
                   seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}

Adjoint of [`pdelta_tangent`](@ref): entry j is `dJ/dp_j = (∂J/∂u)ᵀ du/dp_j` for a scalar
J of the converged P-Δ displacements, `dJdu = ∂J/∂u` over all `nDOFs` (entries on fixed
DOFs are ignored), from one transposed solve on the LU of the same exact Jacobian,

    Jᵀ λ = ∂J/∂u (free DOFs),      dJ/dp_j = λᵀ (dF/dp_j − dS/dp_j u − ∂_{p_j}(Kg) u − ∂_{p_j}(Pf(N) − Pf)),

with each seed's right-hand side the tangent's (`_pdelta_rhs!`, one function), not stored.
An explicit dependence of J on p is not included. Same requirements and errors as
`pdelta_tangent`; `DimensionMismatch` when `dJdu` is not of length `nDOFs`.
"""
function pdelta_adjoint(model::Model, u::Vector{Float64}, dJdu::AbstractVector{<:Real},
                        seeds::AbstractVector{ParameterSeed})
    length(dJdu) == model.nDOFs || throw(DimensionMismatch(
        "pdelta_adjoint: dJdu has length $(length(dJdu)); the model has $(model.nDOFs) DOFs."))
    J, st = _pdelta_setup(model, u, seeds, "pdelta_adjoint")
    fr = model.freeDOFs
    λ = zeros(model.nDOFs)
    λ[fr] = transpose(lu(J)) \ Vector{Float64}(dJdu[fr])
    r = zeros(model.nDOFs)
    out = zeros(length(seeds))
    for (j, s) in enumerate(seeds)
        fill!(r, 0.0)
        _pdelta_rhs!(r, model, st, s, u)
        out[j] = dot(λ, r)
    end
    return out
end

"""The checks of `pdelta_tangent` and `pdelta_adjoint`, the exact Jacobian `J` on the free
DOFs, and the sensitivity state `(ctx, lidx, buf)` their right-hand sides need (with the
elements' loads `eloads` and the full Jacobian `Jn`)."""
function _pdelta_setup(model::Model, u::Vector{Float64}, seeds::AbstractVector{ParameterSeed},
                       who::String)
    _require_tangent_backend()
    model.processed || throw(ArgumentError("$who: process! the model and run solve_pdelta! first."))
    _check_frames_only(model, who)
    length(u) == model.nDOFs || throw(DimensionMismatch(
        "$who: u has length $(length(u)); the model has $(model.nDOFs) DOFs."))
    _check_load_record(model)
    _check_springs_assembled(model)                   # the Jacobian reads S
    J, res, F, Jn = _pdelta_jacobian(model, u)
    ρ = norm(res) / norm(F)
    ρ <= _PDELTA_RESIDUAL_RTOL || throw(ArgumentError(
        "$who: u is not a converged P-Δ state of the model as it is now: relative " *
        "residual ‖(S + Kg(N(u)))u − F‖/‖F‖ = $ρ > $(_PDELTA_RESIDUAL_RTOL). Rerun " *
        "solve_pdelta! with a smaller tol (e.g. tol = 1e-10) and pass its model.u."))
    ctx = _SensContext(model.nodes, _sens_elements(model))
    lidx = any(_may_touch_loads, seeds) ? _LoadIndex(model.loads) : nothing
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    return J, (ctx = ctx, lidx = lidx, buf = buf, eloads = get_elemental_loads(model), Jn = Jn)
end

"""The P-Δ right-hand side of seed `s`, `dF/dp − (dS/dp) u − ∂_p(Kg) u − ∂_p(Pf(N) − Pf)` over all DOFs,
added into `r` (zeroed by the caller)."""
function _pdelta_rhs!(r::AbstractVector{Float64}, model::Model, st, s::ParameterSeed,
                      u::Vector{Float64})
    ctx, lidx, buf = st.ctx, st.lidx, st.buf
    _foreach_rhs(ctx, lidx, s, u, buf) do gid, v, _
        @views r[gid] .+= v                           # dF/dp − (dS/dp) u
    end
    idx = _SeedIndex(s)
    dQ = _dQ_by_element(lidx, s, idx)
    ks = _touched_elements(ctx, s, "model")
    for el in keys(dQ)
        push!(ks, ctx.elem_pos[el])
    end
    for k in unique!(sort!(ks))                       # − ∂_p(Kg_e) u_e at fixed u
        ctx.elems[k] isa Spring && continue           # a spring has no geometric stiffness
        el = ctx.elems[k]::Element
        _pdelta_dKg_rhs!(r, el, idx, u, get(dQ, el, nothing), buf, st.eloads[el.elementID])
    end
    return r
end

# -----------------------------------------------------------------------------
# Second-order demands (0062 §5.2, register A-468)
# -----------------------------------------------------------------------------

"""The `RecoveryRow` quantities defined on a P-Δ state: node, spring and frame-member rows
(the P-Δ derivatives are frames-only)."""
const _PDELTA_ROWS = (:u, :reaction, :spring_force, _FORCE_ROWS..., :deflection)

"""The row checks of the P-Δ demand derivatives: `recovery_map`'s ([`_check_row`](@ref)) on
the model's free DOFs, after refusing shell and `:cut` rows."""
function _check_pdelta_rows(model::Model, rows::AbstractVector{RecoveryRow}, who::String)
    for (r, row) in enumerate(rows)
        row.quantity in _PDELTA_ROWS || throw(ArgumentError(
            "$who: row $r (:$(row.quantity)): only node, spring and frame-member rows are " *
            "defined on a P-Δ state (frames only, 0062 §5.2)."))
        _check_row(model, model.freeDOFs, row, r, 0, who)
    end
    return nothing
end

"""Frame element `el` at the dual geometry and section of seed `idx` for
[`_pdelta_member_row`](@ref): [`_dual_member`](@ref)'s `K`, `Rm`, `ep`, and the dual end
positions and section the second-order terms read."""
function _pdelta_row_element(el::Element, idx::_SeedIndex, buf::_FrameKBuffers)
    gm = _dual_member(el, idx, buf)
    Xs, Xe = _frame_dual_ends(el, idx)
    return (K = gm.K, Rm = gm.Rm, ep = gm.ep, Xs = Xs, Xe = Xe, P = _frame_dual_props(el, idx))
end

"""
    _pdelta_member_row(row, el, g, u_e, loads, idx, dQe, buf, sc) -> value

Member row `row` of `el` on a P-Δ state, generic in the number type: the second-order kernel
of [`_internal_forces!`](@ref) (its `N, dout` form, A-469: end forces from
`(K + ΔK_e(N))u_e + Q_e(N)`, moments of the deformed free body) or, for `:deflection`,
[`_deflections_exact!`](@ref), at the axial force N of `u_e` (`_dual_axial_force`, the most
compressive end; `dQe` its Q_e's tangent). `g` is the element at the seed's dual geometry and
section ([`_pdelta_row_element`](@ref)), `u_e` plain or dual, each load at its dual data. With
no seed and plain `u_e` it is the value `_internal_forces!` reports on the state.
"""
function _pdelta_member_row(row::RecoveryRow, el::Element, g, u_e::AbstractVector, loads,
                            idx::_SeedIndex, dQe::Union{Nothing, Vector{Float64}},
                            buf::_FrameKBuffers, sc)
    N = _dual_axial_force(el, idx, u_e, dQe, buf)
    magof(l) = _dual_magnitude(l, get(idx.loads, l, _ZERO_LOAD_SEED), idx)
    sc.xs[1] = row.ξ * g.ep.L
    q = row.quantity
    q === :deflection && return _deflection_entry(
        _deflections_exact!(sc.dout, el, u_e, loads, sc.xs, sc.ws, N, g.Rm, g.ep, magof), row.k, g.Rm)
    Ku = g.K * u_e .+ _frame_Kg_global(el, g.Xs, g.Xe, N, g.P...) * u_e
    for load in loads                                # + Q_e(N) − Q_e (0062 §2.6)
        load isa ElementLoad && (Ku .+= _exact_q_shift_global(load, g.Xs, g.Xe, magof(load), g.P, N))
    end
    M = _force_entry(_internal_forces_Ku!(sc.fo, el, Ku, loads, sc.xs, sc.ws, g.Rm, g.ep, magof), q)
    (q === :Mz || q === :My) || return M
    D = _deflections_exact!(sc.dout, el, u_e, loads, sc.xs, sc.ws, N, g.Rm, g.ep, magof)
    return q === :Mz ? M + N * (D.Dy[1] - sc.ws.a[2]) : M + N * (D.Dz[1] - sc.ws.a[3])
end

"""Whether seed `idx` moves member `el`'s row at fixed u: a node of `el`, its section, or one
of its loads (`dQ` the seed's fixed-end-force changes by element)."""
_pdelta_row_touched(el::Element, idx::_SeedIndex, loads, dQ) =
    haskey(idx.frames, el) || _seed_of(idx, el.nodeStart) != _ZERO3 ||
    _seed_of(idx, el.nodeEnd) != _ZERO3 || haskey(dQ, el) || any(l -> haskey(idx.loads, l), loads)

"""
    pdelta_demand_tangent(model::Model, rows::AbstractVector{RecoveryRow},
                          seeds::AbstractVector{ParameterSeed}) -> Matrix{Float64}

Tangent of the demands of the converged P-Δ state `model.u` of a frame-only `Model` (after
`solve_pdelta!(model; tol)` with a tight `tol`): entry (r, j) is dD_r/dp_j, D_r the value
of row `rows[r]` (a [`RecoveryRow`](@ref): `:u`, `:reaction`, `:spring_force`, member force
and `:deflection` rows) on that state (0062 §5.2, A-468):

- `:u`: u[d]; `:spring_force`: −k u at the spring's DOF;
- `:reaction`: ((S + ΔK(N))u − (P − Pf(N)))[d], as `solve_pdelta!` writes the reactions;
- member force rows: the second-order kernel of `_internal_forces!` (end forces from
  `(K + ΔK_e(N))u_e + Q_e(N)` and the moments of the deformed free body, A-469);
  `:deflection` rows: the exact field `_deflections_exact!` (0062 §2.7); N the element's
  axial force from u.

`dD/dp = ∂D/∂p|_u + D_u du/dp`, with du/dp from the exact Jacobian as [`pdelta_tangent`](@ref)
(one LU, all seeds), and each member row evaluated once in dual numbers with u_e + (du_e/dp)ε,
the element's geometry, section and loads dual in the seed and N dual through both (the
production kernels, generic). A reaction row is the residual's restrained row: `Jn[d, :]·du/dp
− rhs[d]`. Seeds as `pdelta_tangent`. Throws `ArgumentError` for the errors of
`pdelta_tangent`, the row errors of `recovery_map`, and shell or `:cut` rows. Requires
`using ForwardDiff`.
"""
function pdelta_demand_tangent(model::Model, rows::AbstractVector{RecoveryRow},
                               seeds::AbstractVector{ParameterSeed})
    who = "pdelta_demand_tangent"
    u = model.u
    J, st = _pdelta_setup(model, u, seeds, who)
    _check_pdelta_rows(model, rows, who)
    n, ns = model.nDOFs, length(seeds)
    rhs = zeros(n, ns)
    for (j, s) in enumerate(seeds)
        _pdelta_rhs!(view(rhs, :, j), model, st, s, u)
    end
    fr = model.freeDOFs
    du = zeros(n, ns)
    du[fr, :] = lu(J) \ rhs[fr, :]
    Jdu = st.Jn * du
    sc = _dual_row_scratch(typeof(_tangent_number(0.0, 0.0)))
    dD = zeros(length(rows), ns)
    for (j, s) in enumerate(seeds)
        idx = _SeedIndex(s)
        dQ = _dQ_by_element(st.lidx, s, idx)
        elems = IdDict{Element, Any}()               # each element at the seed's dual data
        for (r, row) in enumerate(rows)
            q = row.quantity
            if q === :u || q === :reaction
                d = model.nodes[row.target].globalID[row.k]
                dD[r, j] = q === :u ? du[d, j] : Jdu[d, j] - rhs[d, j]
            elseif q === :spring_force
                sp = model.springs[row.target]
                d = sp.globalID[row.k]
                dk = get(idx.springs, sp, nothing)
                dD[r, j] = -sp.stiffness[row.k] * du[d, j] - (dk === nothing ? 0.0 : dk[row.k] * u[d])
            else
                el = model.frame_elements[row.target]::Element
                gid = el.globalID
                g = get!(() -> _pdelta_row_element(el, idx, st.buf), elems, el)
                ue = [_tangent_number(u[gid[a]], du[gid[a], j]) for a in 1:12]
                dD[r, j] = _tangent_part(_pdelta_member_row(row, el, g, ue, st.eloads[el.elementID],
                                                            idx, get(dQ, el, nothing), st.buf, sc))
            end
        end
    end
    return dD
end

"""
    pdelta_demand_adjoint(model::Model, rows::AbstractVector{RecoveryRow},
                          W::AbstractVector{<:Real}, seeds::AbstractVector{ParameterSeed})
        -> Vector{Float64}

Adjoint of [`pdelta_demand_tangent`](@ref): entry j is `Σ_r W[r] dD_r/dp_j`, the derivative
of the scalar `Σ W ⊙ D` for every seed (0062 §5.2): one transposed solve on the LU of the
exact Jacobian, `Jᵀλ = D_uᵀW` (free DOFs), and per seed

    Σ_r W[r] ∂D_r/∂p|_u + λᵀ(−∂r/∂p),

the second term each seed's P-Δ right-hand side (`_pdelta_rhs!`, as `pdelta_adjoint`). D_u of a
member row is 12 dual evaluations of its kernel (one per DOF of the element, N dual through
u_e); of a reaction row, the restrained row of the full Jacobian; its ∂_p is −rhs[d]. Same
seeds, requirements and errors as the tangent; `DimensionMismatch` when `W` is not of length
`length(rows)`. Requires `using ForwardDiff`.
"""
function pdelta_demand_adjoint(model::Model, rows::AbstractVector{RecoveryRow},
                               W::AbstractVector{<:Real}, seeds::AbstractVector{ParameterSeed})
    who = "pdelta_demand_adjoint"
    length(W) == length(rows) || throw(DimensionMismatch(
        "$who: W has length $(length(W)); there are $(length(rows)) rows."))
    u = model.u
    J, st = _pdelta_setup(model, u, seeds, who)
    _check_pdelta_rows(model, rows, who)
    n = model.nDOFs
    gu, wres = zeros(n), zeros(n)                    # D_uᵀW; W of the reaction rows at their DOFs
    sc = _dual_row_scratch(typeof(_tangent_number(0.0, 0.0)))
    idx0 = _SeedIndex(ParameterSeed())
    for (r, row) in enumerate(rows)
        w = Float64(W[r])
        w == 0 && continue
        q = row.quantity
        if q === :u || q === :reaction
            d = model.nodes[row.target].globalID[row.k]
            q === :u ? (gu[d] += w) : (wres[d] += w)
        elseif q === :spring_force
            sp = model.springs[row.target]
            gu[sp.globalID[row.k]] -= w * sp.stiffness[row.k]
        else
            el = model.frame_elements[row.target]::Element
            gid = el.globalID
            g = _pdelta_row_element(el, idx0, st.buf)
            for i in 1:12
                ue = [_tangent_number(u[gid[a]], a == i ? 1.0 : 0.0) for a in 1:12]
                gu[gid[i]] += w * _tangent_part(_pdelta_member_row(row, el, g, ue,
                    st.eloads[el.elementID], idx0, nothing, st.buf, sc))
            end
        end
    end
    gu .+= transpose(st.Jn) * wres                   # the reaction rows' D_u
    fr = model.freeDOFs
    λ = zeros(n)
    λ[fr] = transpose(lu(J)) \ gu[fr]
    λ .-= wres                                       # the reaction rows' ∂_p: −rhs[d]
    out = zeros(length(seeds))
    rr = zeros(n)
    for (j, s) in enumerate(seeds)
        fill!(rr, 0.0)
        _pdelta_rhs!(rr, model, st, s, u)
        out[j] = dot(λ, rr)
        idx = _SeedIndex(s)
        dQ = _dQ_by_element(st.lidx, s, idx)
        elems = IdDict{Element, Any}()
        for (r, row) in enumerate(rows)              # Σ W ∂D/∂p at fixed u
            w = Float64(W[r])
            (w == 0 || row.quantity in (:u, :reaction)) && continue
            if row.quantity === :spring_force
                sp = model.springs[row.target]
                dk = get(idx.springs, sp, nothing)
                dk === nothing || (out[j] -= w * dk[row.k] * u[sp.globalID[row.k]])
                continue
            end
            el = model.frame_elements[row.target]::Element
            loads = st.eloads[el.elementID]
            _pdelta_row_touched(el, idx, loads, dQ) || continue
            g = get!(() -> _pdelta_row_element(el, idx, st.buf), elems, el)
            out[j] += w * _tangent_part(_pdelta_member_row(row, el, g, view(u, el.globalID), loads,
                                                           idx, get(dQ, el, nothing), st.buf, sc))
        end
    end
    return out
end
