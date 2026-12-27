#=
P-Δ sensitivities: the derivative of the converged second-order state (register A-14)
====================================================================================

`pdelta_tangent` (src/Model/analysis/pdelta_sensitivity.jl). Checked against:
- the exact Jacobian J of the P-Δ residual vs a central-difference Jacobian of that
  residual (so the rank-one ∂Kg/∂N·∂N/∂u term is checked directly), and J ≠ S + Kg;
- Richardson-extrapolated central differences of `solve_pdelta!` converged to
  tol = 1e-12, for section, geometry and load seeds on an indeterminate portal frame;
- the converged-state threshold, the regression for the linear sensitivities after a
  P-Δ run, and the unsupported models.

Tolerances (ENGINEERING JUDGMENT, not from a code):
- J vs FD Jacobian: rtol = 1e-6 (Frobenius). The residual is quadratic in u (Kg linear in
  N, N linear in u), so central differences have no truncation error beyond round-off,
  ≈ eps·‖S‖‖u‖/h relative ≈ 1e-10 at the steps used (measured 5e-11).
- du/dp vs FD: Richardson R(h) = (4D(h/2) − D(h))/3 at relative step h = 1e-3 of
  states converged to a relative residual ≤ 1e-15: truncation O(h⁴) ≈ 1e-12, state error
  / h ≈ 1e-12; accepted only if R(h) and R(h/2) agree to 1e-7, then tangent vs R(h/2) at
  rtol = 1e-6 (max norm over the free DOFs, relative to the largest entry).
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using Unitful

const _PS_FD_RTOL = 1e-6
const _PS_FD_CONV_RTOL = 1e-7
const _PS_FD_STEP = 1e-3
const _PS_J_RTOL = 1e-6
const _PS_TOL = 1e-12            # solve_pdelta! tolerance for every state used here

_ps_maxrel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

function _ps_fd(f, p0)
    D(h) = (f(p0 + h) .- f(p0 - h)) ./ (2h)
    R(h) = (4 .* D(h / 2) .- D(h)) ./ 3
    h = _PS_FD_STEP * abs(p0)
    r1 = R(h); r2 = R(h / 2)
    return r2, _ps_maxrel(r1, r2) <= _PS_FD_CONV_RTOL
end

# Portal frame in the xz plane (as test_eigen_sensitivities.jl): columns and beam of two
# elements each, gravity point loads P on the knees, lateral load Hx, beam LineLoad w.
const _PS_TRIB_POS = [0.0, 0.3, 0.7, 1.0]
const _PS_TRIB_W = [0.5, 1.5, 1.2, 0.4]
const _PS_TRIB_DPOS = [0.0, 0.08, -0.05, 0.0]
const _PS_TRIB_DW = [0.2, -0.3, 0.4, 0.1]

# Ixc, Ixb: the in-plane inertias (the frame is in xz; Ic, Ib go to Iy, out of plane).
function _ps_portal(; Ic = 8e-5, Ib = 2e-4, Ixc = 3e-5, Ixb = 3e-5, Ac = 0.01, H = 4.0, W = 6.0, P = 8e5, Hx = 2e4,
                    w = -1e4, wc = nothing, rise = 0.0, trib = nothing, tol = _PS_TOL, solve = true)
    n = [Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed), Node(ustrip.(u"m", [0.0u"m", 0.0u"m", (H / 2)u"m"]), :free),
         Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H * u"m"]), :free), Node(ustrip.(u"m", [(W / 2)u"m", 0.0u"m", (H + rise) * u"m"]), :free),
         Node(ustrip.(u"m", [W * u"m", 0.0u"m", H * u"m"]), :free), Node(ustrip.(u"m", [W * u"m", 0.0u"m", (H / 2)u"m"]), :free),
         Node(ustrip.(u"m", [W * u"m", 0.0u"m", 0.0u"m"]), :fixed)]
    secc = Section(; A = Ac, E = 200e9, G = 80e9, Iz = Ixc, Iy = Ic, J = 1e-5, ρ = 7850.0)
    secb = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = Ixb, Iy = Ib, J = 1e-5, ρ = 7850.0)
    els = [Element(n[1], n[2], secc), Element(n[2], n[3], secc), Element(n[3], n[4], secb),
           Element(n[4], n[5], secb), Element(n[6], n[5], secc), Element(n[7], n[6], secc)]
    loads = Asap.AbstractLoad[NodeForce(n[3], ustrip.(u"N", [Hx * u"N", 0.0u"N", -P * u"N"])),
                              NodeForce(n[5], ustrip.(u"N", [0.0u"N", 0.0u"N", -P * u"N"])),
                              LineLoad(els[3], ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", w * u"N/m"])),
                              LineLoad(els[4], ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", w * u"N/m"]))]
    # Optional column LineLoad along the member axis (global z): its fixed-end forces
    # carry an axial part, so the seed reaches N through Q, not only through u.
    wc === nothing || append!(loads, [LineLoad(els[k], ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", wc * u"N/m"])) for k in (1, 2, 5, 6)])
    # Optional TributaryLoad on the first beam element, profile _PS_TRIB_* + (trib − 1)·d
    # (area F item 10: profile seeds; FD about trib = 1).
    trib === nothing || push!(loads, TributaryLoad(els[3], _PS_TRIB_POS .+ (trib - 1) .* _PS_TRIB_DPOS,
                                                   _PS_TRIB_W .+ (trib - 1) .* _PS_TRIB_DW, 6e3, (0.0, 0.0, -1.0)))
    model = Model(n, els, loads)
    process!(model)
    solve && solve_pdelta!(model; tol = tol, max_iter = 100)
    return model, els, n, loads
end
const _PS_COLS = [1, 2, 5, 6]

_ps_u(; kw...) = (m = _ps_portal(; kw...)[1]; m.u[m._freeDOFs])

@testset "P-Δ sensitivities (A-14)" begin
    @testset "Jacobian: exact J vs FD of the residual" begin
        model, _, _, _ = _ps_portal()
        J, res, F = Asap._pdelta_jacobian(model, model.u)
        @test norm(res) / norm(F) <= 1e-14                      # the state is converged
        fr = model._freeDOFs
        Jfd = zeros(length(fr), length(fr))
        for (c, i) in enumerate(fr)
            h = 1e-6 * max(abs(model.u[i]), 1e-6)
            up = copy(model.u); up[i] += h
            um = copy(model.u); um[i] -= h
            Jfd[:, c] = (Asap._pdelta_jacobian(model, up)[2] .- Asap._pdelta_jacobian(model, um)[2]) ./ (2h)
        end
        @test norm(Matrix(J) .- Jfd) <= _PS_J_RTOL * norm(Jfd)
        # The ∂Kg/∂N·∂N/∂u term matters here: S + Kg alone is off by more than 1e-3.
        SK = Matrix((model.S + assemble_geometric_stiffness(model))[fr, fr])
        @test norm(SK .- Jfd) > 1e-3 * norm(Jfd)
        @test !issymmetric(Matrix(J))
    end

    @testset "du/dp vs FD of the converged solve_pdelta!" begin
        model, els, n, loads = _ps_portal()
        # In-plane inertias (A-145: the out-of-plane Iy has du/dp ≈ 1e-17·u/I, round-off,
        # so an FD check on it compares noise with noise).
        seeds = [ParameterSeed(frames = [els[k] => (; Iz = 1.0) for k in _PS_COLS]),
                 ParameterSeed(frames = [els[k] => (; Iz = 1.0) for k in (3, 4)]),
                 ParameterSeed(frames = [els[k] => (; A = 1.0) for k in _PS_COLS]),
                 ParameterSeed(nodes = [n[2] => (0.0, 0.0, 0.5), n[3] => (0.0, 0.0, 1.0), n[4] => (0.0, 0.0, 1.0),
                                        n[5] => (0.0, 0.0, 1.0), n[6] => (0.0, 0.0, 0.5)]),
                 ParameterSeed(nodes = [n[4] => (0.5, 0.0, 0.0), n[5] => (1.0, 0.0, 0.0), n[6] => (1.0, 0.0, 0.0),
                                        n[7] => (1.0, 0.0, 0.0)]),
                 ParameterSeed(loads = [loads[3] => (0.0, 0.0, 1.0), loads[4] => (0.0, 0.0, 1.0)]),
                 ParameterSeed(loads = [loads[1] => (0.0, 0.0, -1.0), loads[2] => (0.0, 0.0, -1.0)]),
                 ParameterSeed(loads = [loads[1] => (1.0, 0.0, 0.0)])]
        refs = ((p -> _ps_u(Ixc = p), 3e-5), (p -> _ps_u(Ixb = p), 3e-5), (p -> _ps_u(Ac = p), 0.01),
                (p -> _ps_u(H = p), 4.0), (p -> _ps_u(W = p), 6.0), (p -> _ps_u(w = p), -1e4),
                (p -> _ps_u(P = p), 8e5), (p -> _ps_u(Hx = p), 2e4))
        du = pdelta_tangent(model, model.u, seeds)
        fr = model._freeDOFs
        @test all(iszero, du[model._fixedDOFs, :])
        for (j, (f, p0)) in enumerate(refs)
            ref, conv = _ps_fd(f, p0)
            @test conv
            # a strong oracle: the relative sensitivity |p du/dp| / |u| is not round-off
            @test maximum(abs, ref) * abs(p0) > 1e-3 * maximum(abs, model.u[fr])
            @test _ps_maxrel(du[fr, j], ref) <= _PS_FD_RTOL
        end
        # A column LineLoad along the member axis: the seed moves N through the fixed-end
        # forces Q as well as through u (the vertical beam load w has no axial Q).
        mc, _, _, lc = _ps_portal(wc = -5e4)
        duc = pdelta_tangent(mc, mc.u, [ParameterSeed(loads = [lc[k] => (0.0, 0.0, 1.0) for k in 5:8])])
        ref, conv = _ps_fd(p -> _ps_u(wc = p), -5e4)
        @test conv
        @test _ps_maxrel(duc[mc._freeDOFs, 1], ref) <= _PS_FD_RTOL
        # Gable rise (node 4 up): tilts both beam elements, which carry shear and moment, so
        # the seed moves N through dR·(K u + Q) as well as through K and u (the H and W
        # seeds move nodes along the members' axes only).
        mg, _, ng, _ = _ps_portal(rise = 0.3)
        dug = pdelta_tangent(mg, mg.u, [ParameterSeed(nodes = [ng[4] => (0.0, 0.0, 1.0)])])
        ref, conv = _ps_fd(p -> _ps_u(rise = p), 0.3)
        @test conv
        @test _ps_maxrel(dug[mg._freeDOFs, 1], ref) <= _PS_FD_RTOL
    end

    @testset "converged state required; linear tangents refuse the P-Δ u" begin
        # The default tol = 1e-3 leaves a relative residual of 1.5e-7 on this frame (2
        # iterations): refused, with a message to rerun with a smaller tol.
        model, els, _, _ = _ps_portal(tol = 1e-3)
        s = [ParameterSeed(frames = [els[1] => (; Iy = 1.0)])]
        err = try pdelta_tangent(model, model.u, s); nothing catch e; e end
        @test err isa ArgumentError && occursin("smaller tol", err.msg)
        model, els, _, _ = _ps_portal(tol = 1e-7)
        s = [ParameterSeed(frames = [els[1] => (; Iy = 1.0)])]
        @test pdelta_tangent(model, model.u, s) isa Matrix{Float64}
        # Regression (A-14): solve_pdelta! wrote model.u without invalidating it for the
        # linear sensitivities, which then differentiated the linear system at the
        # second-order u.
        @test_throws ArgumentError displacement_tangent(model, factor_stiffness(model), model.u, s)
        # A u that is not the converged state (the element forces do not match it).
        @test_throws ArgumentError pdelta_tangent(model, 1.001 .* model.u, s)
        # A load changed after the assembly.
        model.loads[1].value = model.loads[1].value .* 1.01
        @test_throws ArgumentError pdelta_tangent(model, model.u, s)
        @test_throws DimensionMismatch pdelta_tangent(model, model.u[1:end-1], s)
    end

    @testset "unsupported models" begin
        # Shell elements: no generic shell geometric stiffness.
        grid = [Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), x == 0 ? :fixed : :free) for x in 0.0:1.0:2.0, y in 0.0:1.0:1.0]
        shells = ShellTri3[]
        for i in 1:2
            a, b, c, d = grid[i, 1], grid[i + 1, 1], grid[i + 1, 2], grid[i, 2]
            push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
            push!(shells, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        end
        beam = Element(grid[1, 1], grid[3, 1], Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 3e-5, Iy = 8e-5, J = 1e-5, ρ = 7850.0))
        mixed = Model(collect(vec(grid)), [beam], shells,
                      Asap.AbstractLoad[NodeForce(grid[3, 2], ustrip.(u"N", [-1e3u"N", 0.0u"N", -1e3u"N"]))])
        solve_pdelta!(mixed; tol = 1e-12)
        @test_throws ArgumentError pdelta_tangent(mixed, mixed.u, [ParameterSeed(frames = [beam => (; Iy = 1.0)])])
    end
end

# pdelta_adjoint (area F, derivatives_plan §4.3 item 6): one transposed solve on the LU of
# the exact Jacobian. Oracles: the FD-checked tangent contracted with ∂J/∂u (1e-10; entries
# of ∂J/∂u on fixed DOFs must be ignored), and the Richardson difference of J = wᵀu_free.
@testset "P-Δ adjoint (area F)" begin
    for (kw, seedf) in (((;), (els, n, loads) -> [
                            ParameterSeed(frames = [els[k] => (; Iz = 1.0) for k in _PS_COLS]),
                            ParameterSeed(frames = [els[k] => (; A = 1.0) for k in _PS_COLS]),
                            ParameterSeed(nodes = [n[4] => (0.5, 0.0, 0.0), n[5] => (1.0, 0.0, 0.0),
                                                   n[6] => (1.0, 0.0, 0.0), n[7] => (1.0, 0.0, 0.0)]),
                            ParameterSeed(loads = [loads[1] => (1.0, 0.0, 0.0)])]),
                        ((; wc = -5e4), (els, n, loads) -> [ParameterSeed(loads = [loads[k] => (0.0, 0.0, 1.0) for k in 5:8])]),
                        ((; rise = 0.3), (els, n, loads) -> [ParameterSeed(nodes = [n[4] => (0.0, 0.0, 1.0)])]))
        model, els, n, loads = _ps_portal(; kw...)
        seeds = seedf(els, n, loads)
        w = sin.(1:model.nDOFs)                      # nonzero on fixed DOFs too
        du = pdelta_tangent(model, model.u, seeds)
        g = pdelta_adjoint(model, model.u, w, seeds)
        ref = [dot(w[model._freeDOFs], du[model._freeDOFs, j]) for j in eachindex(seeds)]
        @test minimum(abs, ref) > 0
        @test g ≈ ref rtol = 1e-10
    end
    model, els, n, loads = _ps_portal()
    w = cos.(1:length(model._freeDOFs))
    wf = zeros(model.nDOFs); wf[model._freeDOFs] = w
    # Seeds that move the in-plane state (the column Iy here is the out-of-plane inertia).
    g = pdelta_adjoint(model, model.u, wf, [ParameterSeed(frames = [els[k] => (; A = 1.0) for k in _PS_COLS]),
                                            ParameterSeed(loads = [loads[1] => (1.0, 0.0, 0.0)])])
    for (j, (fun, p0)) in enumerate(((p -> [dot(w, _ps_u(Ac = p))], 0.01), (p -> [dot(w, _ps_u(Hx = p))], 2e4)))
        ref, conv = _ps_fd(fun, p0)
        @test conv
        @test _ps_maxrel(g[j:j], ref) <= _PS_FD_RTOL
    end
    @test_throws DimensionMismatch pdelta_adjoint(model, model.u, wf[1:end - 1], [ParameterSeed(frames = [els[1] => (; Iy = 1.0)])])
    @test_throws ArgumentError pdelta_adjoint(model, 1.001 .* model.u, wf, [ParameterSeed(frames = [els[1] => (; Iy = 1.0)])])
end

# Area F item 10: a TributaryLoad profile seed on the P-Δ tangent and adjoint. Oracles:
# Richardson differences of the converged solve_pdelta!, and the tangent contracted (1e-10).
@testset "P-Δ: TributaryLoad profile seed (area F)" begin
    model, els, n, loads = _ps_portal(trib = 1.0)
    s = [ParameterSeed(loads = [loads[end] => (; positions = _PS_TRIB_DPOS, widths = _PS_TRIB_DW)])]
    du = pdelta_tangent(model, model.u, s)
    ref, conv = _ps_fd(p -> _ps_u(trib = p), 1.0)
    @test conv
    @test _ps_maxrel(du[model._freeDOFs, 1], ref) <= _PS_FD_RTOL
    w = cos.(1:model.nDOFs)
    @test pdelta_adjoint(model, model.u, w, s)[1] ≈ dot(w, du[:, 1]) rtol = 1e-10
end
