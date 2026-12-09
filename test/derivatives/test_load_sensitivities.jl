#=
Sensitivities with geometry-, section- and magnitude-dependent loads (dF/dp ≠ 0)
================================================================================

`displacement_tangent` / `displacement_adjoint` with every Asap load type, checked
end to end against finite differences (FD) of the full production solve (the model
rebuilt at the perturbed parameter and `solve!`d), against closed forms, and adjoint
against tangent.

Tolerances (ENGINEERING JUDGMENT, not from a code), stated before the runs:
- tangent vs FD: rtol = 1e-6 (2-norm over the whole du column). Reference: central
  differences D(h) at relative step h = 1e-3, Richardson-extrapolated,
  R(h) = (4 D(h/2) − D(h)) / 3, truncation O(h⁴) ≈ 1e-12 relative and round-off
  ≈ eps/h ≈ 1e-13 relative (times conditioning); accepted only if R(h) and R(h/2)
  agree to rtol = 1e-7. (As test_implicit_adjoint.jl.)
- adjoint vs tangent: rtol = 1e-8 (both exact; they differ by round-off of order
  eps·cond(K_ff)).
- tangent vs closed form: rtol = 1e-9. A simply supported Euler–Bernoulli beam of two
  cubic elements under a uniform load with consistent (fixed-end) nodal forces has
  exact nodal displacements, so only round-off separates the discrete model from
  5wL⁴/(384EI), and the tangent is the exact derivative of the discrete model.
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using Random
using Unitful

const _LS_FD_RTOL = 1e-6
const _LS_FD_CONV_RTOL = 1e-7
const _LS_FD_STEP = 1e-3
const _LS_AJ_RTOL = 1e-8
const _LS_CF_RTOL = 1e-9

"""Richardson-extrapolated central FD of `u_at(v)` at `v0`; also returns the convergence check."""
function _ls_fd(u_at, v0)
    D(h) = (u_at(v0 + h) .- u_at(v0 - h)) ./ (2h)
    R(h) = (4 .* D(h / 2) .- D(h)) ./ 3
    h = _LS_FD_STEP * abs(v0)
    r1 = R(h); r2 = R(h / 2)
    return r2, isapprox(r1, r2; rtol = _LS_FD_CONV_RTOL)
end

function _ls_check(model, seeds, u_at, p0)
    du = displacement_tangent(model, factor_stiffness(model), model.u, seeds)
    c = randn(Xoshiro(20261203), model.nDOFs)
    g = displacement_adjoint(model, factor_stiffness(model), model.u, c, seeds)
    for j in eachindex(seeds)
        @test maximum(abs, du[:, j]) > 0
        ref, converged = _ls_fd(v -> u_at(j, v), p0[j])
        @test converged
        @test isapprox(du[:, j], ref; rtol = _LS_FD_RTOL)
        @test isapprox(g[j], dot(c, du[:, j]); rtol = _LS_AJ_RTOL)
    end
    return du
end

# -----------------------------------------------------------------------------
# (a) Frame: every element load type, mixed releases
# -----------------------------------------------------------------------------
# p = (span S, beam-1 area A, storey height H, line load w_z, gravity factor g of
#      beam 1, tributary pressure q, point load P_z, nodal force F_x)
const _LS_FRAME_P0 = (4.0, 0.012, 3.2, -1500.0, 9.81, 2400.0, -3000.0, 800.0)

function _ls_frame(p)
    S, A1, H, wz, g1, q, Pz, Fx = p
    N(x, y, z, f = :free) = Node([x * u"m", y * u"m", z * u"m"], f)
    b1, b2, b3 = N(0.0, 0.0, 0.0, :fixed), N(S, 0.0, 0.0, :fixed), N(S, 2.5, 0.0, :fixed)
    t1, t2, t3 = N(0.0, 0.0, H), N(S, 0.0, H), N(S, 2.5, H)
    sec(A) = Section(A * u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
    cols = [Element(b1, t1, sec(0.02), :col), Element(b2, t2, sec(0.02), :col), Element(b3, t3, sec(0.02), :col)]
    cols[1].Ψ = 0.2
    beam1 = Element(t1, t2, sec(A1), :beam); beam1.Ψ = 0.3
    beam2 = Element(t2, t3, sec(0.01), :beam; release = :fixedfree)
    loads = Asap.AbstractLoad[
        LineLoad(beam1, [0.0, 200.0, wz]u"N/m"),
        GravityLoad(beam1, g1 * u"m/s^2"),
        PointLoad(beam1, 0.35, [0.0, 0.0, Pz]u"N"),
        TributaryLoad(beam2, [0.0, 0.4, 1.0], [0.6, 1.4, 0.3]u"m", q * u"Pa"),
        GravityLoad(beam2, 9.81u"m/s^2"),
        GravityLoad(cols[2], 9.81u"m/s^2"),
        NodeForce(t1, [Fx, 0.0, 0.0]u"N"),
    ]
    model = Model([b1, b2, b3, t1, t2, t3], [cols; beam1; beam2], loads)
    solve!(model)
    assert_equilibrium(model)
    return (; model, base = (b1, b2, b3), top = (t1, t2, t3), beam1, beam2, cols, loads)
end

function _ls_frame_seeds(h)
    b1, b2, b3 = h.base; t1, t2, t3 = h.top
    return [ParameterSeed(nodes = [n => (1.0, 0.0, 0.0) for n in (b2, b3, t2, t3)]),   # span
            ParameterSeed(frames = [h.beam1 => (; A = 1.0)]),                            # A
            ParameterSeed(nodes = [n => (0.0, 0.0, 1.0) for n in (t1, t2, t3)]),       # height
            ParameterSeed(loads = [h.loads[1] => (0.0, 0.0, 1.0)]),
            ParameterSeed(loads = [h.loads[2] => 1.0]),
            ParameterSeed(loads = [h.loads[4] => 1.0]),
            ParameterSeed(loads = [h.loads[3] => (0.0, 0.0, 1.0)]),
            ParameterSeed(loads = [h.loads[7] => (1.0, 0.0, 0.0)])]
end

# -----------------------------------------------------------------------------
# (b) Shell strip: AreaLoad on nodes + SelfWeight
# -----------------------------------------------------------------------------
# p = (thickness t, strip length Lx, interior node y, free-node height z, pressure)
const _LS_SHELL_P0 = (0.2, 3.0, 1.0, 0.15, 5000.0)

function _ls_strip(p)
    t, Lx, y2, z4, pr = p
    grid = [Node([x * Lx / 3 * u"m", (x == 1.0 && y == 1.0 ? y2 : y) * u"m",
                  (x == 3.0 && y == 0.0 ? z4 : 0.0) * u"m"], x == 0 ? :fixed : :free)
            for x in 0.0:1.0:3.0, y in 0.0:1.0:1.0]
    shells = ShellTri3[]
    for i in 1:3
        a, b, c, d = grid[i, 1], grid[i + 1, 1], grid[i + 1, 2], grid[i, 2]
        push!(shells, ShellTri3((a, b, c), t * u"m", 30e9u"Pa", 0.2; ρ = 2400.0))
        push!(shells, ShellTri3((a, c, d), t * u"m", 30e9u"Pa", 0.2; ρ = 2400.0))
    end
    area = AreaLoad(shells, pr * u"Pa")
    loads = Asap.AbstractLoad[area, SelfWeight(shells), NodeForce(grid[4, 2], [0.0, 0.0, -300.0]u"N")]
    model = ShellModel(vec(grid), shells, loads)
    solve!(model)
    assert_equilibrium(model)
    return (; model, grid, shells, area)
end

function _ls_strip_seeds(h)
    g = h.grid
    return [ParameterSeed(shells = [s => (; thickness = 1.0) for s in h.shells]),
            ParameterSeed(nodes = [g[i, j] => ((i - 1) / 3, 0.0, 0.0) for i in 2:4, j in 1:2]),
            ParameterSeed(nodes = [g[2, 2] => (0.0, 1.0, 0.0)]),
            ParameterSeed(nodes = [g[4, 1] => (0.0, 0.0, 1.0)]),
            ParameterSeed(loads = [h.area => 1.0])]
end

# -----------------------------------------------------------------------------
# (b2) Mixed shells under SelfWeight (A-51(c)): per-shell pressure ρ·t_i·g
# -----------------------------------------------------------------------------
# p = (thickness of the left two triangles, of the right two), m. A 4 m × 3 m plate in
# two 2 m × 3 m halves, fixed at x = 0 and x = 4, ρ = 2400 kg/m³, SelfWeight to nodes.
const _LS_MIXED_P0 = (0.2, 0.3)

function _ls_mixed(p)
    tl, tr = p
    g = [Node([x, y, 0.0], (x == 0.0 || x == 4.0) ? :fixed : :free) for x in (0.0, 2.0, 4.0), y in (0.0, 3.0)]
    left = [ShellTri3((g[1, 1], g[2, 1], g[2, 2]), tl, 30e9, 0.2; ρ = 2400.0),
            ShellTri3((g[1, 1], g[2, 2], g[1, 2]), tl, 30e9, 0.2; ρ = 2400.0)]
    right = [ShellTri3((g[2, 1], g[3, 1], g[3, 2]), tr, 30e9, 0.2; ρ = 2400.0),
             ShellTri3((g[2, 1], g[3, 2], g[2, 2]), tr, 30e9, 0.2; ρ = 2400.0)]
    shells = [left; right]
    model = ShellModel(vec(g), shells, Asap.AbstractLoad[SelfWeight(shells)])
    solve!(model)
    assert_equilibrium(model)
    return (; model, left, right, shells)
end

# -----------------------------------------------------------------------------
# (c) AreaLoad distributed to beams (tributary), magnitude seed
# -----------------------------------------------------------------------------
function _ls_trib(pr)
    N(x, y, z, f = :free) = Node([x * u"m", y * u"m", z * u"m"], f)
    c = [N(0.0, 0.0, 3.0), N(4.0, 0.0, 3.0), N(4.0, 3.0, 3.0), N(0.0, 3.0, 3.0)]
    b = [N(x, y, 0.0, :fixed) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
    sec = Section(0.012u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
    cols = [Element(b[i], c[i], sec) for i in 1:4]
    beams = [Element(c[i], c[mod1(i + 1, 4)], sec) for i in 1:4]
    mid = N(2.0, 1.5, 3.0)
    shells = [ShellTri3((c[i], c[mod1(i + 1, 4)], mid), 0.2u"m", 30e9u"Pa", 0.2; ρ = 0.0) for i in 1:4]
    area = AreaLoad(shells, pr * u"Pa"; distribute_to = beams)
    model = Model([c; b; mid], [cols; beams], shells, Asap.AbstractLoad[area])
    solve!(model)
    assert_equilibrium(model)
    return (; model, area, corners = c, mid, beams)
end

# -----------------------------------------------------------------------------
# (d) TributaryLoads with a distributed moment (A-47 3b-5)
# -----------------------------------------------------------------------------
# p = (span S, storey height H, pressure q)
const _LS_MOM_P0 = (4.0, 3.2, 2400.0)

function _ls_moment(p)
    S, H, q = p
    b1, b2, b3 = Node([0.0, 0.0, 0.0], :fixed), Node([S, 0.5, 0.0], :fixed), Node([S, 3.0, 0.0], :fixed)
    t1, t2, t3 = Node([0.0, 0.0, H], :free), Node([S, 0.5, H + 0.3], :free), Node([S, 3.0, H], :free)
    sec = Section(0.012, 200e9, 80e9, 8e-5, 3e-5, 2e-6, 7850.0)
    cols = [Element(b1, t1, sec), Element(b2, t2, sec), Element(b3, t3, sec)]
    beam1 = Element(t1, t2, sec); beam1.Ψ = 0.3
    beam2 = Element(t2, t3, sec; release = :fixedfree)
    ms = [(0.3, -0.2, 0.1), (0.1, 0.4, -0.2), (-0.2, 0.1, 0.3), (0.05, 0.2, 0.1)]
    loads = Asap.AbstractLoad[
        TributaryLoad(beam1, [0.0, 0.4, 1.0], [0.6, 1.4, 0.3], q;
                      moment_positions = [0.0, 0.3, 0.3, 1.0], moments = ms),
        TributaryLoad(beam2, [0.0, 1.0], [0.5, 0.5], q;
                      moment_positions = [0.2, 0.6, 0.9, 1.0], moments = reverse(ms)),
    ]
    model = Model([b1, b2, b3, t1, t2, t3], [cols; beam1; beam2], loads)
    solve!(model)
    assert_equilibrium(model)
    return (; model, base = (b1, b2, b3), top = (t1, t2, t3), loads)
end

# -----------------------------------------------------------------------------
# Closed form: simply supported beam under a UDL, two elements
# -----------------------------------------------------------------------------
const _LS_E = 200e9
const _LS_RHO = 7850.0
const _LS_G = 9.81

function _ls_ss_beam(L, A, Ix; w = nothing)
    n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], [false, false, false, false, true, true])
    n2 = Node([L / 2 * u"m", 0.0u"m", 0.0u"m"], :free)
    n3 = Node([L * u"m", 0.0u"m", 0.0u"m"], [true, false, false, true, true, true])
    sec = Section(A * u"m^2", _LS_E * u"Pa", 80e9u"Pa", Ix * u"m^4", 2e-4u"m^4", 1e-5u"m^4", _LS_RHO * u"kg/m^3")
    e1 = Element(n1, n2, sec); e2 = Element(n2, n3, sec)
    loads = w === nothing ? Asap.AbstractLoad[GravityLoad(e1, _LS_G * u"m/s^2"), GravityLoad(e2, _LS_G * u"m/s^2")] :
                            Asap.AbstractLoad[LineLoad(e1, [0.0, 0.0, -w]u"N/m"), LineLoad(e2, [0.0, 0.0, -w]u"N/m")]
    model = Model([n1, n2, n3], [e1, e2], loads)
    solve!(model)
    assert_equilibrium(model)
    return (; model, n2, n3, e1, e2)
end

@testset "Load sensitivities (dF/dp ≠ 0)" begin
    @testset "(a) frame: span, section area, height, every element load, magnitudes" begin
        h = _ls_frame(_LS_FRAME_P0)
        u_at(j, v) = _ls_frame(ntuple(i -> i == j ? v : _LS_FRAME_P0[i], 8)).model.u
        _ls_check(h.model, _ls_frame_seeds(h), u_at, _LS_FRAME_P0)
    end

    @testset "(b) shell strip: thickness (with SelfWeight), coordinates, pressure" begin
        h = _ls_strip(_LS_SHELL_P0)
        u_at(j, v) = _ls_strip(ntuple(i -> i == j ? v : _LS_SHELL_P0[i], 5)).model.u
        _ls_check(h.model, _ls_strip_seeds(h), u_at, _LS_SHELL_P0)
    end

    @testset "(b2) mixed shells under SelfWeight: per-shell thickness seeds" begin
        # Each seed moves one half only, so ρ·t changes on some shells and not others;
        # dp_i = ρ g dt_i shell by shell (and K moves with t), against a central FD.
        h = _ls_mixed(_LS_MIXED_P0)
        seeds = [ParameterSeed(shells = [s => (; thickness = 1.0) for s in h.left]),
                 ParameterSeed(shells = [s => (; thickness = 1.0) for s in h.right])]
        u_at(j, v) = _ls_mixed(ntuple(i -> i == j ? v : _LS_MIXED_P0[i], 2)).model.u
        _ls_check(h.model, seeds, u_at, _LS_MIXED_P0)
    end

    @testset "(c) AreaLoad to beams: pressure seed" begin
        h = _ls_trib(4000.0)
        _ls_check(h.model, [ParameterSeed(loads = [h.area => 1.0])],
                  (j, v) -> _ls_trib(v).model.u, (4000.0,))
        # The structure is linear in the pressure: du/dq = u/q.
        du = displacement_tangent(h.model, factor_stiffness(h.model), h.model.u, [ParameterSeed(loads = [h.area => 1.0])])
        @test isapprox(du[:, 1], h.model.u ./ 4000.0; rtol = 1e-12)
    end

    @testset "(d) TributaryLoads with a distributed moment: span, height, pressure" begin
        h = _ls_moment(_LS_MOM_P0)
        b1, b2, b3 = h.base; t1, t2, t3 = h.top
        seeds = [ParameterSeed(nodes = [n => (1.0, 0.0, 0.0) for n in (b2, b3, t2, t3)]),
                 ParameterSeed(nodes = [n => (0.0, 0.0, 1.0) for n in (t1, t2, t3)]),
                 ParameterSeed(loads = [l => 1.0 for l in h.loads])]
        _ls_check(h.model, seeds, (j, v) -> _ls_moment(ntuple(i -> i == j ? v : _LS_MOM_P0[i], 3)).model.u,
                  _LS_MOM_P0)
        # A moment changed after solving is a stale load (its fingerprint).
        h.loads[1].moments[2] = (0.1, 0.4, -0.25)
        err = try
            displacement_tangent(h.model, factor_stiffness(h.model), h.model.u, seeds[1:1]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("TributaryLoad", err.msg)
    end

    @testset "closed form: simply supported beam, 5wL⁴/(384EI)" begin
        L0, A0, I0, w0 = 6.0, 0.01, 8e-5, 2000.0
        # δ = 5 w L⁴ / (384 E I) downward (u_z = −δ), exact at the midspan node.
        r = _ls_ss_beam(L0, A0, I0; w = w0)
        @test isapprox(r.model.u[r.n2.globalID[3]], -5 * w0 * L0^4 / (384 * _LS_E * I0); rtol = _LS_CF_RTOL)
        span = ParameterSeed(nodes = [r.n2 => (0.5, 0.0, 0.0), r.n3 => (1.0, 0.0, 0.0)])
        # LineLoad (w per unit length, fixed): dδ/dL = 20 w L³ / (384 E I).
        du = displacement_tangent(r.model, factor_stiffness(r.model), r.model.u, [span])
        @test isapprox(du[r.n2.globalID[3], 1], -20 * w0 * L0^3 / (384 * _LS_E * I0); rtol = _LS_CF_RTOL)

        # Self-weight, w = ρ g A.
        r = _ls_ss_beam(L0, A0, I0)
        wsw = _LS_RHO * _LS_G * A0
        δ = 5 * wsw * L0^4 / (384 * _LS_E * I0)
        @test isapprox(r.model.u[r.n2.globalID[3]], -δ; rtol = _LS_CF_RTOL)
        span = ParameterSeed(nodes = [r.n2 => (0.5, 0.0, 0.0), r.n3 => (1.0, 0.0, 0.0)])
        # A with I held fixed: δ is linear in w = ρ g A, so dδ/dA = 5 ρ g L⁴ / (384 E I) = δ/A.
        Aonly = ParameterSeed(frames = [e => (; A = 1.0) for e in (r.e1, r.e2)])
        # A along a family of similar sections, I = c A² (c = I₀/A₀²), so dI/dA = 2I/A:
        #   δ(A) = 5 ρ g A L⁴ / (384 E c A²) = 5 ρ g L⁴ / (384 E c A),
        #   dδ/dA = ∂δ/∂w · ρ g + ∂δ/∂I · dI/dA = δ/A − (δ/I)(2I/A) = −δ/A.
        # Seeded as dA/dp = 1 m², dI/dp = (2I/A)·1 m².
        Afamily = ParameterSeed(frames = [e => (; A = 1.0, Ix = (2 * I0 / A0)) for e in (r.e1, r.e2)])
        du = displacement_tangent(r.model, factor_stiffness(r.model), r.model.u, [span, Aonly, Afamily])
        k = r.n2.globalID[3]
        @test isapprox(du[k, 1], -20 * wsw * L0^3 / (384 * _LS_E * I0); rtol = _LS_CF_RTOL)
        @test isapprox(du[k, 2], -δ / A0; rtol = _LS_CF_RTOL)
        @test isapprox(du[k, 3], δ / A0; rtol = _LS_CF_RTOL)
        # Gravity factor: dδ/dg = δ/g.
        dug = displacement_tangent(r.model, factor_stiffness(r.model), r.model.u, [ParameterSeed(loads = [ld => 1.0 for ld in r.model.loads][1:1]),
                                             ParameterSeed(loads = [ld => 1.0 for ld in r.model.loads])])
        @test isapprox(dug[k, 2], -δ / _LS_G; rtol = _LS_CF_RTOL)
        @test isapprox(dug[k, 1], dug[k, 2] / 2; rtol = 1e-12)          # symmetric halves
    end

    @testset "SelfWeight: dF/dt closed form, uniform slab" begin
        # p = ρ t g on every shell, shared equally by its 3 nodes along (0, 0, −1):
        # d(F_node)/dt = −ρ g area/3 per shell at each of its nodes (flat strip, so the
        # areas do not depend on t). Checked on dF/dp itself (`_dF_load`), rtol 1e-12.
        h = _ls_strip(_LS_SHELL_P0)
        sw = h.model.loads[2]
        seed = ParameterSeed(shells = [s => (; thickness = 1.0) for s in h.shells])
        dF = zeros(h.model.nDOFs)
        Asap._dF_load((gid, v, _) -> (dF[gid] .+= v), sw, Asap._SeedIndex(seed), (0.0, 0.0, 0.0))
        ref = zeros(h.model.nDOFs)
        for sh in h.shells, n in sh.nodes
            ref[n.globalID[3]] -= 2400.0 * Asap._STANDARD_GRAVITY * sh.area / 3
        end
        @test maximum(abs, ref) > 0
        @test isapprox(dF, ref; rtol = 1e-12)
    end

    @testset "a load listed twice counts twice" begin
        # Linear in w with the load assembled twice: u = 2 w c, so du/dw = u/w.
        n1 = Node([0.0, 0.0, 0.0]u"m", :fixed); n2 = Node([3.0, 0.0, 0.0]u"m", :free)
        el = Element(n1, n2, Section(0.01u"m^2", 200e9u"Pa", 80e9u"Pa", 1e-5u"m^4", 2e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3"))
        ll = LineLoad(el, [0.0, 0.0, -1e3]u"N/m"); nf = NodeForce(n2, [500.0, 0.0, 0.0]u"N")
        m = Model([n1, n2], [el], Asap.AbstractLoad[ll, ll, nf, nf])
        solve!(m)
        assert_equilibrium(m)
        m1 = Model([n1, n2], [el], Asap.AbstractLoad[nf, nf]); solve!(m1); assert_equilibrium(m1)    # NodeForce part alone
        du = displacement_tangent(m, factor_stiffness(m), m.u, [ParameterSeed(loads = [ll => (0.0, 0.0, 1.0)]),
                                      ParameterSeed(loads = [nf => (1.0, 0.0, 0.0)])])
        solve!(m)
        assert_equilibrium(m)
        @test isapprox(du[:, 1], (m.u .- m1.u) ./ -1e3; rtol = 1e-12)
        @test isapprox(du[:, 2], m1.u ./ 500.0; rtol = 1e-12)
    end

    @testset "stale models: loads changed after solve! throw" begin
        # (1) A node moved without re-processing, under a load-magnitude seed only (no
        # element is touched, so the stiffness check cannot fire): the load's nodal
        # forces at the current node positions differ from those assembled.
        h = _ls_frame(_LS_FRAME_P0)
        f = factor_stiffness(h.model)                  # the factor of the solved state
        t2 = h.top[2]
        t2.position = t2.position .+ (0.0, 0.0, 0.05)  # m
        err = try
            displacement_tangent(h.model, f, h.model.u, [ParameterSeed(loads = [h.loads[1] => (0.0, 0.0, 1.0)])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("LineLoad", err.msg) && occursin("current", err.msg)
        # (2) A load value changed after solve!, under a stiffness-only seed.
        h = _ls_frame(_LS_FRAME_P0)
        h.loads[1].value = [0.0, 200.0, -1600.0]
        err = try
            displacement_tangent(h.model, factor_stiffness(h.model), h.model.u, [ParameterSeed(frames = [h.beam1 => (; E = 1.0)])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("model.Pf", err.msg)
        # (3) A nodal force and a shell pressure changed after solve!.
        h = _ls_frame(_LS_FRAME_P0)
        h.loads[7].value = [900.0, 0.0, 0.0]
        @test_throws ArgumentError displacement_tangent(h.model, factor_stiffness(h.model), h.model.u, [ParameterSeed(frames = [h.beam1 => (; E = 1.0)])])
        s = _ls_strip(_LS_SHELL_P0)
        s.area.pressure = 5100.0
        err = try
            displacement_adjoint(s.model, factor_stiffness(s.model), s.model.u, ones(s.model.nDOFs), [ParameterSeed(shells = [s.shells[1] => (; E = 1.0)])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("model.P", err.msg)
        # (4) SelfWeight after a thickness change (A-51(c)): built at t = 0.2, thickness
        # changed to 0.25, re-processed and solved. The load reads ρ·t·g from the shells,
        # so the model and its thickness tangent are those of a strip built at t = 0.25.
        s = _ls_strip(_LS_SHELL_P0)
        for sh in s.shells
            sh.thickness = 0.25
        end
        process!(s.model); solve!(s.model); assert_equilibrium(s.model)
        s25 = _ls_strip((0.25, _LS_SHELL_P0[2:end]...))
        @test s.model.u == s25.model.u
        tseed(x) = [ParameterSeed(shells = [sh => (; thickness = 1.0) for sh in x.shells])]
        @test displacement_tangent(s.model, factor_stiffness(s.model), s.model.u, tseed(s)) ==
              displacement_tangent(s25.model, factor_stiffness(s25.model), s25.model.u, tseed(s25))
        # A SelfWeight has no one pressure: reading or setting it throws.
        sw = s.model.loads[2]
        @test_throws ArgumentError sw.pressure
        @test_throws ArgumentError (sw.pressure = 1.0)
        # (5) A shell density changed after solve! (no change to K): the assembled
        # SelfWeight forces are stale, and the load record (per-shell ρ·t) catches it.
        s = _ls_strip(_LS_SHELL_P0)
        s.shells[3].ρ = 2500.0
        err = try
            displacement_tangent(s.model, factor_stiffness(s.model), s.model.u, [ParameterSeed(shells = [s.shells[1] => (; E = 1.0)])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("model.P", err.msg)
    end

    @testset "stale models: exact load records and the solved generation" begin
        thrown(f) = try f(); nothing catch e; e end
        # Two columns of equal length under a beam; a LineLoad on column 1.
        function cols()
            b1 = Node([0.0, 0.0, 0.0]u"m", :fixed); b2 = Node([4.0, 0.0, 0.0]u"m", :fixed)
            t1 = Node([0.0, 0.0, 3.0]u"m", :free); t2 = Node([4.0, 0.0, 3.0]u"m", :free)
            sec = Section(0.012u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
            c1 = Element(b1, t1, sec); c2 = Element(b2, t2, sec); bm = Element(t1, t2, sec)
            ll = LineLoad(c1, [-5000.0, 0.0, 0.0]u"N/m")
            m = Model([b1, b2, t1, t2], [c1, c2, bm], Asap.AbstractLoad[ll, NodeForce(t2, [0.0, 0.0, -1e3]u"N")])
            solve!(m)
            assert_equilibrium(m)
            return (; m, c1, c2, bm, ll)
        end
        Eseed(h) = [ParameterSeed(frames = [h.bm => (; E = 1.0)])]
        # (1) A value change built to collide with the earlier weighted-sum fingerprint
        # (weights 1, φ, e on x, y, z): (0, 0, −5000) → (1024e, 0, −6024) N/m.
        h = cols()
        h.ll.value = [0.0, 0.0, -5000.0]
        process!(h.m); solve!(h.m); assert_equilibrium(h.m)
        h.ll.value = [2.718281828459045 * 1024.0, 0.0, -6024.0]
        err = thrown(() -> displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)))
        @test err isa ArgumentError && occursin("LineLoad", err.msg)
        # (2) The load moved to another element of the same length.
        h = cols()
        @test h.c1.length == h.c2.length
        h.ll.element = h.c2
        err = thrown(() -> displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)))
        @test err isa ArgumentError && occursin("LineLoad", err.msg)
        # (3) AreaLoad shells replaced by shells of equal areas on other DOFs.
        s = _ls_strip(_LS_SHELL_P0)
        al = AreaLoad(s.shells[1:2], 1000.0u"Pa")
        ms = ShellModel(s.model.nodes, s.shells, Asap.AbstractLoad[al])
        solve!(ms)
        assert_equilibrium(ms)
        @test [sh.area for sh in s.shells[3:4]] == [sh.area for sh in s.shells[1:2]]
        al.shells = s.shells[3:4]
        err = thrown(() -> displacement_tangent(ms, factor_stiffness(ms), ms.u, [ParameterSeed(shells = [s.shells[1] => (; E = 1.0)])]))
        @test err isa ArgumentError && occursin("AreaLoad", err.msg)
        # (4) update!(loads_only = true) re-populates P but does not solve: u is from the
        # old loads, so the derivative must throw until solve!.
        h = cols()
        h.ll.value = [-9000.0, 0.0, 0.0]
        update!(h.m; loads_only = true)
        err = thrown(() -> displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)))
        @test err isa ArgumentError && occursin("model.u", err.msg)
        @test_throws ArgumentError displacement_adjoint(h.m, factor_stiffness(h.m), h.m.u, ones(h.m.nDOFs), Eseed(h))
        solve!(h.m)
        assert_equilibrium(h.m)
        @test displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)) isa Matrix{Float64}
        # (5) Each linear path that writes u marks it current: solve!, solve! with
        # reprocess, solve! with a new load set, and update! followed by solve!. Each
        # derivative then matches a freshly built and solved model.
        ref = cols()
        ref.ll.value = [-9000.0, 0.0, 0.0]
        process!(ref.m); solve!(ref.m); assert_equilibrium(ref.m)
        dref = displacement_tangent(ref.m, factor_stiffness(ref.m), ref.m.u, Eseed(ref))
        for path in (m -> solve!(m; reprocess = true),
                     m -> (update!(m; loads_only = true); solve!(m)),
                     m -> solve!(m, Asap.AbstractLoad[m.loads...]))
            h = cols()
            h.ll.value = [-9000.0, 0.0, 0.0]
            path(h.m)
            assert_equilibrium(h.m)
            @test isapprox(displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)), dref; rtol = 1e-12)
        end
        s = _ls_strip(_LS_SHELL_P0)
        s.area.pressure = 5200.0
        update!(s.model; loads_only = true)
        @test_throws ArgumentError displacement_tangent(s.model, factor_stiffness(s.model), s.model.u, [ParameterSeed(shells = [s.shells[1] => (; E = 1.0)])])
        solve!(s.model)
        assert_equilibrium(s.model)
        @test displacement_tangent(s.model, factor_stiffness(s.model), s.model.u, [ParameterSeed(shells = [s.shells[1] => (; E = 1.0)])]) isa Matrix{Float64}
    end

    @testset "budget: the stored-load check is allocation-free and O(loads)" begin
        # Every sensitivity call runs `_check_stored_loads`. Budgets are ENGINEERING
        # JUDGMENT: allocation ≤ 64 bytes (one cursor), and time per load ≤ 250 ns
        # (measured ≈ 36 ns on the development machine, so about a 7× margin for slower
        # CI). The earlier design re-assembled every load through `q(load)`. That
        # allocated about 2 kB per load (16 MB for 7,489 loads) and fails the first budget.
        nb = 300
        nodes = [Node([4.0i, 0.0, 3.0]u"m", i == 0 ? :fixed : :free) for i in 0:nb]
        sec = Section(0.012u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
        els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:nb]
        loads = Asap.AbstractLoad[]
        for e in els
            push!(loads, LineLoad(e, [0.0, 0.0, -5e3]u"N/m"), GravityLoad(e, 9.81u"m/s^2"),
                  PointLoad(e, 0.4, [0.0, 0.0, -1e4]u"N"),
                  TributaryLoad(e, [0.0, 0.5, 1.0], [0.6, 1.4, 0.3]u"m", 2e3u"Pa"))
        end
        push!(loads, NodeForce(nodes[end], [1e3, 0.0, 0.0]u"N"))
        m = Model(nodes, els, loads)
        solve!(m)
        assert_equilibrium(m)
        Asap._check_stored_loads(m)
        @test (@allocated Asap._check_stored_loads(m)) <= 64
        t = minimum(@elapsed(Asap._check_stored_loads(m)) for _ in 1:20)
        @test t / length(m.loads) <= 250e-9
    end

    @testset "errors: unsupported loads and seeds fail loudly, naming the load" begin
        # SelfWeight whose distribution is changed to beams: its tributary loads carry
        # the pressure only, so a thickness seed must throw.
        hb = _ls_trib(4000.0)
        for sh in hb.model.shell_elements
            sh.ρ = 2400.0
        end
        swb = SelfWeight(hb.model.shell_elements)
        swb.distribute_to = hb.beams
        mb = Model(hb.model.nodes, hb.model.frame_elements, hb.model.shell_elements, Asap.AbstractLoad[swb])
        solve!(mb)
        assert_equilibrium(mb)
        err = try
            displacement_tangent(mb, factor_stiffness(mb), mb.u, [ParameterSeed(shells = [sh => (; thickness = 1.0) for sh in hb.model.shell_elements])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("SelfWeight", err.msg) && occursin("beams", err.msg)
        # AreaLoad distributed to beams under a coordinate seed (tributary split).
        h = _ls_trib(4000.0)
        err = try
            displacement_tangent(h.model, factor_stiffness(h.model), h.model.u, [ParameterSeed(nodes = [h.mid => (0.1, 0.0, 0.0)])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("AreaLoad", err.msg)
        @test_throws ArgumentError displacement_tangent(h.model, factor_stiffness(h.model), h.model.u,
            [ParameterSeed(nodes = [h.corners[2] => (0.0, 0.0, 1.0)])])      # a beam end
        # A magnitude seed on a SelfWeight: its pressure is ρ·t·g per shell, not an input.
        s = _ls_strip(_LS_SHELL_P0)
        err = try
            displacement_tangent(s.model, factor_stiffness(s.model), s.model.u, [ParameterSeed(loads = [s.model.loads[2] => 1.0])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("SelfWeight", err.msg) && occursin("magnitude", err.msg)
        # A thickness seed on a plain AreaLoad shell is fine (pressure is an input).
        m2 = ShellModel(s.model.nodes, s.shells, Asap.AbstractLoad[s.area])
        solve!(m2)
        assert_equilibrium(m2)
        @test displacement_tangent(m2, factor_stiffness(m2), m2.u, [ParameterSeed(shells = [s.shells[1] => (; thickness = 1.0)])]) isa Matrix{Float64}
        # Magnitude seed on a zero-pressure tributary load.
        h0 = _ls_frame(_LS_FRAME_P0)
        h0.loads[4].pressure = 0.0
        process!(h0.model); solve!(h0.model); assert_equilibrium(h0.model)
        err = try
            displacement_tangent(h0.model, factor_stiffness(h0.model), h0.model.u, [ParameterSeed(loads = [h0.loads[4] => 1.0])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("TributaryLoad", err.msg)
        # A load that is not in the model; a Quantity seed (refused: seeds are plain SI,
        # A-7 step 3); wrong arity.
        stray = LineLoad(h0.beam1, [0.0, 0.0, -1.0]u"N/m")
        @test_throws ArgumentError displacement_tangent(h0.model, factor_stiffness(h0.model), h0.model.u, [ParameterSeed(loads = [stray => (0.0, 0.0, 1.0)])])
        @test_throws ArgumentError ParameterSeed(loads = [h0.loads[1] => (0.0, 0.0, 1.0) .* u"N"])   # a Quantity is refused
        @test_throws ArgumentError ParameterSeed(loads = [h0.loads[1] => 1.0u"N/m"])
        @test_throws ArgumentError ParameterSeed(loads = [h0.loads[2] => 1.0u"m/s^2"])   # SI numbers only
        @test_throws ArgumentError ParameterSeed(loads = [h0.loads[2] => (1.0, 0.0, 0.0) .* u"m/s^2"])
        # Changing a section after solving: the stored stiffness is stale.
        h1 = _ls_frame(_LS_FRAME_P0)
        h1.beam1.section = Section(0.013u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
        @test_throws ArgumentError displacement_tangent(h1.model, factor_stiffness(h1.model), h1.model.u, [ParameterSeed(frames = [h1.beam1 => (; A = 1.0)])])
    end
end
