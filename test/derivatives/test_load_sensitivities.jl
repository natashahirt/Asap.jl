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
# p = (span S, beam-1 area A, storey height H, line load w_z, tributary pressure q,
#      point load P_z, nodal force F_x)
const _LS_FRAME_P0 = (4.0, 0.012, 3.2, -1500.0, 2400.0, -3000.0, 800.0)

function _ls_frame(p)
    S, A1, H, wz, q, Pz, Fx = p
    N(x, y, z, f = :free) = Node(ustrip.(u"m", [x * u"m", y * u"m", z * u"m"]), f)
    b1, b2, b3 = N(0.0, 0.0, 0.0, :fixed), N(S, 0.0, 0.0, :fixed), N(S, 2.5, 0.0, :fixed)
    t1, t2, t3 = N(0.0, 0.0, H), N(S, 0.0, H), N(S, 2.5, H)
    sec(A) = Section(; A = A, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
    cols = [Element(b1, t1, sec(0.02); id = :col), Element(b2, t2, sec(0.02); id = :col), Element(b3, t3, sec(0.02); id = :col)]
    cols[1].Ψ = 0.2
    beam1 = Element(t1, t2, sec(A1); id = :beam); beam1.Ψ = 0.3
    beam2 = Element(t2, t3, sec(0.01); id = :beam, release = :fixedfree)
    loads = Asap.AbstractLoad[
        LineLoad(beam1, ustrip.(u"N/m", [0.0, 200.0, wz]u"N/m")),
        PointLoad(beam1, 0.35, ustrip.(u"N", [0.0, 0.0, Pz]u"N")),
        TributaryLoad(beam2, [0.0, 0.4, 1.0], ustrip.(u"m", [0.6, 1.4, 0.3]u"m"), ustrip(u"Pa", q * u"Pa")),
        NodeForce(t1, ustrip.(u"N", [Fx, 0.0, 0.0]u"N")),
    ]
    model = Model([b1, b2, b3, t1, t2, t3], [cols; beam1; beam2], loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return (; model, base = (b1, b2, b3), top = (t1, t2, t3), beam1, beam2, cols, loads)
end

function _ls_frame_seeds(h)
    b1, b2, b3 = h.base; t1, t2, t3 = h.top
    return [ParameterSeed(nodes = [n => (1.0, 0.0, 0.0) for n in (b2, b3, t2, t3)]),   # span
            ParameterSeed(frames = [h.beam1 => (; A = 1.0)]),                            # A
            ParameterSeed(nodes = [n => (0.0, 0.0, 1.0) for n in (t1, t2, t3)]),       # height
            ParameterSeed(loads = [h.loads[1] => (0.0, 0.0, 1.0)]),
            ParameterSeed(loads = [h.loads[3] => 1.0]),
            ParameterSeed(loads = [h.loads[2] => (0.0, 0.0, 1.0)]),
            ParameterSeed(loads = [h.loads[4] => (1.0, 0.0, 0.0)])]
end

# -----------------------------------------------------------------------------
# (b) Shell strip: AreaLoad on nodes
# -----------------------------------------------------------------------------
# p = (thickness t, strip length Lx, interior node y, free-node height z, pressure)
const _LS_SHELL_P0 = (0.2, 3.0, 1.0, 0.15, 5000.0)

function _ls_strip(p)
    t, Lx, y2, z4, pr = p
    grid = [Node(ustrip.(u"m", [x * Lx / 3 * u"m", (x == 1.0 && y == 1.0 ? y2 : y) * u"m",
                  (x == 3.0 && y == 0.0 ? z4 : 0.0) * u"m"]), x == 0 ? :fixed : :free)
            for x in 0.0:1.0:3.0, y in 0.0:1.0:1.0]
    shells = ShellTri3[]
    for i in 1:3
        a, b, c, d = grid[i, 1], grid[i + 1, 1], grid[i + 1, 2], grid[i, 2]
        push!(shells, ShellTri3((a, b, c), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 2400.0)))
        push!(shells, ShellTri3((a, c, d), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 2400.0)))
    end
    area = AreaLoad(shells, ustrip(u"Pa", pr * u"Pa"))
    loads = Asap.AbstractLoad[area, NodeForce(grid[4, 2], ustrip.(u"N", [0.0, 0.0, -300.0]u"N"))]
    model = Model(vec(grid), shells, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return (; model, grid, shells, area)
end

function _ls_strip_seeds(h)
    g = h.grid
    return [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in h.shells]),
            ParameterSeed(nodes = [g[i, j] => ((i - 1) / 3, 0.0, 0.0) for i in 2:4, j in 1:2]),
            ParameterSeed(nodes = [g[2, 2] => (0.0, 1.0, 0.0)]),
            ParameterSeed(nodes = [g[4, 1] => (0.0, 0.0, 1.0)]),
            ParameterSeed(loads = [h.area => 1.0])]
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
    sec = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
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
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return (; model, base = (b1, b2, b3), top = (t1, t2, t3), loads)
end

# -----------------------------------------------------------------------------
# Closed form: simply supported beam under a UDL, two elements
# -----------------------------------------------------------------------------
const _LS_E = 200e9

function _ls_ss_beam(L, A, Iz; w)
    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), [false, false, false, false, true, true])
    n2 = Node(ustrip.(u"m", [L / 2 * u"m", 0.0u"m", 0.0u"m"]), :free)
    n3 = Node(ustrip.(u"m", [L * u"m", 0.0u"m", 0.0u"m"]), [true, false, false, true, true, true])
    sec = Section(; A = A, E = _LS_E, G = 80e9, Iz = Iz, Iy = 2e-4, J = 1e-5, ρ = 7850.0)
    e1 = Element(n1, n2, sec); e2 = Element(n2, n3, sec)
    loads = Asap.AbstractLoad[LineLoad(e1, ustrip.(u"N/m", [0.0, 0.0, -w]u"N/m")), LineLoad(e2, ustrip.(u"N/m", [0.0, 0.0, -w]u"N/m"))]
    model = Model([n1, n2, n3], [e1, e2], loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return (; model, n2, n3, e1, e2)
end

@testset "Load sensitivities (dF/dp ≠ 0)" begin
    @testset "(a) frame: span, section area, height, every element load, magnitudes" begin
        h = _ls_frame(_LS_FRAME_P0)
        u_at(j, v) = _ls_frame(ntuple(i -> i == j ? v : _LS_FRAME_P0[i], 7)).model.u
        _ls_check(h.model, _ls_frame_seeds(h), u_at, _LS_FRAME_P0)
    end

    @testset "(b) shell strip: thickness, coordinates, pressure" begin
        h = _ls_strip(_LS_SHELL_P0)
        u_at(j, v) = _ls_strip(ntuple(i -> i == j ? v : _LS_SHELL_P0[i], 5)).model.u
        _ls_check(h.model, _ls_strip_seeds(h), u_at, _LS_SHELL_P0)
    end

    @testset "(c) mixed-thickness strip under self-weight: each thickness (A-22)" begin
        # Two thicknesses on one slab: the first bay t1, the other two t2. Self-weight is
        # one AreaLoad of ρ·t·g per thickness (Asap has no self-weight load since step 2a
        # D-3), so a thickness seed carries d(pressure)/dt = ρ·g on that group's load.
        # FD rebuilds stiffness and self-weight at the perturbed thickness.
        ρ, g = 2400.0, 9.80665            # m/s², standard gravity
        function mixed(t1, t2)
            h = _ls_strip(_LS_SHELL_P0)
            sh = [ShellTri3(s.nodes, ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = ρ))
                  for (s, t) in zip(h.shells, (t1, t1, t2, t2, t2, t2))]
            sw1 = AreaLoad(sh[1:2], ustrip(u"Pa", ρ * t1 * g * u"Pa"), id = :sw1)
            sw2 = AreaLoad(sh[3:6], ustrip(u"Pa", ρ * t2 * g * u"Pa"), id = :sw2)
            m = Model(vec(h.grid), sh, Asap.AbstractLoad[sw1, sw2, AreaLoad(sh, ustrip(u"Pa", 5000.0u"Pa"))])
            Asap._first_order_state!(m, "test")
            assert_equilibrium(m)
            return (; model = m, sh1 = sh[1:2], sh2 = sh[3:6], sw1, sw2)
        end
        p0 = (0.2, 0.3)
        h = mixed(p0...)
        seeds = [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in h.sh1],
                               loads = [h.sw1 => ρ * g]),
                 ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in h.sh2],
                               loads = [h.sw2 => ρ * g])]
        _ls_check(h.model, seeds, (j, v) -> mixed(ntuple(i -> i == j ? v : p0[i], 2)...).model.u, p0)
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
        ms = collect(h.loads[1].moments); ms[2] = (0.1, 0.4, -0.25)
        h.loads[1].moments = ms                  # 0060: whole-field assignment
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
    end

    @testset "a load listed twice counts twice" begin
        # Linear in w with the load assembled twice: u = 2 w c, so du/dw = u/w.
        n1 = Node(ustrip.(u"m", [0.0, 0.0, 0.0]u"m"), :fixed); n2 = Node(ustrip.(u"m", [3.0, 0.0, 0.0]u"m"), :free)
        el = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-5, Iy = 2e-5, J = 1e-5, ρ = 7850.0))
        ll = LineLoad(el, ustrip.(u"N/m", [0.0, 0.0, -1e3]u"N/m")); nf = NodeForce(n2, ustrip.(u"N", [500.0, 0.0, 0.0]u"N"))
        m = Model([n1, n2], [el], Asap.AbstractLoad[ll, ll, nf, nf])
        Asap._first_order_state!(m, "test")
        assert_equilibrium(m)
        du = displacement_tangent(m, factor_stiffness(m), m.u, [ParameterSeed(loads = [ll => (0.0, 0.0, 1.0)]),
                                      ParameterSeed(loads = [nf => (1.0, 0.0, 0.0)])])
        m1 = Model([n1, n2], [el], Asap.AbstractLoad[nf, nf]); Asap._first_order_state!(m1, "test"); assert_equilibrium(m1)    # NodeForce part alone
        (process!(m); Asap._first_order_state!(m, "test"))          # m1 took m's nodes and element (0060 §2.5): take them back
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
        @test err isa ArgumentError && occursin("field `position`", err.msg)   # the log refuses first (0060)
        # (2) A load value changed after solve!, under a stiffness-only seed.
        h = _ls_frame(_LS_FRAME_P0)
        h.loads[1].value = [0.0, 200.0, -1600.0]
        err = try
            displacement_tangent(h.model, factor_stiffness(h.model), h.model.u, [ParameterSeed(frames = [h.beam1 => (; E = 1.0)])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("LineLoad", err.msg) && occursin("field `value`", err.msg)
        # (3) A nodal force and a shell pressure changed after solve!.
        h = _ls_frame(_LS_FRAME_P0)
        h.loads[4].value = [900.0, 0.0, 0.0]
        @test_throws ArgumentError displacement_tangent(h.model, factor_stiffness(h.model), h.model.u, [ParameterSeed(frames = [h.beam1 => (; E = 1.0)])])
        s = _ls_strip(_LS_SHELL_P0)
        s.area.pressure = 5100.0
        err = try
            displacement_adjoint(s.model, factor_stiffness(s.model), s.model.u, ones(s.model.nDOFs), [ParameterSeed(shells = [s.shells[1] => iso_seed(s.shells[1].section; dE = 1.0, E = 30e9)])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("AreaLoad", err.msg) && occursin("field `pressure`", err.msg)
    end

    @testset "stale models: exact load records and the solved generation" begin
        thrown(f) = try f(); nothing catch e; e end
        # Two columns of equal length under a beam; a LineLoad on column 1.
        function cols()
            b1 = Node(ustrip.(u"m", [0.0, 0.0, 0.0]u"m"), :fixed); b2 = Node(ustrip.(u"m", [4.0, 0.0, 0.0]u"m"), :fixed)
            t1 = Node(ustrip.(u"m", [0.0, 0.0, 3.0]u"m"), :free); t2 = Node(ustrip.(u"m", [4.0, 0.0, 3.0]u"m"), :free)
            sec = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
            c1 = Element(b1, t1, sec); c2 = Element(b2, t2, sec); bm = Element(t1, t2, sec)
            ll = LineLoad(c1, ustrip.(u"N/m", [-5000.0, 0.0, 0.0]u"N/m"))
            m = Model([b1, b2, t1, t2], [c1, c2, bm], Asap.AbstractLoad[ll, NodeForce(t2, ustrip.(u"N", [0.0, 0.0, -1e3]u"N"))])
            Asap._first_order_state!(m, "test")
            assert_equilibrium(m)
            return (; m, c1, c2, bm, ll)
        end
        Eseed(h) = [ParameterSeed(frames = [h.bm => (; E = 1.0)])]
        # (1) A value change built to collide with the earlier weighted-sum fingerprint
        # (weights 1, φ, e on x, y, z): (0, 0, −5000) → (1024e, 0, −6024) N/m.
        h = cols()
        h.ll.value = [0.0, 0.0, -5000.0]
        process!(h.m); Asap._first_order_state!(h.m, "test"); assert_equilibrium(h.m)
        h.ll.value = [2.718281828459045 * 1024.0, 0.0, -6024.0]
        err = thrown(() -> displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)))
        @test err isa ArgumentError && occursin("LineLoad", err.msg)
        # (2) The load moved to another element of the same length: since 0060 the
        # assignment itself is refused (it used to be caught by the load record).
        h = cols()
        @test h.c1.length == h.c2.length
        err = thrown(() -> (h.ll.element = h.c2))
        @test err isa ArgumentError && occursin("LineLoad", err.msg)
        @test h.ll.element === h.c1
        # (3) AreaLoad shells replaced by shells of equal areas on other DOFs.
        s = _ls_strip(_LS_SHELL_P0)
        al = AreaLoad(s.shells[1:2], ustrip(u"Pa", 1000.0u"Pa"))
        ms = Model(s.model.nodes, s.shells, Asap.AbstractLoad[al])
        Asap._first_order_state!(ms, "test")
        assert_equilibrium(ms)
        @test [sh.area for sh in s.shells[3:4]] == [sh.area for sh in s.shells[1:2]]
        # 0060: what a load is applied to cannot be assigned; the write itself is refused.
        err = thrown(() -> (al.shells = s.shells[3:4]))
        @test err isa ArgumentError && occursin("AreaLoad", err.msg) && occursin("shells", err.msg)
        # (4) update!(loads_only = true) re-populates P but does not solve: u is from the
        # old loads, so the derivative must throw until solve!.
        h = cols()
        h.ll.value = [-9000.0, 0.0, 0.0]
        update!(h.m; loads_only = true)
        err = thrown(() -> displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)))
        @test err isa ArgumentError && occursin("model.u", err.msg)
        @test_throws ArgumentError displacement_adjoint(h.m, factor_stiffness(h.m), h.m.u, ones(h.m.nDOFs), Eseed(h))
        Asap._first_order_state!(h.m, "test")
        assert_equilibrium(h.m)
        @test displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)) isa Matrix{Float64}
        # (5) Each linear path that writes u marks it current: the first-order state after
        # process!, after update!, and after a new load set and process!. Each
        # derivative then matches a freshly built and solved model.
        ref = cols()
        ref.ll.value = [-9000.0, 0.0, 0.0]
        process!(ref.m); Asap._first_order_state!(ref.m, "test"); assert_equilibrium(ref.m)
        dref = displacement_tangent(ref.m, factor_stiffness(ref.m), ref.m.u, Eseed(ref))
        for path in (m -> (process!(m); Asap._first_order_state!(m, "test")),
                     m -> (update!(m; loads_only = true); Asap._first_order_state!(m, "test")),
                     m -> (m.loads = Asap.AbstractLoad[m.loads...]; process!(m);
                           Asap._first_order_state!(m, "test")))
            h = cols()
            h.ll.value = [-9000.0, 0.0, 0.0]
            path(h.m)
            assert_equilibrium(h.m)
            @test isapprox(displacement_tangent(h.m, factor_stiffness(h.m), h.m.u, Eseed(h)), dref; rtol = 1e-12)
        end
        s = _ls_strip(_LS_SHELL_P0)
        s.area.pressure = 5200.0
        update!(s.model; loads_only = true)
        @test_throws ArgumentError displacement_tangent(s.model, factor_stiffness(s.model), s.model.u, [ParameterSeed(shells = [s.shells[1] => iso_seed(s.shells[1].section; dE = 1.0, E = 30e9)])])
        Asap._first_order_state!(s.model, "test")
        assert_equilibrium(s.model)
        @test displacement_tangent(s.model, factor_stiffness(s.model), s.model.u, [ParameterSeed(shells = [s.shells[1] => iso_seed(s.shells[1].section; dE = 1.0, E = 30e9)])]) isa Matrix{Float64}
    end

    @testset "only seeds that can move a load build the load index (A-150)" begin
        # A Timoshenko member's fixed-end forces read Φ (E, G, Iz, Iy, Ay, Az); A, J and
        # ρ (mass only) cannot move a load, and a Bernoulli–Euler member's section never.
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :free)
        timo = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0, Ay = 6e-3, Az = 6e-3))
        be = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0))
        touches(el, key) = Asap._may_touch_loads(ParameterSeed(frames = [el => NamedTuple{(key,)}((1.0,))]))
        for key in (:E, :G, :Iz, :Iy, :Ay, :Az)
            @test touches(timo, key)
        end
        for key in (:A, :J, :ρ)
            @test !touches(timo, key)
        end
        @test !any(key -> touches(be, key), Asap._FRAME_SEED_KEYS)
        # Iz = 0 (allowed, A-34) gives Φy = 0 but Φz ≠ 0: the x–z plane's fixed-end forces
        # still read Φz, so its seeds still move the load (the check read Φy only)
        tz = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 0.0, Iy = 3e-5, J = 2e-6, ρ = 7850.0, Ay = 6e-3, Az = 6e-3))
        process!(Model([n1, n2], [tz], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])]))  # sets L
        @test Asap._shear_params(tz)[1] == 0 && Asap._shear_params(tz)[2] != 0
        for key in (:E, :G, :Iy, :Az)
            @test touches(tz, key)
        end
        # Iz = Iy = 0: Φ = (0, 0), but dΦ/dI ≠ 0, so the inertia seeds still move the load
        t0 = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 0.0, Iy = 0.0, J = 2e-6, ρ = 7850.0, Ay = 6e-3, Az = 6e-3))
        process!(Model([n1, n2], [t0], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])]))
        @test Asap._shear_params(t0) == (0.0, 0.0)
        @test touches(t0, :Iz) && touches(t0, :Iy)
        lidx = Asap._LoadIndex(Asap.AbstractLoad[LineLoad(tz, [0.0, 0.0, -1e3])])
        @test Asap._touched_loads(lidx, ParameterSeed(frames = [tz => (; Iy = 1.0)])) == [1]
        # and the check allocates nothing per entry (a splatting form allocated 80 B each)
        bes = ParameterSeed(frames = [Element(n1, n2, be.section) => (; E = 1.0) for _ in 1:100])
        Asap._may_touch_loads(bes)
        @test (@allocated Asap._may_touch_loads(bes)) == 0
    end

    @testset "budget: the stored-load check is allocation-free and O(loads)" begin
        # Every sensitivity call runs `_check_stored_loads`. Budgets are ENGINEERING
        # JUDGMENT: allocation ≤ 64 bytes (one cursor), and time per load ≤ 250 ns
        # (measured ≈ 36 ns on the development machine, so about a 7× margin for slower
        # CI). The earlier design re-assembled every load through `q(load)`. That
        # allocated about 2 kB per load (16 MB for 7,489 loads) and fails the first budget.
        nb = 300
        nodes = [Node(ustrip.(u"m", [4.0i, 0.0, 3.0]u"m"), i == 0 ? :fixed : :free) for i in 0:nb]
        sec = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
        els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:nb]
        loads = Asap.AbstractLoad[]
        for e in els
            push!(loads, LineLoad(e, ustrip.(u"N/m", [0.0, 0.0, -5e3]u"N/m")),
                  PointLoad(e, 0.4, ustrip.(u"N", [0.0, 0.0, -1e4]u"N")),
                  TributaryLoad(e, [0.0, 0.5, 1.0], ustrip.(u"m", [0.6, 1.4, 0.3]u"m"), ustrip(u"Pa", 2e3u"Pa")))
        end
        push!(loads, NodeForce(nodes[end], ustrip.(u"N", [1e3, 0.0, 0.0]u"N")))
        m = Model(nodes, els, loads)
        Asap._first_order_state!(m, "test")
        assert_equilibrium(m)
        Asap._check_stored_loads(m)
        @test (@allocated Asap._check_stored_loads(m)) <= 64
        t = minimum(@elapsed(Asap._check_stored_loads(m)) for _ in 1:20)
        @test t / length(m.loads) <= 250e-9
    end

    @testset "errors: unsupported loads and seeds fail loudly, naming the load" begin
        # A thickness seed on an AreaLoad shell is fine (pressure is an input).
        s = _ls_strip(_LS_SHELL_P0)
        m2 = Model(s.model.nodes, s.shells, Asap.AbstractLoad[s.area])
        Asap._first_order_state!(m2, "test")
        assert_equilibrium(m2)
        @test displacement_tangent(m2, factor_stiffness(m2), m2.u, [ParameterSeed(shells = [s.shells[1] => iso_seed(s.shells[1].section; dt = 1.0)])]) isa Matrix{Float64}
        # Magnitude seed on a zero-pressure tributary load.
        h0 = _ls_frame(_LS_FRAME_P0)
        h0.loads[3].pressure = 0.0
        process!(h0.model); Asap._first_order_state!(h0.model, "test"); assert_equilibrium(h0.model)
        err = try
            displacement_tangent(h0.model, factor_stiffness(h0.model), h0.model.u, [ParameterSeed(loads = [h0.loads[3] => 1.0])]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("TributaryLoad", err.msg)
        # A load that is not in the model; a Quantity seed (refused: seeds are plain SI,
        # A-7 step 3); wrong arity.
        stray = LineLoad(h0.beam1, ustrip.(u"N/m", [0.0, 0.0, -1.0]u"N/m"))
        @test_throws ArgumentError displacement_tangent(h0.model, factor_stiffness(h0.model), h0.model.u, [ParameterSeed(loads = [stray => (0.0, 0.0, 1.0)])])
        @test_throws ArgumentError ParameterSeed(loads = [h0.loads[1] => (0.0, 0.0, 1.0) .* u"N"])   # a Quantity is refused
        @test_throws ArgumentError ParameterSeed(loads = [h0.loads[1] => 1.0u"N/m"])
        @test_throws ArgumentError ParameterSeed(loads = [h0.loads[2] => (1.0, 0.0, 0.0) .* u"N"])   # SI numbers only
        # Changing a section after solving: the stored stiffness is stale.
        h1 = _ls_frame(_LS_FRAME_P0)
        h1.beam1.section = Section(; A = 0.013, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
        @test_throws ArgumentError displacement_tangent(h1.model, factor_stiffness(h1.model), h1.model.u, [ParameterSeed(frames = [h1.beam1 => (; A = 1.0)])])
    end
end
