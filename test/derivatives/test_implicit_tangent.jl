#=
Tangent-mode sensitivities du/dp (implicit differentiation, piece 2)
===================================================================

`displacement_tangent` solves K du/dp = −(dK/dp) u on the factor `solve!` left in the
model (here fixed nodal loads, dF/dp = 0; loads that depend on the parameters are in
test_load_sensitivities.jl). Checked against:
- a closed form for the Euler–Bernoulli cantilever (case (a) of test_forwarddiff.jl),
- central finite differences (FD) of the Float64 solve (cases (a) and (b)),
- the error paths (unknown seed target, stale model, no factor), and a LineLoad model
  under a stiffness-only seed.

FD: central difference, relative step h = 1e-6·|p| (as in test_forwarddiff.jl).
Tolerances (ENGINEERING JUDGMENT, not from a code):
- tangent vs FD: rtol = 1e-6. FD truncation ~h²·u'''/6 ≈ 1e-12 relative and
  round-off ~eps/1e-6 ≈ 2e-10 relative (times conditioning), both far inside 1e-6.
  The FD reference itself is checked by step halving at rtol = 1e-6.
- tangent vs closed form: rtol = 1e-9. The discrete Euler–Bernoulli cantilever is
  exact (cubic shape functions; δ matches −PL³/(3EI) to 1e-12 in test_forwarddiff.jl)
  and the tangent is the exact derivative of the discrete model, so only round-off
  (eps·cond(K)) separates them.
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using Unitful

const _TG_FD_RTOL = 1e-6
const _TG_FD_STEP = 1e-6
const _TG_CF_RTOL = 1e-9

_tg_fd(f, p; rel = _TG_FD_STEP) = (h = rel * abs(p); (f(p + h) - f(p - h)) / (2h))

# (a) Euler–Bernoulli cantilever along x, tip load P in −z (case (a) of test_forwarddiff.jl).
const _TG_P = 1000.0     # N
const _TG_IX = 1e-5      # m⁴, governs this bending plane (checked against the closed form)

function _tg_cantilever(L, E)
    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2 = Node(ustrip.(u"m", [L * u"m", 0.0u"m", 0.0u"m"]), :free)
    sec = Section(; A = 0.01, E = E, G = 80e9, Iz = _TG_IX, Iy = 2e-5, J = 1e-5, ρ = 7850.0)
    el = Element(n1, n2, sec)
    model = Model([n1, n2], [el], [NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -_TG_P * u"N"]))])
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return model, n2, el
end
_tg_tip_uz(L, E) = (m = _tg_cantilever(L, E); m[1].u[m[2].globalID[3]])

# (b) 3×1 m ShellTri3 plate strip, x = 0 edge fixed, −z load on the free edge
# (case (b) of test_forwarddiff.jl). `Lx` stretches the strip; `y2` moves one interior
# node (an irregular geometry change).
function _tg_strip(; t = 0.2, E = 30e9, Lx = 3.0, y2 = 1.0)
    grid = [Node(ustrip.(u"m", [x * Lx / 3 * u"m", (x == 1.0 && y == 1.0 ? y2 : y) * u"m", 0.0u"m"]), x == 0 ? :fixed : :free)
            for x in 0.0:1.0:3.0, y in 0.0:1.0:1.0]
    shells = ShellTri3[]
    for i in 1:3
        a, b, c, d = grid[i, 1], grid[i + 1, 1], grid[i + 1, 2], grid[i, 2]
        push!(shells, ShellTri3((a, b, c), ShellSection(; t = t, E = E, ν = 0.2, ρ = 0.0)))
        push!(shells, ShellTri3((a, c, d), ShellSection(; t = t, E = E, ν = 0.2, ρ = 0.0)))
    end
    loads = Asap.AbstractLoad[NodeForce(grid[4, j], ustrip.(u"N", [0.0u"N", 0.0u"N", -500.0u"N"])) for j in 1:2]
    model = Model(vec(grid), shells, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return model, grid, shells
end
_tg_strip_w(; kw...) = (m = _tg_strip(; kw...); m[1].u[m[2][4, 1].globalID[3]])

@testset "Tangent sensitivities du/dp" begin
    @testset "(a) cantilever: closed form and FD" begin
        L0, E0 = 3.0, 200e9
        model, tip, el = _tg_cantilever(L0, E0)
        seeds = [ParameterSeed(nodes = [tip => (1.0, 0.0, 0.0)]),   # d/dL: the tip moves along x
                 ParameterSeed(frames = [el => (; E = 1.0)])]       # d/dE
        du = displacement_tangent(model, factor_stiffness(model), model.u, seeds)
        dδdL, dδdE = du[tip.globalID[3], 1], du[tip.globalID[3], 2]

        # Closed form. Euler–Bernoulli cantilever, end load P: δ(L, E) = −P L³ / (3 E I).
        #   ∂δ/∂L = −3 P L² / (3 E I) = −P L² / (E I)
        #   ∂δ/∂E = +P L³ / (3 E² I)            (d(1/E)/dE = −1/E²)
        @test isapprox(dδdL, -_TG_P * L0^2 / (E0 * _TG_IX); rtol = _TG_CF_RTOL)
        @test isapprox(dδdE, _TG_P * L0^3 / (3 * E0^2 * _TG_IX); rtol = _TG_CF_RTOL)

        @test isapprox(dδdL, _tg_fd(L -> _tg_tip_uz(L, E0), L0); rtol = _TG_FD_RTOL)
        @test isapprox(dδdE, _tg_fd(E -> _tg_tip_uz(L0, E), E0); rtol = _TG_FD_RTOL)
        # The fixed DOFs do not move.
        @test all(iszero, du[model._fixedDOFs, :])
    end

    @testset "(b) shell strip: FD" begin
        model, grid, shells = _tg_strip()
        w = grid[4, 1].globalID[3]
        seeds = [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in shells]),
                 ParameterSeed(shells = [s => iso_seed(s.section; dE = 1.0, E = 30e9) for s in shells]),
                 ParameterSeed(nodes = [grid[i, j] => ((i - 1) / 3, 0.0, 0.0) for i in 2:4, j in 1:2]),
                 ParameterSeed(nodes = [grid[2, 2] => (0.0, 1.0, 0.0)])]
        du = displacement_tangent(model, factor_stiffness(model), model.u, seeds)
        refs = ((p -> _tg_strip_w(t = p), 0.2), (p -> _tg_strip_w(E = p), 30e9),
                (p -> _tg_strip_w(Lx = p), 3.0), (p -> _tg_strip_w(y2 = p), 1.0))
        for (j, (f, p0)) in enumerate(refs)
            fd = _tg_fd(f, p0)
            @test isapprox(fd, _tg_fd(f, p0; rel = _TG_FD_STEP / 2); rtol = _TG_FD_RTOL)  # FD reference is converged
            @test isapprox(du[w, j], fd; rtol = _TG_FD_RTOL)
        end
        # The whole displacement field, not just the tip (max-norm relative).
        fdfield = (_tg_strip(t = 0.2 * (1 + 1e-6))[1].u .- _tg_strip(t = 0.2 * (1 - 1e-6))[1].u) ./ (2 * 0.2e-6)
        @test isapprox(du[:, 1], fdfield; rtol = _TG_FD_RTOL, norm = x -> maximum(abs, x))
    end

    @testset "errors: unsupported or inconsistent input fails loudly" begin
        model, tip, el = _tg_cantilever(3.0, 200e9)
        f = factor_stiffness(model)                    # the factor of the solved state
        s = [ParameterSeed(frames = [el => (; E = 1.0)])]
        # A node that is not in the model.
        stray = Node(ustrip.(u"m", [9.0u"m", 0.0u"m", 0.0u"m"]), :free)
        @test_throws ArgumentError displacement_tangent(model, factor_stiffness(model), model.u, [ParameterSeed(nodes = [stray => (1.0, 0.0, 0.0)])])
        # Unknown seed key; infinite property (Bernoulli Ay) seeded.
        @test_throws ArgumentError ParameterSeed(frames = [el => (; Eb = 1.0)])
        @test_throws ArgumentError displacement_tangent(model, factor_stiffness(model), model.u, [ParameterSeed(frames = [el => (; Ay = 1.0)])])
        # Floor factor seed on a model.
        @test_throws ArgumentError displacement_tangent(model, factor_stiffness(model), model.u, [ParameterSeed(factor = 1.0)])
        # Geometry changed after solving: the stored element stiffness is stale.
        tip.position = (3.3, tip.position[2], tip.position[3])  # m
        @test_throws ArgumentError displacement_tangent(model, f, model.u, s)
        tip.position = (3.0, tip.position[2], tip.position[3])
        @test_throws ArgumentError displacement_tangent(model, f, model.u, s)   # an undo is an edit (0060)
        # A factor from before a stiffness change (re-processed and re-solved since): the
        # sensitivities never factor, and refuse a stale factor. (Before A-8 piece 1c this
        # case dropped the factor the model held; the sensitivities take the factor
        # explicitly now, docs/solve_plan.md §2.6.)
        # (The seed names model2's own element, so only the factor can fail.)
        model2, _, el2 = _tg_cantilever(3.0, 200e9)
        s2 = [ParameterSeed(frames = [el2 => (; E = 1.0)])]
        f2 = factor_stiffness(model2)
        (process!(model2); Asap._first_order_state!(model2, "test"))
        @test_throws ArgumentError displacement_tangent(model2, f2, model2.u, s2)
        @test displacement_tangent(model2, factor_stiffness(model2), model2.u, s2) isa Matrix{Float64}
        # u from a rigid-link solve (audit model S2, register A-41(b)): `solve!(m)` of a linked model
        # overwrites m.u with the linked solution. Before 0061 it was accepted by an unlinked
        # tangent and differed from the correct one by ~20%; since 0061 §2.4, §4 the factor
        # carries the model's links and the tangent goes through them (test_link_sensitivities.jl).
        nl = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, 3.0], :free),
              Node([4.0, 0.0, 3.0], :free), Node([4.0, 0.0, 0.0], :fixed)]
        secl = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)
        ell = Element[Element(nl[1], nl[2], secl), Element(nl[2], nl[3], secl), Element(nl[3], nl[4], secl)]
        ml = Model(nl, ell, Asap.AbstractLoad[NodeForce(nl[2], [1.0e4, 0.0, 0.0]),
                                              LineLoad(ell[2], [0.0, 0.0, -2.0e3])])
        Asap._first_order_state!(ml, "test")
        sl = [ParameterSeed(frames = [ell[1] => (; E = 1.0)])]
        @test displacement_tangent(ml, factor_stiffness(ml), ml.u, sl) isa Matrix{Float64}
        push!(ml.links, RigidLink(nl[2], nl[3]))
        update!(ml; values_only = true)
        Asap._first_order_state!(ml, "test")
        @test ml._u_generation == ml._load_generation          # a linked solve is a linear solve (0061 §2.4)
        fl = factor_stiffness(ml)
        @test fl._G !== nothing
        dul = displacement_tangent(ml, fl, ml.u, sl)
        @test dul[nl[3].globalID[1], 1] ≈ dul[nl[2].globalID[1], 1] rtol = 1e-12   # u_x tied (θ × r has no x part: r ∥ x)
        # with the links removed, the linked u is refused by its stamp (the update re-assembles the loads)
        empty!(ml.links)
        update!(ml; values_only = true)
        @test_throws r"model.u was not solved from the current load assembly" displacement_tangent(ml, factor_stiffness(ml), ml.u, sl)
        Asap._first_order_state!(ml, "test")                                     # a linear solve is accepted again
        @test displacement_tangent(ml, factor_stiffness(ml), ml.u, sl) isa Matrix{Float64}
        # A LineLoad does not depend on E, and with Bernoulli members under a load that
        # only bends and stretches them, u ∝ 1/E: du/dE = −u/E.
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed); n2 = Node(ustrip.(u"m", [3.0u"m", 0.0u"m", 0.0u"m"]), :free)
        el3 = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-5, Iy = 2e-5, J = 1e-5, ρ = 7850.0))
        m3 = Model([n1, n2], [el3], Asap.AbstractLoad[LineLoad(el3, ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", -1e3u"N/m"]))])
        Asap._first_order_state!(m3, "test")
        assert_equilibrium(m3)
        @test isapprox(displacement_tangent(m3, factor_stiffness(m3), m3.u, [ParameterSeed(frames = [el3 => (; E = 1.0)])])[:, 1],
                       -m3.u ./ 200e9; rtol = 1e-10)
        # A member along global Y moved transversely: accepted since the axis rule has no
        # Y branch (U-5); the finite-difference check is in test_geometry_demand_tangent.jl.
        n4 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed); n5 = Node(ustrip.(u"m", [0.0u"m", 3.0u"m", 0.0u"m"]), :free)
        el4 = Element(n4, n5, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-5, Iy = 2e-5, J = 1e-5, ρ = 7850.0))
        m4 = Model([n4, n5], [el4], [NodeForce(n5, ustrip.(u"N", [0.0u"N", 0.0u"N", -1e3u"N"]))])
        Asap._first_order_state!(m4, "test")
        assert_equilibrium(m4)
        @test displacement_tangent(m4, factor_stiffness(m4), m4.u, [ParameterSeed(nodes = [n5 => (1.0, 0.0, 0.0)])]) isa Matrix{Float64}
        @test displacement_tangent(m4, factor_stiffness(m4), m4.u, [ParameterSeed(nodes = [n5 => (0.0, 1.0, 0.0)])]) isa Matrix{Float64}
        # A section with one shear area finite (whose seeded derivative would be a silent
        # zero) can no longer be built: `Section` throws (C-10).
        @test_throws ArgumentError Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-5, Iy = 2e-5, J = 1e-5, ρ = 7850.0,
                                           Ay = 0.004)
    end

    @testset "seed units: plain SI numbers only; a Quantity is refused (A-7 step 3)" begin
        model, tip, el = _tg_cantilever(3.0, 200e9)
        # Seeds take plain numbers in SI. A Quantity is refused, never stripped, whatever
        # its dimension; a dimensional factor (dα/dp is dimensionless) throws too.
        @test_throws ArgumentError ParameterSeed(frames = [el => (; E = 1.0u"Pa")])
        @test_throws ArgumentError ParameterSeed(frames = [el => (; Iz = 1.0u"m^2")])
        @test_throws ArgumentError ParameterSeed(nodes = [tip => (1.0, 0.0, 0.0) .* u"m"])
        @test_throws ArgumentError ParameterSeed(factor = 1.0u"m")
        # Other units convert at the call site, naming the SI unit: 1 MPa = 1e6 Pa,
        # 1 mm = 1e-3 m (the result is linear in the seed).
        du = displacement_tangent(model, factor_stiffness(model), model.u, [ParameterSeed(frames = [el => (; E = 1.0)]),   # Pa
                                          ParameterSeed(frames = [el => (; E = 1.0e6)]),
                                          ParameterSeed(nodes = [tip => (1.0, 0.0, 0.0)]),   # m
                                          ParameterSeed(nodes = [tip => ustrip.(u"m", (1.0, 0.0, 0.0) .* u"mm")])])
        @test isapprox(du[:, 2], 1e6 .* du[:, 1]; rtol = 1e-12)
        @test isapprox(du[:, 4], 1e-3 .* du[:, 3]; rtol = 1e-12)
    end
end
