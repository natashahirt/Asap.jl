#=
Global equilibrium check (Register A-11)
========================================

`check_equilibrium` sums the applied loads from their definitions and the reactions
(supports and grounded springs), forces and moments about the origin. These tests show
it passes on correct models of every load type, and fails on load-assembly defects
planted by a test-only fixture (the assembled P or Pf is altered after `process!`,
src untouched), including a defect with zero net force and a nonzero net moment.
=#

using Test
using Asap
using LinearAlgebra, SparseArrays

_norm(t) = norm(collect(t))

# A load type with no resultant definition (the check must refuse it).
struct _NoResultantLoad <: Asap.AbstractLoad
    id::Symbol
end

@testset "Equilibrium check (A-11)" begin
    # Section in SI: A, E, G, Ix, Iy, J, ρ.
    sec = Section(1.0e-2, 200e9, 80e9, 1.0e-4, 2.0e-4, 1.0e-5, 7850.0)

    # An inclined, three-dimensional frame placed at `o`. Every element load type, and
    # every release type.
    function frame_model(; loads_of = default_loads, o = (12.0, -7.0, 3.0))
        p(x, y, z) = [o[1] + x, o[2] + y, o[3] + z]
        n1 = Node(p(0.0, 0.0, 0.0), :fixed)
        n2 = Node(p(0.0, 0.0, 4.0), :free)
        n3 = Node(p(5.0, 1.0, 4.5), :free)
        n4 = Node(p(5.0, 1.0, 0.0), :fixed)
        n5 = Node(p(5.0, 6.0, 4.5), :free)
        n6 = Node(p(5.0, 6.0, 0.0), :fixed)
        nodes = [n1, n2, n3, n4, n5, n6]
        els = Element[Element(n1, n2, sec), Element(n2, n3, sec; release = :fixedfree),
                      Element(n3, n4, sec), Element(n3, n5, sec; release = :freefixed),
                      Element(n5, n6, sec), Element(n2, n5, sec; release = :freefree)]
        return Model(nodes, els, loads_of(nodes, els)), nodes, els
    end
    default_loads(n, e) = Asap.AbstractLoad[
        NodeForce(n[2], [3.0e3, -1.0e3, -2.0e3]),
        NodeMoment(n[3], [1.5e3, -2.0e3, 0.5e3]),
        NodeForce(n[1], [7.0e2, 0.0, -9.0e2]),           # on a support node
        LineLoad(e[2], [0.0, 4.0e2, -2.5e3]),
        PointLoad(e[4], 0.3, [1.0e3, 0.0, -4.0e3]),
        GravityLoad(e[1], 9.81),
        GravityLoad(e[6], 9.81),
        TributaryLoad(e[5], [0.0, 0.25, 0.7, 1.0], [0.0, 1.2, 0.8, 0.3], 2.0e3, (1.0, 0.5, -0.2)),
    ]

    # A slab of triangles fanned from its first corner (plan polygon `pts`, at z = 0),
    # distributed to pinned edge beams.
    function trib_model(pts; axis = nothing)
        c = [Node([p[1], p[2], 0.0], :pinned) for p in pts]
        n = length(c)
        beams = Element[Element(c[i], c[mod1(i + 1, n)], sec) for i in 1:n]
        slab = [ShellTri3((c[1], c[i], c[i + 1]), 0.2, 30e9, 0.2; ρ = 0.0) for i in 2:(n - 1)]
        load = AreaLoad(slab, 5.0e3; distribute_to = beams, axis = axis)
        return Model(c, beams, Asap.AbstractLoad[load]), load
    end

    @testset "Correct models pass" begin
        model, _, _ = frame_model()
        solve!(model)
        r = check_equilibrium(model)
        @test r.rtol == 1e-8
        @test norm(collect(r.force_residual)) <= 1e-8 * r.force_scale
        @test norm(collect(r.moment_residual)) <= 1e-8 * r.moment_scale
        # The sums are not trivially zero: the gross force is of the size of the loads.
        @test r.force_scale > 2.0e4

        # FrameModel with the same loads
        m2, n, e = frame_model()
        fm = FrameModel(n, e, m2.loads)
        solve!(fm)
        @test (check_equilibrium(fm); true)

        # Truss
        t1 = TrussNode([0.0, 0.0, 0.0], :pinned)
        t2 = TrussNode([4.0, 0.0, 0.0], :pinned)
        t3 = TrussNode([2.0, 3.0, 1.0], :pinned)
        t4 = TrussNode([2.0, 1.0, 4.0], :free)
        ts = TrussSection(1.0e-3, 200e9, 7850.0)
        truss = TrussModel([t1, t2, t3, t4],
            [TrussElement(t1, t4, ts), TrussElement(t2, t4, ts), TrussElement(t3, t4, ts)],
            [NodeForce(t4, [1.0e3, 2.0e3, -5.0e3])])
        solve!(truss)
        @test (check_equilibrium(truss); true)

        # Shell model: pressure on an inclined, offset triangulated plate (AreaLoad to nodes)
        corners = [[2.0, 1.0, 0.5], [6.0, 1.0, 1.5], [6.0, 4.0, 1.5], [2.0, 4.0, 0.5]]
        grid = [Node(corners[1] .+ (i / 4) .* (corners[2] .- corners[1]) .+
                     (j / 3) .* (corners[4] .- corners[1]),
                     (i == 0 || i == 4) ? :fixed : :free) for i in 0:4, j in 0:3]
        shells = ShellTri3[]
        for i in 1:4, j in 1:3
            a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            push!(shells, ShellTri3((a, b, c), 0.2, 30e9, 0.2; ρ = 0.0))
            push!(shells, ShellTri3((a, c, d), 0.2, 30e9, 0.2; ρ = 0.0))
        end
        sm = ShellModel(vec(grid), shells,
            Asap.AbstractLoad[AreaLoad(shells, [1.0e3, -2.0e3, -5.0e3]),
                              NodeForce(grid[3, 2], [0.0, 0.0, -1.0e4])])
        solve!(sm)
        @test (check_equilibrium(sm); true)
    end

    @testset "Moments about the model, not the global origin" begin
        # Survey coordinates: the same frame 1e6 m from the origin. It passes when correct,
        # and a dropped 1 kN·m NodeMoment still fails (about the origin it would be lost in
        # a moment scale of ~1e6 m × the loads).
        far = (1.0e6, 1.0e6, 0.0)
        model, _, _ = frame_model(o = far)
        solve!(model)
        r = check_equilibrium(model)
        @test all(abs.(r.about .- (far[1] + 2.5, far[2] + 3.0, 2.25)) .< 1e-6)
        drop = n -> Asap.AbstractLoad[NodeForce(n[2], [3.0e3, -1.0e3, -2.0e3]),
                                      NodeMoment(n[3], [0.0, 1.0e3, 0.0])]
        model, nodes, _ = frame_model(o = far, loads_of = (n, e) -> drop(n))
        solve!(model)
        @test (check_equilibrium(model); true)
        model, nodes, _ = frame_model(o = far, loads_of = (n, e) -> drop(n))
        process!(model)
        model.P[nodes[3].globalID[5]] = 0.0
        solve!(model)
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" check_equilibrium(model)
    end

    @testset "Beam-distributed AreaLoads: the assembled split" begin
        # Convex panels, two-way and one-way: global balance, and the split matches
        # pressure × true area in force and moment.
        for (pts, axis) in (([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)], nothing),
                            ([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)], (1.0, 0.0)),
                            ([(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 4.0)], nothing))
            m, _ = trib_model(pts; axis = axis)
            solve!(m)
            @test (check_equilibrium(m); true)
        end
        # A non-convex (L-shaped) panel: the re-entrant corner fold moves the moment by
        # about 1 % (Register A-41(e)); the force is still compared and the model passes.
        L = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (2.0, 2.0), (2.0, 5.0), (0.0, 5.0)]
        m, _ = trib_model(L)
        solve!(m)
        @test (check_equilibrium(m); true)

        # Planted split defect, lost area: one member load at half width, assembled.
        # The model balances what it was loaded with; the split check catches it.
        quad = [(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 4.0)]
        m, load = trib_model(quad)
        process!(m)
        load._tributary_loads[1].widths .*= 0.5
        update!(m; loads_only = true)
        solve!(m)
        err = try
            check_equilibrium(m); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :equilibrium && err.data.balance === :tributary_split

        # Planted split defect with the same force and a different moment: one member
        # load's (asymmetric) profile mirrored end for end on a convex panel.
        m, load = trib_model(quad)
        process!(m)
        t = load._tributary_loads[1]
        @test t.widths != reverse(t.widths)                 # the mirror changes the moment
        t.positions .= 1.0 .- reverse(t.positions)
        reverse!(t.widths)
        update!(m; loads_only = true)
        solve!(m)
        err = try
            check_equilibrium(m); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :equilibrium && err.data.balance === :tributary_split
        @test _norm(err.data.force_residual) <= 1e-8 * err.data.force_scale
        @test _norm(err.data.moment_residual) > 1e-6 * err.data.moment_scale
    end

    @testset "Grounded springs are support reactions" begin
        # A cantilever held at its tip by springs only (translational and rotational).
        n1 = Node([1.0, 2.0, 0.0], :fixed)
        n2 = Node([5.0, 2.0, 0.0], :free)
        model = Model([n1, n2], Element[Element(n1, n2, sec)],
                      Asap.AbstractLoad[NodeForce(n2, [1.0e3, -2.0e3, -3.0e4]),
                                        NodeMoment(n2, [0.0, 0.0, 4.0e3])])
        add_springs!(model, Spring(n2, [1.0e6, 2.0e6, 5.0e5, 1.0e5, 1.0e5, 1.0e5]))
        solve!(model)
        @test (check_equilibrium(model); true)
        # The springs carry a real part of the load: without them the sums do not balance.
        empty!(model.springs)
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" check_equilibrium(model)
    end

    # Test-only fixture: process the model, alter its assembled load vectors, and solve
    # without reprocessing, as a load-assembly defect would.
    function solve_with_defect!(model, defect!)
        process!(model)
        defect!(model)
        solve!(model)
        return model
    end

    @testset "Planted load-assembly defects fail" begin
        # A doubled nodal force at a free DOF
        model, nodes, _ = frame_model()
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" solve_with_defect!(model,
            m -> (m.P[nodes[2].globalID[1]] *= 2)) |> check_equilibrium

        # A load at a support DOF assembled with the wrong sign (it goes straight into
        # the reaction, so only the definition-side sum can catch it)
        model, nodes, _ = frame_model()
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" solve_with_defect!(model,
            m -> (m.P[nodes[1].globalID[3]] *= -1)) |> check_equilibrium

        # A member load whose fixed-end forces were assembled at half size
        model, _, els = frame_model()
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" solve_with_defect!(model,
            m -> (m.Pf[els[2].globalID] .*= 0.5)) |> check_equilibrium

        # A small defect: one component of one load off by 0.1 %
        model, nodes, _ = frame_model()
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" solve_with_defect!(model,
            m -> (m.P[nodes[2].globalID[3]] *= 1.001)) |> check_equilibrium

        # The same models pass when no defect is planted
        model, _, _ = frame_model()
        @test (check_equilibrium(solve_with_defect!(model, m -> nothing)); true)
    end

    @testset "Planted defects: ShellModel and TrussModel" begin
        # ShellModel (no Pf): one node's lump of an AreaLoad halved.
        grid = [Node([i, j, 0.0], (i == 0 || i == 3) ? :fixed : :free) for i in 0.0:1.0:3.0, j in 0.0:1.0:2.0]
        shells = ShellTri3[]
        for i in 1:3, j in 1:2
            a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            push!(shells, ShellTri3((a, b, c), 0.2, 30e9, 0.2; ρ = 0.0), ShellTri3((a, c, d), 0.2, 30e9, 0.2; ρ = 0.0))
        end
        mk() = ShellModel(vec(grid), shells, Asap.AbstractLoad[AreaLoad(shells, 4.0e3)])
        sm = mk()
        solve!(sm)
        @test (check_equilibrium(sm); true)
        sm = mk()
        solve_with_defect!(sm, m -> (m.P[grid[2, 2].globalID[3]] *= 0.5))
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" check_equilibrium(sm)

        # TrussModel: one nodal force component assembled at the wrong DOF.
        t1 = TrussNode([0.0, 0.0, 0.0], :pinned)
        t2 = TrussNode([4.0, 0.0, 0.0], :pinned)
        t3 = TrussNode([2.0, 3.0, 1.0], :pinned)
        t4 = TrussNode([2.0, 1.0, 4.0], :free)
        ts = TrussSection(1.0e-3, 200e9, 7850.0)
        tmk() = TrussModel([t1, t2, t3, t4],
            [TrussElement(t1, t4, ts), TrussElement(t2, t4, ts), TrussElement(t3, t4, ts)],
            [NodeForce(t4, [1.0e3, 2.0e3, -5.0e3])])
        tm = tmk()
        solve_with_defect!(tm, m -> (m.P[t4.globalID[1]], m.P[t4.globalID[2]]) =
                                    (m.P[t4.globalID[2]], m.P[t4.globalID[1]]))
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" check_equilibrium(tm)
    end

    @testset "Moments are checked: zero net force, nonzero net moment" begin
        # A NodeMoment dropped from the assembly: the forces still balance.
        model, nodes, _ = frame_model()
        solve_with_defect!(model, m -> (m.P[nodes[3].globalID[4:6]] .= 0.0))
        err = try
            check_equilibrium(model); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :equilibrium
        @test norm(collect(err.data.force_residual)) <= 1e-8 * err.data.force_scale
        @test norm(collect(err.data.moment_residual)) > 1e-3 * err.data.moment_scale

        # A force couple: two equal and opposite forces, one assembled at the wrong node.
        # Net force is zero either way; only the moment changes.
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([3.0, 0.0, 0.0], :free)
        n3 = Node([3.0, 2.0, 0.0], :free)
        n4 = Node([0.0, 2.0, 0.0], :fixed)
        els = Element[Element(n1, n2, sec), Element(n2, n3, sec), Element(n3, n4, sec)]
        couple() = Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, 5.0e3]),
                                     NodeForce(n3, [0.0, 0.0, -5.0e3])]
        good = Model([n1, n2, n3, n4], els, couple())
        solve!(good)
        @test (check_equilibrium(good); true)
        bad = Model([n1, n2, n3, n4], els, couple())
        solve_with_defect!(bad, m -> begin
            m.P[n2.globalID[3]] -= 5.0e3        # the +5 kN at n2 ...
            m.P[n3.globalID[3]] += 5.0e3        # ... assembled at n3 instead
        end)
        err = try
            check_equilibrium(bad); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :equilibrium
        @test norm(collect(err.data.force_residual)) <= 1e-8 * err.data.force_scale
        # The moment residual is the misplaced couple: 5 kN × 2 m about the global x axis.
        @test isapprox(abs(err.data.moment_residual[1]), 1.0e4; rtol = 1e-6)
    end

    @testset "Refused inputs throw, never skipped" begin
        # Not processed
        model, _, _ = frame_model()
        @test_throws ArgumentError check_equilibrium(model)


        # A load type without a resultant definition
        model, _, _ = frame_model()
        solve!(model)
        push!(model.loads, _NoResultantLoad(:mystery))
        @test_throws ArgumentError check_equilibrium(model)

        # An element load on an eccentric element
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([4.0, 0.0, 0.0], :fixed)
        el = Element(n1, n2, sec; eccentricity = (0.0, 0.0, 0.0, 0.3))
        model = Model([n1, n2], Element[el], Asap.AbstractLoad[LineLoad(el, [0.0, 0.0, -1.0e3])])
        solve!(model)
        @test_throws ArgumentError check_equilibrium(model)

        # A beam-distributed AreaLoad whose geometry moved after its split was assembled
        tm, _ = trib_model([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)])
        solve!(tm)
        tm.nodes[3].position = (4.0, 3.5, 0.0)
        @test_throws ArgumentError check_equilibrium(tm)

        # Reactions not written by a linear solve: P-Δ, and partial post-processing
        model, _, _ = frame_model()
        solve_pdelta!(model)
        @test_throws ArgumentError check_equilibrium(model)
        # A P-Δ run that throws partway (a non-finite load makes the first P-Δ factorization
        # singular, after the linear solve succeeded) leaves the model refused.
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([0.0, 0.0, 4.0], :free)
        pm = Model([n1, n2], Element[Element(n1, n2, sec)],
                   Asap.AbstractLoad[NodeForce(n2, [1.0e3, 0.0, -1.0e4]), NodeForce(n2, [0.0, NaN, 0.0])])
        @test_throws Exception solve_pdelta!(pm)
        @test_throws ArgumentError check_equilibrium(pm)
        model, _, _ = frame_model()
        solve!(model; postprocess = :elements)
        @test_throws ArgumentError check_equilibrium(model)
        solve!(model)                                   # a full solve makes it checkable
        @test (check_equilibrium(model); true)
    end

    @testset "Stale reactions fail loudly" begin
        # A load changed and re-assembled after the solve: the reactions belong to the old
        # loads, so the sums do not balance.
        model, _, _ = frame_model()
        solve!(model)
        model.loads[1].value = [6.0e3, -1.0e3, -2.0e3]
        update!(model; loads_only = true)
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" check_equilibrium(model)
    end

    @testset "Rigid links: internal, self-equilibrated" begin
        # Master free (it sits on a column): the link forces are internal and balance.
        a = Node([0.0, 0.0, 0.0], :free)
        b = Node([0.0, 0.0, 0.5], :free)
        c = Node([4.0, 0.0, 0.5], :fixed)
        base = Node([0.0, 0.0, -3.0], :fixed)
        els = Element[Element(b, c, sec), Element(base, a, sec)]
        model = Model([a, b, c, base], els,
            Asap.AbstractLoad[NodeForce(b, [1.0e3, 2.0e3, -5.0e3]), LineLoad(els[1], [0.0, 0.0, -1.0e3])])
        solve!(model, [RigidLink(a, b)])
        @test (check_equilibrium(model); true)

        # Master a support: the reactions written by `solve!(model, links)` include the force
        # the link carries into the supported master, (Gᵀ(S·u − F)) at the fixed DOFs.
        # Found by this check (Register A-11, broken until then); fixed by A-40.
        a = Node([0.0, 0.0, 0.0], :fixed)
        b = Node([0.0, 0.0, 0.5], :free)
        c = Node([4.0, 0.0, 0.5], :fixed)
        els = Element[Element(b, c, sec)]
        model = Model([a, b, c], els,
            Asap.AbstractLoad[NodeForce(b, [1.0e3, 2.0e3, -5.0e3]), LineLoad(els[1], [0.0, 0.0, -1.0e3])])
        solve!(model, [RigidLink(a, b)])
        @test (check_equilibrium(model); true)
    end

    @testset "the :equilibrium AsapAnalysisError message names the residuals" begin
        model, nodes, _ = frame_model()
        solve_with_defect!(model, m -> (m.P[nodes[2].globalID[1]] *= 2))
        msg = try
            check_equilibrium(model); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("AsapAnalysisError (:equilibrium)", msg)
        @test occursin("Force residual", msg) && occursin("moment residual", msg)
    end
end

# The pure path (A-11 for the A-8 solve the engine calls): check_equilibrium(model, f, U,
# basis), one balance per basis column, nothing read from model.reactions/u/loads.
@testset "Equilibrium check on the pure path (A-11)" begin
    sec = Section(1.0e-2, 200e9, 80e9, 1.0e-4, 2.0e-4, 1.0e-5, 7850.0)
    """A 3-D portal: every element load type, a load on a support node, a spring."""
    function portal()
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([0.0, 0.0, 4.0], :free)
        n3 = Node([5.0, 1.0, 4.5], :free)
        n4 = Node([5.0, 1.0, 0.0], :fixed)
        els = Element[Element(n1, n2, sec), Element(n2, n3, sec; release = :fixedfree),
                      Element(n4, n3, sec)]
        loads = Asap.AbstractLoad[NodeForce(n2, [3.0e3, -1.0e3, -2.0e3]),
                                  NodeMoment(n3, [1.5e3, -2.0e3, 0.5e3]),
                                  NodeForce(n1, [7.0e2, 0.0, -9.0e2]),   # on a support
                                  LineLoad(els[2], [0.0, 4.0e2, -2.5e3]),
                                  PointLoad(els[3], 0.3, [1.0e3, 0.0, -4.0e3]),
                                  GravityLoad(els[1], 9.81),
                                  TributaryLoad(els[2], [0.0, 0.4, 1.0], [0.0, 1.2, 0.3],
                                                2.0e3, (1.0, 0.5, -0.2))]
        m = Model([n1, n2, n3, n4], els, loads)
        add_springs!(m, [Spring(n3, [4e6, 3e6, 5e6, 1e5, 2e5, 3e5])])
        process!(m)
        return m
    end
    _err(f) = try f(); nothing catch e; e end

    m = portal()
    basis = [m.loads, m.loads[1:3], m.loads[4:end]]    # node loads; member loads apart
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    res = check_equilibrium(m, f, U, basis)
    @test length(res) == 3
    @test all(_norm(r.force_residual) <= 1e-8 * r.force_scale for r in res)

    # Agrees with the model path on the same loads (independent reactions: reactions!).
    solve!(m)
    mp = check_equilibrium(m)
    @test _norm(res[1].force_residual .- mp.force_residual) <= 1e-8 * mp.force_scale
    @test res[1].force_scale ≈ mp.force_scale rtol = 1e-12

    # Wrong displacements (one column 0.1 % off): that column fails, named.
    Ub = copy(U); Ub[:, 2] .*= 1.001
    e = _err(() -> check_equilibrium(m, f, Ub, basis))
    @test e isa AsapAnalysisError && e.kind === :equilibrium && e.data.column == 2
    @test occursin("basis column 2", sprint(showerror, e))

    # Displacements of another basis (a member load missing from column 3's solve).
    Uc = solve(f, load_matrix(m, f, [m.loads, m.loads[1:3], m.loads[4:end-1]]))
    e = _err(() -> check_equilibrium(m, f, Uc, basis))
    @test e isa AsapAnalysisError && e.data.column == 3

    # A load at a support only: no displacement, so only F at the support balances it.
    Ud = solve(f, load_matrix(m, f, [m.loads[3:3]]))
    @test maximum(abs, Ud) <= 1e-12 * maximum(abs, U)
    @test only(check_equilibrium(m, f, Ud, [m.loads[3:3]])).rtol == 1e-8

    @testset "rigid links: reactions through Gᵀ (supported master)" begin
        base = Node([0.0, 0.0, 0.0], :fixed)
        W = Node([0.5, 0.0, 0.0], :free)
        T = Node([0.5, 0.0, 3.0], :free)
        lm = FrameModel([base, W, T], [Element(W, T, sec)],
                        Asap.AbstractLoad[NodeForce(T, [1000.0, 0.0, -1000.0])])
        process!(lm)
        links = [RigidLink(base, W)]
        lf = factor_stiffness(lm; links = links)
        b = [lm.loads]
        @test only(check_equilibrium(lm, lf, solve(lf, load_matrix(lm, lf, b)), b)).rtol == 1e-8
    end

    @testset "refusals" begin
        @test_throws DimensionMismatch check_equilibrium(m, f, U[:, 1:2], basis)
        fg = factor_stiffness(m; geometric_stiffness = spzeros(m.nDOFs, m.nDOFs))
        @test_throws ArgumentError check_equilibrium(m, fg, U, basis)
        other = portal()
        @test_throws ArgumentError check_equilibrium(other, f, U, basis)   # another model
    end
end
