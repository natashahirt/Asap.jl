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
using LinearAlgebra

# A load type with no resultant definition (the check must refuse it).
struct _NoResultantLoad <: Asap.AbstractLoad
    id::Symbol
end

@testset "Equilibrium check (A-11)" begin
    # Section in SI: A, E, G, Ix, Iy, J, ρ.
    sec = Section(1.0e-2, 200e9, 80e9, 1.0e-4, 2.0e-4, 1.0e-5, 7850.0)

    # An inclined, three-dimensional frame away from the origin, so that moments about the
    # origin carry real lever arms. Every element load type, and every release type.
    function frame_model(; loads_of = default_loads)
        o = (12.0, -7.0, 3.0)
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
        ts = TrussSection(1.0e-3, 200e9)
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
            push!(shells, ShellTri3((a, b, c), 0.2, 30e9, 0.2))
            push!(shells, ShellTri3((a, c, d), 0.2, 30e9, 0.2))
        end
        sm = ShellModel(vec(grid), shells,
            Asap.AbstractLoad[AreaLoad(shells, [1.0e3, -2.0e3, -5.0e3]),
                              NodeForce(grid[3, 2], [0.0, 0.0, -1.0e4])])
        solve!(sm)
        @test (check_equilibrium(sm); true)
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
        @test_throws EquilibriumError check_equilibrium(model)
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
        @test_throws EquilibriumError solve_with_defect!(model,
            m -> (m.P[nodes[2].globalID[1]] *= 2)) |> check_equilibrium

        # A load at a support DOF assembled with the wrong sign (it goes straight into
        # the reaction, so only the definition-side sum can catch it)
        model, nodes, _ = frame_model()
        @test_throws EquilibriumError solve_with_defect!(model,
            m -> (m.P[nodes[1].globalID[3]] *= -1)) |> check_equilibrium

        # A member load whose fixed-end forces were assembled at half size
        model, _, els = frame_model()
        @test_throws EquilibriumError solve_with_defect!(model,
            m -> (m.Pf[els[2].globalID] .*= 0.5)) |> check_equilibrium

        # A small defect: one component of one load off by 0.1 %
        model, nodes, _ = frame_model()
        @test_throws EquilibriumError solve_with_defect!(model,
            m -> (m.P[nodes[2].globalID[3]] *= 1.001)) |> check_equilibrium

        # The same models pass when no defect is planted
        model, _, _ = frame_model()
        @test (check_equilibrium(solve_with_defect!(model, m -> nothing)); true)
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
        @test err isa EquilibriumError
        @test norm(collect(err.force_residual)) <= 1e-8 * err.force_scale
        @test norm(collect(err.moment_residual)) > 1e-3 * err.moment_scale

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
        @test err isa EquilibriumError
        @test norm(collect(err.force_residual)) <= 1e-8 * err.force_scale
        # The moment residual is the misplaced couple: 5 kN × 2 m about the global x axis.
        @test isapprox(abs(err.moment_residual[1]), 1.0e4; rtol = 1e-6)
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

        # An AreaLoad distributed to frame elements (tributary split): open question
        c = [Node([0.0, 0.0, 0.0], :pinned), Node([4.0, 0.0, 0.0], :pinned),
             Node([4.0, 3.0, 0.0], :pinned), Node([0.0, 3.0, 0.0], :pinned)]
        beams = Element[Element(c[i], c[mod1(i + 1, 4)], sec) for i in 1:4]
        slab = [ShellTri3((c[1], c[2], c[3]), 0.2, 30e9, 0.2),
                ShellTri3((c[1], c[3], c[4]), 0.2, 30e9, 0.2)]
        model = Model(c, beams, Asap.AbstractLoad[AreaLoad(slab, 5.0e3; distribute_to = beams)])
        solve!(model)
        @test_throws ArgumentError check_equilibrium(model)
    end

    @testset "Stale reactions fail loudly" begin
        # A load changed and re-assembled after the solve: the reactions belong to the old
        # loads, so the sums do not balance.
        model, _, _ = frame_model()
        solve!(model)
        model.loads[1].value = [6.0e3, -1.0e3, -2.0e3]
        update!(model; loads_only = true)
        @test_throws EquilibriumError check_equilibrium(model)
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

        # Master a support: the reactions written by `solve!(model, links)` miss the force
        # the link carries into the supported master (`reactions!` reads the unreduced S
        # at the fixed DOFs). Found by this check; a defect, recorded in Register A-11.
        a = Node([0.0, 0.0, 0.0], :fixed)
        b = Node([0.0, 0.0, 0.5], :free)
        c = Node([4.0, 0.0, 0.5], :fixed)
        els = Element[Element(b, c, sec)]
        model = Model([a, b, c], els,
            Asap.AbstractLoad[NodeForce(b, [1.0e3, 2.0e3, -5.0e3]), LineLoad(els[1], [0.0, 0.0, -1.0e3])])
        solve!(model, [RigidLink(a, b)])
        @test_broken (check_equilibrium(model); true)
    end

    @testset "EquilibriumError message names the residuals" begin
        model, nodes, _ = frame_model()
        solve_with_defect!(model, m -> (m.P[nodes[2].globalID[1]] *= 2))
        msg = try
            check_equilibrium(model); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("EquilibriumError", msg)
        @test occursin("Force residual", msg) && occursin("moment residual", msg)
    end
end
