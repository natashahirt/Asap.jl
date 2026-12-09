#=
SelfWeight: per-shell pressure (Register A-51(c))
=================================================

A `SelfWeight` load applies to each shell its own pressure, (areal density) × g, read from
the shell's current fields whenever the load is assembled. Hand calculations below use
g = 9.80665 m/s² (the default) and ρ = 2400 kg/m³.
=#

using Test
using Asap

@testset "SelfWeight per-shell pressure (A-51(c))" begin
    g0 = 9.80665
    # A 4 m × 3 m plate in two 2 m × 3 m halves (each two 3 m² triangles), thickness
    # tl on the left, tr on the right, fixed at x = 0 and x = 4.
    function plate(tl, tr; ρ = 2400.0)
        n = [Node([x, y, 0.0], (x == 0.0 || x == 4.0) ? :fixed : :free) for x in (0.0, 2.0, 4.0), y in (0.0, 3.0)]
        left = [ShellTri3((n[1, 1], n[2, 1], n[2, 2]), tl, 30e9, 0.2; ρ = ρ),
                ShellTri3((n[1, 1], n[2, 2], n[1, 2]), tl, 30e9, 0.2; ρ = ρ)]
        right = [ShellTri3((n[2, 1], n[3, 1], n[3, 2]), tr, 30e9, 0.2; ρ = ρ),
                 ShellTri3((n[2, 1], n[3, 2], n[2, 2]), tr, 30e9, 0.2; ρ = ρ)]
        return n, left, right
    end
    Rz(nodes) = sum(nd.reaction[3] for nd in nodes if nd.dof[3] == false)   # N, upward

    @testset "mixed thickness to :nodes: totals and nodal forces" begin
        n, left, right = plate(0.2, 0.3)
        shells = [left; right]
        sw = SelfWeight(shells)
        m = ShellModel(vec(n), shells, Asap.AbstractLoad[sw])
        solve!(m)
        assert_equilibrium(m)
        # Total weight: ρ g Σ t_i A_i = 2400 × 9.80665 × (0.2 × 6 + 0.3 × 6) = 70 607.88 N.
        @test Rz(vec(n)) ≈ 70607.88 rtol = 1e-10
        # Per triangle and node: ρ t g A / 3 = 2400 × 0.2 × 9.80665 × 3 / 3 = 4707.192 N
        # (left), 2400 × 0.3 × 9.80665 = 7060.788 N (right).
        # Node (2, 0): one left and two right triangles: 4707.192 + 2 × 7060.788 = 18 828.768 N.
        # Node (2, 3): two left and one right triangle: 2 × 4707.192 + 7060.788 = 16 475.172 N.
        @test m.P[n[2, 1].globalID[3]] ≈ -18828.768 rtol = 1e-12
        @test m.P[n[2, 2].globalID[3]] ≈ -16475.172 rtol = 1e-12
        @test Asap._shell_pressure(sw, left[1]) ≈ 2400 * 0.2 * g0 rtol = 1e-15
        @test Asap._shell_pressure(sw, right[1]) ≈ 2400 * 0.3 * g0 rtol = 1e-15
        # `nodal_forces` (the other assembly path) agrees.
        nf = Asap.nodal_forces(sw)
        @test sum(f[3] for (_, f) in nf) ≈ -70607.88 rtol = 1e-12
        # No one pressure: reading or setting it throws; g must be finite.
        @test_throws ArgumentError sw.pressure
        @test_throws ArgumentError (sw.pressure = 1.0)
        @test_throws ArgumentError SelfWeight(shells; g = NaN)
    end

    @testset "thickness changed after the load is built, then update!" begin
        n, left, right = plate(0.2, 0.3)
        shells = [left; right]
        m = ShellModel(vec(n), shells, Asap.AbstractLoad[SelfWeight(shells)])
        solve!(m)
        @test Rz(vec(n)) ≈ 70607.88 rtol = 1e-10
        for sh in right
            sh.thickness = 0.25
        end
        update!(m)
        solve!(m)
        assert_equilibrium(m)
        # 2400 × 9.80665 × (0.2 × 6 + 0.25 × 6) = 63 547.092 N.
        @test Rz(vec(n)) ≈ 63547.092 rtol = 1e-10
    end

    @testset "CompositeShellTri3: areal density from the plies" begin
        # Plies: two of ρ = 1600, 2 mm and one of ρ = 1200, 1 mm:
        # areal density 1600 × 0.004 + 1200 × 0.001 = 7.6 kg/m²; over 12 m² the weight is
        # 7.6 × 12 × 9.80665 = 894.36648 N.
        p1 = Ply("a", 140e9, 10e9, 5e9, 0.3, 0.002, 0.0; ρ = 1600.0)
        p2 = Ply("b", 140e9, 10e9, 5e9, 0.3, 0.001, 90.0; ρ = 1200.0)
        lam = Laminate("lam", [p1, p2, p1])
        n = [Node([x, y, 0.0], (x == 0.0 || x == 4.0) ? :fixed : :free) for x in (0.0, 2.0, 4.0), y in (0.0, 3.0)]
        shells = [CompositeShellTri3((n[i, 1], n[i + 1, 1], n[i + 1, 2]), lam) for i in 1:2]
        append!(shells, [CompositeShellTri3((n[i, 1], n[i + 1, 2], n[i, 2]), lam) for i in 1:2])
        sw = SelfWeight(shells)
        m = ShellModel(vec(n), shells, Asap.AbstractLoad[sw])
        solve!(m)
        assert_equilibrium(m)
        @test Asap._shell_pressure(sw, shells[1]) ≈ 7.6 * g0 rtol = 1e-14
        @test Rz(vec(n)) ≈ 894.36648 rtol = 1e-10
    end

    @testset "distributed to beams: uniform as before, mixed throws" begin
        sec = Section(1.0e-2, 200e9, 80e9, 1.0e-4, 2.0e-4, 1.0e-5, 7850.0)
        function framed(tl, tr; selfweight = true)
            n, left, right = plate(tl, tr)
            for nd in vec(n)
                nd.dof .= [false, false, false, true, true, true]   # pinned
            end
            c = (n[1, 1], n[3, 1], n[3, 2], n[1, 2])
            beams = Element[Element(c[i], c[mod1(i + 1, 4)], sec) for i in 1:4]
            shells = [left; right]
            load = selfweight ? SelfWeight(shells) :
                                AreaLoad(shells, 2400.0 * tl * g0; direction = (0.0, 0.0, -1.0))
            load.distribute_to = beams
            return Model(vec(n), beams, shells, Asap.AbstractLoad[load]), load
        end
        # Uniform shells: the same model as an AreaLoad of pressure ρ t g, bitwise (the
        # pre-A-51(c) SelfWeight was exactly that load).
        ms, sw = framed(0.2, 0.2)
        ma, _ = framed(0.2, 0.2; selfweight = false)
        # A split built before any assembly (as a load-case reader builds it) carries
        # ρ t g = 2400 × 0.2 × 9.80665 = 4707.192 Pa.
        @test all(t -> t.pressure ≈ 4707.192, Asap._tributary_split!(sw))
        solve!(ms); solve!(ma)
        assert_equilibrium(ms)
        @test ms.u == ma.u
        @test ms.P == ma.P && ms.Pf == ma.Pf
        # Mixed shells: the split carries one pressure, so assembly throws, naming the load.
        mm, _ = framed(0.2, 0.3)
        err = try
            solve!(mm); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("selfweight", err.msg) &&
              occursin("areal density", err.msg) && occursin(":nodes", err.msg)
    end
end
