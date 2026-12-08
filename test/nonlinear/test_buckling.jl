#=
Buckling Analysis Tests
=======================

Validation cases from FinEtoolsFlexStructures test_beam_buckling.jl
and classical mechanics solutions.

Reference values verified against:
- Euler buckling formula: P_cr = π²EI / (KL)²
- FinEtoolsFlexStructures benchmarks
=#

using Test
using Asap
using Unitful
using LinearAlgebra: norm

@testset "Buckling Analysis" begin
    
    @testset "Cantilever Column - Euler Buckling" begin
        # Cantilever column (fixed-free): K = 2.0
        # P_cr = π²EI / (2L)² = π²EI / 4L²
        
        L = 5.0u"m"
        E = 200e9u"Pa"
        G = 77e9u"Pa"
        
        # Square section 200mm × 200mm
        b = 0.2  # m
        A = b^2 * u"m^2"
        I = b^4 / 12 * u"m^4"
        J = 0.141 * b^4 * u"m^4"  # Approx torsional constant for square
        
        section = Section(A, E, G, I, I, J, 7850.0u"kg/m^3")
        
        # Create cantilever column with 10 elements
        n_elem = 10
        nodes = [Node([0.0u"m", 0.0u"m", i * L / n_elem], 
                      i == 0 ? :fixed : :free) 
                 for i in 0:n_elem]
        
        elements = [Element(nodes[i], nodes[i+1], section, :column) 
                    for i in 1:n_elem]
        
        # Apply unit axial load at top (compression in -Z)
        P_applied = 1e6u"N"  # 1 MN reference load
        loads = [NodeForce(nodes[end], [0.0u"N", 0.0u"N", -P_applied])]
        
        model = Model(nodes, elements, loads)
        result = solve_buckling!(model; n=4)
        
        # Theoretical Euler buckling load
        I_val = ustrip(u"m^4", I)
        E_val = ustrip(u"Pa", E)
        L_val = ustrip(u"m", L)
        P_cr_euler = π^2 * E_val * I_val / (2.0 * L_val)^2  # K=2 for cantilever
        
        # Buckling load factor: λ × P_applied = P_cr
        λ_expected = P_cr_euler / ustrip(u"N", P_applied)
        λ_computed = result.load_factors[1]
        
        # Check within 5% (mesh refinement affects accuracy)
        @test result.n_modes >= 1
        @test isapprox(λ_computed, λ_expected, rtol=0.05)
        
        println("Cantilever buckling:")
        println("  Expected λ = $(round(λ_expected, digits=2))")
        println("  Computed λ = $(round(λ_computed, digits=2))")
    end
    
    @testset "Fixed-Pinned Column - Euler Buckling" begin
        # Fixed-pinned column: K = 0.7 (approximate)
        # P_cr = π²EI / (0.7L)²
        
        L = 4.0u"m"
        E = 200e9u"Pa"
        G = 77e9u"Pa"
        
        # Rectangular section 150mm × 100mm (weak axis buckling)
        h = 0.15  # m (height)
        b = 0.10  # m (width)
        A = h * b * u"m^2"
        Ix = b * h^3 / 12 * u"m^4"  # Strong axis
        Iy = h * b^3 / 12 * u"m^4"  # Weak axis (will buckle about this)
        J = 0.02 * (h + b) * (h * b)^3 / (h^2 + b^2) * u"m^4"  # Approx
        
        section = Section(A, E, G, Ix, Iy, J, 7850.0u"kg/m^3")
        
        # Create fixed-pinned column
        n_elem = 8
        nodes = Node[]
        for i in 0:n_elem
            z = i * L / n_elem
            if i == 0
                # Bottom: fixed
                push!(nodes, Node([0.0u"m", 0.0u"m", z], :fixed))
            elseif i == n_elem
                # Top: pinned (xy fixed for stability, z free for load, rotations free)
                push!(nodes, Node([0.0u"m", 0.0u"m", z], 
                             [false, false, true, true, true, true]))
            else
                push!(nodes, Node([0.0u"m", 0.0u"m", z], :free))
            end
        end
        
        elements = [Element(nodes[i], nodes[i+1], section, :column) 
                    for i in 1:n_elem]
        
        # Apply compression load
        P_applied = 500e3u"N"  # 500 kN
        loads = [NodeForce(nodes[end], [0.0u"N", 0.0u"N", -P_applied])]
        
        model = Model(nodes, elements, loads)
        result = solve_buckling!(model; n=4)
        
        # Theoretical: P_cr = π²EI_y / (KL)² with K=0.7 for fixed-pinned
        Iy_val = ustrip(u"m^4", Iy)
        E_val = ustrip(u"Pa", E)
        L_val = ustrip(u"m", L)
        K_eff = 0.7
        P_cr_euler = π^2 * E_val * Iy_val / (K_eff * L_val)^2
        
        λ_expected = P_cr_euler / ustrip(u"N", P_applied)
        λ_computed = result.load_factors[1]
        
        @test result.n_modes >= 1
        # Relax tolerance since K=0.7 is approximate
        @test isapprox(λ_computed, λ_expected, rtol=0.10)
        
        println("Fixed-pinned buckling:")
        println("  Expected λ ≈ $(round(λ_expected, digits=2)) (with K=0.7)")
        println("  Computed λ = $(round(λ_computed, digits=2))")
    end
    
    @testset "Stability Check Functions" begin
        # Simple cantilever under light load (stable)
        L = 3.0u"m"
        section = Section(0.01u"m^2", 200e9u"Pa", 77e9u"Pa", 
                         1e-4u"m^4", 1e-4u"m^4", 1e-4u"m^4", 7850.0u"kg/m^3")
        
        nodes = [
            Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed),
            Node([0.0u"m", 0.0u"m", L], :free)
        ]
        
        elements = [Element(nodes[1], nodes[2], section)]
        
        # Very light load (should be very stable)
        loads = [NodeForce(nodes[2], [0.0u"N", 0.0u"N", -1000.0u"N"])]
        
        model = Model(nodes, elements, loads)
        
        @test is_stable(model)
        @test critical_load_factor(model) > 1.0
    end
    
    @testset "failures propagate; the mode cutoff is relative (audit analysis S-3)" begin
        # Cantilever column, I = 1e-2 m⁴: P_cr ≈ 5.5e8 N. Before: a −0.01 N reference load
        # gave μ = 1/λ ≈ 2e-11 < 1e-10 (absolute cutoff), no mode, λ = Inf, "stable";
        # a NaN load was caught, warned, and also read as λ = Inf, stable.
        function col(P)
            n1 = Node([0.0, 0, 0], :fixed); n2 = Node([0.0, 0, 3.0], :free)
            sec = Section(0.1, 200e9, 77e9, 1e-2, 1e-2, 1e-2, 7850.0)
            return Model([n1, n2], Asap.FrameElement[Element(n1, n2, sec)],
                         Asap.AbstractLoad[NodeForce(n2, [0.0, 0, P])])
        end
        Pcr = critical_load_factor(col(-1e3)) * 1e3
        @test isfinite(Pcr)
        @test critical_load_factor(col(-1e-2)) * 1e-2 ≈ Pcr rtol = 1e-8
        @test_throws ArgumentError critical_load_factor(col(NaN))
        @test_throws ArgumentError is_stable(col(NaN))
        # The cutoff scales with the largest POSITIVE μ (critic F1): a tension tie with a
        # tiny I gives a huge negative μ, which must not hide the column's mode.
        # Column alone at P = 1.2e9 N: λ ≈ 0.46 (unstable); adding a separate hanging tie
        # (I = 1e-14 m⁴, in tension under the same load) must not change that.
        function col_tie(P)
            n1 = Node([0.0, 0, 0], :fixed); n2 = Node([0.0, 0, 3.0], :free)
            n3 = Node([5.0, 0, 3.0], :fixed); n4 = Node([5.0, 0, 0.0], :free)
            colsec = Section(0.1, 200e9, 77e9, 1e-2, 1e-2, 1e-2, 7850.0)
            tie = Section(1e-4, 200e9, 77e9, 1e-14, 1e-14, 2e-14, 7850.0)
            return Model([n1, n2, n3, n4], Asap.FrameElement[Element(n1, n2, colsec), Element(n3, n4, tie)],
                         Asap.AbstractLoad[NodeForce(n2, [0.0, 0, -P]), NodeForce(n4, [0.0, 0, -P])])
        end
        λcol = critical_load_factor(col(-1.2e9))
        @test λcol < 1
        @test critical_load_factor(col_tie(1.2e9)) ≈ λcol rtol = 1e-8
        @test !is_stable(col_tie(1.2e9))
        # Tension only: no compressive mode, λ = Inf.
        @test (@test_logs (:warn, r"No valid buckling modes") critical_load_factor(col(1e3))) == Inf
    end

    @testset "Result Summary" begin
        # Just test that summary functions work without error
        L = 3.0u"m"
        section = Section(0.01u"m^2", 200e9u"Pa", 77e9u"Pa", 
                         1e-4u"m^4", 1e-4u"m^4", 1e-4u"m^4", 7850.0u"kg/m^3")
        
        nodes = [
            Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed),
            Node([0.0u"m", 0.0u"m", L], :free)
        ]
        elements = [Element(nodes[1], nodes[2], section)]
        loads = [NodeForce(nodes[2], [0.0u"N", 0.0u"N", -1e6u"N"])]
        
        model = Model(nodes, elements, loads)
        result = solve_buckling!(model; n=2)
        
        # Should not throw
        print_buckling_summary(result)
        @test true
    end
    # Truss geometric stiffness (A-8 1d, defect fix): per bar (N/L)[A -A; -A A] with
    # A = I - n nᵀ (transverse to the bar), N tension positive. Before the fix every
    # (i, j) term was added to (i, i), halved: wrong for inclined bars and half the
    # value for axis-aligned ones (buckling loads twice too high).
    @testset "Truss geometric stiffness (A-8 1d)" begin
        # Hand-built element K_G of one bar, N and n given.
        hand(N, L, n) = (A = [(i == j ? 1.0 : 0.0) - n[i] * n[j] for i in 1:3, j in 1:3];
                         (N / L) .* [A -A; -A A])

        @testset "braced bar: λ_cr = k L / P (rigid-bar–spring, derived here)" begin
            # Vertical bar, pinned base, top braced in X by a horizontal bar (spring
            # k = E A_h / L_h), held in Y. Under top load P the brace carries no force
            # and the bar −P. Moments about the base of the displaced bar (top moved Δ
            # in X): λP·Δ = k·Δ·L, so λ_cr = k L / P. Axial and lateral DOFs decouple
            # at first order; K_G has no axial term, so the vertical DOF gives no mode.
            E = 200e9; Av = 0.01; Ah = 2.0e-4; L = 3.0; Lh = 2.0; P = 1.0e5   # Pa, m², m², m, m, N
            base = TrussNode([0.0, 0.0, 0.0], :fixed)
            top = TrussNode([0.0, 0.0, L], [true, false, true])
            anchor = TrussNode([Lh, 0.0, L], :fixed)
            m = TrussModel([base, top, anchor],
                           [TrussElement(base, top, TrussSection(Av, E, 7850.0)),
                            TrussElement(top, anchor, TrussSection(Ah, E, 7850.0))],
                           [NodeForce(top, [0.0, 0.0, -P])])
            b = solve_buckling!(m; n = 2)
            @test b.n_modes >= 1
            @test isapprox(b.load_factors[1], (E * Ah / Lh) * L / P; rtol = 1e-10)
        end

        @testset "single inclined bar against the hand-built matrix" begin
            a = TrussNode([0.0, 0.0, 0.0], :fixed)
            c = TrussNode([1.0, 2.0, 2.0], :free)                 # m; L = 3, n = (1, 2, 2)/3
            d = TrussNode([3.0, 0.0, 0.0], :fixed); e = TrussNode([0.0, 3.0, 0.0], :fixed)
            els = [TrussElement(a, c, TrussSection(0.01, 200e9, 7850.0)), TrussElement(d, c, TrussSection(0.01, 200e9, 7850.0)),
                   TrussElement(e, c, TrussSection(0.01, 200e9, 7850.0))]
            m = TrussModel([a, c, d, e], els, [NodeForce(c, [1.0e3, -2.0e3, -3.0e4])])
            solve!(m)
            el = els[1]
            N = -el.forces[1]
            @test abs(N) > 1.0e2
            Kg = geometric_stiffness(el)
            @test Kg ≈ hand(N, 3.0, (1 / 3, 2 / 3, 2 / 3)) rtol = 1e-14
            # Independent properties: rigid translations and the bar's own stretch do
            # no work; a relative transverse displacement t ⊥ n gives (N/L) t.
            n = [1, 2, 2] ./ 3; t = [2, -2, 1] ./ 3
            @test norm(Kg * [1.0, -2.0, 0.5, 1.0, -2.0, 0.5]) <= 1e-12 * abs(N)
            @test norm(Kg * vcat(zeros(3), n)) <= 1e-12 * abs(N)
            @test Kg * vcat(zeros(3), t) ≈ (N / 3.0) .* vcat(-t, t) rtol = 1e-13

            # Assembly (three bars into one free node): symmetric, and the scatter of the
            # hand-built element matrices.
            K = Matrix(assemble_geometric_stiffness(m))
            @test K == transpose(K)
            Kh = zeros(m.nDOFs, m.nDOFs)
            for x in els
                p0 = x.nodeStart.position; p1 = x.nodeEnd.position
                Lx = norm(collect(p1) .- collect(p0))
                Kh[x.globalID, x.globalID] .+= hand(-x.forces[1], Lx, (collect(p1) .- collect(p0)) ./ Lx)
            end
            @test K ≈ Kh rtol = 1e-13
        end
    end
end
