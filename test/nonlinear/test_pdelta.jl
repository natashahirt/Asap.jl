#=
P-Delta Analysis Tests
======================

Validation cases for P-delta iteration.
=#

using Test
using Asap
using Unitful
using LinearAlgebra: norm

@testset "P-Delta Analysis" begin
    
    @testset "Simple Frame P-Delta" begin
        # Two-story frame under gravity + lateral load
        # P-delta should amplify lateral displacement
        
        L_bay = 6.0u"m"
        H_story = 3.5u"m"
        
        # Steel W-section properties (approximate)
        E = 200e9u"Pa"
        G = 77e9u"Pa"
        
        # Column section
        col_section = Section(
            0.015u"m^2", E, G,
            3e-4u"m^4", 1e-4u"m^4", 5e-6u"m^4", 7850.0u"kg/m^3"
        )
        
        # Beam section (larger)
        beam_section = Section(
            0.02u"m^2", E, G,
            5e-4u"m^4", 2e-4u"m^4", 8e-6u"m^4", 7850.0u"kg/m^3"
        )
        
        # Nodes: 2 stories, single bay
        nodes = [
            # Ground level (fixed)
            Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed),
            Node([L_bay, 0.0u"m", 0.0u"m"], :fixed),
            # Level 1
            Node([0.0u"m", 0.0u"m", H_story], :free),
            Node([L_bay, 0.0u"m", H_story], :free),
            # Level 2 (roof)
            Node([0.0u"m", 0.0u"m", 2*H_story], :free),
            Node([L_bay, 0.0u"m", 2*H_story], :free),
        ]
        
        elements = [
            # Columns
            Element(nodes[1], nodes[3], col_section, :col_L1_left),
            Element(nodes[2], nodes[4], col_section, :col_L1_right),
            Element(nodes[3], nodes[5], col_section, :col_L2_left),
            Element(nodes[4], nodes[6], col_section, :col_L2_right),
            # Beams
            Element(nodes[3], nodes[4], beam_section, :beam_L1),
            Element(nodes[5], nodes[6], beam_section, :beam_L2),
        ]
        
        # Gravity + lateral loads
        P_gravity = 500e3u"N"  # 500 kN per column
        V_lateral = 50e3u"N"   # 50 kN lateral at each floor
        
        loads = [
            # Gravity at column tops
            NodeForce(nodes[3], [0.0u"N", 0.0u"N", -P_gravity]),
            NodeForce(nodes[4], [0.0u"N", 0.0u"N", -P_gravity]),
            NodeForce(nodes[5], [0.0u"N", 0.0u"N", -P_gravity]),
            NodeForce(nodes[6], [0.0u"N", 0.0u"N", -P_gravity]),
            # Lateral at floors
            NodeForce(nodes[3], [V_lateral, 0.0u"N", 0.0u"N"]),
            NodeForce(nodes[4], [V_lateral, 0.0u"N", 0.0u"N"]),
            NodeForce(nodes[5], [V_lateral, 0.0u"N", 0.0u"N"]),
            NodeForce(nodes[6], [V_lateral, 0.0u"N", 0.0u"N"]),
        ]
        
        model = Model(nodes, elements, loads)
        
        # First-order analysis
        solve!(model)
        assert_equilibrium(model)
        u_first_order = maximum(abs.(model.u))
        
        # P-delta analysis
        result = solve_pdelta!(model; max_iter=10, tol=1e-4, verbose=false)
        u_pdelta = maximum(abs.(model.u))
        
        @test result.converged
        @test result.iterations <= 10
        @test result.amplification > 1.0  # P-delta should amplify
        @test result.amplification < 2.0  # But not by too much for stable frame
        
        # Verify displacement increased
        @test u_pdelta > u_first_order
        
        println("P-delta frame test:")
        println("  First-order max disp: $(round(u_first_order * 1000, digits=2)) mm")
        println("  P-delta max disp: $(round(u_pdelta * 1000, digits=2)) mm")
        println("  Amplification: $(round(result.amplification, digits=3))")
        println("  Iterations: $(result.iterations)")
    end
    
    @testset "P-delta Amplification Behavior" begin
        # Test that P-delta gives reasonable amplification for a frame
        # under combined gravity and lateral load
        
        L = 4.0u"m"
        E = 200e9u"Pa"
        G = 77e9u"Pa"
        
        # Moderately slender section
        section = Section(
            0.01u"m^2", E, G,
            1e-4u"m^4", 1e-4u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3"
        )
        
        nodes = [
            Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed),
            Node([0.0u"m", 0.0u"m", L/2], :free),
            Node([0.0u"m", 0.0u"m", L], :free)
        ]
        
        elements = [
            Element(nodes[1], nodes[2], section),
            Element(nodes[2], nodes[3], section)
        ]
        
        # Moderate axial load + lateral load
        P = 200e3u"N"  # Compression
        V = 5e3u"N"    # Lateral
        
        loads = [
            NodeForce(nodes[3], [V, 0.0u"N", -P]),
        ]
        
        model = Model(nodes, elements, loads)
        result = solve_pdelta!(model; max_iter=10, tol=1e-3)
        
        # Should converge with amplification > 1 (P-delta effect)
        @test result.converged
        @test result.amplification >= 1.0
        
        println("Column P-delta:")
        println("  Converged: $(result.converged)")
        println("  Amplification: $(round(result.amplification, digits=3))")
    end
    
    @testset "Amplification: lateral + gravity cantilever" begin
        L = 3.0u"m"
        section = Section(0.01u"m^2", 200e9u"Pa", 77e9u"Pa", 
                         1e-4u"m^4", 1e-4u"m^4", 1e-4u"m^4", 7850.0u"kg/m^3")
        
        nodes = [
            Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed),
            Node([0.0u"m", 0.0u"m", L], :free)
        ]
        elements = [Element(nodes[1], nodes[2], section)]
        
        loads = [
            NodeForce(nodes[2], [1e3u"N", 0.0u"N", -100e3u"N"])  # Lateral + gravity
        ]
        
        model = Model(nodes, elements, loads)
        
        amp = solve_pdelta!(model).amplification
        @test amp > 1.0
        @test amp < 10.0  # Reasonable range
    end

    # Reactions after P-Δ include the geometric-stiffness term K_G[d,:]·u (user,
    # 4 Dec 2026): the reactions balance the loads in the deformed configuration.
    # Cantilever, height L, top load (V, 0, −P). Moments about the base with the top
    # moved by Δx: M_y = V·L + P·Δx, so the base reaction is −(V·L + P·Δx). The
    # first-order reaction −V·L leaves out P·Δx (~6 % here).
    @testset "Reactions include K_G (frame and unified model)" begin
        sec = Section(0.01, 200e9, 77e9, 1e-4, 1e-4, 1e-5, 7850.0)
        L = 4.0; P = 200e3; V = 5e3
        for M in (Model,)
            n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, L / 2], :free),
                 Node([0.0, 0.0, L], :free)]
            m = M(n, [Element(n[1], n[2], sec), Element(n[2], n[3], sec)],
                  [NodeForce(n[3], [V, 0.0, -P])])
            res = solve_pdelta!(m; max_iter = 50, tol = 1e-12)
            @test res.converged
            dx = m.u[n[3].globalID[1]]
            @test dx > 0
            r = m.reactions[n[1].globalID]
            @test isapprox(r[5], -(V * L + P * dx); rtol = 1e-10)
            @test !isapprox(r[5], -V * L; rtol = 1e-3)
            @test isapprox(r[1], -V; rtol = 1e-10)
            @test isapprox(r[3], P; rtol = 1e-10)
        end
    end
    # A-8 piece 1d (docs/solve_plan.md §5.1, §6 T2 P-Δ, Q7): the iterations run on one
    # StiffnessFactor of S + K_G, factored once and refactored with each new K_G.
    # Independent statics, not "equilibrium with S + K_G" alone:
    # (a) Σ horizontal reactions = −Σ applied horizontal loads, exact to rounding: the
    #     element K_G annihilates rigid translations, and the reactions include K_G·u;
    # (b) cantilever, tip H and axial compression P, several elements (P constant in
    #     each): base moment = H·L + P·Δ_top with the solved Δ_top (for a rigid rotation
    #     r, uᵀ K_G r = P·(v_end − v_start), which telescopes to P·Δ_top);
    # (c) the converged state is an equilibrium of S + K_G(u) with K_G from its own
    #     axial forces; a factor not refactored after the first iteration misses this
    #     by ~1e-6 on the portal below (measured), the tolerance is 1e-12;
    # (d) events: the writer's first-order factor, then one P-Δ factor and one
    #     numeric refactor per further iteration (symbolic reuse).
    @testset "T2 P-Δ on the factor (A-8 1d)" begin
        sec = Section(0.01, 200e9, 77e9, 1e-4, 1e-4, 1e-5, 7850.0)      # SI: m², Pa, Pa, m⁴, m⁴, m⁴
        n = [Node([0.0, 0.0, 0.0], :fixed), Node([6.0, 0.0, 0.0], :fixed),
             Node([0.0, 0.0, 3.5], :free), Node([6.0, 0.0, 3.5], :free),
             Node([0.0, 0.0, 7.0], :free), Node([6.0, 0.0, 7.0], :free)]   # m
        els = Element[Element(n[1], n[3], sec), Element(n[2], n[4], sec), Element(n[3], n[4], sec),
                      Element(n[3], n[5], sec), Element(n[4], n[6], sec), Element(n[5], n[6], sec)]
        loads = Asap.AbstractLoad[NodeForce(n[3], [10e3, 1e3, -300e3]), NodeForce(n[4], [0.0, 2e3, -300e3]),
                                  NodeForce(n[5], [5e3, 0.0, -200e3]), NodeForce(n[6], [5e3, 0.0, -200e3]),
                                  LineLoad(els[3], [0.0, 0.0, -10e3])]                       # N, N/m
        m = Model(n, els, loads)
        log = Asap.AnalysisLog()
        res = Asap.with_analysis_log(() -> solve_pdelta!(m; max_iter = 50, tol = 1e-13), log)
        @test res.converged
        @test res.iterations >= 3                        # K_G changes between iterations
        @test [e.kind for e in log.events] ==
              vcat([:factor, :factor], fill(:refactor, res.iterations - 1))     # (d)
        free = m.freeDOFs
        fixed = setdiff(1:m.nDOFs, free)
        # (a) horizontal force balance, X and Y
        for c in (1, 2)
            Rsum = sum(m.reactions[d] for d in fixed if mod1(d, 6) == c)
            Fsum = sum(m.P[d] for d in 1:m.nDOFs if mod1(d, 6) == c)
            @test abs(Rsum + Fsum) <= 1e-12 * 20e3
        end
        # (c) equilibrium of S + K_G(u) on the free DOFs
        F = m.P[free] - m.Pf[free]
        Kg = assemble_geometric_stiffness(m)
        @test norm(((m.S + Kg) * m.u)[free] - F) <= 1e-12 * norm(F)
        # (b) base moment of a four-element cantilever
        H = 5e3; P = 200e3; L = 4.0                       # N, N, m
        nc = [Node([0.0, 0.0, L * i / 4], i == 0 ? :fixed : :free) for i in 0:4]
        mc = Model(nc, Element[Element(nc[i], nc[i + 1], sec) for i in 1:4],
                   Asap.AbstractLoad[NodeForce(nc[5], [H, 0.0, -P])])
        @test solve_pdelta!(mc; max_iter = 50, tol = 1e-13).converged
        Δtop = mc.u[nc[5].globalID[1]]
        @test Δtop > 0
        @test isapprox(-mc.reactions[nc[1].globalID[5]], H * L + P * Δtop; rtol = 1e-12)
        @test P * Δtop > 1e-2 * H * L                     # the P-Δ term is not negligible
    end

    @testset "non-finite state throws (A-8 1d)" begin
        # The ladder accepts a Cholesky with NaN pivots, so solve_pdelta! checks the
        # displacements of every iteration before writing them.
        sec = Section(0.01, 200e9, 77e9, 1e-4, 1e-4, 1e-5, 7850.0)
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([0.0, 0.0, 4.0], :free)
        pm = Model([n1, n2], Element[Element(n1, n2, sec)],
                   Asap.AbstractLoad[NodeForce(n2, [1.0e3, 0.0, -1.0e4]), NodeForce(n2, [0.0, NaN, 0.0])])
        @test_throws ArgumentError solve_pdelta!(pm)
    end
    # Critic B1 (A-8 1d): at or above the elastic critical load S + K_G is indefinite;
    # a factor that fell back to LDLᵀ let the iteration "converge" (amplification 1.95,
    # 0.47, 0.22 at P/Pcr = 1.5, 3, 5). The factor is Cholesky only and throws
    # :indefinite (Register A-80b).
    @testset "S + K_G not positive definite throws (critic B1)" begin
        sec = Section(0.01, 200e9, 77e9, 1e-5, 1e-5, 1e-6, 7850.0)        # SI
        E = 200e9; I = 1e-5; L = 4.0                               # Pa, m⁴, m
        Pcr = π^2 * E * I / (4 * L^2)                              # fixed-free Euler load, N
        function cantilever(P; ne = 4)
            n = [Node([0.0, 0.0, L * i / ne], i == 0 ? :fixed : :free) for i in 0:ne]
            Model(n, Element[Element(n[i], n[i + 1], sec) for i in 1:ne],
                  Asap.AbstractLoad[NodeForce(n[end], [1e2, 0.0, -P])])
        end
        errkind(f) = try; f(); :none; catch e; e isa AsapAnalysisError ? e.kind : :other; end
        for k in (1.5, 3.0, 5.0)
            @test errkind(() -> solve_pdelta!(cantilever(k * Pcr); max_iter = 30, tol = 1e-8)) === :indefinite
        end
        # Below Pcr: tip amplification of the beam-column, 3(tan u − u)/u³ with
        # u = (π/2)√α (see sensitivity/test_nonlinear_exact.jl), 19.7267 at α = 0.95;
        # 4 elements give it to 6e-4 (measured). 1/(1 − α) = 20 is the approximate
        # amplifier: the exact value is 1.4 % below it.
        α = 0.95
        r = solve_pdelta!(cantilever(α * Pcr); max_iter = 30, tol = 1e-12)
        @test r.converged
        u = (π / 2) * sqrt(α)
        @test isapprox(r.amplification, 3 * (tan(u) - u) / u^3; rtol = 1e-3)
        @test isapprox(r.amplification, 1 / (1 - α); rtol = 2e-2)
        # A portal whose first-order state is below its critical load but whose
        # second-order axial forces (overturning adds compression to the leeward column)
        # are not: S + K_G is positive definite at iteration 1, indefinite at 2.
        bsec = Section(0.02, 200e9, 77e9, 1e-3, 1e-3, 1e-5, 7850.0)
        function portal(P, H; ne = 4)
            nodes = Node[]; els = Element[]; tops = Node[]
            for x in (0.0, 1.0)
                c = [Node([x, 0.0, L * i / ne], i == 0 ? :fixed : :free) for i in 0:ne]
                append!(nodes, c); push!(tops, c[end])
                for i in 1:ne; push!(els, Element(c[i], c[i + 1], sec)); end
            end
            push!(els, Element(tops[1], tops[2], bsec))
            Model(nodes, els, Asap.AbstractLoad[NodeForce(tops[1], [H, 0.0, -P]), NodeForce(tops[2], [0.0, 0.0, -P])])
        end
        λ = solve_buckling!(portal(1e3, 0.0); n = 1).load_factors[1] * 1e3   # critical P per column, N
        pm = portal(0.98λ, 0.098λ)                       # iteration 1's factor: first-order K_G
        solve!(pm)
        @test factor_stiffness(pm; geometric_stiffness = assemble_geometric_stiffness(pm)) isa Asap.StiffnessFactor
        @test errkind(() -> solve_pdelta!(portal(0.98λ, 0.098λ); max_iter = 50, tol = 1e-10)) === :indefinite
        @test solve_pdelta!(portal(0.98λ, 0.0098λ); max_iter = 50, tol = 1e-10).converged
    end
end
