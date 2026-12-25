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
        col_section = Section(;
            A = 0.015, E = ustrip(u"Pa", E), G = ustrip(u"Pa", G),
            Iz = 3e-4, Iy = 1e-4, J = 5e-6, ρ = 7850.0
        )
        
        # Beam section (larger)
        beam_section = Section(;
            A = 0.02, E = ustrip(u"Pa", E), G = ustrip(u"Pa", G),
            Iz = 5e-4, Iy = 2e-4, J = 8e-6, ρ = 7850.0
        )
        
        # Nodes: 2 stories, single bay
        nodes = [
            # Ground level (fixed)
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed),
            Node(ustrip.(u"m", [L_bay, 0.0u"m", 0.0u"m"]), :fixed),
            # Level 1
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H_story]), :free),
            Node(ustrip.(u"m", [L_bay, 0.0u"m", H_story]), :free),
            # Level 2 (roof)
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 2*H_story]), :free),
            Node(ustrip.(u"m", [L_bay, 0.0u"m", 2*H_story]), :free),
        ]
        
        elements = [
            # Columns
            Element(nodes[1], nodes[3], col_section; id = :col_L1_left),
            Element(nodes[2], nodes[4], col_section; id = :col_L1_right),
            Element(nodes[3], nodes[5], col_section; id = :col_L2_left),
            Element(nodes[4], nodes[6], col_section; id = :col_L2_right),
            # Beams
            Element(nodes[3], nodes[4], beam_section; id = :beam_L1),
            Element(nodes[5], nodes[6], beam_section; id = :beam_L2),
        ]
        
        # Gravity + lateral loads
        P_gravity = 500e3u"N"  # 500 kN per column
        V_lateral = 50e3u"N"   # 50 kN lateral at each floor
        
        loads = [
            # Gravity at column tops
            NodeForce(nodes[3], ustrip.(u"N", [0.0u"N", 0.0u"N", -P_gravity])),
            NodeForce(nodes[4], ustrip.(u"N", [0.0u"N", 0.0u"N", -P_gravity])),
            NodeForce(nodes[5], ustrip.(u"N", [0.0u"N", 0.0u"N", -P_gravity])),
            NodeForce(nodes[6], ustrip.(u"N", [0.0u"N", 0.0u"N", -P_gravity])),
            # Lateral at floors
            NodeForce(nodes[3], ustrip.(u"N", [V_lateral, 0.0u"N", 0.0u"N"])),
            NodeForce(nodes[4], ustrip.(u"N", [V_lateral, 0.0u"N", 0.0u"N"])),
            NodeForce(nodes[5], ustrip.(u"N", [V_lateral, 0.0u"N", 0.0u"N"])),
            NodeForce(nodes[6], ustrip.(u"N", [V_lateral, 0.0u"N", 0.0u"N"])),
        ]
        
        model = Model(nodes, elements, loads)
        
        # First-order analysis
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        u_first_order = maximum(abs.(model.u))
        
        # P-delta analysis
        result = solve_pdelta!(model; max_iter=10, tol=1e-4, verbose=false)
        u_pdelta = maximum(abs.(model.u))
        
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
        section = Section(;
            A = 0.01, E = ustrip(u"Pa", E), G = ustrip(u"Pa", G),
            Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0
        )
        
        nodes = [
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed),
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", L/2]), :free),
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", L]), :free)
        ]
        
        elements = [
            Element(nodes[1], nodes[2], section),
            Element(nodes[2], nodes[3], section)
        ]
        
        # Moderate axial load + lateral load
        P = 200e3u"N"  # Compression
        V = 5e3u"N"    # Lateral
        
        loads = [
            NodeForce(nodes[3], ustrip.(u"N", [V, 0.0u"N", -P])),
        ]
        
        model = Model(nodes, elements, loads)
        result = solve_pdelta!(model; max_iter=10, tol=1e-3)
        
        # Should converge with amplification > 1 (P-delta effect)
        @test result.amplification >= 1.0
        
        println("Column P-delta:")
        println("  Amplification: $(round(result.amplification, digits=3))")
    end
    
    @testset "Amplification: lateral + gravity cantilever" begin
        L = 3.0u"m"
        section = Section(; A = 0.01, E = 200e9, G = 77e9, 
                         Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 7850.0)
        
        nodes = [
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed),
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", L]), :free)
        ]
        elements = [Element(nodes[1], nodes[2], section)]
        
        loads = [
            NodeForce(nodes[2], ustrip.(u"N", [1e3u"N", 0.0u"N", -100e3u"N"]))  # Lateral + gravity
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
        sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0)
        L = 4.0; P = 200e3; V = 5e3
        for M in (Model,)
            n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, L / 2], :free),
                 Node([0.0, 0.0, L], :free)]
            m = M(n, [Element(n[1], n[2], sec), Element(n[2], n[3], sec)],
                  [NodeForce(n[3], [V, 0.0, -P])])
            res = solve_pdelta!(m; max_iter = 50, tol = 1e-12)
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
    #     by ~1e-6 on the portal below (measured), the tolerance is 1e-12.
    # Symbolic reuse across iterations is not observable from outside solve_pdelta!
    # since the analysis log was deleted (review step 3 A, D3; register line).
    @testset "T2 P-Δ on the factor (A-8 1d)" begin
        sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0)      # SI: m², Pa, Pa, m⁴, m⁴, m⁴
        n = [Node([0.0, 0.0, 0.0], :fixed), Node([6.0, 0.0, 0.0], :fixed),
             Node([0.0, 0.0, 3.5], :free), Node([6.0, 0.0, 3.5], :free),
             Node([0.0, 0.0, 7.0], :free), Node([6.0, 0.0, 7.0], :free)]   # m
        els = Element[Element(n[1], n[3], sec), Element(n[2], n[4], sec), Element(n[3], n[4], sec),
                      Element(n[3], n[5], sec), Element(n[4], n[6], sec), Element(n[5], n[6], sec)]
        loads = Asap.AbstractLoad[NodeForce(n[3], [10e3, 1e3, -300e3]), NodeForce(n[4], [0.0, 2e3, -300e3]),
                                  NodeForce(n[5], [5e3, 0.0, -200e3]), NodeForce(n[6], [5e3, 0.0, -200e3]),
                                  LineLoad(els[3], [0.0, 0.0, -10e3])]                       # N, N/m
        m = Model(n, els, loads)
        res = solve_pdelta!(m; max_iter = 50, tol = 1e-13)
        @test res.iterations >= 3                        # K_G changes between iterations
        free = m._freeDOFs
        fixed = setdiff(1:m.nDOFs, free)
        # (a) horizontal force balance, X and Y
        for c in (1, 2)
            Rsum = sum(m.reactions[d] for d in fixed if mod1(d, 6) == c)
            Fsum = sum(m._P[d] for d in 1:m.nDOFs if mod1(d, 6) == c)
            @test abs(Rsum + Fsum) <= 1e-12 * 20e3
        end
        # (c) equilibrium of S + K_G(u) on the free DOFs, the load P − Pf(N) (member
        # loads' fixed-end forces at the state's axial forces, 0062 §3)
        Kg = assemble_geometric_stiffness(m)
        F = load_vector(m)[free] - Asap._pdelta_load_shift!(m, false)[free]
        @test norm(((m.S + Kg) * m.u)[free] - F) <= 1e-12 * norm(F)
        # (b) base moment of a four-element cantilever
        H = 5e3; P = 200e3; L = 4.0                       # N, N, m
        nc = [Node([0.0, 0.0, L * i / 4], i == 0 ? :fixed : :free) for i in 0:4]
        mc = Model(nc, Element[Element(nc[i], nc[i + 1], sec) for i in 1:4],
                   Asap.AbstractLoad[NodeForce(nc[5], [H, 0.0, -P])])
        solve_pdelta!(mc; max_iter = 50, tol = 1e-13)
        Δtop = mc.u[nc[5].globalID[1]]
        @test Δtop > 0
        @test isapprox(-mc.reactions[nc[1].globalID[5]], H * L + P * Δtop; rtol = 1e-12)
        @test P * Δtop > 1e-2 * H * L                     # the P-Δ term is not negligible
    end

    @testset "assemble_geometric_stiffness reads a public solve's state only (0067 U-a)" begin
        # a four-element cantilever, no links: the state must still be the one asked for
        sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0)   # SI
        function cant()
            nc = [Node([0.0, 0.0, 1.0 * i], i == 0 ? :fixed : :free) for i in 0:4]   # m
            return Model(nc, Element[Element(nc[i], nc[i + 1], sec) for i in 1:4],
                         Asap.AbstractLoad[NodeForce(nc[5], [5e3, 0.0, -200e3])])     # N
        end
        m = cant(); process!(m)
        @test_throws r"never solved" assemble_geometric_stiffness(m)                    # never solved
        m = cant(); solve_buckling!(m; n = 1)
        K1 = assemble_geometric_stiffness(m; state = :first_order)
        @test K1 == assemble_geometric_stiffness(m) && count(!iszero, K1) > 0
        @test_throws r"holds a linear solve's state" assemble_geometric_stiffness(m; state = :pdelta)
        m.loads[1].value = [6e3, 0.0, -200e3]; update!(m; loads_only = true)            # edited since
        @test_throws r"from before the last update!" assemble_geometric_stiffness(m; state = :first_order)
        m = cant(); solve_pdelta!(m; max_iter = 50, tol = 1e-12)
        @test_throws r"holds a solve_pdelta! state" assemble_geometric_stiffness(m; state = :first_order)
        @test assemble_geometric_stiffness(m; state = :pdelta) == assemble_geometric_stiffness(m)
    end

    @testset "non-finite state throws (A-8 1d)" begin
        # A NaN load is refused where loads are assembled (populate_loads!), and a
        # non-finite S + K_G by the factor (Register A-80h), before anything is written.
        sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0)
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([0.0, 0.0, 4.0], :free)
        pm = Model([n1, n2], Element[Element(n1, n2, sec)],
                   Asap.AbstractLoad[NodeForce(n2, [1.0e3, 0.0, -1.0e4]), NodeForce(n2, [0.0, NaN, 0.0])])
        e = try; solve_pdelta!(pm); nothing; catch err; err; end
        @test e isa ArgumentError && occursin("load 2 (NodeForce)", sprint(showerror, e))
    end
    # Critic B1 (A-8 1d), A-82: at or above the elastic critical load S + K_G is
    # indefinite; the old ladder factored it by LDLᵀ and the iteration used to "converge"
    # (amplification 1.95, 0.47, 0.22 at P/Pcr = 1.5, 3, 5). Now the Cholesky-only factor
    # throws AsapAnalysisError(:indefinite) naming the DOF of the first bad pivot.
    @testset "S + K_G not positive definite throws (critic B1, A-82)" begin
        sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-5, Iy = 1e-5, J = 1e-6, ρ = 7850.0)        # SI
        E = 200e9; I = 1e-5; L = 4.0                               # Pa, m⁴, m
        Pcr = π^2 * E * I / (4 * L^2)                              # fixed-free Euler load, N
        function cantilever(P; ne = 4)
            n = [Node([0.0, 0.0, L * i / ne], i == 0 ? :fixed : :free) for i in 0:ne]
            Model(n, Element[Element(n[i], n[i + 1], sec) for i in 1:ne],
                  Asap.AbstractLoad[NodeForce(n[end], [1e2, 0.0, -P])])
        end
        errmsg(f) = try; f(); ""; catch e
            e isa AsapAnalysisError && e.kind === :indefinite ? sprint(showerror, e) : "not :indefinite"
        end
        for k in (1.5, 3.0, 5.0)
            msg = errmsg(() -> solve_pdelta!(cantilever(k * Pcr); max_iter = 30, tol = 1e-8))
            @test occursin("at or beyond the first elastic buckling load", msg)
            @test occursin("pivot at ", msg) && occursin(" of node ", msg)
        end
        # Below Pcr: tip amplification of the beam-column, 3(tan u − u)/u³ with
        # u = (π/2)√α (see sensitivity/test_nonlinear_exact.jl), 19.7267 at α = 0.95;
        # 4 elements give it to 6e-4 (measured). 1/(1 − α) = 20 is the approximate
        # amplifier: the exact value is 1.4 % below it.
        α = 0.95
        r = solve_pdelta!(cantilever(α * Pcr); max_iter = 30, tol = 1e-12)
        u = (π / 2) * sqrt(α)
        @test isapprox(r.amplification, 3 * (tan(u) - u) / u^3; rtol = 1e-3)
        @test isapprox(r.amplification, 1 / (1 - α); rtol = 2e-2)
        # A portal whose first-order state is below its critical load but whose
        # second-order axial forces (overturning adds compression to the leeward column)
        # are not: S + K_G is positive definite at iteration 1, indefinite at 2.
        bsec = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 1e-3, Iy = 1e-3, J = 1e-5, ρ = 7850.0)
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
        Asap._first_order_state!(pm, "test")
        @test factor_stiffness(pm; geometric_stiffness = assemble_geometric_stiffness(pm)) isa Asap.StiffnessFactor
        @test occursin("at or beyond the first elastic buckling load",
                       errmsg(() -> solve_pdelta!(portal(0.98λ, 0.098λ); max_iter = 50, tol = 1e-10)))
        # The throw comes after iterates were written (iteration 1's factor is definite, above):
        # the model is put back in its first-order state, bitwise a fresh solve! (0067)
        mi = portal(0.98λ, 0.098λ)
        ei = try; solve_pdelta!(mi; max_iter = 50, tol = 1e-10); nothing; catch err; err; end
        @test ei isa AsapAnalysisError && ei.kind === :indefinite
        ref = portal(0.98λ, 0.098λ); Asap._first_order_state!(ref, "test")
        @test mi.u == ref.u && mi.reactions == ref.reactions && mi._reactions_from === :linear
        @test [x.forces for x in mi.frame_elements] == [x.forces for x in ref.frame_elements]
        solve_pdelta!(portal(0.98λ, 0.0098λ); max_iter = 50, tol = 1e-10)
    end

    # A-82 (user decision 12 Dec 2026): just below P_cr the Cholesky-only factor solves and
    # the amplification is 1/(1 − P/P_cr); just above it throws naming the DOF. The exact
    # case: a pin-ended bar (:freefree) on a lateral spring k at its top. Its K_G is the
    # chord form P/L (Wilson & Habibullah 1987, Eq. 7; source wilson-habibullah-1987-pdelta,
    # PDF p. 6), exact for a chord rotation, and its axial force is P whatever the sway
    # (local x vertical), so the second-order equilibrium is (k − P/L) v = H: v/v₀ =
    # 1/(1 − P/(kL)) and P_cr = kL exactly (ENGINEERING JUDGMENT, hand calculation of the
    # linearised equilibrium). ky > kx so only ux buckles.
    @testset "A-82: exact 1/(1 − P/P_cr) below P_cr, :indefinite naming the DOF above" begin
        L, kx, ky, H = 3.0, 1.0e5, 2.0e5, 1.0e3                       # m, N/m, N/m, N
        Pcr = kx * L                                                    # N
        function bar(P)
            n1 = Node([0.0, 0.0, 0.0], :fixed; id = :base)
            n2 = Node([0.0, 0.0, L], [true, true, true, false, false, false]; id = :top)
            el = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-5, Iy = 1e-5, J = 1e-6, ρ = 7850.0); release = :freefree)
            m = Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, [H, 0.0, -P])])
            add_springs!(m, [Spring(n2; kx = kx, ky = ky)])
            return m
        end
        for α in (0.5, 0.9, 0.99)
            r = solve_pdelta!(bar(α * Pcr); max_iter = 20, tol = 1e-12)
            # the amplifier follows from Eq. 7's K_G by the hand calculation above (judgment)
            @test reference_check(; source = "wilson-habibullah-1987-pdelta", reference = "Eq. 7, PDF p. 6",
                                  label = "pin-ended bar on a spring, P = $α P_cr: amplification 1/(1 − P/P_cr)",
                                  kind = :formula, expected = 1 / (1 - α), value = r.amplification,
                                  unit = "1", rtol = 1e-9, judgment = true)
        end
        for α in (1.01, 2.0)
            e = try; solve_pdelta!(bar(α * Pcr)); nothing; catch err; err; end
            @test e isa AsapAnalysisError && e.kind === :indefinite
            @test e.data.nodes == [2] && e.data.local_dofs == [1]          # ux of :top
            @test occursin("ux of node 2 (id :top", sprint(showerror, e))
        end
        # At P_cr exactly the pivot is k − P/L = 0 to rounding: refused, not solved.
        e = try; solve_pdelta!(bar(Pcr)); nothing; catch err; err; end
        @test e isa AsapAnalysisError && e.kind === :indefinite
        # The same refusal on the direct factor path, which had the LDLᵀ/LU fallbacks
        m = bar(1.01Pcr); process!(m); Asap._first_order_state!(m, "test")
        Kg = assemble_geometric_stiffness(m)
        @test_throws AsapAnalysisError factor_stiffness(m; geometric_stiffness = Kg)
    end
    # Non-convergence stops (0067 critic, 22 Dec 2026): `solve_pdelta!` throws
    # AsapAnalysisError(:nonconvergence) naming the reason, the iteration and the last
    # relative change, and puts the model back in its first-order state (it used to warn, or
    # say nothing, and return `converged = false` with the unconverged iterate written).
    @testset "non-convergence throws and restores the first-order state" begin
        L, kx, ky, H = 3.0, 1.0e5, 2.0e5, 1.0e3                       # the A-82 bar above
        function bar2(P)
            n1 = Node([0.0, 0.0, 0.0], :fixed; id = :base)
            n2 = Node([0.0, 0.0, L], [true, true, true, false, false, false]; id = :top)
            el = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-5, Iy = 1e-5, J = 1e-6, ρ = 7850.0); release = :freefree)
            m = Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, [H, 0.0, -P])])
            add_springs!(m, [Spring(n2; kx = kx, ky = ky)])
            return m
        end
        catch_err(f) = try; f(); nothing; catch err; err; end
        function first_order_state_kept(m, P)
            ref = bar2(P); Asap._first_order_state!(ref, "test")
            @test m.u == ref.u                                   # bitwise the linear solve
            @test m.reactions == ref.reactions
            @test m._reactions_from === :linear
            @test [e.forces for e in m.frame_elements] == [e.forces for e in ref.frame_elements]
        end
        # diverged: P = 0.995 P_cr amplifies the sway 200× (> the 100× divergence bound)
        m = bar2(0.995 * kx * L)
        e = catch_err(() -> solve_pdelta!(m; max_iter = 20, tol = 1e-12))
        @test e isa AsapAnalysisError && e.kind === :nonconvergence
        @test e.data.reason === :diverged && e.data.iterations == 1 && e.data.max_iter == 20
        @test occursin("diverged", sprint(showerror, e)) && occursin("iteration 1", sprint(showerror, e))
        first_order_state_kept(m, 0.995 * kx * L)
        # max_iter: a converging case stopped after one iteration at a tight tol
        m = bar2(0.5 * kx * L)
        e = catch_err(() -> solve_pdelta!(m; max_iter = 1, tol = 1e-12))
        @test e isa AsapAnalysisError && e.kind === :nonconvergence
        @test e.data.reason === :max_iter && e.data.iterations == 1 && e.data.rel_change > 1e-12
        @test occursin("max_iter = 1", sprint(showerror, e))
        first_order_state_kept(m, 0.5 * kx * L)
        # the same case converges with room, and returns iterations and amplification only
        r = solve_pdelta!(bar2(0.5 * kx * L); max_iter = 20, tol = 1e-12)
        @test fieldnames(PDeltaResult) == (:iterations, :amplification)
        @test r.iterations >= 2 && isapprox(r.amplification, 2.0; rtol = 1e-9)
    end
end
