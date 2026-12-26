#=
Spring Element Tests
====================

Tests for grounded spring elements in Asap.jl.
Validates against analytical solutions and FinEtools reference behavior.
=#

using Test
using Asap
using Asap: get_nodes, rotational_stiffness, spring_stiffness, translational_stiffness   # internal (0067: not exported)
using Unitful
using LinearAlgebra

@testset "Spring Element" begin
    
    @testset "Spring Constructors" begin
        # Create a test node
        n = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        
        # Single scalar stiffness (applies to all translational DOFs)
        s1 = Spring(n; kx = 1000.0, ky = 1000.0, kz = 1000.0)
        @test collect(s1.stiffness[1:3]) ≈ [1000.0, 1000.0, 1000.0]
        @test collect(s1.stiffness[4:6]) ≈ [0.0, 0.0, 0.0]
        @test s1.id == :spring
        
        # 3-element vector (translational only)
        s2 = Spring(n; kx = 100.0, ky = 200.0, kz = 300.0)
        @test collect(s2.stiffness[1:3]) ≈ [100.0, 200.0, 300.0]
        @test collect(s2.stiffness[4:6]) ≈ [0.0, 0.0, 0.0]
        sp6 = Spring(n; kx = 1.0, ky = 2.0, kz = 3.0, krx = 4.0, kry = 5.0, krz = 6.0, id = :six)
        @test sp6.stiffness == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0) && sp6.id === :six
        # keyword-only: the positional (mixed-unit) stiffness vector is gone
        @test_throws MethodError Spring(n, [1.0, 2.0, 3.0])

        # Six components with rotation (formerly the keyword constructor)
        s3 = Spring(n; kx = 500.0, kz = 1000.0, krz = 50.0)
        @test s3.stiffness[1] ≈ 500.0
        @test s3.stiffness[2] ≈ 0.0
        @test s3.stiffness[3] ≈ 1000.0
        @test s3.stiffness[6] ≈ 50.0
        
        # Custom ID
        s4 = Spring(n; kx = 100.0, ky = 100.0, kz = 100.0, id = :my_spring)
        @test s4.id == :my_spring
        
        # Dimensionless (assumes SI)
        s5 = Spring(n; kx = 1e6, ky = 1e6, kz = 1e6)
        @test collect(s5.stiffness[1:3]) ≈ [1e6, 1e6, 1e6]
    end
    
    @testset "Spring Accessors" begin
        n = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        s = Spring(n; kx = 100.0, ky = 200.0, kz = 300.0, krx = 10.0, kry = 20.0, krz = 30.0)
        
        @test collect(spring_stiffness(s)) ≈ [100.0, 200.0, 300.0, 10.0, 20.0, 30.0]
        @test collect(translational_stiffness(s)) ≈ [100.0, 200.0, 300.0]
        @test collect(rotational_stiffness(s)) ≈ [10.0, 20.0, 30.0]
    end

    @testset "Adding a spring invalidates the cached factorization" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :xfree)
        section = Section(;
            A = 1.0e-2, E = ustrip(u"Pa", 100.0u"GPa"), G = ustrip(u"Pa", 40.0u"GPa"),
            Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
        )
        model = Model(
            [n1, n2],
            [Element(n1, n2, section)],
            [NodeForce(n2, ustrip.(u"N", [1000.0u"N", 0.0u"N", 0.0u"N"]))],
        )

        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        @test model.u[n2.globalID[1]] ≈ 1.0e-6

        add_springs!(model, Spring(n2; kx = 1.0e9))
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        @test model.u[n2.globalID[1]] ≈ 5.0e-7
    end

    # Bar along x, n2 free in x only, spring kx at n2, F = 1000 N at n2:
    # EA/L = 1e-2 m² · 100e9 Pa / 1 m = 1e9 N/m in parallel with kx, u = F / (1e9 + kx).
    # Processed with the spring added; solved when `solved`.
    function a41g_bar(kx; solved = true)
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([1.0, 0.0, 0.0], :xfree)
        sec = Section(; A = 1.0e-2, E = 100e9, G = 40e9, Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0)
        m = Model([n1, n2], [Element(n1, n2, sec)], [NodeForce(n2, [1000.0, 0.0, 0.0])])
        process!(m)
        sp = Spring(n2; kx = kx)
        add_springs!(m, sp)
        solved && Asap._first_order_state!(m, "test")
        return m, sp, n2.globalID[1]
    end

    @testset "Model: a stiffness edited in place reaches S on every rebuild (A-41(g))" begin
        bar(kx) = a41g_bar(kx)
        for rebuild in (m -> update!(m), m -> update!(m; values_only = true),
                        m -> update!(m; geometry = true), m -> process!(m))
            m, sp, x = bar(1.0e9)
            @test m.u[x] ≈ 1000.0 / 2.0e9 rtol = 1e-12
            sp.stiffness = _with(sp.stiffness, 1, 3.0e9)
            rebuild(m)
            Asap._first_order_state!(m, "test")
            assert_equilibrium(m)
            @test m.u[x] ≈ 1000.0 / 4.0e9 rtol = 1e-12
            @test m.u == bar(3.0e9)[1].u
        end
    end

    @testset "Model: an edit S does not hold is refused, before any factor (A-41(g) path 1)" begin
        m, sp, x = a41g_bar(1.0e9; solved = false)
        sp.stiffness = _with(sp.stiffness, 1, 3.0e9)                           # S still holds 1e9
        @test_throws ArgumentError Asap._first_order_state!(m, "test")
        @test_throws ArgumentError factor_stiffness(m)
        sp.stiffness = _with(sp.stiffness, 1, 1.0e9)                           # back to what S holds: an undo is an edit (0060)
        @test_throws ArgumentError Asap._first_order_state!(m, "test")
        update!(m; values_only = true)
        Asap._first_order_state!(m, "test")
        @test m.u[x] ≈ 1000.0 / 2.0e9 rtol = 1e-12
        sp.stiffness = _with(sp.stiffness, 1, 3.0e9)
        update!(m)
        Asap._first_order_state!(m, "test")
        assert_equilibrium(m)
        @test m.u[x] ≈ 1000.0 / 4.0e9 rtol = 1e-12
    end

    @testset "Model: modal_analysis and solve_buckling! refuse an edit S does not hold (A-41(g))" begin
        # Cantilever column, 3 m, axial load -1e5 N, spring kx at the top.
        function column(kx)
            n1 = Node([0.0, 0.0, 0.0], :fixed)
            n2 = Node([0.0, 0.0, 3.0], :free)
            sec = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)
            m = Model([n1, n2], [Element(n1, n2, sec)], [NodeForce(n2, [0.0, 0.0, -1.0e5])])
            process!(m)
            sp = Spring(n2; kx = kx)
            add_springs!(m, sp)
            return m, sp
        end
        m, sp = column(1.0e6)
        sp.stiffness = _with(sp.stiffness, 1, 5.0e6)                           # S still holds 1e6
        @test_throws ArgumentError modal_analysis(m; n_modes = 3)
        @test_throws ArgumentError solve_buckling!(m; n = 3)
        update!(m)
        ref, _ = column(5.0e6)
        @test modal_analysis(m; n_modes = 3).omegas == modal_analysis(ref; n_modes = 3).omegas
        @test solve_buckling!(m; n = 3).load_factors == solve_buckling!(ref; n = 3).load_factors
    end

    @testset "Model: a spring stored twice is refused, never assembled twice" begin
        m, sp, x = a41g_bar(1.0e9)
        push!(m.springs, sp)                              # bypasses add_springs!'s check
        @test_throws ArgumentError update!(m)
        @test_throws ArgumentError process!(m)
        pop!(m.springs)
        # the refused process! left the model unprocessed (break-it B1): update! refuses it,
        # by name, and a fresh process! recovers it
        @test_throws r"last process! was refused" update!(m)
        process!(m)
        Asap._first_order_state!(m, "test")
        @test m.u[x] ≈ 1000.0 / 2.0e9 rtol = 1e-12
    end

    @testset "Model: add_springs! rebuilds every stored spring (A-41(g) path 2)" begin
        m, sp, x = a41g_bar(1.0e9)
        sp.stiffness = _with(sp.stiffness, 1, 3.0e9)                           # edited, then a new spring added
        # 0060 §2.4: add_springs! refuses a pending edit on a processed model (it used to
        # pick the edit up); after the update that covers it, it rebuilds every spring.
        @test_throws ArgumentError add_springs!(m, Spring(m.nodes[2]; ky = 5.0e8))
        update!(m; values_only = true)
        add_springs!(m, Spring(m.nodes[2]; ky = 5.0e8))   # y is restrained: no effect on u
        Asap._first_order_state!(m, "test")
        assert_equilibrium(m)
        @test m.u[x] ≈ 1000.0 / 4.0e9 rtol = 1e-12
        @test m.u == a41g_bar(3.0e9)[1].u
    end

    @testset "Cantilever on Spring Support - Analytical" begin
        #=
        Test case: Cantilever beam with far end on a spring support.
        
               Fixed                    Spring
                |                         |
                |=========================|
                |          L              ↓ P
                                          k
        
        Analytical solution for displacement at spring:
        - Beam flexibility at tip: δ_beam = P*L³/(3*E*I) + P*L/(k_spring)
        - But with spring: total deflection = P*L³/(3*E*I) + P/k_spring
        
        Actually for this setup:
        - The spring adds vertical stiffness at the tip
        - Beam stiffness at tip (vertical): k_beam = 3*E*I/L³
        - Combined stiffness: k_total = k_beam + k_spring (parallel springs at same DOF)
        
        Wait, that's wrong. The spring is in series with the beam's flexibility at that point.
        
        Correct analysis:
        - Force P applied at tip
        - Deflection from beam flexibility: δ_beam = P*L³/(3EI)
        - Additional deflection from spring: δ_spring = P/k_spring
        - Total: δ_total = P*L³/(3EI) + P/k_spring
        
        Actually, if the spring is grounded (to ground), and we apply force P at the node,
        the spring just adds stiffness to that DOF. The system becomes:
        - Beam contributes stiffness k_beam = 3EI/L³ at tip in vertical direction
        - Spring contributes k_spring at same DOF
        - Total stiffness k_total = k_beam + k_spring
        - Deflection: δ = P / k_total = P / (3EI/L³ + k_spring)
        =#
        
        # Parameters
        L = 10.0u"m"
        E = 200.0u"GPa"  # Steel
        I = 1000.0u"cm^4"  # Moment of inertia
        P = 10.0u"kN"
        k_spring = 1000.0u"kN/m"
        
        # Convert to SI for calculation
        L_m = ustrip(u"m", L)
        E_Pa = ustrip(u"Pa", E)
        I_m4 = ustrip(u"m^4", I)
        P_N = ustrip(u"N", P)
        k_Nm = ustrip(u"N/m", k_spring)
        
        # Analytical solution
        k_beam = 3 * E_Pa * I_m4 / L_m^3  # Beam stiffness at tip
        k_total = k_beam + k_Nm
        δ_analytical = P_N / k_total
        
        # Create Asap model
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
        
        # Section: A doesn't matter for bending, use dummy values
        A = 100.0u"cm^2"
        G = 80.0u"GPa"
        J = 1.0u"cm^4"
        sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = ustrip(u"m^4", I), Iy = ustrip(u"m^4", I), J = ustrip(u"m^4", J), ρ = 7850.0)
        
        elem = Element(n1, n2, sec)
        elem.Ψ = 0.0  # Planar
        
        load = NodeForce(n2, ustrip.(u"N", [0.0u"N", -P, 0.0u"N"]))
        
        model = Model([n1, n2], [elem], [load])
        planarize_xy!(model)
        process!(model)
        
        # Add spring at tip (vertical direction only)
        spring = Spring(n2; ky = ustrip(u"N/m", k_spring))
        add_springs!(model, spring)
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Get vertical displacement (Y direction, DOF 2)
        δ_asap = abs(n2.displacement[2])
        
        # Compare (tolerance for numerical differences)
        @test isapprox(δ_asap, δ_analytical, rtol=1e-6)
    end
    
    @testset "Spring Dominates Flexible Beam" begin
        #=
        Test: Very flexible cantilever with a much stiffer spring at tip.
        The spring should significantly reduce deflection compared to beam-only case.
        
        Without spring: δ_beam = P*L³/(3EI)
        With spring: δ_total = P / (k_beam + k_spring) where k_beam = 3EI/L³
        =#
        
        L = 10.0u"m"
        E = 10.0u"GPa"   # Low E for flexible beam
        I = 100.0u"cm^4"  # Small I
        P = 1.0u"kN"
        
        # Make spring much stiffer than beam
        L_m = ustrip(u"m", L)
        E_Pa = ustrip(u"Pa", E)
        I_m4 = ustrip(u"m^4", I)
        P_N = ustrip(u"N", P)
        
        k_beam = 3 * E_Pa * I_m4 / L_m^3  # Beam stiffness at tip
        k_spring_val = 10 * k_beam  # Spring 10x stiffer than beam
        k_spring = k_spring_val * u"N/m"
        
        # Create model
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
        
        A = 100.0u"cm^2"
        G = 4.0u"GPa"
        J = 1.0u"cm^4"
        sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = ustrip(u"m^4", I), Iy = ustrip(u"m^4", I), J = ustrip(u"m^4", J), ρ = 7850.0)
        
        elem = Element(n1, n2, sec)
        elem.Ψ = 0.0
        
        load = NodeForce(n2, ustrip.(u"N", [0.0u"N", -P, 0.0u"N"]))
        
        # Without spring
        model_no_spring = Model([n1, n2], [elem], [load])
        planarize_xy!(model_no_spring)
        Asap._first_order_state!(model_no_spring, "test")
        assert_equilibrium(model_no_spring)
        δ_no_spring = abs(n2.displacement[2])
        
        # With spring - reset displacements and create new model
        n1_ws = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2_ws = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
        elem_ws = Element(n1_ws, n2_ws, sec)
        elem_ws.Ψ = 0.0
        load_ws = NodeForce(n2_ws, ustrip.(u"N", [0.0u"N", -P, 0.0u"N"]))
        
        model_with_spring = Model([n1_ws, n2_ws], [elem_ws], [load_ws])
        planarize_xy!(model_with_spring)
        process!(model_with_spring)
        
        spring = Spring(n2_ws; ky = ustrip(u"N/m", k_spring))
        add_springs!(model_with_spring, spring)
        Asap._first_order_state!(model_with_spring, "test")
        assert_equilibrium(model_with_spring)
        
        δ_with_spring = abs(n2_ws.displacement[2])
        
        # Expected with spring
        k_total = k_beam + k_spring_val
        δ_expected = P_N / k_total
        
        # Spring should significantly reduce deflection (by ~10x since spring is 10x stiffer)
        @test isapprox(δ_with_spring, δ_expected, rtol=1e-6)
        @test δ_with_spring < δ_no_spring / 5  # Should be at least 5x less
    end
    
    @testset "Multiple Springs on Same Node" begin
        #=
        Test multiple springs on the same node.
        Springs in parallel: k_total = k1 + k2 + k_beam
        
        Use a cantilever with two springs at tip.
        =#
        
        L = 5.0u"m"
        E = 200.0u"GPa"
        I = 1000.0u"cm^4"
        P = 10.0u"kN"
        
        # Convert
        L_m = ustrip(u"m", L)
        E_Pa = ustrip(u"Pa", E)
        I_m4 = ustrip(u"m^4", I)
        P_N = ustrip(u"N", P)
        
        k_beam = 3 * E_Pa * I_m4 / L_m^3
        
        # Two springs
        k1 = 500.0u"kN/m"
        k2 = 300.0u"kN/m"
        k1_Nm = ustrip(u"N/m", k1)
        k2_Nm = ustrip(u"N/m", k2)
        
        k_total = k_beam + k1_Nm + k2_Nm
        δ_expected = P_N / k_total
        
        # Create model
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
        
        A = 100.0u"cm^2"
        G = 80.0u"GPa"
        J = 1.0u"cm^4"
        sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = ustrip(u"m^4", I), Iy = ustrip(u"m^4", I), J = ustrip(u"m^4", J), ρ = 7850.0)
        
        elem = Element(n1, n2, sec)
        elem.Ψ = 0.0
        
        load = NodeForce(n2, ustrip.(u"N", [0.0u"N", -P, 0.0u"N"]))
        
        model = Model([n1, n2], [elem], [load])
        planarize_xy!(model)
        process!(model)
        
        # Add two springs
        spring1 = Spring(n2; ky = ustrip(u"N/m", k1))
        spring2 = Spring(n2; ky = ustrip(u"N/m", k2))
        add_springs!(model, [spring1, spring2])
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        δ_y = abs(n2.displacement[2])
        
        @test isapprox(δ_y, δ_expected, rtol=1e-6)
    end
    
    @testset "Unit Conversion" begin
        n = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        
        # Test various unit inputs
        s1 = Spring(n; kx = ustrip(u"N/m", 1.0u"kN/m"), ky = ustrip(u"N/m", 1.0u"kN/m"), kz = ustrip(u"N/m", 1.0u"kN/m"))
        @test s1.stiffness[1] ≈ 1000.0  # 1 kN/m = 1000 N/m
        
        s2 = Spring(n; kx = ustrip(u"N/m", 1.0u"lbf/inch"), ky = ustrip(u"N/m", 1.0u"lbf/inch"), kz = ustrip(u"N/m", 1.0u"lbf/inch"))
        @test isapprox(s2.stiffness[1], 175.12683, rtol=1e-4)  # 1 lbf/in ≈ 175.13 N/m
        
        s3 = Spring(n; kx = ustrip(u"N/m", 1.0e3u"lbf/ft"), ky = ustrip(u"N/m", 1.0e3u"lbf/ft"), kz = ustrip(u"N/m", 1.0e3u"lbf/ft"))
        @test isapprox(s3.stiffness[1], 14593.9, rtol=1e-3)  # 1 kip/ft ≈ 14594 N/m
    end
    
    @testset "Rotational Spring" begin
        #=
        Test rotational spring: cantilever with rotational spring at tip.
        The rotational spring adds moment resistance.
        =#
        
        L = 5.0u"m"
        E = 200.0u"GPa"
        I = 500.0u"cm^4"
        M = 10.0u"kN*m"  # Applied moment at tip
        k_rot = 1000.0u"kN*m/rad"  # Rotational spring stiffness
        
        # Convert for analytical
        L_m = ustrip(u"m", L)
        E_Pa = ustrip(u"Pa", E)
        I_m4 = ustrip(u"m^4", I)
        M_Nm = ustrip(u"N*m", M)
        k_rot_Nm = ustrip(u"N*m/rad", k_rot)
        
        # Beam rotational flexibility at tip under moment: θ = M*L/(E*I)
        # Beam rotational stiffness at tip: k_beam_rot = E*I/L
        k_beam_rot = E_Pa * I_m4 / L_m
        k_total_rot = k_beam_rot + k_rot_Nm
        θ_analytical = M_Nm / k_total_rot
        
        # Create model
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
        
        A = 100.0u"cm^2"
        G = 80.0u"GPa"
        J = 1.0u"cm^4"
        sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = ustrip(u"m^4", I), Iy = ustrip(u"m^4", I), J = ustrip(u"m^4", J), ρ = 7850.0)
        
        elem = Element(n1, n2, sec)
        elem.Ψ = 0.0
        
        # Apply moment about Z axis
        load = NodeMoment(n2, ustrip.(u"N*m", [0.0u"N*m", 0.0u"N*m", M]))
        
        model = Model([n1, n2], [elem], [load])
        planarize_xy!(model)
        process!(model)
        
        # Add rotational spring about Z
        spring = Spring(n2; krz = ustrip(u"N*m/rad", k_rot))
        add_springs!(model, spring)
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Get rotation about Z (DOF 6)
        θ_asap = abs(n2.displacement[6])  # radians
        
        @test isapprox(θ_asap, θ_analytical, rtol=1e-6)
    end
    
    # =====================================================================
    # Stored springs: added once, kept through every S rebuild
    # =====================================================================

    # Two-element frame along x with springs at the middle and far nodes.
    # Nodes and springs are new on each call, so two calls share nothing.
    function stored_spring_frame(; with = (:mid, :tip))
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
        n3 = Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :free)
        section = Section(;
            A = 1.0e-2, E = ustrip(u"Pa", 100.0u"GPa"), G = ustrip(u"Pa", 40.0u"GPa"),
            Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
        )
        e1 = Element(n1, n2, section)
        e2 = Element(n2, n3, section)
        load = NodeForce(n3, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))
        model = Model([n1, n2, n3], [e1, e2], [load])
        process!(model)
        springs = (
            mid = Spring(n2; ky = 2.0e6, kz = 1.0e6),
            tip = Spring(n3; kz = 3.0e6, krx = 5.0e5),
        )
        add_springs!(model, Spring[springs[name] for name in with])
        return (; model, n2, n3, e1, e2, springs)
    end

    with_E(s, E) = Section(; A = s.A, E = ustrip(u"Pa", E), G = s.G, Iz = s.Iz, Iy = s.Iy, J = s.J, ρ = s.ρ, Ay = s.Ay, Az = s.Az)

    # S after a full process! of the model in its current state.
    function processed_S(model)
        process!(model)
        return Matrix(model.S)
    end

    @testset "Model stored springs" begin
        @testset "a repeat add_springs! leaves S unchanged" begin
            f = stored_spring_frame()
            S1 = copy(f.model.S)
            add_springs!(f.model, f.springs.tip)
            add_springs!(f.model, [f.springs.mid, f.springs.tip])
            @test f.model.S == S1
            @test length(f.model.springs) == 2
        end

        @testset "every S rebuild keeps the stored springs" begin
            # values_only: new E on one element, same pattern.
            f = stored_spring_frame()
            Asap._first_order_state!(f.model, "test")
            assert_equilibrium(f.model)
            factor = factor_stiffness(f.model)
            F0 = factor._F
            f.e1.section = with_E(f.e1.section, 200.0u"GPa")
            update!(f.model; values_only = true)
            S_values = Matrix(f.model.S)
            Asap._first_order_state!(f.model, "test")
            assert_equilibrium(f.model)
            @test first(factor_events(() -> refactor!(factor, f.model), () -> factor)) == [:refactor]
            @test factor._F === F0
            @test S_values ≈ processed_S(f.model) rtol = 1e-12

            # geometry: the tip node moves, connectivity does not.
            f = stored_spring_frame()
            f.n3.position = (4.5, 0.5, f.n3.position[3])  # m
            update!(f.model; geometry = true)
            S_geometry = Matrix(f.model.S)
            @test S_geometry ≈ processed_S(f.model) rtol = 1e-12

            # Full update.
            f = stored_spring_frame()
            f.e2.section = with_E(f.e2.section, 50.0u"GPa")
            update!(f.model)
            S_full = Matrix(f.model.S)
            @test S_full ≈ processed_S(f.model) rtol = 1e-12

            # loads_only leaves S alone, springs included.
            f = stored_spring_frame()
            S_before = copy(f.model.S)
            update!(f.model; loads_only = true)
            @test f.model.S == S_before
        end

        @testset "a smaller active set drops the other springs" begin
            f = stored_spring_frame()
            empty!(f.model.springs)
            update!(f.model; values_only = true)
            add_springs!(f.model, f.springs.mid)
            # A second rebuild must keep `mid` and leave `tip` out.
            update!(f.model; values_only = true)
            mid_only = stored_spring_frame(; with = (:mid,))
            @test Matrix(f.model.S) ≈ Matrix(mid_only.model.S) rtol = 1e-12
            no_springs = stored_spring_frame(; with = ())
            tip_z = f.n3.globalID[3]
            @test f.model.S[tip_z, tip_z] ≈ no_springs.model.S[tip_z, tip_z] rtol = 1e-12
        end

        @testset "tip spring after repeat calls and an update: hand value" begin
            # Cantilever, L = 2 m along x, tip force Fz = -1000 N, grounded
            # spring kz at the tip. Iy = Iz, so the tip's vertical stiffness
            # with the tip rotation free is 3EI/L^3, in parallel with kz:
            #   E = 100 GPa: 3 * 100e9 * 1e-4 / 2^3 = 3.75e6 N/m
            #   E = 200 GPa: 7.5e6 N/m
            #   w = F / (3EI/L^3 + kz)
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
            section = Section(;
                A = 1.0e-2, E = ustrip(u"Pa", 100.0u"GPa"), G = ustrip(u"Pa", 40.0u"GPa"),
                Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
            )
            element = Element(n1, n2, section)
            model = Model([n1, n2], [element],
                      [NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))])
            process!(model)
            spring = Spring(n2; kz = 1.0e6)
            add_springs!(model, spring)
            add_springs!(model, spring)
            Asap._first_order_state!(model, "test")
            assert_equilibrium(model)
            @test model.u[n2.globalID[3]] ≈ -1000.0 / (3.75e6 + 1.0e6) rtol = 1e-9

            element.section = with_E(section, 200.0u"GPa")
            update!(model; values_only = true)
            add_springs!(model, spring)
            Asap._first_order_state!(model, "test")
            assert_equilibrium(model)
            @test model.u[n2.globalID[3]] ≈ -1000.0 / (7.5e6 + 1.0e6) rtol = 1e-9
        end
    end

    @testset "Model stored springs have unique element IDs" begin
        ids(model) = [s.elementID for s in model.springs]
        f = stored_spring_frame(; with = (:mid,))
        @test ids(f.model) == [1]
        # A second call adds one new spring: it takes the next ID.
        add_springs!(f.model, [f.springs.mid, f.springs.tip])
        @test ids(f.model) == [1, 2]
        extra = Spring(f.n2; kx = 1.0e6)
        add_springs!(f.model, extra)
        @test ids(f.model) == [1, 2, 3]
        update!(f.model; values_only = true)
        @test ids(f.model) == [1, 2, 3]
        # A new set after empty! is numbered from 1.
        empty!(f.model.springs)
        update!(f.model; values_only = true)
        add_springs!(f.model, [extra, f.springs.tip])
        @test ids(f.model) == [1, 2]
        # Springs added before process! are numbered too.
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
        section = Section(;
            A = 1.0e-2, E = ustrip(u"Pa", 100.0u"GPa"), G = ustrip(u"Pa", 40.0u"GPa"),
            Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
        )
        model = Model([n1, n2], [Element(n1, n2, section)],
                  [NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))])
        add_springs!(model, Spring(n2; kz = 1.0e6))
        add_springs!(model, Spring(n2; ky = 1.0e6))
        @test ids(model) == [1, 2]
        process!(model)
        @test ids(model) == [1, 2]
    end

end

@testset "update!(values_only) on a stale scatter map: indexed fallback (dead-code audit branch)" begin
    # A spring at a node no element touches adds diagonal entries outside S's pattern, so
    # the scatter map is dropped (spring_assembly) and the next in-place update takes the
    # indexed `S[i, j] +=` fallback. Oracle: S from a full process! of the same model
    # (COO assembly), and the solve on it.
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
    corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
    shells = Shell(corners, sec; target_edge_length = 1.0, edge_support_type = :pinned,
                   interior_nodes = [Node([2.0, 1.5, 0.0], :free)])
    nodes = get_nodes(shells)
    mid = only(filter(nd -> nd.position[1] == 2.0 && nd.position[2] == 1.5, nodes))
    top = Node([2.0, 1.5, -3.0], :fixed)
    col = Element(top, mid, Section(; A = 0.09, E = 30e9, G = 12.5e9, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.1e-3, ρ = 0.0))
    lone = Node([10.0, 10.0, 0.0], :free)
    m = Model([nodes; top; lone], Asap.FrameElement[col], shells,
              Asap.AbstractLoad[AreaLoad(shells, 5.0e3), NodeForce(lone, [0.0, 0.0, -1.0e3])])
    process!(m)
    @test m._scatter !== nothing
    add_springs!(m, [Spring(lone; kx = 1e6, ky = 1e6, kz = 1e6, krx = 1e5, kry = 1e5, krz = 1e5)])
    @test m._scatter === nothing                        # the fallback is what runs below
    col.section = Section(; A = 0.09, E = 45e9, G = 18.75e9, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.1e-3, ρ = 0.0)
    sec25 = ShellSection(; t = 0.2, E = 25e9, ν = 0.2, ρ = 0.0)
    for s in shells
        s.section = sec25
    end
    update!(m; values_only = true)
    S_fallback = copy(m.S)
    Asap._first_order_state!(m, "test")
    u_fallback = copy(m.u)
    process!(m)                                         # independent COO assembly (then the spring)
    @test S_fallback.colptr == m.S.colptr && S_fallback.rowval == m.S.rowval
    @test S_fallback ≈ m.S rtol = 1e-14
    Asap._first_order_state!(m, "test")
    @test u_fallback ≈ m.u rtol = 1e-12
    # The spring and the new stiffnesses are in it (not the old values).
    @test S_fallback[lone.globalID[3], lone.globalID[3]] == 1e6
end
