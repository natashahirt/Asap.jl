
using Asap: is_timoshenko   # internal (0067: not exported)
@testset "Asap.jl" begin
    #tol
    tol = 0.1
    # 2D truss test: Example 3.9 from Kassimali "Matrix Analysis of Structures 2e"
    # in kips, ft. Pin-jointed bars are frame elements with both ends released; node
    # rotations are fixed (a released bar gives them no stiffness).

    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2 = Node(ustrip.(u"m", [10.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n3 = Node(ustrip.(u"m", [0.0u"m", 8.0u"m", 0.0u"m"]), :yfree)
    n4 = Node(ustrip.(u"m", [6.0u"m", 8.0u"m", 0.0u"m"]), [true, true, true, false, false, false])

    nodes = [n1, n2, n3, n4]

    E = 70.0u"kN/m^2"  # 70 kN/m² = 70 kPa
    A = 4e3 / 1e6 * u"m^2"  # 0.004 m²

    # G, Iz, Iy, J are dummies: both ends released, node rotations fixed
    sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = 1.0, Iz = 1.0, Iy = 1.0, J = 1.0, ρ = 7850.0)

    bar(a, b) = Element(a, b, sec; release = :freefree)
    e1 = bar(nodes[[1,3]]...)
    e2 = bar(nodes[[3,4]]...)
    e3 = bar(nodes[[1,4]]...)
    e4 = bar(nodes[[2,3]]...)
    e5 = bar(nodes[[2,4]]...)

    elements = [e1,e2,e3,e4,e5]

    l1 = NodeForce(n3, ustrip.(u"N", [0.0u"N", -400.0u"N", 0.0u"N"]))
    l2 = NodeForce(n4, ustrip.(u"N", [800.0u"N", -400.0u"N", 0.0u"N"]))

    loads = [l1, l2]

    model = Model(nodes, elements, loads)
    planarize_xy!(model)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)

    # Restrained in-plane translations, in global DOF order: n1 x, y; n2 x, y; n3 x
    reactions2d = [n1.reaction[1:2]; n2.reaction[1:2]; n3.reaction[1]]

    reactions_textbook = [-.57994,
        320.82,
        -298.39,
        479.17,
        -501.05]

    err = norm(reactions_textbook .- reactions2d)

    @test err <= tol


    #2D frame test: Example 6.6
    # in kips, in

    n1 = Node(ustrip.(u"m", [0.0u"inch", 0.0u"inch", 0.0u"inch"]), :fixed)
    n2 = Node(ustrip.(u"m", [10.0u"ft", 20.0u"ft", 0.0u"inch"]), :free)
    n3 = Node(ustrip.(u"m", [30.0u"ft", 20.0u"ft", 0.0u"inch"]), :fixed)
    nodes = [n1, n2, n3]

    E = 29e6u"psi"  # 29,000 ksi
    A = 11.8u"inch^2"
    I = 310.0u"inch^4"

    sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = 1.0, Iz = ustrip(u"m^4", I), Iy = ustrip(u"m^4", I), J = ustrip(u"m^4", 1.0u"inch^4"), ρ = 7850.0)  # G is dummy, J is dummy

    e1 = Element(nodes[[1,2]]..., sec)
    e1.Ψ = 0.
    e2 = Element(nodes[[2,3]]..., sec)
    e2.Ψ = 0.

    elements = [e1, e2]

    l1 = PointLoad(e1, 0.5, ustrip.(u"N", [0.0u"lbf", -90.0e3u"lbf", 0.0u"lbf"]))
    l2 = NodeMoment(n2, ustrip.(u"N*m", [0.0u"lbf*inch", 0.0u"lbf*inch", -125.0e3u"lbf*ft"]))
    l3 = LineLoad(e2, ustrip.(u"N/m", [0.0u"lbf/inch", -1.5e3u"lbf/ft", 0.0u"lbf/inch"]))

    loads = [l1, l2, l3]

    model = Model(nodes, elements, loads)
    planarize_xy!(model)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)

    reactions_si = model.reactions[model._fixedDOFs]
    reactions_si = reactions_si[reactions_si .!= 0]

    reactions_textbook = [30.371,  # kip
        102.09,                     # kip
        1216.,                      # kip*inch
        -30.372,                    # kip
        17.913,                     # kip
        -854.07]                    # kip*inch
    
    # Convert Asap output from SI (N, N*m) back to input units (kip = 1000 lbf, kip*inch)
    # DOF order: [Fx1, Fy1, Mz1, Fx3, Fy3, Mz3]
    reactions_converted = [
        ustrip(u"lbf", reactions_si[1] * u"N") / 1000,           # Fx1
        ustrip(u"lbf", reactions_si[2] * u"N") / 1000,           # Fy1
        ustrip(u"lbf*inch", reactions_si[3] * u"N*m") / 1000,    # Mz1
        ustrip(u"lbf", reactions_si[4] * u"N") / 1000,           # Fx3
        ustrip(u"lbf", reactions_si[5] * u"N") / 1000,           # Fy3
        ustrip(u"lbf*inch", reactions_si[6] * u"N*m") / 1000,    # Mz3
    ]

    err = norm(reactions_textbook .- reactions_converted)

    @test err <= tol

    # 3D truss test: Example 8.1 (released frame elements, as the 2D truss above)
    # in kips, in

    E = 10e6u"psi"
    A = 8.4u"inch^2"
    sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = 1.0, Iz = 1.0, Iy = 1.0, J = 1.0, ρ = 7850.0)

    n1 = Node(ustrip.(u"m", [-6.0u"ft", 0.0u"inch", 8.0u"ft"]), :fixed)
    n2 = Node(ustrip.(u"m", [12.0u"ft", 0.0u"inch", 8.0u"ft"]), :fixed)
    n3 = Node(ustrip.(u"m", [6.0u"ft", 0.0u"inch", -8.0u"ft"]), :fixed)
    n4 = Node(ustrip.(u"m", [-12.0u"ft", 0.0u"inch", -8.0u"ft"]), :fixed)
    n5 = Node(ustrip.(u"m", [0.0u"inch", 24.0u"ft", 0.0u"inch"]), [true, true, true, false, false, false])

    nodes = [n1, n2, n3, n4, n5]

    e1 = Element(nodes[[1,5]]..., sec; release = :freefree)
    e2 = Element(nodes[[2,5]]..., sec; release = :freefree)
    e3 = Element(nodes[[3,5]]..., sec; release = :freefree)
    e4 = Element(nodes[[4,5]]..., sec; release = :freefree)

    elements = [e1, e2, e3, e4]

    l1 = NodeForce(n5, ustrip.(u"N", [0.0u"lbf", -100.0e3u"lbf", -50.0e3u"lbf"]))
    loads = [l1]

    model = Model(nodes, elements, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)

    # Support force reactions (translations of n1..n4), in global DOF order
    reactions_si = reduce(vcat, [n.reaction[1:3] for n in (n1, n2, n3, n4)])

    reactions_textbook = [-5.5581,
        -22.232,
        7.4108,
        1.3838,
        -2.7677,
        0.92255,
        -19.442,
        77.768,
        25.923,
        23.616,
        47.232,
        15.744
        ]
    
    # Convert Asap output from SI (N) back to input units (kip = 1000 lbf)
    reactions_converted = [ustrip(u"lbf", r * u"N") / 1000 for r in reactions_si]

    err = norm(reactions_textbook .- reactions_converted)

    @test err <= tol

    # 3D frame test: Example 8.4
    # in kips, inches

    n1 = Node(ustrip.(u"m", [0.0u"inch", 0.0u"inch", 0.0u"inch"]), :free)
    n2 = Node(ustrip.(u"m", [-240.0u"inch", 0.0u"inch", 0.0u"inch"]), :fixed)
    n3 = Node(ustrip.(u"m", [0.0u"inch", -240.0u"inch", 0.0u"inch"]), :fixed)
    n4 = Node(ustrip.(u"m", [0.0u"inch", 0.0u"inch", -240.0u"inch"]), :fixed)

    nodes = [n1, n2, n3, n4]

    E = 29e6u"psi"
    G = 11.5e6u"psi"
    A = 32.9u"inch^2"
    Iz = 716.0u"inch^4"
    Iy = 236.0u"inch^4"
    J = 15.1u"inch^4"

    sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = ustrip(u"m^4", Iz), Iy = ustrip(u"m^4", Iy), J = ustrip(u"m^4", J), ρ = 7850.0)

    e1 = Element(nodes[[2,1]]..., sec)
    e1.Ψ = 0.
    e2 = Element(nodes[[3,1]]..., sec)
    e2.Ψ = pi/2
    e3 = Element(nodes[[4,1]]..., sec)
    e3.Ψ = pi/6

    elements = [e1, e2, e3]

    l1 = LineLoad(e1, ustrip.(u"N/m", [0.0u"lbf/inch", -3.0e3u"lbf/ft", 0.0u"lbf/inch"]))
    l2 = NodeMoment(n1, ustrip.(u"N*m", [-150.0e3u"lbf*ft", 0.0u"lbf*ft", 150.0e3u"lbf*ft"]))

    loads = [l1, l2]

    model = Model(nodes, elements, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)

    # Collect reactions from fixed nodes in order: n2, n3, n4
    # Each node has 6 DOFs: [Fx, Fy, Fz, Mx, My, Mz]
    # n1 is free, so skip it
    reactions_quantity = Quantity[]
    for node in [model.nodes[2], model.nodes[3], model.nodes[4]]  # n2, n3, n4 (fixed nodes)
        # node.reaction is SI: N for DOFs 1-3, N·m for DOFs 4-6
        append!(reactions_quantity, [i <= 3 ? r * u"N" : r * u"N*m" for (i, r) in enumerate(node.reaction)])
    end

    reactions_textbook = [5.3757,
        44.106,
        -0.74272,
        2.1722,
        58.987,
        2330.5,
        -4.6249,
        11.117,
        -6.4607,
        -515.55,
        -0.76472,
        369.67,
        -0.75082,
        4.7763,
        7.2034,
        -383.5,
        -60.166,
        -4.702]
    
    # Convert Asap output from SI (N, N*m) back to input units (kip = 1000 lbf, kip*inch)
    # For a 3D frame, DOF order is [Fx, Fy, Fz, Mx, My, Mz] per node
    reactions_converted = Vector{Float64}(undef, length(reactions_quantity))
    for i in 1:length(reactions_quantity)
        # DOFs 4, 5, 6 (mod 6) are moments (Mx, My, Mz), rest are forces
        if (i - 1) % 6 >= 3  # Indices 4, 5, 6 (0-indexed: 3, 4, 5) are moments
            reactions_converted[i] = ustrip(u"lbf*inch", reactions_quantity[i]) / 1000
        else  # Forces (Fx, Fy, Fz)
            reactions_converted[i] = ustrip(u"lbf", reactions_quantity[i]) / 1000
        end
    end

    err = norm(reactions_textbook .- reactions_converted)

    @test err <= tol


    # from https://www.12000.org/my_notes/stiffness_matrix/stiffness_matrix_report.htm

    #Ex1
    P=400.0u"lbf"
    L=144.0u"inch"
    E=30e6u"psi"
    Is=57.1u"inch^4"

    n1 = Node(ustrip.(u"m", [0.0u"inch", 0.0u"inch", 0.0u"inch"]), :fixed)
    n2 = Node(ustrip.(u"m", [L, 0.0u"inch", 0.0u"inch"]), :free)

    nodes = [n1, n2]

    sec = Section(; A = ustrip(u"m^2", 1.0u"inch^2"), E = ustrip(u"Pa", E), G = ustrip(u"Pa", 1.0u"psi"), Iz = ustrip(u"m^4", Is), Iy = ustrip(u"m^4", Is), J = ustrip(u"m^4", 1.0u"inch^4"), ρ = 7850.0)

    e = Element(nodes[[1,2]]..., sec)
    elements = [e]

    p = NodeForce(n2, ustrip.(u"N", [0.0u"lbf", -P, 0.0u"lbf"]))
    loads = [p]

    model = Model(nodes, elements, loads)
    planarize_xy!(model)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)

    d_textbook = [-.2324, -.0024]  # in inches and radians
    d_si = n2.displacement[[2,6]]  # displacement in SI (m, radians), Float64
    
    # Convert Asap output from SI (m) back to input units (inch) for translation
    # Rotation is already dimensionless (radians) in both
    d_converted = [
        ustrip(u"inch", d_si[1] * u"m"),  # Translation: m -> inch
        d_si[2]  # Rotation: radians
    ]

    @test norm(d_textbook .- d_converted) <= tol

    #Ex2
    p = PointLoad(e, 0.5, ustrip.(u"N", [0.0u"lbf", -P, 0.0u"lbf"]))
    loads = [p]
    
    model = Model(nodes, elements, loads)
    planarize_xy!(model)
    (process!(model); Asap._first_order_state!(model, "test"))
    assert_equilibrium(model)
    
    d_textbook = [-0.072630472854641, -0.000605253940455]  # in inches and radians
    d_si = n2.displacement[[2,6]]  # displacement in SI (m, radians), Float64
    
    # Convert Asap output from SI (m) back to input units (inch) for translation
    # Rotation is already dimensionless (radians) in both
    d_converted = [
        ustrip(u"inch", d_si[1] * u"m"),  # Translation: m -> inch
        d_si[2]  # Rotation: radians
    ]
    
    @test norm(d_textbook .- d_converted) <= tol
    @testset "Section refuses bad properties, naming the field (A-34)" begin
        msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
        good = (A = 0.01, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
        sec(; kw...) = Section(; merge(good, kw)...)
        for (f, bad) in ((:E, 0.0), (:E, -1.0), (:G, 0.0), (:A, -1e-3), (:Iz, -1.0),
                         (:Iy, NaN), (:J, Inf), (:ρ, -1.0), (:E, NaN))
            m = msg(() -> sec(; NamedTuple{(f,)}((bad,))...))
            @test occursin("Section: $f = ", m)
        end
        # an exact zero area, inertia and density: legacy's inert placeholder (user, 15 Dec 2026)
        @test sec(A = 0.0, Iz = 0.0, Iy = 0.0, J = 0.0, ρ = 0.0).A == 0.0
        @test occursin("Ay = ", msg(() -> Section(; good..., Ay = 0.0, Az = 1e-3)))
        @test occursin("Az = ", msg(() -> Section(; good..., Ay = 1e-3, Az = NaN)))
        @test occursin("Ay = ", msg(() -> Section(; good..., Ay = -Inf, Az = 1e-3)))
        @test is_timoshenko(Section(; good..., Ay = 1e-3, Az = 1e-3))
        # keyword-only: the old positional form is gone, and a missing property is named
        @test_throws MethodError Section(0.01, 200e9, 80e9, 8e-5, 3e-5, 2e-6, 7850.0)
        @test_throws UndefKeywordError Section(; A = 0.01, E = 200e9, G = 80e9, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
    end
end
