# =============================================================================
# Units boundary (0067 D17, 22 Dec 2026): Asap takes plain SI numbers only. The
# Unitful extension that converted positional Quantity arguments is deleted, so a
# caller holding quantities converts each one at the call site with a named unit
# (`ustrip(u"m", x)`, `ustrip.(u"N", xs)`), as keywords and seeds always required.
# =============================================================================
# A Quantity passed anywhere is refused loudly (MethodError for positional
# arguments, TypeError/ArgumentError for keywords and seeds); call-site conversions
# are checked against hand SI values from the exact definitions below.

using Asap: ElementInternalForces   # internal (0067: not exported)
@testset "SI inputs only" begin
    @test Base.get_extension(Asap, :AsapUnitfulExt) === nothing   # deleted (D17), even with Unitful loaded

    # Exact definitions (NIST SP 811 App. B): 1 in = 0.0254 m, 1 ft = 0.3048 m,
    # 1 lb = 0.45359237 kg, 1 lbf = 0.45359237 kg × 9.80665 m/s² = 4.4482216152605 N,
    # 1 ksi = 1000 lbf/in².
    inch = 0.0254
    ft = 0.3048
    lb = 0.45359237
    lbf = 4.4482216152605
    ksi = 1000 * lbf / inch^2
    pcf = lb / ft^3
    psf = lbf / ft^2
    kip = 1000 * lbf
    rtol = 1e-14

    @testset "Section, ShellSection: keywords take SI numbers only" begin
        # No Quantity method (units rule): a quantity in a keyword is refused loudly, and
        # the call site converts with a named unit.
        @test_throws TypeError Section(; A = 10.0u"inch^2", E = 29000.0e3u"psi", G = 11200.0e3u"psi",
                                       Iz = 100.0u"inch^4", Iy = 50.0u"inch^4", J = 2.0u"inch^4",
                                       ρ = 490.0u"lb/ft^3")
        s = Section(; A = ustrip(u"m^2", 10.0u"inch^2"), E = ustrip(u"Pa", 29000.0e3u"psi"),
                    G = ustrip(u"Pa", 11200.0e3u"psi"), Iz = ustrip(u"m^4", 100.0u"inch^4"),
                    Iy = ustrip(u"m^4", 50.0u"inch^4"), J = ustrip(u"m^4", 2.0u"inch^4"),
                    ρ = ustrip(u"kg/m^3", 490.0u"lb/ft^3"),
                    Ay = ustrip(u"m^2", 5.0u"inch^2"), Az = ustrip(u"m^2", 3.0u"inch^2"))
        @test s.A ≈ 10 * inch^2 rtol = rtol
        @test s.E ≈ 29000 * ksi rtol = rtol
        @test s.G ≈ 11200 * ksi rtol = rtol
        @test s.Iz ≈ 100 * inch^4 rtol = rtol
        @test s.Iy ≈ 50 * inch^4 rtol = rtol
        @test s.J ≈ 2 * inch^4 rtol = rtol
        @test s.ρ ≈ 490 * pcf rtol = rtol
        @test s.Ay ≈ 5 * inch^2 rtol = rtol
        @test s.Az ≈ 3 * inch^2 rtol = rtol
        # The shear areas default to Inf (shear-rigid).
        q = Section(; A = 1, E = 1, G = 1, Iz = 1, Iy = 1, J = 1, ρ = 7850.0)
        @test q.Ay == Inf && q.Az == Inf && q.ρ == 7850.0
        # The density has no default (audit model S4): a default of 1 kg/m³ made
        # the modal mass ~7850x too small without an error.
        @test_throws UndefKeywordError Section(; A = 1, E = 1, G = 1, Iz = 1, Iy = 1, J = 1)

        # ShellSection keywords take SI numbers only (units rule): convert at the call site.
        sh = ShellSection(; t = ustrip(u"m", 6.0u"inch"), E = ustrip(u"Pa", 4.0e3u"psi"), ν = 0.2, ρ = ustrip(u"kg/m^3", 150.0u"lb/ft^3"))
        @test sh.t ≈ 6 * inch rtol = rtol
        @test sh.m ≈ 150 * pcf * 6 * inch rtol = rtol
        @test sh.A[1, 1] ≈ 6 * inch * 4 * ksi / (1 - 0.2^2) rtol = rtol
        @test_throws ArgumentError ShellSection(; t = 6.0u"inch", E = 4.0e3u"psi", ν = 0.2, ρ = 150.0u"lb/ft^3")
    end

    @testset "Node: position in m, converted at the call site" begin
        n = Node(ustrip.(u"m", [12.5u"ft", 30.0u"inch", 4.0u"m"]), :zfixed; id = :a)
        @test n.position isa NTuple{3, Float64}
        @test n.position[1] ≈ 12.5 * ft rtol = rtol
        @test n.position[2] ≈ 30 * inch rtol = rtol
        @test n.position[3] == 4.0
        @test n.dof == (true, true, false, true, true, true) && n.id == :a
        # integer inputs convert as exact Rationals and round once: 10 ft = 3.048 m,
        # 7 in = 0.1778 m exactly (the Float64 product 7 * 0.0254 is 1 ulp below)
        nd = Node(ustrip.(u"m", [10u"ft", 7u"inch", 250u"mm"]), [false, false, false, true, true, true])
        @test nd.position == (3.048, 0.1778, 0.25)
        @test nd.dof == (false, false, false, true, true, true)
    end

    # A-7 step 3 fixtures: a frame element and a shell, built from plain SI values.
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([4.0, 0.0, 0.0], :free)
    n3 = Node([0.0, 3.0, 0.0], :free)
    el = Element(n1, n2, Section(; A = 0.01, E = 2e11, G = 8e10, Iz = 1e-4, Iy = 1e-4, J = 2e-4, ρ = 7850.0))
    shell = ShellTri3((n1, n2, n3), ShellSection(; t = 0.2, E = 3e10, ν = 0.2, ρ = 2400.0))

    @testset "Loads, US units converted at the call site" begin
        f = NodeForce(n2, ustrip.(u"N", [2.0e3u"lbf", -3.0u"kN", 500.0u"lbf"]))
        @test f.value isa NTuple{3, Float64}
        @test f.value[1] ≈ 2 * kip rtol = rtol
        @test f.value[2] == -3000.0
        @test f.value[3] ≈ 500 * lbf rtol = rtol
        mo = NodeMoment(n2, ustrip.(u"N*m", [1.0e3u"lbf*ft", 0.0u"N*m", -2.0u"kN*m"]))
        @test mo.value[1] ≈ kip * ft rtol = rtol
        @test mo.value[3] == -2000.0
        ll = LineLoad(el, ustrip.(u"N/m", [0.0u"N/m", 1.0e3u"lbf/ft", -2.0u"kN/m"]))
        @test ll.value[2] ≈ kip / ft rtol = rtol
        @test ll.value[3] == -2000.0
        pl = PointLoad(el, 0.25, ustrip.(u"N", [0.0u"N", 0.0u"N", -5.0e3u"lbf"]))
        @test pl.value[3] ≈ -5 * kip rtol = rtol
        t = TributaryLoad(el, [0.0, 1.0], ustrip.(u"m", [3.0u"ft", 4.5u"ft"]), ustrip(u"Pa", 50.0u"lbf/ft^2"))
        @test t.widths[2] ≈ 4.5 * ft rtol = rtol
        @test t.pressure ≈ 50 * psf rtol = rtol
        @test AreaLoad([shell], ustrip(u"Pa", 100.0u"lbf/ft^2")).pressure ≈ 100 * psf rtol = rtol
        av = AreaLoad([shell], ustrip.(u"Pa", [0.0, 0.0, -100.0]u"lbf/ft^2"))
        @test av.pressure ≈ 100 * psf rtol = rtol
        @test av.direction == (0.0, 0.0, -1.0)
    end

    @testset "positional Quantities are refused (D17)" begin
        # No method takes a Quantity: each call fails loudly instead of converting.
        @test_throws MethodError Node([1.0u"m", 2.0u"m", 0.0u"m"], :free)
        @test_throws MethodError Node([1.0u"m", 2.0u"m", 0.0u"m"], [true, true, true, false, false, false])
        @test_throws MethodError NodeForce(n2, [1.0u"kN", 0.0u"N", 0.0u"N"])
        @test_throws MethodError NodeForce([n1, n2], 2, [1.0u"kN", 0.0u"N", 0.0u"N"])
        @test_throws MethodError NodeMoment(n2, [1.0u"kN*m", 0.0u"N*m", 0.0u"N*m"])
        @test_throws MethodError LineLoad(el, [0.0u"N/m", 0.0u"N/m", -1.0u"kN/m"])
        @test_throws MethodError PointLoad(el, 0.5, [0.0u"N", 0.0u"N", -1.0u"kN"])
        @test_throws MethodError TributaryLoad(el, [0.0, 1.0], [1.0u"m", 1.0u"m"], 5.0u"kPa")
        @test_throws MethodError TributaryLoad(el, [0.0, 1.0], [1.0u"m", 1.0u"m"], 5000.0)
        @test_throws MethodError TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 5.0u"kPa")
        @test_throws MethodError AreaLoad([shell], 5.0u"kPa")
        @test_throws MethodError AreaLoad([shell], [0.0, 0.0, -5.0]u"kPa")
        @test_throws MethodError AreaLoad(shell, 2.5u"kPa")
        sec = ShellSection(; t = 0.2, E = 3e10, ν = 0.2, ρ = 0.0)
        @test_throws MethodError ShellPatch(1.0u"m", 1.0u"m", 1.0u"m", 1.0u"m", sec)
    end

    @testset "ShellPatch takes any Real (0067 U-f, A-41 (i))" begin
        sec = ShellSection(; t = 0.2, E = 3e10, ν = 0.2, ρ = 0.0)
        r = ShellPatch(2.0, 1.0, 1.0, 0.5, sec; id = :col)
        ri = ShellPatch(2, 1, 1, 1 // 2, sec; id = :col)              # Int and Rational
        @test ri.vertices == r.vertices && ri.center === r.center && ri.id === :col
        @test ri.vertices isa Vector{Tuple{Float64, Float64}}
        p = ShellPatch([(0.0, 0.0), (2.0, 0.0), (0.0, 1.0)], sec)
        pi_ = ShellPatch([(0, 0), (2, 0), (0, 1)], sec)               # Int vertices
        @test pi_.vertices == p.vertices && pi_.center === p.center
        @test pi_.vertices isa Vector{Tuple{Float64, Float64}}
        @test_throws MethodError ShellPatch([(0.0u"m", 0.0u"m"), (2.0u"m", 0.0u"m"), (0.0u"m", 1.0u"m")], sec)
    end

    @testset "Element eccentricity (SI), Spring, ShellTri3" begin
        # (axial offsets are refused, C-9, so the converted lengths go in the transverse slots)
        e = Element(n1, n2, el.section; eccentricity = (0.0, 0.0, ustrip(u"m", 1.0u"ft"), ustrip(u"m", 2.0u"inch")))
        @test e.eccentricity[4] ≈ 2 * inch rtol = rtol
        @test e.eccentricity[3] ≈ ft rtol = rtol
        @test e.eccentricity[1] == 0.0 && e.eccentricity[2] == 0.0
        s = Spring(n2; kx = ustrip(u"N/m", 100.0e3u"lbf/ft"), ky = ustrip(u"N/m", 100.0e3u"lbf/ft"), kz = ustrip(u"N/m", 100.0e3u"lbf/ft"))
        @test collect(s.stiffness[1:3]) ≈ fill(100 * kip / ft, 3) rtol = rtol
        @test s.stiffness[4:6] == (0.0, 0.0, 0.0)
        s6 = Spring(n2; kx = ustrip(u"N/m", 1.0u"kN/m"), ky = ustrip(u"N/m", 2.0u"kN/m"), kz = ustrip(u"N/m", 3.0u"kN/m"), krx = ustrip(u"N*m/rad", 50.0e3u"lbf*ft/rad"), krz = ustrip(u"N*m/rad", 1.0u"kN*m/rad"))
        @test s6.stiffness[1:3] == (1000.0, 2000.0, 3000.0)
        @test s6.stiffness[4] ≈ 50 * kip * ft rtol = rtol
        @test s6.stiffness[6] == 1000.0
        sh = ShellTri3((n1, n2, n3), ShellSection(; t = ustrip(u"m", 6.0u"inch"), E = ustrip(u"Pa", 4.0e3u"psi"), ν = 0.2, ρ = 2400.0))
        @test sh.section.t ≈ 6 * inch rtol = rtol
        # Shell density is required (A-51(b)): omitting ρ matches no constructor.
        @test_throws ArgumentError ShellSection(; t = 0.2, E = 3e10, ν = 0.2)
        # ShellTri3 takes a ShellSection only: no thickness, material or Quantity forms.
        @test_throws MethodError ShellTri3((n1, n2, n3), 0.2, 3e10, 0.2)
        @test_throws MethodError ShellTri3((n1, n2, n3), 0.2u"m", 30u"GPa", 0.2)
    end

    @testset "ParameterSeed: SI numbers only; US values converted at the call site" begin
        lla = LineLoad(el, [0.0, 0.0, -1000.0])
        ps = ParameterSeed(nodes = [n2 => (ustrip(u"m", 1.0u"inch"), 0.0, ustrip(u"m", 2.0u"ft"))],
                           frames = [el => (; E = ustrip(u"Pa", 1.0e3u"psi"), Iz = ustrip(u"m^4", 1.0u"inch^4"),
                                              A = ustrip(u"m^2", 1.0u"inch^2"))],
                           shells = [shell => iso_seed(shell.section; dt = ustrip(u"m", 1.0u"mm"))],
                           loads = [lla => (0.0, 0.0, ustrip(u"N/m", 1.0e3u"lbf/ft"))])
        @test ps.nodes[1][2][1] ≈ inch rtol = rtol
        @test ps.nodes[1][2][3] ≈ 2 * ft rtol = rtol
        @test ps.frames[1][2][1] ≈ ksi rtol = rtol
        @test ps.frames[1][2][3] ≈ inch^2 rtol = rtol
        @test ps.frames[1][2][4] ≈ inch^4 rtol = rtol
        # Shell seeds are tangents of the section fields (16 Dec 2026): dm = ρ·dt.
        @test ps._shells[1][2].m ≈ 2400.0 * 1e-3 rtol = 1e-14
        @test ps.loads[1][2][3] ≈ kip / ft rtol = rtol
    end

    @testset "keywords and seeds take SI numbers only: a Quantity is refused" begin
        @test_throws ArgumentError Element(n1, n2, el.section; eccentricity = (0.0, 0.0, 1.0u"m", 0.0))
        @test_throws ArgumentError Element(n1, n2, el.section; eccentricity = (0.0, 0.0, 1.0u"s", 0.0))
        @test_throws TypeError Spring(n2; kz = 1.0e6u"N/m")
        @test Spring(n2; kz = 1.0e6).stiffness == (0.0, 0.0, 1.0e6, 0.0, 0.0, 0.0)
        @test_throws ArgumentError ParameterSeed(frames = [el => (; E = 1.0u"Pa")])
        @test_throws ArgumentError ParameterSeed(frames = [el => (; E = 1.0u"m")])
        @test_throws ArgumentError ParameterSeed(nodes = [n2 => (1.0u"m", 0.0u"m", 0.0u"m")])
        @test_throws ArgumentError ParameterSeed(shells = [shell => (; m = 1.0u"kg/m^2")])
        @test_throws ArgumentError ParameterSeed(shells = [shell => (; A = Matrix(shell.section.A) .* u"N/m")])
        @test_throws ArgumentError ParameterSeed(loads = [LineLoad(el, [0.0, 0.0, -1.0]) => [0.0, 0.0, 1.0]u"N/m"])
        @test_throws TypeError Section(; A = 1, E = 1, G = 1, Iz = 1, Iy = 1, J = 1, ρ = 7850.0,
                                       Ay = 3000.0u"mm^2", Az = 3000.0u"mm^2")
    end

    @testset "keywords: a Quantity mixed with plain numbers is refused" begin
        @test_throws ArgumentError ShellSection(; t = 0.15u"m", E = 30e9, ν = 0.2, ρ = 0.0)   # SI numbers only
    end

    @testset "shell meshing: keywords and increments take SI numbers only" begin
        sec = ShellSection(; t = 0.2, E = 3e10, ν = 0.2, ρ = 0.0)
        corners() = (Node([0.0, 0.0, 0.0], :pinned), Node([6.0, 0.0, 0.0], :pinned),
                     Node([6.0, 4.0, 0.0], :pinned), Node([0.0, 4.0, 0.0], :pinned))

        # mesh-size keywords and sampling increments take SI numbers only: a Quantity is refused
        @test_throws TypeError Shell(collect(corners()), sec; edge_support_type = :pinned, target_edge_length = 0.5u"m")
        @test_throws TypeError Shell(collect(corners()), sec; edge_support_type = :pinned, target_edge_length = 0.5, refinement_edge_length = 0.1u"m")
        @test_throws TypeError Shell(collect(corners()), 4, sec; edge_support_type = :pinned, refinement_radius = 1.0u"m")
        fm = Model([n1, n2], [el], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])])
        @test_throws MethodError Asap.displacements(fm, 0.5u"m")
        @test_throws MethodError ElementInternalForces(fm, 0.5u"m")
    end
end
