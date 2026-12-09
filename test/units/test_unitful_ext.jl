# =============================================================================
# AsapUnitfulExt: the Quantity constructors of sections and materials (A-7 step 1),
# nodes (A-7 step 2), elements, loads, springs, shells and seeds (A-7 step 3), and
# shell meshing (A-7 step 4)
# =============================================================================
# Each Quantity method converts to SI Float64 once. US inputs are checked against
# hand SI values from the exact definitions below; a wrong dimension and a mixed
# Quantity/plain call must throw.

@testset "AsapUnitfulExt" begin
    @test Base.get_extension(Asap, :AsapUnitfulExt) !== nothing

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

    @testset "Section, US units" begin
        s = Section(10.0u"inch^2", 29000.0e3u"psi", 11200.0e3u"psi", 100.0u"inch^4",
                    50.0u"inch^4", 2.0u"inch^4", 490.0u"lb/ft^3";
                    Ay = 5.0u"inch^2", Az = 3.0u"inch^2")
        @test s.A ≈ 10 * inch^2 rtol = rtol
        @test s.E ≈ 29000 * ksi rtol = rtol
        @test s.G ≈ 11200 * ksi rtol = rtol
        @test s.Ix ≈ 100 * inch^4 rtol = rtol
        @test s.Iy ≈ 50 * inch^4 rtol = rtol
        @test s.J ≈ 2 * inch^4 rtol = rtol
        @test s.ρ ≈ 490 * pcf rtol = rtol
        @test s.Ay ≈ 5 * inch^2 rtol = rtol
        @test s.Az ≈ 3 * inch^2 rtol = rtol
        # The shear areas default to Inf (shear-rigid).
        q = Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0u"kg/m^3"; Ay = 3000.0u"mm^2")
        @test q.Ay ≈ 0.003 rtol = rtol
        @test q.Az == Inf && q.ρ == 7850.0
        # The density has no default (audit model S4): a default of 1 kg/m³ made
        # GravityLoad and modal mass ~7850x too small without an error.
        @test_throws MethodError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4")
        @test_throws MethodError Section(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        @test_throws MethodError TrussSection(1u"m^2", 1u"Pa")
        @test_throws MethodError TrussSection(1.0, 1.0)
    end

    @testset "Material, Section(mat, …), TrussSection, ShellSection" begin
        m = Asap.Material(29000.0e3u"psi", 11200.0e3u"psi", 490.0u"lb/ft^3", 0.3)
        @test m.E ≈ 29000 * ksi rtol = rtol
        @test m.G ≈ 11200 * ksi rtol = rtol
        @test m.ρ ≈ 490 * pcf rtol = rtol
        @test m.ν == 0.3

        sm = Section(m, 10.0u"inch^2", 100.0u"inch^4", 50.0u"inch^4", 2.0u"inch^4";
                     Ay = 5.0u"inch^2")
        @test sm.A ≈ 10 * inch^2 rtol = rtol
        @test sm.Ix ≈ 100 * inch^4 rtol = rtol
        @test sm.Ay ≈ 5 * inch^2 rtol = rtol
        @test (sm.E, sm.G, sm.ρ) == (m.E, m.G, m.ρ)

        t = TrussSection(2.0u"inch^2", 29000.0e3u"psi", 490.0u"lb/ft^3")
        @test t.A ≈ 2 * inch^2 rtol = rtol
        @test t.E ≈ 29000 * ksi rtol = rtol
        @test t.ρ ≈ 490 * pcf rtol = rtol
        tm = TrussSection(m, 2.0u"inch^2")
        @test tm.A ≈ 2 * inch^2 rtol = rtol
        @test (tm.E, tm.ρ) == (m.E, m.ρ)

        sh = ShellSection(6.0u"inch", 4.0e3u"psi", 0.2; ρ = 150.0u"lb/ft^3")
        @test sh.thickness ≈ 6 * inch rtol = rtol
        @test sh.E ≈ 4 * ksi rtol = rtol
        @test sh.ρ ≈ 150 * pcf rtol = rtol
        shm = ShellSection(6.0u"inch", ShellMaterial(4.0e3u"psi", 0.2; ρ = 0.0u"kg/m^3"))
        @test shm.thickness ≈ 6 * inch rtol = rtol
    end

    @testset "Node, TrussNode: position in m" begin
        n = Node([12.5u"ft", 30.0u"inch", 4.0u"m"], :zfixed, :a)
        @test n.position isa NTuple{3, Float64}
        @test n.position[1] ≈ 12.5 * ft rtol = rtol
        @test n.position[2] ≈ 30 * inch rtol = rtol
        @test n.position[3] == 4.0
        @test n.dof == [true, true, false, true, true, true] && n.id == :a
        # integer inputs convert as exact Rationals and round once: 10 ft = 3.048 m,
        # 7 in = 0.1778 m exactly (the Float64 product 7 * 0.0254 is 1 ulp below)
        nd = Node([10u"ft", 7u"inch", 250u"mm"], [false, false, false, true, true, true])
        @test nd.position == (3.048, 0.1778, 0.25)
        @test nd.dof == [false, false, false, true, true, true]
        t = TrussNode([3.0u"ft", -2.0u"ft", 1.5u"inch"], :pinned)
        @test t.position[1] ≈ 3 * ft rtol = rtol
        @test t.position[2] ≈ -2 * ft rtol = rtol
        @test t.position[3] ≈ 1.5 * inch rtol = rtol
        @test t.dof == [false, false, false]
        tb = TrussNode([1.0u"m", 2.0u"m", 3.0u"m"], [true, false, true], :t)
        @test tb.position == (1.0, 2.0, 3.0) && tb.dof == [true, false, true] && tb.id == :t
        # the plain-Real core constructor agrees with the SI Quantity one
        @test Node([3.81, 0.762, 4.0], :zfixed).position == Node([3.81u"m", 0.762u"m", 4.0u"m"], :zfixed).position
    end

    # A-7 step 3 fixtures: a frame element and a shell, built from plain SI values.
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([4.0, 0.0, 0.0], :free)
    n3 = Node([0.0, 3.0, 0.0], :free)
    el = Element(n1, n2, Section(0.01, 2e11, 8e10, 1e-4, 1e-4, 2e-4, 7850.0))
    shell = ShellTri3((n1, n2, n3), 0.2, 3e10, 0.2; ρ = 2400.0)

    @testset "Loads, US units" begin
        f = NodeForce(n2, [2.0e3u"lbf", -3.0u"kN", 500.0u"lbf"])
        @test f.value isa Vector{Float64}
        @test f.value[1] ≈ 2 * kip rtol = rtol
        @test f.value[2] == -3000.0
        @test f.value[3] ≈ 500 * lbf rtol = rtol
        @test NodeForce([n1, n2], 2, [1.0u"kN", 0.0u"N", 0.0u"N"]).value == [1000.0, 0.0, 0.0]
        mo = NodeMoment(n2, [1.0e3u"lbf*ft", 0.0u"N*m", -2.0u"kN*m"])
        @test mo.value[1] ≈ kip * ft rtol = rtol
        @test mo.value[3] == -2000.0
        ll = LineLoad(el, [0.0u"N/m", 1.0e3u"lbf/ft", -2.0u"kN/m"])
        @test ll.value isa Vector{Float64}
        @test ll.value[2] ≈ kip / ft rtol = rtol
        @test ll.value[3] == -2000.0
        pl = PointLoad(el, 0.25, [0.0u"N", 0.0u"N", -5.0e3u"lbf"])
        @test pl.value[3] ≈ -5 * kip rtol = rtol
        @test pl.position == 0.25
        g = GravityLoad(el, 32.174u"ft/s^2")
        @test g.factor isa Float64
        @test g.factor ≈ 32.174 * ft rtol = rtol
        @test GravityLoad(el, 9.80665u"m/s^2").factor == 9.80665
        t = TributaryLoad(el, [0.0, 1.0], [3.0u"ft", 4.5u"ft"], 50.0u"lbf/ft^2")
        @test t.widths isa Vector{Float64} && t.pressure isa Float64
        @test t.widths[1] ≈ 3 * ft rtol = rtol
        @test t.widths[2] ≈ 4.5 * ft rtol = rtol
        @test t.pressure ≈ 50 * psf rtol = rtol
        @test t.direction == (0.0, 0.0, -1.0)
        a = AreaLoad([shell], 100.0u"lbf/ft^2")
        @test a.pressure isa Float64
        @test a.pressure ≈ 100 * psf rtol = rtol
        @test AreaLoad(shell, 2.5u"kPa").pressure == 2500.0
        av = AreaLoad([shell], [0.0, 0.0, -100.0]u"lbf/ft^2")
        @test av.pressure ≈ 100 * psf rtol = rtol
        @test av.direction == (0.0, 0.0, -1.0)
        sw = SelfWeight([shell]; g = ustrip(u"m/s^2", 32.174u"ft/s^2"))
        @test sw._selfweight_g ≈ 32.174 * ft rtol = rtol
        @test Asap._shell_pressure(sw, shell) ≈ 2400.0 * 0.2 * 32.174 * ft rtol = rtol
        @test SelfWeight([shell])._selfweight_g == SelfWeight([shell]; g = 9.80665)._selfweight_g   # m/s²
        # the plain-Real core constructors agree with the SI Quantity ones
        @test LineLoad(el, [0.0, 0.0, -2000.0]).value == LineLoad(el, [0.0, 0.0, -2.0]u"kN/m").value
        @test TributaryLoad(el, [0.0, 1.0], [1.5, 2.0], 5000.0).widths ==
              TributaryLoad(el, [0.0, 1.0], [1.5u"m", 2.0u"m"], 5.0u"kPa").widths
    end

    @testset "Element eccentricity (SI), Spring, ShellTri3, ShellMaterial" begin
        e = Element(n1, n2, el.section; eccentricity = (ustrip(u"m", 2.0u"inch"), 0.0, ustrip(u"m", 1.0u"ft"), 0.05))
        @test e.eccentricity[1] ≈ 2 * inch rtol = rtol
        @test e.eccentricity[3] ≈ ft rtol = rtol
        @test e.eccentricity[2] == 0.0 && e.eccentricity[4] == 0.05
        s = Spring(n2, 100.0e3u"lbf/ft")
        @test s.stiffness[1:3] ≈ fill(100 * kip / ft, 3) rtol = rtol
        @test s.stiffness[4:6] == zeros(3)
        s6 = Spring(n2, [1.0u"kN/m", 2.0u"kN/m", 3.0u"kN/m", 50.0e3u"lbf*ft/rad", 0.0u"N*m/rad", 1.0u"kN*m/rad"])
        @test s6.stiffness[1:3] == [1000.0, 2000.0, 3000.0]
        @test s6.stiffness[4] ≈ 50 * kip * ft rtol = rtol
        @test s6.stiffness[6] == 1000.0
        sh = ShellTri3((n1, n2, n3), 6.0u"inch", 4.0e3u"psi", 0.2; ρ = 2400.0)
        @test sh.thickness ≈ 6 * inch rtol = rtol
        @test sh.E ≈ 4 * ksi rtol = rtol
        m = ShellMaterial(4.0e3u"psi", 0.2; ρ = 150.0u"lb/ft^3", name = :c)
        @test m.E ≈ 4 * ksi rtol = rtol
        @test m.ρ ≈ 150 * pcf rtol = rtol
        @test m.ν == 0.2 && m.name == :c
        # Shell density is required (A-51(b)): omitting ρ throws, plain and Quantity.
        @test_throws UndefKeywordError ShellMaterial(3e10, 0.2)
        @test_throws UndefKeywordError ShellMaterial(30u"GPa", 0.2)
        @test_throws UndefKeywordError ShellSection(0.2, 3e10, 0.2)
        @test_throws UndefKeywordError ShellSection(0.2u"m", 30u"GPa", 0.2)
        @test_throws UndefKeywordError ShellTri3((n1, n2, n3), 0.2, 3e10, 0.2)
        @test_throws UndefKeywordError ShellTri3((n1, n2, n3), 0.2u"m", 30u"GPa", 0.2)
        @test_throws UndefKeywordError Asap.Ply("p", 1.4e11, 1e10, 5e9, 0.3, 0.001, 0.0)
        @test_throws UndefKeywordError Asap.isotropic_ply("p", 2e11, 0.3, 0.01)
        shm = ShellTri3((n1, n2, n3), 6.0u"inch", m)
        @test shm.thickness ≈ 6 * inch rtol = rtol
        @test shm.E == m.E
        @test ShellTri3((n1, n2, n3), 0.15u"m", Asap.Material(2e11, 8e10, 7850.0, 0.3)).thickness == 0.15
    end

    @testset "ParameterSeed: SI numbers only; US values converted at the call site" begin
        lla = LineLoad(el, [0.0, 0.0, -1000.0])
        ps = ParameterSeed(nodes = [n2 => (ustrip(u"m", 1.0u"inch"), 0.0, ustrip(u"m", 2.0u"ft"))],
                           frames = [el => (; E = ustrip(u"Pa", 1.0e3u"psi"), Ix = ustrip(u"m^4", 1.0u"inch^4"),
                                              A = ustrip(u"m^2", 1.0u"inch^2"))],
                           shells = [shell => (; thickness = ustrip(u"m", 1.0u"mm"), E = ustrip(u"Pa", 1.0u"GPa"))],
                           loads = [lla => (0.0, 0.0, ustrip(u"N/m", 1.0e3u"lbf/ft"))])
        @test ps.nodes[1][2][1] ≈ inch rtol = rtol
        @test ps.nodes[1][2][3] ≈ 2 * ft rtol = rtol
        @test ps.frames[1][2][1] ≈ ksi rtol = rtol
        @test ps.frames[1][2][3] ≈ inch^2 rtol = rtol
        @test ps.frames[1][2][4] ≈ inch^4 rtol = rtol
        @test ps.shells[1][2] == (0.001, 1e9)
        @test ps.loads[1][2][3] ≈ kip / ft rtol = rtol
    end

    @testset "keywords and seeds take SI numbers only: a Quantity is refused" begin
        @test_throws ArgumentError SelfWeight([shell]; g = 9.80665u"m/s^2")
        @test_throws ArgumentError SelfWeight([shell]; g = 9.81u"m")
        @test_throws ArgumentError Element(n1, n2, el.section; eccentricity = (0.0, 0.0, 1.0u"m", 0.0))
        @test_throws ArgumentError Element(n1, n2, el.section; eccentricity = (0.0, 0.0, 1.0u"s", 0.0))
        @test_throws ArgumentError Asap.orient_up_eccentricity((0.0u"m", 0.0u"m", 0.1u"m", 0.0u"m"), n1, n2)
        @test_throws MethodError Spring(n2; kz = 1.0e6u"N/m")   # no keyword constructor
        @test_throws MethodError Spring(n2; kz = 1.0e6)
        @test_throws ArgumentError ParameterSeed(frames = [el => (; E = 1.0u"Pa")])
        @test_throws ArgumentError ParameterSeed(frames = [el => (; E = 1.0u"m")])
        @test_throws ArgumentError ParameterSeed(nodes = [n2 => (1.0u"m", 0.0u"m", 0.0u"m")])
        @test_throws ArgumentError ParameterSeed(shells = [shell => (; thickness = 1.0u"mm")])
        @test_throws ArgumentError ParameterSeed(loads = [GravityLoad(el, 9.81) => 1.0u"m/s^2"])
        # Section shear areas are keywords of the Quantity method, Quantities there only.
        @test_throws TypeError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0u"kg/m^3"; Ay = 0.003)
    end

    @testset "wrong dimension throws" begin
        @test_throws Unitful.DimensionError Section(1u"m^2", 1e3u"lbf", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0u"kg/m^3")
        @test_throws Unitful.DimensionError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4",
                                                    77u"kN/m^3")
        @test_throws Unitful.DimensionError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0u"kg/m^3";
                                                    Ay = 1u"m")
        @test_throws Unitful.DimensionError TrussSection(1u"m^2", 1u"Pa", 490u"lbf/ft^3")
        @test_throws Unitful.DimensionError Asap.Material(200u"GPa", 77u"GPa", 77u"kN/m^3", 0.3)
        @test_throws Unitful.DimensionError ShellSection(0.2u"m", 30u"GPa", 0.2; ρ = 24u"kN/m^3")
        @test_throws Unitful.DimensionError Node([1.0u"m", 2.0u"s", 0.0u"m"], :free)
        @test_throws Unitful.DimensionError TrussNode([1.0u"m^2", 2.0u"m", 0.0u"m"], :pinned)
        # a plain number promoted into a Quantity vector is dimensionless, not a length
        @test_throws Unitful.DimensionError Node([1.0u"ft", 2.0, 3.0], :free)
        # A-7 step 3
        @test_throws Unitful.DimensionError NodeForce(n2, [1.0u"m", 0.0u"m", 0.0u"m"])
        @test_throws Unitful.DimensionError NodeMoment(n2, [1.0u"N", 0.0u"N", 0.0u"N"])
        @test_throws Unitful.DimensionError LineLoad(el, [0.0u"N", 0.0u"N", 1.0u"N"])
        @test_throws Unitful.DimensionError PointLoad(el, 0.5, [0.0u"N/m", 0.0u"N/m", 1.0u"N/m"])
        @test_throws Unitful.DimensionError GravityLoad(el, 9.81u"m")
        @test_throws Unitful.DimensionError TributaryLoad(el, [0.0, 1.0], [1.0u"m", 1.0u"m"], 5.0u"kN/m")
        @test_throws Unitful.DimensionError TributaryLoad(el, [0.0, 1.0], [1.0u"m^2", 1.0u"m^2"], 5.0u"kPa")
        @test_throws Unitful.DimensionError AreaLoad([shell], 5.0u"kN/m")
        @test_throws Unitful.DimensionError AreaLoad([shell], [0.0, 0.0, -5.0]u"kN")
        @test_throws Unitful.DimensionError Spring(n2, 1.0u"kN")
        @test_throws Unitful.DimensionError ShellTri3((n1, n2, n3), 0.2u"m^2", 30u"GPa", 0.2; ρ = 0.0)
        @test_throws Unitful.DimensionError ShellMaterial(30u"GPa", 0.2; ρ = 24u"kN/m^3")
    end

    @testset "mixed Quantity and plain arguments throw" begin
        @test_throws MethodError Section(1.0, 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0u"kg/m^3")
        @test_throws MethodError Section(1u"m^2", 2e11, 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0u"kg/m^3")
        @test_throws MethodError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0)
        @test_throws MethodError TrussSection(1u"m^2", 2e11, 7850.0u"kg/m^3")
        @test_throws MethodError Asap.Material(200e9, 77u"GPa", 7850u"kg/m^3", 0.3)
        @test_throws MethodError ShellSection(0.15, 30u"GPa", 0.2; ρ = 0.0u"kg/m^3")
        @test_throws MethodError Node(Any[1.0u"m", 2.0, 3.0], :free)
        @test_throws MethodError TrussNode(Any[1.0, 2.0u"m", 3.0], [true, true, false])
        # A-7 step 3
        @test_throws MethodError NodeForce(n2, Any[1.0u"kN", 0.0, 0.0])
        @test_throws MethodError LineLoad(el, Any[0.0, 0.0, -1.0u"kN/m"])
        @test_throws MethodError TributaryLoad(el, [0.0, 1.0], [1.0u"m", 1.0u"m"], 5000.0)
        @test_throws MethodError TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 5.0u"kPa")
        @test_throws MethodError AreaLoad([shell], Any[0.0, 0.0, -5.0u"kPa"])
        @test_throws MethodError Spring(n2, Any[1.0u"kN/m", 0.0, 0.0])
        @test_throws MethodError ShellTri3((n1, n2, n3), 0.2, 30u"GPa", 0.2; ρ = 0.0)
        @test_throws MethodError ShellTri3((n1, n2, n3), 0.2u"m", 3e10, 0.2; ρ = 0.0)
        @test_throws TypeError ShellMaterial(30e9, 0.2; ρ = 2400u"kg/m^3")   # keyword ρ::Real
    end

    @testset "shell meshing (A-7 step 4): positional lengths in m, keywords SI only" begin
        sec = ShellSection(0.2, 3e10, 0.2; ρ = 0.0)
        # ShellPatch from center + dimensions
        p = ShellPatch(10.0u"ft", 5.0u"ft", 18.0u"inch", 24.0u"inch", sec; id = :col)
        q = ShellPatch(10 * ft, 5 * ft, 18 * inch, 24 * inch, sec; id = :col)
        @test all(isapprox.(collect(Iterators.flatten(p.vertices)),
                            collect(Iterators.flatten(q.vertices)); rtol = rtol))
        @test p.center[1] ≈ 10 * ft rtol = rtol
        @test p.center[2] ≈ 5 * ft rtol = rtol
        @test p.vertices[3][1] - p.vertices[1][1] ≈ 18 * inch rtol = rtol
        @test p.vertices[3][2] - p.vertices[1][2] ≈ 24 * inch rtol = rtol
        @test p.id == :col
        # Shell from raw points: Quantity coordinates are read in m
        tris = [(1, 2, 3), (2, 4, 3)]
        pts_m = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1.0, 0.2), (1.5, 1.0, 0.2)]
        pts_mm = [(1000 * a * u"mm", 1000 * b * u"mm", 1000 * c * u"mm") for (a, b, c) in pts_m]
        pts_ft = [[a / ft * u"ft", b / ft * u"ft", c / ft * u"ft"] for (a, b, c) in pts_m]
        s_m = Shell(pts_m, tris, sec, [1, 2])
        for s_q in (Shell(pts_mm, tris, sec, [1, 2]), Shell(pts_ft, tris, sec, [1, 2]),
                    Shell(permutedims(reduce(hcat, pts_ft)), tris, sec, [1, 2]))
            @test length(s_q) == 2
            for (a, b) in zip(s_q, s_m), k in 1:3
                @test collect(a.nodes[k].position) ≈ collect(b.nodes[k].position) rtol = rtol
            end
        end
        @test Shell(pts_mm, tris, sec)[1].nodes[1].dof[1:3] == [false, false, false]   # z≈0 pinned
        # Vault rise: a Unitful length is read in m
        corners() = (Node([0.0, 0.0, 0.0], :pinned), Node([6.0, 0.0, 0.0], :pinned),
                     Node([6.0, 4.0, 0.0], :pinned), Node([0.0, 4.0, 0.0], :pinned))
        v_ft = VaultShell(corners(), sec, (1.0, 0.0), 2.5u"ft"; target_edge_length = 1.0)
        v_m = VaultShell(corners(), sec, (1.0, 0.0), 2.5 * ft; target_edge_length = 1.0)
        @test length(v_ft) == length(v_m)
        @test maximum(n.position[3] for n in get_nodes(v_ft)) ≈
              maximum(n.position[3] for n in get_nodes(v_m)) rtol = rtol
        md_ft = get_vault_mesh_data(collect(corners()), (1.0, 0.0), 30.0u"inch"; target_edge_length = 1.0)
        md_m = get_vault_mesh_data(collect(corners()), (1.0, 0.0), 30 * inch; target_edge_length = 1.0)
        @test md_ft.faces == md_m.faces
        @test all(isapprox(a[3], b[3]; rtol = rtol, atol = 1e-15) for (a, b) in zip(md_ft.vertices, md_m.vertices))

        # wrong dimension throws
        @test_throws Unitful.DimensionError ShellPatch(1u"m", 1u"m", 1u"m^2", 1u"m", sec)
        @test_throws Unitful.DimensionError Shell([(0.0u"m", 0.0u"m", 0.0u"kg"), (1.0u"m", 0.0u"m", 0.0u"m"),
                                                   (0.0u"m", 1.0u"m", 0.0u"m")], [(1, 2, 3)], sec)
        @test_throws Unitful.DimensionError VaultShell(corners(), sec, (1.0, 0.0), 1.0u"s")
        @test_throws Unitful.DimensionError get_vault_mesh_data(collect(corners()), (1.0, 0.0), 1.0u"m^2")
        # mixed Quantity and plain arguments throw
        @test_throws MethodError ShellPatch(1u"m", 1.0, 1u"m", 1u"m", sec)
        @test_throws MethodError Shell([(0.0u"m", 0.0, 0.0), (1.0u"m", 0.0, 0.0), (0.0u"m", 1.0, 0.0)],
                                       [(1, 2, 3)], sec)
        @test_throws MethodError Shell([Any[0.0u"m", 0.0, 0.0], Any[1.0, 0.0, 0.0], Any[0.0, 1.0, 0.0]],
                                       [(1, 2, 3)], sec)
        # mesh-size keywords and sampling increments take SI numbers only: a Quantity is refused
        @test_throws TypeError Shell(collect(corners()), sec; target_edge_length = 0.5u"m")
        @test_throws TypeError Shell(collect(corners()), sec; target_edge_length = 0.5, refinement_edge_length = 0.1u"m")
        @test_throws TypeError Shell(collect(corners()), 4, sec; refinement_radius = 1.0u"m")
        @test_throws TypeError VaultShell(corners(), sec, (1.0, 0.0), 1.0; target_edge_length = 0.5u"m")
        @test_throws TypeError VaultShell(corners(), sec, (1.0, 0.0), 1.0; refinement_edge_length = 0.1u"m")
        @test_throws TypeError get_vault_mesh_data(collect(corners()), (1.0, 0.0), 1.0; target_edge_length = 0.5u"m")
        @test_throws TypeError Shell(pts_m, tris, sec; tol = 1.0u"cm")
        fm = FrameModel([n1, n2], [el], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])])
        @test_throws MethodError Asap.displacements(fm, 0.5u"m")
        @test_throws MethodError ElementInternalForces(fm, 0.5u"m")
    end

    @testset "is_convex_polygon is scale-free (A-23)" begin
        L = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]   # concave
        sq = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        P = Meshes.Point   # AsapMeshesExt
        for s in (1e-6, 1e-3, 1.0, 1e3, 1e6)
            @test !is_convex_polygon([(s * x, s * y) for (x, y) in L])
            @test is_convex_polygon([(s * x, s * y) for (x, y) in sq])
        end
        # Meshes points in μm, mm and ft are read in m; the answer does not depend on the unit
        for u in (u"μm", u"mm", u"ft")
            @test !is_convex_polygon([P(x * u, y * u) for (x, y) in L])
            @test is_convex_polygon([P(x * u, y * u) for (x, y) in sq])
        end
        # collinear midpoints and repeated vertices do not count as turns
        @test is_convex_polygon([(0.0, 0.0), (0.5e-6, 0.0), (1e-6, 0.0), (1e-6, 1e-6), (1e-6, 1e-6), (0.0, 1e-6)])
        # clockwise orientation gives the same answers
        @test is_convex_polygon(reverse(sq))
        @test !is_convex_polygon(reverse(L))
        # threshold: a dent with |sin θ| = 4δ/(1 + 4δ²) at the bottom midpoint of a unit
        # square; |sin θ| ≈ 1e-9 counts as a turn, ≈ 1e-11 does not (tolerance 1e-10), at any scale
        dent(δ, s) = [(0.0, 0.0), (0.5s, δ * s), (s, 0.0), (s, s), (0.0, s)]
        for s in (1e-3, 1.0, 1e3)
            @test !is_convex_polygon(dent(0.25e-9, s))
            @test is_convex_polygon(dent(0.25e-11, s))
            @test !is_convex_polygon(reverse(dent(0.25e-9, s)))
            @test is_convex_polygon(reverse(dent(0.25e-11, s)))
        end
        # plain coordinates are SI numbers: Quantity tuples and vectors are refused, not stripped
        @test_throws ArgumentError is_convex_polygon([(x * u"ft", y * u"ft") for (x, y) in sq])
        @test_throws ArgumentError is_convex_polygon([[x * u"m", y * u"m"] for (x, y) in sq])
        @test_throws ArgumentError is_convex_polygon([(; x = x * u"m", y = y * u"m") for (x, y) in sq])
        @test_throws ArgumentError Asap._plain_loop([(x * u"m", y * u"m") for (x, y) in sq], "floor boundary")
        @test Asap._plain_loop([(0, 0), (1, 0), (1, 1)], "floor boundary") == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
    end
end
