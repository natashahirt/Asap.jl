# =============================================================================
# AsapUnitfulExt: the Quantity constructors of sections and materials (A-7 step 1)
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
    rtol = 1e-14

    @testset "Section, US units" begin
        s = Section(10.0u"inch^2", 29000.0u"ksi", 11200.0u"ksi", 100.0u"inch^4",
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
        # A plain shear area is in m² (pre-A-7 behaviour); the defaults are Inf and 1 kg/m³.
        q = Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4"; Ay = 0.003)
        @test q.Ay == 0.003 && q.Az == Inf && q.ρ == 1.0
    end

    @testset "Material, Section(mat, …), TrussSection, ShellSection" begin
        m = Asap.Material(29000.0u"ksi", 11200.0u"ksi", 490.0u"lb/ft^3", 0.3)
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

        t = TrussSection(2.0u"inch^2", 29000.0u"ksi", 490.0u"lb/ft^3")
        @test t.A ≈ 2 * inch^2 rtol = rtol
        @test t.E ≈ 29000 * ksi rtol = rtol
        @test t.ρ ≈ 490 * pcf rtol = rtol
        tm = TrussSection(m, 2.0u"inch^2")
        @test tm.A ≈ 2 * inch^2 rtol = rtol
        @test (tm.E, tm.ρ) == (m.E, m.ρ)

        sh = ShellSection(6.0u"inch", 4.0u"ksi", 0.2; ρ = 150.0u"lb/ft^3")
        @test sh.thickness ≈ 6 * inch rtol = rtol
        @test sh.E ≈ 4 * ksi rtol = rtol
        @test sh.ρ ≈ 150 * pcf rtol = rtol
        shm = ShellSection(6.0u"inch", ShellMaterial(E = 4.0u"ksi", ν = 0.2))
        @test shm.thickness ≈ 6 * inch rtol = rtol
    end

    @testset "wrong dimension throws" begin
        @test_throws Unitful.DimensionError Section(1u"m^2", 1u"kip", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4")
        @test_throws Unitful.DimensionError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4",
                                                    77u"kN/m^3")
        @test_throws Unitful.DimensionError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4";
                                                    Ay = 1u"m")
        @test_throws Unitful.DimensionError TrussSection(1u"m^2", 1u"Pa", 490u"lbf/ft^3")
        @test_throws Unitful.DimensionError Asap.Material(200u"GPa", 77u"GPa", 77u"kN/m^3", 0.3)
        @test_throws Unitful.DimensionError ShellSection(0.2u"m", 30u"GPa", 0.2; ρ = 24u"kN/m^3")
    end

    @testset "mixed Quantity and plain arguments throw" begin
        @test_throws MethodError Section(1.0, 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4")
        @test_throws MethodError Section(1u"m^2", 2e11, 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4")
        @test_throws MethodError Section(1u"m^2", 1u"Pa", 1u"Pa", 1u"m^4", 1u"m^4", 1u"m^4", 7850.0)
        @test_throws MethodError TrussSection(1u"m^2", 2e11)
        @test_throws MethodError Asap.Material(200e9, 77u"GPa", 7850u"kg/m^3", 0.3)
        @test_throws MethodError ShellSection(0.15, 30u"GPa", 0.2)
    end
end
