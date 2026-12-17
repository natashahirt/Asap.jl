# ShellSection ply-stack constructor against published worked examples (register A-494).
#
# Sources (corpus; PDF page = book page + 8 for Nettles, + 15 for Vinson & Sierakowski):
#   NETTLES  = research-nettles-1994-nasa-rp-1351, A. J. Nettles, "Basic Mechanics of
#              Laminated Composite Plates", NASA RP-1351 (1994), US units (psi, in., lb).
#   VINSON   = textbook-vinson-sierakowski-composites-2e, Vinson & Sierakowski, "The
#              Behavior of Structures Composed of Composite Materials", 2nd ed.
# Every number below was read from the page render, not from the OCR text. The book's
# inputs are converted once to SI with named units; expected values are converted the same way.
#
# Stack order. Asap lists plies bottom to top (the first ply starts at z = −h/2, z up).
# Nettles' (0/+45)_T has its 0° ply at z̄ = +0.0025 in. (E2.1, E7.2: B11 = +170 lb needs
# the stiffer 0° ply at positive z), so the Asap list is [+45, 0].
#
# Printing precision. Each published value carries its last printed digit `res` (in the
# book's units); a comparison passes when |Asap − published| ≤ res/2 + RTOL_NU21·|published|.
# RTOL_NU21 is not a loosened tolerance: the book gives E1, E2, ν12 AND ν21 = 0.02, but
# E2·ν12/E1 = 0.019505 (ν21 is printed rounded). Nettles' Q (E1.1) is built with ν21 = 0.02;
# Asap, taking E1, E2, ν12, derives ν21 = 0.019505. That shifts Q11, Q22, Q12 by 1.1e-4,
# 1.5e-4, 1.5e-4 (relative); the first testset states this, and the tight rotation test
# feeds the printed Q to the rotation so it has no ν21 effect. The largest measured
# relative difference on a quantity printed to ≥ 5 digits (Q̄, A) is 1.8e-4; 3e-4 covers it
# and nothing more. D and B are printed to 2-4 digits, so their windows are set by `res`.

using Test
using Asap
using LinearAlgebra
using Unitful

const _NT_RTOL_NU21 = 3e-4

# ---- unit conversion, once, with named units ----------------------------------------
_nt_Pa(x_psi) = ustrip(u"Pa", x_psi * u"psi")
_nt_m(x_in) = ustrip(u"m", x_in * u"inch")
_nt_Npm(x_lbf_per_in) = ustrip(u"N/m", x_lbf_per_in * u"lbf/inch")       # A, N resultants
_nt_N(x_lbf) = ustrip(u"N", x_lbf * u"lbf")                              # B
_nt_Nm(x_inlbf) = ustrip(u"N*m", x_inlbf * u"lbf*inch")                  # D, D*
_nt_mPerN(x_inperlbf) = ustrip(u"m/N", x_inperlbf * u"inch/lbf")         # A*  (1e-6 in/lb)
_nt_perN(x) = ustrip(u"1/N", x * u"1/lbf")                               # (unused unit helper kept out)

# AS4/3501-6 (Nettles Ex. 1, PDF p. 39; repeated Ex. 7, PDF p. 71): E1, E2, G12 in psi.
const _NT_E1, _NT_E2, _NT_G12, _NT_ν12, _NT_t = 20_010_000.0, 1_301_000.0, 1_001_000.0, 0.3, 0.005

_nt_ply(θdeg) = (; t = _nt_m(_NT_t), E1 = _nt_Pa(_NT_E1), E2 = _nt_Pa(_NT_E2),
                 G12 = _nt_Pa(_NT_G12), ν12 = _NT_ν12, θ = deg2rad(θdeg), ρ = 0.0)

"""Check every entry of `got` against `pub` (both in the same unit) with print resolution
`res` and the ν21 allowance; returns the largest |got − pub|/(res/2 + rtol·|pub|) so a
report can show how much margin there is (≤ 1 passes)."""
function _nt_ratio(got, pub, res; rtol = _NT_RTOL_NU21)
    return maximum(abs.(got .- pub) ./ (res / 2 .+ rtol .* abs.(pub)))
end

# Symmetric 3×3 from the six printed entries (11 12 22 16 26 66).
_nt_sym(a11, a12, a22, a16, a26, a66) = [a11 a12 a16; a12 a22 a26; a16 a26 a66]

@testset "ShellSection vs Nettles NASA RP-1351" begin

    @testset "Ex. 1 (PDF pp. 39-41): Q̄ of the 0° and +45° AS4/3501-6 plies" begin
        # Printed Q (E1.1, p. 39), the Q̄ of E1.2 (p. 40, 0°) and E1.3 (p. 40, +45°), psi.
        Q_pub = _nt_sym(20_130_785, 392_656, 1_308_853, 0, 0, 1_001_000)
        Qb0_pub = _nt_sym(20_130_785, 392_656, 1_308_853, 0, 0, 1_001_000)           # E1.2
        Qb45_pub = _nt_sym(6_557_237, 4_555_238, 6_557_237, 4_705_483, 4_705_483, 5_163_582)  # E1.3

        # (a) Tight: the rotation alone, from the printed Q. No ν21 effect; the book's
        #     integers are printed to the unit. Q̄11 = Q̄22 of the +45° ply is exactly
        #     6,557,237.5 (Q11 + 2(Q12 + 2Q66) + Q22)/4 from the printed Q, and the book prints
        #     6,557,237 (truncated, not rounded), so the window is ±1 psi (res = 2 psi).
        m, n = cosd(45), sind(45)
        Qb45 = Asap._rotate_plane_stiffness(Matrix(_nt_Pa.(Q_pub)), m, n)
        @test _nt_ratio(Qb45, _nt_Pa.(Qb45_pub), _nt_Pa(2.0); rtol = 0.0) <= 1.0
        Qb0 = Asap._rotate_plane_stiffness(Matrix(_nt_Pa.(Q_pub)), 1.0, 0.0)
        @test _nt_ratio(Qb0, _nt_Pa.(Qb0_pub), _nt_Pa(2.0); rtol = 0.0) <= 1.0

        # (b) The constructor's own Q̄ from E1, E2, G12, ν12 (ν21 derived, see header).
        for (θ, pub) in ((0.0, Qb0_pub), (45.0, Qb45_pub))
            p = Asap._check_ply(_nt_ply(θ), 1)
            Qb = Asap._ply_Qbar(p)
            @test _nt_ratio(Qb, _nt_Pa.(pub), _nt_Pa(1.0)) <= 1.0
        end
        # Angle convention: +45° gives positive Q̄16 = Q̄26 (E1.3); −45° flips only those.
        p45 = Asap._check_ply(_nt_ply(45.0), 1); pm45 = Asap._check_ply(_nt_ply(-45.0), 1)
        @test Asap._ply_Qbar(p45)[1, 3] > 0
        @test Asap._ply_Qbar(pm45)[1, 3] ≈ -Asap._ply_Qbar(p45)[1, 3]
    end

    @testset "Ex. 1 (PDF p. 41): A of the [0/+45]s laminate, E1.4" begin
        s = ShellSection([_nt_ply(0.0), _nt_ply(45.0), _nt_ply(45.0), _nt_ply(0.0)])
        A_pub = _nt_sym(266_880, 49_479, 78_661, 47_055, 47_055, 61_646)   # lb/in
        @test _nt_ratio(Matrix(s.A), _nt_Npm.(A_pub), _nt_Npm(1.0)) <= 1.0
        @test all(abs.(s.B) .<= 1e-9 * maximum(abs.(s.A)))                  # symmetric: B = 0
        @test s.t ≈ _nt_m(0.02)
    end

    @testset "Ex. 3 (PDF pp. 54-56): D and A⁻¹ of [0/+45]s, E3.2" begin
        s = ShellSection([_nt_ply(0.0), _nt_ply(45.0), _nt_ply(45.0), _nt_ply(0.0)])
        # D printed p. 54-56 (in-lb): D11 12.3, D12 0.609, D22 1.31, D16 0.392, D26 0.392, D66 1.014.
        D_pub = _nt_sym(12.3, 0.609, 1.31, 0.392, 0.392, 1.014)
        res = [0.1 0.001 0.01; 0.001 0.01 0.001; 0.001 0.001 0.001]         # last printed digit
        @test maximum(abs.(Matrix(s.D) .- _nt_Nm.(D_pub)) ./ (_nt_Nm.(res) ./ 2 .+ _NT_RTOL_NU21 .* abs.(_nt_Nm.(D_pub)))) <= 1.0
        # A' = A⁻¹ printed p. 56 (E3.2), ×1e-6 in/lb: 4.41 −1.4 −2.3 / 23.8 −17.1 / 31.05.
        Ainv_pub = _nt_sym(4.41, -1.4, 23.8, -2.3, -17.1, 31.05) .* 1e-6
        res_inv = [0.01 0.1 0.1; 0.1 0.1 0.1; 0.1 0.1 0.01] .* 1e-6
        Ainv = inv(Matrix(s.A))
        @test maximum(abs.(Ainv .- _nt_mPerN.(Ainv_pub)) ./ (_nt_mPerN.(res_inv) ./ 2 .+ _NT_RTOL_NU21 .* abs.(_nt_mPerN.(Ainv_pub)))) <= 1.0
    end

    @testset "Ex. 2 / Ex. 7 (PDF pp. 46-47, 71-73): unsymmetric (0/+45)T, ABD" begin
        # Asap stack order bottom → top: [+45, 0] (see header).
        s = ShellSection([_nt_ply(45.0), _nt_ply(0.0)])
        # E7.1, PDF p. 72, lb/in (integers).
        A_pub = _nt_sym(133_440, 24_739, 39_330, 23_527, 23_527, 30_823)
        @test _nt_ratio(Matrix(s.A), _nt_Npm.(A_pub), _nt_Npm(1.0)) <= 1.0
        # E7.2, PDF p. 72 (= E2.1, p. 46), lb (integers): 170, −52, −66, −59, −59, −52.
        B_pub = _nt_sym(170, -52, -66, -59, -59, -52)
        @test _nt_ratio(Matrix(s.B), _nt_N.(B_pub), _nt_N(1.0)) <= 1.0
        # E7.3, PDF pp. 72-73 (= E2.2, p. 47), in-lb: D11 1.11 (E2.2 gives 1.112), D12 0.206,
        # D22 0.328, D16 0.196, D26 0.196, D66 0.257. Use the 4-digit D11 of E2.2.
        D_pub = _nt_sym(1.112, 0.206, 0.328, 0.196, 0.196, 0.257)
        res = [0.001 0.001 0.001; 0.001 0.001 0.001; 0.001 0.001 0.001]
        @test maximum(abs.(Matrix(s.D) .- _nt_Nm.(D_pub)) ./ (_nt_Nm.(res) ./ 2 .+ _NT_RTOL_NU21 .* abs.(_nt_Nm.(D_pub)))) <= 1.0

        # Not compared: the partially inverted A*, B*, C*, D* of E7.3 (PDF p. 73; Eq. 51, p. 30).
        # They are differences of nearly equal numbers (D* = D − B A⁻¹ B: 1.11 → 0.58) and amplify
        # the 1.5e-4 ν21 shift to 4e-3 (D*11) and more in B*, C*; the printed B*12 = 0.0014 is
        # 0.0028 from the printed A, B, D themselves. They test the book's rounding, not Asap.
    end

    @testset "the comparison can fail (mutations)" begin
        A_pub = _nt_sym(266_880, 49_479, 78_661, 47_055, 47_055, 61_646)
        D_pub = _nt_sym(12.3, 0.609, 1.31, 0.392, 0.392, 1.014)
        res = [0.1 0.001 0.01; 0.001 0.01 0.001; 0.001 0.001 0.001]
        okA(s) = _nt_ratio(Matrix(s.A), _nt_Npm.(A_pub), _nt_Npm(1.0)) <= 1.0
        okD(s) = maximum(abs.(Matrix(s.D) .- _nt_Nm.(D_pub)) ./ (_nt_Nm.(res) ./ 2 .+ _NT_RTOL_NU21 .* abs.(_nt_Nm.(D_pub)))) <= 1.0
        good = [_nt_ply(0.0), _nt_ply(45.0), _nt_ply(45.0), _nt_ply(0.0)]
        @test okA(ShellSection(good)) && okD(ShellSection(good))
        # sign of one ply angle (the two +45 plies become +45, −45): A16, A26, D16, D26 fail
        flip = [_nt_ply(0.0), _nt_ply(45.0), _nt_ply(-45.0), _nt_ply(0.0)]
        @test !okA(ShellSection(flip))
        @test !okD(ShellSection(flip))
        # swapped E1 and E2 in the 0° plies
        sw(p) = merge(p, (; E1 = p.E2, E2 = p.E1, ν12 = p.ν12 * p.E2 / p.E1))   # ν12 → ν21 keeps the ply admissible
        swapped = [sw(_nt_ply(0.0)), _nt_ply(45.0), _nt_ply(45.0), sw(_nt_ply(0.0))]
        @test !okA(ShellSection(swapped))
        # reversed stack order in the unsymmetric case flips the sign of B
        rev = ShellSection([_nt_ply(0.0), _nt_ply(45.0)])
        @test rev.B[1, 1] < 0
        @test ShellSection([_nt_ply(45.0), _nt_ply(0.0)]).B[1, 1] > 0
    end
end

# ---- Transverse shear: Vinson & Sierakowski Eqs. 2.67-2.71 (book pp. 75-76, PDF pp. 90-91) ----
#   f(z) = (5/4)[1 − (z/(h/2))²]                                        (2.67)
#   Q̄44 = Q44 m² + Q55 n²,  Q̄45 = (Q55 − Q44) m n,  Q̄55 = Q55 m² + Q44 n²,
#   Q44 = G23, Q55 = G13                                                 (after 2.68)
#   Aij = (5/4) Σk (Q̄ij)k [ hk − hk−1 − (4/3)(hk³ − hk−1³)/h² ],  i,j = 4,5   (2.71)
#   Qx = 2(A55 εxz + A45 εyz), Qy = 2(A45 εxz + A44 εyz), εxz = γxz/2       (2.69-2.70)
# so with engineering γ the resultant matrix is [A55 A45; A45 A44] = Asap's `As`
# (x then y); one homogeneous ply gives A55 = (5/6) Q55 h (p. 76). hk measured from the
# mid-plane. Asap's weight (5/4)((mt − mb) − (4/3)(mt³ − mb³)/h²) is the bracket of (2.71).
@testset "ShellSection As vs Vinson & Sierakowski Eqs. 2.67-2.71" begin
    h = 0.12                                  # m, thickness of each case below
    # Orthotropic ply properties in Pa (E, ν only enter A/B/D, not As); G13 ≠ G23.
    mkp(t, θ, G13, G23) = (; t, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ, ρ = 0.0, G13, G23)

    @testset "one ply, 0°: A55 = (5/6) G13 h, A44 = (5/6) G23 h (p. 76)" begin
        s = ShellSection([mkp(h, 0.0, 4.4e9, 3.1e9)])
        @test s.As ≈ [5/6*4.4e9*h 0.0; 0.0 5/6*3.1e9*h] rtol = 1e-14 atol = 1e-6
    end

    @testset "one ply at θ: Q̄44, Q̄45, Q̄55 of the text after (2.68)" begin
        θ = deg2rad(30.0); m, n = cos(θ), sin(θ)
        G13, G23 = 4.4e9, 3.1e9
        Q44, Q55 = G23, G13
        Q̄44 = Q44 * m^2 + Q55 * n^2; Q̄45 = (Q55 - Q44) * m * n; Q̄55 = Q55 * m^2 + Q44 * n^2
        s = ShellSection([mkp(h, θ, G13, G23)])
        @test s.As ≈ (5/6 * h) .* [Q̄55 Q̄45; Q̄45 Q̄44] rtol = 1e-13
        # offset moves the reference surface for A, B, D but not the shear weight (mid-plane based)
        s2 = ShellSection([mkp(h, θ, G13, G23)]; offset = 0.07)
        @test s2.As ≈ s.As rtol = 1e-14
    end

    @testset "symmetric three-layer stack by hand from (2.71)" begin
        # Layers (bottom → top), thicknesses h/4, h/2, h/4; all θ = 0 so Q̄55 = G13, Q̄44 = G23, Q̄45 = 0.
        # Mid-plane coordinates: face [−h/2, −h/4], core [−h/4, h/4], face [h/4, h/2].
        # core:  (5/4)[h/2 − (4/3)(2 (h/4)³)/h²]             = (5/4) h [1/2 − 1/24]        = 55 h/96
        # face:  (5/4)[h/4 − (4/3)((h/2)³ − (h/4)³)/h²]      = (5/4) h [1/4 − (4/3)(7/64)] = 25 h/192 each
        #        (the two faces: 25 h/96; the weights total 80 h/96 = 5h/6 as for one ply)
        Gf13, Gf23, Gc13, Gc23 = 6.0e9, 5.0e9, 0.5e9, 0.4e9
        s = ShellSection([mkp(h/4, 0.0, Gf13, Gf23), mkp(h/2, 0.0, Gc13, Gc23), mkp(h/4, 0.0, Gf13, Gf23)])
        A55 = Gc13 * 55h / 96 + Gf13 * 25h / 96
        A44 = Gc23 * 55h / 96 + Gf23 * 25h / 96
        @test s.As ≈ [A55 0.0; 0.0 A44] rtol = 1e-13 atol = 1e-6
        # the same stack with the faces at 90° (m = 0, n = 1): Q̄55 = G23, Q̄44 = G13, Q̄45 = 0
        s90 = ShellSection([mkp(h/4, π/2, Gf13, Gf23), mkp(h/2, 0.0, Gc13, Gc23), mkp(h/4, π/2, Gf13, Gf23)])
        @test s90.As[1, 1] ≈ Gc13 * 55h / 96 + Gf23 * 25h / 96 rtol = 1e-13
        @test s90.As[2, 2] ≈ Gc23 * 55h / 96 + Gf13 * 25h / 96 rtol = 1e-13
    end
end
