# ShellSection ply-stack constructor against published worked examples (register A-494).
#
# Sources (corpus; PDF page = book page + 8 for Nettles):
#   NETTLES  = research-nettles-1994-nasa-rp-1351, A. J. Nettles, "Basic Mechanics of
#              Laminated Composite Plates", NASA RP-1351 (1994), US units (psi, in., lb).
#   CLT      = clt-handbook-us-2013, CLT Handbook, U.S. Edition (2013), ch. 3 §4 panel
#              (transverse shear, A-750; the shear checks are ENGINEERING JUDGMENT).
# Every number below was read from the page render, not from the OCR text. The book's
# inputs are converted once to SI with named units; expected values are converted the same way.
#
# Stack order. Asap lists plies bottom to top (the first ply starts at z = −h/2, z up).
# Nettles' (0/+45)_T has its 0° ply at z̄ = +0.0025 in. (E2.1, E7.2: B11 = +170 lb needs
# the stiffer 0° ply at positive z), so the Asap list is [+45, 0].
#
# Printing precision. Each published value carries its last printed digit `res` (in the
# book's units); a comparison passes when |Asap − published| ≤ res/2 + RTOL_NU21·|published|,
# written for `reference_check` (0023 D164b) as atol = res/2 + RTOL_NU21·|published|, rtol = 0,
# one row per printed matrix entry, in the printed unit.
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

const _NT_SRC = "research-nettles-1994-nasa-rp-1351"

# ---- unit conversion, once, with named units ----------------------------------------
_nt_Pa(x_psi) = ustrip(u"Pa", x_psi * u"psi")
_nt_m(x_in) = ustrip(u"m", x_in * u"inch")

# AS4/3501-6 (Nettles Ex. 1, PDF p. 39; repeated Ex. 7, PDF p. 71): E1, E2, G12 in psi.
const _NT_E1, _NT_E2, _NT_G12, _NT_ν12, _NT_t = 20_010_000.0, 1_301_000.0, 1_001_000.0, 0.3, 0.005

_nt_ply(θdeg) = (; t = _nt_m(_NT_t), E1 = _nt_Pa(_NT_E1), E2 = _nt_Pa(_NT_E2),
                 G12 = _nt_Pa(_NT_G12), ν12 = _NT_ν12, θ = deg2rad(θdeg), ρ = 0.0)

"""The bound on |Asap − published| for a value printed to `res` (book units): res/2 plus
the ν21 allowance `rtol`·|published|."""
_nt_atol(pub, res; rtol = _NT_RTOL_NU21) = res / 2 + rtol * abs(pub)

"""Matrix entry labels in Nettles' indices (1, 2, 6)."""
const _NT_IJ = ("1", "2", "6")

"""One `reference_check` row per entry of the printed 3×3 matrix `pub` (book unit `unit`;
`res` a number or a matrix of last printed digits) against `got`, Asap's SI matrix converted
with `si` → `bu` (named units); `name` the matrix symbol, `tag` anything that tells calls
on the same printed matrix apart."""
function _nt_check(got, pub, res, si, bu, unit, reference, name; tag = "", rtol = _NT_RTOL_NU21)
    for i in 1:3, j in 1:3
        r = res isa AbstractMatrix ? res[i, j] : res
        @test reference_check(; source = _NT_SRC, reference = reference,
                              label = "$name$(_NT_IJ[i])$(_NT_IJ[j])$tag", kind = :value,
                              expected = pub[i, j], value = ustrip(bu, got[i, j] * si), unit = unit,
                              rtol = 0, atol = _nt_atol(pub[i, j], r; rtol = rtol))
    end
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
        _nt_check(Qb45, Qb45_pub, 2.0, u"Pa", u"psi", "psi", "Ex. 1 E1.3, PDF p. 40", "Q̄";
                  tag = " (+45°, rotated from the printed Q)", rtol = 0.0)
        Qb0 = Asap._rotate_plane_stiffness(Matrix(_nt_Pa.(Q_pub)), 1.0, 0.0)
        _nt_check(Qb0, Qb0_pub, 2.0, u"Pa", u"psi", "psi", "Ex. 1 E1.2, PDF p. 40", "Q̄";
                  tag = " (0°, rotated from the printed Q)", rtol = 0.0)

        # (b) The constructor's own Q̄ from E1, E2, G12, ν12 (ν21 derived, see header).
        for (θ, pub, eq) in ((0.0, Qb0_pub, "E1.2"), (45.0, Qb45_pub, "E1.3"))
            p = Asap._check_ply(_nt_ply(θ), 1)
            Qb = Asap._ply_Qbar(p)
            _nt_check(Qb, pub, 1.0, u"Pa", u"psi", "psi", "Ex. 1 $eq, PDF p. 40", "Q̄";
                      tag = " ($(Int(θ))°, ShellSection ply from E1, E2, G12, ν12)")
        end
        # Angle convention: +45° gives positive Q̄16 = Q̄26 (E1.3); −45° flips only those.
        p45 = Asap._check_ply(_nt_ply(45.0), 1); pm45 = Asap._check_ply(_nt_ply(-45.0), 1)
        @test Asap._ply_Qbar(p45)[1, 3] > 0
        @test Asap._ply_Qbar(pm45)[1, 3] ≈ -Asap._ply_Qbar(p45)[1, 3]
    end

    @testset "Ex. 1 (PDF p. 41): A of the [0/+45]s laminate, E1.4" begin
        s = _angle_ply_section([_nt_ply(0.0), _nt_ply(45.0), _nt_ply(45.0), _nt_ply(0.0)])
        A_pub = _nt_sym(266_880, 49_479, 78_661, 47_055, 47_055, 61_646)   # lb/in
        _nt_check(Matrix(s.A), A_pub, 1.0, u"N/m", u"lbf/inch", "lbf/inch", "Ex. 1 E1.4, PDF p. 41", "A")
        @test all(abs.(s.B) .<= 1e-9 * maximum(abs.(s.A)))                  # symmetric: B = 0
        @test s.t ≈ _nt_m(0.02)
    end

    @testset "Ex. 3 (PDF pp. 54-57): D and A⁻¹ of [0/+45]s, E3.2, E3.3" begin
        s = _angle_ply_section([_nt_ply(0.0), _nt_ply(45.0), _nt_ply(45.0), _nt_ply(0.0)])
        # D entries computed pp. 54-56, the matrix printed in E3.3, PDF p. 57 (in-lb): D11 12.3,
        # D12 0.609, D22 1.31, D16 0.392, D26 0.392, D66 1.014.
        D_pub = _nt_sym(12.3, 0.609, 1.31, 0.392, 0.392, 1.014)
        res = [0.1 0.001 0.01; 0.001 0.01 0.001; 0.001 0.001 0.001]         # last printed digit
        _nt_check(Matrix(s.D), D_pub, res, u"N*m", u"lbf*inch", "lbf*inch", "Ex. 3 E3.3, PDF p. 57", "D")
        # A' = A⁻¹ printed p. 56 (E3.2), ×1e-6 in/lb: 4.41 −1.4 −2.3 / 23.8 −17.1 / 31.05.
        Ainv_pub = _nt_sym(4.41, -1.4, 23.8, -2.3, -17.1, 31.05) .* 1e-6
        res_inv = [0.01 0.1 0.1; 0.1 0.1 0.1; 0.1 0.1 0.01] .* 1e-6
        Ainv = inv(Matrix(s.A))
        _nt_check(Ainv, Ainv_pub, res_inv, u"m/N", u"inch/lbf", "inch/lbf", "Ex. 3 E3.2, PDF p. 56", "A′")
    end

    @testset "Ex. 2 / Ex. 7 (PDF pp. 46-47, 71-73): unsymmetric (0/+45)T, ABD" begin
        # Asap stack order bottom → top: [+45, 0] (see header).
        s = _angle_ply_section([_nt_ply(45.0), _nt_ply(0.0)])
        # E7.1, PDF p. 72, lb/in (integers).
        A_pub = _nt_sym(133_440, 24_739, 39_330, 23_527, 23_527, 30_823)
        _nt_check(Matrix(s.A), A_pub, 1.0, u"N/m", u"lbf/inch", "lbf/inch", "Ex. 7 E7.1, PDF p. 72", "A")
        # E7.2, PDF p. 72 (= E2.1, p. 46), lb (integers): 170, −52, −66, −59, −59, −52.
        B_pub = _nt_sym(170, -52, -66, -59, -59, -52)
        _nt_check(Matrix(s.B), B_pub, 1.0, u"N", u"lbf", "lbf", "Ex. 7 E7.2, PDF p. 72", "B")
        # E7.3, PDF pp. 72-73 (= E2.2, p. 47), in-lb: D11 1.11 (E2.2 gives 1.112), D12 0.206,
        # D22 0.328, D16 0.196, D26 0.196, D66 0.257. Use the 4-digit D11 of E2.2.
        D_pub = _nt_sym(1.112, 0.206, 0.328, 0.196, 0.196, 0.257)
        res = [0.001 0.001 0.001; 0.001 0.001 0.001; 0.001 0.001 0.001]
        _nt_check(Matrix(s.D), D_pub, res, u"N*m", u"lbf*inch", "lbf*inch", "Ex. 2 E2.2, PDF p. 47", "D")

        # Not compared: the partially inverted A*, B*, C*, D* of E7.3 (PDF p. 73; Eq. 51, p. 30).
        # They are differences of nearly equal numbers (D* = D − B A⁻¹ B: 1.11 → 0.58) and amplify
        # the 1.5e-4 ν21 shift to 4e-3 (D*11) and more in B*, C*; the printed B*12 = 0.0014 is
        # 0.0028 from the printed A, B, D themselves. They test the book's rounding, not Asap.
    end

    @testset "the comparison can fail (mutations)" begin
        A_pub = _nt_sym(266_880, 49_479, 78_661, 47_055, 47_055, 61_646)
        D_pub = _nt_sym(12.3, 0.609, 1.31, 0.392, 0.392, 1.014)
        res = [0.1 0.001 0.01; 0.001 0.01 0.001; 0.001 0.001 0.001]
        # the bound of `_nt_check`, without recording rows
        okA(s) = all(isapprox(ustrip(u"lbf/inch", s.A[i, j] * u"N/m"), A_pub[i, j]; rtol = 0,
                              atol = _nt_atol(A_pub[i, j], 1.0)) for i in 1:3, j in 1:3)
        okD(s) = all(isapprox(ustrip(u"lbf*inch", s.D[i, j] * u"N*m"), D_pub[i, j]; rtol = 0,
                              atol = _nt_atol(D_pub[i, j], res[i, j])) for i in 1:3, j in 1:3)
        good = [_nt_ply(0.0), _nt_ply(45.0), _nt_ply(45.0), _nt_ply(0.0)]
        @test okA(_angle_ply_section(good)) && okD(_angle_ply_section(good))
        # sign of one ply angle (the two +45 plies become +45, −45): A16, A26, D16, D26 fail
        flip = [_nt_ply(0.0), _nt_ply(45.0), _nt_ply(-45.0), _nt_ply(0.0)]
        @test !okA(_angle_ply_section(flip))
        @test !okD(_angle_ply_section(flip))
        # swapped E1 and E2 in the 0° plies
        sw(p) = merge(p, (; E1 = p.E2, E2 = p.E1, ν12 = p.ν12 * p.E2 / p.E1))   # ν12 → ν21 keeps the ply admissible
        swapped = [sw(_nt_ply(0.0)), _nt_ply(45.0), _nt_ply(45.0), sw(_nt_ply(0.0))]
        @test !okA(_angle_ply_section(swapped))
        # reversed stack order in the unsymmetric case flips the sign of B
        rev = _angle_ply_section([_nt_ply(0.0), _nt_ply(45.0)])
        @test rev.B[1, 1] < 0
        @test _angle_ply_section([_nt_ply(45.0), _nt_ply(0.0)]).B[1, 1] > 0
    end
end

# ---- Transverse shear: layered shear stiffness (register A-750) --------------------------
# Method (user decision 18 Dec 2026): As = (∫τ dz)²/∫τ²/G dz per bending direction, τ the
# Jourawski shear stress of the bonded stack in cylindrical bending (`_layered_shear`).
# ENGINEERING JUDGMENT: no source in the corpus states this method or gives a worked example.
# The checks below are (1) exact limits, derived; (2) an independent exact hand calculation
# on the CLT Handbook's panel; (3) the Handbook's own (different) shear-analogy value, Eq. 25,
# recorded as a comparison with the method gap written out.
#
# Hand calculation, written independently of the code: rational arithmetic; z from the
# bottom face (the code uses the mid-plane); the neutral axis from first moments about the
# bottom, z̄ = Σ Qₖhₖz̄ₖ/Σ Qₖhₖ (the code: B/A); EI by the parallel-axis sum (CLT Handbook
# Eq. 24) Σ Qₖ(hₖ³/12 + hₖ(z̄ₖ − z̄)²) (the code: D − B²/A); the shear flow s(z) as the first
# moment of the part below z, Σ_{below} Qⱼhⱼ(z̄ⱼ − z̄) + Qₖ((z − z̄)² − (zₖ₋₁ − z̄)²)/2; and
# ∫ s²/G dz by Boole's rule on each layer (five points, weights (2Δ/45)(7, 32, 12, 32, 7),
# exact for s², a quartic; the code integrates s² in closed form). As = EI²/Σ∫ s²/G dz.
# `layers` is a list of (h, Q, G) in one direction, any consistent units, all Rational.
"""Whether `f()` throws an ArgumentError whose message contains `needle`."""
_ls_throws(f, needle) = try f(); false catch e; e isa ArgumentError && occursin(needle, e.msg) end

function _ls_hand(layers)
    zb = zero(first(layers)[1]); zc = typeof(zb)[]; bot = typeof(zb)[]
    for (h, _, _) in layers
        push!(bot, zb); push!(zc, zb + h / 2); zb += h
    end
    zbar = sum(Q * h * c for ((h, Q, _), c) in zip(layers, zc)) / sum(Q * h for (h, Q, _) in layers)
    EI = sum(Q * (h^3 / 12 + h * (c - zbar)^2) for ((h, Q, _), c) in zip(layers, zc))
    C = zero(EI); below = zero(EI)
    for (k, (h, Q, G)) in enumerate(layers)
        s(z) = below + Q * ((z - zbar)^2 - (bot[k] - zbar)^2) / 2
        Δ = h / 4
        C += (2Δ / 45) * sum(w * s(bot[k] + j * Δ)^2 for (j, w) in zip(0:4, (7, 32, 12, 32, 7))) / G
        below += Q * h * (zc[k] - zbar)
    end
    return EI^2 / C
end

@testset "ShellSection As: layered shear stiffness (A-750)" begin
    mkp(t, θ, G13, G23) = (; t, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ, ρ = 0.0, G13, G23)
    h = 0.12

    @testset "exact limits: one ply (5/6), identical plies, sandwich in closed form" begin
        # One ply, θ = 0: As = (5/6)·diag(G13, G23)·h (derived in `_layered_shear`).
        s = ShellSection([mkp(h, 0.0, 4.4e9, 3.1e9)])
        @test norm(s.As - (5 / 6) * h * [4.4e9 0.0; 0.0 3.1e9]) <= 1e-15 * 4.4e9 * h
        # n identical plies ≡ one ply of their total thickness (the stress distribution does
        # not see the ply boundaries), on a 0/90 stack too (n plies of each half).
        for n in (2, 3, 7)
            @test norm(ShellSection([mkp(h / n, 0.0, 4.4e9, 3.1e9) for _ in 1:n]).As - s.As) <= 1e-14 * norm(s.As)
        end
        s090 = ShellSection([mkp(h / 2, 0.0, 4.4e9, 3.1e9), mkp(h / 2, π / 2, 4.4e9, 3.1e9)])
        s090n = ShellSection([[mkp(h / 6, 0.0, 4.4e9, 3.1e9) for _ in 1:3]; [mkp(h / 6, π / 2, 4.4e9, 3.1e9) for _ in 1:3]])
        @test norm(s090n.As - s090.As) <= 1e-14 * norm(s090.As)
        # Symmetric sandwich, faces h/4 and core h/2, all at 0°: Q̄11 (and Q̄22) the same in
        # every ply, so τ ∝ h²/4 − z², the homogeneous parabola. With u = z/h:
        # ∫τ = (h/6)·c, ∫τ² over the core = h·(203/7680)·c², over both faces h·(53/7680)·c²
        # (the whole section 1/30 = 256/7680), so As = h·(640/3)/(203/Gc + 53/Gf); Gc = Gf = G
        # gives (5/6)Gh. Derived 20 Dec 2026; window 1e-14 (round-off).
        Gf13, Gf23, Gc13, Gc23 = 6.0e9, 5.0e9, 0.5e9, 0.4e9
        sw = ShellSection([mkp(h / 4, 0.0, Gf13, Gf23), mkp(h / 2, 0.0, Gc13, Gc23), mkp(h / 4, 0.0, Gf13, Gf23)])
        sand(Gc, Gf) = h * (640 / 3) / (203 / Gc + 53 / Gf)
        @test sw.As[1, 1] ≈ sand(Gc13, Gf13) rtol = 1e-14
        @test sw.As[2, 2] ≈ sand(Gc23, Gf23) rtol = 1e-14
        @test sw.As[1, 2] == 0.0 == sw.As[2, 1]
        # Rotating every ply by π/2 swaps the two directions.
        r = ShellSection([mkp(h / 4, π / 2, Gf13, Gf23), mkp(h / 2, π / 2, Gc13, Gc23), mkp(h / 4, π / 2, Gf13, Gf23)])
        @test r.As[1, 1] ≈ sw.As[2, 2] rtol = 1e-14
        @test r.As[2, 2] ≈ sw.As[1, 1] rtol = 1e-14
    end

    # Unsymmetric 0/90 stack (B ≠ 0, neutral axis off the mid-plane) against the hand
    # calculation, which finds z̄ by first moments about the bottom face (ENGINEERING
    # JUDGMENT; window 1e-12, round-off). Q̄11 = E1/(1 − ν12ν21) at 0°, E2/(1 − ν12ν21) at
    # 90° (Q̄22 the other way); G = G13 along the fibre, G23 across.
    @testset "unsymmetric 0/90 stack vs hand (neutral axis off the mid-plane)" begin
        st = [mkp(0.03, 0.0, 4.4e9, 3.1e9), mkp(0.05, π / 2, 4.4e9, 3.1e9), mkp(0.02, 0.0, 4.4e9, 3.1e9)]
        s = ShellSection(st)
        @test abs(s.B[1, 1]) > 1e-3 * s.A[1, 1] * s.t
        ν21 = (3 // 10) * 10 // 140; den = 1 - (3 // 10) * ν21
        Q0, Q90 = (140 // 1) / den, (10 // 1) / den           # GPa; Q̄11 of a 0° and a 90° ply
        G13, G23 = 44 // 10, 31 // 10                         # GPa
        hs = (3 // 100, 5 // 100, 2 // 100)                   # m
        x = [(hs[1], Q0, G13), (hs[2], Q90, G23), (hs[3], Q0, G13)]
        y = [(hs[1], Q90, G23), (hs[2], Q0, G13), (hs[3], Q90, G23)]
        @test s.As[1, 1] ≈ 1e9 * Float64(_ls_hand(x)) rtol = 1e-12
        @test s.As[2, 2] ≈ 1e9 * Float64(_ls_hand(y)) rtol = 1e-12
    end

    @testset "angles other than 0/90 refused (interim guard, A-753)" begin
        @test _ls_throws(() -> ShellSection([mkp(h, π / 4, 4.4e9, 3.1e9)]), "ply 1 θ")
        @test _ls_throws(() -> ShellSection([mkp(h / 2, 0.0, 4.4e9, 3.1e9), mkp(h / 2, deg2rad(30.0), 4.4e9, 3.1e9)]),
                         "ply 2 θ")
        @test _ls_throws(() -> ShellSection([mkp(h, 1e-6, 4.4e9, 3.1e9)]), "A-753")
        for θ in (0.0, π / 2, π, -π / 2, 3π / 2)      # the axes of the section, any quadrant
            @test ShellSection([mkp(h, θ, 4.4e9, 3.1e9)]) isa ShellSection
        end
    end

    # CLT Handbook US 2013 (clt-handbook-us-2013), ch. 3 §4, the 5-layer E1 panel (PDF p. 113):
    # layers h = 1 3/8 in, b = 12 in; longitudinal layers E0 = 1.7e6 psi, cross layers of the
    # minor-axis grade E = 1.2e6 psi; across the grain E/30 (PDF p. 114, Table 3); G = E/16
    # and rolling shear G/10 (Table 4). As Asap plies: a longitudinal layer is θ = 0 with
    # E1 = 1.7e6, E2 = 1.7e6/30, G13 = 1.7e6/16, G23 = 1.7e6/160 psi; a cross layer is θ = π/2
    # with the 1.2e6 grade. ν12 = 0 (the Handbook's beam method has no Poisson effect; with
    # ν12 = 0, Q̄11 is E). G12 does not enter Q̄11, Q̄22 or As here.
    @testset "CLT Handbook panel: energy method vs hand, and vs Eq. 25" begin
        src = "clt-handbook-us-2013"
        psi(x) = ustrip(u"Pa", x * u"psi")
        lay(E0, θ) = (; t = ustrip(u"m", 1.375u"inch"), E1 = psi(E0), E2 = psi(E0 / 30), G12 = psi(E0 / 16),
                      ν12 = 0.0, θ, ρ = 0.0, G13 = psi(E0 / 16), G23 = psi(E0 / 160))
        L, X = lay(1.7e6, 0.0), lay(1.2e6, π / 2)
        perft(q) = ustrip(u"lbf", q * u"N/m" * 12u"inch") / 1e6          # N/m → 10⁶ lb per 12 in
        # the same layers in the Handbook's units, Rational: (h in., E 10⁶ psi, G 10⁶ psi)
        hR, EL, EX = 11 // 8, 17 // 10, 6 // 5
        Lx, Xx = (hR, EL, EL / 16), (hR, EX / 30, EX / 160)                  # major axis (x)
        Ly, Xy = (hR, EL / 30, EL / 160), (hR, EX, EX / 16)                  # minor axis (y)
        eq25(Gs) = (sum(hR for _ in Gs) - hR)^2 /
                   (hR / (2 * Gs[1] * 12) + sum(hR / (G * 12) for G in Gs[2:end-1]) + hR / (2 * Gs[end] * 12))

        s5 = ShellSection([L, X, L, X, L])
        # Published: EI_eff = 440 × 10⁶ lb·in² per 12 in (Table 3, PDF p. 114), Asap's D11
        # (B = 0: symmetric) times b.
        @test reference_check(; source = src, reference = "ch. 3 §4.1.1 Table 3, PDF p. 114",
                              label = "5-layer E1: EI_eff = D11·b", kind = :value, expected = 440.0,
                              value = ustrip(u"lbf*inch^2", s5.D[1, 1] * u"N*m" * 12u"inch") / 1e6,
                              unit = "10^6 lb·in^2 per 12 in", atol = 0.5)
        # Published: GA_eff = 0.92 × 10⁶ lb (Eqs. 29-30, PDF p. 115), the shear-analogy Eq. 25
        # (PDF p. 112). Evaluated here from the inputs above, it checks that these are the
        # Handbook's layers (Table 4 prints G of layers 3 and 5 as 0.01625; its h/G/b = 1.078
        # shows 0.10625 was used, as here). 0.9247 is printed as 0.92: atol = 0.005.
        g25 = eq25([Lx[3], Xx[3], Lx[3], Xx[3], Lx[3]])
        @test reference_check(; source = src, reference = "ch. 3 §4.1.2 Eqs. 25, 29-30, PDF pp. 112, 115",
                              label = "5-layer E1: GA_eff by Eq. 25 from the Table 4 inputs", kind = :formula,
                              expected = 0.92, value = Float64(g25), unit = "10^6 lb per 12 in", atol = 0.005)
        # The decided method against the independent hand calculation (ENGINEERING
        # JUDGMENT). Gap to Eq. 25 (a different method, which takes the shear stress as
        # uniform between the outer layers' centres and neglects the outer half-layers' own
        # stress gradient): 5-layer 0.98732 vs 0.9247, 6.8% stiffer.
        for (lbl, st, hx, hy) in (("5-layer", [L, X, L, X, L], [Lx, Xx, Lx, Xx, Lx], [Ly, Xy, Ly, Xy, Ly]),
                                  ("3-layer", [L, X, L], [Lx, Xx, Lx], [Ly, Xy, Ly]))
            s = ShellSection(st)
            @test reference_check(; source = src, reference = "ch. 3 §4 panel, PDF pp. 113-114; As by hand (A-750)",
                                  label = "$lbl E1: As11 (major axis), energy method", kind = :formula,
                                  expected = Float64(12 * _ls_hand(hx)), value = perft(s.As[1, 1]),
                                  unit = "10^6 lb per 12 in", rtol = 1e-12, judgment = true)
            @test reference_check(; source = src, reference = "ch. 3 §4 panel, PDF pp. 113-114; As by hand (A-750)",
                                  label = "$lbl E1: As22 (minor axis), energy method", kind = :formula,
                                  expected = Float64(12 * _ls_hand(hy)), value = perft(s.As[2, 2]),
                                  unit = "10^6 lb per 12 in", rtol = 1e-12, judgment = true)
            @test s.As[1, 2] == 0.0
        end
        # The numbers, so a change is visible: 5-layer As11 = 0.98732 (Eq. 25: 0.9247),
        # 3-layer As11 = 0.54702 (Eq. 25 by hand: 0.4624, 18.3% lower). The pre-A-750
        # parabolic sum gave 3.937 and 2.422 (4.0× and 4.4× too stiff): this window fails it.
        @test 12 * _ls_hand([Lx, Xx, Lx, Xx, Lx]) ≈ 0.98732214 rtol = 1e-8
        @test 12 * _ls_hand([Lx, Xx, Lx]) ≈ 0.54702051 rtol = 1e-8
        @test eq25([Lx[3], Xx[3], Lx[3]]) == 1683 // 3640      # 0.46236
    end
end
