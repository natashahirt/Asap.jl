#=
The exact beam-column element kernel (proposal 0062, piece 1; register A-460)
=============================================================================

`_local_ΔK!` and the stability functions, at one element per member, before anything
uses them. References:

- T1 (kernel exactness): the BigFloat transfer-matrix oracle (`stability_oracle.jl`),
  independent of the closed form, both planes, Bernoulli–Euler and Φ up to 5, compression
  to 0.99 of the first clamped load, tension to 50 N_E, 200 points log-spaced about 0,
  both sides of the series switch |z| = 1. Tolerance (ENGINEERING JUDGMENT, fixed in the
  build): 8 ulp of ‖K‖ + ‖N ∂K/∂N‖ (the second term is the input's own sensitivity, which
  dominates near the clamped pole: there the ‖K‖-relative error of a correctly rounded
  kernel reaches ~60 ulp); measured ≤ 1.1 ulp.
- T2 (limits): ΔK(0) is +0.0 in every entry; its N-derivative (dual) is today's cubic
  K_G (A-95) for every release, both planes (0062 §2.3, Appendix A.7).
- T3 (critical loads, one element): Euler π²EI/L², McGuire, Gallagher & Ziemian 2e,
  Ex. 8.3 eq. (c), book p. 224 (PDF 234); cantilever π²EI/(4L²), Ex. 8.4 eq. (a), p. 225
  (PDF 235); AISC 360-16 Table C-A-7.1 (PDF p. 626) theoretical K = 0.5 (clamped pole),
  0.7 (propped: the root x of tan x = x, P = x²EI/L², which the table rounds), 1.0 (case
  (c), sway with rotation fixed). With shear (ENGINEERING JUDGMENT, 0062 §9 T3, from
  (E1)–(E2)): Engesser P_e/(1 + P_e/S) where the transverse force is zero along the member
  (pinned, cantilever, fixed-fixed); the propped member's root of tan kL = kL/α,
  k² = P/(EI(1 − P/S)), α = 1/(1 − P/S).
- T4 (beam-column closed forms, kernel part): McGuire Ex. 8.3 case 2, mid-span deflection
  δ = αL[sec(kL/2) − 1], eq. (f), p. 224 (two exact elements: the element is exact for
  any subdivision); Ex. 8.4 case 2, tip deflection Δ = αL[tan(kL)/(kL) − 1], eq. (e),
  p. 225; case 3 (tension), Δ = αL[1 − tanh(kL)/(kL)], eq. (g), p. 226 (PDF 236).
- T9 (releases, kernel part): one end per plane, both ends, torsion-release types, vs the
  oracle condensed at the released end (end moment zero), 1e-12.
- Range: −N ≥ S throws `:indefinite` naming the element (0062 §2.2).
- Duals: ∂K/∂N by ForwardDiff vs the oracle's BigFloat central difference.
=#

using Test
using Asap
using Asap: FixedFixed, FixedFree, FreeFixed   # internal (0067: not exported)
using ForwardDiff
using LinearAlgebra

@isdefined(oracle_plane) || include(joinpath(@__DIR__, "stability_oracle.jl"))
@isdefined(cubic_local_Kg) || include(joinpath(@__DIR__, "cubic_kg_oracle.jl"))

const _SF = Asap

"""Section data for a plane EI and Φ: (E, G, Iz, Iy, Ay, Az) with E = 2, G = 0.8."""
function _sf_section(L, EIz, EIy, Φy, Φz)
    E, G = 2.0, 0.8
    Iz, Iy = EIz / E, EIy / E
    Ay = Φy == 0 ? Inf : 12 * EIz / (G * Φy * L^2)
    Az = Φz == 0 ? Inf : 12 * EIy / (G * Φz * L^2)
    return E, G, Iz, Iy, Ay, Az
end

"""The 12×12 local K(N) = K_elastic (today's `_frame_local_K!`) + ΔK(N) (0062 §2.2)."""
function _sf_K(R, L, N, EIz, EIy, Φy, Φz)
    E, G, Iz, Iy, Ay, Az = _sf_section(L, EIz, EIy, Φy, Φz)
    Ke = copy(_SF._frame_local_K!(_SF._KWorkspace(Float64), R, L, E, G, 1.0, Iz, Iy, 0.5, Ay, Az))
    Φ = _SF._shear_params(E, G, Iz, Iy, Ay, Az, L)
    T = typeof(N)
    return Ke + _SF._local_ΔK!(zeros(T, 12, 12), R, L, N, (EIz, EIy), Φ, :test)
end

_sf_S(EI, Φ, L) = Φ == 0 ? Inf : 12 * EI / (Φ * L^2)

"""Bisection for the sign change of `F` on [a, b] to relative width 1e-15."""
function _sf_root(F, a, b)
    fa = F(a)
    sign(fa) != sign(F(b)) || error("no sign change on [$a, $b]")
    while abs(b - a) > 1e-15 * abs(b)
        m = (a + b) / 2
        fm = F(m)
        if sign(fm) == sign(fa)
            a, fa = m, fm
        else
            b = m
        end
    end
    return (a + b) / 2
end

"""BigFloat bisection root of a BigFloat function on [a, b]."""
function _sf_big_root(F, a, b)
    a, b = big(a), big(b)
    fa = F(a)
    sign(fa) != sign(F(b)) || error("no sign change on [$a, $b]")
    for _ in 1:400
        m = (a + b) / 2
        fm = F(m)
        if sign(fm) == sign(fa)
            a, fa = m, fm
        else
            b = m
        end
    end
    return (a + b) / 2
end

@testset "Exact beam-column element kernel (0062 pieces 1–2)" begin
    setprecision(BigFloat, 256) do

    @testset "series coefficients (A&S 4.3.70)" begin
        # c₂ = −1/45, c₃ = −2/945 from (−4)ⁿ B₂ₙ/(2n)! with B₄ = −1/30, B₆ = 1/42
        @test _SF._STAB_G_COEFFS[1] == Float64(big(16) * (-1 // 30) / 24)
        @test _SF._STAB_G_COEFFS[2] == Float64(big(-64) * (1 // 42) / 720)
        # 4.3.91: cₙ = −2ζ(2n)/π²ⁿ, checked for n = 2…18 (independent of the Bernoulli route)
        for (i, c) in enumerate(_SF._STAB_G_COEFFS)
            n = i + 1
            # ζ(2n) by Euler–Maclaurin: Σ_{k≤K} plus the tail K^{1−s}/(s−1) − K^{−s}/2 + sK^{−s−1}/12
            s, K, Kb = 2n, 1000, big(1000.0)
            ζ = sum(big(1) / big(k)^s for k in 1:(K - 1)) + Kb^(1 - s) / (s - 1) +
                Kb^(-s) / 2 + s * Kb^(-s - 1) / 12 - s * (s + 1) * (s + 2) * Kb^(-s - 3) / 720
            @test c ≈ Float64(-2ζ / big(π)^(2n)) rtol = 4eps()
        end
        @test _SF._stability_fhg(0.0) === (1.0, 1 / 3, _SF._STAB_G_COEFFS[1])
    end

    @testset "T1: kernel vs BigFloat oracle, both planes" begin
        L = 3.0
        worst = 0.0
        npts = 0
        for Φv in (0.0, 0.1, 1.0, 5.0), p in 1:2
            EIz, EIy = p == 1 ? (2.0, 7.0) : (7.0, 2.0)   # tested plane EI = 2, other plane stiffer
            EI = 2.0
            NE = π^2 * EI / L^2
            Pc = 4NE / (1 + π^2 * Φv / 3)                 # first clamped load (A.8, t = π)
            S = _sf_S(EI, Φv, L)
            # the other plane must stay in range: its S is 3.5× larger
            Ns = vcat(-0.99Pc .* (0.05:0.05:1.0),
                      [s * 10.0^k for k in range(-12, 0; length = 100) for s in (-1, 1)] .* NE,
                      NE .* (0.5:0.5:50))
            # both sides of the switch |z| = 1: z = −N L²/(4 EI (1 + N/S))
            for zs in (1 - 1e-12, 1 + 1e-12, -(1 - 1e-12), -(1 + 1e-12))
                push!(Ns, -4EI * zs / (L^2 * (1 + zs * Φv / 3)))   # z = zs, inverting z(N)
            end
            for N in Ns
                -N < 0.99Pc || continue
                Kp = plane_block(_sf_K(FixedFixed, L, N, EIz, EIy, Φv, Φv), p)
                Ko, _ = oracle_plane(EI, S, N, L)
                δ = big(1e-30)
                Kd, _ = oracle_plane(EI, S, big(N) * (1 + δ), L)
                scale = maximum(abs, Ko) + maximum(abs, (Kd - Ko) / δ)
                err = Float64(maximum(abs, big.(Kp) - Ko) / scale)
                worst = max(worst, err / eps())
                npts += 1
                @test err <= 8eps()
            end
        end
        @info "T1: $npts plane blocks, worst $(round(worst; digits = 2)) ulp of ‖K‖ + ‖N∂K/∂N‖"
    end

    @testset "T1: series and closed form agree at the switch |z| = 1" begin
        L, EI = 3.0, 2.0
        for zs in (1.0, -1.0)
            f, h, g = _SF._stability_fhg(zs)            # series branch (|z| ≤ 1)
            t = sqrt(complex(zs))
            fc = real(t * cot(t))
            hc = (1 - fc) / zs
            gc = (1 / 3 - hc) / zs
            # plane stiffnesses from both, Bernoulli–Euler, relative to ‖K‖ ≥ D_a
            k = EI / L
            for (x, y) in ((k * f, k * fc), (k / h, k / hc), (k * zs * g / (h / 3), k * zs * gc / (hc / 3)))
                @test abs(x - y) <= 4eps() * 3k
            end
        end
    end

    @testset "T2: ΔK(0) = +0.0 and the first-order term is today's K_G" begin
        L = 3.0
        for R in (FixedFixed, FixedFree, FreeFixed, _SF.FixedFreeTorsion, _SF.FreeFixedTorsion, _SF.FreeFree, _SF.Joist),
            Φ in ((0.0, 0.0), (0.381, 0.2), (2.0, 5.0))
            EI = (2.0, 1.5)
            K0 = _SF._local_ΔK!(fill(NaN, 12, 12), R, L, 0.0, EI, Φ, :t)
            @test all(x -> x === 0.0, K0)
            d = ForwardDiff.derivative(N -> _SF._local_ΔK!(zeros(typeof(N), 12, 12), R, L, N, EI, Φ, :t), 0.0)
            Kg = cubic_local_Kg(R, L, 1.0, Φ)
            @test maximum(abs, d - Kg) <= 1e-13 * maximum(abs, Kg)
        end
    end

    @testset "∂ΔK/∂N (analytic, deriv = true) vs the dual and the cubic K_G" begin
        L = 3.0
        for R in (FixedFixed, FixedFree, FreeFixed, _SF.FreeFree), Φ in ((0.0, 0.0), (0.381, 0.2), (2.0, 5.0))
            EI = (2.0, 1.5)
            Kd0 = _SF._local_ΔK!(zeros(12, 12), R, L, 0.0, EI, Φ, :t; deriv = true)
            Kg = cubic_local_Kg(R, L, 1.0, Φ)
            @test maximum(abs, Kd0 - Kg) <= 1e-13 * maximum(abs, Kg)
            S = minimum(12 .* EI ./ (max.(Φ, 1e-300) .* L^2))
            for N in filter(N -> N > -0.9S, [-0.9min(S, 8.0), -1.0, -0.05, 1e-6, 0.4, 3.0, 80.0])
                Ka = _SF._local_ΔK!(zeros(12, 12), R, L, N, EI, Φ, :t; deriv = true)
                Kf = ForwardDiff.derivative(n -> _SF._local_ΔK!(zeros(typeof(n), 12, 12), R, L, n, EI, Φ, :t), N)
                @test maximum(abs, Ka - Kf) <= 1e-11 * maximum(abs, Kf)
            end
        end
    end

    @testset "J₀: the member's own buckling count vs the clamped determinant's sign changes" begin
        L = 3.0
        for Φv in (0.0, 0.4, 2.0)
            EI = 2.0
            S = _sf_S(EI, Φv, L)
            NE = π^2 * EI / L^2
            # up to t = 4.3π (z = t², P = 4EI z/(L²(1 + 4EI z/(L² S)))): four or five poles of
            # each kind, resolved by the sweep (they accumulate only as P → S)
            zmax = (4.3π)^2
            Pmax = 4EI * zmax / (L^2 * (1 + 4EI * zmax / (L^2 * S)))
            Ps = range(1e-3NE, Pmax; length = 4000)   # with shear D_a's pole sits just above mπ
            crossed = 0; nbad = 0
            dprev = oracle_clamped_det(EI, S, -Ps[1], L)
            for P in Ps[2:end]
                d = oracle_clamped_det(EI, S, -P, L)
                crossed += sign(d) != sign(dprev)
                dprev = d
                # one plane at a time: the other plane stiff (its J₀ stays 0 below 0.995 S)
                _SF._member_J0(FixedFixed, L, -P, (EI, 1e6), (Φv, 0.0)) == crossed || (nbad += 1)
            end
            @test nbad == 0
            @test crossed >= 7                              # the sweep passes seven or more poles
            # tension and N = 0: none
            @test _SF._member_J0(FixedFixed, L, 50NE, (EI, EI), (Φv, Φv)) == 0
            @test _SF._member_J0(FixedFixed, L, 0.0, (EI, EI), (Φv, Φv)) == 0
        end
        # released pivots (eq. (29)): a pin-ended member past its own Euler load, both planes;
        # a propped member past tan x = x (P = 20.19 EI/L²)
        EI = 2.0; NE = π^2 * EI / L^2
        @test _SF._member_J0(_SF.FreeFree, L, -0.99NE, (EI, EI), (0.0, 0.0)) == 0
        @test _SF._member_J0(_SF.FreeFree, L, -1.01NE, (EI, EI), (0.0, 0.0)) == 2
        @test _SF._member_J0(_SF.Joist, L, -1.01NE, (EI, 4EI), (0.0, 0.0)) == 1
        @test _SF._member_J0(FixedFree, L, -20.1EI / L^2, (EI, 9EI), (0.0, 0.0)) == 0
        @test _SF._member_J0(FixedFree, L, -20.3EI / L^2, (EI, 9EI), (0.0, 0.0)) == 1
        @test _SF._member_J0(FixedFixed, L, -20.3EI / L^2, (EI, 9EI), (0.0, 0.0)) == 0
    end

    @testset "T3: critical loads at one element" begin
        L = 3.0
        for p in 1:2, Φv in (0.0, 0.3, 2.0)
            EIz, EIy = p == 1 ? (2.0, 9.0) : (9.0, 2.0)
            EI = 2.0
            S = _sf_S(EI, Φv, L)
            Pe(K) = π^2 * EI / (K * L)^2
            eng(K) = Φv == 0 ? Pe(K) : Pe(K) / (1 + Pe(K) / S)
            Kof(P, R = FixedFixed) = plane_block(_sf_K(R, L, -P, EIz, EIy, Φv, Φv), p)
            # pinned (Ex. 8.3 eq. c): free (ψ₁, ψ₂)
            Pcr = _sf_root(P -> det(Kof(P)[[2, 4], [2, 4]]), 0.5eng(1), 1.2eng(1))
            @test Pcr ≈ eng(1) rtol = 1e-10
            # pinned member as a _SF.FreeFree element between pinned nodes: the released pivots
            # D_s, D_a (0062 §2.5) vanish at the same load
            Pff = _sf_root(P -> _SF._stability_plane(EI, L, Φv, -P)[1], 0.5eng(1), 1.2eng(1))
            @test Pff ≈ eng(1) rtol = 1e-10
            # cantilever (Ex. 8.4 eq. a): fixed at 1, free (v₂, ψ₂)
            Pcr = _sf_root(P -> det(Kof(P)[[3, 4], [3, 4]]), 0.5eng(2), 1.2eng(2))
            @test Pcr ≈ eng(2) rtol = 1e-10
            # sway, rotation fixed at both ends (AISC C-A-7.1 (c), K = 1.0): free v₂
            Pcr = _sf_root(P -> Kof(P)[3, 3], 0.5eng(1), 1.2eng(1))
            @test Pcr ≈ eng(1) rtol = 1e-10
            # fixed-fixed between supports (K = 0.5): the clamped pole, D_s changes sign
            Pc = eng(0.5)
            # (D_s = (EI/L) t cot t → −∞ below t = π, +∞ above)
            @test _SF._stability_plane(EI, L, Φv, -Pc * (1 - 1e-9))[1] < -1e6 * EI / L
            @test _SF._stability_plane(EI, L, Φv, -Pc * (1 + 1e-9))[1] > 1e6 * EI / L
            # propped (K ≈ 0.7): fixed at 1, pinned at 2; pivot D_s + D_a
            # x = kL in (π, 3π/2): sin x − (x/α) cos x = 0 (tan x = x/α without its pole),
            # P(x) = EI k²/(1 + EI k²/S) from k² = P/(EI(1 − P/S)), α = 1/(1 − P/S)
            Pofx(x) = (k2 = (x / L)^2; EI * k2 / (1 + EI * k2 / S))
            x = _sf_big_root(x -> sin(x) - x * (1 - Pofx(x) / S) * cos(x), big(π) + 1e-6, 3 * big(π) / 2 - 1e-6)
            Pprop = Float64(Pofx(x))
            Pcr = _sf_root(P -> Kof(P)[4, 4], 0.8Pprop, 1.1Pprop)
            @test Pcr ≈ Pprop rtol = 1e-10
            # and the released element (FixedFree) has its pivot there: its rotation block is zero
            Ds, Da = _SF._stability_plane(EI, L, Φv, -Pprop)
            @test abs(Ds + Da) <= 1e-9 * abs(Ds)
            if Φv == 0   # the table's theoretical K = 0.7, to its rounding
                @test abs(Pprop / Pe(0.7) - 1) <= 0.003
            end
        end
    end

    @testset "T4: McGuire Ex. 8.3 case 2 and Ex. 8.4 cases 2–3" begin
        L, EI = 3.0, 2.0
        NE = π^2 * EI / L^2
        for P in (0.1NE, 0.5NE, 0.9NE, 0.99NE), αf in (0.01, 0.2)
            k = sqrt(P / EI)
            # Ex. 8.3 case 2: pinned ends, end couples M₀ = αPL in single curvature, two exact
            # elements of length L/2; mid-span δ = αL[sec(kL/2) − 1] (eq. f)
            Kh = plane_block(_sf_K(FixedFixed, L / 2, -P, EI, 9.0, 0.0, 0.0), 1)
            Kg = zeros(6, 6)                          # (v₁, ψ₁, v_m, ψ_m, v₂, ψ₂)
            Kg[1:4, 1:4] += Kh; Kg[3:6, 3:6] += Kh
            M0 = αf * P * L
            F = [0, M0, 0, 0, 0, -M0]
            free = [2, 3, 4, 6]
            u = Kg[free, free] \ F[free]
            @test abs(u[2]) ≈ αf * L * (sec(k * L / 2) - 1) rtol = 1e-10
            # Ex. 8.4 case 2: cantilever, tip lateral load αP, compression (eq. e)
            Kc = plane_block(_sf_K(FixedFixed, L, -P, EI, 9.0, 0.0, 0.0), 1)
            Δ = (Kc[3:4, 3:4] \ [αf * P, 0])[1]
            @test Δ ≈ αf * L * (tan(k * L) / (k * L) - 1) rtol = 1e-10
            # Ex. 8.4 case 3: the same in tension (eq. g)
            Kt = plane_block(_sf_K(FixedFixed, L, P, EI, 9.0, 0.0, 0.0), 1)
            Δt = (Kt[3:4, 3:4] \ [αf * P, 0])[1]
            @test Δt ≈ αf * L * (1 - tanh(k * L) / (k * L)) rtol = 1e-10
        end
        # Ex. 8.4 case 3 far into tension (P = 40 N_E): the tanh branch
        P = 40NE; k = sqrt(P / EI)
        Kt = plane_block(_sf_K(FixedFixed, L, P, EI, 9.0, 0.0, 0.0), 1)
        @test (Kt[3:4, 3:4] \ [0.01P, 0])[1] ≈ 0.01L * (1 - tanh(k * L) / (k * L)) rtol = 1e-10
    end

    @testset "T9 (kernel): releases vs the condensed oracle" begin
        L = 3.0
        for p in 1:2, Φv in (0.0, 0.5, 3.0)
            EIz, EIy = p == 1 ? (2.0, 9.0) : (9.0, 2.0)
            EI = 2.0
            S = _sf_S(EI, Φv, L)
            NE = π^2 * EI / L^2
            Pc = 4NE / (1 + π^2 * Φv / 3)                  # first clamped load (A.8)
            for N in (-0.9Pc, -0.5Pc, -1e-7NE, 1e-7NE, 0.3NE, 20NE)
                Ko, _ = oracle_plane(EI, S, N, L)
                for (R, rel) in ((FixedFree, (4,)), (_SF.FixedFreeTorsion, (4,)), (FreeFixed, (2,)),
                                 (_SF.FreeFixedTorsion, (2,)), (_SF.FreeFree, (2, 4)), (_SF.Joist, (2, 4)))
                    Kc = Ko
                    for c in rel
                        Kc = condense4(Kc, c)
                    end
                    Kp = plane_block(_sf_K(R, L, N, EIz, EIy, Φv, Φv), p)
                    @test Float64(maximum(abs, big.(Kp) - Kc)) <= 1e-12 * Float64(maximum(abs, Ko))
                end
            end
        end
    end

    @testset "range: −N ≥ S throws :indefinite naming the element" begin
        L, EI, Φv = 3.0, 2.0, 1.0
        S = 12EI / (Φv * L^2)
        err = try
            _SF._local_ΔK!(zeros(12, 12), FixedFixed, L, -1.0001S, (EI, EI), (Φv, Φv), "(id :col7)")
            nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :indefinite
        @test occursin("(id :col7)", sprint(showerror, err))
        @test_throws AsapAnalysisError _SF._local_ΔK!(zeros(12, 12), _SF.FreeFree, L, -S, (EI, EI), (Φv, Φv), :t)
        # Bernoulli–Euler and tension have no limit
        @test all(isfinite, _SF._local_ΔK!(zeros(12, 12), FixedFixed, L, 1e9, (EI, EI), (Φv, Φv), :t))
    end

    @testset "duals: ∂K/∂N vs BigFloat central difference" begin
        L = 3.0
        for p in 1:2, Φv in (0.0, 0.7), N in (-3.0, -1.0, -1e-4, 1e-4, 2.0, 60.0)
            EIz, EIy = p == 1 ? (2.0, 9.0) : (9.0, 2.0)
            S = _sf_S(2.0, Φv, L)
            d = plane_block(ForwardDiff.derivative(n -> _sf_K(FixedFixed, L, n, EIz, EIy, Φv, Φv), N), p)
            h = big(1e-25)
            fd = (oracle_plane(2.0, S, big(N) + h, L)[1] - oracle_plane(2.0, S, big(N) - h, L)[1]) / (2h)
            @test Float64(maximum(abs, big.(d) - fd)) <= 1e-12 * Float64(maximum(abs, fd))
        end
    end

    end # setprecision
end
