# [2014]'s flat-plate convergence studies and the exact relations of the A-44 piece-5
# system report (design note docs/mitc3plus_plan.md §9.3, §9.7, Q13; report
# docs/mitc3plus_report.md). Every window here was written in the report (§1) and
# committed before any run (7477fb4); none was edited after. A window the run missed
# is kept as `@test_broken` with the measured value, and is explained in report §3.
#
# [2014] Lee, Lee & Bathe, Computers and Structures 138 (2014) 12–23, corpus
# `lee-lee-bathe-2014-mitc3plus` (PDF page = printed − 11). [2014] prints no numbers for
# these problems (plots only, MITC9 references not given), and no independent clamped-
# or skew-plate value is in the corpus, so every reference below is an **Asap fine-mesh
# fallback (N = 256), not an independent reference** (Q13).
#
# Runtime ~30 s. The judgment sweeps (t/L, distortion, κ, needles, slivers, folded-plate
# bending) run in mitc3plus_report_study.jl, whose output is the report's §2.

using Test
using Asap
using LinearAlgebra

include("mitc3plus_problems.jl")

@testset "MITC3+ benchmarks ([2014] plates, report §1)" begin
    TS = (1e-2, 1e-3, 1e-4)

    @testset "test-only kernel equals production at d = MITC3PLUS_D" begin
        for X in ([0.0 0.0 0.0; 1.0 0.0 0.0; 0.0 1.0 0.0], [0.0 0.0 0.0; 2.0 0.3 0.1; 0.7 1.6 -0.2])
            nodes = ntuple(i -> Asap.Node(X[i, :], :free), 3)
            el = ShellTri3(nodes, 0.01, P5_E, P5_ν); Asap.process!(el)
            K = Asap.local_K(el)
            @test norm(p5_local_K_d(el, Asap.MITC3PLUS_D) - K) <= 1e-14 * norm(K)
        end
    end

    @testset "clamped square plate ([2014] Fig. 7)" begin
        Ns = (4, 8, 16, 32, 64)
        ref = Dict((p, t) => clamped_run(256, t; pattern = p) for p in (:a, :b) for t in TS)
        run = Dict((p, t, N) => clamped_run(N, t; pattern = p) for p in (:a, :b) for t in TS for N in Ns)
        e(p, t, N) = abs(run[(p, t, N)].w - ref[(:a, t)].w) / abs(ref[(:a, t)].w)
        ec(p, t, N) = abs(run[(p, t, N)].c - ref[(:a, t)].c) / abs(ref[(:a, t)].c)
        for p in (:a, :b), t in TS
            # W1: order 2 in deflection.
            @test 2.0 <= e(p, t, 4) / e(p, t, 8) <= 6.0
            for N in (8, 16, 32)
                ρ = e(p, t, N) / e(p, t, 2N)
                if (p, t, N) == (:a, 1e-4, 32)
                    @test_broken 3.0 <= ρ <= 5.0     # measured 5.23 (report §3, M1)
                else
                    @test 3.0 <= ρ <= 5.0
                end
                @test 3.0 <= ec(p, t, N) / ec(p, t, 2N) <= 5.0   # compliance proxy
            end
            # W3: size of the constant.
            @test all(e(p, t, N) * N^2 <= 2 for N in (8, 16, 32, 64))
            # W5 (derived): normalised compliance non-increasing as t decreases.
        end
        for p in (:a, :b), N in Ns
            c1, c2, c3 = (run[(p, t, N)].c for t in TS)
            @test c1 >= c2 * (1 - 1e-12) && c2 >= c3 * (1 - 1e-12)
        end
        # W2: C independent of thickness.
        for p in (:a, :b), N in (16, 32, 64)
            C = [e(p, t, N) * N^2 for t in TS]
            @test maximum(C) / minimum(C) <= 2.0
        end
        # W4: no locking at the reference; W6: both patterns reach the same reference.
        @test abs(ref[(:a, 1e-3)].w - ref[(:a, 1e-4)].w) / abs(ref[(:a, 1e-4)].w) <= 1e-3
        @test all(abs(ref[(:a, t)].w - ref[(:b, t)].w) / abs(ref[(:a, t)].w) <= 1e-3 for t in TS)
    end

    @testset "60° skew plate ([2014] Fig. 9): order 1 expected (corner singularity)" begin
        Ns = (8, 16, 32, 64, 128)
        ref = Dict(t => skew_run(256, t) for t in TS)
        run = Dict((t, N) => skew_run(N, t) for t in TS for N in Ns)
        e(t, N) = abs(run[(t, N)].w - ref[t].w) / abs(ref[t].w)
        for t in TS, N in (16, 32, 64)
            ρ = e(t, N) / e(t, 2N)
            if N == 64 && t != 1e-2
                @test_broken 1.6 <= ρ <= 3.0         # measured 3.12, 3.23 (report §3, M2)
            else
                @test 1.6 <= ρ <= 3.0
            end
        end
        for N in (32, 64, 128)
            C = [e(t, N) * N for t in TS]
            if N == 128
                @test_broken maximum(C) / minimum(C) <= 2.0   # measured 2.11 (report §3, M2)
            else
                @test maximum(C) / minimum(C) <= 2.0
            end
        end
        for N in Ns
            c1, c2, c3 = (run[(t, N)].c for t in TS)
            @test c1 >= c2 * (1 - 1e-12) && c2 >= c3 * (1 - 1e-12)
        end
    end

    @testset "d (test-only kernel)" begin
        # Twist eigenvalue ∝ d² ([2014] Fig. 4(a) triangle, Table 3 setting, PDF p. 5).
        nodes = (Asap.Node([0.0, 0.0, 0.0], :free), Asap.Node([1.0, 0.0, 0.0], :free),
                 Asap.Node([0.0, 1.0, 0.0], :free))
        el = ShellTri3(nodes, 1e-4, P5_E, P5_ν; κ = 1.0, drilling_scale = 0.0); Asap.process!(el)
        keep = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
        v = zeros(18)
        for (i, (x, y)) in enumerate(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
            v[6(i - 1) + 4] = x - 1 / 3; v[6(i - 1) + 5] = y - 1 / 3   # (θx, θy) = k(x − xc, y − yc)
        end
        v = v[keep] / norm(v[keep])
        function λtwist(d)
            F = eigen(Symmetric(p5_local_K_d(el, d)[keep, keep]))
            return F.values[argmax(abs.(F.vectors' * v))]
        end
        λ0 = λtwist(1e-4)
        @test abs(λtwist(1e-2) / λ0 / 1e4 - 1) <= 0.05
        # Plate: the window assumed the ĉ term is O(d²) alone; it is O(d²(h/t)²).
        w(d) = clamped_run(16, 1e-3; d = d).w
        @test_broken abs(w(1e-2) / w(1e-4) - 1) <= 1e-3   # measured 2.73e-3 (report §3, M3)
    end

    @testset "drilling: in-plane monotone, plate decoupled (derived)" begin
        wfix = clamped_run(16, 1e-3).w
        for s in (0.1, 1.0, 10.0)
            @test abs(clamped_run(16, 1e-3; fix_inplane = false, drilling_scale = s).w / wfix - 1) <= 1e-9
        end
    end

    @testset "warped mesh: first-order change of w vanishes (derived)" begin
        hashu(k) = 2 * mod(sin(12.9898 * k) * 43758.5453, 1.0) - 1
        function warped(δ)
            m = clamped_mesh(16)
            for k in axes(m.X, 1)
                x, y = m.X[k, 1], m.X[k, 2]
                (x < 1e-9 || y < 1e-9 || abs(x - 1) < 1e-9 || abs(y - 1) < 1e-9) && continue
                m.X[k, 3] = δ / 16 * hashu(k)
            end
            u, _, _ = p5_solve(m, 1e-2; bc = clamped_bc, fix_inplane = false)
            return u[6(p5_node(m, 1.0, 1.0) - 1) + 3]
        end
        w0 = warped(0.0)
        Δ3, Δ2 = warped(1e-3) - w0, warped(1e-2) - w0
        @test abs(Δ3) / abs(Δ2) <= 0.02
        @test abs(Δ2 / w0) <= 0.02
    end

    @testset "unsymmetric laminate: z → −z flips B (derived)" begin
        P = (E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, G13 = 7.17e9, G23 = 3.0e9)
        ply(t, θ) = Ply("T300", P.E1, P.E2, P.G12, P.ν12, t, θ; G13 = P.G13, G23 = P.G23)
        run(lam) = p5_solve(clamped_mesh(16), 0.1; bc = clamped_bc, fix_inplane = false,
                            laminate = lam, q = 1e3)[1]
        uu = run(Laminate("0/45/-30", [ply(0.03, 0.0), ply(0.05, 45.0), ply(0.02, -30.0)]))
        uf = run(Laminate("-30/45/0", [ply(0.02, -30.0), ply(0.05, 45.0), ply(0.03, 0.0)]))
        us = run(Laminate("0/90/90/0", [ply(0.025, 0.0), ply(0.025, 90.0), ply(0.025, 90.0), ply(0.025, 0.0)]))
        W = 3:6:length(uu); U = sort([1:6:length(uu); 2:6:length(uu)])
        @test maximum(abs.(uu[W] - uf[W])) <= 1e-10 * maximum(abs.(uu[W]))
        @test maximum(abs.(uu[U] + uf[U])) <= 1e-10 * maximum(abs.(uu[U]))
        @test maximum(abs.(uu[U])) > 1e-4 * maximum(abs.(uu[W]))       # B acts
        @test maximum(abs.(us[U])) <= 1e-10 * maximum(abs.(us[W]))    # symmetric: no coupling
    end
end
