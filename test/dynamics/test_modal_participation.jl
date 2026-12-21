# B6.low-rank-public: `modal_participation` against independent values.
#
# Oracle 1, hand calculation of the discrete problem. One element of a fixed-free axial
# bar (only the tip's ux free, M = ρAL·[2 1; 1 2]/6 consistent, diag(1/2, 1/2)·ρAL lumped):
#   lumped:     M_ff = ρAL/2, B_f = M r = ρAL/2, φ = 1/√M_ff, Γ² = B_f²/M_ff = ρAL/2;
#   consistent: M_ff = ρAL/3, B_f = (1/3 + 1/6)ρAL = ρAL/2 (the supported node's coupling),
#               Γ² = (1/4)/(1/3) ρAL = 3ρAL/4.
# `total` equals Γ² here (one mode), and for N lumped elements the free mass ρAL(1 − 1/(2N)).
#
# Oracle 2, the continuum closed form, integrated by hand (no source page cited or needed).
# The uniform fixed-free bar has modes φ_n = sin((2n−1)πx/2L); with φ_n mass-normalised,
# Γ_n² = ρA (∫φ_n dx)² / ∫φ_n² dx = ρA (2L/((2n−1)π))² / (L/2) = 8/((2n−1)²π²) · ρAL.
# The FE value converges to it: consistent mass at O(h⁴) here, lumped mass at O(h²).
#
# Mutations the tests catch (checked 20 Dec 2026, results in the report): mass = Γ instead
# of Γ² (every value test); Γ without the supported-node coupling M_fr r_r (the consistent
# one-element value 0.75 → 0.667 and the existing consistent-column test in
# test_eigen_sensitivities.jl); a wrong `total` (the sum-over-modes tests).

@testset "modal_participation against the one-element hand calculation and the bar closed form" begin
    A, ρ, E, L = 0.01, 7850.0, 200e9, 3.0
    sec = Section(; A = A, E = E, G = 80e9, Iz = 2e-5, Iy = 1e-5, J = 1e-5, ρ = ρ)
    function bar(N)
        nodes = [Node([L * (i - 1) / N, 0.0, 0.0], i == 1 ? :fixed : [true, false, false, false, false, false])
                 for i in 1:N+1]
        m = Model(nodes, [Element(nodes[i], nodes[i+1], sec) for i in 1:N], Asap.AbstractLoad[])
        process!(m)
        return m
    end
    M0 = ρ * A * L
    part(N, type, nm) = (m = bar(N); r = modal_analysis(m; n_modes = nm, mass_type = type);
                         modal_participation(m, r))

    @testset "one element: the hand-calculated discrete values (rtol 1e-12)" begin
        p = part(1, MASS_LUMPED, 1)
        @test p.mass[1, 1] ≈ M0 / 2 rtol = 1e-12
        @test p.gamma[1, 1]^2 ≈ M0 / 2 rtol = 1e-12
        @test p.total[1] ≈ M0 / 2 rtol = 1e-12
        p = part(1, MASS_CONSISTENT, 1)
        @test p.mass[1, 1] ≈ 3M0 / 4 rtol = 1e-12
        @test p.total[1] ≈ 3M0 / 4 rtol = 1e-12
        @test p.gamma[:, 2:3] == zeros(1, 2) && p.total[2:3] == [0.0, 0.0]   # nothing along y, z
    end

    @testset "all modes sum to total; lumped total is the free mass ρAL(1 − 1/2N)" begin
        for N in (4, 10), type in (MASS_CONSISTENT, MASS_LUMPED)
            p = part(N, type, N)
            @test sum(p.mass[:, 1]) ≈ p.total[1] rtol = 1e-10
            type === MASS_LUMPED && @test p.total[1] ≈ M0 * (1 - 1 / 2N) rtol = 1e-12
        end
    end

    @testset "against the closed form 8/((2n−1)²π²)·ρAL" begin
        exact(n) = 8 / ((2n - 1)^2 * π^2) * M0
        err(N, type) = (p = part(N, type, 3); [abs(p.mass[n, 1] / exact(n) - 1) for n in 1:3])
        # Consistent mass, 40 elements. Measured (20 Dec 2026): 2.3e-8, 1.9e-6, 1.5e-5.
        e = err(40, MASS_CONSISTENT)
        @test e[1] < 1e-6 && e[2] < 2e-5 && e[3] < 2e-4
        # Lumped mass: second-order. Measured at 40 elements 2.6e-4, 2.3e-3, 6.4e-3, and
        # halving h divides each by 4.0.
        e40, e80 = err(40, MASS_LUMPED), err(80, MASS_LUMPED)
        @test e40[1] < 5e-4 && e40[2] < 5e-3 && e40[3] < 1e-2
        @test all(3.8 .< e40 ./ e80 .< 4.2)
    end
end
