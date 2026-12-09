#=
Geometric stiffness of members released in bending at both ends (register A-50)
================================================================================

A `:freefree` or `:joist` member carries its axial force N between two hinges, so its
transverse displacement is linear between its ends and its geometric stiffness is the
chord form (N/L)[1 −1; −1 1] on each transverse translation pair, nothing on the rotations
(Wilson & Habibullah 1987, Eq. 7, `wilson-habibullah-1987-pdelta` PDF p. 6). The cubic
form (6N/5L, rotational terms) is wrong for these members in both directions: in
compression it understates the buckling load (5/6 below), in tension it overstates the
lateral restraint a tie gives.

Oracles are hand values:
- braced bar: a pin-pin column of length L, top held laterally by a pin-pin bar of axial
  stiffness k = E A_h / L_h, buckles in the sway mode at P_cr = k L, so λ = k L / P;
- hanger: a beam pinned at both ends hangs at mid-span from a vertical pin-pin rod of
  length L_r in tension N; a lateral force H at mid-span meets the beam's lateral stiffness
  48 E I_weak / L_b³ and the rod's N / L_r, so one (S + K_G) solve gives
  u_y = H / (48 E I_weak / L_b³ + N / L_r).
=#

using Test
using Asap
using LinearAlgebra

const _RG_E = 200e9   # Pa

function _rg_braced()
    L, Lh, Av, Ah, P = 3.0, 2.0, 0.01, 2.0e-4, 1.0e5          # m, m, m², m², N
    s(A) = Section(A, _RG_E, 80e9, 1e-6, 1e-6, 1e-6, 7850.0)
    base = Node([0.0, 0.0, 0.0], :fixed)
    top = Node([0.0, 0.0, L], [true, false, true, false, false, false])
    anchor = Node([Lh, 0.0, L], :fixed)
    els = [Element(base, top, s(Av); release = :freefree), Element(top, anchor, s(Ah); release = :freefree)]
    m = Model([base, top, anchor], els, [NodeForce(top, [0.0, 0.0, -P])])
    return m, (_RG_E * Ah / Lh) * L / P
end

function _rg_hanger(release)
    Lb, Lr, Iweak, Arod, Q, H = 8.0, 3.0, 1e-8, 5e-4, 100e3, 1e3   # m, m, m⁴, m², N, N
    e1 = Node([0.0, 0.0, 0.0], [false, false, false, false, true, true])
    e2 = Node([Lb, 0.0, 0.0], [false, false, false, false, true, true])
    mid = Node([Lb / 2, 0.0, 0.0], :free)
    anc = Node([Lb / 2, 0.0, Lr], :fixed)
    bm = Section(0.01, _RG_E, 80e9, 2e-4, Iweak, 1e-6, 7850.0)
    rod = Section(Arod, _RG_E, 80e9, 1e-9, 1e-9, 2e-9, 7850.0)
    els = [Element(e1, mid, bm), Element(mid, e2, bm), Element(mid, anc, rod; release = release)]
    m = Model([e1, e2, mid, anc], els, [NodeForce(mid, [0.0, H, -Q])])
    return m, mid, (; Lb, Lr, Iweak, H)
end

@testset "Geometric stiffness of members released at both ends" begin
    @testset "local form: chord terms only" begin
        L, N = 2.5, -3.0e4
        for R in (Asap.FreeFree, Asap.Joist)
            K = local_geometric_stiffness(R, L, N)
            @test K[2, 2] == K[8, 8] == K[3, 3] == K[9, 9] == N / L
            @test K[2, 8] == K[8, 2] == K[3, 9] == K[9, 3] == -N / L
            @test count(!iszero, K) == 8
        end
        @test local_geometric_stiffness(Asap.FixedFixed, L, N) == local_geometric_stiffness(L, N)
    end

    @testset "braced bar buckles at λ = k L / P" begin
        m, λ_hand = _rg_braced()
        b = solve_buckling!(m; n = 1)
        @test isapprox(b.load_factors[1], λ_hand; rtol = 1e-10)
    end

    @testset "hanger: one (S + K_G) solve gives H / (48 E I / L_b³ + N / L_r)" begin
        for release in (:freefree, :joist)
            m, mid, p = _rg_hanger(release)
            solve!(m)
            N = -m.frame_elements[3].forces[1]                 # rod axial force, tension positive
            @test N > 0
            f = factor_stiffness(m; geometric_stiffness = assemble_geometric_stiffness(m))
            u = full_displacements(f, reshape(solve(f, load_matrix(m, f, [m.loads])), :, 1))[:, 1]
            uy_hand = p.H / (48 * _RG_E * p.Iweak / p.Lb^3 + N / p.Lr)
            @test isapprox(u[mid.globalID[2]], uy_hand; rtol = 1e-9)
        end
    end
end
