#=
Geometric stiffness of released members (register A-50)
=======================================================

Both ends released:

A `:freefree` or `:joist` member carries its axial force N between two hinges, so its
transverse displacement is linear between its ends and its geometric stiffness is the
chord form (N/L)[1 −1; −1 1] on each transverse translation pair, nothing on the rotations
(Wilson & Habibullah 1987, Eq. 7, `wilson-habibullah-1987-pdelta` PDF p. 6). The cubic
form (6N/5L, rotational terms) is wrong for these members in both directions: in
compression it understates the buckling load (5/6 below), in tension it overstates the
lateral restraint a tie gives.

Oracles are hand values:
- braced bar: a pin-pin column of length L, top held laterally by a pin-pin bar of axial
  stiffness k = E A_h / L_h, has a sway root at P_cr = k L, so λ = k L / P; and, as the
  exact element sees it (proposal 0062 §4.2), member roots at the column's own Euler loads
  m²π²EI/L² (McGuire, Gallagher & Ziemian 2e, Ex. 8.3 eq. (c), book p. 224, PDF 234) with
  zero nodal mode, below the sway root here; the chord form missed them;
- hanger: a beam pinned at both ends hangs at mid-span from a vertical pin-pin rod of
  length L_r in tension N; a lateral force H at mid-span meets the beam's lateral stiffness
  48 E I_weak / L_b³ and the rod's N / L_r, so one (S + K_G) solve gives
  u_y = H / (48 E I_weak / L_b³ + N / L_r).

One end released (`:fixedfree`, `:freefixed`, the `_torsion` variants; review step 3
area B): the propped-cantilever form. ENGINEERING JUDGMENT, no table in the corpus; the
oracles are
- the integral P ∫ N′ᵀN′ dx of the propped-cantilever shape functions, by Gauss
  quadrature here (independent of the closed form in the source);
- the cubic form condensed with the map the elastic released stiffness implies,
  u_c = −K_cc⁻¹ K_cr u_r from Asap's fixed-fixed K (consistency with the elastic K);
- one element with only θ₁ free (base rotation free, top hinged by the release, top held
  laterally) is a pin-ended column: the exact element gives Euler's π²EI/L² (McGuire Ex.
  8.3 eq. (c)); the propped-cantilever shape's Rayleigh quotient was 15 EI/L² and the
  cubic form 22.5 EI/L²;
- a fixed–pinned column (hinge by release at the top) buckles at the exact
  P_cr = x² EI/L², x = 4.4934094579 the first positive root of tan x = x (hand: the
  column equation v⁗ + k² v″ = 0, k² = P/EI, with v(0) = v′(0) = v(L) = v″(L) = 0
  gives tan kL = kL), at every mesh (the exact element; the cubic pencil converged to it
  from above as h⁴).
=#

using Test
using Asap
using Asap: solve!   # internal (0067: not exported)
using LinearAlgebra

const _RG_E = 200e9   # Pa

function _rg_braced()
    L, Lh, Av, Ah, P = 3.0, 2.0, 0.01, 2.0e-4, 1.0e5          # m, m, m², m², N
    s(A) = Section(; A = A, E = _RG_E, G = 80e9, Iz = 1e-6, Iy = 1e-6, J = 1e-6, ρ = 7850.0)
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
    bm = Section(; A = 0.01, E = _RG_E, G = 80e9, Iz = 2e-4, Iy = Iweak, J = 1e-6, ρ = 7850.0)
    rod = Section(; A = Arod, E = _RG_E, G = 80e9, Iz = 1e-9, Iy = 1e-9, J = 2e-9, ρ = 7850.0)
    els = [Element(e1, mid, bm), Element(mid, e2, bm), Element(mid, anc, rod; release = release)]
    m = Model([e1, e2, mid, anc], els, [NodeForce(mid, [0.0, H, -Q])])
    return m, mid, (; Lb, Lr, Iweak, H)
end

@isdefined(cubic_local_Kg) || include(joinpath(@__DIR__, "cubic_kg_oracle.jl"))   # the cubic K_G of A-95 (0062 §7: an oracle in test/)

@testset "Geometric stiffness of members released at both ends" begin
    @testset "local form: chord terms only" begin
        L, N = 2.5, -3.0e4
        for R in (Asap.FreeFree, Asap.Joist)
            K = cubic_local_Kg(R, L, N, (0.0, 0.0))
            @test K[2, 2] == K[8, 8] == K[3, 3] == K[9, 9] == N / L
            @test K[2, 8] == K[8, 2] == K[3, 9] == K[9, 3] == -N / L
            @test count(!iszero, K) == 8
        end
    end

    @testset "braced bar: sway root at λ = k L / P, member roots at the column's Euler loads" begin
        m, λ_hand = _rg_braced()
        L, EI, P = 3.0, _RG_E * 1e-6, 1.0e5
        λe = π^2 * EI / (L^2 * P)                   # ≈ 2.19 ≪ λ_hand = 600
        # m²λe for m = 1…16 in both planes (Iz = Iy) lie below λ_hand: 32 member roots first
        b = solve_buckling!(m; n = 34)
        @test b.load_factors[1:2] ≈ [λe, λe] rtol = 1e-10
        @test b.members[1:2] == [1, 1]              # the column, nodal mode zero
        @test all(iszero, b.mode_shapes[:, 1:2])
        below = b.load_factors .< λ_hand * (1 - 1e-9)
        @test count(below) == 32 && all(==(1), b.members[below])
        @test b.load_factors[below] ≈ [m^2 * λe for m in 1:16 for _ in 1:2] rtol = 1e-10
        k = findfirst(==(0), b.members)              # the first nodal root: the sway
        @test k == 33 && isapprox(b.load_factors[k], λ_hand; rtol = 1e-10)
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

"""Propped-cantilever shape-function derivatives on [0, L]: columns are the unit DOFs
(v at the fixed end, v′ at the fixed end, v at the hinge); `hinge_end` 2 (hinge at L) or 1
(hinge at 0). Returns x -> N′(x) as a 3-vector."""
function _rg_propped_dN(L, hinge_end)
    # cubic a + bx + cx² + dx³; rows: the three kinematic conditions and v″ = 0 at the hinge
    rows = hinge_end == 2 ?
        [1 0 0 0; 0 1 0 0; 1 L L^2 L^3; 0 0 2 6L] :     # v(0), v′(0), v(L), v″(L)
        [1 L L^2 L^3; 0 1 2L 3L^2; 1 0 0 0; 0 0 2 0]    # v(L), v′(L), v(0), v″(0)
    C = rows \ Matrix(1.0I, 4, 4)
    return x -> [C[2, j] + 2C[3, j] * x + 3C[4, j] * x^2 for j in 1:3]
end

"""P ∫₀ᴸ N′ᵀN′ dx by 8-point Gauss–Legendre (exact for the quartic integrand)."""
function _rg_gauss_integral(dN, L, P)
    n = 8
    β = [k / sqrt(4k^2 - 1) for k in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), β))
    K = zeros(3, 3)
    for (ξ, w) in zip(E.values, 2 .* E.vectors[1, :] .^ 2)
        g = dN(L * (ξ + 1) / 2)
        K .+= P * (L / 2) * w .* (g * g')
    end
    return K
end

@testset "Geometric stiffness of members released at one end (A-50)" begin
    L, N = 3.7, -2.3e4
    for (R, hinge) in ((Asap.FixedFree, 2), (Asap.FixedFreeTorsion, 2),
                       (Asap.FreeFixed, 1), (Asap.FreeFixedTorsion, 1))
        K = cubic_local_Kg(R, L, N, (0.0, 0.0))
        Kq = _rg_gauss_integral(_rg_propped_dN(L, hinge), L, N)
        @testset "$R: closed form = Gauss integral of the propped-cantilever shape" begin
            for (v1, θ1, v2, θ2, s) in ((2, 6, 8, 12, 1.0), (3, 5, 9, 11, -1.0))
                # DOFs in the quadrature's order (v_fixed, v′_fixed, v_hinge); θ = s·v′
                vf, θf, vh, θh = hinge == 2 ? (v1, θ1, v2, θ2) : (v2, θ2, v1, θ1)
                idx = (vf, θf, vh); sg = (1.0, s, 1.0)
                for a in 1:3, b in 1:3
                    @test isapprox(K[idx[a], idx[b]], sg[a] * sg[b] * Kq[a, b];
                                   rtol = 1e-12, atol = 1e-12 * abs(N))
                end
                @test all(iszero, K[θh, :]) && all(iszero, K[:, θh])   # the released rotation
            end
            @test count(!iszero, K) == 18                               # 9 per plane
            @test K == K'
        end
        @testset "$R: = cubic form condensed with the elastic released map" begin
            Kff = Asap._frame_local_K(Asap.FixedFixed, L, 200e9, 80e9, 0.01, 3e-5, 1e-5, 1e-6, Inf, Inf)
            c = collect(Asap._released_dofs(R)); r = setdiff(1:12, c)
            T = zeros(12, length(r)); T[r, :] = Matrix(1.0I, length(r), length(r))
            T[c, :] = -(Kff[c, c] \ Kff[c, r])
            Kc = T' * cubic_local_Kg(L, N, (0.0, 0.0)) * T
            @test isapprox(Kc, K[r, r]; rtol = 1e-10, atol = 1e-10 * abs(N))
        end
    end

    E, I_, A = 200e9, 2e-6, 0.01
    sec = Section(; A = A, E = E, G = 80e9, Iz = I_, Iy = I_, J = 1e-6, ρ = 7850.0)
    @testset "one element, θ₁ only: λ = π² EI / (L² P) (the cubic form gave 22.5 EI/(L² P))" begin
        H, P = 4.0, 1.0e5
        a = Node([0.0, 0.0, 0.0], [false, false, false, false, true, false])   # θ_Y free
        b = Node([0.0, 0.0, H], [false, false, true, false, false, false])     # u_Z free
        m = Model([a, b], [Element(a, b, sec; release = :fixedfree)], [NodeForce(b, [0.0, 0.0, -P])])
        λ = solve_buckling!(m; n = 1).load_factors[1]
        @test isapprox(λ, π^2 * E * I_ / (H^2 * P); rtol = 1e-10)
    end

    @testset "fixed–pinned column (hinge by release): x² EI/L² at every mesh" begin
        H, P = 4.0, 1.0e5
        x = 4.493409457909064                       # first positive root of tan x = x
        @test abs(tan(x) - x) < 1e-9
        Pcr = x^2 * E * I_ / H^2
        errs = Float64[]
        for ne in (2, 4, 8, 16)
            nodes = [Node([0.0, 0.0, H * i / ne], i == 0 ? :fixed :
                          i == ne ? [false, false, true, false, false, false] :
                                    [true, false, true, false, true, false]) for i in 0:ne]
            els = [Element(nodes[i], nodes[i + 1], sec; release = i == ne ? :fixedfree : :fixedfixed)
                   for i in 1:ne]
            m = Model(nodes, els, [NodeForce(nodes[end], [0.0, 0.0, -P])])
            push!(errs, solve_buckling!(m; n = 1).load_factors[1] * P / Pcr - 1)
        end
        @test all(e -> abs(e) <= 1e-10, errs)       # exact at every mesh (0062 §9 T3)
    end
end
