# ShellTri3 with a ply-stack ShellSection on the MITC3+ kernel (register A-44 piece 3,
# ported from CompositeShellTri3 to the stiffness-form section, 16 Dec 2026; design note
# docs/mitc3plus_plan.md §4.3, §9.1, Q7).
#
# Sources: [2014] Lee, Lee & Bathe, "The MITC3+ shell element and its performance",
# Computers and Structures 138 (2014) 12–23 (corpus `lee-lee-bathe-2014-mitc3plus`);
# [2004] Lee & Bathe, "Development of MITC isotropic triangular shell finite elements",
# Computers and Structures 82 (2004) 945–962 (corpus `lee-bathe-2004-mitc3`). Pages are
# PDF pages.
#
# ENGINEERING JUDGMENT (note Q7): neither paper covers laminates. The tests below are the
# papers' basic tests (zero energy modes, isotropy, membrane and bending patch tests;
# [2004] §5.1, PDF pp. 11–12; [2014] §3, PDF p. 4) run on an unsymmetric laminate, plus
# the derived facts of note §4.3. Every tolerance is ENGINEERING JUDGMENT (note §9
# preamble) unless marked exact or derived.
#
# Material axes: the laminate's ply angles are measured from the x axis of the
# coordinates the element is given (`ecoords_e`). Here the coordinates are set directly
# (one fixed planar frame), so the material axes are the same for every element and
# every node numbering.

using Test
using Asap
using LinearAlgebra
using Unitful

# Unsymmetric laminate [0 / 45 / −30] (bottom to top), unequal plies, t = 0.1 m:
# A, B, D all full (A16, B16, D16 ≠ 0), H full (G13 ≠ G23 and a 45° ply). Thick enough
# that bending is not lost under membrane at the 1e-12 eigenvalue threshold (note §9).
const _CM_PLY = (E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, G13 = 7.17e9, G23 = 3.0e9)
_cm_ply(t, θ) = (; t, θ, ρ = 0.0, _CM_PLY...)    # θ in rad
const _CM_PLIES = [_cm_ply(0.03, 0.0), _cm_ply(0.05, π / 4), _cm_ply(0.02, -π / 6)]
const _CM_UNSYM = _angle_ply_section(_CM_PLIES)   # angle plies: As of the test helper (A-753)
const _CM_P090 = [_cm_ply(0.03, 0.0), _cm_ply(0.05, π / 2), _cm_ply(0.02, 0.0)]

const _CM_GENERAL = [0.0 0.0; 2.0 0.3; 0.7 1.6]   # m
const _CM_FIG4A   = [0.0 0.0; 1.0 0.0; 0.0 1.0]   # [2014] Fig. 4(a), L = 1 (PDF p. 3)
const _CM_OBTUSE  = [0.0 0.0; 2.0 0.0; 1.6 0.4]   # obtuse at node 3
const _CM_MEM = [1, 2, 7, 8, 13, 14]                # u, v of the three corners

"""A ShellTri3 on section `lam` whose element-frame coordinates are `ec` (3×2, m) as given:
element axes = global X, Y, Z, and the section's axes the same (material_axis X)."""
function _cm_elem(ec, lam)
    nodes = ntuple(i -> Node(ustrip.(u"m", [ec[i, 1] * u"m", ec[i, 2] * u"m", 0.0u"m"]), :free), 3)
    elem = ShellTri3(nodes, lam; material_axis = (1.0, 0.0, 0.0))
    elem.LCS .= [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    elem._ecoords_e .= ec
    elem.area = Asap._tri_jacobian(ec)[5] / 2
    return elem
end

"""The uncondensed 20×20 (upper triangle, no drilling) and its gradN: the steps of
`_shell_local_K` before the condensation (membrane, MITC3+ bending and shear, coupling)."""
function _cm_K20(ec, lam)
    gradN = zeros(3, 2)
    Asap._compute_gradN_Ae!(gradN, ec)
    Ae = Asap._tri_jacobian(ec)[5] / 2
    K20 = zeros(20, 20)
    Bm, Bb = zeros(3, 18), zeros(3, 18)
    Asap._Bmmat!(Bm, gradN)
    Asap._add_btdb!(K20, Bm, Ae, Matrix(lam.A), zeros(3, 18))
    Asap._add_mitc3plus_bending_shear!(K20, Bb, zeros(3, 18), zeros(2, 20), zeros(2, 20), zeros(1, 20),
                                       gradN, ec, Ae, Matrix(lam.D), Matrix(lam.As), Asap.MITC3PLUS_D)
    Asap._add_shell_coupling!(K20, Bm, Bb, Ae, Matrix(lam.B), nothing)
    return K20, gradN
end

"""Orthonormal basis of the six rigid modes on the 18 corner DOFs [u v w θx θy θz]×3."""
function _cm_rigid(ec)
    R = zeros(18, 6)
    for i in 1:3
        x, y = ec[i, 1], ec[i, 2]
        o = 6(i - 1)
        R[o + 1, 1] = 1; R[o + 2, 2] = 1; R[o + 3, 3] = 1          # translations
        R[o + 3, 4] = y; R[o + 4, 4] = 1                             # about x: w = y ω, θx = ω
        R[o + 3, 5] = -x; R[o + 5, 5] = 1                            # about y: w = −x ω, θy = ω
        R[o + 1, 6] = -y; R[o + 2, 6] = x; R[o + 6, 6] = 1           # about z: θz = ω
    end
    return Matrix(qr(R).Q)[:, 1:6]
end

@testset "Ply-stack ShellTri3 MITC3+ (A-44 piece 3)" begin

    # -------------------------------------------------------------------------
    # One isotropic ply ≡ the piece-1 kernel built directly with t·Dps, (t³/12)·Dps and
    # κGt·I. Derived: for one ply on z ∈ [−t/2, t/2], `ShellSection(plies)` gives
    # A = Q·t, B = Q·((t/2)² − (−t/2)²)/2 = 0, D = Q·(t³/8 + t³/8)/3 = Q·t³/12, and
    # As = (5/4)·G·(t − (4/3)(t³/4)/t²) = (5/6)·G·t, so κ = 5/6; Q of an isotropic ply
    # is Dps.
    # -------------------------------------------------------------------------
    @testset "Isotropic laminate ≡ MITC3+ kernel" begin
        E, ν, t = 3e10, 0.2, 0.1
        ec = _CM_GENERAL
        G = E / (2 * (1 + ν))
        lam = ShellSection([(; t, E1 = E, E2 = E, G12 = G, ν12 = ν, θ = 0.0, ρ = 0.0)])
        gradN = zeros(3, 2)
        _, Ae = Asap._compute_gradN_Ae!(gradN, ec)
        Dps = [1 ν 0; ν 1 0; 0 0 (1 - ν) / 2] .* (E / (1 - ν^2))
        Kr = zeros(20, 20)
        Bm = zeros(3, 18)
        Asap._Bmmat!(Bm, gradN)
        Asap._add_btdb!(Kr, Bm, Ae, t * Dps, zeros(3, 18))
        Asap._add_mitc3plus_bending_shear!(Kr, zeros(3, 18), zeros(3, 18), zeros(2, 20), zeros(2, 20),
            zeros(1, 20), gradN, ec, Ae, t^3 / 12 * Dps, (5 / 6) * G * t * Matrix(1.0I, 2, 2),
            Asap.MITC3PLUS_D)
        Kref = Asap._condense_bubble!(zeros(18, 18), Kr)
        K20, _ = _cm_K20(ec, lam)
        Kc = Asap._condense_bubble!(zeros(18, 18), K20)
        @test norm(Kc - Kref) <= 1e-12 * norm(Kref)
        Asap._add_equilibrated_drilling!(Kref, gradN, 1.0)
        @test norm(Asap.local_K(_cm_elem(ec, lam)) - Kref) <= 1e-12 * norm(Kref)
    end

    # -------------------------------------------------------------------------
    # B coupling with the bubble is zero (note §4.3, derived: ε₀ constant, ∫κ_bubble dA = 0
    # because f₄ = 0 on the boundary). Checked three ways: the integral itself (edge
    # midpoint rule, exact for the quadratic ∇f₄), the assembled 20×20, and the condensed
    # A and B corner blocks (exactly unchanged).
    # -------------------------------------------------------------------------
    @testset "B coupling with the bubble is zero" begin
        ec = _CM_GENERAL
        A, B, D = _CM_UNSYM.A, _CM_UNSYM.B, _CM_UNSYM.D
        @test maximum(abs, B) > 1e-3 * maximum(abs, A) * _CM_UNSYM.t   # unsymmetric
        K20, gradN = _cm_K20(ec, _CM_UNSYM)
        Ae = Asap._tri_jacobian(ec)[5] / 2
        # ∫∇f₄ dA, f₄ = 27λ₁λ₂λ₃: three edge midpoints, weight Ae/3 each.
        ∫∇f4 = zeros(2)
        for (λ1, λ2, λ3) in ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5))
            ∫∇f4 .+= (Ae / 3) * 27 .* (λ2 * λ3 .* gradN[1, :] .+ λ1 * λ3 .* gradN[2, :] .+ λ1 * λ2 .* gradN[3, :])
        end
        # Membrane–bubble coupling Ae·Bmᵀ·B·(∫κ_bubble/Ae); κ(θx = f₄) = (0, −f₄,y, −f₄,x),
        # κ(θy = f₄) = (f₄,x, 0, f₄,y) (`_Bbmat!` signs).
        Bm = zeros(3, 18)
        Asap._Bmmat!(Bm, gradN)
        κb = [0.0 ∫∇f4[1]; -∫∇f4[2] 0.0; -∫∇f4[1] ∫∇f4[2]]
        @test maximum(abs, Bm' * B * κb) <= 1e-14 * maximum(abs, K20)
        # The membrane–bending coupling itself is there (the test can fail).
        @test maximum(abs, K20[_CM_MEM, [3, 4, 5, 9, 10, 11, 15, 16, 17]]) > 1e-6 * maximum(abs, K20)
        Kc = Asap._condense_bubble!(zeros(18, 18), K20)
        @test Kc == Kc'                                    # exact: one triangle, mirrored
        K18 = Asap._complete_lt!(K20[1:18, 1:18])
        @test Kc[_CM_MEM, :] == K18[_CM_MEM, :]
        @test Kc[:, _CM_MEM] == K18[:, _CM_MEM]
    end

    # -------------------------------------------------------------------------
    # Zero-energy modes ([2004] PDF p. 11; [2014] PDF pp. 4–5): exactly six eigenvalues
    # |λ| ≤ 1e-12·λmax of the condensed element with drilling, and the six rigid modes
    # carry no energy, ‖K·R‖₂ ≤ 1e-12·λmax (R orthonormal).
    # -------------------------------------------------------------------------
    @testset "Zero-energy modes: $name" for (name, ec) in
            (("general", _CM_GENERAL), ("Fig. 4(a)", _CM_FIG4A), ("obtuse", _CM_OBTUSE))
        K = Asap.local_K(_cm_elem(ec, _CM_UNSYM))
        @test norm(K - K') <= 1e-15 * norm(K)   # drilling outer products round per entry
        λ = eigvals(Symmetric(K))
        @test count(x -> abs(x) <= 1e-12 * λ[end], λ) == 6
        @test opnorm(K * _cm_rigid(ec)) <= 1e-12 * λ[end]
        println("composite MITC3+ $name: λ7/λmax = ", λ[7] / λ[end])
    end

    # -------------------------------------------------------------------------
    # Isotropy ([2004] §5.1, PDF pp. 11–12, adapted per note §9.1): renumbering the nodes
    # cyclically (material axes fixed) gives the same element, ≤ 1e-11 relative; also the
    # 6×6 tip compliance with the two nodes of each edge clamped.
    # -------------------------------------------------------------------------
    @testset "Isotropy: cyclic renumbering" begin
        ec = _CM_GENERAL
        Kref = Asap.local_K(_cm_elem(ec, _CM_UNSYM))
        for perm in ([2, 3, 1], [3, 1, 2])
            K = Asap.local_K(_cm_elem(ec[perm, :], _CM_UNSYM))
            P = zeros(18, 18)                          # local DOFs ← physical DOFs
            for (inew, iold) in enumerate(perm), k in 1:6
                P[6(inew - 1) + k, 6(iold - 1) + k] = 1
            end
            Kp = P' * K * P
            @test norm(Kp - Kref) <= 1e-11 * norm(Kref)
            for free in 1:3
                f = 6(free - 1) .+ (1:6)
                Cref = inv(Kref[f, f])
                @test norm(inv(Kp[f, f]) - Cref) <= 1e-11 * norm(Cref)
            end
        end
    end

    # -------------------------------------------------------------------------
    # Membrane and bending patch tests ([2004] §5.1, PDF pp. 11–12, Fig. 11 mesh on PDF
    # p. 12: 10 × 10 square, interior nodes (2,2), (8,3), (8,7), (4,7); [2014] §3, PDF
    # p. 4: MITC3+ passes them). Unsymmetric laminate: a constant (ε₀, κ) carries
    # N = Aε₀ + Bκ and M = Bε₀ + Dκ; its consistent nodal loads are
    # F = Σₑ Aₑ·(Bmᵀ N + Bbᵀ M) (zero at the interior nodes: checked). The exact field
    # is imposed at the nodes and must satisfy K·d* = F: no residual at the interior nodes,
    # the consistent load at the boundary. With the six zero modes of each element being
    # the rigid modes (tested above), d* is then the solution under minimum supports, up
    # to a rigid motion, so every element recovers the constant field.
    #
    # Exact field (Kirchhoff, γ = 0), in Asap's kinematics u_x = u + zθy, u_y = v − zθx
    # and `_Bbmat!` (κxx = θy,x, κyy = −θx,y, κxy = θy,y − θx,x): θy = −w,x, θx = w,y,
    # so κ = (−w,xx, −w,yy, −2w,xy) and w = −½(κxx x² + κyy y² + κxy xy); membrane
    # u = εxx x + ½γxy y, v = εyy y + ½γxy x, whose spin ω = ½(v,x − u,y) = 0, so θz = 0.
    # Pass: ‖K·d* − F‖∞ ≤ 1e-12·‖F‖∞ (ENGINEERING JUDGMENT).
    # -------------------------------------------------------------------------
    @testset "Patch tests (Fig. 11 mesh), unsymmetric laminate: $name" for (name, ε0s, κs) in (
            ("membrane", [1e-4, -0.5e-4, 0.8e-4], zeros(3)),
            ("bending", zeros(3), [1e-3, -0.6e-3, 0.4e-3]),
            ("both", [1e-4, -0.5e-4, 0.8e-4], [1e-3, -0.6e-3, 0.4e-3]))
        X = [0.0 0.0; 10.0 0.0; 10.0 10.0; 0.0 10.0; 2.0 2.0; 8.0 3.0; 8.0 7.0; 4.0 7.0]
        tris = ((1, 2, 5), (2, 6, 5), (2, 3, 6), (3, 7, 6), (3, 8, 7),
                (3, 4, 8), (4, 5, 8), (4, 1, 5), (5, 6, 8), (6, 7, 8))
        @test sum(Asap._tri_jacobian(X[collect(tri), :])[5] / 2 for tri in tris) ≈ 100   # tiles the square
        A, B, D = _CM_UNSYM.A, _CM_UNSYM.B, _CM_UNSYM.D
        N, M = A * ε0s + B * κs, B * ε0s + D * κs
        dofs(tri) = vcat((6(n - 1) .+ (1:6) for n in tri)...)
        Kg = zeros(48, 48)
        F = zeros(48)
        for tri in tris
            ec = X[collect(tri), :]
            elem = _cm_elem(ec, _CM_UNSYM)
            gradN = zeros(3, 2)
            Asap._compute_gradN_Ae!(gradN, ec)
            Bm, Bb = zeros(3, 18), zeros(3, 18)
            Asap._Bmmat!(Bm, gradN)
            Asap._Bbmat!(Bb, gradN)
            Kg[dofs(tri), dofs(tri)] .+= Asap.local_K(elem)
            F[dofs(tri)] .+= elem.area .* (Bm' * N .+ Bb' * M)
        end
        @test maximum(abs, F[25:48]) <= 1e-12 * maximum(abs, F)   # nodes 5–8 interior
        d = zeros(48)
        for n in 1:8
            x, y = X[n, 1], X[n, 2]
            o = 6(n - 1)
            d[o + 1] = ε0s[1] * x + ε0s[3] * y / 2
            d[o + 2] = ε0s[2] * y + ε0s[3] * x / 2
            d[o + 3] = -(κs[1] * x^2 + κs[2] * y^2 + κs[3] * x * y) / 2
            d[o + 4] = -(κs[2] * y + κs[3] * x / 2)                    # θx = w,y
            d[o + 5] = κs[1] * x + κs[3] * y / 2                       # θy = −w,x
        end
        r = Kg * d - F
        println("composite MITC3+ $name patch: max|K d* − F| / max|F| = ", maximum(abs, r) / maximum(abs, F),
                ", interior ", maximum(abs, r[25:48]) / maximum(abs, F))
        @test maximum(abs, r) <= 1e-12 * maximum(abs, F)
    end

    # -------------------------------------------------------------------------
    # Laminate transverse shear H (the section's As, critic A1, A2).
    # A ply at angle θ (fibre at θ from x, the sense of the in-plane Q̄): its shear
    # stiffness in element axes Q̄ts must give γᵀQ̄tsγ = G13 for unit shear along the fibre
    # (m, n), G23 across it (−n, m), and no cross term, at every θ. One ply of thickness t
    # (θ = 0 or π/2; other angles are refused by the ply-stack constructor, A-753) has the
    # layered shear H = (5/6)·t·Q̄ts (`_layered_shear`, derived there). Exact up to rounding: 1e-14.
    # -------------------------------------------------------------------------
    @testset "Transverse shear H: ply angle" begin
        t = 0.1
        for θ in (0.0, π / 2, π / 4, π / 6, -π / 6)
            H = (5 / 6) * t * Asap._ply_Qts_bar(Asap._check_ply(_cm_ply(t, θ), 1))
            θ in (0.0, π / 2) && @test norm(ShellSection([_cm_ply(t, θ)]).As - H) <= 1e-14 * norm(H)
            f, c = [cos(θ), sin(θ)], [-sin(θ), cos(θ)]
            @test abs(f' * H * f - 5 / 6 * t * _CM_PLY.G13) <= 1e-14 * t * _CM_PLY.G13
            @test abs(c' * H * c - 5 / 6 * t * _CM_PLY.G23) <= 1e-14 * t * _CM_PLY.G13
            @test abs(f' * H * c) <= 1e-14 * t * _CM_PLY.G13
        end
    end

    # The shear correction is centred on the laminate mid-plane; the reference-surface
    # offset moves A, B, D only (shear stiffness does not depend on the reference surface).
    @testset "Transverse shear H: independent of the offset" begin
        E, ν, t = 3e10, 0.2, 0.1
        G = E / (2 * (1 + ν))
        for off in (0.0, 0.2t, 0.5t, t)
            Hi = ShellSection([(; t, E1 = E, E2 = E, G12 = G, ν12 = ν, θ = 0.0, ρ = 0.0)]; offset = off).As
            @test norm(Hi - 5 / 6 * G * t * I) <= 1e-14 * G * t
            Hu = ShellSection(_CM_P090; offset = off * _CM_UNSYM.t / t).As   # unsymmetric 0/90
            @test Hu == ShellSection(_CM_P090).As
        end
    end
end
