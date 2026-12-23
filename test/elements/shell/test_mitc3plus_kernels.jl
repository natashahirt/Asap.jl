# MITC3+ kernels (register A-44 piece 1; design note docs/mitc3plus_plan.md §9.1).
#
# Sources: [2014] Lee, Lee & Bathe, "The MITC3+ shell element and its performance",
# Computers and Structures 138 (2014) 12–23 (corpus `lee-lee-bathe-2014-mitc3plus`,
# printed page = PDF page + 11); [2004] Lee & Bathe, "Development of MITC isotropic
# triangular shell finite elements", Computers and Structures 82 (2004) 945–962 (corpus
# `lee-bathe-2004-mitc3`, printed = PDF + 944). Pages below are PDF pages.
#
# The kernels have no caller yet (piece 2 builds ShellTri3 on them), so the element is
# assembled here exactly as the note prescribes: CST membrane (`_Bmmat!`) + the MITC3+
# bending and shear (`_add_mitc3plus_bending_shear!`), 20 local DOFs
# [u v w θx θy θz]×3 + bubble (bx, by), hierarchical basis b = θ₄ − θ̄.
#
# θz: piece 1 has no drilling term, so the θz rows and columns are identically zero
# (asserted below). The eigenvalue, rigid-mode and isotropy tests therefore work on the
# DOFs without θz (15 condensed, 17 uncondensed); keeping θz would only add three
# trivial zero eigenvalues and make the 6×6 tip compliance singular, so the isotropy
# compliance is the 5×5 (u v w θx θy) one.

using Test
using Asap
using LinearAlgebra

const _NOZ15 = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]   # corner DOFs without θz
const _NOZ17 = [_NOZ15; 19; 20]

"""Symmetric 20×20 MITC3+ stiffness (membrane + bending + shear, no drilling), hierarchical basis."""
function _mitc3p_K20(ec, Ae, Dm, Db, H, d)
    T = promote_type(eltype(ec), typeof(Ae), eltype(Db), eltype(H), typeof(d))
    K = zeros(T, 20, 20)
    gradN = zeros(T, 3, 2)
    Asap._compute_gradN_Ae!(gradN, ec)
    Bm = zeros(T, 3, 18); DBm = zeros(T, 3, 18)
    Asap._Bmmat!(Bm, gradN)
    Asap._add_btdb!(K, Bm, Ae, Dm, DBm)
    Asap._add_mitc3plus_bending_shear!(K, zeros(T, 3, 18), zeros(T, 3, 18), zeros(T, 2, 20),
                                       zeros(T, 2, 20), zeros(T, 1, 20), gradN, ec, Ae, Db, H, d)
    return Asap._complete_lt!(K)
end

"""Isotropic homogeneous plate: Dm = t·Dps, Db = t³/12·Dps, H = κGt·I."""
function _mitc3p_K20_iso(ec, t, E, ν, κ, d)
    _, _, _, _, J = Asap._tri_jacobian(ec)
    c = E / (1 - ν^2)
    Dps = [c c*ν 0; c*ν c 0; 0 0 c*(1-ν)/2]   # plane stress
    G = E / (2 * (1 + ν))
    return _mitc3p_K20(ec, J / 2, t * Dps, t^3 / 12 * Dps, κ * G * t * Matrix(1.0I, 2, 2), d)
end

_condensed(K20) = Asap._condense_bubble!(zeros(eltype(K20), 18, 18), K20)

"""Paper-basis transform: hierarchical DOFs = T·paper DOFs, b = θ₄ − θ̄ (note §3.3)."""
function _paper_T()
    T = Matrix(1.0I, 20, 20)
    for i in 1:3
        T[19, 6(i - 1) + 4] = -1 / 3
        T[20, 6(i - 1) + 5] = -1 / 3
    end
    return T
end

"""Orthonormal basis of the six rigid modes on the DOFs [u v w θx θy] per corner (+ b = 0)."""
function _rigid_basis(ec, nb)
    R = zeros(15 + nb, 6)
    for i in 1:3
        x, y = ec[i, 1], ec[i, 2]
        o = 5(i - 1)
        R[o + 1, 1] = 1; R[o + 2, 2] = 1; R[o + 3, 3] = 1          # translations
        R[o + 3, 4] = y; R[o + 4, 4] = 1                             # rotation about x: w = y ω
        R[o + 3, 5] = -x; R[o + 5, 5] = 1                            # rotation about y: w = −x ω
        R[o + 1, 6] = -y; R[o + 2, 6] = x                            # rotation about z (in-plane)
    end
    return Matrix(qr(R).Q)[:, 1:6]
end

"""
Number of |λ| ≤ 1e-12·λmax (note §9 preamble); the projection residual of the six lowest
eigenvectors on the rigid modes; ‖K·R‖₂/λmax for the orthonormal rigid modes R; the
eigenvalues.
"""
function _zero_modes(K, ec, nb)
    F = eigen(Symmetric(K))
    λ = F.values
    nz = count(x -> abs(x) <= 1e-12 * maximum(abs, λ), λ)
    N = F.vectors[:, 1:6]
    Rb = _rigid_basis(ec, nb)
    return nz, opnorm(N - Rb * (Rb' * N)), opnorm(K * Rb) / λ[end], λ
end

const _EC_GENERAL = [0.0 0.0; 2.0 0.3; 0.7 1.6]   # m
const _EC_FIG4A   = [0.0 0.0; 1.0 0.0; 0.0 1.0]   # [2014] Fig. 4(a), L = 1 (PDF p. 3)
const _EC_OBTUSE  = [0.0 0.0; 2.0 0.0; 1.6 0.4]   # obtuse at node 3
const _EC_NEEDLE  = [0.0 0.0; 1.0 0.0; 0.5 0.01]  # aspect ratio ≈ 100
const _MK_SLAB = (t = 0.1, E = 3e10, ν = 0.2, κ = 5 / 6)

@testset "MITC3+ kernels (A-44 piece 1)" begin

    @testset "θz rows and columns are zero (no drilling in the kernel)" begin
        K = _mitc3p_K20_iso(_EC_GENERAL, _MK_SLAB.t, _MK_SLAB.E, _MK_SLAB.ν, _MK_SLAB.κ, Asap.MITC3PLUS_D)
        for k in (6, 12, 18)
            @test all(iszero, K[k, :])
            @test all(iszero, K[:, k])
        end
    end

    # Critic F1 (piece 1): the kernels fill the upper triangle only, so the condensation
    # must read only the upper triangle; reading the lower one skipped it silently.
    @testset "condensation reads the upper triangle only" begin
        K = _mitc3p_K20_iso(_EC_GENERAL, _MK_SLAB.t, _MK_SLAB.E, _MK_SLAB.ν, _MK_SLAB.κ, Asap.MITC3PLUS_D)
        Kc_full = Asap._condense_bubble!(zeros(18, 18), K)
        Kc_upper = Asap._condense_bubble!(zeros(18, 18), triu(K))
        @test Kc_upper == Kc_full
        @test Kc_full != K[1:18, 1:18]   # the condensation does something
    end

    # -------------------------------------------------------------------------
    # [2014] Table 3 (PDF p. 5): single MITC3+ element, Fig. 4(a), t/L = 1/10,000,
    # E = 1.7472e7, ν = 0.3; κ = 1 (note §2.5, §3.7: an inference from reproduction).
    # Values typed from the page render of PDF p. 5, modes 7–17, by column of d.
    # The paper's element: 15 corner DOFs + (θx₄, θy₄), uncondensed, paper basis θ₄.
    # -------------------------------------------------------------------------
    @testset "[2014] Table 3 eigenvalues (PDF p. 5)" begin
        table3 = (                 # (d as printed, d, the printed modes 7–17)
            ("1/6", 1 / 6, [6.6685e-07, 8.1273e-07, 2.4921e-06, 8.3211e-06, 1.4128e-05, 3.6928e+01,
                             4.6707e+02, 8.3813e+02, 1.1760e+03, 1.3440e+03, 3.0019e+03]),
            ("1/10", 1 / 10, [6.6685e-07, 8.1273e-07, 2.4921e-06, 8.3211e-06, 1.4128e-05, 1.3302e+01,
                             4.6681e+02, 8.3813e+02, 1.1760e+03, 1.3440e+03, 3.0019e+03]),
            ("1/100", 1 / 100, [6.6685e-07, 8.1272e-07, 2.4921e-06, 8.3211e-06, 1.4128e-05, 1.3306e-01,
                             4.6667e+02, 8.3813e+02, 1.1760e+03, 1.3440e+03, 3.0019e+03]),
            ("1/10,000", 1 / 10_000, [6.6685e-07, 7.9621e-07, 2.4921e-06, 8.3107e-06, 1.3599e-05, 1.4128e-05,
                             4.6667e+02, 8.3813e+02, 1.1760e+03, 1.3440e+03, 3.0019e+03]),
        )
        Tp = _paper_T()
        for (dname, d, printed) in table3
            Kp = Tp' * _mitc3p_K20_iso(_EC_FIG4A, 1e-4, 1.7472e7, 0.3, 1.0, d) * Tp
            λ = eigvals(Symmetric(Kp[_NOZ17, _NOZ17]))
            @test maximum(abs, λ[1:6]) <= 1e-12 * λ[end]
            # Within half a unit of the printed fifth digit (+0.1 % for Float64 eigenvalue
            # error near a rounding boundary, critic of piece 1). One row per mode (0023 D164b).
            unit = exp10.(floor.(log10.(printed)) .- 4)
            for (k, mode) in enumerate(7:17)
                @test reference_check(; source = "lee-lee-bathe-2014-mitc3plus", reference = "Table 3, PDF p. 5",
                                      label = "d = $dname, eigenvalue $mode", kind = :value,
                                      expected = printed[k], value = λ[mode],
                                      unit = "paper's consistent units (E = 1.7472e7)",
                                      rtol = 0, atol = 0.5 * unit[k] * (1 + 1e-3))
            end
        end
        # The paper's d is the production constant.
        @test Asap.MITC3PLUS_D == 1 / 10_000
    end

    # -------------------------------------------------------------------------
    # Zero-energy modes ([2004] PDF p. 11; [2014] PDF pp. 4–5): exactly six, spanning
    # the rigid modes; seven with d = 0 ([2014] PDF p. 5, "is zero when d = 0").
    #
    # The eigenvectors of a cluster are only determined to about ε·λmax/gap (Davis–Kahan),
    # and at d = 1/10,000 the gap is the twist eigenvalue, λ7 ≈ 1e-9·λmax (note §1.1), so
    # their projection residual cannot reach 1e-10 for any correct element (measured
    # 2.5e-9 to 5.1e-8, each below ε·λmax/λ7). The projection residual ≤ 1e-10 is
    # therefore checked at d = 1/6 (λ7 ≥ 3e-5·λmax); at the production d the rigid modes
    # are checked directly to be zero-energy, ‖K·R‖₂ ≤ 1e-12·λmax, which with exactly six
    # eigenvalues below 1e-12·λmax makes the rigid modes the null space.
    # -------------------------------------------------------------------------
    @testset "Zero-energy modes: $name" for (name, ec) in
            (("general", _EC_GENERAL), ("Fig. 4(a)", _EC_FIG4A), ("obtuse", _EC_OBTUSE))
        p = _MK_SLAB
        cond15(K20) = _condensed(K20)[_NOZ15, _NOZ15]
        unc17(K20) = K20[_NOZ17, _NOZ17]
        K20 = _mitc3p_K20_iso(ec, p.t, p.E, p.ν, p.κ, Asap.MITC3PLUS_D)
        K6 = _mitc3p_K20_iso(ec, p.t, p.E, p.ν, p.κ, 1 / 6)
        K0 = _mitc3p_K20_iso(ec, p.t, p.E, p.ν, p.κ, 0.0)
        for (part, nb) in ((cond15, 0), (unc17, 2))
            nz, _, kr, _ = _zero_modes(part(K20), ec, nb)
            @test nz == 6
            @test kr <= 1e-12
            nz, res, _, _ = _zero_modes(part(K6), ec, nb)
            @test nz == 6
            @test res <= 1e-10
            @test _zero_modes(part(K0), ec, nb)[1] == 7
        end
    end

    # Needle triangle (note §9.1): λ7/λmax is reported, not asserted; within 10³ of the
    # 1e-12 threshold it is a finding (A-43(a)). Only the zero energy of the rigid modes
    # is asserted.
    @testset "Needle triangle (reported)" begin
        p = _MK_SLAB
        K20 = _mitc3p_K20_iso(_EC_NEEDLE, p.t, p.E, p.ν, p.κ, Asap.MITC3PLUS_D)
        nz, res, kr, λ = _zero_modes(_condensed(K20)[_NOZ15, _NOZ15], _EC_NEEDLE, 0)
        println("MITC3+ needle triangle (0,0),(1,0),(0.5,0.01), t = 0.1, condensed: λ7/λmax = ",
                λ[7] / λ[end], ", eigenvalues ≤ 1e-12·λmax: ", nz)
        @test kr <= 1e-12
    end

    # -------------------------------------------------------------------------
    # Isotropy ([2004] §5.1, PDF pp. 11–12, adapted per note §9.1): the element must
    # not depend on the node numbering. DOFs in one fixed planar frame, so renumbering
    # only permutes the corner blocks.
    # -------------------------------------------------------------------------
    @testset "Isotropy: cyclic renumbering" begin
        p = _MK_SLAB
        ec = _EC_GENERAL
        Kref = _condensed(_mitc3p_K20_iso(ec, p.t, p.E, p.ν, p.κ, Asap.MITC3PLUS_D))[_NOZ15, _NOZ15]
        perms = ([1, 2, 3], [2, 3, 1], [3, 1, 2])
        Ks = map(perms) do perm
            K = _condensed(_mitc3p_K20_iso(ec[perm, :], p.t, p.E, p.ν, p.κ, Asap.MITC3PLUS_D))[_NOZ15, _NOZ15]
            P = zeros(15, 15)                           # local DOFs ← physical DOFs
            for (inew, iold) in enumerate(perm), k in 1:5
                P[5(inew - 1) + k, 5(iold - 1) + k] = 1
            end
            P' * K * P                                  # back to the physical numbering
        end
        for K in Ks
            @test norm(K - Kref) <= 1e-11 * norm(Kref)
        end
        # Tip compliance: clamp the two nodes of one edge (all DOFs), unit loads
        # (fx, fy, fz, mx, my) at the free node; 5×5 (no θz, see header).
        for free in 1:3
            f = 5(free - 1) .+ (1:5)
            Cref = inv(Kref[f, f])
            for K in Ks
                @test norm(inv(K[f, f]) - Cref) <= 1e-11 * norm(Cref)
            end
        end
        # Asap's element frame turns with the numbering (x̂ along edge 1→2): the kernel
        # is covariant under an in-plane rotation of the coordinates.
        φ = 0.7
        Q = [cos(φ) -sin(φ); sin(φ) cos(φ)]
        Kr = _condensed(_mitc3p_K20_iso(ec * Q', p.t, p.E, p.ν, p.κ, Asap.MITC3PLUS_D))[_NOZ15, _NOZ15]
        Rot = zeros(15, 15)
        for i in 1:3
            o = 5(i - 1)
            Rot[o .+ (1:2), o .+ (1:2)] = Q
            Rot[o + 3, o + 3] = 1
            Rot[o .+ (4:5), o .+ (4:5)] = Q
        end
        @test norm(Rot' * Kr * Rot - Kref) <= 1e-11 * norm(Kref)
    end

    # -------------------------------------------------------------------------
    # Constant-shear kernel check (note §9.1, S3; derived): linear w + constant θ with
    # b = 0 gives the same displacement-based γ at every tying point, so Eq. (17)
    # ([2014] PDF p. 4) must return it everywhere, with ĉ = 0.
    # -------------------------------------------------------------------------
    @testset "Constant shear through Eq. (17)" begin
        ec = _EC_GENERAL
        xr, yr, xs, ys, J = Asap._tri_jacobian(ec)
        gx, gy, θx, θy = 0.02, -0.05, 0.013, -0.007
        γ = [gx + θy, gy - θx]
        u = zeros(20)
        for i in 1:3
            u[6(i - 1) + 3] = 0.3 + gx * ec[i, 1] + gy * ec[i, 2]
            u[6(i - 1) + 4] = θx
            u[6(i - 1) + 5] = θy
        end
        Jt = [xr xs; yr ys]'                            # Jᵀ: Cartesian → covariant
        for d in (Asap.MITC3PLUS_D, 1 / 6)
            Bc, Bĉ = Asap._mitc3plus_shear_B!(zeros(2, 20), zeros(1, 20), ec, d)
            ĉ = dot(Bĉ, u)
            @test abs(ĉ) <= 1e-12 * norm(γ)
            pts = ((1 / 3, 1 / 3), (1 / 6, 2 / 3), (2 / 3, 1 / 6), (1 / 6, 1 / 6),
                   (1 / 3 + d, 1 / 3 - 2d), (1 / 3 - 2d, 1 / 3 + d), (1 / 3 + d, 1 / 3 + d))
            for (r, s) in pts
                # The displacement-based tying strain at the point …
                B = zeros(2, 20)
                Asap._add_mitc3plus_tying!(B, 1, 1.0, 0.0, r, s, xr, yr, xs, ys)
                Asap._add_mitc3plus_tying!(B, 2, 0.0, 1.0, r, s, xr, yr, xs, ys)
                @test norm(B * u - Jt * γ) <= 1e-12 * norm(Jt * γ)
                # … and the assumed field of Eq. (17) there.
                γh = Bc * u + (ĉ / 3) * (inv(Jt) * [3s - 1, 1 - 3r])
                @test norm(γh - γ) <= 1e-12 * norm(γ)
            end
        end
    end

    @testset "Condensed K identical in paper and hierarchical bases" begin
        p = _MK_SLAB
        for ec in (_EC_GENERAL, _EC_OBTUSE)
            Kh = _mitc3p_K20_iso(ec, p.t, p.E, p.ν, p.κ, Asap.MITC3PLUS_D)
            Tp = _paper_T()
            Kc_h = _condensed(Kh)
            Kc_p = _condensed(Tp' * Kh * Tp)
            @test norm(Kc_p - Kc_h) <= 1e-14 * norm(Kc_h)
        end
    end

    # -------------------------------------------------------------------------
    # Derived facts and the closed forms (note §3.3, §3.5), in exact rational
    # arithmetic. Integrals are iterated integrals of monomials over the reference
    # triangle, ∫₀¹∫₀^{1−r} rⁱ sʲ ds dr = ∫₀¹ rⁱ (1 − r)^{j+1}/(j + 1) dr, expanded
    # binomially (not the Dirichlet formula the note uses), times dA = 2A dr ds.
    # -------------------------------------------------------------------------
    @testset "Exact: F1, F2 and the closed forms" begin
        Q = Rational{BigInt}
        P = Dict{NTuple{2, Int}, Q}                                 # Σ c rⁱ sʲ
        padd(a, b) = mergewith(+, a, b)
        pmul(a, b) = (c = P(); for (ka, va) in a, (kb, vb) in b
                          k = (ka[1] + kb[1], ka[2] + kb[2]); c[k] = get(c, k, Q(0)) + va * vb
                      end; c)
        psc(a, x) = P(k => x * v for (k, v) in a)
        pdr(a) = P((i - 1, j) => i * v for ((i, j), v) in a if i > 0)
        pds(a) = P((i, j - 1) => j * v for ((i, j), v) in a if j > 0)
        pev(a, r, s) = sum((v * r^i * s^j for ((i, j), v) in a); init = Q(0))
        mono(i, j) = sum(binomial(j + 1, k) * (-1)^k * Q(1, i + k + 1) for k in 0:(j + 1)) / (j + 1)
        pint(a, A) = 2A * sum((v * mono(i, j) for ((i, j), v) in a); init = Q(0))
        const_(x) = P((0, 0) => Q(x))
        rr = P((1, 0) => Q(1)); ss = P((0, 1) => Q(1))
        h = (padd(const_(1), psc(padd(rr, ss), Q(-1))), rr, ss)
        f4 = psc(pmul(pmul(rr, ss), h[1]), Q(27))

        ec = Q[0 0; 7//3 1//5; 4//5 11//6]                        # general, rational vertices
        xr, yr, xs, ys, J = Asap._tri_jacobian(ec)
        A = J / 2
        Jm = [xr xs; yr ys]
        Ji = inv(Jm)                                                 # rows: ∇r, ∇s in x
        grad(a) = (padd(psc(pdr(a), Ji[1, 1]), psc(pds(a), Ji[2, 1])),
                   padd(psc(pdr(a), Ji[1, 2]), psc(pds(a), Ji[2, 2])))

        # F1: ∇f₄ = 27(s(1 − 2r − s), r(1 − r − 2s)) vanishes at the barycentre.
        @test pev(pdr(f4), Q(1, 3), Q(1, 3)) == 0
        @test pev(pds(f4), Q(1, 3), Q(1, 3)) == 0
        # F2: ∫∇f₄ dA = 0.
        gf = grad(f4)
        @test pint(gf[1], A) == 0 && pint(gf[2], A) == 0
        # ∫∇f₄∇f₄ᵀ dA = (81/20)·A·Σₐ∇λₐ∇λₐᵀ.
        gN = zeros(Q, 3, 2)
        Asap._compute_gradN_Ae!(gN, ec)
        Gexact = [pint(pmul(gf[a], gf[b]), A) for a in 1:2, b in 1:2]
        @test Gexact == Q(81, 20) * A * sum(gN[k, :] * gN[k, :]' for k in 1:3)
        # ∫v dA = 0 and ∫v vᵀ dA = V, v = (3s − 1, 1 − 3r).
        v = (padd(psc(ss, Q(3)), const_(-1)), padd(const_(1), psc(rr, Q(-3))))
        @test pint(v[1], A) == 0 && pint(v[2], A) == 0
        @test [pint(pmul(v[a], v[b]), A) for a in 1:2, b in 1:2] == [A/2 A/4; A/4 A/2]

        # The whole bending + shear stiffness of the kernel against the exact integral
        # of the papers' integrand, written from the equations directly: κ from
        # θ = Σhᵢθᵢ + f₄b, γ from Eqs. (12)–(17) with the tying strains evaluated as
        # polynomials. General (non-isotropic) Db and H; rational d.
        Db = Q[5 2 1; 2 7 3; 1 3 11]
        H = Q[3 1; 1 4]
        dd = Q(1, 7)
        zero20() = [P() for _ in 1:20]
        θxN = zero20(); θyN = zero20()                               # θx, θy as rows
        for i in 1:3
            θxN[6(i - 1) + 4] = h[i]; θyN[6(i - 1) + 5] = h[i]
        end
        θxN[19] = f4; θyN[20] = f4
        wN = zero20()
        for i in 1:3
            wN[6(i - 1) + 3] = h[i]
        end
        dθx = grad.(θxN); dθy = grad.(θyN); dw = grad.(wN)
        κrows = ([dθy[j][1] for j in 1:20],                                       # θy,x
                 [psc(dθx[j][2], Q(-1)) for j in 1:20],                           # −θx,y
                 [padd(dθy[j][2], psc(dθx[j][1], Q(-1))) for j in 1:20])          # θy,y − θx,x
        γx = [padd(dw[j][1], θyN[j]) for j in 1:20]
        γy = [padd(dw[j][2], psc(θxN[j], Q(-1))) for j in 1:20]
        ert(r, s) = [xr * pev(γx[j], r, s) + yr * pev(γy[j], r, s) for j in 1:20]   # x,r·γ
        est(r, s) = [xs * pev(γx[j], r, s) + ys * pev(γy[j], r, s) for j in 1:20]   # x,s·γ
        t3 = Q(1, 3); t6 = Q(1, 6)
        pA, pB, pC = (t6, 2t3), (2t3, t6), (t6, t6)                                  # Table 1
        pD, pE, pF = (t3 + dd, t3 - 2dd), (t3 - 2dd, t3 + dd), (t3 + dd, t3 + dd)
        ĉ = (ert(pF...) - ert(pD...)) - (est(pF...) - est(pE...))                    # Eq. (16)
        crt = 2t3 * (ert(pB...) - est(pB...) / 2) + t3 * (ert(pC...) + est(pC...))   # Eq. (15)
        cst = 2t3 * (est(pA...) - ert(pA...) / 2) + t3 * (ert(pC...) + est(pC...))
        êrt = [padd(const_(crt[j]), psc(padd(psc(ss, Q(3)), const_(-1)), ĉ[j] / 3)) for j in 1:20]  # Eq. (17)
        êst = [padd(const_(cst[j]), psc(padd(const_(1), psc(rr, Q(-3))), ĉ[j] / 3)) for j in 1:20]
        Jit = Ji'                                                                     # γ = J⁻ᵀ ê
        γrows = ([padd(psc(êrt[j], Jit[1, 1]), psc(êst[j], Jit[1, 2])) for j in 1:20],
                 [padd(psc(êrt[j], Jit[2, 1]), psc(êst[j], Jit[2, 2])) for j in 1:20])
        Kex = zeros(Q, 20, 20)
        for i in 1:20, j in 1:20
            e = P()
            for a in 1:3, b in 1:3
                iszero(Db[a, b]) || (e = padd(e, psc(pmul(κrows[a][i], κrows[b][j]), Db[a, b])))
            end
            for a in 1:2, b in 1:2
                e = padd(e, psc(pmul(γrows[a][i], γrows[b][j]), H[a, b]))
            end
            Kex[i, j] = pint(e, A)
        end
        Kk = zeros(Q, 20, 20)
        Asap._add_mitc3plus_bending_shear!(Kk, zeros(Q, 3, 18), zeros(Q, 3, 18), zeros(Q, 2, 20),
                                           zeros(Q, 2, 20), zeros(Q, 1, 20), gN, ec, A, Db, H, dd)
        Asap._complete_lt!(Kk)
        @test Kk == Kex
        # The bubble couples to the corners only through shear: corner–bubble bending is 0.
        @test all(iszero, [pint(pmul(κrows[a][i], κrows[b][j]), A) for a in 1:3, b in 1:3,
                           i in 1:18, j in 19:20])
        # Exact condensation against the Schur complement.
        Kc = Asap._condense_bubble!(zeros(Q, 18, 18), Kk)
        @test Kc == Kk[1:18, 1:18] - Kk[1:18, 19:20] * inv(Kk[19:20, 19:20]) * Kk[19:20, 1:18]
    end

    # The bubble DOFs carry no load (note §3.3): Asap shell loads are nodal (corner
    # translations and moments), so the condensed load term K_cb K_bb⁻¹ f_b is zero and
    # piece 1 has no load kernel to test.
end
