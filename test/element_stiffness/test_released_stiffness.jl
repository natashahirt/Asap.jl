#=
Tests for Released-Element Local Stiffness Matrices
===================================================

Validates the frame local stiffness kernel `_frame_local_K!` (`src/Elements/K.jl`)
for every release type: FixedFixed, FixedFree, FreeFixed, FreeFree, Joist.

These matrices are obtained by static condensation (member end-release
modification) of the fully fixed-fixed 12x12 local stiffness matrix — a
standard closed-form matrix-analysis operation.

References for the known-answer values:
  - W. McGuire, R.H. Gallagher, R.D. Ziemian, "Matrix Structural Analysis,"
    2nd ed., Sec. 7.4 (static condensation).
  - A. Kassimali, "Structural Analysis," 5th ed., Table 8.1 / Table 8.2
    (member stiffness with end moment releases).

Local DOF ordering (node i then node j):
  1: u_x,i  2: u_y,i  3: u_z,i  4: θx,i  5: θy,i  6: θz,i
  7: u_x,j  8: u_y,j  9: u_z,j 10: θx,j 11: θy,j 12: θz,j
Plane assignment (per natural formulation): I3 = Iz ↔ (u_y, θz);  I2 = Iy ↔ (u_z, θy).
=#

using Test
using Asap
using Asap: FixedFixed, FixedFree, FreeFixed, FreeFree   # internal (0067: not exported)
using Unitful
using LinearAlgebra

@testset "Released Element Stiffness" begin

    # Independent (test-local) static condensation — deliberately NOT the
    # implementation's helper, so it provides a real cross-check.
    function condense(K::AbstractMatrix, released::Vector{Int})
        n = size(K, 1)
        retained = setdiff(1:n, released)
        Krr = K[retained, retained]
        Krc = K[retained, released]
        Kcc = K[released, released]
        Kred = Krr - Krc * (Kcc \ Krc')
        out = zeros(n, n)
        out[retained, retained] = Kred
        return out
    end

    # Independent fixed-fixed assembly for cross-checks, matching the Asap
    # convention I3 = Iz, I2 = Iy (Bernoulli-Euler: Ay = Az = Inf).
    function full_ff(E, A, L, G, Iz, Iy, J)
        K = zeros(12, 12)
        aN = zeros(6, 12)
        DN = zeros(6, 6)
        Asap.local_stiffness_natural!(K, E, G, A, Iy, Iz, J, Inf, Inf, L, aN, DN, zeros(6, 12))
        return 0.5 * (K + K')
    end

    zero_rows_cols(K, dofs) = all(iszero, K[dofs, :]) && all(iszero, K[:, dofs])

    # (name, E, A, L, G, Iz, Iy, J): a unit case for clean known answers and a
    # realistic steel case with Iz ≠ Iy to catch bending-plane swaps.
    cases = [
        ("unit",      1.0,   1.0,  1.0, 1.0, 1.0,   1.0,   1.0),
        ("steel W",   200e9, 0.01, 3.5, 77e9, 1.0e-4, 5.0e-5, 1.0e-5),
    ]

    for (name, E, A, L, G, Iz, Iy, J) in cases
        # The kernel takes (L, E, G, A, Iz, Iy, J, Ay, Az); Bernoulli–Euler here.
        kloc(R; G = G, J = J) = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Inf, Inf)
        EA = E * A / L
        GJ = G * J / L

        @testset "fixed-fixed [$name]" begin
            K = kloc(FixedFixed)
            @test size(K) == (12, 12)
            @test K ≈ K'                                   # symmetry
            # Textbook fixed-fixed coefficients (Kassimali 5e, Table 8.1).
            @test K[1, 1]  ≈ EA
            @test K[1, 7]  ≈ -EA
            @test K[4, 4]  ≈ GJ
            @test K[4, 10] ≈ -GJ
            # Strong plane (I3 = Iz): u_y (2,8) and θz (6,12).
            @test K[2, 2]  ≈ 12 * E * Iz / L^3
            @test K[6, 6]  ≈ 4  * E * Iz / L
            @test K[6, 12] ≈ 2  * E * Iz / L
            @test abs(K[2, 6]) ≈ 6 * E * Iz / L^2
            # Weak plane (I2 = Iy): u_z (3,9) and θy (5,11).
            @test K[3, 3]  ≈ 12 * E * Iy / L^3
            @test K[5, 5]  ≈ 4  * E * Iy / L
            @test abs(K[3, 5]) ≈ 6 * E * Iy / L^2
            # Free-free element: 6 rigid-body modes ⇒ 6 zero eigenvalues.
            ev = sort(eigvals(Symmetric(K)))
            @test count(x -> abs(x) < 1e-6 * (EA + GJ + E*Iz/L^3 + 1), ev) == 6
            @test all(ev .>= -1e-6 * (EA + 1))          # positive semidefinite
            @test K ≈ full_ff(E, A, L, G, Iz, Iy, J)     # matches natural form
        end

        @testset "joist [$name]" begin
            K = kloc(Asap.Joist)
            @test size(K) == (12, 12)
            @test K ≈ K'
            # Retained: axial EA/L and torsion GJ/L only (rank 2).
            @test K[1, 1]  ≈ EA
            @test K[1, 7]  ≈ -EA
            @test K[4, 4]  ≈ GJ
            @test K[4, 10] ≈ -GJ
            @test rank(K, atol = 1e-8 * (EA + GJ)) == 2
            # Every bending DOF (translations + rotations, both ends) is zero.
            @test zero_rows_cols(K, [2, 3, 5, 6, 8, 9, 11, 12])
            # Independent check: condensing the 4 bending rotations from the
            # full fixed-fixed matrix collapses bending to zero, leaving
            # axial + torsion — must equal the closed-form k_joist.
            Kc = condense(full_ff(E, A, L, G, Iz, Iy, J), [5, 6, 11, 12])
            @test K ≈ Kc
        end

        @testset "free-free [$name]" begin
            K = kloc(FreeFree)
            @test size(K) == (12, 12)
            @test K ≈ K'
            # Two-force member: only axial EA/L survives (rank 1).
            @test K[1, 1] ≈ EA
            @test K[1, 7] ≈ -EA
            @test K[7, 7] ≈ EA
            @test rank(K, atol = 1e-8 * EA) == 1
            @test zero_rows_cols(K, [2, 3, 4, 5, 6, 8, 9, 10, 11, 12])
            # Embedded axial block is the bar stiffness EA/L·[1 -1; -1 1].
            @test [K[1,1] K[1,7]; K[7,1] K[7,7]] ≈ EA * [1.0 -1.0; -1.0 1.0]
        end

        @testset "fixed-free [$name]" begin
            K = kloc(FixedFree)
            @test size(K) == (12, 12)
            @test K ≈ K'
            @test K[1, 1] ≈ EA                             # axial retained
            @test K[1, 7] ≈ -EA
            # All rotations released at end node j ⇒ zero rows/cols there,
            # and torsion released ⇒ both torsion DOFs zero member-wide.
            @test zero_rows_cols(K, [4, 10, 11, 12])
            # Fixed-pinned (propped cantilever), Kassimali 5e Table 8.2:
            # transverse 3EI/L^3, rotational at fixed end 3EI/L.
            @test K[2, 2] ≈ 3 * E * Iz / L^3               # u_y strong plane
            @test K[8, 8] ≈ 3 * E * Iz / L^3
            @test K[2, 8] ≈ -3 * E * Iz / L^3
            @test K[6, 6] ≈ 3 * E * Iz / L                 # θz at fixed end i
            @test K[3, 3] ≈ 3 * E * Iy / L^3               # u_z weak plane
            @test K[5, 5] ≈ 3 * E * Iy / L                 # θy at fixed end i
            # Independent check: condense the full end-j rotation set {10,11,12}
            # (with real G, J) — torsion condenses to zero either way.
            Kc = condense(full_ff(E, A, L, G, Iz, Iy, J), [10, 11, 12])
            @test K ≈ Kc
        end

        @testset "free-fixed [$name]" begin
            K = kloc(FreeFixed)
            @test size(K) == (12, 12)
            @test K ≈ K'
            @test K[1, 1] ≈ EA
            @test K[1, 7] ≈ -EA
            # All rotations released at start node i; torsion zero member-wide.
            @test zero_rows_cols(K, [4, 5, 6, 10])
            # Pinned-fixed (mirror of fixed-free): rotational stiffness now at
            # the fixed end j.
            @test K[2, 2]   ≈ 3 * E * Iz / L^3
            @test K[8, 8]   ≈ 3 * E * Iz / L^3
            @test K[12, 12] ≈ 3 * E * Iz / L               # θz at fixed end j
            @test K[3, 3]   ≈ 3 * E * Iy / L^3
            @test K[11, 11] ≈ 3 * E * Iy / L               # θy at fixed end j
            Kc = condense(full_ff(E, A, L, G, Iz, Iy, J), [4, 5, 6])
            @test K ≈ Kc
        end

        @testset "torsion released member-wide except for the joist [$name]" begin
            # FixedFree, FreeFixed, FreeFree release torsion: G and J do not enter.
            for R in (FixedFree, FreeFixed, FreeFree)
                @test kloc(R) == kloc(R; G = 0.0, J = 0.0)
            end
            # The joist keeps GJ/L.
            @test kloc(Asap.Joist)[4, 4] ≈ GJ
            @test kloc(Asap.Joist; G = 0.0)[4, 4] == 0
        end
    end

    # =========================================================================
    # Dispatch / units integration: local_K must resolve for every release type
    # (this is the seam that previously threw UndefVarError: k_joist).
    # =========================================================================
    @testset "local_K dispatch for all release types" begin
        E = 200e9u"Pa"; G = 77e9u"Pa"
        A = 0.01u"m^2"; Iz = 1e-4u"m^4"; Iy = 5e-5u"m^4"; J = 1e-5u"m^4"
        section = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = ustrip(u"m^4", Iz), Iy = ustrip(u"m^4", Iy), J = ustrip(u"m^4", J), ρ = 7850.0)
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [3.5u"m", 0.0u"m", 0.0u"m"]), :free)

        for rel in (:fixedfixed, :fixedfree, :freefixed, :freefree, :joist)
            elem = Element(n1, n2, section; release = rel)
            elem.length = 3.5   # m, populated by process! in a real model
            K = Asap.local_K(elem)
            @test size(K) == (12, 12)
            @test all(isfinite, K)
            @test K ≈ K'
        end

        # Joist explicitly retains axial + torsion in SI units (EA/L, GJ/L).
        joist = Element(n1, n2, section; release = :joist)
        joist.length = 3.5
        Kj = Asap.local_K(joist)
        L = 3.5
        @test Kj[1, 1]  ≈ 200e9 * 0.01 / L
        @test Kj[4, 4]  ≈ 77e9 * 1e-5 / L
        @test all(iszero, Kj[[2, 3, 5, 6, 8, 9, 11, 12], :])
    end

    # =========================================================================
    # One kernel for frame stiffness and rotation (Asap A-4)
    # =========================================================================
    @testset "one frame stiffness/rotation path" begin
        sec = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0,
                      Ay = 0.006, Az = 0.004)
        n1 = Node(ustrip.(u"m", [0.3u"m", -0.2u"m", 0.1u"m"]), :free)
        n2 = Node(ustrip.(u"m", [2.1u"m", 1.4u"m", 3.0u"m"]), :free)
        for rel in (:fixedfixed, :fixedfree, :freefixed, :freefree, :joist),
            ecc in (nothing, (0.0, 0.0, 0.2, -0.1))   # m (axial offsets are refused, C-9)
            el = Element(n1, n2, sec; release = rel, eccentricity = ecc)
            el.Ψ = 0.4
            Asap.lcs!(el, el.Ψ); Asap.R!(el); Asap.length!(el); Asap.global_K!(el)
            # The non-mutating evaluation is the production kernel: identical bits.
            @test Asap.global_K(el) == el.K
            # Released members condense in the workspace (audit analysis P-1): no
            # allocation per call after warm-up (before: 6-7 kB per released member).
            @test (@allocated Asap.global_K!(el)) == 0
            # The generic (derivative) kernel at Float64 input is the same code path.
            xs = [0.3, -0.2, 0.1]; xe = [2.1, 1.4, 3.0]
            @test Asap._frame_K_global(el, xs, xe, Asap._frame_section_props(el)...) ≈ el.K rtol = 1e-14
        end

        # One axis rule for the local axes (lcs!), the rotation (R!, which copies them) and
        # the generic kernels' direction cosines (`_frame_Λ`, recomputed from the stored
        # local x and Ψ): all equal bitwise, for members near ±Y (the removed Y branch),
        # near vertical on both sides of the band edge, and general (conventions §3.1, U-5).
        for (dx, dy, dz) in ((3e-7, 3.0, 0.0), (1.5e-5, 3.0, 0.0), (0.4, -2.5, 1.1),
                             (2e-7, 0.0, 3.0), (0.0, 3.1e-3, 3.0), (-2.0, 0.0, -0.5))
            a = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 2.0u"m"]), :free)
            b = Node(ustrip.(u"m", [(1.0 + dx) * u"m", dy * u"m", (2.0 + dz) * u"m"]), :free)
            el = Element(a, b, sec); el.Ψ = 0.3
            Asap.lcs!(el, el.Ψ); Asap.R!(el)
            Λ = Asap._frame_Λ(el.LCS[1], el.Ψ)
            for r in 1:3
                @test el.R[r, 1:3] == el.LCS[r]
                @test collect(Λ[3r-2:3r]) == el.LCS[r]
            end
        end
    end

    # =========================================================================
    # Released members with shear areas: the Timoshenko matrix condensed exactly
    # (step 3 area B; before, released members were Bernoulli–Euler whatever the section)
    # =========================================================================
    @testset "released Timoshenko: exact condensation, closed form, cantilever energy" begin
        # Oracles, none read the release kernel:
        # (1) the cantilever tip stiffness by virtual work (ENGINEERING JUDGMENT, hand
        #     calculation): δ = ∫M m/EI dx + ∫V v/(G As) dx = PL³/(3EI) + PL/(G As), so
        #     k_tip = 1/(L³/(3EI) + L/(G As)). A fixed–free member restrained at its
        #     fixed end is that cantilever: K[8,8] (x–y plane, Iz, Ay), K[9,9] (x–z, Iy, Az);
        #     a free–fixed member at its start: K[2,2], K[3,3].
        # (2) the closed form (hand condensation of the Przemieniecki Timoshenko matrix):
        #     each propped plane is the Bernoulli–Euler propped matrix divided by
        #     1 + Φ/4, Φ = 12EI/(G As L²); axial and torsion unchanged.
        # (3) the Schur complement, by a dense solve, of the fixed-fixed Timoshenko kernel.
        L, E, G, A = 2.4, 200e9, 80e9, 0.012
        Iz, Iy, J, Ay, Az = 8e-5, 3e-5, 2e-6, 0.006, 0.004
        Φy = 12E * Iz / (G * Ay * L^2); Φz = 12E * Iy / (G * Az * L^2)
        kt(I, As) = 1 / (L^3 / (3E * I) + L / (G * As))
        xy = [2, 6, 8, 12]; xz = [3, 5, 9, 11]
        for R in (Asap.FixedFree, Asap.FreeFixed, Asap.FixedFreeTorsion, Asap.FreeFixedTorsion)
            Kt = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Ay, Az)
            Kb = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Inf, Inf)
            if R <: Asap._FixedFreeBending
                @test Kt[8, 8] ≈ kt(Iz, Ay) rtol = 1e-13
                @test Kt[9, 9] ≈ kt(Iy, Az) rtol = 1e-13
            else
                @test Kt[2, 2] ≈ kt(Iz, Ay) rtol = 1e-13
                @test Kt[3, 3] ≈ kt(Iy, Az) rtol = 1e-13
            end
            @test Kt[xy, xy] ≈ Kb[xy, xy] ./ (1 + Φy / 4) rtol = 1e-13
            @test Kt[xz, xz] ≈ Kb[xz, xz] ./ (1 + Φz / 4) rtol = 1e-13
            rest = [1, 4, 7, 10]
            @test Kt[rest, :] == Kb[rest, :]
            @test Kt[:, rest] == Kb[:, rest]
            # (3): only the torsion-kept variants have the fixed-fixed torsion
            if R <: Asap._TorsionKept
                Kf = Asap._frame_local_K(Asap.FixedFixed, L, E, G, A, Iz, Iy, J, Ay, Az)
                Kf = 0.5 .* (Kf .+ Kf')
                r = collect(Asap._released_dofs(R)); k = setdiff(1:12, r)
                S = Kf[k, k] .- Kf[k, r] * (Kf[r, r] \ Kf[r, k])
                @test Kt[k, k] ≈ S rtol = 1e-12 atol = 1e-6 * maximum(abs, S)
                @test all(iszero, Kt[r, :]) && all(iszero, Kt[:, r])
            end
        end
        # Both ends released: the bending is a mechanism either way (nothing left to scale)
        for R in (Asap.FreeFree, Asap.Joist)
            Kt = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Ay, Az)
            Kb = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Inf, Inf)
            @test Kt ≈ Kb atol = 1e-9 * maximum(abs, Kb)
        end
        # Fixed-fixed Timoshenko kernel against an oracle that does not read it: per plane, the
        # cantilever tip flexibility by virtual work (ENGINEERING JUDGMENT, hand calculation;
        # δ = ∫M m/EI + ∫V v/(G As)): F = [L³/(3EI) + L/(G As)  ±L²/(2EI); ±L²/(2EI)  L/EI]
        # (− in x–z, where θy = −dw/dx), inverted, and carried to both ends by statics:
        # K = Bᵀ F⁻¹ B, B the end-2 motion relative to the rigid motion of end 1. Hence also
        # statics closure: K annihilates the six rigid-body motions.
        Kf = Asap._frame_local_K(Asap.FixedFixed, L, E, G, A, Iz, Iy, J, Ay, Az)
        for (idx, I, As, s) in ((xy, Iz, Ay, 1.0), (xz, Iy, Az, -1.0))
            F = [L^3 / (3E * I) + L / (G * As)  s * L^2 / (2E * I); s * L^2 / (2E * I)  L / (E * I)]
            B = [-1.0 -s * L 1.0 0.0; 0.0 -1.0 0.0 1.0]
            @test Kf[idx, idx] ≈ B' * (F \ B) rtol = 1e-12
        end
        @test Kf[[1, 7], [1, 7]] ≈ E * A / L .* [1 -1; -1 1] rtol = 1e-14
        @test Kf[[4, 10], [4, 10]] ≈ G * J / L .* [1 -1; -1 1] rtol = 1e-14
        rb = zeros(12, 6)                                # rigid motions, member along local x
        for k in 1:3; rb[k, k] = rb[k + 6, k] = 1.0; rb[k + 3, k + 3] = rb[k + 9, k + 3] = 1.0; end
        rb[8, 6] = L; rb[9, 5] = -L                      # θz: v = θ x; θy: w = −θ x
        @test maximum(abs, Kf * rb) < 1e-12 * maximum(abs, Kf)
        # A released member with shear areas in a model: the allocation gate holds
        sec = Section(; A = A, E = E, G = G, Iz = Iz, Iy = Iy, J = J, ρ = 7850.0, Ay = Ay, Az = Az)
        for rel in (:fixedfree, :freefixed, :fixedfree_torsion, :freefixed_torsion, :freefree, :joist)
            el = Element(Node([0.0, 0.0, 0.0], :free), Node([L, 0.0, 0.0], :free), sec; release = rel)
            Asap.lcs!(el, el.Ψ); Asap.R!(el); Asap.length!(el); Asap.global_K!(el)
            @test (@allocated Asap.global_K!(el)) == 0
        end
    end

    # =========================================================================
    # Register A-1084: the condensation keeps every real entry at any length. Before
    # 1.2.1 every entry below 1e-9·max|K| was cut; on a short member max|K| = 12EI/L³,
    # so EA/L (L ≤ 1e-5 m) and 3EI/L (L ≤ 3e-5 m) were removed silently. Now only the
    # analytic zeros (the transverse block of a plane with both end rotations released,
    # zero by statics: `_condense_released_dofs!` docstring) are set to zero.
    # =========================================================================
    # Closed form (oracle, does not read the kernel), generic in the number type:
    # axial ±EA/L; torsion ±GJ/L for the torsion-kept types; per plane with one end's
    # rotation released, the propped cantilever 12EI/((4 + Φ)L³)·[1 L −1; L L² −L;
    # −1 −L 1] on (v_fixed, θ_fixed, v_free), Φ = 12EI/(G·As·L²), θ coupling sign −
    # in x–z (θy = −dw/dx) (Kassimali 5e Table 8.2 for Φ = 0; the 1 + Φ/4 division is
    # the hand condensation checked above against the cantilever's virtual work);
    # both ends released: the plane is zero (statics: V·L = M_i + M_j = 0).
    function closed_form(R, L, E, G, A, Iz, Iy, J, Ay, Az)
        C = zeros(typeof(L), 12, 12)
        C[1, 1] = C[7, 7] = E * A / L; C[1, 7] = C[7, 1] = -E * A / L
        if R <: Asap._TorsionKept
            C[4, 4] = C[10, 10] = G * J / L; C[4, 10] = C[10, 4] = -G * J / L
        end
        R <: Union{FreeFree, Asap.Joist} && return C
        for (I, As, s, (v1, θ1, v2, θ2)) in ((Iz, Ay, 1, (2, 6, 8, 12)), (Iy, Az, -1, (3, 5, 9, 11)))
            k = 12E * I / ((4 + 12E * I / (G * As * L^2)) * L^3)
            if R <: Asap._FixedFreeBending      # end i fixed
                d = [v1, θ1, v2]; P = [1 s*L -1; s*L L^2 -s*L; -1 -s*L 1]
            else                                 # end j fixed
                d = [v1, v2, θ2]; P = [1 -1 s*L; -1 1 -s*L; s*L -s*L L^2]
            end
            C[d, d] .= k .* P
        end
        return C
    end
    # Entrywise: zeros of the closed form exactly zero; every other entry within rtol.
    entrywise(K, C, rtol) = all(iszero(C[i]) ? iszero(K[i]) : abs(K[i] - C[i]) <= rtol * abs(C[i])
                                for i in eachindex(C))

    @testset "A-1084: closed-form condensed K at every length, analytic zeros exact" begin
        rels = (FixedFree, FreeFixed, FreeFree, Asap.Joist, Asap.FixedFreeTorsion, Asap.FreeFixedTorsion)
        E, G, A, Iz, Iy, J = 2e11, 7.7e10, 1e-2, 1e-4, 5e-5, 1e-5   # Pa, Pa, m², m⁴, m⁴, m⁴
        Ls = 10.0 .^ (0:-1:-7)                                         # m
        # rtol 1e-12: the Bernoulli–Euler condensation subtracts at most 4 − 1 = 3 (no
        # cancellation), measured ≤ 9e-16; 1e-12 leaves three orders for other platforms.
        # The reference is evaluated in 256-bit BigFloat and rounded once.
        cfb(R, L, Ay, Az) = setprecision(BigFloat, 256) do
            Float64.(closed_form(R, big(L), big(E), big(G), big(A), big(Iz), big(Iy), big(J), big(Ay), big(Az)))
        end
        @testset "$(nameof(R)), Bernoulli–Euler" for R in rels
            for L in Ls
                K = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Inf, Inf)
                @test entrywise(K, cfb(R, L, Inf, Inf), 1e-12)
            end
        end
        @testset "$(nameof(R)), Timoshenko" for R in rels
            Ay, Az = 4e-3, 3e-3                                        # m²
            for L in Ls
                K = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Ay, Az)
                C = cfb(R, L, Ay, Az)
                @test all(iszero(K[i]) for i in eachindex(C) if iszero(C[i]))
                ax = [1, 4, 7, 10]                                     # axial, torsion: untouched
                @test entrywise(K[ax, ax], C[ax, ax], 1e-12)
                # The propped planes: the condensation of a one-end release cancels
                # ~(1 + Φ) to leave 3, so its Float64 error grows as eps·Φ (measured
                # 1e-14 at Φ = 8e3, 1e-11 at 8e5); the closed form is checked where Φ < 1e4.
                Φ = 12E * Iz / (G * Ay * L^2)
                (R <: Union{FreeFree, Asap.Joist} || Φ < 1e4) && @test entrywise(K, C, 1e-12)
            end
        end
        @testset "BigFloat kernel: the same entries and zero pattern" begin
            for R in rels, L in (1.0, 1e-6)
                setprecision(BigFloat, 256) do
                    a = big.((L, E, G, A, Iz, Iy, J, Inf, Inf))
                    Kb = Asap._frame_local_K(R, a...)
                    @test eltype(Kb) == BigFloat
                    @test entrywise(Kb, closed_form(R, a...), 1e-60)
                end
            end
        end
    end

    @testset "A-1084: short released member in a frame = BigFloat solve" begin
        # A member of length 1e-6 m from a fixed support (node 1) to node 2 along +x,
        # node 2 also held by a 3 m fixed–fixed column from a fixed support (node 3);
        # force and moment on node 2. The short member is ~1e8 times stiffer than the
        # column in each DOF it keeps, so losing one of its entries changes node 2's
        # displacement by orders of magnitude. Reference: the same model assembled in
        # 256-bit BigFloat, the column by the kernel at BigFloat input (fixed–fixed, no
        # condensation) and the short member by the closed form above, rotated by its
        # BigFloat rotation (`_frame_geometry`, `_fill_R12!`), solved by dense LU.
        sec = Section(; A = 1e-2, E = 2e11, G = 7.7e10, Iz = 1e-4, Iy = 5e-5, J = 1e-5, ρ = 7850.0)
        Ls = 1e-6                                                       # m
        P = [1.0e3, -2.0e3, 1.5e3, 3.0e2, -5.0e2, 7.0e2]                # N, N·m
        for rel in (:fixedfree, :freefixed, :freefree, :joist, :fixedfree_torsion, :freefixed_torsion)
            n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([Ls, 0.0, 0.0], :free)
            n3 = Node([Ls, -3.0, 0.0], :fixed)
            es = Element[Element(n1, n2, sec; release = rel), Element(n3, n2, sec)]
            loads = AbstractLoad[NodeForce(n2, P[1:3]), NodeMoment(n2, P[4:6])]
            m = Model([n1, n2, n3], es, loads); Asap._first_order_state!(m, "test")
            u = setprecision(BigFloat, 256) do
                a, b = es
                bigpos(n) = big.(collect(n.position))
                Ra = Asap._fill_R12!(zeros(BigFloat, 12, 12),
                                     Asap._frame_geometry(bigpos(n1), bigpos(n2), big(a.Ψ))[3])
                Kg = zeros(BigFloat, 18, 18)
                Kg[a.globalID, a.globalID] .+= Ra' * closed_form(Asap._ReleaseDict[rel], big(Ls),
                    big.(Asap._frame_section_props(a))...) * Ra
                Kg[b.globalID, b.globalID] .+= Asap._frame_K_global(b, bigpos(n3), bigpos(n2),
                    big.(Asap._frame_section_props(b))...)
                F = zeros(BigFloat, 18); F[n2.globalID] .= big.(P)
                f = m._freeDOFs
                Float64.(Kg[f, f] \ F[f])
            end
            # Componentwise rtol 1e-6: cond(K_ff) reaches 2e20 here (3EI/L³ ≈ 6e22 N/m of
            # the short member against the column), so Float64 rounding of the entries
            # (≤ 9e-16, tested above) moves the solution; measured componentwise ≤ 3e-16
            # except the free–fixed types, 1.4e-7. Losing a real entry or keeping dust
            # changes components by orders of magnitude. Every component is nonzero.
            @test all(!iszero, u)
            @test all(abs.(m.u[m._freeDOFs] .- u) .<= 1e-6 .* abs.(u))
        end
    end
end
