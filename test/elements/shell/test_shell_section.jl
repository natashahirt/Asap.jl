# ShellSection: the stiffness-form shell section and its three constructors (user
# decision, 16 Dec 2026, `asap_audit_surface.md`), replacing ShellMaterial, Ply,
# Laminate and CompositeShellTri3 of Asap 0.6.
#
# Classical laminate theory has no corpus source (register A-494): every laminate check
# below is a closed form derived here (ENGINEERING JUDGMENT for the windows, which are
# round-off), plus a regression anchor to the 0.6 `laminate_stiffnesses` output captured
# at 958e73b. Pages are not cited because no book is in the corpus.

using Test
using Asap
using Asap: global_mass, local_mass, MASS_CONSISTENT_NO_ROTATION, rigid_link_transformation   # internal (0067: not exported)
using LinearAlgebra
using Unitful
using ForwardDiff

"""The message of the ArgumentError `f()` throws (`nothing` if it does not throw one)."""
_ss_msg(f) = try f(); nothing catch e; e isa ArgumentError ? e.msg : nothing end
_ss_throws(f, field) = (msg = _ss_msg(f); msg !== nothing && occursin(field, msg))

"""Plane-stress Q of a ply in its own axes (the textbook formulas, written out here)."""
function _ss_Q(p)
    ν21 = p.ν12 * p.E2 / p.E1
    d = 1 - p.ν12 * ν21
    return [p.E1/d p.ν12*p.E2/d 0; p.ν12*p.E2/d p.E2/d 0; 0 0 p.G12]
end

const _SS_CF = (; E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3)   # a carbon/epoxy ply, Pa

@testset "ShellSection" begin

    # -------------------------------------------------------------------------
    # Every constructor validates and names the field in an ArgumentError.
    # -------------------------------------------------------------------------
    @testset "validation" begin
        iso(; kw...) = ShellSection(; merge((; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0), kw)...)
        @test _ss_throws(() -> iso(t = 0.0), "t =")
        @test _ss_throws(() -> iso(t = -0.1), "t =")
        @test _ss_throws(() -> iso(E = 0.0), "E =")
        @test _ss_throws(() -> iso(E = NaN), "E =")
        @test _ss_throws(() -> iso(ν = 0.5), "ν =")
        @test _ss_throws(() -> iso(ν = -1.0), "ν =")
        @test _ss_throws(() -> iso(ρ = -1.0), "ρ =")
        @test _ss_throws(() -> iso(t = 0.2u"m"), "t =")                 # SI numbers only
        @test _ss_throws(() -> iso(E = 30u"GPa"), "E =")
        @test _ss_throws(() -> ShellSection(; t = 0.2, E = 30e9, ν = 0.2), "match no constructor")
        @test_throws MethodError ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0, κ = 0.8)   # 0067: spelled keywords; unknown ones are a MethodError

        s = iso()
        direct(; kw...) = ShellSection(; merge((; A = s.A, B = s.B, D = s.D, As = s.As, m = s.m, S = s.S, I = s.I, t = s.t), kw)...)
        @test direct() == s
        @test _ss_throws(() -> direct(A = zeros(2, 2)), "A must be a 3×3")
        @test _ss_throws(() -> direct(As = zeros(3, 3)), "As must be a 2×2")
        @test _ss_throws(() -> direct(A = fill(NaN, 3, 3)), "A =")
        @test _ss_throws(() -> direct(D = Matrix(s.D) .+ [0 1.0 0; 0 0 0; 0 0 0]), "D is not symmetric")
        @test _ss_throws(() -> direct(B = Matrix(s.A)), "[A B; B D] is not positive definite")
        @test _ss_throws(() -> direct(A = -Matrix(s.A)), "[A B; B D] is not positive definite")
        @test _ss_throws(() -> direct(As = [1.0 0; 0 -1.0]), "As =")
        @test _ss_throws(() -> direct(m = -1.0), "m =")
        @test _ss_throws(() -> direct(I = NaN), "I =")
        @test _ss_throws(() -> direct(t = 0.0), "t =")
        @test _ss_throws(() -> direct(A = Matrix(s.A) .* u"N/m"), "A must be")   # SI numbers only

        ply = (; t = 0.002, θ = 0.0, ρ = 1600.0, _SS_CF...)
        @test _ss_throws(() -> ShellSection(typeof(ply)[]), "empty")
        @test _ss_throws(() -> ShellSection([ply]; offset = Inf), "offset")
        @test _ss_throws(() -> ShellSection([(; ply..., θ = 45.0)]), "ply 1 θ")    # degrees refused
        @test _ss_throws(() -> ShellSection([ply, (; ply..., t = 0.0)]), "ply 2 t")
        @test _ss_throws(() -> ShellSection([(; ply..., angle = 0.0)]), "unknown key :angle")
        @test _ss_throws(() -> ShellSection([Base.structdiff(ply, NamedTuple{(:ρ,)})]), "no :ρ")
        @test _ss_throws(() -> ShellSection([(; ply..., ν12 = 4.0)]), "ply 1 ν12")
        @test _ss_throws(() -> ShellSection([(; ply..., G13 = -1.0)]), "ply 1 G13")
        @test _ss_throws(() -> ShellSection([(; ply..., E1 = 140u"GPa")]), "ply 1 E1")
        @test _ss_throws(() -> ShellSection([(0.002, 0.0)]), "named tuple")
    end

    # -------------------------------------------------------------------------
    # Proof 4: the direct constructor given the isotropic matrices is the same section,
    # bitwise, and a ShellTri3 on it has the same stiffness and mass, bitwise.
    # -------------------------------------------------------------------------
    @testset "direct ≡ isotropic (bitwise)" begin
        s = ShellSection(; t = 0.18, E = 31e9, ν = 0.2, ρ = 2400.0)
        d = ShellSection(; A = Matrix(s.A), B = Matrix(s.B), D = Matrix(s.D), As = Matrix(s.As),
                         m = s.m, S = s.S, I = s.I, t = s.t)
        @test d === s
        X = [0.0 0.0 0.0; 1.3 0.2 0.1; 0.4 1.1 -0.2]
        el(sec) = (e = ShellTri3(Tuple(Node(X[i, :], :free) for i in 1:3), sec); process!(e); e)
        es, ed = el(s), el(d)
        @test es.K == ed.K && es.M == ed.M && es._Br == ed._Br
    end

    # -------------------------------------------------------------------------
    # Isotropic formulas (the docstring; κ = 5/6 as in Asap 0.6's ShellTri3).
    # -------------------------------------------------------------------------
    @testset "isotropic section" begin
        t, E, ν, ρ = 0.2, 30e9, 0.2, 2400.0
        s = ShellSection(; t, E, ν, ρ)
        Dps = E / (1 - ν^2) .* [1 ν 0; ν 1 0; 0 0 (1 - ν) / 2]
        @test s.A ≈ t .* Dps rtol = 1e-15
        @test s.D ≈ (t^3 / 12) .* Dps rtol = 1e-15
        @test iszero(s.B)
        @test s.As ≈ (5 / 6) * E / (2 * (1 + ν)) * t * I(2) rtol = 1e-15
        @test s.m == ρ * t && s.t == t
        @test s.I ≈ ρ * t^3 / 12 rtol = 1e-15
    end

    # -------------------------------------------------------------------------
    # One isotropic ply ≡ the isotropic section (derived: A = Qt, B = 0, D = Qt³/12,
    # m = ρt, I = ρt³/12; Q of an isotropic ply with G12 = E/(2(1+ν)) is Dps). The layered
    # shear of one ply is (5/6)Gt (`_layered_shear`: D̃ = Qt³/12, ∫s²du = Q²t⁵/120, so
    # D̃²/(∫s²/G) = (5/6)Gt), at θ = 0 and π/2 (other angles are refused, A-753, and their
    # A, B, D, m, I are checked through the laminate sums). Round-off window 1e-15 relative.
    # -------------------------------------------------------------------------
    @testset "one isotropic ply ≡ isotropic section" begin
        t, E, ν, ρ = 0.2, 30e9, 0.2, 2400.0
        s = ShellSection(; t, E, ν, ρ)
        for θ in (0.0, π / 6, -π / 3)
            p = _angle_ply_section([(; t, E1 = E, E2 = E, G12 = E / (2 * (1 + ν)), ν12 = ν, θ, ρ)])
            for f in (:A, :D)
                @test norm(getfield(p, f) - getfield(s, f)) <= 1e-15 * norm(getfield(s, f))
            end
            @test norm(p.B) <= 1e-15 * norm(s.A) * t
            @test p.m ≈ s.m rtol = 1e-15
            @test p.I ≈ s.I rtol = 1e-15
            @test p.t == t
        end
        for θ in (0.0, π / 2)
            p = ShellSection([(; t, E1 = E, E2 = E, G12 = E / (2 * (1 + ν)), ν12 = ν, θ, ρ)])
            @test norm(p.As - s.As) <= 1e-15 * norm(s.As)
        end
    end

    # -------------------------------------------------------------------------
    # Q̄ of a ply at θ (fibre at θ from x): strain energy is frame-independent, so for any
    # strain e′ = (ε11, ε22, γ12) in ply axes, εᵀ·Q̄·ε = e′ᵀ·Q·e′ with ε its element-axes
    # components. ε from e′ by rotating the tensor [ε11 γ12/2; γ12/2 ε22] with the ply axes
    # e1 = (c, s), e2 = (−s, c) (derived here, independent of `_ply_Qbar`'s T matrices,
    # so it checks their sign convention). Six random strains: by polarisation they fix
    # all of Q̄. Window 1e-13 relative (round-off of T \ (Q T̄)).
    # -------------------------------------------------------------------------
    @testset "Q̄: strain energy is frame-independent" begin
        for θ in (0.0, π / 2, π / 4, π / 6, -π / 6, 1.0)
            ply = (; t = 1.0, θ, ρ = 0.0, _SS_CF...)
            Qb = _angle_ply_section([ply]).A                   # one ply of t = 1: A = Q̄
            Q = _ss_Q(ply)
            c, s = cos(θ), sin(θ)
            Rm = [c -s; s c]                             # columns e1, e2
            for k in 1:6
                e = [sin(3k), cos(5k), sin(7k + 1)]      # deterministic, generic
                εt = Rm * [e[1] e[3]/2; e[3]/2 e[2]] * Rm'
                ε = [εt[1, 1], εt[2, 2], 2 * εt[1, 2]]
                @test abs(ε' * Qb * ε - e' * Q * e) <= 1e-13 * norm(Q) * norm(e)^2
            end
        end
    end

    # -------------------------------------------------------------------------
    # One ply at θ = 30° against the four-term expansions of Q̄ (θ from the element x axis
    # to the fibre, counter-clockwise; Voigt [σxx, σyy, τxy] = Q̄·[εxx, εyy, γxy]):
    #   Q̄11 = Q11c⁴ + 2(Q12 + 2Q66)s²c² + Q22s⁴     Q̄12 = (Q11 + Q22 − 4Q66)s²c² + Q12(c⁴ + s⁴)
    #   Q̄22 = Q11s⁴ + 2(Q12 + 2Q66)s²c² + Q22c⁴     Q̄66 = (Q11 + Q22 − 2Q12 − 2Q66)s²c² + Q66(c⁴ + s⁴)
    #   Q̄16 = (Q11 − Q12 − 2Q66)c³s − (Q22 − Q12 − 2Q66)cs³
    #   Q̄26 = (Q11 − Q12 − 2Q66)cs³ − (Q22 − Q12 − 2Q66)c³s
    # With E1 = 140, E2 = 10, G12 = 5 GPa, ν12 = 0.3: ν21 = 0.3·10/140, 1 − ν12ν21 =
    # 0.993571…, Q11 = 140.905823148814, Q12 = 3.01941049604601, Q22 = 10.0647016534867,
    # Q66 = 5 (GPa); c = √3/2, s = 1/2 (c⁴ = 9/16, s²c² = 3/16, s⁴ = 1/16, c³s = 3√3/16,
    # cs³ = √3/16). Evaluated by hand (double precision, 16 Dec 2026), GPa:
    #   Q̄11 = 84.7708483105679   Q̄12 = 26.4441049604601   Q̄22 = 19.3502875629044
    #   Q̄16 = 41.8521874233641   Q̄26 = 14.8036801139357   Q̄66 = 28.4246944644141
    # A ply of t = 1 m has A = Q̄. Window 1e-13 relative (the 15 digits written above).
    # -------------------------------------------------------------------------
    @testset "Q̄ at θ = 30°: the four-term expansions, numerically" begin
        Qb = _angle_ply_section([(; t = 1.0, θ = π / 6, ρ = 0.0, _SS_CF...)]).A
        ref = 1e9 .* [84.7708483105679 26.4441049604601 41.8521874233641;
                      26.4441049604601 19.3502875629044 14.8036801139357;
                      41.8521874233641 14.8036801139357 28.4246944644141]
        @test maximum(abs.(Qb .- ref)) <= 1e-13 * maximum(abs, ref)
        @test Qb[1, 3] > 0 && Qb[2, 3] > 0          # the sign of the coupling terms at +30°
    end

    # -------------------------------------------------------------------------
    # Cross-ply [0/90], plies of t/2. Convention (the constructor's): plies listed bottom
    # first, z upward from the reference surface (here the mid-plane), so the 0° ply spans
    # z ∈ [−t/2, 0] and the 90° ply z ∈ [0, t/2]. B = Σ Q̄ₖ (zₖ² − zₖ₋₁²)/2:
    #   B11 = ½[Q11·(0 − t²/4) + Q22·(t²/4 − 0)] = −(Q11 − Q22)·t²/8,   B22 = +(Q11 − Q22)·t²/8,
    # every other entry 0 (B12: Q12(−t²/4 + t²/4) = 0; B66 likewise). So B = (Q̄90 − Q̄0)·t²/8.
    # A = (Q̄0 + Q̄90)·t/2, D = (Q̄0 + Q̄90)·t³/24. Window 1e-14 relative.
    # -------------------------------------------------------------------------
    @testset "cross-ply [0/90]: coupling in closed form" begin
        t = 0.004
        p0 = (; t = t / 2, θ = 0.0, ρ = 0.0, _SS_CF...)
        p90 = (; p0..., θ = π / 2)
        s = ShellSection([p0, p90])
        Q = _ss_Q(p0)
        Q90 = [Q[2, 2] Q[1, 2] 0; Q[1, 2] Q[1, 1] 0; 0 0 Q[3, 3]]
        b = (Q[1, 1] - Q[2, 2]) * t^2 / 8
        Bref = [-b 0 0; 0 b 0; 0 0 0]
        @test norm(s.B - Bref) <= 1e-14 * abs(b)
        @test norm(s.A - (Q + Q90) * t / 2) <= 1e-14 * norm(s.A)
        @test norm(s.D - (Q + Q90) * t^3 / 24) <= 1e-14 * norm(s.D)
    end

    # -------------------------------------------------------------------------
    # Symmetric stacks: B = 0; a balanced ±θ pair: A16 = A26 = 0 (derived: Q̄16 and Q̄26
    # are odd in θ). Windows 1e-14 of the scale.
    # -------------------------------------------------------------------------
    @testset "symmetric stack B = 0; balanced ±θ A16 = A26 = 0" begin
        ply(t, θ) = (; t, θ, ρ = 0.0, _SS_CF...)
        sym = _angle_ply_section([ply(0.001, π / 6), ply(0.002, -π / 4), ply(0.001, π / 2),
                            ply(0.002, -π / 4), ply(0.001, π / 6)])
        @test norm(sym.B) <= 1e-14 * norm(sym.A) * sym.t
        bal = _angle_ply_section([ply(0.002, π / 5), ply(0.002, -π / 5)])
        @test abs(bal.A[1, 3]) <= 1e-14 * norm(bal.A) && abs(bal.A[2, 3]) <= 1e-14 * norm(bal.A)
        @test norm(bal.B) > 1e-3 * norm(bal.A) * bal.t      # antisymmetric: B16, B26 ≠ 0
    end

    # -------------------------------------------------------------------------
    # Reference-surface offset e: the reference surface sits a distance e ABOVE the stack's
    # mid-plane (e > 0 moves the reference surface up, toward the last ply), and ply z is
    # measured from the reference surface, so a point at z₀ from the mid-plane has
    # z = z₀ − e. Then (each ∫ over the thickness of Q̄ or ρ):
    #   A = ∫Q̄ dz = A₀;   B = ∫Q̄ (z₀ − e) dz = B₀ − e·A₀;
    #   D = ∫Q̄ (z₀ − e)² dz = D₀ − 2e·B₀ + e²·A₀;   m = m₀;   I = I₀ − 2e·S₁ + e²·m₀,
    # S₁ = ∫ρ z₀ dz (zero for densities symmetric about the mid-plane). As is unchanged: the
    # layered shear (A-750) is computed about the mid-plane and its neutral axis moves with
    # the material, so `==` on a 0/90 stack (angle plies are refused there, A-753). A symmetric stack (B₀ = 0) offset by e > 0
    # has B = −e·A₀: the reference surface above the mid-plane, so stretching it with no
    # curvature leaves most of the material below it. Window 1e-12 relative.
    # -------------------------------------------------------------------------
    @testset "offset: parallel-axis shift" begin
        plies = [(; t = 0.002, θ = 0.0, ρ = 1600.0, _SS_CF...), (; t = 0.003, θ = π / 3, ρ = 1500.0, _SS_CF...),
                 (; t = 0.001, θ = -π / 4, ρ = 1700.0, _SS_CF...)]
        s0 = _angle_ply_section(plies)
        plies90 = [(; p..., θ = θ) for (p, θ) in zip(plies, (0.0, π / 2, 0.0))]   # unsymmetric 0/90
        h = s0.t
        S1 = sum(p.ρ * ((z + p.t)^2 - z^2) / 2 for (p, z) in zip(plies, cumsum([-h / 2; [q.t for q in plies[1:end-1]]])))
        for e in (1e-3, -2.5e-3, 0.01)
            s = _angle_ply_section(plies; offset = e)
            @test norm(s.A - s0.A) <= 1e-12 * norm(s0.A)
            @test norm(s.B - (s0.B - e * s0.A)) <= 1e-12 * norm(s0.A) * h
            @test norm(s.D - (s0.D - 2e * s0.B + e^2 * s0.A)) <= 1e-12 * norm(s0.A) * h^2
            @test s.m ≈ s0.m rtol = 1e-14
            @test s.I ≈ s0.I - 2e * S1 + e^2 * s0.m rtol = 1e-12
            @test ShellSection(plies90; offset = e).As == ShellSection(plies90).As
        end
    end

    # -------------------------------------------------------------------------
    # Mass per area and rotary inertia, by hand: plies t = 2, 2, 1 mm, ρ = 1600, 1500,
    # 1700 kg/m³, z = −2.5, −0.5, 1.5, 2.5 mm: m = 3.2 + 3.0 + 1.7 = 7.9 kg/m²;
    # I = Σρ(zₜ³ − z_b³)/3 = (1600·1.55e-8 + 1500·3.5e-9 + 1700·1.225e-8)/3
    #   = 1.6958333…e-5 kg; S = Σρ(zₜ² − z_b²)/2 = (1600·(−6) + 1500·2 + 1700·4)·1e-6/2
    #   = 1.0e-4 kg/m. Window 1e-14 (S: 1e-12, a sum of terms 96× larger).
    # -------------------------------------------------------------------------
    @testset "m = Σρt, S = Σρ∫z dz, I = Σρ∫z² dz (hand)" begin
        cf = (; E1 = 1.4e11, E2 = 1.0e10, G12 = 5.0e9, ν12 = 0.3, G13 = 4.0e9, G23 = 3.0e9)
        s = _angle_ply_section([(; t = 0.002, θ = 0.0, ρ = 1600.0, cf...), (; t = 0.002, θ = π / 2, ρ = 1500.0, cf...),
                          (; t = 0.001, θ = π / 4, ρ = 1700.0, cf...)])
        @test s.m ≈ 7.9 rtol = 1e-14
        @test s.I ≈ (1600 * 1.55e-8 + 1500 * 3.5e-9 + 1700 * 1.225e-8) / 3 rtol = 1e-14
        @test s.I ≈ 1.6958333333333333e-5 rtol = 1e-14
        @test s.S ≈ 1.0e-4 rtol = 1e-12
        # Proof 2 anchor: this stack through Asap 0.6 `laminate_stiffnesses` at 958e73b
        # (captured, 17 digits). 0.6 did not symmetrise; the new sums do, so the window is
        # round-off, 1e-14 relative. The 0.6 As anchor is dropped (A-750): 0.6's parabolic
        # shear weight is the defect A-750 replaced, and the 45° ply is refused (A-753).
        A06 = [3.461933860531992e8 4.632997843278218e7 3.271028037383178e7; 4.632997843278218e7 3.461933860531992e8 3.271028037383178e7; 3.2710280373831786e7 3.2710280373831786e7 5.6232925952552125e7]
        B06 = [-324148.09489575843 62465.85190510427 65420.56074766357; 62465.85190510427 199216.39108554996 65420.56074766355; 65420.560747663585 65420.56074766356 62465.85190510425]
        D06 = [920.4526120297152 158.98664030673382 133.56697819314647; 158.98664030673382 397.0881260484064 133.5669781931464; 133.5669781931465 133.5669781931464 179.6177809729212]
        for (M, R) in ((s.A, A06), (s.B, B06), (s.D, D06))
            @test norm(M - R) <= 1e-14 * norm(R)
        end
        # Lumped element mass, in element axes.
        X = [0.0 0.0 0.0; 1.0 0.0 0.0; 0.0 2.0 0.0]
        el = ShellTri3(Tuple(Node(X[i, :], :free) for i in 1:3), s; material_axis = (1.0, 0.0, 0.0)); process!(el)
        # Area 1: m/3 on translations, I/3 on θx, θy, (I − S²/m)/3 on θz, S/3 on u–θy and
        # −S/3 on v–θx; nothing between nodes.
        Ml = Asap.local_mass(el; type = MASS_LUMPED)
        Mn = zeros(6, 6)
        for k in 1:3; Mn[k, k] = s.m / 3; end
        Mn[4, 4] = Mn[5, 5] = s.I / 3; Mn[6, 6] = (s.I - s.S^2 / s.m) / 3
        Mn[1, 5] = Mn[5, 1] = s.S / 3; Mn[2, 4] = Mn[4, 2] = -s.S / 3
        @test norm(Ml - kron(Matrix(1.0I, 3, 3), Mn)) <= 1e-14 * norm(Mn)
        @test el.M ≈ Asap.global_mass(el; type = MASS_LUMPED) rtol = 1e-15   # process! stores it
    end

    @testset "0.6 anchor: Kaw-type stack with offset" begin
        # [0/30/−45], 5 mm plies, offset 1 mm, through 0.6 at 958e73b (captured). A, B, D
        # only: the As anchor is dropped as above (A-750, A-753).
        cf = (; E1 = 1.81e11, E2 = 1.03e10, G12 = 7.17e9, ν12 = 0.28, G13 = 6.0e9, G23 = 5.0e9, ρ = 1600.0)
        s = _angle_ply_section([(; t = 0.005, θ = 0.0, cf...), (; t = 0.005, θ = deg2rad(30.0), cf...),
                          (; t = 0.005, θ = deg2rad(-45.0), cf...)]; offset = 0.001)
        A06 = [1.739240863236912e9 3.883864106648623e8 5.663373085380718e7; 3.883864106648624e8 4.5325351237743104e8 -1.1406360954371348e8; 5.663373085380736e7 -1.1406360954371345e8 4.524825439996163e8]
        B06 = [-4.868074668953999e6 597135.1436197557 -1.1282898565700415e6; 597135.1436197557 704537.1847704183 -957592.5161725204; -1.1282898565700413e6 -957592.5161725204 533039.0102850016]
        D06 = [41428.942622267044 4878.320540157947 -3040.3477070161302; 4878.320540157947 7457.443437062411 -3566.664506575151; -3040.347707016129 -3566.664506575151 6144.219173519339]
        for (M, R) in ((s.A, A06), (s.B, B06), (s.D, D06))
            @test norm(M - R) <= 1e-14 * norm(R)
        end
    end

    # -------------------------------------------------------------------------
    # Proof 3, independent of 0.6: buckling of a simply supported, specially orthotropic
    # plate (cross-ply [0/90/90/0]: D16 = D26 = 0, B = 0) under a prescribed Nx.
    # Derived (Navier): w = sin(mπx/a)·sin(πy/b) satisfies
    # D11 w,xxxx + 2(D12 + 2D66) w,xxyy + D22 w,yyyy + Nx w,xx = 0 exactly, giving
    # Nx,cr = (π/a)²·min over m of [D11 m² + 2(D12 + 2D66)(a/b)² + D22 (a/b)⁴/m²].
    # Thin plate (t/b = 1/200, Kirchhoff limit) on 8×8 and 16×16 meshes. Windows written
    # before the run (ENGINEERING JUDGMENT): the error falls under refinement and is
    # within 3 % at 16×16.
    # -------------------------------------------------------------------------
    @testset "orthotropic plate buckling: closed form" begin
        a, b = 1.5, 1.0
        p0 = (; t = 0.00125, θ = 0.0, ρ = 0.0, _SS_CF...)
        p90 = (; p0..., θ = π / 2)
        sec = ShellSection([p0, p90, p90, p0])
        @test abs(sec.D[1, 3]) <= 1e-14 * sec.D[1, 1] && norm(sec.B) <= 1e-14 * norm(sec.A) * sec.t
        D11, D12, D22, D66 = sec.D[1, 1], sec.D[1, 2], sec.D[2, 2], sec.D[3, 3]
        Ncr = minimum((π / a)^2 * (D11 * m^2 + 2 * (D12 + 2D66) * (a / b)^2 + D22 * (a / b)^4 / m^2) for m in 1:6)
        function fe(n)
            nx, ny = round(Int, 1.5n), n
            grid = [Node([a * (i - 1) / nx, b * (j - 1) / ny, 0.0], :free) for i in 1:nx + 1, j in 1:ny + 1]
            for i in 1:nx + 1, j in 1:ny + 1
                (i in (1, nx + 1) || j in (1, ny + 1)) && (grid[i, j].dof = _with(grid[i, j].dof, 3, false))
            end
            grid[1, 1].dof = _with(grid[1, 1].dof, 1:2, false)
            grid[end, 1].dof = _with(grid[end, 1].dof, 2, false)
            shells = ShellTri3[]
            for i in 1:nx, j in 1:ny
                q = (grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])
                # Edge 1→2 is the element x axis, the axis of the prescribed Nx: along +x
                # for the first triangle, −x for the second (the same uniaxial stress).
                # The ply angles follow material_axis = X.
                push!(shells, ShellTri3((q[1], q[2], q[3]), sec; material_axis = (1.0, 0.0, 0.0)),
                      ShellTri3((q[3], q[4], q[1]), sec; material_axis = (1.0, 0.0, 0.0)))
            end
            m = Model(vec(grid), shells, Asap.AbstractLoad[])
            process!(m)
            return solve_buckling!(m, [-1.0, 0.0, 0.0]; n = 2).load_factors[1]
        end
        e8, e16 = abs(fe(8) / Ncr - 1), abs(fe(16) / Ncr - 1)
        @info "orthotropic buckling" Ncr e8 e16
        @test e16 < e8
        @test e16 <= 0.03
    end

    # -------------------------------------------------------------------------
    # A ShellTri3 on a coupled section (ported from test_composite_shell.jl): K symmetric
    # positive semi-definite with six zero modes, no Euler–Bernoulli mass (A-21), the
    # area load is the pressure times the area.
    # -------------------------------------------------------------------------
    @testset "ShellTri3 on a coupled section" begin
        nodes = (Node([0.0, 0.0, 0.0], :free), Node([1.0, 0.0, 0.0], :free), Node([0.5, 0.866, 0.0], :free))
        for (i, n) in enumerate(nodes)
            n.nodeID = i; n.globalID = collect(6(i - 1) + 1:6i)
        end
        sec = _angle_ply_section([(; t = 0.0005, θ = 0.0, ρ = 1600.0, _SS_CF...), (; t = 0.0005, θ = π / 4, ρ = 1600.0, _SS_CF...)])
        @test !iszero(sec.B)
        el = ShellTri3(nodes, sec; material_axis = (1.0, 0.0, 0.0)); process!(el)
        @test el.K == el.K'
        λ = eigvals(Symmetric(el.K))
        @test all(λ .>= -1e-12 * λ[end])
        @test count(x -> abs(x) <= 1e-10 * λ[end], λ) == 6
        @test_throws ArgumentError Asap.local_mass(el; type = MASS_CONSISTENT_NO_ROTATION)
        @test_throws ArgumentError Asap.global_mass(el; type = MASS_CONSISTENT_NO_ROTATION)
        @test _ss_throws(() -> ShellTri3(nodes, sec; membrane_only = true), "membrane_only")
        nf = Asap.nodal_forces(AreaLoad(el, 5000.0; direction = (0.0, 0.0, -1.0)))
        @test sum(f[2][3] for f in nf) ≈ -5000.0 * el.area rtol = 1e-12
    end

    # -------------------------------------------------------------------------
    # membrane_only ShellTri3 on a one-ply orthotropic section (menegroth RC walls: cracked E on
    # E1/E2, G12 unscaled). One ply at offset 0 has B = 0 exactly, so membrane_only is accepted
    # and K = Ae·Bmᵀ A Bm is linear in t; with G12 = E/(2(1+ν)) the ply is isotropic.
    # -------------------------------------------------------------------------
    @testset "membrane_only on a one-ply orthotropic section" begin
        nodes = (Node([0.0, 0.0, 0.0], :free), Node([1.0, 0.0, 0.0], :free), Node([0.5, 0.866, 0.0], :free))
        for (i, n) in enumerate(nodes)
            n.nodeID = i; n.globalID = collect(6(i - 1) + 1:6i)
        end
        memK(sec) = (el = ShellTri3(nodes, sec; membrane_only = true, material_axis = (1.0, 0.0, 0.0)); process!(el); copy(el.K))
        E0, ν = 30e9, 0.2
        ply(t; E = 0.35 * E0, G12 = 0.4 * E0) = (; t, E1 = E, E2 = E, G12, ν12 = ν, θ = 0.0, ρ = 0.0)

        @testset "K is linear in thickness; unsymmetric stack refused" begin
            t = 0.2
            s1, s2 = ShellSection([ply(t)]), ShellSection([ply(2t)])
            @test iszero(s1.B) && iszero(s2.B)
            K1, K2 = memK(s1), memK(s2)
            @test maximum(abs, K1) > 0
            @test isapprox(K2, 2 .* K1; rtol = 1e-14)
            # two plies of different thickness, 0 then 90 deg: B ≠ 0, so membrane_only is refused
            unsym = ShellSection([ply(0.1), (; ply(0.2)..., θ = π / 2)])
            @test !iszero(unsym.B)
            @test _ss_throws(() -> ShellTri3(nodes, unsym; membrane_only = true), "membrane_only")
        end

        @testset "G12 = E/(2(1+ν)) ≡ isotropic section" begin
            t, E = 0.2, 0.35 * E0
            Kp = memK(ShellSection([ply(t; E, G12 = E / (2 * (1 + ν)))]))
            Ki = memK(ShellSection(; t, E, ν, ρ = 0.0))
            @test maximum(abs, Ki) > 0
            @test isapprox(Kp, Ki; rtol = 1e-14)
            # the unscaled G12 = 0.4·E0 is a different membrane stiffness
            @test !isapprox(memK(ShellSection([ply(t; E)])), Ki; rtol = 1e-3)
        end
    end

    # -------------------------------------------------------------------------
    # First mass moment S = ∫ρz dz (register A-495, 16 Dec 2026). Oracle: the same plate
    # written as its mid-plane (S = 0) tied to the reference-surface nodes by rigid links,
    # u_slave = u_master + θ × r (`rigid_link_transformation`): the element mass must be
    # Tᵀ M₀ T exactly, lumped and consistent, on a tilted triangle and on both sides.
    # -------------------------------------------------------------------------
    @testset "first mass moment S: hand, rigid-link oracle, symmetric bitwise, seed vs FD" begin
        ply = (; t = 0.2, E1 = 30e9, E2 = 12e9, G12 = 5e9, ν12 = 0.25, θ = 0.3, ρ = 2400.0)
        e = 0.15
        so, s0 = _angle_ply_section([ply]; offset = e), _angle_ply_section([ply])
        # Hand: the reference surface e above the mid-plane puts the mass e below it.
        @test so.S ≈ -s0.m * e rtol = 1e-14
        @test so.I ≈ s0.I + s0.m * e^2 rtol = 1e-14
        @test s0.S === 0.0 && ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0).S === 0.0
        # direct constructor: S is required, S² ≤ m·I, plain SI only
        d(; kw...) = ShellSection(; merge((; A = so.A, B = so.B, D = so.D, As = so.As, m = so.m, S = so.S, I = so.I, t = so.t), kw)...)
        @test d() == so
        @test _ss_throws(() -> ShellSection(; A = so.A, B = so.B, D = so.D, As = so.As, m = so.m, I = so.I, t = so.t), "match no constructor")
        @test _ss_throws(() -> d(S = 1.01 * sqrt(so.m * so.I)), "exceeds m·I")
        @test _ss_throws(() -> d(S = -72.0u"kg/m"), "plain number")
        @test _ss_throws(() -> d(S = NaN), "finite")

        # tilted triangle; n = the section's z (σẑ), the mid-plane at −e·n
        X = [0.1 0.2 0.0; 1.4 0.4 0.5; 0.3 1.1 0.9]
        z = normalize(cross(X[2, :] - X[1, :], X[3, :] - X[1, :]))
        for (ref, σ) in ((Tuple(z .+ [0.1, 0.0, 0.0]), 1), (Tuple(-z), -1))
            ax = (1.0, 0.0, 0.0)
            el = ShellTri3(Tuple(Node(X[i, :], :free) for i in 1:3), so; material_axis = ax, reference_normal = ref)
            el0 = ShellTri3(Tuple(Node(X[i, :] .- e * σ .* z, :free) for i in 1:3), s0; material_axis = ax, reference_normal = ref)
            process!(el); process!(el0)
            T = zeros(18, 18)
            for i in 1:3
                T[(6i - 5):(6i), (6i - 5):(6i)] = rigid_link_transformation(el.nodes[i], el0.nodes[i])
            end
            for type in (MASS_LUMPED, MASS_CONSISTENT)
                M, M0 = global_mass(el; type = type), T' * global_mass(el0; type = type) * T
                @test norm(M - M0) <= 1e-14 * norm(M0)
            end
            @test el.M == global_mass(el; type = MASS_LUMPED)
            # the side matters: the section's mass on the other side is a different matrix
            elr = ShellTri3(Tuple(Node(X[i, :], :free) for i in 1:3), so; material_axis = ax, reference_normal = Tuple(-σ .* z))
            process!(elr)
            @test norm(global_mass(elr; type = MASS_CONSISTENT) - global_mass(el; type = MASS_CONSISTENT)) > 1e-3 * norm(global_mass(el; type = MASS_CONSISTENT))
        end

        # A stack symmetric about the reference surface: S = 0 exactly, and the mass is the
        # 0.6 one bitwise: m·A/3, I·A/3 (lumped), (A/12)·[2 1 1; 1 2 1; 1 1 2]·m, ·I.
        cf = (; E1 = 1.4e11, E2 = 1.0e10, G12 = 5.0e9, ν12 = 0.3, ρ = 1600.0)
        ss = _angle_ply_section([(; t = 0.00137, θ = deg2rad(a), cf...) for a in (0, 45, -45, 90, -45, 45, 0)])
        @test ss.S === 0.0
        el = ShellTri3(Tuple(Node(X[i, :], :free) for i in 1:3), ss; material_axis = (1.0, 0.0, 0.0)); process!(el)
        A = el.area
        L = zeros(18, 18); C = zeros(18, 18)
        for b in (0, 6, 12), k in 1:3
            L[b + k, b + k] = ss.m * A / 3.0; L[b + 3 + k, b + 3 + k] = ss.I * A / 3.0
        end
        for i in 0:2, j in 0:2, k in 1:3
            w = i == j ? 2 : 1
            C[6i + k, 6j + k] = w * (ss.m * A / 12.0); C[6i + 3 + k, 6j + 3 + k] = w * (ss.I * A / 12.0)
        end
        @test local_mass(el; type = MASS_LUMPED) == L
        @test local_mass(el; type = MASS_CONSISTENT) == C
        @test global_mass(el; type = MASS_LUMPED) == L

        # Seed: d/d(offset) of the offset ply (B = −e·A, D = D₀ + e²A, S = −m·e,
        # I = I₀ + m·e²: dB = −A, dD = 2eA, dS = −m, dI = 2me) against a central FD of the
        # rebuilt model's first eigenvalues; without dS the match breaks.
        function plate(off)
            g = [Node([0.5 * (i - 1), 0.4 * (j - 1), 0.0], i == 1 ? :fixed : :free) for i in 1:5, j in 1:4]
            sec = _angle_ply_section([ply]; offset = off)
            shs = ShellTri3[]
            for i in 1:4, j in 1:3
                a, b, c, dd = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
                push!(shs, ShellTri3((a, b, c), sec; material_axis = (1.0, 0.0, 0.0)),
                      ShellTri3((a, c, dd), sec; material_axis = (1.0, 0.0, 0.0)))
            end
            mdl = Model(vec(g), shs, Asap.AbstractLoad[NodeForce(g[end, end], [0.0, 0.0, -1.0])])
            Asap._first_order_state!(mdl, "test")
            return mdl, shs
        end
        m, sh = plate(e)
        A0 = s0.A
        full = ParameterSeed(shells = [x => (; B = -A0, D = 2e .* A0, S = -s0.m, I = 2e * s0.m) for x in sh])
        noS = ParameterSeed(shells = [x => (; B = -A0, D = 2e .* A0, I = 2e * s0.m) for x in sh])
        # FD reference (A-706): the 4-point central stencil at h = 1e-4 (truncation O(h⁴)).
        # With the drilling penalty offset-invariant, mode 3's derivative is 0 and the
        # two-point FD at h = 1e-6 is eigen-solver round-off (−0.17, above the 1e-6·‖fd‖
        # window), while at h = 1e-4 its truncation is already 5e-7·‖fd‖ (measured 16 Dec 2026).
        h = 1e-4
        for type in (MASS_CONSISTENT, MASS_LUMPED)
            r = modal_analysis(m; n_modes = 4, mass_type = type)
            dλ = modal_tangent(m, r, 1:3, [full, noS])
            λ(off) = modal_analysis(plate(off)[1]; n_modes = 4, mass_type = type).omegas[1:3] .^ 2
            fd = (8 .* (λ(e + h) .- λ(e - h)) .- (λ(e + 2h) .- λ(e - 2h))) ./ (12h)
            @test norm(dλ[:, 1] - fd) <= 1e-6 * norm(fd)
            @test norm(dλ[:, 2] - fd) > 1e-2 * norm(fd)
        end
    end

    # A-706: an offset section and the rigid-link model of the same shell at its centroid
    # (links from the reference nodes down to the centroid-surface nodes) are the same
    # structure; the two discretizations differ only at the element level (the bubble), so
    # the gap must close under refinement. Before the fix the drilling penalty was weighted
    # from D about the reference surface (+e²A) and tied the reference-surface in-plane
    # rotation, and the gap stalled at 0.3 % (then 0.1 %) on every mesh. Cantilever strip
    # 4 × 1 m, t = 0.2 m, e = 0.15 m (e/t = 0.75), drilling_scale 1, n × n/4 bays, a fixed
    # total tip load (in-plane and transverse). Windows written before the run (ENGINEERING
    # JUDGMENT): the gap falls by ≥ 3× per halving (O(h²) gives 4×) and is < 2e-4 at n = 32.
    @testset "offset section vs rigid-link model of the centroid shell (A-706)" begin
        ply = (; t = 0.2, E1 = 30e9, E2 = 30e9, G12 = 30e9 / 2.4, ν12 = 0.2, θ = 0.0, ρ = 0.0)
        e, L, W = 0.15, 4.0, 1.0
        function tip(n, link)
            ny = n ÷ 4
            g = [Node([L * (i - 1) / n, W * (j - 1) / ny, 0.0], i == 1 ? :fixed : :free) for i in 1:(n + 1), j in 1:(ny + 1)]
            nodes = vec(g); links = RigidLink[]
            if link
                sec = ShellSection([ply])
                q = [Node([x.position[1], x.position[2], -e], :free) for x in g]
                append!(links, RigidLink(g[k], q[k]) for k in eachindex(g))
                append!(nodes, vec(q))
            else
                sec = ShellSection([ply]; offset = e); q = g
            end
            sh = ShellTri3[]
            for i in 1:n, j in 1:ny
                a, b, c, d = q[i, j], q[i + 1, j], q[i + 1, j + 1], q[i, j + 1]
                push!(sh, ShellTri3((a, b, c), sec), ShellTri3((a, c, d), sec))
            end
            w(j) = (j == 1 || j == ny + 1 ? 0.5 : 1.0) / ny
            loads = Asap.AbstractLoad[NodeForce(g[end, j], w(j) .* [4e4, 0.0, -4e3]) for j in 1:(ny + 1)]
            mdl = Model(nodes, sh, loads)
            append!(mdl.links, links)
            Asap._first_order_state!(mdl, "test")
            return reduce(vcat, [g[end, j].displacement for j in (1, ny + 1)])
        end
        gap = [(a = tip(n, false); b = tip(n, true); norm(a - b) / norm(b)) for n in (8, 16, 32)]
        println("A-706 offset vs rigid link, gap at n = 8, 16, 32: ", gap)
        @test gap[1] / gap[2] >= 3 && gap[2] / gap[3] >= 3
        @test gap[3] < 2e-4
    end

end
