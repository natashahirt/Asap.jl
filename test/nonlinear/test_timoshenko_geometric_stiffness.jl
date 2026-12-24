#=
Shear-consistent geometric stiffness of Timoshenko frame members (register A-95)
=================================================================================

User decision (15 Dec 2026): the axial force works on the total slope v′, over the shape
functions of the elastic stiffness (the Engesser form). Checked here:

- the cubic K_G (`cubic_local_Kg`, the oracle 0062 moved to test/) against Gauss quadrature of
  P ∫ v′ᵀ v′ dx over the `_shape_sum` shapes (exact: the integrand is a polynomial of
  degree 4), both planes, and its Φ = 0 reduction to the cubic form;
- one end released: against the fixed-fixed form condensed with the map of the Timoshenko
  ELASTIC stiffness (`_frame_local_K`, Schur complement), an independent route; both ends
  released: the chord form, for any Φ;
- the buckling load of a column equals Engesser's P_cr = P_e / (1 + P_e/(G·As)) at every
  mesh (1, 2, 8 elements) for pinned, cantilever and fixed-fixed columns, both bending
  planes, with and without released end members: `solve_buckling!` solves the exact
  element's K(λ)φ = 0 (proposal 0062 §4; before 0062 the cubic pencil converged to it from
  above at O(h²));
- the derivatives: the dual kernel `_frame_Kg_global` against BigFloat central
  differences for every input (ends, N, E, G, Iz, Iy, Ay, Az) and release, and
  `buckling_tangent`, `pdelta_tangent`, `pdelta_adjoint` against Richardson-extrapolated
  differences of the full analyses, for section and geometry seeds on Timoshenko members.

ENGINEERING JUDGMENT (closed form): with the shear force V = G·As·(v′ − θ) and the axial
force working on v′, the column equations are EI θ″ + G·As(v′ − θ) = 0 and
(G·As(v′ − θ) − P v′)′ = 0. With no end shear (pinned and cantilever ends, and the
symmetric fixed-fixed mode) G·As(v′ − θ) = P v′, so θ = v′(1 − P/(G·As)) and
EI(1 − P/(G·As)) v‴ + P v′ = 0: the Euler problem with EI scaled by (1 − P/(G·As)), so
P = P_e(1 − P/(G·As)), i.e. P_cr = P_e/(1 + P_e/(G·As)) (Engesser). Timoshenko & Gere,
Theory of Elastic Stability, 2nd ed., §2.8, give this result; it is not yet in the corpus
(only a scan of Timoshenko & Goodier was added), so the page is not cited.

Tolerances (ENGINEERING JUDGMENT): closed form vs quadrature and condensation 1e-12
relative (round-off); buckling: 1e-10 of the closed form at every mesh (0062 §9 T3); FD as test_eigen_sensitivities.jl (kernel 1e-12 vs
BigFloat; full analyses 1e-5 after Richardson converged to 1e-6).
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra

@isdefined(cubic_local_Kg) || include(joinpath(@__DIR__, "cubic_kg_oracle.jl"))   # the cubic K_G of A-95 (0062 §7: an oracle in test/)

const _TG_E, _TG_G = 200e9, 77e9

"""P ∫₀ᴸ N′ᵀN′ dx over the `_shape_sum` shapes on (v₁, θ₁, v₂, θ₂), by 5-point
Gauss–Legendre (exact for the degree-4 integrand)."""
function _tg_quad(L, P, Φ)
    shp(x) = [Asap._shape_sum(x, x / L, L, Φ, (i == j ? 1.0 : 0.0 for j in 1:4)...) for i in 1:4]
    n = 5
    β = [k / sqrt(4k^2 - 1) for k in 1:n-1]
    Eg = eigen(SymTridiagonal(zeros(n), β))
    K = zeros(4, 4)
    for (ξ, w) in zip(Eg.values, 2 .* Eg.vectors[1, :] .^ 2)
        dN = ForwardDiff.derivative(shp, L / 2 * (1 + ξ))
        K .+= P * w * L / 2 .* (dN * dN')
    end
    return K
end

const _TG_PLANES = ((2, 6, 8, 12, 1.0), (3, 5, 9, 11, -1.0))   # (v1, θ1, v2, θ2, s); θ = s·v′

@testset "Timoshenko geometric stiffness (A-95)" begin
    @testset "closed form = quadrature over the elastic shape functions (Φ = $Φ)" for Φ in (0.0, 0.37, 2.4)
        L, P = 2.7, -4.1e4
        K = cubic_local_Kg(L, P, (Φ, 0.6Φ))
        for (k, (v1, θ1, v2, θ2, s)) in enumerate(_TG_PLANES)
            Kq = _tg_quad(L, P, k == 1 ? Φ : 0.6Φ)
            idx = (v1, θ1, v2, θ2); sg = (1.0, s, 1.0, s)
            for a in 1:4, b in 1:4
                @test isapprox(K[idx[a], idx[b]], sg[a] * sg[b] * Kq[a, b]; rtol = 1e-12, atol = 1e-12 * abs(P))
            end
        end
        @test K == K'
        @test count(!iszero, K) == 32
    end

    @testset "Φ = 0: the cubic form (P/L)[6/5, L/10, 2L²/15, −L²/30]" begin
        L, P = 3.0, 1.0e5
        K = cubic_local_Kg(L, P, (0.0, 0.0))
        # Bitwise the Bernoulli–Euler form as written before A-95 (coefficient × P/L).
        c = P / L
        @test K[2, 2] == 6.0 / 5.0 * c && K[2, 6] == L / 10.0 * c && K[6, 6] == 2.0 * L^2 / 15.0 * c
        @test K[6, 12] == -L^2 / 30.0 * c && K[3, 5] == -(L / 10.0) * c && K[5, 5] == 2.0 * L^2 / 15.0 * c
    end

    @testset "one end released ($R): = fixed-fixed form condensed with the Timoshenko elastic map" for
            R in (Asap.FixedFree, Asap.FreeFixed, Asap.FixedFreeTorsion, Asap.FreeFixedTorsion)
        L, N = 3.7, -2.3e4
        Iz, Iy, Ay, Az = 3e-4, 1e-4, 2e-3, 1.5e-3
        Φ = Asap._shear_params(_TG_E, _TG_G, Iz, Iy, Ay, Az, L)
        @test Φ[1] > 0.1 && Φ[2] > 0.05
        K = cubic_local_Kg(R, L, N, Φ)
        Kff = Asap._frame_local_K(Asap.FixedFixed, L, _TG_E, _TG_G, 0.01, Iz, Iy, 1e-6, Ay, Az)
        c = collect(Asap._released_dofs(R)); r = setdiff(1:12, c)
        T = zeros(12, length(r)); T[r, :] = Matrix(1.0I, length(r), length(r))
        T[c, :] = -(Kff[c, c] \ Kff[c, r])
        Kc = T' * cubic_local_Kg(L, N, Φ) * T
        @test isapprox(Kc, K[r, r]; rtol = 1e-10, atol = 1e-10 * abs(N))
        @test all(iszero, K[c, :]) && all(iszero, K[:, c])
        @test K == K'
        # Φ matters: the Bernoulli–Euler form differs by more than 1e-3.
        @test norm(K - cubic_local_Kg(R, L, N, (0.0, 0.0))) > 1e-3 * norm(K)
    end

    @testset "both ends released ($R): the chord form for any Φ" for R in (Asap.FreeFree, Asap.Joist)
        L, N = 2.5, -3.0e4
        for Φ in ((0.0, 0.0), (0.4, 1.3))
            K = cubic_local_Kg(R, L, N, Φ)
            # The general map with θ₁ = θ₂ = s·(v₂ − v₁)/L, applied by hand.
            T = Matrix(1.0I, 12, 12)
            for (v1, θ1, v2, θ2, s) in _TG_PLANES, θ in (θ1, θ2)
                T[θ, :] .= 0.0; T[θ, v1] = -s / L; T[θ, v2] = s / L
            end
            @test isapprox(T' * cubic_local_Kg(L, N, Φ) * T, K; rtol = 1e-12, atol = 1e-12 * abs(N / L))
            @test K[2, 2] == K[8, 8] == K[3, 3] == K[9, 9] == N / L
        end
    end

    # Column along z, n elements, buckling in one plane: `plane` :v (local y = +X; Iz, Ay;
    # sway in X, rotation about Y) or :w (local z = +Y; Iy, Az; sway in Y, rotation about
    # X), U-5; the other plane's sway and rotation and the twist are held at every node.
    # Ends: :pinned (both ends' translations held but the top's z), :cantilever (base
    # clamped, top free) or :fixed (both clamped, top free in z). `released`: pinned ends by
    # releasing the end members' outer bending rotations instead of freeing the nodes'.
    function _tg_column(ends, n, plane; L = 3.0, Iz = 2e-5, Iy = 1.2e-5, Ay = 3e-4, Az = 2e-4, released = false)
        sec = Section(; A = 0.02, E = _TG_E, G = _TG_G, Iz = Iz, Iy = Iy, J = 1e-5, ρ = 7850.0, Ay = Ay, Az = Az)
        t, r = plane === :v ? (1, 5) : (2, 4)          # the plane's sway and rotation (global)
        function dofs(trans, rot, z)
            f = fill(false, 6)
            f[t] = trans; f[r] = rot; f[3] = z
            return f
        end
        free_rot = ends === :pinned && !released
        base = ends === :pinned ? dofs(false, free_rot, false) : fill(false, 6)
        top = ends === :cantilever ? dofs(true, true, true) : ends === :pinned ? dofs(false, free_rot, true) :
              dofs(false, false, true)
        zs = range(0.0, L; length = n + 1)
        nodes = [Node([0.0, 0.0, z], i == 1 ? base : i == n + 1 ? top : dofs(true, true, true))
                 for (i, z) in enumerate(zs)]
        rel(i) = released ? (i == 1 ? :freefixed : i == n ? :fixedfree : :fixedfixed) : :fixedfixed
        els = [Element(nodes[i], nodes[i + 1], sec; release = rel(i)) for i in 1:n]
        m = Model(nodes, els, [NodeForce(nodes[end], [0.0, 0.0, -1.0e5])])
        return m, sec
    end

    @testset "column buckling = Engesser at every mesh: $ends, plane $plane$(rl ? ", released ends" : "")" for
            (ends, rl) in ((:pinned, false), (:pinned, true), (:cantilever, false), (:fixed, false)), plane in (:v, :w)
        L = 3.0
        k = ends === :pinned ? 1.0 : ends === :cantilever ? 2.0 : 0.5         # effective length factor
        for n in (1, 2, 8)
            (rl && n == 1) && continue                     # released ends need two end members
            m, sec = _tg_column(ends, n, plane; L = L, released = rl)
            I, As = plane === :v ? (sec.Iz, sec.Ay) : (sec.Iy, sec.Az)
            Pe = π^2 * _TG_E * I / (k * L)^2
            hand = Pe / (1 + Pe / (_TG_G * As)) / 1.0e5
            @test Pe / (_TG_G * As) > 0.03                                    # shear matters
            # The exact element (0062 §9 T3, Engesser where the transverse force is zero
            # along the member): the closed form at any mesh, to 1e-10. It is one of the
            # roots, not always the lowest: an element also buckles between its nodes in the
            # plane held at them (a member root, 0062 §4.2), lower for the clamped single
            # element in plane :v (4π²E·Iy < 4π²E·Iz).
            # In these meshes a higher root lies on a member's clamped pole (pinned: the
            # sin 2πx/L mode at the single member's pole, the halves' pole at two elements in
            # plane w; fixed, two elements, plane w: 112.762178243630, 1.5e-14 from the halves'
            # pole). Interim (user 24 Dec 2026, register A-797): refused by name until 0066
            # piece 2b; the Engesser root, the lowest root in these cases, is checked at n = 1.
            onpole = (ends, n, plane, rl) in ((:pinned, 1, :v, false), (:pinned, 1, :w, false),
                                              (:pinned, 2, :w, false), (:fixed, 2, :w, false))
            onpole && @test_throws r"Interim guard" solve_buckling!(_tg_column(ends, n, plane; L = L)[1]; n = 4)
            λs = solve_buckling!(m; n = onpole ? 1 : 4).load_factors
            @test minimum(abs.(λs ./ hand .- 1)) <= 1e-10
            # The shear correction is resolved: the Bernoulli–Euler P_e is off by far more.
            @test abs(Pe / 1.0e5 / hand - 1) > 1e-2
        end
    end

    @testset "kernel: dual _frame_Kg_global = BigFloat FD, every input ($R)" for
            R in (:fixedfixed, :fixedfree, :freefixed, :joist)
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([3.0, 1.0, 2.0], :free)
        el = Element(a, b, Section(; A = 0.01, E = _TG_E, G = _TG_G, Iz = 3e-5, Iy = 8e-5, J = 1e-5, ρ = 7850.0, Ay = 2e-3, Az = 3e-3); release = R)
        Model([a, b], [el], [NodeForce(b, [0.0, 0.0, -1.0])]) |> process!
        xs = Asap._node_position_m(a); xe = Asap._node_position_m(b)
        pr = Asap._frame_section_props(el)
        N0 = -1234.5
        @test Asap._frame_Kg_global(el, xs, xe, N0, pr...) == geometric_stiffness(el, N0)
        dx = (0.3, -0.2, 0.5); dN = 10.0
        dpr = (3e9, -2e9, 1e-3, 2e-6, -3e-6, 1e-6, 4e-4, -5e-4)            # E, G, A, Iz, Iy, J, Ay, Az
        setprecision(BigFloat, 256) do
            hb = big"1e-30"
            Fb(s) = Asap._frame_Kg_global(el, BigFloat.(collect(xs)), BigFloat.(collect(xe)) .+ s .* BigFloat.(collect(dx)),
                                          big(N0) + s * dN, (big.(pr) .+ s .* big.(dpr))...)
            ref = Float64.((Fb(hb) .- Fb(-hb)) ./ (2hb))
            d = Asap._tangent_part.(Asap._frame_Kg_global(el, Asap._tangent_number.(collect(xs), 0.0),
                    Asap._tangent_number.(collect(xe), collect(dx)), Asap._tangent_number(N0, dN),
                    Asap._tangent_number.(pr, dpr)...))
            @test maximum(abs, d .- ref) <= 1e-12 * maximum(abs, ref)
            # The section part alone is not zero (Φ enters K_G), except both ends released
            # (the chord form has no Φ).
            Fs(s) = Asap._frame_Kg_global(el, BigFloat.(collect(xs)), BigFloat.(collect(xe)), big(N0),
                                          (big.(pr) .+ s .* big.(dpr))...)
            dS = maximum(abs, Float64.((Fs(hb) .- Fs(-hb)) ./ (2hb)))
            R === :joist ? (@test dS == 0) : (@test dS > 1e-6 * maximum(abs, ref))
        end
    end

    # Portal in the xz plane on Timoshenko members, columns of two elements; the right beam
    # element hinged at its far end (:fixedfree), so the released form is in the chain.
    function _tg_portal(; Ay = 1.5e-3, Ic = 8e-5, H = 4.0, Gc = _TG_G, tol = 1e-12, pdelta = false)
        W = 6.0
        n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, H / 2], :free), Node([0.0, 0.0, H], :free),
             Node([W / 2, 0.0, H], :free), Node([W, 0.0, H], :free), Node([W, 0.0, H / 2], :free),
             Node([W, 0.0, 0.0], :fixed)]
        secc = Section(; A = 0.01, E = _TG_E, G = Gc, Iz = Ic, Iy = 3e-5, J = 1e-5, ρ = 7850.0, Ay = Ay, Az = Ay)
        secb = Section(; A = 0.012, E = _TG_E, G = _TG_G, Iz = 3e-5, Iy = 2e-4, J = 1e-5, ρ = 7850.0, Ay = 3e-3, Az = 2.5e-3)
        els = [Element(n[1], n[2], secc), Element(n[2], n[3], secc), Element(n[3], n[4], secb),
               Element(n[4], n[5], secb; release = :fixedfree), Element(n[6], n[5], secc), Element(n[7], n[6], secc)]
        loads = Asap.AbstractLoad[NodeForce(n[3], [2e4, 0.0, -8e5]), NodeForce(n[5], [0.0, 0.0, -8e5]),
                                  LineLoad(els[3], [0.0, 0.0, -1e4]), LineLoad(els[4], [0.0, 0.0, -1e4])]
        model = Model(n, els, loads)
        process!(model)
        pdelta && solve_pdelta!(model; tol = tol, max_iter = 100)
        return model, els, n
    end
    _tg_cols = (1, 2, 5, 6)
    function _tg_fd(f, p0)
        D(h) = (f(p0 + h) .- f(p0 - h)) ./ (2h)
        R(h) = (4 .* D(h / 2) .- D(h)) ./ 3
        h = 1e-3 * abs(p0)
        r1 = R(h); r2 = R(h / 2)
        return r2, isapprox(r1, r2; rtol = 1e-6)
    end
    _tg_seeds(els, n) = [ParameterSeed(frames = [els[k] => (; Ay = 1.0, Az = 1.0) for k in _tg_cols]),
                         ParameterSeed(frames = [els[k] => (; Iz = 1.0) for k in _tg_cols]),   # in plane (U-5)
                         ParameterSeed(frames = [els[k] => (; G = 1.0) for k in _tg_cols]),
                         ParameterSeed(nodes = [n[2] => (0.0, 0.0, 0.5), n[3] => (0.0, 0.0, 1.0), n[4] => (0.0, 0.0, 1.0),
                                                n[5] => (0.0, 0.0, 1.0), n[6] => (0.0, 0.0, 0.5)])]
    _tg_refs = ((p -> (; Ay = p), 1.5e-3), (p -> (; Ic = p), 8e-5), (p -> (; Gc = p), _TG_G), (p -> (; H = p), 4.0))

    @testset "buckling_tangent on Timoshenko members = FD of solve_buckling!" begin
        model, els, n = _tg_portal()
        r = solve_buckling!(model; n = 4)
        modes = 1:3
        d = buckling_tangent(model, factor_stiffness(model), model.u, r, modes, _tg_seeds(els, n))
        for (j, (kw, p0)) in enumerate(_tg_refs)
            ref, conv = _tg_fd(p -> solve_buckling!(_tg_portal(; kw(p)...)[1]; n = 4).load_factors[modes], p0)
            @test conv
            @test isapprox(d[:, j], ref; rtol = 1e-5)
        end
    end

    @testset "pdelta_tangent and pdelta_adjoint on Timoshenko members = FD of solve_pdelta!" begin
        model, els, n = _tg_portal(; pdelta = true)
        seeds = _tg_seeds(els, n)
        du = pdelta_tangent(model, model.u, seeds)
        fr = model.freeDOFs
        for (j, (kw, p0)) in enumerate(_tg_refs)
            ref, conv = _tg_fd(p -> (m = _tg_portal(; pdelta = true, kw(p)...)[1]; m.u[fr]), p0)
            @test conv
            @test maximum(abs, du[fr, j] .- ref) <= 1e-5 * maximum(abs, ref)
        end
        g = zeros(model.nDOFs); g[n[3].globalID[1]] = 1.0; g[n[4].globalID[3]] = -0.7
        @test isapprox(pdelta_adjoint(model, model.u, g, seeds), du' * g; rtol = 1e-10)
    end
end
