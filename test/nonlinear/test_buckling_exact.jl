#=
Exact buckling: K(λ)φ = 0 of the stability-function element (proposal 0062 §4, piece 4)
=======================================================================================

`solve_buckling!` (dense counts) and `critical_load_factor` (sparse first root) on frame
models, K(λ) = S + Σ_e ΔK_e(λN⁰_e). References:

- T3 (critical loads, one element per member, both planes): Euler π²EI/(KL)², McGuire,
  Gallagher & Ziemian 2e (`textbook-mcguire-gallagher-ziemian-matrix-structural-analysis-2e`),
  Ex. 8.3 eq. (c) (pinned), book p. 224 (PDF 234), and Ex. 8.4 eq. (a) (cantilever),
  p. 225 (PDF 235); AISC 360-16 Table C-A-7.1 (`aisc-360-16`, PDF p. 626) theoretical
  K = 0.5 (fixed-fixed between supports, a member root) and 0.7 (propped by a release:
  P = x²EI/L², x the root of tan x = x, which the table rounds). With shear (0062 §9 T3,
  ENGINEERING JUDGMENT from (E1)–(E2)): Engesser P_e/(1 + P_e/S), S = G·A_s, for pinned,
  cantilever and fixed-fixed; the propped member's root of tan kL = kL/α,
  k² = P/(EI(1 − P/S)), α = 1/(1 − P/S). Tolerance 1e-10.
- T5 (McGuire Ch. 9 in-plane critical loads, numbers read from the page renders): Ex. 9.5
  (book p. 251, PDF 261: λP_ref = 6630 kN, each member one element), Ex. 9.6 (p. 252, PDF
  262: λ = 2.20, columns two elements, girder segments one), Ex. 9.8 (p. 254, PDF 264:
  P_cre = 215.7 kips with a stiff brace, 53.5 kips without, the column in four elements).
  The test's cubic oracle (`cubic_kg_oracle.jl`, the book's Eq. 8.7 element) reproduces
  each to the book's printed rounding; the exact element's root is at or below it (Ritz,
  0062 A.7). Ex. 9.7 is left out: its support conditions are not legible in the render.
- T6 (convergence, λ): subdivided cubic models (n = 2…32 per member) converge to the exact
  element from above; Richardson of n = 16, 32 (O(h⁴), Bernoulli–Euler) within 1e-7. Not
  n = 64: there the test's own dense eigensolve of the cubic pencil is at its rounding
  (cantilever: −1.9e-10 against the O(h⁴) trend's +5e-10, ‖K‖ dominated by EA/h).
- T7 (root counting): J(λ) against Sylvester counts of the 64-element cubic model between
  roots; a member root with K(λ) positive definite past it; a double root with two
  independent modes; two roots 2e-6 apart separated; two roots 2e-11 apart (below the
  τc = 1e-10 resolution, A-724) one double root whose modes span both.
=#

using Test
using Asap
using LinearAlgebra
using Unitful

@isdefined(cubic_local_Kg) || include(joinpath(@__DIR__, "cubic_kg_oracle.jl"))

const _BX_MCGUIRE = "textbook-mcguire-gallagher-ziemian-matrix-structural-analysis-2e"

const _BX_E = 200e9        # Pa
const _BX_G = 77e9         # Pa
const _BX_P = 1.0e5        # N, reference load

_bx_sec(; Iz = 2e-5, Iy = 1.2e-5, Ay = Inf, Az = Inf, A = 0.01, E = _BX_E, G = _BX_G) =
    Section(; A = A, E = E, G = G, Iz = Iz, Iy = Iy, J = 1e-5, ρ = 0.0, Ay = Ay, Az = Az)

"""The test's cubic K_G (A-95, the book's Eq. 8.7 element) of the model's first-order state."""
function _bx_cubic_Kg(m)
    Kg = zeros(m.nDOFs, m.nDOFs)
    for el in m.frame_elements
        R = typeof(el).parameters[1]
        Kl = cubic_local_Kg(R, el.length, Asap._element_axial_force(el.forces), Asap._shear_params(el))
        if has_eccentricity(el)
            Te = Asap._offset_Te!(zeros(12, 12), el, "test")
            Kl = Te' * Kl * Te
        end
        Kg[el.globalID, el.globalID] .+= el.R' * Kl * el.R
    end
    return Kg
end

"""The `k` smallest positive roots of the cubic pencil (S + λK_G)φ = 0 (after `solve!`)."""
function _bx_cubic_λ(m, k)
    solve!(m)
    f = m.freeDOFs
    S = Matrix(m.S[f, f]); G = -_bx_cubic_Kg(m)[f, f]
    μ = eigvals(Symmetric((G + G') / 2), Symmetric((S + S') / 2))
    return sort(1 ./ filter(>(0), μ))[1:k]
end

"""Sylvester count of the cubic pencil at λ: negative eigenvalues of S + λK_G (after `solve!`)."""
function _bx_cubic_count(m, λ)
    f = m.freeDOFs
    K = Matrix(m.S[f, f]) + λ * _bx_cubic_Kg(m)[f, f]
    return count(<(0), eigvals(Symmetric((K + K') / 2)))
end

"""Column along z, one element, length L, under −P at the top. `case`: :pinned (supports),
:brace (a `:freefree` element between supports), :cantilever, :fixed (fixed-fixed between
supports), :propped (a `:fixedfree` element, top held laterally and rotationally)."""
function _bx_column(case, sec; L = 3.0)
    F, T = false, true
    base, top, rel = if case === :pinned
        [F, F, F, T, T, F], [F, F, T, T, T, F], :fixedfixed
    elseif case === :brace
        fill(F, 6), [F, F, T, F, F, F], :freefree
    elseif case === :cantilever
        fill(F, 6), fill(T, 6), :fixedfixed
    elseif case === :fixed
        fill(F, 6), [F, F, T, F, F, F], :fixedfixed
    else
        fill(F, 6), [F, F, T, F, F, F], :fixedfree
    end
    a = Node([0.0, 0.0, 0.0], base); b = Node([0.0, 0.0, L], top)
    return Model([a, b], [Element(a, b, sec; release = rel)], [NodeForce(b, [0.0, 0.0, -_BX_P])])
end

"""Bisection to the last bit of a sign change of `f` on [a, b]."""
function _bx_root(f, a, b)
    fa = f(a)
    for _ in 1:200
        m = (a + b) / 2
        (m == a || m == b) && break
        fm = f(m)
        sign(fm) == sign(fa) ? (a = m; fa = fm) : (b = m)
    end
    return (a + b) / 2
end

@testset "Exact buckling (0062 piece 4)" begin

    @testset "T3: critical loads at one element per member, both planes" begin
        L = 3.0
        for shear in (false, true)
            sec = shear ? _bx_sec(Ay = 3e-4, Az = 2e-4) : _bx_sec()
            planes = ((sec.Iz, sec.Ay), (sec.Iy, sec.Az))
            S(As) = isfinite(As) ? _BX_G * As : Inf
            eng(I, As, K) = (Pe = π^2 * _BX_E * I / (K * L)^2; Pe / (1 + Pe / S(As)))
            function prop(I, As)        # tan kL = kL/α, P(x) = EI k²/(1 + EI k²/S)
                EI = _BX_E * I
                Pofx(x) = (k2 = (x / L)^2; EI * k2 / (1 + EI * k2 / S(As)))
                x = _bx_root(x -> sin(x) - x * (1 - Pofx(x) / S(As)) * cos(x), π + 1e-9, 3π / 2 - 1e-9)
                return Pofx(x)
            end
            for (case, hand, member) in ((:pinned, (I, As) -> eng(I, As, 1.0), false),
                                         (:brace, (I, As) -> eng(I, As, 1.0), true),
                                         (:cantilever, (I, As) -> eng(I, As, 2.0), false),
                                         (:fixed, (I, As) -> eng(I, As, 0.5), true),
                                         (:propped, prop, true))
                @testset "$case, shear = $shear" begin
                    m = _bx_column(case, sec; L = L)
                    if case === :pinned
                        # Root 3 (the sin 2πx/L mode, 4π²EI_y/L² with Engesser) is the member's
                        # own clamped pole: d30711e returned it 1.1e-8 high. Interim (user 24 Dec
                        # 2026, register A-797): refused by name until 0066 piece 2b subdivides
                        # the member; the roots below it are checked at n = 2.
                        @test_throws r"within a relative 1.0e-6 of the clamped buckling load .* of frame element 1.*Interim guard" solve_buckling!(_bx_column(case, sec; L = L); n = 4)
                    end
                    r = solve_buckling!(m; n = case === :pinned ? 2 : 4)
                    ref = sort([hand(I, As) for (I, As) in planes]) ./ _BX_P
                    # both planes' roots are found, the first is the lowest (with shear the
                    # weak plane's antisymmetric clamped root can fall between them)
                    # McGuire's closed forms (Bernoulli–Euler pinned and cantilever) are ledger
                    # rows (0023 D164b); Engesser, K = 0.5 and the propped root stay plain tests
                    eq = shear ? nothing : case === :cantilever ? "Ex. 8.4 eq. (a), PDF p. 235" :
                         case in (:pinned, :brace) ? "Ex. 8.3 eq. (c), PDF p. 234" : nothing
                    root_check(label, v) = eq === nothing ? isapprox(v, ref[1]; rtol = 1e-10) :
                        reference_check(; source = _BX_MCGUIRE, reference = eq,
                                        label = "$case column, L = 3 m, one element: $label",
                                        kind = :formula, expected = ref[1], value = v,
                                        unit = "load factor (P_ref = 100 kN)", rtol = 1e-10)
                    @test root_check("first root, solve_buckling!", r.load_factors[1])
                    @test all(y -> minimum(abs.(r.load_factors ./ y .- 1)) <= 1e-10, ref)
                    # a member root has zero nodal mode and names its member (0062 §4.2, Q4)
                    @test r.members == fill(member ? 1 : 0, length(r.load_factors))
                    @test all(iszero, r.mode_shapes) == member
                    # the sparse first-root path (critical_load_factor, 0062 Q4)
                    @test root_check("first root, critical_load_factor", critical_load_factor(_bx_column(case, sec; L = L)))
                    if case === :propped && !shear   # the table's theoretical K = 0.7, to its rounding
                        @test abs(ref[1] * _BX_P / (π^2 * _BX_E * sec.Iy / (0.7L)^2) - 1) <= 0.003
                    end
                end
            end
        end
    end

    # ---------------------------------------------------------------------------------
    # T5: McGuire Ch. 9 (in-plane frames, x–y plane; out-of-plane DOFs held at every node)
    # ---------------------------------------------------------------------------------
    inch, kip = 0.0254, 4448.2216152605                     # m, N (exact definitions)
    ksi = kip / inch^2
    free_xy = [true, true, false, false, false, true]       # u_x, u_y, θ_z free
    pin_xy = [false, false, false, false, false, true]
    roller_xy = [true, false, false, false, false, true]     # u_x free (a roller on a level surface)
    plane_sec(A, I, E) = Section(; A = A, E = E, G = E / 2.6, Iz = I, Iy = I, J = 2I, ρ = 0.0)
    """Members split into `n` elements each: `defs` = (node i, node j, section, n, release)."""
    function plane_model(pts, dofs, defs, loads)
        nodes = [Node([p[1], p[2], 0.0], copy(d)) for (p, d) in zip(pts, dofs)]
        els = Element[]
        for (i, j, sec, n, rel) in defs
            prev = nodes[i]
            for k in 1:n
                nxt = k == n ? nodes[j] : Node(collect(prev.position .+ (nodes[j].position .- nodes[i].position) ./ n), copy(free_xy))
                k < n && push!(nodes, nxt)
                push!(els, Element(prev, nxt, sec; release = rel))
                prev = nxt
            end
        end
        return Model(nodes, els, [NodeForce(nodes[k], [fx, fy, 0.0]) for (k, fx, fy) in loads])
    end

    @testset "T5: McGuire Ex. 9.5 (λP_ref = 6630 kN, one element per member)" begin
        E = 200_000e6
        col = plane_sec(2.5e4 * 1e-6, 6.36e8 * 1e-12, E); bm = plane_sec(1.76e4 * 1e-6, 8.61e8 * 1e-12, E)
        P = 1.0e6
        mk() = plane_model([(0.0, 0.0), (0.0, 6.0), (0.0, 10.0), (4.0, 6.0), (4.0, 10.0)],
                           [pin_xy, free_xy, free_xy, roller_xy, roller_xy],
                           [(1, 2, col, 1, :fixedfixed), (2, 3, col, 1, :fixedfixed),
                            (2, 4, bm, 1, :fixedfixed), (3, 5, bm, 1, :fixedfixed)], [(3, 0.0, -P)])
        λc = _bx_cubic_λ(mk(), 1)[1]
        # the book's rounding; the row's value is the test's cubic oracle on Asap's S
        @test reference_check(; source = _BX_MCGUIRE, reference = "Ex. 9.5, PDF p. 261",
                              label = "λP_ref, cubic K_G, one element per member", kind = :value,
                              expected = 6630, value = ustrip(u"kN", λc * P * u"N"), unit = "kN", atol = 5)
        λx = solve_buckling!(mk(); n = 1).load_factors[1]
        @test λx <= λc * (1 + 1e-12)                         # Ritz (0062 A.7)
        @test λx > 0.95λc
    end

    @testset "T5: McGuire Ex. 9.6 (λ = 2.20, columns two elements)" begin
        E = 29_000ksi
        colw = plane_sec(13.3inch^2, 248inch^4, E); gird = plane_sec(24.8inch^2, 2850inch^4, E)
        ft = 12inch
        mk() = plane_model([(0.0, 0.0), (0.0, 24ft), (20ft, 24ft), (60ft, 24ft), (60ft, 0.0)],
                           [pin_xy, free_xy, free_xy, free_xy, pin_xy],
                           [(1, 2, colw, 2, :fixedfixed), (2, 3, gird, 1, :fixedfixed),
                            (3, 4, gird, 1, :fixedfixed), (5, 4, colw, 2, :fixedfixed)],
                           [(2, 6kip, 0.0), (3, 0.0, -60kip), (4, 0.0, -120kip)])
        λc = _bx_cubic_λ(mk(), 1)[1]
        @test reference_check(; source = _BX_MCGUIRE, reference = "Ex. 9.6, PDF p. 262",
                              label = "λ, cubic K_G, columns two elements", kind = :value,
                              expected = 2.20, value = λc, unit = "load factor", atol = 0.005)
        λx = solve_buckling!(mk(); n = 1).load_factors[1]
        @test λx <= λc * (1 + 1e-12)
        @test λx > 0.95λc
    end

    @testset "T5: McGuire Ex. 9.8 (215.7 kips braced, 53.5 kips unbraced; four elements)" begin
        E = 29_000ksi
        col = plane_sec(7.08inch^2, 18.2inch^4, E); br = plane_sec(1.27inch^2, 1e-3inch^4, E)
        P = 100kip
        function mk(braced)
            pts = [(0.0, 0.0), (0.0, 156inch), (0.0, 312inch), (120inch, 156inch)]
            dofs = [pin_xy, free_xy, [false, true, false, false, false, true], fill(false, 6)]
            defs = [(1, 2, col, 2, :fixedfixed), (2, 3, col, 2, :fixedfixed)]
            braced && push!(defs, (2, 4, br, 1, :freefree))
            return plane_model(pts, dofs, defs, [(3, 0.0, -P)])
        end
        for (braced, book) in ((true, 215.7), (false, 53.5))
            λc = _bx_cubic_λ(mk(braced), 1)[1]
            bl = braced ? "braced" : "unbraced"
            @test reference_check(; source = _BX_MCGUIRE, reference = "Ex. 9.8, PDF p. 264",
                                  label = "P_cre $bl, cubic K_G, column four elements", kind = :value,
                                  expected = book, value = ustrip(u"lbf", λc * P * u"N") / 1000, unit = "kip", atol = 0.05)
            λx = solve_buckling!(mk(braced); n = 1).load_factors[1]
            @test λx <= λc * (1 + 1e-12)
            # the exact element is Euler's π²EI/L² (two half-waves, L = 156 in) or π²EI/(2L)²
            Lh = braced ? 156inch : 312inch
            @test reference_check(; source = _BX_MCGUIRE, reference = "Ex. 8.3 eq. (c), PDF p. 234",
                                  label = "Ex. 9.8 column $bl, exact element: π²EI/L², L = $(braced ? 156 : 312) in",
                                  kind = :formula, expected = π^2 * E * 18.2inch^4 / Lh^2, value = λx * P,
                                  unit = "N", rtol = 1e-10)
        end
    end

    # ---------------------------------------------------------------------------------
    # T6: subdivided cubic models converge to the exact element from above
    # ---------------------------------------------------------------------------------
    function portal(n; release = :fixedfixed, ecc = nothing)
        sc = _bx_sec(Iz = 8e-5, Iy = 5e-5); sb = _bx_sec(Iz = 2e-4, Iy = 1e-4)
        pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [6.0, 0.0, 4.0], [6.0, 0.0, 0.0]]
        nodes = [Node(p, k in (1, 4) ? :fixed : :free) for (k, p) in enumerate(pts)]
        els = Element[]
        # a pinned beam: `:joist` at one element, else its end elements released at the outer
        # end with torsion kept (the interior nodes' twist stays restrained)
        for (i, j, s, rel) in ((1, 2, sc, :fixedfixed), (2, 3, sb, release), (4, 3, sc, :fixedfixed))
            prev = nodes[i]
            for k in 1:n
                nxt = k == n ? nodes[j] : Node(pts[i] .+ (pts[j] .- pts[i]) .* (k / n), :free)
                k < n && push!(nodes, nxt)
                r = rel === :fixedfixed ? :fixedfixed : n == 1 ? :joist :
                    k == 1 ? :freefixed_torsion : k == n ? :fixedfree_torsion : :fixedfixed
                push!(els, ecc === nothing ? Element(prev, nxt, s; release = r) : Element(prev, nxt, s; release = r, eccentricity = ecc))
                prev = nxt
            end
        end
        loads = [NodeForce(nodes[2], [2e4, 0.0, -1e6]), NodeForce(nodes[3], [0.0, 0.0, -1.5e6])]
        return Model(nodes, els, loads)
    end
    column(n, case) = begin
        nodes = [Node([0.0, 0.0, 3.0 * k / n], k == 0 ? (case === :pinned ? [false, false, false, true, true, false] : :fixed) :
                      k == n ? (case === :pinned ? [false, false, true, true, true, false] : :free) : :free) for k in 0:n]
        Model(nodes, Element[Element(nodes[k], nodes[k + 1], _bx_sec()) for k in 1:n], [NodeForce(nodes[end], [0.0, 0.0, -_BX_P])])
    end
    @testset "T6: cubic n = 2…32 → exact from above ($name)" for (name, mk) in (
            ("cantilever", n -> column(n, :cantilever)), ("pinned", n -> column(n, :pinned)),
            ("portal", n -> portal(n)), ("portal, pinned beam", n -> portal(n; release = :pinned)),
            ("portal, eccentric members", n -> portal(n; ecc = (0.0, 0.0, 0.15, -0.1))))
        λx = solve_buckling!(mk(1); n = 1).load_factors[1]
        λn = [_bx_cubic_λ(mk(n), 1)[1] for n in (2, 4, 8, 16, 32)]
        @test all(λn .>= λx * (1 - 1e-10))                   # from above (Ritz, A.7)
        @test issorted(λn; rev = true)
        R = (16λn[end] - λn[end - 1]) / 15                   # Richardson, O(h⁴)
        @test abs(R / λx - 1) <= 1e-7
    end

    # ---------------------------------------------------------------------------------
    # T7: root counting
    # ---------------------------------------------------------------------------------
    @testset "T7: J(λ) = Sylvester count of the 64-element cubic model between roots" begin
        for mk in (n -> portal(n), n -> portal(n; release = :pinned))
            m1 = mk(1); r = solve_buckling!(m1; n = 6)
            prob = Asap._BucklingProblem(m1); ldl = Asap._buckling_ldl(prob)
            m64 = mk(64); solve!(m64)
            λs = [0.5r.load_factors[1]; (r.load_factors[1:end-1] .+ r.load_factors[2:end]) ./ 2]
            for λ in λs
                any(abs.(r.load_factors ./ λ .- 1) .< 1e-3) && continue   # away from roots
                @test Asap._buckling_count(prob, ldl, λ)[1] == _bx_cubic_count(m64, λ)
            end
        end
    end

    @testset "T7: a member root past which K(λ) stays positive definite" begin
        sec = _bx_sec()
        m = _bx_column(:fixed, sec)
        λ1 = critical_load_factor(m)
        @test λ1 ≈ 4π^2 * _BX_E * sec.Iy / (9.0 * _BX_P) rtol = 1e-10
        prob = Asap._BucklingProblem(m)
        @test issuccess(cholesky(Symmetric(Asap._buckling_K(prob, 1.01λ1)); check = false))
        @test Asap._buckling_J0(prob, 1.01λ1) == 1          # found by J₀ alone
        @test solve_buckling!(m; n = 1).load_factors[1] ≈ λ1 rtol = 1e-10
    end

    @testset "T7: double root, two independent modes" begin
        sec = _bx_sec(Iz = 1.5e-5, Iy = 1.5e-5)
        m = _bx_column(:cantilever, sec)
        r = solve_buckling!(m; n = 2)
        ref = π^2 * _BX_E * 1.5e-5 / (4 * 9.0 * _BX_P)
        @test r.load_factors ≈ [ref, ref] rtol = 1e-10
        Φ = r.mode_shapes[m.freeDOFs, :]
        @test rank(Φ; rtol = 1e-8) == 2
        prob = Asap._BucklingProblem(m)
        for i in 1:2
            @test norm(Asap._buckling_K(prob, r.load_factors[i]) * Φ[:, i]) <= 1e-10 * norm(prob.model.S[prob.free, prob.free] * Φ[:, i])
        end
    end

    @testset "T7: two roots 2e-6 apart are separated" begin
        sec = _bx_sec(Iz = 1.5e-5 * (1 + 2e-6), Iy = 1.5e-5)
        r = solve_buckling!(_bx_column(:cantilever, sec); n = 2)
        ref(I) = π^2 * _BX_E * I / (4 * 9.0 * _BX_P)
        @test r.load_factors ≈ [ref(sec.Iy), ref(sec.Iz)] rtol = 1e-10
        @test r.load_factors[2] / r.load_factors[1] - 1 > 1e-6
    end

    @testset "T7: two roots 2e-11 apart (below the 1e-10 resolution) are one double root" begin
        # A-724, user 18 Dec 2026 ("Accept 1e-10"): roots closer than the certification
        # resolution τc = 1e-10 are reported as one double root whose two modes span both.
        ref(I) = π^2 * _BX_E * I / (4 * 9.0 * _BX_P)
        sec = _bx_sec(Iz = 1.5e-5 * (1 + 2e-11), Iy = 1.5e-5)
        m = _bx_column(:cantilever, sec)
        r = solve_buckling!(m; n = 2)
        @test length(r.load_factors) == 2
        @test r.load_factors[1] == r.load_factors[2]                      # one root, twice
        @test r.load_factors ≈ [ref(sec.Iy), ref(sec.Iz)] rtol = 1e-10
        Φ = r.mode_shapes[m.freeDOFs, :]
        @test rank(Φ; rtol = 1e-8) == 2
        prob = Asap._BucklingProblem(m)
        for i in 1:2
            @test norm(Asap._buckling_K(prob, r.load_factors[i]) * Φ[:, i]) <= 1e-10 * norm(prob.model.S[prob.free, prob.free] * Φ[:, i])
        end
        # The pair spans both single modes: the two separated modes of the 2e-6 model (the
        # same DOFs, sway in each plane) lie in span(Φ).
        ms = _bx_column(:cantilever, _bx_sec(Iz = 1.5e-5 * (1 + 2e-6), Iy = 1.5e-5))
        Ψ = solve_buckling!(ms; n = 2).mode_shapes[ms.freeDOFs, :]
        Q = Matrix(qr(Φ).Q)[:, 1:2]
        for j in 1:2
            ψ = Ψ[:, j] / norm(Ψ[:, j])
            @test norm(ψ - Q * (Q' * ψ)) <= 1e-6
        end
    end
end

@testset "Exact buckling: search and assembly (0062 piece 6)" begin
    @testset "a Newton start on the second root still returns the first" begin
        # Iz = 2 Iy: the two cantilever roots are λ₂ = 2λ₁, simple. The search seeded with
        # λ₂ and its mode converges Newton there; the counts at λ₂(1 ∓ τc) show a root below,
        # so the bracket moves down and λ₁ is returned (0062 §4.3, piece 6 close).
        sec = _bx_sec(Iz = 2.4e-5, Iy = 1.2e-5)
        m = _bx_column(:cantilever, sec)
        r = solve_buckling!(m; n = 2)
        ref = π^2 * _BX_E * 1.2e-5 / (4 * 9.0 * _BX_P)
        @test r.load_factors ≈ [ref, 2ref] rtol = 1e-10
        prob = Asap._BucklingProblem(m)
        b = 1.5 * r.load_factors[2]
        ldl = Asap._buckling_ldl(prob)
        Jb = Asap._buckling_count(prob, ldl, b)[1]
        @test Jb == 2
        st = Asap._BucklingSearch(prob, 1, [r.load_factors[2]], reshape(r.mode_shapes[m.freeDOFs, 2], :, 1),
                                  Float64[], Vector{Float64}[], Int[], ldl)
        Asap._isolate!(st, 0.0, 0, b, Jb)
        @test st.λ ≈ [ref] rtol = 1e-10
    end

    @testset "frames and shells together: each root of K(λ) assembled from the public kernels" begin
        # A wall panel (shells, x–z plane) between two edge columns (frames), base fixed, top
        # loaded down. Oracle: K(λ) = S + Σ_frames ΔK_e(λN⁰_e) + λ Σ_shells K_G,e, each element
        # matrix from `geometric_stiffness` and scattered by its globalID, independently of
        # the solver's fixed-pattern assembly.
        nx, nz, w, h = 2, 3, 2.0, 3.0
        node(i, k) = nodes[k * (nx + 1) + i + 1]
        nodes = [Node(ustrip.(u"m", [i * w / nx, 0.0, k * h / nz] .* u"m"), k == 0 ? :fixed : :free) for k in 0:nz for i in 0:nx]
        csec = Section(; A = 4e-3, E = 200e9, G = 80e9, Iz = 6e-6, Iy = 3e-6, J = 1e-6, ρ = 0.0)
        frames = Element[]
        for k in 0:nz-1, i in (0, nx)
            push!(frames, Element(node(i, k), node(i, k + 1), csec))
        end
        shells = ShellTri3[]
        for k in 0:nz-1, i in 0:nx-1
            a, b, c, d = node(i, k), node(i + 1, k), node(i + 1, k + 1), node(i, k + 1)
            push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.012, E = 30e9, ν = 0.2, ρ = 0.0)))
            push!(shells, ShellTri3((a, c, d), ShellSection(; t = 0.012, E = 30e9, ν = 0.2, ρ = 0.0)))
        end
        loads = AbstractLoad[NodeForce(node(i, nz), ustrip.(u"N", [0.0, 0.0, -1e4] .* u"N")) for i in 0:nx]
        m = Model(nodes, frames, shells, loads)
        r = solve_buckling!(m; n = 3)
        fr = m.freeDOFs
        N0 = [Asap._element_axial_force(el.forces) for el in m.frame_elements]
        Kgs = zeros(m.nDOFs, m.nDOFs)
        for sh in m.shell_elements
            Kgs[sh.globalID, sh.globalID] .+= geometric_stiffness(sh, m)
        end
        function Kλ(λ)
            K = Matrix(m.S)
            for (e, el) in enumerate(m.frame_elements)
                K[el.globalID, el.globalID] .+= geometric_stiffness(el, λ * N0[e])
            end
            return (K .+ λ .* Kgs)[fr, fr]
        end
        @test any(<(0), N0) && any(!iszero, Kgs)          # both parts carry load
        for i in 1:length(r.load_factors)
            r.members[i] == 0 || continue
            φ = r.mode_shapes[fr, i]
            @test norm(Kλ(r.load_factors[i]) * φ) <= 1e-8 * norm(Matrix(m.S)[fr, fr] * φ)
        end
        @test critical_load_factor(m) ≈ r.load_factors[1] rtol = 1e-9
    end

    @testset "a member's pole and another member's root at one λ: the root's member is named" begin
        # Critic D1 (0062 review, 17 Dec 2026). A 6 m fixed-fixed column (base fixed, top held
        # in translation, rotations free) has its clamped pole at t = π, N = 4π²EI/36, the
        # Euler load π²EI/9 of an identical 3 m pin-ended brace: J₀ rises in both, J by one.
        # The root is the brace's (Euler, closed form); dλ/dIz is λ/Iz on the brace, 0 on the
        # column, whose pole is not a root.
        F, T = false, true
        s = _bx_sec(Iz = 2e-5, Iy = 1.2e-5)
        c0 = Node([0.0, 0.0, 0.0], fill(F, 6)); c1 = Node([0.0, 0.0, 6.0], [F, F, T, T, T, F])
        b0 = Node([5.0, 0.0, 0.0], fill(F, 6)); b1 = Node([5.0, 0.0, 3.0], [F, F, T, F, F, F])
        m = Model([c0, c1, b0, b1], [Element(c0, c1, s), Element(b0, b1, s; release = :freefree)],
                  [NodeForce(c1, [0.0, 0.0, -_BX_P]), NodeForce(b1, [0.0, 0.0, -_BX_P])])
        r = solve_buckling!(m; n = 9)
        λe = π^2 * _BX_E * 2e-5 / (9 * _BX_P)
        i = findfirst(x -> abs(x / λe - 1) < 1e-9, r.load_factors)
        @test i !== nothing
        @test r.members[i] == m.frame_elements[2].elementID
        @test all(r.members[j] != m.frame_elements[1].elementID for j in 1:length(r.load_factors))
        seeds = [ParameterSeed(frames = [m.frame_elements[2] => (; Iz = 1.0)]),
                 ParameterSeed(frames = [m.frame_elements[1] => (; Iz = 1.0)])]
        d = buckling_tangent(m, factor_stiffness(m), m.u, r, [i], seeds)
        @test d[1] ≈ λe / 2e-5 rtol = 1e-8
        @test abs(d[2]) <= 1e-8 * λe / 2e-5
    end

    @testset "a clamped mode with end forces only on restrained DOFs is a member root" begin
        # A 3 m fixed-fixed column, top free only axially: the clamped mode's end forces
        # (shears, moments) all sit on supports, so K(λ) on the one free DOF has no pole and
        # the clamped load 4π²EI_y/L² is a root of the structure, the member named.
        F, T = false, true
        a = Node([0.0, 0.0, 0.0], fill(F, 6)); b = Node([0.0, 0.0, 3.0], [F, F, T, F, F, F])
        m = Model([a, b], [Element(a, b, _bx_sec())], [NodeForce(b, [0.0, 0.0, -_BX_P])])
        r = solve_buckling!(m; n = 1)
        @test r.load_factors[1] ≈ 4π^2 * _BX_E * 1.2e-5 / (9 * _BX_P) rtol = 1e-10
        @test r.members[1] == m.frame_elements[1].elementID
    end
end
