#=
Exact buckling: K(λ)φ = 0 of the stability-function element (proposal 0062 §4, piece 4)
=======================================================================================

`solve_buckling!` (dense counts) and `critical_load_factor` (sparse first root) on frame
models, K(λ) = S + Σ_e ΔK_e(λN⁰_e). References:

- T3 (critical loads, one element per member, both planes): Euler π²EI/(KL)², McGuire,
  Gallagher & Ziemian 2e (`McGuire-Gallagher-Ziemian-Matrix-Structural-Analysis-2e`),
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
  independent modes; two roots 2e-6 apart separated.
=#

using Test
using Asap
using LinearAlgebra

include("cubic_kg_oracle.jl")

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
                    r = solve_buckling!(m; n = 4)
                    ref = sort([hand(I, As) for (I, As) in planes]) ./ _BX_P
                    # both planes' roots are found, the first is the lowest (with shear the
                    # weak plane's antisymmetric clamped root can fall between them)
                    @test r.load_factors[1] ≈ ref[1] rtol = 1e-10
                    @test all(y -> minimum(abs.(r.load_factors ./ y .- 1)) <= 1e-10, ref)
                    # a member root has zero nodal mode and names its member (0062 §4.2, Q4)
                    @test r.members == fill(member ? 1 : 0, r.n_modes)
                    @test all(iszero, r.mode_shapes) == member
                    # the sparse first-root path (critical_load_factor, 0062 Q4)
                    @test critical_load_factor(_bx_column(case, sec; L = L)) ≈ ref[1] rtol = 1e-10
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
        @test abs(λc * P - 6630e3) <= 5e3                    # the book's rounding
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
        @test abs(λc - 2.20) <= 0.005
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
            @test abs(λc * P / kip - book) <= 0.05
            λx = solve_buckling!(mk(braced); n = 1).load_factors[1]
            @test λx <= λc * (1 + 1e-12)
            # the exact element is Euler's π²EI/L² (two half-waves, L = 156 in) or π²EI/(2L)²
            Lh = braced ? 156inch : 312inch
            @test λx * P ≈ π^2 * E * 18.2inch^4 / Lh^2 rtol = 1e-10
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
            prob = Asap._BucklingProblem(m1)
            m64 = mk(64); solve!(m64)
            λs = [0.5r.load_factors[1]; (r.load_factors[1:end-1] .+ r.load_factors[2:end]) ./ 2]
            for λ in λs
                any(abs.(r.load_factors ./ λ .- 1) .< 1e-3) && continue   # away from roots
                @test Asap._buckling_count(prob, λ)[1] == _bx_cubic_count(m64, λ)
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
            @test norm(Asap._buckling_K(prob, r.load_factors[i]) * Φ[:, i]) <= 1e-10 * norm(prob.S * Φ[:, i])
        end
    end

    @testset "T7: two roots 2e-6 apart are separated" begin
        sec = _bx_sec(Iz = 1.5e-5 * (1 + 2e-6), Iy = 1.5e-5)
        r = solve_buckling!(_bx_column(:cantilever, sec); n = 2)
        ref(I) = π^2 * _BX_E * I / (4 * 9.0 * _BX_P)
        @test r.load_factors ≈ [ref(sec.Iy), ref(sec.Iz)] rtol = 1e-10
        @test r.load_factors[2] / r.load_factors[1] - 1 > 1e-6
    end
end
