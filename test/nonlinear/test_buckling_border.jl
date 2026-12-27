#=
Exact buckling through the poles of K(λ): the local border (proposal 0066 §9c, piece 2b)
========================================================================================

At a pole of an element's stability functions K(λ) is infinite; `solve_buckling!` and
`buckling_tangent` work on the bordered B(λ) = [K_r kV_A; (kV_A)ᵀ diag(d)] instead (§9c.3).
These tests put roots on and next to such poles. Every oracle is a closed form evaluated in
256-bit arithmetic here, from the textbook beam-column, not Asap's element code:

- Pinned column (2b-T1, T2, T9c, T9d): P_m = m²π²EI/L² per plane, McGuire, Gallagher &
  Ziemian 2e (`textbook-mcguire-gallagher-ziemian-matrix-structural-analysis-2e`) Ex. 8.3
  eq. (c), book p. 224 (PDF 234), for m = 1; m ≥ 2 the same derivation's higher roots. With
  shear, Engesser P_m/(1 + P_m/S), S = G·A_s (ENGINEERING JUDGMENT, as 0062 T3).
- Braced continuous columns (2b-T3, T4, T5, T7, T8): slope deflection with the no-sway
  stability functions of the beam-column EI w'''' + P w'' = 0 (Chen & Lui 1987, the form
  AISC 360-16 Comm. C2 cites, PDF p. 346; ENGINEERING JUDGMENT: the source is not in the
  corpus, the functions are re-derived here):
      M_near = (EI/L)(s θ_near + c θ_far),  μ = L√(P/EI),  D(μ) = 2 − 2cos μ − μ sin μ,
      s = μ(sin μ − μ cos μ)/D,  c = μ(μ − sin μ)/D;
  s → 4, c → 2 as μ → 0, and s = c = π²/4 at μ = π (pinned Euler), both checked below. A
  span clamped at both ends buckles alone where D = 0: μ = 2πj and μ = 2x_j, tan x_j = x_j
  (its own count J₀ jumps there; these are the poles of s and c). The count of a column with
  free joint rotations is J(P) = Σ_spans #{poles < P} + #{negative eigenvalues of the joint
  matrix M(P)} (Wittrick–Williams), and its roots are J's jumps, found by bisection on the
  count in 256-bit arithmetic. A jump on a pole of a span is a member root (zero nodal mode).
- 2b-T6: the propped shear member's root tan kL = kL/α (0062 T3; ENGINEERING JUDGMENT,
  0062 App. A, the code's derivation, critic F7); the count across it against the Sylvester
  count of the 64-element cubic model (0062 T7's oracle, `cubic_kg_oracle.jl`).
- 2b-T7, T9e: `buckling_tangent` against implicit differentiation of the same closed forms
  (256-bit central differences, step 1e-30) and against finite differences of
  `solve_buckling!`.

Tolerance 1e-12 on roots (0066 §9c.6). Mutants each test must fail on are listed in the
piece-2b report.
=#

using Test
using Asap
using LinearAlgebra

@isdefined(cubic_local_Kg) || include(joinpath(@__DIR__, "cubic_kg_oracle.jl"))

const _BB_E = 200e9        # Pa
const _BB_G = 77e9         # Pa
const _BB_P = 1.0e5        # N, reference load
const _BB_L = 3.0          # m
const _BB_RTOL = 1e-12

_bb_sec(; Iz = 2e-5, Iy = 1.2e-5, Ay = Inf, Az = Inf) =
    Section(; A = 0.01, E = _BB_E, G = _BB_G, Iz = Iz, Iy = Iy, J = 1e-5, ρ = 0.0, Ay = Ay, Az = Az)

# ---------------------------------------------------------------- 256-bit oracles

"""No-sway stability functions s, c of μ = L√(P/EI) (header)."""
function _bb_sc(μ::BigFloat)
    D = 2 - 2cos(μ) - μ * sin(μ)
    return μ * (sin(μ) - μ * cos(μ)) / D, μ * (μ - sin(μ)) / D
end

"""The roots x of tan x = x in ((j)π, (j + ½)π), j = 1…n (256-bit bisection)."""
function _bb_tanx(n)
    map(1:n) do j
        a, b = big(j) * big(pi) + big"1e-30", (big(j) + big"0.5") * big(pi) - big"1e-30"
        f(x) = sin(x) - x * cos(x)
        for _ in 1:400
            m = (a + b) / 2
            sign(f(m)) == sign(f(a)) ? (a = m) : (b = m)
        end
        (a + b) / 2
    end
end
const _BB_TANX = setprecision(() -> _bb_tanx(8), BigFloat, 256)

"""The loads at which a span of length L, stiffness EI, clamped at both ends, buckles alone
(D(μ) = 0), below Pmax."""
function _bb_poles(L, EI, Pmax)
    μs = sort(vcat([2big(pi) * j for j in 1:8], 2 .* _BB_TANX))
    return filter(<(Pmax), [EI * (μ / L)^2 for μ in μs])
end

"""Negative eigenvalues of a symmetric 1×1 or 2×2 BigFloat matrix (closed form)."""
function _bb_neg(M)
    size(M, 1) == 0 && return 0
    size(M, 1) == 1 && return Int(M[1, 1] < 0)
    d, t = M[1, 1] * M[2, 2] - M[1, 2]^2, M[1, 1] + M[2, 2]
    return d < 0 ? 1 : t < 0 ? 2 : 0
end

"""A braced column of spans `Ls` (stiffness EI), clamped at its two ends, joint rotations
free where `free[j]` (j = 1 … n − 1), outer ends restrained by rotational springs R·k₁ and
R·k_n (R = Inf: clamped): count J(P) and the joint matrix (header)."""
struct _BBColumn
    Ls::Vector{BigFloat}
    EI::Vector{BigFloat}
    free::Vector{Bool}
    R::BigFloat
end
_BBColumn(Ls, EI, free) = _BBColumn(big.(Ls), big.(EI), free, big(Inf))

function _bb_count(c::_BBColumn, P::BigFloat)
    n = length(c.Ls)
    k = c.EI ./ c.Ls
    sc = [_bb_sc(c.Ls[i] * sqrt(P / c.EI[i])) for i in 1:n]
    # joints: the n − 1 interior ones where free, and the two ends where sprung
    js = isfinite(c.R) ? collect(0:n) : [j for j in 1:(n - 1) if c.free[j]]
    M = zeros(BigFloat, length(js), length(js))
    for (a, j) in enumerate(js), (b, l) in enumerate(js)
        if j == l
            j >= 1 && (M[a, a] += k[j] * sc[j][1])          # span j, far end j − 1
            j <= n - 1 && (M[a, a] += k[j + 1] * sc[j + 1][1])
            (j == 0 || j == n) && (M[a, a] += c.R * k[j == 0 ? 1 : n])
        elseif l == j + 1
            M[a, b] = M[b, a] = k[l] * sc[l][2]
        end
    end
    J0 = sum(length(_bb_poles(c.Ls[i], c.EI[i], P)) for i in 1:n)
    return J0 + _bb_neg(M)
end

"""The roots of J on (0, Pmax], each with its multiplicity and whether it sits on a span's
pole (a member root), by bisection on the count to 1e-60 relative."""
function _bb_roots(c::_BBColumn, Pmax::BigFloat)
    out = Tuple{BigFloat, Int, Bool}[]
    poles = reduce(vcat, [_bb_poles(c.Ls[i], c.EI[i], 2Pmax) for i in eachindex(c.Ls)])
    function go(a, Ja, b, Jb)
        Ja == Jb && return
        if b - a < big"1e-60" * b
            p = (a + b) / 2
            push!(out, (p, Jb - Ja, any(q -> abs(q - p) < big"1e-50" * p, poles)))
            return
        end
        m = (a + b) / 2
        Jm = _bb_count(c, m)
        go(a, Ja, m, Jm); go(m, Jm, b, Jb)
    end
    a = Pmax * big"1e-6"
    go(a, _bb_count(c, a), Pmax, _bb_count(c, Pmax))
    return out
end

_bb256(f) = setprecision(f, BigFloat, 256)

# ---------------------------------------------------------------- models

"""Braced column along z of spans `Ls`: base clamped, the top clamped in rotation and free in
z, each interior joint free in z and in the rotations `rot` (`(rx, ry)`), under −P at the top.
`tilt` leans the axis toward x (x = tilt·z)."""
function _bb_braced(Ls, sec; rot = (true, true), top_rot = (false, false), tilt = 0.0)
    F, T = false, true
    zs = cumsum([0.0; Ls])
    nodes = [Node([tilt * z, 0.0, z], i == 1 ? fill(F, 6) :
                  i == length(zs) ? [F, F, T, top_rot[1], top_rot[2], F] : [F, F, T, rot[1], rot[2], F])
             for (i, z) in enumerate(zs)]
    els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:length(Ls)]
    return Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[end], [0.0, 0.0, -_BB_P])])
end

"""Pinned column along z, one element, under −P (0062 T3's `:pinned`)."""
function _bb_pinned(sec; L = _BB_L)
    F, T = false, true
    a = Node([0.0, 0.0, 0.0], [F, F, F, T, T, F]); b = Node([0.0, 0.0, L], [F, F, T, T, T, F])
    return Model([a, b], [Element(a, b, sec)], Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -_BB_P])])
end

"""The count J(λ) of a solved model (the search's own count function)."""
function _bb_J(m, λ)
    prob = Asap._BucklingProblem(m)
    F = Asap._buckling_ldl(prob)
    try
        return Asap._buckling_J(prob, F, λ)
    finally
        Asap._ssids_free!(F)
    end
end

"""Which of the element's planes (1: Iz, deflection along local y; 2: Iy, along local z)
deflects along global x."""
_bb_xplane(el) = abs(el.R[2, 1]) > 0.5 ? 1 : 2

_bb_rel(a, b) = abs(a - b) / abs(b)

@testset "Buckling through poles: the local border (0066 piece 2b)" begin

    @testset "oracle: the stability functions" begin
        _bb256() do
            s, c = _bb_sc(big"1e-8")
            @test abs(s - 4) < 1e-14 && abs(c - 2) < 1e-14
            s, c = _bb_sc(big(pi))
            @test abs(s - big(pi)^2 / 4) < 1e-60 && abs(c - big(pi)^2 / 4) < 1e-60
        end
    end

    # ------------------------------------------------------------ 2b-T1
    @testset "2b-T1: pinned column, n = 8, roots on the D_s poles" begin
        for shear in (false, true)
            sec = shear ? _bb_sec(Ay = 3e-4, Az = 2e-4) : _bb_sec()
            m = _bb_pinned(sec)
            r = solve_buckling!(m; n = 8)
            ref = _bb256() do
                L = big(_BB_L)
                out = Tuple{Float64, Int}[]
                for (I, As) in ((sec.Iz, sec.Ay), (sec.Iy, sec.Az)), j in 1:8
                    Pe = big(pi)^2 * big(_BB_E) * big(I) * j^2 / L^2
                    P = isfinite(As) ? Pe / (1 + Pe / (big(_BB_G) * big(As))) : Pe
                    push!(out, (Float64(P / _BB_P), j))
                end
                sort(out)[1:8]
            end
            @testset "shear = $shear" begin
                @test length(r.load_factors) == 8
                @test all(_bb_rel(r.load_factors[i], ref[i][1]) <= _BB_RTOL for i in 1:8)
                a, b = m.nodes[1].globalID, m.nodes[2].globalID
                for i in 1:8
                    iseven(ref[i][2]) || continue          # on a pole: t = (j/2)π, j even
                    φ = r.mode_shapes[:, i]
                    @test r.members[i] == 0
                    @test norm(φ[a[4:6]] .- φ[b[4:6]]) <= 1e-10 * norm(φ)   # ψ₁ = ψ₂
                    @test norm(φ[[a[1:3]; b[1:3]]]) <= 1e-10 * norm(φ)      # no translation
                end
            end
        end
    end

    # ------------------------------------------------------------ 2b-T2
    @testset "2b-T2: the count through a pole and at the window's edge" begin
        sec = _bb_sec()
        m = _bb_pinned(sec); Asap._first_order_state!(m, "test")
        Pm(I, j) = big(pi)^2 * big(_BB_E) * big(I) * j^2 / big(_BB_L)^2
        Jcf(λ) = _bb256(() -> sum(count(j -> Pm(I, j) < big(λ) * _BB_P, 1:20) for I in (sec.Iz, sec.Iy)))
        for I in (sec.Iz, sec.Iy), j in (1, 2), ε in (1e-12, 1e-10, 1e-8, 1e-6), sgn in (-1, 1)
            λ = Float64(_bb256(() -> Pm(I, j) / _BB_P)) * (1 + sgn * ε)
            @test _bb_J(m, λ) == Jcf(λ)
        end
        # the window's edges |d_s| = k/θ (θ = 100): |tan t/t| = 1/100 beside t = π, t = (L/2)√(P/EI)
        θ = Asap._BUCKLING_BORDER_THETA
        for I in (sec.Iz, sec.Iy), side in (-1, 1)
            tb = _bb256() do
                g(t) = abs(tan(t) / t) - 1 / big(θ)
                a, b = side < 0 ? (big(pi) - big"0.1", big(pi)) : (big(pi), big(pi) + big"0.1")
                for _ in 1:300
                    mid = (a + b) / 2
                    (g(mid) > 0) == (side < 0) ? (a = mid) : (b = mid)
                end
                (a + b) / 2
            end
            λb = Float64(_bb256(() -> 4 * tb^2 * big(_BB_E) * big(I) / big(_BB_L)^2 / _BB_P))
            for ε in (-1e-13, 0.0, 1e-13)
                λ = λb * (1 + ε)
                @test _bb_J(m, λ) == Jcf(λ)
            end
        end
    end

    # ------------------------------------------------------------ 2b-T3
    @testset "2b-T3: near-equal two-span braced column, r = $r" for r in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 0.0)
        Iz, Iy = 2e-5, 3e-5
        Ls = [_BB_L, _BB_L * (1 + r)]
        m = _bb_braced(Ls, _bb_sec(Iz = Iz, Iy = Iy))
        n = 6
        res = solve_buckling!(m; n = n)
        ref = _bb256() do
            Pmax = 30 * big(pi)^2 * big(_BB_E) * big(Iy) / big(_BB_L)^2
            rs = vcat([_bb_roots(_BBColumn(Ls, fill(_BB_E * I, 2), [true]), Pmax) for I in (Iz, Iy)]...)
            sort(rs; by = first)
        end
        flat = reduce(vcat, [fill((Float64(p / _BB_P), mem), k) for (p, k, mem) in ref])[1:n]
        @test length(res.load_factors) == n
        @test all(_bb_rel(res.load_factors[i], flat[i][1]) <= _BB_RTOL for i in 1:n)
        for i in 1:n
            if flat[i][2]                                   # a member root: zero mode, lowest id
                @test res.members[i] == m.frame_elements[1].elementID
                @test all(iszero, res.mode_shapes[:, i])
            else
                @test res.members[i] == 0
            end
        end
        @test any(last, flat) == (r == 0)
        # the count between roots, against Σ J₀ + [M < 0]
        pts = [flat[1][1] / 2; [sqrt(flat[i][1] * flat[i + 1][1]) for i in 1:(n - 1) if flat[i][1] != flat[i + 1][1]]]
        for λ in pts
            @test _bb_J(m, λ) == _bb256(() -> sum(_bb_count(_BBColumn(Ls, fill(_BB_E * I, 2), [true]), big(λ) * _BB_P) for I in (Iz, Iy)))
        end
    end

    # ------------------------------------------------------------ 2b-T4
    @testset "2b-T4: three equal storeys, clamped ends: q − rank = 3 − 2" begin
        Iz, Iy = 2e-5, 3e-5
        h = _BB_L
        m = _bb_braced(fill(h, 3), _bb_sec(Iz = Iz, Iy = Iy))
        n = 8
        res = solve_buckling!(m; n = n)
        cols = [_BBColumn(fill(h, 3), fill(_BB_E * I, 3), [true, true]) for I in (Iz, Iy)]
        ref = _bb256() do
            Pmax = 12 * big(pi)^2 * big(_BB_E) * big(Iy) / big(h)^2
            sort(vcat([_bb_roots(c, Pmax) for c in cols]...); by = first)
        end
        flat = reduce(vcat, [fill((Float64(p / _BB_P), k, mem), k) for (p, k, mem) in ref])[1:n]
        @test all(_bb_rel(res.load_factors[i], flat[i][1]) <= _BB_RTOL for i in 1:n)
        # 4π²EI/h² in each plane: one member root (three coincident poles, rank 2)
        for I in (Iz, Iy)
            p = Float64(_bb256(() -> 4 * big(pi)^2 * big(_BB_E) * big(I) / big(h)^2 / _BB_P))
            hit = findall(x -> _bb_rel(x, p) <= _BB_RTOL, res.load_factors)
            @test length(hit) == 1
            @test res.members[hit[1]] == m.frame_elements[1].elementID
            @test all(iszero, res.mode_shapes[:, hit[1]])
            @test _bb_J(m, p * (1 + 1e-9)) - _bb_J(m, p * (1 - 1e-9)) == 1
        end
        for i in 1:n
            @test flat[i][3] ? res.members[i] != 0 : res.members[i] == 0
        end
        for λ in [flat[1][1] / 2; [sqrt(flat[i][1] * flat[i + 1][1]) for i in 1:(n - 1) if flat[i][1] != flat[i + 1][1]]]
            @test _bb_J(m, λ) == _bb256(() -> sum(_bb_count(c, big(λ) * _BB_P) for c in cols))
        end
    end

    # ------------------------------------------------------------ 2b-T5
    """Two-span column, Iz = Iy, the interior joint free in one rotation only (r = 1e-2)."""
    function _bb_t5(; r = 1e-2, I = 2e-5, L2 = _BB_L * (1 + r), E = _BB_E)
        sec = Section(; A = 0.01, E = E, G = _BB_G, Iz = I, Iy = I, J = 1e-5, ρ = 0.0)
        return _bb_braced([_BB_L, L2], sec; rot = (true, false))
    end
    @testset "2b-T5: a pole in one plane, a member root in the other" begin
        r, I = 1e-2, 2e-5
        m = _bb_t5(; r = r, I = I)
        res = solve_buckling!(m; n = 6)
        p2 = Float64(_bb256(() -> 4 * big(pi)^2 * big(_BB_E) * big(I) / (big(_BB_L) * (1 + big(r)))^2 / _BB_P))
        i = findall(x -> _bb_rel(x, p2) <= _BB_RTOL, res.load_factors)
        @test length(i) == 1
        @test res.members[i[1]] == m.frame_elements[2].elementID
        @test all(iszero, res.mode_shapes[:, i[1]])
        # plane B is clamped at every joint: its v on the reduced DOFs is rounding in R (~1e-17),
        # below the cut, so no slot (a zero column, §9c.10); plane A keeps its slots
        bd = Asap._BucklingProblem(m).border
        for e in 1:2
            pB = _bb_xplane(m.frame_elements[e])
            @test bd.at[e][pB] == (0, 0)
            @test bd.at[e][3 - pB] != (0, 0)
        end
        # every root: plane A (joint free) and plane B (both spans clamped: their own roots)
        ref = _bb256() do
            Pmax = 40 * big(pi)^2 * big(_BB_E) * big(I) / big(_BB_L)^2
            Ls = [big(_BB_L), big(_BB_L) * (1 + big(r))]
            sort(vcat(_bb_roots(_BBColumn(Ls, fill(big(_BB_E) * I, 2), [true]), Pmax),
                      _bb_roots(_BBColumn(Ls, fill(big(_BB_E) * I, 2), [false]), Pmax)); by = first)
        end
        flat = reduce(vcat, [fill(Float64(p / _BB_P), k) for (p, k, _) in ref])[1:6]
        @test all(_bb_rel(res.load_factors[j], flat[j]) <= _BB_RTOL for j in 1:6)
    end

    @testset "2b-T5b: a column leaning 2e-3 keeps plane B's slot (genuine coupling above the cut)" begin
        tilt = 2e-3                                   # just past FRAME_VERTICAL_BAND = 1e-3
        sec = Section(; A = 0.01, E = _BB_E, G = _BB_G, Iz = 2e-5, Iy = 2e-5, J = 1e-5, ρ = 0.0)
        m = _bb_braced([_BB_L, _BB_L * 1.01], sec; rot = (true, false), tilt = tilt)
        Asap._first_order_state!(m, "test")
        prob = Asap._BucklingProblem(m)
        bd = prob.border
        for e in 1:2
            el = m.frame_elements[e]
            pB = _bb_xplane(el)
            s = bd.at[e][pB][2]                   # term 2 (chord): v reaches the free z DOFs
            @test s != 0
            # its reduced v is O(tilt) of the element's v: far above the 1e-8 cut
            ratio = norm(bd.V[:, s]) / norm(Asap._border_vector(el, pB, 2))
            @test 0.1 * tilt < ratio < 10 * tilt
        end
    end

    # ------------------------------------------------------------ 2b-T6
    @testset "2b-T6: propped shear member through its antisymmetric clamped load" begin
        # c = Φ/3 = 0.1 in both planes: Φ = 12EI/(G A_s L²) = 0.3
        L, Iz, Iy = _BB_L, 2e-5, 1.2e-5
        As(I) = 12 * _BB_E * I / (0.3 * _BB_G * L^2)
        sec = _bb_sec(Iz = Iz, Iy = Iy, Ay = As(Iz), Az = As(Iy))
        F, T = false, true
        mk(nel) = begin
            nodes = [Node([0.0, 0.0, L * i / nel], i == 0 ? fill(F, 6) : i == nel ? [F, F, T, F, F, F] : fill(T, 6))
                     for i in 0:nel]
            els = [Element(nodes[i], nodes[i + 1], sec; release = (nel == 1 || i == nel) ? :fixedfree : :fixedfixed)
                   for i in 1:nel]
            Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[end], [0.0, 0.0, -_BB_P])])
        end
        m = mk(1)
        res = solve_buckling!(m; n = 4)
        # its own root: tan kL = kL/α, k² = P/(EI(1 − P/S)), α = 1/(1 − P/S) (0062 T3)
        prop = map((Iz, Iy)) do I
            _bb256() do
                EI, S = big(_BB_E) * big(I), big(_BB_G) * big(As(I))
                Pofx(x) = (k2 = (x / big(L))^2; EI * k2 / (1 + EI * k2 / S))
                a, b = big(pi) + big"1e-30", 3big(pi) / 2 - big"1e-30"
                f(x) = sin(x) - x * (1 - Pofx(x) / S) * cos(x)
                for _ in 1:300
                    mid = (a + b) / 2
                    sign(f(mid)) == sign(f(a)) ? (a = mid) : (b = mid)
                end
                Float64(Pofx((a + b) / 2) / _BB_P)
            end
        end
        @test _bb_rel(res.load_factors[1], minimum(prop)) <= _BB_RTOL
        @test all(p -> any(x -> _bb_rel(x, p) <= _BB_RTOL, res.load_factors), prop)
        # the count across t = 4.1335 (G = 0 of the released element, κ ≈ D_s ≈ 2.7k), against
        # the cubic model's Sylvester count; t² = aλ/(1 − bλ) (0062 A.8)
        mc = mk(64); Asap._first_order_state!(mc, "test")
        f = mc._freeDOFs
        S = Matrix(mc.S[f, f])
        Kg = zeros(mc.nDOFs, mc.nDOFs)
        for el in mc.frame_elements
            R = typeof(el).parameters[1]
            Kl = cubic_local_Kg(R, el.length, Asap._element_axial_force(el.forces), Asap._shear_params(el))
            Kg[el.globalID, el.globalID] .+= el.R' * Kl * el.R
        end
        Jc(λ) = count(<(0), eigvals(Symmetric(S + λ * Kg[f, f])))
        roots = sort(res.load_factors)
        for I in (Iy,), δ in (-1e-2, -1e-3, 1e-3, 1e-2)          # the weak plane: t = 4.1335 < λ_max
            a, b = _BB_P * L^2 / (4 * _BB_E * I), _BB_P / (_BB_G * As(I))
            t = 4.1335 * (1 + δ)
            λ = t^2 / (a + b * t^2)
            @test minimum(x -> _bb_rel(λ, x), roots) > 1e-4      # off every root: the cubic count holds
            @test _bb_J(m, λ) == Jc(λ)
        end
        # at G = 0 itself the released element's parts step in opposite directions: its net
        # rise is 0, so no member root there (critic flaw 3; the gross rise would count one)
        prob = Asap._BucklingProblem(m)
        a, b = _BB_P * L^2 / (4 * _BB_E * Iy), _BB_P / (_BB_G * As(Iy))
        λg = 4.1335^2 / (a + b * 4.1335^2)
        lo, hi = λg * (1 - 1e-3), λg * (1 + 1e-3)
        @test all(r -> r[3] == 0, Asap._element_rises(m.frame_elements[1], lo * prob.N0[1], hi * prob.N0[1]))
        @test isempty(Asap._member_roots(prob, lo, hi))
    end

    # ------------------------------------------------------------ 2b-T7
    @testset "2b-T7: buckling_tangent with y ≠ 0, r = $r" for r in (1e-6, 0.0)
        Iz, Iy = 2e-5, 3e-5
        L2 = _BB_L * (1 + r)
        build(L2, Iy2) = begin
            sec1 = _bb_sec(Iz = Iz, Iy = Iy); sec2 = _bb_sec(Iz = Iz, Iy = Iy2)
            F, T = false, true
            a = Node([0.0, 0.0, 0.0], fill(F, 6))
            j = Node([0.0, 0.0, _BB_L], [F, F, T, T, T, F])
            b = Node([0.0, 0.0, _BB_L + L2], [F, F, T, F, F, F])
            Model([a, j, b], [Element(a, j, sec1), Element(j, b, sec2)],
                  Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -_BB_P])])
        end
        # the root near 4π²EI_y/L² of the Iy plane, closed form as a function of (L₂, I₂)
        root(L2b, I2b) = begin
            c = _BBColumn([big(_BB_L), L2b], [big(_BB_E) * big(Iy), big(_BB_E) * I2b], [true])
            p = 4 * big(pi)^2 * big(_BB_E) * big(Iy) / big(_BB_L)^2
            rs = _bb_roots(c, 2p)
            rs[argmin([abs(x[1] - p) for x in rs])][1]
        end
        dref = _bb256() do
            h = big"1e-30"
            L2b, I2b = big(_BB_L) * (1 + big(r)), big(Iy)
            dL = (root(L2b + h, I2b) - root(L2b - h, I2b)) / (2h)
            dI = (root(L2b, I2b * (1 + h)) - root(L2b, I2b * (1 - h))) / (2h * I2b)
            Float64.([dL, dI] ./ _BB_P)
        end
        m = build(L2, Iy)
        res = solve_buckling!(m; n = 6)
        p = Float64(_bb256(() -> root(big(_BB_L) * (1 + big(r)), big(Iy)) / _BB_P))
        i = argmin(abs.(res.load_factors .- p))
        @test _bb_rel(res.load_factors[i], p) <= _BB_RTOL
        @test res.members[i] == (r == 0 ? m.frame_elements[1].elementID : 0)
        seeds = [ParameterSeed(nodes = [m.nodes[3] => (0.0, 0.0, 1.0)]),
                 ParameterSeed(frames = [m.frame_elements[2] => (; Iy = 1.0)])]
        d = buckling_tangent(m, factor_stiffness(m), res, [i], seeds)
        @test isapprox(d[1, 1], dref[1]; rtol = 1e-9)
        @test isapprox(d[1, 2], dref[2]; rtol = 1e-9)
        # finite differences of solve_buckling! (the same root, central, step 1e-7)
        hL, hI = 1e-7 * _BB_L, 1e-7 * Iy
        λat(m2) = (rr = solve_buckling!(m2; n = 6); rr.load_factors[argmin(abs.(rr.load_factors .- p))])
        @test isapprox((λat(build(L2 + hL, Iy)) - λat(build(L2 - hL, Iy))) / (2hL), dref[1]; rtol = 1e-6)
        @test isapprox((λat(build(L2, Iy + hI)) - λat(build(L2, Iy - hI))) / (2hI), dref[2]; rtol = 1e-6)
    end

    # ------------------------------------------------------------ 2b-T8
    @testset "2b-T8: critical_load_factor = solve_buckling!'s root 1" begin
        mkf() = [_bb_pinned(_bb_sec()), _bb_pinned(_bb_sec(Ay = 3e-4, Az = 2e-4)),
                 _bb_braced([_BB_L, _BB_L * (1 + 1e-6)], _bb_sec(Iz = 2e-5, Iy = 3e-5)),
                 _bb_braced([_BB_L, _BB_L], _bb_sec(Iz = 2e-5, Iy = 3e-5)),
                 _bb_braced(fill(_BB_L, 3), _bb_sec(Iz = 2e-5, Iy = 3e-5)), _bb_t5()]
        for (ma, mb) in zip(mkf(), mkf())
            @test _bb_rel(critical_load_factor(ma), solve_buckling!(mb; n = 2).load_factors[1]) <= _BB_RTOL
        end
        # a braced column with equal rotational end springs R·k (Iz = Iy): the lowest root of
        # (s + R)² = c² (the joint matrix of the two sprung ends), → 4π²EI/L² from below
        I = 2e-5
        EI = _BB_E * I
        k = EI / _BB_L
        p4 = 4π^2 * EI / _BB_L^2 / _BB_P
        for R in (1e2, 1e4, 1e6, 1e8)
            F, T = false, true
            sec = Section(; A = 0.01, E = _BB_E, G = _BB_G, Iz = I, Iy = I, J = 1e-5, ρ = 0.0)
            mkR() = begin
                a = Node([0.0, 0.0, 0.0], [F, F, F, T, T, F]); b = Node([0.0, 0.0, _BB_L], [F, F, T, T, T, F])
                m = Model([a, b], [Element(a, b, sec)], Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -_BB_P])])
                process!(m)
                add_springs!(m, [Spring(a; krx = R * k, kry = R * k), Spring(b; krx = R * k, kry = R * k)])
                m
            end
            ref = _bb256() do
                c = _BBColumn([big(_BB_L)], [big(EI)], Bool[], big(R))
                Float64(_bb_roots(c, big(1.01) * big(p4) * _BB_P)[1][1] / _BB_P)
            end
            @test ref < p4
            @test _bb_rel(critical_load_factor(mkR()), ref) <= _BB_RTOL
            @test _bb_rel(solve_buckling!(mkR(); n = 2).load_factors[1], ref) <= _BB_RTOL
        end
        # the sign convention of (s + R)² = c² at R → 0: pinned Euler
        @test _bb_rel(_bb256(() -> Float64(_bb_roots(_BBColumn([big(_BB_L)], [big(EI)], Bool[], big(0)),
                                                big(2) * big(p4) * _BB_P)[1][1])), π^2 * EI / _BB_L^2) <= 1e-30 + _BB_RTOL
    end

    # ------------------------------------------------------------ 2b-T9
    @testset "2b-T9a: a FreeFree member's own root with a nodal root on it" begin
        # A brace (both ends released) whose top sways in x on a spring k_s = π²EI_x/L³: the
        # nodal root P = k_s L (the brace's exact (N/L)C) on the member's Euler root π²EI_x/L².
        F, T = false, true
        sec = _bb_sec(Iz = 2e-5, Iy = 6e-5)
        a = Node([0.0, 0.0, 0.0], fill(F, 6)); b = Node([0.0, 0.0, _BB_L], [T, F, T, F, F, F])
        el = Element(a, b, sec; release = :freefree)
        m = Model([a, b], [el], Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -_BB_P])])
        process!(m)
        Ix = _bb_xplane(el) == 1 ? sec.Iz : sec.Iy
        ks = π^2 * _BB_E * Ix / _BB_L^3
        add_springs!(m, [Spring(b; kx = ks)])
        res = solve_buckling!(m; n = 3)
        p = π^2 * _BB_E * Ix / _BB_L^2 / _BB_P
        hit = findall(x -> _bb_rel(x, p) <= 1e-12, res.load_factors)
        @test length(hit) == 2
        @test sort(res.members[hit]) == [0, el.elementID]
        nod = hit[findfirst(i -> res.members[i] == 0, hit)]
        @test norm(res.mode_shapes[b.globalID[1], nod]) > 0.5 * norm(res.mode_shapes[:, nod])
        # a nodal root on a member's own root is a double root: the tangent refuses either mode
        # as a cluster before it picks a path (the h path would give the nodal mode the member's
        # dλ/dp), 0066 critic 25 Dec 2026
        seed = [ParameterSeed(frames = [el => (; E = 1.0)])]
        for j in hit
            @test_throws "cluster" buckling_tangent(m, factor_stiffness(m), res, [j], seed)
        end
    end

    @testset "2b-T9c: a double nodal root on the pole t = π (Iz = Iy)" begin
        I = 2e-5
        sec = Section(; A = 0.01, E = _BB_E, G = _BB_G, Iz = I, Iy = I, J = 1e-5, ρ = 0.0)
        m = _bb_pinned(sec)
        res = solve_buckling!(m; n = 4)
        p1, p4 = π^2 * _BB_E * I / _BB_L^2 / _BB_P, 4π^2 * _BB_E * I / _BB_L^2 / _BB_P
        @test all(_bb_rel(res.load_factors[i], p1) <= _BB_RTOL for i in 1:2)
        @test all(_bb_rel(res.load_factors[i], p4) <= _BB_RTOL for i in 3:4)
        @test res.members[3:4] == [0, 0]
        a = m.nodes[1].globalID
        @test minimum(svdvals(res.mode_shapes[a[4:5], 3:4])) > 0.1 * norm(res.mode_shapes[:, 3])   # both planes
        # the inertia of B itself at p₄(1 ∓ 1e-6) (dense: B is small): J = J₀ − #[d < 0] + s{B}
        prob = Asap._BucklingProblem(m)
        for (λ, J) in ((p4 * (1 - 1e-6), 2), (p4 * (1 + 1e-6), 4))
            B, nneg = Asap._buckling_B(prob, λ)
            @test Asap._buckling_J0(prob, λ) - nneg + count(<(0), eigvals(Symmetric(Matrix(B)))) == J
            @test _bb_J(m, λ) == J
        end
    end

    @testset "2b-T9d: a rigid link carrying a pole term" begin
        # The column's top S is the slave of a master M 0.5 m off along x (M: x, y and rz held):
        # S is pinned laterally, rotation free, as T1's top. Roots m²π²EI/L², m = 2 on the pole.
        F, T = false, true
        sec = _bb_sec()
        a = Node([0.0, 0.0, 0.0], [F, F, F, T, T, F])
        S = Node([0.0, 0.0, _BB_L], :free)
        M = Node([0.5, 0.0, _BB_L], [F, F, T, T, T, F])
        m = Model([a, S, M], [Element(a, S, sec)], Asap.AbstractLoad[NodeForce(S, [0.0, 0.0, -_BB_P])])
        push!(m.links, RigidLink(M, S))
        res = solve_buckling!(m; n = 4)
        ref = sort([j^2 * π^2 * _BB_E * I / _BB_L^2 / _BB_P for I in (sec.Iz, sec.Iy) for j in 1:2])
        @test all(_bb_rel(res.load_factors[i], ref[i]) <= _BB_RTOL for i in 1:4)
        rv = collect(S.position .- M.position)
        for i in 1:4
            φ = res.mode_shapes[:, i]
            uS, θS = φ[S.globalID[1:3]], φ[S.globalID[4:6]]
            uM, θM = φ[M.globalID[1:3]], φ[M.globalID[4:6]]
            @test norm(uS .- (uM .+ cross(θM, rv))) + norm(θS .- θM) <= 1e-10 * norm(φ)   # C·φ = 0
        end
    end

    @testset "2b-T9e: the tangent of T5's member root (the zero-column path)" begin
        r, I = 1e-2, 2e-5
        L2 = _BB_L * (1 + r)
        m = _bb_t5(; r = r, I = I)
        res = solve_buckling!(m; n = 6)
        p2 = 4π^2 * _BB_E * I / L2^2 / _BB_P
        i = argmin(abs.(res.load_factors .- p2))
        @test res.members[i] == m.frame_elements[2].elementID
        seeds = [ParameterSeed(nodes = [m.nodes[3] => (0.0, 0.0, 1.0)]),
                 ParameterSeed(frames = [m.frame_elements[2] => (; E = 1.0)])]
        d = buckling_tangent(m, factor_stiffness(m), res, [i], seeds)
        @test isapprox(d[1, 1], -2 * p2 / L2; rtol = 1e-9)          # d(4π²EI/L²)/dL
        @test isapprox(d[1, 2], p2 / _BB_E; rtol = 1e-9)            # d(4π²EI/L²)/dE
    end

    # ------------------------------------------------------------ 2b-T10
    @testset "2b-T10: B's pattern grows as slots activate, and earlier counts stay exact" begin
        # Pinned column: plane Iy's and plane Iz's D_s poles (4π²EI/L², a root each) at two λ.
        sec = _bb_sec()                                    # Iz = 2e-5, Iy = 1.2e-5
        m = _bb_pinned(sec)
        Asap._first_order_state!(m, "test")
        Pe(I) = π^2 * _BB_E * I / _BB_L^2 / _BB_P
        p1, p2 = 4 * Pe(sec.Iy), 4 * Pe(sec.Iz)           # p1 < p2
        # the count of a pinned column: the Euler roots j²Pe strictly below λ, both planes
        Jref(λ) = sum(floor(Int, sqrt(λ / Pe(I))) for I in (sec.Iy, sec.Iz))
        prob = Asap._BucklingProblem(m)
        F = Asap._buckling_ldl(prob)
        try
            λs = [p1 / 2, p1 * (1 - 1e-3), (p1 + p2) / 2, p2 * (1 - 1e-3)]
            J, npat = Int[], Int[]
            for λ in λs
                push!(J, Asap._buckling_J(prob, F, λ))
                push!(npat, count(prob.pat))
                @test F.n == length(prob.dofs) + count(prob.pat)   # the analysis holds the pattern
                @test all(Asap._border_state(prob, λ)[1] .<= prob.pat)   # A(λ) ⊆ pattern
            end
            @test npat[1] == 0                             # no pole near: piece 3's K
            @test npat[2] > 0                              # plane Iy's slot joins mid-search
            @test npat[3] == npat[2]
            @test npat[4] > npat[3]                        # plane Iz's, at a second λ
            @test J == Jref.(λs)
            # the counts taken on smaller patterns are unchanged on the grown one (§9c.3)
            @test [Asap._buckling_J(prob, F, λ) for λ in λs] == J
            @test count(prob.pat) == npat[4] == length(prob.rows)
            @test size(Asap._buckling_B(prob, λs[4])[1], 1) == length(prob.dofs) + npat[4]   # a row per pattern slot
            # a re-analysis leaves no factor: a solve before the next factor refuses (critic C)
            G = Asap._buckling_ldl(Asap._BucklingProblem(m))
            try
                Asap._ssids_factor!(G, sparse(1.0I, G.n, G.n))
                Asap._buckling_reanalyse!(G, prob)
                @test G.n == length(prob.dofs) + count(prob.pat)
                @test_throws r"no factor" G \ zeros(G.n)
            finally
                Asap._ssids_free!(G)
            end
        finally
            Asap._ssids_free!(F)
        end
        # a Newton vector laid out before a growth is extended with zeros for the new rows (§9c.3)
        prob = Asap._BucklingProblem(m)
        F = Asap._buckling_ldl(prob)
        try
            Asap._buckling_J(prob, F, p1 / 2)                       # empty pattern: B = K
            v = normalize!(ones(length(prob.dofs) + length(prob.rows)))
            J, Fb, B = Asap._buckling_count(prob, F, p1 * (1 - 1e-3))  # plane Iy's slot joins
            @test size(B, 1) > length(v)
            w = [v; zeros(size(B, 1) - length(v))]
            x = Asap._buckling_newton(prob, p1 * (1 - 1e-3), Fb, B, v)
            @test length(v) == size(B, 1)
            @test x == Asap._buckling_newton(prob, p1 * (1 - 1e-3), Fb, B, w) && v == w
        finally
            Asap._ssids_free!(F)
        end
        # mid-search: solve_buckling! through both poles, roots on them (as 2b-T1)
        r = solve_buckling!(m; n = 4)
        @test _bb_rel(r.load_factors[findfirst(x -> _bb_rel(x, p1) < 1e-6, r.load_factors)], p1) <= _BB_RTOL
        @test _bb_rel(r.load_factors[findfirst(x -> _bb_rel(x, p2) < 1e-6, r.load_factors)], p2) <= _BB_RTOL
    end

    # ------------------------------------------------------------ 2b-T11
    @testset "2b-T11: B sized to its pattern counts as B with a row per candidate slot" begin
        # The oracle is B as built at d7745f3: a row per candidate slot (inactive ones the
        # decoupled pivot +k), its inertia dense. The search's B has rows for the pattern only,
        # appended as slots activate; visiting the points downward and upward gives both row
        # orders, and every count on the grown pattern must equal the oracle's.
        function full_J(prob, λ)
            act, dv = Asap._border_state(prob, λ)
            bd = prob.border
            W = bd.V * Diagonal([act[i] ? bd.k[i] : 0.0 for i in eachindex(act)])
            B = [Matrix(Asap._buckling_K(prob, λ; act = act)) Matrix(W); Matrix(transpose(W)) Diagonal(dv)]
            nneg = count(i -> act[i] && dv[i] < 0, eachindex(act))
            return Asap._buckling_J0(prob, λ) - nneg + count(<(0), eigvals(Symmetric(B)))
        end
        sec = _bb_sec(Iz = 2e-5, Iy = 3e-5)
        models = [_bb_pinned(_bb_sec()), _bb_braced([_BB_L, _BB_L * (1 + 1e-6)], sec),
                  _bb_braced(fill(_BB_L, 3), sec), _bb_braced([_BB_L, _BB_L], sec; tilt = 2e-3)]
        unsorted = false
        for m in models
            Asap._first_order_state!(m, "test")
            λr = solve_buckling!(m; n = 6).load_factors
            pts = sort!(unique(vcat([x * (1 + s * e) for x in λr, s in (-1, 1), e in (1e-9, 1e-6, 1e-3)]...,
                                    (λr[1:end-1] .+ λr[2:end]) ./ 2)))
            for order in (reverse(pts), pts)
                prob = Asap._BucklingProblem(m)
                F = Asap._buckling_ldl(prob)
                try
                    for λ in order
                        @test Asap._buckling_J(prob, F, λ) == full_J(prob, λ)
                        @test F.n - length(prob.dofs) == length(prob.rows) == count(prob.pat)
                    end
                    @test !isempty(prob.rows)                   # slots joined during the walk
                    unsorted |= !issorted(prob.rows)
                    @test [Asap._buckling_J(prob, F, λ) for λ in pts] == [full_J(prob, λ) for λ in pts]
                finally
                    Asap._ssids_free!(F)
                end
            end
        end
        @test unsorted                                         # a walk put rows out of slot order
    end

    @testset "2b-T12: the root-vector certificate shifts the u-block only (mutant M9)" begin
        # A column (two 4 m spans, Iz = Iy: every root double, so the vectors take the
        # certificate) with a parallel strut 1e-16 as stiff in area and 5e-17 in EI, its pole
        # tuned between two double roots 6e-9 apart. At the lower pair the strut's slot has
        # |d| < 0.2ρk: a shift on all of B (M9) counts the upper pair too, 4 in (−ρ, ρ) for 2.
        # With the shift on the u-block only (§9c.3, §2.7) the pair certifies.
        F, T = false, true
        n = [Node([0.0, 0, 0], fill(F, 6)), Node([0.0, 0, 4.0], [F, F, T, T, T, F]),
             Node([0.0, 0, 8.0], [F, F, T, F, F, F])]
        sec(A, I) = Section(; A, E = 2e11, G = 8e10, Iz = I, Iy = I, J = 1e-5, ρ = 7850.0)
        # The pole between the pairs (a fixed point). It depends on the assembled stiffness, so
        # if element assembly changes and the asserts below on the gap fail, re-tune it:
        # start from EIs = 2e11·2e-5·1e-16, then repeat EIs ← λ₁·L²·|N_s|/(4π²) (L = 4, N_s the
        # strut's axial force at the solve, λ₁ the lowest root with that EIs) until it settles.
        EIs = 2.0457485159382964e-10
        els = [Element(n[1], n[2], sec(1e-2, 2e-5)), Element(n[2], n[3], sec(1e-2, 2e-5)),
               Element(n[1], n[2], sec(1e-18, EIs / 2e11))]
        m = Model(n, els, Asap.AbstractLoad[NodeForce(n[3], [0.0, 0, -1e5])])
        process!(m); Asap._first_order_state!(m, "test")
        λ = solve_buckling!(m; n = 4).load_factors
        @test λ[1] == λ[2] && λ[3] == λ[4] && λ[3] > λ[1]
        @test (λ[3] - λ[1]) / λ[1] < 1e-8
        for (x, J) in ((λ[1] * (1 - 1e-12), 0), ((λ[1] + λ[3]) / 2, 2), (λ[3] * (1 + 1e-12), 4))
            @test _bb_J(m, x) == J
        end
    end
end
