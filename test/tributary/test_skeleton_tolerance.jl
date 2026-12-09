# Two-way straight skeleton: one tolerance (register A-53(v) item 1).
# Every tolerance of the skeleton is the identity length ε = _GEOM_RTOL × the
# input's bounding-box diagonal, or a stated multiple of it. Inputs perturbed
# by δ above, near and below ε give no throw, simple faces, the floor area,
# and areas within a bound proportional to δ of the unperturbed ones.

using Test
using Asap
using Random

_tl_edges(loop) = [(loop[j], loop[mod1(j + 1, length(loop))]) for j in eachindex(loop)]
_tl_perimeter(loop) = sum(hypot(b[1] - a[1], b[2] - a[2]) for (a, b) in _tl_edges(loop))

"""
Run the skeleton on `outer` and `rings` (beam rings): areas by result index,
after checking that every face is a simple polygon with the reported area and
that the areas sum to the floor, within `sum_atol` (default: rounding).
"""
function _tl_run(outer, rings; sum_atol = nothing)
    tribs = isempty(rings) ? get_tributary_polygons_isotropic(outer) :
        get_tributary_polygons_isotropic(outer; holes = rings, hole_supports = fill(true, length(rings)))
    edges = vcat(_tl_edges(outer), [_tl_edges(r) for r in rings]...)
    @test sort([t.local_edge_idx for t in tribs]) == collect(eachindex(edges))
    floor = abs(Asap._polygon_area(outer)) - sum((abs(Asap._polygon_area(r)) for r in rings); init = 0.0)
    @test abs(sum(t.area for t in tribs) - floor) <= something(sum_atol, 1e-12 * floor)
    for t in tribs
        a, b = edges[t.local_edge_idx]
        f = Asap.vertices(t, a, b)
        length(f) >= 3 || continue
        @test Asap._check_polygon(f, "face $(t.local_edge_idx)") isa Vector
        @test abs(Asap._polygon_area(f)) ≈ t.area atol = 1e-9 * max(floor, 1.0)
    end
    a = zeros(length(edges))
    for t in tribs
        a[t.local_edge_idx] = t.area
    end
    return a
end

_tl_rot(p, θ) = (cos(θ) * p[1] - sin(θ) * p[2], sin(θ) * p[1] + cos(θ) * p[2])

"""
Areas of `outer` with `rings` given another way: rotated by `θ`, the outer
loop started at vertex `k` and optionally reversed. Returned in the original
edge order.
"""
function _tl_variant(outer, rings, θ, k, flip; sum_atol = nothing)
    m = length(outer)
    o = [_tl_rot(p, θ) for p in vcat(outer[k:end], outer[1:(k - 1)])]
    rs = [[_tl_rot(p, θ) for p in r] for r in rings]
    flip && (o = reverse(o))
    a = _tl_run(o, rs; sum_atol = sum_atol)
    # Variant edge j is original edge e(j); a reversed loop walks edge i backwards.
    e(j) = flip ? mod1(k - 1 + (m - j), m) : mod1(k - 1 + j, m)
    out = similar(a)
    for j in 1:m
        out[e(j)] = a[j]
    end
    out[(m + 1):end] = a[(m + 1):end]
    return out
end

"""Each distinct x and each distinct y of the input moved by its own seeded amount in [-δ, δ]."""
function _tl_jitter(outer, rings, δ, rng)
    xs = Dict{Float64, Float64}()
    ys = Dict{Float64, Float64}()
    f(l) = [(get!(() -> p[1] + δ * (2rand(rng) - 1), xs, p[1]),
             get!(() -> p[2] + δ * (2rand(rng) - 1), ys, p[2])) for p in l]
    return f(outer), [f(r) for r in rings]
end

_tl_sq(a, b, c, d) = [(a, b), (c, b), (c, d), (a, d)]
const _TL_BAY = _tl_sq(0.0, 0.0, 10.0, 10.0)
# Rectilinear shapes: U, T, H, L, comb, plus, staircases, and beam rings of
# each kind (as in the A-53(v) critic set).
const _TL_SHAPES = [
    ("U", [(0.0,0.0),(10.0,0.0),(10.0,6.0),(7.0,6.0),(7.0,2.0),(3.0,2.0),(3.0,6.0),(0.0,6.0)], []),
    ("T", [(0.0,6.0),(0.0,4.0),(4.0,4.0),(4.0,0.0),(6.0,0.0),(6.0,4.0),(10.0,4.0),(10.0,6.0)], []),
    ("T fat", [(0.0,6.0),(0.0,2.0),(3.0,2.0),(3.0,0.0),(7.0,0.0),(7.0,2.0),(10.0,2.0),(10.0,6.0)], []),
    ("H", [(0.0,0.0),(2.0,0.0),(2.0,4.0),(6.0,4.0),(6.0,0.0),(8.0,0.0),(8.0,10.0),(6.0,10.0),
           (6.0,6.0),(2.0,6.0),(2.0,10.0),(0.0,10.0)], []),
    ("L", [(0.0,0.0),(12.0,0.0),(12.0,6.0),(6.0,6.0),(6.0,12.0),(0.0,12.0)], []),
    ("comb", [(0.0,0.0),(10.0,0.0),(10.0,8.0),(8.0,8.0),(8.0,2.0),(6.0,2.0),(6.0,8.0),(4.0,8.0),
              (4.0,2.0),(2.0,2.0),(2.0,8.0),(0.0,8.0)], []),
    ("plus", [(3.0,0.0),(6.0,0.0),(6.0,3.0),(9.0,3.0),(9.0,6.0),(6.0,6.0),(6.0,9.0),(3.0,9.0),
              (3.0,6.0),(0.0,6.0),(0.0,3.0),(3.0,3.0)], []),
    ("staircase", [(0.0,0.0),(9.0,0.0),(9.0,3.0),(6.0,3.0),(6.0,6.0),(3.0,6.0),(3.0,9.0),(0.0,9.0)], []),
    ("staircase 4", [(0.0,0.0),(8.0,0.0),(8.0,2.0),(6.0,2.0),(6.0,4.0),(4.0,4.0),(4.0,6.0),(2.0,6.0),
                     (2.0,8.0),(0.0,8.0)], []),
    ("ring centred", _TL_BAY, [_tl_sq(3.0, 3.0, 7.0, 7.0)]),
    ("ring off centre", _TL_BAY, [_tl_sq(1.0, 1.0, 8.0, 4.0)]),
    ("ring two sides equal", _TL_BAY, [_tl_sq(2.0, 2.0, 6.0, 6.0)]),
    ("ring thin", _TL_BAY, [_tl_sq(2.0, 4.0, 8.0, 6.0)]),
    ("L ring", _TL_BAY, [[(3.0,3.0),(7.0,3.0),(7.0,5.0),(5.0,5.0),(5.0,7.0),(3.0,7.0)]]),
    ("U ring", _TL_BAY, [[(2.0,2.0),(8.0,2.0),(8.0,8.0),(6.0,8.0),(6.0,4.0),(4.0,4.0),(4.0,8.0),(2.0,8.0)]]),
    ("T ring", _TL_BAY, [[(2.0,6.0),(2.0,4.0),(4.0,4.0),(4.0,2.0),(6.0,2.0),(6.0,4.0),(8.0,4.0),(8.0,6.0)]]),
    ("ring in L", [(0.0,0.0),(12.0,0.0),(12.0,6.0),(6.0,6.0),(6.0,12.0),(0.0,12.0)], [_tl_sq(2.0, 2.0, 4.0, 4.0)]),
    ("ring with 180° vertices", _TL_BAY, [[(2.0,2.0),(4.0,2.0),(6.0,2.0),(6.0,4.0),(6.0,6.0),(4.0,6.0),(2.0,6.0),(2.0,4.0)]]),
]

@testset "Two-way skeleton: one tolerance (A-53(v) item 1)" begin
    @testset "centred ring, left side moved by δ" begin
        # Bay 10 × 10, ring (3+δ,3)–(7,7). At δ = 0 every front meets on the
        # midline square: outer faces 12.75, ring faces 8.25. With δ > 0 the
        # left gap is 3 + δ: three contacts at t = 1.5 leave a strip δ wide and
        # 7 m long between the left fronts, closing at t = 1.5 + δ/2. Exactly:
        # outer left gains the strip's half up to the ridge x = 1.5 + δ/2,
        # 3.5δ - δ²/4; ring left the same; ring bottom and top lose the 1.5 m
        # deep band of their shortened side, 1.5δ each; outer bottom and top
        # gain the δ²/4 triangle at the strip's ends. Sum 4δ, the floor gained.
        # Within the identity length the strip may go to either left face, so
        # every face is within the strip's area, 7δ, of its δ = 0 value.
        a0 = [12.75, 12.75, 12.75, 12.75, 8.25, 8.25, 8.25, 8.25]
        exact(δ) = a0 .+ [δ^2 / 4, 0, δ^2 / 4, 3.5δ - δ^2 / 4, -1.5δ, 0, -1.5δ, 3.5δ - δ^2 / 4]
        ε = Asap._geom_length_tol([_TL_BAY])
        for δ in (1e-12, 1e-10, 1e-9, 3e-9, 1e-8, 1e-7, 1e-6, 1e-4)
            ring = [(3.0 + δ, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0 + δ, 7.0)]
            a = _tl_run(_TL_BAY, [ring])
            @test sum(a) ≈ 84 + 4δ rtol = 1e-12
            @test maximum(abs.(a .- a0)) <= 7δ + 1e-12
            # Above the identity length the strip is resolved: the exact areas.
            δ > 10ε && @test maximum(abs.(a .- exact(δ))) <= 1e-9
        end
    end

    @testset "ring vertex off its line by η" begin
        # Ring bottom side with a vertex at (5, 3 ± η); ε ≈ 1.4e-6 m here. At
        # η = 1e-10 and 1e-7 (below ε) the vertex is on its line, a 180° vertex:
        # the side's face is cut at x = 5 into halves of 8.25 / 2. The faces end
        # on the chord, so they miss (or overlap) the triangle between it and
        # the vertex, area 4 · η / 2 = 2η. At η = 1e-5 (above ε) it is a real
        # vertex; the faces are exact and move by O(η): the bottom side's faces
        # change by at most the triangle and the strip the turned edges sweep,
        # under 2η + 1.5 m · η each.
        ε = Asap._geom_length_tol([_TL_BAY])
        want = [12.75, 12.75, 12.75, 12.75, 4.125, 4.125, 8.25, 8.25, 8.25]
        for η in (1e-10, 1e-7, 1e-5), s in (1.0, -1.0)
            ring = [(3.0, 3.0), (5.0, 3.0 + s * η), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)]
            sum_atol = η < ε ? 2η + 1e-12 : nothing
            a = _tl_run(_TL_BAY, [ring]; sum_atol = sum_atol)
            @test maximum(abs.(a .- want)) <= 3.5η + 1e-12
            for θ in (0.3, π / 2, 2.0), (k, flip) in ((1, false), (3, true))
                @test maximum(abs.(_tl_variant(_TL_BAY, [ring], θ, k, flip; sum_atol = sum_atol) .- a)) <=
                      7η + 1e-12
            end
        end
    end

    @testset "jittered shapes: no throw, invariance and areas within O(δ)" begin
        # Each distinct coordinate moves by at most δ, so every input edge moves
        # by at most δ and keeps its direction (rectilinear stays rectilinear).
        # Skeleton vertices then move by at most a corner speed (√2 at a right
        # angle) times δ, and a face's area by that times its boundary, at most
        # the whole skeleton's; we take the input's boundary length P (outer
        # loop and rings) as that length: |Δa| ≤ √2·δ·P per face (an estimate,
        # observed ≤ 0.25·δ·P), plus rounding. Two ways of giving one jittered
        # input are each within that of the δ = 0 result, so within twice it of
        # each other (observed ≤ 0.45·δ·P). Rounding: 1e-10 m².
        rng = MersenneTwister(20261209)
        for (name, outer, rings) in _TL_SHAPES
            a0 = _tl_run(outer, rings)
            P = _tl_perimeter(outer) + sum((_tl_perimeter(r) for r in rings); init = 0.0)
            for δ in (1e-15, 1e-12, 1e-9, 1e-7, 1e-5)
                oj, rj = _tl_jitter(outer, rings, δ, rng)
                bound = sqrt(2) * δ * P + 1e-10
                aj = _tl_run(oj, rj)
                @test maximum(abs.(aj .- a0)) <= bound
                for (θ, k, flip) in ((0.0, 2, false), (0.0, 1, true), (π / 2, 3, false), (0.7, 2, true))
                    @test maximum(abs.(_tl_variant(oj, rj, θ, k, flip) .- aj)) <= 2bound
                end
            end
        end
    end

    @testset "scaled shapes give scaled areas" begin
        # ε scales with the input, so every decision is the same at any scale.
        for (name, outer, rings) in _TL_SHAPES, s in (1e-2, 1e3)
            a = _tl_run(outer, rings)
            as = _tl_run([p .* s for p in outer], [[p .* s for p in r] for r in rings])
            @test maximum(abs.(as ./ s^2 .- a)) <= 1e-12 * sum(a)
        end
    end

    @testset "curved chains: dropped runs stay within ε of their chord" begin
        # A 50 m × 20 m floor whose bottom side is a chain of N vertices on a
        # curve. Each vertex is within ε of its neighbours' chord, so a
        # per-vertex test drops the whole chain and moves areas between faces
        # with nothing flagging it (sine: 0.055 m² ≈ 73·ε·P, balance passing).
        # Dropped runs must stay within ε of the chord between their kept
        # ends: the outline moves by at most ε, and we bound each face (an
        # estimate, observed ≤ 0.11·ε·P) and the sum by ε·P.
        # References: an independent 128-bit BigFloat straight skeleton (edge
        # and split events, every chain vertex kept) of the same inputs,
        # computed with the critic's ss.jl (review of e36312d, 9 Dec 2026): the sine
        # values by the critic, the bow values by the builder; (chain total, right, top, left).
        L, W, N = 50.0, 20.0, 200
        chain(f, n) = vcat([(L * i / n, f(L * i / n)) for i in 0:n], [(L, W), (0.0, W)])
        bow(s) = x -> -4s * x * (L - x) / L^2   # bows out (down) by s at midspan
        refs = ((x -> 0.01 * sin(2π * x / L), (400.0000627018, 100.0549870936, 399.9999274082, 99.9450227965)),
                (bow(1e-4), (400.0013199763, 100.0003466501, 400.0013199734, 100.0003466501)),
                (bow(0.04), (400.5281987947, 100.1386836915, 400.5277338223, 100.1386836915)))
        for (f, r) in refs
            P = chain(f, N)
            εP = Asap._geom_length_tol([P]) * _tl_perimeter(P)
            a = _tl_run(P, []; sum_atol = εP)
            @test maximum(abs.((sum(a[1:N]), a[N + 1], a[N + 2], a[N + 3]) .- r)) <= εP
        end
        # One-sided bows, sagitta 1e-4 to 0.04 m: no throw, every face simple,
        # sum within ε·P of the floor.
        for n in (200, 1000), s in (1e-4, 1e-3, 0.01, 0.04)
            P = chain(bow(s), n)
            _tl_run(P, []; sum_atol = Asap._geom_length_tol([P]) * _tl_perimeter(P))
        end
        # A fine circle: every vertex is within ε of its neighbours' chord. It
        # gives one face per edge summing to the area, never an empty result.
        # (Its 10 000 faces meet at the centre in a cluster of points within ε
        # of each other, so they are simple only to within ε: not checked.)
        P = [(10cos(2π * i / 10_000), 10sin(2π * i / 10_000)) for i in 0:9_999]
        tribs = get_tributary_polygons_isotropic(P)
        @test sort([t.local_edge_idx for t in tribs]) == 1:10_000
        @test abs(sum(t.area for t in tribs) - Asap._polygon_area(P)) <=
              Asap._geom_length_tol([P]) * _tl_perimeter(P)
        # A floor with area that is within ε of a line throws, naming it.
        sliver = [(0.0, 0.0), (5.0, 0.0), (10.0, 1e-7), (5.0, 2e-7)]
        err = try get_tributary_polygons_isotropic(sliver); nothing catch e; e end
        @test err isa ErrorException && occursin("4-vertex panel starting at (0.0, 0.0)", err.msg) &&
              occursin("simplifies to 2 vertices", err.msg)
    end
end
