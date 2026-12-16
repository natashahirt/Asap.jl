# Exact coverage: area of triangle ∩ polygon and triangle ∩ disc (src/Elements/shell/coverage.jl).
using Test, Asap, ForwardDiff, Random
using Asap: _tri_polygon_overlap, _tri_circle_overlap

const _tpo = _tri_polygon_overlap
const _tco = _tri_circle_overlap
_tri_area(a, b, c) = abs((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])) / 2

# Dense quadrature oracle: the triangle split into n² congruent sub-triangles, the indicator
# sampled at each centroid. The error is O(perimeter of the boundary inside × h) (h = edge / n).
function _quad_cover(a, b, c, inside, n)
    hits = 0
    for i in 0:(n - 1), j in 0:(n - 1 - i)
        # up triangle (i, j), (i+1, j), (i, j+1) and down triangle (i+1, j), (i+1, j+1), (i, j+1)
        for (u, v) in ((i + 1 / 3, j + 1 / 3), (i + 2 / 3, j + 2 / 3))
            u + v < n || continue
            s, t = u / n, v / n
            p = (a[1] + s * (b[1] - a[1]) + t * (c[1] - a[1]), a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]))
            hits += inside(p)
        end
    end
    return hits / n^2 * _tri_area(a, b, c)
end

function _in_polygon(p, poly)              # even–odd ray cast (simple polygon)
    inside = false
    n = length(poly)
    for i in 1:n
        (x1, y1), (x2, y2) = poly[i], poly[mod1(i + 1, n)]
        if (y1 > p[2]) != (y2 > p[2]) && p[1] < x1 + (p[2] - y1) * (x2 - x1) / (y2 - y1)
            inside = !inside
        end
    end
    return inside
end

@testset "exact coverage" begin
    sq = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    L = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]   # non-convex

    @testset "triangle ∩ polygon: hand cases" begin
        @test _tpo((0.2, 0.2), (0.8, 0.2), (0.5, 0.7), sq) ≈ 0.15 atol = 1e-15    # inside: own area
        @test _tpo((2.0, 2.0), (3.0, 2.0), (2.0, 3.0), sq) == 0.0                 # disjoint
        @test _tpo((0.0, 0.0), (2.0, 0.0), (0.0, 2.0), sq) ≈ 1.0 atol = 1e-15     # covers the square
        # x ≥ 0.5 and x + y ≤ 1 inside the square: the triangle (0.5,0),(1,0),(0.5,0.5)
        @test _tpo((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), [(0.5, 0.0), (1.5, 0.0), (1.5, 1.0), (0.5, 1.0)]) ≈ 0.125 atol = 1e-15
        # non-convex L: the triangle (0,0),(2,0),(2,2) loses x,y ∈ [1,2], y ≤ x (area ½)
        @test _tpo((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), L) ≈ 1.5 atol = 1e-15
        @test _tpo((0.0, 0.0), (2.0, 0.0), (0.0, 2.0), L) ≈ 2.0 atol = 1e-15      # meets the notch at a point
        # orientation of either input does not matter
        @test _tpo((2.0, 2.0), (2.0, 0.0), (0.0, 0.0), reverse(L)) ≈ 1.5 atol = 1e-15
        # a fan from a reflex vertex (negative fan triangles) gives the same area
        Lr = circshift(L, -3)                       # starts at the reflex corner (1, 1)
        @test _tpo((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), Lr) ≈ 1.5 atol = 1e-15
        # shared edge: half-open counting does not double the boundary
        @test _tpo((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), sq) ≈ 0.5 atol = 1e-15
        # exact in Rational arithmetic
        r(x) = Rational{BigInt}(x)
        Lq = [(r(x), r(y)) for (x, y) in L]
        @test _tpo((r(0), r(0)), (r(2), r(0)), (r(2), r(2)), Lq) isa Rational{BigInt}
        @test _tpo((r(0), r(0)), (r(2), r(0)), (r(2), r(2)), Lq) == 3 // 2
        @test _tpo((r(0), r(0)), (r(1), r(0)), (r(0), r(1)),
                   [(r(1) // 3, r(0)), (r(2), r(0)), (r(2), r(1)), (r(1) // 3, r(1))]) == Rational{BigInt}(2, 9)
        # integer input promotes to Float64
        @test _tpo((0, 0), (2, 0), (2, 2), [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]) === 1.5
    end

    @testset "triangle ∩ disc: hand cases" begin
        big = ((-10.0, -10.0), (10.0, -10.0), (0.0, 10.0))
        @test _tco(big..., (0.0, 0.0), 1.0) ≈ π atol = 1e-14                       # disc inside
        @test _tco((0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (0.0, 0.0), 1.0) ≈ 0.005 atol = 1e-17   # triangle inside
        @test _tco(big..., (30.0, 0.0), 1.0) == 0.0                                 # disjoint
        @test _tco((0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (0.0, 0.0), 1.0) ≈ π / 4 atol = 1e-14  # right-angle vertex
        @test _tco((0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (5.0, 0.0), 1.0) ≈ π / 2 atol = 1e-14  # on an edge
        # disc cut by one edge at distance d from its centre: πr² − segment (r²acos(d/r) − d√(r²−d²))
        for d in (0.0, 0.3, 0.7, 0.99)
            seg = acos(d) - d * sqrt(1 - d^2)
            @test _tco((-10.0, 0.0), (10.0, 0.0), (0.0, 10.0), (0.0, -d), 1.0) ≈ seg atol = 1e-14
            @test _tco((-10.0, 0.0), (10.0, 0.0), (0.0, 10.0), (0.0, d), 1.0) ≈ π - seg atol = 1e-14
        end
        # tangent from outside and an edge through the centre with both ends outside
        @test _tco((-5.0, 1.0), (5.0, 1.0), (0.0, 6.0), (0.0, 0.0), 1.0) ≈ 0.0 atol = 1e-15
        @test _tco((-5.0, -5.0), (5.0, 5.0), (-5.0, 5.0), (0.0, 0.0), 1.0) ≈ π / 2 atol = 1e-14
        # orientation
        @test _tco(reverse(big)..., (0.0, 0.0), 1.0) ≈ π atol = 1e-14
        # a disc covering one corner of a triangle: the sector at an acute vertex
        @test _tco((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 0.0), 1.0) ≈ π / 8 atol = 1e-14
        # BigFloat: exact to its precision
        setprecision(BigFloat, 256) do
            B = BigFloat
            @test abs(_tco((B(-10), B(-10)), (B(10), B(-10)), (B(0), B(10)), (B(0), B(0)), B(1)) - B(π)) < B(10)^-70
            d = B(3) / 10
            @test abs(_tco((B(-10), B(0)), (B(10), B(0)), (B(0), B(10)), (B(0), -d), B(1)) -
                      (acos(d) - d * sqrt(1 - d^2))) < B(10)^-70
        end
    end

    @testset "dense quadrature (random triangles, polygons, discs)" begin
        rng = MersenneTwister(20261216)
        n = 600                                           # 360 000 samples per triangle
        for k in 1:12
            a, b, c = (Tuple(rand(rng, 2) .* 2), Tuple(rand(rng, 2) .* 2), Tuple(rand(rng, 2) .* 2))
            # star-shaped simple polygon about (1, 1): sorted angles, random radii
            m = 3 + k % 6
            θ = sort(rand(rng, m) .* 2π)
            ρ = 0.3 .+ 0.9 .* rand(rng, m)
            poly = [(1 + ρ[i] * cos(θ[i]), 1 + ρ[i] * sin(θ[i])) for i in 1:m]
            q = _quad_cover(a, b, c, p -> _in_polygon(p, poly), n)
            @test _tpo(a, b, c, poly) ≈ q atol = 6e-3 * _tri_area(a, b, c) + 1e-4
            o, r = (0.5 + rand(rng), 0.5 + rand(rng)), 0.2 + 0.8 * rand(rng)
            q = _quad_cover(a, b, c, p -> (p[1] - o[1])^2 + (p[2] - o[2])^2 <= r^2, n)
            @test _tco(a, b, c, o, r) ≈ q atol = 6e-3 * _tri_area(a, b, c) + 1e-4
        end
    end

    @testset "partition: a mesh's overlaps sum to the covered area" begin
        # 8×6 grid of right triangles over [0, 4] × [0, 3]; a polygon and a disc inside it
        tris = NTuple{3, NTuple{2, Float64}}[]
        for i in 0:7, j in 0:5
            x0, y0, h, w = 0.5i, 0.5j, 0.5, 0.5
            push!(tris, ((x0, y0), (x0 + w, y0), (x0 + w, y0 + h)), ((x0, y0), (x0 + w, y0 + h), (x0, y0 + h)))
        end
        col = [(1.13, 0.71), (2.42, 0.93), (2.77, 2.05), (1.61, 2.38), (1.31, 1.52)]
        Ap = abs(Asap._polygon_area(col))
        @test sum(t -> _tpo(t..., col), tris) ≈ Ap rtol = 1e-14
        @test sum(t -> _tco(t..., (2.07, 1.43), 0.91), tris) ≈ π * 0.91^2 rtol = 1e-14
        # disc reaching past the mesh edge y = 0 by 0.3: the sum is πr² less the cut segment
        d, r = 0.2, 0.5
        @test sum(t -> _tco(t..., (2.0, d), r), tris) ≈ π * r^2 - (r^2 * acos(d / r) - d * sqrt(r^2 - d^2)) rtol = 1e-14
    end

    @testset "duals: derivatives in closed form" begin
        big = ((-10.0, -10.0), (10.0, -10.0), (0.0, 10.0))
        @test ForwardDiff.derivative(r -> _tco(big..., (0.0, 0.0), r), 1.3) ≈ 2π * 1.3 rtol = 1e-14
        # d/dd of the cut disc πr² − seg(d) is the chord length 2√(1 − d²)
        f(d) = _tco((-10.0, 0.0), (10.0, 0.0), (0.0, 10.0), (0.0, d), 1.0)
        @test ForwardDiff.derivative(f, 0.4) ≈ 2 * sqrt(1 - 0.16) rtol = 1e-13
        # moving the square's left edge: d area / dx of the clipped strip is −(chord in the triangle)
        g(x) = _tpo((0.0, 0.0), (2.0, 0.0), (0.0, 2.0), [(x, 0 * x), (1 + 0 * x, 0 * x), (1 + 0 * x, 1 + 0 * x), (x, 1 + 0 * x)])
        @test ForwardDiff.derivative(g, 0.25) ≈ -1.0 rtol = 1e-14      # x + y ≤ 2 does not cut x = 0.25
        h(x) = _tpo((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), [(x, 0 * x), (2 + 0 * x, 0 * x), (2 + 0 * x, 2 + 0 * x), (x, 2 + 0 * x)])
        @test ForwardDiff.derivative(h, 0.25) ≈ -0.75 rtol = 1e-14     # chord 1 − x
    end

    @testset "allocation-free" begin
        a, b, c = (0.0, 0.0), (2.0, 0.0), (2.0, 2.0)
        fp() = _tpo(a, b, c, L)
        fc() = _tco(a, b, c, (1.0, 0.5), 0.7)
        fp(); fc()
        @test (@allocated fp()) == 0
        @test (@allocated fc()) == 0
    end

    @testset "invalid input names the problem" begin
        @test_throws ArgumentError _tpo((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), [(0.0, 0.0), (1.0, 0.0)])
        @test_throws ArgumentError _tpo((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
        @test_throws ArgumentError _tpo((NaN, 0.0), (1.0, 0.0), (0.0, 1.0), sq)
        @test_throws ArgumentError _tpo((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), [(0.0, 0.0), (Inf, 0.0), (0.0, 1.0)])
        @test_throws ArgumentError _tco((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0), 0.0)
        @test_throws ArgumentError _tco((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0), -1.0)
        @test_throws ArgumentError _tco((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (NaN, 0.0), 1.0)
    end
end
