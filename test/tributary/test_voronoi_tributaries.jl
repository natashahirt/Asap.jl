# Test Voronoi vertex tributaries

using Asap: compute_voronoi_tributaries, VertexTributary
using Unitful
using Test
using Random
import Meshes   # Meshes floor boundaries: loads AsapMeshesExt

@testset "Voronoi Vertex Tributaries" begin
    
    @testset "Basic Voronoi with boundary (rectangle)" begin
        # 4 corner columns on a rectangle - symmetric, so equal areas
        points = [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 8.0),
            (0.0, 8.0),
        ]
        boundary = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
        
        tribs = compute_voronoi_tributaries(points; floor_boundary=boundary)
        
        @test length(tribs) == 4
        
        # Total area should equal boundary area (10 × 8 = 80 m²)
        total_area = sum(t.area for t in tribs)
        println("Total Voronoi area: $total_area m²")
        @test total_area ≈ 80.0 rtol=0.01
        
        # Each corner gets 1/4 = 20 m²
        areas = [t.area for t in tribs]
        println("Areas: $areas")
        @test all(isapprox(a, 20.0; atol=0.1) for a in areas)
    end
    
    @testset "Voronoi with interior point (full Voronoi)" begin
        # 4 corners + 1 interior - triggers full Voronoi path
        points = [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 8.0),
            (0.0, 8.0),
            (5.0, 4.0),  # Interior column
        ]
        boundary = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
        
        tribs = compute_voronoi_tributaries(points; floor_boundary=boundary)
        
        @test length(tribs) == 5
        
        # Total should still equal boundary area
        total_area = sum(t.area for t in tribs)
        println("Total area with interior: $total_area m²")
        @test total_area ≈ 80.0 rtol=0.05
        
        # Interior column should have larger area than corners
        interior_area = tribs[5].area
        corner_areas = [tribs[i].area for i in 1:4]
        println("Interior area: $interior_area m²")
        println("Corner areas: $corner_areas")
        @test interior_area > maximum(corner_areas)
    end
    
    @testset "VertexTributary struct" begin
        trib = Asap.VertexTributary(
            1, 
            [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)],
            20.0,
            :corner
        )
        
        @test trib.vertex_idx == 1
        @test trib.area == 20.0
        @test length(trib.polygon) == 4
        @test trib.position == :corner
    end
    
    @testset "Single vertex case" begin
        points = [(5.0, 4.0)]
        boundary = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
        
        tribs = compute_voronoi_tributaries(points; floor_boundary=boundary)
        
        @test length(tribs) == 1
        @test tribs[1].area ≈ 80.0 rtol=0.01  # Single column gets entire area
    end
    
    @testset "Irregular polygon (trapezoid)" begin
        # Trapezoid: wide at bottom (0-10), narrow at top (2-8)
        # Voronoi partitions based on distance to generators, not edge lengths
        points = [
            (0.0, 0.0),   # Bottom-left
            (10.0, 0.0),  # Bottom-right
            (8.0, 6.0),   # Top-right
            (2.0, 6.0),   # Top-left
        ]
        boundary = points
        
        tribs = compute_voronoi_tributaries(points; floor_boundary=boundary)
        
        @test length(tribs) == 4
        
        # Total area should match trapezoid: (10 + 6) * 6 / 2 = 48 m²
        total_area = sum(t.area for t in tribs)
        expected_area = (10.0 + 6.0) * 6.0 / 2.0  # Trapezoid formula
        println("Trapezoid total: $total_area m², expected: $expected_area m²")
        @test total_area ≈ expected_area rtol=0.05
        
        # All areas should be positive and reasonable
        areas = [t.area for t in tribs]
        println("Trapezoid areas: $areas")
        @test all(a -> a > 0, areas)
        @test all(a -> a < expected_area, areas)  # No single vertex gets entire area
        
        # Areas should NOT be equal (unlike rectangle) - Voronoi respects geometry
        @test !all(isapprox(a, expected_area/4; atol=0.5) for a in areas)
    end
    
    @testset "Concave polygon (L-shape)" begin
        # L-shaped polygon with 6 corners
        #  ┌───┐
        #  │ 1 │ 2
        #  │   └───┐
        #  │ 6   5 │ 3
        #  └───────┘
        #    4
        points = [
            (0.0, 8.0),   # 1: top-left
            (4.0, 8.0),   # 2: top-right of upper part
            (4.0, 4.0),   # 3: inner corner (concavity)
            (8.0, 4.0),   # 4: bottom-right of lower part
            (8.0, 0.0),   # 5: bottom-right
            (0.0, 0.0),   # 6: bottom-left
        ]
        boundary = points
        
        tribs = compute_voronoi_tributaries(points; floor_boundary=boundary)
        
        @test length(tribs) == 6
        
        # L-shape area: 4×8 + 4×4 = 32 + 16 = 48 m² (or 8×8 - 4×4 = 48)
        # Actually: upper part 4×4 + lower part 8×4 = 16 + 32 = 48 m²
        total_area = sum(t.area for t in tribs)
        expected_area = 4.0 * 4.0 + 8.0 * 4.0  # Upper (4×4) + Lower (8×4)
        println("L-shape total: $total_area m², expected: $expected_area m²")
        @test total_area ≈ expected_area rtol=0.1
        
        # All areas should be positive
        areas = [t.area for t in tribs]
        println("L-shape areas: $areas")
        @test all(a -> a > 0, areas)
        
        # The inner corner (point 3) should have a smaller area 
        # since its Voronoi cell gets clipped by the concavity
        inner_corner_area = tribs[3].area
        outer_corner_areas = [tribs[i].area for i in [1, 5, 6]]
        println("Inner corner area: $inner_corner_area")
        println("Outer corner areas: $outer_corner_areas")
    end

    # -------------------------------------------------------------------------
    # Conservation: Σ tributary areas = floor area for any floor and column set.
    # Tolerance |Σ − A| ≤ 1e-12·A: each half-plane clip or piece cut rounds an
    # intersection point by ~eps·extent, so area round-off is ~(cuts)·eps·A ≪
    # 1e-12·A here.
    #
    # The tributary is geodesic: the floor points whose shortest path *inside
    # the floor* leads to that column. The reference below computes that
    # distance independently of the implementation: a sightline p–q is inside
    # the floor when it crosses no edge properly and 199 points along it are
    # inside or on the floor; columns reach the reflex vertices by Dijkstra
    # over sightlines; d(c, x) = min over c itself and the reflex vertices seen
    # from x of (geodesic distance to it + straight leg to x).
    # -------------------------------------------------------------------------
    conserve_rtol = 1e-12
    perimeter_of(P) = sum(k -> hypot(P[mod1(k + 1, length(P))][1] - P[k][1],
                                     P[mod1(k + 1, length(P))][2] - P[k][2]), eachindex(P))
    # `polygon` vs `area` (VertexTributary): merging joins vertices closer
    # than tol = 1e-9·extent, each moving at most tol, so the loop lies within
    # tol of the pieces and its area differs from `area` by at most
    # tol × perimeter (plus round-off).
    polygon_matches_area(t, floor) =
        abs(t.area - area_of(t.polygon)) <= 1e-9 * extent_of(floor) * perimeter_of(t.polygon) + 1e-12 * t.area
    area_of(poly) = abs(Asap._polygon_area(poly))
    extent_of(F) = max(maximum(first, F) - minimum(first, F), maximum(last, F) - minimum(last, F))
    function sight(p, q, F)
        m = length(F); L = extent_of(F)
        orient(a, b, c) = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
        for k in 1:m
            a, b = F[k], F[mod1(k + 1, m)]
            o = (orient(p, q, a), orient(p, q, b), orient(a, b, p), orient(a, b, q))
            minimum(abs, o) > 1e-12 * L^2 && o[1] * o[2] < 0 && o[3] * o[4] < 0 && return false
        end
        return all(1:199) do k
            x = (p[1] + k / 200 * (q[1] - p[1]), p[2] + k / 200 * (q[2] - p[2]))
            Asap._point_in_polygon(x, F) || Asap._on_polygon_boundary(x, F, 1e-9 * L)
        end
    end
    function geodesic_table(cols, floor)
        F = Asap._ensure_ccw(floor); m = length(F)
        turn(k) = (F[k][1] - F[mod1(k - 1, m)][1]) * (F[mod1(k + 1, m)][2] - F[k][2]) -
                  (F[k][2] - F[mod1(k - 1, m)][2]) * (F[mod1(k + 1, m)][1] - F[k][1])
        R = [F[k] for k in 1:m if turn(k) < 0]
        nr = length(R)
        vis = [i != j && sight(R[i], R[j], F) for i in 1:nr, j in 1:nr]
        D = zeros(length(cols), nr)
        for (ci, c) in enumerate(cols)
            dist = [sight(c, r, F) ? hypot(r[1] - c[1], r[2] - c[2]) : Inf for r in R]
            done = falses(nr)
            for _ in 1:nr
                i = argmin([done[j] ? Inf : dist[j] for j in 1:nr])
                (done[i] || !isfinite(dist[i])) && break
                done[i] = true
                for j in 1:nr
                    vis[i, j] && (dist[j] = min(dist[j], dist[i] + hypot(R[j][1] - R[i][1], R[j][2] - R[i][2])))
                end
            end
            D[ci, :] = dist
        end
        return (F, R, D)
    end
    function geodesic(tab, cols, x)
        F, R, D = tab
        seen = [sight(r, x, F) for r in R]
        return [min(sight(c, x, F) ? hypot(x[1] - c[1], x[2] - c[2]) : Inf,
                    minimum((D[ci, j] + hypot(x[1] - R[j][1], x[2] - R[j][2]) for j in eachindex(R) if seen[j]);
                            init = Inf))
                for (ci, c) in enumerate(cols)]
    end
    # Membership: n random floor points, each in the polygon of its geodesically
    # nearest column and no other. Points whose two smallest geodesic distances
    # differ by ≤ 2δ (δ = 1e-6·extent, the curved-boundary tolerance) may lie
    # within δ of a cell boundary and are skipped (|d_i − d_j| ≤ 2·distance to
    # the i|j boundary, as |∇(d_i − d_j)| ≤ 2).
    function geodesic_cell_holds(cols, floor, tribs, rng; n = 400)
        tab = geodesic_table(cols, floor); F = tab[1]
        δ = 1e-6 * extent_of(F)
        xs = first.(F); ys = last.(F)
        ok = true; k = 0
        while k < n
            pt = (minimum(xs) + rand(rng) * (maximum(xs) - minimum(xs)),
                  minimum(ys) + rand(rng) * (maximum(ys) - minimum(ys)))
            Asap._point_in_polygon(pt, F) || continue
            k += 1
            d = geodesic(tab, cols, pt)
            s = sort(d)
            length(s) > 1 && s[2] - s[1] <= 2δ && continue
            owners = [i for i in eachindex(tribs) if Asap._point_in_polygon(pt, tribs[i].polygon)]
            ok &= owners == [argmin(d)]
        end
        return ok
    end
    # Boundary tolerance: on every tributary edge that is not a floor edge,
    # at 5 points, the owner's geodesic distance and the nearest other column's
    # differ by at most 2δ (a point within δ of the true boundary satisfies
    # this). Returns the largest difference found.
    function boundary_gap(cols, floor, tribs)
        length(cols) == 1 && return 0.0
        tab = geodesic_table(cols, floor); F = tab[1]
        L = extent_of(F); worst = 0.0
        for (i, t) in enumerate(tribs), k in eachindex(t.polygon)
            p, q = t.polygon[k], t.polygon[mod1(k + 1, length(t.polygon))]
            Asap._on_polygon_boundary(((p[1] + q[1]) / 2, (p[2] + q[2]) / 2), F, 1e-9 * L) && continue
            for τ in (0.1, 0.3, 0.5, 0.7, 0.9)
                d = geodesic(tab, cols, (p[1] + τ * (q[1] - p[1]), p[2] + τ * (q[2] - p[2])))
                worst = max(worst, abs(d[i] - minimum(d[j] for j in eachindex(d) if j != i)))
            end
        end
        return worst
    end
    rect = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
    Lfloor = [(0.0, 0.0), (8.0, 0.0), (8.0, 4.0), (4.0, 4.0), (4.0, 8.0), (0.0, 8.0)]
    # Narrow-notch U: 10×10 square minus the notch x∈[4.5,5.5], y∈[1,10].
    Ufloor = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.5, 10.0), (5.5, 1.0),
              (4.5, 1.0), (4.5, 10.0), (0.0, 10.0)]
    # C floor: 12×10 with the opening x∈[4,12], y∈[3,7] on the right.
    Cfloor = [(0.0, 0.0), (12.0, 0.0), (12.0, 3.0), (4.0, 3.0), (4.0, 7.0), (12.0, 7.0),
              (12.0, 10.0), (0.0, 10.0)]
    rng_grid = Random.MersenneTwister(20261203)
    grid_floor = [(0.0, 0.0), (30.0, 0.0), (30.0, 12.0), (18.0, 12.0), (18.0, 24.0), (0.0, 24.0)]
    grid_cols = NTuple{2,Float64}[]
    for x in 1.5:3.0:28.5, y in 1.5:3.0:22.5
        p = (x + 2 * (rand(rng_grid) - 0.5), y + 2 * (rand(rng_grid) - 0.5))
        (Asap._point_in_polygon(p, grid_floor) && rand(rng_grid) < 0.7) && push!(grid_cols, p)
    end
    # Seeded random simple non-convex floors: star-shaped about (10,10) (angles
    # strictly increasing, so the loop is simple), smooth or spiky (alternating
    # outer/inner radii, every inner vertex reflex), with random interior
    # columns at least 0.5 m apart.
    rng_star = Random.MersenneTwister(20261204)
    function star_floor(rng, k, spiky)
        θ = [2π * (i - 1 + 0.15 + 0.7 * rand(rng)) / k for i in 1:k]
        r = [spiky ? (isodd(i) ? 7 + 3 * rand(rng) : 1.5 + 2 * rand(rng)) : 3 + 6 * rand(rng) for i in 1:k]
        return [(10 + r[i] * cos(θ[i]), 10 + r[i] * sin(θ[i])) for i in 1:k]
    end
    function random_columns(rng, F, n)
        xs = first.(F); ys = last.(F); cols = NTuple{2,Float64}[]
        while length(cols) < n
            p = (minimum(xs) + rand(rng) * (maximum(xs) - minimum(xs)),
                 minimum(ys) + rand(rng) * (maximum(ys) - minimum(ys)))
            Asap._point_in_polygon(p, F) && all(c -> hypot(c[1] - p[1], c[2] - p[2]) > 0.5, cols) &&
                push!(cols, p)
        end
        return cols
    end
    star_cases = map([(7, false, 3), (9, false, 5), (11, false, 8), (12, true, 3), (12, true, 6),
                      (14, true, 8), (16, true, 5)]) do (k, spiky, n)
        F = star_floor(rng_star, k, spiky)
        ("random $(spiky ? "spiky" : "star-shaped") floor, $k vertices, $n random columns",
         F, random_columns(rng_star, F, n))
    end
    # Notched floor where pieces cut separately placed one boundary point up
    # to 4e-8 m apart (two near-parallel fan rays meeting on the boundary):
    # the merged tributary of column 2 had a sub-tolerance zig-zag and was
    # refused as self-intersecting. Columns from the critic's repro.
    notch_floor = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (8.0, 8.0), (8.0, 3.0), (6.0, 3.0), (6.0, 8.0),
                   (2.0, 8.0), (2.0, 4.0), (0.0, 4.0)]
    notch_cols = [(9.80303913464111, 4.920194901269252), (4.455259530364257, 3.298451058164595),
                  (5.168257908690828, 7.3971654431286264), (9.441923848748807, 3.6761073309549577),
                  (3.12351495899448, 7.219399801933395)]
    conservation_cases = [
        ("5 columns inside the hull of a 10×8 floor (the 48/80 m² bug)", rect,
         [(1.0, 1.0), (9.0, 1.0), (9.0, 7.0), (1.0, 7.0), (5.0, 4.0)]),
        ("L-shaped floor, interior columns", Lfloor,
         [(2.0, 2.0), (6.0, 2.0), (2.0, 6.0), (3.5, 3.5)]),
        ("all-interior columns, clockwise floor", reverse(rect),
         [(2.0, 1.5), (7.0, 2.5), (8.5, 6.0), (3.0, 6.5), (5.0, 4.0)]),
        ("columns on the boundary (corners, edge midpoints, re-entrant corner)", Lfloor,
         [(0.0, 0.0), (4.0, 0.0), (8.0, 0.0), (8.0, 4.0), (4.0, 4.0), (4.0, 8.0),
          (0.0, 8.0), (0.0, 4.0)]),
        ("irregular L-shaped grid, seeded random subset ($(length(grid_cols)) columns)",
         grid_floor, grid_cols),
        ("U floor, columns in the left arm and the base", Ufloor, [(4.0, 9.5), (5.0, 0.5)]),
        ("collinear row of 3 columns", rect, [(2.0, 4.0), (5.0, 4.0), (8.0, 4.0)]),
        ("single column (whole floor)", Lfloor, [(1.0, 1.0)]),
        ("L floor, one column per arm (off-diagonal)", Lfloor, [(7.0, 1.0), (1.5, 6.5)]),
        ("L floor, one column per arm, one at the far tip", Lfloor, [(6.5, 2.5), (3.0, 7.5)]),
        ("C floor, one column in each arm and one in the back", Cfloor,
         [(10.0, 1.5), (10.0, 8.5), (1.5, 5.0)]),
        ("C floor, both columns in the lower arm", Cfloor, [(11.0, 1.0), (2.0, 2.0)]),
        ("U floor, one column per arm and one in the base", Ufloor,
         [(2.0, 8.0), (8.0, 7.0), (5.0, 0.4)]),
        ("L floor, three columns with straight cells", Lfloor, [(2.0, 2.0), (6.0, 2.0), (2.0, 6.0)]),
        ("L floor, 2 m grid of columns (square cells)", Lfloor,
         [(x, y) for y in 1.0:2.0:7.0 for x in 1.0:2.0:7.0 if x < 4 || y < 4]),
        star_cases...,
        ("notched floor, 3 columns (sub-tolerance zig-zag regression)", notch_floor, notch_cols[[1, 2, 4]]),
        ("notched floor, 5 columns (sub-tolerance zig-zag regression)", notch_floor, notch_cols),
        ("notched floor, 5 columns, one moved (sub-tolerance zig-zag regression)", notch_floor,
         [notch_cols[1], (4.455, 3.298), notch_cols[3:5]...]),
        ("L floor, near-collinear row (genuine 3e-9 m edge at the re-entrant corner)", Lfloor,
         [(1.0, 1.0), (3.0, 1.0 + 1e-9), (5.0, 1.0 - 1e-9), (7.0, 1.0)]),
    ]
    @testset "Conservation, membership, simple loops: $name" for (name, floor, cols) in conservation_cases
        tribs = compute_voronoi_tributaries(cols; floor_boundary = floor)
        A = area_of(floor)
        Σ = sum(t.area for t in tribs)
        gap = boundary_gap(cols, floor, tribs)
        δ = 1e-6 * extent_of(floor)
        println("conservation | $name | Σ − A = $(Σ - A) | boundary gap / 2δ = $(gap / (2δ)) | " *
                "vertices $(sum(t -> length(t.polygon), tribs))")
        @test length(tribs) == length(cols)
        @test abs(Σ - A) <= conserve_rtol * A
        @test all(t -> polygon_matches_area(t, floor), tribs)
        # one simple loop each, containing its column
        @test all(t -> (Asap._check_polygon(t.polygon, "tributary"); true), tribs)
        @test all(i -> Asap._point_in_polygon(cols[i], tribs[i].polygon) ||
                       Asap._on_polygon_boundary(cols[i], tribs[i].polygon, 1e-9 * extent_of(floor)),
                  eachindex(cols))
        @test geodesic_cell_holds(cols, floor, tribs, Random.MersenneTwister(7))
        @test gap <= 2δ
    end

    # The pre-geodesic algorithm, verbatim: the floor clipped by the straight
    # bisectors of every other column (nearest first, stopping at 2R), with the
    # pre-geodesic half-plane clip `_clip_halfplane_closer` copied here.
    function clip_closer(poly, p, q)
        mx, my = (p[1] + q[1]) / 2, (p[2] + q[2]) / 2
        dx, dy = q[1] - p[1], q[2] - p[2]
        s(x) = (x[1] - mx) * dx + (x[2] - my) * dy
        out = NTuple{2,Float64}[]
        m = length(poly)
        for k in 1:m
            a, b = poly[k], poly[mod1(k + 1, m)]
            sa, sb = s(a), s(b)
            sa <= 0 && push!(out, a)
            if (sa <= 0) != (sb <= 0)
                t = sa / (sa - sb)
                push!(out, (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])))
            end
        end
        return out
    end
    function straight_reference(cols, floor)
        o = (minimum(first, floor), minimum(last, floor))
        F = Asap._ensure_ccw(Asap._check_polygon([(v[1] - o[1], v[2] - o[2]) for v in floor], "floor"))
        C = [(c[1] - o[1], c[2] - o[2]) for c in cols]
        tol = 1e-9 * Asap._coordinate_extent(F)
        return map(eachindex(C)) do i
            pᵢ = C[i]
            dist(q) = hypot(q[1] - pᵢ[1], q[2] - pᵢ[2])
            others = sort!([j for j in eachindex(C) if j != i]; by = j -> dist(C[j]))
            cell = F
            for j in others
                isempty(cell) && break
                dist(C[j]) >= 2 * maximum(dist, cell) && break
                cell = clip_closer(cell, pᵢ, C[j])
            end
            ([(v[1] + o[1], v[2] + o[2]) for v in Asap._drop_repeated_vertices(cell, tol)],
             abs(Asap._polygon_area(cell)))
        end
    end
    @testset "Convex floors: identical to the straight-line cells" begin
        rng_cvx = Random.MersenneTwister(11)
        big = [(0.0, 0.0), (36.0, 0.0), (36.0, 24.0), (0.0, 24.0)]
        big_cols = [(x + rand(rng_cvx) - 0.5, y + rand(rng_cvx) - 0.5) for x in 2.0:4.0:34.0 for y in 2.0:4.0:22.0]
        cases = [(rect, [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]),
                 (rect, [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0), (5.0, 4.0)]),
                 (rect, [(5.0, 4.0)]),
                 ([(0.0, 0.0), (10.0, 0.0), (8.0, 6.0), (2.0, 6.0)],
                  [(0.0, 0.0), (10.0, 0.0), (8.0, 6.0), (2.0, 6.0)]),
                 (rect, [(2.5, 4.0), (7.5, 4.0)]),
                 (rect, [(x, y) for y in (0.0, 4.0, 8.0) for x in (0.0, 5.0, 10.0)]),
                 ([(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)], [(5.0, 0.0), (5.0, 6.0)]),
                 ([(0.0, 0.0), (0.8, 0.0), (0.8, 0.8), (0.0, 0.8)], [(0.2, 0.2), (0.6, 0.6)]),
                 (big, big_cols),
                 [(floor, cols) for (_, floor, cols) in conservation_cases
                  if isempty(Asap._reflex_vertex_indices(Asap._ensure_ccw(floor), 0.0))]...]
        @test length(cases) == 12
        for (floor, cols) in cases
            t = compute_voronoi_tributaries(cols; floor_boundary = floor)
            ref = straight_reference(cols, floor)
            @test [x.polygon for x in t] == first.(ref)
            @test [x.area for x in t] == last.(ref)
        end
    end
    @testset "Concave floors: cells with no bent path keep their straight-line cell" begin
        # If a column's straight-line cell C (floor ∩ its Voronoi region) is
        # convex, every point of C is seen from the column, so its geodesic
        # distance is the straight one while every other column's is at least
        # the straight one: C lies in the geodesic tributary (area ≥). When
        # this holds for every column the areas sum to the floor on both
        # sides, so every tributary equals its straight-line cell.
        for (name, floor, cols) in conservation_cases
            isempty(Asap._reflex_vertex_indices(Asap._ensure_ccw(floor), 0.0)) && continue
            t = compute_voronoi_tributaries(cols; floor_boundary = floor)
            ref = straight_reference(cols, floor)
            convex = [Asap.is_convex_polygon(r[1]) for r in ref]
            A = area_of(floor)
            @test all(i -> !convex[i] || t[i].area >= ref[i][2] - 1e-12 * A, eachindex(cols))
            if all(convex)
                println("straight cells kept | $name")
                @test [x.area for x in t] ≈ last.(ref) rtol = 1e-12
                L = extent_of(floor)
                on(P, Q) = all(p -> Asap._on_polygon_boundary(p, Q, 1e-9 * L), P)
                @test all(i -> on(t[i].polygon, ref[i][1]) && on(ref[i][1], t[i].polygon), eachindex(cols))
            end
        end
    end

    @testset "Hand-checked cell areas" begin
        # Two columns at (2.5,4) and (7.5,4) on the 10×8 floor: the bisector is
        # x = 5, so each column gets a 5 m × 8 m strip = 40 m².
        t = compute_voronoi_tributaries([(2.5, 4.0), (7.5, 4.0)]; floor_boundary = rect)
        @test [x.area for x in t] ≈ [40.0, 40.0] rtol = 1e-14

        # Five columns (1,1),(9,1),(9,7),(1,7),(5,4) on the 10×8 floor. Bisector
        # of (1,1)–(5,4): midpoint (3,2.5), normal (4,3): 4x + 3y = 19.5, which
        # meets y = 0 at x = 4.875 and y = 4 at x = 1.875; the (1,1)–(9,1)
        # bisector is x = 5 and the (1,1)–(1,7) bisector is y = 4. By symmetry
        # the centre cell is the hexagon (4.875,0),(5.125,0),(8.125,4),
        # (5.125,8),(4.875,8),(1.875,4): two trapezoids of height 4 with
        # parallel sides 0.25 and 6.25 → 2·(0.25+6.25)/2·4 = 26 m². Each corner
        # column gets (80 − 26)/4 = 13.5 m². (Before the fix: 24 and 6 m².)
        t = compute_voronoi_tributaries([(1.0, 1.0), (9.0, 1.0), (9.0, 7.0), (1.0, 7.0), (5.0, 4.0)];
                                        floor_boundary = rect)
        @test [x.area for x in t] ≈ [13.5, 13.5, 13.5, 13.5, 26.0] rtol = 1e-14

        # U floor (area 100 − 1·9 = 91 m²), columns A = (4,9.5) in the left arm
        # and B = (5,0.5) in the base. The tributary is geodesic (shortest path
        # inside the slab), so this replaces the straight-line values 44.5 and
        # 46.5 m², which gave A 20.875 m² of the right arm across the notch.
        #   Base (y ≤ 1): every path from A first drops 8.5 m to y = 1, while
        #   B is within 5.03 m of every base point → all B.
        #   Right arm: A's path must round both notch corners, ≥ |A − (4.5,1)|
        #   + 1 = 9.51 m before entering it; B reaches (5.5,1) in 0.71 m and
        #   sees or rounds that corner → all B.
        #   Left arm (x ≤ 4.5, y ≥ 1): B sees the points below its sightline
        #   past C = (4.5,1), y ≤ 5.5 − x; there both paths are straight and
        #   the boundary is the straight bisector y = 5 + (x − 4.5)/9, which
        #   stays in B's view for x ≤ 0.9 (meeting the sightline at (0.9,4.6)).
        #   For x ≥ 0.9 B's path bends at C, d_B = √0.5 + |P − C|, and the
        #   boundary is the hyperbola branch |P − A| − |P − C| = √0.5 (it meets
        #   the notch wall x = 4.5 at y = 4.910, below the straight 5.0).
        # A = ∫₀^0.9 (10 − y_s) dx + ∫_0.9^4.5 (10 − y_h(x)) dx with y_h from
        # squaring twice (a quadratic in y), integrated below by Simpson's rule
        # (2^16 intervals, converged to 1e-13): A = 23.724697761720…, B = 91 − A.
        # The code's polyline has its vertices on the hyperbola and chords in
        # between, inside B's (convex) side, so A comes out slightly larger.
        # The refinement checks each chord against δ/2 at five sample points
        # (δ = 1e-6 × 10 m; a sampled check, not a proven bound), so the
        # expected excess is below about δ × arc length (arc < 4 m), which is
        # the limit asserted here.
        t = compute_voronoi_tributaries([(4.0, 9.5), (5.0, 0.5)]; floor_boundary = Ufloor)
        Ac = (4.0, 9.5); Cc = (4.5, 1.0); s = sqrt(0.5)
        function y_h(x)
            L0 = (Ac[1]^2 + Ac[2]^2) - (Cc[1]^2 + Cc[2]^2) - 2x * (Ac[1] - Cc[1]) - s^2
            L1 = -2 * (Ac[2] - Cc[2])      # |P−A|² − |P−C|² − s² = L0 + L1·y = 2s|P − C|
            qa = L1^2 - 4s^2; qb = 2L0 * L1 + 8s^2 * Cc[2]; qc = L0^2 - 4s^2 * ((x - Cc[1])^2 + Cc[2]^2)
            return only(filter(y -> L0 + L1 * y >= 0 && 1 <= y <= 10,
                               [(-qb + sg * sqrt(qb^2 - 4qa * qc)) / (2qa) for sg in (1, -1)]))
        end
        simpson(f, a, b, N) = (h = (b - a) / N;
            h / 3 * (f(a) + f(b) + 4 * sum(f(a + (2k - 1) * h) for k in 1:(N ÷ 2)) +
                     2 * sum(f(a + 2k * h) for k in 1:(N ÷ 2 - 1))))
        @test y_h(0.9) ≈ 4.6 rtol = 1e-12
        A_exact = simpson(x -> 10 - (5 + (x - 4.5) / 9), 0.0, 0.9, 2^12) + simpson(x -> 10 - y_h(x), 0.9, 4.5, 2^16)
        @test A_exact ≈ 23.7246977617208 rtol = 1e-13
        println("U floor: A = $(t[1].area) (exact $A_exact, excess $(t[1].area - A_exact)), B = $(t[2].area)")
        @test 0 <= t[1].area - A_exact <= 1e-5 * 4
        @test t[1].area + t[2].area ≈ 91 rtol = 1e-14
    end

    @testset "Bad columns raise ArgumentError naming the column" begin
        msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError: $e" end
        # (6,6) is in the L's missing quadrant: no slab reaches it.
        cols = [(2.0, 2.0), (6.0, 2.0), (6.0, 6.0)]
        @test occursin("column 3", msg(() -> compute_voronoi_tributaries(cols; floor_boundary = Lfloor)))
        cols = [(2.0, 2.0), (12.0, 4.0)]
        @test occursin("column 2", msg(() -> compute_voronoi_tributaries(cols; floor_boundary = rect)))
        cols = [(2.0, 2.0), (5.0, 4.0), (8.0, 6.0), (5.0, 4.0)]
        @test occursin("columns 2 and 4", msg(() -> compute_voronoi_tributaries(cols; floor_boundary = rect)))
        cols = [(2.0, 2.0), (NaN, 4.0)]
        @test occursin("column 2", msg(() -> compute_voronoi_tributaries(cols; floor_boundary = rect)))
    end

    @testset "Self-intersecting floor boundary raises" begin
        cols = [(2.0, 2.0), (3.0, 3.0)]
        # Bow-tie quad: edges 1 and 3 cross; lopsided, so its signed shoelace
        # sum is non-zero and the zero-area check alone would not catch it.
        bowtie = [(0.0, 0.0), (10.0, 8.0), (10.0, 0.0), (0.0, 6.0)]
        # Figure-8: two lobes traversed in opposite senses; the connecting
        # edges 2 ((4,0)→(8,14)) and 5 ((14,8)→(0,4)) cross at (5.6,5.6); the
        # lobes differ in size, so the signed shoelace sum is non-zero.
        fig8 = [(0.0, 0.0), (4.0, 0.0), (8.0, 14.0), (14.0, 14.0), (14.0, 8.0), (0.0, 4.0)]
        # Folded edge: (10,0) → (4,0) runs back over (0,0) → (10,0).
        fold = [(0.0, 0.0), (10.0, 0.0), (4.0, 0.0), (4.0, 8.0)]
        # Two squares touching at one vertex (4,4).
        touch = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (8.0, 4.0), (8.0, 8.0),
                 (4.0, 8.0), (4.0, 4.0), (0.0, 4.0)]
        for (name, floor) in (("bow-tie", bowtie), ("figure-8", fig8), ("fold", fold), ("touch", touch))
            @test abs(Asap._polygon_area(floor)) > 0   # passes the zero-area check
            err = try compute_voronoi_tributaries(cols; floor_boundary = floor); nothing catch e; e end
            @test err isa ArgumentError &&
                  occursin("floor boundary is self-intersecting", err.msg)
        end
        # Valid non-convex floors, and a closed loop (first vertex repeated), pass.
        for floor in (Lfloor, Ufloor, [rect; [rect[1]]])
            @test sum(t.area for t in compute_voronoi_tributaries([(2.0, 2.0), (3.0, 3.0)];
                       floor_boundary = floor)) ≈ abs(Asap._polygon_area(floor)) rtol = 1e-12
        end
    end

    @testset "Meshes floor boundary: single ring accepted, holes refused" begin
        M = Meshes
        P = isdefined(M, :Pgon) ? M.Pgon : M.PolyArea
        mpts(v) = [M.Point(p...) for p in v]
        cols = [(1.0, 1.0), (9.0, 1.0), (9.0, 7.0), (1.0, 7.0), (5.0, 4.0)]
        ref = [t.area for t in compute_voronoi_tributaries(cols; floor_boundary = rect)]
        for g in (M.Ngon(mpts(rect)...), P(mpts(rect)), M.Ring(mpts(rect)))
            t = compute_voronoi_tributaries(cols; floor_boundary = g)
            @test [x.area for x in t] == ref
        end
        # 10×10 square with a 2×2 hole (true area 96). Before: the rings were
        # merged into one loop and accepted with Σ = 72 or 90.
        sq = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        hole_cw = [(4.0, 4.0), (4.0, 6.0), (6.0, 6.0), (6.0, 4.0)]
        for hole in (hole_cw, reverse(hole_cw), [(1.0, 1.0), (1.0, 3.0), (3.0, 3.0), (3.0, 1.0)])
            err = try compute_voronoi_tributaries([(8.0, 2.0), (8.0, 8.0)];
                                                  floor_boundary = P(mpts(sq), mpts(hole))); nothing
                  catch e; e end
            @test err isa ArgumentError && occursin("inner ring", err.msg)
        end
        err = try compute_voronoi_tributaries(cols; floor_boundary = M.Point(0.0, 0.0)); nothing
              catch e; e end
        @test err isa ArgumentError && occursin("not supported", err.msg)
    end

    @testset "Results do not depend on where the floor sits (offset 1e6 m)" begin
        # Everything is computed in a local frame at the floor's bounding-box
        # minimum with tolerances scaled by the floor's size. Shifting the
        # inputs by 1e6 m rounds each coordinate by up to ulp(1e6) ≈ 1.2e-10 m,
        # so straight-line areas agree to rtol 1e-8 (≈ perimeter·1.2e-10/area);
        # labels, acceptance and errors must be identical. Where a path bends
        # (a boundary reached around a re-entrant corner) the boundary is a
        # polyline refined until its check passes (the exact curve within δ/2
        # at five sample points per segment, δ = 1e-6·extent); the 1.2e-10 m
        # input change can tip one check and move a curved segment by up to
        # about δ, so each area may also differ by up to 2δ × the length of
        # its curved boundary and of the edges meeting it (whose ends move with
        # it). Straight boundaries are held to the 1e-8 rtol.
        off(v, d) = [(p[1] + d, p[2] + d) for p in v]
        result(cols, floor) = try
            t = compute_voronoi_tributaries(cols; floor_boundary = floor)
            ([x.area for x in t], [x.position for x in t], [x.polygon for x in t])
        catch e
            e isa ArgumentError || rethrow()
            :refused
        end
        # Per tributary: length of its edges off the floor boundary that are
        # curved (the owner or the nearest other column does not see the
        # edge's midpoint, so its path there bends), plus the edges sharing a
        # vertex with one.
        function bent_length(cols, floor, polys)
            tab = geodesic_table(cols, floor); F = tab[1]; L = extent_of(F)
            return map(eachindex(polys)) do i
                P = polys[i]; m = length(P)
                len(k) = hypot(P[mod1(k + 1, m)][1] - P[k][1], P[mod1(k + 1, m)][2] - P[k][2])
                bent = map(1:m) do k
                    x = ((P[k][1] + P[mod1(k + 1, m)][1]) / 2, (P[k][2] + P[mod1(k + 1, m)][2]) / 2)
                    Asap._on_polygon_boundary(x, F, 1e-9 * L) && return false
                    length(cols) == 1 && return !sight(cols[i], x, F)
                    d = geodesic(tab, cols, x)
                    j = argmin([j == i ? Inf : d[j] for j in eachindex(d)])
                    return !(sight(cols[i], x, F) && sight(cols[j], x, F))
                end
                sum((len(k) for k in 1:m if bent[k] || bent[mod1(k - 1, m)] || bent[mod1(k + 1, m)]); init = 0.0)
            end
        end
        function same(a, b, cols, floor)
            a === :refused && return b === :refused
            (b === :refused || a[2] != b[2]) && return false
            δ = 1e-6 * extent_of(floor)
            bl = bent_length(cols, floor, a[3])
            return all(i -> abs(a[1][i] - b[1][i]) <= 1e-8 * a[1][i] + 2δ * bl[i], eachindex(a[1]))
        end
        tiny = [(0.0, 0.0), (0.8, 0.0), (0.8, 0.8), (0.0, 0.8)]
        # 1 mm slot cut into a 10×10 floor down to y = 1.
        slot = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.0005, 10.0), (5.0005, 1.0),
                (4.9995, 1.0), (4.9995, 10.0), (0.0, 10.0)]
        cases = [[(floor, cols) for (_, floor, cols) in conservation_cases];
                 [(rect, [(x, y) for y in (0.0, 4.0, 8.0) for x in (0.0, 5.0, 10.0)]),
                  (Lfloor, [(4.0, 4.0), (2.0, 2.0), (4.0, 0.0), (0.0, 0.0)]),
                  (tiny, [(0.2, 0.2), (0.6, 0.6)]),
                  (slot, [(2.0, 5.0), (8.0, 5.0)]),
                  (rect, [(2.0, 4.0), (10.0005, 4.0)])]]   # 0.5 mm outside
        for (floor, cols) in cases
            r0 = result(cols, floor)
            r6 = result(off(cols, 1e6), off(floor, 1e6))
            @test same(r0, r6, cols, floor)
            r0 === :refused || r6 === :refused || isapprox(r0[1], r6[1]; rtol = 1e-8) ||
                println("offset 1e6 m | $(length(cols)) columns | within the bent-boundary allowance, " *
                        "largest relative area change $(maximum(abs.(r0[1] .- r6[1]) ./ r0[1]))")
        end
        # The three cases the old absolute-coordinate tolerances got wrong:
        @test result(off([(0.2, 0.2), (0.6, 0.6)], 1e6), off(tiny, 1e6)) !== :refused
        @test sum(result(off([(0.2, 0.2), (0.6, 0.6)], 1e6), off(tiny, 1e6))[1]) ≈ 0.64 rtol = 1e-8
        @test result(off([(2.0, 5.0), (8.0, 5.0)], 1e6), off(slot, 1e6)) !== :refused
        @test result(off([(2.0, 4.0), (10.0005, 4.0)], 1e6), off(rect, 1e6)) === :refused
        # Polygons come back in the original coordinates.
        t = compute_voronoi_tributaries(off([(2.5, 4.0), (7.5, 4.0)], 1e6); floor_boundary = off(rect, 1e6))
        @test all(p -> 1e6 - 1e-6 <= p[1] <= 1e6 + 10 + 1e-6, t[1].polygon)
    end

    @testset "Merged loops: sub-tolerance vertices joined, round-off collinear vertices dropped" begin
        # Columns 2 and 3 sit 1e-9 m off the row, so column 2's bisector meets
        # the floor edge y = 4 at x = 4.000000003, 3e-9 m (< tol = 8e-9 m)
        # from the re-entrant corner (4,4). The merge joins the two, so the
        # loop's area is off `area` by 3.75e-10 relative, inside the stated
        # bound tol × perimeter; `area` itself stays the exact piece sum.
        cols = [(1.0, 1.0), (3.0, 1.0 + 1e-9), (5.0, 1.0 - 1e-9), (7.0, 1.0)]
        t = compute_voronoi_tributaries(cols; floor_boundary = Lfloor)
        @test all(x -> polygon_matches_area(x, Lfloor), t)
        @test abs(sum(x.area for x in t) - 48) <= conserve_rtol * 48
        # Column 1's cell is a quadrilateral; the pieces' cut points on its
        # straight bisector are round-off collinear and dropped.
        @test length(t[1].polygon) == 4
        # Forward collinear vertices go; an exact fold-back spike stays, so
        # `_check_polygon` still refuses it.
        @test Asap._drop_collinear_vertices([(0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)], 1e-14) ==
              [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        spike = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (0.0, 1.0), (0.0, 3.0)]
        @test Asap._drop_collinear_vertices(spike, 1e-14) == spike
        @test_throws ArgumentError Asap._check_polygon(Asap._drop_collinear_vertices(spike, 1e-14), "spike")
    end

    @testset "Refinement stays local: comb floor time and allocation budget" begin
        # Comb: base 0..11 × 0..2 with six 1 m teeth 8 m tall (10 reflex
        # corners). Fan rays from a re-entrant corner once cut every piece in
        # their angular range, so pieces multiplied across sources: these 10
        # columns took 8.8–10 s and 11–14 GiB (190 966 pieces). Rays now cut
        # only the sub-pieces where two columns still compete: 0.13 s and
        # 0.08 GiB when this test was written. The budget (3 s, 1 GiB) is
        # generous against machine load yet fails the old behaviour by an
        # order of magnitude.
        comb = [(0.0, 0.0), (11.0, 0.0)]
        for i in 6:-1:1
            x0 = 2.0 * (i - 1)
            push!(comb, (x0 + 1, 10.0), (x0, 10.0))
            i > 1 && push!(comb, (x0, 2.0), (x0 - 1, 2.0))
        end
        cols = [(10.538979963218887, 2.70533732919525), (6.576607553114606, 8.766095457195712),
                (10.733984808730495, 5.669714841623376), (4.554581046796274, 5.412595293364402),
                (6.364838193500564, 0.8123652431628048), (10.993586752904779, 1.284389627662157),
                (3.400062579550791, 1.7784844440503078), (6.122679155714916, 7.2755858501427735),
                (4.234146709151801, 9.629194669938347), (3.7663591400247745, 0.02006353651052395)]
        compute_voronoi_tributaries(cols; floor_boundary = comb)      # compile
        st = @timed compute_voronoi_tributaries(cols; floor_boundary = comb)
        tribs = st.value
        println("comb budget | $(round(st.time; digits = 3)) s | $(round(st.bytes / 2^30; digits = 3)) GiB | " *
                "vertices $(sum(t -> length(t.polygon), tribs))")
        @test st.time < 3.0
        @test st.bytes < 2^30
        @test abs(sum(t.area for t in tribs) - area_of(comb)) <= conserve_rtol * area_of(comb)
        @test all(t -> (Asap._check_polygon(t.polygon, "tributary"); true), tribs)
    end

    @testset "Position labels come from the column's place on the floor" begin
        # 3×3 grid on the 10×8 rectangle: corners, edge midpoints, centre. The
        # old vertex-count rule called every cell here a rectangle → :corner.
        xs = (0.0, 5.0, 10.0); ys = (0.0, 4.0, 8.0)
        cols = [(x, y) for y in ys for x in xs]
        expected = [x in (0.0, 10.0) && y in (0.0, 8.0) ? :corner :
                    x in (0.0, 10.0) || y in (0.0, 8.0) ? :edge : :interior for (x, y) in cols]
        @test [t.position for t in compute_voronoi_tributaries(cols; floor_boundary = rect)] == expected
        # L floor: (4,4) is the re-entrant corner → :corner by definition;
        # (2,2) interior, (4,0) on the bottom edge, (0,0) a convex corner.
        cols = [(4.0, 4.0), (2.0, 2.0), (4.0, 0.0), (0.0, 0.0)]
        @test [t.position for t in compute_voronoi_tributaries(cols; floor_boundary = Lfloor)] ==
              [:corner, :interior, :edge, :corner]
        # A floor vertex where the boundary runs straight on is not a corner.
        rect_mid = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
        @test compute_voronoi_tributaries([(5.0, 0.0), (5.0, 6.0)]; floor_boundary = rect_mid)[1].position == :edge
        # A single interior column (old rule: its 4-vertex cell → :corner).
        @test compute_voronoi_tributaries([(5.0, 4.0)]; floor_boundary = rect)[1].position == :interior
    end

    @testset "No floor_boundary: the floor is the columns' convex hull" begin
        # Columns in non-hull input order with an interior column. The hull is
        # the 10×8 rectangle (80 m²). Before: the boundary was the input order
        # (0,0),(10,8),(10,0),(0,8),(5,4) — a self-crossing loop.
        cols = [(0.0, 0.0), (10.0, 8.0), (10.0, 0.0), (0.0, 8.0), (5.0, 4.0)]
        t = compute_voronoi_tributaries(cols)
        @test sum(x.area for x in t) ≈ 80.0 rtol = 1e-12
        @test [x.area for x in t] ≈
              [x.area for x in compute_voronoi_tributaries(cols; floor_boundary = rect)] rtol = 1e-12
        # Too few or collinear columns have no hull area: refused, not 0 m².
        for cols in ([(5.0, 4.0)], [(0.0, 0.0), (10.0, 0.0)], [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)])
            err = try compute_voronoi_tributaries(cols); nothing catch e; e end
            @test err isa ArgumentError && occursin("convex hull of the columns", err.msg)
        end
    end

    @testset "Degenerate floor boundary raises instead of zeroing tributaries" begin
        # Before: a boundary that Meshes could not use became `nothing`, and every
        # column then got (boundary area)/n with a warning — 0 m² for these
        # inputs, i.e. the whole floor load silently dropped.
        cols = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0), (5.0, 4.0)]
        bad = Dict(
            "two vertices" => [(0.0, 0.0), (10.0, 0.0)],
            "repeated vertex" => [(0.0, 0.0), (10.0, 0.0), (10.0, 0.0)],
            "collinear" => [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)],
            "NaN coordinate" => [(0.0, 0.0), (10.0, NaN), (10.0, 8.0), (0.0, 8.0)],
        )
        for (name, boundary) in bad
            err = try
                compute_voronoi_tributaries(cols; floor_boundary = boundary)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test err isa ArgumentError && occursin("floor boundary", err.msg)
        end
        # A valid boundary with the same columns partitions the whole area.
        ok = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
        @test sum(t.area for t in compute_voronoi_tributaries(cols; floor_boundary = ok)) ≈ 80.0 rtol = 1e-12
    end
end

println("\n✓ Voronoi tributary tests passed!")
