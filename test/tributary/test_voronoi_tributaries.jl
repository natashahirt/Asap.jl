# Test Voronoi vertex tributaries

using Asap: compute_voronoi_tributaries, VertexTributary
using Unitful
using Test
using Random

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
    # Tolerance |Σ − A| ≤ 1e-12·A: each half-plane clip rounds an intersection
    # point by ~eps·extent, so area round-off is ~(clips)·eps·A ≪ 1e-12·A here.
    # The cell test samples floor points and checks that the polygon of the
    # nearest column (and only that one) contains each point.
    # -------------------------------------------------------------------------
    conserve_rtol = 1e-12
    area_of(poly) = abs(Asap._polygon_area(poly))
    function nearest_cell_holds(cols, floor, tribs, rng; n = 400)
        xs = first.(floor); ys = last.(floor)
        ok = true; k = 0
        while k < n
            pt = (minimum(xs) + rand(rng) * (maximum(xs) - minimum(xs)),
                  minimum(ys) + rand(rng) * (maximum(ys) - minimum(ys)))
            Asap._point_in_polygon(pt, floor) || continue
            k += 1
            d = [hypot(pt[1] - c[1], pt[2] - c[2]) for c in cols]
            owners = [i for i in eachindex(tribs) if Asap._point_in_polygon(pt, tribs[i].polygon)]
            ok &= owners == [argmin(d)]
        end
        return ok
    end
    rect = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
    Lfloor = [(0.0, 0.0), (8.0, 0.0), (8.0, 4.0), (4.0, 4.0), (4.0, 8.0), (0.0, 8.0)]
    # Narrow-notch U: 10×10 square minus the notch x∈[4.5,5.5], y∈[1,10].
    Ufloor = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.5, 10.0), (5.5, 1.0),
              (4.5, 1.0), (4.5, 10.0), (0.0, 10.0)]
    rng_grid = Random.MersenneTwister(20261203)
    grid_floor = [(0.0, 0.0), (30.0, 0.0), (30.0, 12.0), (18.0, 12.0), (18.0, 24.0), (0.0, 24.0)]
    grid_cols = NTuple{2,Float64}[]
    for x in 1.5:3.0:28.5, y in 1.5:3.0:22.5
        p = (x + 2 * (rand(rng_grid) - 0.5), y + 2 * (rand(rng_grid) - 0.5))
        (Asap._point_in_polygon(p, grid_floor) && rand(rng_grid) < 0.7) && push!(grid_cols, p)
    end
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
        ("U floor, cell split in two by the notch", Ufloor, [(4.0, 9.5), (5.0, 0.5)]),
        ("collinear row of 3 columns", rect, [(2.0, 4.0), (5.0, 4.0), (8.0, 4.0)]),
        ("single column (whole floor)", Lfloor, [(1.0, 1.0)]),
    ]
    @testset "Conservation: $name" for (name, floor, cols) in conservation_cases
        tribs = compute_voronoi_tributaries(cols; floor_boundary = floor)
        A = area_of(floor)
        Σ = sum(t.area for t in tribs)
        println("conservation | $name | Σ = $Σ | A = $A | Σ − A = $(Σ - A)")
        @test length(tribs) == length(cols)
        @test abs(Σ - A) <= conserve_rtol * A
        @test all(t -> isapprox(t.area, area_of(t.polygon); rtol = 1e-12), filter(t -> t.area > 0, tribs))
        @test nearest_cell_holds(cols, Asap._ensure_ccw(floor), tribs, Random.MersenneTwister(7))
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

        # U floor (area 100 − 1·9 = 91 m²), columns (4,9.5) and (5,0.5).
        # Bisector: midpoint (4.5,5), normal (1,−9): the (4,9.5) cell is
        # y ≥ 5 + (x − 4.5)/9, which lies above the base (y ≤ 1) and crosses
        # the notch, so it meets the floor in two pieces:
        #   left arm  ∫₀^4.5 (5 − (x−4.5)/9) dx = 22.5 + 10.125/9 = 23.625
        #   right arm ∫_5.5^10 (5 − (x−4.5)/9) dx = 22.5 − (15.125 − 0.5)/9 = 20.875
        # → 44.5 m², and the (5,0.5) column gets 91 − 44.5 = 46.5 m².
        t = compute_voronoi_tributaries([(4.0, 9.5), (5.0, 0.5)]; floor_boundary = Ufloor)
        @test [x.area for x in t] ≈ [44.5, 46.5] rtol = 1e-13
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
        M = Asap.Meshes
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
        # so areas agree to rtol 1e-8 (≈ perimeter·1.2e-10/area); labels,
        # acceptance and errors must be identical.
        off(v, d) = [(p[1] + d, p[2] + d) for p in v]
        result(cols, floor) = try
            t = compute_voronoi_tributaries(cols; floor_boundary = floor)
            ([x.area for x in t], [x.position for x in t])
        catch e
            e isa ArgumentError || rethrow()
            :refused
        end
        same(a, b) = a === :refused ? b === :refused :
                     b !== :refused && a[2] == b[2] && isapprox(a[1], b[1]; rtol = 1e-8)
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
            @test same(r0, r6)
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
