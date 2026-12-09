# =============================================================================
# Asap's core alone (A-7b): an environment with only Asap and Test, so neither Meshes
# nor Unitful can load. Every geometric entry point takes plain coordinates in m.
#
#   julia --project=test/core_only test/core_only/runtests.jl
# =============================================================================

using Test
using Asap

_loaded(name) = any(k -> k.name == name, keys(Base.loaded_modules))

@testset "Asap core without Meshes or Unitful" begin
    @testset "nothing of Meshes or Unitful is loaded" begin
        # this environment cannot provide them, and loading Asap did not load them
        manifest = read(joinpath(dirname(Base.active_project()), "Manifest.toml"), String)
        @test !occursin("[[deps.Meshes]]", manifest)
        @test !occursin("[[deps.Unitful]]", manifest)
        @test !_loaded("Meshes")
        @test !_loaded("Unitful")
        @test !_loaded("CoordRefSystems")
        @test Base.get_extension(Asap, :AsapMeshesExt) === nothing
        @test Base.get_extension(Asap, :AsapUnitfulExt) === nothing
        @test !isdefined(Asap, :Meshes)
    end

    @testset "plain-SI frame: cantilever tip load" begin
        # Euler-Bernoulli cantilever (shear areas default to Inf): δ = P L³ / (3 E I),
        # which the cubic beam element reproduces exactly. Ix = Iy, so either bending
        # axis gives the same δ.
        L, E, G, I, P = 2.0, 200e9, 77e9, 1.0e-5, 1.0e3
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([L, 0.0, 0.0], :free)
        el = Element(n1, n2, Section(1.0e-3, E, G, I, I, 2.0e-5, 7850.0))
        m = Model([n1, n2], [el], AbstractLoad[NodeForce(n2, [0.0, 0.0, -P])])
        solve!(m)
        @test n2.displacement[3] ≈ -P * L^3 / (3 * E * I) rtol = 1e-10
        @test n1.reaction[3] ≈ P rtol = 1e-12
    end

    sec = ShellSection(0.2, 30e9, 0.2; ρ = 2400.0)

    @testset "plain-coordinate shell mesh and solve" begin
        # Shell(points, triangles, ...): two triangles, pinned at z = 0, one free corner
        pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.5)]
        sh = Shell(pts, [(1, 2, 3), (1, 3, 4)], sec)
        @test [n.position for n in get_nodes(sh)] == pts
        @test [all(n.dof[1:3]) for n in get_nodes(sh)] == [false, false, false, true]

        # Shell(corners, ...): a 6 × 4 m slab pinned on its corners, uniform pressure,
        # with a stiffened patch from plain vertices. Vertical equilibrium: Σ Rz = q A.
        q = 5.0e3
        corners = (Node([0.0, 0.0, 0.0], :pinned), Node([6.0, 0.0, 0.0], :pinned),
                   Node([6.0, 4.0, 0.0], :pinned), Node([0.0, 4.0, 0.0], :pinned))
        stiff = ShellSection(0.4, 30e9, 0.2; ρ = 2400.0, name = :stiff)
        patch = ShellPatch([(2.75, 1.75), (3.25, 1.75), (3.25, 2.25), (2.75, 2.25)], stiff; id = :col)
        @test patch.center == (3.0, 2.0)
        slab = Shell(corners, sec; target_edge_length = 0.5, interior_patches = [patch])
        model = ShellModel(get_nodes(slab), slab, AbstractLoad[AreaLoad(slab, q)])
        solve!(model)
        Rz = sum(n.reaction[3] for n in get_nodes(slab))
        @test Rz ≈ q * 24.0 rtol = 1e-9
        @test any(s -> s.thickness == 0.4, slab)   # the patch section is used
    end

    @testset "ShellPatch centroid from plain vertices" begin
        stiff = ShellSection(0.4, 30e9, 0.2; ρ = 0.0)
        # trapezoid: rectangle 1 × 0.8 at (1.5, 1.4) plus a triangle of area 0.08 at
        # (6.2/3, 4.6/3); area 0.88, so the centroid is (4.096, 3.728) / 2.64
        trap = [(1.0, 1.0), (2.0, 1.0), (2.2, 1.8), (1.0, 1.8)]
        for v in (trap, reverse(trap))
            c = ShellPatch(v, stiff).center
            @test c[1] ≈ 4.096 / 2.64 rtol = 1e-14
            @test c[2] ≈ 3.728 / 2.64 rtol = 1e-14
        end
        @test_throws ArgumentError ShellPatch([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], stiff)   # zero area
        @test_throws ArgumentError ShellPatch([(0.0, 0.0), (1.0, 0.0)], stiff)
    end

    @testset "plain-coordinate tributary entry points" begin
        rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
        for t in (get_tributary_polygons(rect), get_tributary_polygons_isotropic(rect),
                  get_tributary_polygons(rect; axis = [1.0, 0.0]),
                  get_tributary_polygons_one_way(rect; axis = [0.0, 1.0]))
            @test sum(x.area for x in t) ≈ 24.0 rtol = 1e-12
        end
        # isotropic on a 6 × 4 rectangle: the short edges get triangles of height 2
        iso = get_tributary_polygons_isotropic(rect)
        @test iso[2].area ≈ 0.5 * 4.0 * 2.0 rtol = 1e-12
        @test iso[1].area ≈ (6.0 + 2.0) / 2 * 2.0 rtol = 1e-12
        # one-way along x: all load to the edges across x (edges 2 and 4)
        ow = get_tributary_polygons(rect; axis = [1.0, 0.0])
        @test ow[1].area ≈ 0.0 atol = 1e-12
        @test ow[2].area ≈ 12.0 rtol = 1e-12
        # a hole (plain tuples) is netted out
        hole = [(2.0, 1.0), (3.0, 1.0), (3.0, 2.0), (2.0, 2.0)]
        @test sum(x.area for x in get_tributary_polygons_isotropic(rect; holes = [hole])) ≈ 23.0 rtol = 1e-12
        # spans and convexity
        @test get_polygon_span(rect; axis = [1.0, 0.0]) ≈ 6.0 rtol = 1e-12
        @test get_polygon_span(rect; axis = [0.0, 1.0]) ≈ 4.0 rtol = 1e-12
        @test SpanInfo(rect; axis = (1.0, 0.0)).primary ≈ 6.0 rtol = 1e-12
        @test is_convex_polygon(rect)
        @test !is_convex_polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)])
        # Voronoi with a plain floor boundary: the cells tile the floor
        vt = compute_voronoi_tributaries([(1.0, 1.0), (5.0, 1.0), (3.0, 3.0)]; floor_boundary = rect)
        @test sum(t.area for t in vt) ≈ 24.0 rtol = 1e-12
        # a type the core does not read is refused, naming what to load
        err = try compute_voronoi_tributaries([(1.0, 1.0)]; floor_boundary = :not_a_loop); nothing catch e; e end
        @test err isa ArgumentError && occursin("AsapMeshesExt", err.msg)
        err = try get_tributary_polygons_isotropic(rect; holes = [[(; x = 2.0, y = 1.0)]]); nothing catch e; e end
        @test err isa ArgumentError && occursin("hole", err.msg)
    end

    @testset "AreaLoad to beams (tributary on plain pieces)" begin
        # a 6 × 4 slab on four edge beams: the beams carry q A in all
        q, H = 4.0e3, 3.0
        base = [Node([x, y, 0.0], :fixed) for (x, y) in ((0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0))]
        top = [Node([x, y, H], :free) for (x, y) in ((0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0))]
        mid = Node([3.0, 2.0, H], :free)
        s = Section(0.02, 200e9, 77e9, 2e-4, 2e-4, 1e-5, 7850.0)
        cols = [Element(base[i], top[i], s, :col) for i in 1:4]
        beams = [Element(top[i], top[mod1(i + 1, 4)], s, :beam) for i in 1:4]
        slab = [ShellTri3((top[i], top[mod1(i + 1, 4)], mid), 0.2, 30e9, 0.2; id = :slab, ρ = 0.0) for i in 1:4]
        m = Model([base; top], [cols; beams], AbstractLoad[AreaLoad(slab, q; distribute_to = beams)])
        solve!(m)
        @test sum(n.reaction[3] for n in base) ≈ q * 24.0 rtol = 1e-9
    end
end
