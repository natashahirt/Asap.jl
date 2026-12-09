# =============================================================================
# AsapMeshesExt (A-7b): Meshes inputs are read into plain coordinates (m) once and the
# plain-coordinate core method is called. Every Meshes call here must give exactly the
# result of the plain call (fields compared with isequal), and lengths in other units
# must be read in m. The core without Meshes is tested in test/core_only.
# =============================================================================

using Test
using Asap
using Unitful
import Meshes

"""Every field of `a` and `b` isequal (recursing into Asap structs and vectors of them)."""
_same(a::Number, b::Number) = isequal(a, b)
_same(a::Union{Symbol, Nothing, Tuple, String}, b) = isequal(a, b)
_same(a::AbstractVector, b::AbstractVector) =
    length(a) == length(b) && all(_same(x, y) for (x, y) in zip(a, b))
_same(a::AbstractVector{<:Number}, b::AbstractVector{<:Number}) = isequal(a, b)
_same(a, b) = typeof(a) == typeof(b) &&
    all(f -> _same(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))

@testset "AsapMeshesExt" begin
    @test Base.get_extension(Asap, :AsapMeshesExt) !== nothing

    @testset "import Meshes alone activates the extension (fresh process)" begin
        # Here Unitful was loaded first. In a fresh process, `import Meshes` with no
        # Unitful loaded beforehand must also activate AsapMeshesExt (Meshes loads
        # Unitful, the extension's second trigger).
        code = """
            using Asap
            u0 = any(k -> k.name == "Unitful", keys(Base.loaded_modules))
            import Meshes
            print(u0, " ", Base.get_extension(Asap, :AsapMeshesExt) !== nothing)
            """
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
        @test readchomp(cmd) == "false true"
    end
    P = Meshes.Point
    Pgon = isdefined(Meshes, :Pgon) ? Meshes.Pgon : Meshes.PolyArea   # renamed in Meshes 0.60
    ft = 0.3048   # exact (NIST SP 811 App. B)

    # A concave floor (L shape), clockwise, so the caller-orientation path runs too
    Lxy = [(0.0, 0.0), (0.0, 4.0), (2.5, 4.0), (2.5, 2.0), (6.0, 2.0), (6.0, 0.0)]
    Lpt = [P(x, y) for (x, y) in Lxy]
    hole_xy = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.2), (0.5, 1.2)]
    hole_pt = [P(x, y) for (x, y) in hole_xy]

    @testset "loop reader" begin
        @test Asap._plain_loop(Lpt, "t") == Lxy
        @test Asap._plain_loop(Meshes.Ring(Lpt...), "t") == Lxy
        @test Asap._plain_loop(Pgon(Lpt...), "t") == Lxy
        # lengths in ft and mm are read in m
        @test Asap._plain_loop([P(x * u"ft", y * u"ft") for (x, y) in Lxy], "t") ==
              [(x * ft, y * ft) for (x, y) in Lxy]
        @test all(a[1] ≈ b[1] && a[2] ≈ b[2] for (a, b) in
                  zip(Asap._plain_loop([P(1000x * u"mm", 1000y * u"mm") for (x, y) in Lxy], "t"), Lxy))
        # a 3D point is read in plan (z dropped), as the core methods it replaces did
        @test Asap._plain_loop([P(x, y, 7.0) for (x, y) in Lxy], "t") == Lxy
        # a polygon with a hole is refused, naming the input
        holed = Pgon([Lpt, reverse(hole_pt)])
        err = try Asap._plain_loop(holed, "floor boundary"); nothing catch e; e end
        @test err isa ArgumentError && occursin("floor boundary", err.msg) && occursin("inner ring", err.msg)
    end

    @testset "tributary entry points: Meshes call = plain call" begin
        for kw in ((;), (; axis = [1.0, 0.0]), (; axis = [1.0, 0.0], weights = [1.0, 2.0, 1.0, 1.5, 1.0, 1.0]))
            @test _same(get_tributary_polygons(Lpt; kw...), get_tributary_polygons(Lxy; kw...))
        end
        @test _same(get_tributary_polygons_isotropic(Lpt), get_tributary_polygons_isotropic(Lxy))
        @test _same(get_tributary_polygons_one_way(Lpt; axis = [0.0, 1.0]),
                    get_tributary_polygons_one_way(Lxy; axis = [0.0, 1.0]))
        # holes as Meshes points or as tuples, with Meshes or plain vertices: all the same
        ref = get_tributary_polygons_isotropic(Lxy; holes = [hole_xy])
        @test _same(get_tributary_polygons_isotropic(Lpt; holes = [hole_pt]), ref)
        @test _same(get_tributary_polygons_isotropic(Lxy; holes = [hole_pt]), ref)
        ref1 = get_tributary_polygons_one_way(Lxy; axis = [1.0, 0.0], holes = [hole_xy])
        @test _same(get_tributary_polygons_one_way(Lpt; axis = [1.0, 0.0], holes = [hole_pt]), ref1)
        # spans and convexity
        @test _same(SpanInfo(Lpt; axis = (1.0, 0.0), holes = [hole_pt]),
                    SpanInfo(Lxy; axis = (1.0, 0.0), holes = [hole_xy]))
        @test get_polygon_span(Lpt; axis = [0.0, 1.0]) === get_polygon_span(Lxy; axis = [0.0, 1.0])
        @test is_convex_polygon(Lpt) === is_convex_polygon(Lxy) === false
        # the area in ft² is the area in m² of the same floor
        tf = get_tributary_polygons_isotropic([P(x / ft * u"ft", y / ft * u"ft") for (x, y) in Lxy])
        @test sum(t.area for t in tf) ≈ 2.5 * 4.0 + 3.5 * 2.0 rtol = 1e-12
    end

    @testset "Voronoi floor boundary: Ring and Polygon = tuples" begin
        cols = [(1.0, 1.0), (4.5, 1.0), (1.2, 3.0)]
        ref = compute_voronoi_tributaries(cols; floor_boundary = Lxy)
        @test _same(compute_voronoi_tributaries(cols; floor_boundary = Meshes.Ring(Lpt...)), ref)
        @test _same(compute_voronoi_tributaries(cols; floor_boundary = Pgon(Lpt...)), ref)
        @test_throws ArgumentError compute_voronoi_tributaries(cols;
            floor_boundary = Pgon([Lpt, reverse(hole_pt)]))
    end

    @testset "ShellPatch(::Ngon) = ShellPatch(vertices)" begin
        stiff = ShellSection(0.4, 30e9, 0.2; name = :stiff, ρ = 0.0)
        trap = [(1.0, 1.0), (2.0, 1.0), (2.2, 1.8), (1.0, 1.8)]
        p = ShellPatch(Meshes.Ngon([P(x * u"m", y * u"m") for (x, y) in trap]...), stiff; id = :ngon)
        q = ShellPatch(trap, stiff; id = :ngon)
        @test _same(p, q)
        @test p.vertices == trap
        # area centroid by hand: rectangle 1 × 0.8 at (1.5, 1.4) plus triangle
        # (2,1), (2.2,1.8), (2,1.8) of area 0.08 at (6.2/3, 4.6/3); total area 0.88
        @test p.center[1] ≈ 4.096 / 2.64 rtol = 1e-14
        @test p.center[2] ≈ 3.728 / 2.64 rtol = 1e-14
        # feet: vertices in m
        pf = ShellPatch(Meshes.Ngon([P(x * u"ft", y * u"ft") for (x, y) in trap]...), stiff)
        @test pf.vertices == [(x * ft, y * ft) for (x, y) in trap]
    end

    @testset "Shell(::SimpleMesh) = Shell(points, triangles)" begin
        sec = ShellSection(0.2, 30e9, 0.2; ρ = 2400.0)
        xyz = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1.0, 0.2), (1.5, 1.0, 0.1), (2.0, 0.0, 0.0)]
        tris = [(1, 2, 3), (2, 4, 3), (2, 5, 4)]
        mesh = Meshes.SimpleMesh([P(p...) for p in xyz], [Meshes.connect(t) for t in tris])
        for (supports, kw) in ((:xy_plane, (;)), ([1, 5], (; support_type = :fixed)),
                               (:none, (; id = :m)), (:yz_plane, (; tol = 0.6)))
            a = Shell(mesh, sec, supports; kw...)
            b = Shell(xyz, tris, sec, supports; kw...)
            @test [n.position for n in get_nodes(a)] == [n.position for n in get_nodes(b)]
            @test [n.dof for n in get_nodes(a)] == [n.dof for n in get_nodes(b)]
            @test [s.id for s in a] == [s.id for s in b]
        end
        # the default supports are those of the plain method (:xy_plane)
        @test [n.dof for n in get_nodes(Shell(mesh, sec))] == [n.dof for n in get_nodes(Shell(xyz, tris, sec))]
        # the same displacements after a solve (pins 1, 3, 5: not collinear; 1, 2, 5 lie on
        # y = 0, a hinge line the load turns the shell about, a mechanism, A-10)
        solved(sh) = (m = ShellModel(get_nodes(sh), sh, Asap.AbstractLoad[AreaLoad(sh, 5e3)]); solve!(m); m.u)
        @test solved(Shell(mesh, sec, [1, 3, 5])) == solved(Shell(xyz, tris, sec, [1, 3, 5]))
        # feet; a 2D mesh lies at z = 0
        mft = Meshes.SimpleMesh([P((p .* u"ft")...) for p in xyz], [Meshes.connect(t) for t in tris])
        @test [n.position for n in get_nodes(Shell(mft, sec, :none))] ==
              [(p[1] * ft, p[2] * ft, p[3] * ft) for p in xyz]
        m2 = Meshes.SimpleMesh([P(p[1], p[2]) for p in xyz], [Meshes.connect(t) for t in tris])
        @test [n.position for n in get_nodes(Shell(m2, sec, :none))] == [(p[1], p[2], 0.0) for p in xyz]
        # a quadrilateral element is refused, not cut to a triangle
        quad = Meshes.SimpleMesh([P(0.0, 0.0, 0.0), P(1.0, 0.0, 0.0), P(1.0, 1.0, 0.0), P(0.0, 1.0, 0.0)],
                                 [Meshes.connect((1, 2, 3, 4))])
        err = try Shell(quad, sec); nothing catch e; e end
        @test err isa ArgumentError && occursin("triangle", err.msg)
    end
end
