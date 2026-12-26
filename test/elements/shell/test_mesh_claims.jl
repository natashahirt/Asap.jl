#=
Mesher claims (Asap production review, area D)
==============================================

Each testset proves one claim about every mesher (`Shell` structured and Ruppert
paths, uniform or graded, and `remesh_region`) on a common set of fixtures.
=#

using Test
using Asap
using Asap: remesh_region   # internal (0067: not exported)

const _MC_SEC = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
_mc_nodes(pts) = [Node([p[1], p[2], 0.0], :pinned) for p in pts]
_mc_twice_area(s) = (p = s.nodes[1].position; q = s.nodes[2].position; r = s.nodes[3].position;
                     (q[1] - p[1]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[1] - p[1]))

const _MC_RECT = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
const _MC_L = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (3.0, 2.0), (3.0, 4.0), (0.0, 4.0)]

# (name, outline, keywords): one fixture per mesher path.
_mc_fixtures() = [
    ("structured", _MC_RECT, (;)),
    ("uniform Ruppert", _MC_L, (;)),
    ("uniform Ruppert, lines", _MC_L,
     (interior_constrained_lines = [[(1.0, 1.0), (2.0, 3.0)], [(4.0, 0.5), (5.0, 1.5)]],)),
    ("uniform Ruppert, patches", _MC_RECT,
     (interior_patches = [ShellPatch(2.0, 2.0, 0.4, 0.4, _MC_SEC), ShellPatch(4.0, 2.0, 0.4, 0.4, _MC_SEC)],)),
    ("uniform Ruppert, hole", _MC_RECT, (holes = [[(2.0, 1.0), (4.0, 1.0), (4.0, 3.0), (2.0, 3.0)]],)),
    ("graded Ruppert, node", _MC_RECT,
     (refinement_edge_length = 0.2, interior_nodes = [Node([3.0, 2.0, 0.0], :free)])),
    ("graded Ruppert, patches", _MC_RECT,
     (interior_patches = [ShellPatch(2.0, 2.0, 0.4, 0.4, _MC_SEC), ShellPatch(4.0, 2.0, 0.4, 0.4, _MC_SEC)],
      refinement_edge_length = 0.15)),
]
_mc_shell(pts, kw) = Shell(_mc_nodes(pts), _MC_SEC; edge_support_type = :pinned, target_edge_length = 0.5, kw...)
# The outline cut at the mesh size h (remesh_region adds no point on its chain).
function _mc_chain(pts, h)
    out = NTuple{2, Float64}[]
    for i in eachindex(pts)
        a, b = pts[i], pts[mod1(i + 1, length(pts))]
        m = ceil(Int, hypot(b[1] - a[1], b[2] - a[2]) / h)
        append!(out, [(a[1] + k / m * (b[1] - a[1]), a[2] + k / m * (b[2] - a[2])) for k in 0:(m - 1)])
    end
    return out
end
_mc_remesh(pts; kw...) = (ns = _mc_nodes(_mc_chain(pts, 0.5));
    remesh_region([ns; ns[1]], _MC_SEC; target_edge_length = 0.5, min_angle = deg2rad(10), kw...))

# The mesh as data: every element's node coordinates in order (node 1→2 sets the
# element's x̂), its id and section.
_mc_key(shells) = [([nd.position for nd in s.nodes], s.id, s.section) for s in shells]

@testset "Mesher claims (area D)" begin

    @testset "C-6: every mesher's triangles are counter-clockwise from +Z" begin
        for (name, pts, kw) in _mc_fixtures(), outline in (pts, reverse(pts))
            shells = _mc_shell(outline, kw)
            @test all(s -> _mc_twice_area(s) > 0, shells)
        end
        for outline in (_MC_L, reverse(_MC_L))
            @test all(s -> _mc_twice_area(s) > 0, _mc_remesh(outline))
        end
        # The check names the reversed triangle.
        a, b, c = Node([0.0, 0.0, 0.0], :free), Node([1.0, 0.0, 0.0], :free), Node([0.0, 1.0, 0.0], :free)
        good = ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0))
        bad = ShellTri3((a, c, b), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0))
        @test Asap._check_counterclockwise([good]) == [good]
        err = try Asap._check_counterclockwise([good, bad]); nothing catch e; e end
        @test err isa ArgumentError && occursin("triangle 2", err.msg) && occursin("counter-clockwise", err.msg)
    end

    @testset "the mesh does not depend on start vertex or input order" begin
        # Before the fix (fca7770) a rotated start changed 4–372 triangles of these
        # fixtures: grid points are cocircular, and DelaunayTriangulation's choice
        # among the Delaunay triangulations follows the insertion order.
        for (name, pts, kw) in _mc_fixtures()
            ref = _mc_key(_mc_shell(pts, kw))
            for k in 1:(length(pts) - 1)
                @test _mc_key(_mc_shell(circshift(pts, k), kw)) == ref
            end
            @test _mc_key(_mc_shell(reverse(pts), kw)) == ref
            if haskey(kw, :interior_constrained_lines)
                ls = kw.interior_constrained_lines
                @test _mc_key(_mc_shell(pts, merge(kw, (interior_constrained_lines = reverse(ls),)))) == ref
                @test _mc_key(_mc_shell(pts, merge(kw, (interior_constrained_lines = reverse.(ls),)))) == ref
            end
            if haskey(kw, :interior_patches)
                ps = kw.interior_patches
                flip(p) = ShellPatch(reverse(circshift(p.vertices, 1)), p.center, p.section; id = p.id)
                @test _mc_key(_mc_shell(pts, merge(kw, (interior_patches = reverse(ps),)))) == ref
                @test _mc_key(_mc_shell(pts, merge(kw, (interior_patches = flip.(ps),)))) == ref
            end
            if haskey(kw, :holes)
                h = kw.holes[1]
                @test _mc_key(_mc_shell(pts, merge(kw, (holes = [circshift(h, 2)],)))) == ref
                @test _mc_key(_mc_shell(pts, merge(kw, (holes = [reverse(h)],)))) == ref
            end
        end
        # Interior Nodes and holes in another order.
        nodes() = [Node([2.0, 1.5, 0.0], :free), Node([4.5, 3.0, 0.0], :free), Node([1.0, 3.0, 0.0], :free)]
        kw = (refinement_edge_length = 0.2,)
        ref = _mc_key(_mc_shell(_MC_RECT, merge(kw, (interior_nodes = nodes(),))))
        @test _mc_key(_mc_shell(_MC_RECT, merge(kw, (interior_nodes = reverse(nodes()),)))) == ref
        holes = [[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)], [(4.0, 2.0), (5.0, 2.0), (5.0, 3.0), (4.0, 3.0)]]
        ref = _mc_key(_mc_shell(_MC_RECT, (holes = holes,)))
        @test _mc_key(_mc_shell(_MC_RECT, (holes = reverse(holes),))) == ref
        # remesh_region: chain start and orientation.
        chain = _mc_chain(_MC_L, 0.5)
        ref = _mc_key(_mc_remesh(_MC_L))
        ns(c) = (n = _mc_nodes(c); [n; n[1]])
        for c in (circshift(chain, 5), circshift(chain, 17), reverse(chain))
            @test _mc_key(remesh_region(ns(c), _MC_SEC; target_edge_length = 0.5, min_angle = deg2rad(10))) == ref
        end
    end

    @testset "A-66: invalid Shell input throws, naming it" begin
        # Before (fca7770): the first three were meshed without an error (hole
        # ignored, union area wrong, line dropped), the rest died inside
        # DelaunayTriangulation naming nothing.
        sh(; kw...) = _mc_shell(_MC_RECT, kw)
        msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : sprint(showerror, e) end
        @test occursin("hole 1 is not inside the outline",
            msg(() -> sh(holes = [[(5.0, 1.0), (7.0, 1.0), (7.0, 2.0), (5.0, 2.0)]])))
        @test occursin("holes 1 and 2 overlap", msg(() -> sh(holes = [
            [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)], [(2.0, 2.0), (4.0, 2.0), (4.0, 3.5), (2.0, 3.5)]])))
        @test occursin("constrained line 1, segment (1.0, 1.0) → (7.0, 3.0) m, leaves the slab",
            msg(() -> sh(interior_constrained_lines = [[(1.0, 1.0), (7.0, 3.0)]])))
        @test occursin("leaves the slab", msg(() -> sh(interior_constrained_lines = [[(1.0, 2.0), (5.0, 2.0)]],
            holes = [[(2.5, 1.5), (3.5, 1.5), (3.5, 2.5), (2.5, 2.5)]])))
        @test occursin("hole 1 is not inside the outline",
            msg(() -> sh(holes = [[(7.0, 1.0), (8.0, 1.0), (8.0, 2.0), (7.0, 2.0)]])))
        # Holes are named in the caller's order, though the mesher sorts them: the bad
        # hole is the second one passed and the first one sorted.
        @test occursin("hole 2 is not inside the outline", msg(() -> sh(holes = [
            [(4.0, 1.0), (5.0, 1.0), (5.0, 2.0), (4.0, 2.0)], [(-1.0, 1.0), (1.0, 1.0), (1.0, 2.0), (-1.0, 2.0)]])))
        @test occursin("Shell hole 1 encloses zero area",
            msg(() -> sh(holes = [[(1.0, 1.0), (3.0, 3.0), (3.0, 1.0), (1.0, 3.0)]])))
        @test occursin("constrained line 1 has a non-finite vertex",
            msg(() -> sh(interior_constrained_lines = [[(1.0, 1.0), (NaN, 2.0)]])))
        @test occursin("patch far has no part inside the slab",
            msg(() -> sh(interior_patches = [ShellPatch(8.0, 2.0, 0.4, 0.4, _MC_SEC; id = :far)])))
        # Allowed: a hole and a line touching the outline, a patch partly outside.
        @test sum(s -> s.area, sh(holes = [[(2.0, 0.0), (3.0, 0.0), (3.0, 1.0), (2.0, 1.0)]])) ≈ 23
        @test !isempty(sh(interior_constrained_lines = [[(1.0, 0.0), (1.0, 4.0)]]))
        @test !isempty(sh(interior_patches = [ShellPatch(6.0, 2.0, 0.4, 0.4, _MC_SEC)]))
        # A Node 1e-9 m off a constrained line: the line is split at the Node, which
        # stays where it is and is in the mesh. Refined, this died in DT.refine!
        # ("set must be non-empty").
        for kw in ((;), (refinement_edge_length = 0.2,))
            nd = Node([3.1, 1.0 + 1e-9, 0.0], :free)
            shells = sh(; interior_constrained_lines = [[(1.0, 1.0), (5.0, 1.0)]], interior_nodes = [nd], kw...)
            @test nd.position == (3.1, 1.0 + 1e-9, 0.0)
            @test any(s -> any(n -> n === nd, s.nodes), shells)
            @test sum(s -> s.area, shells) ≈ 24 rtol = 1e-12
        end
    end

    @testset "every constrained line and patch outline is a chain of mesh edges" begin
        # Length of mesh edges lying on segment a–b; it equals |ab| exactly when the
        # segment is a chain of mesh edges. Two caller lines crossing used to lose part
        # of one (3.98 of 4.47 m dense) or all of it (0 of 4.47 m refined), because only
        # crossings with a patch outline got a vertex.
        function on_length(shells, a, b)
            seen = Set{Tuple{UInt, UInt}}()
            L = 0.0
            for s in shells, (i, j) in ((1, 2), (2, 3), (3, 1))
                p, q = s.nodes[i], s.nodes[j]
                k = minmax(objectid(p), objectid(q))
                k in seen && continue
                push!(seen, k)
                pp, qq = (p.position[1], p.position[2]), (q.position[1], q.position[2])
                Asap._point_segment_distance(pp, a, b) < 1e-9 && Asap._point_segment_distance(qq, a, b) < 1e-9 &&
                    (L += hypot(pp[1] - qq[1], pp[2] - qq[2]))
            end
            return L
        end
        X = [[(1.0, 1.0), (5.0, 3.0)], [(1.0, 3.0), (5.0, 1.0)]]                  # two lines crossing
        Z = [[(1.0, 0.5), (5.0, 3.5), (5.0, 0.5), (1.0, 3.5)]]                   # one line crossing itself
        P = [ShellPatch(3.0, 2.0, 0.6, 0.6, _MC_SEC; id = :col), ShellPatch(3.2, 2.1, 1.8, 1.4, _MC_SEC; id = :drop)]  # nested
        for kw in ((;), (refinement_edge_length = 0.2,)), lines in (X, Z), ps in (ShellPatch[], P)
            shells = _mc_shell(_MC_RECT, merge(kw, (interior_constrained_lines = lines, interior_patches = ps),
                                               isempty(kw) ? (;) : (refinement_targets = lines,)))   # lines are refined only when listed as targets (B2 Gate A1, user 15 Dec 2026)
            for l in lines, s in 1:(length(l) - 1)
                @test on_length(shells, l[s], l[s + 1]) ≈ hypot(l[s + 1][1] - l[s][1], l[s + 1][2] - l[s][2]) rtol = 1e-12
            end
            for p in ps, k in eachindex(p.vertices)
                a, b = p.vertices[k], p.vertices[mod1(k + 1, 4)]
                @test on_length(shells, a, b) ≈ hypot(b[1] - a[1], b[2] - a[2]) rtol = 1e-12
            end
        end
    end

    @testset "no support, outline vertex or caller Node is lost" begin
        # The mesh's free boundary (edges of one triangle) is exactly the outline and
        # the holes: its length is their perimeter and every vertex on it lies on them.
        # Every caller Node (corners, interior Nodes) is a triangle corner; every node
        # on the outer outline carries the edge fixity and every other generated node is
        # free; the area is the slab's.
        perimeter(l) = sum(k -> hypot(l[mod1(k + 1, length(l))][1] - l[k][1], l[mod1(k + 1, length(l))][2] - l[k][2]), eachindex(l))
        on_loop(p, l) = Asap._is_on_boundary_edge(p, l, 1e-9)
        pinned = Node([0.0, 0.0, 0.0], :pinned).dof
        for (name, pts, kw) in _mc_fixtures()
            corners = _mc_nodes(pts)
            inner = get(kw, :interior_nodes, Node[])
            shells = Shell(corners, _MC_SEC; edge_support_type = :pinned, target_edge_length = 0.5, kw...)
            holes = [Asap._as_hole_loop(h) for h in get(kw, :holes, [])]
            loops = vcat([pts], holes)
            count = Dict{Tuple{UInt, UInt}, Int}()
            ends = Dict{Tuple{UInt, UInt}, Tuple{Node, Node}}()
            for s in shells, (i, j) in ((1, 2), (2, 3), (3, 1))
                k = minmax(objectid(s.nodes[i]), objectid(s.nodes[j]))
                count[k] = get(count, k, 0) + 1
                ends[k] = (s.nodes[i], s.nodes[j])
            end
            free_edges = [ends[k] for (k, c) in count if c == 1]
            xy(n) = (n.position[1], n.position[2])
            @test sum(e -> hypot(e[2].position[1] - e[1].position[1], e[2].position[2] - e[1].position[2]), free_edges) ≈
                  sum(perimeter, loops) rtol = 1e-12
            @test all(e -> all(n -> any(l -> on_loop(xy(n), l), loops), e), free_edges)
            mesh_nodes = Base.IdSet{Node}(n for s in shells for n in s.nodes)
            @test all(n -> n in mesh_nodes, corners) && all(n -> n in mesh_nodes, inner)
            caller = Base.IdSet{Node}(vcat(corners, inner))
            for n in mesh_nodes
                n in caller && continue
                outer = on_loop(xy(n), pts) && !any(h -> on_loop(xy(n), h), holes)
                @test n.dof == (outer ? pinned : ntuple(_ -> true, 6))
            end
            @test sum(s -> s.area, shells) ≈ abs(Asap._polygon_area(pts)) - sum(h -> abs(Asap._polygon_area(h)), holes; init = 0.0) rtol = 1e-12
        end
    end

    @testset "the minimum angle holds: 45° structured, 30° Ruppert, the caller's in remesh_region" begin
        # Bounds per path (user, 13 Dec 2026, area D Q3): the structured mesh of a
        # rectangle is right isosceles triangles on h × h cells; Ruppert refinement
        # (DT.refine!, min_angle = 30°) holds 30° away from input angles under 60°
        # (none here); remesh_region throws under the caller's min_angle. The extra
        # fixtures are where the deleted dense-grid path made needles (measured at
        # 281b0e5: 0.11° for a line 1 mm off a grid line, 0.12° slanted line, 0.6°
        # hole off the grid, 1.7° Node 1 cm from a grid point, 1.9° skewed outline,
        # 6.1° partly overlapping region seams).
        function min_angle(s)
            P = [(n.position[1], n.position[2]) for n in s.nodes]
            minimum(1:3) do i
                a, b, c = P[i], P[mod1(i + 1, 3)], P[mod1(i + 2, 3)]
                u, v = (b[1] - a[1], b[2] - a[2]), (c[1] - a[1], c[2] - a[2])
                atand(abs(u[1] * v[2] - u[2] * v[1]), u[1] * v[1] + u[2] * v[2])
            end
        end
        skew = [(0.0, 0.0), (7.0, 0.4), (6.3, 5.0), (0.9, 5.3)]
        tee = [ShellRegion([(0.0, 0.0), (3.0, 0.0), (3.0, 2.0), (0.0, 2.0)]; id = :a, family = :f),
               ShellRegion([(3.0, 0.0), (6.0, 0.0), (6.0, 2.0), (3.0, 2.0)]; id = :b, family = :f),
               ShellRegion([(0.0, 2.0), (6.0, 2.0), (6.0, 4.0), (0.0, 4.0)]; id = :c, family = :f)]
        extra = [
            ("line 1 mm off a grid line", _MC_RECT, (interior_constrained_lines = [[(1.0, 2.001), (5.0, 2.001)]],)),
            ("slanted line", _MC_RECT, (interior_constrained_lines = [[(1.0, 1.0), (5.0, 2.7)]],)),
            ("hole off the grid", _MC_RECT, (holes = [[(2.03, 1.07), (3.91, 1.07), (3.91, 2.93), (2.03, 2.93)]],)),
            ("Node 1 cm from a grid point", _MC_RECT, (interior_nodes = [Node([3.01, 2.0, 0.0], :free)],)),
            ("skewed outline", skew, (;)),
            ("overlapping seams, h = 0.37", _MC_RECT, (regions = tee, target_edge_length = 0.37)),
            ("column on its drop panel's edge", _MC_RECT,
             (interior_patches = [ShellPatch([(2.0, 1.5), (2.4, 1.5), (2.4, 1.9), (2.0, 1.9)], _MC_SEC; id = :col),
                                  ShellPatch([(2.0, 1.0), (3.2, 1.0), (3.2, 2.4), (2.0, 2.4)], _MC_SEC; id = :drop)],)),
        ]
        for (name, pts, kw) in [_mc_fixtures(); extra]
            shells = _mc_shell(pts, kw)
            bound = name == "structured" ? 45.0 - 1e-9 : 30.0
            @test minimum(min_angle, shells) >= bound
        end
        for θ in (10, 30)
            @test minimum(min_angle, _mc_remesh(_MC_L; min_angle = deg2rad(θ))) >= θ
        end
    end

    @testset "G-2: regions are mesh edges, tile exactly, and are read by vertices" begin
        # Three families on a 6 x 4 m slab: two strips; two panels split by a slanted
        # seam; a head zone around (3, 2) and the rest of the slab with the head as a hole.
        head = [(2.6, 1.6), (3.4, 1.6), (3.4, 2.4), (2.6, 2.4)]
        regions = [
            ShellRegion([(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (0.0, 2.0)]; id = :s1, family = :strips),
            ShellRegion([(0.0, 2.0), (6.0, 2.0), (6.0, 4.0), (0.0, 4.0)]; id = :s2, family = :strips),
            ShellRegion([(0.0, 0.0), (3.3, 0.0), (2.7, 4.0), (0.0, 4.0)]; id = :p1, family = :panels),
            ShellRegion([(3.3, 0.0), (6.0, 0.0), (6.0, 4.0), (2.7, 4.0)]; id = :p2, family = :panels),
            ShellRegion(head; id = :head, family = :heads),
            ShellRegion(_MC_RECT; id = :rest, family = :heads, holes = [head]),
        ]
        area(shells, idx) = sum((s.area for (s, k) in zip(shells, idx) if k != 0); init = 0.0)
        for kw in ((;), (refinement_edge_length = 0.15, interior_nodes = [Node([3.0, 2.0, 0.0], :free)]),
                   (interior_patches = [ShellPatch(3.0, 2.0, 0.4, 0.4, _MC_SEC)],))
            shells = _mc_shell(_MC_RECT, merge(kw, (regions = regions,)))
            out = region_triangles(shells, regions)
            @test sort(collect(keys(out))) == [:heads, :panels, :strips]
            for (ri, r) in enumerate(regions)
                a = sum((s.area for (s, k) in zip(shells, out[r.family]) if k == ri); init = 0.0)
                @test a ≈ abs(Asap._polygon_area(r.vertices)) - sum(h -> abs(Asap._polygon_area(h)), r.holes; init = 0.0) rtol = 1e-12
            end
            @test all(f -> all(>(0), out[f]), keys(out))
            # Reordering the regions renumbers, but each triangle keeps its region.
            out2 = region_triangles(shells, reverse(regions))
            n = length(regions)
            @test all(f -> out2[f] == n + 1 .- out[f], keys(out))
        end
        # Vertex classification. A triangle whose vertices are all on a region's
        # outline is placed by its centroid. An outline that is not a chain of mesh
        # edges throws (assertion 1), before any triangle is classified: here the
        # region's diagonal cuts both triangles, and neither has a vertex strictly
        # inside it, so a vertex read alone would miss it.
        nd(x, y) = Node([x, y, 0.0], :free)
        a, b, c, d = nd(0.0, 0.0), nd(2.0, 0.0), nd(2.0, 2.0), nd(0.0, 2.0)
        tri(p, q, r) = ShellTri3((p, q, r), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))
        sq = [tri(a, b, c), tri(a, c, d)]
        diag = [ShellRegion([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]; id = :lo, family = :f),
                ShellRegion([(0.0, 0.0), (2.0, 2.0), (0.0, 2.0)]; id = :hi, family = :f)]
        @test region_triangles(sq, diag)[:f] == [1, 2]
        other = [ShellRegion([(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)]; id = :lo2, family = :f),
                 ShellRegion([(2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]; id = :hi2, family = :f)]
        @test_throws r"region lo2 \(family f\): mesh edges on its outline total 4\.0 m.*\(assertion 1\)" region_triangles(sq, other)
        # A sliver inside region :r1 whose apex is 5e-7 m inside the seam y = 1, so its
        # centroid is 1.7e-7 m from the seam, within the on-outline tolerance (1e-7 ×
        # the 2.24 m diagonal): a centroid read leaves it in neither region (and the
        # family then fails to tile); the apex, strictly inside, places it.
        A, B, C, D, E = nd(0.0, 0.0), nd(1.0, 0.0), nd(1.0, 1.0), nd(0.0, 1.0), nd(0.5, 1.0 - 5e-7)
        F, G = nd(1.0, 2.0), nd(0.0, 2.0)
        sliver = [tri(A, B, E), tri(B, C, E), tri(C, D, E), tri(D, A, E), tri(D, C, F), tri(D, F, G)]
        two = [ShellRegion([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]; id = :r1, family = :f),
               ShellRegion([(0.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]; id = :r2, family = :f)]
        @test region_triangles(sliver, two)[:f] == [1, 1, 1, 1, 2, 2]
        # A region the mesh was not built for: its outline crosses triangles. The
        # crossing check (assertion 2) itself, on a mesh whose edges do cover the
        # outline but are mis-tagged, cannot arise from a conforming mesh; assertion 1
        # throws first.
        shells = _mc_shell(_MC_RECT, (;))
        @test_throws "assertion 1" region_triangles(shells,
            [ShellRegion([(0.0, 0.0), (6.0, 0.0), (6.0, 2.3), (0.0, 1.7)]; id = :a, family = :f),
             ShellRegion([(0.0, 1.7), (6.0, 2.3), (6.0, 4.0), (0.0, 4.0)]; id = :b, family = :f)])
        # Assertions 3 and 4: a region outside the slab, an overlap, a gap.
        @test_throws "assertion 1" region_triangles(shells, [ShellRegion([(4.0, 0.0), (7.0, 0.0), (7.0, 4.0), (4.0, 4.0)]; id = :x, family = :f)])
        # Assertion 3: every outline edge is a mesh edge, but the region spans the
        # slab's hole, which has no triangles.
        holed = _mc_shell(_MC_RECT, (holes = [[(2.0, 1.0), (4.0, 1.0), (4.0, 3.0), (2.0, 3.0)]],))
        @test_throws r"its triangles cover (19\.99\d*|20\.0\d*) m², its polygon 24\.0 m² \(assertion 3\)" region_triangles(holed,
            [ShellRegion(_MC_RECT; id = :x, family = :f)])
        @test_throws "same family; a family's regions may not overlap (assertion 4)" region_triangles(shells,
            [ShellRegion(_MC_RECT; id = :all, family = :f), ShellRegion([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]; id = :part, family = :f)])
        @test_throws "family f does not tile the mesh" region_triangles(shells,
            [ShellRegion([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]; id = :part, family = :f)])
        # Assertion 1: a region's outline along no mesh edge although no triangle
        # crosses it (it runs along the slab's own outline, short of it).
        @test_throws "assertion" region_triangles(shells, [ShellRegion([(0.0, 0.0), (6.0, 0.0), (6.0, 4.0 + 1e-4), (0.0, 4.0 + 1e-4)]; id = :big, family = :f)])
        # remesh_region honours regions inside its chain.
        zone = [(1.0, 1.0), (1.6, 1.0), (1.6, 1.6), (1.0, 1.6)]
        rs = [ShellRegion(zone; id = :zone, family = :z), ShellRegion(_MC_L; id = :rest, family = :z, holes = [zone])]
        zs = _mc_remesh(_MC_L; regions = rs[1:1])
        @test region_triangles(zs, rs)[:z] |> x -> count(==(1), x) > 0 && all(>(0), x)
        # Region vertices within the snap tolerance (1e-7 × diagonal) of the slab
        # outline, or of a caller Node, are matched to it: Shell's snap moves the
        # mesh onto them and region_triangles accepts the mesh at that tolerance.
        # Before (f59c3c0) both threw assertion 1 (critic, area D).
        dd = 1e-8
        near = [ShellRegion([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0 - dd), (0.0, 4.0 - dd)]; id = :a, family = :f),
                ShellRegion([(3.0, 0.0), (6.0, 0.0), (6.0, 4.0), (3.0, 4.0 - dd)]; id = :b, family = :f)]
        @test region_triangles(_mc_shell(_MC_RECT, (regions = near,)), near)[:f] |> x -> all(>(0), x)
        halves = [ShellRegion([(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (0.0, 2.0)]; id = :a, family = :f),
                  ShellRegion([(0.0, 2.0), (6.0, 2.0), (6.0, 4.0), (0.0, 4.0)]; id = :b, family = :f)]
        @test region_triangles(_mc_shell(_MC_RECT, (regions = halves, interior_nodes = [Node([3.1, 2.0 + dd, 0.0], :free)])),
                               halves)[:f] |> x -> all(>(0), x)
        # Shell asserts at creation: a family that does not tile throws there.
        @test_throws "does not tile" _mc_shell(_MC_RECT, (regions = [regions[1]],))
        # Re-runnable after a move: an interior node moved inside its regions keeps
        # every assertion; a node moved off a seam breaks one.
        shells = _mc_shell(_MC_RECT, (regions = regions,))
        # (a node at least 2e-3 m from every region outline, so the 1e-3 m move keeps it
        # strictly inside its regions whatever the mesh)
        free = [n for s in shells for n in s.nodes if all(n.dof) &&
                all(r -> !Asap._is_on_boundary_edge((n.position[1], n.position[2]), r.vertices, 2e-3) &&
                         all(h -> !Asap._is_on_boundary_edge((n.position[1], n.position[2]), h, 2e-3), r.holes), regions)]
        seam = first(n for s in shells for n in s.nodes if all(n.dof) && abs(n.position[2] - 2.0) < 1e-12 &&
                     1.0 < n.position[1] < 2.0)
        free[1].position = free[1].position .+ (1e-3, 1e-3, 0.0)
        @test region_triangles(shells, regions) isa Dict
        seam.position = seam.position .+ (0.0, 1e-3, 0.0)
        @test_throws ArgumentError region_triangles(shells, regions)
    end
end
