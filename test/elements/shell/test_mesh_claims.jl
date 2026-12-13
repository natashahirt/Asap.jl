#=
Mesher claims (Asap production review, area D)
==============================================

Each testset proves one claim about every mesher (`Shell` structured, dense-grid and
Ruppert paths, and `remesh_region`) on a common set of fixtures.
=#

using Test
using Asap

const _MC_SEC = ShellSection(0.2, 30e9, 0.2; ρ = 2400.0)
_mc_nodes(pts) = [Node([p[1], p[2], 0.0], :pinned) for p in pts]
_mc_twice_area(s) = (p = s.nodes[1].position; q = s.nodes[2].position; r = s.nodes[3].position;
                     (q[1] - p[1]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[1] - p[1]))

const _MC_RECT = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
const _MC_L = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (3.0, 2.0), (3.0, 4.0), (0.0, 4.0)]

# (name, outline, keywords): one fixture per mesher path.
_mc_fixtures() = [
    ("structured", _MC_RECT, (;)),
    ("dense grid", _MC_L, (;)),
    ("dense grid, lines", _MC_L,
     (interior_constrained_lines = [[(1.0, 1.0), (2.0, 3.0)], [(4.0, 0.5), (5.0, 1.5)]],)),
    ("dense grid, patches", _MC_RECT,
     (interior_patches = [ShellPatch(2.0, 2.0, 0.4, 0.4, _MC_SEC), ShellPatch(4.0, 2.0, 0.4, 0.4, _MC_SEC)],)),
    ("dense grid, hole", _MC_RECT, (holes = [[(2.0, 1.0), (4.0, 1.0), (4.0, 3.0), (2.0, 3.0)]],)),
    ("Ruppert, node", _MC_RECT,
     (refinement_edge_length = 0.2, interior_nodes = [Node([3.0, 2.0, 0.0], :free)])),
    ("Ruppert, patches", _MC_RECT,
     (interior_patches = [ShellPatch(2.0, 2.0, 0.4, 0.4, _MC_SEC), ShellPatch(4.0, 2.0, 0.4, 0.4, _MC_SEC)],
      refinement_edge_length = 0.15)),
]
_mc_shell(pts, kw) = Shell(_mc_nodes(pts), _MC_SEC; target_edge_length = 0.5, kw...)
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
_mc_key(shells) = [([nd.position for nd in s.nodes], s.id, s.thickness) for s in shells]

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
        good = ShellTri3((a, b, c), 0.2, 30e9, 0.2; ρ = 2400.0)
        bad = ShellTri3((a, c, b), 0.2, 30e9, 0.2; ρ = 2400.0)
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
                flip(p) = ShellPatch(reverse(circshift(p.vertices, 1)), p.center, p.section, p.id)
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
            shells = _mc_shell(_MC_RECT, merge(kw, (interior_constrained_lines = lines, interior_patches = ps)))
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
            shells = Shell(corners, _MC_SEC; target_edge_length = 0.5, kw...)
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
                @test n.dof == (outer ? pinned : trues(6))
            end
            @test sum(s -> s.area, shells) ≈ abs(Asap._polygon_area(pts)) - sum(h -> abs(Asap._polygon_area(h)), holes; init = 0.0) rtol = 1e-12
        end
    end
end
