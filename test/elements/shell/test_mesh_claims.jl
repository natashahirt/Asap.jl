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
end
