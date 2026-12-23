# A triangle with no area makes the shell stiffness undefined. Corners that
# sit on each other become one node. Corners spread along a straight edge
# stay, and that triangle is removed.

using Test
using Asap
using Unitful

_flat_tri(nodes) = Asap.ShellTri3(nodes, ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))

@testset "Degenerate shell triangles" begin

    @testset "Corners spread along an edge are not welded" begin
        far1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        far2 = Asap.Node(ustrip.(u"m", [8.0u"m", 0.0u"m", 0.0u"m"]), :free)
        far3 = Asap.Node(ustrip.(u"m", [24.0u"m", 0.0u"m", 0.0u"m"]), :free)
        up = Asap.Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :free)
        over = Asap.Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :free)
        flat = _flat_tri((far1, far2, far3))
        kept = _flat_tri((far1, up, over))
        @test flat.area < 1e-8
        shells = Asap.ShellTri3[flat, kept]
        panels = [1, 2]
        Asap.collapse_degenerate_shells!(shells; alongside = panels)
        @test length(shells) == 1
        @test panels == [2]
        @test shells[1].nodes === (far1, up, over)
        @test shells[1].area > 1e-8
    end

    @testset "Two corners on the same point become one node" begin
        # q is 0.01 mm from p, on the line to r. The flat triangle welds q
        # onto p, and the triangle that used q follows.
        p = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        q = Asap.Node(ustrip.(u"m", [1e-5u"m", 0.0u"m", 0.0u"m"]), :free)
        r = Asap.Node(ustrip.(u"m", [8.0u"m", 0.0u"m", 0.0u"m"]), :free)
        s = Asap.Node(ustrip.(u"m", [0.0u"m", 2.0u"m", 0.0u"m"]), :free)
        t = Asap.Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :free)
        flat = _flat_tri((p, q, r))
        uses_q = _flat_tri((q, s, t))
        @test flat.area < 1e-8
        shells = Asap.ShellTri3[flat, uses_q]
        Asap.collapse_degenerate_shells!(shells)
        @test length(shells) == 1
        @test shells[1].nodes[1] === p
        @test shells[1].nodes[2] === s
        @test shells[1].nodes[3] === t
        @test shells[1].area > 1e-6
    end

    @testset "A collinear boundary point is not a shell" begin
        section = Asap.ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        pts = [(0.0, 0.0), (4.0, 0.0), (8.0, 0.0), (8.0, 4.0), (0.0, 4.0)]
        corners = Tuple(Asap.Node(ustrip.(u"m", [pt[1] * u"m", pt[2] * u"m", 0.0u"m"]), :free) for pt in pts)
        shells = Asap.Shell(corners, section; target_edge_length = 1.0,
                            edge_support_type = :free)   # n = 2 was ignored (0067); now exclusive
        @test !isempty(shells)
        @test all(el -> el.area > 1e-8, shells)
        @test all(el -> length(unique(objectid, el.nodes)) == 3, shells)
    end

    @testset "alongside must name every shell" begin
        p = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        q = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :free)
        r = Asap.Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :free)
        shells = Asap.ShellTri3[_flat_tri((p, q, r))]
        @test_throws ArgumentError Asap.collapse_degenerate_shells!(shells; alongside = Int[])
    end

    @testset "A support or protected node is never welded or dropped away" begin
        # The welds and drops are decided first; a support (any fixed dof) or a
        # protected node they would remove throws before anything changes.
        p = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        q = Asap.Node(ustrip.(u"m", [1e-5u"m", 0.0u"m", 0.0u"m"]), :pinned)
        r = Asap.Node(ustrip.(u"m", [8.0u"m", 0.0u"m", 0.0u"m"]), :free)
        s = Asap.Node(ustrip.(u"m", [0.0u"m", 2.0u"m", 0.0u"m"]), :free)
        t = Asap.Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :free)
        shells = Asap.ShellTri3[_flat_tri((p, q, r)), _flat_tri((q, s, t))]
        @test_throws r"node at \(1\.0e-5, 0\.0, 0\.0\) is in no mesh triangle \(welded to the node 1\.0e-5 m away" Asap.collapse_degenerate_shells!(shells)
        @test length(shells) == 2 && shells[2].nodes === (q, s, t)
        q.dof = ntuple(_ -> true, 6)                                    # free, but the caller's
        @test_throws r"is in no mesh triangle \(welded" Asap.collapse_degenerate_shells!(
            shells; protected = [q])
        @test length(shells) == 2 && shells[2].nodes === (q, s, t)

        # A support only on a flat triangle along an edge would be left in no triangle.
        far1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        far2 = Asap.Node(ustrip.(u"m", [8.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        far3 = Asap.Node(ustrip.(u"m", [24.0u"m", 0.0u"m", 0.0u"m"]), :free)
        up = Asap.Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :free)
        over = Asap.Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :free)
        shells = Asap.ShellTri3[_flat_tri((far1, far2, far3)), _flat_tri((far1, up, over))]
        loops = ([(0.0, 0.0), (24.0, 0.0), (24.0, 1.0), (0.0, 1.0)], Vector{Tuple{Float64,Float64}}[])
        @test_throws r"node at \(8\.0, 0\.0, 0\.0\) is in no mesh triangle \(every triangle on it has no area\); nearest: outer edge 1 at 0\.0 m" Asap.collapse_degenerate_shells!(shells; loops)
        @test length(shells) == 2
    end

    @testset "A hole vertex is not welded to a Node next to it" begin
        # A caller Node 1e-5 m from a hole vertex: refinement leaves a sliver
        # between them, and the weld used to move the hole vertex onto the Node
        # without an error (the hole's outline changed). The hole loop's points
        # are protected, so it throws. The weld keeps the node met first in element
        # order, so the error names either of the pair (area D: element order follows
        # the canonical point order of `_triangulate`).
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        N(x, y, f = :free) = Asap.Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), f)
        d, u = 1e-5, (-0.3, -1.0) ./ hypot(0.3, 1.0)
        @test_throws r"node at \((1\.5, 1\.5|1\.49999\d*, 1\.49999\d*), 0\.0\) is in no mesh triangle \(welded to the node 1\.0\d*e-5 m away at \((1\.5, 1\.5|1\.49999\d*, 1\.49999\d*), 0\.0\)" Asap.Shell(
            [N(0.0, 0.0, :pinned), N(4.0, 0.0, :pinned), N(4.0, 4.0, :pinned), N(0.0, 4.0, :pinned)], sec; edge_support_type = :pinned,
            interior_nodes = [N(1.5 + d * u[1], 1.5 + d * u[2])],
            holes = [[(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)]], refinement_edge_length = 0.5)
    end

    @testset "A gap narrower than the mesh can resolve throws, naming the gap" begin
        # A 6 x 4 m slab with a 1.5 x 1.1 m hole whose lower edge is δ above the
        # outer edge y = 0. Refinement in a µm gap does not end; it used to stop at
        # its point cap and the weld then removed ~4980 nodes (39 supports became
        # 16) without an error. Now the outline's local feature size predicts the
        # point count and refinement is refused before it starts, refined or not
        # (every Delaunay mesh is Ruppert since user, 13 Dec 2026, area D Q3; before, the unrefined grid
        # meshed these gaps).
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        B = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
        area(el) = (p = el.nodes[1].position; q = el.nodes[2].position; r = el.nodes[3].position;
                    abs((q[1] - p[1]) * (r[2] - p[2]) - (r[1] - p[1]) * (q[2] - p[2])) / 2)
        slab(δ, inner; kw...) = Asap.Shell(
            [Asap.Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), :pinned) for (x, y) in B], sec; edge_support_type = :pinned,
            interior_nodes = [Asap.Node(ustrip.(u"m", [inner[1] * u"m", inner[2] * u"m", 0.0u"m"]), :free)],
            holes = [[(2.0, δ), (3.5, δ), (3.5, 1.1), (2.0, 1.1)]], target_edge_length = 0.5, kw...)
        refined = (; refinement_edge_length = 0.2, refinement_radius = 1.0)
        message(f) = try f(); "" catch e; sprint(showerror, e) end
        for δ in (5e-7, 1.5e-6, 1e-5), (kw, alone) in ((refined, 121), ((;), 113))
            for inner in ((5.0, 3.0), (2.7, δ / 2))
                msg = message(() -> slab(δ, inner; kw...))
                m = match(Regex("^ArgumentError: mesh refinement would need more than \\d+ points: .*nearest: " *
                          "(outer edge 1|hole 1 edge 3) at \\S+ m and (outer edge 1|hole 1 edge 3) at \\S+ m, " *
                          "a gap of (\\S+) m there.*\\(predicted over \\d+ points, $alone for the requested size alone\\)\$"), msg)
                @test m !== nothing && m[1] != m[2] && isapprox(parse(Float64, m[3]), δ; rtol = 1e-6)
            end
        end
        # A 1 mm slot passes the prediction and meshes, area exact.
        for kw in (refined, (;))
            @test sum(area, slab(1e-3, (5.0, 3.0); kw...)) ≈ 24 - 1.5 * (1.1 - 1e-3) atol = 1e-12
        end
    end

    @testset "Refinement stopped at its point cap throws" begin
        DT = Asap.DT
        square = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
        tri = DT.triangulate([square; [(1.0, 0.5)]]; boundary_nodes = [1, 2, 3, 4, 1])
        np = DT.num_solid_vertices(tri)
        @test Asap._check_refine_cap(tri, np + 1, (square, ())) === nothing
        @test_throws Regex("reached its cap of $np points \\($np points\\).*smallest triangle " *
                           "\\(0\\.5 m²\\).*nearest: outer edge") Asap._check_refine_cap(tri, np, (square, ()))
    end
end
