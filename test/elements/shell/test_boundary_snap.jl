#=
Constrained-line vertices snap exactly onto the boundary and onto each other (register A-61)
==========================================================================================

Seam ends computed by arithmetic are off by about 1e-16 m. A seam ending on another
seam 4e-16 m short of it (a T) shared no vertex, so Ruppert refinement saw two
constrained segments 4e-16 m apart and DelaunayTriangulation threw "set must be
non-empty" (`_split_subsegment_piecewise_linear!`): the medium-office flat plate below
(18 × 15 m, 3 × 3 bays, 0.4 m columns, 82 seams, 16 column patches). A vertex within
tol (1e-7 × the bounding-box diagonal) of a boundary vertex, a boundary or hole edge,
or another constrained segment now goes exactly onto it (`_snap_line_vertices`).
Checked here: the fixture builds with the outline's area, in either seam order;
perturbed inputs give the hand-rounded mesh; points within tol are one vertex; a
vertex at a crossing cuts both segments; the tol edge; a skewed edge; two inputs
more than tol apart that would snap to one point throw.
=#

using Test
using Asap

# Medium-office flat-plate slab (18x15 m, 3x3 bays, 0.4 m columns): outline, seams, patch vertices.
const BS_OUTLINE = [(-0.2, -0.1999999999999975), (6.0, -0.2), (12.0, -0.2), (18.2, -0.2), (18.2, 5.0), (18.2, 10.0), (18.2, 15.199999999999998), (12.0, 15.2), (6.0, 15.2), (-0.1999999999999993, 15.2), (-0.2, 10.0), (-0.2, 5.0)]
const BS_SEAMS = [[(1.081, -0.19999999999999807), (1.081, 2.7755575615628914e-17)], [(1.081, 2.7755575615628914e-17), (1.081, 1.081)], [(1.081, 1.081), (2.220446049250313e-16, 1.081)], [(2.220446049250313e-16, 1.081), (-0.19999999999999996, 1.081)], [(-0.19999999999999984, 3.919), (1.081, 3.919)], [(1.081, 3.919), (1.081, 6.0809999999999995)], [(1.081, 6.0809999999999995), (0.0, 6.0809999999999995)], [(0.0, 6.0809999999999995), (-0.20000000000000018, 6.0809999999999995)], [(-0.19999999999999984, 8.919), (0.0, 8.919)], [(0.0, 8.919), (1.081, 8.919)], [(1.081, 8.919), (1.081, 11.081)], [(1.081, 11.081), (0.0, 11.081)], [(0.0, 11.081), (-0.19999999999999996, 11.081)], [(-0.1999999999999995, 13.919), (0.0, 13.919)], [(0.0, 13.919), (1.081, 13.919)], [(1.081, 13.919), (1.081, 15.0)], [(1.081, 15.0), (1.081, 15.2)], [(7.0809999999999995, -0.20000000000000007), (7.0809999999999995, 2.7755575615628914e-17)], [(7.0809999999999995, 2.7755575615628914e-17), (7.0809999999999995, 1.081)], [(7.0809999999999995, 1.081), (4.9190000000000005, 1.081)], [(4.9190000000000005, 1.081), (4.9190000000000005, 0.0)], [(4.9190000000000005, 0.0), (4.9190000000000005, -0.1999999999999995)], [(4.9190000000000005, 3.919), (7.0809999999999995, 3.919)], [(7.0809999999999995, 3.919), (7.0809999999999995, 6.0809999999999995)], [(7.0809999999999995, 6.0809999999999995), (4.9190000000000005, 6.0809999999999995)], [(4.9190000000000005, 6.0809999999999995), (4.9190000000000005, 3.919)], [(4.9190000000000005, 8.919), (7.0809999999999995, 8.919)], [(7.0809999999999995, 8.919), (7.0809999999999995, 11.081)], [(7.0809999999999995, 11.081), (4.9190000000000005, 11.081)], [(4.9190000000000005, 11.081), (4.9190000000000005, 8.919)], [(4.9190000000000005, 13.919), (7.0809999999999995, 13.919)], [(7.0809999999999995, 13.919), (7.0809999999999995, 15.0)], [(7.0809999999999995, 15.0), (7.0809999999999995, 15.2)], [(4.9190000000000005, 15.2), (4.9190000000000005, 15.0)], [(4.9190000000000005, 15.0), (4.9190000000000005, 13.919)], [(13.081, -0.19999999999999984), (13.081, 0.0)], [(13.081, 0.0), (13.081, 1.081)], [(13.081, 1.081), (10.919, 1.081)], [(10.919, 1.081), (10.919, 0.0)], [(10.919, 0.0), (10.919, -0.20000000000000018)], [(10.919, 3.919), (13.081, 3.919)], [(13.081, 3.919), (13.081, 6.0809999999999995)], [(13.081, 6.0809999999999995), (10.919, 6.0809999999999995)], [(10.919, 6.0809999999999995), (10.919, 3.919)], [(10.919, 8.919), (13.081, 8.919)], [(13.081, 8.919), (13.081, 11.081)], [(13.081, 11.081), (10.919, 11.081)], [(10.919, 11.081), (10.919, 8.919)], [(10.919, 13.919), (13.081, 13.919)], [(13.081, 13.919), (13.081, 15.0)], [(13.081, 15.0), (13.081, 15.2)], [(10.919, 15.2), (10.919, 15.0)], [(10.919, 15.0), (10.919, 13.919)], [(18.2, 1.081), (18.0, 1.081)], [(18.0, 1.081), (16.919, 1.081)], [(16.919, 1.081), (16.919, 0.0)], [(16.919, 0.0), (16.919, -0.20000000000000018)], [(16.919, 3.919), (18.2, 3.919)], [(18.2, 6.0809999999999995), (18.0, 6.0809999999999995)], [(18.0, 6.0809999999999995), (16.919, 6.0809999999999995)], [(16.919, 6.0809999999999995), (16.919, 3.919)], [(16.919, 8.919), (18.0, 8.919)], [(18.0, 8.919), (18.2, 8.919)], [(18.2, 11.081), (18.0, 11.081)], [(18.0, 11.081), (16.919, 11.081)], [(16.919, 11.081), (16.919, 8.919)], [(16.919, 13.919), (18.0, 13.919)], [(18.0, 13.919), (18.2, 13.919)], [(16.919, 15.199999999999998), (16.919, 15.0)], [(16.919, 15.0), (16.919, 13.919)], [(1.081, 0.0), (4.9190000000000005, 0.0)], [(7.0809999999999995, 0.0), (10.919, 0.0)], [(13.081, 0.0), (16.919, 0.0)], [(18.0, 1.081), (18.0, 3.9189999999999996)], [(18.0, 6.0809999999999995), (18.0, 8.919)], [(18.0, 11.081), (18.0, 13.919)], [(16.919, 15.0), (13.081, 15.0)], [(10.919, 15.0), (7.0809999999999995, 15.0)], [(4.9190000000000005, 15.0), (1.0809999999999995, 15.0)], [(0.0, 13.919), (0.0, 11.081)], [(0.0, 8.919), (0.0, 6.080999999999999)], [(0.0, 3.9189999999999996), (0.0, 1.0809999999999995)]]
const BS_PATCHES = [[(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)], [(-0.2, 4.8), (0.2, 4.8), (0.2, 5.2), (-0.2, 5.2)], [(-0.2, 9.8), (0.2, 9.8), (0.2, 10.2), (-0.2, 10.2)], [(-0.2, 14.8), (0.2, 14.8), (0.2, 15.2), (-0.2, 15.2)], [(5.8, -0.2), (6.2, -0.2), (6.2, 0.2), (5.8, 0.2)], [(5.8, 4.8), (6.2, 4.8), (6.2, 5.2), (5.8, 5.2)], [(5.8, 9.8), (6.2, 9.8), (6.2, 10.2), (5.8, 10.2)], [(5.8, 14.8), (6.2, 14.8), (6.2, 15.2), (5.8, 15.2)], [(11.8, -0.2), (12.2, -0.2), (12.2, 0.2), (11.8, 0.2)], [(11.8, 4.8), (12.2, 4.8), (12.2, 5.2), (11.8, 5.2)], [(11.8, 9.8), (12.2, 9.8), (12.2, 10.2), (11.8, 10.2)], [(11.8, 14.8), (12.2, 14.8), (12.2, 15.2), (11.8, 15.2)], [(17.8, -0.2), (18.2, -0.2), (18.2, 0.2), (17.8, 0.2)], [(17.8, 4.8), (18.2, 4.8), (18.2, 5.2), (17.8, 5.2)], [(17.8, 9.8), (18.2, 9.8), (18.2, 10.2), (17.8, 10.2)], [(17.8, 14.8), (18.2, 14.8), (18.2, 15.2), (17.8, 15.2)]]

_loop_area(p) = abs(sum(p[i][1] * p[mod1(i + 1, length(p))][2] -
                        p[mod1(i + 1, length(p))][1] * p[i][2] for i in eachindex(p))) / 2

# Node coordinates of every triangle, in order: equal meshes give equal lists.
_mesh_signature(shells) = [Tuple(Tuple(nd.position) for nd in s.nodes) for s in shells]
_mesh_nodes(shells) = unique(Tuple(nd.position) for s in shells for nd in s.nodes)

@testset "Constrained-line vertices snap onto the boundary and each other" begin
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
    stiff = ShellSection(; t = 0.2, E = 3e12, ν = 0.2, ρ = 0.0)
    nodes(pts) = [Node([p[1], p[2], 0.0], :free) for p in pts]

    @testset "medium-office flat plate: 82 seams, 16 patches, refinement ($order)" for order in (:given, :reversed)
        patches = [ShellPatch(v, stiff; id = :col_patch) for v in BS_PATCHES]
        seams = [collect(s) for s in BS_SEAMS]
        order === :reversed && (seams = reverse(seams))
        shells = Shell(nodes(BS_OUTLINE), sec; interior_constrained_lines = seams,
                       interior_patches = patches, edge_support_type = :free,
                       target_edge_length = 0.4, refinement_edge_length = 0.2)
        @test isapprox(sum(s.area for s in shells), _loop_area(BS_OUTLINE); rtol = 1e-12)
    end

    # Reversed seam order: the snapped lines are the same set and the grid mesh is the
    # same mesh. (The Ruppert mesh is not: refinement depends on the point order the
    # triangulator is given, which the snap does not set; its area is checked above.)
    @testset "input order does not change the snap" begin
        patches = [ShellPatch(v, stiff; id = :col_patch) for v in BS_PATCHES]
        lines = vcat([collect(s) for s in BS_SEAMS], Asap._outline_lines([p.vertices for p in patches], BS_OUTLINE, []))
        @test Set(Asap._snap_line_vertices(lines, [BS_OUTLINE])) ==
              Set(Asap._snap_line_vertices(reverse(lines), [BS_OUTLINE]))
        triangles(sh) = sort([Tuple(sort([Tuple(nd.position) for nd in s.nodes])) for s in sh])
        grid(seams) = Shell(nodes(BS_OUTLINE), sec; interior_constrained_lines = seams, interior_patches = patches,
                            edge_support_type = :free, target_edge_length = 0.4)
        seams = [collect(s) for s in BS_SEAMS]
        @test triangles(grid(seams)) == triangles(grid(reverse(seams)))
    end

    # 4 × 3 m with a 0.6 m square hole; tol = 1e-7 × 5 m = 5e-7 m. A crossbar y = 1.5
    # wall to wall, a stem x = 2 from the y = 0 edge up to the crossbar (a T), and a
    # seam y = 2.3 from x = 1 to the hole's x = 2.8 edge. Perturbed: every end 1e-16 m
    # off where it ends.
    outline = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
    hole = [(2.8, 2.0), (3.4, 2.0), (3.4, 2.6), (2.8, 2.6)]
    tol = Asap._geom_length_tol((outline,))
    @test tol == 5e-7
    exact = [[(0.0, 1.5), (4.0, 1.5)], [(2.0, 0.0), (2.0, 1.5)], [(1.0, 2.3), (2.8, 2.3)]]
    perturbed = [[(-1e-16, 1.5), (nextfloat(4.0), 1.5)],
                 [(2.0, 1e-16), (2.0, prevfloat(1.5))],
                 [(1.0, 2.3), (nextfloat(2.8), 2.3)]]
    build(lines; kw...) = Shell(nodes(outline), sec; holes = [hole], interior_constrained_lines = lines,
                                edge_support_type = :free, target_edge_length = 0.5, kw...)
    @testset "perturbed inputs give the hand-rounded mesh ($name)" for (name, kw) in
            (("Ruppert", (; refinement_edge_length = 0.25, refinement_targets = exact)), ("grid", (;)))   # lines are refined only when listed as targets (B2 Gate A1, user 15 Dec 2026)
        a, b = build(exact; kw...), build(perturbed; kw...)
        @test _mesh_signature(a) == _mesh_signature(b)
        @test isapprox(sum(s.area for s in b), _loop_area(outline) - 0.36; rtol = 1e-12)
        @test (2.0, 1.5, 0.0) in _mesh_nodes(b)                 # the T is a node of the crossbar
    end

    # Points within tol of each other are one vertex, so these build.
    near_ones(shells, p) = [q for q in _mesh_nodes(shells) if hypot(q[1] - p[1], q[2] - p[2]) <= 1e-6]
    @testset "a + junction: one stem 1e-16 m short, the other on the crossbar" begin
        plus = [[(0.0, 1.5), (4.0, 1.5)], [(2.0, 0.5), (2.0, prevfloat(1.5))], [(2.0, 1.5), (2.0, 1.9)]]
        sh = build(plus; refinement_edge_length = 0.25, refinement_targets = plus)
        @test near_ones(sh, (2.0, 1.5)) == [(2.0, 1.5, 0.0)]
    end
    @testset "two seams meeting on a boundary edge, one end 1e-16 m off it" begin
        seams = [[(1.0, 1e-16), (1.0, 1.0)], [(1.0, 0.0), (2.0, 1.0)]]
        sh = build(seams; refinement_edge_length = 0.25, refinement_targets = seams)
        @test near_ones(sh, (1.0, 0.0)) == [(1.0, 0.0, 0.0)]
    end

    @testset "a vertex at a crossing cuts both segments" begin
        lines = [[(0.0, 1.5), (4.0, 1.5)], [(2.0, 0.2), (2.0, 2.8)], [(1.0, 1.0), (nextfloat(2.0), prevfloat(1.5))]]
        out = Asap._snap_line_vertices(lines, [outline])
        @test out[1] == [(0.0, 1.5), (2.0, 1.5), (4.0, 1.5)]
        @test out[2] == [(2.0, 0.2), (2.0, 1.5), (2.0, 2.8)]
        @test out[3][end] == (2.0, 1.5)
        sh = Shell(nodes(outline), sec; interior_constrained_lines = lines, edge_support_type = :free,
                   target_edge_length = 0.5, refinement_edge_length = 0.25, refinement_targets = lines)
        @test near_ones(sh, (2.0, 1.5)) == [(2.0, 1.5, 0.0)]
    end

    @testset "the tol edge: 0.9 tol snaps, 1.1 tol stays" begin
        snap(lines) = Asap._snap_line_vertices(lines, [outline])
        @test snap([[(1.0, 0.9tol), (1.0, 1.0)]])[1][1] == (1.0, 0.0)            # boundary edge
        @test snap([[(1.0, 1.1tol), (1.0, 1.0)]])[1][1] == (1.0, 1.1tol)
        @test snap([[(0.9tol, 0.0), (1.0, 1.0)]])[1][1] == (0.0, 0.0)            # boundary vertex
        bar = [(0.0, 1.5), (4.0, 1.5)]
        @test snap([bar, [(2.0, 0.5), (2.0, 1.5 - 0.9tol)]]) == [[(0.0, 1.5), (2.0, 1.5), (4.0, 1.5)],
                                                                 [(2.0, 0.5), (2.0, 1.5)]]
        @test snap([bar, [(2.0, 0.5), (2.0, 1.5 - 1.1tol)]]) == [bar, [(2.0, 0.5), (2.0, 1.5 - 1.1tol)]]
    end

    @testset "a skewed boundary edge" begin
        skew = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 2.0)]           # top edge y = 2 + x/4
        lines = [[(1.0, 1.0), (1.0, 2.25 + 1e-12)]]
        p = Asap._snap_line_vertices(lines, [skew])[1][2]
        @test p != lines[1][2]
        @test Asap._point_segment_distance(p, skew[3], skew[4]) <= 4eps(2.25)
        sh = Shell(nodes(skew), sec; interior_constrained_lines = lines, edge_support_type = :free,
                   target_edge_length = 0.5, refinement_edge_length = 0.25, refinement_targets = lines)
        @test isapprox(sum(s.area for s in sh), _loop_area(skew); rtol = 1e-12)
    end

    @testset "two points more than tol apart that would snap to one throw" begin
        d = 0.9tol                                                        # 1.27 tol apart
        cases = [
            "two seam ends at one boundary vertex" =>
                [[(d, 0.0), (1.0, 1.0)], [(0.0, d), (1.0, 2.0)]],
            "a segment collapsed to zero length" =>
                [[(1.0, 1.0), (d, 0.0), (0.0, d)]],
            "two stems at one point of a crossbar" =>
                [[(0.0, 1.5), (4.0, 1.5)], [(2.0, 0.5), (2.0, 1.5 - 0.6tol)], [(2.0, 1.5 + 0.6tol), (2.0, 1.9)]],
        ]
        for (name, lines) in cases
            err = try build(lines); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin("there they would be one point", err isa ArgumentError ? err.msg : "")
        end
    end
end
