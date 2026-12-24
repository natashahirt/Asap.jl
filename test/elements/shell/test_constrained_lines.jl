#=
Constrained Delaunay Interior Support Lines
===========================================

Tests for `Shell(...; interior_constrained_lines=...)` (Phase A3).

`interior_constrained_lines` makes each consecutive-vertex pair of a polyline a
*constrained edge* of the triangulation — the mesh is guaranteed to have
element edges aligned with each segment. This is what lets a slab FEA mesh
respect joist / framing lines exactly rather than by point sampling.

Edge presence is checked against the RETURNED shell mesh (not the intermediate
triangulation): in a triangle every pair of its three vertices is a mesh edge,
so if the two polyline vertices are both corners of some `ShellTri3`, the
segment survives as an edge.
=#

using Test
using Asap
using Asap: get_nodes   # internal (0067: not exported)
using Unitful
using LinearAlgebra

"""Index of the shell-mesh node nearest `target=(x,y)`; nothing if none within tol."""
function _node_at(shells, target::Tuple{Float64, Float64}; tol::Float64 = 1e-6)
    for s in shells
        for nd in s.nodes
            x = nd.position[1]
            y = nd.position[2]
            if hypot(x - target[1], y - target[2]) < tol
                return nd
            end
        end
    end
    return nothing
end

"""
True if `a` and `b` are both vertices of a common triangle in `shells` — i.e.
the segment `a–b` is an edge of the returned mesh.
"""
function _mesh_edge_present(shells, a::Tuple{Float64, Float64}, b::Tuple{Float64, Float64};
                            tol::Float64 = 1e-6)
    for s in shells
        found_a = false
        found_b = false
        for nd in s.nodes
            x = nd.position[1]
            y = nd.position[2]
            hypot(x - a[1], y - a[2]) < tol && (found_a = true)
            hypot(x - b[1], y - b[2]) < tol && (found_b = true)
        end
        found_a && found_b && return true
    end
    return false
end

"""
True if the segment `a–b` is a chain of mesh edges: mesh nodes at `a` and `b`, every
consecutive pair of the mesh nodes on the segment an edge of the returned mesh, and
no link of the chain longer than `max_gap`.
"""
function _segment_meshed(shells, a::Tuple{Float64, Float64}, b::Tuple{Float64, Float64},
                         max_gap::Float64; tol::Float64 = 1e-6)
    on = [(nd.position[1], nd.position[2]) for nd in get_nodes(shells)
          if Asap._point_on_segment((nd.position[1], nd.position[2]), a, b, tol)]
    sort!(on; by = p -> (p[1] - a[1]) * (b[1] - a[1]) + (p[2] - a[2]) * (b[2] - a[2]))
    length(on) >= 2 || return false
    hypot(on[1][1] - a[1], on[1][2] - a[2]) < tol || return false
    hypot(on[end][1] - b[1], on[end][2] - b[2]) < tol || return false
    return all(hypot(on[i + 1][1] - on[i][1], on[i + 1][2] - on[i][2]) <= max_gap * (1 + 1e-9) &&
               _mesh_edge_present(shells, on[i], on[i + 1]) for i in 1:(length(on) - 1))
end

@testset "Constrained Delaunay interior lines" begin

    sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)

    @testset "Rectangular slab — one interior support line" begin
        # 6m x 4m slab. A bent (non-axis-aligned) polyline so we exercise two
        # consecutive segments and avoid accidental grid-line coincidence.
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [6.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)

        line = [(1.0, 1.0), (3.0, 2.5), (5.0, 1.0)]  # NTuple{2,Float64} polyline

        shells = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned,
            target_edge_length = 1.0,
            interior_constrained_lines = [line],
        )

        @test length(shells) > 0

        # Every polyline vertex must be a mesh node …
        for v in line
            @test _node_at(shells, v) !== nothing
        end
        # … and every segment is a chain of mesh edges no longer than the
        # target edge length (A-50: the grid mesh puts nodes along the line).
        for i in 1:(length(line) - 1)
            @test _segment_meshed(shells, line[i], line[i + 1], 1.0)
        end
    end

    @testset "L-shaped slab — multiple support lines" begin
        # Concave L: x∈[0,6],y∈[0,3] plus x∈[0,3],y∈[3,6].
        c = [
            Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
            Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
            Node(ustrip.(u"m", [6.0u"m", 3.0u"m", 0.0u"m"]), :pinned),
            Node(ustrip.(u"m", [3.0u"m", 3.0u"m", 0.0u"m"]), :pinned),
            Node(ustrip.(u"m", [3.0u"m", 6.0u"m", 0.0u"m"]), :pinned),
            Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :pinned),
        ]

        line_a = [(1.0, 1.0), (3.0, 1.5), (5.0, 1.0)]  # in the wide bottom leg
        line_b = [(1.0, 4.0), (2.0, 4.5)]              # in the tall left leg

        shells = Shell(c, sec; edge_support_type = :pinned,
            target_edge_length = 1.0,
            interior_constrained_lines = [line_a, line_b],
        )

        @test length(shells) > 0

        for line in (line_a, line_b)
            for v in line
                @test _node_at(shells, v) !== nothing
            end
            for i in 1:(length(line) - 1)
                @test _segment_meshed(shells, line[i], line[i + 1], 1.0)
            end
        end
    end

    @testset "Support line through a column patch" begin
        # 6m x 4m slab with a stiff column patch centered at (3, 2), and a
        # constrained line running horizontally through the patch interior.
        # The patch vertices sit at y = 1.7 / 2.3, so none is collinear with the
        # y = 2.0 line — the constrained edge must survive and the mesh must build.
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [6.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)

        stiff = ShellSection(; t = 0.5, E = 200e9, ν = 0.3, ρ = 0.0)
        patch = ShellPatch(3.0, 2.0, 0.6, 0.6, stiff; id = :col_patch)

        line = [(1.0, 2.0), (5.0, 2.0)]

        shells = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned,
            target_edge_length = 1.0,
            interior_patches = [patch],
            interior_constrained_lines = [line],
        )

        @test length(shells) > 0
        # Constrained line preserved as a chain of mesh edges despite passing
        # through the patch region.
        @test _segment_meshed(shells, line[1], line[2], 1.0)
        # Patch section was applied to at least one element.
        @test any(s -> s.id == :col_patch, shells)
    end

    @testset "Wall line under a slab — constrained line plus fixity" begin
        # A wall under a slab is a constrained line with supports on the mesh nodes
        # that land on it (register A-50). 8 m × 6 m slab, pinned edges, wall at
        # x = 4 m, uniform pressure q.
        q = 5000.0                       # Pa
        sec_si = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        h = 0.5                          # target edge length, m
        on_wall(nd) = abs(nd.position[1] - 4.0) < 1e-9
        on_edge(nd) = abs(nd.position[1]) < 1e-9 || abs(nd.position[1] - 8.0) < 1e-9 ||
                      abs(nd.position[2]) < 1e-9 || abs(nd.position[2] - 6.0) < 1e-9
        pin(x, y) = Node([x, y, 0.0], :pinned)

        function wall_reaction_fraction(shells)
            nodes = get_nodes(shells)
            model = Model(nodes, shells, [AreaLoad(shells, q)])
            Asap._first_order_state!(model, "test")
            assert_equilibrium(model)
            R = sum(nd.reaction[3] for nd in nodes)
            return R, sum(nd.reaction[3] for nd in nodes if on_wall(nd)), nodes
        end

        # Reference: the half slab 0 ≤ x ≤ 4 with the symmetry condition on x = 4
        # (w, u, v and the slope about y fixed). Supports and load are symmetric
        # about x = 4, so the continuous slab has zero slope there: the same
        # continuum problem, meshed differently.
        function half_reference(refine)
            targets = refine === nothing ? :auto : [Node([4.0, y, 0.0], :free) for y in 0.0:refine:6.0]
            shells = Shell([pin(0, 0), pin(4, 0), pin(4, 6), pin(0, 6)], sec_si; edge_support_type = :pinned,
                           target_edge_length = h, refinement_edge_length = refine,
                           refinement_targets = targets)
            for nd in get_nodes(shells)
                on_wall(nd) && (nd.dof = [false, false, false, true, false, true])
            end
            _, R_wall, _ = wall_reaction_fraction(shells)
            return 2R_wall / (q * 48.0)
        end

        # Strategy B (no refinement): the grid spacing is at most h, so no gap
        # along the line may exceed h. Strategy A (Ruppert, area ≤ 0.433·h_near²
        # near the line, minimum angle 30°): the longest edge of such a triangle
        # is at most √3·h_near (area ≥ c²·sin30°·sin30°/(2·sin120°) for longest
        # edge c), so no gap may exceed √3·h_near.
        for (refine, max_gap) in ((nothing, h), (0.25, sqrt(3) * 0.25))
            wall_line = [[(4.0, 0.0), (4.0, 6.0)]]
            shells = Shell([pin(0, 0), pin(8, 0), pin(8, 6), pin(0, 6)], sec_si; edge_support_type = :pinned,
                           target_edge_length = h, refinement_edge_length = refine,
                           interior_constrained_lines = wall_line,
                           refinement_targets = refine === nothing ? :auto : wall_line)   # lines are refined only when listed as targets (B2 Gate A1, user 15 Dec 2026)
            wall = filter(on_wall, get_nodes(shells))

            # Fixity from the mesher (ported from the deleted interior-supports
            # test): pinned outer edges, every other node free until the caller
            # sets the wall supports.
            @test all(nd.dof == (false, false, false, true, true, true) for nd in get_nodes(shells) if on_edge(nd))
            @test all(all(nd.dof) for nd in get_nodes(shells) if !on_edge(nd))

            # (a) nodes at both ends, no gap longer than the local edge length, and
            # (b) the line is made of triangle edges
            @test _segment_meshed(shells, (4.0, 0.0), (4.0, 6.0), max_gap)

            # (c) supports on the line nodes; reactions carry the whole load, the
            # line does not deflect, and the wall share matches the reference
            for nd in wall
                nd.dof = _with(nd.dof, 1:3, false)
            end
            R, R_wall, nodes = wall_reaction_fraction(shells)
            @test R ≈ q * 48.0 rtol = 1e-9
            @test R_wall / (q * 48.0) ≈ half_reference(refine) rtol = 0.05
        end

        # Free edges stay free: only the corner Nodes carry supports.
        corners = [Node([x, y, 0.0], :fixed) for (x, y) in ((0, 0), (8, 0), (8, 6), (0, 6))]
        shells = Shell(corners, sec_si; target_edge_length = h, edge_support_type = :free,
                       interior_constrained_lines = [[(4.0, 0.0), (4.0, 6.0)]])
        @test all(all(nd.dof) for nd in get_nodes(shells) if !any(nd === c for c in corners))

        # interior support lines were removed (A-50), and the keyword with them (audit C-16)
        @test_throws MethodError Shell(corners, sec_si; edge_support_type = :pinned, interior_support_type = :pinned)
    end

    @testset "Backward compatibility — empty lines" begin
        # With no constrained lines the result must match the pre-existing path.
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [6.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)

        shells_default = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned, target_edge_length = 1.0)
        shells_empty = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned,
            target_edge_length = 1.0,
            interior_constrained_lines = Vector{NTuple{2, Float64}}[],
        )

        @test length(shells_default) == length(shells_empty)
        @test length(shells_default) > 0
    end

    @testset "A line along the outline (A-267): a column zone clipped to the slab edge" begin
        # The left outline edge of the X1 B0 floor (reduced): its vertices are 4e-16 m off
        # collinear, and a column zone clipped to the slab runs along it from the corner.
        # The constrained segment spanned outline vertices off its line by round-off and
        # Ruppert refinement threw "set must be non-empty". The piece along the outline is
        # boundary edges already; its vertices join the boundary.
        sec_si = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        outline = [(12.8016, 22.199600000000004), (-0.25399999999999956, 22.199600000000004),
                   (-0.25399999999999956, 21.57325), (-0.25399999999999967, 20.1168),
                   (-0.25399999999999995, 0.254)]
        xl, ytop, ybot, xr = -0.25399999999999995, 22.199600000000004, 21.164550000000002, 0.78
        zone = [(xl, ytop), (xr, ytop), (xr, ybot), (xl, ybot), (xl, ytop)]
        for lines in ([[(xl, ytop), (xl, ybot)]], [zone])
            nodes = [Node([p[1], p[2], 0.0], :free) for p in outline]
            shells = Shell(nodes, sec_si; target_edge_length = 0.8, edge_support_type = :free,
                           interior_constrained_lines = lines)
            # The mesh tiles the outline (shoelace area, independent of the mesher).
            A = sum(s -> s.area, shells)
            shoelace = abs(sum(k -> outline[k][1] * outline[mod1(k + 1, 5)][2] -
                                    outline[mod1(k + 1, 5)][1] * outline[k][2], 1:5)) / 2
            @test A ≈ shoelace rtol = 1e-12
            # The zone's foot on the outline is a mesh node, and the outline from it to the
            # corner is covered by triangle edges with both ends on the outline.
            pos = [(nd.position[1], nd.position[2]) for nd in get_nodes(shells)]
            @test any(p -> abs(p[1] - xl) < 1e-9 && abs(p[2] - ybot) < 1e-9, pos)
            covered = 0.0
            for s in shells, (a, b) in ((1, 2), (2, 3), (3, 1))
                p, q = s.nodes[a].position, s.nodes[b].position
                (abs(p[1] - xl) < 1e-9 && abs(q[1] - xl) < 1e-9 && min(p[2], q[2]) >= ybot - 1e-9) || continue
                covered += abs(p[2] - q[2])
            end
            @test covered ≈ ytop - ybot rtol = 1e-12
            if lines == [zone]   # the zone's inside edges are mesh edges too
                @test any(s -> count(nd -> abs(nd.position[2] - ybot) < 1e-9 && xl - 1e-9 <= nd.position[1] <= xr + 1e-9, s.nodes) == 2, shells)
            end
        end
    end
end
