#=
Interior Nodes Tests
====================

Tests for Shell() with interior_nodes parameter.
Verifies that actual Node objects can be embedded in shell mesh for true structural connectivity.
=#

using Test
using Asap
using Unitful

@testset "Interior Nodes - Shared Node Objects" begin
    
    @testset "Basic interior node embedding" begin
        # Create a 4m × 4m shell with an interior column node at (2m, 2m)
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Asap.Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Asap.Node(ustrip.(u"m", [4.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4 = Asap.Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        
        # Interior column top node - this is the key: we want THIS node in the mesh
        interior_col_top = Asap.Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :free)
        
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        
        # Create shells with interior node embedded
        shells = Asap.Shell((n1, n2, n3, n4), sec;
            interior_nodes = [interior_col_top],
            edge_support_type = :pinned
        )
        
        @test length(shells) >= 4  # Should have multiple shell elements
        
        # Verify the interior node is actually in the shell mesh
        all_nodes = Asap.get_nodes(shells)
        @test interior_col_top in all_nodes  # Same object identity!
        
        # Verify node position is at (2, 2)
        interior_node_found = filter(n -> begin
            x = n.position[1]
            y = n.position[2]
            abs(x - 2.0) < 0.01 && abs(y - 2.0) < 0.01
        end, all_nodes)
        
        @test length(interior_node_found) == 1
        @test interior_node_found[1] === interior_col_top  # Same object!
    end
    
    @testset "Multiple interior nodes" begin
        # 6m × 6m shell with 2 interior column nodes
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Asap.Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Asap.Node(ustrip.(u"m", [6.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        n4 = Asap.Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        
        # Two interior nodes
        col_top_1 = Asap.Node(ustrip.(u"m", [2.0u"m", 3.0u"m", 0.0u"m"]), :free)
        col_top_2 = Asap.Node(ustrip.(u"m", [4.0u"m", 3.0u"m", 0.0u"m"]), :free)
        
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        
        shells = Asap.Shell((n1, n2, n3, n4), sec;
            interior_nodes = [col_top_1, col_top_2],
            edge_support_type = :pinned
        )
        
        all_nodes = Asap.get_nodes(shells)
        
        # Both interior nodes should be the exact same objects
        @test col_top_1 in all_nodes
        @test col_top_2 in all_nodes
        @test col_top_1 === filter(n -> n === col_top_1, all_nodes)[1]
        @test col_top_2 === filter(n -> n === col_top_2, all_nodes)[1]
    end
    
    @testset "Mixed model - frame + shell with shared nodes" begin
        # This tests true structural connectivity: column shares node with shell
        
        # Column base (fixed) and top (shared with shell)
        col_base = Asap.Node(ustrip.(u"m", [2.0u"m", 2.0u"m", -3.0u"m"]), :fixed)
        col_top = Asap.Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :free)  # Shared!
        
        # Shell corners (pinned at edges)
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Asap.Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Asap.Node(ustrip.(u"m", [4.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4 = Asap.Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        
        # Column section
        col_sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 0.001, Iy = 0.001, J = 0.002, ρ = 7850
        )
        column = Asap.Element(col_base, col_top, col_sec)
        
        # Shell with col_top as interior node
        shell_sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400)
        shells = Asap.Shell((n1, n2, n3, n4), shell_sec;
            interior_nodes = [col_top],
            edge_support_type = :free  # Edges free - only column supports interior
        )
        
        # Load on shell (downward pressure)
        pressure = 5000.0u"Pa"
        area_load = Asap.AreaLoad(shells, ustrip(u"Pa", pressure); direction=(0.0, 0.0, -1.0))
        
        # Create mixed model with shared node
        all_nodes = unique([col_base, col_top, n1, n2, n3, n4, Asap.get_nodes(shells)...])
        model = Asap.Model(all_nodes, [column], shells, [area_load])
        
        @test Asap.is_mixed(model)
        
        # Process and solve
        Asap.process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Key test: verify col_top deflects (connected to shell via shared node)
        z_idx = col_top.globalID[3]
        z_disp = model.u[z_idx]
        @test abs(z_disp) > 0  # Should have some vertical displacement from load
        
        # Verify edge corners don't move much (they're free but shell is connected to them)
        # The interior node should be the primary load path to the column
    end
    
    @testset "A second Node on an occupied mesh point throws; the same Node is accepted" begin
        # Nodes closer than 1e-6 m share one mesh point. A distinct second Node
        # there used to be left out of the mesh silently, so it was not connected
        # to the shell (the docstring promises the interior Nodes themselves are
        # used). Now it throws; passing the same Node twice is fine.
        corners() = (Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
                     Asap.Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
                     Asap.Node(ustrip.(u"m", [4.0u"m", 4.0u"m", 0.0u"m"]), :pinned),
                     Asap.Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned))
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        for kw in ((;), (; refinement_edge_length = 0.5))
            c = corners()
            dup = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)      # on corner c[1]
            @test_throws r"nodes closer than 1e-6 m share a mesh point" Asap.Shell(
                c, sec; edge_support_type = :pinned, interior_nodes = [dup], kw...)
            c = corners()
            @test c[1] in Asap.get_nodes(Asap.Shell(c, sec; edge_support_type = :pinned, interior_nodes = [c[1]], kw...))
            a = Asap.Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :free)
            b = Asap.Node(ustrip.(u"m", [(2.0 + 9e-7)u"m", 2.0u"m", 0.0u"m"]), :free)
            @test_throws r"is [89]\.\d+e-7 m from the node at" Asap.Shell(
                corners(), sec; edge_support_type = :pinned, interior_nodes = [a, b], kw...)
            # Ruppert refinement (every Delaunay mesh since user, 13 Dec 2026, area D Q3) makes a
            # sliver between two interior points this close (and at 1e-5 m); its
            # corners are welded, and that Node used to be lost silently.
            for d in (1.1e-6, 1e-5)
                b = Asap.Node(ustrip.(u"m", [(2.0 + d)u"m", 2.0u"m", 0.0u"m"]), :free)
                @test_throws r"is in no mesh triangle" Asap.Shell(
                    corners(), sec; edge_support_type = :pinned, interior_nodes = [a, b], kw...)
            end
            @test Asap.get_nodes(Asap.Shell(corners(), sec; edge_support_type = :pinned, interior_nodes = [a, a], kw...)) |>
                  ns -> count(n -> n === a, ns) == 1
        end
        # A caller Node the mesh leaves out throws: outside the boundary, inside
        # a hole, or welded away (here the corner, through refinement slivers to an
        # interior Node 1.13e-4 m from it).
        for (kw, inner) in (((;), (5.0, 2.0)), ((;), (2.0, 2.0)),
                            ((; refinement_edge_length = 0.5), (8e-5, 8e-5)))
            nd = Asap.Node(ustrip.(u"m", [inner[1] * u"m", inner[2] * u"m", 0.0u"m"]), :free)
            h = inner == (2.0, 2.0) ? (; holes = [[(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)]]) : (;)
            @test_throws r"is in no mesh triangle" Asap.Shell(corners(), sec; edge_support_type = :pinned,
                interior_nodes = [nd], kw..., h...)
        end
    end
    
    @testset "A Node on the outer edge is a boundary vertex" begin
        # A caller's Node (an edge column) within 1e-6 m of an outer edge is kept by
        # the mesher. The outer boundary curve used to run through the corners only,
        # so such a Node a hair outside the outline was cut away with the exterior:
        # silently not connected to the slab, and a throw since the kept-node check.
        # It is now a boundary vertex at its own coordinates.
        L, W = 4.0, 3.0
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        corners() = Tuple(Asap.Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), :pinned)
                          for (x, y) in ((0.0, 0.0), (L, 0.0), (L, W), (0.0, W)))
        builders = (
            (z = (x, y) -> 0.0,
             mesh = (c, nds; kw...) -> Asap.Shell(c, sec; edge_support_type = :pinned, interior_nodes = nds, kw...)),)
        # Plan area of a triangle (m²), and its shape quality 4√3·A / Σ edge² in plan
        # (1 equilateral, 0 flat): a sub-µm kink in the boundary must not leave slivers.
        function tri_area(el)
            p, q, r = (nd.position for nd in el.nodes)
            abs((q[1] - p[1]) * (r[2] - p[2]) - (r[1] - p[1]) * (q[2] - p[2])) / 2
        end
        function quality(el)
            p, q, r = (nd.position for nd in el.nodes)
            e2(a, b) = (a[1] - b[1])^2 + (a[2] - b[2])^2
            4sqrt(3) * tri_area(el) / (e2(p, q) + e2(q, r) + e2(r, p))
        end
        plan_area(shells) = sum(tri_area, shells)
        # A boundary vertex at distance δ off an edge of length ℓ moves the boundary
        # by a triangle on a base of at most ℓ (its two neighbours on the edge) and
        # height |δ|: the meshed area differs from L·W by at most ℓ·|δ|/2. The extra
        # 1e-12 m² covers rounding in summing a few hundred triangle areas of order 4 m.
        area_ok(shells, ℓδ) = abs(plan_area(shells) - L * W) <= ℓδ / 2 + 1e-12
        function check(b, kw, pts)   # pts: (x, y, ℓ·|δ|) per Node
            nds = [Asap.Node(ustrip.(u"m", [x * u"m", y * u"m", b.z(x, y) * u"m"]), :free) for (x, y, _) in pts]
            shells = b.mesh(corners(), nds; kw...)
            ns = Asap.get_nodes(shells)
            @test all(nd -> any(m -> m === nd, ns), nds)
            @test all(((nd, (x, y, _)),) -> nd.position == (x, y, b.z(x, y)), zip(nds, pts))
            @test area_ok(shells, sum(p[3] for p in pts))
            @test minimum(quality, shells) > 0.1
        end
        for b in builders, kw in ((;), (; refinement_edge_length = 0.3))
            # δ along the outward normal of the edge y = 0 (+ outward), at the
            # edge midpoint and 0.05 m from the corner.
            for δ in (0.0, 1e-12, -1e-12, 1e-9, -5e-7), x in (L / 2, 0.05)
                check(b, kw, [(x, -δ, L * abs(δ))])
            end
            # Two Nodes on one edge, passed out of order along it.
            check(b, kw, [(3.0, 5e-7, L * 5e-7), (1.0, -1e-9, L * 1e-9)])
            # One Node on each of two edges (y = 0 and x = L).
            check(b, kw, [(2.0, -1e-9, L * 1e-9), (L + 5e-7, 1.5, W * 5e-7)])
            # Beyond the 1e-6 m tolerance the Node is outside the slab: it throws.
            nd = Asap.Node(ustrip.(u"m", [2.0u"m", -2e-6u"m", b.z(2.0, -2e-6) * u"m"]), :free)
            @test_throws r"is in no mesh triangle" b.mesh(corners(), [nd]; kw...)
        end
        # A Node on an edge of a 5 m × 3 m outline at 0.8 m: it is a vertex of the
        # edge and no triangle is a sliver. (The count of edge points, 9 on the
        # deleted grid path, is Ruppert's choice now: user, 13 Dec 2026, area D Q3.)
        vc() = Tuple(Asap.Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), :pinned)
                     for (x, y) in ((0.0, 0.0), (5.0, 0.0), (5.0, 3.0), (0.0, 3.0)))
        for b in builders, δ in (0.0, -1e-9, 1e-9)
            nd = Asap.Node(ustrip.(u"m", [(5.0 + δ) * u"m", 1.5u"m", 0.0u"m"]), :free)
            shells = b.mesh(vc(), [nd]; target_edge_length = 0.8)
            @test any(m -> m === nd, Asap.get_nodes(shells))
            @test minimum(quality, shells) > 0.1
        end
        # Structural: corners pinned, generated edge nodes free, an edge column
        # pinned 1e-9 m outside the edge y = 0. Under uniform pressure the reactions
        # sum to the load on the meshed area, and the column carries part of it.
        for kw in ((;), (; refinement_edge_length = 0.3))
            col = Asap.Node(ustrip.(u"m", [2.0u"m", -1e-9u"m", 0.0u"m"]), :pinned)
            c = corners()
            shells = Asap.Shell(c, sec; interior_nodes = [col], edge_support_type = :free, kw...)
            p = 5000.0   # Pa
            load = Asap.AreaLoad(shells, ustrip(u"Pa", p * u"Pa"); direction = (0.0, 0.0, -1.0))
            model = Asap.Model(Asap.get_nodes(shells), shells, Asap.AbstractLoad[load])
            Asap._first_order_state!(model, "test")
            Rz = sum(nd.reaction[3] for nd in model.nodes)
            @test Rz ≈ p * plan_area(shells) rtol = 1e-9
            @test col.reaction[3] > 0.05 * p * L * W
        end
    end
    
    @testset "Every generated outer-edge point is a boundary vertex" begin
        # Edge points were generated as p1·(1−t) + p2·t, which rounds off the edge
        # (x = 5.000000000000001 on x = 5), and the outer curve ran corner to corner,
        # so a point a hair outside was cut away: a pinned edge lost supports, a
        # vault grew zero-area fins. Now p1 + t·(p2 − p1) (exact on an axis-aligned
        # edge) and the outer curve runs through every point on its edges.
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        mk(b) = [Asap.Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), :pinned) for (x, y) in b]
        on_edge(nd, b) = Asap._is_on_boundary_edge((nd.position[1], nd.position[2]), b, 1e-6)
        function quality3d(el)   # 4√3·A / Σ edge², in 3D
            p, q, r = (collect(nd.position) for nd in el.nodes)
            a = 0.5 * hypot((q[2] - p[2]) * (r[3] - p[3]) - (q[3] - p[3]) * (r[2] - p[2]),
                            (q[3] - p[3]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[3] - p[3]),
                            (q[1] - p[1]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[1] - p[1]))
            4sqrt(3) * a / (sum(abs2, q - p) + sum(abs2, r - q) + sum(abs2, p - r))
        end
        # Every mesh point on the outline is pinned, there are points between the
        # corners, and equilibrium holds under uniform pressure. (On the deleted grid
        # path each edge had n = ceil(longest bounding-box side / h) pieces, 4n
        # vertices; Ruppert places them now: user, 13 Dec 2026, area D Q3.)
        # (a) rectangles with a centre Node (Delaunay path); (b) a parallelogram and
        # a general quad, whose skew edges round off whatever the formula.
        for (b, h) in (([(0.0, 0.0), (2.53, 0.0), (2.53, 2.0), (0.0, 2.0)], 0.3),
                       ([(0.0, 0.0), (5.0, 0.0), (5.0, 3.0), (0.0, 3.0)], 0.8),
                       ([(0.0, 0.0), (8.0, 0.0), (10.0, 6.0), (2.0, 6.0)], 0.4),
                       ([(0.0, 0.0), (7.0, 0.4), (6.3, 5.0), (0.9, 5.3)], 0.5))
            xs, ys = extrema(p[1] for p in b), extrema(p[2] for p in b)
            mid = Asap.Node(ustrip.(u"m", [sum(p[1] for p in b) / 4 * u"m", sum(p[2] for p in b) / 4 * u"m", 0.0u"m"]), :free)
            shells = Asap.Shell(mk(b), sec; interior_nodes = [mid], target_edge_length = h,
                                edge_support_type = :pinned)
            ns = Asap.get_nodes(shells)
            @test count(nd -> on_edge(nd, b), ns) == count(nd -> !nd.dof[3], ns) > 4
            m = Asap.Model(ns, shells, Asap.AbstractLoad[Asap.AreaLoad(shells, ustrip(u"Pa", 5000.0u"Pa"); direction = (0.0, 0.0, -1.0))])
            Asap._first_order_state!(m, "test")
            @test sum(nd.reaction[3] for nd in m.nodes) ≈ 5000.0 * sum(el.area for el in shells) rtol = 1e-9
            # Rectangular plans (checked on the deleted VaultShell, the same 2-D mesh): no fin.
            b[2][2] == b[1][2] && b[3][1] == b[2][1] || continue
            @test minimum(quality3d, shells) > 0.1
        end
        # (a) A 2.0 m × 3.06 m plate on four pinned corners, free edges: no fin, and
        # the mesh is symmetric under a half turn, so diagonal corners carry equal
        # reactions to rounding (on the deleted vault mesher they differed by 0.1–0.3 %).
        for h in (0.3, 0.5)
            c = mk([(0.0, 0.0), (2.0, 0.0), (2.0, 3.06), (0.0, 3.06)])
            vs = Asap.Shell(c, sec; target_edge_length = h, edge_support_type = :free)
            @test minimum(quality3d, vs) > 0.1
            m = Asap.Model(Asap.get_nodes(vs), vs, Asap.AbstractLoad[Asap.AreaLoad(vs, ustrip(u"Pa", 5000.0u"Pa"); direction = (0.0, 0.0, -1.0))])
            Asap._first_order_state!(m, "test")
            R = [nd.reaction[3] for nd in c]
            @test R[1] ≈ R[3] rtol = 1e-9
            @test R[2] ≈ R[4] rtol = 1e-9
        end
    end
    
    @testset "A Node within 1e-6 m of two edges goes on one of them" begin
        # Next to a corner a Node can be within 1e-6 m of both edges while more than
        # 1e-6 m from the corner. Listed on both edges it made the boundary cross
        # itself: a 10° corner threw, an L's reflex corner got a spike (or a
        # BoundsError with refinement). It goes on the nearer edge only; the mesh
        # area moves by at most the kink triangle, under ℓ·1e-6/2 ≤ 2e-6 m².
        sec = Asap.ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        mk(b) = [Asap.Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), :pinned) for (x, y) in b]
        area(b) = abs(sum(b[i][1] * b[mod1(i + 1, end)][2] - b[mod1(i + 1, end)][1] * b[i][2] for i in eachindex(b))) / 2
        θ = deg2rad(10.0)
        acute = [(0.0, 0.0), (4.0, 0.0), (4cos(θ), 4sin(θ))]
        L = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)]
        # The 10° corner: Ruppert refinement (every Delaunay mesh since user, 13 Dec 2026, area D Q3)
        # cannot grade into an input angle under 60° with a Node 1e-3 m or closer to
        # its apex; it throws, naming the Node (as the refined path did at fca7770).
        for d in (2e-6, 4e-6, 1e-5, 1e-3)
            nd = Asap.Node(ustrip.(u"m", [d * cos(θ / 2) * u"m", d * sin(θ / 2) * u"m", 0.0u"m"]), :free)
            @test_throws r"is in no mesh triangle" Asap.Shell(mk(acute), sec; edge_support_type = :pinned, interior_nodes = [nd], target_edge_length = 0.5)
        end
        cases = Any[(L, (2.0 + 0.9e-6, 2.0 + 0.9e-6), kw) for kw in ((;), (; refinement_edge_length = 0.2))]
        for (b, p, kw) in cases
            nd = Asap.Node(ustrip.(u"m", [p[1] * u"m", p[2] * u"m", 0.0u"m"]), :free)
            shells = Asap.Shell(mk(b), sec; edge_support_type = :pinned, interior_nodes = [nd], target_edge_length = 0.5, kw...)
            @test any(m -> m === nd, Asap.get_nodes(shells))
            @test abs(sum(el.area for el in shells) - area(b)) <= 2e-6
        end
    end
    
end

println("Interior nodes tests completed!")
