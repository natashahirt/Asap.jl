#=
remesh_region: triangulate inside a closed chain of existing Nodes (A3)
=======================================================================

A flat-plate zone is remeshed inside its fixed seam: the chain's Nodes are kept and no
point is added on the chain, so the new triangles splice into the mesh around it.
Checked: each chain segment is an edge of exactly one new triangle; the triangles
tile the chain polygon (area) and each patch (tagged area); two calls give the same
mesh; bad input throws; a regular square chain gives no angle under 20°; a remeshed
zone spliced into a solved plate solves as a fresh model of the same triangles;
`interior_nodes` (A-1087): a column Node is kept as itself, `footprint_links` ties the
rebuilt zone to it, bad interior Nodes throw, and the default leaves the mesh unchanged.
=#

using Test
using Asap
using Asap: get_nodes, remesh_region, shell_shape_ok, footprint_links   # internal (0067: not exported)
using LinearAlgebra

_plan_area(s) = (p = [nd.position for nd in s.nodes];
                 ((p[2][1] - p[1][1]) * (p[3][2] - p[1][2]) -
                  (p[3][1] - p[1][1]) * (p[2][2] - p[1][2])) / 2)    # signed, +z normal

_shoelace(ps) = sum(ps[i][1] * ps[mod1(i + 1, length(ps))][2] -
                    ps[mod1(i + 1, length(ps))][1] * ps[i][2] for i in eachindex(ps)) / 2

"""Closed chain of new Nodes through plan points `ps` (each edge cut into `m` pieces)."""
function _chain(ps, m; z = 0.0)
    out = Node[]
    for i in eachindex(ps), k in 0:(m - 1)
        a, b = ps[i], ps[mod1(i + 1, length(ps))]
        push!(out, Node([a[1] + k / m * (b[1] - a[1]), a[2] + k / m * (b[2] - a[2]), z], :free))
    end
    return push!(out, out[1])
end

"""How many of `shells` have each chain segment as an edge."""
function _segment_uses(shells, chain)
    map(1:(length(chain) - 1)) do i
        a, b = chain[i], chain[i + 1]
        count(s -> any(((s.nodes[j] === a && s.nodes[mod1(j + 1, 3)] === b) ||
                        (s.nodes[j] === b && s.nodes[mod1(j + 1, 3)] === a)) for j in 1:3), shells)
    end
end

"""Total length of the mesh edges of `shells` lying on segment a–b (plan, m)."""
function _edge_length_on(shells, a, b)
    on(p) = (d = Asap._point_segment_distance((p[1], p[2]), a, b)) < 1e-9
    edges = Set{Tuple{UInt64, UInt64}}()
    total = 0.0
    for s in shells, j in 1:3
        p, q = s.nodes[j], s.nodes[mod1(j + 1, 3)]
        k = minmax(objectid(p), objectid(q))
        (k in edges || !on(p.position) || !on(q.position)) && continue
        push!(edges, k)
        total += hypot(q.position[1] - p.position[1], q.position[2] - p.position[2])
    end
    return total
end

@testset "remesh_region" begin
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
    stiff = ShellSection(; t = 0.2, E = 3000e9, ν = 0.2, ρ = 2400.0)
    up = (0.0, 0.0, 1.0)
    amin = deg2rad(20)   # the caller's threshold (user choice: 20°)

    @testset "regular square chain" begin
        chain = _chain([(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)], 8)   # 0.25 m segments
        shells = remesh_region(chain, sec; target_edge_length = 0.25, min_angle = amin)
        @test all(==(1), _segment_uses(shells, chain))
        @test sum(_plan_area, shells) ≈ 4.0 rtol = 1e-12
        @test all(s -> shell_shape_ok(s, deg2rad(20); normal = up), shells)
        @test all(s -> s.id == :shell && s.section.t == 0.2, shells)

        # Slanted chains put grid points next to the chain; the clearance drops them
        # (without it the smallest angle here is 1–8°).
        θ = 0.3
        rotated = [(2 + cos(θ) * x - sin(θ) * y, 2 + sin(θ) * x + cos(θ) * y)
                   for (x, y) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        octagon = [(2 + cos(k * π / 4 + 0.1), 2 + sin(k * π / 4 + 0.1)) for k in 0:7]
        for (ps, m) in ((rotated, 8), (octagon, 3))
            chain = _chain(ps, m)
            shells = remesh_region(chain, sec; target_edge_length = 0.25, min_angle = amin)
            @test all(==(1), _segment_uses(shells, chain))
            @test sum(_plan_area, shells) ≈ _shoelace(ps) rtol = 1e-12
            @test all(s -> shell_shape_ok(s, deg2rad(20); normal = up), shells)
        end
    end

    @testset "min_angle: a mesh that falls short throws" begin
        # A bare 4 m square (four chain segments of 16h) leaves slivers at the corners.
        bare = _chain([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)], 1)
        @test_throws "fail shell_shape_ok with min_angle = 20.0°" remesh_region(bare, sec;
            target_edge_length = 0.25, min_angle = amin)
        # A shape refusal is an analysis error, not bad input: the engine rebuilds (A-1087).
        e = try remesh_region(bare, sec; target_edge_length = 0.25, min_angle = amin) catch x; x end
        @test e isa AsapAnalysisError && e.kind === :zone_shape
        @test e.data.zones == Symbol[] && e.data.min_angle == amin
        @test length(e.data.worst) == 1 && length(e.data.worst[1]) == 3
        @test all(p -> p isa NTuple{3, Float64} && p[3] == 0.0, e.data.worst[1])
        # The same square with chain nodes every h passes.
        shells = remesh_region(_chain([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)], 16), sec;
                               target_edge_length = 0.25, min_angle = amin)
        @test sum(_plan_area, shells) ≈ 16.0 rtol = 1e-12
    end

    @testset "irregular, non-convex, clockwise chain" begin
        ps = [(0.0, 0.0), (0.0, 2.3), (1.1, 2.3), (1.1, 0.9), (2.7, 1.2), (2.4, 0.0)]  # clockwise
        chain = _chain(ps, 5)        # segments 0.46–0.55 m, up to 1.8h: 19° measured, so 15°
        shells = remesh_region(chain, sec; target_edge_length = 0.3, min_angle = deg2rad(15))
        @test all(==(1), _segment_uses(shells, chain))
        @test all(>(0), _plan_area.(shells))                    # counter-clockwise triangles
        @test sum(_plan_area, shells) ≈ abs(_shoelace(ps)) rtol = 1e-12
        corner_ids = Base.IdSet{Node}(chain)
        new_nodes = [nd for s in shells for nd in s.nodes if !(nd in corner_ids)]
        @test all(nd -> nd.position[3] == 0.0 && all(nd.dof), new_nodes)

        # Deterministic: a second call gives the same triangles at the same points.
        again = remesh_region(chain, sec; target_edge_length = 0.3, min_angle = deg2rad(15))
        @test length(again) == length(shells)
        @test all(i -> [nd.position for nd in again[i].nodes] == [nd.position for nd in shells[i].nodes],
                  eachindex(shells))
        @test all(i -> all(k -> (shells[i].nodes[k] in corner_ids) ==
                                (again[i].nodes[k] in corner_ids) &&
                                (!(shells[i].nodes[k] in corner_ids) || shells[i].nodes[k] === again[i].nodes[k]),
                           1:3), eachindex(shells))
    end

    @testset "patches and lines inside the chain" begin
        # 15°: segments of 0.25 m are 1.5h at h = 0.17 (17° measured).
        chain = _chain([(0.0, 0.0), (3.0, 0.0), (3.0, 2.5), (0.0, 2.5)], 12)
        θ = 0.4
        rot = [(1.9 + cos(θ) * x - sin(θ) * y, 1.2 + sin(θ) * x + cos(θ) * y)
               for (x, y) in ((-0.2, -0.3), (0.2, -0.3), (0.2, 0.3), (-0.2, 0.3))]
        patches = [ShellPatch(0.77, 0.81, 0.43, 0.37, stiff; id = :col),
                   ShellPatch(rot, stiff; id = :rot)]
        line = [(0.3, 2.1), (2.6, 1.9)]
        for h in (0.3, 0.17)
            shells = remesh_region(chain, sec; target_edge_length = h, min_angle = deg2rad(15), patches,
                                   constrained_lines = [line])
            @test all(==(1), _segment_uses(shells, chain))
            @test sum(_plan_area, shells) ≈ 7.5 rtol = 1e-12
            @test _edge_length_on(shells, line...) ≈ hypot(2.3, 0.2) rtol = 1e-12   # the line is mesh edges
            @test sum(_plan_area(s) for s in shells if s.id == :col) ≈ 0.43 * 0.37 rtol = 1e-12
            @test sum(_plan_area(s) for s in shells if s.id == :rot) ≈ 0.4 * 0.6 rtol = 1e-12
            @test all(s -> s.section == (s.id == :shell ? sec : stiff), shells)
        end
    end

    @testset "bad input throws" begin
        ps = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
        chain = _chain(ps, 4)
        @test_throws ArgumentError remesh_region(chain[1:end-1], sec; target_edge_length = 0.3, min_angle = amin)  # open
        crossed = copy(chain)
        crossed[5], crossed[9] = crossed[9], crossed[5]                              # bow-tie
        @test_throws ArgumentError remesh_region(crossed, sec; target_edge_length = 0.3, min_angle = amin)
        @test_throws ArgumentError remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin,
                                                 patches = [ShellPatch(3.0, 1.0, 0.4, 0.4, stiff)])   # outside
        @test_throws ArgumentError remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin,     # straddles
                                                 patches = [ShellPatch(2.0, 1.1, 0.4, 0.4, stiff)])
        @test_throws ArgumentError remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin,
                                                 constrained_lines = [[(1.0, 1.0), (2.5, 1.0)]])
        @test_throws "meets the chain" remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin,     # meets the chain between nodes
                                                 constrained_lines = [[(1.0, 1.0), (1.25, 0.0)]])
        # Both ends inside the notched chain, the segment between them leaves it.
        notch = _chain([(0.0, 0.0), (0.0, 2.3), (1.1, 2.3), (1.1, 0.9), (2.7, 1.2), (2.4, 0.0)], 5)
        @test_throws "leaves the slab" remesh_region(notch, sec;
            target_edge_length = 0.3, min_angle = amin, constrained_lines = [[(0.5, 2.0), (2.5, 1.0)]])
        # A line wholly outside the chain was dropped without an error, and a
        # non-finite vertex died on an InexactError (area D, A-66).
        @test_throws "leaves the slab" remesh_region(chain, sec;
            target_edge_length = 0.3, min_angle = amin, constrained_lines = [[(3.0, 1.0), (4.0, 1.0)]])
        @test_throws "non-finite vertex" remesh_region(chain, sec;
            target_edge_length = 0.3, min_angle = amin, constrained_lines = [[(1.0, 1.0), (NaN, 1.0)]])
        # Inside the same chain the line is kept whole.
        inner = [(0.3, 0.3), (1.5, 0.6), (2.2, 0.4)]
        shells = remesh_region(notch, sec; target_edge_length = 0.3, min_angle = amin, constrained_lines = [inner])
        @test _edge_length_on(shells, inner[1], inner[2]) ≈ hypot(1.2, 0.3) rtol = 1e-12
        @test _edge_length_on(shells, inner[2], inner[3]) ≈ hypot(0.7, 0.2) rtol = 1e-12
        off = _chain(ps, 4)
        off[3].position = (off[3].position[1], off[3].position[2], 0.01)             # 1 cm off the plane
        @test_throws ArgumentError remesh_region(off, sec; target_edge_length = 0.3, min_angle = amin)
        @test_throws ArgumentError remesh_region(chain, sec; target_edge_length = 0.0, min_angle = amin)
    end

    @testset "spliced into a solved plate = a fresh model of the same triangles" begin
        q = 5e3
        corners = [Node([0.0, 0.0, 0.0], :pinned), Node([4.0, 0.0, 0.0], :pinned),
                   Node([4.0, 4.0, 0.0], :pinned), Node([0.0, 4.0, 0.0], :pinned)]
        shells = Shell(corners, sec; edge_support_type = :pinned, target_edge_length = 0.5)       # structured: nodes every 0.5 m
        model = Model(get_nodes(shells), shells, Asap.AbstractLoad[AreaLoad(shells, q)])
        Asap._first_order_state!(model, "test")

        # The zone [1, 3]²: its boundary nodes in order, closed.
        at(x, y) = only(nd for nd in model.nodes if hypot(nd.position[1] - x, nd.position[2] - y) < 1e-9)
        ring = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
        chain = Node[]
        for i in 1:4, k in 0:3
            a, b = ring[i], ring[mod1(i + 1, 4)]
            push!(chain, at(a[1] + k / 4 * (b[1] - a[1]), a[2] + k / 4 * (b[2] - a[2])))
        end
        push!(chain, chain[1])
        incenter(s) = all(1 < sum(nd.position[j] for nd in s.nodes) / 3 < 3 for j in 1:2)
        n_zone = count(incenter, model.shell_elements)
        @test n_zone == 32
        new = remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin)
        deleteat!(model.shell_elements, findall(incenter, model.shell_elements))
        append!(model.shell_elements, new)
        model.nodes = get_nodes(model.shell_elements)
        old = model.loads[1]      # 0060: a load is moved by building a new one
        model.loads[1] = AreaLoad(collect(model.shell_elements), old.pressure; direction = old.direction, id = old.id)
        process!(model)
        Asap._first_order_state!(model, "test")
        @test sum(s.area for s in model.shell_elements) ≈ 16.0 rtol = 1e-12

        copies = IdDict(nd => Node([nd.position...], collect(nd.dof); id = nd.id) for nd in model.nodes)
        fresh_shells = [ShellTri3(Tuple(copies[nd] for nd in s.nodes), s.section; id = s.id) for s in model.shell_elements]
        fresh = Model([copies[nd] for nd in model.nodes], fresh_shells,
                      Asap.AbstractLoad[AreaLoad(fresh_shells, q)])
        Asap._first_order_state!(fresh, "test")
        @test norm(model.u - fresh.u) <= 1e-10 * norm(fresh.u)
        @test norm(model.reactions - fresh.reactions) <= 1e-10 * norm(fresh.reactions)
        @test sum(model.reactions[3:6:end]) ≈ q * 16.0 rtol = 1e-10
    end

    @testset "interior_nodes: a column Node kept through a rebuild (A-1087)" begin
        corners = [Node([0.0, 0.0, 0.0], :pinned), Node([4.0, 0.0, 0.0], :pinned),
                   Node([4.0, 4.0, 0.0], :pinned), Node([0.0, 4.0, 0.0], :pinned)]
        plate = Shell(corners, sec; edge_support_type = :pinned, target_edge_length = 0.5)  # nodes every 0.5 m
        at(x, y) = only(nd for nd in get_nodes(plate) if hypot(nd.position[1] - x, nd.position[2] - y) < 1e-9)
        ring = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
        chain = Node[]
        for i in 1:4, k in 0:3
            a, b = ring[i], ring[mod1(i + 1, 4)]
            push!(chain, at(a[1] + k / 4 * (b[1] - a[1]), a[2] + k / 4 * (b[2] - a[2])))
        end
        push!(chain, chain[1])
        col = at(2.0, 2.0)
        pos = col.position
        patch = ShellPatch(2.0, 2.0, 0.4, 0.4, stiff; id = :col)
        new = remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin, patches = [patch],
                            interior_nodes = [col])
        @test any(s -> any(nd -> nd === col, s.nodes), new)          # the same object, not a copy
        @test col.position === pos && col.position == (2.0, 2.0, 0.0) # at its own position
        @test count(nd -> nd === col, get_nodes(new)) == 1
        @test all(==(1), _segment_uses(new, chain))
        @test sum(_plan_area, new) ≈ 4.0 rtol = 1e-12
        @test sum(_plan_area(s) for s in new if s.id == :col) ≈ 0.16 rtol = 1e-12
        links = footprint_links(new, col, patch.vertices)
        @test !isempty(links) && all(l -> l.nodeA === col, links)

        # Spliced into the plate: the column Node is one model node and the model solves.
        incenter(s) = all(1 < sum(nd.position[j] for nd in s.nodes) / 3 < 3 for j in 1:2)
        spliced = [filter(!incenter, plate); new]
        model = Model(get_nodes(spliced), spliced, Asap.AbstractLoad[AreaLoad(spliced, 5e3)])
        @test count(nd -> nd === col, model.nodes) == 1
        append!(model.links, links)
        Asap._first_order_state!(model, "test")
        @test sum(model.reactions[3:6:end]) ≈ 5e3 * 16.0 rtol = 1e-10

        # Refusals, each naming the node and its position.
        rr(nds; kw...) = remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin,
                                       interior_nodes = nds, kw...)
        @test_throws r"at \(5\.0, 2\.0, 0\.0\) m is not strictly inside" rr([Node([5.0, 2.0, 0.0], :free)])
        @test_throws r"at \(3\.0, 2\.2, 0\.0\) m is not strictly inside" rr([Node([3.0, 2.2, 0.0], :free)])  # on the chain
        @test_throws r"is not strictly inside" rr([chain[3]])                                                    # a chain Node
        @test_throws r"at \(2\.999999.*, 2\.2, 0\.0\) m is not strictly inside" rr([Node([3.0 - 5e-7, 2.2, 0.0], :free)])  # within 1e-6 m
        @test_throws r"at \(2\.0, 2\.2, 0\.0\) m is on a patch or region outline" rr([Node([2.0, 2.2, 0.0], :free)];
            patches = [patch])
        @test_throws r"at \(1\.5, 1\.7, 0\.0\) m is on a patch or region outline" rr([Node([1.5, 1.7, 0.0], :free)];
            regions = [ShellRegion([(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)]; id = :r, family = :f)])
        @test_throws r"at \(2\.0, 2\.0, 0\.0\) m is given twice" rr([col, col])
        @test_throws r"nodes closer than 1e-6 m share a mesh point" rr([col, Node([2.0 + 5e-7, 2.0, 0.0], :free)])
        @test_throws r"not on the shell plane" rr([Node([2.0, 2.0, 0.01], :free)])

        # An off-centre column is meshed (critic of 5d064ad: grid points 0.3h from the Node
        # threw 20° at 16–32 of these 81 positions per h; _NODE_CLEARANCE = 0.5).
        for h in (0.35, 0.3, 0.25, 0.2), ox in range(-0.2, 0.2; length = 9), oy in range(-0.2, 0.2; length = 9)
            nd = Node([2.0 + ox, 2.0 + oy, 0.0], :free)
            sh = remesh_region(chain, sec; target_edge_length = h, min_angle = 1e-6, interior_nodes = [nd])
            @test all(s -> shell_shape_ok(s, amin; normal = up), sh) && any(s -> any(x -> x === nd, s.nodes), sh)
        end

        # A Node welded away by a sliver throws (it is protected), never vanishes: two
        # Nodes 1.5e-6 m apart (outside the 1e-6 m merge) in a 4 cm zone.
        tiny = _chain([(0.0, 0.0), (0.04, 0.0), (0.04, 0.04), (0.0, 0.04)], 4)
        @test_throws r"in no mesh triangle \(welded to the node" remesh_region(tiny, sec; target_edge_length = 0.01,
            min_angle = 1e-6, interior_nodes = [Node([0.02, 0.02, 0.0], :free), Node([0.02 + 1.5e-6, 0.02, 0.0], :free)])

        # The default: an empty interior_nodes gives the mesh of a call without it.
        key(sh) = [([nd.position for nd in s.nodes], [nd in Base.IdSet{Node}(chain) for nd in s.nodes]) for s in sh]
        @test isequal(key(remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin, patches = [patch])),
                      key(remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin, patches = [patch],
                                        interior_nodes = Node[])))
    end

    @testset "interior_nodes on constrained lines are line vertices (A-1087 amendment)" begin
        # The engine's column Nodes sit on cell and panel lines (sp_problem, 2×2 bays): the
        # line is split at the Node, so its mesh edges run exactly through the Node.
        chain = _chain([(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)], 4)   # chain Nodes every 0.5 m
        on(p, a, b) = Asap._point_segment_distance((p[1], p[2]), a, b) < 1e-9
        # an edge from `nd` along a → b (a mesh edge of the line ends at the Node)
        leaves(shells, nd, a, b) = any(s -> any(j -> (s.nodes[j] === nd && on(s.nodes[mod1(j + 1, 3)].position, a, b)) ||
                                                    (s.nodes[mod1(j + 1, 3)] === nd && on(s.nodes[j].position, a, b)), 1:3), shells)

        # At the crossing of two lines that run chain Node to chain Node; one line has a
        # vertex 5e-7 m off the Node, which merges onto it.
        col = Node([2.0, 2.0, 0.0], :fixed)
        lines = [[(1.0, 2.0), (2.0 + 5e-7, 2.0), (3.0, 2.0)], [(2.0, 1.0), (2.0, 3.0)]]
        for h in (0.3, 0.25)
            sh = remesh_region(chain, sec; target_edge_length = h, min_angle = amin, constrained_lines = lines,
                               interior_nodes = [col])
            @test count(nd -> nd === col, get_nodes(sh)) == 1 && col.position == (2.0, 2.0, 0.0)
            c = (2.0, 2.0)
            for e in ((1.0, 2.0), (3.0, 2.0), (2.0, 1.0), (2.0, 3.0))   # each half-line: whole, and ending at the Node
                @test _edge_length_on(sh, e, c) ≈ 1.0 rtol = 1e-12
                @test leaves(sh, col, c, e)
            end
            cells = [ShellRegion([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]; id = Symbol(:c, x, y), family = :cells)
                     for x in (1.0, 2.0) for y in (1.0, 2.0)]
            fam = Asap.region_triangles(sh, cells)[:cells]
            for k in 1:4
                @test sum(_plan_area(sh[e]) for e in findall(==(k), fam)) ≈ 1.0 rtol = 1e-12
            end
            @test sum(_plan_area, sh) ≈ 4.0 rtol = 1e-12
            @test all(s -> shell_shape_ok(s, amin; normal = up), sh)
        end

        # On one slanted line, away from any crossing and any vertex.
        nd = Node([1.6, 1.6, 0.0], :free)
        sh = remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin,
                           constrained_lines = [[(1.0, 1.0), (3.0, 3.0)]], interior_nodes = [nd])
        @test count(x -> x === nd, get_nodes(sh)) == 1
        @test _edge_length_on(sh, (1.0, 1.0), (1.6, 1.6)) ≈ hypot(0.6, 0.6) rtol = 1e-12
        @test _edge_length_on(sh, (1.6, 1.6), (3.0, 3.0)) ≈ hypot(1.4, 1.4) rtol = 1e-12
        @test leaves(sh, nd, (1.6, 1.6), (1.0, 1.0)) && leaves(sh, nd, (1.6, 1.6), (3.0, 3.0))
        @test sum(_plan_area, sh) ≈ 4.0 rtol = 1e-12

        # A Node 4e-7 m off a line (round-off in the caller's coordinates) is still its
        # vertex: the line bends through the Node, with no sliver beside it.
        for (nd, line) in ((Node([1.7, 2.0 + 4e-7, 0.0], :free), [(1.0, 2.0), (3.0, 2.0)]),
                           (Node([1.6, 1.6 + 4e-7, 0.0], :free), [(1.0, 1.0), (3.0, 3.0)]))
            sh = remesh_region(chain, sec; target_edge_length = 0.3, min_angle = amin,
                               constrained_lines = [line], interior_nodes = [nd])
            p = (nd.position[1], nd.position[2])
            near(q, a, b) = Asap._point_segment_distance((q[1], q[2]), a, b) < 1e-6
            @test any(s -> any(j -> s.nodes[j] === nd && near(s.nodes[mod1(j + 1, 3)].position, line...) &&
                                    s.nodes[mod1(j + 1, 3)].position[1] < p[1], 1:3) ||
                               any(j -> s.nodes[mod1(j + 1, 3)] === nd && near(s.nodes[j].position, line...) &&
                                        s.nodes[j].position[1] < p[1], 1:3), sh)      # a line edge to the left
            @test any(s -> any(j -> s.nodes[j] === nd && near(s.nodes[mod1(j + 1, 3)].position, line...) &&
                                    s.nodes[mod1(j + 1, 3)].position[1] > p[1], 1:3) ||
                               any(j -> s.nodes[mod1(j + 1, 3)] === nd && near(s.nodes[j].position, line...) &&
                                        s.nodes[j].position[1] > p[1], 1:3), sh)      # and to the right
            @test sum(_plan_area, sh) ≈ 4.0 rtol = 1e-12
        end
    end
end
