#=
Edge band zone move: parallel rays, a moving free edge, loops meeting on it (register A-1076)
============================================================================================

The A-191 ring map (test_zone_move.jl) with a direction in place of the centre: a strip along a
slab's free edge, merged with the edge columns' zones (deci-d99d1805; 0090 D366: the slab edge
follows the widest column face on its run). Same contract: X = W V, W frozen at build, so
dX/dp = W dV/dp exactly.

Fixture: a 6 m × (3.5 + c/2) m slab, free on every side, held by two fixed column nodes at
(1.5, 3.5) and (4.5, 3.5) on its top run. Each column has a c × c footprint (a stiff patch) and
a d/2 section open to the edge (D = 0.15 m beyond the footprint's sides and bottom, to the
slab edge). Two band zones, left (x 0..3) and right (x 3..6), each from y = 2.4 to the free
edge at the top; the seam x = 3 is owned by the left zone. Growing the columns from c to c'
moves the top edge from 3.5 + c/2 to 3.5 + c'/2: every zone node moves, the rest of the slab
does not.
=#

using Test
using Asap
using Asap: compliance_gradient, move_zones!, zone_map   # internal (0067: not exported)
using LinearAlgebra
using ForwardDiff

const _ZB_SEC = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
const _ZB_HEAD = ShellSection(; t = 1.0, E = 30e9, ν = 0.2, ρ = 0.0)
const _ZB_CRIT = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)    # the d/2 section: a patch of its own
const _ZB_D = 0.15
const _ZB_Y0 = 2.4                                                      # the zones' fixed inner edge
const _ZB_X = (1.5, 4.5)

_zb_top(c) = 3.5 + c / 2
_zb_foot(x, c) = [(x - c / 2, 3.5 - c / 2), (x + c / 2, 3.5 - c / 2), (x + c / 2, 3.5 + c / 2), (x - c / 2, 3.5 + c / 2)]
# the d/2 section, open to the edge: its top is the slab edge `top`
_zb_crit(x, c, top) = [(x - c / 2 - _ZB_D, 3.5 - c / 2 - _ZB_D), (x + c / 2 + _ZB_D, 3.5 - c / 2 - _ZB_D),
                       (x + c / 2 + _ZB_D, top), (x - c / 2 - _ZB_D, top)]
# zone outlines, edges 1 bottom, 2 right, 3 top (free), 4 left; the left zone's edges 2 and 4 are seams it owns
_zb_out(i, top) = [(3.0 * (i - 1), _ZB_Y0), (3.0 * i, _ZB_Y0), (3.0 * i, top), (3.0 * (i - 1), top)]
_zb_loops(cA, cB, top) = [[_zb_foot(_ZB_X[1], cA), _zb_crit(_ZB_X[1], cA, top), _zb_out(1, top)],
                          [_zb_foot(_ZB_X[2], cB), _zb_crit(_ZB_X[2], cB, top), _zb_out(2, top)]]
_zb_slab(top) = [(0.0, 0.0), (6.0, 0.0), (6.0, top), (0.0, top)]
_zb_regions(top) = [ShellRegion(_zb_out(1, top); id = :zA, family = :bands),
                    ShellRegion(_zb_out(2, top); id = :zB, family = :bands),
                    ShellRegion([(0.0, 0.0), (6.0, 0.0), (6.0, _ZB_Y0), (0.0, _ZB_Y0)]; id = :rest, family = :bands)]

# The run's edge follows its widest column face (0090 D366)
_zb_edge(cA, cB) = _zb_top(max(cA, cB))

function _zb_model(cA, cB; h = 0.5, hn = 0.1, processed = true)
    top = _zb_edge(cA, cB)
    cols = [Node([x, 3.5, 0.0], :fixed) for x in _ZB_X]
    patches = ShellPatch[]
    for (i, (x, c)) in enumerate(zip(_ZB_X, (cA, cB)))
        push!(patches, ShellPatch(_zb_crit(x, c, top), (x, 3.5), _ZB_CRIT; id = Symbol(:crit, i)))
        push!(patches, ShellPatch(_zb_foot(x, c), (x, 3.5), _ZB_HEAD; id = Symbol(:head, i)))
    end
    corners = [Node([p[1], p[2], 0.0], :free) for p in _zb_slab(top)]
    shells = Shell(corners, _ZB_SEC; edge_support_type = :free, target_edge_length = h, refinement_edge_length = hn,
                   interior_nodes = cols, interior_patches = patches, regions = _zb_regions(top))
    m = Model(Node[], shells, AbstractLoad[])
    processed && process!(m)
    return m, shells
end

_zb_zones(shells, cA, cB; kw...) = begin
    L = _zb_loops(cA, cB, _zb_edge(cA, cB))
    [zone_map(shells, (_ZB_X[1], 3.5), L[1]; id = :bandA, direction = (0.0, 1.0), free = [3], seams = [2, 4], kw...),
     zone_map(shells, (_ZB_X[2], 3.5), L[2]; id = :bandB, direction = (0.0, 1.0), free = [3], seams = [2], kw...)]
end

_zb_moves(zones, cA, cB) = (L = _zb_loops(cA, cB, _zb_edge(cA, cB)); [zones[1] => L[1], zones[2] => L[2]])

_zb_compliance(m, shells) = begin
    basis = [AbstractLoad[AreaLoad(shells, 5.0e3)]]
    f = factor_stiffness(m); F = load_matrix(m, f, basis); U = solve(f, F)
    dot(F[:, 1], U[:, 1]), f, U, basis
end

_zb_pos(m) = [n.position for n in m.nodes]

@testset "Edge band zone move (A-1076)" begin
    cA = cB = 0.4
    m, shells = _zb_model(cA, cB)
    zones = _zb_zones(shells, cA, cB)
    zA, zB = zones
    top0 = _zb_edge(cA, cB)

    @testset "the band map reproduces the mesh and is an affine combination" begin
        for z in zones
            V = [[z.centre[1]; [p[1] for l in z.loops for p in l]] [z.centre[2]; [p[2] for l in z.loops for p in l]]]
            X = z.W * V
            @test maximum(i -> hypot(X[i, 1] - z.nodes[i].position[1], X[i, 2] - z.nodes[i].position[2]),
                          eachindex(z.nodes)) <= 1e-12
            @test all(≈(1.0; atol = 1e-12), sum(z.W; dims = 2))
            @test maximum(i -> count(!iszero, z.W[i, :]), eachindex(z.nodes)) <= 4
        end
    end

    @testset "every node above the zones' inner edge is owned by exactly one zone" begin
        # the free edge, the slab's side edges and the shared seam included; the inner edge (y = 2.4) is not
        above = Set(objectid(n) for n in m.nodes if n.position[2] > _ZB_Y0 + 1e-9)
        a, b = Set(objectid.(zA.nodes)), Set(objectid.(zB.nodes))
        @test isempty(a ∩ b)
        @test a ∪ b == above
        @test count(n -> abs(n.position[2] - top0) < 1e-9, m.nodes) >= 12      # the free edge is meshed
        @test any(n -> abs(n.position[1] - 3.0) < 1e-9 && n.position[2] > _ZB_Y0 + 1e-9, zA.nodes)   # the seam is A's
        @test !any(n -> abs(n.position[1] - 3.0) < 1e-9 && n.position[2] > _ZB_Y0 + 1e-9, zB.nodes)
        # nodes on the zones' fixed inner edge stay out
        @test !any(n -> abs(n.position[2] - _ZB_Y0) < 1e-9, vcat(zA.nodes, zB.nodes))
    end

    @testset "the footprint and the section both meet the free edge (nested loops), at two vertices each" begin
        for z in zones
            @test sort([(k, e) for (k, v, e) in z._flush]) == [(1, 3), (1, 3), (2, 3), (2, 3)]
            @test z._free == [3]
        end
    end

    before = _zb_pos(m)
    f0 = factor_stiffness(m)
    cA2 = cB2 = 0.5
    top1 = _zb_edge(cA2, cB2)
    tri = move_zones!(m, shells, _zb_regions(top1), _zb_moves(zones, cA2, cB2))

    @testset "independent geometry: the free edge, the faces and the lines (not read from W)" begin
        pos(nd) = before[findfirst(x -> x === nd, m.nodes)]
        zn = vcat(zA.nodes, zB.nodes)
        for nd in zn
            p0, p1 = pos(nd), nd.position
            @test p1[3] === p0[3]
            # every node on the free edge is on the new one, whatever its x
            abs(p0[2] - top0) < 1e-9 && @test abs(p1[2] - top1) <= 1e-12
            # a node whose vertical line misses both sections (x outside every footprint and section) keeps x and
            # keeps its fraction between the fixed inner edge and the free edge
            if all(x -> abs(p0[1] - x) > 0.2 + _ZB_D + 1e-9, _ZB_X)
                @test abs(p1[1] - p0[1]) <= 1e-12
                @test abs((p1[2] - _ZB_Y0) / (top1 - _ZB_Y0) - (p0[2] - _ZB_Y0) / (top0 - _ZB_Y0)) <= 1e-12
            end
        end
        # the footprints are the new size: the top face (flush) moved up by Δc/2, the bottom face down by Δc/2
        for (x, i) in zip(_ZB_X, 1:2)
            lo = [n.position[2] for n in zn if abs(pos(n)[1] - (x - 0.2)) < 1e-9 && abs(pos(n)[2] - 3.3) < 1e-9]
            @test !isempty(lo) && all(≈(3.25; atol = 1e-12), lo)
        end
        # the zones' own nodes only: nodes off them are bitwise where they were
        moved = Set(objectid.(zn))
        @test all(i -> objectid(m.nodes[i]) in moved || m.nodes[i].position === before[i], eachindex(m.nodes))
        # the zone's fixed inner edge and the column nodes do not move
        @test all(i -> abs(before[i][2] - _ZB_Y0) > 1e-9 || m.nodes[i].position === before[i], eachindex(m.nodes))
        @test all(x -> any(n -> n.position == (x, 3.5, 0.0), m.nodes), _ZB_X)
    end

    @testset "areas: the footprints and sections are the new sizes, the slab is the new slab" begin
        area(s) = (p = s.nodes[1].position; q = s.nodes[2].position; r = s.nodes[3].position;
                   ((q[1] - p[1]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[1] - p[1])) / 2)
        @test all(s -> area(s) > 0, shells)
        @test sum(area, shells) ≈ 6.0 * top1 rtol = 1e-12
        for i in 1:2
            @test sum(area(s) for s in shells if s.id === Symbol(:head, i)) ≈ 0.5^2 rtol = 1e-12
            @test sum(area(s) for s in shells if s.id === Symbol(:crit, i)) ≈ (0.5 + 2 * _ZB_D) * (top1 - (3.5 - 0.25 - _ZB_D)) -
                                                                        0.5^2 rtol = 1e-12
        end
        @test sum(area(s) for (s, r) in zip(shells, tri[:bands]) if r == 1) ≈ 3.0 * (top1 - _ZB_Y0) rtol = 1e-12
    end

    @testset "the symbolic factorization is reused" begin
        @test first(factor_events(() -> refactor!(f0, m), () -> f0)) == [:refactor]
    end

    @testset "moved mesh against a full re-mesh at the new size, and against a from-scratch assembly" begin
        moved, = _zb_compliance(m, shells)
        fresh, = _zb_compliance(_zb_model(cA2, cB2)...)
        fine, = _zb_compliance(_zb_model(cA2, cB2; h = 0.25, hn = 0.05)...)
        band = abs(fresh - fine) / abs(fine)                     # the fresh mesh's own error
        @info "A-1076 band moved vs fresh (relative to the h/2 mesh)" gap = abs(moved - fresh) / abs(fine) band moved_err = abs(moved - fine) / abs(fine)
        @test abs(moved - fine) / abs(fine) <= 2 * band          # no worse than twice the fresh mesh's error
        # the same moved mesh assembled and solved from scratch: exact
        copies = [Node(collect(n.position), n.dof) for n in m.nodes]
        at = IdDict(n => copies[i] for (i, n) in enumerate(m.nodes))
        sh2 = [ShellTri3((at[s.nodes[1]], at[s.nodes[2]], at[s.nodes[3]]), s.section) for s in shells]
        m2 = Model(copies, sh2, AbstractLoad[]); process!(m2)
        scratch, = _zb_compliance(m2, sh2)
        @test abs(moved - scratch) <= 1e-9 * abs(scratch)
        @test scratch > 0
    end

    @testset "d(compliance)/dc through the band move: W dV/dc seed against central differences" begin
        # all footprint and section vertices and the outline's free edge move with c: V(c) is linear in c
        V(c) = (L = _zb_loops(c, c, _zb_top(c)); [[z.centre[1]; [p[1] for l in L[i] for p in l]] for (i, z) in enumerate(zones)])
        dVx = [V(0.5 + 1.0)[i] .- V(0.5)[i] for i in 1:2]
        Vy(c) = (L = _zb_loops(c, c, _zb_top(c)); [[z.centre[2]; [p[2] for l in L[i] for p in l]] for (i, z) in enumerate(zones)])
        dVy = [Vy(0.5 + 1.0)[i] .- Vy(0.5)[i] for i in 1:2]
        seedn = Pair{Node, NTuple{3, Float64}}[]
        for (i, z) in enumerate(zones)
            dx, dy = z.W * dVx[i], z.W * dVy[i]
            append!(seedn, [z.nodes[j] => (dx[j], dy[j], 0.0) for j in eachindex(dx) if dx[j] != 0 || dy[j] != 0])
        end
        seed = ParameterSeed(nodes = seedn)
        r, f, U, basis = _zb_compliance(m, shells)
        g = compliance_gradient(m, f, U, basis, [seed])[1, 1]
        δ = 1e-5
        comp(c) = (move_zones!(m, shells, _zb_regions(_zb_top(c)), _zb_moves(zones, c, c)); _zb_compliance(m, shells)[1])
        fd = (comp(0.5 + δ) - comp(0.5 - δ)) / (2δ)
        move_zones!(m, shells, _zb_regions(top1), _zb_moves(zones, 0.5, 0.5))
        @info "A-1076 dc/dc" tangent = g fd = fd
        @test g ≈ fd rtol = 1e-6
        @test abs(g) > 1e-6 * abs(r)
    end

    @testset "a smaller column on the run: its footprint is not on the free edge, its section is" begin
        # A is 0.6 (edge 3.8), B stays 0.4 (face at 3.7, 0.1 m of slab past it): B's footprint is an
        # inner loop that does not touch the edge. A grows to 0.7, the edge to 3.85.
        mb, sb = _zb_model(0.6, 0.4)
        zb = _zb_zones(sb, 0.6, 0.4)
        @test isempty(zb[2]._flush) || all(t -> t[1] != 1, zb[2]._flush)      # B's footprint (loop 1) is not flush
        @test any(t -> t[1] == 2, zb[2]._flush)                               # its section (loop 2) is
        top = _zb_edge(0.7, 0.4)
        move_zones!(mb, sb, _zb_regions(top), _zb_moves(zb, 0.7, 0.4))
        fresh, = _zb_compliance(_zb_model(0.7, 0.4)...)
        fine, = _zb_compliance(_zb_model(0.7, 0.4; h = 0.25, hn = 0.05)...)
        moved, = _zb_compliance(mb, sb)
        @test abs(moved - fine) / abs(fine) <= 2 * abs(fresh - fine) / abs(fine)
    end

    @testset "refusals name the zone; nothing moves" begin
        now = _zb_pos(m)
        L = _zb_loops(0.5, 0.5, top1)
        # a vertex of the outline that is not on the free edge
        bad = [copy(l) for l in L[1]]; bad[3] = [(p[1], p[2] + (i == 1 ? 0.1 : 0.0)) for (i, p) in enumerate(bad[3])]
        @test_throws "zone bandA: an outline vertex that is not on the free edge moved" move_zones!(m, shells, _zb_regions(top1), [zA => bad, zB => L[2]])
        # a section vertex that was on the free edge leaves it
        off = [copy(l) for l in L[1]]; off[2] = [(p[1], p[2] - (i >= 3 ? 0.05 : 0.0)) for (i, p) in enumerate(off[2])]
        @test_throws "left the free edge" move_zones!(m, shells, _zb_regions(top1), [zA => off, zB => L[2]])
        # two zones owning one seam
        zdup = zone_map(shells, (_ZB_X[2], 3.5), _zb_loops(0.5, 0.5, top1)[2]; id = :bandB2, direction = (0.0, 1.0), free = [3], seams = [2, 4])
        @test_throws "also in zone" move_zones!(m, shells, _zb_regions(top1), [zA => L[1], zdup => L[2]])
        # a seam nobody owns: its nodes would stay behind, so the move fails its region check, nothing moves
        mc, sc = _zb_model(0.4, 0.4)
        L0 = _zb_loops(0.4, 0.4, top0)
        za = zone_map(sc, (_ZB_X[1], 3.5), L0[1]; id = :bandA, direction = (0.0, 1.0), free = [3], seams = [4])
        zb = zone_map(sc, (_ZB_X[2], 3.5), L0[2]; id = :bandB, direction = (0.0, 1.0), free = [3], seams = [2])
        nowc = _zb_pos(mc)
        @test_throws "region" move_zones!(mc, sc, _zb_regions(top1), [za => L[1], zb => L[2]])
        @test_throws ArgumentError move_zones!(mc, sc, _zb_regions(top1), [za => L[1], zb => L[2]])   # step 3 stays bad input
        @test_throws ArgumentError move_zones!(m, shells, _zb_regions(top1), [zA => bad, zB => L[2]])
        @test_throws ArgumentError move_zones!(m, shells, _zb_regions(top1), [zA => L[1], zdup => L[2]])
        @test all(i -> mc.nodes[i].position === nowc[i], eachindex(mc.nodes))
        @test all(i -> m.nodes[i].position === now[i], eachindex(m.nodes))
    end

    @testset "every zone that fails its shape check is named; nothing moves (A-1087)" begin
        # min_angle = 59°: both zones fail step 2; every one is checked before the throw.
        now = _zb_pos(m)
        L = _zb_loops(0.5, 0.5, top1)
        e = try move_zones!(m, shells, _zb_regions(top1), [zA => L[1], zB => L[2]]; min_angle = deg2rad(59)) catch x; x end
        @test e isa AsapAnalysisError && e.kind === :zone_shape
        @test e.data.zones == [:bandA, :bandB]
        @test length(e.data.worst) == 2 && e.data.min_angle == deg2rad(59)
        @test occursin("zone bandA: ", e.message) && occursin("zone bandB: ", e.message)
        @test count("Rebuild the zone", e.message) == 1 && endswith(e.message, "nothing moved. Rebuild the zones")
        @test all(i -> m.nodes[i].position === now[i], eachindex(m.nodes))
        # the model reads as before the call: it solves without a refusal
        @test _zb_compliance(m, shells)[1] isa Float64
    end

    @testset "zone_map refusals for a band" begin
        L = _zb_loops(0.4, 0.4, top0)[1]
        c = (_ZB_X[1], 3.5)
        mk(; kw...) = zone_map(shells, c, L; id = :b, kw...)
        @test_throws "belong to a band zone" mk(free = [3])
        @test_throws "belong to a band zone" mk(seams = [2])
        @test_throws "nonzero plan vector" mk(direction = (0.0, 0.0))
        @test_throws "nonzero plan vector" mk(direction = (NaN, 1.0))
        @test_throws "distinct edge numbers" mk(direction = (0.0, 1.0), free = [3, 3])
        @test_throws "distinct edge numbers" mk(direction = (0.0, 1.0), free = [3], seams = [3])
        @test_throws "distinct edge numbers" mk(direction = (0.0, 1.0), free = [5])
        # loops that meet off the free edge: the section touching the zone's fixed inner edge
        low = [copy(l) for l in L]; low[2] = [(p[1], p[2] <= 3.2 ? _ZB_Y0 : p[2]) for p in low[2]]
        @test_throws "not outside loop 2" zone_map(shells, c, low; id = :b, direction = (0.0, 1.0), free = [3], seams = [2, 4])
        # …and meeting on the top edge when it is not declared free
        @test_throws "not outside loop" zone_map(shells, c, L; id = :b, direction = (0.0, 1.0), free = Int[], seams = [2, 4])
        # a C-shaped outline, open to the right: a vertical line through its bars meets it four times
        cee = [(0.0, _ZB_Y0), (3.0, _ZB_Y0), (3.0, 2.6), (0.5, 2.6), (0.5, 3.4), (3.0, 3.4), (3.0, top0), (0.0, top0)]
        @test_throws "convex along a band's direction" zone_map(shells, c, [L[1], cee]; id = :b, direction = (0.0, 1.0), free = [7])
    end
end
