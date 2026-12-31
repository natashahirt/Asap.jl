#=
Column-zone move by the frozen straight-line ring map (register A-191)
=====================================================================

0037 D219 / deci-d99d1805: a column resize moves the zone's nodes (the footprint and
d/2 loops onto their new outlines, the rest by the A-61 ring map, the zone's outline
fixed), keeps the connectivity and the symbolic factor, and refuses a move that breaks
mesh quality or the regions, naming the zone. `docs/mesh_layout_derivatives.md` §3.1, §7.1.

Fixture: a 6 × 6 m plate pinned on its edges, a column at (3, 3) (a fixed node and a
stiff patch over the c1 × c2 footprint), three loops around it: the footprint, the d/2
section (d = 0.3 m) and the zone outline (1.6 m square, fixed). Graded mesh.
=#

using Test
using Asap
using Asap: compliance_gradient, move_zones!, zone_map   # internal (0067: not exported)
using LinearAlgebra
using ForwardDiff   # element duals for compliance_gradient

const _ZM_SEC = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
const _ZM_HEAD = ShellSection(; t = 1.0, E = 30e9, ν = 0.2, ρ = 0.0)     # stiff footprint (stand-in for footprint_links)
const _ZM_SLAB = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]
const _ZM_C = (3.0, 3.0)
const _ZM_D = 0.3

_zm_rect(a, b) = [(_ZM_C[1] - a / 2, _ZM_C[2] - b / 2), (_ZM_C[1] + a / 2, _ZM_C[2] - b / 2),
                  (_ZM_C[1] + a / 2, _ZM_C[2] + b / 2), (_ZM_C[1] - a / 2, _ZM_C[2] + b / 2)]
_zm_loops(c1, c2) = [_zm_rect(c1, c2), _zm_rect(c1 + _ZM_D, c2 + _ZM_D), _zm_rect(1.6, 1.6)]
function _zm_regions(c1, c2)
    l = _zm_loops(c1, c2)
    return [ShellRegion(l[1]; id = :col, family = :heads),
            ShellRegion(l[2]; id = :crit, family = :heads, holes = [l[1]]),
            ShellRegion(l[3]; id = :zone, family = :heads, holes = [l[2]]),
            ShellRegion(_ZM_SLAB; id = :rest, family = :heads, holes = [l[3]])]
end

function _zm_model(c1, c2; h = 0.5, hn = 0.1, processed = true)
    corners = [Node([p[1], p[2], 0.0], :pinned) for p in _ZM_SLAB]
    col = Node([_ZM_C[1], _ZM_C[2], 0.0], :fixed)
    patch = ShellPatch(_zm_rect(c1, c2), _ZM_C, _ZM_HEAD; id = :head)
    shells = Shell(corners, _ZM_SEC; edge_support_type = :pinned, target_edge_length = h, refinement_edge_length = hn,
                   interior_nodes = [col], interior_patches = [patch], regions = _zm_regions(c1, c2))
    m = Model(Node[], shells, AbstractLoad[])
    processed && process!(m)
    return m, shells
end

# Two responses: the compliance under a uniform load, and the column's moment reaction
# about y under a load on the right half only.
function _zm_responses(m, shells)
    basis = [AbstractLoad[AreaLoad(shells, 5.0e3)],
             AbstractLoad[AreaLoad(filter(s -> sum(n.position[1] for n in s.nodes) / 3 > 3.0, shells), 5.0e3)]]
    f = factor_stiffness(m)
    F = load_matrix(m, f, basis)
    U = solve(f, F)
    col = findfirst(n -> n.position[1] == _ZM_C[1] && n.position[2] == _ZM_C[2], m.nodes)
    rm = recovery_map(m, f, [RecoveryRow(:reaction, col, 5, 0.0)], basis)
    D = demands!(zeros(1, 2), rm, f, U)
    return [dot(F[:, 1], U[:, 1]), D[1, 2]], f, U, basis
end

_zm_area(s) = (p = s.nodes[1].position; q = s.nodes[2].position; r = s.nodes[3].position;
               ((q[1] - p[1]) * (r[2] - p[2]) - (q[2] - p[2]) * (r[1] - p[1])) / 2)

@testset "Column-zone move (A-191)" begin
    # 0067 U-c (user, 25 Dec 2026, option (a)): the mechanism D219 names is public; the
    # global mass matrix is public too (one product, U-c). footprint_links is public from
    # Asap 0.20.0 (user, 27 Dec 2026: A4.1 calls it; this replaces U-c's "stays internal").
    @test all(n -> n in names(Asap), (:ZoneMap, :zone_map, :move_zones!, :assemble_mass_matrix, :footprint_links))
    c1, c2 = 0.4, 0.4
    m, shells = _zm_model(c1, c2)
    zone = zone_map(shells, _ZM_C, _zm_loops(c1, c2); id = :c7)

    @testset "the ring map reproduces the mesh and is an affine combination" begin
        V = [[_ZM_C[1]; [p[1] for l in zone.loops for p in l]] [_ZM_C[2]; [p[2] for l in zone.loops for p in l]]]
        X = zone.W * V
        @test maximum(i -> hypot(X[i, 1] - zone.nodes[i].position[1], X[i, 2] - zone.nodes[i].position[2]),
                      eachindex(zone.nodes)) <= 1e-12
        @test all(≈(1.0; atol = 1e-12), sum(zone.W; dims = 2))
        @test maximum(i -> count(!iszero, zone.W[i, :]), eachindex(zone.nodes)) <= 4
        # Exactly the nodes strictly inside the zone outline (0.8 m from the centre).
        inside = [n for n in m.nodes if max(abs(n.position[1] - 3), abs(n.position[2] - 3)) < 0.8 - 1e-9]
        @test Set(objectid.(zone.nodes)) == Set(objectid.(inside))
    end

    before = [n.position for n in m.nodes]
    f0 = factor_stiffness(m)
    tri = move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => _zm_loops(0.5, 0.5)])

    @testset "independent geometry: rays and loops (not read from W)" begin
        # A square grown about its centre: P' = c + k(P − c) stays on the ray and Q is
        # fixed, so every zone node stays on its ray from the centre; a node on the
        # footprint (0.2 m from the centre, max norm) lands on the new one (0.25 m), one on
        # the d/2 loop (0.35 m) on the new d/2 loop (0.4 m).
        cn(p) = max(abs(p[1] - _ZM_C[1]), abs(p[2] - _ZM_C[2]))
        pos(nd) = before[findfirst(x -> x === nd, m.nodes)]
        for nd in zone.nodes
            p0, p1 = pos(nd), nd.position
            @test abs((p0[1] - 3) * (p1[2] - 3) - (p0[2] - 3) * (p1[1] - 3)) <= 1e-12
            abs(cn(p0) - 0.2) <= 1e-9 && @test abs(cn(p1) - 0.25) <= 1e-12
            abs(cn(p0) - 0.35) <= 1e-9 && @test abs(cn(p1) - 0.4) <= 1e-12
        end
        @test count(nd -> abs(cn(pos(nd)) - 0.2) <= 1e-9, zone.nodes) >= 8
    end

    @testset "growing the column moves exactly the zone nodes" begin
        moved = Set(objectid.(zone.nodes))
        @test all(i -> objectid(m.nodes[i]) in moved || m.nodes[i].position === before[i], eachindex(m.nodes))
        # Every zone node but the centre moves.
        @test count(i -> m.nodes[i].position != before[i], eachindex(m.nodes)) == length(zone.nodes) - 1
        @test all(i -> m.nodes[i].position[3] === before[i][3], eachindex(m.nodes))
    end

    @testset "the footprint and d/2 areas are the new sizes" begin
        regions = _zm_regions(0.5, 0.5)
        area(k) = sum(_zm_area(s) for (s, r) in zip(shells, tri[:heads]) if r == k)
        @test area(1) ≈ 0.5 * 0.5 rtol = 1e-12
        @test area(2) ≈ 0.8^2 - 0.5^2 rtol = 1e-12
        @test area(1) + area(2) + area(3) ≈ 1.6^2 rtol = 1e-12             # outline fixed
        # The patch (footprint section) is still exactly the footprint's triangles.
        @test Set(e for (e, s) in enumerate(shells) if s.id === :head) == Set(findall(==(1), tri[:heads]))
    end

    @testset "the symbolic factorization is reused" begin
        @test first(factor_events(() -> refactor!(f0, m), () -> f0)) == [:refactor]
    end

    @testset "moved mesh against a fresh mesh at the new size" begin
        moved_r, = _zm_responses(m, shells)
        fresh_r, = _zm_responses(_zm_model(0.5, 0.5)...)
        fine_r, = _zm_responses(_zm_model(0.5, 0.5; h = 0.25, hn = 0.05)...)
        band = abs.(fresh_r .- fine_r) ./ abs.(fine_r)               # the fresh mesh's own error
        gap = abs.(moved_r .- fresh_r) ./ abs.(fine_r)
        err = abs.(moved_r .- fine_r) ./ abs.(fine_r)                # the moved mesh's error
        @info "A-191 moved vs fresh (relative to the h/2 mesh)" compliance_gap = gap[1] compliance_band = band[1] compliance_moved_err = err[1] moment_gap = gap[2] moment_band = band[2] moment_moved_err = err[2]
        @test all(err .<= 2 .* band)                                 # no worse than twice the fresh mesh's error
    end

    @testset "a grow that breaks quality is refused, naming the zone; nothing moves" begin
        now = [n.position for n in m.nodes]
        @test_throws "zone c7" move_zones!(m, shells, _zm_regions(1.25, 1.25), [zone => _zm_loops(1.25, 1.25)])
        @test all(i -> m.nodes[i].position === now[i], eachindex(m.nodes))
        # A-1087: the engine tells "rebuild this zone" apart from bad input by the kind.
        e = try move_zones!(m, shells, _zm_regions(1.25, 1.25), [zone => _zm_loops(1.25, 1.25)]) catch x; x end
        @test e isa AsapAnalysisError && e.kind === :zone_shape
        @test e.data.zones == [:c7] && length(e.data.worst) == 1 && length(e.data.worst[1]) == 3
        @test e.data.min_angle == deg2rad(20)
        @test occursin("zone c7: ", e.message) && occursin("nothing moved. Rebuild the zone", e.message)
        @test all(i -> m.nodes[i].position === now[i], eachindex(m.nodes))
    end

    @testset "a model never processed is refused before anything moves" begin
        mu, su = _zm_model(c1, c2; processed = false)
        zu = zone_map(su, _ZM_C, _zm_loops(c1, c2); id = :c7)
        now = [n.position for n in zu.nodes]
        # the shown error is "ArgumentError: move_zones!: …", so no ^ anchor: the type and the message apart
        @test_throws ArgumentError move_zones!(mu, su, _zm_regions(0.5, 0.5), [zu => _zm_loops(0.5, 0.5)])
        @test_throws r"move_zones!: the model was never processed" move_zones!(mu, su, _zm_regions(0.5, 0.5), [zu => _zm_loops(0.5, 0.5)])
        @test all(i -> zu.nodes[i].position === now[i], eachindex(zu.nodes))
    end

    @testset "the outline may not move; a zone is moved once" begin
        l = _zm_loops(0.5, 0.5); l[3] = [(p[1] + 0.1, p[2]) for p in l[3]]
        @test_throws "zone c7: the outline moved" move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => l])
        @test_throws "moved twice" move_zones!(m, shells, _zm_regions(0.5, 0.5),
                                               [zone => _zm_loops(0.5, 0.5), zone => _zm_loops(0.5, 0.5)])
        # An eccentric resize (the footprint grows on one side only) is refused (A-204).
        ecc = _zm_loops(0.5, 0.5); ecc[1] = [(p[1] + (p[1] > 3 ? 0.1 : 0.0), p[2]) for p in ecc[1]]
        @test_throws "eccentric resize" move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => ecc])
        @test_throws "new loops have" move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => _zm_loops(0.5, 0.5)[1:2]])
        # these stay bad input (A-1087 changes only the step-2 shape refusal)
        @test_throws ArgumentError move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => l])
        @test_throws ArgumentError move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => _zm_loops(0.5, 0.5), zone => _zm_loops(0.5, 0.5)])
        @test_throws ArgumentError move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => ecc])
        @test_throws ArgumentError move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => _zm_loops(0.5, 0.5)[1:2]])
    end

    @testset "zone_map refusals name the zone" begin
        # Not level: one zone node lifted 1 cm (a sloped zone, or another floor's nodes).
        nd = zone.nodes[findfirst(n -> n.position != (3.0, 3.0, 0.0), zone.nodes)]
        p = nd.position
        nd.position = (p[1], p[2], 0.01)
        @test_throws "zone z: its nodes span z" zone_map(shells, _ZM_C, _zm_loops(0.5, 0.5); id = :z)
        nd.position = p
        update!(m; geometry = true)                                    # the undo is an edit (0060)
        @test_throws "zone z: centre" zone_map(shells, (2.0, 2.0), _zm_loops(0.5, 0.5); id = :z)
        # An outline with a notch from the top edge: a ray from the centre leaves through
        # the notch and enters again.
        notch = [(2.2, 2.2), (3.8, 2.2), (3.8, 3.8), (3.6, 3.8), (3.6, 3.3), (3.4, 3.3), (3.4, 3.8), (2.2, 3.8)]
        @test_throws "not star-shaped" zone_map(shells, _ZM_C, [_zm_rect(0.5, 0.5), notch]; id = :z)
        @test_throws "loop 2 is not outside loop 1" zone_map(shells, _ZM_C, [_zm_rect(1.2, 1.2), _zm_rect(1.0, 1.0)]; id = :z)
    end

    @testset "d(compliance)/dc1 through the move: W dV/dc1 seed against central differences" begin
        # dV/dc1: every footprint and d/2 vertex moves ±1/2 in x; the outline and centre do not.
        dV = [0.0; [p[1] < _ZM_C[1] ? -0.5 : 0.5 for l in _zm_loops(0.5, 0.5)[1:2] for p in l]; zeros(4)]
        dx = zone.W * dV
        seed = ParameterSeed(nodes = [zone.nodes[i] => (dx[i], 0.0, 0.0) for i in eachindex(dx) if dx[i] != 0])
        r, f, U, basis = _zm_responses(m, shells)
        g = compliance_gradient(m, f, U, basis, [seed])[1, 1]          # basis column 1: the uniform load
        δ = 1e-5
        comp(c) = (move_zones!(m, shells, _zm_regions(c, 0.5), [zone => _zm_loops(c, 0.5)]); _zm_responses(m, shells)[1][1])
        fd = (comp(0.5 + δ) - comp(0.5 - δ)) / (2δ)
        move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => _zm_loops(0.5, 0.5)])
        @info "A-191 dc/dc1" tangent = g fd = fd
        @test g ≈ fd rtol = 1e-6
        @test abs(g) > 1e-6 * abs(r[1])                                     # not trivially zero
    end
end

@testset "resize, re-link, new factor: exact on the moved mesh (A-190 order)" begin
    # the model's links replaced by `links` (0061: a link edit, then update!)
    linked(m, links, shells) = (empty!(m.links); append!(m.links, links);
        update!(m; values_only = true); f = factor_stiffness(m);
        basis = [AbstractLoad[AreaLoad(shells, 5.0e3)]];
        (f, full_displacements(f, solve(f, load_matrix(m, f, basis)))))
    m, shells = _zm_model(0.4, 0.4)
    col = m.nodes[findfirst(n -> n.position[1] == _ZM_C[1] && n.position[2] == _ZM_C[2], m.nodes)]
    zone = zone_map(shells, _ZM_C, _zm_loops(0.4, 0.4); id = :c7)
    old = footprint_links(shells, col, _zm_rect(0.4, 0.4))
    f_old, = linked(m, old, shells)
    move_zones!(m, shells, _zm_regions(0.5, 0.5), [zone => _zm_loops(0.5, 0.5)])
    new = footprint_links(shells, col, _zm_rect(0.5, 0.5))
    # The ring map carries the footprint's nodes with it: the same nodes are tied.
    @test Set(objectid(l.nodeB) for l in new) == Set(objectid(l.nodeB) for l in old)
    _, u = linked(m, new, shells)
    solve_with(f) = full_displacements(f, solve(f, load_matrix(m, f, [AbstractLoad[AreaLoad(shells, 5.0e3)]])))
    # The old factor, refactored after the move: it reads the model's link map, rebuilt
    # from the current positions, and the tied nodes are the same, so the answer is too.
    refactor!(f_old, m)
    @test maximum(abs, solve_with(f_old) .- u) <= 1e-12 * maximum(abs, u)
    # Mutant: re-linking with the first-build outline on the moved mesh (a footprint that
    # does not follow the column) is refused, not a softer support: the old outline now
    # cuts the footprint's triangles.
    @test_throws "crosses the outline" footprint_links(shells, col, _zm_rect(0.4, 0.4))
    # The same moved mesh assembled and factored from scratch, with the same links.
    copies = [Node(collect(n.position), n.dof) for n in m.nodes]
    at = IdDict(n => copies[i] for (i, n) in enumerate(m.nodes))
    sh2 = [ShellTri3((at[s.nodes[1]], at[s.nodes[2]], at[s.nodes[3]]), s.section) for s in shells]
    m2 = Model(copies, sh2, AbstractLoad[]); process!(m2)
    _, u2 = linked(m2, [RigidLink(at[l.nodeA], at[l.nodeB]) for l in new], sh2)
    @test maximum(abs, u .- u2) <= 1e-9 * maximum(abs, u2)
    @test maximum(abs, u2) > 0
end
