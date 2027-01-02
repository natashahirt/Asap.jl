#=
`:cut` rows next to rigid links (proposal 0061 §5, approved 16 Dec 2026; audit S-3)
==================================================================================

A cut row is the force and moment exerted on the side's body (its shells and the links
internal to it) by the rest of the structure, through the cut nodes and through links:
each link ℓ (master m, slave b) adds `s_ℓ · w(x_b) · f_b`, `f_b = ((S + K_G)u − F)_b` on
ℓ's tied components, `s_ℓ = [b off-cut in the side] − [m off-cut in the side]`.

Oracles (statics, not the code under test): the free body of the side,
row = −(the loads on the side's shells at their nodes + the forces from outside at the
side's off-cut nodes: support reactions `(S u − p)_d` read from the matrix, spring forces
`−k·u`, node loads), forces and moments about O. A link's force is not in the oracle: it
is in the row, and the side's equilibrium closes without it. Where every link end is a
node of one side or a cut node, the two sides are also equal and opposite (0061 §5.2).

- K1 each row of the s-table as its own small model, both sides;
- K2 a slave tied twice on different DOFs: each link reads only its own components;
- K3 node and element loads at the slave: `F = P − Pf` enters `f_b`;
- K4 a cut through a footprint (crossing links, links at cut nodes, internal links);
- K5 the audit's p3 (a closed cut along a footprint, origin at the column) with the column
  as a spring and as frame members above and below the master;
- K6 a factor with a geometric stiffness: `S + K_G` in `f_b`, the sides equal and opposite;
- K7 an `exclude_shells` factor: cut rows 0;
- K8 parts (A-202, A-265) on K4's footprint, the right side split into bands y < 1, 1–2,
  > 2: each part's row against its element sum (`K_e u_e − f_e` at the cut nodes, written
  out here) plus, in band 2 only (the master's), the link term `_cl_link_term`; the parts
  sum to the whole row; the left side split the same way refused (its slaves at
  y = 1, 2 are off the cut on two bands); tangent and adjoint against central differences
  (a slave moved in-plane, the pressure).
Tolerance 1e-9 of the largest term (0037 §4). Plain SI: m, N, Pa.
=#

using Asap, Test, LinearAlgebra, ForwardDiff
using Asap: footprint_links   # internal (0067: not exported)

const _CL_TOL = 1e-9
const _CL_SEC = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
const _CL_COL = Section(; A = 0.09, E = 30e9, G = 12.5e9, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.1e-3, ρ = 0.0)

"""A plate on `xs × ys` (z = 0, wound counter-clockwise from +Z) fixed on its two ends in x
(indeterminate; no support on the cut at x = 2), with `extra` nodes and `elements`; returns
the model, the shells and a lookup `g(x, y)` of the grid nodes."""
function _cl_plate(xs, ys; extra = Node[], elements = Element[], loads = AbstractLoad[], move = Dict())
    grid = [Node([x, y, 0.0] .+ get(move, (x, y), (0.0, 0.0, 0.0)), (x == first(xs) || x == last(xs)) ? :fixed : :free)
            for x in xs, y in ys]
    sh = ShellTri3[]
    for i in 1:length(xs) - 1, j in 1:length(ys) - 1
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), _CL_SEC))
        push!(sh, ShellTri3((a, c, d), _CL_SEC))
    end
    m = Model(vcat(vec(grid), extra), elements, sh, loads)
    process!(m)
    g(x, y) = grid[findfirst(==(x), xs), findfirst(==(y), ys)]
    return m, sh, g
end

_cl_centroid(s) = sum(collect(n.position) for n in s.nodes) ./ 3

"""The cut at x = a on the plate, `side` `:left` or `:right` by centroid, O = (a, oy, 0),
t = ŷ."""
function _cl_cut(m, a, side; oy = 0.0)
    nodes = [i for (i, n) in enumerate(m.nodes) if abs(n.position[1] - a) < 1e-12 && n.position[3] == 0.0]
    els = [e for (e, s) in enumerate(m.shell_elements) if (side === :left) == (_cl_centroid(s)[1] < a)]
    return ShellCut(nodes, els, (a, oy, 0.0), (0.0, 1.0, 0.0))
end

"""Cut rows (3 per cut) on factor `f`; returns D and the full displacements."""
function _cl_demands(m, f, cuts, basis)
    rows = [RecoveryRow(:cut, c, k, 0.0) for c in eachindex(cuts) for k in 1:3]
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis; cuts)
    return demands!(zeros(length(rows), length(basis)), rm, f, U), full_displacements(f, U)
end

"""(ẑ, t, ν) components about O of a force `F` and moment `M` acting at `x`."""
function _cl_about(cut, x, F, M)
    O = collect(cut.origin); t = collect(cut.axis); ẑ = [0.0, 0.0, 1.0]; ν = cross(t, ẑ)
    Mo = cross(collect(x) .- O, F) .+ M
    return [dot(F, ẑ), dot(Mo, t), dot(Mo, ν)]
end

"""The node loads of `loads` as a full-DOF vector (forces and moments at their nodes), and
with `area = true` also each `AreaLoad`'s share `p·area/3·direction` at its shells' nodes,
from the loads' own definitions."""
function _cl_node_loads(m, loads; area = false)
    p = zeros(m.nDOFs)
    for l in loads
        l isa NodeForce && (p[l.node.globalID[1:3]] .+= l.value)
        l isa NodeMoment && (p[l.node.globalID[4:6]] .+= l.value)
        if area && l isa AreaLoad
            for s in l.shells, nd in s.nodes
                p[nd.globalID[1:3]] .+= l.pressure * s.area / 3 .* collect(l.direction)
            end
        end
    end
    return p
end

"""The free body of `cut`'s side for basis column `loads` at full displacements `x`:
−(the `AreaLoad` shares on the side's shells at all their nodes + the forces from outside
at the off-cut side nodes: reactions `(K x − p)_d` at restrained DOFs, spring forces
`−k·x`, node loads), about O. `K` is the matrix solved (S, or S + K_G). A restrained
off-cut node must not be a link end (its reaction would include the link's), checked; no
element load may act at one (the fixtures have none)."""
function _cl_free_body(m, cut, x, loads, K, links)
    iscut = falses(length(m.nodes)); iscut[cut.nodes] .= true
    offcut = falses(length(m.nodes))
    for e in cut.elements, nd in m.shell_elements[e].nodes
        offcut[nd.nodeID] = !iscut[nd.nodeID]
    end
    out = zeros(3)
    for l in loads
        l isa AreaLoad || continue
        for s in l.shells
            findfirst(y -> y === s, m.shell_elements) in cut.elements || continue
            for nd in s.nodes
                out .+= _cl_about(cut, nd.position, l.pressure * s.area / 3 .* collect(l.direction), zeros(3))
            end
        end
    end
    pn = _cl_node_loads(m, loads)
    r = K * x .- _cl_node_loads(m, loads; area = true)          # reactions at supports
    linked = Set(n.nodeID for l in links for n in (l.nodeA, l.nodeB))
    for (i, n) in enumerate(m.nodes)
        offcut[i] || continue
        gid = n.globalID
        F = pn[gid[1:3]]; M = pn[gid[4:6]]                         # node loads
        for sp in m.springs                                         # spring forces
            sp.node === n || continue
            F .-= sp.stiffness[1:3] .* x[gid[1:3]]; M .-= sp.stiffness[4:6] .* x[gid[4:6]]
        end
        if !all(n.dof)                                              # support reactions
            @test !(i in linked)
            for k in 1:6
                n.dof[k] && continue
                v = r[gid[k]]
                k <= 3 ? (F[k] += v) : (M[k - 3] += v)
            end
        end
        out .+= _cl_about(cut, n.position, F, M)
    end
    return -out
end

"""Largest miss, relative to `scale`, of cut `c`'s rows in `D` against the free body over
the basis."""
function _cl_miss(m, cut, c, D, X, basis, K, links, scale)
    return maximum(maximum(abs, D[3(c - 1) .+ (1:3), j] .- _cl_free_body(m, cut, X[:, j], basis[j], K, links))
                   for j in eachindex(basis)) / scale
end

"""The link term of `cut`'s rows written out from its definition in the test: for each
link, `s·w·((K x − (p − pf))_b)` on its tied components, `rhs = p − pf` (the unprojected
right-hand side), about O."""
function _cl_link_term(m, cut, x, rhs, K, links)
    iscut = falses(length(m.nodes)); iscut[cut.nodes] .= true
    offcut = falses(length(m.nodes))
    for e in cut.elements, nd in m.shell_elements[e].nodes
        offcut[nd.nodeID] = !iscut[nd.nodeID]
    end
    r = K * x .- rhs
    out = zeros(3)
    for l in links
        s = Int(offcut[l.nodeB.nodeID]) - Int(offcut[l.nodeA.nodeID])
        s == 0 && continue
        gid = l.nodeB.globalID
        f = [(l.release[k] || !m._DOFs[gid[k]]) ? 0.0 : r[gid[k]] for k in 1:6]
        out .+= s .* _cl_about(cut, l.nodeB.position, f[1:3], f[4:6])
    end
    return out
end

"""Two cuts at x = a (right, left); rows, displacements, the solved matrix, the scale (the
largest free-body term); checks both sides against their free bodies, and returns D."""
function _cl_check(m, links, a, basis; oy = 0.0, opposite = true, needs_term = true)
    link!(m, links)                         # the model owns its links (0061)
    cuts = [_cl_cut(m, a, :right; oy), _cl_cut(m, a, :left; oy)]
    f = factor_stiffness(m)
    D, X = _cl_demands(m, f, cuts, basis)
    K = m.S
    scale = maximum(maximum(abs, _cl_free_body(m, cuts[1], X[:, j], basis[j], K, links)) for j in eachindex(basis))
    @test _cl_miss(m, cuts[1], 1, D, X, basis, K, links, scale) <= _CL_TOL
    @test _cl_miss(m, cuts[2], 2, D, X, basis, K, links, scale) <= _CL_TOL
    opposite && @test maximum(abs, D[1:3, :] .+ D[4:6, :]) <= _CL_TOL * scale
    if needs_term                      # the link term is not negligible on some side
        rhs(j) = Asap._basis_rhs!(zeros(m.nDOFs), zeros(m.nDOFs), basis[j], zeros(12), nothing)
        term = maximum(maximum(abs, _cl_link_term(m, c, X[:, j], rhs(j), K, links))
                       for c in cuts, j in eachindex(basis))
        @test term > 1e-3 * scale
    end
    return D, cuts, X, f
end

@testset "0061 §5: :cut rows next to rigid links" begin
    xs = 0.0:1.0:4.0; ys = 0.0:1.0:2.0
    basis_of(sh, g) = [AbstractLoad[AreaLoad(sh, 5.0e3)],
                       AbstractLoad[AreaLoad(filter(s -> _cl_centroid(s)[1] > 3.0, sh), 2.0e3),
                                    NodeForce(g(3.0, 2.0), [1.0e3, -2.0e3, -8.0e3])]]

    @testset "K1 the s-table, one model per row" begin
        # (master, slave) by grid position; the cut at x = 2, right side x > 2.
        cases = [
            ("master off-cut in the side, slave at a cut node: right s = −1, left s = 0", (3.0, 1.0), (2.0, 1.0), true),
            ("master at a cut node, slave off-cut in the side: right s = +1, left s = 0", (2.0, 1.0), (3.0, 1.0), true),
            ("both ends off-cut in the side: s = 0", (3.0, 1.0), (3.0, 2.0), false),
            ("both ends at cut nodes: s = 0", (2.0, 1.0), (2.0, 2.0), false),
            ("crossing the cut: left s = −1, right s = +1", (1.0, 1.0), (3.0, 1.0), true),
        ]
        for (name, mp, sp, term) in cases
            @testset "$name" begin
                m, sh, g = _cl_plate(xs, ys)
                links = [RigidLink(g(mp...), g(sp...))]
                _cl_check(m, links, 2.0, basis_of(sh, g); oy = 1.0, needs_term = term)
            end
        end
        @testset "master off the mesh, slave off-cut in the side: right s = +1" begin
            top = Node([3.0, 1.0, 0.6], :free)
            m, sh, g = _cl_plate(xs, ys; extra = [top])
            links = [RigidLink(top, g(3.0, 1.0))]
            basis = basis_of(sh, g)
            push!(basis[1], NodeForce(top, [4.0e3, 1.0e3, -2.0e4]), NodeMoment(top, [1.0e3, -3.0e3, 0.0]))
            # The master is a third body: the sides are not equal and opposite.
            D, cuts, X, _ = _cl_check(m, links, 2.0, basis; oy = 1.0, opposite = false)
            # Their sum is the master's load, about O (its only other force is the link's).
            pn = _cl_node_loads(m, basis[1])
            @test maximum(abs, D[1:3, 1] .+ D[4:6, 1] .-
                          _cl_about(cuts[1], top.position, pn[top.globalID[1:3]], pn[top.globalID[4:6]])) <=
                  _CL_TOL * maximum(abs, D[1:3, 1])
        end
    end

    @testset "K2 a slave tied twice on different DOFs" begin
        # Slave at the cut node (2, 1): translations tied to (3, 1) on the right, rotations
        # to (1, 1) on the left. Each side's term reads its own link's components only.
        m, sh, g = _cl_plate(xs, ys)
        links = [RigidLink(g(3.0, 1.0), g(2.0, 1.0); release = (false, false, false, true, true, true)),
                 RigidLink(g(1.0, 1.0), g(2.0, 1.0); release = (true, true, true, false, false, false))]
        _cl_check(m, links, 2.0, basis_of(sh, g); oy = 1.0)
    end

    @testset "K3 node and element loads at the slave (F = P − Pf)" begin
        # A member hangs from the slave (a cut node) to a fixed node below, with a line load
        # across it; a node force and moment at the slave. The member and the loads at the
        # cut node are not the side's: each side still closes on its own free body.
        base = Node([2.0, 1.0, -3.0], :fixed)
        m, sh, g = _cl_plate(xs, ys; extra = [base])
        b = g(2.0, 1.0)
        el = Element(base, b, _CL_COL)
        m = Model(m.nodes, [el], sh, AbstractLoad[])
        process!(m)
        links = [RigidLink(g(3.0, 1.0), b)]
        basis = basis_of(sh, g)
        push!(basis[1], LineLoad(el, [6.0e3, -4.0e3, 0.0]), NodeForce(b, [2.0e3, 0.0, -1.5e4]),
              NodeMoment(b, [0.0, 2.5e3, 0.0]))
        @test any(!iszero, load_matrix(m, factor_stiffness(m), [basis[1][end-2:end-2]]))   # the member load reaches the slave
        _cl_check(m, links, 2.0, basis; oy = 1.0, opposite = false)
    end

    @testset "K4 a cut through a footprint" begin
        # Footprint of a column at (2.5, 1.5) with a spring, half-width 1: links to
        # cut nodes (x = 2), across the cut (x = 1.5) and inside the right side.
        fxs = 0.0:0.5:5.0; fys = 0.0:0.5:3.0
        m, sh, g = _cl_plate(fxs, fys)
        colnode = g(2.5, 1.5)
        add_springs!(m, [Spring(colnode; kz = 5.0e8, krx = 2.0e7, kry = 2.0e7)])
        links = [RigidLink(colnode, g(x, y)) for x in 1.5:0.5:3.5, y in 0.5:0.5:2.5 if (x, y) != (2.5, 1.5)]
        basis = [AbstractLoad[AreaLoad(sh, 5.0e3)],
                 AbstractLoad[AreaLoad(filter(s -> _cl_centroid(s)[2] > 2.0, sh), 3.0e3)]]
        _cl_check(m, vec(links), 2.0, basis; oy = 1.5)
    end

    @testset "K5 the audit's p3: a closed cut along a footprint, origin at the column" begin
        # p3 (audit-seams-probes/p3_cut_linked_side.jl): before this piece the column side
        # read +1,500 N and the slab side +69,271.8 N (one row of each; audit S-3).
        sec = ShellSection(; t = 0.25, E = 30e9, ν = 0.2, ρ = 0.0)
        c = (3.0, 3.0); a = 0.6
        fp = [(c[1] - a / 2, c[2] - a / 2), (c[1] + a / 2, c[2] - a / 2),
              (c[1] + a / 2, c[2] + a / 2), (c[1] - a / 2, c[2] + a / 2)]
        slab = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]
        regions = [ShellRegion(fp; id = :col, family = :heads),
                   ShellRegion(slab; id = :rest, family = :heads, holes = [fp])]
        O = (c[1], c[2], 0.0)
        function p3(column; kg = false)
            corners = [Node([p[1], p[2], 0.0], :pinned) for p in slab]
            col = column === :spring ? Node([c[1], c[2], 0.0], [false, false, false, true, true, false]) :
                                       Node([c[1], c[2], 0.0], :free)
            shells = Shell(corners, sec; edge_support_type = :pinned, target_edge_length = 0.4,
                           interior_nodes = [col], regions)
            ends = column === :spring ? Node[] : [Node([c[1], c[2], -2.6], :fixed), Node([c[1], c[2], 3.0], :fixed)]
            # With `kg`, a separate cantilever column off the slab carries an axial force,
            # solved first, and K_G = assemble_geometric_stiffness at that state: its terms
            # are on that column only (a K_G term on a tied slave is refused by the factor).
            sb = Node([9.0, 9.0, 0.0], :fixed); st = Node([9.0, 9.0, 3.0], :free)
            nodes = vcat(ends, kg ? [sb, st] : Node[])
            els = vcat([Element(e, col, _CL_COL) for e in ends], kg ? [Element(sb, st, _CL_COL)] : Element[])
            pre = kg ? AbstractLoad[NodeForce(st, [0.0, 0.0, -3.0e6])] : AbstractLoad[]
            m = isempty(els) ? Model(nodes, shells, pre) : Model(nodes, els, shells, pre)
            process!(m)
            kθ = 4 * 30e9 * (a^4 / 12) / 3.5
            column === :spring && add_springs!(m, [Spring(col; krx = kθ, kry = kθ)])
            links = footprint_links(shells, col, fp)
            link!(m, links)
            tri = region_triangles(shells, regions)
            inner = region_cut(m, shells, regions, tri, :col, 1:4; origin = O, axis = (1.0, 0.0, 0.0))
            outer = region_cut(m, shells, regions, tri, :rest, 1:4; loop = 2, origin = O, axis = (1.0, 0.0, 0.0))
            basis = [AbstractLoad[AreaLoad(shells, 5.0e3)],
                     AbstractLoad[AreaLoad(filter(s -> _cl_centroid(s)[1] > 4.0, shells), 2.0e3)]]
            Kg = nothing
            if kg
                Asap._first_order_state!(m, "test")
                Kg = assemble_geometric_stiffness(m; state = :first_order)   # links (A-765)
            end
            f = kg ? factor_stiffness(m; geometric_stiffness = Kg) : factor_stiffness(m)
            D, X = _cl_demands(m, f, [inner, outer], basis)
            return m, shells, col, ends, links, inner, outer, basis, D, X, Kg
        end

        @testset "column as a rotational spring (p3 as found)" begin
            m, shells, col, _, links, inner, outer, basis, D, X, _ = p3(:spring)
            # The slab side: its off-cut nodes are the pinned outline (no link ends).
            scale = maximum(abs, D)
            @test _cl_miss(m, outer, 2, D, X, basis, m.S, links, scale) <= _CL_TOL
            # The column side, by its free body: the footprint's loads, the support at the
            # column and its spring. The support's vertical force from global equilibrium
            # (total load + the outline's reactions), so no linked reaction is read; it acts
            # at O, so it has no moment about O.
            for j in eachindex(basis)
                Wz = sum(l.pressure * s.area * l.direction[3] for l in basis[j] for s in l.shells)
                Wfp = zeros(3)
                for l in basis[j], s in l.shells
                    findfirst(y -> y === s, m.shell_elements) in inner.elements || continue
                    for nd in s.nodes
                        Wfp .+= _cl_about(inner, nd.position, l.pressure * s.area / 3 .* collect(l.direction), zeros(3))
                    end
                end
                r = m.S * X[:, j] .- _cl_node_loads(m, basis[j]; area = true)
                Redge = sum(r[n.globalID[3]] for n in m.nodes if !n.dof[3] && n !== col)
                Rcol = -(Wz + Redge)
                θ = X[col.globalID[4:6], j]
                kθ = collect(m.springs[1].stiffness[4:6])
                expect = -(Wfp .+ _cl_about(inner, col.position, [0.0, 0.0, Rcol], -kθ .* θ))
                @test maximum(abs, D[1:3, j] .- expect) <= _CL_TOL * maximum(abs, expect)
                @test maximum(abs, D[1:3, j] .+ D[4:6, j]) <= _CL_TOL * maximum(abs, expect)
            end
        end

        @testset "column as frame members above and below the master" begin
            m, shells, col, ends, links, inner, outer, basis, D, X, _ = p3(:members)
            scale = maximum(abs, D)
            @test _cl_miss(m, outer, 2, D, X, basis, m.S, links, scale) <= _CL_TOL
            # The column side extended through the (unloaded) members to their fixed ends:
            # the force the members apply at the master is the transport of those reactions.
            for j in eachindex(basis)
                Wfp = zeros(3)
                for l in basis[j], s in l.shells
                    findfirst(y -> y === s, m.shell_elements) in inner.elements || continue
                    for nd in s.nodes
                        Wfp .+= _cl_about(inner, nd.position, l.pressure * s.area / 3 .* collect(l.direction), zeros(3))
                    end
                end
                r = m.S * X[:, j]
                Rends = sum(_cl_about(inner, e.position, r[e.globalID[1:3]], r[e.globalID[4:6]]) for e in ends)
                expect = -(Wfp .+ Rends)
                @test maximum(abs, D[1:3, j] .- expect) <= _CL_TOL * maximum(abs, expect)
                @test maximum(abs, D[1:3, j] .+ D[4:6, j]) <= _CL_TOL * maximum(abs, expect)
            end
        end

        @testset "K6 a factor with a geometric stiffness: cut rows refused (0062 Q5)" begin
            # Linked or not, :cut rows on a factor with K_G are refused (proposal 0062 Q5).
            @test_throws "0062 Q5" p3(:members; kg = true)
        end
    end

    @testset "K7 exclude_shells: cut rows 0" begin
        m, sh, g = _cl_plate(xs, ys)
        link!(m, [RigidLink(g(3.0, 1.0), g(2.0, 1.0))])
        fx = factor_stiffness(m; exclude_shells = true)
        rm = recovery_map(m, fx, [RecoveryRow(:cut, 1, k, 0.0) for k in 1:3], basis_of(sh, g);
                          cuts = [_cl_cut(m, 2.0, :right)])
        @test iszero(rm._R) && iszero(rm.C)
    end

    @testset "K8 parts on a footprint: element sums, link term in the master's band, derivatives" begin
        # K4's model; the slave at (1.5, 1.5) moved by t·dx, the full-floor pressure 5 kPa + t·dp.
        function fp(t = 0.0; dx = (0.0, 0.0, 0.0), dp = 0.0)
            local m, sh, g, links, basis                  # not the testset's (closure scope)
            m, sh, g = _cl_plate(0.0:0.5:5.0, 0.0:0.5:3.0; move = Dict((1.5, 1.5) => t .* dx))
            colnode = g(2.5, 1.5)
            add_springs!(m, [Spring(colnode; kz = 5.0e8, krx = 2.0e7, kry = 2.0e7)])
            links = vec([RigidLink(colnode, g(x, y)) for x in 1.5:0.5:3.5, y in 0.5:0.5:2.5 if (x, y) != (2.5, 1.5)])
            link!(m, links)
            basis = [AbstractLoad[AreaLoad(sh, 5.0e3 + t * dp)],
                     AbstractLoad[AreaLoad(filter(s -> _cl_centroid(s)[2] > 2.0, sh), 3.0e3)]]
            band(e) = (y = _cl_centroid(m.shell_elements[e])[2]; y < 1.0 ? 1 : y < 2.0 ? 2 : 3)
            split(c) = ShellCut(c.nodes, c.elements, c.origin, c.axis; part = band.(c.elements))
            return m, sh, links, basis, split(_cl_cut(m, 2.0, :right; oy = 1.5)), split(_cl_cut(m, 2.0, :left; oy = 1.5))
        end
        rows = [RecoveryRow(:cut, 1, k, 0.0, p) for p in 0:3 for k in 1:3]
        function D_of(t; kw...)
            local m, sh, links, basis, right, f, U        # not the testset's (closure scope)
            m, sh, links, basis, right, _ = fp(t; kw...)
            f = factor_stiffness(m)
            U = solve(f, load_matrix(m, f, basis))
            return demands!(zeros(length(rows), length(basis)), recovery_map(m, f, rows, basis; cuts = [right]), f, U)
        end
        m, sh, links, basis, right, left = fp()
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        rm = recovery_map(m, f, rows, basis; cuts = [right])
        D = demands!(zeros(length(rows), length(basis)), rm, f, U)
        X = full_displacements(f, U)
        scale = maximum(abs, D)
        @test maximum(abs, D[4:6, :] .+ D[7:9, :] .+ D[10:12, :] .- D[1:3, :]) <= _CL_TOL * scale
        iscut = falses(length(m.nodes)); iscut[right.nodes] .= true
        for j in eachindex(basis)
            rhs = Asap._basis_rhs!(zeros(m.nDOFs), zeros(m.nDOFs), basis[j], zeros(12), nothing)
            lt = _cl_link_term(m, right, X[:, j], rhs, m.S, links)
            @test maximum(abs, lt) > 1e-3 * scale                 # the link term matters
            for p in 1:3
                out = zeros(3)
                for (i, e) in enumerate(right.elements)
                    right.part[i] == p || continue
                    s = m.shell_elements[e]
                    Ku = s.K * X[s.globalID, j]
                    fe = zeros(3)
                    for l in basis[j]
                        l isa AreaLoad && any(x -> x === s, l.shells) && (fe .+= l.pressure * s.area / 3 .* collect(l.direction))
                    end
                    for (q, nd) in enumerate(s.nodes)
                        iscut[nd.nodeID] && (out .+= _cl_about(right, nd.position, Ku[6q - 5:6q - 3] .- fe, Ku[6q - 2:6q]))
                    end
                end
                p == 2 && (out .+= lt)
                @test maximum(abs, D[3p .+ (1:3), j] .- out) <= _CL_TOL * scale
            end
        end
        # The left side: its slaves at (1.5, 1) and (1.5, 2) are off the cut on two bands.
        @test_throws "two parts" recovery_map(m, f, rows, basis; cuts = [left])
        @test recovery_map(m, f, rows[1:3], basis; cuts = [_cl_cut(m, 2.0, :left; oy = 1.5)]) isa RecoveryMap
        # Tangent and adjoint against central differences.
        kw = (; dx = (0.2, 0.15, 0.0), dp = 800.0)
        slave = findfirst(n -> collect(n.position) == [1.5, 1.5, 0.0], m.nodes)
        seeds = [ParameterSeed(nodes = [m.nodes[slave] => kw.dx], loads = [basis[1][1] => kw.dp])]
        dU = displacement_tangent(m, f, U, basis, seeds)
        dD = demand_tangent(m, f, rm, U, dU, basis, seeds)[:, :, 1]
        h = 1e-4
        fd = (D_of(h; kw...) .- D_of(-h; kw...)) ./ 2h
        @test maximum(abs, fd[4:12, :]) > 1e-6 * scale
        @test isapprox(dD, fd; rtol = 1e-6, atol = 1e-6 * maximum(abs, fd) + 1e-8 * scale)
        @test maximum(abs, dD[4:6, :] .+ dD[7:9, :] .+ dD[10:12, :] .- dD[1:3, :]) <= 1e-9 * maximum(abs, dD)
        W = reshape(cos.(1:length(rm.C)), size(rm.C))
        @test Asap.demand_adjoint(m, f, rm, U, W, basis, seeds)[1] ≈ sum(W .* dD) rtol = 1e-10
        Wp = zero(W); Wp[4:12, :] .= W[4:12, :]                     # the part rows alone
        @test Asap.demand_adjoint(m, f, rm, U, Wp, basis, seeds)[1] ≈ sum(Wp .* dD) rtol = 1e-10
    end
end
