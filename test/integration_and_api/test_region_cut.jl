#=
`region_cut`: `:cut` rows along region-boundary chains on meshes `Shell` makes
==============================================================================

M2 gate A1 (implementation plan row 2.0, 0037 D221): every `:cut` read closes statics
to 1e-9 relative on every mesh. `test_cut_rows.jl` proves it on hand-built structured
grids; here the cut is a chain of region edges in a `Shell` mesh (uniform Ruppert,
graded Ruppert, column patch), built by `region_cut` from a region and edge ids:

- R1 an open straight chain (a slanted seam), its default axis, and the same cut from
  the region given in the other orientation;
- R2 a closed chain (the whole outline of a head zone around a fixed column) and the
  same chain as the hole of the region outside it;
- R3 mutants: one side's rows against the other side's free body miss; dropping one
  side triangle is refused;
- R4 refusals, each naming the region.

The free body: minus the loads on the side's triangles and the reactions at the side's
off-cut nodes (forces and moments about O), as in `test_cut_rows.jl` C2.
=#

using Test
using Asap
using LinearAlgebra

const _RC_TOL = 1e-9
const _RC_SEC = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
const _RC_RECT = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
const _RC_HEAD = [(2.6, 1.6), (3.4, 1.6), (3.4, 2.4), (2.6, 2.4)]
const _RC_L = [(0.0, 0.0), (3.3, 0.0), (2.7, 4.0), (0.0, 4.0)]     # left of a slanted seam

_rc_regions(left = _RC_L) = [
    ShellRegion(left; id = :L, family = :halves),
    ShellRegion([(3.3, 0.0), (6.0, 0.0), (6.0, 4.0), (2.7, 4.0)]; id = :R, family = :halves),
    ShellRegion(_RC_HEAD; id = :head, family = :heads),
    ShellRegion(_RC_RECT; id = :rest, family = :heads, holes = [_RC_HEAD]),
]

# One fixture per mesher path; the slab is pinned on its outline and fixed at a column
# node (3, 2), so the plate is indeterminate and both reactions enter the free bodies.
_rc_meshes() = [
    ("uniform Ruppert", (;)),
    ("graded Ruppert", (refinement_edge_length = 0.15,)),
    ("column patch", (interior_patches = [ShellPatch(3.0, 2.0, 0.4, 0.4, _RC_SEC)],)),
]

function _rc_model(kw, regions; z = 0.0)
    corners = [Node([p[1], p[2], z], :pinned) for p in _RC_RECT]
    col = Node([3.0, 2.0, z], :fixed)
    shells = Shell(corners, _RC_SEC; edge_support_type = :pinned, target_edge_length = 0.5, interior_nodes = [col],
                   regions, kw...)
    m = Model(Node[], shells, AbstractLoad[])
    process!(m)
    return m, shells
end

_rc_centroid(s) = sum(collect(n.position) for n in s.nodes) ./ 3

# Two basis columns: the whole floor, and a patch load on x > 4 (not symmetric about the cuts).
_rc_basis(shells) = [AbstractLoad[AreaLoad(shells, 5.0e3)],
                     AbstractLoad[AreaLoad(filter(s -> _rc_centroid(s)[1] > 4.0, shells), 2.0e3)]]

"""The cut rows of `cuts` and every reaction, for every basis column."""
function _rc_demands(m, cuts, basis)
    restrained = [(i, k) for (i, n) in enumerate(m.nodes) for k in 1:6 if !n.dof[k]]
    rows = vcat([RecoveryRow(:cut, c, k, 0.0) for c in eachindex(cuts) for k in 1:3],
                [RecoveryRow(:reaction, i, k, 0.0) for (i, k) in restrained])
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis; cuts)
    return demands!(zeros(length(rows), length(basis)), rm, f, U), restrained
end

"""Largest relative miss of cut `c`'s rows against its free body, over the basis; `term`
(3 × columns) is added to the expected rows (the membrane term of a K_G factor)."""
function _rc_closure(m, cut, c, D, restrained, basis; term = zeros(3, length(basis)))
    iscut = falses(length(m.nodes)); iscut[cut.nodes] .= true
    onside = falses(length(m.nodes))
    for e in cut.elements, nd in m.shell_elements[e].nodes
        onside[findfirst(x -> x === nd, m.nodes)] = true
    end
    O = collect(cut.origin); t = collect(cut.axis); ẑ = [0.0, 0.0, 1.0]; ν = cross(t, ẑ)
    worst = 0.0
    for j in eachindex(basis)
        F = zeros(3); M = zeros(3)
        for load in basis[j], s in (load isa AreaLoad ? load.shells : ())
            findfirst(x -> x === s, m.shell_elements) in cut.elements || continue
            for nd in s.nodes
                f = load.pressure * s.area / 3 .* collect(load.direction)
                F .+= f; M .+= cross(collect(nd.position) .- O, f)
            end
        end
        for (r, (i, k)) in enumerate(restrained)
            (onside[i] && !iscut[i]) || continue
            v = D[size(D, 1) - length(restrained) + r, j]     # reaction rows follow the cut rows
            if k <= 3
                e = zeros(3); e[k] = v
                F .+= e; M .+= cross(collect(m.nodes[i].position) .- O, e)
            else
                M[k - 3] += v
            end
        end
        expect = -[dot(F, ẑ), dot(M, t), dot(M, ν)] .+ term[:, j]
        got = D[3(c - 1) .+ (1:3), j]
        scale = max(maximum(abs, expect), maximum(abs, F) * 7.2)   # 7.2 m: the slab diagonal
        @test abs(got[1]) > 1e-3 * scale                            # not trivially zero
        worst = max(worst, maximum(abs, got .- expect) / scale)
    end
    return worst
end

"""On factor `f`: the cut rows of `cuts` and every reaction, every basis column, and the
full displacements."""
function _rc_factor_demands(m, f, cuts, basis)
    restrained = [(i, k) for (i, n) in enumerate(m.nodes) for k in 1:6 if !n.dof[k]]
    rows = vcat([RecoveryRow(:cut, c, k, 0.0) for c in eachindex(cuts) for k in 1:3],
                [RecoveryRow(:reaction, i, k, 0.0) for (i, k) in restrained])
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis; cuts)
    return demands!(zeros(length(rows), length(basis)), rm, f, U), restrained, U, rows
end

"""`r = K u − p` at every restrained DOF, from the matrix `K` and the loads' own
definitions (`p·area/3·direction` per shell node, a node force at its node), independent of
`recovery_map`."""
function _rc_reactions(m, K, Ufull, basis, restrained)
    out = zeros(length(restrained), length(basis))
    for j in eachindex(basis)
        p = zeros(m.nDOFs)
        for load in basis[j]
            if load isa AreaLoad
                for s in load.shells, nd in s.nodes
                    p[nd.globalID[1:3]] .+= load.pressure * s.area / 3 .* collect(load.direction)
                end
            else
                p[load.node.globalID[1:3]] .+= load.value
            end
        end
        r = K * Ufull[:, j] - p
        out[:, j] = [r[m.nodes[i].globalID[k]] for (i, k) in restrained]
    end
    return out
end

"""The side's membrane term on a K_G factor, per row and basis column: `Σ_e ρ_kᵀ K_G,e u_e`
over the side elements and all their nodes, `ρ_k` the rigid mode of row k (translation
along ẑ; rotation about t or ν through O), from `geometric_stiffness(e, m)` at the model's
state. `K_e ρ_k = 0`, and `K_G,e ρ_1 = 0`; a rigid rotation has slopes, so the moment rows'
free body about the undeformed positions gains this term."""
function _rc_kg_term(m, cut, Ufull)
    O = collect(cut.origin); t = collect(cut.axis); ẑ = [0.0, 0.0, 1.0]; ν = cross(t, ẑ)
    term = zeros(3, size(Ufull, 2))
    for e in cut.elements
        s = m.shell_elements[e]
        Ge = geometric_stiffness(s, m)
        ρ = [vcat((vcat(zeros(2), 1.0, zeros(3)) for nd in s.nodes)...),
             vcat((vcat(cross(t, collect(nd.position) .- O), t) for nd in s.nodes)...),
             vcat((vcat(cross(ν, collect(nd.position) .- O), ν) for nd in s.nodes)...)]
        for j in axes(Ufull, 2), k in 1:3
            term[k, j] += dot(ρ[k], Ge * Ufull[s.globalID, j])
        end
    end
    return term
end

"""The forces and moments about cut `cut`'s O (rows k = 1, 2, 3) of the reactions `R`
(rows `restrained`) at its cut nodes."""
function _rc_cut_node_reactions(m, cut, R, restrained)
    O = collect(cut.origin); t = collect(cut.axis); ẑ = [0.0, 0.0, 1.0]; ν = cross(t, ẑ)
    out = zeros(3, size(R, 2))
    for (r, (i, k)) in enumerate(restrained), j in axes(R, 2)
        i in cut.nodes || continue
        F = zeros(3); M = zeros(3)
        k <= 3 ? (F[k] = R[r, j]; M .= cross(collect(m.nodes[i].position) .- O, F)) : (M[k - 3] = R[r, j])
        out[:, j] .+= [dot(F, ẑ), dot(M, t), dot(M, ν)]
    end
    return out
end

@testset "region_cut: :cut closure on Shell meshes (M2 A1)" begin
    for (name, kw) in _rc_meshes()
        @testset "$name" begin
            regions = _rc_regions()
            m, shells = _rc_model(kw, regions)
            tri = region_triangles(shells, regions)               # once per mesh
            basis = _rc_basis(shells)

            # R1: the seam, edge 2 of :L, (3.3, 0) → (2.7, 4); :L is on the left of the axis.
            seam = region_cut(m, shells, regions, tri, :L, [2])
            @test collect(seam.axis) ≈ normalize([-0.6, 4.0, 0.0]) rtol = 1e-14
            @test seam.origin == (3.3, 0.0, 0.0)
            # Independent of the code under test: the cut nodes are exactly the mesh nodes
            # on the seam line x = 3.3 - 0.15 y.
            online = [i for (i, nd) in enumerate(m.nodes) if abs(nd.position[1] - (3.3 - 0.15 * nd.position[2])) <= 1e-9]
            @test sort(seam.nodes) == online
            @test length(online) >= 9                           # at least 4 m / 0.5 m + 1
            # The region given clockwise: the seam is edge 2 again, run the other way, so the
            # default flips it back: same axis, origin at the seam's other end.
            regions_cw = _rc_regions(reverse(_RC_L))
            m_cw, shells_cw = _rc_model(kw, regions_cw)
            seam_cw = region_cut(m_cw, shells_cw, regions_cw, region_triangles(shells_cw, regions_cw), :L, [2])
            @test collect(seam_cw.axis) ≈ collect(seam.axis) rtol = 1e-14
            @test seam_cw.origin == (2.7, 4.0, 0.0)
            # R2: the head outline (closed, edges 2, 3, 4, 1) and the same loop as :rest's hole.
            O = (3.0, 2.0, 0.0)
            head = region_cut(m, shells, regions, tri, :head, [2, 3, 4, 1]; origin = O, axis = (1.0, 0.0, 0.0))
            ring = region_cut(m, shells, regions, tri, :rest, 1:4; loop = 2, origin = O, axis = (1.0, 0.0, 0.0))
            @test sort(head.nodes) == sort(ring.nodes)
            @test isempty(intersect(head.elements, ring.elements))
            @test length(head.elements) + length(ring.elements) == length(shells)

            cuts = [seam, head, ring]
            D, restrained = _rc_demands(m, cuts, basis)
            for c in eachindex(cuts)
                @test _rc_closure(m, cuts[c], c, D, restrained, basis) <= _RC_TOL
            end
            # The head and the slab outside it: the cut nodes carry no load or reaction but
            # the column's (inside the head), so the two shear rows sum to zero.
            @test abs(D[4, 1] + D[7, 1]) <= _RC_TOL * abs(D[4, 1])
            # The clockwise region gives the same shear and moment about the seam (O moves
            # along the axis, which changes only the moment about ν).
            basis_cw = _rc_basis(shells_cw)
            Dcw, rcw = _rc_demands(m_cw, [seam_cw], basis_cw)
            @test _rc_closure(m_cw, seam_cw, 1, Dcw, rcw, basis_cw) <= _RC_TOL
            if name != "column patch"   # same mesh both ways: the patch mesh is checked above
                @test maximum(abs, Dcw[1:2, :] .- D[1:2, :]) <= _RC_TOL * maximum(abs, D[1:2, :])
            end

            # R3 mutants. The other side's free body: :R's edge 4 is the same seam; the rows
            # of :L's side against :R's free body miss by the load on the seam's triangles.
            seam_r = region_cut(m, shells, regions, tri, :R, [4])
            @test sort(seam_r.nodes) == sort(seam.nodes)
            Ds, rs = _rc_demands(m, [seam, seam_r], basis)
            @test _rc_closure(m, seam_r, 2, Ds, rs, basis) <= _RC_TOL
            @test _rc_closure(m, seam_r, 1, Ds, rs, basis) > 1e-3
            # One side triangle dropped: its off-cut nodes then border a triangle off the side.
            far = findfirst(e -> !any(nd -> findfirst(x -> x === nd, m.nodes) in seam.nodes,
                                      m.shell_elements[e].nodes), seam.elements)
            short = ShellCut(seam.nodes, deleteat!(copy(seam.elements), far), seam.origin, seam.axis)
            @test_throws "does not separate the side" _rc_demands(m, [short], basis)
        end
    end

    @testset "R6 a model with frame elements" begin
        # Shell element ids follow the frame elements' (make_ids!), so a load term that
        # indexed shell_elements by elementID found no side shell and dropped the side's
        # load share at the cut nodes, silently (the rows missed their free body by
        # 3.9 kN of 20.8 kN here). A column under the slab at the seam's node (3, 2).
        regions = _rc_regions()
        corners = [Node([p[1], p[2], 0.0], :pinned) for p in _RC_RECT]
        col = Node([3.0, 2.0, 0.0], :free)
        base = Node([3.0, 2.0, -3.0], :fixed)
        shells = Shell(corners, _RC_SEC; edge_support_type = :pinned, target_edge_length = 0.5,
                       interior_nodes = [col], regions)
        colsec = Section(; A = 0.09, E = 30e9, G = 12.5e9, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.1e-3, ρ = 0.0)   # 0.3 m square
        m = Model([base], [Element(base, col, colsec)], shells, AbstractLoad[])
        process!(m)
        @test m.shell_elements[1].elementID == 2
        tri = region_triangles(shells, regions)
        seam = region_cut(m, shells, regions, tri, :L, [2])
        seam_r = region_cut(m, shells, regions, tri, :R, [4])
        @test findfirst(x -> x === col, m.nodes) in seam.nodes
        basis = [AbstractLoad[AreaLoad(shells, 5.0e3), NodeForce(col, [5e4, 2e4, 0.0])],
                 AbstractLoad[AreaLoad(filter(s -> _rc_centroid(s)[1] > 4.0, shells), 2.0e3)]]
        D, restrained = _rc_demands(m, [seam, seam_r], basis)
        @test _rc_closure(m, seam, 1, D, restrained, basis) <= _RC_TOL
        @test _rc_closure(m, seam_r, 2, D, restrained, basis) <= _RC_TOL
    end

    @testset "R4 refusals name the region" begin
        regions = _rc_regions()
        m, shells = _rc_model((;), regions)
        tri = region_triangles(shells, regions)
        # A classification of another mesh is refused.
        mg, sg = _rc_model((refinement_edge_length = 0.15,), regions)
        @test_throws "pass region_triangles(shells, regions) of the current mesh" region_cut(m, shells, regions, region_triangles(sg, regions), :L, [2])
        @test_throws "region nope is not in" region_cut(m, shells, regions, tri, :nope, [1])
        @test_throws "region_cut: region L (family halves): loop 2 is out of range" region_cut(m, shells, regions, tri, :L, [1]; loop = 2)
        @test_throws "out of range 1:4" region_cut(m, shells, regions, tri, :L, [5])
        @test_throws "no edges" region_cut(m, shells, regions, tri, :L, Int[])
        @test_throws "repeat" region_cut(m, shells, regions, tri, :L, [2, 2])
        @test_throws "not contiguous" region_cut(m, shells, regions, tri, :L, [1, 3])
        @test_throws "not one straight open line" region_cut(m, shells, regions, tri, :L, [1, 2])
        @test_throws "not one straight open line" region_cut(m, shells, regions, tri, :head, 1:4)
        @test_throws "not one straight open line" region_cut(m, shells, regions, tri, :rest, [1]; loop = 2)
        # Ids are not unique across families by construction: a repeated id is refused, never
        # resolved to the first match (critic S1: the wrong section, silently).
        dup = vcat(regions, [ShellRegion([(0.0, 0.0), (2.0, 0.0), (2.0, 4.0), (0.0, 4.0)]; id = :L, family = :thirds),
                             ShellRegion([(2.0, 0.0), (6.0, 0.0), (6.0, 4.0), (2.0, 4.0)]; id = :M, family = :thirds)])
        md, sd = _rc_model((;), dup)
        @test_throws "region id L names 2 regions" region_cut(md, sd, dup, region_triangles(sd, dup), :L, [2])
        # The default origin is at the floor's level.
        mz, sz = _rc_model((;), regions; z = 3.0)
        @test region_cut(mz, sz, regions, region_triangles(sz, regions), :L, [2]).origin == (3.3, 0.0, 3.0)
        @test_throws "both origin and axis" region_cut(m, shells, regions, tri, :L, [2]; origin = (0.0, 0.0, 0.0))
        # A cut whose region borders other triangles off the chain is refused by recovery_map.
        open_edge = region_cut(m, shells, regions, tri, :head, [1]; origin = (3.0, 1.6, 0.0), axis = (1.0, 0.0, 0.0))
        @test_throws "does not separate the side" _rc_demands(m, [open_edge], _rc_basis(shells))
        # Triangles not in the model.
        m2, _ = _rc_model((;), regions)
        @test_throws "is not in the model" region_cut(m2, shells, regions, tri, :L, [2])
    end

    @testset "R5 a factor with a geometric stiffness (audit S-1)" begin
        # A :cut row of a K_G factor is w·(K_e + K_G,e)·u_e: the free body of the matrix
        # solved (2.6 % off on the prestress fixture with K_e alone). Reactions are
        # (S + K_G)u − p, both checked against sums from the matrices.
        regions = _rc_regions()
        nc = 6                                                   # two cuts × three rows
        @testset "shell membrane prestress" begin
            m, shells = _rc_model((;), regions)
            pre = AbstractLoad[]
            for n in unique(n for s in shells for n in s.nodes)
                d = (3.0 - n.position[1], 2.0 - n.position[2])
                0.6 < hypot(d...) < 1.6 && push!(pre, NodeForce(n, [2e6 * d[1], 2e6 * d[2], 0.0]))
            end
            mp = Model(Node[], shells, pre)
            process!(mp)
            solve!(mp)
            Kg = assemble_geometric_stiffness(mp)
            tri = region_triangles(shells, regions)
            seam = region_cut(mp, shells, regions, tri, :L, [2])
            seam_r = region_cut(mp, shells, regions, tri, :R, [4]; origin = seam.origin, axis = seam.axis)
            cuts = [seam, seam_r]
            basis = _rc_basis(shells)
            fg = factor_stiffness(mp; geometric_stiffness = Kg)
            D, restrained, U, rows = _rc_factor_demands(mp, fg, cuts, basis)
            Uf = full_displacements(fg, U)
            Rind = _rc_reactions(mp, mp.S + Kg, Uf, basis, restrained)
            @test maximum(abs, D[nc+1:end, :] .- Rind) <= _RC_TOL * maximum(abs, Rind)
            Dind = vcat(D[1:nc, :], Rind)
            tL = _rc_kg_term(mp, seam, Uf); tR = _rc_kg_term(mp, seam_r, Uf)
            @test maximum(abs, tL[1, :]) <= 1e-9 * maximum(abs, D[1, :])     # K_G,e ρ_1 = 0
            @test maximum(abs, tL[2:3, :]) > 1e-3 * maximum(abs, D[2:3, :])  # the moment rows need it
            @test _rc_closure(mp, seam, 1, Dind, restrained, basis; term = tL) <= _RC_TOL
            @test _rc_closure(mp, seam_r, 2, Dind, restrained, basis; term = tR) <= _RC_TOL
            # The two sides, in one frame: each row pair sums to the reactions at the seam's
            # nodes (the column and the two outline ends), from the matrices, node by node.
            Rcut = _rc_cut_node_reactions(mp, seam, Rind, restrained)
            @test maximum(abs, D[1:3, :] .+ D[4:6, :] .- Rcut) <= _RC_TOL * maximum(abs, D[1:6, :])
            # K_G changes the answer, and the rows without K_G,e (the factor without K_G
            # read on this solution) miss the free body: the term is needed.
            f0 = factor_stiffness(mp)
            U0 = solve(f0, load_matrix(mp, f0, basis))
            @test maximum(abs, U .- U0) > 1e-3 * maximum(abs, U0)
            D0 = demands!(zeros(nc, length(basis)), recovery_map(mp, f0, rows[1:nc], basis; cuts), f0, U)
            @test _rc_closure(mp, seam, 1, vcat(D0, Rind), restrained, basis; term = tL) > 1e-3
            # The factor keeps a copy: a caller changing its matrix afterwards changes nothing.
            Kc = copy(Kg)
            fc = factor_stiffness(mp; geometric_stiffness = Kc)
            Kc .*= 2.0
            @test _rc_factor_demands(mp, fc, cuts, basis)[1] == D
            # A scaled K_G has no share per element: cut rows refused, reaction rows built
            # with the matrix solved.
            Kh = 0.5 .* Kg
            fh = factor_stiffness(mp; geometric_stiffness = Kh)
            @test_throws "is not assemble_geometric_stiffness(model)" recovery_map(mp, fh, rows[1:1], basis; cuts)
            rrows = rows[nc+1:end]
            Uh = solve(fh, load_matrix(mp, fh, basis))
            Dh = demands!(zeros(length(rrows), length(basis)), recovery_map(mp, fh, rrows, basis), fh, Uh)
            Rh = _rc_reactions(mp, mp.S + Kh, full_displacements(fh, Uh), basis, restrained)
            @test maximum(abs, Dh .- Rh) <= _RC_TOL * maximum(abs, Rh)
            # A K_G from another solved state: the model re-solved under 1.5× the prestress.
            for l in mp.loads
                l.value = l.value .* 1.5
            end
            update!(mp; loads_only = true)
            solve!(mp)
            @test_throws "is not assemble_geometric_stiffness(model)" recovery_map(mp, fg, rows[1:1], basis; cuts)
            # Refactored at that state (the record rewritten in place: same pattern) it is
            # built and closes again.
            Kg2 = assemble_geometric_stiffness(mp)
            rec = fg.Kg
            fg2 = refactor!(fg, mp; geometric_stiffness = Kg2)
            @test fg2.Kg === rec && fg2.Kg == Kg2
            D2, _, U2, _ = _rc_factor_demands(mp, fg2, cuts, basis)
            R2 = _rc_reactions(mp, mp.S + Kg2, full_displacements(fg2, U2), basis, restrained)
            @test _rc_closure(mp, seam, 1, vcat(D2[1:nc, :], R2), restrained, basis;
                              term = _rc_kg_term(mp, seam, full_displacements(fg2, U2))) <= _RC_TOL
        end

        @testset "frame P-Δ only" begin
            # A column under the slab at (3, 2), pinned to it (so the plate's membrane stays
            # exactly unstressed under gravity): K_G is the column's alone.
            corners = [Node([p[1], p[2], 0.0], :pinned) for p in _RC_RECT]
            col = Node([3.0, 2.0, 0.0], :free)
            base = Node([3.0, 2.0, -3.0], :fixed)
            shells = Shell(corners, _RC_SEC; edge_support_type = :pinned, target_edge_length = 0.5,
                           interior_nodes = [col], regions)
            colsec = Section(; A = 0.09, E = 30e9, G = 12.5e9, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.1e-3, ρ = 0.0)   # 0.3 m square
            column = Element(base, col, colsec; release = :fixedfree)
            mf = Model([base], [column], shells, AbstractLoad[AreaLoad(shells, 2e5)])
            process!(mf)
            solve!(mf)
            Kg = assemble_geometric_stiffness(mf)
            @test all(s -> iszero(geometric_stiffness(s, mf)), shells)
            @test norm(geometric_stiffness(column), Inf) > 1e5
            tri = region_triangles(shells, regions)
            seam = region_cut(mf, shells, regions, tri, :L, [2])
            seam_r = region_cut(mf, shells, regions, tri, :R, [4]; origin = seam.origin, axis = seam.axis)
            cuts = [seam, seam_r]
            @test findfirst(x -> x === col, mf.nodes) in seam.nodes                    # the column is on the seam
            basis = [AbstractLoad[AreaLoad(shells, 5.0e3), NodeForce(col, [5e4, 2e4, 0.0])],
                     AbstractLoad[AreaLoad(filter(s -> _rc_centroid(s)[1] > 4.0, shells), 2.0e3)]]
            fg = factor_stiffness(mf; geometric_stiffness = Kg)
            D, restrained, U, rows = _rc_factor_demands(mf, fg, cuts, basis)
            Rind = _rc_reactions(mf, mf.S + Kg, full_displacements(fg, U), basis, restrained)
            @test maximum(abs, D[nc+1:end, :] .- Rind) <= _RC_TOL * maximum(abs, Rind)
            Dind = vcat(D[1:nc, :], Rind)
            @test _rc_closure(mf, seam, 1, Dind, restrained, basis) <= _RC_TOL
            @test _rc_closure(mf, seam_r, 2, Dind, restrained, basis) <= _RC_TOL
            # P-Δ changes the solution (the slab braces the column top, so by 5e-6 of it,
            # far above the solve's rounding); the side shells carry no K_G,e, so the rows
            # equal the rows without it read on the same solution, exactly.
            f0 = factor_stiffness(mf)
            U0 = solve(f0, load_matrix(mf, f0, basis))
            @test maximum(abs, U .- U0) > 1e-6 * maximum(abs, U0)
            @test demands!(zeros(nc, length(basis)), recovery_map(mf, f0, rows[1:nc], basis; cuts), f0, U) == D[1:nc, :]
        end
    end

    @testset "R5 a cut along a linked footprint (audit S-3; 0061 §5)" begin
        # S-3: a cut along a column footprint whose inside nodes are tied by footprint_links.
        # On the column side the triangles move rigidly; the link forces at the cut nodes
        # are the row's link term (1.5 kN against about 61 kN without it, refused until
        # 0061 §5). The two sides are equal and opposite; the free bodies are in
        # test_cut_links.jl K5.
        c = (3.0, 3.0); a = 0.6
        fp = [(c[1] - a / 2, c[2] - a / 2), (c[1] + a / 2, c[2] - a / 2),
              (c[1] + a / 2, c[2] + a / 2), (c[1] - a / 2, c[2] + a / 2)]
        slab = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]
        fregions = [ShellRegion(fp; id = :col, family = :heads),
                    ShellRegion(slab; id = :rest, family = :heads, holes = [fp])]
        fcorners = [Node([p[1], p[2], 0.0], :pinned) for p in slab]
        fcol = Node([c[1], c[2], 0.0], [false, false, false, true, true, false])
        fshells = Shell(fcorners, _RC_SEC; edge_support_type = :pinned, target_edge_length = 0.4, interior_nodes = [fcol], regions = fregions)
        mf = Model(Node[], fshells, AbstractLoad[])
        process!(mf)
        kθ = 4 * 30e9 * (a^4 / 12) / 3.5
        add_springs!(mf, [Spring(fcol; krx = kθ, kry = kθ)])
        links = footprint_links(fshells, fcol, fp)
        ftri = region_triangles(fshells, fregions)
        O = (c[1], c[2], 0.0)
        inner = region_cut(mf, fshells, fregions, ftri, :col, 1:4; origin = O, axis = (1.0, 0.0, 0.0))
        outer = region_cut(mf, fshells, fregions, ftri, :rest, 1:4; loop = 2, origin = O, axis = (1.0, 0.0, 0.0))
        fbasis = [AbstractLoad[AreaLoad(fshells, 5.0e3)]]
        fl = factor_stiffness(mf; links)
        rows = [RecoveryRow(:cut, j, k, 0.0) for j in 1:2 for k in 1:3]
        for f in (fl, factor_stiffness(mf))                      # with and without links
            U = solve(f, load_matrix(mf, f, fbasis))
            D = demands!(zeros(6, 1), recovery_map(mf, f, rows, fbasis; cuts = [inner, outer]), f, U)
            @test maximum(abs, D[1:3, :] .+ D[4:6, :]) <= _RC_TOL * maximum(abs, D)
            @test abs(D[1, 1]) > 3.0e4                           # not the footprint's load share
        end
    end
end
