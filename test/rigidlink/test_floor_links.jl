#=
L6 (proposal 0061 §3.3, §8; piece 6, register A-480): `condense_floor(model, retained)`
through the model's rigid links
=====================================================================================

A footprint is rigid in plane, so a floor condensed without its links would be a softer
diaphragm, silently. `condense_floor(model, …)` condenses on the reduced coordinates of
`_floor_link_map` (each tied slave's in-plane translation from its master's translation and
rotation), with a retained master's rotation about the normal as a third row. Checked
against two oracles independent of the link map's code:

- *Lagrange oracle* (`_fl_oracle`): the constraint matrix C written here from the link
  equations `u_B − u_A − θ_A × r = 0` (in-plane components; the cross product spelled out,
  not through `rigid_link_transformation`), on the floor's membrane stiffness; S from the
  saddle system `[K Cᵀ E; C 0 0; Eᵀ 0 0]` with the retained DOFs prescribed (E selects
  them): S e_k = −ν. Pass: rtol 1e-9 on the whole matrix (ENGINEERING JUDGMENT: two exact
  formulations in Float64, as L1).
- *Full linked solve* (`solve!` on a membrane-only model with the links, through the
  model's own G): loads on the retained DOFs, a moment on the master's θ_z included, and
  loads on interior nodes and slaves through `condense_floor_load` and
  `recover_floor_displacements`; displacements to rtol 1e-9 (as the unlinked floor tests).

Fixture (`_fl_floor`): 8 × 8 cells on 6 × 6 m, z = 0, a column at the centre whose
footprint is the 8 surrounding nodes. Masters: the centre node (`:floor`), a node off the
mesh in plane (`:beside`: its translations are DOFs of the reduction), or a node 0.4 m
above the floor (`:above`: the θ about e1 and e2 enter through r·n, axes 4 and 5; the
centre node is then a slave too).
=#

using Test, Asap, LinearAlgebra, SparseArrays
using Asap: condense_floor_adjoint, FloorCondensationCache   # internal (0067: not exported)

const _FL_E = 30e9
const _FL_RTOL = 1e-9

function _fl_floor(; master = :floor, release = ntuple(_ -> false, 6), relk = 0,
                   membrane_only = false, t = 0.2, tilt = 0.0, rot = 0.0)
    n = 9; h = 6.0 / (n - 1)
    grid = [Node([(i - 1) * h * cos(rot), (j - 1) * h, tilt * (i - 1) * h + (i - 1) * h * sin(rot)], :free) for i in 1:n, j in 1:n]
    sec() = ShellSection(; t = t, E = _FL_E, ν = 0.2, ρ = 0.0)
    shells = ShellTri3[]
    for i in 1:(n - 1), j in 1:(n - 1)
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, ShellTri3((a, b, c), sec(); membrane_only), ShellTri3((a, c, d), sec(); membrane_only))
    end
    centre = grid[5, 5]
    ring = [grid[i, j] for i in 4:6, j in 4:6 if (i, j) != (5, 5)]
    nodes = vec(grid)
    if master === :floor
        A = centre; slaves = ring
    else
        A = Node(master === :above ? [3.1, 2.95, 0.4] : [3.1, 2.95, 0.0], :free)
        push!(nodes, A); slaves = vcat(ring, [centre])
    end
    links = [RigidLink(A, s; release = k == relk ? release : ntuple(_ -> false, 6)) for (k, s) in enumerate(slaves)]
    m = Model(nodes, shells, AbstractLoad[])
    link!(m, links)
    edge = [grid[1, 1], grid[9, 1], grid[9, 9], grid[1, 9], grid[5, 1], grid[9, 5], grid[5, 9], grid[1, 5]]
    return (; m, grid, shells, A, slaves, links, edge, centre)
end

"""The Lagrange oracle: S of `fc` from C written from the link equations (see the header)."""
function _fl_oracle(fc, links, shells)
    nodes, _, conn, coords = Asap._floor_topology(shells)
    nn = length(nodes)
    idx = IdDict(nd => j for (j, nd) in enumerate(nodes))
    extra = IdDict{Tuple{Node, Int}, Int}(); nx = Ref(2nn)
    var(nd, c) = (c <= 2 && haskey(idx, nd)) ? 2idx[nd] - 2 + c : get!(() -> (nx[] += 1), extra, (nd, c))
    rows = Vector{Vector{Pair{Int, Float64}}}()
    for l in links
        haskey(idx, l.nodeB) || continue
        r0 = l.nodeB.position .- l.nodeA.position
        # the offset and rotations in the floor's basis (e1, e2, normal): on a tilted floor the
        # in-plane equations are the e1, e2 components, θ = (θ_e1, θ_e2, θ_n) = c 4, 5, 6 (A-777)
        r = [dot(fc.e1, r0), dot(fc.e2, r0), dot(fc.normal, r0)]
        r[abs.(r) .<= 1e-12 * norm(r0)] .= 0.0          # round-off in r_n would add a variable and a gauge row
        # (θ × r)_1 = θ2 r3 − θ3 r2,  (θ × r)_2 = θ3 r1 − θ1 r3
        cross = ((5 => r[3], 6 => -r[2]), (6 => r[1], 4 => -r[3]))
        for i in 1:2
            l.release[i] && continue
            row = [var(l.nodeB, i) => 1.0, var(l.nodeA, i) => -1.0]
            for (c, v) in cross[i]
                v == 0 || push!(row, var(l.nodeA, c) => -v)
            end
            push!(rows, row)
        end
    end
    # Gauge: a master off the plane that is not retained has a zero-energy direction (its
    # in-plane translation against r_z·(ẑ × θ)), on which S does not depend; hold its θx, θy.
    for ((nd, c), _) in collect(extra)
        c in (4, 5) && !any(x -> x === nd, fc.retained) && push!(rows, [var(nd, c) => 1.0])
    end
    R = [ax <= 2 ? var(fc.retained[k], ax) : var(fc.retained[k], (6, 4, 5)[ax - 2]) for (k, ax) in fc.dofs]
    N = nx[]
    C = zeros(length(rows), N)
    for (q, row) in enumerate(rows), (c, v) in row
        C[q, c] += v
    end
    rel = coords .- coords[:, 1]
    As = Matrix{Float64}[Asap._floor_AB(s)[1] for s in shells]
    K = zeros(N, N)
    K[1:2nn, 1:2nn] .= Matrix(Asap._assemble_floor_membrane(rel, conn, As, 1.0, fc.e1, fc.e2))
    E = zeros(N, length(R)); for (p, c) in enumerate(R); E[c, p] = 1.0; end
    nc, nr = size(C, 1), length(R)
    Ksad = [K C' E; C zeros(nc, nc + nr); E' zeros(nr, nc + nr)]
    sol = Ksad \ [zeros(N + nc, nr); Matrix(1.0I, nr, nr)]
    S = -sol[(N + nc + 1):end, :]
    return 0.5 .* (S .+ S')
end

relS(a, b) = norm(a .- b) / norm(b)

@testset "L6: condense_floor through the model's links (0061 piece 6, A-480)" begin

    @testset "Lagrange oracle: master $master, retained or not" for master in (:floor, :beside, :above)
        h = _fl_floor(; master)
        fc = condense_floor(h.m, vcat(h.edge, [h.A]))
        @test fc.T !== nothing
        axes_A = [ax for (k, ax) in fc.dofs if k == length(h.edge) + 1]
        @test axes_A == (master === :above ? [1, 2, 3, 4, 5] : [1, 2, 3])
        @test relS(fc.S, _fl_oracle(fc, h.links, h.shells)) < _FL_RTOL
        # the master condensed with the interior: the footprint stays a rigid inclusion
        fci = condense_floor(h.m, h.edge)
        @test length(fci.dofs) == 2 * length(h.edge)
        @test relS(fci.S, _fl_oracle(fci, h.links, h.shells)) < _FL_RTOL
        # the links stiffen the floor: dropping one moves S far beyond the tolerance
        @test relS(fci.S, _fl_oracle(fci, h.links[2:end], h.shells)) > 1e-4
    end

    @testset "tilted floor: the in-plane projection against the oracle (A-777)" for master in (:floor, :beside, :above)
        h = _fl_floor(; master, tilt = 0.5)                  # slope 0.5: e1 = (1, 0, 0.5)/√1.25
        fc = condense_floor(h.m, vcat(h.edge, [h.A]))
        @test fc.e1[3] > 0.4 && fc.normal[3] < 0.95          # a tilted basis, not horizontal
        @test relS(fc.S, _fl_oracle(fc, h.links, h.shells)) < _FL_RTOL
    end

    @testset "a floor turned about y is the flat floor: S is the same (congruence, A-777)" begin
        h0 = _fl_floor(); fc0 = condense_floor(h0.m, vcat(h0.edge, [h0.A]))
        S0 = copy(fc0.S)                                       # before the next model takes the nodes
        h1 = _fl_floor(; rot = 0.4)
        fc1 = condense_floor(h1.m, vcat(h1.edge, [h1.A]))
        @test fc1.e1[3] > 0.3
        @test relS(fc1.S, S0) < _FL_RTOL
    end

    @testset "a released in-plane translation is the slave's own DOF" begin
        h = _fl_floor(; relk = 3, release = (true, false, false, false, false, false))
        fc = condense_floor(h.m, vcat(h.edge, [h.A]))
        @test relS(fc.S, _fl_oracle(fc, h.links, h.shells)) < _FL_RTOL
        hx = _fl_floor()
        @test relS(fc.S, condense_floor(hx.m, vcat(hx.edge, [hx.A])).S) > 1e-6   # the release matters
    end

    @testset "full linked solve: loads on the retained DOFs and inside the floor" begin
        h = _fl_floor(; membrane_only = true)
        for nd in h.m.nodes
            tied = any(s -> s === nd, h.slaves)
            nd.dof = nd === h.A ? [true, true, false, false, false, true] :
                     tied ? fill(true, 6) : [true, true, false, false, false, false]
        end
        h.edge[1].dof = fill(false, 6); h.edge[2].dof = [true, false, false, false, false, false]
        process!(h.m)
        retained = vcat(h.edge, [h.A])
        fc = condense_floor(h.m, retained)
        # retained loads (with a moment on the master) and interior loads, on slaves too
        fq = zeros(2 * length(fc.nodes))
        for (j, nd) in enumerate(fc.nodes)
            fq[2j - 1] = 1.0e4 * sin(1.3j); fq[2j] = 1.0e4 * cos(0.7j)
        end
        Mz = 2.5e4
        fb = condense_floor_load(fc, fq)                     # before the model's loads are edited
        fb[floor_dof_index(fc, h.A, 3)] += Mz
        loads = AbstractLoad[NodeForce(nd, [fq[2j - 1], fq[2j], 0.0]) for (j, nd) in enumerate(fc.nodes)]
        push!(loads, NodeMoment(h.A, [0.0, 0.0, Mz]))
        append!(h.m.loads, loads)
        process!(h.m); Asap._first_order_state!(h.m, "test")
        # the same through the condensation (pins: rows of edge 1, and y of edge 2)
        fixed = [floor_dof_index(fc, h.edge[1], 1), floor_dof_index(fc, h.edge[1], 2),
                 floor_dof_index(fc, h.edge[2], 2)]
        free = setdiff(eachindex(fb), fixed)
        ub = zeros(length(fb))
        ub[free] = Symmetric(fc.S[free, free]) \ fb[free]
        # Model edits after condensation: read the arrays, not through fc's checked readers
        q = fc.T * begin
            z = zeros(size(fc.T, 2)); z[fc._bdofs] = ub
            z[fc._idofs] = fc._F \ (fc.T' * fq)[fc._idofs] .- fc._F \ (fc._K_ib * ub); z
        end
        qm = reduce(vcat, [[nd.displacement[1], nd.displacement[2]] for nd in fc.nodes])
        @test relS(q, qm) < _FL_RTOL
        @test isapprox(ub[floor_dof_index(fc, h.A, 3)], h.A.displacement[6]; rtol = _FL_RTOL)
    end

    @testset "condense_floor_load and recover_floor_displacements read the link map" begin
        h = _fl_floor()
        fc = condense_floor(h.m, vcat(h.edge, [h.A]))
        fq = [1.0e3 * sin(0.37g) for g in 1:(2 * length(fc.nodes))]
        held = [1, 2, 4]                                      # edge 1 (0, 0), and y of edge 2 (6, 0)
        free = setdiff(eachindex(fc.dofs), held)
        fb = condense_floor_load(fc, fq)
        ub = zeros(length(fc.dofs)); ub[free] = Symmetric(fc.S[free, free]) \ fb[free]
        q = recover_floor_displacements(fc, ub; loads = fq)
        # the slaves move with the master: u_B = u_A − θ r_y, v_B = v_A + θ r_x
        uA, vA, θ = ub[floor_dof_index(fc, h.A, 1)], ub[floor_dof_index(fc, h.A, 2)], ub[floor_dof_index(fc, h.A, 3)]
        for s in h.slaves
            r = s.position .- h.A.position
            @test isapprox(q[floor_load_index(fc, s, 1)], uA - θ * r[2]; rtol = 1e-12, atol = 1e-12 * norm(q))
            @test isapprox(q[floor_load_index(fc, s, 2)], vA + θ * r[1]; rtol = 1e-12, atol = 1e-12 * norm(q))
        end
        # equilibrium of the whole floor: Tᵀ(K q − f) is zero off the held rows
        nodes, _, conn, coords = Asap._floor_topology(h.shells)
        K = Asap._assemble_floor_membrane(coords .- coords[:, 1], conn,
                Matrix{Float64}[Asap._floor_AB(s)[1] for s in h.shells], 1.0, fc.e1, fc.e2)
        rz = fc.T' * (K * q .- fq)
        rz[fc._bdofs[held]] .= 0
        @test norm(rz) < 1e-9 * norm(fc.T' * fq)
    end

    @testset "scaled_floor_stiffness and the cache with links" begin
        h = _fl_floor()
        ret = vcat(h.edge, [h.A])
        fc = condense_floor(h.m, ret)
        @test scaled_floor_stiffness(fc, 0.35) ≈ 0.35 .* fc.S rtol = 1e-14
        @test condense_floor(h.m, ret; factor = 0.35).S ≈ 0.35 .* fc.S rtol = 1e-12
        cache = FloorCondensationCache()
        f1 = _cf_cached(h.m, ret, cache)
        @test _cf_cached(h.m, ret, cache).S === f1.S && cache.hits == 1
        # the same floor without its links is another entry
        h0 = _fl_floor(); empty!(h0.m.links); update!(h0.m; values_only = true)
        f0 = _cf_cached(h0.m, h0.edge, cache)
        @test cache.misses == 2 && f0.T === nothing && relS(f0.S, condense_floor(h.m, h.edge).S) > 1e-4
    end

    @testset "a link whose slave is not a floor node leaves the floor alone" begin
        h = _fl_floor(); empty!(h.m.links)
        top = Node([3.0, 3.0, 3.0], :free); push!(h.m.nodes, top)
        push!(h.m.links, RigidLink(h.centre, top)); process!(h.m)
        fc = condense_floor(h.m, h.edge)
        @test fc.T === nothing
        h0 = _fl_floor(); empty!(h0.m.links); update!(h0.m; values_only = true)
        @test fc.S == condense_floor(h0.m, h0.edge).S
    end

    @testset "invalid input is refused, naming what is wrong" begin
        h = _fl_floor()
        @test_throws "is the slave of RigidLink 1" condense_floor(h.m, vcat(h.edge, [h.slaves[1]]))
        stray = Node([9.0, 9.0, 0.0], :free)
        @test_throws "nor the master of a link" condense_floor(h.m, vcat(h.edge, [stray]))
        # links appended and not processed
        h2 = _fl_floor(); push!(h2.m.links, RigidLink(h2.centre, h2.grid[1, 2]))
        @test_throws "update!" condense_floor(h2.m, h2.edge)
        m3 = Model(vec(_fl_floor().grid), _fl_floor().shells, AbstractLoad[])
        g3 = unique(nd for s in m3.shell_elements for nd in s.nodes)
        push!(m3.links, RigidLink(g3[1], g3[2]))
        @test_throws "not processed" condense_floor(m3, g3[[1, 3, 5]])
        # Break-it B2: a floor without links need not be processed until its first edit; the
        # refusal then names process!, never update! (on a model never processed, B1)
        g4 = [Node([2.0 * (i - 1), 2.0 * (j - 1), 0.0], :free) for i in 1:3, j in 1:3]
        s4 = ShellTri3[]
        for i in 1:2, j in 1:2
            a, b, c, d = g4[i, j], g4[i + 1, j], g4[i + 1, j + 1], g4[i, j + 1]
            push!(s4, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = _FL_E, ν = 0.2, ρ = 0.0)),
                      ShellTri3((a, c, d), ShellSection(; t = 0.2, E = _FL_E, ν = 0.2, ρ = 0.0)))
        end
        m4 = Model(vec(g4), s4, AbstractLoad[])
        e4 = g4[[1, 3, 7, 9]]
        @test condense_floor(m4, e4) isa FloorCondensation              # not processed, not edited
        s4[1].section = ShellSection(; t = 0.25, E = _FL_E, ν = 0.2, ρ = 0.0)
        msg4 = try condense_floor(m4, e4); "" catch err; sprint(showerror, err) end
        @test occursin("never processed; call process!(model)", msg4)
        @test !occursin("update!", msg4)
        # a tilted floor whose link releases some of the components on e1
        ht = _fl_floor(; tilt = 0.1, relk = 2, release = (true, false, false, false, false, false))
        @test_throws "releases some but not all" condense_floor(ht.m, ht.edge)
    end

    @testset "derivatives: section seeds through the link map; coordinate seeds refused" begin
        h = _fl_floor(; t = 0.2)
        ret = vcat(h.edge, [h.A])
        fc = condense_floor(h.m, ret)
        seed = ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in h.shells])
        dS = condense_floor_tangent(fc, h.shells, [seed])[1]
        @test isapprox(dS, fc.S ./ 0.2; rtol = 1e-10)          # S is linear in t; T holds
        hp = _fl_floor(; t = 0.2 + 1e-6); hm = _fl_floor(; t = 0.2 - 1e-6)
        fd = (condense_floor(hp.m, vcat(hp.edge, [hp.A])).S .- condense_floor(hm.m, vcat(hm.edge, [hm.A])).S) ./ 2e-6
        @test isapprox(dS, fd; rtol = 1e-6)
        W = reshape(collect(1.0:length(fc.S)), size(fc.S))
        @test condense_floor_adjoint(fc, h.shells, W, [seed])[1] ≈ dot(W, dS) rtol = 1e-10
        @test_throws "A-770" condense_floor_tangent(fc, h.shells,
            [ParameterSeed(nodes = [h.grid[2, 2] => (1.0, 0.0, 0.0)])])
    end
end
