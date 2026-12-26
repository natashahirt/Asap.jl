# Asap production review, step 3 area A (model and solve): the claims of
# engine/docs/asap_review_plan.md §2 step 3 A, each by a test that can fail.

using LinearAlgebra, SparseArrays, Random

"""The message of the exception `f()` throws (fails the test if it throws none)."""
function _a_msg(f)
    try
        f()
    catch e
        return sprint(showerror, e)
    end
    error("expected a throw")
end

"""
    _a_frame(; perm_nodes, perm_frames, perm_shells, perm_loads) -> (model, base)

A 3 × 2 bay frame on columns with a slab of triangles in every bay, member loads of
every kind, a node force and a spring; bay (2, 1) is split into four triangles about a
centre node that is not in the node list (the model appends it, `_merge_shell_nodes`).
The objects are built in one fixed order (`base`: nodes, frames, shells, loads) and the
model is given them in the permuted orders, so position `i` of a permuted vector holds
`base.x[perm[i]]`.
"""
function _a_frame(; perm_nodes = nothing, perm_frames = nothing, perm_shells = nothing,
                  perm_loads = nothing)
    sec = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 3e-4, Iy = 2e-4, J = 1e-4, ρ = 7850.0)
    nx, ny, h = 3, 2, 3.0
    top = [Node([4.0i, 3.5j, h], :free; id = Symbol("t", i, "_", j)) for i in 0:nx, j in 0:ny]
    base = [Node([4.0i, 3.5j, 0.0], :fixed; id = Symbol("b", i, "_", j)) for i in 0:nx, j in 0:ny]
    els = Element[]
    for i in 0:nx, j in 0:ny
        push!(els, Element(base[i + 1, j + 1], top[i + 1, j + 1], sec))
        i < nx && push!(els, Element(top[i + 1, j + 1], top[i + 2, j + 1], sec))
        j < ny && push!(els, Element(top[i + 1, j + 1], top[i + 1, j + 2], sec))
    end
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = top[i, j], top[i + 1, j], top[i + 1, j + 1], top[i, j + 1]
        if (i, j) == (2, 1)
            o = Node([4.0i - 2.0, 3.5j - 1.75, h], :free; id = :centre)
            for (p, q) in ((a, b), (b, c), (c, d), (d, a))
                push!(shells, ShellTri3((p, q, o), ShellSection(; t = 0.18, E = 30e9, ν = 0.2, ρ = 0.0)))
            end
        else
            push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.18, E = 30e9, ν = 0.2, ρ = 0.0)),
                  ShellTri3((a, c, d), ShellSection(; t = 0.18, E = 30e9, ν = 0.2, ρ = 0.0)))
        end
    end
    loads = Asap.AbstractLoad[]
    for (k, el) in enumerate(els)
        el.nodeStart.position[3] == el.nodeEnd.position[3] || continue
        push!(loads, k % 3 == 0 ? LineLoad(el, [0.0, 0.0, -4e3 - k]) :
                     k % 3 == 1 ? PointLoad(el, 0.3, [1e2 * k, 0.0, -5e3]) :
                                  LineLoad(el, [50.0 * k, 0.0, -2e3]))
    end
    push!(loads, NodeForce(top[2, 2], [2e4, -1e4, 0.0]), NodeMoment(top[3, 1], [0.0, 1e3, 5e2]))
    push!(loads, AreaLoad(shells[1:3], 2.5e3))
    nodes = vec(vcat(top, base))
    b = (nodes = nodes, frames = els, shells = shells, loads = loads)
    pick(v, p) = p === nothing ? copy(v) : v[p]
    m = Model(pick(nodes, perm_nodes), pick(els, perm_frames), pick(shells, perm_shells),
              pick(loads, perm_loads))
    add_springs!(m, [Spring(top[end, end]; kx = 1e7, ky = 1e7, kz = 1e7, krx = 1e5, kry = 1e5, krz = 1e5)])
    process!(m)
    return m, b
end

"""Every demand of `m` in the order of the base objects `b`, from the pure path
(factor, load matrix, solve, recovery map), for the basis [all loads, every other load
of `b`]: nodal displacements and reactions of every base node, frame forces at
ξ = 0, ½, 1 of every base frame, centroid resultants of every base shell. Returns
(D, quantities of the rows, S and the node index of every base node)."""
function _a_demands(m, b)
    pos(v, x) = findfirst(y -> y === x, v)
    nodes = [pos(m.nodes, n) for n in b.nodes]
    centre = pos(m.nodes, only(n for n in m.nodes if n.id === :centre))
    push!(nodes, centre)
    rows = RecoveryRow[]
    for i in nodes, k in 1:6
        push!(rows, RecoveryRow(:u, i, k, 0.0))
        m.nodes[i].dof[k] || push!(rows, RecoveryRow(:reaction, i, k, 0.0))
    end
    for el in b.frames, ξ in (0.0, 0.5, 1.0), q in (:P, :Vy, :Vz, :T, :Mz, :My)
        push!(rows, RecoveryRow(q, pos(m.frame_elements, el), 0, ξ))
    end
    for sh in b.shells, q in (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)
        push!(rows, RecoveryRow(q, pos(m.shell_elements, sh), 0, 0.0))
    end
    basis = [m.loads, [l for l in m.loads if pos(b.loads, l) % 2 == 1]]
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    D = demands!(zeros(length(rows), 2), rm, f, U)
    return D, [r.quantity for r in rows], m.S, nodes
end

"""The rows of S (and columns) of the base node order: global DOFs of base node j at
rows 6(j−1)+1 … 6j."""
_a_dofs(nodes) = [6(i - 1) + k for i in nodes for k in 1:6]

"""Entrywise bound on the round-off of summing the element and spring contributions to
S in another order: n·eps·Σ|contribution| per slot (the standard bound on a sum of n
terms, Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., eq. (4.4)),
n = 1 + the most elements at any node (every contribution to a slot comes from an
element at the slot's row node, or from its one spring)."""
function _a_sum_bound(m)
    els = vcat(Asap.AbstractElement[e for e in m.frame_elements],
               Asap.AbstractElement[e for e in m.shell_elements])
    A = Asap.assemble_stiffness(els, m.nDOFs)
    A.nzval .= 0.0
    for e in els, (a, ga) in enumerate(e.globalID), (c, gc) in enumerate(e.globalID)
        A[ga, gc] += abs(e.K[a, c])
    end
    for s in m.springs, (j, g) in enumerate(s.globalID)
        A[g, g] += abs(s.stiffness[j])
    end
    count_at = zeros(Int, length(m.nodes))
    for e in els, nd in _a_elnodes(e)
        count_at[nd.nodeID] += 1
    end
    return (1 + maximum(count_at)) * eps() .* A
end
_a_elnodes(e::Element) = (e.nodeStart, e.nodeEnd)
_a_elnodes(e::ShellTri3) = e.nodes

"""A plate of 2n² bending triangles on a 0.5 m grid, two opposite edges fixed, a point
load near the middle. At n = 12 (858 solve DOFs) CHOLMOD factors it supernodally."""
function _a_plate(n)
    grid = [Node([(i - 1) * 0.5, (j - 1) * 0.5, 0.0], (i == 1 || i == n + 1) ? :fixed : :free)
            for i in 1:(n + 1), j in 1:(n + 1)]
    sh = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)),
              ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    end
    m = Model(vec(grid), sh, Asap.AbstractLoad[NodeForce(grid[n ÷ 2, n ÷ 2], [1e2, 0.0, -1e3])])
    add_springs!(m, [Spring(grid[n ÷ 2 + 1, n + 1]; kz = 1e6)])
    process!(m)
    return m
end

_a_issuper(F::SparseArrays.CHOLMOD.Factor) = unsafe_load(pointer(F)).is_super != 0

"""`refactor!` of `f` (built before the change), then: `inplace`, whether it refactored
the stored factor object (the numeric refactor on the stored symbolic analysis; a
fresh factor is a new one), and `same`, whether it equals a fresh `factor_stiffness`
bitwise (the same permutation, the same L entries, the same solve of the model's loads)."""
function _a_refactor_matches(f, m)
    old = f._F
    refactor!(f, m)
    g = factor_stiffness(m)
    F = load_matrix(m, f, [m.loads])
    return (inplace = f._F === old,
            same = f._F.p == g._F.p && sparse(f._F.L) == sparse(g._F.L) &&
                   solve(f, F) == solve(g, F))
end

@testset "Area A: model and solve claims" begin
    @testset "Node input errors name the node (I-4)" begin
        @test_throws DimensionMismatch Node([0.0, 0.0], :fixed; id = :n7)
        @test_throws DimensionMismatch Node([0.0, 0.0, 0.0], Bool[true, true]; id = :n7)
        @test_throws ArgumentError Node([0.0, NaN, 0.0], :free; id = :n7)
        @test_throws ArgumentError Node([Inf, 0.0, 0.0], Bool[true, true, true, true, true, true]; id = :n7)
        @test_throws ArgumentError Node([0.0, 0.0, 0.0], :fixd; id = :n7)
        @test occursin(":n7", _a_msg(() -> Node([0.0, 0.0], :fixed; id = :n7)))
        @test occursin(":n7", _a_msg(() -> Node([0.0, NaN, 0.0], :free; id = :n7)))
        m = _a_msg(() -> Node([0.0, 0.0, 0.0], :fixd; id = :n7))
        @test occursin(":n7", m) && occursin(":fixd", m) && occursin("pinned", m)
        n = Node([1.0, 2.0, 3.0], :pinned; id = :n8)
        @test_throws ArgumentError fixnode!(n, :fixd)
        @test n.dof == (false, false, false, true, true, true)     # unchanged by the throw
        fixnode!(n, :free)
        @test n.dof == ntuple(_ -> true, 6)
        # Each node gets its own DOF vector, not the shared table entry.
        a, b = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed)
        a.dof = _with(a.dof, 1, true)
        @test b.dof[1] == false && Asap.fixDict[:fixed][1] == false
    end

    @testset "assembly and results are invariant under renumbering and input order" begin
        # Reference: the base order. Rule: S is bitwise equal under node renumbering
        # alone (each slot sums the same contributions in the same order); under
        # element, shell and load reordering it agrees within the summation bound
        # `_a_sum_bound`. Every demand (displacements, reactions, frame forces, shell
        # resultants) agrees within 100·cond(K)·eps of the largest demand of its quantity:
        # the factor's elimination order follows the numbering, so U differs by the
        # round-off of a backward-stable solve, of order cond(K)·eps (Higham, 2nd ed.,
        # Thm 10.4 with eq. (7.2); a tolerance, not a rigorous bound); cond(K) ≈ 2e3 here, so
        # it is ≈ 5e-11.
        m0, b0 = _a_frame()
        D0, q0, S0, n0 = _a_demands(m0, b0)
        rng = Random.Xoshiro(20261211)
        nn, nf = length(b0.nodes), length(b0.frames)
        ns, nl = length(b0.shells), length(b0.loads)
        κ = cond(Matrix(m0.S[m0._freeDOFs, m0._freeDOFs]))
        @test κ < 1e7                                   # the fixture is well conditioned
        for (what, kw) in (
                ("nodes", (perm_nodes = randperm(rng, nn),)),
                ("nodes reversed", (perm_nodes = collect(nn:-1:1),)),
                ("elements, shells and loads", (perm_frames = randperm(rng, nf),
                    perm_shells = randperm(rng, ns), perm_loads = randperm(rng, nl))),
                ("everything", (perm_nodes = randperm(rng, nn), perm_frames = randperm(rng, nf),
                    perm_shells = randperm(rng, ns), perm_loads = randperm(rng, nl))))
            m, b = _a_frame(; kw...)
            D, q, S, n = _a_demands(m, b)
            @test q == q0
            P0, P = _a_dofs(n0), _a_dofs(n)
            ΔS = S[P, P] - S0[P0, P0]
            if what in ("nodes", "nodes reversed")
                @test S[P, P] == S0[P0, P0]                                  # bitwise
                @test m._P[P] == m0._P[P0] && m._Pf[P] == m0._Pf[P0]
            else
                @test all(abs.(Matrix(ΔS)) .<= Matrix(_a_sum_bound(m0)[P0, P0]))
            end
            worst = 0.0
            for quantity in unique(q0)
                r = findall(==(quantity), q0)
                scale = maximum(abs, D0[r, :])
                scale == 0 && continue
                worst = max(worst, maximum(abs, D[r, :] - D0[r, :]) / scale)
            end
            @test worst <= 100 * κ * eps()
            @info "renumbering ($what): largest demand difference $(worst) of its quantity's scale; cond(K) = $(round(κ; sigdigits = 3))"
        end
    end

    @testset "refactor! on an unchanged pattern equals a fresh factor, bitwise" begin
        # Rule: bitwise, at one BLAS thread (the engine's pin, Q9). The numeric refactor
        # reuses the symbolic analysis of the same pattern, and CHOLMOD's ordering of a
        # pattern is deterministic, so both run the same operations in the same order.
        # Covered: the simplicial factor (the frame fixture) and the supernodal one (the
        # plate), after a section change, a spring change and a node move.
        nb = BLAS.get_num_threads()
        BLAS.set_num_threads(1)
        try
            m, _ = _a_frame()
            f = factor_stiffness(m)
            @test !_a_issuper(f._F)
            el = m.frame_elements[5]; s = el.section
            el.section = Section(; A = s.A, E = 1.3 * s.E, G = s.G, Iz = s.Iz, Iy = 0.7 * s.Iy, J = s.J, ρ = s.ρ)
            update!(m; values_only = true)
            r = _a_refactor_matches(f, m)
            @test r.inplace && r.same
            m.springs[1].stiffness = _with(m.springs[1].stiffness, 3, 4 * m.springs[1].stiffness[3])
            update!(m; values_only = true)
            r = _a_refactor_matches(f, m)
            @test r.inplace && r.same

            p = _a_plate(12)
            f = factor_stiffness(p)
            @test _a_issuper(f._F)
            nd = p.nodes[6 * 13 + 7]                       # an interior node
            nd.position = nd.position .+ (0.01, -0.02, 0.003)
            update!(p; geometry = true)
            r = _a_refactor_matches(f, p)
            @test r.inplace && r.same
            p.springs[1].stiffness = _with(p.springs[1].stiffness, 3, 3e7)
            update!(p; values_only = true)
            r = _a_refactor_matches(f, p)
            @test r.inplace && r.same
        finally
            BLAS.set_num_threads(nb)
        end
    end

    @testset "a mechanism or missing support throws, naming each DOF and its node" begin
        # Oracle, independent of the factor (as test_mechanism.jl, here on the paths it
        # does not cover: shells, rigid links, exclude_shells): the dense matrix the
        # factor factors (`_solve_stiffness`). The named DOFs number its nullity (one per
        # independent mechanism), removing them leaves it positive definite, and each is
        # reported with the node that owns it.
        function check(m; exclude_shells = false)
            K, _, dofs = Asap._solve_stiffness(m, nothing, exclude_shells, Int[])
            A = Symmetric(Matrix(K))
            λ = eigvals(A)
            nullity = count(<(1e-10 * maximum(λ)), λ)
            e = try
                factor_stiffness(m; exclude_shells = exclude_shells); nothing
            catch err
                err
            end
            @test e isa AsapAnalysisError && e.kind === :mechanism
            e isa AsapAnalysisError || return nothing
            named = e.data.dofs
            @test nullity > 0 && length(named) == nullity
            keep = findall(d -> !(d in named), dofs)
            @test isposdef(A[keep, keep])
            for (g, i, k) in zip(named, e.data.nodes, e.data.local_dofs)
                @test m.nodes[i].globalID[k] == g
                @test occursin("node $i (id :$(m.nodes[i].id)", e.message)
            end
            return e
        end

        # A plate with no support: its six rigid-body motions.
        p = _a_plate(4)
        for nd in p.nodes
            nd.dof = fill(true, 6)
        end
        empty!(p.springs)
        process!(p)
        e = check(p)
        @test length(e.data.dofs) == 6

        # A rigid link that ties only the translations of a node no element touches: its
        # three rotations are free and unrestrained.
        a = Node([0.0, 0.0, 0.0], :fixed; id = :a); b = Node([3.0, 0.0, 0.0], :free; id = :b)
        c = Node([3.0, 0.0, 1.0], :free; id = :lonely)
        sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)
        m = Model([a, b, c], Element[Element(a, b, sec)], Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -1e3])])
        process!(m)
        push!(m.links, RigidLink(b, c; release = (false, false, false, true, true, true)))
        update!(m; values_only = true)
        e = check(m)
        @test sort(e.data.local_dofs) == [4, 5, 6] && all(==(3), e.data.nodes)
        m.links[1] = RigidLink(b, c)
        update!(m; values_only = true)
        @test issuccess(factor_stiffness(m)._F)   # tied fully: stable

        # exclude_shells: the slab stiffens a frame that is a mechanism without it
        # (a beam pinned at both ends rolls about its own axis). With the slab removed
        # the factor names that roll.
        n1 = Node([0.0, 0.0, 0.0], :pinned; id = :p1); n2 = Node([4.0, 0.0, 0.0], :pinned; id = :p2)
        n3 = Node([4.0, 3.0, 0.0], :pinned; id = :p3); n4 = Node([0.0, 3.0, 0.0], :pinned; id = :p4)
        beam = Element(n1, n2, sec)
        slab = ShellTri3[ShellTri3((n1, n2, n3), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)),
                         ShellTri3((n1, n3, n4), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))]
        m = Model([n1, n2, n3, n4], Element[beam], slab, Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, 0.0])])
        process!(m)
        @test issuccess(factor_stiffness(m)._F)
        e = check(m; exclude_shells = true)
        @test e.data.nodes ⊆ [1, 2] && all(==(4), e.data.local_dofs)   # rx at a beam end
    end

    # A NaN passes every `demand ≤ capacity` comparison, so a non-finite stiffness or load
    # must throw where it enters (section, spring and load constructors accept NaN), not
    # come out as NaN demands. CHOLMOD reports success on NaN pivots, so the factor checks K.
    @testset "a non-finite stiffness or load throws, naming where it is" begin
        msg(f) = try; f(); ""; catch e; e isa ArgumentError ? sprint(showerror, e) : "not an ArgumentError"; end
        good = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)
        function cant(sec; loads = nothing)
            a = Node([0.0, 0.0, 0.0], :fixed; id = :a); b = Node([3.0, 0.0, 0.0], :free; id = :tip)
            el = Element(a, b, sec)
            ld = loads === nothing ? Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -1e3])] : loads(b, el)
            return Model([a, b], Element[el], ld)
        end
        # stiffness: a NaN section is refused where it is built (A-34, user decision 15 Dec
        # 2026); a NaN geometric stiffness on a sound S is refused by the factor
        @test occursin("Section: Iz = NaN", msg(() -> Section(; A = 0.01, E = 200e9, G = 77e9, Iz = NaN, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)))
        m = cant(good); process!(m)
        kg = spzeros(m.nDOFs, m.nDOFs); kg[m.nodes[2].globalID[3], m.nodes[2].globalID[3]] = NaN
        @test occursin(r"non-finite entry \(NaN\) at global DOF \d+ \(node 2, id :tip\)",
                       msg(() -> factor_stiffness(m; geometric_stiffness = kg)))
        # refactor! in place checks the same way
        f = factor_stiffness(m; geometric_stiffness = spzeros(m.nDOFs, m.nDOFs))
        @test occursin("non-finite entry (NaN)", msg(() -> refactor!(f, m; geometric_stiffness = kg)))
        # loads: the pure path (node and member loads) and the legacy assembly
        f = factor_stiffness(m)
        b, el = m.nodes[2], m.frame_elements[1]
        @test occursin("load assembly: load 2 (NodeForce)",
                       msg(() -> load_matrix(m, f, [[NodeForce(b, [1.0, 0.0, 0.0]), NodeForce(b, [0.0, NaN, 0.0])]])))
        @test occursin("load 1 (LineLoad)", msg(() -> load_matrix(m, f, [[LineLoad(el, [0.0, 0.0, Inf])]])))
        @test load_matrix(m, f, [[LineLoad(el, [0.0, 0.0, -1e3])]]) |> F -> all(isfinite, F)
        mn = cant(good; loads = (b, el) -> Asap.AbstractLoad[PointLoad(el, 0.5, [0.0, NaN, 0.0])])
        @test occursin("populate_loads!: load 1 (PointLoad)", msg(() -> process!(mn)))
    end

    # Break-it B1 (25 Dec 2026): update! on a model never processed scattered through
    # unassigned element ids under @inbounds (a Bus error, or a write out of bounds); every
    # mode now refuses it, as does the mass assembly, naming the fix.
    @testset "update! and assemble_mass_matrix refuse a model never processed" begin
        sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 1e-4, J = 2e-5, ρ = 7850.0)
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([3.0, 0.0, 0.0], :free)
        e = Element(a, b, sec)
        m = Model([a, b], [e], AbstractLoad[NodeForce(b, [0.0, 0.0, -1e3]), LineLoad(e, [0.0, 0.0, -1.0])])
        for kw in ((;), (values_only = true,), (loads_only = true,), (geometry = true,))
            @test_throws "update!: the model was never processed, or its last process! was refused; call process!(model)" update!(m; kw...)
        end
        @test_throws "assemble_mass_matrix!: the model was never processed" Asap.assemble_mass_matrix(m)
        process!(m)                                    # the refusal leaves the model usable
        update!(m; values_only = true)
        @test m.S ≈ (process!(m); m.S)
    end
end
