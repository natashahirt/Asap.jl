# B6.speed-pass: the faster assembly paths equal the operations they replace, bitwise
# (isequal on every array: +0.0 ≠ -0.0, the stored pattern included).
using SparseArrays, Random, ForwardDiff   # ForwardDiff: the dual stiffness of _check_primal_K

# Bytes allocated by a J₀ loop over an abstract-typed element vector, as in _buckling_J0.
# A release with its own _on_release branch calls the kernel statically (0 bytes); one that
# reaches the dynamic fallback boxes the closure (> 0 bytes).
function _j0_loop(els::Vector{Asap.FrameElement}, N::Float64)
    J = 0
    for el in els
        J += Asap._on_release(x -> Asap._element_J0(x, N), el)::Int
    end
    return J
end
_j0_loop_bytes(els) = (_j0_loop(els, -1.0e5); @allocated _j0_loop(els, -1.0e5))
_populate_loads_allocs(m) = (Asap.populate_loads!(m); @allocations Asap.populate_loads!(m))

@testset "B6 speed pass: exact assembly" begin
    @testset "_sparse_scatter == sparse(I, J, V) and its scatter map" begin
        rng = Xoshiro(20261231)
        for (n, N) in ((1, 1), (5, 40), (60, 3000), (400, 20_000))
            I = rand(rng, 1:n, N); J = rand(rng, 1:n, N)
            V = randn(rng, N)
            V[rand(rng, 1:N, N ÷ 7)] .= 0.0            # stored zeros
            V[rand(rng, 1:N, N ÷ 11)] .= -0.0          # signed zeros
            k = rand(rng, 1:N, N ÷ 5)                  # repeats whose sum depends on order
            V[k] .= 1e16 .* sign.(randn(rng, length(k)))
            S, idx = Asap._sparse_scatter(I, J, V, n)
            R = sparse(I, J, V, n, n)
            @test isequal(S.colptr, R.colptr) && isequal(S.rowval, R.rowval) &&
                  isequal(S.nzval, R.nzval)
            @test all(p -> S.rowval[idx[p]] == I[p] &&
                           S.colptr[J[p]] <= idx[p] < S.colptr[J[p] + 1], 1:N)
        end
        S, idx = Asap._sparse_scatter(Int[], Int[], Float64[], 3)
        @test isequal(S, sparse(Int[], Int[], Float64[], 3, 3)) && isempty(idx)
        @test_throws ArgumentError Asap._sparse_scatter([4], [1], [1.0], 3)
        @test_throws ArgumentError Asap._sparse_scatter([1], [0], [1.0], 3)
    end

    @testset "assemble_mass_matrix == assemble_mass_matrix!(spzeros) (frames and shells)" begin
        sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
        corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
        shells = Shell(corners, sec; target_edge_length = 0.7, edge_support_type = :pinned,
                       interior_nodes = [Node([2.0, 1.5, 0.0], :free)])
        nodes = Asap.get_nodes(shells)
        mid = only(filter(nd -> nd.position[1] == 2.0 && nd.position[2] == 1.5, nodes))
        base = Node([2.0, 1.5, -3.0], :fixed)
        tip = Node([2.0, 4.5, 1.0], :free)              # an inclined, released member too
        colsec = Section(; A = 0.09, E = 30e9, G = 12.5e9, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.1e-3, ρ = 2400.0)
        els = Asap.FrameElement[Element(base, mid, colsec), Element(mid, tip, colsec; release = :fixedfree)]
        m = Model([nodes; base; tip], els, shells, Asap.AbstractLoad[NodeForce(tip, [0.0, 0.0, -1.0e3])])
        process!(m)
        for t in instances(Asap.MassMatrixType)
            ref = try
                Asap.assemble_mass_matrix!(spzeros(m.nDOFs, m.nDOFs), m; type = t)
            catch err
                @test_throws typeof(err) assemble_mass_matrix(m; type = t)
                continue
            end
            M = assemble_mass_matrix(m; type = t)
            @test isequal(M.colptr, ref.colptr) && isequal(M.rowval, ref.rowval) &&
                  isequal(M.nzval, ref.nzval)
            @test nnz(M) > 0
        end
    end

    @testset "recovery_map force rows == the per-row unit-vector kernel" begin
        sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([3.0, 4.0, 2.0], :free)
        n3 = Node([6.0, 4.0, 2.0], :free); n4 = Node([6.0, 1.0, -1.0], :fixed)
        n5 = Node([9.0, 5.0, 0.0], :fixed)
        els = Asap.FrameElement[Element(n1, n2, sec), Element(n2, n3, sec; release = :fixedfree),
                                Element(n4, n3, sec; release = :freefixed), Element(n2, n4, sec; release = :joist),
                                Element(n3, n5, sec)]
        m = Model([n1, n2, n3, n4, n5], els, Asap.AbstractLoad[NodeForce(n3, [1.0e3, -2.0e3, 5.0e2])])
        process!(m)
        f = factor_stiffness(m)
        rows = RecoveryRow[]
        for t in eachindex(els), ξ in (0.0, 0.3, -0.0, 1.0), q in (:P, :Mz, :Vy, :T, :My, :Vz)
            push!(rows, RecoveryRow(q, t, 0, ξ))           # ξ = -0.0 is a station of its own key
        end
        push!(rows, RecoveryRow(:Mz, 2, 0, 0.3), RecoveryRow(:deflection, 2, 5, 0.5),
              RecoveryRow(:Vy, 2, 0, 0.3), RecoveryRow(:P, 1, 0, 0.3))   # runs broken and resumed
        rm = recovery_map(m, f, rows, [m.loads])
        sc = Asap._row_scratch()
        I = Int[]; J = Int[]; V = Float64[]
        for (r, row) in enumerate(rows), k in 1:12      # the kernel per row, as before the cache
            el = els[row.target]
            e = zeros(12); e[k] = 1.0
            c = Asap._member_row(row, el, e, (), sc)
            c == 0.0 || (push!(I, r); push!(J, el.globalID[k]); push!(V, c))
        end
        R = sparse(I, J, V, length(rows), m.nDOFs)[:, f._dofs]
        @test isequal(rm._R.colptr, R.colptr) && isequal(rm._R.rowval, R.rowval) &&
              isequal(rm._R.nzval, R.nzval)
    end

    @testset "buckling loops: one static call per element, none allocating" begin
        sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
        rels = (:fixedfixed, :fixedfree, :freefixed, :freefree, :joist, :fixedfree_torsion, :freefixed_torsion)
        # every release has its own static branch: dropping or swapping one makes it allocate
        for rel in rels
            n1, n2 = Node([0.0, 0.0, 0.0], :fixed), Node([3.0, 4.0, 2.0], :free)
            one = Asap.FrameElement[Element(n1, n2, sec; release = rel)]
            process!(Model([n1, n2], one, Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])]))
            @test Asap._on_release(x -> x, one[1]) === one[1]
            @test _j0_loop_bytes(one) == 0
        end
        # a braced, gravity-loaded frame holding every release type
        base = [Node([4.0i, 0.0, 0.0], :fixed) for i in 0:3]
        top = [Node([4.0i, 0.0, 3.5], :free) for i in 0:3]
        els = Asap.FrameElement[Element(base[1], top[1], sec), Element(base[2], top[2], sec; release = :fixedfree),
                                Element(base[3], top[3], sec; release = :fixedfree_torsion),
                                Element(base[4], top[4], sec; release = :freefixed)]
        for i in 1:3
            push!(els, Element(top[i], top[i + 1], sec; release = i == 2 ? :joist : :fixedfixed))
        end
        push!(els, Element(base[1], top[2], sec; release = :freefree))
        push!(els, Element(base[3], top[4], sec; release = :freefixed_torsion))
        loads = Asap.AbstractLoad[NodeForce(n, [1.0e3, 0.0, -2.0e5]) for n in top]
        m = Model([base; top], els, loads)
        r = solve_buckling!(m; n = 2)
        @test all(isfinite, r.load_factors) && r.load_factors[1] > 0
        prob = Asap._BucklingProblem(m)
        λ = 0.5 * r.load_factors[1]
        Asap._buckling_J0(prob, λ); Asap._first_J0_jump(prob, 0.1λ, λ)
        @test (@allocated Asap._buckling_J0(prob, λ)) == 0
        @test (@allocated Asap._first_J0_jump(prob, 0.1λ, λ)) == 0
        Asap._border_state(prob, λ)
        @test (@allocated Asap._border_state(prob, λ)) <= 512      # its two output vectors only
    end

    @testset "_check_primal_K names the element only when it fails" begin
        sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([3.0, 0.0, 0.0], :free)
        el = Element(n1, n2, sec; id = :beam7)
        m = Model([n1, n2], Asap.FrameElement[el], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0e3])])
        process!(m)
        Kd = Asap._tangent_number.(el.K, 0.0)          # needs ForwardDiff (the test env has it)
        @test Asap._check_primal_K(Kd, el.K, "frame element", el) === nothing
        bad = copy(Kd); bad[1, 1] = Asap._tangent_number(el.K[1, 1] * (1 + 1e-6), 0.0)
        @test_throws "stored stiffness of frame element (id :beam7), resultant map does not match" Asap._check_primal_K(bad, el.K, "frame element", el, ", resultant map")
        @test_throws "stored stiffness of frame element (id :beam7) does not match" Asap._check_primal_K(bad, el.K, "frame element", el)
        @test (@allocated Asap._check_primal_K(Kd, el.K, "frame element", el)) <= 1300   # the one D array
    end

    @testset "populate_loads!: no allocation per load (A-32 check, 1.4.0 bench)" begin
        # more than 512 node loads of two types: a loop over the abstract `model.loads` field
        # boxed its iteration state past the 512th load (+841 allocations on the bench frame).
        # Node loads only: assembling a member load allocates in its own kernel.
        sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
        ns = [Node([3.0i, 0.0, 0.0], i == 0 ? :fixed : :free) for i in 0:300]
        els = Element[Element(ns[i], ns[i + 1], sec) for i in 1:300]
        loads = Asap.AbstractLoad[]
        for i in 2:301
            push!(loads, NodeForce(ns[i], [1.0, 0.0, -2.0]), NodeMoment(ns[i], [0.0, 3.0, 0.0]))
        end
        m = Model(ns, els, loads)
        process!(m)
        @test length(m.loads) == 600
        @test _populate_loads_allocs(m) == 0
    end
end
