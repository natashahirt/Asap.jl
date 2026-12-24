using Asap
using Asap: solve!   # internal (0067: not exported)
using Test
using LinearAlgebra
using SparseArrays

# A-8 piece 1a: StiffnessFactor, factor_stiffness, refactor! and the stiffness
# generation (docs/solve_plan.md §2.1, §2.3; test T5 for the paths piece 1a has: the
# factor's own checks, refactor! and the model-path writer `solve!`). Plain SI
# throughout: m, N, Pa.

const _STF_SEC = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)

"""Two-element cantilever along x, tip load −1 kN in z; processed."""
function _sf_cantilever()
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([3.0, 0.0, 0.0], :free)
    n3 = Node([6.0, 0.0, 0.0], :free)
    m = Model([n1, n2, n3], [Element(n1, n2, _STF_SEC), Element(n2, n3, _STF_SEC)],
                   AbstractLoad[NodeForce(n3, [0.0, 0.0, -1000.0])])
    process!(m)
    return m
end

"""Column with a rigid link from its top (master) to an offset slave carrying the load
(the A-40 fixture: offset 0.5 m, 3 m column)."""
function _sf_linked()
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([0.0, 0.0, 3.0], :free)
    n3 = Node([0.5, 0.0, 3.0], :free)
    m = Model([n1, n2, n3], [Element(n1, n2, _STF_SEC)],
                   AbstractLoad[NodeForce(n3, [1000.0, 0.0, -1000.0])])
    push!(m.links, RigidLink(n2, n3))
    process!(m)
    return m, collect(m.links)
end

"""A 2 × 2-bay plate clamped on one edge, point load at the far corner; processed."""
function _sf_plate()
    grid = [Node([(i - 1) * 0.5, (j - 1) * 0.5, 0.0], i == 1 ? :fixed : :free)
            for i in 1:3, j in 1:3]
    sh = ShellTri3[]
    for i in 1:2, j in 1:2
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        push!(sh, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    end
    m = Model(vec(grid), sh, AbstractLoad[NodeForce(grid[3, 3], [0.0, 0.0, -1000.0])])
    process!(m)
    return m, grid
end

_sf_rhs(m) = m._P[m.freeDOFs] - m._Pf[m.freeDOFs]


@testset "StiffnessFactor (A-8 piece 1a)" begin
    @testset "the plain factor is the free-DOF stiffness solve!(model) uses" begin
        m = _sf_cantilever()
        f = factor_stiffness(m)
        @test f._model === m
        @test f._G === nothing
        @test f._dofs == m.freeDOFs
        @test f._generation == m._stiffness_generation
        @test f._edits == Asap._counts(m._log)          # 0060 §2.8: the log's counts replace the record
        U = f._F \ _sf_rhs(m)
        solve!(m)
        assert_equilibrium(m)
        @test m.u[m.freeDOFs] == U                     # same matrix, same factorisation: bitwise
        @test m._factor isa StiffnessFactor     # the writer slot
    end

    @testset "an unprocessed model is refused" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([3.0, 0.0, 0.0], :free)
        m = Model([n1, n2], [Element(n1, n2, _STF_SEC)],
                       AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])])
        @test_throws ArgumentError factor_stiffness(m)
    end

    @testset "every write of S or of the DOF set bumps the generation" begin
        m = _sf_cantilever()
        n2, n3 = m.nodes[2], m.nodes[3]
        g = m._stiffness_generation
        bumped!() = (h = m._stiffness_generation; r = h > g; g = h; r)
        process!(m);                                 @test bumped!()
        update!(m; values_only = true);              @test bumped!()   # _assemble_S!
        n3.position = (6.5, 0.0, 0.0)
        update!(m; geometry = true);                 @test bumped!()   # _assemble_S!
        update!(m);                                  @test bumped!()   # create_S!
        add_springs!(m, Spring(n3; kz = 1.0e5))                # stored DOFs: same pattern
        @test bumped!()
        update!(m; loads_only = true);               @test !bumped!()  # S untouched
        n2.dof = Bool[false, true, true, true, true, true]
        n3.dof = Bool[true, true, true, true, true, true]
        process!(m);                                 @test bumped!()   # a fixity change
        # a spring on a node no element touches adds stored entries: new pattern
        lone = Node([9.0, 0.0, 0.0], :fixed)
        push!(m.nodes, lone)
        process!(m);                                 @test bumped!()
        lone.dof = Bool[false, false, true, false, false, false]
        process!(m);                                 @test bumped!()
        nnz0 = nnz(m.S)
        add_springs!(m, Spring(lone; kz = 1.0e5))
        @test nnz(m.S) > nnz0
        @test bumped!()
    end

    @testset "refactor!: same pattern reuses the symbolic analysis, a new one factors afresh" begin
        m = _sf_cantilever()
        f = factor_stiffness(m)
        el = m.frame_elements[2]
        s = el.section
        el.section = Section(; A = s.A, E = 2 * s.E, G = s.G, Iz = s.Iz, Iy = s.Iy, J = s.J, ρ = s.ρ)
        update!(m; values_only = true)
        @test f._generation != m._stiffness_generation
        @test first(factor_events(() -> refactor!(f, m), () -> f)) == [:refactor]
        @test f._generation == m._stiffness_generation
        @test f._F \ _sf_rhs(m) == factor_stiffness(m)._F \ _sf_rhs(m)   # bitwise

        # a fixity change: a new pattern, factored afresh
        n2, n3 = m.nodes[2], m.nodes[3]
        n2.dof = Bool[false, true, true, true, true, true]
        n3.dof = Bool[false, true, true, true, true, true]
        free0 = copy(m.freeDOFs)
        process!(m)
        @test length(m.freeDOFs) == length(free0) - 2
        @test first(factor_events(() -> refactor!(f, m), () -> f)) == [:factor]
        @test f._dofs == m.freeDOFs
        @test f._F \ _sf_rhs(m) == factor_stiffness(m)._F \ _sf_rhs(m)
    end

    @testset "the model path refactors only after a generation change" begin
        m = _sf_cantilever()
        @test first(factor_events(() -> solve!(m), () -> m._factor)) == [:factor]
        f = m._factor
        @test isempty(first(factor_events(() -> solve!(m), () -> m._factor)))     # reused, no refactor
        update!(m; loads_only = true)
        @test isempty(first(factor_events(() -> solve!(m), () -> m._factor)))
        update!(m; values_only = true)
        @test first(factor_events(() -> solve!(m), () -> m._factor)) == [:refactor]
        @test m._factor === f
        solve!(m; reprocess = true)                      # process! resets the slot
        @test m._factor !== f
    end

    @testset "a record mismatch at an unchanged generation throws" begin
        # a factor used with another model
        m, other = _sf_cantilever(), _sf_cantilever()
        f = factor_stiffness(m)
        @test_throws ArgumentError refactor!(f, other)

        # a node moved without update!: refactor! and the writer throw; nothing refactors
        solve!(m)
        f = m._factor
        n3 = m.nodes[3]
        p = n3.position
        n3.position = (6.0, 0.0, 0.1)
        @test_throws ArgumentError refactor!(f, m)
        @test_throws ArgumentError solve!(m)
        n3.position = p
        update!(m; geometry = true)    # 0060 §2.4: an undo is an edit (the record accepted it)
        solve!(m)
        assert_equilibrium(m)

        # a spring's stiffness edited in place (Register A-41(g)): S holds it only after
        # update!/process!, so a factor recorded before the edit refuses every use
        sp = Spring(n3; kz = 1.0e5)
        add_springs!(m, sp)
        solve!(m)
        f = m._factor
        basis = [m.loads]
        sp.stiffness = _with(sp.stiffness, 3, 2.0e5)
        @test_throws ArgumentError solve!(m)
        @test_throws ArgumentError refactor!(f, m)
        @test_throws ArgumentError load_matrix(m, f, basis)
        sp.stiffness = _with(sp.stiffness, 3, 1.0e5)                          # back to the old value:
        @test_throws ArgumentError load_matrix(m, f, basis)                  # an undo is an edit (0060)
        sp.stiffness = _with(sp.stiffness, 3, 2.0e5)
        update!(m)                                       # S now holds 2e5
        refactor!(f, m)
        u = full_displacements(f, solve(f, load_matrix(m, f, basis)))[:, 1]
        ref = _sf_cantilever()
        add_springs!(ref, Spring(ref.nodes[3]; kz = 2.0e5))
        solve!(ref)
        @test u ≈ ref.u rtol = 1e-12
    end

    @testset "rigid links: changed release, swapped or moved link node throws" begin
        m, links = _sf_linked()
        solve!(m; reprocess = false)
        f = m._factor
        @test f._G === m._T.G
        @test isempty(first(factor_events(() -> solve!(m; reprocess = false), () -> m._factor)))   # reused
        link = links[1]
        link.release = (false, false, false, false, false, true)
        @test_throws ArgumentError solve!(m; reprocess = false)
        @test_throws ArgumentError refactor!(f, m)
        link.release = (false, false, false, false, false, false)
        master = link.nodeA
        link.nodeA = m.nodes[1]                          # another model node as master
        @test_throws ArgumentError solve!(m; reprocess = false)
        @test_throws ArgumentError refactor!(f, m)
        link.nodeA = master
        slave = link.nodeB
        slave.position = (0.6, 0.0, 3.0)
        @test_throws ArgumentError solve!(m; reprocess = false)
        slave.position = (0.5, 0.0, 3.0)
        @test_throws ArgumentError solve!(m; reprocess = false)   # the undos are edits (0060)
        update!(m; geometry = true)
        solve!(m; reprocess = false)
        # A-40 hand value: base reaction (−1000, 0, 1000, 0, −3500, 0) N, N·m
        @test m.nodes[1].reaction ≈ [-1000.0, 0.0, 1000.0, 0.0, -3500.0, 0.0] atol = 1e-6
    end

    @testset "the linked factor is the reduction solve!(model) uses" begin
        m, links = _sf_linked()
        f = factor_stiffness(m)
        G = f._G
        slave = links[1].nodeB.globalID
        @test isempty(intersect(f._dofs, slave))
        @test f._dofs == setdiff(m.freeDOFs, slave)
        Ur = f._F \ (transpose(G) * (m._P .- m._Pf))[f._dofs]
        u = zeros(m.nDOFs)
        u[f._dofs] = Ur
        solve!(m; reprocess = false)
        @test m.u == G * u                             # bitwise: the same operations
    end

    @testset "a move followed by update!(; values_only) is caught, never refactored" begin
        # frame
        m = _sf_cantilever()
        solve!(m)
        f = m._factor
        g = f._generation
        m.nodes[3].position = (7.0, 0.0, 0.0)
        # 0060 §2.4: update!(; values_only), which recomputes K but not length/LCS, now
        # refuses the move itself (it used to run and leave the factor to refuse)
        @test_throws ArgumentError update!(m; values_only = true)
        @test_throws ArgumentError refactor!(f, m)
        @test_throws ArgumentError solve!(m)
        @test f._generation == g                          # not refactored
        update!(m)                                       # full update: geometry recomputed
        solve!(m)
        assert_equilibrium(m)

        # shells
        s, grid = _sf_plate()
        solve!(s)
        fs = s._factor
        grid[2, 2].position = (0.5, 0.5, 0.05)
        @test_throws ArgumentError update!(s; values_only = true)     # 0060 §2.4, as above
        @test_throws ArgumentError refactor!(fs, s)
        @test_throws ArgumentError solve!(s)
        update!(s; geometry = true)
        solve!(s)
        assert_equilibrium(s)
    end

    @testset "eigen analyses on S refuse a move without update! (A-38)" begin
        # modal_analysis and the σ-buckling solve read S (and the mass, K_G) directly,
        # with no factor record: before A-38 both returned the old geometry's modes.
        thrown(f) = try f(); nothing catch e; e end
        m = _sf_cantilever()
        r0 = modal_analysis(m; n_modes = 2)
        m.nodes[3].position = (7.0, 0.0, 0.0)
        err = thrown(() -> modal_analysis(m; n_modes = 2))
        @test err isa ArgumentError && occursin("modal_analysis", err.msg) &&
              occursin("Node :node (index 3), field `position`", err.msg)       # 0060 §2.11
        update!(m)                                       # the 7 m cantilever
        r1 = modal_analysis(m; n_modes = 2)
        @test r1.omegas[1] < r0.omegas[1]      # longer: lower first frequency
        s, grid = _sf_plate()
        grid[2, 2].position = (0.5, 0.5, 0.05)
        err = thrown(() -> solve_buckling!(s, [-1.0, 0.0, 0.0]; n = 1))
        @test err isa ArgumentError && occursin("solve_buckling!", err.msg) &&
              occursin("field `position`", err.msg)                              # 0060 §2.11
    end

    @testset "a load edited without update! is refused by solve! (A-41(h))" begin
        # The writer solves the stored P/Pf; before A-41(h) an edited load was silently
        # ignored (u of the old load).
        thrown(f) = try f(); nothing catch e; e end
        s, grid = _sf_plate()
        al = AreaLoad(s.shell_elements, 5000.0)
        push!(s.loads, al); process!(s); solve!(s)
        al.pressure = 10000.0
        err = thrown(() -> solve!(s))
        @test err isa ArgumentError && occursin("AreaLoad", err.msg) && occursin("(index 2)", err.msg)
        update!(s; loads_only = true)
        solve!(s)
        assert_equilibrium(s)
        s2, _ = _sf_plate()
        push!(s2.loads, AreaLoad(s2.shell_elements, 10000.0)); process!(s2); solve!(s2)
        @test s.u ≈ s2.u rtol = 1e-12                    # the edited load, solved
        m = _sf_cantilever()
        solve!(m)
        m.loads[1].value = [0.0, 0.0, -2000.0]
        @test thrown(() -> solve!(m)) isa ArgumentError
        @test thrown(() -> solve_pdelta!(m)) isa ArgumentError   # its first-order state
        ml, links = _sf_linked()                         # the linked writer reads P itself
        solve!(ml; reprocess = false)
        ml.loads[1].value = [2000.0, 0.0, -1000.0]
        @test thrown(() -> solve!(ml; reprocess = false)) isa ArgumentError
    end

    @testset "Ψ edited without process! throws" begin
        m = _sf_cantilever()
        m.frame_elements[1].Ψ = 0.3
        @test_throws ArgumentError factor_stiffness(m)
        process!(m)
        @test factor_stiffness(m) isa StiffnessFactor
    end

    @testset "geometric stiffness: on/off mismatch and tied slaves throw" begin
        m = _sf_cantilever()
        n = m.nDOFs
        Kg = spzeros(n, n)
        d = m.nodes[3].globalID[1]
        Kg[d, d] = -1.0e3                                # a small compressive term
        f = factor_stiffness(m)
        @test_throws ArgumentError refactor!(f, m; geometric_stiffness = Kg)
        fg = factor_stiffness(m; geometric_stiffness = Kg)
        @test fg.has_geometric
        @test_throws ArgumentError refactor!(fg, m)
        @test refactor!(fg, m; geometric_stiffness = Kg) === fg
        K = Symmetric((m.S + Kg)[m.freeDOFs, m.freeDOFs])
        @test fg._F \ _sf_rhs(m) ≈ K \ _sf_rhs(m) rtol = 1e-12

        ml, links = _sf_linked()
        Kgl = spzeros(ml.nDOFs, ml.nDOFs)
        s = links[1].nodeB.globalID[1]
        Kgl[s, s] = -1.0
        # reduced with S, Tᵀ(S + K_G)T (proposal 0061 §3.2; refused before 0061 piece 5)
        fl = factor_stiffness(ml; geometric_stiffness = Kgl)
        G = ml._T.G
        Kr = Symmetric(Matrix((transpose(G) * (ml.S + Kgl) * G)[fl._dofs, fl._dofs]))
        b = [sin(1.7k) for k in eachindex(fl._dofs)]
        @test fl._F \ b ≈ Kr \ b rtol = 1e-10
        @test !isapprox(fl._F \ b, factor_stiffness(ml)._F \ b; rtol = 1e-12)
    end

    @testset "other links tying as many DOFs: refactored on the new G" begin
        # Two columns; the loaded slave n3 is tied to the left top (links A) or to the
        # right top (links B): 6 tied DOFs either way, different responses.
        function two_columns(master)
            n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([0.0, 0.0, 3.0], :free)
            n3 = Node([0.5, 0.0, 3.0], :free)
            n4 = Node([1.0, 0.0, 0.0], :fixed); n5 = Node([1.0, 0.0, 3.0], :free)
            mc = Model([n1, n2, n3, n4, n5],
                           [Element(n1, n2, _STF_SEC), Element(n4, n5, _STF_SEC)],
                           AbstractLoad[NodeForce(n3, [1000.0, 0.0, -1000.0])])
            push!(mc.links, RigidLink(mc.nodes[master], n3))
            process!(mc)
            return mc
        end
        m = two_columns(2)                                 # links A
        solve!(m; reprocess = false)
        uA = copy(m.u)
        m.links[1] = RigidLink(m.nodes[5], m.nodes[3])     # links B
        update!(m; values_only = true)
        # n3 carries no stiffness, so K = (Gᵀ S G)[dofs, dofs] keeps its pattern: the link
        # edit bumps the generation and the writer refactors with symbolic reuse, on the
        # model's new G.
        @test first(factor_events(() -> solve!(m; reprocess = false), () -> m._factor)) == [:refactor]
        fresh = two_columns(5)
        @test m._factor._G == fresh._T.G
        solve!(fresh; reprocess = false)
        @test m.u == fresh.u                               # bitwise: the same operations
        @test m.u != uA
    end

    @testset "a refactor after a move records the new positions" begin
        m = _sf_cantilever()
        solve!(m)
        f = m._factor
        n3 = m.nodes[3]
        n3.position = (6.0, 0.0, 0.5)
        update!(m; geometry = true)
        @test first(factor_events(() -> solve!(m), () -> m._factor)) == [:refactor]
        @test isempty(first(factor_events(() -> solve!(m), () -> m._factor)))       # record matches: reused, no throw
        @test m._factor === f
        @test f._edits == Asap._counts(m._log)
    end

    @testset "link nodes outside the model are refused" begin
        # A node of another processed model (whose DOF numbers fall on this model's) and
        # a node never processed: both would tie arbitrary DOFs; both throw when update! builds T.
        m, _ = _sf_linked()
        o1 = Node([5.0, 0.0, 0.0], :fixed)
        o2 = Node([5.0, 0.0, 3.0], :free)
        o3 = Node([5.0, 0.0, 6.0], :free)
        other = Model([o1, o2, o3], [Element(o1, o2, _STF_SEC), Element(o2, o3, _STF_SEC)],
                           AbstractLoad[NodeForce(o3, [1.0, 0.0, 0.0])])
        process!(other)
        @test !any(n -> n === o2, m.nodes) && o2.globalID == m.nodes[2].globalID
        loose = Node([0.5, 0.0, 3.0], :free)
        for bad in (RigidLink(o2, m.nodes[3]), RigidLink(m.nodes[2], loose),
                    RigidLink(loose, m.nodes[3]))
            m.links[1] = bad
            @test_throws ArgumentError update!(m; values_only = true)   # at T's build
            @test_throws ArgumentError factor_stiffness(m)              # the edit is pending
            @test_throws ArgumentError solve!(m; reprocess = false)
        end
    end

    @testset "the edit checks do not allocate (0060 §3)" begin
        allocs(g, args...) = (g(args...); @allocated g(args...))
        mf = _sf_cantilever()
        add_springs!(mf, Spring(mf.nodes[3]; kz = 1.0e5))
        process!(mf)
        ff = factor_stiffness(mf)
        @test allocs(Asap._check_synced, mf._log, 1, "x") == 0
        @test allocs(Asap._check_factor_edits, ff, mf, 1, "x") == 0
        @test allocs(Asap._check_factor_use, ff, mf, "x") == 0
        @test allocs(Asap._check_solved, (solve!(mf); mf), "x") == 0
        ml, links = _sf_linked()
        fl = factor_stiffness(ml)
        @test allocs(Asap._check_factor_edits, fl, ml, 1, "x") == 0
        @test allocs(Asap._check_link_nodes, ml, links) == 0
    end

    @testset "lcs takes a 3-vector only" begin
        @test_throws ArgumentError Asap.lcs([1.0, 0.0, 0.0, 0.0], 0.0)
        @test_throws ArgumentError Asap.lcs([1.0, 0.0], 0.0)
    end
end
