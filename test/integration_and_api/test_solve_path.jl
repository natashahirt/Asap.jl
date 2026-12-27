using Asap
using Asap: drift_participation, linear_response   # internal (0067: not exported)
using Test
using LinearAlgebra
using SparseArrays

# A-8 piece 1b: one solve path (docs/solve_plan.md §2.1-§2.3, §2.5, §5.2; tests T1 and
# T5). The pure path is `factor_stiffness` → `load_matrix` → `solve(f, F)` →
# `full_displacements`; the first-order state (`_first_order_state!`, which solve_buckling!
# and solve_pdelta! start from) runs on it. The legacy writer `solve!` and the
# `solve(model, …)` adapters that also ran on it went with 0067 D14; their claims are
# checked here on the pure path. Plain SI throughout: m, N, Pa.

const _SP_SEC = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)

"""The full displacements of each case on a fresh factor (`kw`: its variant): the operations
of the deleted `solve(model, cases; …)` adapter."""
_sp_solve(m, cases; kw...) = _sp_with(m, factor_stiffness(m; kw...), cases)
_sp_with(m, f, cases) = (X = full_displacements(f, solve(f, load_matrix(m, f, cases)));
                         [X[:, j] for j in axes(X, 2)])

"""A processed 3D moment frame on a fixed base, `nx × ny` bays, `nz` storeys. Large
enough at (8, 8, 6) (2916 free DOFs) for CHOLMOD's supernodal multi-RHS kernels."""
function _sp_frame(nx, ny, nz; M = Model)
    id = Dict{NTuple{3, Int}, Node}()
    nodes = Node[]
    for k in 0:nz, j in 0:ny, i in 0:nx
        n = Node([4.0i, 5.0j, 3.5k], k == 0 ? :fixed : :free)
        push!(nodes, n)
        id[(i, j, k)] = n
    end
    els = Element[]
    for k in 1:nz, j in 0:ny, i in 0:nx
        push!(els, Element(id[(i, j, k - 1)], id[(i, j, k)], _SP_SEC))
        i < nx && push!(els, Element(id[(i, j, k)], id[(i + 1, j, k)], _SP_SEC))
        j < ny && push!(els, Element(id[(i, j, k)], id[(i, j + 1, k)], _SP_SEC))
    end
    m = M(nodes, els, AbstractLoad[])
    process!(m)
    return m
end

"""`P − Pf` of `loads` (N, N·m) from the load kernels, as the deleted `create_F` built it:
the pre-1b reference right-hand side, independent of `load_matrix`."""
function _sp_F(m, loads)
    P = zeros(m.nDOFs)
    Pf = zeros(m.nDOFs)
    for l in loads
        l isa Asap.ElementLoad ? Asap.populate_load!(Pf, l) : Asap.populate_load!(P, l)
    end
    return P - Pf
end

"""A processed `n × n` ShellTri3 plate, clamped on two opposite edges."""
function _sp_plate(n)
    grid = [Node([(i - 1) * 0.25, (j - 1) * 0.25, 0.0], i in (1, n + 1) ? :fixed : :free)
            for i in 1:n+1, j in 1:n+1]
    sh = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        push!(sh, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    end
    m = Model(vec(grid), sh, AbstractLoad[])
    process!(m)
    return m, grid
end

"""Deterministic load basis: `nb` columns of node forces and moments (and, on a frame,
line and point loads), spread over the free nodes."""
function _sp_basis(m, nb; members = true)
    free = [n for n in m.nodes if any(n.dof)]
    els = m.frame_elements
    basis = Vector{Vector{AbstractLoad}}()
    for j in 1:nb
        c = AbstractLoad[]
        for k in 0:3
            n = free[mod1(7j + 13k, length(free))]
            push!(c, NodeForce(n, [1.0e3 * sin(j + k), -2.0e3 * cos(j), 5.0e2 * (k - 1.5)]))
        end
        push!(c, NodeMoment(free[mod1(11j, length(free))], [0.0, 3.0e2 * j, -1.0e2]))
        if members && !isempty(els)
            push!(c, LineLoad(els[mod1(5j, length(els))], [0.0, 0.0, -2.0e3 * j]))
            push!(c, PointLoad(els[mod1(9j, length(els))], 0.3, [4.0e2, 0.0, -1.0e3]))
        end
        push!(basis, c)
    end
    return basis
end

"""The snapshot's primary rule (snapshot/TOLERANCES): max|Δ|/max|x| ≤ rtol and, per
entry, |Δᵢ| ≤ rtol·|xᵢ| or |Δᵢ| ≤ 16·eps·max|x|, `ref` the reference."""
function _sp_primary(a, ref; rtol = 1e-12)
    mx = maximum(abs, ref)
    d = abs.(a .- ref)
    maximum(d) <= rtol * mx || return false
    fl = 16 * eps() * mx
    return all(i -> d[i] <= rtol * abs(ref[i]) || d[i] <= fl, eachindex(d))
end


"""Column with a rigid link from its top (master) to an offset slave carrying the load,
as a `Model` (the A-40 fixture: offset 0.5 m, 3 m column); processed."""
function _sp_linked()
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([0.0, 0.0, 3.0], :free)
    n3 = Node([0.5, 0.0, 3.0], :free)
    m = Model([n1, n2, n3], Element[Element(n1, n2, _SP_SEC)],
              AbstractLoad[NodeForce(n3, [1000.0, 0.0, -1000.0])])
    push!(m.links, RigidLink(n2, n3))
    process!(m)
    return m, collect(m.links)
end

"""Two-element cantilever along x as a `Model`, tip load −1 kN in z; processed."""
function _sp_cantilever()
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([3.0, 0.0, 0.0], :free)
    n3 = Node([6.0, 0.0, 0.0], :free)
    m = Model([n1, n2, n3], Element[Element(n1, n2, _SP_SEC), Element(n2, n3, _SP_SEC)],
              AbstractLoad[NodeForce(n3, [0.0, 0.0, -1000.0])])
    process!(m)
    return m
end

@testset "One solve path (A-8 piece 1b)" begin
    # =========================================================================
    # T1: multi-case vs looped single-case (Q1: to the snapshot tolerance, not bitwise)
    # =========================================================================
    @testset "T1 multi-RHS vs looped single solves" begin
        fixtures = Any[("frame 8×8×6", _sp_frame(8, 8, 6), true),
                       ("plate 30×30", first(_sp_plate(30)), false)]
        ml, links = _sp_linked()
        for (name, m, members) in fixtures
            f = factor_stiffness(m)
            basis = _sp_basis(m, 12; members = members)
            F = load_matrix(m, f, basis)
            @test size(F) == (length(solve_dofs(f)), 12)
            U = solve(f, F)
            for j in axes(F, 2)
                @test _sp_primary(U[:, j], solve(f, F[:, j]))
                # column j of a smaller batch (nb = j) to the same tolerance
                @test _sp_primary(solve(f, F[:, 1:j])[:, j], U[:, j])
            end
            X = full_displacements(f, U)
            @test size(X) == (m.nDOFs, 12)
            @test X[solve_dofs(f), :] == U
            @test all(iszero, X[setdiff(1:m.nDOFs, solve_dofs(f)), :])
        end
    end

    # =========================================================================
    # The pure path equals the first-order state and the pre-1b formulas
    # =========================================================================
    @testset "the first-order state's u is the pure path's on the same loads" begin
        m = _sp_frame(2, 2, 2)
        m.loads = _sp_basis(m, 1)[1]
        process!(m)
        Asap._first_order_state!(m, "test")
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, [m.loads]))
        @test m.u[solve_dofs(f)] == vec(U)                   # same kernels, same order: bitwise
        ml, links = _sp_linked()
        Asap._first_order_state!(ml, "test")
        fl = factor_stiffness(ml)
        @test ml.u == vec(full_displacements(fl, solve(fl, load_matrix(ml, fl, [ml.loads]))))
    end

    @testset "a deepcopied factor shares no C memory and is never used numerically" begin
        # `deepcopy` of a CHOLMOD Factor copies its raw pointer with no finalizer; the
        # copy of a StiffnessFactor must neither solve with it nor refactor it in place.
        fresh_u(edit!) = (r = _sp_frame(2, 2, 2); r.loads = _sp_basis(r, 1)[1];
                          edit!(r); process!(r); Asap._first_order_state!(r, "test"); copy(r.u))
        stiffer!(r) = (r.frame_elements[1].section = Section(; A = 2.0e-2, E = 200e9, G = 77e9, Iz = 3.0e-4,
                                                       Iy = 1.5e-4, J = 6.0e-5, ρ = 7850.0); nothing)
        m = _sp_frame(2, 2, 2)
        m.loads = _sp_basis(m, 1)[1]
        process!(m)
        Asap._first_order_state!(m, "test")
        f0 = factor_stiffness(m)
        fact0 = f0._F
        F0 = load_matrix(m, f0, [m.loads])
        U0 = solve(f0, F0)
        u0 = copy(m.u)

        c, fc = deepcopy((m, f0))                      # the factor copied with its model
        @test fc._model === c && fc._generation == -1 && fc._F === fact0
        @test_throws ArgumentError solve(fc, F0)
        @test_throws ArgumentError load_matrix(c, fc, [c.loads])
        @test_throws ArgumentError full_displacements(fc, U0)
        # A-8 piece 1c: the factor's consumers refuse the copy too.
        v = zeros(c.nDOFs); v[c._freeDOFs[1]] = 1.0
        @test_throws ArgumentError drift_participation(c, fc, c.u, v)
        @test_throws ArgumentError drift_participation(c, fc, c.u, reshape(v, :, 1))
        @test_throws ArgumentError linear_response(c, fc, v)

        # interleaved: the copy (stiffer, with its own factor) and the original
        stiffer!(c)
        update!(c; values_only = true)
        refactor!(fc, c)
        @test fc._F !== fact0 && fc._generation >= 0
        @test _sp_with(c, fc, [c.loads])[1] == fresh_u(stiffer!)
        Asap._first_order_state!(m, "test")
        @test m.u == u0 == fresh_u(r -> nothing)
        Asap._first_order_state!(c, "test")
        @test c.u == fresh_u(stiffer!)
        @test c.u != u0
        Asap._first_order_state!(m, "test")
        @test m.u == u0
        @test f0._F === fact0 && solve(f0, F0) == U0

        # refactor! of a copy at an unchanged stiffness factors afresh
        c2, f2 = deepcopy((m, f0))
        @test first(factor_events(() -> refactor!(f2, c2), () -> f2)) == [:factor]
        @test f2._F !== fact0
        @test solve(f2, load_matrix(c2, f2, [c2.loads])) == U0
        @test solve(f0, F0) == U0
    end

    @testset "the pure path reproduces the pre-1b operations bitwise" begin
        # (the deleted adapters' claim) one case and several: `fact \ (P − Pf)[free]` (`_sp_F`)
        m = _sp_frame(2, 2, 2; M = Model)
        cases = _sp_basis(m, 4)
        fresh = factor_stiffness(m)._F
        free = m._freeDOFs
        u_old = zeros(m.nDOFs)
        u_old[free] = fresh \ _sp_F(m, cases[1])[free]
        f1 = factor_stiffness(m)                       # one case: a vector right-hand side
        @test full_displacements(f1, reshape(solve(f1, vec(load_matrix(m, f1, [cases[1]]))), :, 1))[:, 1] == u_old
        Fo = reduce(hcat, [_sp_F(m, c)[free] for c in cases])
        Uo = fresh \ Fo
        us = _sp_solve(m, cases)
        @test length(us) == 4
        for j in 1:4
            u = zeros(m.nDOFs)
            u[free] = Uo[:, j]
            @test us[j] == u
        end

        # with a geometric stiffness: the `(Gᵀ (S + K_G) G)` reduction
        ml, links = _sp_linked()
        cl = [AbstractLoad[NodeForce(ml.nodes[3], [1000.0, 0.0, -1000.0])],
              AbstractLoad[NodeMoment(ml.nodes[2], [0.0, 500.0, 0.0])]]
        G, dep = (ml._T.G, ml._T.dependent)
        Kg = spzeros(ml.nDOFs, ml.nDOFs)
        d = ml.nodes[2].globalID[1]
        Kg[d, d] = -2.0e4
        ret = setdiff(ml._freeDOFs, dep)
        Krr = Symmetric((transpose(G) * (ml.S + Kg) * G)[ret, ret])
        fo = cholesky(Krr)
        Fr = reduce(hcat, [(transpose(G) * _sp_F(ml, c))[ret] for c in cl])
        Ur = fo \ Fr
        ug = _sp_solve(ml, cl; geometric_stiffness = Kg)
        for j in 1:2
            ur = zeros(ml.nDOFs)
            ur[ret] = Ur[:, j]
            @test ug[j] == Vector(G * ur)
        end
    end

    @testset "K_G with nothing tied: same pattern, entries and solve as the identity-G form" begin
        # Before 1b the adapter formed Gᵀ (S + K_G) G with an identity G when nothing was
        # tied; the factor skips G. Same stored pattern (explicit zeros included) and values,
        # so the same ordering and a bitwise solve.
        m = _sp_frame(2, 2, 2; M = Model)
        Kg = spzeros(m.nDOFs, m.nDOFs)
        for n in m.nodes[end-3:end]
            Kg[n.globalID[1], n.globalID[1]] = -1.0e4
        end
        Kg[m.nodes[end].globalID[2], m.nodes[end].globalID[2]] = 0.0   # an explicit stored zero
        Gi = sparse(1.0I, m.nDOFs, m.nDOFs)
        free = m._freeDOFs
        Ko = Symmetric((transpose(Gi) * (m.S + sparse(Kg)) * Gi)[free, free])
        f = factor_stiffness(m; geometric_stiffness = Kg)
        @test f._G === nothing && solve_dofs(f) == free
        @test f._colptr == Ko.data.colptr && f._rowval == Ko.data.rowval
        Kn = Symmetric((m.S + sparse(Kg))[free, free])
        @test Kn.data.nzval == Ko.data.nzval
        cases = _sp_basis(m, 3)
        Fo = reduce(hcat, [_sp_F(m, c)[free] for c in cases])
        Uo = cholesky(Ko) \ Fo
        un = _sp_with(m, f, cases)
        for j in 1:3
            @test un[j][free] == Uo[:, j]
        end
    end

    # =========================================================================
    # T5: use-time validity at load_matrix (one fixture per path)
    # =========================================================================
    @testset "T5 load_matrix refuses a stale or foreign factor" begin
        fresh() = (m = _sp_cantilever(); (m, factor_stiffness(m)))
        basis(m) = [AbstractLoad[NodeForce(m.nodes[3], [0.0, 0.0, -1.0])]]
        throws(m, f) = (try; load_matrix(m, f, basis(m)); false; catch e; e isa ArgumentError; end)

        m, f = fresh()
        @test load_matrix(m, f, basis(m)) isa Matrix{Float64}
        update!(m; loads_only = true)                   # S untouched: still usable
        @test !throws(m, f)

        # a stiffness or DOF-set write (generation change): refused until refactor!
        for change! in (m -> update!(m; values_only = true),
                        m -> (m.nodes[3].position = (6.5, 0.0, 0.0); update!(m; geometry = true)),
                        m -> process!(m),
                        m -> add_springs!(m, Spring(m.nodes[3]; kz = 1.0e5)),
                        m -> begin                       # a spring adding a stored entry
                            lone = Node([9.0, 0.0, 0.0], :fixed)
                            push!(m.nodes, lone); process!(m)
                            lone.dof = Bool[false, false, true, false, false, false]
                            process!(m)
                            add_springs!(m, Spring(lone; kz = 1.0e5))
                        end,
                        m -> begin                       # fixity swap: same free-DOF count
                            m.nodes[2].dof = Bool[false, true, true, true, true, true]
                            m.nodes[3].dof = Bool[true, true, true, true, true, true]
                            m.nodes[1].dof = Bool[true, false, false, false, false, false]
                            process!(m)
                        end)
            m, f = fresh()
            change!(m)
            @test throws(m, f)
            refactor!(f, m)
            @test !throws(m, f)
        end

        # record mismatches at an unchanged generation
        m, f = fresh()
        p = m.nodes[3].position
        m.nodes[3].position = (6.0, 0.0, 0.1)            # moved without update!
        @test throws(m, f)
        @test_throws ArgumentError Asap._first_order_state!(m, "test")             # the writer too
        m.nodes[3].position = p
        @test throws(m, f)                               # an undo is an edit (0060 §2.4)

        m, f = fresh()
        sp = Spring(m.nodes[3]; kz = 1.0e5)
        add_springs!(m, sp)
        refactor!(f, m)
        sp.stiffness = _with(sp.stiffness, 3, 2.0e5)                          # edited in place (A-41(g))
        @test throws(m, f)

        m, f = fresh()
        other, _ = fresh()
        @test throws(other, f)                           # another model's factor

        # a node moved, then update!(; values_only): since 0060 §2.4 the update refuses the
        # move itself; load_matrix and refactor! refuse it too
        m, f = fresh()
        m.nodes[3].position = (7.0, 0.0, 0.0)
        @test_throws ArgumentError update!(m; values_only = true)
        @test throws(m, f)
        @test_throws ArgumentError refactor!(f, m)

        # rigid links: a changed release and a swapped master
        ml, links = _sp_linked()
        fl = factor_stiffness(ml)
        lb = [AbstractLoad[NodeForce(ml.nodes[3], [1.0, 0.0, 0.0])]]
        @test load_matrix(ml, fl, lb) isa Matrix{Float64}
        links[1].release = (false, false, false, false, false, true)
        @test_throws ArgumentError load_matrix(ml, fl, lb)
        links[1].release = (false, false, false, false, false, false)
        master = links[1].nodeA
        links[1].nodeA = ml.nodes[1]
        @test_throws ArgumentError load_matrix(ml, fl, lb)
        links[1].nodeA = master
        ml.nodes[3].position = (0.6, 0.0, 3.0)           # a link node moved
        @test_throws ArgumentError load_matrix(ml, fl, lb)
    end

    @testset "a section or eccentricity assigned without update! throws (user decision 5 Dec 2026)" begin
        sec2 = Section(; A = 2.0e-2, E = 200e9, G = 77e9, Iz = 3.0e-4, Iy = 1.5e-4, J = 6.0e-5, ρ = 7850.0)
        edits = (("section", el -> (el.section = sec2)),
                 ("eccentricity", el -> (el.eccentricity = (0.0, 0.0, 0.15, -0.05))))
        for (what, edit!) in edits, refresh! in (m -> update!(m), m -> process!(m))
            m = _sp_cantilever()
            m.loads = _sp_basis(m, 1)[1]
            process!(m)
            Asap._first_order_state!(m, "test")                                   # the writer's slot factor
            f = factor_stiffness(m)                     # a held factor
            edit!(m.frame_elements[2])
            @test_throws ArgumentError load_matrix(m, f, [m.loads])
            @test_throws ArgumentError Asap._first_order_state!(m, "test")
            @test_throws ArgumentError refactor!(f, m)
            # the message names the element and the field
            msg = try load_matrix(m, f, [m.loads]); "" catch e; e.msg end
            @test occursin("Element :element (index 2), field `$what`", msg)      # 0060 §2.11
            # after update!/process! the results are bitwise a fresh model's
            r = _sp_cantilever()
            edit!(r.frame_elements[2])
            r.loads = _sp_basis(r, 1)[1]
            process!(r)
            Asap._first_order_state!(r, "test")
            fr = factor_stiffness(r)
            refresh!(m)
            Asap._first_order_state!(m, "test")
            @test m.u == r.u
            refactor!(f, m)
            @test solve(f, load_matrix(m, f, [m.loads])) == solve(fr, load_matrix(r, fr, [r.loads]))
            @test f._edits == Asap._counts(m._log)
        end
        # Unchanged assignments (same bits) are edits too (0060 §2.4: an undo is an edit).
        m = _sp_cantilever()
        f = factor_stiffness(m)
        el = m.frame_elements[1]
        el.section = Section(; A = el.section.A, E = el.section.E, G = el.section.G, Iz = el.section.Iz,
                             Iy = el.section.Iy, J = el.section.J, ρ = el.section.ρ)
        el.eccentricity = (0.0, 0.0, 0.0, 0.0)
        @test_throws ArgumentError load_matrix(m, f, [m.loads])
    end

    @testset "full_displacements and solve check their inputs" begin
        m = _sp_cantilever()
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, [m.loads]))
        @test_throws DimensionMismatch solve(f, zeros(length(solve_dofs(f)) + 1, 1))
        @test_throws DimensionMismatch full_displacements(f, zeros(length(solve_dofs(f)) - 1, 1))
        update!(m; values_only = true)
        @test_throws ArgumentError full_displacements(f, U)
    end

    @testset "basis loads must belong to the model (S4)" begin
        m = _sp_cantilever()
        f = factor_stiffness(m)
        other = _sp_cantilever()
        on = other.nodes[3]                              # same nodeID, another model
        @test_throws ArgumentError load_matrix(m, f, [AbstractLoad[NodeForce(on, [0.0, 0.0, 1.0])]])
        oe = other.frame_elements[2]
        @test_throws ArgumentError load_matrix(m, f, [AbstractLoad[LineLoad(oe, [0.0, 0.0, -1.0])]])
        ok = [AbstractLoad[LineLoad(m.frame_elements[2], [0.0, 0.0, -1.0])]]
        @test load_matrix(m, f, ok) isa Matrix{Float64}

        s, grid = _sp_plate(2)
        fs = factor_stiffness(s)
        @test load_matrix(s, fs, [AbstractLoad[AreaLoad(s.shell_elements, 1.0e3)]]) isa Matrix{Float64}
        s2, _ = _sp_plate(2)
        @test_throws ArgumentError load_matrix(s, fs, [AbstractLoad[AreaLoad(s2.shell_elements, 1.0e3)]])

        # A Model numbers its shells after its frame elements: shell k is
        # shell_elements[elementID - nFrameElements].
        t, g = _sp_plate(2)
        mm = Model(vec(g), Element[Element(g[2, 1], g[2, 2], _SP_SEC)],
                   collect(t.shell_elements), AbstractLoad[])
        process!(mm)
        @test mm.nFrameElements == 1
        fm = factor_stiffness(mm)
        @test load_matrix(mm, fm, [AbstractLoad[AreaLoad(mm.shell_elements, 1.0e3)]]) isa
              Matrix{Float64}
        @test_throws ArgumentError load_matrix(mm, fm,
            [AbstractLoad[AreaLoad(s2.shell_elements, 1.0e3)]])
    end

    # =========================================================================
    # A factor the caller holds per variant (replaced RigidLinkFactorCache)
    # =========================================================================
    @testset "a caller-held factor replaces RigidLinkFactorCache" begin
        ml, links = _sp_linked()
        cl = [AbstractLoad[NodeForce(ml.nodes[3], [1000.0, 0.0, -1000.0])]]
        Kg = spzeros(ml.nDOFs, ml.nDOFs)
        Kg[ml.nodes[2].globalID[1], ml.nodes[2].globalID[1]] = -2.0e4
        ref = _sp_solve(ml, cl; geometric_stiffness = Kg)   # a fresh factor
        f = factor_stiffness(ml; geometric_stiffness = Kg)
        # with K_G: refactor! in place on the stored symbolic analysis (the same factor
        # object); the result at 2·K_G equals a fresh factor, so the refactor did happen
        F0 = f._F
        @test _sp_with(ml, f, cl) == ref
        Kg2 = 2 .* Kg
        refactor!(f, ml; geometric_stiffness = Kg2)
        @test _sp_with(ml, f, cl) == _sp_solve(ml, cl; geometric_stiffness = Kg2)
        @test f._F === F0
        # another model is refused
        m2, links2 = _sp_linked()
        @test_throws ArgumentError load_matrix(m2, f, cl)
        # without K_G: used as is at an unchanged generation, refactored after a change
        fp = factor_stiffness(ml)
        @test isempty(first(factor_events(() -> _sp_with(ml, fp, cl), () -> fp)))
        @test _sp_with(ml, fp, cl) == _sp_solve(ml, cl)
        update!(ml; values_only = true)
        @test first(factor_events(() -> refactor!(fp, ml), () -> fp)) == [:refactor]
        ml.nodes[3].position = (0.6, 0.0, 3.0)                 # moved without update!
        @test_throws ArgumentError refactor!(fp, ml)
        @test_throws ArgumentError load_matrix(ml, fp, cl)
    end

    @testset "a support under a tied slave DOF is refused (0061 §2.3, Q4)" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([0.0, 0.0, 3.0], :free)
        n3 = Node([0.5, 0.0, 3.0], :free)
        n3.dof = Bool[true, true, false, true, true, true]       # z of the slave is a support
        m = Model([n1, n2, n3], Element[Element(n1, n2, _SP_SEC)],
                  AbstractLoad[NodeForce(n3, [1000.0, 0.0, 0.0])])
        process!(m)
        push!(m.links, RigidLink(n2, n3))
        @test_throws r"RigidLink 1 .*uz \(global DOF \d+\) is a support" update!(m; values_only = true)
        @test_throws ArgumentError Asap._first_order_state!(m, "test")                     # the edit stays pending
    end
end

@testset "process! refuses an element node missing from model.nodes (audit model S1)" begin
    # Before: node c, numbered 1:6 by model A, kept that globalID in model B, which does not
    # list it; B solved with element b–c attached to a's DOFs (uz(b) 8× too small).
    a = Node([0.0, 0, 0], :fixed); b = Node([4.0, 0, 0], :free); c = Node([8.0, 0, 0], :free)
    A = Model([c, a, b], [Element(a, b, _SP_SEC), Element(b, c, _SP_SEC)],
              AbstractLoad[NodeForce(b, [0.0, 0.0, -1e4])])
    Asap._first_order_state!(A, "test")
    B = Model([a, b], [Element(a, b, _SP_SEC), Element(b, c, _SP_SEC)],
              AbstractLoad[NodeForce(b, [0.0, 0.0, -1e4])])
    @test_throws r"not in model.nodes" process!(B)
    s1, s2, s3 = Node([0.0, 0, 0], :fixed), Node([1.0, 0, 0], :fixed), Node([0.0, 1, 0], :free)
    # update! (full branch) does not renumber DOFs, so the missing-node check reaches it
    # only through the shell attachment check (A-44): same check, same message.
    s4 = Node([1.0, 1, 0], :free)
    U = Model([s1, s2, s3], [ShellTri3((s1, s2, s3), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))],
                   AbstractLoad[NodeForce(s3, [0.0, 0.0, -1e3])])
    process!(U)
    push!(U.shell_elements, ShellTri3((s2, s4, s3), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    # 0060 §2.4: a container edit is a topology edit, so update! now refuses it before
    # the attachment check (it used to reach the check); process! reaches the check.
    @test_throws r"shell_elements.*process!\(model\)" update!(U)
    @test_throws r"not in model.nodes" process!(U)
    # A spring on a node of another model (register A-51(a)): before, c's globalID from A
    # named B's same-index DOF and the spring stiffened it (tip uz -4.5e-3 -> -1.0e-6 m).
    # Every path that assembles springs reaches the check: add_springs! on a processed
    # model, process! with stored springs, update! after a direct push!.
    for M in (Model,)
        mk() = (B = M([a, b], [Element(a, b, _SP_SEC)], AbstractLoad[NodeForce(b, [0.0, 0.0, -1e4])]);
                process!(B); B)
        B = mk()
        @test_throws r"Spring :spring .* not in model.nodes" add_springs!(B, Spring(c; kz = 1e9))
        B = mk(); push!(B.springs, Spring(c; kz = 1e9))
        @test_throws r"not in model.nodes" process!(B)
        B = mk(); push!(B.springs, Spring(c; kz = 1e9))
        @test_throws r"not in model.nodes" update!(B)
        B = mk(); push!(B.springs, Spring(Node([9.0, 0, 0], :free); kz = 1e9))   # never numbered
        @test_throws r"not in model.nodes" process!(B)
        B = mk(); add_springs!(B, Spring(b; kz = 1e9))                         # own node: accepted
        @test length(B.springs) == 1
        # A refused spring is not stored (0060: add_springs! checks the nodes before storing,
        # since the spring record that made the next solve refuse is gone): the solve is
        # the no-spring answer, as the model holds no spring.
        B = mk()
        @test_throws r"not in model.nodes" add_springs!(B, Spring(c; kz = 1e9))
        @test isempty(B.springs)
        Asap._first_order_state!(B, "test")
        @test B.u == (B2 = mk(); Asap._first_order_state!(B2, "test"); B2.u)
        # A stored spring given another node, or replaced by an equal-stiffness spring at
        # another node, after assembly: S still holds the old one, so solve! refuses.
        B = mk(); add_springs!(B, Spring(b; kz = 1e9)); Asap._first_order_state!(B, "test")
        B.springs[1].node = c
        @test_throws r"Spring :spring .*field `node`" Asap._first_order_state!(B, "test")              # 0060 §2.11
        B = mk(); add_springs!(B, Spring(b; kz = 1e9)); Asap._first_order_state!(B, "test")
        B.springs[1] = Spring(a; kz = 1e9)
        @test_throws r"ModelVector :springs" Asap._first_order_state!(B, "test")
        B = mk(); add_springs!(B, Spring(b; kz = 1e9)); Asap._first_order_state!(B, "test")
        xa, xb = Node([0.0, 0, 0], :fixed), Node([4.0, 0, 0], :free)                  # another model's assembled spring
        X = M([xa, xb], [Element(xa, xb, _SP_SEC)], AbstractLoad[NodeForce(xb, [0.0, 0.0, -1e4])])
        process!(X); add_springs!(X, Spring(xb; kz = 1e9))
        B.springs[1] = X.springs[1]
        @test_throws r"ModelVector :springs" Asap._first_order_state!(B, "test")
        B = mk(); add_springs!(B, Spring(b; kz = 1e9)); Asap._first_order_state!(B, "test")
        B.springs[1] = Spring(a; kz = 1e9)
        update!(B); Asap._first_order_state!(B, "test")                                                         # reassembled: accepted
        @test B.springs[1].globalID === a.globalID
    end
end
