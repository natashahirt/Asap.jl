using Asap
using Test
using LinearAlgebra
using SparseArrays

# A-8 piece 1b: one solve path (docs/solve_plan.md §2.1-§2.3, §2.5, §5.2; tests T1 and
# T5). The pure path is `factor_stiffness` → `load_matrix` → `solve(f, F)` →
# `full_displacements`; the legacy writer `solve!` and the `solve(model, …)` adapters run
# on it. Plain SI throughout: m, N, Pa.

const _SP_SEC = Section(1.0e-2, 200e9, 77e9, 1.0e-4, 5.0e-5, 2.0e-5, 7850.0)

"""A processed 3D moment frame on a fixed base, `nx × ny` bays, `nz` storeys. Large
enough at (8, 8, 6) (2916 free DOFs) for CHOLMOD's supernodal multi-RHS kernels."""
function _sp_frame(nx, ny, nz; M = FrameModel)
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
        push!(sh, ShellTri3((a, b, c), 0.2, 30e9, 0.2; ρ = 0.0))
        push!(sh, ShellTri3((a, c, d), 0.2, 30e9, 0.2; ρ = 0.0))
    end
    m = ShellModel(vec(grid), sh, AbstractLoad[])
    process!(m)
    return m, grid
end

"""Deterministic load basis: `nb` columns of node forces and moments (and, on a frame,
line and point loads), spread over the free nodes."""
function _sp_basis(m, nb; members = true)
    free = [n for n in m.nodes if any(n.dof)]
    els = m isa ShellModel ? [] : Asap._frame_elements(m)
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

"""Kinds of the analysis events `f()` emits."""
function _sp_events(f)
    log = Asap.AnalysisLog()
    Asap.with_analysis_log(f, log)
    return [e.kind for e in log.events]
end

"""Column with a rigid link from its top (master) to an offset slave carrying the load,
as a `Model` (the A-40 fixture: offset 0.5 m, 3 m column); processed."""
function _sp_linked()
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([0.0, 0.0, 3.0], :free)
    n3 = Node([0.5, 0.0, 3.0], :free)
    m = Model([n1, n2, n3], Element[Element(n1, n2, _SP_SEC)],
              AbstractLoad[NodeForce(n3, [1000.0, 0.0, -1000.0])])
    process!(m)
    return m, [RigidLink(n2, n3)]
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
            @test size(F) == (length(f.dofs), 12)
            U = solve(f, F)
            for j in axes(F, 2)
                @test _sp_primary(U[:, j], solve(f, F[:, j]))
                # column j of a smaller batch (nb = j) to the same tolerance
                @test _sp_primary(solve(f, F[:, 1:j])[:, j], U[:, j])
            end
            X = full_displacements(f, U)
            @test size(X) == (m.nDOFs, 12)
            @test X[f.dofs, :] == U
            @test all(iszero, X[setdiff(1:m.nDOFs, f.dofs), :])
        end
    end

    # =========================================================================
    # The pure path equals the writer and the pre-1b formulas
    # =========================================================================
    @testset "the writer's u is the pure path's on the same loads" begin
        m = _sp_frame(2, 2, 2)
        m.loads = _sp_basis(m, 1)[1]
        process!(m)
        solve!(m)
        f = m._factor
        U = solve(f, load_matrix(m, f, [m.loads]))
        @test m.u[f.dofs] == vec(U)                   # same kernels, same order: bitwise
        ml, links = _sp_linked()
        solve!(ml, links; reprocess = false)
        fl = ml._factor
        @test ml.u == vec(full_displacements(fl, solve(fl, load_matrix(ml, fl, [ml.loads]))))
    end

    @testset "a deepcopied factor shares no C memory and is never used numerically" begin
        # `deepcopy` of a CHOLMOD Factor copies its raw pointer with no finalizer; the
        # copy of a StiffnessFactor must neither solve with it nor refactor it in place.
        fresh_u(edit!) = (r = _sp_frame(2, 2, 2); r.loads = _sp_basis(r, 1)[1];
                          edit!(r); process!(r); solve!(r); copy(r.u))
        stiffer!(r) = (r.elements[1].section = Section(2.0e-2, 200e9, 77e9, 3.0e-4,
                                                       1.5e-4, 6.0e-5, 7850.0); nothing)
        m = _sp_frame(2, 2, 2)
        m.loads = _sp_basis(m, 1)[1]
        process!(m)
        solve!(m)
        f0 = m._factor
        fact0 = f0.factor
        F0 = load_matrix(m, f0, [m.loads])
        U0 = solve(f0, F0)
        u0 = copy(m.u)

        c = deepcopy(m)
        fc = c._factor
        @test fc.model === c && fc.generation == -1 && fc.factor === fact0
        @test_throws ArgumentError solve(fc, F0)
        @test_throws ArgumentError load_matrix(c, fc, [c.loads])
        @test_throws ArgumentError full_displacements(fc, U0)
        # A-8 piece 1c: the factor's consumers refuse the copy too.
        v = zeros(c.nDOFs); v[c.freeDOFs[1]] = 1.0
        @test_throws ArgumentError drift_participation(c, fc, c.u, v)
        @test_throws ArgumentError drift_participation(c, fc, c.u, reshape(v, :, 1))
        @test_throws ArgumentError linear_response(c, fc, v)

        # interleaved: the copy (stiffer, with its own factor) and the original
        stiffer!(c)
        update!(c; values_only = true)
        solve!(c)
        @test c._factor === fc && fc.factor !== fact0 && fc.generation >= 0
        solve!(m)
        @test m.u == u0 == fresh_u(r -> nothing)
        solve!(c)
        @test c.u == fresh_u(stiffer!)
        @test c.u != u0
        solve!(m)
        @test m.u == u0
        @test m._factor === f0 && f0.factor === fact0 && solve(f0, F0) == U0

        # refactor! of a copy at an unchanged stiffness runs the ladder afresh
        c2 = deepcopy(m)
        @test _sp_events(() -> refactor!(c2._factor, c2)) == [:factor]
        @test c2._factor.factor !== fact0
        @test solve(c2._factor, load_matrix(c2, c2._factor, [c2.loads])) == U0
        @test solve(f0, F0) == U0
    end

    @testset "adapters reproduce the pre-1b operations bitwise" begin
        # solve(model, L) and solve(model, cases): `fact \ (P − Pf)[free]` (`_sp_F`)
        m = _sp_frame(2, 2, 2; M = Model)
        cases = _sp_basis(m, 4)
        fresh = factor_stiffness(m).factor
        free = m.freeDOFs
        u_old = zeros(m.nDOFs)
        u_old[free] = fresh \ _sp_F(m, cases[1])[free]
        @test solve(m, cases[1]) == u_old
        Fo = reduce(hcat, [_sp_F(m, c)[free] for c in cases])
        Uo = fresh \ Fo
        us = solve(m, cases)
        @test length(us) == 4
        for j in 1:4
            u = zeros(m.nDOFs)
            u[free] = Uo[:, j]
            @test us[j] == u
        end

        # solve(model, cases, links; geometric_stiffness): `(Gᵀ (S + K_G) G)` reduction
        ml, links = _sp_linked()
        cl = [AbstractLoad[NodeForce(ml.nodes[3], [1000.0, 0.0, -1000.0])],
              AbstractLoad[NodeMoment(ml.nodes[2], [0.0, 500.0, 0.0])]]
        G, dep = Asap._build_rigidlink_reduction(ml, links)
        Kg = spzeros(ml.nDOFs, ml.nDOFs)
        d = ml.nodes[2].globalID[1]
        Kg[d, d] = -2.0e4
        ret = setdiff(ml.freeDOFs, dep)
        Krr = Symmetric((transpose(G) * (ml.S + Kg) * G)[ret, ret])
        fo = cholesky(Krr)
        Fr = reduce(hcat, [(transpose(G) * _sp_F(ml, c))[ret] for c in cl])
        Ur = fo \ Fr
        ug = solve(ml, cl, links; geometric_stiffness = Kg)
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
        free = m.freeDOFs
        Ko = Symmetric((transpose(Gi) * (m.S + sparse(Kg)) * Gi)[free, free])
        f = factor_stiffness(m; geometric_stiffness = Kg)
        @test f.G === nothing && f.dofs == free
        @test f.colptr == Ko.data.colptr && f.rowval == Ko.data.rowval
        Kn = Symmetric((m.S + sparse(Kg))[free, free])
        @test Kn.data.nzval == Ko.data.nzval
        cases = _sp_basis(m, 3)
        Fo = reduce(hcat, [_sp_F(m, c)[free] for c in cases])
        Uo = cholesky(Ko) \ Fo
        un = solve(m, cases, RigidLink[]; geometric_stiffness = Kg)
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
                        m -> add_springs!(m, Spring(m.nodes[3], [0.0, 0.0, 1.0e5])),
                        m -> begin                       # a spring adding a stored entry
                            lone = Node([9.0, 0.0, 0.0], :fixed)
                            push!(m.nodes, lone); process!(m)
                            lone.dof = Bool[false, false, true, false, false, false]
                            update_DOF!(m)
                            add_springs!(m, Spring(lone, [0.0, 0.0, 1.0e5]))
                        end,
                        m -> begin                       # fixity swap: same free-DOF count
                            m.nodes[2].dof = Bool[false, true, true, true, true, true]
                            m.nodes[3].dof = Bool[true, true, true, true, true, true]
                            m.nodes[1].dof = Bool[true, false, false, false, false, false]
                            update_DOF!(m)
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
        @test_throws ArgumentError solve!(m)             # the writer too
        m.nodes[3].position = p
        @test !throws(m, f)

        m, f = fresh()
        sp = Spring(m.nodes[3], [0.0, 0.0, 1.0e5])
        add_springs!(m, sp)
        refactor!(f, m)
        sp.stiffness[3] = 2.0e5                          # edited in place (A-41(g))
        @test throws(m, f)

        m, f = fresh()
        other, _ = fresh()
        @test throws(other, f)                           # another model's factor

        # a node moved, then update!(; values_only): refactor! refuses (geometry check)
        m, f = fresh()
        m.nodes[3].position = (7.0, 0.0, 0.0)
        update!(m; values_only = true)
        @test throws(m, f)
        @test_throws ArgumentError refactor!(f, m)

        # the same on a truss
        a = TrussNode([0.0, 0.0, 0.0], :fixed)
        b = TrussNode([4.0, 0.0, 0.0], :fixed)
        c = TrussNode([2.0, 0.0, 1.5], :free)
        c.dof[2] = false
        tsec = TrussSection(1.0e-3, 200e9, 7850.0)
        t = TrussModel([a, b, c], [TrussElement(a, c, tsec), TrussElement(b, c, tsec)],
                       [NodeForce(c, [0.0, 0.0, -1000.0])])
        process!(t)
        ft = factor_stiffness(t)
        tb = [AbstractLoad[NodeForce(c, [0.0, 0.0, -1.0])]]
        @test load_matrix(t, ft, tb) isa Matrix{Float64}
        c.position = (2.0, 0.0, 2.0)
        @test_throws ArgumentError load_matrix(t, ft, tb)
        update!(t; values_only = true)
        @test_throws ArgumentError load_matrix(t, ft, tb)
        @test_throws ArgumentError refactor!(ft, t)

        # rigid links: a changed release and a swapped master
        ml, links = _sp_linked()
        fl = factor_stiffness(ml; links = links)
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
        sec2 = Section(2.0e-2, 200e9, 77e9, 3.0e-4, 1.5e-4, 6.0e-5, 7850.0)
        edits = (("section", el -> (el.section = sec2)),
                 ("eccentricity", el -> (el.eccentricity = (0.0, 0.0, 0.15, -0.05))))
        for (what, edit!) in edits, refresh! in (m -> update!(m), m -> process!(m))
            m = _sp_cantilever()
            m.loads = _sp_basis(m, 1)[1]
            process!(m)
            solve!(m)                                   # the writer's slot factor
            f = factor_stiffness(m)                     # a held factor
            edit!(m.frame_elements[2])
            @test_throws ArgumentError load_matrix(m, f, [m.loads])
            @test_throws ArgumentError solve!(m)
            @test_throws ArgumentError refactor!(f, m)
            # the message names the element and the field
            msg = try load_matrix(m, f, [m.loads]); "" catch e; e.msg end
            @test occursin("frame element 2", msg) && occursin(what, msg)
            # after update!/process! the results are bitwise a fresh model's
            r = _sp_cantilever()
            edit!(r.frame_elements[2])
            r.loads = _sp_basis(r, 1)[1]
            process!(r)
            solve!(r)
            fr = factor_stiffness(r)
            refresh!(m)
            solve!(m)
            @test m.u == r.u
            refactor!(f, m)
            @test solve(f, load_matrix(m, f, [m.loads])) == solve(fr, load_matrix(r, fr, [r.loads]))
            @test f.sections[2] === m.frame_elements[2].section &&
                  f.eccentricities[2] === m.frame_elements[2].eccentricity
        end
        # Unchanged assignments (same bits) are not a change.
        m = _sp_cantilever()
        f = factor_stiffness(m)
        el = m.frame_elements[1]
        el.section = Section(el.section.A, el.section.E, el.section.G, el.section.Ix,
                             el.section.Iy, el.section.J, el.section.ρ)
        el.eccentricity = (0.0, 0.0, 0.0, 0.0)
        @test load_matrix(m, f, [m.loads]) isa Matrix{Float64}
    end

    @testset "full_displacements and solve check their inputs" begin
        m = _sp_cantilever()
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, [m.loads]))
        @test_throws DimensionMismatch solve(f, zeros(length(f.dofs) + 1, 1))
        @test_throws DimensionMismatch full_displacements(f, zeros(length(f.dofs) - 1, 1))
        update!(m; values_only = true)
        @test_throws ArgumentError full_displacements(f, U)
    end

    @testset "basis loads must belong to the model (S4) and AreaLoads go to nodes (S5)" begin
        m = _sp_cantilever()
        f = factor_stiffness(m)
        other = _sp_cantilever()
        on = other.nodes[3]                              # same nodeID, another model
        @test_throws ArgumentError load_matrix(m, f, [AbstractLoad[NodeForce(on, [0.0, 0.0, 1.0])]])
        oe = Asap._frame_elements(other)[2]
        @test_throws ArgumentError load_matrix(m, f, [AbstractLoad[LineLoad(oe, [0.0, 0.0, -1.0])]])
        ok = [AbstractLoad[LineLoad(m.frame_elements[2], [0.0, 0.0, -1.0])]]
        @test load_matrix(m, f, ok) isa Matrix{Float64}

        s, grid = _sp_plate(2)
        fs = factor_stiffness(s)
        @test load_matrix(s, fs, [AbstractLoad[AreaLoad(s.elements, 1.0e3)]]) isa Matrix{Float64}
        s2, _ = _sp_plate(2)
        @test_throws ArgumentError load_matrix(s, fs, [AbstractLoad[AreaLoad(s2.elements, 1.0e3)]])
        beams = Element[Element(grid[1, 1], grid[3, 1], _SP_SEC)]
        @test_throws ArgumentError load_matrix(s, fs,
            [AbstractLoad[AreaLoad(s.elements, 1.0e3; distribute_to = beams)]])

        # A Model numbers its shells after its frame elements: shell k is
        # shell_elements[elementID - nFrameElements].
        t, g = _sp_plate(2)
        mm = Model(vec(g), Element[Element(g[2, 1], g[2, 2], _SP_SEC)],
                   collect(t.elements), AbstractLoad[])
        process!(mm)
        @test mm.nFrameElements == 1
        fm = factor_stiffness(mm)
        @test load_matrix(mm, fm, [AbstractLoad[AreaLoad(mm.shell_elements, 1.0e3)]]) isa
              Matrix{Float64}
        @test_throws ArgumentError load_matrix(mm, fm,
            [AbstractLoad[AreaLoad(s2.elements, 1.0e3)]])
    end

    # =========================================================================
    # The adapters' factor: the writer slot, or one the caller holds per variant
    # =========================================================================
    @testset "a caller-held factor replaces RigidLinkFactorCache" begin
        ml, links = _sp_linked()
        cl = [AbstractLoad[NodeForce(ml.nodes[3], [1000.0, 0.0, -1000.0])]]
        Kg = spzeros(ml.nDOFs, ml.nDOFs)
        Kg[ml.nodes[2].globalID[1], ml.nodes[2].globalID[1]] = -2.0e4
        ref = solve(ml, cl, links; geometric_stiffness = Kg)   # fresh factor every call
        f = factor_stiffness(ml; links = links, geometric_stiffness = Kg)
        # with K_G: refactored on every call (K_G is not in the stiffness generation)
        @test _sp_events(() -> solve(ml, cl, links; geometric_stiffness = Kg, factor = f)) ==
              [:refactor]
        @test solve(ml, cl, links; geometric_stiffness = Kg, factor = f) == ref
        Kg2 = 2 .* Kg
        @test solve(ml, cl, links; geometric_stiffness = Kg2, factor = f) ==
              solve(ml, cl, links; geometric_stiffness = Kg2)
        # the wrong variant, links or model is refused
        @test_throws ArgumentError solve(ml, cl, links; factor = f)            # K_G missing
        @test_throws ArgumentError solve(ml, cl, [RigidLink(ml.nodes[2], ml.nodes[3])];
                                         geometric_stiffness = Kg, factor = f)
        @test_throws ArgumentError solve(ml, cl, links; geometric_stiffness = Kg,
                                         exclude_shells = true, factor = f)
        m2, links2 = _sp_linked()
        @test_throws ArgumentError solve(m2, cl, links2; geometric_stiffness = Kg, factor = f)
        # without K_G: reused at an unchanged generation, refactored after a change
        fp = factor_stiffness(ml; links = links)
        @test isempty(_sp_events(() -> solve(ml, cl, links; factor = fp)))
        @test solve(ml, cl, links; factor = fp) == solve(ml, cl, links)
        update!(ml; values_only = true)
        @test _sp_events(() -> solve(ml, cl, links; factor = fp)) == [:refactor]
        ml.nodes[3].position = (0.6, 0.0, 3.0)                 # moved without update!
        @test_throws ArgumentError solve(ml, cl, links; factor = fp)
    end

    @testset "the plain linked adapter uses the writer slot and never falls back silently" begin
        # Before 1b it reused the slot's factor only when the record matched and otherwise
        # factored afresh over the stale geometry (`_current_slot_cholesky`).
        ml, links = _sp_linked()
        solve!(ml, links; reprocess = false)
        f = ml._factor
        cl = [ml.loads]
        @test isempty(_sp_events(() -> solve(ml, cl, links)))
        @test solve(ml, cl, links)[1] == ml.u
        @test ml._factor === f
        ml.nodes[3].position = (0.6, 0.0, 3.0)
        @test_throws ArgumentError solve(ml, cl, links)
    end

    @testset "a support under a slave DOF warns once per factor build" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([0.0, 0.0, 3.0], :free)
        n3 = Node([0.5, 0.0, 3.0], :free)
        n3.dof = Bool[true, true, false, true, true, true]       # z of the slave is a support
        m = Model([n1, n2, n3], Element[Element(n1, n2, _SP_SEC)],
                  AbstractLoad[NodeForce(n3, [1000.0, 0.0, 0.0])])
        process!(m)
        links = [RigidLink(n2, n3)]
        warn = (:warn, r"slave DOF \d+ is a support")
        @test_logs warn solve!(m, links; reprocess = false)      # factored: one warning
        @test_logs solve!(m, links; reprocess = false)           # reused: none
        update!(m; values_only = true)
        @test_logs warn solve!(m, links; reprocess = false)      # refactored: one warning
    end
end

@testset "process! refuses an element node missing from model.nodes (audit model S1)" begin
    # Before: node c, numbered 1:6 by model A, kept that globalID in model B, which does not
    # list it; B solved with element b–c attached to a's DOFs (uz(b) 8× too small).
    a = Node([0.0, 0, 0], :fixed); b = Node([4.0, 0, 0], :free); c = Node([8.0, 0, 0], :free)
    A = Model([c, a, b], [Element(a, b, _SP_SEC), Element(b, c, _SP_SEC)],
              AbstractLoad[NodeForce(b, [0.0, 0.0, -1e4])])
    solve!(A)
    for M in (Model, FrameModel)
        B = M([a, b], [Element(a, b, _SP_SEC), Element(b, c, _SP_SEC)],
              AbstractLoad[NodeForce(b, [0.0, 0.0, -1e4])])
        @test_throws r"not in model.nodes" process!(B)
    end
    ta, tb, tc = TrussNode([0.0, 0, 0], :fixed), TrussNode([4.0, 0, 0], :fixed), TrussNode([2.0, 1, 0], :free)
    tsec = TrussSection(1.0e-3, 200e9, 7850.0)
    T = TrussModel([ta, tb], [TrussElement(ta, tc, tsec), TrussElement(tb, tc, tsec)],
                   [NodeForce(tc, [0.0, -1e3, 0.0])])
    @test_throws r"not in model.nodes" process!(T)
    s1, s2, s3 = Node([0.0, 0, 0], :fixed), Node([1.0, 0, 0], :fixed), Node([0.0, 1, 0], :free)
    S = ShellModel([s1, s2], [ShellTri3((s1, s2, s3), 0.2, 30e9, 0.2; ρ = 0.0)],
                   AbstractLoad[NodeForce(s3, [0.0, 0.0, -1e3])])
    @test_throws r"not in model.nodes" process!(S)
    # update! (full branch) does not renumber DOFs, so the missing-node check reaches it
    # only through the shell attachment check (A-44): same check, same message.
    s4 = Node([1.0, 1, 0], :free)
    U = ShellModel([s1, s2, s3], [ShellTri3((s1, s2, s3), 0.2, 30e9, 0.2; ρ = 0.0)],
                   AbstractLoad[NodeForce(s3, [0.0, 0.0, -1e3])])
    process!(U)
    push!(U.elements, ShellTri3((s2, s4, s3), 0.2, 30e9, 0.2; ρ = 0.0))
    @test_throws r"not in model.nodes" update!(U)
    # A spring on a node of another model (register A-51(a)): before, c's globalID from A
    # named B's same-index DOF and the spring stiffened it (tip uz -4.5e-3 -> -1.0e-6 m).
    # Every path that assembles springs reaches the check: add_springs! on a processed
    # model, process! with stored springs, update! after a direct push!.
    for M in (Model, FrameModel)
        mk() = (B = M([a, b], [Element(a, b, _SP_SEC)], AbstractLoad[NodeForce(b, [0.0, 0.0, -1e4])]);
                process!(B); B)
        B = mk()
        @test_throws r"Spring :spring .* not in model.nodes" add_springs!(B, Spring(c, [0.0, 0.0, 1e9]))
        B = mk(); push!(B.springs, Spring(c, [0.0, 0.0, 1e9]))
        @test_throws r"not in model.nodes" process!(B)
        B = mk(); push!(B.springs, Spring(c, [0.0, 0.0, 1e9]))
        @test_throws r"not in model.nodes" update!(B)
        B = mk(); push!(B.springs, Spring(Node([9.0, 0, 0], :free), [0.0, 0.0, 1e9]))   # never numbered
        @test_throws r"not in model.nodes" process!(B)
        B = mk(); add_springs!(B, Spring(b, [0.0, 0.0, 1e9]))                         # own node: accepted
        @test length(B.springs) == 1
        # A caught refusal leaves the foreign spring stored: the next solve refuses too
        # (before, the record already held it and solve! returned the no-spring answer).
        B = mk()
        @test_throws r"not in model.nodes" add_springs!(B, Spring(c, [0.0, 0.0, 1e9]))
        @test_throws ArgumentError solve!(B)
        # A stored spring given another node, or replaced by an equal-stiffness spring at
        # another node, after assembly: S still holds the old one, so solve! refuses.
        B = mk(); add_springs!(B, Spring(b, [0.0, 0.0, 1e9])); solve!(B)
        B.springs[1].node = c
        @test_throws r"not the spring S holds" solve!(B)
        B = mk(); add_springs!(B, Spring(b, [0.0, 0.0, 1e9])); solve!(B)
        B.springs[1] = Spring(a, [0.0, 0.0, 1e9])
        @test_throws r"not the spring S holds" solve!(B)
        B = mk(); add_springs!(B, Spring(b, [0.0, 0.0, 1e9])); solve!(B)
        xa, xb = Node([0.0, 0, 0], :fixed), Node([4.0, 0, 0], :free)                  # another model's assembled spring
        X = M([xa, xb], [Element(xa, xb, _SP_SEC)], AbstractLoad[NodeForce(xb, [0.0, 0.0, -1e4])])
        process!(X); add_springs!(X, Spring(xb, [0.0, 0.0, 1e9]))
        B.springs[1] = X.springs[1]
        @test_throws r"not the spring S holds" solve!(B)
        B = mk(); add_springs!(B, Spring(b, [0.0, 0.0, 1e9])); solve!(B)
        B.springs[1] = Spring(a, [0.0, 0.0, 1e9])
        update!(B); solve!(B)                                                         # reassembled: accepted
        @test B.springs[1].globalID === a.globalID
    end
end
