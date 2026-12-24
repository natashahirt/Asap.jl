using Asap
using Asap: solve!   # internal (0067: not exported)
using Asap: DriftParticipation, build_condensation, drift_participation, linear_response,
    solve_condensed   # internal (0067: not exported)
using Test
using LinearAlgebra
using SparseArrays
using ForwardDiff   # loads AsapForwardDiffExt (displacement_tangent / _adjoint)

# A-8 piece 1c: the factor's consumers take an explicit `StiffnessFactor`
# (docs/solve_plan.md §2.6, §5.1; tests T5 for the new points of use). Drift
# participation and linear response (core methods; the `(model, …)` forms are
# legacy adapters on the writer's slot), the sensitivities (factor and `u` explicit), and
# the condensation (`K_II` from `_factor_stiffness(…; hold = masters)`). Plain SI
# throughout: m, N, Pa.

const _FC_SEC = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)

"""Two storeys of four columns with edge beams; per floor a master node at the floor
centre tied rigidly to the four column tops (a rigid diaphragm). Lateral loads at the
masters and gravity on the beams. A `Model`, processed; returns (model, links, masters)."""
function _fc_building()
    xy = ((0.0, 0.0), (6.0, 0.0), (6.0, 5.0), (0.0, 5.0))
    below = [Node([x, y, 0.0], :fixed) for (x, y) in xy]
    nodes = Node[below...]
    els = Element[]
    links = RigidLink[]
    masters = Node[]
    loads = AbstractLoad[]
    for (k, z) in enumerate((3.5, 6.8))
        tops = [Node([x, y, z], :free) for (x, y) in xy]
        append!(nodes, tops)
        for i in 1:4
            push!(els, Element(below[i], tops[i], _FC_SEC))
            push!(els, Element(tops[i], tops[mod1(i + 1, 4)], _FC_SEC))
        end
        mst = Node([3.0, 2.5, z], :free)
        push!(nodes, mst)
        push!(masters, mst)
        append!(links, RigidLink(mst, t) for t in tops)
        push!(loads, NodeForce(mst, [2.0e4 / k, 5.0e3, 0.0]))
        push!(loads, LineLoad(els[end], [0.0, 0.0, -3.0e3]))
        below = tops
    end
    m = Model(nodes, els, loads)
    append!(m.links, links)
    process!(m)
    return m, links, masters
end

"""A processed portal frame (no links) under a lateral and a gravity load."""
function _fc_portal()
    n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, 3.0], :free),
         Node([4.0, 0.0, 3.0], :free), Node([4.0, 0.0, 0.0], :fixed)]
    els = Element[Element(n[1], n[2], _FC_SEC), Element(n[2], n[3], _FC_SEC),
                  Element(n[3], n[4], _FC_SEC)]
    m = Model(n, els, AbstractLoad[NodeForce(n[2], [1.0e4, 0.0, 0.0]),
                                   LineLoad(els[2], [0.0, 0.0, -2.0e3])])
    process!(m)
    return m
end


"""A section that differs from `_FC_SEC` (another object and other values)."""
_fc_stiffer() = Section(; A = 2.0e-2, E = 200e9, G = 77e9, Iz = 3.0e-4, Iy = 1.5e-4, J = 6.0e-5, ρ = 7850.0)

@testset "Factor consumers (A-8 piece 1c)" begin
    @testset "drift participation and linear response: core = adapter, bitwise" begin
        # No links: the core on a fresh factor equals the adapter on the slot, bitwise
        # (the same matrix, the same operations).
        m = _fc_portal()
        solve!(m)
        f = factor_stiffness(m)
        V = zeros(m.nDOFs, 2)
        V[m.nodes[2].globalID[1], 1] = 1.0
        V[m.nodes[3].globalID[1], 2] = 1.0
        V[m.nodes[2].globalID[1], 2] = -1.0
        a = drift_participation(m, V)
        c = drift_participation(m, f, m.u, V)
        @test c.δ == a.δ && c.c == a.c && c.nonframe == a.nonframe && c.element_ids == a.element_ids
        d1 = drift_participation(m, f, m.u, V[:, 1])
        @test d1.c == drift_participation(m, V[:, 1]).c
        @test sum(d1.c) ≈ d1.δ rtol = 1e-9                   # frame only: Σ c = δ
        p = m._P .- m._Pf
        @test linear_response(m, f, p) == linear_response(m, p)
        @test linear_response(m, f, p) ≈ m.u rtol = 1e-12

        # Rigid diaphragm: the core on factor_stiffness(model) equals the adapter
        # on the slot that solve!(model) left, bitwise.
        mb, links, masters = _fc_building()
        solve!(mb; reprocess = false)
        fl = factor_stiffness(mb)
        @test fl._G !== nothing
        md = masters[2].globalID[1]
        v = zeros(mb.nDOFs); v[md] = 1.0
        al = drift_participation(mb, v)
        cl = drift_participation(mb, fl, mb.u, v)
        @test cl.δ == al.δ && cl.c == al.c && cl.nonframe == al.nonframe
        @test cl.δ ≈ mb.u[md] rtol = 1e-12
        @test sum(cl.c) ≈ cl.δ rtol = 1e-9                 # links store no energy
        pl = mb._P .- mb._Pf
        @test linear_response(mb, fl, pl) == linear_response(mb, pl)
        @test linear_response(mb, fl, pl) ≈ mb.u rtol = 1e-10

        # Size errors.
        @test_throws DimensionMismatch drift_participation(m, f, m.u, zeros(m.nDOFs + 1))
        @test_throws DimensionMismatch drift_participation(m, f, m.u[1:end-1], V)
        @test_throws DimensionMismatch linear_response(m, f, zeros(m.nDOFs - 1))
    end

    @testset "the drift adapters solve on the writer's slot" begin
        m = _fc_portal()
        solve!(m)
        f = m._factor
        v = zeros(m.nDOFs); v[m.nodes[3].globalID[1]] = 1.0
        kinds, dp = factor_events(() -> drift_participation(m, v), () -> m._factor)
        @test isempty(kinds) && m._factor === f                # no factor event, same slot
        kinds, _ = factor_events(() -> linear_response(m, v), () -> m._factor)
        @test isempty(kinds) && m._factor === f
        # A stiffness change: the adapter refactors the slot once (symbolic reuse) and
        # agrees with a core call on a fresh factor.
        m.frame_elements[1].section = _fc_stiffer()
        update!(m; values_only = true)
        solve!(m)
        kinds, dp2 = factor_events(() -> drift_participation(m, v), () -> m._factor)
        @test isempty(kinds)                                   # solve! refactored already
        @test dp2.c == drift_participation(m, factor_stiffness(m), m.u, v).c
        @test dp2.c != dp.c
    end

    @testset "consumers refuse a stale, copied, foreign or condensation factor" begin
        m = _fc_portal()
        solve!(m)
        f = factor_stiffness(m)
        v = zeros(m.nDOFs); v[m.nodes[2].globalID[1]] = 1.0
        V = reshape(copy(v), :, 1)
        p = m._P .- m._Pf
        seeds = [ParameterSeed(frames = [m.frame_elements[2] => (; E = 1.0)])]
        uses = (
            "drift(v)" => g -> drift_participation(m, g, m.u, v),
            "drift(V)" => g -> drift_participation(m, g, m.u, V),
            "linear_response" => g -> linear_response(m, g, p),
            "tangent" => g -> displacement_tangent(m, g, m.u, seeds),
            "adjoint" => g -> displacement_adjoint(m, g, m.u, v, seeds),
        )
        for (name, use) in uses
            @test use(f) isa Any                               # usable as is
        end
        # (1) a deepcopy (generation -1) is never used numerically
        c = deepcopy(f)
        @test c._generation == -1
        for (name, use) in uses
            @test_throws ArgumentError use(c)
        end
        # (2) a factor of another model
        other = factor_stiffness(_fc_portal())
        for (name, use) in uses
            @test_throws ArgumentError use(other)
        end
        # (3) a section assigned without update! (the record, user decision 5 Dec 2026),
        # on an element no seed touches (so the sensitivities' element check cannot fire)
        sec0 = m.frame_elements[1].section
        m.frame_elements[1].section = _fc_stiffer()
        for (name, use) in uses
            err = try use(f); nothing catch e; e end
            @test err isa ArgumentError && occursin("section", err.msg)
        end
        m.frame_elements[1].section = sec0
        @test_throws ArgumentError drift_participation(m, f, m.u, v)   # an undo is an edit (0060 §2.4)
        update!(m; values_only = true); refactor!(f, m)
        @test drift_participation(m, f, m.u, v) isa DriftParticipation
        # (4) an eccentricity assigned without update!
        m.frame_elements[1].eccentricity = (0.0, 0.0, 0.1, 0.0)
        for (name, use) in uses
            err = try use(f); nothing catch e; e end
            @test err isa ArgumentError && occursin("eccentricity", err.msg)
        end
        m.frame_elements[1].eccentricity = (0.0, 0.0, 0.0, 0.0)
        update!(m; values_only = true); refactor!(f, m)                  # the undo is an edit
        # (5) a node moved without update!
        n3 = m.nodes[3]
        x0 = n3.position
        n3.position = (x0[1] + 0.01, x0[2], x0[3])
        for (name, use) in uses[1:3]
            err = try use(f); nothing catch e; e end
            @test err isa ArgumentError && occursin("field `position`", err.msg)   # 0060 §2.11
        end
        n3.position = x0
        update!(m; geometry = true)    # 0060 §2.4: an undo is an edit (the record accepted it)
        # (6) a stale factor: the stiffness changed (generation) and the model was
        # re-solved; the old factor is refused, a fresh one works
        m.frame_elements[1].section = _fc_stiffer()
        update!(m; values_only = true)
        solve!(m)
        for (name, use) in uses
            err = try use(f); nothing catch e; e end
            @test err isa ArgumentError && occursin("generation", err.msg)
        end
        f2 = factor_stiffness(m)
        for (name, use) in uses
            @test use(f2) isa Any
        end
        # (7) a condensation's internal factor (non-empty hold, S8)
        mb, links, masters = _fc_building()
        solve!(mb; reprocess = false)
        cond = build_condensation(mb, vcat([mt.globalID for mt in masters]...))
        fII = cond.fact_II
        vb = zeros(mb.nDOFs); vb[masters[1].globalID[1]] = 1.0
        # refused by the consumer itself (its own name in the message), before any solve
        for (who, use) in ("drift_participation" => () -> drift_participation(mb, fII, mb.u, vb),
                           "drift_participation" => () -> drift_participation(mb, fII, mb.u, reshape(vb, :, 1)),
                           "linear_response" => () -> linear_response(mb, fII, vb))
            err = try use(); nothing catch e; e end
            @test err isa ArgumentError && startswith(err.msg, who * ":") &&
                  occursin("internal factor", err.msg)
        end
        @test_throws ArgumentError load_matrix(mb, fII, [mb.loads])
        @test_throws ArgumentError full_displacements(fII, zeros(length(fII._dofs), 1))
        err = try solve(mb, [mb.loads]; factor = fII); nothing catch e; e end
        @test err isa ArgumentError && startswith(err.msg, "solve:") &&
              occursin("internal factor", err.msg)    # the adapter's own refusal
    end

    @testset "sensitivities: only a factor of the free-DOF stiffness alone" begin
        m = _fc_portal()
        solve!(m)
        seeds = [ParameterSeed(frames = [m.frame_elements[2] => (; E = 1.0)])]
        du = displacement_tangent(m, factor_stiffness(m), m.u, seeds)
        @test maximum(abs, du) > 0
        Kg = spzeros(m.nDOFs, m.nDOFs)
        Kg[m.nodes[2].globalID[1], m.nodes[2].globalID[1]] = -1.0e3
        for g in (factor_stiffness(m; geometric_stiffness = Kg),
                  factor_stiffness(m; exclude_shells = true))
            @test_throws ArgumentError displacement_tangent(m, g, m.u, seeds)
            @test_throws ArgumentError displacement_adjoint(m, g, m.u, ones(m.nDOFs), seeds)
        end
        @test_throws DimensionMismatch displacement_tangent(m, factor_stiffness(m), m.u[1:end-1], seeds)
        # A link that ties nothing leaves the factor unlinked; one that ties DOFs gives a
        # linked factor, which the sensitivities differentiate through (0061 §4.1; the
        # exactness tests are in test_link_sensitivities.jl).
        push!(m.links, RigidLink(m.nodes[2], m.nodes[3]; release = ntuple(_ -> true, 6)))
        update!(m; values_only = true)
        @test m._T === nothing
        solve!(m)
        @test displacement_tangent(m, factor_stiffness(m), m.u, seeds) ≈ du rtol = 1e-12
        m.links[1] = RigidLink(m.nodes[2], m.nodes[3])
        update!(m; values_only = true)
        g = factor_stiffness(m)
        @test g._G !== nothing
        solve!(m)
        # the linked beam (element 2, nodes 2–3) moves rigidly: its E has no effect
        @test maximum(abs, displacement_tangent(m, g, m.u, seeds)) <= 1e-12 * maximum(abs, du)
        s1 = [ParameterSeed(frames = [m.frame_elements[1] => (; E = 1.0)])]
        dul = displacement_tangent(m, g, m.u, s1)
        @test maximum(abs, dul) > 0
        w = collect(1.0:m.nDOFs)                                     # J = wᵀu, every DOF (tied ones included)
        @test displacement_adjoint(m, g, m.u, w, s1) ≈ vec(w' * dul) rtol = 1e-10
    end

    @testset "condensation: K_II from the factor with hold = masters" begin
        mb, links, masters = _fc_building()
        mdofs = vcat([mt.globalID for mt in masters]...)
        cases = [AbstractLoad[mb.loads[1], mb.loads[3]], AbstractLoad[mb.loads[2], mb.loads[4]]]
        Kg = spzeros(mb.nDOFs, mb.nDOFs)
        for (k, mt) in enumerate(masters), c in 1:2
            Kg[mt.globalID[c], mt.globalID[c]] = -(k == 1 ? 2.0e5 : 1.0e5)
        end
        cond = build_condensation(mb, mdofs)
        fII = cond.fact_II
        @test fII isa StiffnessFactor && fII._hold == cond.masters_full
        @test fII._dofs == cond.retained_free[cond.ipos]
        @test fII._G === mb._T.G && fII._model === mb && !fII.has_geometric

        # K_II is the internal block of (Gᵀ S G)[retained, retained], exactly: a solve on
        # the factor equals one on a Cholesky of the block formed as before 1c, bitwise.
        G, dep = (mb._T.G, mb._T.dependent)
        Sc = transpose(G) * mb.S * G
        KrrS = Sc[cond.retained_free, cond.retained_free]
        K_II = Symmetric(KrrS[cond.ipos, cond.ipos])
        x = collect(range(-1.0, 1.0; length = length(cond.ipos)))
        @test solve(fII, x) == cholesky(K_II) \ x

        # solve_condensed equals the uncondensed reduced solve (to rounding; Bathe §4.4).
        ref = solve(mb, cases)
        refg = solve(mb, cases; geometric_stiffness = Kg)
        uc = solve_condensed(cond, mb, cases)
        ucg = solve_condensed(cond, mb, cases; geometric_stiffness = Kg)
        for j in 1:2
            @test uc[j] ≈ ref[j] rtol = 1e-10
            @test ucg[j] ≈ refg[j] rtol = 1e-10
            @test ucg[j] != uc[j]
        end

        # A-102: the dense master system is Cholesky only. A K_G past the first elastic
        # buckling load throws :indefinite naming a master DOF, as the uncondensed solve
        # does (A-82); Bunch–Kaufman returned a displacement here.
        Kbig = spzeros(mb.nDOFs, mb.nDOFs)
        for mt in masters, c in 1:2
            Kbig[mt.globalID[c], mt.globalID[c]] = -1.0e13
        end
        @test_throws AsapAnalysisError solve(mb, cases; geometric_stiffness = Kbig)
        err = try solve_condensed(cond, mb, cases; geometric_stiffness = Kbig); nothing catch e; e end
        @test err isa AsapAnalysisError && err.kind === :indefinite
        @test !isempty(err.data.dofs) && all(in(cond.masters_full), err.data.dofs)
        # F-1: a K_G entry outside the master block would be dropped; it throws instead.
        Kout = copy(Kg)
        g = first(setdiff(1:mb.nDOFs, cond.masters_full))   # a slave or support DOF
        Kout[g, g] = -1.0
        err = try solve_condensed(cond, mb, cases; geometric_stiffness = Kout); nothing catch e; e end
        @test err isa ArgumentError && occursin("outside the master DOFs", err.msg)
        Kout[g, g] = 0.0                          # a stored zero is not an entry K_G touches
        @test solve_condensed(cond, mb, cases; geometric_stiffness = Kout) == ucg

        # Reuse across passes: `factor = cond.fact_II` at an unchanged stiffness is used
        # as is (no event); after a section change it is refactored in place with
        # symbolic reuse (`:refactor`) and equals a fresh condensation bitwise.
        kinds, cond2 = factor_events(() -> build_condensation(mb, mdofs; factor = fII), () -> fII)
        @test isempty(kinds) && cond2.fact_II === fII
        @test solve_condensed(cond2, mb, cases) == uc
        mb.frame_elements[1].section = _fc_stiffer()
        @test_throws ArgumentError solve_condensed(cond, mb, cases)   # record: section
        # reusing the factor at the same generation checks its record too
        err = try build_condensation(mb, mdofs; factor = fII); nothing catch e; e end
        @test err isa ArgumentError && occursin("section", err.msg)
        update!(mb; values_only = true)
        @test_throws ArgumentError solve_condensed(cond, mb, cases)   # generation
        kinds, cond3 = factor_events(() -> build_condensation(mb, mdofs; factor = fII), () -> fII)
        @test kinds == [:refactor] && cond3.fact_II === fII
        fresh = build_condensation(mb, mdofs)
        @test solve_condensed(cond3, mb, cases) == solve_condensed(fresh, mb, cases)
        @test solve_condensed(cond3, mb, cases)[1] ≈ solve(mb, cases)[1] rtol = 1e-10

        # A `factor` that is not this condensation's internal factor throws.
        @test_throws ArgumentError build_condensation(mb, mdofs[1:3]; factor = fII)
        @test_throws ArgumentError build_condensation(mb, mdofs; exclude_shells = true,
                                                      factor = fII)
        @test_throws ArgumentError build_condensation(mb, mdofs;
                                                      factor = factor_stiffness(mb))
        mo, lo, mso = _fc_building()
        @test_throws ArgumentError build_condensation(mo, vcat([mt.globalID for mt in mso]...);
                                                      factor = fII)

        # A deepcopied condensation is refused by solve_condensed.
        @test_throws ArgumentError solve_condensed(deepcopy(cond3), mb, cases)

        # A stale condensation (critic B1): `cond` was built before the section change;
        # its fact_II (shared with cond3) has since been refactored in place, so it passes
        # the factor checks, but cond.S_MM and cond.K_MI are of the old stiffness.
        @test fII._generation == mb._stiffness_generation && cond.fact_II === fII
        err = try solve_condensed(cond, mb, cases); nothing catch e; e end
        @test err isa ArgumentError && occursin("stale", err.msg)

        # Another Model over the same node and element objects (so the links' nodes are
        # its nodes and the DOF numbering matches): only the model
        # check (`factor.model === model`) can refuse fII (critic mutant D05). Last in the
        # testset: process! of the second model renumbers the shared nodes.
        mo2 = Model(mb.nodes, Element[mb.frame_elements...], mb.loads)
        process!(mo2)
        err = try build_condensation(mo2, mdofs; factor = fII); nothing catch e; e end
        @test err isa ArgumentError && startswith(err.msg, "build_condensation:") &&
              occursin("another model", err.msg)
    end
end
