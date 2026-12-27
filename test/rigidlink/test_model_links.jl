#=
The model owns its rigid links (proposal 0061 §2, piece 1; tests L3 and L4 of §8)
================================================================================

`model.links` is a model container (level 2, values); `model._T` is the link reduction
`process!` and every `update!` except `loads_only` build from it. Checked here:

- L3: T is rebuilt by the covering update and equals a fresh build after every kind of
  edit (push, delete, empty, a link field, a link node moved); without the covering
  update the readers refuse; a factor from before the edit refuses (A-190); `loads_only`
  leaves T alone.
- L4: validation when T is built: a foreign node, a slave tied twice, a chained link and a
  tied slave DOF that is a support, each an `ArgumentError` naming the link.
- The unlinked model: `_T === nothing`, and links that tie nothing give `nothing` too.
=#

using Test
using Asap
using Asap: build_condensation, critical_load_factor, drift_participation, is_stable,
    linear_response, rigid_link_transformation   # internal (0067: not exported)
using LinearAlgebra
using SparseArrays

const _ML_SEC = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5,
                        J = 2.0e-5, ρ = 7850.0)

"""A column n1 (fixed) – n2 with two slaves near its top, n3 and n4, each on a beam to a
fixed node (n5, n6), so the model is stable with or without its links. Links are given as
(master, slave, release)."""
function _ml_model(; linkspec = ((2, 3, ntuple(_ -> false, 6)), (2, 4, ntuple(_ -> false, 6))))
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([0.0, 0.0, 3.0], :free)
    n3 = Node([0.5, 0.0, 3.0], :free)
    n4 = Node([0.0, 0.4, 3.2], :free)
    n5 = Node([2.5, 0.0, 3.0], :fixed)
    n6 = Node([0.0, 2.4, 3.2], :fixed)
    nodes = [n1, n2, n3, n4, n5, n6]
    m = Model(nodes, Element[Element(n1, n2, _ML_SEC), Element(n3, n5, _ML_SEC),
                             Element(n4, n6, _ML_SEC)],
              AbstractLoad[NodeForce(n4, [1.0e3, -2.0e3, -5.0e3])])
    for (a, b, rel) in linkspec
        push!(m.links, RigidLink(nodes[a], nodes[b]; release = rel, id = Symbol("l", a, b)))
    end
    process!(m)
    return m
end

"""The T a fresh model with the same geometry and links builds."""
function _ml_fresh(m)
    spec = [(findfirst(x -> x === l.nodeA, m.nodes), findfirst(x -> x === l.nodeB, m.nodes),
             l.release) for l in m.links]
    f = _ml_model(; linkspec = spec)
    for (i, nd) in enumerate(m.nodes)            # positions as edited
        f.nodes[i].position = nd.position
    end
    update!(f; geometry = true)
    return f._T
end

_same_T(a, b) = (a === nothing && b === nothing) ||
                (a !== nothing && b !== nothing && a.G == b.G && a.dependent == b.dependent)

@testset "model.links and model._T (0061 piece 1)" begin
    @testset "unlinked model: no reduction" begin
        m = _ml_model(; linkspec = ())
        @test isempty(m.links)
        @test m._T === nothing
        update!(m; values_only = true)
        @test m._T === nothing
        # links that release every DOF tie nothing
        r = _ml_model(; linkspec = ((2, 3, ntuple(_ -> true, 6)),))
        @test r._T === nothing
    end

    @testset "T as built: the rigid map on the tied rows, the identity elsewhere" begin
        m = _ml_model()
        T = m._T
        n2, n3, n4 = m.nodes[2], m.nodes[3], m.nodes[4]
        @test T.dependent == sort!(vcat(collect(n3.globalID), collect(n4.globalID)))
        for (s, a) in ((n3, n2), (n4, n2))
            R = rigid_link_transformation(a, s)
            @test Matrix(T.G[s.globalID, a.globalID]) == R
            @test nnz(T.G[s.globalID, :]) == count(!iszero, R)   # zero offsets not stored
        end
        keep = setdiff(1:m.nDOFs, T.dependent)
        @test T.G[keep, keep] == sparse(I, length(keep), length(keep))
        @test nnz(T.G[keep, :]) == length(keep)
    end

    @testset "L3: each edit, the covering update, and the readers before it" begin
        # (edit!, covering update!, what must refuse before the update)
        cases = [
            ("push!",     m -> push!(m.links, RigidLink(m.nodes[2], m.nodes[4])),
                          m -> update!(m; values_only = true)),
            ("deleteat!", m -> deleteat!(m.links, 2), m -> update!(m; values_only = true)),
            ("empty!",    m -> empty!(m.links), m -> update!(m; values_only = true)),
            ("release",   m -> (m.links[1].release = (false, false, false, true, false, false)),
                          m -> update!(m; values_only = true)),
            ("nodeA",     m -> (m.links[2].nodeA = m.nodes[5]), m -> update!(m; values_only = true)),
            ("node moved", m -> (m.nodes[4].position = (0.1, 0.5, 3.4)),
                          m -> update!(m; geometry = true)),
        ]
        for (name, edit!, cover!) in cases
            @testset "$name" begin
                spec = name == "push!" ? ((2, 3, ntuple(_ -> false, 6)),) :
                       ((2, 3, ntuple(_ -> false, 6)), (2, 4, ntuple(_ -> false, 6)))
                m = _ml_model(; linkspec = spec)
                f = factor_stiffness(m)
                nf = length(solve_dofs(f))                 # sized while the factor is usable
                g0 = m._stiffness_generation
                T0 = m._T
                edit!(m)
                # without the covering update the readers refuse
                @test_throws ArgumentError factor_stiffness(m)
                @test_throws ArgumentError Asap._first_order_state!(m, "test")
                @test_throws ArgumentError solve(f, zeros(nf))
                cover!(m)
                @test _same_T(m._T, _ml_fresh(m))         # equals a fresh build
                @test !_same_T(m._T, T0)                   # and the edit changed it
                @test m._stiffness_generation > g0
                # a factor from before the edit refuses (A-190)
                @test_throws ArgumentError solve(f, zeros(nf))
            end
        end
        # a value edit that does not touch the links rebuilds the same T
        m = _ml_model()
        T0 = m._T
        m.frame_elements[1].section = Section(; A = 2.0e-2, E = 200e9, G = 77e9, Iz = 2.0e-4,
                                              Iy = 1.0e-4, J = 4.0e-5, ρ = 7850.0)
        update!(m; values_only = true)
        @test _same_T(m._T, T0)
        # a load edit: loads_only covers it and leaves T as it was (the same object)
        m.loads[1].value = (0.0, 0.0, -1.0e4)
        update!(m; loads_only = true)
        @test m._T === T0 || _same_T(m._T, T0)
        # a link edit is a value edit: loads_only does not cover it
        m.links[1].release = (false, false, false, false, false, true)
        @test_throws ArgumentError update!(m; loads_only = true)
        update!(m; values_only = true)
        @test _same_T(m._T, _ml_fresh(m))
        # a full update! rebuilds T too
        m.links[1].release = ntuple(_ -> false, 6)
        update!(m)
        @test _same_T(m._T, _ml_fresh(m))
    end

    @testset "piece 2: every reader of T refuses a link edit until update!" begin
        # Each reader of the model's T (proposal 0061 §9 piece 2) after a link edit that
        # no update! has covered: a T built for the old links must never be read.
        m = _ml_model()
        Asap._first_order_state!(m, "test")
        f = factor_stiffness(m)
        nf = length(solve_dofs(f))                         # sized while the factor is usable
        rows = [RecoveryRow(:reaction, 1, 1, 0.0)]
        readers = [
            "factor_stiffness"   => () -> factor_stiffness(m),
            "refactor!"          => () -> refactor!(f, m),
            "first-order state"  => () -> Asap._first_order_state!(m, "test"),
            "solve (factor)"     => () -> solve(f, zeros(nf)),
            "recovery_map"       => () -> recovery_map(m, f, rows, [m.loads]),
            "build_condensation" => () -> build_condensation(m, m.nodes[2].globalID[1:2]),
            "changed_solve"      => () -> changed_solve(m, f,
                                       [ElementChange(m.frame_elements[1], zeros(12, 12))],
                                       m.loads),
            "reactions"          => () -> Asap.post_process!(m),
            "drift_participation" => () -> drift_participation(m, f, m.u, load_vector(m)),
            "linear_response"    => () -> linear_response(m, f, load_vector(m)),
        ]
        m.links[2].release = (true, true, true, false, false, false)
        for (name, use) in readers
            @testset "$name" begin
                @test_throws ArgumentError use()
            end
        end
        update!(m; values_only = true)
        Asap._first_order_state!(m, "test")
        @test factor_stiffness(m)._G === m._T.G           # a new factor reads the new T
        # reactions read model._T: R = (Gᵀ (S u − (P − Pf)))[fixed] (Bathe §4.4)
        G = m._T.G
        r = transpose(G) * (m.S * m.u .- (load_vector(m)))
        fixed = setdiff(1:m.nDOFs, m._freeDOFs)
        @test m.reactions[fixed] ≈ r[fixed] rtol = 1e-12 atol = 1e-9
        # A supported master, where Gᵀ is not the identity on the fixed rows: base (fixed)
        # tied to W 0.5 m away, column W–T 3 m; (1000, 0, −1000) N at T, (0, 0, −2000) N
        # at W. Hand statics about the base: R = (−1000, 0, 3000) N, M = (0, −4500, 0) N·m.
        base = Node([0.0, 0.0, 0.0], :fixed); W = Node([0.5, 0.0, 0.0], :free)
        T = Node([0.5, 0.0, 3.0], :free)
        ms = Model([base, W, T], Element[Element(W, T, _ML_SEC)],
                   AbstractLoad[NodeForce(T, [1000.0, 0.0, -1000.0]), NodeForce(W, [0.0, 0.0, -2000.0])])
        push!(ms.links, RigidLink(base, W))
        Asap._first_order_state!(ms, "test")
        @test base.reaction ≈ [-1000.0, 0.0, 3000.0, 0.0, -4500.0, 0.0] rtol = 1e-12 atol = 1e-9
        r0 = ms.S * ms.u .- (load_vector(ms))              # without Gᵀ: not the reaction
        @test maximum(abs, r0[base.globalID] .- base.reaction) > 1.0
    end

    # 0061 piece 5 (A-729): the interim refusal is gone; modal, buckling and P-Δ run through T
    # (their exactness against the Lagrange oracle: test_link_eigen.jl, test_link_stability.jl).
    @testset "modal, buckling and P-Δ read the links (piece 5)" begin
        m = _ml_model()
        for (name, use) in ["modal_analysis"       => () -> modal_analysis(m; n_modes = 2),
                            "solve_buckling!"      => () -> solve_buckling!(m; n = 2),
                            "critical_load_factor" => () -> critical_load_factor(m),
                            "is_stable"            => () -> is_stable(m),
                            "solve_pdelta!"        => () -> solve_pdelta!(m)]
            @testset "$name" begin
                @test (use(); true)
                # the state written is the linked one: tied slaves follow their master
                name == "modal_analysis" || @test m.u[m._T.dependent] ≈ (m._T.G * m.u)[m._T.dependent]
            end
        end
        # links that tie nothing are no links: the analysis runs
        free = ntuple(_ -> true, 6)
        m0 = _ml_model(; linkspec = ((2, 3, free),))
        @test m0._T === nothing
        @test modal_analysis(m0; n_modes = 2) isa Any
    end

    @testset "links are model containers" begin
        m = _ml_model()
        @test m.links isa Asap.ModelVector{RigidLink}
        @test_throws ErrorException (m.links = RigidLink[])           # const field
        @test m.links[1]._log === m._log                               # owned by the model
    end

    @testset "L4: validation names the link" begin
        z6 = ntuple(_ -> false, 6)
        # a node not in the model
        m = _ml_model(; linkspec = ())
        stray = Node([9.0, 9.0, 9.0], :free)
        push!(m.links, RigidLink(m.nodes[2], stray; id = :stray))
        @test_throws r"RigidLink 1 \(id :stray\).*not a node of this model" update!(m; values_only = true)
        @test_throws r"RigidLink 1 \(id :stray\)" process!(m)
        # a slave DOF tied twice
        @test_throws r"RigidLink 2 \(id :l54\).*already tied by RigidLink 1 \(id :l24\)" _ml_model(;
            linkspec = ((2, 4, z6), (5, 4, z6)))
        # a chained link: the master n3 is itself a tied slave
        @test_throws r"RigidLink 2 \(id :l34\).*chained links are not supported" _ml_model(;
            linkspec = ((2, 3, z6), (3, 4, z6)))
        # a tied slave DOF that is a support (Q4: refused; was a warning that dropped the tie)
        m = _ml_model(; linkspec = ())
        m.nodes[4].dof = Bool[true, true, false, true, true, true]       # uz of n4 a support
        push!(m.links, RigidLink(m.nodes[2], m.nodes[4]; id = :onsupport))
        @test_throws r"RigidLink 1 \(id :onsupport\).*uz \(global DOF \d+\) is a support" process!(m)
        @test !m._processed
        # releasing that DOF in the link is the fix
        m.links[1].release = (false, false, true, false, false, false)
        process!(m)
        @test m._T !== nothing && !(m.nodes[4].globalID[3] in m._T.dependent)
        # a validation failure in update! leaves the edit pending: readers refuse
        m.links[1].release = ntuple(_ -> false, 6)
        @test_throws r"is a support" update!(m; values_only = true)
        @test_throws ArgumentError factor_stiffness(m)
    end
end
