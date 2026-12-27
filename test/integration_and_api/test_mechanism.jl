# Register A-10 (mechanism detection) and A-13 (AsapAnalysisError), for the factor the
# engine calls: `factor_stiffness`, `refactor!`.
#
# Oracle for "names the right DOFs", independent of the factor: the null space of the
# dense free-DOF stiffness. (1) The number of named DOFs equals its dimension (one per
# independent mechanism). (2) Restraining exactly the named DOFs leaves a positive
# definite K (every mechanism is held by one of them).

using Asap: get_nodes   # internal (0067: not exported)
using LinearAlgebra, SparseArrays

const _MECH_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)   # m², Pa, Pa, m⁴, m⁴, m⁴

"""Three nodes on the x axis, two members: `:nosupport` (no support at all),
`:pinchain` (pinned ends, members released at both ends), `:onepin` (one pinned
support, fixed-fixed members: three rigid rotations about the pin), `:ok` (one end
fixed: a stable cantilever)."""
function _mech_model(case::Symbol)
    fa = case === :nosupport ? :free : case === :ok ? :fixed : :pinned
    a = Node([0.0, 0.0, 0.0], fa)
    b = Node([4.0, 0.0, 0.0], :free)
    c = Node([8.0, 0.0, 0.0], case === :pinchain ? :pinned : :free)
    rel = case === :pinchain ? :freefree : :fixedfixed
    els = Asap.FrameElement[Element(a, b, _MECH_SEC; release = rel),
                            Element(b, c, _MECH_SEC; release = rel)]
    m = Model([a, b, c], els, AbstractLoad[NodeForce(b, [0.0, 0.0, -1e3])])
    process!(m)
    return m
end

"""The error `f()` throws (or `nothing`)."""
_mech_err(f) = try f(); nothing catch e; e end

"""Null-space dimension of the dense free-DOF stiffness, by its eigenvalues (relative
1e-10 of the largest, the PIVOT_RTOL scale)."""
function _nullity(m)
    K = Symmetric(Matrix(m.S[m._freeDOFs, m._freeDOFs]))
    λ = eigvals(K)
    return count(<(1e-10 * maximum(λ)), λ)
end

"""K restricted to the free DOFs minus `named` is positive definite."""
function _held_by(m, named)
    keep = setdiff(m._freeDOFs, named)
    return isposdef(Symmetric(Matrix(m.S[keep, keep])))
end

@testset "A-10 mechanism detection, A-13 AsapAnalysisError" begin
    @testset "a stable model factors by Cholesky" begin
        m = _mech_model(:ok)
        f = factor_stiffness(m)
        @test issuccess(f._F)
    end

    @testset "$case names one DOF per mechanism, and they hold every one" for case in
            (:nosupport, :pinchain, :onepin)
        m = _mech_model(case)
        e = _mech_err(() -> factor_stiffness(m))
        @test e isa AsapAnalysisError && e.kind === :mechanism
        named = e.data.dofs
        @test length(named) == _nullity(m)          # oracle (1)
        @test _nullity(m) > 0
        @test _held_by(m, named)                    # oracle (2)
        # Restraining all but one named DOF still leaves a mechanism.
        @test !_held_by(m, named[2:end])
        # Each named DOF is reported with its node and direction.
        for (g, i, k) in zip(named, e.data.nodes, e.data.local_dofs)
            @test m.nodes[i].globalID[k] == g
        end
        msg = sprint(showerror, e)
        @test occursin("AsapAnalysisError (:mechanism)", msg)
        @test occursin("unrestrained DOF", msg)
    end
    # Hand count for :onepin: the pin holds translations only, so the two fixed-fixed
    # members turn rigidly about it: three rotations, nothing else.
    @test _mech_err(() -> factor_stiffness(_mech_model(:onepin))).data.dofs |> length == 3

    """Node c (translations x, y free) held by two released bars to fixed nodes along
    directions θ apart: K_c = k(n nᵀ + m mᵀ), whose second pivot is ~k θ². At θ = 1e-7
    that is ≈ 1e-14 k, far below PIVOT_RTOL of its diagonal, yet Cholesky succeeds."""
    function _vee(θ)
        c = Node([0.0, 0.0, 0.0], [true, true, false, false, false, false])
        a1 = Node([1.0, 1.0, 0.0], :fixed)
        a2 = Node([2cos(π / 4 + θ), 2sin(π / 4 + θ), 0.0], :fixed)
        els = Asap.FrameElement[Element(c, a1, _MECH_SEC; release = :freefree),
                                Element(c, a2, _MECH_SEC; release = :freefree)]
        m = Model([c, a1, a2], els, AbstractLoad[NodeForce(c, [1e3, 0.0, 0.0])])
        process!(m)
        return m
    end

    @testset "a near-singular K that Cholesky accepts is still a mechanism" begin
        m = _vee(1e-7)
        K = Symmetric(m.S[m._freeDOFs, m._freeDOFs])
        F = cholesky(K; check = false)
        @test issuccess(F)                          # the fixture reaches the pivot test
        @test !isempty(Asap._small_pivots(F, K))
        e = _mech_err(() -> factor_stiffness(m))
        @test e isa AsapAnalysisError && e.kind === :mechanism
        @test length(e.data.dofs) == 1 && e.data.nodes == [1]
    end

    @testset "refactor! of a model that became a mechanism throws" begin
        m = _mech_model(:ok)
        f = factor_stiffness(m)
        m.nodes[1].dof = [true, true, true, true, true, true]   # the support removed
        process!(m)
        e = _mech_err(() -> refactor!(f, m))
        @test e isa AsapAnalysisError && e.kind === :mechanism
        @test length(e.data.dofs) == 6

        # Same sparsity pattern (the in-place numeric refactor): a node moved until the
        # two bars are within 1e-7 rad. Cholesky! succeeds; the pivot test must throw.
        m = _vee(0.5)
        f = factor_stiffness(m)
        nf = length(solve_dofs(f))                         # sized while the factor is usable
        θ = 1e-7
        m.nodes[3].position = (2cos(π / 4 + θ), 2sin(π / 4 + θ), 0.0)
        update!(m)
        e = _mech_err(() -> refactor!(f, m))
        @test e isa AsapAnalysisError && e.kind === :mechanism
        @test e.data.nodes == [1]
        # The in-place refactor overwrote the factor with the mechanism's numbers: a
        # caller that catches the throw must not solve on it (critic, 7 Dec 2026).
        @test_throws ArgumentError solve(f, ones(nf, 1))
        # Moved back, the next refactor! starts afresh and solves the stable model.
        m.nodes[3].position = (2cos(π / 4 + 0.5), 2sin(π / 4 + 0.5), 0.0)
        update!(m)
        refactor!(f, m)
        g = factor_stiffness(m)
        F = load_matrix(m, f, [m.loads])
        @test solve(f, F) ≈ solve(g, F) rtol = 1e-12
    end

    @testset "a negative stiffness is :indefinite, not a mechanism" begin
        m = _mech_model(:ok)
        add_springs!(m, [Spring(m.nodes[3]; kx = -1e12)])
        e = _mech_err(() -> factor_stiffness(m))
        @test e isa AsapAnalysisError && e.kind === :indefinite
    end

    # Register A-80b: with a geometric stiffness the factor is Cholesky only, and a
    # S + K_G that is not positive definite to PIVOT_RTOL throws :indefinite. Oracle,
    # independent of the factor: K_G = −t·S makes S + K_G = (1 − t)·S, positive definite
    # exactly when t < 1 (zero at t = 1, negative definite above).
    @testset "with a geometric stiffness: Cholesky only, not positive definite throws" begin
        m = _mech_model(:ok)
        kg(t) = -t * m.S
        F = load_matrix(m, factor_stiffness(m), [m.loads])
        f = factor_stiffness(m; geometric_stiffness = kg(0.5))
        @test solve(f, F) ≈ 2 * solve(factor_stiffness(m), F) rtol = 1e-12
        for t in (1.5, 1.0)
            e = _mech_err(() -> factor_stiffness(m; geometric_stiffness = kg(t)))
            @test e isa AsapAnalysisError && e.kind === :indefinite
            @test occursin("S + K_G", e.message)
        end
        # refactor! in place on the stored analysis throws too, and the next refactor!
        # factors afresh and equals a fresh factor.
        e = _mech_err(() -> refactor!(f, m; geometric_stiffness = kg(1.5)))
        @test e isa AsapAnalysisError && e.kind === :indefinite
        refactor!(f, m; geometric_stiffness = kg(0.25))
        @test solve(f, F) == solve(factor_stiffness(m; geometric_stiffness = kg(0.25)), F)

        # The pivot threshold applies with K_G. Deflate S's smallest free-DOF eigenvalue λ
        # to ε·λ: S − (1 − ε)λ φφᵀ (φ its unit eigenvector), near-singular in one mode.
        # Cholesky succeeds at ε = 1e-11 (checked), so only PIVOT_RTOL refuses it (smallest
        # d²/K_pp 1.7e-12, measured); at ε = 1e-6 it is 1.7e-7 and the factor is accepted.
        fr = m._freeDOFs
        ev = eigen(Symmetric(Matrix(m.S[fr, fr])))
        λ, φ = ev.values[1], ev.vectors[:, 1]
        function kgd(ε)
            Kg = zeros(m.nDOFs, m.nDOFs)
            Kg[fr, fr] = -(1 - ε) * λ * (φ * φ')
            return sparse(Kg)
        end
        @test issuccess(cholesky(Symmetric((m.S + kgd(1e-11))[fr, fr]); check = false))
        e = _mech_err(() -> factor_stiffness(m; geometric_stiffness = kgd(1e-11)))
        @test e isa AsapAnalysisError && e.kind === :indefinite
        @test factor_stiffness(m; geometric_stiffness = kgd(1e-6)) isa Asap.StiffnessFactor
    end

    # A throw from a fresh factor (the K_G pattern changed) leaves the factor refused: a
    # K_G change does not bump the model's generation, so its old one would still match
    # and `solve` would return the previous K_G's displacements (critic, 12 Dec 2026).
    @testset "a refactor! with K_G that throws leaves the factor refused" begin
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([4.0, 0.0, 0.0], :free)
        c = Node([8.0, 0.0, 0.0], :free); d = Node([12.0, 0.0, 0.0], :free)
        m = Model([a, b, c, d], Asap.FrameElement[Element(a, b, _MECH_SEC), Element(b, c, _MECH_SEC),
                                                  Element(c, d, _MECH_SEC)],
                  AbstractLoad[NodeForce(d, [0.0, 0.0, -1e3])])
        process!(m)
        f = factor_stiffness(m; geometric_stiffness = -0.5 * m.S)
        F = load_matrix(m, f, [m.loads])
        i, j = b.globalID[1], d.globalID[1]         # b and d share no element: a new entry
        kg2 = -1.5 * m.S + sparse([i, j], [j, i], [1.0, 1.0], m.nDOFs, m.nDOFs)
        e = _mech_err(() -> refactor!(f, m; geometric_stiffness = kg2))
        @test e isa AsapAnalysisError && e.kind === :indefinite
        @test_throws ArgumentError solve(f, F)
    end

    @testset "with a zero geometric stiffness: the same Cholesky factor (A-82)" begin
        m = _mech_model(:ok)
        f = factor_stiffness(m; geometric_stiffness = spzeros(m.nDOFs, m.nDOFs))
        F = load_vector(m)[m._freeDOFs]
        @test solve(f, F) ≈ solve(factor_stiffness(m), F) rtol = 1e-12   # stored zeros only reorder
    end

    # Element and mesher defects the strict test catches. Before A-10 each solved by the
    # LU fallback to a result that broke equilibrium. When a defect is fixed, its
    # testset fails here and moves to a passing fixture.
    @testset "a lone ShellTri3 hung from one node is refused at process! (A-41(c) fixed by A-44)" begin
        # A-41(c): the pre-A-44 element had an exact seventh zero mode here (nullity 1,
        # A-10 refused it). MITC3+ (A-44) holds that twist only by an O(d²) stiffness,
        # a near-mechanism A-10's pivot test does not see (design note
        # docs/mitc3plus_plan.md §1.1), so the single-node check refuses the model at
        # process! (§9.2), naming the triangle.
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :free)
        n3 = Node([4.0, 2.0, 0.0], :free);  n4 = Node([6.0, 1.0, 0.0], :free)
        beam = Element(n1, n2, Section(; A = 0.02, E = 200e9, G = 80e9, Iz = 5e-4, Iy = 5e-4, J = 1e-3, ρ = 7850.0))
        m = Model([n1, n2, n3, n4], [beam], [ShellTri3((n2, n3, n4), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 0.0))],
                  AbstractLoad[NodeForce(n4, [0.0, 0.0, -1e4])])
        e = _mech_err(() -> process!(m))
        @test e isa ArgumentError
        @test occursin("shell element 1 (id :shell; nodes 2 (:node), 3 (:node), 4 (:node))", e.msg)
    end

    @testset "A 6 m × 4 m plate at 0.3 m has no zero-area triangle (Register A-43(a): the sliver was a generated edge point rounded off the edge, fixed in the mesher; found on the deleted VaultShell, which used the same 2-D mesher)" begin
        c = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0))]
        shells = Shell(c, ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 2400.0);
                       target_edge_length = 0.3, edge_support_type = :pinned)
        @test minimum(s.area for s in shells) > 1e-3
        m = Model(get_nodes(shells), shells, [AreaLoad(shells, 5000.0; direction = (0.0, 0.0, -1.0))])
        Asap._first_order_state!(m, "test")
        @test sum(n.reaction[3] for n in m.nodes) ≈ 5000.0 * sum(s.area for s in shells) rtol = 1e-9
    end

    @testset "AsapAnalysisError refuses an unknown kind" begin
        @test_throws ArgumentError AsapAnalysisError(:oops, "x", (;))
    end
end
