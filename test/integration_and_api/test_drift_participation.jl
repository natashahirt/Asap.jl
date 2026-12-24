using Asap
using Asap: BatchedDriftParticipation, drift_participation, linear_response   # internal (0067: not exported)
using Test
using Unitful
using LinearAlgebra: dot, norm

# Virtual-work drift participation: δ at a free DOF decomposes into per-element
# coefficients c_e = u_vᵀ K_e u_r, with Σ c_e == δ (Maxwell–Betti). These tests
# check (1) the exact decomposition identity, (2) absolute magnitudes against
# hand calculations (axial PL/EA, cantilever PL³/3EI), (3) a portal-frame sway
# where the columns dominate participation, and (4) that the virtual solve
# reuses the factor it is given (no extra factorization). Since 0067 D14 the consumers
# take a factor (`drift_participation(model, f, u, v|V)`, `linear_response(model, f, p)`);
# the model-only forms (integer DOF, node and direction, two DOFs) went with the writer,
# so the tests build the unit virtual loads themselves.

_dp_unit(model, i) = (v = zeros(model.nDOFs); v[i] = 1.0; v)
_dp(model, v) = drift_participation(model, factor_stiffness(model), model.u, v)
_dp(model, i::Integer) = _dp(model, _dp_unit(model, i))
_dp(model, i::Integer, j::Integer) = _dp(model, _dp_unit(model, i) .- _dp_unit(model, j))
_lr(model, p) = linear_response(model, factor_stiffness(model), p)

@testset "drift participation" begin

    @testset "axial bar: single-element participation equals PL/EA" begin
        L = 2.0
        A = 1.0e-2
        E = 200.0e9
        P = 1000.0
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [L * 1.0u"m", 0.0u"m", 0.0u"m"]), :xfree)
        sec = Section(; A = A, E = E, G = 80.0e9,
                      Iz = 1.0e-5, Iy = 1.0e-5, J = 1.0e-6, ρ = 7850.0)
        el = Element(n1, n2, sec)
        model = Model([n1, n2], [el],
                           [NodeForce(n2, ustrip.(u"N", [P * 1.0u"N", 0.0u"N", 0.0u"N"]))])
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)

        dof = n2.globalID[1]
        dp = _dp(model, dof)

        δ_exact = P * L / (E * A)                 # PL/EA
        @test dp.δ ≈ δ_exact rtol = 1e-9
        @test length(dp.c) == 1
        @test dp.c[1] ≈ δ_exact rtol = 1e-9       # the one element carries all of δ
        @test abs(dp.nonframe) < 1e-12 * max(1.0, abs(dp.δ))
    end

    @testset "cantilever: Σ c == δ and δ ≈ PL³/3EI" begin
        # Slender cantilever along X, transverse tip load in Z, split into
        # several elements so the decomposition is non-trivial. Equal Iz = Iy
        # makes the bending inertia unambiguous; slenderness makes shear < 1%.
        Ltot = 10.0
        nseg = 5
        I = 1.0e-5
        A = 1.0e-2
        E = 200.0e9
        P = 500.0
        sec = Section(; A = A, E = E, G = 80.0e9,
                      Iz = I, Iy = I, J = 1.0e-6, ρ = 7850.0)
        nodes = [Node(ustrip.(u"m", [x * 1.0u"m", 0.0u"m", 0.0u"m"]),
                      x == 0.0 ? :fixed : :free)
                 for x in range(0.0, Ltot; length = nseg + 1)]
        els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:nseg]
        tip = nodes[end]
        model = Model(nodes, els,
                           [NodeForce(tip, ustrip.(u"N", [0.0u"N", 0.0u"N", -P * 1.0u"N"]))])
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)

        dof = tip.globalID[3]                      # local Z translation at the tip
        dp = _dp(model, dof)

        # (1) Exact decomposition: Σ c_e == δ == model.u[dof], no non-frame share.
        @test sum(dp.c) ≈ dp.δ rtol = 1e-9
        @test dp.δ ≈ model.u[dof] rtol = 1e-12
        @test abs(dp.nonframe) < 1e-8 * max(1.0, abs(dp.δ))
        @test length(dp.c) == nseg

        # (2) Magnitude against Euler–Bernoulli PL³/3EI (slender ⇒ shear < ~1%).
        δ_beam = -P * Ltot^3 / (3 * E * I)         # negative: load is −Z
        @test dp.δ ≈ δ_beam rtol = 2e-2
        # Every segment participates with the same sign as the drift.
        @test all(c -> c * dp.δ ≥ -1e-9, dp.c)
    end

    @testset "portal frame sway: columns dominate participation" begin
        H = 3.0
        W = 4.0
        E = 200.0e9
        P = 10_000.0
        col = Section(; A = 1.0e-2, E = E, G = 80.0e9,
                      Iz = 8.0e-5, Iy = 8.0e-5, J = 1.0e-6, ρ = 7850.0)
        beam = Section(; A = 1.2e-2, E = E, G = 80.0e9,
                       Iz = 1.5e-4, Iy = 1.5e-4, J = 1.0e-6, ρ = 7850.0)
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)     # base, column 1
        n2 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H * 1.0u"m"]), :free)  # top, column 1
        n3 = Node(ustrip.(u"m", [W * 1.0u"m", 0.0u"m", H * 1.0u"m"]), :free)
        n4 = Node(ustrip.(u"m", [W * 1.0u"m", 0.0u"m", 0.0u"m"]), :fixed) # base, column 2
        c1 = Element(n1, n2, col)                          # columns bend in X–Z
        c2 = Element(n4, n3, col)
        gb = Element(n2, n3, beam)                         # girder
        model = Model([n1, n2, n3, n4], [c1, c2, gb],
                           [NodeForce(n2, ustrip.(u"N", [P * 1.0u"N", 0.0u"N", 0.0u"N"]))])
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)

        dof = n2.globalID[1]                                # X sway at the loaded top
        dp = _dp(model, dof)

        @test dp.δ > 0
        @test sum(dp.c) ≈ dp.δ rtol = 1e-9
        @test abs(dp.nonframe) < 1e-8 * max(1.0, abs(dp.δ))

        # Columns (ids 1,2) carry far more drift participation than the girder (3).
        cbyid = Dict(zip(dp.element_ids, dp.c))
        col_share = cbyid[c1.elementID] + cbyid[c2.elementID]
        @test col_share > 0.5 * dp.δ
    end

    @testset "virtual solve reuses the cached factorization" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [3.0u"m", 0.0u"m", 0.0u"m"]), :free)
        sec = Section(; A = 1.0e-2, E = 200.0e9, G = 80.0e9,
                      Iz = 5.0e-5, Iy = 5.0e-5, J = 1.0e-6, ρ = 7850.0)
        el = Element(n1, n2, sec)
        model = Model([n1, n2], [el],
                           [NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))])
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)

        # No factorization or refactorization of the factor given (`factor_events`).
        f = factor_stiffness(model)
        kinds, (dp, dp2) = factor_events(() -> f) do
            (drift_participation(model, f, model.u, _dp_unit(model, n2.globalID[3])),
             drift_participation(model, f, model.u, _dp_unit(model, n2.globalID[1])))   # a second virtual solve
        end
        @test isempty(kinds)                                # no refactorization
        @test sum(dp.c) ≈ dp.δ rtol = 1e-9
        @test sum(dp2.c) ≈ dp2.δ rtol = 1e-9
    end

    # Shared 2-story cantilever column (two stacked elements) for the
    # differential- and batched-virtual-load tests.
    function _two_story_column()
        h = 3.0; E = 200.0e9; I = 8.0e-5; A = 1.0e-2
        sec = Section(; A = A, E = E, G = 80.0e9,
                      Iz = I, Iy = I, J = 1.0e-6, ρ = 7850.0)
        base = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        mid  = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", h * 1.0u"m"]), :free)
        top  = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 2h * 1.0u"m"]), :free)
        e1 = Element(base, mid, sec); e2 = Element(mid, top, sec)
        model = Model([base, mid, top], [e1, e2],
            [NodeForce(mid, ustrip.(u"N", [5.0e3u"N", 0.0u"N", 0.0u"N"])),
             NodeForce(top, ustrip.(u"N", [5.0e3u"N", 0.0u"N", 0.0u"N"]))])
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        return model, mid, top
    end

    @testset "inter-story drift: differential DOF decomposes exactly" begin
        model, mid, top = _two_story_column()
        dtop = top.globalID[1]; dmid = mid.globalID[1]
        # Virtual load +1 at the upper floor, −1 at the lower ⇒ the 2nd-story drift.
        dp = _dp(model, dtop, dmid)
        @test dp.δ ≈ model.u[dtop] - model.u[dmid] rtol = 1e-9
        @test sum(dp.c) ≈ dp.δ rtol = 1e-9
        @test abs(dp.nonframe) < 1e-8 * max(1.0, abs(dp.δ))
        # The arbitrary-vector form agrees with the differential overload.
        v = zeros(model.nDOFs); v[dtop] = 1.0; v[dmid] = -1.0
        @test _dp(model, v).c ≈ dp.c rtol = 1e-12
    end

    @testset "batched virtual loads match single solves" begin
        model, mid, top = _two_story_column()
        dtop = top.globalID[1]; dmid = mid.globalID[1]
        V = zeros(model.nDOFs, 2)
        V[dtop, 1] = 1.0            # absolute drift at the top
        V[dtop, 2] = 1.0; V[dmid, 2] = -1.0   # 2nd-story inter-story drift
        bdp = _dp(model, V)
        @test bdp isa BatchedDriftParticipation
        d1 = _dp(model, dtop)
        d2 = _dp(model, dtop, dmid)
        @test bdp.c[:, 1] ≈ d1.c rtol = 1e-10
        @test bdp.c[:, 2] ≈ d2.c rtol = 1e-10
        @test bdp.δ[1] ≈ d1.δ rtol = 1e-12
        @test bdp.δ[2] ≈ d2.δ rtol = 1e-12
        @test bdp.element_ids == d1.element_ids
    end

    @testset "rigid diaphragm: participation through the reduced factor" begin
        # Two columns tied to a diaphragm master (the rigid-link reduced solve).
        # The master's X DOF is the story drift; the virtual load must be solved
        # on the SAME reduced system, not the unreduced factor.
        h = 4.0; E = 200.0e9; I = 8.0e-5; A = 1.0e-2; b = 1.5
        sec = Section(; A = A, E = E, G = 80.0e9,
                      Iz = I, Iy = I, J = 1.0e-6, ρ = 7850.0)
        base1 = Node(ustrip.(u"m", [0.0u"m",  b * 1.0u"m", 0.0u"m"]), :fixed)
        base2 = Node(ustrip.(u"m", [0.0u"m", -b * 1.0u"m", 0.0u"m"]), :fixed)
        top1  = Node(ustrip.(u"m", [0.0u"m",  b * 1.0u"m", h * 1.0u"m"]), :free)
        top2  = Node(ustrip.(u"m", [0.0u"m", -b * 1.0u"m", h * 1.0u"m"]), :free)
        master = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", h * 1.0u"m"]), :free)
        c1 = Element(base1, top1, sec); c2 = Element(base2, top2, sec)
        model = Model([base1, base2, top1, top2, master], [c1, c2],
            [NodeForce(master, ustrip.(u"N", [1.0e4u"N", 0.0u"N", 0.0u"N"]))])
        append!(model.links, [RigidLink(master, top1), RigidLink(master, top2)])
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)

        md = master.globalID[1]
        dp = _dp(model, md)
        @test dp.δ ≈ model.u[md] rtol = 1e-9
        # The links store no strain energy ⇒ the two columns carry all of δ.
        @test sum(dp.c) ≈ dp.δ rtol = 1e-6
        @test abs(dp.nonframe) < 1e-6 * max(1.0, abs(dp.δ))
        @test length(dp.c) == 2
        @test dp.c[1] ≈ dp.c[2] rtol = 1e-6         # symmetric columns participate equally
        @test all(c -> c > 0, dp.c)

        # linear_response on the reduced system reproduces the real displacement.
        @test _lr(model, model._P .- model._Pf) ≈ model.u rtol = 1e-7
    end

    @testset "linear_response reproduces the real displacement" begin
        model, _, _ = _two_story_column()
        @test _lr(model, model._P .- model._Pf) ≈ model.u rtol = 1e-9
        @test_throws DimensionMismatch _lr(model, zeros(model.nDOFs + 1))
    end

    @testset "linear_response predicts a resize to first order" begin
        # Two identical 2-story columns differing only in element 1's inertia.
        mk(I1) = begin
            h = 3.0; E = 200.0e9; I = 8.0e-5; A = 1.0e-2
            s(Iz) = Section(; A = A, E = E, G = 80.0e9,
                            Iz = Iz, Iy = Iz, J = 1.0e-6, ρ = 7850.0)
            base = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            mid  = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", h * 1.0u"m"]), :free)
            top  = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 2h * 1.0u"m"]), :free)
            e1 = Element(base, mid, s(I1)); e2 = Element(mid, top, s(I))
            m = Model([base, mid, top], [e1, e2],
                [NodeForce(mid, ustrip.(u"N", [5.0e3u"N", 0.0u"N", 0.0u"N"])),
                 NodeForce(top, ustrip.(u"N", [5.0e3u"N", 0.0u"N", 0.0u"N"]))])
            Asap._first_order_state!(m, "test"); assert_equilibrium(m); m
        end
        I0 = 8.0e-5; ε = 1.0e-3
        m0 = mk(I0); m1 = mk(I0 * (1 + ε))                  # exact perturbed solve
        ΔK = m1.frame_elements[1].K - m0.frame_elements[1].K            # exact element stiffness delta
        g = m0.frame_elements[1].globalID
        f = zeros(m0.nDOFs); f[g] .-= ΔK * m0.u[g]          # perturbation load −ΔK u
        Δu = _lr(m0, f)                          # first-order prediction
        exact = m1.u .- m0.u
        # The first-order error (O(ε²)) is a small fraction of the step (O(ε)).
        @test norm(exact) > 0
        @test norm((m0.u .+ Δu) .- m1.u) < 1.0e-2 * norm(exact)
    end
end
