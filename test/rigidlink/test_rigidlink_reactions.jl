#=
Support reactions when a support is a rigid-link master (register A-40)
=======================================================================

A rigid link carries force between its master and slave. With the link solved
by master/slave reduction, `u = G u_r`, the full-space residual `S u − F` at a
tied slave DOF is the link force, not zero. Equilibrium of the constrained
system is `S u − F = r + Cᵀλ` with `C G = 0`, so premultiplying by `Gᵀ`
removes the constraint force and the support reaction is

    r[d] = (Gᵀ (S u − F))[d]   at every restrained DOF d

(Bathe, "Finite Element Procedures" §4.4). Without links `G = I`.

Every expected value here comes from hand statics or from the load
definitions, never from `S` or `F`.
=#

using Test
using Asap
using LinearAlgebra

# Moment about `o` of a force `f` acting at `p`.
_mom(p, f, o) = cross(collect(p .- o), collect(f))

# Σ reactions + Σ loads, forces and moments about the origin. `loads` is a list of
# (point, force, moment) triples written from the load definitions.
function _global_residual(model, loads)
    F = zeros(3); M = zeros(3)
    for n in model.nodes
        r = model.reactions[n.globalID]
        F .+= r[1:3]
        M .+= _mom(n.position, r[1:3], zeros(3)) .+ r[4:6]
    end
    for (p, f, m) in loads
        F .+= f
        M .+= _mom(p, f, zeros(3)) .+ m
    end
    return F, M
end

@testset "RigidLink support reactions (A-40)" begin
    A = 0.01; E = 200e9; Gm = 77e9; Iv = 1e-5; J = 2e-5
    sec = Section(A, E, Gm, Iv, Iv, J)

    # -------------------------------------------------------------------------
    # (1) Fixed base is the master of a link to W, 0.5 m away; column W→T 3 m;
    # load (1000, 0, −1000) N at T. Statics of the whole structure about the
    # base: R = −F = (−1000, 0, 1000); M = −r×F with r = (0.5, 0, 3):
    # r×F = (0, 3·1000 − 0.5·(−1000), 0) = (0, 3500, 0), so M = (0, −3500, 0).
    # -------------------------------------------------------------------------
    @testset "Supported master: hand statics" begin
        P = 1000.0; e = 0.5; L = 3.0
        base = Node([0.0, 0.0, 0.0], :fixed)
        W    = Node([e, 0.0, 0.0], :free)
        T    = Node([e, 0.0, L], :free)
        f = [P, 0.0, -P]
        model = FrameModel([base, W, T], [Element(W, T, sec)], [NodeForce(T, f)])
        links = [RigidLink(base, W)]
        solve!(model, links)

        expected = [-P, 0.0, P, 0.0, -(L * P + e * P), 0.0]   # (−1000, 0, 1000, 0, −3500, 0)
        @test isapprox(model.reactions[base.globalID], expected; rtol = 1e-10, atol = 1e-8)
        @test isapprox(base.reaction, expected; rtol = 1e-10, atol = 1e-8)

        Fr, Mr = _global_residual(model, [(T.position, f, zeros(3))])
        @test norm(Fr) < 1e-8 * P
        @test norm(Mr) < 1e-8 * P * L

        # The non-mutating form gives the same rows for an outside displacement.
        R = Asap.reactions(model, model.u, Asap.create_F(model, model.loads); links = links)
        @test isapprox(R, model.reactions; rtol = 1e-12, atol = 1e-9)
        @test_throws DimensionMismatch Asap.reactions(model, model.u[1:end-1],
                                                      Asap.create_F(model, model.loads); links = links)
    end

    # -------------------------------------------------------------------------
    # (2) Released link at a supported master. A fixed at the origin; W at
    # (e, 0, 0) tied to A with θy released (a pin about y). Beam W–M–T along x,
    # spans a, a; T is a roller (u_z held only). Loads at M: (0, Q, −P).
    #   x–z plane: W is a pin, T a roller → simple span, each end takes P/2.
    #   x–y plane: W is clamped (θz tied), T free → cantilever, W takes −Q.
    # Reaction at A from the free body {A, link, W, beam} with R_T = (0,0,P/2):
    #   F_A = (0, −Q, P − P/2) = (0, −Q, P/2)
    #   M_A = −[(e+a, 0, 0) × (0, Q, −P) + (e+2a, 0, 0) × (0, 0, P/2)]
    #       = −(0, (e+a)P − (e+2a)P/2, (e+a)Q) = (0, −eP/2, −(e+a)Q).
    # A rigid link (no release) clamps W about y and gives a different A moment.
    # -------------------------------------------------------------------------
    @testset "Released link at a supported master" begin
        e = 0.4; a = 2.0; P = 3000.0; Q = 500.0
        function build(release)
            Anode = Node([0.0, 0.0, 0.0], :fixed)
            W = Node([e, 0.0, 0.0], :free)
            Mn = Node([e + a, 0.0, 0.0], :free)
            T = Node([e + 2a, 0.0, 0.0], [true, true, false, true, true, true])
            model = FrameModel([Anode, W, Mn, T], [Element(W, Mn, sec), Element(Mn, T, sec)],
                               [NodeForce(Mn, [0.0, Q, -P])])
            links = [RigidLink(Anode, W; release = release)]
            solve!(model, links)
            return model, Anode, Mn, T
        end
        model, Anode, Mn, T = build((false, false, false, false, true, false))
        expected = [0.0, -Q, P / 2, 0.0, -e * P / 2, -(e + a) * Q]
        @test isapprox(model.reactions[Anode.globalID], expected; rtol = 1e-9, atol = 1e-6)
        @test isapprox(model.reactions[T.globalID[3]], P / 2; rtol = 1e-9)
        Fr, Mr = _global_residual(model, [(Mn.position, [0.0, Q, -P], zeros(3))])
        @test norm(Fr) < 1e-8 * P
        @test norm(Mr) < 1e-8 * P * (e + 2a)

        # Tied θy: W clamped, so the beam is a propped cantilever in x–z and the
        # A moment about y changes; equilibrium still holds.
        m_r, A_r, Mn_r, _ = build((false, false, false, false, false, false))
        @test !isapprox(m_r.reactions[A_r.globalID[5]], expected[5]; rtol = 1e-3)
        Fr, Mr = _global_residual(m_r, [(Mn_r.position, [0.0, Q, -P], zeros(3))])
        @test norm(Fr) < 1e-8 * P
        @test norm(Mr) < 1e-8 * P * (e + 2a)
    end

    # -------------------------------------------------------------------------
    # (3) Master not supported: the link sits at the column top. Reactions are
    # unchanged by the fix (G is the identity on every support row) and match
    # statics: R = (0, 0, P), M_y = −e·P (moment of −P at x = e).
    # -------------------------------------------------------------------------
    @testset "Unsupported master: unchanged" begin
        P = 20_000.0; e = 0.5; h = 4.0
        base = Node([0.0, 0.0, 0.0], :fixed)
        C = Node([0.0, 0.0, h], :free)
        W = Node([e, 0.0, h], :free)
        model = FrameModel([base, C, W], [Element(base, C, sec)], [NodeForce(W, [0.0, 0.0, -P])])
        links = [RigidLink(C, W)]
        solve!(model, links)
        @test isapprox(model.reactions[base.globalID], [0.0, 0.0, P, 0.0, -e * P, 0.0];
                       rtol = 1e-9, atol = 1e-6)
        # Bit-identical to the unreduced formula on a support row G does not touch.
        d = base.globalID
        @test model.reactions[d] == (model.S * model.u .- model.P .+ model.Pf)[d]
    end

    # -------------------------------------------------------------------------
    # (4) Two supported masters, loads on a slave, on a supported master and a
    # line load (fixed-end forces). Indeterminate, so checked two ways:
    #   global equilibrium about the origin from the load definitions, and
    #   the free body of each rigid body {master, link, slave}: the support
    #   force equals what the column end applies to the slave, moved to the
    #   master, minus the loads on the body.
    # -------------------------------------------------------------------------
    @testset "Two supported masters, slave and support loads, line load" begin
        h = 3.0; span = 5.0; w = 2000.0
        A1 = Node([0.0, 0.0, 0.0], :fixed)
        A2 = Node([span, 0.0, 0.0], :fixed)
        W1 = Node([0.5, 0.2, 0.0], :free)
        W2 = Node([span - 0.3, -0.4, 0.1], :free)
        T1 = Node([0.5, 0.2, h], :free)
        T2 = Node([span - 0.3, -0.4, h + 0.1], :free)
        c1 = Element(W1, T1, sec); c2 = Element(W2, T2, sec); bm = Element(T1, T2, sec)
        fT1 = [4000.0, 1500.0, -8000.0]; mT2 = [0.0, 0.0, 2500.0]
        fW1 = [700.0, -300.0, -900.0]; fA2 = [100.0, 200.0, -5000.0]
        loads = [NodeForce(T1, fT1), NodeMoment(T2, mT2), NodeForce(W1, fW1),
                 NodeForce(A2, fA2), LineLoad(bm, [0.0, 0.0, -w])]
        model = FrameModel([A1, A2, W1, W2, T1, T2], [c1, c2, bm], loads)
        links = [RigidLink(A1, W1), RigidLink(A2, W2)]
        solve!(model, links)

        Lb = norm(T2.position .- T1.position)
        mid = collect((T1.position .+ T2.position) ./ 2)
        defs = [(T1.position, fT1, zeros(3)), (T2.position, zeros(3), mT2),
                (W1.position, fW1, zeros(3)), (A2.position, fA2, zeros(3)),
                (mid, [0.0, 0.0, -w * Lb], zeros(3))]
        Fr, Mr = _global_residual(model, defs)
        scale = norm(fT1) + w * Lb
        @test norm(Fr) < 1e-9 * scale
        @test norm(Mr) < 1e-9 * scale * span

        # Free body of each rigid body. The column end force on the slave is
        # −(Kₑ uₑ)[1:6] in global axes (the start node of each column is the slave).
        for (Am, Ws, col, fW, fA) in ((A1, W1, c1, fW1, zeros(3)), (A2, W2, c2, zeros(3), fA2))
            fe = (col.K * model.u[col.globalID])[1:6]     # force the slave applies on the column
            on_body_F = -fe[1:3] .+ fW .+ fA
            on_body_M = -fe[4:6] .+ _mom(Ws.position, -fe[1:3] .+ fW, Am.position)
            R = model.reactions[Am.globalID]
            @test isapprox(R[1:3], -on_body_F; rtol = 1e-9, atol = 1e-6)
            @test isapprox(R[4:6], -on_body_M; rtol = 1e-9, atol = 1e-6)
        end
    end
end
