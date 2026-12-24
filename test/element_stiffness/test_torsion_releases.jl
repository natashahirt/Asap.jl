using Asap, Test, LinearAlgebra
using Asap: FixedFree, FreeFixed, get_elemental_loads   # internal (0067: not exported)

# Register A-52(g): `:freefixed_torsion` / `:fixedfree_torsion`, one end released in bending
# (as `:freefixed` / `:fixedfree`) with St. Venant torsion GJ/L kept member-wide (as `:joist`
# keeps it). Plain SI throughout: m, N, Pa, N·m, rad. Oracles:
#   - local K entrywise against `:freefixed` / `:fixedfree` (all entries but the torsion
#     block at local DOFs 4 and 10, which is ±GJ/L, equal to `:joist`'s);
#   - fixed-end forces against `:freefixed` / `:fixedfree` (entries 4 and 10 kept fixed-fixed);
#   - hand statics of torsion springs in series on a skewed pin-ended beam split into four
#     children (the A-52(d) "Slanted beams" defect: the same model with `:freefixed` ends
#     is a twist mechanism);
#   - vertical loads through the centroid: zero torque, and the bending response of an
#     unskewed split beam with `:freefixed` / `:fixedfree` ends (rx fixed at its interior);
#   - the recovery map against the element-force recovery on the full solve, T included;
#   - geometric stiffness: no torsion terms, so buckling and P-Δ equal `:fixedfree`'s.

const _TR_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)   # m², Pa, Pa, m⁴, m⁴, m⁴, kg/m³
const _TR_AXIS = normalize([-0.371, 0.929, 0.0])                        # the A-52(d) skewed beam
const _TR_L = 8.0                                                        # m, four 2 m children

"""Pin-ended beam from the origin along `axis`, split into four children with releases
`rels`; supports fixed in all six DOFs (the children release them), interior nodes with
`interior` DOFs."""
function _tr_beam(axis, rels; interior = fill(true, 6))
    nodes = [Node(collect((k / 4 * _TR_L) .* axis), k in (0, 4) ? :fixed : copy(interior)) for k in 0:4]
    els = Element[Element(nodes[k], nodes[k + 1], _TR_SEC; release = rels[k]) for k in 1:4]
    return nodes, els
end

"""Internal forces of every element at stations `ξs` from the full solve
(`_internal_forces!` on `m.u`)."""
function _tr_forces(m, ξs)
    by_el = get_elemental_loads(m.loads, length(m.frame_elements))
    ws = Asap._frame_scratch()
    return map(enumerate(m.frame_elements)) do (t, el)
        Asap._internal_forces!(Asap._forces_out(length(ξs)), el, m.u[el.globalID], by_el[t],
                               ξs .* el.length, ws)
    end
end

@testset "One-end releases that keep torsion (A-52(g))" begin
    E, G, A, Iz, Iy, J = _TR_SEC.E, _TR_SEC.G, _TR_SEC.A, _TR_SEC.Iz, _TR_SEC.Iy, _TR_SEC.J
    ℓ = _TR_L / 4
    k = G * J / ℓ                      # St. Venant torsion stiffness of one child, N·m/rad

    @testset "symbols and types" begin
        @test Asap._ReleaseDict[:freefixed_torsion] === Asap.FreeFixedTorsion
        @test Asap._ReleaseDict[:fixedfree_torsion] === Asap.FixedFreeTorsion
        n1, n2 = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :free)
        @test Element(n1, n2, _TR_SEC; release = :freefixed_torsion) isa Element{Asap.FreeFixedTorsion}
        @test Element(n1, n2, _TR_SEC; release = :fixedfree_torsion) isa Element{Asap.FixedFreeTorsion}
    end

    @testset "local K: $(nameof(R)) = $(nameof(B)) except ±GJ/L at (4,4), (4,10), (10,4), (10,10)" for (R, B) in
            ((Asap.FreeFixedTorsion, FreeFixed), (Asap.FixedFreeTorsion, FixedFree))
        for L in (0.3, 2.0, 7.5)
            Kr = Asap._frame_local_K(R, L, E, G, A, Iz, Iy, J, Inf, Inf)
            Kb = Asap._frame_local_K(B, L, E, G, A, Iz, Iy, J, Inf, Inf)
            Kj = Asap._frame_local_K(Asap.Joist, L, E, G, A, Iz, Iy, J, Inf, Inf)
            tors = ((4, 4), (4, 10), (10, 4), (10, 10))
            @test all(Kr[i, j] == Kb[i, j] for i in 1:12, j in 1:12 if (i, j) ∉ tors)
            @test all(Kb[i, j] == 0.0 for (i, j) in tors)
            @test Kr[4, 4] ≈ G * J / L rtol = 1e-14
            @test Kr[10, 10] == Kr[4, 4] && Kr[4, 10] == Kr[10, 4] == -Kr[4, 4]
            @test all(Kr[i, j] == Kj[i, j] for (i, j) in tors)
            @test Kr == Kr'
            # Rank: the base's rank plus the one torsion mode.
            @test rank(Kr) == rank(Kb) + 1
        end
    end

    @testset "fixed-end forces: $(nameof(R)) = $(nameof(B)) except torsion kept fixed-fixed" for (R, B) in
            ((Asap.FreeFixedTorsion, FreeFixed), (Asap.FixedFreeTorsion, FixedFree))
        q = [1.0, -2.0, 3.5, 0.7, -1.3, 2.2, -0.4, 5.0, -6.0, 1.9, 0.8, -3.1]
        qr = Asap._q_release(R, q, 2.0, (0.0, 0.0), (0.0, 0.0))
        qb = Asap._q_release(B, q, 2.0, (0.0, 0.0), (0.0, 0.0))
        @test qr[[1:3; 5:9; 11:12]] == qb[[1:3; 5:9; 11:12]]
        @test (qr[4], qr[10]) == (q[4], q[10])
        @test qb[4] + qb[10] == q[4] + q[10] && (B === FreeFixed ? qb[4] : qb[10]) == 0
    end

    @testset "skewed split beam, torque at the middle node: springs in series ($first)" for first in (true, false)
        # The torsion-keeping child is the first (start at support N0) or the last (end at N4);
        # the other end child drops torsion. The torque T0 about the beam axis at N2 has one
        # path to ground: two children in series (stiffness k/2), the third carries nothing.
        rels = first ? [:freefixed_torsion, :fixedfixed, :fixedfixed, :fixedfree] :
                       [:freefixed, :fixedfixed, :fixedfixed, :fixedfree_torsion]
        nodes, els = _tr_beam(_TR_AXIS, rels)
        T0 = 1.5e3                                                  # N·m
        m = Model(nodes, els, AbstractLoad[NodeMoment(nodes[3], T0 .* _TR_AXIS)])
        Asap._first_order_state!(m, "test")
        θ = [dot(n.displacement[4:6], _TR_AXIS) for n in nodes]   # twist, rad
        θhand = first ? [0.0, T0 / k, 2T0 / k, 2T0 / k, 0.0] : [0.0, 2T0 / k, 2T0 / k, T0 / k, 0.0]
        @test θ ≈ θhand rtol = 1e-12
        # Rotation is pure twist; no translation.
        for n in nodes
            @test norm(n.displacement[4:6] .- dot(n.displacement[4:6], _TR_AXIS) .* _TR_AXIS) <= 1e-12 * θhand[3]
            @test norm(n.displacement[1:3]) <= 1e-12 * θhand[3] * _TR_L
        end
        # Member torques: GJ·Δθ/ℓ per child, T0 on the loaded path and 0 elsewhere.
        F = _tr_forces(m, [0.0, 0.5, 1.0])
        Thand = first ? [T0, T0, 0.0, 0.0] : [0.0, 0.0, -T0, -T0]
        for t in 1:4
            @test all(abs.(F[t].T .- Thand[t]) .<= 1e-10 * T0)
            keeps = first ? t <= 3 : t >= 2                         # children with GJ
            @test F[t].T[1] ≈ (keeps ? k * (θ[t + 1] - θ[t]) : 0.0) atol = 1e-10 * T0
        end
        # Reaction: the whole torque at the support of the torsion-keeping child.
        rs = first ? nodes[1] : nodes[5]
        ro = first ? nodes[5] : nodes[1]
        @test rs.reaction[4:6] ≈ -T0 .* _TR_AXIS rtol = 1e-12
        @test norm(ro.reaction) <= 1e-10 * T0
        @test (check_equilibrium(m); true)
    end

    @testset "the same beam with :freefixed / :fixedfree ends is a twist mechanism" begin
        nodes, els = _tr_beam(_TR_AXIS, [:freefixed, :fixedfixed, :fixedfixed, :fixedfree])
        m = Model(nodes, els, AbstractLoad[NodeForce(nodes[3], [0.0, 0.0, -1e4])])
        e = try Asap._first_order_state!(m, "test"); nothing catch err; err end
        @test e isa AsapAnalysisError && e.kind === :mechanism
    end

    @testset "vertical loads through the centroid: zero torque, bending as the unskewed :freefixed beam" begin
        loads(els, nodes) = AbstractLoad[[LineLoad(el, [0.0, 0.0, -4e3]) for el in els]...,
                                         NodeForce(nodes[3], [0.0, 0.0, -2e4]),
                                         PointLoad(els[1], 0.3, [0.0, 0.0, -5e3])]
        ns, es = _tr_beam(_TR_AXIS, [:freefixed_torsion, :fixedfixed, :fixedfixed, :fixedfree])
        m = Model(ns, es, loads(es, ns)); Asap._first_order_state!(m, "test")
        # Reference: along global x, rx fixed at the interior (axis-aligned twist DOF).
        nr, er = _tr_beam([1.0, 0.0, 0.0], [:freefixed, :fixedfixed, :fixedfixed, :fixedfree];
                          interior = [true, true, true, false, true, true])
        mr = Model(nr, er, loads(er, nr)); Asap._first_order_state!(mr, "test")
        uz = [n.displacement[3] for n in ns]
        uzr = [n.displacement[3] for n in nr]
        @test uz ≈ uzr rtol = 1e-10
        @test minimum(uz) < -1e-4
        ξs = [0.0, 0.25, 0.5, 0.75, 1.0]
        F, Fr = _tr_forces(m, ξs), _tr_forces(mr, ξs)
        Mmax = maximum(t -> maximum(abs, F[t].Mz) + maximum(abs, F[t].My), 1:4)
        # The local y axis is vertical in both, but points down on the skewed beam and up
        # on the reference (Asap's LCS rule), so the local quantities differ by its sign s.
        s = es[1].LCS[2][3] * er[1].LCS[2][3]
        @test abs(s) ≈ 1
        for t in 1:4
            @test maximum(abs, F[t].T) <= 1e-10 * Mmax           # the twist chain carries no torque
            for q in (:Vy, :Vz, :Mz, :My)
                @test maximum(abs.(getfield(F[t], q) .- s .* getfield(Fr[t], q))) <= 1e-9 * Mmax
            end
        end
        @test maximum(abs, [dot(n.displacement[4:6], _TR_AXIS) for n in ns]) <= 1e-12
    end

    @testset "recovery map equals the full-solve element recovery (T included), distributed torque" begin
        # Uniform distributed torque t on the torsion-keeping child: all of it goes to its
        # support (the chain beyond has no other path), T(x) = t(ℓ − x), θ₁ = θ₂ = θ₃ = (tℓ/2)/k.
        ns, es = _tr_beam(_TR_AXIS, [:freefixed_torsion, :fixedfixed, :fixedfixed, :fixedfree])
        t = 800.0                                                   # N·m/m
        p = 1e3                                                     # Pa, scales the moment profile
        mvec = Tuple((t / p) .* _TR_AXIS)
        lds = AbstractLoad[TributaryLoad(es[1], [0.0, 1.0], [0.0, 0.0], p; moment_positions = [0.0, 1.0],
                                         moments = [mvec, mvec]),
                           [LineLoad(el, [300.0, -200.0, -4e3]) for el in es]...,
                           PointLoad(es[1], 0.4, [0.0, 0.0, -6e3])]
        m = Model(ns, es, lds); Asap._first_order_state!(m, "test")
        ξs = [0.0, 0.25, 0.5, 1.0]
        rows = [RecoveryRow(q, e, 0, ξ) for e in 1:4 for ξ in ξs for q in (:P, :Vy, :Vz, :T, :Mz, :My)]
        f = factor_stiffness(m)
        rm = recovery_map(m, f, rows, [m.loads])
        U = solve(f, load_matrix(m, f, [m.loads]))
        D = demands!(zeros(length(rows), 1), rm, f, U)
        F = _tr_forces(m, ξs)
        ref = [getfield(F[r.target], r.quantity)[findfirst(==(r.ξ), ξs)] for r in rows]
        @test maximum(abs.(D[:, 1] .- ref)) <= 1e-12 * maximum(abs, ref)
        Ti = findall(r -> r.quantity === :T, rows)
        Thand = [r.target == 1 ? t * (ℓ - r.ξ * ℓ) : 0.0 for r in rows[Ti]]
        @test maximum(abs.(D[Ti, 1] .- Thand)) <= 1e-10 * t * ℓ
        θ = [dot(n.displacement[4:6], _TR_AXIS) for n in ns]
        @test θ ≈ [0.0, t * ℓ / 2 / k, t * ℓ / 2 / k, t * ℓ / 2 / k, 0.0] rtol = 1e-10
        @test ns[1].reaction[4:6] ⋅ _TR_AXIS ≈ -t * ℓ rtol = 1e-12
        @test (check_equilibrium(m); true)
    end

    @testset "geometric stiffness: no torsion terms, buckling and P-Δ as :fixedfree" begin
        for (R, B) in ((Asap.FreeFixedTorsion, FreeFixed), (Asap.FixedFreeTorsion, FixedFree))
            @test Asap.local_geometric_stiffness(R, 2.0, -3e5, (2e6, 1e6), (0.3, 0.2)) == Asap.local_geometric_stiffness(B, 2.0, -3e5, (2e6, 1e6), (0.3, 0.2))
        end
        # Fixed-base column, roller top (free in z only), split in two; top child released at
        # its top. Twist of the middle node is held by the fixed-fixed bottom child either way.
        function column(rel; H = 0.0)
            n0 = Node([0.0, 0.0, 0.0], :fixed)
            n1 = Node([0.0, 0.0, 2.0], :free)
            n2 = Node([0.0, 0.0, 4.0], [false, false, true, false, false, false])
            els = Element[Element(n0, n1, _TR_SEC), Element(n1, n2, _TR_SEC; release = rel)]
            lds = AbstractLoad[NodeForce(n2, [0.0, 0.0, -1e5])]
            H == 0 || push!(lds, NodeForce(n1, [H, 0.4H, 0.0]))
            return Model([n0, n1, n2], els, lds)
        end
        br = solve_buckling!(column(:fixedfree_torsion); n = 3)
        bb = solve_buckling!(column(:fixedfree); n = 3)
        @test br.load_factors ≈ bb.load_factors rtol = 1e-10
        @test br.load_factors[1] > 1
        mr, mb = column(:fixedfree_torsion; H = 2e3), column(:fixedfree; H = 2e3)
        solve_pdelta!(mr; tol = 1e-12, max_iter = 100); solve_pdelta!(mb; tol = 1e-12, max_iter = 100)
        @test mr.u ≈ mb.u rtol = 1e-10
    end
end
