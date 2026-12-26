# ShellTri3 on the MITC3+ kernel (register A-44 piece 2; design note
# docs/mitc3plus_plan.md §9.1 items deferred from piece 1, §9.2).
#
# Sources: [2014] Lee, Lee & Bathe, "The MITC3+ shell element and its performance",
# Computers and Structures 138 (2014) 12–23 (corpus `lee-lee-bathe-2014-mitc3plus`);
# [2004] Lee & Bathe, "Development of MITC isotropic triangular shell finite elements",
# Computers and Structures 82 (2004) 945–962 (corpus `lee-bathe-2004-mitc3`). Pages are
# PDF pages. Every window below was written before the run.

using Test
using Asap
using Asap: ShellInternalForces   # internal (0067: not exported)
using LinearAlgebra

# Element-frame triangles of the piece-1 tests (m).
const _P2_GENERAL = [0.0 0.0; 2.0 0.3; 0.7 1.6]
const _P2_FIG4A = [0.0 0.0; 1.0 0.0; 0.0 1.0]      # [2014] Fig. 4(a), L = 1 (PDF p. 3)
const _P2_OBTUSE = [0.0 0.0; 2.0 0.0; 1.6 0.4]

"""A processed ShellTri3 on the points `X` (rows, 3-D, m) in the given node order."""
function _p2_tri(X, order; t = 0.1, E = 3e10, ν = 0.2)
    nodes = [Asap.Node(X[i, :], :free) for i in 1:3]
    el = Asap.ShellTri3((nodes[order[1]], nodes[order[2]], nodes[order[3]]), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0))
    Asap.process!(el)
    return el
end

"""Global 18×18 K of `el` with rows and columns in the node order 1, 2, 3 of the points
(`order` is the element's node order)."""
function _p2_K_in_point_order(el, order)
    p = zeros(Int, 18)
    for (k, i) in enumerate(order)          # element node k is point i
        p[6(i - 1) .+ (1:6)] = 6(k - 1) .+ (1:6)
    end
    return el.K[p, p]
end

"""max |A − B|ᵢⱼ / √(Aᵢᵢ Aⱼⱼ): entrywise difference scaled by the diagonal (mixed units)."""
_p2_scaled_diff(A, B) = maximum(abs(A[i, j] - B[i, j]) / sqrt(A[i, i] * A[j, j])
                                for i in axes(A, 1), j in axes(A, 2))

"""Points of a 2-D triangle placed on a tilted plane (so the global frame is general)."""
function _p2_tilted(ec)
    R = [0.8 -0.36 0.48; 0.6 0.48 -0.64; 0.0 0.8 0.6]   # orthonormal
    return reduce(vcat, (R * [ec[i, 1], ec[i, 2], 0.0])' for i in 1:3) .+ [1.0 -2.0 0.5]
end

"""Orthonormal basis of the six rigid modes on the 18 local DOFs [u v w θx θy θz]×3."""
function _p2_rigid_basis(ec)
    R = zeros(18, 6)
    for i in 1:3
        x, y = ec[i, 1], ec[i, 2]
        o = 6(i - 1)
        R[o + 1, 1] = 1; R[o + 2, 2] = 1; R[o + 3, 3] = 1
        R[o + 3, 4] = y;  R[o + 4, 4] = 1                  # about x: w = y ω, θx = ω
        R[o + 3, 5] = -x; R[o + 5, 5] = 1                  # about y: w = −x ω, θy = ω
        R[o + 1, 6] = -y; R[o + 2, 6] = x; R[o + 6, 6] = 1 # about z: θz = ω (drilling)
    end
    return Matrix(qr(R).Q)[:, 1:6]
end

"""The steps of `_shell_local_K` (membrane, MITC3+ bending and shear, condensation,
drilling) with the tying distance `d` passed explicitly (test only, note Q12)."""
function _p2_local_K_d(el, d)
    ec, Ae, S = el._ecoords_e, el.area, el.section
    iszero(S.B) || throw(ArgumentError("test kernel: uncoupled sections only"))
    gradN = zeros(3, 2); Asap._compute_gradN_Ae!(gradN, ec)
    Bm = zeros(3, 18); Asap._Bmmat!(Bm, gradN)
    K20 = zeros(20, 20)
    Asap._add_btdb!(K20, Bm, Ae, Matrix(S.A), zeros(3, 18))
    Asap._add_mitc3plus_bending_shear!(K20, zeros(3, 18), zeros(3, 18), zeros(2, 20), zeros(2, 20),
        zeros(1, 20), gradN, ec, Ae, Matrix(S.D), Matrix(S.As), d)
    K = Asap._condense_bubble!(zeros(18, 18), K20)
    return Asap._add_equilibrated_drilling!(K, gradN, el.drilling_scale)
end

"""process! without the attachment check (the same steps), to eigen-analyse a model the
check refuses."""
function _p2_assemble_unchecked!(model)
    Asap.make_ids!(model)
    Asap.process_elements!(model)
    Asap.populate_DOF_indices!(model)
    Asap.populate_loads!(model)
    Asap.create_S!(model)
    return model
end

"""λmin of the free-DOF stiffness over λmax of the whole assembled stiffness `model.S`
(all DOFs, supports not applied), the same matrix for every fixture. (First written with
the free-DOF λmax, which on the three-pin fixture, rotations only, is a much smaller
scale.)"""
function _p2_lambda_ratio(model)
    λ = eigvals(Symmetric(Matrix(model.S[model._freeDOFs, model._freeDOFs])))
    return λ[1] / eigmax(Symmetric(Matrix(model.S)))
end

"""The ArgumentError `process!` throws, or `nothing`."""
_p2_process_error(model) = try
    process!(model); nothing
catch e
    e isa ArgumentError || rethrow()
    e
end

@testset "ShellTri3 on MITC3+ (A-44 piece 2)" begin

    @testset "Zero-energy modes with drilling: $name" for (name, ec) in
            (("general", _P2_GENERAL), ("Fig. 4(a)", _P2_FIG4A), ("obtuse", _P2_OBTUSE))
        # [2004] PDF p. 11: exactly six zero eigenvalues, the rigid modes. Condensed
        # 18×18 local K with the drilling penalty (note §9.1). Zero: |λ| ≤ 1e-12·λmax
        # (note §9 preamble). The form is that of the piece-1 test ("Zero-energy modes",
        # test_mitc3plus_kernels.jl): at the production d the twist sits at
        # λ₇/λmax ≈ 1e-9…1e-8, so the eigenvectors of the near-null cluster are fixed only
        # to about ε/(λ₇/λmax) and their projection on the rigid modes cannot meet 1e-10
        # (measured 1.9e-9 to 1.6e-8 here, while the rigid basis lies in the span of the
        # 7 lowest eigenvectors to 2e-13). So: at the production d, exactly 6 zero
        # eigenvalues and ‖K·R‖ ≤ 1e-12·λmax for the rigid basis R; the projection
        # residual ≤ 1e-10 at d = 1/6 (twist well separated), through the same steps as
        # `_shell_local_K` with d passed explicitly (checked equal to `local_K` at the
        # production d).
        X = hcat(ec, zeros(3))
        el = _p2_tri(X, (1, 2, 3))
        K = Asap.local_K(el)
        @test norm(_p2_local_K_d(el, Asap.MITC3PLUS_D) - K) <= 1e-14 * norm(K)
        # Q5 (note §9.1): θz stiffness comes only from the penalty, added after the bubble
        # is condensed and weighted from the condensed θx/θy diagonals, which it leaves alone.
        dg = (4, 5, 10, 11, 16, 17)
        @test isapprox(K[6, 6], el.drilling_scale * sum(K[i, i] for i in dg) / 6; rtol = 1e-13)
        λ = eigvals(Symmetric(K))
        @test count(x -> abs(x) <= 1e-12 * λ[end], λ) == 6
        Rb = _p2_rigid_basis(el._ecoords_e)
        @test opnorm(K * Rb) <= 1e-12 * λ[end]
        K6 = _p2_local_K_d(el, 1 / 6)
        F = eigen(Symmetric(K6))
        @test count(x -> abs(x) <= 1e-12 * F.values[end], F.values) == 6
        V = F.vectors[:, 1:6]
        @test opnorm(V - Rb * (Rb' * V)) <= 1e-10
    end

    @testset "Isotropy: cyclic renumbering ([2004] §5.1, PDF p. 11)" begin
        # The same triangle numbered in the three cyclic orders must give the same
        # response. Global 18×18 K (rows in one fixed node order) and, for each edge
        # clamped (all 6 DOF of its two nodes), the 6×6 compliance of the free node
        # (3 forces, 3 moments, θz included: Asap has drilling). Pass: ≤ 1e-11 (note
        # §9.1; entries scaled by the diagonal, the units are mixed).
        X = _p2_tilted(_P2_GENERAL)
        orders = ((1, 2, 3), (2, 3, 1), (3, 1, 2))
        Ks = [_p2_K_in_point_order(_p2_tri(X, o), o) for o in orders]
        @test _p2_scaled_diff(Ks[1], Ks[2]) <= 1e-11
        @test _p2_scaled_diff(Ks[1], Ks[3]) <= 1e-11
        for free in 1:3
            f = 6(free - 1) .+ (1:6)
            Cs = [inv(Symmetric(K[f, f])) for K in Ks]
            @test _p2_scaled_diff(Cs[1], Cs[2]) <= 1e-11
            @test _p2_scaled_diff(Cs[1], Cs[3]) <= 1e-11
        end
    end

    @testset "Patch tests on the [2004] Fig. 11 mesh (PDF p. 12)" begin
        # 10 × 10 square, interior nodes (2,2), (8,3), (8,7), (4,7); the ten triangles
        # read from Fig. 11. [2004] PDF pp. 11–12: minimum supports against rigid
        # motion, the nodal forces of a constant stress state, and every element must
        # return that constant field. Pass: 1e-10 relative (note §9.1).
        P = [0.0 0.0; 10.0 0.0; 10.0 10.0; 0.0 10.0; 2.0 2.0; 8.0 3.0; 8.0 7.0; 4.0 7.0]
        tris = ((1, 2, 5), (2, 6, 5), (2, 3, 6), (6, 3, 7), (7, 3, 8), (8, 3, 4),
                (4, 5, 8), (1, 5, 4), (5, 6, 8), (6, 7, 8))
        bnd = ((1, 2), (2, 3), (3, 4), (4, 1))        # counter-clockwise boundary edges
        t, E, ν = 0.1, 3e10, 0.25

        """Model with minimum supports: u, v, w at node 1; v, w at node 2; w at node 4."""
        function patch_model(loads_of)
            nodes = [Asap.Node([P[i, 1], P[i, 2], 0.0], :free) for i in 1:8]
            nodes[1].dof = _with(nodes[1].dof, 1:3, false)
            nodes[2].dof = _with(nodes[2].dof, 2:3, false)
            nodes[4].dof = _with(nodes[4].dof, 3, false)
            shells = [Asap.ShellTri3((nodes[a], nodes[b], nodes[c]), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0)) for (a, b, c) in tris]
            @test sum(s.area for s in shells) ≈ 100.0 rtol = 1e-14
            model = Model(nodes, shells, loads_of(nodes))
            Asap._first_order_state!(model, "test")
            return model, shells
        end

        # `stress`, `bending_moments` and `ShellInternalForces` report in the material
        # frame, global X, Y on this horizontal patch (A-497): every triangle, whatever its
        # edge 1→2, must return the applied (Txx, Tyy, Txy) as it is.
        in_frame(el, T) = collect(T)

        """Consistent nodal loads of a constant edge load q(n) per unit length on the
        boundary: q·L/2 at each end of every boundary edge (linear interpolation)."""
        function edge_loads(nodes, q, make)
            acc = [zeros(3) for _ in 1:8]
            for (a, b) in bnd
                d = P[b, :] - P[a, :]
                L = norm(d)
                n = [d[2], -d[1]] / L                  # outward normal
                v = q(n) * L / 2
                acc[a] .+= v; acc[b] .+= v
            end
            return [make(nodes[i], acc[i]) for i in 1:8 if norm(acc[i]) > 0]
        end

        @testset "membrane: constant N" begin
            N = (1.2e5, -4.0e4, 2.5e4)                 # Nxx, Nyy, Nxy (N/m)
            q(n) = [N[1] * n[1] + N[3] * n[2], N[3] * n[1] + N[2] * n[2], 0.0]
            model, shells = patch_model(nodes -> edge_loads(nodes, q, (nd, f) -> NodeForce(nd, f)))
            for el in shells
                Nh = Asap.stress(el, model.u) .* t
                @test norm(Nh .- in_frame(el, N)) <= 1e-10 * norm(collect(N))
                # A-44 piece 4: the recovery kernel returns the same N, and Q = 0 (no
                # bending state; window 1e-10·‖N‖).
                s = ShellInternalForces(el, model.u)
                @test norm([s.Nxx, s.Nyy, s.Nxy] .- in_frame(el, N)) <= 1e-10 * norm(collect(N))
                @test norm([s.Qxz, s.Qyz]) <= 1e-10 * norm(collect(N))
            end
        end

        @testset "bending: constant M" begin
            # Asap's curvature (`_Bbmat!`): κxx = θy,x, κyy = −θx,y, κxy = θy,y − θx,x.
            # For constant M, ∫ M·κ dA = ∮ [θy (Mxx nx + Mxy ny) − θx (Myy ny + Mxy nx)] ds,
            # so the edge moment per length is (mx, my) = (−(Myy ny + Mxy nx),
            # Mxx nx + Mxy ny). The Kirchhoff field of constant κ has zero MITC3+
            # assumed shear (test_exact_properties.jl, "pure bending is exact"), so the
            # FE solution is that field and every element returns M.
            M = (2.0e3, -7.5e2, 4.0e2)                 # Mxx, Myy, Mxy (N·m/m)
            q(n) = [-(M[2] * n[2] + M[3] * n[1]), M[1] * n[1] + M[3] * n[2], 0.0]
            model, shells = patch_model(nodes -> edge_loads(nodes, q, (nd, m) -> NodeMoment(nd, m)))
            for el in shells
                Mh = Asap.bending_moments(el, model.u)
                @test norm(Mh .- in_frame(el, M)) <= 1e-10 * norm(collect(M))
                # A-44 piece 4: Q = 0 for the Kirchhoff field (zero assumed shear, so the
                # condensed bubble is zero too); window 1e-10·‖M‖/L, L = 10 m.
                s = ShellInternalForces(el, model.u)
                @test norm([s.Qxz, s.Qyz]) <= 1e-10 * norm(collect(M)) / 10
            end
        end
    end

    @testset "Single-node-attached triangles (note §9.2)" begin
        # Critic fixture: vertices (0,0), (0.5,0), (0.2,0.45) m, t = 0.2 m, E = 3e10 Pa,
        # ν = 0.2 (crit_a44/single.jl). "Near-null mode": λmin/λmax of the free-DOF K
        # below 1e-7; absent: above 1e-6 (ENGINEERING JUDGMENT, between the twist,
        # ~1e-9·λmax, and the bending modes, ≥ 2e-5·λmax at these sizes, note §1.1).
        X = [0.0 0.0 0.0; 0.5 0.0 0.0; 0.2 0.45 0.0]
        t, E, ν = 0.2, 3e10, 0.2
        sec = Asap.Section(; A = 0.01, E = 2e11, G = 8e10, Iz = 1e-5, Iy = 1e-5, J = 2e-5, ρ = 7850.0)
        tri(n) = Asap.ShellTri3((n[1], n[2], n[3]), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0))
        nodes3(fix) = [Asap.Node(X[i, :], fix[i]) for i in 1:3]

        @testset "single node held: near-null mode, throws" begin
            n = nodes3((:fixed, :free, :free))
            m = Model(n, [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])])
            @test _p2_lambda_ratio(_p2_assemble_unchecked!(m)) < 1e-7
            n = nodes3((:fixed, :free, :free))
            err = _p2_process_error(Model(n, [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])]))
            @test err isa ArgumentError
            @test occursin("shell element 1 (id :shell", err.msg)
            @test occursin("nodes 1 (:node), 2 (:node), 3 (:node)", err.msg)
            @test occursin("hangs from node 1 only", err.msg)
        end

        @testset "two nodes held by frame ends: no near-null mode, passes" begin
            function build(rel)
                n = nodes3((:free, :free, :free))
                g1 = Asap.Node([0.0, 0.0, -1.0], :fixed)
                g2 = Asap.Node([0.5, 0.0, -1.0], :fixed)
                cols = [Asap.Element(g1, n[1], sec; release = rel),
                        Asap.Element(g2, n[2], sec; release = rel)]
                return Model([n; g1; g2], cols, [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])])
            end
            @test _p2_lambda_ratio(_p2_assemble_unchecked!(build(:fixedfixed))) > 1e-6
            m = build(:fixedfixed)
            @test _p2_process_error(m) === nothing
            Asap._first_order_state!(m, "test")
            @test all(isfinite, m.u)
            # A column released at the shell end gives no rotational stiffness there.
            @test _p2_process_error(build(:fixedfree)) isa ArgumentError
        end

        @testset "a frame end counts only if its frame leads to an anchor" begin
            # Critic E1: n1 fixed, an unreleased stub from n2 to a free node, 1 kN at its tip.
            # Accepted before the walk; the solve gave θx₂ = 156 rad, w₂ = −23 m.
            function stub(chain::Int)
                n = nodes3((:fixed, :free, :free))
                xs = [Asap.Node([0.5, -1.0 * k, 0.0], :free) for k in 1:chain]
                ends = [n[2]; xs]
                fr = [Asap.Element(ends[k], ends[k + 1], sec) for k in 1:chain]
                return Model([n; xs], fr, [tri(n)], [NodeForce(xs[end], [0.0, 0.0, -1e3])])
            end
            @test _p2_lambda_ratio(_p2_assemble_unchecked!(stub(1))) < 1e-7
            @test _p2_process_error(stub(1)) isa ArgumentError
            @test _p2_process_error(stub(2)) isa ArgumentError
            # Critic E1c: the stub's far end held only by a spring along the stub (one
            # translational axis) holds nothing (accepted before: θx₂ = 156 rad); a far end
            # restrained on two translational axes holds the stub transversely.
            function sprung(k)
                m = stub(1)
                push!(m.springs, Asap.Spring(m.nodes[4]; kx = k[1], ky = k[2], kz = k[3]))
                return m
            end
            @test _p2_process_error(sprung([0.0, 1e6, 0.0])) isa ArgumentError
            @test _p2_lambda_ratio(_p2_assemble_unchecked!(sprung([0.0, 1e6, 1e6]))) > 1e-6
            @test _p2_process_error(sprung([0.0, 1e6, 1e6])) === nothing
            # Critic E2b: a column from n2 down to a pinned base holds n2 (ratio ~1e-4).
            function column()
                n = nodes3((:fixed, :free, :free))
                b = Asap.Node([0.5, 0.0, -3.0], :pinned)
                return Model([n; b], [Asap.Element(b, n[2], sec)], [tri(n)],
                             [NodeMoment(n[2], [100.0, 0.0, 0.0])])
            end
            @test _p2_lambda_ratio(_p2_assemble_unchecked!(column())) > 1e-6
            m = column()
            @test _p2_process_error(m) === nothing
            Asap._first_order_state!(m, "test")
            @test all(isfinite, m.u)
        end

        @testset "update! after a support change re-runs the check" begin
            # Critic E5: the spring is the only holder of n3; removing it and calling
            # update! gave θx₂ = 13.59 rad (2.0e-5 rad with the spring) without a word.
            n = nodes3((:fixed, :free, :free))
            m = Model(n, Asap.Element[], [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])])
            push!(m.springs, Asap.Spring(n[3]; krx = 1e9, kry = 1e9, krz = 1e9))
            process!(m)
            empty!(m.springs)
            @test_throws ArgumentError update!(m)
            # Shell-only Model: freeing the second fixed node, then update!.
            n = nodes3((:fixed, :fixed, :free))
            m = Model(n, [tri(n)], [NodeMoment(n[3], [100.0, 0.0, 0.0])])
            process!(m)
            fixnode!(n[2], :free)
            @test_throws ArgumentError update!(m)
        end

        @testset "edge shared with another triangle: no near-null mode, passes" begin
            function build()
                n = nodes3((:fixed, :free, :free))
                n4 = Asap.Node([0.7, 0.45, 0.0], :free)
                shells = [tri(n), Asap.ShellTri3((n[2], n4, n[3]), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0))]
                return Model([n; n4], shells, [NodeMoment(n[2], [100.0, 0.0, 0.0])])
            end
            @test _p2_lambda_ratio(_p2_assemble_unchecked!(build())) > 1e-6
            @test _p2_process_error(build()) === nothing
        end

        @testset "edge shared with a membrane-only triangle only: throws" begin
            n = nodes3((:fixed, :free, :free))
            n4 = Asap.Node([0.7, 0.45, 0.0], [true, true, false, false, false, false])
            n[2].dof = _with(n[2].dof, 3:6, true)
            shells = [tri(n), Asap.ShellTri3((n[2], n4, n[3]), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0); membrane_only = true)]
            err = _p2_process_error(Model([n; n4], shells, [NodeMoment(n[2], [100.0, 0.0, 0.0])]))
            @test err isa ArgumentError && occursin("shell element 1 (id :shell", err.msg)
        end

        @testset "triangle on three pins: near-null mode, throws" begin
            n = nodes3((:pinned, :pinned, :pinned))
            m = Model(n, [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])])
            @test _p2_lambda_ratio(_p2_assemble_unchecked!(m)) < 1e-7
            n = nodes3((:pinned, :pinned, :pinned))
            @test _p2_process_error(Model(n, [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])])) isa ArgumentError
        end

        @testset "supports and springs count only if they hold both in-plane rotations" begin
            # A node's restrained rotation axes S (fixed rotation DOFs, rotational spring
            # components with k > 0) hold the twist only if no in-plane rotation is free:
            # x̂, ŷ projected on span(S) have rank 2 (§9.2 derivation: the twist is an
            # in-plane rotation field; critic E8). With two axes restrained that fails only
            # when the plane contains the free axis. Node 1 is fixed; node 3 gets S; node 2
            # is free.
            R(θ, ax) = ax == 1 ? [1 0 0; 0 cos(θ) -sin(θ); 0 sin(θ) cos(θ)] :
                                 [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
            flat = X
            inclined = X * (R(deg2rad(40), 3) * R(deg2rad(30), 1))'   # off-axis plane
            wall = X * R(π / 2, 1)'                                     # x–z plane, normal −y
            function err_with(Y, rot::Vector{Int}; spring = false)
                n = [Asap.Node(Y[i, :], i == 1 ? :fixed : :free) for i in 1:3]
                spring || (n[3].dof = _with(n[3].dof, 3 .+ rot, false))
                m = Model(n, Asap.Element[], [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])])
                spring && push!(m.springs, Asap.Spring(n[3]; krx = 1 in rot ? 1e6 : 0.0, kry = 2 in rot ? 1e6 : 0.0, krz = 3 in rot ? 1e6 : 0.0))
                return _p2_process_error(m)
            end
            for spring in (false, true)
                @test err_with(flat, [3]; spring) isa ArgumentError        # rz only: drilling axis
                @test err_with(flat, [1]; spring) isa ArgumentError        # rx only
                @test err_with(flat, [1, 2]; spring) === nothing           # rx + ry: the plane
                @test err_with(inclined, [3]; spring) isa ArgumentError    # one axis: rank 1
                @test err_with(inclined, [1, 2]; spring) === nothing       # normal has a z part
                @test err_with(inclined, [2, 3]; spring) === nothing       # normal has an x part
                @test err_with(inclined, [1, 2, 3]; spring) === nothing
                @test err_with(wall, [1, 3]; spring) === nothing           # x–z plane
                @test err_with(wall, [1, 2]; spring) isa ArgumentError
            end
            # Critic E8: slab tilted by α about x, rx + ry fixed at node 3: sound (no
            # near-null mode) and accepted; refused before (plane not inside span(S)).
            for α in (0.1, 0.5)
                Y = X * R(α, 1)'
                n = [Asap.Node(Y[i, :], i == 1 ? :fixed : :free) for i in 1:3]
                n[3].dof = _with(n[3].dof, 4:5, false)
                m = Model(n, [tri(n)], [NodeMoment(n[2], [100.0, 0.0, 0.0])])
                @test _p2_lambda_ratio(_p2_assemble_unchecked!(m)) > 1e-6
                @test err_with(Y, [1, 2]) === nothing
            end
        end

        @testset "a ply-stack section is checked" begin
            n = nodes3((:fixed, :free, :free))
            ply = (; t = 0.2, E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, θ = 0.0, ρ = 0.0)
            el = ShellTri3((n[1], n[2], n[3]), ShellSection([ply]); id = :ply_shell)
            err = _p2_process_error(Model(n, [el], [NodeMoment(n[2], [100.0, 0.0, 0.0])]))
            @test err isa ArgumentError && occursin("shell element 1 (id :ply_shell", err.msg)
        end

        @testset "critic fixture: edge-attached form solves" begin
            # Nodes 1 and 3 fixed, 100 N·m about local x (= global x, edge 1→2) at
            # node 2. Hand check (ENGINEERING JUDGMENT, note §9.2: window 2×): the
            # triangle as a plate strip cantilevered from edge 1–3, length h = the
            # distance of node 2 from that edge, width A/h (the mean width), end
            # moment M: θ = M h / (D·A/h) = M h²/(A D), D = E t³/(12(1 − ν²)).
            n = nodes3((:fixed, :free, :fixed))
            Mx = 100.0
            m = Model(n, [tri(n)], [NodeMoment(n[2], [Mx, 0.0, 0.0])])
            Asap._first_order_state!(m, "test")
            A = 0.5 * 0.5 * 0.45
            h = 0.5 * 0.45 / hypot(0.2, 0.45)
            D = E * t^3 / (12 * (1 - ν^2))
            θ_hand = Mx * h^2 / (A * D)
            θx2 = n[2].displacement[4]
            @test θ_hand / 2 <= abs(θx2) <= 2 * θ_hand
            @info "Edge-attached critic fixture" θx2 θ_hand ratio = abs(θx2) / θ_hand
        end
    end
end
