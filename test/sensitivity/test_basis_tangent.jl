# Register A-9 G2 (0010 §3.3): the basis-shaped displacement tangent and the demand
# tangent dD = R·dU + dR·U + dC on the pure path; and the basis adjoint (menegroth 0038).
#
# Oracles: (1) central finite differences of U and D, each model rebuilt at p ± h (no
# shared state with the tangent); (2) closed forms: two crossed simply supported beams
# (stiffness shares, the ToyGrillage oracle of menegroth 0029 D193) and a propped
# cantilever under UDL; (3) the single-case `displacement_tangent` on a one-column basis.

using Test, Asap, LinearAlgebra, ForwardDiff, Random
using Asap: demand_adjoint   # internal (0067: not exported)

# ---------------------------------------------------------------------------------------
# A 3-D portal with every member load type, a load on a support and a spring. Parameters
# by name, so a finite difference rebuilds the model at p ± h.
# ---------------------------------------------------------------------------------------
const _BT_P0 = (A_beam = 0.01, E_beam = 200e9, Iz_col = 1e-4, Iy_col = 2e-4,
                w_z = -2.0e3, p_trib = 2.0e3, F_x = 3.0e3, P_y = 1.5e3, k_z = 5e6, k_rx = 1e5)

function _bt_portal(p = _BT_P0)
    col = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = p.Iz_col, Iy = p.Iy_col, J = 1.5e-4, ρ = 7850.0)
    bm = Section(; A = p.A_beam, E = p.E_beam, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)
    n1 = Node([0.0, 0.0, 0.0], :fixed)
    n2 = Node([0.0, 0.0, 3.0], :free)
    n3 = Node([4.0, 1.0, 3.5], :free)
    n4 = Node([4.0, 1.0, 0.0], :fixed)
    c1 = Element(n1, n2, col)
    beam = Element(n2, n3, bm)
    c2 = Element(n4, n3, col; release = :fixedfree)
    loads = Asap.AbstractLoad[
        NodeForce(n2, [p.F_x, -1.0e3, -2.0e3]),
        NodeForce(n1, [7.0e2, 0.0, -9.0e2]),                      # on a support
        LineLoad(beam, [0.0, 4.0e2, p.w_z]),
        TributaryLoad(beam, [0.0, 0.4, 1.0], [0.5, 1.2, 0.3], p.p_trib, (0.2, 0.3, -1.0)),
        PointLoad(c2, 0.3, [1.0e3, p.P_y, -4.0e3])]
    m = Model([n1, n2, n3, n4], Asap.FrameElement[c1, beam, c2], loads)
    add_springs!(m, [Spring(n3; kx = 4e6, ky = 3e6, kz = p.k_z, krx = p.k_rx, kry = 2e5, krz = 3e5)])
    process!(m)
    basis = [loads, loads[1:2], loads[3:end]]
    rows = RecoveryRow[]
    for t in 1:3, ξ in (0.0, 0.3, 0.5, 1.0), q in (:P, :Vy, :Vz, :T, :Mz, :My)
        push!(rows, RecoveryRow(q, t, 0, ξ))
    end
    append!(rows, [RecoveryRow(:u, 2, k, 0.0) for k in 1:6])
    append!(rows, [RecoveryRow(:reaction, 1, k, 0.0) for k in 1:6])
    append!(rows, [RecoveryRow(:spring_force, 1, k, 0.0) for k in 1:6])
    return m, basis, rows
end

"""U and D of the portal at parameters `p`, from scratch."""
function _bt_UD(p)
    m, basis, rows = _bt_portal(p)
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    return U, demands!(zeros(length(rows), length(basis)), rm, f, U)
end

"""The seed of parameter `name` on the portal `m` (its objects, in `_bt_portal`'s order)."""
function _bt_seed(m, name)
    c1, beam, c2 = m.frame_elements
    L = m.loads
    name === :A_beam && return ParameterSeed(frames = [beam => (; A = 1.0)])
    name === :E_beam && return ParameterSeed(frames = [beam => (; E = 1.0)])
    name === :Iz_col && return ParameterSeed(frames = [c1 => (; Iz = 1.0), c2 => (; Iz = 1.0)])
    name === :Iy_col && return ParameterSeed(frames = [c1 => (; Iy = 1.0), c2 => (; Iy = 1.0)])
    name === :w_z && return ParameterSeed(loads = [L[3] => [0.0, 0.0, 1.0]])
    name === :p_trib && return ParameterSeed(loads = [L[4] => 1.0])
    name === :F_x && return ParameterSeed(loads = [L[1] => [1.0, 0.0, 0.0]])
    name === :P_y && return ParameterSeed(loads = [L[5] => [0.0, 1.0, 0.0]])
    name === :k_z && return ParameterSeed(springs = [m.springs[1] => (0.0, 0.0, 1.0)])          # area F item 8
    name === :k_rx && return ParameterSeed(springs = [m.springs[1] => (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)])
    error("unknown parameter $name")
end

const _BT_NAMES = (:A_beam, :E_beam, :Iz_col, :Iy_col, :w_z, :p_trib, :F_x, :P_y, :k_z, :k_rx)

@testset "A-9 G2: basis displacement and demand tangents" begin
    m, basis, rows = _bt_portal()
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    D0 = demands!(zeros(length(rows), 3), rm, f, U)
    seeds = [_bt_seed(m, n) for n in _BT_NAMES]
    dU = displacement_tangent(m, f, U, basis, seeds)
    dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
    @test size(dU) == (length(solve_dofs(f)), 3, length(seeds))
    @test size(dD) == (length(rows), 3, length(seeds))

    @testset "finite differences: $(name)" for (j, name) in enumerate(_BT_NAMES)
        p0 = getfield(_BT_P0, name)
        h = 1e-4 * abs(p0)
        Up, Dp = _bt_UD(merge(_BT_P0, NamedTuple{(name,)}((p0 + h,))))
        Um, Dm = _bt_UD(merge(_BT_P0, NamedTuple{(name,)}((p0 - h,))))
        dU_fd = (Up .- Um) ./ 2h
        dD_fd = (Dp .- Dm) ./ 2h
        # Central differences at h = 1e-4·p: truncation O(h²) ≈ 1e-8 relative, rounding
        # ~1e-16·|D|/h, both far under 1e-6 of the derivative's scale (the floor covers
        # rows that are ~0). At h = 1e-6·p the A_beam pair is round-off limited (A barely
        # moves U): its error against the tangent was 1.4e-6, against 2.8e-8 at 1e-4·p
        # and 9.9e-7 (truncation) at 1e-3·p (measured 12 Dec 2026, after U-5 turned the
        # skew beam's axes).
        @test isapprox(dU[:, :, j], dU_fd; rtol = 1e-6,
                       atol = 1e-6 * maximum(abs, dU_fd) + 1e-9 * maximum(abs, U) / abs(p0))
        @test isapprox(dD[:, :, j], dD_fd; rtol = 1e-6,
                       atol = 1e-6 * maximum(abs, dD_fd) + 1e-9 * maximum(abs, D0) / abs(p0))
        @test maximum(abs, dD_fd) > 0                  # every seed moves some demand
    end

    @testset "demand_adjoint = the contracted tangent (spring_force rows included)" begin
        W = reshape(sin.(1:length(D0)), size(D0))
        ref = [dot(W, dD[:, :, j]) for j in eachindex(seeds)]
        g = demand_adjoint(m, f, rm, U, W, basis, seeds)
        @test isapprox(g, ref; rtol = 1e-10, atol = 1e-10 * maximum(abs, ref))
    end

    @testset "a density seed moves nothing static (ρ enters the mass only)" begin
        sρ = [ParameterSeed(frames = [m.frame_elements[2] => (; ρ = 1.0)])]
        dUρ = displacement_tangent(m, f, U, basis, sρ)
        @test iszero(dUρ)
        @test iszero(demand_tangent(m, f, rm, U, dUρ, basis, sρ))
    end

    @testset "agrees with the single-case method on a one-column basis" begin
        ms, _, _ = _bt_portal()
        Asap._first_order_state!(ms, "test")
        fs = factor_stiffness(ms)
        ss = [_bt_seed(ms, n) for n in _BT_NAMES]
        du1 = displacement_tangent(ms, fs, ms.u, ss)
        Us = solve(fs, load_matrix(ms, fs, [ms.loads]))
        dUs = displacement_tangent(ms, fs, Us, [ms.loads], ss)
        for j in eachindex(ss)
            @test isapprox(dUs[:, 1, j], du1[solve_dofs(fs), j]; rtol = 1e-12,
                           atol = 1e-12 * maximum(abs, du1[:, j]))
        end
    end

    @testset "closed form: two crossed simply supported beams" begin
        # Beam 1 along x (span L1), beam 2 along y (span L2), joined at the centre c,
        # pinned at the four ends; P down at c. By symmetry c does not rotate, so each
        # beam is a simply supported beam with a midspan point load, stiffness
        # k = 48EI/L³ (hand derivation: by symmetry each half is a cantilever of length
        # L/2 under P/2, tip deflection (P/2)(L/2)³/(3EI) = PL³/(48EI)). The share
        # of beam 1 is P₁ = P·k₁/(k₁+k₂); each of its supports carries P₁/2, and
        # dP₁/dI₁ = P·(48E/L₁³)·k₂/(k₁+k₂)².
        E, L1, L2, I1, I2, P = 200e9, 6.0, 4.0, 3e-5, 1e-5, 1.0e4
        s1 = Section(; A = 0.01, E = E, G = 77e9, Iz = I1, Iy = I1, J = 2e-5, ρ = 7850.0)
        s2 = Section(; A = 0.01, E = E, G = 77e9, Iz = I2, Iy = I2, J = 2e-5, ρ = 7850.0)
        c = Node([0.0, 0.0, 0.0], :free)
        e1 = Node([-L1 / 2, 0.0, 0.0], :pinned); e2 = Node([L1 / 2, 0.0, 0.0], :pinned)
        e3 = Node([0.0, -L2 / 2, 0.0], :pinned); e4 = Node([0.0, L2 / 2, 0.0], :pinned)
        b1a, b1b = Element(e1, c, s1), Element(c, e2, s1)
        b2a, b2b = Element(e3, c, s2), Element(c, e4, s2)
        xm = Model([c, e1, e2, e3, e4], Asap.FrameElement[b1a, b1b, b2a, b2b],
                   Asap.AbstractLoad[NodeForce(c, [0.0, 0.0, -P])])
        process!(xm)
        xb = [xm.loads]
        xf = factor_stiffness(xm)
        xU = solve(xf, load_matrix(xm, xf, xb))
        xrows = [RecoveryRow(:reaction, 2, 3, 0.0), RecoveryRow(:u, 1, 3, 0.0)]
        xrm = recovery_map(xm, xf, xrows, xb)
        xD = demands!(zeros(2, 1), xrm, xf, xU)
        k1, k2 = 48E * I1 / L1^3, 48E * I2 / L2^3
        @test xD[1, 1] ≈ P * k1 / (k1 + k2) / 2 rtol = 1e-10      # hand value
        @test xD[2, 1] ≈ -P / (k1 + k2) rtol = 1e-10
        xs = [ParameterSeed(frames = [b1a => (; Iz = 1.0, Iy = 1.0), b1b => (; Iz = 1.0, Iy = 1.0)])]
        xdU = displacement_tangent(xm, xf, xU, xb, xs)
        xdD = demand_tangent(xm, xf, xrm, xU, xdU, xb, xs)
        dk1 = 48E / L1^3
        @test xdD[1, 1, 1] ≈ P * dk1 * k2 / (k1 + k2)^2 / 2 rtol = 1e-9
        @test xdD[2, 1, 1] ≈ P * dk1 / (k1 + k2)^2 rtol = 1e-9
    end

    @testset "closed form: propped cantilever under UDL" begin
        # Fixed at x = 0, pinned at x = L, uniform w: fixed-end moment wL²/8, independent
        # of EI (hand derivation: the cantilever tip deflection wL⁴/(8EI) is cancelled by
        # the prop R·L³/(3EI), so R = 3wL/8 and M(0) = wL²/2 − R·L = wL²/8; EI cancels).
        # So dM/dI = 0 and dM/dw = L²/8 (magnitudes).
        L, w = 5.0, 3.0e3
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([L, 0.0, 0.0], :pinned)
        el = Element(a, b, Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 2e-4, ρ = 7850.0))
        ll = LineLoad(el, [0.0, 0.0, -w])
        pm = Model([a, b], Asap.FrameElement[el], Asap.AbstractLoad[ll])
        process!(pm)
        pb = [pm.loads]
        pf = factor_stiffness(pm)
        pU = solve(pf, load_matrix(pm, pf, pb))
        prows = [RecoveryRow(:Mz, 1, 0, 0.0), RecoveryRow(:My, 1, 0, 0.0)]
        prm = recovery_map(pm, pf, prows, pb)
        pD = demands!(zeros(2, 1), prm, pf, pU)
        r = argmax(abs.(pD[:, 1]))
        @test abs(pD[r, 1]) ≈ w * L^2 / 8 rtol = 1e-10
        ps = [ParameterSeed(frames = [el => (; Iz = 1.0, Iy = 1.0)]),
              ParameterSeed(loads = [ll => [0.0, 0.0, -1.0]])]             # d/dw
        pdU = displacement_tangent(pm, pf, pU, pb, ps)
        pdD = demand_tangent(pm, pf, prm, pU, pdU, pb, ps)
        @test abs(pdD[r, 1, 1]) <= 1e-8 * abs(pD[r, 1]) / 1e-4   # per unit I, scale M/I
        @test pdD[r, 1, 2] ≈ sign(pD[r, 1]) * L^2 / 8 rtol = 1e-10
    end

    @testset "refusals" begin
        drow = recovery_map(m, f, [RecoveryRow(:deflection, 2, 3, 0.5)], basis)
        # Differentiated since area F (derivatives_plan §4.3 item 3; checked against central
        # differences in test_geometry_demand_tangent.jl): accepted, no longer refused.
        @test size(demand_tangent(m, f, drow, U, dU, basis, seeds)) == (1, size(dU, 2), size(dU, 3))
        @test_throws DimensionMismatch demand_tangent(m, f, rm, U, dU[:, :, 1:2], basis, seeds)
        @test_throws DimensionMismatch displacement_tangent(m, f, U[:, 1:2], basis, seeds)
        stray = NodeForce(m.nodes[3], [1.0, 0.0, 0.0])
        @test_throws ArgumentError displacement_tangent(m, f, U, basis,
                                                        [ParameterSeed(loads = [stray => [1.0, 0, 0]])])
        # A map from another stiffness state.
        m2, b2, r2 = _bt_portal()
        f2 = factor_stiffness(m2)
        rm2 = recovery_map(m2, f2, r2, b2)
        m2.frame_elements[2].section = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)
        update!(m2)
        refactor!(f2, m2)
        U2 = solve(f2, load_matrix(m2, f2, b2))
        @test_throws ArgumentError demand_tangent(m2, f2, rm2, U2, zeros(size(U2)..., 0), b2,
                                                  ParameterSeed[])
    end
end

# The basis method of `displacement_adjoint` (menegroth proposal 0038 §6.2): one scalar
# J = Σ dJdU .* U against every seed. Oracles: (1) the basis tangent, transposed;
# (2) the single-case (stateful) adjoint on the same loads split over two columns;
# (3) central finite differences of J, the model rebuilt at p ± h.
@testset "basis displacement_adjoint" begin
    m, basis, _ = _bt_portal()
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    seeds = [_bt_seed(m, n) for n in _BT_NAMES]
    dJdU = randn(Xoshiro(20261212), size(U))
    g = displacement_adjoint(m, f, U, basis, dJdU, seeds)
    dU = displacement_tangent(m, f, U, basis, seeds)
    @test length(g) == length(seeds)

    # (1) Both exact; they differ only in the order of operations, Σ dJdUᵀ (K⁻¹ r) against
    # (K⁻¹ dJdU)ᵀ r: round-off of order eps·cond(K_ff) (as test_implicit_adjoint.jl).
    @testset "equals the basis tangent, transposed: $(name)" for (j, name) in enumerate(_BT_NAMES)
        @test isapprox(g[j], sum(dJdU .* dU[:, :, j]); rtol = 1e-8)
    end

    # (2) The single-case method on `model.loads` against the basis method with those
    # loads split over two columns and the same ∂J/∂u on each: Σ_b λᵀ r_b = λᵀ r. The
    # stateful method is the basis method on one column, so this checks the column sum
    # and the stateful wrapper's restriction to the solve DOFs. Bound: the column split
    # changes only the summation order, a few eps of Σ|λ_i r_i| ≤ 1e-12·max|g|.
    @testset "agrees with the single-case method" begin
        ms, _, _ = _bt_portal()
        Asap._first_order_state!(ms, "test")
        fs = factor_stiffness(ms)
        ss = [_bt_seed(ms, n) for n in _BT_NAMES]
        c = randn(Xoshiro(20261213), ms.nDOFs)
        gs = displacement_adjoint(ms, fs, ms.u, c, ss)
        split = [ms.loads[1:2], ms.loads[3:end]]
        Us = solve(fs, load_matrix(ms, fs, split))
        gb = displacement_adjoint(ms, fs, Us, split, hcat(c[solve_dofs(fs)], c[solve_dofs(fs)]), ss)
        @test isapprox(gb, gs; rtol = 0, atol = 1e-12 * maximum(abs, gs))
        @test all(!iszero, gs)
    end

    # (3) As the tangent's finite differences above (h = 1e-6·p, central): truncation
    # O(h²), under 1e-6 of the derivative; rounding of the two solves, which do not
    # cancel in a random-weighted J, is covered by the same floor as there,
    # 1e-9·Σ|dJdU .* U|/|p| (A_beam: |dJ/dA| = 2.8e-6 against that floor 5e-9 order).
    J(p) = sum(dJdU .* _bt_UD(p)[1])
    Jscale = sum(abs, dJdU .* U)
    @testset "finite differences: $(name)" for (j, name) in enumerate(_BT_NAMES)
        p0 = getfield(_BT_P0, name)
        h = 1e-6 * abs(p0)
        fd = (J(merge(_BT_P0, NamedTuple{(name,)}((p0 + h,)))) -
              J(merge(_BT_P0, NamedTuple{(name,)}((p0 - h,))))) / 2h
        @test isapprox(g[j], fd; rtol = 1e-6, atol = 1e-9 * Jscale / abs(p0))
        @test abs(g[j]) > 1e-9 * Jscale / abs(p0)      # the floor does not swallow it
    end

    @testset "refusals" begin
        @test_throws DimensionMismatch displacement_adjoint(m, f, U, basis, dJdU[:, 1:2], seeds)
        stray = NodeForce(m.nodes[3], [1.0, 0.0, 0.0])
        @test_throws ArgumentError displacement_adjoint(m, f, U, basis, dJdU,
                                                        [ParameterSeed(loads = [stray => [1.0, 0, 0]])])
    end
end
