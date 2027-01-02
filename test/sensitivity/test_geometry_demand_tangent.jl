# Register A-9 G5a + G5b (docs/a9_g5_geometry.md, tests 1, 2 and 4): the demand tangent
# under node seeds (member rows evaluated in dual numbers at dual geometry) and the
# TributaryLoad profile seeds.
#
# Oracles: (1) central finite differences of U and D from models rebuilt and re-processed
# at p ± h (no shared state with the tangent); (2) closed forms on a simple span;
# (3) with no node seed, the dK·u + load-field split this replaced, re-implemented here
# from its deleted source (Asap a010695, recovery_map.jl `_load_field_partial`).
#
# Finite-difference step and tolerance. Node seeds: h = 1e-6 m on members 4-10 m long
# (relative 1e-7 to 2.5e-7). Truncation of the central difference is O(h²·D‴) ~
# 1e-12·|D|/m³·m³, far below the tolerance; rounding is ~eps·|D|/h ≈ 2e-10·|D| per m.
# So: rtol 1e-6 and atol 1e-6·max|fd| + 1e-8·max|D| per unit of the seed (50× the rounding
# estimate). Profile seeds: the same, with h = 1e-6 in the seed's own unit (normalised
# positions, m widths, m² moments, Pa pressure scaled by 1e3).

using Test, Asap, LinearAlgebra, ForwardDiff
using Asap: compliance_gradient, demand_adjoint   # internal (0067: not exported)

const _GM_H = 1e-6

_gm_close(d, fd, D0, scale = 1.0) =
    isapprox(d, fd; rtol = 1e-6, atol = 1e-6 * maximum(abs, fd) + 1e-8 * maximum(abs, D0) / scale)

"""The `:deflection` rows at their own scale (m, against forces in N), and live: the
whole-matrix `_gm_close` would pass them on the forces' tolerance alone."""
function _gm_close_defl(d, fd, D0, rows)
    dr = findall(r -> r.quantity === :deflection, rows)
    return maximum(abs, fd[dr, :]) > 1e-4 * maximum(abs, D0[dr, :]) &&
           _gm_close(d[dr, :], fd[dr, :], D0[dr, :])
end

"""Every member load type on `el`, the tributary load with a moment profile."""
function _gm_member_loads(el; k = 1.0)
    return Asap.AbstractLoad[
        LineLoad(el, [0.3e3, -0.2e3, -2.0e3] .* k),
        PointLoad(el, 0.35, [0.5e3, 0.8e3, -3.0e3] .* k),
        TributaryLoad(el, [0.0, 0.25, 0.7, 1.0], [0.4, 1.1, 0.9, 0.2], 3.0e3 * k, (0.1, -0.2, -1.0);
                      moment_positions = [0.1, 0.5, 0.9],
                      moments = [(0.2, 0.1, 0.05), (-0.1, 0.3, 0.2), (0.15, -0.2, 0.1)])]
end

"""Force rows of every element at stations off every load breakpoint, a support's
reactions and a free node's displacements, then `:deflection` rows of every element
(local and global, two stations; area F, derivatives_plan §4.3 item 3)."""
function _gm_rows(m, support, free)
    rows = RecoveryRow[]
    for t in eachindex(m.frame_elements), ξ in (0.0, 0.37, 0.55, 0.81, 1.0), q in (:P, :Vy, :Vz, :T, :Mz, :My)
        push!(rows, RecoveryRow(q, t, 0, ξ))
    end
    append!(rows, [RecoveryRow(:reaction, support, k, 0.0) for k in 1:6])
    append!(rows, [RecoveryRow(:u, free, k, 0.0) for k in 1:6])
    for t in eachindex(m.frame_elements), ξ in (0.37, 0.81), k in 1:6
        push!(rows, RecoveryRow(:deflection, t, k, ξ))
    end
    return rows
end

# ---------------------------------------------------------------------------------------
# Model 1: a plan frame at z = 3 on columns, with members along +X, −X, +Y, −Y and a
# skewed member, releases on three of them. Node k moves by t·moves[k].
#   nA(0,0)—e1(+X)—nB(4,0)—e2(−X, from nC)—nC(9,0)
#   nB—e3(+Y)—nD(4,5)—e4(−Y, from nE)—nE(4,11);  nD—e5(skew)—nF(9,8,3.5)
# ---------------------------------------------------------------------------------------
const _GM_SEC = Section(; A = 0.012, E = 200e9, G = 77e9, Iz = 1.1e-4, Iy = 2.3e-4, J = 1.6e-4, ρ = 7850.0)
const _GM_COL = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 3e-4, Iy = 3e-4, J = 2e-4, ρ = 7850.0)

function _gm_plan(t = 0.0, moves = Dict{Int, NTuple{3, Float64}}())
    xyz = [(0.0, 0.0, 3.0), (4.0, 0.0, 3.0), (9.0, 0.0, 3.0), (4.0, 5.0, 3.0), (4.0, 11.0, 3.0),
           (9.0, 8.0, 3.5)]
    at(k) = collect(xyz[k] .+ t .* get(moves, k, (0.0, 0.0, 0.0)))
    nA, nB, nC, nD, nE, nF = [Node(at(k), :free) for k in 1:6]
    bases = [Node([x, y, 0.0], :fixed) for (x, y, _) in xyz[[1, 3, 5, 6]]]
    e1 = Element(nA, nB, _GM_SEC)
    e2 = Element(nC, nB, _GM_SEC; release = :freefixed)
    e3 = Element(nB, nD, _GM_SEC; release = :fixedfree)
    e4 = Element(nE, nD, _GM_SEC)
    e5 = Element(nD, nF, _GM_SEC; release = :freefixed)
    cols = [Element(b, n, _GM_COL) for (b, n) in zip(bases, (nA, nC, nE, nF))]
    loads = Asap.AbstractLoad[NodeForce(nB, [2.0e3, -1.0e3, -4.0e3])]
    for (k, e) in enumerate((e1, e2, e3, e4, e5))
        append!(loads, _gm_member_loads(e; k = 1.0 + 0.1k))
    end
    m = Model([nA, nB, nC, nD, nE, nF, bases...], Asap.FrameElement[e1, e2, e3, e4, e5, cols...], loads)
    process!(m)
    point = filter(l -> l isa PointLoad || l isa NodeForce, loads)
    basis = [loads, point, filter(l -> !(l isa PointLoad || l isa NodeForce), loads)]
    return m, basis, _gm_rows(m, 7, 2)
end

# ---------------------------------------------------------------------------------------
# Model 2: a 3×3-node grillage at z = 0, rotated 30° in plan (no member along Y), fixed
# perimeter, all member load types on four members; the centre node moves.
# ---------------------------------------------------------------------------------------
function _gm_grid(t = 0.0, moves = Dict{Int, NTuple{3, Float64}}())
    c, s = cosd(30), sind(30)
    nodes = Node[]
    for j in 0:2, i in 0:2
        k = 3j + i + 1
        x, y = 4.0i, 4.0j
        p = (c * x - s * y, s * x + c * y, 0.0) .+ t .* get(moves, k, (0.0, 0.0, 0.0))
        push!(nodes, Node(collect(p), k == 5 ? :free : :fixed))
    end
    els = Element[]
    for j in 0:2, i in 0:1
        push!(els, Element(nodes[3j + i + 1], nodes[3j + i + 2], _GM_SEC))
    end
    for j in 0:1, i in 0:2
        push!(els, Element(nodes[3j + i + 1], nodes[3j + i + 4], _GM_SEC))
    end
    loads = Asap.AbstractLoad[]
    for e in els
        any(n -> n === nodes[5], (e.nodeStart, e.nodeEnd)) && append!(loads, _gm_member_loads(e))
    end
    m = Model(nodes, Asap.FrameElement[els...], loads)
    process!(m)
    return m, [loads, loads[1:4]], _gm_rows(m, 1, 5)
end

"""U and D of `build(t, moves)` (fresh model)."""
function _gm_UD(build, t, moves)
    m, basis, rows = build(t, moves)
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    return U, demands!(zeros(length(rows), length(basis)), rm, f, U)
end

"""The tangents at t = 0 for `seed(m)`, and the central differences of U and D along `moves`."""
function _gm_check(build, moves, seed)
    m, basis, rows = build()
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    D0 = demands!(zeros(length(rows), length(basis)), rm, f, U)
    seeds = [seed(m)]
    dU = displacement_tangent(m, f, U, basis, seeds)
    dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
    Up, Dp = _gm_UD(build, _GM_H, moves)
    Um, Dm = _gm_UD(build, -_GM_H, moves)
    return dU[:, :, 1], (Up .- Um) ./ 2_GM_H, dD[:, :, 1], (Dp .- Dm) ./ 2_GM_H, U, D0
end

@testset "A-9 G5a: demand tangent under node seeds" begin
    @testset "finite differences: $name" for (name, build, moves, extra) in (
            ("span of a −X member", _gm_plan, Dict(3 => (1.0, 0.0, 0.0)), nothing),
            ("transverse move of a −X member's end", _gm_plan, Dict(3 => (0.0, 0.6, -0.8)), nothing),
            ("along two Y members (+Y and −Y) and a skew one", _gm_plan, Dict(4 => (0.0, 1.0, 0.0)), nothing),
            ("span of a −Y member", _gm_plan, Dict(5 => (0.0, -1.0, 0.0)), nothing),
            ("transverse move of a −Y member's end (no Y branch, U-5)", _gm_plan, Dict(5 => (1.0, 0.0, 0.3)), nothing),
            ("skewed member end, all three directions", _gm_plan, Dict(6 => (0.3, -0.5, 0.7)), nothing),
            ("two nodes at once", _gm_plan, Dict(3 => (0.4, 0.2, 0.1), 6 => (-0.2, 0.3, 0.5)), nothing),
            ("grid: transverse shift in plan", _gm_grid, Dict(5 => (cosd(120), sind(120), 0.0)), nothing),
            ("grid: vertical shift", _gm_grid, Dict(5 => (0.0, 0.0, 1.0)), nothing),
            ("grid: oblique shift", _gm_grid, Dict(5 => (0.6, -0.3, 0.4)), nothing))
        seed(m) = ParameterSeed(nodes = [m.nodes[k] => v for (k, v) in moves])
        dU, dU_fd, dD, dD_fd, U, D0 = _gm_check(build, moves, seed)
        @test _gm_close(dU, dU_fd, U)
        @test _gm_close(dD, dD_fd, D0)
        @test _gm_close_defl(dD, dD_fd, D0, build()[3])
        # The member rows carry most of the change (the test can fail on them alone).
        nf = count(r -> r.quantity in Asap._FORCE_ROWS, build()[3])
        @test maximum(abs, dD_fd[1:nf, :]) > 1e-3 * maximum(abs, D0)
    end

    @testset "node, section and load seeds in one direction" begin
        # Linear in the seed: the combined tangent is the sum of the parts.
        m, basis, rows = _gm_plan()
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        rm = recovery_map(m, f, rows, basis)
        e1, trib = m.frame_elements[1], m.loads[4]
        parts = [ParameterSeed(nodes = [m.nodes[3] => (1.0, 0.0, 0.0)]),
                 ParameterSeed(frames = [e1 => (; A = 1e-3, Iz = 1e-5)]),
                 ParameterSeed(loads = [trib => 100.0])]
        both = [ParameterSeed(nodes = [m.nodes[3] => (1.0, 0.0, 0.0)], frames = [e1 => (; A = 1e-3, Iz = 1e-5)],
                              loads = [trib => 100.0])]
        dD = demand_tangent(m, f, rm, U, displacement_tangent(m, f, U, basis, parts), basis, parts)
        dB = demand_tangent(m, f, rm, U, displacement_tangent(m, f, U, basis, both), basis, both)
        @test isapprox(dB[:, :, 1], dropdims(sum(dD; dims = 3); dims = 3); rtol = 1e-12,
                       atol = 1e-12 * maximum(abs, dD))
    end

    @testset "closed forms on a simple span" begin
        # A simply supported member along X (translations held at both ends, torsion and
        # axial at the start), length L, load along −Z. Statically determinate, so the
        # midspan moment is EI-free and the whole of dM/dL is geometry:
        # - UDL w: M(L/2) = (wL/2)(L/2) − w(L/2)²/2 = wL²/8, so dM/dL = wL/4;
        # - point load P at L/2: each support carries P/2, M(L/2) = (P/2)(L/2) = PL/4,
        #   so dM/dL = P/4.
        # The seed moves the end node along the member (dL = 1 per unit p); the station
        # ξ = 1/2 moves with it.
        L, w, P = 6.0, 2.5e3, 4.0e3
        for (load, M, dM) in ((el -> LineLoad(el, [0.0, 0.0, -w]), w * L^2 / 8, w * L / 4),
                              (el -> PointLoad(el, 0.5, [0.0, 0.0, -P]), P * L / 4, P / 4))
            a = Node([0.0, 0.0, 0.0], [false, false, false, false, true, true])    # true: free DOF
            b = Node([L, 0.0, 0.0], [true, false, false, true, true, true])
            el = Element(a, b, _GM_SEC)
            ld = load(el)
            sm = Model([a, b], Asap.FrameElement[el], Asap.AbstractLoad[ld])
            process!(sm)
            sb = [sm.loads]
            sf = factor_stiffness(sm)
            sU = solve(sf, load_matrix(sm, sf, sb))
            srows = [RecoveryRow(:Mz, 1, 0, 0.5), RecoveryRow(:My, 1, 0, 0.5)]
            srm = recovery_map(sm, sf, srows, sb)
            sD = demands!(zeros(2, 1), srm, sf, sU)
            r = argmax(abs.(sD[:, 1]))
            @test abs(sD[r, 1]) ≈ M rtol = 1e-12                       # hand value
            ss = [ParameterSeed(nodes = [b => (1.0, 0.0, 0.0)])]
            sdD = demand_tangent(sm, sf, srm, sU, displacement_tangent(sm, sf, sU, sb, ss), sb, ss)
            @test sdD[r, 1, 1] ≈ sign(sD[r, 1]) * dM rtol = 1e-10
            @test abs(sdD[3 - r, 1, 1]) <= 1e-10 * dM                # the other plane stays unloaded
        end
    end

    @testset "equals the dK·u + load-field split with no node seed" begin
        # The split this replaced (deleted from recovery_map.jl, a010695), re-implemented
        # as a reference: the force kernel on (dK_e/dp)·u_e at the stored rotation, plus
        # each member load's field scaled by linearity in its magnitude.
        function split_partial(m, rm, X, basis, s)
            idx = Asap._SeedIndex(s)
            sc = Asap._row_scratch()
            buf = Asap._FrameKBuffers(typeof(Asap._tangent_number(0.0, 0.0)))
            out = zeros(length(rm.rows), length(basis))
            for (r, row) in enumerate(rm.rows), (b, loads) in enumerate(basis)
                row.quantity in Asap._FORCE_ROWS || continue
                el = m.frame_elements[row.target]
                sc.xs[1] = row.ξ * el.length
                field(l) = Asap._force_entry(Asap._internal_forces!(sc.fo, el, sc.zero_u, (l,), sc.xs, sc.ws),
                                             row.quantity)
                if haskey(idx.frames, el)
                    dK = Asap._tangent_part.(Asap._dK_element(el, idx, buf))
                    out[r, b] += Asap._force_entry(Asap._internal_forces_Ku!(sc.fo, el, dK * X[el.globalID, b],
                                                                            (), sc.xs, sc.ws), row.quantity)
                end
                for l in loads
                    (l isa Asap.ElementLoad && l.element === el) || continue
                    dm = get(idx.loads, l, Asap._ZERO_LOAD_SEED)
                    if l isa TributaryLoad
                        out[r, b] += field(l) * (dm[1] / l.pressure)
                    elseif l isa LineLoad
                        dm == Asap._ZERO_LOAD_SEED || (out[r, b] += field(LineLoad(el, collect(dm))))
                    elseif l isa PointLoad
                        dm == Asap._ZERO_LOAD_SEED || (out[r, b] += field(PointLoad(el, l.position, collect(dm))))
                    end
                end
            end
            return out
        end
        m, basis, rows = _gm_plan()
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        rm = recovery_map(m, f, rows, basis)
        X = full_displacements(f, U)
        e1, e2, e5 = m.frame_elements[[1, 2, 5]]
        L = m.loads
        seeds = [ParameterSeed(frames = [e1 => (; A = 1.0), e5 => (; E = 1e9, Iy = 1e-5)]),
                 ParameterSeed(frames = [e2 => (; Iz = 1e-5, J = 1e-5, A = 1e-3)]),
                 ParameterSeed(loads = [L[2] => [10.0, -5.0, 20.0], L[3] => [3.0, 1.0, -2.0],
                                        L[4] => 50.0, L[7] => 30.0])]
        dU = zeros(length(solve_dofs(f)), length(basis), length(seeds))        # isolate the partial
        dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
        for (j, s) in enumerate(seeds)
            ref = split_partial(m, rm, X, basis, s)
            nf = count(r -> r.quantity in Asap._FORCE_ROWS, rows)
            @test maximum(abs, ref[1:nf, :]) > 0
            @test isapprox(dD[1:nf, :, j], ref[1:nf, :]; rtol = 1e-12, atol = 1e-12 * maximum(abs, ref))
        end
    end

    @testset "refusals" begin
        m, basis, rows = _gm_plan()
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        rm = recovery_map(m, f, rows, basis)
        # A shear-area seed on a Bernoulli–Euler member (infinite Ay: no derivative).
        dU0 = zeros(length(solve_dofs(f)), length(basis), 1)
        ty = [ParameterSeed(frames = [m.frame_elements[1] => (; Ay = 1e-3)])]
        @test_throws ArgumentError demand_tangent(m, f, rm, U, dU0, basis, ty)
        @test_throws ArgumentError demand_adjoint(m, f, rm, U, zero(rm.C), basis, ty)
    end
end

# ---------------------------------------------------------------------------------------
# G5b: TributaryLoad profile seeds. A portal beam under a hand-made tributary load with a
# moment profile; the profile moves by t·(dpos, dw, dmpos, dm) and the pressure by t·dp.
# ---------------------------------------------------------------------------------------
const _GT_POS = [0.0, 0.2, 0.55, 0.8, 1.0]
const _GT_W = [0.3, 1.2, 1.0, 0.6, 0.1]
const _GT_MPOS = [0.15, 0.4, 0.85]
const _GT_M = [(0.2, -0.1, 0.05), (-0.3, 0.25, 0.1), (0.1, 0.2, -0.15)]
const _GT_DIR = (0.1, 0.15, -1.0)
const _GT_D = (pressure = 400.0, positions = [0.0, 0.03, -0.05, 0.02, 0.0], widths = [0.1, -0.2, 0.3, 0.05, 0.4],
               moment_positions = [0.02, -0.04, 0.03], moments = [(0.1, 0.05, -0.2), (0.0, -0.1, 0.3), (0.2, 0.1, 0.0)])

function _gt_model(t = 0.0, d = _GT_D; dn3 = (0.0, 0.0, 0.0), load = nothing, w0 = _GT_W)
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([0.0, 0.0, 3.0], :free)
    n3 = Node(collect((5.0, 1.5, 3.2) .+ t .* dn3), :free);  n4 = Node([5.0, 1.5, 0.0], :fixed)
    c1, beam, c2 = Element(n1, n2, _GM_COL), Element(n2, n3, _GM_SEC), Element(n4, n3, _GM_COL)
    trib = TributaryLoad(beam, _GT_POS .+ t .* d.positions, w0 .+ t .* d.widths, 2.5e3 + t * d.pressure,
                         _GT_DIR; moment_positions = _GT_MPOS .+ t .* d.moment_positions,
                         moments = [m .+ t .* dm for (m, dm) in zip(_GT_M, d.moments)])
    load === nothing || (trib = load(beam))
    loads = Asap.AbstractLoad[trib, LineLoad(beam, [0.0, 0.0, -1.0e3]), NodeForce(n3, [1.0e3, 0.0, 0.0])]
    m = Model([n1, n2, n3, n4], Asap.FrameElement[c1, beam, c2], loads)
    process!(m)
    return m, [loads, loads[1:1]], _gm_rows(m, 1, 3)
end

@testset "A-9 G5b: TributaryLoad profile seeds" begin
    @testset "finite differences: $(keys(d))" for d in (
            _GT_D,
            (; positions = _GT_D.positions), (; widths = _GT_D.widths),
            (; moment_positions = _GT_D.moment_positions), (; moments = _GT_D.moments))
        full = merge((pressure = 0.0, positions = zeros(5), widths = zeros(5), moment_positions = zeros(3),
                      moments = fill((0.0, 0.0, 0.0), 3)), d)
        build(t = 0.0, _ = nothing) = _gt_model(t, full)
        dU, dU_fd, dD, dD_fd, U, D0 = _gm_check(build, nothing, m -> ParameterSeed(loads = [m.loads[1] => d]))
        @test maximum(abs, dD_fd) > 1e-3 * maximum(abs, D0)
        @test _gm_close(dU, dU_fd, U)
        @test _gm_close(dD, dD_fd, D0)
        @test _gm_close_defl(dD, dD_fd, D0, build()[3])
    end

    @testset "segments of zero or uniform intensity keep their derivative" begin
        # Widths 0 at both ends of the last segment and equal on the first two: the
        # kernels skip a segment of ~zero load and a triangular part of ~zero rise, which
        # must not drop a nonzero derivative (`_nonzero_part`).
        w0 = [0.8, 0.8, 0.8, 0.0, 0.0]
        d = (; widths = [0.2, -0.1, 0.3, 0.4, 0.25])
        full = merge((pressure = 0.0, positions = zeros(5), moment_positions = zeros(3),
                      moments = fill((0.0, 0.0, 0.0), 3)), d)
        # Widths cannot go below 0, so this is a forward difference: U and D are affine in
        # the widths (the geometry is fixed), so it has no truncation error at any step.
        m, basis, rows = _gt_model(0.0, full; w0)
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        rm = recovery_map(m, f, rows, basis)
        D0 = demands!(zeros(length(rows), length(basis)), rm, f, U)
        seeds = [ParameterSeed(loads = [m.loads[1] => d])]
        dU = displacement_tangent(m, f, U, basis, seeds)
        dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
        h = 1e-3
        Up, Dp = _gm_UD((t, _) -> _gt_model(t, full; w0), h, nothing)
        @test _gm_close(dU[:, :, 1], (Up .- U) ./ h, U)
        @test _gm_close(dD[:, :, 1], (Dp .- D0) ./ h, D0)
        @test _gm_close_defl(dD[:, :, 1], (Dp .- D0) ./ h, D0, rows)
    end

    @testset "with a node seed" begin
        # The profile seed and a move of the beam's end together (the strip_split use).
        dn3 = (0.5, -0.3, 0.2)
        buildn(t = 0.0, _ = nothing) = _gt_model(t, _GT_D; dn3)
        seed(m) = ParameterSeed(nodes = [m.nodes[3] => dn3], loads = [m.loads[1] => _GT_D])
        dU, dU_fd, dD, dD_fd, U, D0 = _gm_check(buildn, nothing, seed)
        @test _gm_close(dU, dU_fd, U)
        @test _gm_close(dD, dD_fd, D0)
        @test _gm_close_defl(dD, dD_fd, D0, buildn()[3])
    end

    @testset "a scalar seed is the pressure-only seed" begin
        m, basis, rows = _gt_model()
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        rm = recovery_map(m, f, rows, basis)
        s1 = [ParameterSeed(loads = [m.loads[1] => 7.0])]
        s2 = [ParameterSeed(loads = [m.loads[1] => (; pressure = 7.0)])]
        dU1 = displacement_tangent(m, f, U, basis, s1); dU2 = displacement_tangent(m, f, U, basis, s2)
        @test dU1 == dU2
        @test demand_tangent(m, f, rm, U, dU1, basis, s1) == demand_tangent(m, f, rm, U, dU2, basis, s2)
        @test isempty(s2[1]._profiles)
        # And the scalar seed is the pressure derivative (central difference in p).
        dD = demand_tangent(m, f, rm, U, dU1, basis, s1)
        dp = (pressure = 7.0, positions = zeros(5), widths = zeros(5), moment_positions = zeros(3),
              moments = fill((0.0, 0.0, 0.0), 3))
        Up, Dp = _gm_UD((t, _) -> _gt_model(t, dp), _GM_H, nothing)
        Um, Dm = _gm_UD((t, _) -> _gt_model(t, dp), -_GM_H, nothing)
        @test _gm_close(dD[:, :, 1], (Dp .- Dm) ./ 2_GM_H, Dp)
        @test _gm_close_defl(dD[:, :, 1], (Dp .- Dm) ./ 2_GM_H, Dp, rows)
    end

    @testset "seed checks" begin
        m, basis, rows = _gt_model()
        trib, line = m.loads[1], m.loads[2]
        @test_throws ArgumentError ParameterSeed(loads = [trib => (; widths = [1.0, 2.0])])        # length
        @test_throws ArgumentError ParameterSeed(loads = [trib => (; moments = [(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)])])
        @test_throws ArgumentError ParameterSeed(loads = [trib => (; spans = zeros(5))])            # unknown key
        @test_throws ArgumentError ParameterSeed(loads = [trib => (; widths = fill(NaN, 5))])       # finite
        @test_throws ArgumentError ParameterSeed(loads = [line => (; pressure = 1.0)])              # not a TributaryLoad
        # Coincident breakpoints seeded apart open a zero-length segment: refused.
        jm, _, _ = _gt_model(; load = beam -> TributaryLoad(beam, [0.0, 0.5, 0.5, 1.0], [1.0, 1.0, 0.5, 0.5], 2.0e3))
        jl = jm.loads[1]
        jf = factor_stiffness(jm)
        jU = solve(jf, load_matrix(jm, jf, [jm.loads]))
        @test_throws ArgumentError displacement_tangent(jm, jf, jU, [jm.loads],
                                                        [ParameterSeed(loads = [jl => (; positions = [0.0, 0.0, 0.1, 0.0])])])
        # Seeded together, the jump moves: accepted.
        @test displacement_tangent(jm, jf, jU, [jm.loads],
                                   [ParameterSeed(loads = [jl => (; positions = [0.0, 0.1, 0.1, 0.0])])]) isa Array
    end
end

# demand_adjoint (area F, derivatives_plan §4.3 item 2): Σ W ⊙ dD for every seed in one
# call. Oracles: the tangent contracted with W (an identity, so to 1e-10), and central
# differences of Σ W ⊙ D along a node move (to the tangent tests' tolerance).
@testset "demand_adjoint: Σ W ⊙ dD" begin
    m, basis, rows = _gm_plan()
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    e1, e2, e5 = m.frame_elements[[1, 2, 5]]
    L = m.loads
    moves = Dict(3 => (0.3, -0.2, 0.1), 4 => (0.0, 0.5, 0.0))
    seeds = [ParameterSeed(nodes = [m.nodes[k] => v for (k, v) in moves]),
             ParameterSeed(frames = [e1 => (; A = 1e-3, Iz = 1e-5), e5 => (; E = 1e9, Iy = 1e-5)]),
             ParameterSeed(loads = [L[2] => [10.0, -5.0, 20.0], L[4] => 50.0, L[7] => 30.0]),
             ParameterSeed(frames = [e2 => (; Iz = 1e-5, J = 1e-5)]),
             ParameterSeed(frames = [m.frame_elements[6] => (; A = 1e-3, Iy = 1e-5)])]   # support 7's column
    W = reshape(sin.(1:length(rows) * length(basis)) .* 1e-3, length(rows), length(basis))
    nf = count(r -> r.quantity in Asap._FORCE_ROWS, rows)
    dD = demand_tangent(m, f, rm, U, displacement_tangent(m, f, U, basis, seeds), basis, seeds)
    ref = [sum(W .* dD[:, :, j]) for j in eachindex(seeds)]
    g = demand_adjoint(m, f, rm, U, W, basis, seeds)
    @test minimum(abs, ref) > 0
    # The reaction rows' own partial is live for the column seed (else that term is untested).
    @test maximum(abs, dD[nf .+ (1:6), :, 5] .- (rm._R * displacement_tangent(m, f, U, basis, seeds)[:, :, 5])[nf .+ (1:6), :]) > 0
    @test isapprox(g, ref; rtol = 1e-10)
    # Each term alone: weights on one row kind at a time.
    for keep in (1:nf, nf .+ (1:6), nf .+ (7:12), (nf + 13):length(rows))
        Wk = zero(W); Wk[keep, :] .= W[keep, :]
        gk = demand_adjoint(m, f, rm, U, Wk, basis, seeds)
        @test isapprox(gk, [sum(Wk .* dD[:, :, j]) for j in eachindex(seeds)];
                       rtol = 1e-10, atol = 1e-12 * maximum(abs, ref))
    end
    # Central differences of J = Σ W ⊙ D along the node seed.
    _, Dp = _gm_UD(_gm_plan, _GM_H, moves)
    _, Dm = _gm_UD(_gm_plan, -_GM_H, moves)
    fd = (sum(W .* Dp) - sum(W .* Dm)) / 2_GM_H
    @test isapprox(g[1], fd; rtol = 1e-6)
    @test_throws DimensionMismatch demand_adjoint(m, f, rm, U, W[1:end - 1, :], basis, seeds)
end

# Section seeds on `:deflection` rows (area F, derivatives_plan §4.3 item 3): central
# differences of a rebuilt portal whose beam section moves by t·d, Bernoulli–Euler and
# Timoshenko (the shear sag, `_add_shear_sag!`), fixed and released, every load type.
const _GS_D = (; E = 2e9, G = 1e9, A = 1e-3, Iz = 1e-5, Iy = 2e-5, J = 1e-5, Ay = 1e-3, Az = 2e-3)

function _gs_model(t = 0.0; timo = false, release = :fixedfixed)
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([0.0, 0.0, 3.0], :free)
    n3 = Node([5.0, 1.5, 3.2], :free);  n4 = Node([5.0, 1.5, 0.0], :fixed)
    d = _GS_D
    sec = Section(; A = 0.012 + t * d.A, E = 200e9 + t * d.E, G = 77e9 + t * d.G, Iz = 1.1e-4 + t * d.Iz,
                  Iy = 2.3e-4 + t * d.Iy, J = 1.6e-4 + t * d.J, ρ = 7850.0,
                  Ay = timo ? 0.006 + t * d.Ay : Inf, Az = timo ? 0.005 + t * d.Az : Inf)   # Inf + t·d = Inf
    c1, c2 = Element(n1, n2, _GM_COL), Element(n4, n3, _GM_COL)
    beam = Element(n2, n3, sec; release)
    loads = Asap.AbstractLoad[_gm_member_loads(beam)..., NodeForce(n3, [1.0e3, 0.0, 0.0])]
    m = Model([n1, n2, n3, n4], Asap.FrameElement[c1, beam, c2], loads)
    process!(m)
    return m, [loads, loads[1:2]], _gm_rows(m, 1, 3)
end

@testset "deflection rows under section seeds" begin
    @testset "$(timo ? "Timoshenko" : "Bernoulli–Euler"), $release" for timo in (false, true),
            release in (:fixedfixed, :freefixed)
        build(t = 0.0, _ = nothing) = _gs_model(t; timo, release)
        d = timo ? _GS_D : Base.structdiff(_GS_D, (; Ay = 0, Az = 0))   # infinite on Bernoulli–Euler
        seed(m) = ParameterSeed(frames = [m.frame_elements[2] => d])
        dU, dU_fd, dD, dD_fd, U, D0 = _gm_check(build, nothing, seed)
        @test _gm_close(dU, dU_fd, U)
        @test _gm_close(dD, dD_fd, D0)
        @test _gm_close_defl(dD, dD_fd, D0, build()[3])
    end
end

# Shell and `:cut` rows (area F, derivatives_plan §4.3 item 4): central differences of a
# rebuilt indeterminate plate (fixed on x = 0 and y = 0), every shell quantity in the
# material frame (A-497), both sides of a cut at x = 2, reactions; per-cell unit basis plus a
# full-floor AreaLoad. Node `k` moves by t·moves[k]; elements in `thick` by t·(dt, dE);
# the full-floor pressure by t·dp. Each row kind is checked at its own scale. Cut 3 is the
# right side split into bands y < 1.5, 1.5–3.4, > 3.4 (parts, A-202/A-265): its part rows
# against central differences too, and their tangents sum to the whole right side's.
const _GP_XS = [0.0, 0.7, 2.0, 3.1, 4.4, 5.2]
const _GP_YS = [0.0, 0.9, 1.5, 2.6, 3.4, 5.0]
# A cut row sums element forces K_e·u_e far larger than the row (they cancel across the
# side), so a step of 1e-6 leaves round-off of ~5e-6 of the row scale in the difference
# (measured: error ∝ 1/h between 1e-6 and 1e-4); at 1e-4 the O(h²) truncation is smaller.
const _GP_H = 1e-4

function _gp_plate(t = 0.0; moves = Dict{Int, NTuple{3, Float64}}(), thick = Int[], dte = (0.0, 0.0), dp = 0.0)
    nx = length(_GP_XS)
    grid = [Node(collect((x, y, 0.0) .+ t .* get(moves, i + nx * (j - 1), (0.0, 0.0, 0.0))),
                 x == 0.0 || y == 0.0 ? :fixed : :free)
            for (i, x) in enumerate(_GP_XS), (j, y) in enumerate(_GP_YS)]
    sh = ShellTri3[]
    for i in 1:nx - 1, j in 1:length(_GP_YS) - 1
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        for tri in ((a, b, c), (a, c, d))
            k = length(sh) + 1
            th, E = k in thick ? (0.2 + t * dte[1], 30e9 + t * dte[2]) : (0.2, 30e9)
            push!(sh, ShellTri3(tri, ShellSection(; t = th, E = E, ν = 0.2, ρ = 0.0)))
        end
    end
    m = Model(vec(grid), sh, AbstractLoad[]); process!(m)
    cent(s) = sum(collect(n.position) for n in s.nodes) ./ 3
    xs0 = [_GP_XS[i] for i in 1:nx, j in eachindex(_GP_YS)]                 # undeformed, for the cut
    cutn = findall(==(2.0), vec(xs0))
    side(right) = [e for (e, s) in enumerate(sh) if (sum(xs0[findfirst(x -> x === n, m.nodes)] for n in s.nodes) / 3 > 2.0) == right]
    band(e) = (y = sum(_GP_YS[(findfirst(x -> x === n, m.nodes) - 1) ÷ nx + 1] for n in sh[e].nodes) / 3;
               y < 1.5 ? 1 : y < 3.4 ? 2 : 3)
    cuts = [ShellCut(cutn, side(true), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ShellCut(cutn, side(false), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ShellCut(cutn, side(true), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0); part = band.(side(true)))]
    cells = [filter(s -> cent(s)[2] < 2.6, sh), filter(s -> cent(s)[2] > 2.6, sh)]
    basis = cell_unit_basis(m, cells)
    push!(basis, AbstractLoad[AreaLoad(sh, 3.0e3 + t * dp)])
    rows = RecoveryRow[]
    for e in (1, 14, 23, 37, 50), q in Asap._SHELL_ROWS        # material frame (A-497)
        push!(rows, RecoveryRow(q, e, 0, 0.0))
    end
    append!(rows, [RecoveryRow(:cut, c, k, 0.0) for c in 1:2 for k in 1:3])
    append!(rows, [RecoveryRow(:cut, 3, k, 0.0, p) for p in 1:3 for k in 1:3])
    append!(rows, [RecoveryRow(:reaction, i, k, 0.0) for i in (2, 8, 13) for k in 1:6
                   if !m.nodes[i].dof[k]])
    return m, basis, rows, cuts
end

function _gp_D(t; kw...)
    m, basis, rows, cuts = _gp_plate(t; kw...)
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    return demands!(zeros(length(rows), length(basis)), recovery_map(m, f, rows, basis; cuts), f, U)
end

@testset "shell and :cut rows: tangent and adjoint against central differences" begin
    cases = (
        ("in-plane node moves (cut and side nodes)", (; moves = Dict(9 => (0.3, -0.2, 0.0), 15 => (0.0, 0.4, 0.0), 16 => (-0.25, 0.1, 0.0)))),
        ("thickness and E", (; thick = [3, 14, 15, 23, 40], dte = (0.01, 2e9))),
        ("pressure of the full-floor load", (; dp = 500.0)),
        ("all at once", (; moves = Dict(22 => (0.2, 0.3, 0.0)), thick = [14, 37], dte = (0.02, -1e9), dp = 200.0)))
    @testset "$name" for (name, kw) in cases
        m, basis, rows, cuts = _gp_plate(; kw...)
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        rm = recovery_map(m, f, rows, basis; cuts)
        nodes = [m.nodes[k] => v for (k, v) in get(kw, :moves, Dict{Int, NTuple{3, Float64}}())]
        shs = [m.shell_elements[e] => iso_seed(m.shell_elements[e].section; dt = kw.dte[1], dE = kw.dte[2], E = 30e9) for e in get(kw, :thick, Int[])]
        lds = get(kw, :dp, 0.0) == 0.0 ? [] : [basis[end][1] => kw.dp]
        seeds = [ParameterSeed(nodes = nodes, shells = shs, loads = lds)]
        dU = displacement_tangent(m, f, U, basis, seeds)
        dD = demand_tangent(m, f, rm, U, dU, basis, seeds)[:, :, 1]
        # dU itself on the basis path (area F item 10: shell seeds, every basis column).
        Uh(t) = (r = _gp_plate(t; kw...); fh = factor_stiffness(r[1]); solve(fh, load_matrix(r[1], fh, r[2])))
        dU_fd = (Uh(_GP_H) .- Uh(-_GP_H)) ./ 2_GP_H
        @test maximum(abs, dU_fd) > 0
        @test _gm_close(dU[:, :, 1], dU_fd, U)
        Dp, Dm = _gp_D(_GP_H; kw...), _gp_D(-_GP_H; kw...)
        fd = (Dp .- Dm) ./ 2_GP_H
        for kind in (r -> r.quantity in Asap._SHELL_ROWS, r -> r.quantity === :cut && r.part == 0,
                     r -> r.part > 0, r -> r.quantity === :reaction)
            sel = findall(kind, rows)
            @test maximum(abs, fd[sel, :]) > 1e-6 * maximum(abs, Dp[sel, :])
            @test _gm_close(dD[sel, :], fd[sel, :], Dp[sel, :])
        end
        whole = findall(r -> r.quantity === :cut && r.target == 1, rows)
        parts = [findall(r -> r.part == p, rows) for p in 1:3]
        @test maximum(abs, dD[parts[1], :] .+ dD[parts[2], :] .+ dD[parts[3], :] .- dD[whole, :]) <=
              1e-9 * maximum(abs, dD[vcat(parts...), :])
        W = reshape(cos.(1:length(rm.C)), size(rm.C))
        @test demand_adjoint(m, f, rm, U, W, basis, seeds)[1] ≈ sum(W .* dD) rtol = 1e-10
    end
    @testset "out-of-plane node move: shell rows; refused on :cut rows" begin
        kw = (; moves = Dict(16 => (0.1, 0.0, 0.3), 22 => (0.0, 0.0, -0.2)))
        m, basis, rows, cuts = _gp_plate(; kw...)
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        sel = findall(r -> r.quantity in Asap._SHELL_ROWS, rows)
        rm = recovery_map(m, f, rows[sel], basis)
        seeds = [ParameterSeed(nodes = [m.nodes[k] => v for (k, v) in kw.moves])]
        dD = demand_tangent(m, f, rm, U, displacement_tangent(m, f, U, basis, seeds), basis, seeds)[:, :, 1]
        Dp, Dm = _gp_D(_GP_H; kw...)[sel, :], _gp_D(-_GP_H; kw...)[sel, :]
        @test _gm_close(dD, (Dp .- Dm) ./ 2_GP_H, Dp)
        rmc = recovery_map(m, f, rows, basis; cuts)
        @test_throws ArgumentError demand_tangent(m, f, rmc, U, zeros(length(solve_dofs(f)), length(basis), 1), basis, seeds)
    end
end

# compliance_gradient (area F, derivatives_plan §4.3 item 5): c_b = F_bᵀ u_b, self-adjoint.
# Oracle: central differences of c on rebuilt models (frames: node, section and load
# seeds; shells: in-plane node moves, thickness and E, pressure).
_gm_compliance(m, f, basis, U) = vec(sum(load_matrix(m, f, basis) .* U; dims = 1))

@testset "compliance_gradient against central differences" begin
    function c_of(build, t)
        r = build(t)
        m, basis = r[1], r[2]
        f = factor_stiffness(m)
        return _gm_compliance(m, f, basis, solve(f, load_matrix(m, f, basis)))
    end
    @testset "frames: node move" begin
        moves = Dict(3 => (0.3, -0.2, 0.1), 6 => (-0.2, 0.3, 0.5))
        m, basis, _ = _gm_plan()
        f = factor_stiffness(m); U = solve(f, load_matrix(m, f, basis))
        g = compliance_gradient(m, f, U, basis, [ParameterSeed(nodes = [m.nodes[k] => v for (k, v) in moves])])
        fd = (c_of(t -> _gm_plan(t, moves), _GM_H) .- c_of(t -> _gm_plan(t, moves), -_GM_H)) ./ 2_GM_H
        @test maximum(abs, fd) > 0
        @test g[:, 1] ≈ fd rtol = 1e-6
    end
    @testset "frames: section and member-load seeds (portal)" begin
        for timo in (false, true)
            d = timo ? _GS_D : Base.structdiff(_GS_D, (; Ay = 0, Az = 0))
            m, basis, _ = _gs_model(; timo)
            f = factor_stiffness(m); U = solve(f, load_matrix(m, f, basis))
            g = compliance_gradient(m, f, U, basis, [ParameterSeed(frames = [m.frame_elements[2] => d])])
            fd = (c_of(t -> _gs_model(t; timo), _GM_H) .- c_of(t -> _gs_model(t; timo), -_GM_H)) ./ 2_GM_H
            @test g[:, 1] ≈ fd rtol = 1e-6
        end
        # A LineLoad magnitude seed: c is quadratic in the load, dc/dλ = 2c at λ = 1 for
        # a seed equal to the load itself on a column that holds only that load.
        m, _, _ = _gs_model()
        line = m.loads[1]
        basis = [Asap.AbstractLoad[line]]
        f = factor_stiffness(m); U = solve(f, load_matrix(m, f, basis))
        g = compliance_gradient(m, f, U, basis, [ParameterSeed(loads = [line => collect(line.value)])])
        @test g[1, 1] ≈ 2 * _gm_compliance(m, f, basis, U)[1] rtol = 1e-10
    end
    @testset "shells: $name" for (name, kw) in (
            ("in-plane node moves", (; moves = Dict(9 => (0.3, -0.2, 0.0), 16 => (-0.25, 0.1, 0.0)))),
            ("out-of-plane node move", (; moves = Dict(22 => (0.0, 0.1, 0.3)))),
            ("thickness and E", (; thick = [3, 14, 15, 23, 40], dte = (0.01, 2e9))),
            ("pressure", (; dp = 500.0)))
        m, basis, _, _ = _gp_plate(; kw...)
        f = factor_stiffness(m); U = solve(f, load_matrix(m, f, basis))
        nodes = [m.nodes[k] => v for (k, v) in get(kw, :moves, Dict{Int, NTuple{3, Float64}}())]
        shs = [m.shell_elements[e] => iso_seed(m.shell_elements[e].section; dt = kw.dte[1], dE = kw.dte[2], E = 30e9) for e in get(kw, :thick, Int[])]
        lds = get(kw, :dp, 0.0) == 0.0 ? [] : [basis[end][1] => kw.dp]
        g = compliance_gradient(m, f, U, basis, [ParameterSeed(nodes = nodes, shells = shs, loads = lds)])
        # Five-point stencil, h = 1e-3 (O(h⁴)): on the out-of-plane move the central
        # difference bottoms out at ~2e-6 (h² truncation above h = 3e-4, round-off below;
        # measured), above the 1e-6 tolerance; the stencil reaches ~3e-7.
        cp(t) = c_of(τ -> _gp_plate(τ; kw...), t)
        h = 1e-3
        fd = (.-cp(2h) .+ 8 .* cp(h) .- 8 .* cp(-h) .+ cp(-2h)) ./ 12h
        @test maximum(abs, fd) > 0
        @test isapprox(g[:, 1], fd; rtol = 1e-6, atol = 1e-6 * maximum(abs, fd))
    end
end

# Area F item 10: profile seeds through every adjoint. Oracles: the profile-seed tangents
# (FD-checked in "A-9 G5b") contracted with weights (1e-10), and central differences of
# the compliance (rtol 1e-6, as the compliance testset).
@testset "profile seeds through the adjoints (area F)" begin
    dn3 = (0.5, -0.3, 0.2)
    m, basis, rows = _gt_model()
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    seeds = [ParameterSeed(loads = [m.loads[1] => _GT_D]),
             ParameterSeed(loads = [m.loads[1] => (; positions = _GT_D.positions)]),
             ParameterSeed(loads = [m.loads[1] => (; widths = _GT_D.widths)]),
             ParameterSeed(loads = [m.loads[1] => (; moment_positions = _GT_D.moment_positions, moments = _GT_D.moments)]),
             ParameterSeed(nodes = [m.nodes[3] => dn3], loads = [m.loads[1] => _GT_D])]
    dU = displacement_tangent(m, f, U, basis, seeds)
    dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
    close(g, ref) = isapprox(g, ref; rtol = 1e-10, atol = 1e-10 * maximum(abs, ref))
    # Basis displacement adjoint and demand adjoint.
    WU = reshape(cos.(1:length(U)), size(U))
    @test close(displacement_adjoint(m, f, U, basis, WU, seeds), [dot(WU, dU[:, :, j]) for j in eachindex(seeds)])
    WD = reshape(sin.(1:length(rm.C)), size(rm.C))
    ref = [dot(WD, dD[:, :, j]) for j in eachindex(seeds)]
    @test minimum(abs, ref) > 0
    @test close(demand_adjoint(m, f, rm, U, WD, basis, seeds), ref)
    # Single-case adjoint on the full load set.
    Asap._first_order_state!(m, "test")
    fs = factor_stiffness(m)
    du = displacement_tangent(m, fs, m.u, seeds)
    w = sin.(1:m.nDOFs)
    @test close(displacement_adjoint(m, fs, m.u, w, seeds), vec(transpose(w) * du))
    # Compliance gradient, full profile seed with and without the node move.
    g = compliance_gradient(m, f, U, basis, seeds[[1, 5]])
    for (j, mv) in enumerate(((0.0, 0.0, 0.0), dn3))
        c(t) = (r = _gt_model(t, _GT_D; dn3 = mv); ff = factor_stiffness(r[1]);
                _gm_compliance(r[1], ff, r[2], solve(ff, load_matrix(r[1], ff, r[2]))))
        fd = (c(_GM_H) .- c(-_GM_H)) ./ 2_GM_H
        @test maximum(abs, fd) > 0
        @test g[:, j] ≈ fd rtol = 1e-6
    end
end
