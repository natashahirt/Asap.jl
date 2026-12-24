using Asap, Test, LinearAlgebra, SparseArrays
using Asap: ShellInternalForces   # internal (0067: not exported)

# A-8 piece 4: ShellTri3 rows of the recovery map (docs/solve_plan.md §2.4, Q6; §6 T2,
# T3). Shell rows are row q of the element's resultant map `Br`, which `global_K!` builds
# in the same call as K (user decision, 9 Dec 2026). Plain SI: m, N, Pa. Oracles:
#   - R·U equals the per-element recovery `ShellInternalForces` on the full displacement,
#     per quantity to the snapshot primary rule (max|Δ| ≤ 1e-12·max|x| over the shells,
#     snapshot/TOLERANCES), for one case and for a batch of per-cell unit cases, with
#     frames, a spring, a rigid link and a membrane-only shell in the model;
#   - independent of `Br`, on every shell and column: N = t·Dps·Bm·d, M = Db·Bb·d
#     (d = R·u_e, today's formulas) and the one-element balance δᵀ·K_local·d = A·Q
#     from the stored K (A-44 piece 4: δ = w linear in x or y, so its curvature,
#     membrane and drilling strains vanish and its shear is constant), ≤ 1e-11;
#   - global equilibrium (A-11 `check_equilibrium`) with the reactions from the rows;
#   - T3: the weighted sum of the unit columns equals one solve under the combined loads;
#   - a membrane-only shell carries no M or Q (its stiffness has none): rows exactly 0;
#   - an `exclude_shells` factor: shell rows exactly 0;
#   - generation: an in-place section edit reaches neither K nor Br until `update!`;
#     after `update!` the old map and factor throw and the rebuilt map follows the new
#     section;
#   - T4 (piece 5): recovery_map and demands! write nothing on the model (the digest
#     `_rm_digest` of test_recovery_map.jl, included before this file); maps and demands
#     from 16 tasks equal the serial ones bitwise. Thread-count independence of the
#     shell rows is in the A-12 script (test_thread_determinism.jl).

const _RS_SEC = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 2e-4, Iy = 3e-4, J = 2.5e-4, ρ = 7850.0)   # m², Pa, Pa, m⁴, m⁴, m⁴, kg/m³
const _RS_Q = (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)

"""A 6 m × 4 m floor (6 × 4 grid, two triangles per bay) on a gentle slope (z = 3 +
0.05x, so the element axes are not the global ones), on four fixed-base corner columns,
with an edge beam along y = 0, a spring at an interior node, a short column whose top is
the master of a rigid link to another interior node, and one membrane-only triangle.
Loads: a pressure on every shell and node forces and moments. Also the four quadrant
cells for `cell_unit_basis`."""
function _rs_floor()
    nx, ny = 6, 4
    z(x) = 3.0 + 0.05x
    grid = [Node([1.0i, 1.0j, z(1.0i)], :free) for i in 0:nx, j in 0:ny]
    shells = ShellTri3[]
    cells = [ShellTri3[] for _ in 1:4]
    for i in 1:nx, j in 1:ny
        a, b, c, d = grid[i, j], grid[i+1, j], grid[i+1, j+1], grid[i, j+1]
        mo = (i, j) == (4, 2)                       # one membrane-only triangle, inside
        s1 = ShellTri3((a, b, c), iso_section(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0, κ = 0.8); membrane_only = mo)
        s2 = ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))
        append!(shells, (s1, s2))
        append!(cells[(i > nx ÷ 2 ? 2 : 1) + (j > ny ÷ 2 ? 2 : 0)], (s1, s2))
    end
    bases = [Node([p[1], p[2], 0.0], :fixed) for p in (grid[1, 1].position, grid[end, 1].position,
                                                       grid[1, end].position, grid[end, end].position)]
    tops = (grid[1, 1], grid[end, 1], grid[1, end], grid[end, end])
    frames = Asap.FrameElement[Element(bases[k], tops[k], _RS_SEC) for k in 1:4]
    for i in 1:nx
        push!(frames, Element(grid[i, 1], grid[i+1, 1], _RS_SEC))
    end
    lb = Node([2.0, 3.0, 0.0], :fixed); lm = Node([2.0, 3.0, 2.7], :free)
    push!(frames, Element(lb, lm, _RS_SEC))
    nodes = [vec(grid); bases; lb; lm]
    loads = AbstractLoad[AreaLoad(shells, 4000.0),
                         NodeForce(grid[3, 3], [1.5e3, -2e3, -8e3]), NodeForce(grid[6, 4], [-1e3, 500.0, -3e3]),
                         NodeMoment(grid[5, 2], [400.0, -300.0, 150.0]), NodeForce(lm, [2e3, 1e3, 0.0])]
    m = Model(nodes, frames, shells, loads)
    add_springs!(m, [Spring(grid[5, 3]; kz = 2e7)])
    links = [RigidLink(lm, grid[3, 4])]
    append!(m.links, links)                 # the model owns its links (0061)
    return m, links, cells
end

"""Every shell row, every reaction row and the spring rows."""
function _rs_rows(m)
    rows = [RecoveryRow(q, t, 0, 0.0) for t in eachindex(m.shell_elements) for q in _RS_Q]
    for (i, n) in enumerate(m.nodes), k in 1:6
        n.dof[k] || push!(rows, RecoveryRow(:reaction, i, k, 0.0))
    end
    append!(rows, [RecoveryRow(:spring_force, 1, k, 0.0) for k in 1:6])
    return rows
end

"""The per-element recovery of every shell row on the full displacement `u`."""
_rs_reference(m, u) = [getfield(ShellInternalForces(m.shell_elements[t], u), q)
                       for t in eachindex(m.shell_elements) for q in _RS_Q]

"""Worst shell error per quantity relative to the snapshot primary rule (≤ 1 passes):
max over shells |Δ| / (1e-12 · max over shells |x|)."""
function _rs_err(D, ref, nsh)
    Dq, Rq = reshape(D, 8, nsh), reshape(ref, 8, nsh)
    return maximum(maximum(abs, Dq[i, :] .- Rq[i, :]) / (1e-12 * maximum(abs, Rq[i, :])) for i in 1:8)
end

"""Independent of `Br`, for every shell: N = A·Bm·d + B·Bb·d, M = B·Bm·d + D·Bb·d (0 for a
membrane-only shell), and A·Q against δᵀ·K_local·d from the stored K, all in element axes
and taken to the material frame by `to_material_frame` (A-497). Returns the worst
error of each relative to the largest |x| of its kind over the floor."""
function _rs_independent(m, Ds, u)
    nsh = length(m.shell_elements)
    D = reshape(Ds, 8, nsh)
    eN = eM = eQ = 0.0; sN = sM = sQ = 0.0
    errs = zeros(3, nsh)
    for (t, el) in enumerate(m.shell_elements)
        d = el.R * u[el.globalID]
        g = zeros(3, 2); Asap._compute_gradN_Ae!(g, el._ecoords_e)
        Bm = zeros(3, 18); Asap._Bmmat!(Bm, g)
        Bb = zeros(3, 18); Asap._Bbmat!(Bb, g)
        S = Asap._element_section(el, Asap._stored_axes(el)...)   # the section in element axes
        N = S.A * Bm * d .+ S.B * Bb * d
        M = el.membrane_only ? zeros(3) : S.B * Bm * d .+ S.D * Bb * d
        Kl = el.R * el.K * el.R'                    # R orthogonal: the stored local K
        δx, δy = zeros(18), zeros(18)
        for i in 1:3
            δx[6(i - 1) + 3] = el._ecoords_e[i, 1]
            δy[6(i - 1) + 3] = el._ecoords_e[i, 2]
        end
        AQ = [δx' * Kl * d, δy' * Kl * d]
        # these are element axes; the rows are in the material frame (A-497)
        Dt = to_material_frame(el, vcat(N, M, AQ ./ el.area))
        errs[:, t] = [maximum(abs, D[1:3, t] .- Dt[1:3]), maximum(abs, D[4:6, t] .- Dt[4:6]),
                      el.area * maximum(abs, D[7:8, t] .- Dt[7:8])]
        sN = max(sN, maximum(abs, N)); sM = max(sM, maximum(abs, M)); sQ = max(sQ, maximum(abs, AQ))
    end
    return maximum(errs[1, :]) / sN, maximum(errs[2, :]) / sM, maximum(errs[3, :]) / sQ
end

@testset "Recovery map: ShellTri3 rows (A-8 piece 4)" begin

    @testset "T2 shells: R·U + C against the per-element recovery and independent formulas" begin
        m, links, cells = _rs_floor()
        Asap._first_order_state!(m, "test")
        rows = _rs_rows(m)
        nsh = length(m.shell_elements)
        basis = Vector{AbstractLoad}[m.loads, cell_unit_basis(m, cells)...]
        f = factor_stiffness(m)
        @test f._G !== nothing
        rm = recovery_map(m, f, rows, basis)
        U = solve(f, load_matrix(m, f, basis))
        D = demands!(zeros(length(rows), length(basis)), rm, f, U)
        X = full_displacements(f, U)
        @test X[:, 1] ≈ m.u rtol = 1e-12
        @test all(rm.C[1:8nsh, :] .== 0.0)          # shell rows: linear, no load term
        si = 1:8nsh
        for j in eachindex(basis)
            @test _rs_err(D[si, j], _rs_reference(m, X[:, j]), nsh) <= 1.0
            eN, eM, eQ = _rs_independent(m, D[si, j], X[:, j])
            @test eN <= 1e-11
            @test eM <= 1e-11
            @test eQ <= 1e-11                       # δᵀ·K_local·d = A·Q
        end
        # The membrane-only triangle: M and Q rows exactly 0 in R (it has no bending or
        # shear stiffness), its N rows not.
        t = findfirst(el -> el.membrane_only, m.shell_elements)
        @test iszero(rm.R[8(t - 1) .+ (4:8), :])
        @test !iszero(rm.R[8(t - 1) .+ (1:3), :])
        # Global equilibrium with the reactions from the rows (column 1, the model's loads).
        for (r, row) in enumerate(rows)
            row.quantity === :reaction && (m.reactions[m.nodes[row.target].globalID[row.k]] = D[r, 1])
        end
        @test (check_equilibrium(m); true)
        # T3: the weighted unit columns equal one solve under the combined pressures.
        w = [1.3, 0.7, 2.1, 0.4]
        comb = [AbstractLoad[AreaLoad(cells[c], w[c]) for c in 1:4]]
        rmc = recovery_map(m, f, rows, comb)
        Dc = demands!(zeros(length(rows), 1), rmc, f, solve(f, load_matrix(m, f, comb)))
        @test maximum(abs.(D[:, 2:5] * w .- Dc[:, 1])) <= 1e-12 * maximum(abs, Dc)
        # demand_tangent refused shell rows while their partial ∂Br/∂p was missing (critic,
        # piece 4); since area F it adds it (`_foreach_shell_partial`), checked against
        # central differences in sensitivity/test_geometry_demand_tangent.jl.
        # Column j does not depend on the number of basis columns.
        rm1 = recovery_map(m, f, rows, basis[3:3])
        @test demands!(zeros(length(rows), 1), rm1, f, U[:, 3:3])[:, 1] == D[:, 3]
    end

    @testset "membrane-only ShellTri3: no M or Q (named result change)" begin
        n = (Node([0.1, -0.2, 0.3], :free), Node([2.1, 0.2, 0.5], :free), Node([0.9, 1.5, -0.4], :free))
        for (i, nd) in enumerate(n)
            nd.globalID = collect(6(i - 1) + 1:6i)
        end
        mo = ShellTri3(n, ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only = true); process!(mo)
        full = ShellTri3(n, ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)); process!(full)
        @test iszero(mo._Br[4:8, :])
        @test mo._Br[1:3, :] ≈ full._Br[1:3, :] rtol = 1e-14
        u = collect(range(-1e-3, 2e-3; length = 18))
        s = ShellInternalForces(mo, u)
        @test (s.Mxx, s.Myy, s.Mxy, s.Qxz, s.Qyz) == (0.0, 0.0, 0.0, 0.0, 0.0)
        # Before piece 4 the kernel returned the full shell's M for this element; it is
        # not small here, so the change is a real one.
        @test norm(full._Br[4:6, :] * u) > 1.0
    end

    @testset "exclude_shells factor: shell rows are 0" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([2.0, 0.0, 0.0], :fixed)
        n3 = Node([0.0, 2.0, 0.0], :fixed); top = Node([0.0, 0.0, 3.0], :free)
        n4 = Node([2.0, 0.0, 3.0], :fixed); n5 = Node([0.0, 2.0, 3.0], :fixed)
        sh = ShellTri3((top, n4, n5), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))
        frames = Asap.FrameElement[Element(n1, top, _RS_SEC), Element(n2, top, _RS_SEC),
                                   Element(n3, top, _RS_SEC)]
        m = Model([n1, n2, n3, top, n4, n5], frames, [sh], AbstractLoad[NodeForce(top, [1e3, 2e3, -3e3])])
        process!(m)
        rows = [RecoveryRow(q, 1, 0, 0.0) for q in _RS_Q]
        fx = factor_stiffness(m; exclude_shells = true)
        rmx = recovery_map(m, fx, rows, [m.loads])
        @test nnz(rmx.R) == 0
        @test demands!(zeros(8, 1), rmx, fx, solve(fx, load_matrix(m, fx, [m.loads]))) == zeros(8, 1)
        f = factor_stiffness(m)                     # with the shell: not 0
        rmf = recovery_map(m, f, rows, [m.loads])
        U = solve(f, load_matrix(m, f, [m.loads]))
        D = demands!(zeros(8, 1), rmf, f, U)
        @test maximum(abs, D) > 1.0
        @test _rs_err(D[:, 1], _rs_reference(m, full_displacements(f, U)[:, 1]), 1) <= 1.0
    end

    @testset "generation: a section edit reaches R only through update!" begin
        m, links, cells = _rs_floor()
        process!(m)
        rows = [RecoveryRow(q, t, 0, 0.0) for t in (1, 7, 20) for q in _RS_Q]
        basis = cell_unit_basis(m, cells)
        f = factor_stiffness(m)
        rm = recovery_map(m, f, rows, basis)
        U = solve(f, load_matrix(m, f, basis))
        D = demands!(zeros(length(rows), 4), rm, f, U)
        # In place, without update!: refused (0060 §2.7; before, K and Br kept the old
        # section and a map built now was the same map).
        for el in m.shell_elements
            s = el.section; k = 0.25 / s.t   # t = 0.25: the isotropic scaling of each field
            el.section = ShellSection(; A = k .* s.A, B = s.B, D = k^3 .* s.D, As = k .* s.As, m = k * s.m, S = s.S, I = k^3 * s.I, t = 0.25)
        end
        @test_throws ArgumentError recovery_map(m, f, rows, basis)
        @test_throws ArgumentError demands!(zeros(length(rows), 4), rm, f, U)
        # update!: the old map and the old factor throw; rebuilt, the rows follow the new
        # section and match the per-element recovery of the new solve.
        update!(m; values_only = true)
        @test_throws ArgumentError demands!(zeros(length(rows), 4), rm, f, U)
        @test_throws ArgumentError recovery_map(m, f, rows, basis)
        refactor!(f, m)
        @test_throws ArgumentError demands!(zeros(length(rows), 4), rm, f, U)
        rm2 = recovery_map(m, f, rows, basis)
        U2 = solve(f, load_matrix(m, f, basis))
        D2 = demands!(zeros(length(rows), 4), rm2, f, U2)
        X2 = full_displacements(f, U2)
        for j in 1:4
            ref = [getfield(ShellInternalForces(m.shell_elements[t], X2[:, j]), q) for t in (1, 7, 20) for q in _RS_Q]
            @test _rs_err(D2[:, j], ref, 3) <= 1.0
        end
        @test maximum(abs.(D2 .- D)) > 1e-3 * maximum(abs, D)   # the section change shows
    end

    @testset "T4 purity and concurrency with shell rows (A-8 piece 5)" begin
        m, links, cells = _rs_floor()
        process!(m)
        rows = _rs_rows(m)
        basis = cell_unit_basis(m, cells)
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        h0 = _rm_digest(m)
        rm = recovery_map(m, f, rows, basis)
        D = demands!(zeros(length(rows), 4), rm, f, U)
        @test _rm_digest(m) == h0                       # nothing on the model written
        Us = [U .* (1 + 0.1k) for k in 0:15]
        serial = [demands!(zeros(length(rows), 4), rm, f, Us[k]) for k in 1:16]
        par = fetch.([Threads.@spawn demands!(zeros(length(rows), 4), rm, f, Us[k]) for k in 1:16])
        @test all(par[k] == serial[k] for k in 1:16)
        maps = fetch.([Threads.@spawn recovery_map(m, f, rows, basis) for _ in 1:16])
        @test all(x.R == rm.R && x.C == rm.C for x in maps)
        @test _rm_digest(m) == h0
    end

    @testset "shell row checks" begin
        m, links, cells = _rs_floor()
        process!(m)
        f = factor_stiffness(m)
        nsh = length(m.shell_elements)
        for row in (RecoveryRow(:Mxx, 0, 0, 0.0), RecoveryRow(:Mxx, nsh + 1, 0, 0.0),
                    RecoveryRow(:Qxz, 1, 2, 0.0), RecoveryRow(:Mxx, 1, 1, 0.0),   # k = 1 deleted (A-497)
                    RecoveryRow(:Nxx, 1, 0, 0.5))
            @test_throws ArgumentError recovery_map(m, f, [row], [m.loads])
        end
        # A coupled ply section (B ≠ 0, the A-20 case): its rows are the Br rows like any
        # ShellTri3, checked against the per-element recovery and the independent N, M, Q.
        ply(t, θ) = (; t, E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, θ, ρ = 0.0, G13 = 7.17e9, G23 = 3.0e9)
        lam = ShellSection([ply(0.03, 0.0), ply(0.02, π / 2)])
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([1.0, 0.0, 0.0], :fixed)
        c = Node([1.0, 1.0, 0.1], :free); d = Node([0.0, 1.0, 0.0], :fixed)
        mc = Model([a, b, c, d], [ShellTri3((a, b, c), lam; material_axis = (1.0, 0.0, 0.0)),
                                  ShellTri3((a, c, d), lam; material_axis = (1.0, 0.0, 0.0))],
                   AbstractLoad[NodeForce(c, [2e2, -1e2, -1e3])])
        process!(mc)
        fc = factor_stiffness(mc)
        rc = [RecoveryRow(q, t, 0, 0.0) for t in 1:2 for q in _RS_Q]
        Uc = solve(fc, load_matrix(mc, fc, [mc.loads]))
        Dc = demands!(zeros(16, 1), recovery_map(mc, fc, rc, [mc.loads]), fc, Uc)
        uc = full_displacements(fc, Uc)[:, 1]
        @test _rs_err(Dc[:, 1], _rs_reference(mc, uc), 2) <= 1.0
        eN, eM, eQ = _rs_independent(mc, Dc[:, 1], uc)
        @test eN <= 1e-11
        @test eM <= 1e-11
        @test eQ <= 1e-11
    end
end
