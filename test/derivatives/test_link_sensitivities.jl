#=
Derivatives through the model's rigid links (proposal 0061 §4, §5.4; approved 16 Dec 2026)
==========================================================================================

With links that tie DOFs the solve is on `K_r = TᵀKT`, `u = T u_r`. For a seed that leaves T
unchanged (dT = 0: sections, springs, loads, and node seeds that move a link's two ends
together) every tangent is the unlinked formula projected by `Tᵀ` and expanded by `T`
(0061 §4.1), and a `:cut` row's link term `s·w(x_b)·f_b` adds its own partial (§5.4). A node
seed that moves a slave relative to its master changes T: `δ = dT u_r`, `−TᵀKδ − dTᵀc` on the
reduced right side, `du = T du_r + δ`, and the adjoint's `−c_λᵀδ − cᵀδ_λ` (§4.2).

Fixture: the audit's p2 layout, a 6 × 6 m plate on a 0.3 m grid with a column at the centre
and a 0.6 m footprint of 8 rigid links (master: the column node), pinned on the edges x = 0
and x = 6. Two columns:
- `:spring`: the master is pinned (translations and θz fixed) with a 4EI/L rotational spring
  (a supported master: its reaction rows read `Gᵀ`);
- `:members`: frame columns below and above the master to fixed ends, and an edge beam along
  the free edge y = 0, each with its self-weight as a `LineLoad`.
Loads: the slab's self-weight `AreaLoad` (p = −ρ g t), the members' self-weight and a live
`AreaLoad` on one quarter (so the column rotates and the spring works); two basis columns (dead, live).

Oracle: central finite differences of the whole pipeline (rebuild the model at p ± h with
its self-weight loads rebuilt, re-link, factor, solve, recover), relative steps 1e-4, 1e-5,
1e-6 of the parameter (0061 §4.4) and 1e-3; pass when the best step agrees to 1e-6 of the
column's largest entry (0061 §4.4). The step 1e-3 is added for the row-by-row check, which
judges a row against its own largest entry, stricter than §4.4: a row whose derivative is
small against its value has a round-off floor `≈ ε·|D_r|/(h·|dD_r|)` above 1e-6 at the §4.4
steps. Measured (gate 20261221-101649, `:members`, footprint moved in x, the cut's x-force
rows: |D_r| = 1.1e5 N, |dD_r| = 25 N/m, step scale 0.3 m): the miss falls as h² (2.2e-5 at
h = 3e-3 m, 2.0e-6 at 9e-4, 1.0e-7 at 3e-4) and then rises as 1/h (1.5e-7 at 9e-5, 6.3e-7 at
3e-5, 2.6e-6 at 9e-6): round-off, not a missing term, and 1.04e-6 at the best §4.4 step on
the gate's EPYC. At 1e-3 (h = 3e-4 m) it is 1.0e-7. A missing term misses at every step
(no h² descent), so the larger step does not hide one; the D3 negative check still fails by
more than 1e-3. Adjoint against tangent (same solves): 1e-10 relative. Tolerances ENGINEERING
JUDGMENT (0061 §4.4).

- D1 static tangent, dT = 0 (thickness with self-weight, spring, live pressure, a rigid
  in-plane move of the whole footprint), single and basis methods;
- D2 adjoint = tangent: a slab-side `:cut` row, a `:u` row on a slave, single and basis;
- D3 self-weight feedback, slab and frames: thickness, column and beam size, each with its
  load partial; dropping the load partial breaks the match;
- D4 dT ≠ 0: the slaves scaled about the master (`sfp`, master fixed) and the master moved in
  plane alone (`dcol`), every output above;
- D5 the zero-offset trap: the master moved vertically. On the level floor every offset has
  `r_z = 0`, which G does not store, and `dr_z ≠ 0`: a dT formed from T's sparsity misses it.
  Evaluated without `:cut` rows (a node seed along a cut side's normal is refused). By the
  plate's mirror symmetry in z the bending outputs (w, θx, θy, Mxx, the vertical reactions,
  the compliance) are even in the move: their derivative is zero, checked as zero (analytic
  and FD) rather than relatively; the in-plane slave translations (δ itself), θz and the
  column moments (`:members`) are odd and checked against FD;
- D8 demand tangent on `:cut` rows of both sides and `:reaction` rows at the supported master
  (the reaction gains `(dTᵀc)[d]` when the seed moves a link: isolated on a fully fixed master,
  where `δ = 0` and the term lives only in the reactions θx, θy), and `compliance_gradient`
  (`−2δᵀc`), for every parameter.
Plain SI: m, N, Pa, kg.
=#

using Asap, Test, LinearAlgebra, ForwardDiff

const _LS_G = 9.80665
const _LS_RHO = 2400.0
const _LS_E = 30e9
const _LS_STEPS = (1e-3, 1e-4, 1e-5, 1e-6)   # 1e-3 beyond §4.4: the row round-off floor (header)
const _LS_FD_RTOL = 1e-6
const _LS_ADJ_RTOL = 1e-10
const _LS_C = (3.0, 3.0)                     # the column
const _LS_H = 0.3                            # grid spacing; footprint half-width 0.3

_ls_sq(b) = (A = b^2, Iz = b^4 / 12, Iy = b^4 / 12, J = 0.1406 * b^4)
_ls_dsq(b) = (A = 2b, Iz = b^3 / 3, Iy = b^3 / 3, J = 4 * 0.1406 * b^3)
_ls_section(b) = (s = _ls_sq(b); Section(; A = s.A, E = _LS_E, G = 12.5e9, Iz = s.Iz, Iy = s.Iy, J = s.J, ρ = 0.0))
_ls_infoot(x, y) = abs(x - _LS_C[1]) <= _LS_H + 1e-9 && abs(y - _LS_C[2]) <= _LS_H + 1e-9
_ls_iscol(x, y) = abs(x - _LS_C[1]) < 1e-9 && abs(y - _LS_C[2]) < 1e-9

"""
The linked plate. Parameters: slab `t`, column and beam size `bc`, `bb` (square sections,
self-weight `LineLoad`s), spring `k` (`:spring`), live pressure `q`; `dfp`, an in-plane
move of the footprint (master, its 8 slaves and the column ends) by the same vector (dT = 0);
`sfp`, the slaves' offsets scaled by `1 + sfp` about the master; `dcol`, a move of the master
without its slaves (the column ends follow its in-plane part, so the columns stay vertical:
a tilt inside the frame's vertical band is refused). `relz`: the first link releases its
slave's u_z (a released translation under dT ≠ 0).
Returns a named tuple with the model, its loads and the objects the seeds name.
"""
function _ls_model(column::Symbol; t = 0.25, bc = 0.45, bb = 0.35, k = 4 * _LS_E * (0.45^4 / 12) / 3.5,
                   q = -4.0e3, dfp = (0.0, 0.0), sfp = 0.0, dcol = (0.0, 0.0, 0.0), relz = false)
    xs = 0.0:_LS_H:6.0
    n = length(xs)
    grid = Matrix{Node}(undef, n, n)
    fp = Node[]                                    # the slaves, in grid order
    col = nothing
    for i in 1:n, j in 1:n
        x, y, z = xs[i], xs[j], 0.0
        iscol = _ls_iscol(x, y)
        infp = _ls_infoot(x, y)
        if iscol
            x, y, z = x + dfp[1] + dcol[1], y + dfp[2] + dcol[2], dcol[3]
        elseif infp
            x, y = _LS_C[1] + dfp[1] + (1 + sfp) * (x - _LS_C[1]), _LS_C[2] + dfp[2] + (1 + sfp) * (y - _LS_C[2])
        end
        dof = (i == 1 || i == n) ? :pinned :
              (iscol && column === :spring) ? [false, false, false, true, true, false] :
              (iscol && column === :fixed) ? :fixed : :free
        grid[i, j] = Node([x, y, z], dof)
        iscol && (col = grid[i, j])
        infp && !iscol && push!(fp, grid[i, j])
    end
    sec = ShellSection(; t = t, E = _LS_E, ν = 0.2, ρ = _LS_RHO)
    shells = ShellTri3[]
    for i in 1:(n - 1), j in 1:(n - 1)
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, ShellTri3((a, b, c), sec), ShellTri3((a, c, d), sec))
    end
    sw = AreaLoad(shells, -_LS_RHO * _LS_G * t)
    live = AreaLoad(filter(s -> _ls_centroid(s)[1] > _LS_C[1] && _ls_centroid(s)[2] > _LS_C[2], shells), q)
    nodes = vec(grid)
    cols = Element[]; beams = Element[]; mloads = AbstractLoad[]; ends = Node[]
    if column === :members
        lo = Node([_LS_C[1] + dfp[1] + dcol[1], _LS_C[2] + dfp[2] + dcol[2], -3.0], :fixed)
        hi = Node([_LS_C[1] + dfp[1] + dcol[1], _LS_C[2] + dfp[2] + dcol[2], 3.0], :fixed)
        ends = [lo, hi]
        nodes = vcat(nodes, ends)
        cols = [Element(lo, col, _ls_section(bc)), Element(col, hi, _ls_section(bc))]
        beams = [Element(grid[i, 1], grid[i + 1, 1], _ls_section(bb)) for i in 1:(n - 1)]
        for e in cols
            push!(mloads, LineLoad(e, [0.0, 0.0, -_LS_RHO * _LS_G * bc^2]))
        end
        for e in beams
            push!(mloads, LineLoad(e, [0.0, 0.0, -_LS_RHO * _LS_G * bb^2]))
        end
    end
    dead = AbstractLoad[sw; mloads]
    els = vcat(cols, beams)
    m = isempty(els) ? Model(nodes, shells, AbstractLoad[dead; live]) :
                       Model(nodes, els, shells, AbstractLoad[dead; live])
    process!(m)
    spring = nothing
    if column === :spring
        spring = Spring(col; krx = k, kry = k)
        add_springs!(m, [spring])
    end
    links = [RigidLink(col, nd; release = (k == 1 && relz) ? (false, false, true, false, false, false) :
                                          ntuple(_ -> false, 6)) for (k, nd) in enumerate(fp)]
    @assert length(links) == 8
    link!(m, links)
    solve!(m)
    fp = vcat(fp, [col])
    return (column = column, relz = relz, m = m, shells = shells, col = col, sw = sw, live = live, cols = cols, beams = beams,
            mloads = mloads, spring = spring, links = links, fp = fp, ends = ends,
            basis = [dead, AbstractLoad[live]])
end

_ls_centroid(s) = sum(collect(n.position) for n in s.nodes) ./ 3

"""The closed cut around the footprint: cut nodes the 8 slaves, `side` `:column` (the
footprint's triangles) or `:slab` (the rest), O at the column's position before any move
(held, as the derivative holds it), t = x̂. The sides by the triangles' corners: a footprint
triangle has the master as a corner."""
function _ls_cut(h, side)
    m = h.m
    slaves = Set(l.nodeB for l in h.links)
    nodes = [i for (i, nd) in enumerate(m.nodes) if nd in slaves]
    infp(s) = any(x -> x === h.col, s.nodes)
    els = [e for (e, s) in enumerate(m.shell_elements) if infp(s) == (side === :column)]
    return ShellCut(nodes, els, (_LS_C[1], _LS_C[2], 0.0), (1.0, 0.0, 0.0))
end

function _ls_rows(h; cuts = true)
    m = h.m
    slave = h.links[3].nodeB
    rows = cuts ? [RecoveryRow(:cut, c, k, 0.0) for c in 1:2 for k in 1:3] : RecoveryRow[]
    push!(rows, RecoveryRow(:u, findfirst(x -> x === slave, m.nodes), 3, 0.0))
    fpel = findfirst(s -> any(x -> x === h.col, s.nodes), m.shell_elements)
    push!(rows, RecoveryRow(:Mxx, fpel, 0, 0.0))
    if h.spring !== nothing
        ic = findfirst(x -> x === h.col, m.nodes)
        push!(rows, RecoveryRow(:reaction, ic, 3, 0.0), RecoveryRow(:reaction, ic, 6, 0.0),
              RecoveryRow(:spring_force, 1, 4, 0.0))
    elseif h.column === :fixed
        ic = findfirst(x -> x === h.col, m.nodes)
        push!(rows, (RecoveryRow(:reaction, ic, k, 0.0) for k in (3, 4, 5))...)
    else
        push!(rows, RecoveryRow(:Mz, 1, 0, 1.0), RecoveryRow(:My, length(m.frame_elements), 0, 0.5))
    end
    return rows
end

"""Everything an FD evaluation reads: full u (single solve), U (basis), D (rows), the
compliances c (`F_bᵀ u_b`)."""
function _ls_eval(h; cuts = true)
    m = h.m
    f = factor_stiffness(m)
    L = load_matrix(m, f, h.basis)
    U = solve(f, L)
    rm = recovery_map(m, f, _ls_rows(h; cuts), h.basis;
                      cuts = cuts ? [_ls_cut(h, :column), _ls_cut(h, :slab)] : ShellCut[])
    D = demands!(zeros(length(rm.rows), length(h.basis)), rm, f, U)
    return (u = copy(m.u), U = U, D = D, c = vec(sum(L .* U; dims = 1)), f = f, rm = rm)
end

"""The evaluations of `F` at `p ± r·scale` for each relative step r (computed once)."""
_ls_fd_points(F, p, scale) = [(r * scale, F(p + r * scale), F(p - r * scale)) for r in _LS_STEPS]

"""Best central difference over the points `pts` of output `get`, against `an`: the
largest miss relative to the largest analytic entry. An output whose analytic derivative is
exactly zero passes (0) only when a central difference is exactly zero too, else Inf."""
function _ls_pts_miss(pts, get, an)
    best = Inf
    for (hstep, Fp, Fm) in pts
        fd = (get(Fp) .- get(Fm)) ./ (2hstep)
        s = maximum(abs, an)
        best = min(best, s == 0 ? (all(iszero, fd) ? 0.0 : Inf) : maximum(abs, fd .- an) / s)
    end
    return best
end
_ls_fd_miss(F, p, an; scale = abs(p)) = _ls_pts_miss(_ls_fd_points(F, p, scale), identity, an)

"""Rebuild the fixture at parameter `sym = v`."""
function _ls_rebuild(column, sym, v; relz = false)
    sym === :dfpx && return _ls_model(column; dfp = (v, 0.0), relz)
    sym === :sfp && return _ls_model(column; sfp = v, relz)
    sym === :dcolxy && return _ls_model(column; dcol = (0.6v, -0.8v, 0.0), relz)
    sym === :dcolz && return _ls_model(column; dcol = (0.0, 0.0, v), relz)
    return _ls_model(column; (sym => v,)..., relz)
end

"""Each parameter of `P` against central differences: full u, U, D (whole and row by row:
a small row must not hide behind a large one) and the compliances."""
function _ls_check_fd(column, h, f, U, rm, P, dU, du, dD, tag; cuts = true)
    dc = compliance_gradient(h.m, f, U, h.basis, [p[2] for p in P])
    @testset "$tag vs FD: $(P[j][1])" for j in eachindex(P)
        _, _, sym, v, sc = P[j]
        pts = _ls_fd_points(x -> _ls_eval(_ls_rebuild(column, sym, x; relz = h.relz); cuts), v, sc)
        @test _ls_pts_miss(pts, e -> e.u, du[:, j]) < _LS_FD_RTOL
        @test _ls_pts_miss(pts, e -> e.U, dU[:, :, j]) < _LS_FD_RTOL
        @test _ls_pts_miss(pts, e -> e.D, dD[:, :, j]) < _LS_FD_RTOL
        @test _ls_pts_miss(pts, e -> e.c, dc[:, j]) < _LS_FD_RTOL
        for r in axes(dD, 1)
            maximum(abs, dD[r, :, j]) > 1e-8 * maximum(abs, dD[:, :, j]) || continue
            @test _ls_pts_miss(pts, e -> e.D[r, :], dD[r, :, j]) < _LS_FD_RTOL
        end
    end
end

@testset "0061 §4: derivatives through the links" begin
    @testset "linked u is marked solved" begin
        h = _ls_model(:spring)
        @test h.m._T !== nothing
        @test h.m._u_generation == h.m._load_generation
    end

    for column in (:spring, :members)
        @testset "$column" begin
            h = _ls_model(column)
            m = h.m
            ev = _ls_eval(h)
            f, U, rm = ev.f, ev.U, ev.rm
            sec = h.shells[1].section
            # parameters: (name, seed, rebuild keyword, value, scale)
            P = Tuple{String, ParameterSeed, Symbol, Float64, Float64}[]
            push!(P, ("t + self-weight",
                      ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in h.shells],
                                    loads = [h.sw => -_LS_RHO * _LS_G]), :t, 0.25, 0.25))
            push!(P, ("live pressure", ParameterSeed(loads = [h.live => 1.0]), :q, -4.0e3, 4.0e3))
            push!(P, ("footprint moved in x (dT = 0)",
                      ParameterSeed(nodes = [nd => (1.0, 0.0, 0.0) for nd in vcat(h.fp, h.ends)]), :dfpx, 0.0, 0.3))
            push!(P, ("slaves scaled about the master (dT ≠ 0)",
                      ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                             for l in h.links]), :sfp, 0.0, 1.0))
            push!(P, ("master moved in plane (dT ≠ 0)",
                      ParameterSeed(nodes = [nd => (0.6, -0.8, 0.0) for nd in vcat([h.col], h.ends)]), :dcolxy, 0.0, 0.3))
            if column === :spring
                kθ = h.spring.stiffness[4]
                push!(P, ("spring k", ParameterSeed(springs = [h.spring => (0.0, 0.0, 0.0, 1.0, 1.0, 0.0)]), :k, kθ, kθ))
            else
                d = _ls_dsq(0.45)
                push!(P, ("column size + self-weight",
                          ParameterSeed(frames = [e => (; A = d.A, Iz = d.Iz, Iy = d.Iy, J = d.J) for e in h.cols],
                                        loads = [l => (0.0, 0.0, -_LS_RHO * _LS_G * 2 * 0.45) for l in h.mloads[1:2]]),
                          :bc, 0.45, 0.45))
                d = _ls_dsq(0.35)
                push!(P, ("beam size + self-weight",
                          ParameterSeed(frames = [e => (; A = d.A, Iz = d.Iz, Iy = d.Iy, J = d.J) for e in h.beams],
                                        loads = [l => (0.0, 0.0, -_LS_RHO * _LS_G * 2 * 0.35) for l in h.mloads[3:end]]),
                          :bb, 0.35, 0.35))
            end
            seeds = [p[2] for p in P]
            du = displacement_tangent(m, f, m.u, seeds)
            dU = displacement_tangent(m, f, U, h.basis, seeds)
            dD = demand_tangent(m, f, rm, U, dU, h.basis, seeds)
            _ls_check_fd(column, h, f, U, rm, P, dU, du, dD, "D1/D3/D4/D8")

            @testset "D2 adjoint = tangent" begin
                # single method, J = u at a slave DOF (a tied DOF: λ = T λ_r carries it)
                gs = h.links[3].nodeB.globalID[3]
                g = zeros(m.nDOFs); g[gs] = 1.0
                @test isapprox(displacement_adjoint(m, f, m.u, g, seeds), du[gs, :]; rtol = _LS_ADJ_RTOL)
                # basis method
                W = [sin(1.3i + 0.7j) for i in axes(U, 1), j in axes(U, 2)]
                ref = [sum(W .* dU[:, :, j]) for j in eachindex(seeds)]
                @test isapprox(displacement_adjoint(m, f, U, h.basis, W, seeds), ref; rtol = _LS_ADJ_RTOL)
                # demands: a slab-side cut row alone, then every row
                for Wd in (begin w = zeros(size(rm.C)); w[5, :] .= (1.0, -0.4); w end,
                           [cos(0.9i - 0.3j) for i in axes(rm.C, 1), j in axes(rm.C, 2)])
                    ref = [sum(Wd .* dD[:, :, j]) for j in eachindex(seeds)]
                    @test isapprox(demand_adjoint(m, f, rm, U, Wd, h.basis, seeds), ref; rtol = _LS_ADJ_RTOL)
                end
            end

            @testset "D5 the master moved vertically: the zero offset's derivative" begin
                ev0 = _ls_eval(h; cuts = false)
                Pz = [("master moved vertically (r_z = 0, dr_z ≠ 0)", ParameterSeed(nodes = [h.col => (0.0, 0.0, 1.0)]),
                       :dcolz, 0.0, 0.3)]
                sz = [Pz[1][2]]
                dUz = displacement_tangent(m, ev0.f, ev0.U, h.basis, sz)
                duz = displacement_tangent(m, ev0.f, m.u, sz)
                dDz = demand_tangent(m, ev0.f, ev0.rm, ev0.U, dUz, h.basis, sz)
                # the slaves' tied translations move: δ ≠ 0 at a slave in x, y
                @test maximum(abs, duz[[l.nodeB.globalID[1] for l in h.links], 1]) > 0
                pts = _ls_fd_points(x -> _ls_eval(_ls_rebuild(column, :dcolz, x); cuts = false), 0.0, 0.3)
                @test _ls_pts_miss(pts, e -> e.u, duz[:, 1]) < _LS_FD_RTOL
                @test _ls_pts_miss(pts, e -> e.U, dUz[:, :, 1]) < _LS_FD_RTOL
                # rows: odd ones against FD, even ones (zero by symmetry) zero both ways
                Dsc = maximum(abs, ev0.D) / 0.3
                nodd = 0
                for r in axes(dDz, 1)
                    if maximum(abs, dDz[r, :, 1]) > 1e-12 * Dsc
                        nodd += 1
                        @test _ls_pts_miss(pts, e -> e.D[r, :], dDz[r, :, 1]) < _LS_FD_RTOL
                    else
                        @test all(((hs, Fp, Fm),) -> maximum(abs, (Fp.D[r, :] .- Fm.D[r, :]) ./ 2hs) <= 1e-9 * Dsc, pts)
                    end
                end
                @test nodd == (column === :members ? 2 : 0)          # Mz, My of the columns
                dcz = compliance_gradient(m, ev0.f, ev0.U, h.basis, sz)
                @test maximum(abs, dcz) <= 1e-12 * maximum(ev0.c) / 0.3
                @test all(((hs, Fp, Fm),) -> maximum(abs, (Fp.c .- Fm.c) ./ 2hs) <= 1e-9 * maximum(ev0.c) / 0.3, pts)
                Wd = [cos(0.9i - 0.3j) for i in axes(ev0.rm.C, 1), j in axes(ev0.rm.C, 2)]
                @test isapprox(only(demand_adjoint(m, ev0.f, ev0.rm, ev0.U, Wd, h.basis, sz)), sum(Wd .* dDz[:, :, 1]);
                               rtol = _LS_ADJ_RTOL, atol = 1e-12 * Dsc * sum(abs, Wd))
                g = zeros(m.nDOFs); gs = h.links[2].nodeB.globalID[1]; g[gs] = 1.0
                @test isapprox(only(displacement_adjoint(m, ev0.f, m.u, g, sz)), duz[gs, 1]; rtol = _LS_ADJ_RTOL)
                @test abs(duz[gs, 1]) > 0
            end

            @testset "D3 the load partial matters" begin
                bare = [ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in h.shells])]
                d = _ls_dsq(0.45)
                column === :members && push!(bare, ParameterSeed(frames = [e => (; A = d.A, Iz = d.Iz, Iy = d.Iy, J = d.J) for e in h.cols]))
                db = displacement_tangent(m, f, U, h.basis, bare)
                @test _ls_fd_miss(x -> _ls_eval(_ls_rebuild(column, :t, x)).U, 0.25, db[:, :, 1]; scale = 0.25) > 1e-3
                column === :members &&
                    @test _ls_fd_miss(x -> _ls_eval(_ls_rebuild(column, :bc, x)).U, 0.45, db[:, :, 2]; scale = 0.45) > 1e-3
            end
        end
    end
    @testset "fixed master: the reaction's dTᵀc" begin
        h = _ls_model(:fixed)
        m = h.m
        ev = _ls_eval(h)
        P = [("slaves scaled about the master (dT ≠ 0)",
              ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                     for l in h.links]), :sfp, 0.0, 1.0),
             ("master moved in plane (dT ≠ 0)", ParameterSeed(nodes = [h.col => (0.6, -0.8, 0.0)]), :dcolxy, 0.0, 0.3)]
        seeds = [p[2] for p in P]
        du = displacement_tangent(m, ev.f, m.u, seeds)
        dU = displacement_tangent(m, ev.f, ev.U, h.basis, seeds)
        dD = demand_tangent(m, ev.f, ev.rm, ev.U, dU, h.basis, seeds)
        nr = length(ev.rm.rows)
        @test all(j -> maximum(abs, dD[(nr - 1):nr, :, j]) > 0, eachindex(seeds))   # θx, θy reactions move
        _ls_check_fd(:fixed, h, ev.f, ev.U, ev.rm, P, dU, du, dD, "D8 fixed master")
        Wd = [cos(0.9i - 0.3j) for i in axes(ev.rm.C, 1), j in axes(ev.rm.C, 2)]
        @test isapprox(demand_adjoint(m, ev.f, ev.rm, ev.U, Wd, h.basis, seeds),
                       [sum(Wd .* dD[:, :, j]) for j in eachindex(seeds)]; rtol = _LS_ADJ_RTOL)
    end

    @testset "a link that releases a translation (u_z) under dT ≠ 0" begin
        h = _ls_model(:spring; relz = true)
        m = h.m
        ev = _ls_eval(h)
        P = [("slaves scaled about the master (dT ≠ 0)",
              ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                     for l in h.links]), :sfp, 0.0, 1.0),
             ("master moved in plane (dT ≠ 0)", ParameterSeed(nodes = [h.col => (0.6, -0.8, 0.0)]), :dcolxy, 0.0, 0.3)]
        seeds = [p[2] for p in P]
        du = displacement_tangent(m, ev.f, m.u, seeds)
        dU = displacement_tangent(m, ev.f, ev.U, h.basis, seeds)
        dD = demand_tangent(m, ev.f, ev.rm, ev.U, dU, h.basis, seeds)
        _ls_check_fd(:spring, h, ev.f, ev.U, ev.rm, P, dU, du, dD, "released u_z")
        gz = h.links[1].nodeB.globalID[3]                 # the released u_z: a retained DOF
        g = zeros(m.nDOFs); g[gz] = 1.0
        @test isapprox(displacement_adjoint(m, ev.f, m.u, g, seeds), du[gz, :]; rtol = _LS_ADJ_RTOL)
        Wd = [cos(0.9i - 0.3j) for i in axes(ev.rm.C, 1), j in axes(ev.rm.C, 2)]
        @test isapprox(demand_adjoint(m, ev.f, ev.rm, ev.U, Wd, h.basis, seeds),
                       [sum(Wd .* dD[:, :, j]) for j in eachindex(seeds)]; rtol = _LS_ADJ_RTOL)
    end

    @testset "a moved link whose master rotation is tied (zero-offset chain): refused" begin
        # A's rotations are a slave of P (translations released); S coincides with A and is
        # tied to A in translation only. At r = 0 the reduction stores no θ_A entry, so the
        # chain is accepted (0061 §2.3), but a seed moving S makes dT read θ_A, a tied DOF.
        n1 = Node([0.0, 0.0, 0.0], :fixed); P = Node([1.0, 0.0, 0.0], :free)
        A = Node([2.0, 0.0, 0.0], :free); S = Node([2.0, 0.0, 0.0], :free)
        n2 = Node([3.0, 0.0, 0.0], :fixed); n3 = Node([2.0, 1.0, 0.0], :fixed)
        sec = _ls_section(0.3)
        m = Model([n1, P, A, S, n2, n3], Element[Element(n1, P, sec), Element(A, n2, sec), Element(S, n3, sec)],
                  AbstractLoad[NodeForce(P, [0.0, 0.0, -1.0e3])])
        process!(m)
        link!(m, [RigidLink(P, A; release = (true, true, true, false, false, false)),
                  RigidLink(A, S; release = (false, false, false, true, true, true))])
        solve!(m)
        f = factor_stiffness(m)
        @test_throws "chained link at a zero offset" displacement_tangent(m, f, m.u,
                                                                           [ParameterSeed(nodes = [S => (0.0, 1.0, 0.0)])])
        # moving S and A together leaves T unchanged: accepted
        @test size(displacement_tangent(m, f, m.u, [ParameterSeed(nodes = [S => (0.0, 1.0, 0.0), A => (0.0, 1.0, 0.0)])])) == (m.nDOFs, 1)
    end
end
