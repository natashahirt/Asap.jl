#=
Derivatives through the model's rigid links (proposal 0061 §4, §5.4; approved 16 Dec 2026)
==========================================================================================

With links that tie DOFs the solve is on `K_r = TᵀKT`, `u = T u_r`. For a seed that leaves T
unchanged (dT = 0: sections, springs, loads, and node seeds that move a link's two ends
together) every tangent is the unlinked formula projected by `Tᵀ` and expanded by `T`
(0061 §4.1), and a `:cut` row's link term `s·w(x_b)·f_b` adds its own partial (§5.4).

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
1e-6 of the parameter; pass when the best step agrees to 1e-6 of the column's largest entry
(0061 §4.4). Adjoint against tangent (same solves): 1e-10 relative. Tolerances ENGINEERING
JUDGMENT (0061 §4.4).

- D1 static tangent, dT = 0 (thickness with self-weight, spring, live pressure, a rigid
  in-plane move of the whole footprint), single and basis methods;
- D2 adjoint = tangent: a slab-side `:cut` row, a `:u` row on a slave, single and basis;
- D3 self-weight feedback, slab and frames: thickness, column and beam size, each with its
  load partial; dropping the load partial breaks the match;
- D8 (dT = 0) demand tangent on `:cut` rows of both sides and `:reaction` rows at the
  supported master.
Plain SI: m, N, Pa, kg.
=#

using Asap, Test, LinearAlgebra, ForwardDiff

const _LS_G = 9.80665
const _LS_RHO = 2400.0
const _LS_E = 30e9
const _LS_STEPS = (1e-4, 1e-5, 1e-6)
const _LS_FD_RTOL = 1e-6
const _LS_ADJ_RTOL = 1e-10
const _LS_C = (3.0, 3.0)                     # the column
const _LS_H = 0.3                            # grid spacing; footprint half-width 0.3

_ls_sq(b) = (A = b^2, Iz = b^4 / 12, Iy = b^4 / 12, J = 0.1406 * b^4)
_ls_dsq(b) = (A = 2b, Iz = b^3 / 3, Iy = b^3 / 3, J = 4 * 0.1406 * b^3)
_ls_section(b) = (s = _ls_sq(b); Section(; A = s.A, E = _LS_E, G = 12.5e9, Iz = s.Iz, Iy = s.Iy, J = s.J, ρ = 0.0))
_ls_infoot(x, y) = abs(x - _LS_C[1]) <= _LS_H + 1e-9 && abs(y - _LS_C[2]) <= _LS_H + 1e-9

"""
The linked plate. Parameters: slab `t`, column and beam size `bc`, `bb` (square sections,
self-weight `LineLoad`s), spring `k` (`:spring`), live pressure `q`, and `dfp`, an in-plane
move of the footprint (master and its 8 slaves) by the same vector.
Returns a named tuple with the model, its loads and the objects the seeds name.
"""
function _ls_model(column::Symbol; t = 0.25, bc = 0.45, bb = 0.35, k = 4 * _LS_E * (0.45^4 / 12) / 3.5,
                   q = -4.0e3, dfp = (0.0, 0.0))
    xs = 0.0:_LS_H:6.0
    n = length(xs)
    pos(i, j) = (x = xs[i]; y = xs[j]; _ls_infoot(x, y) ? (x + dfp[1], y + dfp[2]) : (x, y))
    grid = Matrix{Node}(undef, n, n)
    for i in 1:n, j in 1:n
        x, y = pos(i, j)
        iscol = abs(xs[i] - _LS_C[1]) < 1e-9 && abs(xs[j] - _LS_C[2]) < 1e-9
        dof = (i == 1 || i == n) ? :pinned :
              (iscol && column === :spring) ? [false, false, false, true, true, false] : :free
        grid[i, j] = Node([x, y, 0.0], dof)
    end
    col = grid[findfirst(x -> abs(x - _LS_C[1]) < 1e-9, xs), findfirst(x -> abs(x - _LS_C[2]) < 1e-9, xs)]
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
        lo = Node([col.position[1], col.position[2], -3.0], :fixed)
        hi = Node([col.position[1], col.position[2], 3.0], :fixed)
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
    links = [RigidLink(col, nd) for nd in nodes
             if nd !== col && nd.position[3] == 0.0 && _ls_infoot(nd.position[1] - dfp[1], nd.position[2] - dfp[2])]
    @assert length(links) == 8
    link!(m, links)
    solve!(m)
    fp = [nd for nd in nodes if nd.position[3] == 0.0 && _ls_infoot(nd.position[1] - dfp[1], nd.position[2] - dfp[2])]
    return (m = m, shells = shells, col = col, sw = sw, live = live, cols = cols, beams = beams,
            mloads = mloads, spring = spring, links = links, fp = fp, ends = ends,
            basis = [dead, AbstractLoad[live]])
end

_ls_centroid(s) = sum(collect(n.position) for n in s.nodes) ./ 3

"""The closed cut around the footprint: cut nodes the 8 slaves, `side` `:column` (the
footprint's triangles) or `:slab` (the rest), O at the column's position before any move
(held, as the derivative holds it), t = x̂."""
function _ls_cut(h, side)
    m = h.m
    slaves = Set(l.nodeB for l in h.links)
    nodes = [i for (i, nd) in enumerate(m.nodes) if nd in slaves]
    c = h.col.position
    infp(s) = (x = _ls_centroid(s); abs(x[1] - c[1]) < _LS_H && abs(x[2] - c[2]) < _LS_H)
    els = [e for (e, s) in enumerate(m.shell_elements) if infp(s) == (side === :column)]
    return ShellCut(nodes, els, (_LS_C[1], _LS_C[2], 0.0), (1.0, 0.0, 0.0))
end

function _ls_rows(h)
    m = h.m
    slave = h.links[3].nodeB
    rows = [RecoveryRow(:cut, c, k, 0.0) for c in 1:2 for k in 1:3]
    push!(rows, RecoveryRow(:u, findfirst(x -> x === slave, m.nodes), 3, 0.0))
    fpel = findfirst(s -> any(x -> x === h.col, s.nodes), m.shell_elements)
    push!(rows, RecoveryRow(:Mxx, fpel, 0, 0.0))
    if h.spring !== nothing
        ic = findfirst(x -> x === h.col, m.nodes)
        push!(rows, RecoveryRow(:reaction, ic, 3, 0.0), RecoveryRow(:reaction, ic, 6, 0.0),
              RecoveryRow(:spring_force, 1, 4, 0.0))
    else
        push!(rows, RecoveryRow(:Mz, 1, 0, 1.0), RecoveryRow(:My, length(m.frame_elements), 0, 0.5))
    end
    return rows
end

"""Everything an FD evaluation reads: full u (single solve), U (basis), D (rows)."""
function _ls_eval(h)
    m = h.m
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, h.basis))
    rm = recovery_map(m, f, _ls_rows(h), h.basis; cuts = [_ls_cut(h, :column), _ls_cut(h, :slab)])
    D = demands!(zeros(length(rm.rows), length(h.basis)), rm, f, U)
    return (u = copy(m.u), U = U, D = D, f = f, rm = rm)
end

"""Best central difference of `F` at `p` over the relative steps, against `an`: the
largest miss relative to the largest analytic entry."""
function _ls_fd_miss(F, p, an; scale = abs(p))
    best = Inf
    for r in _LS_STEPS
        hstep = r * scale
        fd = (F(p + hstep) .- F(p - hstep)) ./ (2hstep)
        best = min(best, maximum(abs, fd .- an) / maximum(abs, an))
    end
    return best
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
            rebuild(sym, v) = sym === :dfpx ? _ls_model(column; dfp = (v, 0.0)) : _ls_model(column; (sym => v,)...)

            du = displacement_tangent(m, f, m.u, seeds)
            dU = displacement_tangent(m, f, U, h.basis, seeds)
            dD = demand_tangent(m, f, rm, U, dU, h.basis, seeds)

            @testset "D1/D3/D8 vs FD: $(P[j][1])" for j in eachindex(P)
                name, _, sym, v, sc = P[j]
                F(x) = _ls_eval(rebuild(sym, x))
                @test _ls_fd_miss(x -> F(x).u, v, du[:, j]; scale = sc) < _LS_FD_RTOL
                @test _ls_fd_miss(x -> F(x).U, v, dU[:, :, j]; scale = sc) < _LS_FD_RTOL
                @test _ls_fd_miss(x -> F(x).D, v, dD[:, :, j]; scale = sc) < _LS_FD_RTOL
                # row by row (a small row must not hide behind a large one)
                for r in axes(dD, 1)
                    maximum(abs, dD[r, :, j]) > 1e-8 * maximum(abs, dD[:, :, j]) || continue
                    @test _ls_fd_miss(x -> F(x).D[r, :], v, dD[r, :, j]; scale = sc) < _LS_FD_RTOL
                end
            end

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

            @testset "D3 the load partial matters" begin
                bare = [ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in h.shells])]
                d = _ls_dsq(0.45)
                column === :members && push!(bare, ParameterSeed(frames = [e => (; A = d.A, Iz = d.Iz, Iy = d.Iy, J = d.J) for e in h.cols]))
                db = displacement_tangent(m, f, U, h.basis, bare)
                @test _ls_fd_miss(x -> _ls_eval(rebuild(:t, x)).U, 0.25, db[:, :, 1]; scale = 0.25) > 1e-3
                column === :members &&
                    @test _ls_fd_miss(x -> _ls_eval(rebuild(:bc, x)).U, 0.45, db[:, :, 2]; scale = 0.45) > 1e-3
            end
        end
    end

    @testset "a seed that moves a slave relative to its master (piece 4)" begin
        h = _ls_model(:spring)
        m = h.m
        f = factor_stiffness(m)
        s = [ParameterSeed(nodes = [h.links[1].nodeB => (1.0, 0.0, 0.0)])]
        @test_throws "piece 4" displacement_tangent(m, f, m.u, s)
        U = solve(f, load_matrix(m, f, h.basis))
        @test_throws "piece 4" displacement_tangent(m, f, U, h.basis, s)
    end
end
