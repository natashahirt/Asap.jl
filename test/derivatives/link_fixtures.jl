#=
The linked p2 plate shared by the 0061 derivative tests (test_link_sensitivities.jl,
test_link_eigen.jl, test_link_stability.jl): its builder, cut, rows, evaluation and
finite-difference helpers, and the Lagrange oracle's constraint matrix.
Plain SI: m, N, Pa, kg.
=#

using Asap, Test, LinearAlgebra, ForwardDiff
using Asap: compliance_gradient   # internal (0067: not exported)

const _LS_G = 9.80665
const _LS_RHO = 2400.0
const _LF_E = 30e9
const _LS_STEPS = (1e-3, 1e-4, 1e-5, 1e-6)   # 1e-3 beyond §4.4: the row round-off floor (test_link_sensitivities.jl header)
const _LF_FD_RTOL = 1e-6
const _LS_ADJ_RTOL = 1e-10
const _LS_C = (3.0, 3.0)                     # the column
const _LS_H = 0.3                            # grid spacing; footprint half-width 0.3

_ls_sq(b) = (A = b^2, Iz = b^4 / 12, Iy = b^4 / 12, J = 0.1406 * b^4)
_ls_dsq(b) = (A = 2b, Iz = b^3 / 3, Iy = b^3 / 3, J = 4 * 0.1406 * b^3)
_ls_section(b) = (s = _ls_sq(b); Section(; A = s.A, E = _LF_E, G = 12.5e9, Iz = s.Iz, Iy = s.Iy, J = s.J, ρ = 0.0))
_ls_infoot(x, y) = abs(x - _LS_C[1]) <= _LS_H + 1e-9 && abs(y - _LS_C[2]) <= _LS_H + 1e-9
_ls_iscol(x, y) = abs(x - _LS_C[1]) < 1e-9 && abs(y - _LS_C[2]) < 1e-9

"""
The linked plate. Parameters: slab `t`, column and beam size `bc`, `bb` (square sections,
self-weight `LineLoad`s), spring `k` (`:spring`), live pressure `q`; `dfp`, an in-plane
move of the footprint (master, its 8 slaves and the column ends) by the same vector (dT = 0);
`sfp`, the slaves' offsets scaled by `1 + sfp` about the master; `dcol`, a move of the master
without its slaves (the column ends follow its in-plane part, so the columns stay vertical:
a tilt inside the frame's vertical band is refused). `relz`: the first link releases its
slave's u_z (a released translation under dT ≠ 0). `rho`: the slab's density (mass and
self-weight); `edges = :all` pins all four edges; `jack` splits each cell along the diagonal
through the column's quadrant (a union-jack mesh: with `edges = :all` the layout has the
square's symmetry, so its modes come in exactly repeated pairs).
Returns a named tuple with the model, its loads and the objects the seeds name.
"""
function _ls_model(column::Symbol; t = 0.25, bc = 0.45, bb = 0.35, k = 4 * _LF_E * (0.45^4 / 12) / 3.5,
                   q = -4.0e3, dfp = (0.0, 0.0), sfp = 0.0, dcol = (0.0, 0.0, 0.0), relz = false,
                   rho = _LS_RHO, edges = :x, jack = false)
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
        dof = (i == 1 || i == n || (edges === :all && (j == 1 || j == n))) ? :pinned :
              (iscol && column === :spring) ? [false, false, false, true, true, false] :
              (iscol && column === :fixed) ? :fixed : :free
        grid[i, j] = Node([x, y, z], dof)
        iscol && (col = grid[i, j])
        infp && !iscol && push!(fp, grid[i, j])
    end
    sec = ShellSection(; t = t, E = _LF_E, ν = 0.2, ρ = rho)
    shells = ShellTri3[]
    for i in 1:(n - 1), j in 1:(n - 1)
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        if jack && (xs[i] + _LS_H / 2 - _LS_C[1]) * (xs[j] + _LS_H / 2 - _LS_C[2]) < 0
            push!(shells, ShellTri3((a, b, d), sec), ShellTri3((b, c, d), sec))
        else
            push!(shells, ShellTri3((a, b, c), sec), ShellTri3((a, c, d), sec))
        end
    end
    sw = AreaLoad(shells, -rho * _LS_G * t)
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
    Asap._first_order_state!(m, "test")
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
        @test _ls_pts_miss(pts, e -> e.u, du[:, j]) < _LF_FD_RTOL
        @test _ls_pts_miss(pts, e -> e.U, dU[:, :, j]) < _LF_FD_RTOL
        @test _ls_pts_miss(pts, e -> e.D, dD[:, :, j]) < _LF_FD_RTOL
        @test _ls_pts_miss(pts, e -> e.c, dc[:, j]) < _LF_FD_RTOL
        for r in axes(dD, 1)
            maximum(abs, dD[r, :, j]) > 1e-8 * maximum(abs, dD[:, :, j]) || continue
            @test _ls_pts_miss(pts, e -> e.D[r, :], dD[r, :, j]) < _LF_FD_RTOL
        end
    end
end

"""C (constraint rows × nDOFs) of the model's links, written from the constraint equations
(not through `rigid_link_transformation` or G)."""
function _le_constraints(m)
    rows = Vector{Float64}[]
    for l in m.links
        gA = l.nodeA.globalID; gB = l.nodeB.globalID
        r = l.nodeB.position .- l.nodeA.position
        # θ × r = (θy rz − θz ry, θz rx − θx rz, θx ry − θy rx)
        cross_coef = ((0.0, r[3], -r[2]), (-r[3], 0.0, r[1]), (r[2], -r[1], 0.0))  # ∂(θ×r)_i/∂θ_j
        for i in 1:6
            l.release[i] && continue
            c = zeros(m.nDOFs)
            c[gB[i]] += 1.0; c[gA[i]] -= 1.0
            if i <= 3
                for j in 1:3
                    c[gA[3 + j]] -= cross_coef[i][j]
                end
            end
            push!(rows, c)
        end
    end
    return permutedims(reduce(hcat, rows))
end

"""The 0061 §4.4 FD rule for an output whose entries can be zero by symmetry: entries with
|an| > 1e-9·`vs`/`sc` (`vs` the output's scale, `sc` the parameter's) by the best step's miss
relative to their largest; the others must not change across that step by more than 1e-9
of `vs` (eigensolver noise is ~1e-10 of it here), reported as that change / (1e-3·`vs`) so
that the one pass bound 1e-6 applies to both. Returns the best step's larger miss."""
function _le_miss(pts, get, an, vs, sc)
    big = abs.(an) .> 1e-9 * vs / sc
    best = Inf
    for (hs, Fp, Fm) in pts
        fd = (get(Fp) .- get(Fm)) ./ (2hs)
        mb = any(big) ? maximum(abs, (fd .- an)[big]) / maximum(abs, an[big]) : 0.0
        mz = all(big) ? 0.0 : maximum(abs, (get(Fp) .- get(Fm))[.!big]) / (1e-3 * vs)
        best = min(best, max(mb, mz))
    end
    return best
end
