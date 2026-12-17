using Asap, Test, LinearAlgebra, SparseArrays

# A-8 piece 3: the recovery map D = R·U + C (docs/solve_plan.md §2.4; tests T2, T3, T4).
# Plain SI throughout: m, N, Pa, N·m. Oracles:
#   - T2 demand oracle: every row of R·U + C against the kernels themselves on the solved
#     displacement (`_internal_forces!`, `_deflections!` rotated by the element axes, u,
#     `(S·u − F)[d]`, `−k·u`), for every release type and every member-load type, with
#     springs, a load at a support, an eccentric released member and a shell-only Model; tolerance
#     the snapshot primary rule (snapshot/TOLERANCES): max|Δ| ≤ 1e-12·max|x| per quantity,
#     or ≤ 16·eps·max over the element's forces (quantities that are zero to rounding);
#   - equilibrium (A-11 `check_equilibrium`) with the reactions taken from the rows;
#   - closed forms (AISC Steel Construction Manual, 15th ed., Table 3-23): fixed-fixed beam
#     under UDL (case 15), propped cantilever under UDL (case 12), cantilever with an end
#     point load (case 22), and the torsion cantilever (T = +M₀, Q15);
#   - the A-40 fixture (supported rigid-link master), from hand statics;
#   - T3 superposition: D of a weighted basis equals one solve under the combined loads;
#   - T4 purity and concurrency: a digest of the model is unchanged by recovery_map and
#     demands!; tasks give bitwise the serial result; column j of R·U + C does not depend
#     on the number of basis columns.

const _RM_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)   # m², Pa, Pa, m⁴, m⁴, m⁴, kg/m³
const _RM_EQ = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1.5e-4, ρ = 7850.0)           # Iz = Iy: closed forms
const _RM_RELEASES = (:fixedfixed, :freefixed, :fixedfree, :freefree, :joist)
const _RM_LOADS = (:none, :line, :point, :tributary, :tributary_moment)
const _RM_XI = (0.0, 0.37, 0.5, 1.0)        # 0.37: the point load's position
const _RM_MEASURED = Tuple{Symbol, Symbol, Float64, Float64}[]   # printed after the T2 sets

"""Two fixed-base columns and an inclined, rolled beam (release `rel`, eccentricity
`ecc`) between their tops; node forces and moments at both tops, a force on support `a`
and a spring at `c`; one member load of kind `kind` on the beam."""
function _rm_frame(rel, kind; ecc = nothing)
    a = Node([0.0, 0.0, 0.0], :fixed)
    b = Node([0.0, 0.0, 3.0], :free)
    c = Node([4.0, 1.0, 3.5], :free)
    d = Node([4.0, 1.0, 0.0], :fixed)
    beam = Element(b, c, _RM_SEC; release = rel, eccentricity = ecc)
    beam.Ψ = 0.4
    els = Asap.FrameElement[Element(a, b, _RM_SEC), Element(d, c, _RM_SEC), beam]
    loads = AbstractLoad[NodeForce(b, [2e3, -1e3, -3e3]), NodeForce(c, [-1e3, 2.5e3, 1e3]),
                         NodeMoment(b, [800.0, -500.0, 300.0]), NodeMoment(c, [-400.0, 600.0, 200.0]),
                         NodeForce(a, [150.0, -80.0, -900.0])]
    kind === :line && push!(loads, LineLoad(beam, [300.0, -1200.0, -2000.0]))
    kind === :point && push!(loads, PointLoad(beam, 0.37, [500.0, 1500.0, -2500.0]))
    kind === :tributary && push!(loads, TributaryLoad(beam, [0.0, 0.3, 1.0], [0.5, 1.2, 0.8],
                                                      2000.0, (0.2, 0.3, -1.0)))
    if kind === :tributary_moment       # A-47 3b-5: torque and couples, with a jump
        ms = [(0.3, -0.2, 0.15), (-0.1, 0.25, 0.4), (0.2, 0.05, -0.3), (0.0, 0.1, 0.12)]
        if rel === :freefree            # no torque on a free-free member: drop its axial part
            x = collect(c.position .- b.position) ./ norm(c.position .- b.position)
            ms = [Tuple(collect(m) .- dot(collect(m), x) .* x) for m in ms]
        end
        push!(loads, TributaryLoad(beam, [0.0, 0.3, 1.0], [0.5, 1.2, 0.8], 2000.0, (0.2, 0.3, -1.0);
                                   moment_positions = [0.1, 0.4, 0.4, 0.9], moments = ms))
    end
    m = Model([a, b, c, d], els, loads)
    add_springs!(m, [Spring(c; kx = 4e6, ky = 3e6, kz = 5e6, krx = 1e5, kry = 2e5, krz = 3e5)])
    solve!(m)
    return m
end

"""Every row kind on a frame model: force and deflection rows on every frame element at
`_RM_XI`, `:u` on every node, `:reaction` on every restrained DOF, `:spring_force` on every
spring."""
function _rm_rows(m)
    rows = RecoveryRow[]
    for t in eachindex(m.frame_elements), ξ in _RM_XI
        for q in (:P, :Vy, :Vz, :T, :My, :Mz)
            push!(rows, RecoveryRow(q, t, 0, ξ))
        end
        for k in 1:6
            push!(rows, RecoveryRow(:deflection, t, k, ξ))
        end
    end
    for (i, n) in enumerate(m.nodes), k in 1:length(n.globalID)
        push!(rows, RecoveryRow(:u, i, k, 0.0))
        n.dof[k] || push!(rows, RecoveryRow(:reaction, i, k, 0.0))
    end
    for s in eachindex(m.springs), k in 1:6
        push!(rows, RecoveryRow(:spring_force, s, k, 0.0))
    end
    return rows
end

"""The pure path on the model's own loads: factor, map, U, D and the full displacement."""
function _rm_demands(m, rows; links = RigidLink[], basis = [m.loads])
    f = factor_stiffness(m; links = links)
    rm = recovery_map(m, f, rows, basis)
    U = solve(f, load_matrix(m, f, basis))
    D = demands!(zeros(length(rows), length(basis)), rm, f, U)
    return f, rm, U, D, full_displacements(f, U)
end

"""Each row from the kernels themselves on the full displacement `u` and the loads
`loads`, with `G` the factor's link map (`nothing` without ties)."""
function _rm_reference(m, rows, u, loads, G)
    els = m.frame_elements
    by_el = isempty(els) ? [] : get_elemental_loads(loads, length(els))
    p = zeros(m.nDOFs); pf = zeros(m.nDOFs)
    for l in loads
        l isa Asap.ElementLoad ? Asap.populate_load!(pf, l) : Asap.populate_load!(p, l)
    end
    r = m.S * u .- (p .- pf)
    G === nothing || (r = transpose(G) * r)
    ws = Asap._frame_scratch()
    return map(rows) do row
        q = row.quantity
        q === :u && return u[m.nodes[row.target].globalID[row.k]]
        q === :reaction && return r[m.nodes[row.target].globalID[row.k]]
        if q === :spring_force
            s = m.springs[row.target]
            return -s.stiffness[row.k] * u[s.globalID[row.k]]
        end
        el = els[row.target]
        xs = [row.ξ * el.length]
        u_e = u[el.globalID]
        if q === :deflection
            o = Asap._deflections!(Asap._deflections_out(1), el, u_e, by_el[row.target], xs, ws)
            dx, dy, dz = o.Dx[1], o.Dy[1], o.Dz[1]
            row.k > 3 && return (dx, dy, dz)[row.k - 3]
            lx, ly, lz = el.LCS
            return dx * lx[row.k] + dy * ly[row.k] + dz * lz[row.k]
        end
        o = Asap._internal_forces!(Asap._forces_out(1), el, u_e, by_el[row.target], xs, ws)
        return getfield(o, q)[1]
    end
end

"""Largest error of `D` against `ref` relative to the snapshot primary rule, grouped by
(quantity, target, deflection k): max|Δ| / max(1e-12·max|ref| of the group, 16·eps·max|ref|
over the target's force rows). Pass: ≤ 1. Also returns the largest max|Δ|/max|ref| over
the groups that are not zero to rounding (above that floor), for the record."""
function _rm_err(rows, D, ref)
    groups = Dict{Tuple{Symbol, Int, Int}, Vector{Int}}()
    for (i, r) in enumerate(rows)
        push!(get!(groups, (r.quantity, r.target, r.quantity === :deflection ? 0 : r.k), Int[]), i)
    end
    forcescale = Dict{Int, Float64}()
    for (i, r) in enumerate(rows)
        r.quantity in (:P, :Vy, :Vz, :T, :My, :Mz) || continue
        forcescale[r.target] = max(get(forcescale, r.target, 0.0), abs(ref[i]))
    end
    worst = 0.0; worst_rel = 0.0
    for ((q, t, _), idx) in groups
        Δ = maximum(abs.(D[idx] .- ref[idx]))
        s = maximum(abs.(ref[idx]))
        floor = q in (:P, :Vy, :Vz, :T, :My, :Mz) ? 16eps() * forcescale[t] : 16eps() * s
        worst = max(worst, Δ / max(1e-12 * s, floor, floatmin()))
        s > floor && (worst_rel = max(worst_rel, Δ / s))
    end
    return worst, worst_rel
end

"""A test-only digest of everything reachable from `x` (Float64 bits, integers, symbols,
booleans), skipping the writer's factor slot (a CHOLMOD handle, not model data)."""
function _rm_digest(x, h::UInt = UInt(0), seen = IdDict{Any, Nothing}())
    x isa Float64 && return hash(reinterpret(UInt64, x), h)
    (x isa Union{Integer, Symbol, Bool, Nothing, AbstractString}) && return hash(x, h)
    (x isa Union{Ptr, Function, Module, Type, StiffnessFactor}) && return h
    if !isimmutable(x)
        haskey(seen, x) && return hash(objectid(x), h)
        seen[x] = nothing
    end
    if x isa SparseMatrixCSC
        return _rm_digest((x.m, x.n, x.colptr, x.rowval, x.nzval), h, seen)
    elseif x isa Array
        for i in eachindex(x)
            h = isassigned(x, i) ? _rm_digest(x[i], h, seen) : hash(:undef, h)
        end
        return h
    elseif x isa AbstractDict
        for (k, v) in x
            h = _rm_digest(v, _rm_digest(k, h, seen), seen)
        end
        return h
    end
    for i in 1:nfields(x)
        h = isdefined(x, i) ? _rm_digest(getfield(x, i), h, seen) : hash(:undef, h)
    end
    return h
end

@testset "Recovery map (A-8 piece 3)" begin

    @testset "T2 demand oracle: R·U + C equals the kernels ($rel, $kind)" for rel in _RM_RELEASES,
            kind in _RM_LOADS
        m = _rm_frame(rel, kind)
        rows = _rm_rows(m)
        f, rm, U, D, X = _rm_demands(m, rows)
        ref = _rm_reference(m, rows, X[:, 1], m.loads, nothing)
        err, rel_err = _rm_err(rows, D[:, 1], ref)
        @test err <= 1.0
        push!(_RM_MEASURED, (rel, kind, err, rel_err))
        # Against the writer's state (its own solve, to T1's tolerance).
        ri = findall(r -> r.quantity === :reaction, rows)
        fixed = [m.nodes[r.target].globalID[r.k] for r in rows[ri]]
        @test maximum(abs.(D[ri, 1] .- m.reactions[fixed])) <= 1e-12 * maximum(abs, m.reactions)
        @test X[:, 1] ≈ m.u rtol = 1e-12
        # C carries the member-load terms and the load at support a.
        @test maximum(abs.(D .- rm.R * U)) > 1.0
        # Equilibrium (A-11) with the reactions taken from the rows.
        m.reactions[fixed] = D[ri, 1]
        m.u = X[:, 1]
        @test (check_equilibrium(m); true)
    end

    let w = argmax(x -> x[3], _RM_MEASURED), v = argmax(x -> x[4], _RM_MEASURED)
        println("T2 demand oracle: worst error / tolerance $(w[3]) ($(w[1]), $(w[2])); worst " *
                "max|Δ|/max|x| above the rounding floor $(v[4]) ($(v[1]), $(v[2]))")
    end

    @testset "eccentric released member: rows are member-end forces ($rel)" for rel in (:freefixed, :fixedfree)
        m = _rm_frame(rel, :line; ecc = (0.0, 0.0, 0.2, -0.1))
        rows = _rm_rows(m)
        f, rm, U, D, X = _rm_demands(m, rows)
        ref = _rm_reference(m, rows, X[:, 1], m.loads, nothing)
        err, _ = _rm_err(rows, D[:, 1], ref)
        @test err <= 1.0
        # Member-end forces: forces − R·Q = Teᵀ·(f_m − q) is checked in piece 2; here the
        # released member-end moments of the rows are zero.
        beam = m.frame_elements[3]
        Mrow(q, ξ) = D[findfirst(r -> r.quantity === q && r.target == 3 && r.ξ == ξ, rows), 1]
        ξr = rel === :freefixed ? 0.0 : 1.0
        sc = maximum(abs, beam.forces)
        @test abs(Mrow(:My, ξr)) <= 1e-12 * sc
        @test abs(Mrow(:Mz, ξr)) <= 1e-12 * sc
    end

    @testset "axial offsets throw (C-9)" begin
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([3.0, 0.0, 0.0], :free)
        @test_throws ArgumentError Element(a, b, _RM_SEC; eccentricity = (0.1, 0.0, 0.0, 0.0))
        el = Element(a, b, _RM_SEC)
        m = Model([a, b], Asap.FrameElement[el], AbstractLoad[NodeForce(b, [0.0, 0.0, -1e3])])
        process!(m)
        f = factor_stiffness(m)
        @test recovery_map(m, f, [RecoveryRow(:u, 2, 3, 0.0)], [m.loads]) isa RecoveryMap
        # Set on the field after the factor: the factor-state check refuses every row.
        el.eccentricity = (0.1, 0.0, 0.0, 0.0)
        for (q, k) in ((:My, 0), (:deflection, 3), (:u, 3))
            @test_throws ArgumentError recovery_map(m, f, [RecoveryRow(q, q === :u ? 2 : 1, k, 0.5)], [m.loads])
        end
    end

    @testset "closed form: fixed-fixed beam under UDL (AISC Table 3-23, case 15)" begin
        L = 6.0; w = 1.0e4                       # m, N/m downward
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([L, 0.0, 0.0], :fixed)
        el = Element(a, b, _RM_EQ)
        m = Model([a, b], Asap.FrameElement[el], AbstractLoad[LineLoad(el, [0.0, 0.0, -w])])
        process!(m)
        rows = [RecoveryRow(:My, 1, 0, 0.0), RecoveryRow(:My, 1, 0, 0.5), RecoveryRow(:My, 1, 0, 1.0),
                RecoveryRow(:Mz, 1, 0, 0.5), RecoveryRow(:reaction, 1, 3, 0.0), RecoveryRow(:reaction, 2, 3, 0.0)]
        _, rm, U, DD, _ = _rm_demands(m, rows)
        D = DD[:, 1]
        @test abs(D[1]) ≈ w * L^2 / 12 rtol = 1e-12
        @test abs(D[2]) ≈ w * L^2 / 24 rtol = 1e-12
        @test abs(D[3]) ≈ w * L^2 / 12 rtol = 1e-12
        @test sign(D[1]) == sign(D[3]) == -sign(D[2])
        @test abs(D[4]) <= 1e-12 * w * L^2
        @test D[5] ≈ w * L / 2 rtol = 1e-12
        @test D[6] ≈ w * L / 2 rtol = 1e-12
        @test maximum(abs.(D .- (rm.R * U)[:, 1])) > 1e3        # C: the fixed-end and span terms
    end

    @testset "closed form: propped cantilever under UDL (AISC Table 3-23, case 12)" begin
        L = 5.0; w = 8.0e3
        a = Node([0.0, 0.0, 0.0], :fixed)
        b = Node([L, 0.0, 0.0], [false, false, false, false, true, true])   # pin: θy, θz free
        el = Element(a, b, _RM_EQ)
        m = Model([a, b], Asap.FrameElement[el], AbstractLoad[LineLoad(el, [0.0, 0.0, -w])])
        process!(m)
        rows = [RecoveryRow(:My, 1, 0, 0.0), RecoveryRow(:My, 1, 0, 1.0), RecoveryRow(:reaction, 1, 3, 0.0),
                RecoveryRow(:reaction, 2, 3, 0.0), RecoveryRow(:Vy, 1, 0, 0.0)]
        D = _rm_demands(m, rows)[4][:, 1]
        @test abs(D[1]) ≈ w * L^2 / 8 rtol = 1e-12
        @test abs(D[2]) <= 1e-12 * w * L^2
        @test D[3] ≈ 5w * L / 8 rtol = 1e-12
        @test D[4] ≈ 3w * L / 8 rtol = 1e-12
        @test abs(D[5]) ≈ 5w * L / 8 rtol = 1e-12
    end

    @testset "closed form: cantilever with an end point load (AISC Table 3-23, case 22)" begin
        L = 3.0; P = 5.0e3; E = _RM_EQ.E; I = _RM_EQ.Iz
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([L, 0.0, 0.0], :free)
        el = Element(a, b, _RM_EQ)
        m = Model([a, b], Asap.FrameElement[el], AbstractLoad[NodeForce(b, [0.0, 0.0, -P])])
        process!(m)
        rows = [RecoveryRow(:My, 1, 0, 0.0), RecoveryRow(:deflection, 1, 3, 1.0),
                RecoveryRow(:deflection, 1, 3, 0.5), RecoveryRow(:u, 2, 3, 0.0), RecoveryRow(:reaction, 1, 5, 0.0)]
        D = _rm_demands(m, rows)[4][:, 1]
        @test abs(D[1]) ≈ P * L rtol = 1e-12
        @test D[2] ≈ -P * L^3 / (3E * I) rtol = 1e-12
        @test D[3] ≈ -5P * L^3 / (48E * I) rtol = 1e-12       # P x²(3L − x)/(6EI) at x = L/2
        @test D[4] ≈ D[2] rtol = 1e-14
        @test abs(D[5]) ≈ P * L rtol = 1e-12
    end

    @testset "torsion: cantilever with a tip torque (Q15)" begin
        M0 = 1234.5
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([2.5, 0.0, 0.0], :free)
        el = Element(a, b, _RM_SEC)
        m = Model([a, b], Asap.FrameElement[el], AbstractLoad[NodeMoment(b, [M0, 0.0, 0.0])])
        process!(m)
        rows = [RecoveryRow(:T, 1, 0, ξ) for ξ in (0.0, 0.5, 1.0)]
        push!(rows, RecoveryRow(:reaction, 1, 4, 0.0))
        D = _rm_demands(m, rows)[4][:, 1]
        @test D[1:3] ≈ fill(M0, 3) rtol = 1e-12
        @test D[4] ≈ -M0 rtol = 1e-12
    end

    @testset ":spring_force after an in-place stiffness edit is -stiffness[k]·u (A-41(g))" begin
        m = _rm_frame(:fixedfixed, :line)
        s = m.springs[1]
        s.stiffness .= [8e6, 1e6, 2e6, 4e5, 1e5, 6e5]    # every component changed
        update!(m)
        rows = [RecoveryRow(:spring_force, 1, k, 0.0) for k in 1:6]
        _, _, _, D, X = _rm_demands(m, rows)
        @test D[:, 1] == -s.stiffness .* X[s.globalID, 1]
        solve!(m)                                        # equilibrium reads `stiffness` too
        assert_equilibrium(m)
        @test X[:, 1] ≈ m.u rtol = 1e-12
    end

    @testset "A-40: supported rigid-link master, slave carrying a member" begin
        # Base (fixed) is the master of a link to W 0.5 m away; column W→T 3 m. Loads
        # (1000, 0, −1000) N at T and (0, 0, −2000) N at the slave W. Hand statics about the
        # base: R = (−1000, 0, 3000); M = −Σ r×F, r_T = (0.5, 0, 3): r×F = (0, 3500, 0);
        # r_W = (0.5, 0, 0): r×F = (0, 1000, 0); M = (0, −4500, 0).
        sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-5, Iy = 1e-5, J = 2e-5, ρ = 7850.0)
        base = Node([0.0, 0.0, 0.0], :fixed); W = Node([0.5, 0.0, 0.0], :free)
        T = Node([0.5, 0.0, 3.0], :free)
        col = Element(W, T, sec)
        loads = AbstractLoad[NodeForce(T, [1000.0, 0.0, -1000.0]), NodeForce(W, [0.0, 0.0, -2000.0])]
        m = Model([base, W, T], [col], loads)
        links = [RigidLink(base, W)]
        solve!(m, links)
        rows = _rm_rows(m)
        f, rm, U, D, X = _rm_demands(m, rows; links = links)
        @test f.G !== nothing
        rD(i, k) = D[findfirst(r -> r.quantity === :reaction && r.target == i && r.k == k, rows), 1]
        @test isapprox([rD(1, k) for k in 1:6], [-1000.0, 0.0, 3000.0, 0.0, -4500.0, 0.0];
                       rtol = 1e-12, atol = 1e-9)
        ref = _rm_reference(m, rows, X[:, 1], m.loads, f.G)
        err, _ = _rm_err(rows, D[:, 1], ref)
        @test err <= 1.0
        @test X[:, 1] ≈ m.u rtol = 1e-12
        # The column's base moment from statics: 1000 N over 3 m.
        Mb = [D[findfirst(r -> r.quantity === q && r.ξ == 0.0, rows), 1] for q in (:My, :Mz)]
        @test maximum(abs, Mb) ≈ 3000.0 rtol = 1e-12
        @test minimum(abs, Mb) <= 1e-9
        fixed = [base.globalID[k] for k in 1:6]
        m.reactions[fixed] = [rD(1, k) for k in 1:6]
        @test (check_equilibrium(m); true)
    end

    @testset "rigid links: a free master, slaves carrying loaded members" begin
        # A storey: three fixed-base columns; the tops of two are slaves of a free master
        # at the third (a rigid diaphragm, θz and in-plane translations tied); a beam
        # between the two slaves carries a line load and a point load; lateral load and
        # torque at the master. Rows through G[:, dofs] against the kernels on G·U.
        b1 = Node([0.0, 0.0, 0.0], :fixed); b2 = Node([5.0, 0.0, 0.0], :fixed)
        b3 = Node([2.0, 4.0, 0.0], :fixed)
        s1 = Node([0.0, 0.0, 3.0], :free); s2 = Node([5.0, 0.0, 3.0], :free)
        mt = Node([2.0, 4.0, 3.0], :free)
        beam = Element(s1, s2, _RM_SEC; release = :freefixed)
        els = Asap.FrameElement[Element(b1, s1, _RM_SEC), Element(b2, s2, _RM_SEC),
                                Element(b3, mt, _RM_SEC), beam]
        loads = AbstractLoad[NodeForce(mt, [3e3, -2e3, 0.0]), NodeMoment(mt, [0.0, 0.0, 1.5e3]),
                             LineLoad(beam, [0.0, 0.0, -4e3]), PointLoad(beam, 0.37, [500.0, 0.0, -2e3]),
                             NodeForce(s2, [0.0, 1e3, -1e3])]
        m = Model([b1, b2, b3, s1, s2, mt], els, loads)
        rel = (false, false, true, true, true, false)       # tie x, y, θz only
        links = [RigidLink(mt, s1; release = rel), RigidLink(mt, s2; release = rel)]
        solve!(m, links)
        rows = _rm_rows(m)
        f, rm, U, D, X = _rm_demands(m, rows; links = links)
        @test f.G !== nothing
        ref = _rm_reference(m, rows, X[:, 1], m.loads, f.G)
        err, _ = _rm_err(rows, D[:, 1], ref)
        @test err <= 1.0
        @test X[:, 1] ≈ m.u rtol = 1e-12
        su = findall(r -> r.quantity === :u && r.target in (4, 5) && r.k in (1, 2), rows)
        @test maximum(abs, D[su, 1]) > 1e-6                       # the slaves move
        ri = findall(r -> r.quantity === :reaction, rows)
        fixed = [m.nodes[r.target].globalID[r.k] for r in rows[ri]]
        @test maximum(abs.(D[ri, 1] .- m.reactions[fixed])) <= 1e-12 * maximum(abs, m.reactions)
        m.reactions[fixed] = D[ri, 1]
        @test (check_equilibrium(m); true)
    end

    @testset "no frame elements (shell-only Model): :u and :reaction rows; member rows throw" begin
        # Ported from a TrussModel case (truss types deleted, register A-50): the same
        # checks on the remaining model type without frame elements.
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([2.0, 0.0, 0.0], :fixed)
        n3 = Node([2.0, 1.5, 0.2], :free); n4 = Node([0.0, 1.5, 0.0], :pinned)
        sh = [ShellTri3((n1, n2, n3), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)), ShellTri3((n1, n3, n4), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))]
        m = Model([n1, n2, n3, n4], sh, [NodeForce(n3, [1e3, 2e3, -5e3])])
        solve!(m)
        rows = _rm_rows(m)
        f, rm, U, D, X = _rm_demands(m, rows)
        ref = _rm_reference(m, rows, X[:, 1], m.loads, nothing)
        @test maximum(abs.(D[:, 1] .- ref)) <= 1e-12 * maximum(abs, ref)
        ri = findall(r -> r.quantity === :reaction, rows)
        @test D[ri, 1] ≈ m.reactions[[m.nodes[r.target].globalID[r.k] for r in rows[ri]]] rtol = 1e-12
        @test_throws ArgumentError recovery_map(m, f, [RecoveryRow(:P, 1, 0, 0.0)], [m.loads])
        @test_throws ArgumentError recovery_map(m, f, [RecoveryRow(:u, 3, 7, 0.0)], [m.loads])
    end

    @testset "exclude_shells: reaction rows on S without the shells" begin
        # Three fixed-base columns meet at `top`; a shell joins `top` to two fixed nodes n4,
        # n5 that no frame touches. Without the shells, n4's reaction is only the load on it.
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([2.0, 0.0, 0.0], :fixed)
        n3 = Node([0.0, 2.0, 0.0], :fixed); top = Node([0.0, 0.0, 3.0], :free)
        n4 = Node([2.0, 0.0, 3.0], :fixed); n5 = Node([0.0, 2.0, 3.0], :fixed)
        sh = ShellTri3((top, n4, n5), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))
        frames = Asap.FrameElement[Element(n1, top, _RM_SEC), Element(n2, top, _RM_SEC),
                                   Element(n3, top, _RM_SEC)]
        m = Model([n1, n2, n3, top, n4, n5], frames, [sh],
                  AbstractLoad[NodeForce(top, [1e3, 2e3, -3e3]), NodeForce(n4, [0.0, 0.0, -50.0])])
        process!(m)
        f = factor_stiffness(m; exclude_shells = true)
        rows = [[RecoveryRow(:reaction, 5, k, 0.0) for k in 1:6]; [RecoveryRow(:reaction, 1, k, 0.0) for k in 1:6]]
        rm = recovery_map(m, f, rows, [m.loads])
        U = solve(f, load_matrix(m, f, [m.loads]))
        D = demands!(zeros(12, 1), rm, f, U)[:, 1]
        u = full_displacements(f, U)[:, 1]
        @test D[1:6] == [0.0, 0.0, 50.0, 0.0, 0.0, 0.0]
        p = zeros(m.nDOFs)
        foreach(l -> Asap.populate_load!(p, l), m.loads)
        @test maximum(abs.((m.S * u .- p)[n4.globalID] .- D[1:6])) > 1.0   # the full S differs
        Sf = m.S - Asap.assemble_stiffness(m.shell_elements, m.nDOFs)
        @test D[7:12] ≈ (Sf * u .- p)[n1.globalID] rtol = 1e-12
    end

    @testset "T2 slab on four beams: strip_split columns in the basis (A-47 3b-2)" begin
        # A 6 × 8 m bay at z = 3 m: edge beams 1–4 on the outline's edges 1–4 (y = 0, x = 6,
        # y = 8, x = 0), released in bending at both ends (:joist), on fixed-base columns
        # 5–8 at the corners. Column 1: p₁ = 5 kPa, strips along x; column 2: p₂ = 3 kPa,
        # strips along y; all edges :discontinuous. Model j holds column j as its loads.
        # Hand values (one-way strips, each half to each end; simply supported beams,
        # AISC Table 3-23 case 1): the beams along the strips get nothing; each receiving
        # beam carries w = p·s/2 uniform (s the span between the two receiving beams), end
        # shears wL/2, mid-span moment wL²/8, zero end moments. Column 1: beams 2, 4
        # (L = 8 m, s = 6 m), w = 3p₁, V = 12p₁, M = 24p₁. Column 2: beams 1, 3 (L = 6 m,
        # s = 8 m), w = 4p₂, V = 12p₂, M = 18p₂. Each corner takes one receiving beam end, so
        # each base reaction is Fz = 12p = p·48/4 with no other component (the columns carry
        # axial force only); Σ Fz = p·48 m².
        xy = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        ps = (5.0e3, 3.0e3); axes = ((1.0, 0.0), (0.0, 1.0))
        function slab(j)
            tops = [Node([x, y, 3.0], :free) for (x, y) in xy]
            bases = [Node([x, y, 0.0], :fixed) for (x, y) in xy]
            beams = [Element(tops[i], tops[mod1(i + 1, 4)], _RM_SEC; release = :joist) for i in 1:4]
            els = Asap.FrameElement[beams; [Element(bases[i], tops[i], _RM_SEC) for i in 1:4]]
            splits = [strip_split(xy, beams, [axes[k]], fill(:discontinuous, 4), ps[k]) for k in 1:2]
            m = Model([tops; bases], els, AbstractLoad[splits[j].loads...])
            solve!(m)
            return m, [s.loads for s in splits]
        end
        Ls = (6.0, 8.0, 6.0, 8.0)                               # beam lengths
        ws = ((0.0, 3ps[1], 0.0, 3ps[1]), (4ps[2], 0.0, 4ps[2], 0.0))  # hand w per column
        for j in 1:2
            m, basis = slab(j)
            rows = _rm_rows(m)
            f, rm, U, D, X = _rm_demands(m, rows; basis = basis)
            row(q, t, k, ξ) = D[findfirst(r -> r.quantity === q && r.target == t && r.k == k &&
                                                r.ξ == ξ, rows), j]
            sc = 12.0 * ps[j]                                   # the receiving beams' end shear
            # (c) hand values on the four beams.
            for b in 1:4
                L, w = Ls[b], ws[j][b]
                @test isapprox(abs(row(:Vy, b, 0, 0.0)), w * L / 2; rtol = 1e-12, atol = 1e-12sc)
                @test isapprox(abs(row(:Vy, b, 0, 1.0)), w * L / 2; rtol = 1e-12, atol = 1e-12sc)
                @test isapprox(abs(row(:My, b, 0, 0.5)), w * L^2 / 8; rtol = 1e-12, atol = 1e-12sc)
                for ξ in (0.0, 1.0)
                    @test abs(row(:My, b, 0, ξ)) <= 1e-12 * sc
                end
                for q in (:Vz, :Mz, :T), ξ in (0.0, 0.5, 1.0)
                    @test abs(row(q, b, 0, ξ)) <= 1e-12 * sc
                end
            end
            # (c) base reactions: Fz = 12p at each corner, nothing else; (b) Σ Fz = p·48 m².
            Fz = [row(:reaction, 4 + i, 3, 0.0) for i in 1:4]
            @test all(isapprox.(Fz, sc; rtol = 1e-12))
            @test isapprox(sum(Fz), ps[j] * 48.0; rtol = 1e-12)
            for i in 1:4, k in (1, 2, 4, 5, 6)
                @test abs(row(:reaction, 4 + i, k, 0.0)) <= 1e-12 * sc
            end
            # (d) the model path (TributaryLoads as model loads, solve!): displacements,
            # reactions and every row from the kernels on its u, to the snapshot primary rule.
            @test X[:, j] ≈ m.u rtol = 1e-12
            ri = findall(r -> r.quantity === :reaction, rows)
            fixed = [m.nodes[r.target].globalID[r.k] for r in rows[ri]]
            @test maximum(abs.(D[ri, j] .- m.reactions[fixed])) <= 1e-12 * maximum(abs, m.reactions)
            err, _ = _rm_err(rows, D[:, j], _rm_reference(m, rows, m.u, m.loads, nothing))
            @test err <= 1.0
            # (a) equilibrium (A-11) with the reactions and displacements from column j.
            m.reactions[fixed] = D[ri, j]
            m.u = X[:, j]
            @test (check_equilibrium(m); true)
        end
    end

    @testset "T2 slab on four beams, two axes: Grashof split in the basis (A-47 3b-3)" begin
        # The 3b-2 slab (6 × 8 m, :joist edge beams 1–4 on y = 0, x = 6, y = 8, x = 0, fixed-base
        # corner columns 5–8), one column: p = 5 kPa split along x and y, all edges
        # :discontinuous. Hand values: every x-strip is 6 m and every y-strip 8 m, both
        # pinned–pinned, so the x share is 8⁴/(6⁴ + 8⁴) = 4096/5392 = 256/337 and the y share
        # 81/337 everywhere; each receiving beam carries w = share·p·(half the strip) uniform.
        # Beams 2, 4 (L = 8 m): w = 3p·256/337, V = wL/2 = 12p·256/337, M = wL²/8 = 24p·256/337.
        # Beams 1, 3 (L = 6 m): w = 4p·81/337, V = 12p·81/337, M = 18p·81/337 (simply
        # supported, AISC Table 3-23 case 1). Each corner takes one end of each, so
        # Fz = 12p·(256 + 81)/337 = 12p at every base and Σ Fz = p·48 m².
        xy = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        p = 5.0e3
        tops = [Node([x, y, 3.0], :free) for (x, y) in xy]
        bases = [Node([x, y, 0.0], :fixed) for (x, y) in xy]
        beams = [Element(tops[i], tops[mod1(i + 1, 4)], _RM_SEC; release = :joist) for i in 1:4]
        els = Asap.FrameElement[beams; [Element(bases[i], tops[i], _RM_SEC) for i in 1:4]]
        split = strip_split(xy, beams, [(1.0, 0.0), (0.0, 1.0)], fill(:discontinuous, 4), p)
        m = Model([tops; bases], els, AbstractLoad[split.loads...])
        solve!(m)
        rows = _rm_rows(m)
        f, rm, U, D, X = _rm_demands(m, rows; basis = [split.loads])
        row(q, t, k, ξ) = D[findfirst(r -> r.quantity === q && r.target == t && r.k == k &&
                                            r.ξ == ξ, rows), 1]
        sc = 12.0 * p
        sx, sy = 256 / 337, 81 / 337
        for (b, L, w) in ((1, 6.0, 4p * sy), (2, 8.0, 3p * sx), (3, 6.0, 4p * sy), (4, 8.0, 3p * sx))
            @test isapprox(abs(row(:Vy, b, 0, 0.0)), w * L / 2; rtol = 1e-12, atol = 1e-12sc)
            @test isapprox(abs(row(:Vy, b, 0, 1.0)), w * L / 2; rtol = 1e-12, atol = 1e-12sc)
            @test isapprox(abs(row(:My, b, 0, 0.5)), w * L^2 / 8; rtol = 1e-12, atol = 1e-12sc)
            for ξ in (0.0, 1.0)
                @test abs(row(:My, b, 0, ξ)) <= 1e-12 * sc
            end
            for q in (:Vz, :Mz, :T), ξ in (0.0, 0.5, 1.0)
                @test abs(row(q, b, 0, ξ)) <= 1e-12 * sc
            end
        end
        Fz = [row(:reaction, 4 + i, 3, 0.0) for i in 1:4]
        @test all(isapprox.(Fz, sc; rtol = 1e-12))
        @test isapprox(sum(Fz), p * 48.0; rtol = 1e-12)
        for i in 1:4, k in (1, 2, 4, 5, 6)
            @test abs(row(:reaction, 4 + i, k, 0.0)) <= 1e-12 * sc
        end
        # The model path, to the snapshot primary rule, and equilibrium (A-11).
        @test X[:, 1] ≈ m.u rtol = 1e-12
        ri = findall(r -> r.quantity === :reaction, rows)
        fixed = [m.nodes[r.target].globalID[r.k] for r in rows[ri]]
        @test maximum(abs.(D[ri, 1] .- m.reactions[fixed])) <= 1e-12 * maximum(abs, m.reactions)
        err, _ = _rm_err(rows, D[:, 1], _rm_reference(m, rows, m.u, m.loads, nothing))
        @test err <= 1.0
        m.reactions[fixed] = D[ri, 1]
        m.u = X[:, 1]
        @test (check_equilibrium(m); true)
    end

    @testset "T2 slab with a free edge, two axes: three beams carry it (A-47 3b-4)" begin
        # The 3b-3 slab (6 × 8 m, :joist beams, fixed-base corner columns 5–8) with edge 4
        # (x = 0) free: no beam there, so three beams carry it. p = 5 kPa along x and y,
        # edges 1–3 :discontinuous. Hand values: every x-strip is a 6 m cantilever from
        # beam 2, c = 1/8; every y-strip 8 m pinned–pinned, c = 5/384. In units of 1/384,
        # c_x·L_x⁴ = 48·1296 = 62208 and c_y·L_y⁴ = 5·4096 = 20480, so share_x = 80/323 and
        # share_y = 243/323. Beam 2 takes the whole x-strip: w = 6p·80/323 = 480p/323
        # (L = 8 m): V = wL/2 = 1920p/323, M = wL²/8 = 3840p/323. Beams 1, 3 take half the
        # y-strip: w = 4p·243/323 = 972p/323 (L = 6 m): V = 2916p/323, M = 4374p/323
        # (simply supported, AISC Table 3-23 case 1). Base reactions: at (0, 0) and (0, 8)
        # one end of beam 1 or 3, Fz = 2916p/323; at (6, 0) and (6, 8) one end of beam 1
        # or 3 and one of beam 2, Fz = (2916 + 1920)p/323 = 4836p/323; Σ Fz = 15504p/323
        # = p·48 m².
        xy = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        p = 5.0e3
        tops = [Node([x, y, 3.0], :free) for (x, y) in xy]
        bases = [Node([x, y, 0.0], :fixed) for (x, y) in xy]
        beams = [Element(tops[i], tops[i + 1], _RM_SEC; release = :joist) for i in 1:3]
        els = Asap.FrameElement[beams; [Element(bases[i], tops[i], _RM_SEC) for i in 1:4]]
        types = [:discontinuous, :discontinuous, :discontinuous, :free]
        split = strip_split(xy, [beams; nothing], [(1.0, 0.0), (0.0, 1.0)], types, p)
        @test length(split.loads) == 3
        m = Model([tops; bases], els, AbstractLoad[split.loads...])
        solve!(m)
        rows = _rm_rows(m)
        f, rm, U, D, X = _rm_demands(m, rows; basis = [split.loads])
        row(q, t, k, ξ) = D[findfirst(r -> r.quantity === q && r.target == t && r.k == k &&
                                            r.ξ == ξ, rows), 1]
        # Root moment (A-47 3b-5): beam 2 is :discontinuous, so it also takes the x-strips'
        # root moment. Per metre of beam, ∫₀⁶ (80/323)·p·ξ dξ = 1440p/323 about −y (the slab
        # lies on the beam's −x side and hangs down), i.e. about the beam's −x local axis
        # (it runs +y). Torsion held at both joist ends (GJ, symmetric): end torques
        # tL/2 = 5760p/323, T(L/2) = 0. The x = 6 columns take them in bending; by global
        # statics about the y axis through (0, 0, 0): Σ My_base = Σ x·Fz − p·∫x dA
        # = 6·2·4836p/323 − 144p = 11520p/323 (before 3b-5 this was out of balance).
        sc = 4836p / 323
        Te = 5760p / 323
        for (b, L, w) in ((1, 6.0, 972p / 323), (2, 8.0, 480p / 323), (3, 6.0, 972p / 323))
            @test isapprox(abs(row(:Vy, b, 0, 0.0)), w * L / 2; rtol = 1e-12, atol = 1e-12sc)
            @test isapprox(abs(row(:Vy, b, 0, 1.0)), w * L / 2; rtol = 1e-12, atol = 1e-12sc)
            @test isapprox(abs(row(:My, b, 0, 0.5)), w * L^2 / 8; rtol = 1e-12, atol = 1e-12sc)
            for ξ in (0.0, 1.0)
                @test abs(row(:My, b, 0, ξ)) <= 1e-12 * sc
            end
            for q in (:Vz, :Mz), ξ in (0.0, 0.5, 1.0)
                @test abs(row(q, b, 0, ξ)) <= 1e-12 * sc
            end
            if b == 2
                @test isapprox(row(:T, b, 0, 0.0), -Te; rtol = 1e-12)
                @test isapprox(row(:T, b, 0, 1.0), Te; rtol = 1e-12)
                @test abs(row(:T, b, 0, 0.5)) <= 1e-12 * sc
            else
                for ξ in (0.0, 0.5, 1.0)
                    @test abs(row(:T, b, 0, ξ)) <= 1e-12 * sc
                end
            end
        end
        Fz = [row(:reaction, 4 + i, 3, 0.0) for i in 1:4]      # the bases are nodes 5–8
        @test all(isapprox.(Fz, [2916, 4836, 4836, 2916] .* (p / 323); rtol = 1e-12))
        @test isapprox(sum(Fz), p * 48.0; rtol = 1e-12)
        for i in 1:4, k in (2, 4, 6)
            @test abs(row(:reaction, 4 + i, k, 0.0)) <= 1e-12 * sc
        end
        @test abs(sum(row(:reaction, 4 + i, 1, 0.0) for i in 1:4)) <= 1e-12 * sc
        @test isapprox(sum(row(:reaction, 4 + i, 5, 0.0) for i in 1:4), 11520p / 323; rtol = 1e-10)
        # The model path, to the snapshot primary rule, and equilibrium (A-11).
        @test X[:, 1] ≈ m.u rtol = 1e-12
        ri = findall(r -> r.quantity === :reaction, rows)
        fixed = [m.nodes[r.target].globalID[r.k] for r in rows[ri]]
        @test maximum(abs.(D[ri, 1] .- m.reactions[fixed])) <= 1e-12 * maximum(abs, m.reactions)
        err, _ = _rm_err(rows, D[:, 1], _rm_reference(m, rows, m.u, m.loads, nothing))
        @test err <= 1.0
        m.reactions[fixed] = D[ri, 1]
        m.u = X[:, 1]
        @test (check_equilibrium(m); true)
    end

    @testset "T3 superposition and combination" begin
        m = _rm_frame(:freefixed, :line)
        beam = m.frame_elements[3]; b, c = beam.nodeStart, beam.nodeEnd
        basis = [AbstractLoad[NodeForce(b, [2e3, -1e3, -3e3]), NodeForce(m.nodes[1], [0.0, 0.0, -500.0])],
                 AbstractLoad[LineLoad(beam, [300.0, -1200.0, -2000.0]), PointLoad(beam, 0.37, [500.0, 1500.0, -2500.0])],
                 AbstractLoad[LineLoad(beam, [0.0, 0.0, -beam.section.ρ * beam.section.A * 9.81]), TributaryLoad(beam, [0.0, 0.3, 1.0], [0.5, 1.2, 0.8], 2000.0, (0.2, 0.3, -1.0))]]
        wts = [1.2, 1.6, 0.9]
        rows = _rm_rows(m)
        D3 = _rm_demands(m, rows; basis = basis)[4]
        scaled(l, s) = l isa NodeForce ? NodeForce(l.node, s .* l.value) :
                       l isa LineLoad ? LineLoad(l.element, s .* l.value) :
                       l isa PointLoad ? PointLoad(l.element, l.position, s .* l.value) :
                       TributaryLoad(l.element, l.positions, l.widths, s * l.pressure, l.direction)
        combined = AbstractLoad[scaled(l, wts[j]) for j in 1:3 for l in basis[j]]
        D1 = _rm_demands(m, rows; basis = [combined])[4]
        @test maximum(abs.(D3 * wts .- D1[:, 1])) <= 1e-12 * maximum(abs, D1)
    end

    @testset "T4 purity, concurrency and column independence" begin
        m = _rm_frame(:joist, :point)
        rows = _rm_rows(m)
        basis = [m.loads, m.loads[1:2], m.loads[3:end]]
        f = factor_stiffness(m)
        U = solve(f, load_matrix(m, f, basis))
        h0 = _rm_digest(m)
        rm = recovery_map(m, f, rows, basis)
        D = demands!(zeros(length(rows), 3), rm, f, U)
        @test _rm_digest(m) == h0                       # nothing on the model written
        # Tasks (more than threads): bitwise the serial results.
        Us = [U .* (1 + 0.1k) for k in 0:15]
        serial = [demands!(zeros(length(rows), 3), rm, f, Us[k]) for k in 1:16]
        par = fetch.([Threads.@spawn demands!(zeros(length(rows), 3), rm, f, Us[k]) for k in 1:16])
        @test all(par[k] == serial[k] for k in 1:16)
        maps = fetch.([Threads.@spawn recovery_map(m, f, rows, basis) for _ in 1:8])
        @test all(x.R == rm.R && x.C == rm.C for x in maps)
        @test _rm_digest(m) == h0
        # Column j does not depend on the number of basis columns.
        rm1 = recovery_map(m, f, rows, basis[2:2])
        D1 = demands!(zeros(length(rows), 1), rm1, f, U[:, 2:2])
        @test D1[:, 1] == D[:, 2]
    end

    @testset "row and use checks" begin
        m = _rm_frame(:fixedfixed, :line)
        f = factor_stiffness(m)
        bad = [RecoveryRow(:Q, 1, 0, 0.0), RecoveryRow(:u, 99, 1, 0.0), RecoveryRow(:u, 2, 7, 0.0),
               RecoveryRow(:u, 2, 1, 0.5), RecoveryRow(:reaction, 2, 1, 0.0),
               RecoveryRow(:spring_force, 2, 1, 0.0), RecoveryRow(:My, 4, 0, 0.5),
               RecoveryRow(:My, 3, 1, 0.5), RecoveryRow(:My, 3, 0, 1.5), RecoveryRow(:deflection, 3, 0, 0.5),
               RecoveryRow(:Mxx, 1, 0, 0.0)]
        for row in bad
            @test_throws ArgumentError recovery_map(m, f, [row], [m.loads])
        end
        # A basis load of another model (S4), named by recovery_map.
        other = _rm_frame(:fixedfixed, :none)
        err = try recovery_map(m, f, [RecoveryRow(:u, 2, 1, 0.0)], [other.loads]); nothing catch e; e end
        @test err isa ArgumentError && startswith(err.msg, "recovery_map: basis column 1")
        # A K_G factor: reaction rows use S + K_G (audit S-1; K_G = 0 here, so they equal
        # the plain factor's rows exactly; test_region_cut.jl R5 checks a nonzero K_G).
        fg = factor_stiffness(m; geometric_stiffness = spzeros(m.nDOFs, m.nDOFs))
        rr = [RecoveryRow(:reaction, 1, 3, 0.0)]
        Ug = solve(fg, load_matrix(m, fg, [m.loads]))
        @test demands!(zeros(1, 1), recovery_map(m, fg, rr, [m.loads]), fg, Ug) ==
              demands!(zeros(1, 1), recovery_map(m, f, rr, [m.loads]), f, solve(f, load_matrix(m, f, [m.loads])))
        # A member force row needs each element's share of K_G (A-469, as a :cut row, S-1):
        # this K_G is not assemble_geometric_stiffness(m), so the row is refused;
        # test_pdelta_member_forces.jl checks the rows on an attributable K_G.
        @test_throws ArgumentError recovery_map(m, fg, [RecoveryRow(:Vy, 3, 0, 0.5)], [m.loads])
        # Stale map or factor, sizes.
        rm = recovery_map(m, f, [RecoveryRow(:u, 2, 1, 0.0)], [m.loads])
        U = solve(f, load_matrix(m, f, [m.loads]))
        @test_throws DimensionMismatch demands!(zeros(1, 2), rm, f, hcat(U, U))
        @test_throws DimensionMismatch demands!(zeros(2, 1), rm, f, U)
        update!(m)
        @test_throws ArgumentError demands!(zeros(1, 1), rm, f, U)
        @test_throws ArgumentError recovery_map(m, f, [RecoveryRow(:u, 2, 1, 0.0)], [m.loads])
        refactor!(f, m)
        @test_throws ArgumentError demands!(zeros(1, 1), rm, f, U)
    end
end
