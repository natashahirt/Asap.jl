# Proposal 0107 piece 2 (statics): near-rigid members, register A-1083. Plain SI (m, N,
# N·m, Pa); no unit stripping. Tests T1 (statics), T3, T5, T7, T-ring, T-bound, T-ordinary,
# T-skip, T-large (b), T-pdelta of 0107 §7.
#
# Reference: a dense 512-bit solve of the same model in Asap's reduced coordinates (frames,
# shells, springs; G rebuilt from the positions), sharing only the element kernels, which defines the
# model. Pass rules (0107 §7):
#   (i)  flagged outputs within 2·e_u of the reference (e_u: Asap's own relative u error),
#        and within 3e-8;
#   (ii) with the boundary held at the exact u, flagged end forces within 1e-14 of the
#        model's largest end force.
# Each case is used only where Asap's own (pre-0107) error exceeds rule (i) by ≥ 100×; the
# test asserts that, so it can fail.
using Asap, Test, LinearAlgebra, SparseArrays
using Asap: ElementInternalForces, post_process!   # internal (0067: not exported)

include(joinpath(@__DIR__, "stiff_recovery_seeds.jl"))

const _SR_SEC = Section(; A = 1e-2, E = 2e11, G = 7.7e10, Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 0.0)
const _SR_TIMO = Section(; A = 1e-2, E = 2e11, G = 7.7e10, Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 0.0,
                         Ay = 5e-3, Az = 5e-3)

_sr_Kbig(el) = Asap._frame_K_global(el, big.(collect(el.nodeStart.position)),
                                    big.(collect(el.nodeEnd.position)), big.(Asap._frame_section_props(el))...)

"""G in BigFloat from the positions (u_s = u_m + θ_m × r on tied components, θ_s = θ_m)."""
function _sr_Gbig(m)
    n = m.nDOFs; G = Matrix{BigFloat}(I, n, n)
    m._T === nothing && return G
    for d in m._T.dependent; G[d, :] .= 0; end
    for l in m.links
        ga, gb = l.nodeA.globalID, l.nodeB.globalID
        r = big.(collect(l.nodeB.position)) .- big.(collect(l.nodeA.position))
        cr = [0 r[3] -r[2]; -r[3] 0 r[1]; r[2] -r[1] 0]
        for i in 1:6
            l.release[i] && continue
            G[gb[i], ga[i]] = 1
            i <= 3 && for j in 1:3; G[gb[i], ga[3 + j]] += cr[i, j]; end
        end
    end
    return G
end

"""The 512-bit reference: u, reactions at `m._fixedDOFs`, local end forces per member."""
function _sr_ref(m)
    setprecision(BigFloat, 512) do
        n = m.nDOFs; K = zeros(BigFloat, n, n)
        for el in m.frame_elements; g = el.globalID; K[g, g] .+= _sr_Kbig(el); end
        for el in m.shell_elements; g = el.globalID; K[g, g] .+= Asap._shell_K_big(el, BigFloat); end
        for s in m.springs, j in 1:6; K[s.globalID[j], s.globalID[j]] += big(s.stiffness[j]); end
        G = _sr_Gbig(m); F = big.(m._P) .- big.(m._Pf)
        ret = m._T === nothing ? m._freeDOFs : setdiff(m._freeDOFs, m._T.dependent)
        z = zeros(BigFloat, n); z[ret] = (G' * K * G)[ret, ret] \ (G' * F)[ret]
        u = G * z; r = K * u - F
        (u = Float64.(u), R = Float64.((G' * r)[m._fixedDOFs]),
         f = [Float64.(el.R * (_sr_Kbig(el) * u[el.globalID] + el.Q)) for el in m.frame_elements])
    end
end

_sr_rel(a, b) = norm(a - b) / max(norm(b), floatmin())

"""A model in the x–z plane: points `X` (x, z), members `conn`, restrained components
`fixed` (3a−2: ux, 3a−1: uz, 3a: θy of point a), loads `P` (the same numbering, N), rigid
links `(master, slave)`, points `free6` with all six DOFs free, member keywords per member."""
function _sr_model(X, conn, fixed, P; links = Tuple{Int, Int}[], free6 = Int[], kw = nothing,
                   springs = Spring[], sec = _SR_SEC)
    nodes = [Node([X[a][1], 0.0, X[a][2]], a in free6 ? fill(true, 6) :
                  [!(3a - 2 in fixed), false, !(3a - 1 in fixed), false, !(3a in fixed), false])
             for a in eachindex(X)]
    els = Element[Element(nodes[i], nodes[j], sec; (kw === nothing ? (;) : kw[e])...)
                  for (e, (i, j)) in enumerate(conn)]
    loads = Asap.AbstractLoad[NodeForce(nodes[a], [P[3a - 2], 0.0, P[3a - 1]])
                              for a in eachindex(X) if P[3a - 2] != 0 || P[3a - 1] != 0]
    m = Model(nodes, els, loads)
    if !isempty(links) || !isempty(springs)
        process!(m)
        isempty(springs) || add_springs!(m, [Spring(nodes[a]; s...) for (a, s) in springs])
        append!(m.links, [RigidLink(nodes[a], nodes[b]) for (a, b) in links])
        update!(m; values_only = true)
    end
    Asap._first_order_state!(m, "test")
    return m
end

const _SR_P5 = (P = zeros(15); P[7] = 1e4; P[8] = -5e4; P[11] = -5e4; P)
const _SR_P6 = (P = zeros(18); P[10] = 1e4; P[11] = -5e4; P[14] = -5e4; P)
# P: a stub of length ls on a pin under a pinned portal; Q: a stiff triangle (loop) on the pin;
# R: P's stub at 37°; PL / PL2: the stub on a link slave (one end / both ends tied) of a
# pinned master.
_sr_P(ls; fixed = [1, 2, 13, 14], kw...) = _sr_model([(0.0, 0.0), (0.0, ls), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)],
                             [(1, 2), (2, 3), (3, 4), (4, 5)], fixed, _SR_P5; kw...)
_sr_Q(ls) = _sr_model([(0.0, 0.0), (ls, 0.0), (ls / 2, ls), (ls / 2, 3.0), (6.0, 3.0), (6.0, 0.0)],
                      [(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6)], [1, 2, 17, 18], _SR_P6)
_sr_R(ls; fixed = [1, 2, 13, 14], kw...) = _sr_model([(0.0, 0.0), (cosd(37) * ls, sind(37) * ls), (cosd(37) * ls, 3.0), (6.0, 3.0), (6.0, 0.0)],
                             [(1, 2), (2, 3), (3, 4), (4, 5)], fixed, _SR_P5; kw...)
const _SR_XM = 0.1 + 0.2                     # 0.30000000000000004: not a round offset
_sr_PL(ls; ties = [(1, 2)], free6 = [2]) =
    _sr_model([(0.0, 0.0), (_SR_XM, 0.0), (_SR_XM, ls), (_SR_XM, 3.0), (6.0, 3.0), (6.0, 0.0)],
              [(2, 3), (3, 4), (4, 5), (5, 6)], [1, 2, 16, 17], _SR_P6; links = ties, free6 = free6)

_SR_REL() = _sr_P(2e-6; fixed = [1, 2, 3, 13, 14], kw = [(; release = :freefixed), (;), (;), (;)])
_SR_FF() = _sr_R(1e-4; fixed = [1, 2, 3, 13, 14], kw = [(; release = :freefree), (;), (;), (;)])
# A 4×4 shell plate (edges held out of plane, three nodal loads) on a stub of length ls from
# its centre node down to a pin: the stub's only neighbours are shells (critic P2-1).
function _sr_plate(ls)
    sh = ShellSection(; t = 0.15, E = 3e10, ν = 0.2, ρ = 0.0)
    g = [Node([x, y, 0.0], :free) for x in 0.0:1.0:4.0, y in 0.0:1.0:4.0]
    shells = ShellTri3[]
    for i in 1:4, j in 1:4
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b, c), sh), ShellTri3((a, c, d), sh))
    end
    for i in 1:5, j in 1:5
        (i in (1, 5) || j in (1, 5)) && (g[i, j].dof = [true, true, false, true, true, true])
    end
    g[1, 1].dof = [false, false, false, true, true, true]
    g[5, 1].dof = [true, false, false, true, true, true]
    pin = Node([2.0, 2.0, -ls], [false, false, false, true, true, true])
    loads = Asap.AbstractLoad[NodeForce(g[2, 3], [3e3, 1e3, -2e4]), NodeForce(g[4, 2], [0.0, -2e3, -1e4]),
                              NodeForce(g[3, 4], [1e3, 0.0, -1e4])]
    m = Model(vcat(vec(g), [pin]), Element[Element(pin, g[3, 3], _SR_SEC)], shells, loads)
    Asap._first_order_state!(m, "test")
    return m
end

# P with its stub replaced by an n × n grid of members spanning a square of side `side` at the
# pin (corner (0, 0) pinned, the column on corner (0, side)): every grid member is near-rigid
# and moves with the portal, so all flag as one cluster whose ring is the column (T-large (b)).
const _SR_GRID_N = 70

function _sr_grid(n; side = 1e-3)
    h = side / n
    idx(i, j) = i * (n + 1) + j + 1
    X = [(i * h, j * h) for i in 0:n for j in 0:n]
    conn = Tuple{Int, Int}[]
    for i in 0:n, j in 0:n
        i < n && push!(conn, (idx(i, j), idx(i + 1, j)))
        j < n && push!(conn, (idx(i, j), idx(i, j + 1)))
    end
    N = length(X)
    append!(X, [(0.0, 3.0), (6.0, 3.0), (6.0, 0.0)])
    append!(conn, [(idx(0, n), N + 1), (N + 1, N + 2), (N + 2, N + 3)])
    P = zeros(3 * (N + 3)); P[3N + 1] = 1e4; P[3N + 2] = -5e4; P[3N + 5] = -5e4
    return _sr_model(X, conn, [1, 2, 3N + 7, 3N + 8], P)
end

_SR_TIMO1() = _sr_model([(0.0, 0.0), (0.0, 3.0), (1e-5, 3.0), (6.0, 3.0), (6.0, 0.0)],
                        [(2, 3), (1, 2), (3, 4), (4, 5)], [1, 2, 13, 14],
                        (P = zeros(15); P[4] = 1e4; P[5] = -5e4; P[11] = -5e4; P);
                        kw = [(; release = :fixedfree), (;), (;), (;)], sec = _SR_TIMO)

"""The A-1083 seed `i` (a literal fixture; `_SR_FLOOD` for model 291), solved."""
function _sr_seed(i)
    s = i == 291 ? _SR_FLOOD[i] : _SR_SEEDS[i]
    nodes = [Node(collect(x), collect(f)) for (x, f) in zip(s.X, s.free)]
    els = Element[]
    for (a, b, A, E, G, Iz, Iy, J, Ψ) in s.members
        el = Element(nodes[a], nodes[b], Section(; A, E, G, Iz, Iy, J, ρ = 0.0))
        Ψ === nothing || (el.Ψ = Ψ)
        push!(els, el)
    end
    loads = Asap.AbstractLoad[]
    for (k, f) in s.forces; push!(loads, NodeForce(nodes[k], collect(f))); end
    for (k, f) in s.moments; push!(loads, NodeMoment(nodes[k], collect(f))); end
    m = Model(nodes, els, loads)
    isempty(s.springs) || add_springs!(m, [Spring(nodes[k]; kx = c[1], ky = c[2], kz = c[3],
                                                   krx = c[4], kry = c[5], krz = c[6]) for (k, c) in s.springs])
    process!(m)
    Asap._first_order_state!(m, "test")
    return m
end

"""Asap's pre-0107 recovery at `m.u`: reactions `(Gᵀ(S u − F))[fixed]` and end forces
`R(K u_e + Q)` from the Float64 matrices, as `post_process!` computed them in 1.2.1."""
function _sr_plain(m)
    r = m.S * m.u
    r .= r .- m._P .+ m._Pf
    R = m._T === nothing ? r[m._fixedDOFs] : (transpose(m._T.G) * r)[m._fixedDOFs]
    f = [el.R * (el.K * m.u[el.globalID] + el.Q) for el in m.frame_elements]
    return R, f
end

"""The cluster's 256-bit outputs with the boundary at `u` (rule (ii)), as forces per member."""
function _sr_held(m, u)
    rec = m._recovery
    u0 = copy(m.u); m.u = u
    out = Dict{Int, Vector{Float64}}()
    try
        for c in rec.clusters
            c.solved || continue
            Ku, _, _ = setprecision(BigFloat, 256) do
                Asap._cluster_solve(m, c, Asap._link_maps(m), m._P .- m._Pf)
            end
            for (k, e) in enumerate(c.members)
                el = m.frame_elements[e]
                out[e] = el.R * (Ku[:, k] + el.Q)
            end
        end
    finally
        m.u = u0
    end
    return out
end

"""Rules (i) and (ii) on a solved model; returns the measured errors."""
function _sr_check(m; must_fail = true)
    ref = _sr_ref(m)
    rec = m._recovery
    @test rec !== nothing && any(c -> c.solved, rec.clusters)
    fl = rec.routed
    fmax = maximum(norm, ref.f)
    eu = _sr_rel(m.u, ref.u)
    tol = min(max(2eu, 1e-15), 3e-8)
    # The flagged reaction rows (§4.3), from the model, not the record: every restrained DOF
    # whose Gᵀ row touches a routed member's DOF; over the reactions' norm.
    G = _sr_Gbig(m)
    rows = [d for d in m._fixedDOFs if any(e -> any(i -> G[i, d] != 0, m.frame_elements[e].globalID), fl)]
    k = [findfirst(==(d), m._fixedDOFs) for d in rows]
    eR = norm(m.reactions[rows] - ref.R[k]) / norm(ref.R)
    ef = maximum(norm(m.frame_elements[e].forces - ref.f[e]) for e in fl) / fmax
    # ElementInternalForces ends read the solved end forces (S4).
    for e in fl
        el = m.frame_elements[e]
        o = ElementInternalForces(el, m)
        @test abs(abs(o.P[1]) - abs(ref.f[e][1])) <= tol * fmax
        @test abs(hypot(o.Vy[1], o.Vz[1]) - hypot(ref.f[e][2], ref.f[e][3])) <= tol * fmax
    end
    @test eR <= tol
    @test ef <= tol
    held = _sr_held(m, ref.u)
    @test maximum(norm(held[e] - ref.f[e]) for e in fl) / fmax <= 1e-14
    if must_fail          # Asap's own recovery fails rule (i) by ≥ 100× (the test can fail)
        R0, f0 = _sr_plain(m)
        e0 = max(norm(R0[k] - ref.R[k]) / norm(ref.R), maximum(norm(f0[e] - ref.f[e]) for e in fl) / fmax)
        @test e0 >= 100tol
    end
    return (u = eu, R = eR, f = ef)
end

@testset "0107: near-rigid recovery (statics)" begin
    @testset "T1: A-1083 seeds, P, Q, R" begin
        for i in (9808, 5876, 14035, 19387)
            m = _sr_seed(i)
            @test m._recovery !== nothing
            e = _sr_check(m)
            @info "0107 T1 seed +$i" e
        end
        for ls in (1e-8, 5e-7, 1e-5)          # 1e-8: β = 40 > 1 (Asap's stub force 2.8× the loads)
            e_ = _sr_check(_sr_P(ls))
            @info "0107 T1 P $ls" e_
        end
        for ls in (1e-4, 1e-5, 2e-6)
            e_ = _sr_check(_sr_Q(ls))
            @info "0107 T1 Q $ls" e_
        end
        for ls in (1e-5, 2e-6)
            e_ = _sr_check(_sr_R(ls))
            @info "0107 T1 R $ls" e_
        end
    end

    @testset "T1: reaction rows enter e_C (3e)" begin
        # Two stiff members meet at the pin (a V of 2 µm stubs at 60°): the pin's reaction loss is
        # the signed sum of their losses, larger than either member's (measured 1.27×).
        ls = 2e-6
        X = [(0.0, 0.0), (ls * cosd(60), ls * sind(60)), (-ls * cosd(60), ls * sind(60)), (0.0, 3.0),
             (6.0, 3.0), (6.0, 0.0), (3.0, 3.0), (0.0, 1.5)]
        m = _sr_model(X, [(1, 2), (1, 3), (2, 8), (3, 8), (8, 4), (4, 7), (7, 5), (5, 6)], [1, 2, 16, 17],
                      (P = zeros(24); P[13] = 1e4; P[14] = -5e4; P[17] = -5e4; P))
        F = m._P .- m._Pf
        Fr, Mr = Asap._recovery_scales(m, m._P, m._Pf)
        f = factor_stiffness(m)
        dec = Asap._recovery_decide(m, m.u, F, f, Fr, Mr)
        V = zeros(12); B = zeros(12)
        for c in dec
            em = maximum(c.members) do e
                Asap._rigid_split_estimate!(V, B, m.frame_elements[e], m.u)
                maximum(i -> (abs(V[i]) + B[i]) / ((i - 1) % 6 < 3 ? Fr : Mr), 1:12)
            end
            @test !isempty(c.reactions)
            @test c.e > 1.2em          # the reaction row, not a member, sets e_C here
            @test c.solve
        end
    end

    @testset "T3: Q's loop in 3D, out-of-plane load (torsion, both planes)" begin
        ls = 1e-5
        X = [(0.0, 0.0, 0.0), (ls, 0.0, 0.0), (ls / 2, 0.0, ls), (ls / 2, 0.0, 3.0), (6.0, 0.0, 3.0), (6.0, 0.0, 0.0)]
        nodes = [Node(collect(x), a == 1 ? [false, false, false, true, true, true] : a == 6 ? :fixed : :free)
                 for (a, x) in enumerate(X)]
        els = Element[Element(nodes[i], nodes[j], _SR_SEC) for (i, j) in ((1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6))]
        loads = Asap.AbstractLoad[NodeForce(nodes[4], [1e4, 2e4, -5e4]), NodeMoment(nodes[4], [3e3, 0.0, 4e3]),
                                  NodeForce(nodes[5], [0.0, -1e4, -5e4])]
        m = Model(nodes, els, loads)
        Asap._first_order_state!(m, "test")
        e_ = _sr_check(m)
        @info "0107 T3" e_
    end

    @testset "T5: supports, springs and links" begin
        # A pin–roller stub: the stub's top also on a roller (uz free of the stub's rotation).
        e_ = _sr_check(_sr_P(2e-6; fixed = [1, 2, 5, 13, 14]))
        @info "0107 T5 pin–roller" e_
        # A spring direction at a cluster node (kx at the stub top).
        e_ = _sr_check(_sr_P(5e-7; springs = [(2, (; kx = 1e7))]))
        @info "0107 T5 spring" e_
        # PL (S1): the master's reaction through Gᵀ; PL2: both stub ends tied, stub force exact 0.
        for ls in (5e-7, 1e-5)
            m = _sr_PL(ls)
            e_ = _sr_check(m)
            @info "0107 T5 PL $ls" e_
            m2 = _sr_PL(ls; ties = [(1, 2), (1, 3)], free6 = [2, 3])
            e_ = _sr_check(m2)
            @info "0107 T5 PL2 $ls" e_
        end
        # A master with two slaves: PL plus a second slave of the pin carrying a brace.
        X = [(0.0, 0.0), (_SR_XM, 0.0), (_SR_XM, 1e-6), (_SR_XM, 3.0), (6.0, 3.0), (6.0, 0.0), (-0.7, 0.0)]
        m = _sr_model(X, [(2, 3), (3, 4), (4, 5), (5, 6), (7, 4)], [1, 2, 16, 17], vcat(_SR_P6, zeros(3));
                      links = [(1, 2), (1, 7)], free6 = [2, 7])
        e_ = _sr_check(m)
        @info "0107 T5 master with two slaves" e_
    end

    @testset "T7: releases, Timoshenko, offsets" begin
        # A released stub (`:freefixed`, Bernoulli), released at its base, whose rotation is
        # therefore restrained.
        e_ = _sr_check(_SR_REL())
        @info "0107 T7 released (freefixed)" e_
        # A FreeFree stub at 37° (axial only: its loss is in the axial row). Its loss is within
        # Asap's own u error here (a FreeFree stub leaves node 2 laterally soft), so rule (i)
        # holds without the ≥ 100× margin.
        e_ = _sr_check(_SR_FF(); must_fail = false)
        @info "0107 T7 FreeFree" e_
        # A one-end Timoshenko stub (A-1085's ε·Φ path): shear-flexible, it does not flag when
        # anchored; in the beam line it flags and is skipped, its loss within the floor.
        m = _SR_TIMO1()
        cl = Asap._recovery_clusters(m)
        @test length(cl) == 1 && cl[1].status === :skipped && cl[1].e <= cl[1].floor
        # An offset (eccentric) stub.
        e_ = _sr_check(_sr_P(2e-6; kw = [(; eccentricity = (0.0, 0.0, 0.05, 0.0)), (;), (;), (;)]))
        @info "0107 T7 offset" e_
    end

    @testset "T-ring: a stub held only by shells is solved (critic P2-1)" begin
        # The ring is the shells at the stub top. With a frames-only ring it was empty, the
        # floor fell back to the stub's own γ (0.35) and the stub was skipped: end-force error
        # 0.68 of the largest end force, pin reaction 0.33 (critic, 6feea66).
        for ls in (1e-8, 5e-7)
            m = _sr_plate(ls)
            cl = Asap._recovery_clusters(m)
            @test length(cl) == 1 && cl[1].status === :solved && 0 < cl[1].floor < cl[1].e
            e_ = _sr_check(m)
            @info "0107 T-ring plate $ls" e_
        end
    end

    @testset "T-large (b): the backstop throws before any 256-bit work" begin
        e_ = _sr_check(_sr_grid(4))           # the same fixture, small: flagged, solved, right
        @info "0107 T-large grid 4" e_
        err = nothing
        a = @allocated (err = try; _sr_grid(_SR_GRID_N); nothing; catch e; e; end)
        @test err isa AsapAnalysisError && err.kind === :recovery && err.data.reason === :work
        @test err.data.work > Asap._RECOVERY_WORK
        @test length(err.data.members) == 2_SR_GRID_N * (_SR_GRID_N + 1)
        # The Float64 analysis and the symbolic analysis only: a 256-bit factor of this block
        # allocates far more (each BigFloat operation allocates).
        @test a < 2e9
    end

    @testset "T-bound: e_e = max(|estimate| + b) over-estimates the true loss (c = $(Asap._RECOVERY_C))" begin
        # c = 24 is tested here, not proved (0107 deviation 1): the entrywise count it came
        # from fails under rotation, so this checks the property the decision relies on.
        # The decision relies on e_e ≥ the true recovery loss of every flagged member (0107 §3:
        # "it can only over-estimate e"), the true loss from the 256-bit K̂. Row by row the
        # bound b = c·ε·|K_e||u_d| does not hold on rows whose K_e entries are rounding noise
        # of the rotation (|K − K̂|_ij is not ≤ cε|K|_ij there); those rows carry ≤ 1e-32 N.
        V = zeros(12); B = zeros(12)
        worst = 0.0
        models = Any[_sr_seed(i) for i in (9808, 5876, 14035, 19387)]
        append!(models, [_sr_P(5e-7), _sr_Q(1e-5), _sr_R(2e-6), _sr_PL(5e-7),
                         _SR_REL(), _SR_FF(), _SR_TIMO1(),
                         _sr_P(2e-6; kw = [(; eccentricity = (0.0, 0.0, 0.05, 0.0)), (;), (;), (;)])])
        for m in models, c in m._recovery.clusters, e in c.members
            el = m.frame_elements[e]
            Fr, Mr = Asap._recovery_scales(m, m._P, m._Pf)
            Asap._rigid_split_estimate!(V, B, el, m.u)
            ue = m.u[el.globalID]
            exact = setprecision(BigFloat, 256) do
                Float64.(big.(el.K * ue) .- _sr_Kbig(el) * big.(ue))
            end
            sc(i) = (i - 1) % 6 < 3 ? Fr : Mr
            est = maximum(i -> (abs(V[i]) + B[i]) / sc(i), 1:12)
            tru = maximum(i -> abs(exact[i]) / sc(i), 1:12)
            @test est >= tru
            # The estimate's own error against b, on the rows that set e_e (measured; 3d: ≤ 0.02).
            i = argmax(i -> abs(exact[i]) / sc(i), 1:12)
            worst = max(worst, abs(V[i] - exact[i]) / B[i])
            @test abs(V[i] - exact[i]) <= B[i]
        end
        @info "0107 T-bound: |estimate − exact| / b on the governing rows" worst
    end

    @testset "T-ordinary: nothing flags" begin
        # The pinned-base portal under gravity only (D1: true end moments 0).
        m = _sr_model([(0.0, 0.0), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)], [(1, 2), (2, 3), (3, 4)],
                      [1, 2, 10, 11], (P = zeros(12); P[5] = -5e4; P[8] = -5e4; P))
        @test m._recovery === nothing
        # A stub between two fixed supports (β = 0) in a portal.
        m = _sr_model([(0.0, 0.0), (0.0, 1e-6), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)],
                      [(1, 2), (2, 3), (3, 4), (4, 5)], [1, 2, 3, 4, 5, 6, 13, 14], _SR_P5)
        @test m._recovery === nothing
        # A loaded portal with ordinary members, and no loads at all.
        m = _sr_model([(0.0, 0.0), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)], [(1, 2), (2, 3), (3, 4)],
                      [1, 2, 3, 10, 11, 12], (P = zeros(12); P[4] = 1e4; P[5] = -5e4; P))
        @test m._recovery === nothing
        @test Asap._recovery_clusters(m) == NamedTuple[]
    end

    @testset "T-skip: a flood within its floor is skipped and recorded" begin
        n = 400
        sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
        ns = [Node([4.0 * i / n, 0.0, 0.0], i == 0 ? :fixed : :free) for i in 0:n]
        m = Model(ns, Element[Element(ns[i], ns[i + 1], sec) for i in 1:n],
                  Asap.AbstractLoad[NodeForce(ns[end], [0.0, 1e3, -1e4])])
        t = @elapsed Asap._first_order_state!(m, "test")
        cl = Asap._recovery_clusters(m)
        @test !isempty(cl) && all(c -> c.status === :skipped, cl)
        @test all(c -> c.e <= c.floor, cl)
        @test t < 30
        R0, f0 = _sr_plain(m)          # skipped: Asap's own recovery, bitwise
        @test all(k -> m.frame_elements[k].forces == f0[k], eachindex(f0))
        @test m.reactions[m._fixedDOFs] == R0
        @test solve_pdelta!(m) isa Any                 # M26: all skipped, so P-Δ runs
        # A whole-model flood (round-2 model 291: every member flagged, ring = its two x
        # springs): skipped, its floor (k·δ, 5.0e-8) above its loss (1.8e-8), and Asap's own
        # flagged outputs within rule (i) of u's error (4.7e-7).
        m = _sr_seed(291)
        cl = Asap._recovery_clusters(m)
        @test length(cl) == 1 && cl[1].status === :skipped && 0 < cl[1].e <= cl[1].floor
        @test sort(cl[1].members) == collect(eachindex(m.frame_elements))
        ref = _sr_ref(m); R0, f0 = _sr_plain(m)
        eu = _sr_rel(m.u, ref.u)
        @test _sr_rel(R0, ref.R) <= 2eu
        @test maximum(norm(f0[e] - ref.f[e]) for e in eachindex(f0)) / maximum(norm, ref.f) <= 2eu
        # A bare post_process! factors once and solves (P).
        m = _sr_P(5e-7)
        r = copy(m.reactions); m._recovery = nothing
        post_process!(m)
        @test m.reactions == r
        @test any(c -> c.status === :solved, Asap._recovery_clusters(m))
    end

    @testset "T-pdelta: second-order analysis refused on a solved cluster" begin
        m = _sr_P(5e-7)
        r = copy(m.reactions); fs = [copy(el.forces) for el in m.frame_elements]
        err = try solve_pdelta!(m); nothing catch e; e end
        @test err isa AsapAnalysisError && err.kind === :recovery && err.data.reason === :pdelta
        @test err.data.members == [1]
        @test occursin("frame element 1", err.message) && occursin("A-1086", err.message)
        @test m.reactions == r && all(k -> m.frame_elements[k].forces == fs[k], eachindex(fs))
        @test m._reactions_from === :linear
        Kg = assemble_geometric_stiffness(m)
        node = m.nodes[1]
        rows = [RecoveryRow(:reaction, 1, 1, 0.0), RecoveryRow(:reaction, 1, 3, 0.0)]
        basis = [[NodeForce(m.nodes[3], [1e4, 0.0, -5e4]), NodeForce(m.nodes[4], [0.0, 0.0, -5e4])]]
        fg = factor_stiffness(m; geometric_stiffness = Kg)
        err = try recovery_map(m, fg, rows, basis); nothing catch e; e end
        @test err isa AsapAnalysisError && err.kind === :recovery && err.data.reason === :geometric
        f1 = factor_stiffness(m)
        err = try recovery_map(m, f1, rows, basis; geometric_stiffness = Kg); nothing catch e; e end
        @test err isa AsapAnalysisError && err.kind === :recovery
        # B3: a zero-load column next to the loaded one does not unflag the stub.
        err = try recovery_map(m, fg, rows, [Asap.AbstractLoad[], basis[1]]); nothing catch e; e end
        @test err isa AsapAnalysisError && err.kind === :recovery
        # An unflagged frame runs on both paths.
        m = _sr_model([(0.0, 0.0), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)], [(1, 2), (2, 3), (3, 4)],
                      [1, 2, 10, 11], (P = zeros(12); P[4] = 1e4; P[5] = -5e4; P[8] = -5e4; P))
        @test solve_pdelta!(m) isa Any
        Kg = assemble_geometric_stiffness(m)
        basis = [[NodeForce(m.nodes[2], [1e4, 0.0, -5e4])]]
        @test recovery_map(m, factor_stiffness(m; geometric_stiffness = Kg),
                           [RecoveryRow(:reaction, 1, 1, 0.0)], basis) isa Any
    end

    @testset "staleness: a record is not read after an edit" begin
        m = _sr_P(5e-7)
        @test Asap._live_recovery(m) !== nothing
        m.frame_elements[1].section = Section(; A = 2e-2, E = 2e11, G = 7.7e10, Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 0.0)
        @test Asap._live_recovery(m) === nothing
        update!(m; values_only = true)
        Asap._first_order_state!(m, "test")
        @test Asap._live_recovery(m) !== nothing
    end
end
