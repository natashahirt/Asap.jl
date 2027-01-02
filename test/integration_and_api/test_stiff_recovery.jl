# Proposal 0107 pieces 2–3: near-rigid members, register A-1083. Plain SI (m, N, N·m, Pa);
# no unit stripping. Tests T1, T3, T5, T7, T-ring, T-bound, T-ordinary, T-skip, T-large (b),
# T-pdelta, T-edit, T-B3 and T11 of 0107 §7.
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
using Asap: ElementInternalForces, post_process!, demand_adjoint   # internal (0067: not exported)
using ForwardDiff                                   # the sensitivities' backend (T11)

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
                Asap._cluster_solve(m, c, Asap._link_maps(m), m._P .- m._Pf, false)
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

    @testset "T-skip: a chain within its floor is skipped and recorded; a flood is solved" begin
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
        # On the P-Δ state no record is live (nothing routes with K_G), and post_process!
        # re-post-processes it with its own K_G (A-778), the same results
        @test Asap._live_recovery(m) === nothing
        r2 = copy(m.reactions); f2 = [copy(el.forces) for el in m.frame_elements]
        post_process!(m)
        @test m.reactions == r2 && all(k -> m.frame_elements[k].forces == f2[k], eachindex(f2))
        # A whole-model flood (round-2 model 291: every member flagged; its two springs are
        # grounded, so they hold no boundary and the ring is empty): solved. Skipped on the
        # springs' k·δ, its error was 7.9e-8 against e + floor = 6.8e-8 (critic, cc8a477).
        m = _sr_seed(291)
        cl = Asap._recovery_clusters(m)
        @test length(cl) == 1 && cl[1].status === :solved
        @test sort(cl[1].members) == collect(eachindex(m.frame_elements))
        e_ = _sr_check(m; must_fail = false)
        @info "0107 T-skip flood 291" e_
        # A bare post_process! factors once and solves (P).
        m = _sr_P(5e-7)
        r = copy(m.reactions); m._recovery = nothing
        post_process!(m)
        @test m.reactions == r
        @test any(c -> c.status === :solved, Asap._recovery_clusters(m))
        # M17: Q at a stub length where e_C lies between floor_C and 2·floor_C (outside the
        # close band, so floor_C is the one-step floor): solved, since e_C > floor_C.
        m = _sr_Q(0.003177257525083612)
        cl = Asap._recovery_clusters(m)
        @test length(cl) == 1 && 1 < cl[1].e / cl[1].floor <= 2
        @test cl[1].status === :solved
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

    @testset "T-none: every post_process! target leaves a record later readers route (critic)" begin
        m = _sr_P(5e-7)
        R1 = copy(m.reactions); f1 = [copy(el.forces) for el in m.frame_elements]
        o1 = ElementInternalForces(m.frame_elements[1], m)
        R0, f0 = _sr_plain(m)                          # Asap's own: off by 2e-3 / 3e-3 here
        @test norm(f0[1] - f1[1]) > 1e-6 * maximum(norm, f1)
        for t in (:none, :elements, :nodes, :all)
            post_process!(m; targets = t)
            @test Asap._live_recovery(m) !== nothing
            fill!(m.frame_elements[1].forces, NaN)     # the sampler reads the record, not forces
            o = ElementInternalForces(m.frame_elements[1], m)
            @test o.P == o1.P && o.Vy == o1.Vy && o.Mz == o1.Mz
            Asap.reactions!(m); Asap.post_process_elements!(m)
            @test m.reactions == R1
            @test all(k -> m.frame_elements[k].forces == f1[k], eachindex(f1))
        end
    end

    @testset "T-springs: add_springs! after a solve leaves no record in use (critic)" begin
        m = _sr_P(5e-7)
        @test Asap._live_recovery(m) !== nothing
        add_springs!(m, [Spring(m.nodes[3]; kx = 1e6)])
        @test Asap._live_recovery(m) === nothing
        @test Asap._recovery_clusters(m) == NamedTuple[]
        @test_throws ArgumentError post_process!(m)
        @test_throws ArgumentError ElementInternalForces(m.frame_elements[1], m)
        Asap._first_order_state!(m, "test")            # a new solve writes a new record
        @test Asap._live_recovery(m) !== nothing
    end
end

# ---------------------------------------------------------------------------------------------
# Piece 3: recovery_map rows and derivatives (0107 §5)
# ---------------------------------------------------------------------------------------------

"""Force rows (P, Vy, Vz, T, Mz, My at ξ = 0, ½, 1) on every member and every reaction row."""
function _sr_rows(m)
    rows = RecoveryRow[]
    for e in eachindex(m.frame_elements), q in (:P, :Vy, :Vz, :T, :Mz, :My), ξ in (0.0, 0.5, 1.0)
        push!(rows, RecoveryRow(q, e, 0, ξ))
    end
    for d in m._fixedDOFs; push!(rows, RecoveryRow(:reaction, (d - 1) ÷ 6 + 1, (d - 1) % 6 + 1, 0.0)); end
    return rows
end

"""Row `row` from global end forces `Ku` of its element (no member loads), as the kernel."""
function _sr_rowval(m, row, Ku)
    el = m.frame_elements[row.target]
    o = Asap._forces_out(1)
    Asap._internal_forces_Ku!(o, el, Ku, (), [row.ξ * el.length], Asap._frame_scratch())
    return Asap._force_entry(o, row.quantity)
end

"""The routed rows of a map (0107 §5.1): member rows of its clusters' members and their
reaction rows."""
function _sr_routed(m, rm)
    mem = reduce(vcat, rm._clusters; init = Int[])
    G = _sr_Gbig(m)
    reac = [d for d in m._fixedDOFs if any(e -> any(i -> G[i, d] != 0, m.frame_elements[e].globalID), mem)]
    return [row.quantity === :reaction ? m.nodes[row.target].globalID[row.k] in reac : row.target in mem
            for row in rm.rows]
end

"""T1 (map part): the map's rows against the 512-bit reference (rule (i)) and, at the exact
U, within the computed rounding bound; against statics within the computed bound (b)."""
function _sr_mapcheck(m)
    f = factor_stiffness(m)
    basis = [m.loads]
    rm = recovery_map(m, f, _sr_rows(m), basis)
    rows = rm.rows
    @test !isempty(rm._clusters)
    rt = _sr_routed(m, rm)
    U = solve(f, load_matrix(m, f, basis))
    @test U[:, 1] == m.u[f._dofs]
    D = zeros(length(rows), 1); demands!(D, rm, f, U)
    ref = _sr_ref(m)
    Ue = reshape(ref.u[f._dofs], :, 1)
    De = zeros(length(rows), 1); demands!(De, rm, f, Ue)
    fmax = maximum(norm, ref.f)
    tol = min(max(2 * _sr_rel(m.u, ref.u), 1e-15), 3e-8)
    mem = reduce(vcat, rm._clusters)
    stiff = maximum(e -> maximum(abs.(m.frame_elements[e].K) * abs.(m.u[m.frame_elements[e].globalID])), mem)
    e_i = e_x = r_b = 0.0
    for (r, row) in enumerate(rows)
        rt[r] || continue
        el = row.quantity === :reaction ? nothing : m.frame_elements[row.target]
        if el === nothing
            d = m.nodes[row.target].globalID[row.k]
            v = ref.R[findfirst(==(d), m._fixedDOFs)]
            vs = m.reactions[d]; wk = 0.0
        else
            v = _sr_rowval(m, row, el.R' * ref.f[row.target] - el.Q)
            Ku = Asap._routed_Ku(el, m)
            vs = _sr_rowval(m, row, Ku)
            wk = sum(i -> abs(_sr_rowval(m, row, (e = zeros(12); e[i] = 1.0; e))) * abs(Ku[i]), 1:12)
        end
        e_i = max(e_i, abs(D[r] - v) / fmax)
        # the rounding bound: Float64 R·U + C over nnz + 13 terms, plus the 256-bit operator at
        # the cluster's stiff scale (|K_e||u_e|), from the actual rows, U and statics
        Rr = rm._R[r, :]
        n = nnz(Rr) + 13
        bx = n * (eps() * (dot(abs.(Rr), abs.(Ue[:, 1])) + abs(rm.C[r, 1]) + abs(v)) + 2.0^-256 * stiff)
        e_x = max(e_x, abs(De[r] - v) / bx)
        bs = n * (eps() * (dot(abs.(Rr), abs.(U[:, 1])) + abs(rm.C[r, 1]) + wk + abs(vs)) + 2.0^-256 * stiff)
        r_b = max(r_b, abs(D[r] - vs) / bs)
    end
    @test e_i <= tol          # rule (i)
    @test e_x <= 1            # exact U: the rows are the exact block elimination
    @test r_b <= 1            # (b): the map row is statics within the computed bound
    return (i = e_i / tol, exact = e_x, statics = r_b)
end

"""512-bit outputs at p for P-type models: positions + p·dX, the stub's E + p·dE, loads
× (1 + p·dl); u, reactions at the fixed DOFs and local end forces."""
function _sr_ref_at(m, p, dX, dE, dl)
    n = m.nDOFs; K = zeros(BigFloat, n, n)
    pos(nd) = big.(collect(nd.position)) .+ p .* big.(collect(get(dX, nd, (0.0, 0.0, 0.0))))
    Ks = map(m.frame_elements) do el
        pr = big.(collect(Asap._frame_section_props(el))); pr[1] += p * big(get(dE, el, 0.0))
        Asap._frame_K_global(el, pos(el.nodeStart), pos(el.nodeEnd), pr...)
    end
    for (el, Ke) in zip(m.frame_elements, Ks); K[el.globalID, el.globalID] .+= Ke; end
    F = zeros(BigFloat, n)
    for l in m.loads; F[l.node.globalID[1:3]] .+= big.(l.value) .* (1 + p * big(get(dl, l, 0.0))); end
    G = _sr_Gbig(m)
    ret = m._T === nothing ? m._freeDOFs : setdiff(m._freeDOFs, m._T.dependent)
    z = zeros(BigFloat, n); z[ret] = (G' * K * G)[ret, ret] \ (G' * F)[ret]
    u = G * z; r = K * u - F
    f = map(zip(m.frame_elements, Ks)) do (el, Ke)
        _, _, Λ = Asap._frame_geometry(pos(el.nodeStart), pos(el.nodeEnd), el.Ψ)
        Asap._fill_R12!(zeros(BigFloat, 12, 12), Λ) * (Ke * u[el.globalID])
    end
    return u, (G' * r)[m._fixedDOFs], f
end

"""512-bit central differences of `_sr_ref_at` (h = 1e-40)."""
_sr_ref_deriv(m, dX, dE, dl) = setprecision(BigFloat, 512) do
    h = big(1e-40)
    up, rp, fp = _sr_ref_at(m, h, dX, dE, dl); um, rn, fm = _sr_ref_at(m, -h, dX, dE, dl)
    Float64.((up - um) / 2h), Float64.((rp - rn) / 2h), [Float64.((a - b) / 2h) for (a, b) in zip(fp, fm)]
end

_sr_end(f, q) = q === :P ? -f[1] : q === :Vy ? f[2] : q === :Vz ? f[3] : q === :T ? -f[4] : q === :Mz ? -f[6] : f[5]

@testset "0107: near-rigid recovery (recovery map and derivatives)" begin
    @testset "T1 (map): rows against the 512-bit reference and statics" begin
        # P with a load on the stub top too (F_U ≠ 0: C's y·F_U term)
        Pt = _sr_model([(0.0, 0.0), (0.0, 5e-7), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)],
                       [(1, 2), (2, 3), (3, 4), (4, 5)], [1, 2, 13, 14], (P = copy(_SR_P5); P[4] = 3e3; P[5] = -2e4; P))
        for m in (Pt, _sr_P(1e-8), _sr_P(5e-7), _sr_Q(2e-6), _sr_R(2e-6), _sr_PL(5e-7),
                  _sr_PL(1e-5; ties = [(1, 2), (1, 3)], free6 = [2, 3]), _sr_plate(5e-7),
                  (_sr_seed(i) for i in (9808, 5876, 14035, 19387))...)
            e_ = _sr_mapcheck(m)
            @info "0107 T1 map" e_
        end
    end

    @testset "(a): the map's clusters rebuild statics' Ku and r bitwise" begin
        for m in (_sr_P(5e-7), _sr_Q(2e-6), _sr_PL(5e-7), _sr_plate(5e-7), _sr_seed(9808), _sr_seed(291))
            f = factor_stiffness(m)
            rec = Asap._map_recovery(m, f, _sr_rows(m), [m.loads])
            F = m._P .- m._Pf
            solved = filter(c -> c.solved, m._recovery.clusters)
            @test length(rec.cls) == length(solved)
            for c in solved
                k = findfirst(cm -> sort(cm.members) == sort(c.members), rec.cls)
                cm = rec.cls[k]
                @test cm.reactions == c.reactions
                Ku, r, _ = setprecision(BigFloat, 256) do
                    Asap._cluster_solve(m, cm, rec.lk, F, false)
                end
                @test Ku == c.Ku && r == c.r
            end
        end
    end

    @testset "T-B3: a zero-load column next to P's column" begin
        m = _sr_P(5e-7)
        f = factor_stiffness(m)
        rows = _sr_rows(m)
        rm1 = recovery_map(m, f, rows, [m.loads])
        rm2 = recovery_map(m, f, rows, [Asap.AbstractLoad[], m.loads])   # the zero column first
        @test rm2._clusters == rm1._clusters == [[1]]
        @test rm2._R == rm1._R && rm2.C[:, 2] == rm1.C[:, 1] && all(iszero, rm2.C[:, 1])
        # an unflagged model's map holds no cluster
        m0 = _sr_model([(0.0, 0.0), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)], [(1, 2), (2, 3), (3, 4)],
                       [1, 2, 3, 10, 11, 12], (P = zeros(12); P[4] = 1e4; P[5] = -5e4; P))
        @test isempty(recovery_map(m0, factor_stiffness(m0), _sr_rows(m0), [m0.loads])._clusters)
    end

    @testset "T-edit: a section edit moves the stub across η" begin
        m = _sr_P(1e-4)
        set_E!(m, k) = (m.frame_elements[1].section = Section(; A = 1e-2, E = 2e11 * k, G = 7.7e10 * k,
                                                              Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 0.0))
        set_E!(m, 1e-2); update!(m; values_only = true); Asap._first_order_state!(m, "test")
        @test only(Asap._recovery_clusters(m)).status === :solved
        e_ = _sr_check(m; must_fail = false)
        f = factor_stiffness(m)
        rm = recovery_map(m, f, _sr_rows(m), [m.loads])
        set_E!(m, 1e-4)                                   # β 4e-9 → 4e-11
        @test Asap._live_recovery(m) === nothing          # M15
        U = reshape(m.u[f._dofs], :, 1)
        @test_throws ArgumentError demands!(zeros(length(rm.rows), 1), rm, f, U)
        update!(m; values_only = true); Asap._first_order_state!(m, "test")
        @test isempty(Asap._recovery_clusters(m))
        ref = _sr_ref(m)
        # unflagged: Asap's own recovery, within the accepted η floor (0107 §10.1)
        @test norm(m.reactions[m._fixedDOFs] - ref.R) / norm(ref.R) <= Asap._RECOVERY_ETA
        @info "0107 T-edit" e_
    end

    @testset "T-Rload: a load at a cluster node is in C, not in R (0096 p4, 1 Jan 2027)" begin
        # P's stub with 1 kN, −2 kN at its top node 2, a node of the cluster: the routed rows
        # hold that load in C (y·F_U), so R·u misses it and reading R throws; demands! with the
        # load as a basis column is the 512-bit statics.
        P = zeros(15); P[4] = 1e3; P[5] = -2e3
        m = _sr_model([(0.0, 0.0), (0.0, 2e-6), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)],
                      [(1, 2), (2, 3), (3, 4), (4, 5)], [1, 2, 13, 14], P)
        f = factor_stiffness(m)
        rm = recovery_map(m, f, _sr_rows(m), [m.loads])
        @test rm._clusters == [[1]]
        @test_throws FieldError rm.R                # R is internal (1.6.0), clustered or not
        U = solve(f, load_matrix(m, f, [m.loads]))
        D = demands!(zeros(length(rm.rows), 1), rm, f, U)
        ref = _sr_ref(m)
        fmax = maximum(norm, ref.f)
        for (r, row) in enumerate(rm.rows)
            v = row.quantity === :reaction ?
                ref.R[findfirst(==(m.nodes[row.target].globalID[row.k]), m._fixedDOFs)] :
                _sr_rowval(m, row, m.frame_elements[row.target].R' * ref.f[row.target] - m.frame_elements[row.target].Q)
            @test abs(D[r] - v) <= 1e-8 * fmax
        end
        # the stub's axial force is the 2 kN, not in R·U alone
        r = findfirst(row -> row.target == 1 && row.quantity === :P && row.ξ == 0.5, rm.rows)
        @test abs(D[r]) > 1e3 && abs((rm._R * U)[r]) < 1.0
        # link rows (M55): PL2's stub between two slaves of the pinned master 1, loaded at its
        # top slave 3; the link force at 3 is ((S u) − F) there, from the 512-bit statics
        P6 = copy(_SR_P6); P6[7] = 1e3; P6[8] = -2e3
        m = _sr_model([(0.0, 0.0), (_SR_XM, 0.0), (_SR_XM, 2e-6), (_SR_XM, 3.0), (6.0, 3.0), (6.0, 0.0)],
                      [(2, 3), (3, 4), (4, 5), (5, 6)], [1, 2, 16, 17], P6; links = [(1, 2), (1, 3)], free6 = [2, 3])
        f = factor_stiffness(m)
        rows = [RecoveryRow(:link_force, l, k, 0.0) for l in 1:2 for k in (1, 3)]
        rm = recovery_map(m, f, rows, [m.loads])
        @test rm._clusters == [[1]]
        D = demands!(zeros(length(rows), 1), rm, f, solve(f, load_matrix(m, f, [m.loads])))
        ref = _sr_ref(m)
        F = m._P .- m._Pf
        for (r, row) in enumerate(rows)
            d = m.links[row.target].nodeB.globalID[row.k]
            v = -F[d]
            for (e, el) in enumerate(m.frame_elements), (i, g) in enumerate(el.globalID)
                g == d && (v += (el.R' * ref.f[e] - el.Q)[i])
            end
            @test abs(D[r] - v) <= 1e-8 * maximum(abs, F)
        end
    end

    @testset "T-shortcut: the unflagged mark skips only the u it was found at (critic, 5a1f8bf)" begin
        set_E!(m, k) = (m.frame_elements[1].section = Section(; A = 1e-2, E = 2e11 * k, G = 7.7e10 * k,
                                                              Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 0.0))
        # M50: solved unflagged, then an edit that flags the stub and update!, no re-solve: the
        # mark's edit counts no longer match, so the map runs the β pass and recovers.
        m = _sr_P(1e-4)
        set_E!(m, 1e-4); update!(m; values_only = true); Asap._first_order_state!(m, "test")
        @test isempty(Asap._recovery_clusters(m)) && Asap._known_unflagged(m, m.u)
        set_E!(m, 1e-2); update!(m; values_only = true)
        @test recovery_map(m, factor_stiffness(m), _sr_rows(m), [m.loads])._clusters == [[1]]
        # M51: own loads unflagged; a single other column (lateral only) flags the stub.
        m = _sr_P(1e-4)
        set_E!(m, 1e-3); update!(m; values_only = true); Asap._first_order_state!(m, "test")
        @test Asap._known_unflagged(m, m.u)
        lat = Asap.AbstractLoad[NodeForce(m.nodes[3], [1e4, 0.0, 0.0])]
        @test recovery_map(m, factor_stiffness(m), _sr_rows(m), [lat])._clusters == [[1]]
        # M52: a shear wall keeps the stub unflagged at u; the exclude_shells factor's U is the
        # bare portal's, where it flags.
        m = _sr_P(1e-4)
        ns = m.nodes
        ws = ShellSection(; t = 0.2, E = 3e10, ν = 0.2, ρ = 0.0)
        w = Model(ns, collect(m.frame_elements),
                  ShellTri3[ShellTri3((ns[2], ns[4], ns[3]), ws; membrane_only = true),
                            ShellTri3((ns[2], ns[5], ns[4]), ws; membrane_only = true)], collect(m.loads))
        Asap._first_order_state!(w, "test")
        @test isempty(Asap._recovery_clusters(w)) && Asap._known_unflagged(w, w.u)
        fe = factor_stiffness(w; exclude_shells = true)
        @test recovery_map(w, fe, _sr_rows(w), [w.loads])._clusters == [[1]]
    end

    @testset "T11: derivatives on P at 5e-7 against 512-bit central differences" begin
        m = _sr_P(5e-7)
        st, pt, cn, ld = m.frame_elements[1], m.nodes[2], m.nodes[3], m.loads[1]
        # (name, seed, dX, dE, dl): unit-relative seeds (1 m, ΔE = E, Δload = load)
        cases = [("stub top x", ParameterSeed(; nodes = [pt => (1.0, 0.0, 0.0)]), Dict(pt => (1.0, 0.0, 0.0)), Dict(), Dict()),
                 ("stub top z", ParameterSeed(; nodes = [pt => (0.0, 0.0, 1.0)]), Dict(pt => (0.0, 0.0, 1.0)), Dict(), Dict()),
                 ("stub E", ParameterSeed(; frames = [st => (; E = 2e11)]), Dict(), Dict(st => 2e11), Dict()),
                 ("load", ParameterSeed(; loads = [ld => collect(ld.value)]), Dict(), Dict(), Dict(ld => 1.0)),
                 ("corner x (control)", ParameterSeed(; nodes = [cn => (1.0, 0.0, 0.0)]), Dict(cn => (1.0, 0.0, 0.0)), Dict(), Dict())]
        # Pt: P with loads on the stub top (the cluster's U: (Gᵀ dF)_U) and on the pin (a
        # reaction row of the cluster), each seeded alone
        mt = _sr_model([(0.0, 0.0), (0.0, 5e-7), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)], [(1, 2), (2, 3), (3, 4), (4, 5)],
                       [1, 2, 13, 14], (P = copy(_SR_P5); P[1] = 2e3; P[4] = 3e3; P[5] = -2e4; P))
        lt, lp = (only(l for l in mt.loads if l.node === mt.nodes[a]) for a in (2, 1))
        casest = [("stub-top load (U)", ParameterSeed(; loads = [lt => collect(lt.value)]), Dict(), Dict(), Dict(lt => 1.0)),
                  ("pin load (reaction row)", ParameterSeed(; loads = [lp => collect(lp.value)]), Dict(), Dict(), Dict(lp => 1.0))]
        for (m, cases) in ((m, cases), (mt, casest))
            f = factor_stiffness(m)
            seeds = [c[2] for c in cases]
            basis = [m.loads]
            U = solve(f, load_matrix(m, f, basis))
            rows = RecoveryRow[]
            for e in eachindex(m.frame_elements), q in (:P, :Vz, :My); push!(rows, RecoveryRow(q, e, 0, 0.0)); end
            for d in m._fixedDOFs; push!(rows, RecoveryRow(:reaction, (d - 1) ÷ 6 + 1, (d - 1) % 6 + 1, 0.0)); end
            rm = recovery_map(m, f, rows, basis)
            @test rm._clusters == [[1]]
            D0 = zeros(length(rows), 1); demands!(D0, rm, f, U)
            du1 = displacement_tangent(m, f, m.u, seeds)
            dU = displacement_tangent(m, f, U, basis, seeds)
            dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
            W = [sin(1.7r) for r in eachindex(rows), _ in 1:1]
            ga = demand_adjoint(m, f, rm, U, W, basis, seeds)
            wu = [m._DOFs[d] ? cos(0.3d) : 0.0 for d in 1:m.nDOFs]
            gu = displacement_adjoint(m, f, m.u, wu, seeds)
            # rel ≤ 1e-8, abs ≤ 1e-9 of the scale: the larger of the largest true derivative and
            # the outputs themselves (the seeds are unit-relative)
            err(a, b, sc) = maximum(abs.(a .- b) ./ (1e-8 .* abs.(b) .+ 1e-9 * sc))
            for (j, (name, _, dX, dE, dl)) in enumerate(cases)
                du_r, dR_r, df_r = _sr_ref_deriv(m, dX, dE, dl)
                Dref = [row.quantity === :reaction ? dR_r[findfirst(==(m.nodes[row.target].globalID[row.k]), m._fixedDOFs)] :
                        _sr_end(df_r[row.target], row.quantity) for row in rows]
                su = max(maximum(abs, du_r), maximum(abs, m.u)); sd = max(maximum(abs, Dref), maximum(abs, D0))
                e_u1 = err(du1[:, j], du_r, su)
                e_ub = err(full_displacements(f, dU[:, :, j])[:, 1], du_r, su)
                e_d = err(dD[:, 1, j], Dref, sd)
                @test e_u1 <= 1 && e_ub <= 1 && e_d <= 1
                # adjoint = Wᵀ·tangent to 1e-12 of the same scale
                @test abs(ga[j] - dot(W, dD[:, 1, j])) <= 1e-12 * sum(abs, W) * sd
                @test abs(gu[j] - dot(wu, du1[:, j])) <= 1e-12 * sum(abs, wu) * su
                @info "0107 T11 $name" e_u1 e_ub e_d
            end
        end
        # A line load on the cluster member (P's stub at 1e-4) seeded alone: its dQ_e reaches the
        # member rows through `_foreach_cluster_partial`. The model is linear in the load, so
        # the reference is the 512-bit solve under that load alone (F = −pf; Q_e as Asap's).
        X = [(0.0, 0.0), (0.0, 1e-4), (0.0, 3.0), (6.0, 3.0), (6.0, 0.0)]
        nd = [Node([x[1], 0.0, x[2]], [!(a in (1, 5)), false, !(a in (1, 5)), false, true, false]) for (a, x) in enumerate(X)]
        els = Element[Element(nd[i], nd[j], _SR_SEC) for (i, j) in [(1, 2), (2, 3), (3, 4), (4, 5)]]
        ll = LineLoad(els[1], [2e6, 0.0, 0.0])
        m = Model(nd, els, Asap.AbstractLoad[NodeForce(nd[3], [1e4, 0.0, -5e4]), NodeForce(nd[4], [0.0, 0.0, -5e4]), ll])
        Asap._first_order_state!(m, "test")
        f = factor_stiffness(m)
        @test [c.status for c in Asap._recovery_clusters(m)] == [:solved] && maximum(abs, m._P[els[1].globalID]) == 0
        seeds = [ParameterSeed(; loads = [ll => collect(ll.value)])]
        basis = [m.loads]
        U = solve(f, load_matrix(m, f, basis))
        rows = RecoveryRow[]
        for e in eachindex(els), q in (:P, :Vy, :Vz, :My, :Mz); push!(rows, RecoveryRow(q, e, 0, 0.0)); end
        for d in m._fixedDOFs; push!(rows, RecoveryRow(:reaction, (d - 1) ÷ 6 + 1, (d - 1) % 6 + 1, 0.0)); end
        rm = recovery_map(m, f, rows, basis)
        @test rm._clusters == [[1]]
        du_r, Dref = setprecision(BigFloat, 512) do
            n = m.nDOFs; K = zeros(BigFloat, n, n)
            for el in els; K[el.globalID, el.globalID] .+= _sr_Kbig(el); end
            F = .-big.(m._Pf); G = _sr_Gbig(m)
            z = zeros(BigFloat, n); z[m._freeDOFs] = (G' * K * G)[m._freeDOFs, m._freeDOFs] \ (G' * F)[m._freeDOFs]
            u = G * z; R = (G' * (K * u - F))[m._fixedDOFs]
            fl = [Float64.(el.R * (_sr_Kbig(el) * u[el.globalID] + (el === els[1] ? el.Q : zeros(12)))) for el in els]
            Float64.(u), [row.quantity === :reaction ? Float64(R[findfirst(==(m.nodes[row.target].globalID[row.k]), m._fixedDOFs)]) :
                          _sr_end(fl[row.target], row.quantity) for row in rows]
        end
        dU = displacement_tangent(m, f, U, basis, seeds)
        dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
        W = [sin(1.7r) for r in eachindex(rows), _ in 1:1]
        ga = demand_adjoint(m, f, rm, U, W, basis, seeds)
        su, sd = maximum(abs, du_r), maximum(abs, Dref)
        e_u = maximum(abs, displacement_tangent(m, f, m.u, seeds)[:, 1] .- du_r) / su
        e_ub = maximum(abs, full_displacements(f, dU[:, :, 1])[:, 1] .- du_r) / su
        e_d = maximum(abs, dD[:, 1, 1] .- Dref) / sd
        @test e_u <= 1e-8 && e_ub <= 1e-8 && e_d <= 1e-8
        @test abs(ga[1] - dot(W, dD[:, 1, 1])) <= 1e-12 * sum(abs, W) * sd
        @info "0107 T11 line load on the cluster member" e_u e_ub e_d
        # a seed that moves a link on a solved cluster's block is refused (PL)
        m = _sr_PL(5e-7)
        f = factor_stiffness(m)
        err_ = try displacement_tangent(m, f, m.u, [ParameterSeed(; nodes = [m.nodes[2] => (1.0, 0.0, 0.0)])]); nothing catch e; e end
        @test err_ isa AsapAnalysisError && err_.kind === :recovery && err_.data.reason === :link_seed
    end
end
