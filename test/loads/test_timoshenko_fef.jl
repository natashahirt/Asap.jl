#=
Fixed-end forces of Timoshenko members (shear correction and carry-over, `_q_release`)
=====================================================================================

The member-load fixed-end forces of a member with finite shear areas, against an exact
oracle that does not use them: the same member split at the nodes of a Gauss rule, with
the load applied as nodal forces and moments at those nodes.

Why the oracle is exact (no discretisation error): the frame element is exact for nodal
loads (its stiffness is the exact Timoshenko one, test_released_stiffness.jl), so the
split model's end reactions are exact for its nodal loads. A reaction is linear in the
load: by reciprocity it is the integral of the load times an influence line, the member's
deflection (for a force) or section rotation (for a couple) under a unit end motion. Those
are cubic and quadratic in x for a Timoshenko member with any end release. A load linear
on a segment times a cubic is of degree 4, which three-point Gauss–Legendre integrates
exactly. So nodal loads w(x_g)·W_g at the Gauss points of each segment of the load give
the same reactions as the distributed load, to round-off.

Tolerance (ENGINEERING JUDGMENT): rtol 1e-9 of the largest reaction. The two models are
equal in exact arithmetic; they differ by the round-off of a solve with up to ~20 nodes.
The shear parameters Φy ≈ 0.42 and Φz ≈ 0.63 make the correction 10–40 % of the end
moments, so a wrong or missing term fails by many orders of magnitude.
=#

using Test
using Asap
using Asap: ElementDisplacements, ElementInternalForces   # internal (0067: not exported)
using ForwardDiff
using LinearAlgebra
using Random

const _TF_L = 2.4
const _TF_E, _TF_G = 200e9, 80e9
# A, E, G, Iz, Iy, J, ρ; Ay, Az: Φy = 12E·Iz/(G·Ay·L²), Φz = 12E·Iy/(G·Az·L²)
_tf_section(Ay, Az) = Section(; A = 0.012, E = _TF_E, G = _TF_G, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0, Ay = Ay, Az = Az)
const _TF_SEC = _tf_section(0.001, 0.00025)
const _TF_RELEASES = (:fixedfixed, :fixedfree, :freefixed, :freefree, :joist,
                      :fixedfree_torsion, :freefixed_torsion)

# The release of the first and last part of a member split at interior nodes: the member's
# released ends stay released, its interior is continuous.
const _TF_SPLIT = Dict(:fixedfixed => (:fixedfixed, :fixedfixed),
                       :fixedfree => (:fixedfixed, :fixedfree),
                       :freefixed => (:freefixed, :fixedfixed),
                       :freefree => (:freefixed, :fixedfree),
                       :joist => (:freefixed_torsion, :fixedfree_torsion),
                       :fixedfree_torsion => (:fixedfixed, :fixedfree_torsion),
                       :freefixed_torsion => (:freefixed_torsion, :fixedfixed))

const _TF_GX = (-sqrt(3 / 5), 0.0, sqrt(3 / 5))
const _TF_GW = (5 / 9, 8 / 9, 5 / 9)

"""Gauss points and weights (m) of the segments [s[i], s[i+1]] (normalized) of a member
of length L."""
function _tf_gauss(s)
    xs = Float64[]; ws = Float64[]
    for i in 1:(length(s) - 1)
        a, b = s[i] * _TF_L, s[i + 1] * _TF_L
        b - a < 1e-12 && continue
        for k in 1:3
            push!(xs, (a + b) / 2 + (b - a) / 2 * _TF_GX[k]); push!(ws, (b - a) / 2 * _TF_GW[k])
        end
    end
    return xs, ws
end

"""Global reactions (12: start, end) of the member along +X with fixed end nodes, release
`rel`, section `sec`: as one element with the load `mkload(el)`."""
function _tf_member(rel, sec, mkload)
    a = Node([0.0, 0.0, 0.0], :fixed); b = Node([_TF_L, 0.0, 0.0], :fixed)
    el = Element(a, b, sec; release = rel)
    m = Model([a, b], Asap.FrameElement[el], Asap.AbstractLoad[mkload(el)])
    Asap._first_order_state!(m, "test")
    return [m.reactions[a.globalID]; m.reactions[b.globalID]]
end

"""The same, split at the positions `xs` (m) with nodal forces `F[k]` and moments `M[k]`
(global) there."""
function _tf_split(rel, sec, xs, F, M)
    order = sortperm(xs)
    pts = [0.0; xs[order]; _TF_L]
    # Interior nodes: twist held (no load has a torque about the member, so its reaction
    # is zero), else a member released in torsion at both ends would be a mechanism.
    nodes = [Node([x, 0.0, 0.0], i == 1 || i == length(pts) ? :fixed : [true, true, true, false, true, true])
             for (i, x) in enumerate(pts)]
    r1, r2 = _TF_SPLIT[rel]
    n = length(nodes) - 1
    els = Asap.FrameElement[Element(nodes[i], nodes[i + 1], sec;
                                    release = i == 1 ? r1 : i == n ? r2 : :fixedfixed)
                            for i in 1:n]
    loads = Asap.AbstractLoad[]
    for (j, k) in enumerate(order)
        any(!iszero, F[k]) && push!(loads, NodeForce(nodes[j + 1], F[k]))
        any(!iszero, M[k]) && push!(loads, NodeMoment(nodes[j + 1], M[k]))
    end
    m = Model(nodes, els, loads)
    Asap._first_order_state!(m, "test")
    return [m.reactions[nodes[1].globalID]; m.reactions[nodes[end].globalID]]
end

_tf_rel(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))

# The load cases: (name, member load, oracle nodal loads (xs, F, M)).
const _TF_W = [300.0, -1200.0, -2000.0]                  # line load, N/m (global)
const _TF_P = [500.0, 1500.0, -2500.0]; const _TF_A = 0.37 # point load, N
const _TF_TS, _TF_TW, _TF_TQ = [0.1, 0.45, 0.8], [0.5, 1.4, 0.3], 2000.0
const _TF_TD = (0.2, 0.3, -1.0) ./ norm((0.2, 0.3, -1.0))
# moment profile (global, per Pa): components along global Y and Z only, so no torque on
# the member along +X (local y = +Z, z = −Y for this member: both bending couples).
const _TF_MS = [0.2, 0.55, 0.9]
const _TF_MM = [(0.0, 0.3, -0.2), (0.0, -0.1, 0.5), (0.0, 0.4, 0.25)]

function _tf_cases()
    cases = Tuple{Symbol, Function, Tuple}[]
    push!(cases, (:point, el -> PointLoad(el, _TF_A, _TF_P),
                  ([_TF_A * _TF_L], [_TF_P], [zeros(3)])))
    xs, ws = _tf_gauss([0.0, 0.5, 1.0])
    push!(cases, (:line, el -> LineLoad(el, _TF_W),
                  (xs, [_TF_W .* w for w in ws], [zeros(3) for _ in xs])))
    xs, ws = _tf_gauss(_TF_TS)
    wint(x) = (s = x / _TF_L; i = searchsortedlast(_TF_TS, s); i = clamp(i, 1, length(_TF_TS) - 1);
               t = (s - _TF_TS[i]) / (_TF_TS[i + 1] - _TF_TS[i]);
               _TF_TW[i] + t * (_TF_TW[i + 1] - _TF_TW[i]))
    push!(cases, (:tributary, el -> TributaryLoad(el, _TF_TS, _TF_TW, _TF_TQ, _TF_TD),
                  (xs, [collect(_TF_TD) .* (_TF_TQ * wint(x) * w) for (x, w) in zip(xs, ws)],
                   [zeros(3) for _ in xs])))
    xs, ws = _tf_gauss(_TF_MS)
    mint(x) = (s = x / _TF_L; i = clamp(searchsortedlast(_TF_MS, s), 1, length(_TF_MS) - 1);
               t = (s - _TF_MS[i]) / (_TF_MS[i + 1] - _TF_MS[i]);
               collect(_TF_MM[i]) .+ t .* (collect(_TF_MM[i + 1]) .- collect(_TF_MM[i])))
    push!(cases, (:couple, el -> TributaryLoad(el, [0.0, 1.0], [0.0, 0.0], _TF_TQ;
                                                 moment_positions = _TF_MS, moments = _TF_MM),
                  (xs, [zeros(3) for _ in xs], [mint(x) .* (_TF_TQ * w) for (x, w) in zip(xs, ws)])))
    return cases
end

@testset "Timoshenko fixed-end forces (shear correction, carry-over)" begin
    Φy, Φz = Asap._shear_params(_TF_E, _TF_G, 8e-5, 3e-5, 0.001, 0.00025, _TF_L)
    @test 0.3 < Φy < 0.5 && 0.5 < Φz < 0.7          # the regime the tolerance assumes

    @testset "Against the split member ($rel, $name)" for rel in _TF_RELEASES,
            (name, mk, (xs, F, M)) in _tf_cases()
        r = _tf_member(rel, _TF_SEC, mk)
        ref = _tf_split(rel, _TF_SEC, xs, F, M)
        @test _tf_rel(r, ref) < 1e-9
        # Bernoulli–Euler fixed-end forces on this Timoshenko member are wrong by far more
        # than the tolerance (the defect this fixes; a released end with a couple or a
        # point load). FreeFree is statically determinate: no change.
        rel in (:freefree, :joist) ||
            @test _tf_rel(_tf_member(rel, _tf_section(Inf, Inf), mk), ref) > 1e-3 ||
                  name === :line && rel === :fixedfixed     # uniform: m₁ + m₂ = 0
    end

    @testset "Element statics closure ($rel, $name, $(isfinite(sec.Ay) ? "Timoshenko" : "Bernoulli–Euler"))" for rel in _TF_RELEASES,
            (name, mk, (xs, F, M)) in _tf_cases(), sec in (_TF_SEC, _tf_section(Inf, Inf))
        # The member's end forces balance its load (force and moment about the start), the
        # load resultant taken from the oracle's nodal loads (exact for its profile).
        r = _tf_member(rel, sec, mk)
        Ftot = sum(F); Mtot = sum(M) .+ sum(cross([x, 0.0, 0.0], f) for (x, f) in zip(xs, F))
        scale = max(norm(Ftot), norm(Mtot) / _TF_L, 1.0)
        @test norm(r[1:3] .+ r[7:9] .+ Ftot) < 1e-10 * scale
        @test norm(r[4:6] .+ r[10:12] .+ cross([_TF_L, 0.0, 0.0], r[7:9]) .+ Mtot) < 1e-10 * scale * _TF_L
    end

    @testset "The closed forms of the derivation (point load, uniform couple)" begin
        # Point load P at a: m₁ = (P a b²/L²)(1 + ΦL/(2b))/(1 + Φ), x–y plane (local y = +Z).
        P, a = 1e4, 0.8; b = _TF_L - a
        qof(mkl) = (el = Element(Node([0.0, 0, 0], :fixed), Node([_TF_L, 0, 0], :fixed), _TF_SEC);
                    ld = mkl(el); Asap._first_order_state!(Model([el.nodeStart, el.nodeEnd],
                        Asap.FrameElement[el], Asap.AbstractLoad[ld]), "test"); Asap.q(ld))
        q = qof(el -> PointLoad(el, a / _TF_L, [0.0, 0.0, -P]))
        @test q[6] ≈ P * a * b^2 / _TF_L^2 * (1 + Φy * _TF_L / (2b)) / (1 + Φy) rtol = 1e-13
        @test q[12] ≈ -P * a^2 * b / _TF_L^2 * (1 + Φy * _TF_L / (2a)) / (1 + Φy) rtol = 1e-13
        # Φ = 0: the Bernoulli–Euler fixed-end moments P a b²/L², P a² b/L² (fixed-end beam,
        # concentrated load at any point; e.g. AISC Manual Table 3-23, whose text is not
        # searchable in the corpus: a standard result, also the m₁ above at Φ = 0).
        qb = (el = Element(Node([0.0, 0, 0], :fixed), Node([_TF_L, 0, 0], :fixed), _tf_section(Inf, Inf));
              ld = PointLoad(el, a / _TF_L, [0.0, 0.0, -P]);
              Asap._first_order_state!(Model([el.nodeStart, el.nodeEnd], Asap.FrameElement[el],
                                             Asap.AbstractLoad[ld]), "test"); Asap.q(ld))
        @test qb[6] ≈ P * a * b^2 / _TF_L^2 rtol = 1e-13
        @test qb[12] ≈ -P * a^2 * b / _TF_L^2 rtol = 1e-13
        @test qb[2] ≈ P * b^2 * (3a + b) / _TF_L^3 rtol = 1e-13
        # Uniform couple m about local z over the whole member: end moments −Φy m L/(2(1+Φy))
        # each (zero for Bernoulli–Euler), end shears statics.
        mz = 700.0                                            # local z = −global Y
        q = qof(el -> TributaryLoad(el, [0.0, 1.0], [0.0, 0.0], 1.0; moment_positions = [0.0, 1.0],
                                    moments = [(0.0, -mz, 0.0), (0.0, -mz, 0.0)]))                                      # couple about z: plane x–y
        @test q[6] ≈ -Φy * mz * _TF_L / (2 * (1 + Φy)) rtol = 1e-12
        @test q[12] ≈ q[6] rtol = 1e-12
        @test q[2] + q[8] ≈ 0 atol = 1e-9 * mz
        @test q[6] + q[12] + _TF_L * q[8] + mz * _TF_L ≈ 0 atol = 1e-9 * mz * _TF_L
    end

    @testset "Φ → 0 recovers Bernoulli–Euler ($rel)" for rel in _TF_RELEASES
        # The correction is O(Φ): at Φ ~ 1e-7 the fixed-end forces are within 1e-6 of the
        # Bernoulli–Euler ones; with Ay = Az = Inf they are equal (Φ = 0 exactly).
        for (name, mk, _) in _tf_cases()
            be = _tf_member(rel, _tf_section(Inf, Inf), mk)
            @test _tf_member(rel, _tf_section(1e4, 1e4), mk) ≈ be rtol = 1e-6
            el = Element(Node([0.0, 0, 0], :fixed), Node([_TF_L, 0, 0], :fixed),
                         _tf_section(Inf, Inf); release = rel)
            @test Asap._shear_params(el) === (0.0, 0.0)
        end
    end

    @testset "Recovered fields: ends equal the end forces ($rel, $name)" for rel in _TF_RELEASES,
            (name, mk, _) in _tf_cases()
        # (a couple on a general orientation has a torque, which :freefree refuses)
        (rel === :freefree && name === :couple) && continue
        # A general orientation and free nodes, so the end forces carry K·u as well as q.
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([0.0, 0.0, 3.0], :free)
        c = Node([2.0, 0.6, 3.4], :free); d = Node([2.0, 0.6, 0.0], :fixed)
        beam = Element(b, c, _TF_SEC; release = rel); beam.Ψ = 0.4
        els = Asap.FrameElement[Element(a, b, _TF_SEC), Element(d, c, _TF_SEC), beam]
        loads = Asap.AbstractLoad[NodeForce(b, [2e3, -1e3, -3e3]), NodeMoment(c, [-400.0, 600.0, 200.0]),
                                  mk(beam)]
        m = Model([a, b, c, d], els, loads); Asap._first_order_state!(m, "test")
        F = ElementInternalForces(beam, m; resolution = 7)
        n = length(F.P)
        ends = [-F.P[1], F.Vy[1], F.Vz[1], -F.T[1], F.My[1], -F.Mz[1],
                F.P[n], -F.Vy[n], -F.Vz[n], F.T[n], -F.My[n], F.Mz[n]]
        @test _tf_rel(ends, beam.forces) < 1e-11
    end

    # The line and point accumulators stay allocation-free with the shear field added
    # (as test_recovery_kernels.jl for Bernoulli–Euler).
    @testset "Timoshenko member-load accumulators do not allocate ($rel, $kind)" for rel in _TF_RELEASES,
            kind in (:line, :point)
        a = Node([0.0, 0, 0], :fixed); b = Node([_TF_L, 0.3, 0.5], :fixed)
        beam = Element(a, b, _TF_SEC; release = rel)
        ld = kind === :line ? LineLoad(beam, _TF_W) : PointLoad(beam, _TF_A, _TF_P)
        Asap._first_order_state!(Model([a, b], Asap.FrameElement[beam], Asap.AbstractLoad[ld]), "test")
        ep = Asap.ElementProps(beam); xs = collect(range(0, beam.length, 21)); o = Asap._forces_out(21)
        fa(ld, xs, o, ep) = Asap.accumulate_force!(ld, xs, o.P, o.Mz, o.Vy, o.My, o.Vz, o.T, ep)
        fa(ld, xs, o, ep)
        @test (@allocated fa(ld, xs, o, ep)) == 0
    end

    # Load derivatives on a Timoshenko member (sensitivity.jl, `_element_load_global`): its
    # fixed-end forces depend on E, G, I and A through Φ, so a section seed moves the load
    # vector as well as K. Tangent vs central differences of the full solve (Richardson,
    # relative step 1e-3; tolerance ENGINEERING JUDGMENT as test_load_sensitivities.jl:
    # rtol 1e-6, convergence check 1e-7).
    @testset "Load derivatives: section seeds on a Timoshenko member ($rel)" for rel in (:fixedfree, :fixedfixed)
        props0 = (E = _TF_E, G = _TF_G, Iz = 8e-5, Iy = 3e-5, Ay = 0.001, Az = 0.00025)
        function build(pr)
            sec = Section(; A = 0.012, E = pr.E, G = pr.G, Iz = pr.Iz, Iy = pr.Iy, J = 2e-6, ρ = 7850.0, Ay = pr.Ay, Az = pr.Az)
            a = Node([0.0, 0.0, 0.0], :fixed); b = Node([0.0, 0.0, 3.0], :free)
            c = Node([_TF_L, 0.4, 3.2], :fixed)
            col = Element(a, b, _tf_section(Inf, Inf))
            beam = Element(b, c, sec; release = rel); beam.Ψ = 0.3
            loads = Asap.AbstractLoad[
                TributaryLoad(beam, _TF_TS, _TF_TW, _TF_TQ, _TF_TD;
                              moment_positions = _TF_MS, moments = _TF_MM),
                PointLoad(beam, _TF_A, _TF_P), NodeForce(b, [1e3, -500.0, 0.0])]
            m = Model([a, b, c], Asap.FrameElement[col, beam], loads); Asap._first_order_state!(m, "test")
            return m, beam
        end
        # A-101 (area F): the same check on a Bernoulli–Euler member (Ay = Az = Inf), whose
        # fixed-end forces do not depend on the section.
        be = merge(props0, (Ay = Inf, Az = Inf))
        for (pr0, key) in [[(props0, k) for k in (:E, :G, :Iz, :Iy, :Ay, :Az)];
                           [(be, k) for k in (:E, :G, :Iz, :Iy)]]
            m, beam = build(pr0)
            du = displacement_tangent(m, factor_stiffness(m), m.u, [ParameterSeed(frames = [beam => NamedTuple{(key,)}((1.0,))])])[:, 1]
            p0 = pr0[key]
            u_at(v) = build(merge(pr0, NamedTuple{(key,)}((v,))))[1].u
            D(h) = (u_at(p0 + h) .- u_at(p0 - h)) ./ (2h)
            R(h) = (4 .* D(h / 2) .- D(h)) ./ 3
            h = 1e-3 * p0
            r1, r2 = R(h), R(h / 2)
            @test isapprox(r1, r2; rtol = 1e-7)
            @test isapprox(du, r2; rtol = 1e-6)
        end
    end
end

# =============================================================================
# Span deflections of Timoshenko members (`_deflections!`: `_shape_sum`,
# `release_end_rotations!`, `_add_shear_sag!`)
# ====================================================================================
#
# The deflected shape of a member with finite shear areas, against an exact oracle that
# does not use the span kernels: the same member split at the stations and at the nodes of
# a Gauss rule, with the load as nodal forces and moments there, in the same frame. Its
# nodal displacements at the stations are exact: the element is exact for nodal loads,
# and the displacement at a station is the integral of the load against an influence line
# (Maxwell) that is cubic in the load position (quadratic for a couple) on each side of
# the station. So with the load's segments also split at the stations, three-point Gauss
# nodes give it exactly (as for the fixed-end forces above).
#
# The member sits in a frame (free, rotating ends; a general orientation and roll), so
# both parts are tested: the end-motion shape (Timoshenko shape functions and the released
# end's rotation from the condensed stiffness) and the span sag.
#
# Tolerance (ENGINEERING JUDGMENT): rtol 1e-9 of the largest transverse station displacement; the two
# models are equal in exact arithmetic. Φy ≈ 0.42, Φz ≈ 0.63, so the shear part is 10–40 %
# of the member's own deflection and a wrong term fails by orders of magnitude.
# =============================================================================

const _TD_NST = 9                                        # stations: k·L/8
_td_stations() = collect(range(0.0, 1.0, _TD_NST))

"""The frame: column a–b, the member b–c (release `rel`, section `sec`, roll 0.4), column
d–c; nodal loads at b and c, and the member load `mk(member)` (or, split, its nodal
loads). Returns the member's local displacements (Dx, Dy, Dz) at the stations."""
function _td_frame(rel, sec, mk; split = nothing)
    a = Node([0.0, 0.0, 0.0], :fixed); b = Node([0.0, 0.0, 3.0], :free)
    c = Node([_TF_L, 0.0, 3.0], :free); d = Node([_TF_L, 0.0, 0.0], :fixed)
    # the member along +X at the default roll + 0.4 (as _tf_member: local y ≈ +Z)
    csec = _tf_section(Inf, Inf)
    cols = Asap.FrameElement[Element(a, b, csec), Element(d, c, csec)]
    nl = Asap.AbstractLoad[NodeForce(b, [2e3, -1e3, -3e3]), NodeMoment(c, [-400.0, 600.0, 200.0])]
    if split === nothing
        beam = Element(b, c, sec; release = rel); beam.Ψ = π / 2 + 0.4
        m = Model([a, b, c, d], [cols; beam], [nl; mk(beam)]); Asap._first_order_state!(m, "test")
        return permutedims(ElementDisplacements(beam, m; resolution = _TD_NST).ulocal)
    end
    xs, F, M = split
    st = _td_stations()[2:(end - 1)] .* _TF_L
    pts = sort(unique([xs; st]))
    # :freefree has no torsion member-wide: hold the twist of its interior nodes.
    inner = [Node([x, 0.0, 3.0], rel === :freefree ? [true, true, true, false, true, true] : :free)
             for x in pts]
    chain = [b; inner; c]
    r1, r2 = _TF_SPLIT[rel]
    n = length(chain) - 1
    els = Asap.FrameElement[]
    for i in 1:n
        e = Element(chain[i], chain[i + 1], sec; release = i == 1 ? r1 : i == n ? r2 : :fixedfixed)
        e.Ψ = π / 2 + 0.4
        push!(els, e)
    end
    loads = copy(nl)
    for (k, x) in enumerate(xs)
        nd = inner[findfirst(==(x), pts)]
        any(!iszero, F[k]) && push!(loads, NodeForce(nd, F[k]))
        any(!iszero, M[k]) && push!(loads, NodeMoment(nd, M[k]))
    end
    m = Model([a, b, c, d, inner...], [cols; els], loads); Asap._first_order_state!(m, "test")
    R3 = els[1].R[1:3, 1:3]                              # every part has the same axes
    out = zeros(_TD_NST, 3)
    for (i, s) in enumerate(_td_stations())
        nd = s == 0 ? b : s == 1 ? c : inner[findfirst(x -> isapprox(x, s * _TF_L; atol = 1e-12), pts)]
        out[i, :] = R3 * nd.displacement[1:3]
    end
    return out
end

"""The oracle's nodal loads for a case, with the load segments also split at the stations."""
function _td_split_loads(name)
    st = _td_stations()
    if name === :point
        return ([_TF_A * _TF_L], [_TF_P], [zeros(3)])
    elseif name === :line
        xs, ws = _tf_gauss(st)
        return (xs, [_TF_W .* w for w in ws], [zeros(3) for _ in xs])
    elseif name === :tributary
        s = sort(unique([_TF_TS; filter(x -> _TF_TS[1] < x < _TF_TS[end], st)]))
        xs, ws = _tf_gauss(s)
        wint(x) = (u = x / _TF_L; i = clamp(searchsortedlast(_TF_TS, u), 1, length(_TF_TS) - 1);
                   t = (u - _TF_TS[i]) / (_TF_TS[i + 1] - _TF_TS[i]); _TF_TW[i] + t * (_TF_TW[i + 1] - _TF_TW[i]))
        return (xs, [collect(_TF_TD) .* (_TF_TQ * wint(x) * w) for (x, w) in zip(xs, ws)],
                [zeros(3) for _ in xs])
    else
        s = sort(unique([_TF_MS; filter(x -> _TF_MS[1] < x < _TF_MS[end], st)]))
        xs, ws = _tf_gauss(s)
        mint(x) = (u = x / _TF_L; i = clamp(searchsortedlast(_TF_MS, u), 1, length(_TF_MS) - 1);
                   t = (u - _TF_MS[i]) / (_TF_MS[i + 1] - _TF_MS[i]);
                   collect(_TF_MM[i]) .+ t .* (collect(_TF_MM[i + 1]) .- collect(_TF_MM[i])))
        return (xs, [zeros(3) for _ in xs], [mint(x) .* (_TF_TQ * w) for (x, w) in zip(xs, ws)])
    end
end

@testset "Timoshenko span deflections" begin
    @testset "Against the split member ($rel, $name)" for rel in _TF_RELEASES,
            (name, mk, _) in _tf_cases()
        D = _td_frame(rel, _TF_SEC, mk)
        ref = _td_frame(rel, _TF_SEC, mk; split = _td_split_loads(name))
        # Transverse (Dy, Dz) only: the axial Dx of `_deflections!` is linear between the
        # ends, without the span part of an axial member load (register; for every
        # section, not only Timoshenko).
        @test maximum(abs.(D[:, 2:3] .- ref[:, 2:3])) / maximum(abs.(ref[:, 2:3])) < 1e-9
    end

    @testset "End motion only ($rel)" for rel in _TF_RELEASES
        # No member load: the Timoshenko shape functions and released-end rotation alone.
        none(el) = NodeForce(el.nodeEnd, [0.0, 0.0, 0.0])
        D = _td_frame(rel, _TF_SEC, none)
        ref = _td_frame(rel, _TF_SEC, none; split = (Float64[], Vector{Float64}[], Vector{Float64}[]))
        @test maximum(abs.(D .- ref)) / maximum(abs.(ref)) < 1e-9
    end

    @testset "Φ → 0 recovers Bernoulli–Euler ($rel)" for rel in _TF_RELEASES
        for (name, mk, _) in _tf_cases()
            be = _td_frame(rel, _tf_section(Inf, Inf), mk)
            @test _td_frame(rel, _tf_section(1e4, 1e4), mk) ≈ be rtol = 1e-6
        end
    end

    @testset "Timoshenko deflection accumulators do not allocate ($rel, $kind)" for rel in _TF_RELEASES,
            kind in (:line, :point)
        a = Node([0.0, 0, 0], :fixed); b = Node([_TF_L, 0.3, 0.5], :fixed)
        beam = Element(a, b, _TF_SEC; release = rel)
        ld = kind === :line ? LineLoad(beam, _TF_W) : PointLoad(beam, _TF_A, _TF_P)
        Asap._first_order_state!(Model([a, b], Asap.FrameElement[beam], Asap.AbstractLoad[ld]), "test")
        ep = Asap.ElementProps(beam); xs = collect(range(0, beam.length, 21)); d = Asap._deflections_out(21)
        da(ld, xs, d, ep) = Asap.accumulatedisp!(ld, xs, d.Dx, d.Dy, d.Dz, ep)
        da(ld, xs, d, ep)
        @test (@allocated da(ld, xs, d, ep)) == 0
    end
end
