using Asap
using Test
using LinearAlgebra
using Unitful

# The distributed moment of a TributaryLoad (A-47 3b-5): torque and bending couples.
#
# References:
#   - hand statics: a uniform torque t on a member with torsion held at both ends,
#     end torques tL/2 and T(x) = t(L/2 − x); one end released, the other end takes
#     all; a uniform couple m0 about a transverse axis on a fixed-fixed member, end
#     shears ±m0, no end moments, constant shear, no bending moment; on a simple span
#     (joist, free-free) the reactions balance ∫ m dx;
#   - independent: the same member cut into 200 elements with the moment lumped into
#     NodeMoment loads (exact integral of m over each node's half-elements), whose
#     end forces, internal forces (at element midpoints) and deflections converge to
#     the kernel's.

const _TM_SEC = Section(0.01, 200e9, 77e9, 1e-4, 2e-4, 1.5e-4, 7850.0)
const _TM_L = 10.0

_tm_load(el, mpos, ms; p = 1000.0) =
    TributaryLoad(el, [0.0, 1.0], [0.0, 0.0], p; moment_positions = mpos, moments = ms)

function _tm_fields(model, el, xs)
    loads = Asap.get_elemental_loads(model)[el.elementID]
    u_e = model.u[el.globalID]
    F = Asap._internal_forces!(Asap._forces_out(length(xs)), el, u_e, loads, xs, Asap._frame_scratch())
    D = Asap._deflections!(Asap._deflections_out(length(xs)), el, u_e, loads, xs, Asap._frame_scratch())
    return (P = F.P, Vy = F.Vy, Vz = F.Vz, T = F.T, My = F.My, Mz = F.Mz, Dy = D.Dy, Dz = D.Dz)
end

# ∫ m over [xa, xb] (m from the member start) of the profile, exact: m is linear on each
# segment and zero outside the breakpoints.
function _tm_mint(L, mpos, ms, p, xa, xb)
    acc = (0.0, 0.0, 0.0)
    for i in 1:(length(mpos) - 1)
        a, b = mpos[i] * L, mpos[i + 1] * L
        lo, hi = max(a, xa), min(b, xb)
        (b > a && hi > lo) || continue
        val(x) = ms[i] .+ (x - a) / (b - a) .* (ms[i + 1] .- ms[i])
        acc = acc .+ (hi - lo) .* p .* (val(lo) .+ val(hi)) ./ 2
    end
    return acc
end

@testset "TributaryLoad distributed moment" begin
    L = _TM_L
    t0 = 2.5                                   # torque per unit pressure (m²)
    p = 1000.0

    @testset "torque, hand statics ($rel)" for rel in (:fixedfixed, :joist, :fixedfree, :freefixed)
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([L, 0.0, 0.0], :fixed)
        el = Element(n1, n2, _TM_SEC; release = rel)
        ld = _tm_load(el, [0.0, 1.0], [(t0, 0.0, 0.0), (t0, 0.0, 0.0)])
        m = Model([n1, n2], [el], [ld]); solve!(m)
        assert_equilibrium(m)
        t = t0 * p
        TA = rel in (:fixedfixed, :joist) ? t * L / 2 : rel === :fixedfree ? t * L : 0.0
        xs = collect(range(0.0, L, 7))
        f = _tm_fields(m, el, xs)
        @test f.T ≈ TA .- t .* xs atol = 1e-9 * t * L
        # Reactions on the nodes (global Mx = local x here): −T_A at the start, −T_B at the end.
        @test m.reactions[n1.globalID[4]] ≈ -TA atol = 1e-9 * t * L
        @test m.reactions[n2.globalID[4]] ≈ -(t * L - TA) atol = 1e-9 * t * L
        for k in (:P, :Vy, :Vz, :My, :Mz)
            @test maximum(abs, getproperty(f, k)) <= 1e-9 * t * L
        end
    end

    @testset "torque, linear profile (fixed-fixed)" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([L, 0.0, 0.0], :fixed)
        el = Element(n1, n2, _TM_SEC)
        ld = _tm_load(el, [0.0, 1.0], [(0.0, 0.0, 0.0), (t0, 0.0, 0.0)])
        m = Model([n1, n2], [el], [ld]); solve!(m)
        t = t0 * p                                          # t(x) = t x / L
        @test Asap.q(ld)[4] ≈ -t * L / 6                    # T_A = ∫ t (L − x)/L
        @test Asap.q(ld)[10] ≈ -t * L / 3                   # T_B = ∫ t x / L
        xs = collect(range(0.0, L, 5))
        @test _tm_fields(m, el, xs).T ≈ t * L / 6 .- t .* xs .^ 2 ./ (2L) atol = 1e-9 * t * L
    end

    @testset "torque on a free-free member throws" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([3.0, 4.0, 0.0], :fixed)
        el = Element(n1, n2, _TM_SEC, :skewbeam; release = :freefree)
        err = try
            _tm_load(el, [0.0, 1.0], [(1.0, 0.0, 0.0), (1.0, 0.0, 0.0)]); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin(":skewbeam", err.msg) && occursin("freefree", err.msg)
        # A couple perpendicular to the member is allowed: (−4, 3, 0)/5 ⟂ (3, 4, 0)/5.
        @test _tm_load(el, [0.0, 1.0], [(-0.8, 0.6, 0.0), (-0.8, 0.6, 0.0)]) isa TributaryLoad
    end

    @testset "profile validation" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([L, 0.0, 0.0], :fixed)
        el = Element(n1, n2, _TM_SEC)
        z = (0.0, 0.0, 0.0)
        @test_throws ArgumentError _tm_load(el, [0.0], [z])
        @test_throws ArgumentError _tm_load(el, [0.0, 1.0], [z])
        @test_throws ArgumentError _tm_load(el, [0.5, 0.2], [z, z])
        @test_throws ArgumentError _tm_load(el, [0.0, 1.5], [z, z])
        @test_throws ArgumentError _tm_load(el, [0.0, 1.0], [z, (NaN, 0.0, 0.0)])
        @test isempty(TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], p).moments)
    end

    @testset "with_releases keeps the moment" begin
        ms = [(1.0, 2.0, -1.0), (0.5, -1.0, 2.0)]
        function build(rel)
            n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([6.0, 2.0, 1.0], :fixed)
            el = Element(n1, n2, _TM_SEC; release = rel)
            m = Model([n1, n2], [el], [_tm_load(el, [0.2, 0.9], ms)])
            solve!(m)
            return m
        end
        out = with_releases(build(:fixedfixed), Dict(1 => :joist))
        solve!(out.model)
        @test only(out.model.loads).moments == ms
        @test out.model.reactions ≈ build(:joist).reactions rtol = 1e-12
        # Re-released to :freefree, its torque has no support: refused.
        @test_throws ArgumentError with_releases(build(:fixedfixed), Dict(1 => :freefree))
    end

    # Beam along global X: local y = global Z, local z = global −Y.
    @testset "uniform couple, fixed-fixed: end shears ±m0, no bending" begin
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([L, 0.0, 0.0], :fixed)
        el = Element(n1, n2, _TM_SEC)
        m0 = 3.0 * p
        ld = _tm_load(el, [0.0, 1.0], [(0.0, 3.0, 0.0), (0.0, 3.0, 0.0)])   # about global +Y
        m = Model([n1, n2], [el], [ld]); solve!(m)
        assert_equilibrium(m)
        # Statics: m0·L about +Y balanced by Fz at the end: (L x̂) × (R ẑ) = −L R ŷ, R = m0.
        @test m.reactions[n2.globalID[3]] ≈ m0
        @test m.reactions[n1.globalID[3]] ≈ -m0
        @test abs(m.reactions[n1.globalID[5]]) <= 1e-9 * m0 * L
        @test abs(m.reactions[n2.globalID[5]]) <= 1e-9 * m0 * L
        xs = collect(range(0.0, L, 9))
        f = _tm_fields(m, el, xs)
        # The force on the member at its start is −m0 along local y (= Z): Vy = f̃₂.
        @test f.Vy ≈ fill(-m0, 9)
        @test maximum(abs, f.My) <= 1e-9 * m0 * L
        @test maximum(abs, f.Mz) <= 1e-9 * m0 * L
        @test maximum(abs, f.Vz) <= 1e-9 * m0
        @test maximum(abs, f.Dy) <= 1e-12 && maximum(abs, f.Dz) <= 1e-12
    end

    @testset "couple on a simple span, reactions by statics ($rel, $shape)" for rel in (:joist, :freefree),
            (shape, c0, c1) in (("uniform", 1.0, 1.0), ("linear", 0.0, 1.0))
        n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([L, 0.0, 0.0], :fixed)
        el = Element(n1, n2, _TM_SEC; release = rel)
        mz = 2.0                       # about global Z (local −z... local z = −Y, so about local y)
        ld = _tm_load(el, [0.0, 1.0], [(0.0, 0.0, c0 * mz), (0.0, 0.0, c1 * mz)])
        m = Model([n1, n2], [el], [ld]); solve!(m)
        assert_equilibrium(m)
        M = (c0 + c1) / 2 * mz * p * L                           # ∫ m dx about +Z
        # (L x̂) × (R ŷ) = L R ẑ: R = −M / L at the end, +M / L at the start.
        @test m.reactions[n2.globalID[2]] ≈ -M / L
        @test m.reactions[n1.globalID[2]] ≈ M / L
        @test abs(m.reactions[n1.globalID[6]]) <= 1e-9 * abs(M)
        @test abs(m.reactions[n2.globalID[6]]) <= 1e-9 * abs(M)
    end

    @testset "against 200 elements with nodal moments ($case)" for case in
            (:skew_fixed, :skew_cantilever, :x_joist, :x_fixedfree, :x_freefixed, :x_freefree)
        skew = case in (:skew_fixed, :skew_cantilever)
        X1 = skew ? [6.0, 3.0, 2.0] : [L, 0.0, 0.0]
        rel = case === :x_joist ? :joist : case === :x_fixedfree ? :fixedfree :
              case === :x_freefixed ? :freefixed : case === :x_freefree ? :freefree : :fixedfixed
        # Supports of the 200-element model that give the single element's releases.
        free_rot = [false, false, false, true, true, true]
        pin_bend = [false, false, false, false, true, true]       # torsion (X) held
        fix = (case === :x_joist || case === :x_freefree) ? (pin_bend, pin_bend) :
              case === :x_fixedfree ? (:fixed, free_rot) : case === :x_freefixed ? (free_rot, :fixed) :
              case === :skew_cantilever ? (:fixed, :free) : (:fixed, :fixed)
        # A general profile: partial coverage, a jump, all three components (no torque
        # on the free-free member).
        mpos = [0.1, 0.35, 0.35, 0.8, 1.0]
        ms = case === :x_freefree ?
            [(0.0, 1.0, -2.0), (0.0, 2.0, 0.5), (0.0, -1.0, 1.0), (0.0, 0.5, 1.5), (0.0, 1.5, -1.0)] :
            [(1.0, 1.0, -2.0), (0.5, 2.0, 0.5), (-1.0, -1.0, 1.0), (2.0, 0.5, 1.5), (0.0, 1.5, -1.0)]
        # Single element.
        a1 = Node([0.0, 0.0, 0.0], :fixed); a2 = Node(X1, case === :skew_cantilever ? :free : :fixed)
        el = Element(a1, a2, _TM_SEC; release = rel)
        ld = _tm_load(el, mpos, ms; p = p)
        m1 = Model([a1, a2], [el], [ld]); solve!(m1)
        assert_equilibrium(m1)
        Lm = el.length
        # 200 elements, moment lumped at the nodes.
        N = 200
        h = Lm / N
        nodes = [Node(X1 .* (i / N), i == 0 ? fix[1] : i == N ? fix[2] : :free) for i in 0:N]
        els = [Element(nodes[i], nodes[i + 1], _TM_SEC) for i in 1:N]
        loads = [NodeMoment(nodes[i + 1], collect(_tm_mint(Lm, mpos, ms, p, max(0.0, (i - 0.5) * h),
                                                           min(Lm, (i + 0.5) * h)))) for i in 0:N]
        m2 = Model(nodes, els, loads); solve!(m2)
        # End reactions.
        mscale = maximum(m -> norm(m), ms) * p
        for (na, nb) in ((a1, nodes[1]), (a2, nodes[end]))
            @test m1.reactions[na.globalID] ≈ m2.reactions[nb.globalID] atol = 2e-5 * mscale * Lm
        end
        # Internal forces and deflections at element midpoints.
        idx = 5:10:N
        xs = [(i - 0.5) * h for i in idx]
        f1 = _tm_fields(m1, el, xs)
        f2 = [_tm_fields(m2, els[i], [h / 2]) for i in idx]
        for k in (:Vy, :Vz, :T, :My, :Mz)
            v1, v2 = getproperty(f1, k), [getproperty(f, k)[1] for f in f2]
            @test v1 ≈ v2 atol = 2e-5 * mscale * Lm
        end
        D1 = [f1.Dy; f1.Dz]
        D2 = [[f.Dy[1] for f in f2]; [f.Dz[1] for f in f2]]
        @test D1 ≈ D2 rtol = 5e-4
        @test maximum(abs, D1) > 0
    end
end

@testset "Unitful TributaryLoad forwards the moment profile (A-47 3b-5)" begin
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([_TM_L, 0.0, 0.0], :fixed)
    el = Element(n1, n2, _TM_SEC)
    mpos, ms = [0.2, 0.9], [(1.5, -0.5, 0.25), (0.5, 2.0, -1.0)]
    si = TributaryLoad(el, [0.0, 1.0], [1.0, 2.0], 3000.0; moment_positions = mpos, moments = ms)
    uq = TributaryLoad(el, [0.0, 1.0], [1.0u"m", 2.0u"m"], 3000.0u"Pa"; moment_positions = mpos, moments = ms)
    @test uq.moments == ms && uq.moment_positions == mpos
    m = Model([n1, n2], [el], AbstractLoad[si]); solve!(m)    # processes the element
    @test all(isfinite, Asap.q(si)) && Asap.q(uq) == Asap.q(si)
end
