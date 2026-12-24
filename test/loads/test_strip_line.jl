# 0092 MT1 (piece 1): moment-corrected one-way shares. strip_line_moments (the bilateral
# three-moment line), strip_split's end_moments / envelope keywords and its balance
# checks, strip_split_tangent's moving crossings and tie refusal. Tests T1–T3, T9, T11 of
# proposal 0092 §5. References: aisc-scm-14th Table 3-23 (case 12 p. 407, case 29 p. 414,
# case 39 p. 417, PDF pages), an Asap continuous frame beam on rigid supports (the
# oracle), and an independent per-line reference (dense linear solve of the three-moment
# equation on each strip line found by direct polygon crossings).

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using Unitful

const _SL_SEC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 1e-4, J = 2e-5, ρ = 7850.0)
const _SL_X = [(1.0, 0.0)]
const _SL_NOHOLE = Vector{NTuple{2, Float64}}[]

"""Beams on every non-free edge of the outline (nodes at its vertices, z = 3 m)."""
function _sl_beams(xy, types)
    m = length(xy)
    ns = [Node([x, y, 3.0], :free) for (x, y) in xy]
    return ns, Union{Nothing, Asap.FrameElement}[types[i] === :free ? nothing :
        Element(ns[i], ns[mod1(i + 1, m)], _SL_SEC; id = Symbol(:e, i)) for i in 1:m]
end

"""The loads of one panel's split, keyed by edge (`nothing` for a free edge)."""
function _sl_split(xy, types, em; envelope = false, axes = _SL_X, holes = _SL_NOHOLE, beams = nothing)
    beams === nothing && ((_, beams) = _sl_beams(xy, types))
    s = strip_split(xy, beams, axes, types, 1.0; holes = holes, end_moments = em, envelope = envelope)
    loads = Vector{Union{Nothing, TributaryLoad}}(nothing, length(xy))
    for l in s.loads
        loads[findfirst(b -> b === l.element, beams)] = l
    end
    return loads
end

"""Width of a load at α along its edge (the load runs along its edge here), α not a node."""
function _sl_at(l, α)
    p, w = l.positions, l.widths
    i = clamp(searchsortedlast(p, α), 1, length(p) - 1)
    return w[i] + (w[i + 1] - w[i]) * (α - p[i]) / (p[i + 1] - p[i])
end

"""∫ w over the beam (m²)."""
function _sl_total(l)
    A, B = l.element.nodeStart.position, l.element.nodeEnd.position
    L = hypot(B[1] - A[1], B[2] - A[2])
    p, w = l.positions, l.widths
    return L * sum((w[k] + w[k + 1]) / 2 * (p[k + 1] - p[k]) for k in 1:(length(p) - 1))
end

_sl_len(l) = hypot(l.element.nodeEnd.position[1] - l.element.nodeStart.position[1],
                   l.element.nodeEnd.position[2] - l.element.nodeStart.position[2])

_sl_area(xy) = abs(sum(xy[i][1] * xy[mod1(i + 1, length(xy))][2] - xy[mod1(i + 1, length(xy))][1] * xy[i][2]
                       for i in eachindex(xy))) / 2

_sl_throws(f, pat) = try
    f()
    false
catch e
    e isa ArgumentError && occursin(pat, sprint(showerror, e))
end

"""Rectangular panels of height `h` along x with the given spans: outlines, types (bottom,
right, top, left: right / left `:continuous` between panels)."""
function _sl_row(spans; h = 1.0, x0 = 0.0)
    xs = x0 .+ cumsum([0.0; spans])
    n = length(spans)
    outs = [[(xs[k], 0.0), (xs[k + 1], 0.0), (xs[k + 1], h), (xs[k], h)] for k in 1:n]
    types = [[:discontinuous, k == n ? :discontinuous : :continuous, :discontinuous,
              k == 1 ? :discontinuous : :continuous] for k in 1:n]
    return outs, types
end

"""The oracle: support reactions (N, up) of an Asap continuous beam along x under unit
uniform load: spans `L` on rigid supports (pinned in the plane: rotation about y free),
`fixed_left` clamps the first support, `tips` adds cantilevers past the end supports."""
function _sl_beam(L; tips = (0.0, 0.0), fixed_left = false)
    xs = cumsum([0.0; L])
    pts = [tips[1] > 0 ? [-tips[1]] : Float64[]; xs; tips[2] > 0 ? [xs[end] + tips[2]] : Float64[]]
    ns = Node[]
    for x in pts
        sup = any(==(x), xs)
        dofs = !sup ? fill(true, 6) :
               x == xs[1] ? (fixed_left ? fill(false, 6) : [false, false, false, false, true, false]) :
               [true, false, false, false, true, false]
        push!(ns, Node([x, 0.0, 0.0], dofs))
    end
    els = [Element(ns[i], ns[i + 1], _SL_SEC) for i in 1:(length(ns) - 1)]
    model = Model(ns, els, [LineLoad(e, [0.0, 0.0, -1.0]) for e in els])
    Asap._first_order_state!(model, "test")   # 0067 D14: the first-order state
    return [n.reaction[3] for n in ns if any(==(n.position[1]), xs)]
end

"""Support reactions of a row of rectangles (unit height, unit pressure) from the corrected
split: each support sums its two sides' (constant) widths."""
function _sl_row_reactions(spans; envelope = false)
    outs, types = _sl_row(spans)
    em = strip_line_moments(outs, fill(_SL_X, length(spans)), types)
    R = zeros(length(spans) + 1)
    per = Tuple{Float64, Float64}[]
    for k in eachindex(spans)
        ld = _sl_split(outs[k], types[k], em[k]; envelope)
        push!(per, (ld[4].widths[1], ld[2].widths[1]))
        R[k] += ld[4].widths[1]
        R[k + 1] += ld[2].widths[1]
    end
    return R, per, em
end

# -----------------------------------------------------------------------------
# Independent reference: strip lines by direct crossings (axis x), dense line solve.
# -----------------------------------------------------------------------------

"""At height `y` (not through a vertex): the strips of every panel (x-crossings, even-odd
over outline and holes), chained across `:continuous` edges by position, each line's
support moments by a dense solve of the three-moment equation, and per strip its two end
moments, and its lever length `L_eff` (the chained lever cap, user 24 Dec 2026:
`max(L, k·max(L_eff of its neighbours))`, `L` for a cantilever; iterated here to its fixed
point, k = 0.2 written out). Returns
[(panel, xL, idL, xR, idR, mL, mR, Leff)] (id 0: a hole)."""
function _sl_ref_strips(outs, types, holes, y)
    S = []
    for p in eachindex(outs)
        cr = Tuple{Float64, Int}[]
        o = outs[p]
        for i in eachindex(o)
            P, Q = o[i], o[mod1(i + 1, length(o))]
            (min(P[2], Q[2]) < y < max(P[2], Q[2])) || continue
            push!(cr, (P[1] + (y - P[2]) / (Q[2] - P[2]) * (Q[1] - P[1]), i))
        end
        for h in holes[p], i in eachindex(h)
            P, Q = h[i], h[mod1(i + 1, length(h))]
            (min(P[2], Q[2]) < y < max(P[2], Q[2])) || continue
            push!(cr, (P[1] + (y - P[2]) / (Q[2] - P[2]) * (Q[1] - P[1]), 0))
        end
        sort!(cr)
        for k in 1:2:length(cr)
            push!(S, (p, cr[k][1], cr[k][2], cr[k + 1][1], cr[k + 1][2]))
        end
    end
    ty(p, id) = id == 0 ? :free : types[p][id]
    succ(k) = (s = S[k]; ty(s[1], s[5]) === :continuous ?
               findfirst(t -> t[1] != s[1] && abs(t[2] - s[4]) < 1e-9, S) : nothing)
    haspred = falses(length(S))
    for k in eachindex(S)
        j = succ(k)
        j === nothing || (haspred[j] = true)
    end
    out = []
    for k0 in eachindex(S)
        haspred[k0] && continue
        line = [k0]
        while (j = succ(line[end])) !== nothing
            push!(line, j)
        end
        n = length(line)
        L = [S[k][4] - S[k][2] for k in line]
        fl, fr = ty(S[line[1]][1], S[line[1]][3]) === :free, ty(S[line[end]][1], S[line[end]][5]) === :free
        # Supports 0..n: rows for known moments (line ends, cantilever roots), else the
        # three-moment equation; dense solve.
        A = zeros(n + 1, n + 1); b = zeros(n + 1)
        for k in 0:n
            r = k + 1
            if k == 0 || k == n
                A[r, r] = 1.0
            elseif (k == 1 && fl)
                A[r, r] = 1.0; b[r] = L[1]^2 / 2
            elseif (k == n - 1 && fr)
                A[r, r] = 1.0; b[r] = L[n]^2 / 2
            else
                A[r, r - 1], A[r, r], A[r, r + 1] = L[k], 2 * (L[k] + L[k + 1]), L[k + 1]
                b[r] = (L[k]^3 + L[k + 1]^3) / 4
            end
        end
        M = A \ b
        # The chained lever cap by its definition, iterated to its fixed point:
        # E_r = max(L_r, k·max(E of r's neighbours)), a cantilever keeping L.
        k_tip = 0.2
        cant(r) = (r == 1 && fl) || (r == n && fr)
        E = copy(L)
        while true
            E2 = [cant(r) ? L[r] : max(L[r], k_tip * max(r > 1 ? E[r - 1] : 0.0, r < n ? E[r + 1] : 0.0))
                  for r in 1:n]
            E2 == E && break
            E = E2
        end
        for (r, k) in enumerate(line)
            p, xL, iL, xR, iR = S[k]
            mL = (r == 1 && fl) ? 0.0 : M[r]
            mR = (r == n && fr) ? 0.0 : M[r + 1]
            push!(out, (p, xL, iL, xR, iR, mL, mR, E[r]))
        end
    end
    return out
end

"""The reference width on panel p's edge e at the point X (from the strips at y = X[2]):
half, corrected or envelope state, × |sin θ| of the edge."""
function _sl_ref_width(outs, types, holes, p, e, X; state)
    o = outs[p]
    P, Q = o[e], o[mod1(e + 1, length(o))]
    sinθ = abs(Q[2] - P[2]) / hypot(Q[1] - P[1], Q[2] - P[2])
    for (q, xL, iL, xR, iR, mL, mR, Leff) in _sl_ref_strips(outs, types, holes, X[2])
        q == p || continue
        L = xR - xL
        ty(id) = id == 0 ? :free : types[p][id]
        for (near, id, other, x, Δ) in ((true, iL, iR, xL, mL - mR), (false, iR, iL, xR, mR - mL))
            (id == e && abs(x - X[1]) < 1e-7) || continue
            ty(other) === :free && return sinθ * L
            V = state === :half ? L / 2 : state === :corrected ? L / 2 + Δ / Leff : max(L / 2, L / 2 + Δ / Leff)
            return sinθ * V
        end
    end
    error("no strip of panel $p reaches edge $e at $X")
end

"""Max |split − reference| over 1000 points of every beamed edge of every panel, and the
largest width (peak), for a state; `rot` rotates the geometry and axis by `rot` rad (the
reference runs in the unrotated frame)."""
function _sl_dense(outs, types, holes; state, rot = 0.0)
    R(p) = (cos(rot) * p[1] - sin(rot) * p[2], sin(rot) * p[1] + cos(rot) * p[2])
    routs = [R.(o) for o in outs]
    rholes = [[R.(h) for h in hs] for hs in holes]
    ax = [[(cos(rot), sin(rot))] for _ in outs]
    em = strip_line_moments(routs, ax, types; holes = rholes)
    err = peak = 0.0
    for p in eachindex(outs)
        ld = state === :half ? _sl_split(routs[p], types[p], nothing; axes = ax[p], holes = rholes[p]) :
             _sl_split(routs[p], types[p], em[p]; envelope = state === :envelope, axes = ax[p], holes = rholes[p])
        o = outs[p]
        for e in eachindex(o)
            l = ld[e]
            l === nothing && continue
            P, Q = o[e], o[mod1(e + 1, length(o))]
            abs(Q[2] - P[2]) < 1e-12 && continue
            for k in 1:1000
                α = (k - 0.5) / 1000
                X = (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
                ref = _sl_ref_width(outs, types, holes, p, e, X; state)
                err = max(err, abs(_sl_at(l, α) - ref))
                peak = max(peak, abs(ref))
            end
        end
    end
    return err, peak
end

"""The chain for panel P (types tP, vertex seed dP): strip_split_tangent with the end
moments em and their tangent dem against the split of the geometry moved by ±h (end
moments ep, emn, beams moved with it), both states: widths at the samples (asserted off
the nodes, so no central difference straddles a kink) and every load's integral."""
function _sl_chain_check(P, tP, dP, em, dem, ep, emn, h, samples)
    mv(o, d, h) = [(p[1] + h * q[1], p[2] + h * q[2]) for (p, q) in zip(o, d)]
    ns, bs = _sl_beams(P, tP)
    for env in (false, true)
        s0 = strip_split(P, bs, _SL_X, tP, 1.0; end_moments = em, envelope = env)
        sd = strip_split_tangent(s0, P, dP, bs, _SL_X, tP; nodes = [ns[i] => (dP[i]..., 0.0) for i in eachindex(P)],
                                 end_moments = em, dend_moments = dem, envelope = env)
        sp = (Pp = mv(P, dP, h); strip_split(Pp, _sl_beams(Pp, tP)[2], _SL_X, tP, 1.0; end_moments = ep, envelope = env))
        sm = (Pm = mv(P, dP, -h); strip_split(Pm, _sl_beams(Pm, tP)[2], _SL_X, tP, 1.0; end_moments = emn, envelope = env))
        for (kl, (l, d)) in enumerate(sd)
            l isa TributaryLoad || continue
            D(x, dx) = ForwardDiff.Dual(x, dx)
            α = D.(l.positions, d.positions); w = D.(l.widths, d.widths)
            at(s) = (i = clamp(searchsortedlast(ForwardDiff.value.(α), s), 1, length(α) - 1);
                     w[i] + (w[i + 1] - w[i]) * (s - α[i]) / (α[i + 1] - α[i]))
            for s in samples
                @test minimum(x -> abs(x - s), l.positions) > 1e-5   # off the nodes (FD at a kink)
                fd = (_sl_at(sp.loads[kl], s) - _sl_at(sm.loads[kl], s)) / (2h)
                @test ForwardDiff.partials(at(s), 1) ≈ fd rtol = 1e-6 atol = 1e-8
            end
            int = sum((w[q] + w[q + 1]) / 2 * (α[q + 1] - α[q]) for q in 1:(length(α) - 1))
            fdint = (_sl_total(sp.loads[kl]) / _sl_len(sp.loads[kl]) - _sl_total(sm.loads[kl]) / _sl_len(sm.loads[kl])) / (2h)
            @test ForwardDiff.partials(int, 1) ≈ fdint rtol = 1e-6 atol = 1e-8
        end
    end
end

@testset "0092 MT1: strip lines and moment-corrected shares" begin

    @testset "T1: fixed–pinned 5/8 and 3/8 (case 12), envelope, half; bitwise; clockwise" begin
        # Two equal 6 m spans, 4 m wide, continuous over x = 6.
        outs, types = _sl_row([6.0, 6.0]; h = 4.0)
        em = strip_line_moments(outs, [_SL_X, [(-1.0, 0.0)]], types)   # axes equal up to sign
        @test em[1][2] == [(0.0, 4.5), (1.0, 4.5)]            # wL²/8 (case 12 / case 29)
        @test em[2][4] == [(0.0, 4.5), (1.0, 4.5)]
        @test all(em[1][i] == [(0.0, 0.0), (1.0, 0.0)] for i in (1, 3, 4))
        corr, env, half = (_sl_split(outs[1], types[1], em[1]; envelope = false),
                           _sl_split(outs[1], types[1], em[1]; envelope = true),
                           _sl_split(outs[1], types[1], nothing))
        # case 12, PDF p. 407: R at the fixed end 5wl/8, at the pinned end 3wl/8.
        @test corr[2].widths ≈ [5 / 8 * 6, 5 / 8 * 6] rtol = 1e-14
        @test corr[4].widths ≈ [3 / 8 * 6, 3 / 8 * 6] rtol = 1e-14
        @test env[2].widths ≈ [5 / 8 * 6, 5 / 8 * 6] rtol = 1e-14
        @test env[4].widths ≈ [3.0, 3.0] rtol = 1e-14
        @test half[2].widths == half[4].widths == [3.0, 3.0]
        # The Asap fixed–pinned frame strip agrees (per unit width).
        Rfp = _sl_beam([6.0]; fixed_left = true)
        @test corr[2].widths[1] ≈ Rfp[1] rtol = 1e-10
        @test corr[4].widths[1] ≈ Rfp[2] rtol = 1e-10

        # end_moments = nothing is the half state, bit for bit as before 0092 (C1): every
        # field of every load digested (FNV-1a style over the Float64 bits, in a fixed
        # order) against the digests computed by Asap 43c8e37 (0.12.1), frozen here.
        digest(xs) = foldl((h, x) -> (h * 0x00000100000001b3) ⊻ reinterpret(UInt64, Float64(x)), xs;
                           init = 0xcbf29ce484222325)
        frozen = [(4, 20, 0x2910012ec4b3fc7a), (5, 32, 0xf1dadde6d3ff6eb6), (4, 364, 0xfc76cd43dd2ee532)]
        for (c, (xy, ty, hs)) in enumerate((([(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 3.0)], fill(:discontinuous, 4), _SL_NOHOLE),
                             ([(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)],
                              [:discontinuous, :continuous, :discontinuous, :free, :discontinuous, :continuous], _SL_NOHOLE),
                             ([(0.0, 4.0), (6.0, 4.0), (6.0, 0.0), (0.0, 0.0)], fill(:discontinuous, 4),
                              [[(2.0, 1.0), (3.0, 1.0), (3.0, 2.0), (2.0, 2.0)]])))
            _, bs = _sl_beams(xy, ty)
            a = strip_split(xy, bs, [(1.0, 0.3)], ty, 2.5e3; holes = hs)
            b = strip_split(xy, bs, [(1.0, 0.3)], ty, 2.5e3; holes = hs, end_moments = nothing)
            xs = Float64[]
            for l in b.loads
                append!(xs, l.positions); append!(xs, l.widths); append!(xs, l.moment_positions)
                foreach(m -> append!(xs, m), l.moments)
            end
            @test isempty(b.node_loads) && (length(b.loads), length(xs), digest(xs)) == frozen[c]
            @test all(isequal(getfield(la, f), getfield(lb, f)) for (la, lb) in zip(a.loads, b.loads)
                      for f in (:element, :positions, :widths, :pressure, :direction, :moment_positions, :moments))
            @test length(a.node_loads) == length(b.node_loads)
        end

        # Clockwise: a tapered two-panel line (moments vary along the shared beam), panel 1
        # given clockwise. The same physical beams get the same loads.
        A = [(0.0, 0.0), (4.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
        B = [(4.0, 0.0), (12.0, 0.0), (12.0, 4.0), (6.0, 4.0)]
        tA = [:discontinuous, :continuous, :discontinuous, :discontinuous]
        tB = [:discontinuous, :discontinuous, :discontinuous, :continuous]
        em = strip_line_moments([A, B], [_SL_X, _SL_X], [tA, tB])
        @test length(em[1][2]) > 2                               # varies along the beam
        Acw = A[[4, 3, 2, 1]]                                     # edges: old 3, 2, 1, 4 reversed
        tAcw = tA[[3, 2, 1, 4]]
        emcw = strip_line_moments([Acw, B], [_SL_X, _SL_X], [tAcw, tB])
        @test emcw[1][2] == [(1 - t, m) for (t, m) in reverse(em[1][2])]
        @test emcw[2] == em[2]
        _, bA = _sl_beams(A, tA)
        for env in (false, true)
            ccw = strip_split(A, bA, _SL_X, tA, 1.0; end_moments = em[1], envelope = env)
            cw = strip_split(Acw, bA[[3, 2, 1, 4]], _SL_X, tAcw, 1.0; end_moments = emcw[1], envelope = env)
            for l in ccw.loads
                k = findfirst(x -> x.element === l.element, cw.loads)
                @test cw.loads[k].positions ≈ l.positions atol = 1e-12
                @test cw.loads[k].widths ≈ l.widths atol = 1e-12
            end
        end
    end

    @testset "T2: strip lines against the continuous frame (fastened, bilateral)" begin
        for spans in ([1.0, 1.0], [1.0, 1.2], [1.0, 2.0], [1.0, 3.0], [3.0, 1.0], [1.0, 1.0, 1.0],
                      [1.2, 1, 1, 1, 1, 1.2], [2.0, 1, 1, 2], [2.0, 1, 1, 1, 1, 2], [3.0, 1, 1, 1, 1, 3],
                      [1.0, 4, 4, 1])
            R, _, _ = _sl_row_reactions(spans)
            @test R ≈ _sl_beam(spans) rtol = 1e-10 atol = 1e-12
        end
        # The lever cap (user, 23 and 24 Dec 2026): the moments are the full solve's; a
        # supported strip's share divides Δm by L_eff = max(L, k·max(L_eff of its
        # neighbours)) (on two spans: k × the other span).
        # Hand check, k = 0.2, spans 1 : 6 (discontinuous at both ends): M = (1 + 216)/(8·7)
        # = 217/56 at the middle support (three-moment); the 1 m span's lever is 1.2 m: far end
        # 1/2 − M/1.2, middle 1/2 + M/1.2 + 3 + M/6, far end of the 6 m span 3 − M/6.
        @test Asap._STRIP_LEVER_K == 0.2
        M = 217 / 56
        @test Asap._strip_line_solve([1.0, 6.0], (false, false)) ≈ [0, M, M, 0] atol = 1e-14
        @test _sl_beam([1.0, 6.0]) ≈ [0.5 - M, 3.5 + M + M / 6, 3 - M / 6] rtol = 1e-10    # exact: −3.375, 8.021, 2.354
        R, per, _ = _sl_row_reactions([1.0, 6.0])
        @test R ≈ [0.5 - M / 1.2, 0.5 + M / 1.2 + 3 + M / 6, 3 - M / 6] rtol = 1e-12
        @test round.(R, digits = 3) == [-2.729, 7.375, 2.354]
        @test per[1][1] + per[1][2] ≈ 1.0 rtol = 1e-14
        @test per[2][1] + per[2][2] ≈ 6.0 rtol = 1e-14
        # Capped only against the adjacent strip, not a long one further along (A1): 1.5 m
        # beside 4 m (0.2 × 4 < 1.5) with an 8 m span three bays away stays exact.
        R, _, _ = _sl_row_reactions([1.5, 4, 4, 4, 8])
        @test R ≈ _sl_beam([1.5, 4, 4, 4, 8]) rtol = 1e-10
        # A line with capped strips on both sides of a support: every share from the one
        # solve (no zeroing, A2), each strip carrying L, the frame's moments unchanged.
        spans = [5.0, 0.5, 2.0, 7.0, 1.0, 1.0, 3.0, 0.2]
        Ms = Asap._strip_line_solve(spans, (false, false))
        _, per, em = _sl_row_reactions(spans)
        for r in 1:8
            L = spans[r]
            Le = maximum(j -> 0.2^abs(r - j) * spans[j], 1:8)       # chained (here = one step)
            @test per[r][1] ≈ L / 2 + (Ms[2r - 1] - Ms[2r]) / Le rtol = 1e-12 atol = 1e-14
            @test per[r][2] ≈ L / 2 + (Ms[2r] - Ms[2r - 1]) / Le rtol = 1e-12 atol = 1e-14
            @test per[r][1] + per[r][2] ≈ L rtol = 1e-13
            # The lists carry M·L/L_eff (the moments as the share uses them).
            @test em[r][4][1][2] ≈ Ms[2r - 1] * L / Le rtol = 1e-14 atol = 1e-15
        end
        @test count(r -> spans[r] < 0.2 * max(r > 1 ? spans[r - 1] : 0.0, r < 8 ? spans[r + 1] : 0.0), 1:8) == 3  # 0.5, 1 (beside 7) and 0.2
        # Values printed in 0092 §2 (exact three-moment line, in p·s; 3 decimals there).
        R, _, _ = _sl_row_reactions([1.0, 2.0]); @test R[2] ≈ 2.0625 rtol = 1e-14
        R, _, _ = _sl_row_reactions([1.0, 3.0]); @test round.(R, digits = 3) == [-0.375, 3.167, 1.208]
        R, _, _ = _sl_row_reactions([1.0, 4, 4, 1]); @test round.(R, digits = 3) == [-0.531, 3.418, 4.227, 3.418, -0.531]
        R, per, _ = _sl_row_reactions([3.0, 1, 1, 1, 1, 3])
        @test round.(R, digits = 3) == [1.202, 3.340, -0.389, 1.694, -0.389, 3.340, 1.202]
        # Per cell at support C: the BC and CD sides are real shares of either sign (0092 MT1:
        # "need not be zero even where the net is small"); their sum is the reaction.
        @test per[2][2] + per[3][1] ≈ R[3] rtol = 1e-12
        @test per[2][2] < 0 && abs(per[3][1]) > 0
        # Three equal spans, case 39 (p. 417): 0.400wl and 1.10wl.
        R, _, _ = _sl_row_reactions([1.0, 1.0, 1.0]); @test R ≈ [0.4, 1.1, 1.1, 0.4] rtol = 1e-13
        # The envelope never shows a share below half, and on two equal spans gives
        # 0.5wl, 1.25wl, 0.5wl (0092 §2).
        R, per, _ = _sl_row_reactions([1.0, 1.0]; envelope = true)
        @test R ≈ [0.5, 1.25, 0.5] rtol = 1e-14

        # A cantilever neighbour of length a = L₁ and 2L₁: panel C's far edge is free, its
        # root continuous with panel A; the root's moment a²/2 is known (0092 MT1).
        for a in (3.0, 6.0)
            C = [(-a, 0.0), (0.0, 0.0), (0.0, 1.0), (-a, 1.0)]
            A = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (0.0, 1.0)]
            tC = [:discontinuous, :continuous, :discontinuous, :free]
            tA = [:discontinuous, :discontinuous, :discontinuous, :continuous]
            em = strip_line_moments([C, A], [_SL_X, _SL_X], [tC, tA])
            @test em[2][4] == [(0.0, a^2 / 2), (1.0, a^2 / 2)]
            lc, la = _sl_split(C, tC, em[1]), _sl_split(A, tA, em[2])
            ref = _sl_beam([3.0]; tips = (a, 0.0))
            @test lc[2].widths[1] + la[4].widths[1] ≈ ref[1] rtol = 1e-10
            @test la[2].widths[1] ≈ ref[2] rtol = 1e-10 atol = 1e-12
            @test lc[2].widths[1] == a                               # the root takes it all
        end
        # A cantilever is never capped (the lever cap is for strips supported at both ends):
        # a = 0.5 beside 3 m keeps its root moment, in its own panel's list too.
        C = [(-0.5, 0.0), (0.0, 0.0), (0.0, 1.0), (-0.5, 1.0)]
        A = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (0.0, 1.0)]
        tC = [:discontinuous, :continuous, :discontinuous, :free]
        tA = [:discontinuous, :discontinuous, :discontinuous, :continuous]
        @test 0.5 < Asap._STRIP_LEVER_K * 3.0
        em = strip_line_moments([C, A], [_SL_X, _SL_X], [tC, tA])
        @test em[1][2] == [(0.0, 0.125), (1.0, 0.125)] && em[2][4] == [(0.0, 0.125), (1.0, 0.125)]

        # Tapered and skewed shared beams pair by position: dense comparison with the
        # independent per-line reference (also T9).
        tap = ([[(0.0, 0.0), (4.0, 0.0), (6.0, 4.0), (0.0, 4.0)], [(4.0, 0.0), (12.0, 0.0), (12.0, 4.0), (6.0, 4.0)]],
               [[:discontinuous, :continuous, :discontinuous, :discontinuous],
                [:discontinuous, :discontinuous, :discontinuous, :continuous]])
        for state in (:corrected, :envelope)
            err, peak = _sl_dense(tap[1], tap[2], [_SL_NOHOLE, _SL_NOHOLE]; state)
            @test err <= 1e-4 * peak
        end
        # Skewed parallelograms 1 : 3 (uplift at the short span's far end): the far beam
        # gets an upward distributed load, the whole line conserves the load.
        sk = ([[(0.0, 0.0), (1.0, 0.0), (3.0, 4.0), (2.0, 4.0)], [(1.0, 0.0), (4.0, 0.0), (6.0, 4.0), (3.0, 4.0)]],
              [[:discontinuous, :continuous, :discontinuous, :discontinuous],
               [:discontinuous, :discontinuous, :discontinuous, :continuous]])
        em = strip_line_moments(sk[1], [_SL_X, _SL_X], sk[2])
        l1, l2 = _sl_split(sk[1][1], sk[2][1], em[1]), _sl_split(sk[1][2], sk[2][2], em[2])
        sinθ = 4 / hypot(2.0, 4.0)
        @test all(w -> w ≈ -0.375 * sinθ, l1[4].widths)           # 1 : 3, p·s per strip width
        tot = sum(_sl_total(l) for l in [l1; l2] if l !== nothing)
        @test tot ≈ _sl_area(sk[1][1]) + _sl_area(sk[1][2]) rtol = 1e-12
        err, peak = _sl_dense(sk[1], sk[2], [_SL_NOHOLE, _SL_NOHOLE]; state = :corrected)
        @test err <= 1e-4 * peak
    end

    @testset "T3: balance checks: corrected = area, envelope = area + closed-form surplus" begin
        # Rectangles: the surplus is Σ |Δm|/L × width exactly (independent of the split).
        for spans in ([1.0, 2.0], [3.0, 1, 1, 1, 1, 3], [1.0, 4, 4, 1])
            outs, types = _sl_row(spans; h = 2.0)
            em = strip_line_moments(outs, fill(_SL_X, length(spans)), types)
            surplus = sum(abs(em[k][4][1][2] - em[k][2][1][2]) / spans[k] * 2.0 for k in eachindex(spans))
            area = 2.0 * sum(spans)
            corr = sum(_sl_total(l) for k in eachindex(spans) for l in _sl_split(outs[k], types[k], em[k]) if l !== nothing)
            env = sum(_sl_total(l) for k in eachindex(spans)
                      for l in _sl_split(outs[k], types[k], em[k]; envelope = true) if l !== nothing)
            @test corr ≈ area rtol = 1e-12
            @test env ≈ area + surplus rtol = 1e-12
            @test surplus > 0
        end
        # Tapered: Asap's closed-form surplus against a midpoint quadrature of the same end
        # moments (the stations, linear between them) over the reference's strips.
        A = [(0.0, 0.0), (4.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
        B = [(4.0, 0.0), (12.0, 0.0), (12.0, 4.0), (6.0, 4.0)]
        tA = [:discontinuous, :continuous, :discontinuous, :discontinuous]
        tB = [:discontinuous, :discontinuous, :discontinuous, :continuous]
        em = strip_line_moments([A, B], [_SL_X, _SL_X], [tA, tB])
        ref = 0.0
        n = 20000
        for k in 1:n
            y = 4.0 * (k - 0.5) / n
            xR = 4.0 + y / 2                                  # A's strip: x = 0 (edge 4) to the shared beam
            mR = Asap._station_m(em[1][2], y / 4)            # edge 2 runs (4, 0) → (6, 4)
            mL = Asap._station_m(em[1][4], 1 - y / 4)        # edge 4 runs (0, 4) → (0, 0)
            ref += abs(mL - mR) / xR * 4.0 / n
        end
        segs, bands = Asap._grashof_frames(A, _SL_NOHOLE, (1.0, 0.0), 1e-5)
        @test Asap._moment_sweep(segs, bands, tA, em[1], 1e-5, A) ≈ ref rtol = 1e-8
        env = sum(_sl_total(l) for l in _sl_split(A, tA, em[1]; envelope = true) if l !== nothing)
        corr = sum(_sl_total(l) for l in _sl_split(A, tA, em[1]) if l !== nothing)
        peak = maximum(maximum(abs, l.widths) for l in _sl_split(A, tA, em[1]; envelope = true) if l !== nothing)
        @test abs(corr - _sl_area(A)) <= 1e-4 * peak * 4 * 8
        @test abs(env - (_sl_area(A) + ref)) <= 1e-4 * peak * 4 * 8
    end

    @testset "T9: irregular cells: breaks, refinement against dense exact sampling" begin
        no2 = [_SL_NOHOLE, _SL_NOHOLE]
        cases = [
            # concave L beside a rectangle (two strips per line through the notch)
            ("L + rect", [[(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)],
                          [(4.0, 0.0), (9.0, 0.0), (9.0, 2.0), (4.0, 2.0)]],
             [[:discontinuous, :continuous, :discontinuous, :discontinuous, :discontinuous, :discontinuous],
              [:discontinuous, :discontinuous, :discontinuous, :continuous]], no2, 0.0),
            # three tapered spans whose interior span's end moments cross mid-height
            ("taper 3", [[(0.0, 0.0), (2.0, 0.0), (6.0, 4.0), (0.0, 4.0)],
                         [(2.0, 0.0), (6.0, 0.0), (10.0, 4.0), (6.0, 4.0)],
                         [(6.0, 0.0), (12.0, 0.0), (12.0, 4.0), (10.0, 4.0)]],
             [[:discontinuous, :continuous, :discontinuous, :discontinuous],
              [:discontinuous, :continuous, :discontinuous, :continuous],
              [:discontinuous, :discontinuous, :discontinuous, :continuous]], [_SL_NOHOLE, _SL_NOHOLE, _SL_NOHOLE], 0.0),
            # skewed axis: the taper rotated 0.3 rad (axis and geometry together)
            ("skewed axis", [[(0.0, 0.0), (4.0, 0.0), (6.0, 4.0), (0.0, 4.0)], [(4.0, 0.0), (12.0, 0.0), (12.0, 4.0), (6.0, 4.0)]],
             [[:discontinuous, :continuous, :discontinuous, :discontinuous],
              [:discontinuous, :discontinuous, :discontinuous, :continuous]], no2, 0.3),
            # a hole: its strips are cantilevers whose root moments enter the neighbour's line
            ("hole", [[(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)], [(6.0, 0.0), (10.0, 0.0), (10.0, 4.0), (6.0, 4.0)]],
             [[:discontinuous, :continuous, :discontinuous, :discontinuous],
              [:discontinuous, :discontinuous, :discontinuous, :continuous]],
             [[[(1.0, 1.0), (3.0, 1.5), (2.5, 3.0), (1.2, 2.6)]], _SL_NOHOLE], 0.0),
        ]
        for (name, outs, types, holes, rot) in cases, state in (:half, :corrected, :envelope)
            err, peak = _sl_dense(outs, types, holes; state, rot)
            @test err <= 1e-4 * peak
        end
        # Rectangular framing is exact with no refinement: two rectangles on one side of a
        # long one (the line's make-up changes at y = 1.5, a vertex of the far panels only).
        outs = [[(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)],
                [(4.0, 0.0), (6.0, 0.0), (6.0, 1.5), (4.0, 1.5)],
                [(4.0, 1.5), (9.0, 1.5), (9.0, 3.0), (4.0, 3.0)]]
        types = [[:discontinuous, :continuous, :discontinuous, :discontinuous],
                 [:discontinuous, :discontinuous, :discontinuous, :continuous],
                 [:discontinuous, :discontinuous, :discontinuous, :continuous]]
        em = strip_line_moments(outs, fill(_SL_X, 3), types)
        @test length(em[1][2]) == 4 && em[1][2][2][1] == em[1][2][3][1] == 0.5    # one jump at y = 1.5
        @test em[1][2][1][2] ≈ (4.0^3 + 2.0^3) / (8 * 6.0) rtol = 1e-14         # two-span M
        @test em[1][2][4][2] ≈ (4.0^3 + 5.0^3) / (8 * 9.0) rtol = 1e-14
        for env in (false, true)
            l = _sl_split(outs[1], types[1], em[1]; envelope = env)[2]
            @test l.positions == [0.0, 0.5, 0.5, 1.0]
            @test l.widths ≈ [2.0, 2.0, 2.0, 2.0] .+ [em[1][2][1][2], em[1][2][1][2], em[1][2][4][2], em[1][2][4][2]] ./ 4 rtol = 1e-14
        end
        err, peak = _sl_dense(outs, types, [_SL_NOHOLE for _ in 1:3]; state = :corrected)
        @test err <= 1e-12 * peak
    end

    @testset "T9: tangent: moving crossing against finite differences; ties" begin
        xy = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        ty = [:discontinuous, :continuous, :discontinuous, :continuous]
        ns, bs = _sl_beams(xy, ty)
        # Left and right support moments cross at mid-height (edge 2 runs up, edge 4 down).
        em0 = [[(0.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, 2.0)], [(0.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, 2.0)]]
        dxy = [(0.0, 0.0), (0.3, 0.0), (0.5, 0.4), (-0.1, 0.4)]      # edges 1 and 3 stay along the axis
        dem = [[(0.0, 0.0), (0.0, 0.0)], [(0.0, 0.7), (0.0, -0.2)], [(0.0, 0.0), (0.0, 0.0)], [(0.0, 0.1), (0.0, 0.3)]]
        move(h) = ([(p[1] + h * d[1], p[2] + h * d[2]) for (p, d) in zip(xy, dxy)],
                   [[(t, m + h * dm) for ((t, m), (_, dm)) in zip(st, dst)] for (st, dst) in zip(em0, dem)])
        fun(l) = [_sl_total(l); [_sl_at(l, α) for α in (0.1234, 0.4321, 0.6543, 0.8765)]]
        for env in (false, true)
            s0 = strip_split(xy, bs, _SL_X, ty, 1.0; end_moments = em0, envelope = env)
            seeds = strip_split_tangent(s0, xy, dxy, bs, _SL_X, ty; nodes = [ns[i] => (dxy[i]..., 0.0) for i in 1:4],
                                        end_moments = em0, dend_moments = dem, envelope = env)
            h = 1e-6
            xp, ep = move(h); xm, emm = move(-h)
            np_, bp = _sl_beams(xp, ty); nm_, bm = _sl_beams(xm, ty)
            sp = strip_split(xp, bp, _SL_X, ty, 1.0; end_moments = ep, envelope = env)
            sm = strip_split(xm, bm, _SL_X, ty, 1.0; end_moments = emm, envelope = env)
            for (k, (l, d)) in enumerate(seeds)
                l isa TributaryLoad || continue
                # Dual functionals of the load: positions and widths with their derivatives.
                D(x, dx) = ForwardDiff.Dual(x, dx)
                α = D.(l.positions, d.positions); w = D.(l.widths, d.widths)
                fd = (fun(sp.loads[k]) .- fun(sm.loads[k])) ./ (2h)
                # Width functionals (the total's L moves with the geometry: compare widths only).
                at(αs, ws, s) = (i = clamp(searchsortedlast(ForwardDiff.value.(αs), s), 1, length(αs) - 1);
                                 ws[i] + (ws[i + 1] - ws[i]) * (s - αs[i]) / (αs[i + 1] - αs[i]))
                int = sum((w[i] + w[i + 1]) / 2 * (α[i + 1] - α[i]) for i in 1:(length(α) - 1))
                fdint = (fun(sp.loads[k])[1] / _sl_len(sp.loads[k]) - fun(sm.loads[k])[1] / _sl_len(sm.loads[k])) / (2h)
                @test ForwardDiff.partials(int, 1) ≈ fdint rtol = 1e-6 atol = 1e-8
                for (j, s) in enumerate((0.1234, 0.4321, 0.6543, 0.8765))
                    @test ForwardDiff.partials(at(α, w, s), 1) ≈ fd[j + 1] rtol = 1e-6 atol = 1e-7
                end
            end
        end
        # The envelope's crossing on edge 4 is a node of the profile, and it moves.
        s0 = strip_split(xy, bs, _SL_X, ty, 1.0; end_moments = em0, envelope = true)
        l4 = s0.loads[4]
        @test any(α -> 0 < α < 1 && abs(α - 0.5) < 1e-12, l4.positions)

        # Ties: equal constant moments both sides (Δm ≡ 0, equal interior spans). A seed
        # that keeps the tie (stretch the cell along the beams) passes against FD; a seed
        # that moves one moment is refused, naming the cell.
        emt = [[(0.0, 0.0), (1.0, 0.0)], [(0.0, 2.0), (1.0, 2.0)], [(0.0, 0.0), (1.0, 0.0)], [(0.0, 2.0), (1.0, 2.0)]]
        st = strip_split(xy, bs, _SL_X, ty, 1.0; end_moments = emt, envelope = true)
        dkeep = [(0.0, 0.0), (0.0, 0.0), (0.0, 1.0), (0.0, 1.0)]
        zdem = [fill((0.0, 0.0), 2) for _ in 1:4]
        sd = strip_split_tangent(st, xy, dkeep, bs, _SL_X, ty; nodes = [ns[i] => (dkeep[i]..., 0.0) for i in 1:4],
                                 end_moments = emt, dend_moments = zdem, envelope = true)
        @test all(l isa TributaryLoad ? all(iszero, d.widths) : true for (l, d) in sd)   # widths stay L/2
        dmove = [[(0.0, 0.0), (0.0, 0.0)], [(0.0, 0.5), (0.0, 0.5)], [(0.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (0.0, 0.0)]]
        @test _sl_throws(() -> strip_split_tangent(st, xy, fill((0.0, 0.0), 4), bs, _SL_X, ty;
                                                   end_moments = emt, dend_moments = dmove, envelope = true),
                         "tie on α ∈ (0.0, 1.0)")
        # The corrected state has no kink: the same seed passes there.
        sc = strip_split(xy, bs, _SL_X, ty, 1.0; end_moments = emt)
        @test strip_split_tangent(sc, xy, fill((0.0, 0.0), 4), bs, _SL_X, ty; end_moments = emt, dend_moments = dmove) isa Vector
    end

    @testset "T11: refusals; pairing" begin
        outs, types = _sl_row([4.0, 4.0])
        # Two axes: strip_line_moments names the panel, strip_split the cell.
        @test _sl_throws(() -> strip_line_moments(outs, [_SL_X, [(1.0, 0.0), (0.0, 1.0)]], types), "panel 2 has 2 axes")
        em = strip_line_moments(outs, [_SL_X, _SL_X], types)
        _, bs = _sl_beams(outs[1], types[1])
        @test _sl_throws(() -> strip_split(outs[1], bs, [(1.0, 0.0), (0.0, 1.0)], types[1], 1.0; end_moments = em[1]),
                         "end_moments with two axes on the cell")
        # A continuous edge with no counterpart, in whole or in part.
        @test _sl_throws(() -> strip_line_moments(outs[1:1], [_SL_X], types[1:1]), "no part of it")
        short = [[(4.0, 0.0), (8.0, 0.0), (8.0, 0.6), (4.0, 0.6)]]
        @test _sl_throws(() -> strip_line_moments([outs[1], short[1]], [_SL_X, _SL_X], [types[1], types[2]]),
                         "its part from t = 0.6")
        # A coincident edge typed differently on its two sides.
        @test _sl_throws(() -> strip_line_moments(outs, [_SL_X, _SL_X],
                                                  [types[1], [:discontinuous, :discontinuous, :discontinuous, :discontinuous]]),
                         "panel 1 edge 2 is :continuous but panel 2 edge 4")
        # A coincident panel with another axis (another deck direction) is not a neighbour.
        @test _sl_throws(() -> strip_line_moments(outs, [_SL_X, [(0.0, 1.0)]], types), "no part of it")
        # Axes equal up to sign pair.
        @test strip_line_moments(outs, [_SL_X, [(-1.0, 0.0)]], types) == em
        # strip_split's keyword rules.
        @test _sl_throws(() -> strip_split(outs[1], bs, _SL_X, types[1], 1.0; envelope = true), "envelope = true needs end_moments")
        bad = deepcopy(em[1]); bad[1] = [(0.0, 1.0), (1.0, 1.0)]
        @test _sl_throws(() -> strip_split(outs[1], bs, _SL_X, types[1], 1.0; end_moments = bad), "edge 1 is :discontinuous")
        bad = deepcopy(em[1]); bad[2] = [(0.0, 1.0), (0.5, 1.0)]
        @test _sl_throws(() -> strip_split(outs[1], bs, _SL_X, types[1], 1.0; end_moments = bad), "from t = 0 to t = 1")
        bad = deepcopy(em[1]); bad[2] = [(0.0, 1.0), (0.5, 1.0), (0.5, 2.0), (0.5, 3.0), (1.0, 1.0)]
        @test _sl_throws(() -> strip_split(outs[1], bs, _SL_X, types[1], 1.0; end_moments = bad), "three times")
        bad = deepcopy(em[1]); bad[2] = [(0.0, 1.0), (0.6, 1.0), (0.4, 1.0), (1.0, 1.0)]
        @test _sl_throws(() -> strip_split(outs[1], bs, _SL_X, types[1], 1.0; end_moments = bad), "t decreases")
        @test _sl_throws(() -> strip_split(outs[1], bs, _SL_X, types[1], 1.0; end_moments = em[1][1:3]), "3 end_moments entries")
        # A supported strip shrinking to nothing: strip_line_moments' lever cap scales its
        # moments by L/L_eff, so they vanish with L; moments that do so are taken even with a
        # station within ltol of the tip (Δm/L bounded: here 1/2 m), and end moments that
        # still differ at the tip, from elsewhere, are refused.
        tri = [(0.0, 0.0), (4.0, 0.0), (0.0, 4.0)]
        ttri = [:discontinuous, :continuous, :discontinuous]
        rect = [(4.0, 0.0), (8.0, 0.0), (8.0, 4.0), (0.0, 4.0)]
        trect = [:discontinuous, :discontinuous, :discontinuous, :continuous]
        emt = strip_line_moments([tri, rect], [_SL_X, _SL_X], [ttri, trect])
        @test _sl_split(tri, ttri, emt[1])[2] isa TributaryLoad
        hand = [[(0.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, 1.0)], [(0.0, 0.0), (1.0, 0.0)]]
        @test _sl_throws(() -> _sl_split(tri, ttri, hand), "Δm/L is unbounded")
        lin = [[(0.0, 0.0), (1.0, 0.0)], [(0.0, 2.0), (1 - 1e-7, 2e-7), (1.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]]
        ll = _sl_split(tri, ttri, lin)[2]
        @test ll isa TributaryLoad
        @test _sl_total(ll) ≈ 4 + 0.5 * 4 rtol = 1e-6                  # ∫ (L/2 + 1/2) dy
        # Negative widths are loads; non-finite ones are not.
        n1, n2 = Node([0.0, 0.0, 0.0], :fixed), Node([3.0, 0.0, 0.0], :fixed)
        e = Element(n1, n2, _SL_SEC)
        @test TributaryLoad(e, [0.0, 1.0], [-1.0, 2.0], 1.0).widths == [-1.0, 2.0]
        @test_throws AssertionError TributaryLoad(e, [0.0, 1.0], [Inf, 2.0], 1.0)
        @test_throws AssertionError TributaryLoad(e, [0.0, 1.0], [NaN, 2.0], 1.0)
    end

    @testset "near tips: the lever cap (user, 23 Dec 2026)" begin
        k = Asap._STRIP_LEVER_K
        no2 = [_SL_NOHOLE, _SL_NOHOLE]
        # A triangle beside a 4 m rectangle: the triangle's strip at height y has length
        # ε = 2 − y; its edge 3 runs down x = 4 from the tip, α = ε/2. The three-moment
        # support moment there is M(ε) = (4³ + ε³)/(8(4 + ε)), finite at the tip (the
        # neighbour's fixed-pinned wL²/8 = 2), so Δm/L → ∞ without the cap. With it the
        # triangle's strip uses L_eff = max(ε, 4k): its list carries M·ε/L_eff, the
        # rectangle's (lever 4 > k·ε) carries M; the kink at ε = 4k is a station, no jump.
        R = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]
        T = [(4.0, 0.0), (6.0, 0.0), (4.0, 2.0)]
        tR = [:discontinuous, :continuous, :discontinuous, :discontinuous]
        tT = [:discontinuous, :discontinuous, :continuous]
        Mε(ε) = (64 + ε^3) / (8 * (4 + ε))
        em = strip_line_moments([R, T], [_SL_X, _SL_X], [tR, tT])
        st = em[2][3]
        @test allunique(first.(st)) && allunique(first.(em[1][2]))  # continuous: no jump
        @test any(x -> x[1] ≈ 2k, st)                             # the kink is a station
        @test all(((α, m),) -> isapprox(m, Mε(2α) * min(1, 2α / (4k)); rtol = 1e-11, atol = 1e-15), st)
        @test all(((α, m),) -> isapprox(m, Mε(2 - 2α); rtol = 1e-12), em[1][2])
        @test st[1] == (0.0, 0.0)                                 # the tip: L = 0
        for state in (:corrected, :envelope)
            err, peak = _sl_dense([R, T], [tR, tT], no2; state)
            @test err <= 1e-4 * peak
        end
        # The uplift on the triangle's far beam (the hypotenuse) is finite: its total is
        # ∫₀² (ε/2 − M(ε)/max(ε, 4k)) dε (the far share per unit height), here by Simpson on
        # each side of the kink, and the split converges to it as the stations refine.
        simpson(f, a, b, n) = (h = (b - a) / n; h / 3 * (f(a) + f(b) + sum((isodd(q) ? 4 : 2) * f(a + q * h) for q in 1:(n - 1))))
        far(ε) = ε / 2 - Mε(ε) / max(ε, 4k)
        exact = simpson(far, 0.0, 4k, 2000) + simpson(far, 4k, 2.0, 2000)
        @test isfinite(exact) && exact < 0
        tot = _sl_total(_sl_split(T, tT, em[2])[2])
        @test tot ≈ exact rtol = 1e-4
        # Nearly triangular (a short top edge δ, the critic's borderline case): as δ → 0 the
        # hypotenuse's least width and total converge to the triangle's (O(δ)), where without
        # the cap they grow like ln(1/δ).
        lo = map((1e-2, 1e-3, 1e-4)) do δ
            Q = [(4.0, 0.0), (6.0, 0.0), (4.0 + δ, 2.0), (4.0, 2.0)]
            tQ = [:discontinuous, :discontinuous, :discontinuous, :continuous]
            emq = strip_line_moments([R, Q], [_SL_X, _SL_X], [tR, tQ])
            err, peak = _sl_dense([R, Q], [tR, tQ], no2; state = :corrected)
            @test err <= 1e-4 * peak
            ld = _sl_split(Q, tQ, emq[2])[2]
            (minimum(ld.widths), _sl_total(ld))
        end
        @test lo[1][1] < 0
        dev = [abs(x[2] - tot) for x in lo]
        @test dev[3] < dev[2] < dev[1] < 2e-2 && dev[3] < 2e-4      # O(δ)
        @test lo[3][1] ≈ lo[2][1] rtol = 1e-2
        # The two-triangle diagonal bay (6 × 4, the diagonal beam :continuous): both tips.
        D1 = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0)]
        D2 = [(0.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
        t1 = [:discontinuous, :discontinuous, :continuous]
        t2 = [:continuous, :discontinuous, :discontinuous]
        for state in (:corrected, :envelope)
            err, peak = _sl_dense([D1, D2], [t1, t2], no2; state)
            @test err <= 1e-4 * peak
        end
    end

    @testset "the chained lever cap (user, 24 Dec 2026): a tip beside a tip" begin
        # The critic's fan (round 3): A = [0, 6] × [0, h]; triangles B and C share the vertex
        # (6, 0); C's far edge :discontinuous. At height y = s·h the line is 6, s, s: B's and
        # C's strips vanish together, so the unchained cap (L_adj = s) left C's Δm/L ~ 1/s
        # (C's area 0.5h, far beam +14.39 at h = 1; strip_split refused h = 10). Chained:
        # L_eff,B = max(s, k·6) = 1.2, L_eff,C = max(s, k·1.2) = 0.24 (k = 0.2), for s ≤ 1.
        fan(h) = ([[(0.0, 0.0), (6.0, 0.0), (6.0, h), (0.0, h)], [(6.0, 0.0), (7.0, h), (6.0, h)],
                   [(6.0, 0.0), (8.0, h), (7.0, h)]],
                  [[:discontinuous, :continuous, :discontinuous, :discontinuous],
                   [:continuous, :discontinuous, :continuous], [:discontinuous, :discontinuous, :continuous]])
        no3 = [_SL_NOHOLE, _SL_NOHOLE, _SL_NOHOLE]
        # The far share per unit height at s: s/2 − M₂(s)/max(s, 0.24), M₂ the B|C support
        # moment of the line 6, s, s (three-moment, ends 0, by hand):
        # M₂ = ((216 + s³)/4 − (6 + s)s²)/(−48 − 7s) (−9/8 at the tip, finite).
        M2(s) = ((216 + s^3) / 4 - (6 + s) * s^2) / (-48 - 7s)
        @test Asap._strip_line_solve([6.0, 0.5, 0.5], (false, false))[4] ≈ M2(0.5) rtol = 1e-13
        simpson(f, a, b, n) = (d = (b - a) / n; d / 3 * (f(a) + f(b) + sum((isodd(q) ? 4 : 2) * f(a + q * d) for q in 1:(n - 1))))
        far(s) = s / 2 - M2(s) / max(s, 0.24)
        perh = simpson(far, 0.0, 0.24, 2000) + simpson(far, 0.24, 1.0, 2000)   # 2.786 per unit h
        @test 2.78 < perh < 2.79
        tots = map((0.1, 1.0, 10.0)) do h
            outs, types = fan(h)
            em = strip_line_moments(outs, fill(_SL_X, 3), types)
            # C's list on B|C (edge 3, α from (7, h): s = 1 − α) carries M·s/L_eff with
            # L_eff from the reference (its own fixed point), = max(s, 0.24); the kink at
            # s = 0.24 is a station.
            st = em[3][3]
            @test any(x -> x[1] ≈ 0.76, st)
            ref(α) = only(x for x in _sl_ref_strips(outs, types, no3, h * (1 - α)) if x[1] == 3)
            inner = [(α, m) for (α, m) in st if 0 < α < 1]
            @test all(((α, _),) -> isapprox(ref(α)[8], max(1 - α, 0.24); rtol = 1e-12), inner)
            @test all(((α, m),) -> isapprox(m, ref(α)[6] * (1 - α) / ref(α)[8]; rtol = 1e-10, atol = 1e-14), inner)
            for state in (:corrected, :envelope)
                err, peak = _sl_dense(outs, types, no3; state)
                @test err <= 1e-4 * peak
            end
            ld = _sl_split(outs[3], types[3], em[3])
            tot = _sl_total(ld[1])                               # C's far beam
            @test tot ≈ perh * h rtol = 1e-4                     # 3efa4f8: 12.1 per h at h = 0.1, 14.4 at 1
            @test tot + _sl_total(ld[3]) ≈ _sl_area(outs[3]) rtol = 1e-4   # the profiles: within 1e-4 × peak
            tot
        end
        @test tots[1] / 0.1 ≈ tots[2] rtol = 1e-6               # scaled in y only: ∝ h
        @test tots[3] / 10 ≈ tots[2] rtol = 1e-6
        # The chained kink moves: A's left side moves out (L_A grows by 1 per unit), so the
        # kink s* = k²·L_A sits at α* = 1 − k²·L_A on C's edge 3: dα*/dθ = −k² = −0.04. The
        # stations against central differences, then the chain through strip_split_tangent.
        outs, types = fan(1.0)
        dA = [(-1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.0, 0.0)]
        zs = [fill((0.0, 0.0), 3), fill((0.0, 0.0), 3)]
        mvA(h) = [[(p[1] + h * q[1], p[2] + h * q[2]) for (p, q) in zip(outs[1], dA)], outs[2], outs[3]]
        lines(h) = strip_line_moments(mvA(h), fill(_SL_X, 3), types)
        em = lines(0.0)
        dem = strip_line_moments_tangent(em, outs, [dA, zs...], fill(_SL_X, 3), types)
        h = 1e-6
        ep, emn = lines(h), lines(-h)
        for p in 1:3, e in eachindex(em[p])
            @test length(ep[p][e]) == length(emn[p][e]) == length(em[p][e])
            for ((tp, mp), (tm, mm), (dt, dm)) in zip(ep[p][e], emn[p][e], dem[p][e])
                @test dt ≈ (tp - tm) / (2h) rtol = 1e-6 atol = 1e-8
                @test dm ≈ (mp - mm) / (2h) rtol = 1e-6 atol = 1e-8
            end
        end
        q = findfirst(x -> x[1] ≈ 0.76, em[3][3])
        @test dem[3][3][q][1] ≈ -0.04 rtol = 1e-12
        _sl_chain_check(outs[3], types[3], fill((0.0, 0.0), 3), em[3], dem[3], ep[3], emn[3], h,
                        (0.12345, 0.2385, 0.2415, 0.5432, 0.7585, 0.7615))   # either side of both kinks
        # A kink far below the longest strip (round-4 critic): on a band whose lengths go
        # affinely from L0 to L1, strip 1 vanishes at τ = 1 and meets k⁴·L₅ at
        # τk = (L0₁ − k⁴L0₅)/(L0₁ + k⁴(L1₅ − L0₅)) ≈ 0.99981, a value 2e-4 × the longest
        # strip. A keep-test relative to the largest lost it to the cancellation in L at the
        # tip (L_eff then not affine on that piece, the tangent blind to the kink's motion).
        L0 = [4.63543293830379, 0.08274079396944209, 0.0, 0.22728178985580103, 3.005890555336965, 5.291358790402857]
        L1 = [0.0, 0.0, 0.0, 0.0, 0.5519919110172096, 0.7347723220128196]
        band(A, B) = τ -> (τ == 1 ? copy(B) : A .+ τ .* (B .- A))
        six = [(r, 0, 0) for r in 1:6]
        k = 0.2
        τk = (L0[1] - k^4 * L0[5]) / (L0[1] + k^4 * (L1[5] - L0[5]))
        pcs = Asap._strip_lever_pieces(band(L0, L1), (false, false), six)
        @test any(((a, b),) -> abs(a - τk) < 1e-12 || abs(b - τk) < 1e-12, pcs)
        Leff(L, r) = maximum(j -> 0.2^abs(r - j) * L[j], 1:6)               # the closed form, here
        lf = band(L0, L1)
        @test all(abs(Leff(lf((a + b) / 2), r) - (Leff(lf(a), r) + Leff(lf(b), r)) / 2) <= 1e-12 * maximum(L0)
                  for (a, b) in pcs, r in 1:6)                               # affine on every piece
        # Its motion: L0₁ seeded (+1); by hand dτk/dL0₁ = k⁴L1₅/(L0₁ + k⁴(L1₅ − L0₅))², and
        # the cut's τ against central differences of the returned cuts.
        dL = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        pd = Asap._strip_lever_pieces(band(Asap._split_number.(L0, dL), Asap._split_number.(L1, 0.0)), (false, false), six)
        cut = only(b for (_, b) in pd if abs(Asap._plain_value(b) - τk) < 1e-12)
        hk = 1e-5
        near(ps) = only(b for (_, b) in ps if abs(b - τk) < 1e-6)
        fdk = (near(Asap._strip_lever_pieces(band(L0 .+ hk .* dL, L1), (false, false), six)) -
               near(Asap._strip_lever_pieces(band(L0 .- hk .* dL, L1), (false, false), six))) / (2hk)
        @test Asap._part0(cut) ≈ k^4 * L1[5] / (L0[1] + k^4 * (L1[5] - L0[5]))^2 rtol = 1e-10
        @test Asap._part0(cut) ≈ fdk rtol = 1e-5
    end

    @testset "B2: band ends exactly at t1 (hexagon pair)" begin
        # Two hexagons sharing x = 0 (a fuzzed case where t0 + 1·(t1 − t0) rounded one ulp
        # past t1 and strip_split refused the line's own stations: "t decreases").
        hexL = [(0.0, 3.933138964599669), (-1.0687556151874171, 3.933138964599669),
                (-3.067908546517318, 1.3104961382524853), (-3.3679884076880047, 0.8869968555376265),
                (-2.6984074089092847, 0.0), (0.0, 0.0)]
        hexR = [(0.0, 0.0), (3.8038504710607004, 0.0), (2.586699352148678, 3.6157716027765914),
                (3.9446280098421322, 3.7779250030924922), (1.2693786359341506, 3.933138964599669),
                (0.0, 3.933138964599669)]
        tL = [:discontinuous, :discontinuous, :discontinuous, :discontinuous, :discontinuous, :continuous]
        tR = [:discontinuous, :discontinuous, :discontinuous, :discontinuous, :discontinuous, :continuous]
        em = strip_line_moments([hexL, hexR], [_SL_X, _SL_X], [tL, tR])
        @test all(issorted(first.(st)) for e in em for st in e)
        for state in (:corrected, :envelope)
            err, peak = _sl_dense([hexL, hexR], [tL, tR], [_SL_NOHOLE, _SL_NOHOLE]; state)
            @test err <= 1e-4 * peak
        end
    end

    @testset "B3: a tie at one break point takes the seed's direction" begin
        # The envelope's tangent on panel P (types ty, end moments em) for a seed raising
        # edge 2's moments by dm = 1, against central differences: widths at sample points
        # and the integral, positions and widths as dual numbers. Returns how many profile
        # nodes move (the moving crossing).
        function fdcheck(P, ty, em; atol = 1e-8)
            ns, bs = _sl_beams(P, ty)
            s0 = strip_split(P, bs, _SL_X, ty, 1.0; end_moments = em, envelope = true)
            dem = [fill((0.0, 0.0), length(st)) for st in em]
            dem[2] = fill((0.0, 1.0), length(em[2]))
            sd = strip_split_tangent(s0, P, fill((0.0, 0.0), length(P)), bs, _SL_X, ty;
                                     end_moments = em, dend_moments = dem, envelope = true)
            h = 1e-6
            moved(d) = (e = deepcopy(em); e[2] = [(t, m + d) for (t, m) in e[2]]; e)
            sp = strip_split(P, bs, _SL_X, ty, 1.0; end_moments = moved(h), envelope = true)
            sm = strip_split(P, bs, _SL_X, ty, 1.0; end_moments = moved(-h), envelope = true)
            moving = 0
            for (kl, (l, d)) in enumerate(sd)
                l isa TributaryLoad || continue
                D(x, dx) = ForwardDiff.Dual(x, dx)
                α, w = D.(l.positions, d.positions), D.(l.widths, d.widths)
                moving += count(x -> abs(x) > 0.1, d.positions)
                at(s) = (i = clamp(searchsortedlast(ForwardDiff.value.(α), s), 1, length(α) - 1);
                         w[i] + (w[i + 1] - w[i]) * (s - α[i]) / (α[i + 1] - α[i]))
                for s in (0.1234, 0.4321, 0.4900, 0.5100, 0.6543, 0.8765)
                    fd = (_sl_at(sp.loads[kl], s) - _sl_at(sm.loads[kl], s)) / (2h)
                    @test ForwardDiff.partials(at(s), 1) ≈ fd rtol = 1e-6 atol = atol
                end
                int = _sl_len(l) * sum((w[q] + w[q + 1]) / 2 * (α[q + 1] - α[q]) for q in 1:(length(α) - 1))
                fdt = (_sl_total(sp.loads[kl]) - _sl_total(sm.loads[kl])) / (2h)
                @test ForwardDiff.partials(int, 1) ≈ fdt rtol = 1e-6 atol = atol
            end
            return moving
        end
        # Parallel skewed interior beams x₁ = 4 + (y − 2)/4, x₂ = 8 + (y − 2)/4, h = 4 (the
        # critic's case): the middle strip is 4 m everywhere, its neighbours 3.5 + y/4 and
        # 4.5 − y/4, so its end moments are equal at y = 2 (Δm = 0 at a break) and change
        # sign there. Seed on the far support moment.
        P2 = [(3.5, 0.0), (7.5, 0.0), (8.5, 4.0), (4.5, 4.0)]
        P3 = [(7.5, 0.0), (12.0, 0.0), (12.0, 4.0), (8.5, 4.0)]
        ty1 = [:discontinuous, :continuous, :discontinuous, :discontinuous]
        ty2 = [:discontinuous, :continuous, :discontinuous, :continuous]
        ty3 = [:discontinuous, :discontinuous, :discontinuous, :continuous]
        for P1 in ([(0.0, 0.0), (3.5, 0.0), (4.5, 4.0), (0.0, 4.0)],
                   # Δm kinked at the tie: P1's free side bends at y = 2, so its strip is
                   # 4 m below y = 2 and 3 + y/2 above (a band vertex: the break is real).
                   [(-0.5, 0.0), (3.5, 0.0), (4.5, 4.0), (-0.5, 4.0), (0.0, 2.0)])
            t1 = length(P1) == 4 ? ty1 : [ty1; :discontinuous]
            em = strip_line_moments([P1, P2, P3], fill(_SL_X, 3), [t1, ty2, ty3])[2]
            i = findfirst(x -> x[1] == 0.5, em[2])
            @test i !== nothing                                   # y = 2 is a station
            @test em[2][i][2] ≈ em[4][findfirst(x -> x[1] == 0.5, em[4])][2] rtol = 1e-14
            @test fdcheck(P2, ty2, em) == 2                       # the crossing moves, one per side
        end
        # A touch tie: Δm = 1, 0, 1 along edge 2 (a V at α = 0.5, the same branch both
        # sides); the node keeps the sides' branch.
        sq = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        tsq = [:discontinuous, :continuous, :discontinuous, :continuous]
        emv = [[(0.0, 0.0), (1.0, 0.0)], [(0.0, 2.0), (0.5, 1.0), (1.0, 2.0)],
               [(0.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, 1.0)]]
        # Edge 4's Δm = −1, 0, −1 stays ≤ 0 under the seed: the derivative is exactly 0
        # there, while the central difference at −h sees a sliver of area O(h²), a bias
        # O(h) ≈ 2.5e-7 in the integral: the tolerance covers it, nothing more.
        @test fdcheck(sq, tsq, emv; atol = 1e-6) == 0
    end

    @testset "C2: strip_line_moments_tangent; the chain against finite differences" begin
        k = Asap._STRIP_LEVER_K
        R = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]
        T = [(4.0, 0.0), (6.0, 0.0), (4.0, 2.0)]
        tR = [:discontinuous, :continuous, :discontinuous, :discontinuous]
        tT = [:discontinuous, :discontinuous, :continuous]
        types = [tR, tT]
        # Seed: the shared edge leans (its top moves 0.2, its foot 0.1) and the triangle's
        # far vertex moves 0.5, all along x (no band line moves): the lever cap's kink moves.
        dR = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.0, 0.0)]
        dT = [(0.1, 0.0), (0.5, 0.0), (0.2, 0.0)]
        mv(o, d, h) = [(p[1] + h * q[1], p[2] + h * q[2]) for (p, q) in zip(o, d)]
        lines(h) = strip_line_moments([mv(R, dR, h), mv(T, dT, h)], [_SL_X, _SL_X], types)
        em = lines(0.0)
        dem = strip_line_moments_tangent(em, [R, T], [dR, dT], [_SL_X, _SL_X], types)
        h = 1e-6
        ep, emn = lines(h), lines(-h)
        for p in 1:2, e in eachindex(em[p])
            @test length(ep[p][e]) == length(emn[p][e]) == length(em[p][e])     # same layout
            for ((tp, mp), (tm, mm), (dt, dm)) in zip(ep[p][e], emn[p][e], dem[p][e])
                @test dt ≈ (tp - tm) / (2h) rtol = 1e-6 atol = 1e-8
                @test dm ≈ (mp - mm) / (2h) rtol = 1e-6 atol = 1e-8
            end
        end
        q = findfirst(x -> x[1] ≈ 2k, em[2][3])                  # the kink moves with the geometry
        @test q !== nothing && abs(dem[2][3][q][1]) > 1e-3
        # The chain: strip_split_tangent with these dend_moments against the split of the
        # moved geometry (beams moved with it): widths either side of the kink (α ≈ 0.4 on
        # the shared edge) and every load's integral.
        _sl_chain_check(T, tT, dT, em[2], dem[2], ep[2], emn[2], h, (0.2468, 0.3913, 0.4087, 0.6913))
        # A tie at one point (a band end, L = k × the neighbour there): the derivative is taken in the
        # seed's direction, each direction against its own one-sided difference.
        Z = [(4.0, 0.0), (4.0 + 4k, 0.0), (6.0, 2.0), (4.0, 2.0)]   # strip 4k + 0.6(2 − …) ≥ 4k
        Rz = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]
        tZ = [:discontinuous, :discontinuous, :discontinuous, :continuous]
        for sgn in (1.0, -1.0)
            dZ = [(0.0, 0.0), (sgn, 0.0), (0.0, 0.0), (0.0, 0.0)]
            ez(h) = strip_line_moments([Rz, mv(Z, dZ, h)], [_SL_X, _SL_X], [tR, tZ])
            e0 = ez(0.0)
            dz = strip_line_moments_tangent(e0, [Rz, Z], [fill((0.0, 0.0), 4), dZ], [_SL_X, _SL_X], [tR, tZ])
            hz = 1e-7
            fd = (ez(hz)[2][4][end][2] - e0[2][4][end][2]) / hz
            @test dz[2][4][end][2] ≈ fd rtol = 1e-5
        end
        # Refusals: a geometry seed with end moments and no dend_moments; a seed tearing the
        # group; a seed splitting a band line; the lever cap tying along a band.
        ns, bs = _sl_beams(T, tT)
        s0 = strip_split(T, bs, _SL_X, tT, 1.0; end_moments = em[2])
        @test _sl_throws(() -> strip_split_tangent(s0, T, dT, bs, _SL_X, tT; nodes = [ns[i] => (dT[i]..., 0.0) for i in 1:3],
                                                   end_moments = em[2]), "dend_moments is not given")
        @test _sl_throws(() -> strip_line_moments_tangent(em, [R, T], [dR, [(0.0, 0.0), (0.5, 0.0), (0.2, 0.0)]],
                                                          [_SL_X, _SL_X], types), "tear")
        @test _sl_throws(() -> strip_line_moments_tangent(em, [R, T], [[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.3)], fill((0.0, 0.0), 3)],
                                                          [_SL_X, _SL_X], types), "one-sided")
        outs, tys = _sl_row([4k, 4.0])
        emk = strip_line_moments(outs, [_SL_X, _SL_X], tys)
        Mk = Asap._strip_line_solve([4k, 4.0], (false, false))[2]
        @test emk[1][2][1][2] ≈ Mk rtol = 1e-14                    # L = k × the neighbour along the band: either branch
        d2 = [fill((0.0, 0.0), 4), [(0.0, 0.0), (0.5, 0.0), (0.5, 0.0), (0.0, 0.0)]]
        @test _sl_throws(() -> strip_line_moments_tangent(emk, outs, d2, [_SL_X, _SL_X], tys), "ties along")
    end

    @testset "B1: band lines split only their own group (a separate panel's seed)" begin
        # R and S continuous across x = 5; U far away, all :discontinuous (its own group).
        # Raising U's top vertices (at the same y as R's and S's) moves no line of R or S.
        Rb = [(0.0, 0.0), (5.0, 0.0), (5.0, 3.0), (0.0, 3.0)]
        Sb = [(5.0, 0.0), (8.0, 0.0), (8.0, 3.0), (5.0, 3.0)]
        Ub = [(20.0, 0.0), (24.0, 0.0), (24.0, 3.0), (20.0, 3.0)]
        tb = [[:discontinuous, :continuous, :discontinuous, :discontinuous],
              [:discontinuous, :discontinuous, :discontinuous, :continuous], fill(:discontinuous, 4)]
        ax3 = [_SL_X, _SL_X, _SL_X]
        emb = strip_line_moments([Rb, Sb, Ub], ax3, tb)
        dU = [(0.0, 0.0), (0.0, 0.0), (0.0, 1.0), (0.0, 1.0)]
        demb = strip_line_moments_tangent(emb, [Rb, Sb, Ub], [fill((0.0, 0.0), 4), fill((0.0, 0.0), 4), dU], ax3, tb)
        @test all(x -> x == (0.0, 0.0), Iterators.flatten(Iterators.flatten(demb)))
        # R and S's stations are their own: the same with U left out, or with U's top at
        # another height (no band line of U's cuts R's or S's lines).
        @test emb[1:2] == strip_line_moments([Rb, Sb], ax3[1:2], tb[1:2])
        U2 = [(20.0, 0.0), (24.0, 0.0), (24.0, 2.0), (20.0, 2.0)]
        @test strip_line_moments([Rb, Sb, U2], ax3, tb)[1:2] == emb[1:2]
    end

    @testset "upward shares in a solved model: equilibrium holds" begin
        # 1 : 3 line: beams on rigid column nodes, every split load applied.
        outs, types = _sl_row([1.0, 3.0])
        em = strip_line_moments(outs, [_SL_X, _SL_X], types)
        xs = [0.0, 1.0, 4.0]
        ns = [Node([x, y, 0.0], :fixed) for x in xs for y in (0.0, 1.0)]
        nd(x, y) = ns[findfirst(n -> n.position[1] == x && n.position[2] == y, ns)]
        els = Element[]
        loads = AbstractLoad[]
        for k in 1:2
            o = outs[k]
            bs = Union{Nothing, Asap.FrameElement}[Element(nd(o[i]...), nd(o[mod1(i + 1, 4)]...), _SL_SEC)
                                                    for i in 1:4]
            k == 2 && (bs[4] = els[2])                       # the shared beam, laid either way
            k == 1 && append!(els, bs[1:4])
            k == 2 && append!(els, bs[[1, 2, 3]])
            append!(loads, strip_split(o, bs, _SL_X, types[k], 2.0e3; end_moments = em[k]).loads)
        end
        model = Model(ns, els, loads)
        Asap._first_order_state!(model, "test")   # 0067 D14: the first-order state
        r = check_equilibrium(model)
        @test norm(r.force_residual) <= 1e-8 * 2.0e3 * 4.0
        @test any(l -> any(<(0.0), l.widths), loads)

        # A profile through zero cancels in its net: the check's force scale takes ∫|q|.
        # Widths −1 → 1 over a 3 m beam at 1 kPa: net 0, ∫|q| = 3 m × 1 kPa × 1/2.
        # Simply supported (no reaction couples, so the scale is forces only).
        a1 = Node([0.0, 0.0, 0.0], [false, false, false, false, true, true])
        a2 = Node([3.0, 0.0, 0.0], [true, false, false, true, true, true])
        e = Element(a1, a2, _SL_SEC)
        m1 = Model([a1, a2], [e], AbstractLoad[TributaryLoad(e, [0.0, 1.0], [-1.0, 1.0], 1.0e3)])
        Asap._first_order_state!(m1, "test")   # 0067 D14: the first-order state
        r = check_equilibrium(m1)
        @test r.force_scale ≈ norm(a1.reaction[1:3]) + norm(a2.reaction[1:3]) + 1.5e3 rtol = 1e-12
        # Widths 1, −1, 1: net force and moment 0, so the reactions vanish too; without the
        # ∫|q| scale the check's limit is 1e-8 × rounding and it fails (0092 round 4, §10).
        m2 = Model([a1, a2], [e], AbstractLoad[TributaryLoad(e, [0.0, 0.5, 1.0], [1.0, -1.0, 1.0], 1.0e3)])
        Asap._first_order_state!(m2, "test")   # 0067 D14: the first-order state
        @test check_equilibrium(m2).force_scale >= 1.5e3

        # pressure_seed takes any split, whatever its state: the split's loads are linear in
        # the pressure in every state, so `dp` per load is the exact derivative (a corrected
        # split with upward shares included). Asap's split carries no state; the refusal of
        # mass or notional load from a non-half state is the engine's (floor_basis, 0092 MT2).
        sc = strip_split(outs[1], Union{Nothing, Asap.FrameElement}[els[1:4]...], _SL_X, types[1], 2.0e3;
                         end_moments = em[1])
        @test any(l -> any(<(0.0), l.widths), sc.loads)
        @test pressure_seed(sc, 5.0) == Pair{AbstractLoad, Any}[l => 5.0 for l in sc.loads]
    end
end
