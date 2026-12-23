# =============================================================================
# Strip lines: the support moments of one-way strips continuous across beams (0092 MT1)
# =============================================================================

"""
    strip_line_moments(outlines, axes, edge_types; holes) -> end_moments

The support moments of the one-way strips of a group of panels (one deck system on one
floor; the caller groups them), for [`strip_split`](@ref)'s `end_moments`: per panel, per
edge in the caller's order, a station list `(t, m)` (`t` from 0 at `outline[i]` to 1 at
`outline[i + 1]`, non-decreasing, a `t` repeated once a jump; `m` per unit strip width at
unit pressure, hogging positive, m²). `[(0, 0), (1, 0)]` on every edge that is not
`:continuous` and on edges along the axis.

- `outlines::Vector{Vector{NTuple{2,Float64}}}`: one per panel, m, in either winding as the
  caller holds it (the edges are indexed in the caller's order, as `strip_split` indexes
  them).
- `axes::Vector{Vector{NTuple{2,Float64}}}`: per panel, its strip axis (one).
- `edge_types::Vector{Vector{Symbol}}`: per panel, as `strip_split` takes them.
- `holes::Vector{Vector{Vector{NTuple{2,Float64}}}}`: per panel, its unbeamed openings.

Strip lines. Panels whose axes are equal up to sign (`|u × u'| ≤ 1e-12`) share a frame `(s,
t)` (s along the axis). Across a `:continuous` edge a strip continues into the strip of
the neighbouring panel at the same `t` (pairing by position, no ray casting): the line runs
through continuous edges until it ends at a `:discontinuous` edge (`M = 0`) or at a free
edge or hole (the last strip is a cantilever, its root moment `a²/2` known, `a` its length).
Along each line the support moments solve the three-moment equation of a continuous
prismatic strip on rigid supports under unit uniform load, bilateral (the supports hold
both ways: a fastened deck or a monolithic slab, 0092 Q6(b)): for the support between
spans of lengths `L₁` and `L₂` with far moments `M₀`, `M₂`,
`M₀·L₁ + 2·M₁·(L₁ + L₂) + M₂·L₂ = (L₁³ + L₂³)/4`, tridiagonal, solved directly. Equal spans:
`M = L²/8` at the middle of two (aisc-scm-14th Table 3-23 case 29, PDF p. 414) and `L²/10` at
the interior supports of three (case 39, PDF p. 417).

Stations: between the projected vertices of every panel in the frame the lines' make-up is
fixed and each strip length is affine in `t`, so the moments are smooth there; the stations
are the nodes of [`_refine_profile`](@ref) on each such interval (all of a line's moments
at once, within `1e-4 ×` their sampled peak). Rectangular framing gives constant moments
between vertices, exact. At a vertex the moments can jump (the line's make-up changes):
two stations at one `t`.

ENGINEERING JUDGMENT (0092 MT1): a deck or one-way slab as prismatic strips of one EI on
rigid, fastened supports; the moments are for full uniform load on every span.

Throws an `ArgumentError` naming the panel and edge for: a panel with two axes, a
`:continuous` edge with any part of its length that has no coincident edge of a panel of
equal axis, a coincident edge typed `:continuous` on one side and not on the other; and
for counts or edge types that do not match, as `strip_split`.
"""
function strip_line_moments(outlines::Vector{Vector{NTuple{2, Float64}}},
                            axes::Vector{Vector{NTuple{2, Float64}}},
                            edge_types::Vector{Vector{Symbol}};
                            holes::Vector{Vector{Vector{NTuple{2, Float64}}}} =
                                [Vector{NTuple{2, Float64}}[] for _ in outlines])
    np = length(outlines)
    (length(axes) == np && length(edge_types) == np && length(holes) == np) || throw(ArgumentError(
        "strip_line_moments: $np outlines, $(length(axes)) axes, $(length(edge_types)) edge type " *
        "lists and $(length(holes)) hole lists; give one of each per panel."))
    for p in 1:np
        m = length(outlines[p])
        m >= 3 || throw(ArgumentError("strip_line_moments: panel $p has $m vertices; a panel needs at least 3."))
        length(edge_types[p]) == m || throw(ArgumentError(
            "strip_line_moments: panel $p has $m edges but $(length(edge_types[p])) edge types."))
        for (i, e) in enumerate(edge_types[p])
            (e === :continuous || e === :discontinuous || e === :free) || throw(ArgumentError(
                "strip_line_moments: panel $p edge $i has edge type :$e; expected :continuous, :discontinuous or :free."))
        end
        length(axes[p]) == 1 || throw(ArgumentError(
            "strip_line_moments: panel $p has $(length(axes[p])) axes; the line solve is one-way " *
            "(a two-axis strip carries a varying share; 0092 MT1, an interim refusal)."))
        a = axes[p][1]
        (all(isfinite, a) && hypot(a[1], a[2]) >= 1e-12) || throw(ArgumentError(
            "strip_line_moments: the axis $a of panel $p is not a finite nonzero direction."))
        lo = (minimum(first, outlines[p]), minimum(last, outlines[p]))
        _check_polygon([(q[1] - lo[1], q[2] - lo[2]) for q in outlines[p]], "strip_line_moments: panel $p")
    end
    out = [[[(0.0, 0.0), (1.0, 0.0)] for _ in outlines[p]] for p in 1:np]
    np == 0 && return out
    ltol = _partition_length_tol(reduce(vcat, outlines), 1e-6)
    # Axis classes: equal up to sign.
    unit(a) = (a[1] / hypot(a[1], a[2]), a[2] / hypot(a[1], a[2]))
    reps = NTuple{2, Float64}[]
    class = zeros(Int, np)
    for p in 1:np
        u = unit(axes[p][1])
        c = findfirst(r -> abs(r[1] * u[2] - r[2] * u[1]) <= 1e-12, reps)
        c === nothing && (push!(reps, u); c = length(reps))
        class[p] = c
    end
    partners = _strip_line_partners(outlines, edge_types, class, ltol)
    for (c, u) in enumerate(reps)
        _strip_line_class!(out, findall(==(c), class), u, outlines, edge_types, holes, partners, ltol)
    end
    return out
end

"""Per panel and edge, the coincident `:continuous` edges `(q, j)` of panels in the same
axis class (`strip_line_moments`'s pairing); throws for a `:continuous` edge any part of
which has none, and for a coincident edge of the same class typed otherwise."""
function _strip_line_partners(outlines, edge_types, class, ltol)
    np = length(outlines)
    partners = [[Tuple{Int, Int}[] for _ in outlines[p]] for p in 1:np]
    edge(p, i) = (outlines[p][i], outlines[p][mod1(i + 1, length(outlines[p]))])
    for p in 1:np, i in eachindex(outlines[p])
        edge_types[p][i] === :continuous || continue
        A, B = edge(p, i)
        d = (B[1] - A[1], B[2] - A[2])
        len = hypot(d...)
        along(X) = ((X[1] - A[1]) * d[1] + (X[2] - A[2]) * d[2]) / len^2
        off(X) = abs((X[1] - A[1]) * d[2] - (X[2] - A[2]) * d[1]) / len
        covered = NTuple{2, Float64}[]
        for q in 1:np, j in eachindex(outlines[q])
            (q == p || class[q] != class[p]) && continue
            C, D = edge(q, j)
            (off(C) <= ltol && off(D) <= ltol) || continue
            a, b = minmax(along(C), along(D))
            lo, hi = max(a, 0.0), min(b, 1.0)
            (hi - lo) * len > ltol || continue
            edge_types[q][j] === :continuous || throw(ArgumentError(
                "strip_line_moments: panel $p edge $i is :continuous but panel $q edge $j, which " *
                "coincides with it, is :$(edge_types[q][j]); a shared edge has one type on both sides."))
            push!(partners[p][i], (q, j))
            push!(covered, (lo, hi))
        end
        sort!(covered)
        reach = 0.0
        for (lo, hi) in covered
            (lo - reach) * len > ltol && break
            reach = max(reach, hi)
        end
        (1.0 - reach) * len <= ltol || throw(ArgumentError(
            "strip_line_moments: panel $p edge $i ($A → $B) is :continuous, but " *
            (isempty(covered) ? "no part of it" : "its part from t = $(round(reach, digits = 6))") *
            " coincides with no edge of a panel with an equal axis (up to sign) in the group; " *
            "a :continuous edge needs its neighbour on every part of its length."))
    end
    return partners
end

"""The stations of the panels `ps` of one axis class (unit axis `u`) into `out`."""
function _strip_line_class!(out, ps, u, outlines, edge_types, holes, partners, ltol)
    n = (-u[2], u[1])
    st(X) = (X[1] * u[1] + X[2] * u[2], X[1] * n[1] + X[2] * n[2])
    segs = [Tuple{NTuple{2, Float64}, NTuple{2, Float64}, Int}[] for _ in outlines]
    for p in ps
        o = outlines[p]
        s = [(st(o[i]), st(o[mod1(i + 1, length(o))]), i) for i in eachindex(o)]
        for h in holes[p], j in eachindex(h)
            push!(s, (st(h[j]), st(h[mod1(j + 1, length(h))]), 0))
        end
        segs[p] = s
    end
    ts = sort!([q[1][2] for p in ps for q in segs[p]])
    bands = ts[[true; diff(ts) .> ltol]]
    ty(p, i) = (id = segs[p][i][3]; id == 0 ? :free : edge_types[p][id])
    pieces = [[Tuple{Vector{Float64}, Vector{Float64}}[] for _ in o] for o in outlines]
    for b in 1:(length(bands) - 1)
        t0, t1 = bands[b], bands[b + 1]
        tm = (t0 + t1) / 2
        # Every stretch of every panel on the line t = tm: (panel, iL, iR).
        S = Tuple{Int, Int, Int}[(p, iL, iR) for p in ps for (iL, iR) in _strip_stretches(segs[p], tm)]
        s_at(p, i, t) = _seg_s_at_t(segs[p][i], t)
        succ = zeros(Int, length(S))
        haspred = falses(length(S))
        for (k, (p, iL, iR)) in enumerate(S)
            ty(p, iR) === :continuous || continue
            e = segs[p][iR][3]
            sR = s_at(p, iR, tm)
            cand = findall(((q, jL, _),) -> q != p && ty(q, jL) === :continuous &&
                                             (q, segs[q][jL][3]) in partners[p][e] &&
                                             abs(s_at(q, jL, tm) - sR) <= ltol, S)
            length(cand) == 1 || throw(ArgumentError(
                "strip_line_moments: panel $p edge $e is :continuous, but on the strip line at " *
                "t = $tm m (across the axis $u) " * (isempty(cand) ? "no panel continues it" :
                "panels $([S[c][1] for c in cand]) all continue it; this is a defect.")))
            succ[k] = cand[1]
            haspred[cand[1]] = true
        end
        for (k, (p, iL, _)) in enumerate(S)
            ty(p, iL) === :continuous && !haspred[k] && throw(ArgumentError(
                "strip_line_moments: panel $p edge $(segs[p][iL][3]) is :continuous, but on the " *
                "strip line at t = $tm m (across the axis $u) no panel continues it."))
        end
        for k0 in eachindex(S)
            haspred[k0] && continue
            chain = [k0]
            while succ[chain[end]] != 0
                push!(chain, succ[chain[end]])
            end
            line = [S[k] for k in chain]
            lengths(τ) = (t = t0 + τ * (t1 - t0);
                          [max(0.0, s_at(p, iR, t) - s_at(p, iL, t)) for (p, iL, iR) in line])
            free_ends = (ty(line[1][1], line[1][2]) === :free, ty(line[end][1], line[end][3]) === :free)
            f(_, τ) = _strip_line_solve(lengths(τ), free_ends)
            peak = maximum(maximum(abs, f(nothing, τ); init = 0.0) for τ in (0.0, 0.25, 0.5, 0.75, 1.0))
            τs, Ms = _refine_profile(f, Vector{Float64}, [(0.0, 1.0, nothing)], 1e-4 * peak, ltol / (t1 - t0))
            for (r, (p, iL, iR)) in enumerate(line), (side, i) in ((1, iL), (2, iR))
                id = segs[p][i][3]
                (id > 0 && edge_types[p][id] === :continuous) || continue
                (_, tP), (_, tQ), _ = segs[p][i]
                αs = [(t0 + τ * (t1 - t0) - tP) / (tQ - tP) for τ in τs]
                ms = [M[2r - 2 + side] for M in Ms]
                if αs[end] < αs[1]
                    reverse!(αs); reverse!(ms)
                end
                push!(pieces[p][id], (αs, ms))
            end
        end
    end
    for p in ps, i in eachindex(outlines[p])
        list = pieces[p][i]
        isempty(list) && continue
        sort!(list; by = x -> x[1][1])
        stations = NTuple{2, Float64}[]
        for (αs, ms) in list, k in eachindex(αs)
            x = (clamp(αs[k], 0.0, 1.0), ms[k])
            isempty(stations) || stations[end] != x || continue
            push!(stations, x)
        end
        len = hypot(outlines[p][mod1(i + 1, length(outlines[p]))][1] - outlines[p][i][1],
                    outlines[p][mod1(i + 1, length(outlines[p]))][2] - outlines[p][i][2])
        (stations[1][1] * len <= ltol && (1 - stations[end][1]) * len <= ltol) || throw(ArgumentError(
            "strip_line_moments: the strip lines reach panel $p edge $i only from t = " *
            "$(stations[1][1]) to $(stations[end][1]); this is a defect."))
        stations[1] = (0.0, stations[1][2])
        stations[end] = (1.0, stations[end][2])
        out[p][i] = stations
    end
    return out
end

"""
    _strip_line_solve(L, free_ends) -> m

The end moments of the strips of one strip line at unit pressure, `m[2k − 1]` at the start
and `m[2k]` at the end of strip `k` (lengths `L`, in order along the line), hogging
positive: the three-moment equation over the supports between two spans (tridiagonal,
Thomas, diagonally dominant), `0` at a `:discontinuous` line end, and `a²/2` at the root of
an end strip that is a cantilever (`free_ends`: the line's first / last end is free), `0`
at its tip. A support between two strips of zero length takes the limit, 0. A line of one
strip free at both ends has no support: zeros (`strip_split` refuses it).
"""
function _strip_line_solve(L::Vector{Float64}, free_ends::NTuple{2, Bool})
    n = length(L)
    m = zeros(2n)
    n == 1 && all(free_ends) && return m
    M = zeros(n + 1)                         # support moments, supports 0..n
    ka, kb = free_ends[1] ? 2 : 1, free_ends[2] ? n - 2 : n - 1
    free_ends[1] && (M[2] = L[1]^2 / 2)
    free_ends[2] && (M[n] = L[n]^2 / 2)
    if free_ends[1] && free_ends[2] && n == 2
        # Two cantilevers on one support: each root its own moment (no span between).
        return [0.0, L[1]^2 / 2, L[2]^2 / 2, 0.0]
    end
    nu = kb - ka + 1
    if nu > 0
        a, b, c, d = zeros(nu), zeros(nu), zeros(nu), zeros(nu)
        for r in 1:nu
            k = ka + r - 1                   # support k: between strips k and k + 1
            L1, L2 = L[k], L[k + 1]
            if L1 + L2 == 0
                b[r] = 1.0                   # the limit: both spans vanish, M → 0
                continue
            end
            a[r], b[r], c[r], d[r] = L1, 2 * (L1 + L2), L2, (L1^3 + L2^3) / 4
        end
        d[1] -= a[1] * M[ka]                 # known neighbours (M index k + 1 is support k)
        d[nu] -= c[nu] * M[kb + 2]
        for r in 2:nu                        # Thomas forward sweep
            w = a[r] / b[r - 1]
            b[r] -= w * c[r - 1]
            d[r] -= w * d[r - 1]
        end
        M[kb + 1] = d[nu] / b[nu]
        for r in (nu - 1):-1:1
            M[ka + r] = (d[r] - c[r] * M[ka + r + 1]) / b[r]
        end
    end
    for k in 1:n
        m[2k - 1], m[2k] = M[k], M[k + 1]
    end
    free_ends[1] && (m[1] = 0.0)
    free_ends[2] && (m[2n] = 0.0)
    return m
end
