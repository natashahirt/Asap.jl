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

Near tips (the user's decision of 22 Dec 2026): a strip supported at both ends that is
shorter than `_STRIP_TIP_CUTOFF ×` the longest strip of its line (cantilevers counted) takes
the half split: its end moments are zero in its own panel's lists (the line's other strips
keep theirs, from the solve with every strip in it). Without this a strip shrinking to a
tip beside a longer one carries `Δm/L → ∞` (its span clamps the neighbour, whose support
moment stays finite, over a lever arm going to zero) and the uplift across the strips
diverges like `ln(1/L)`. The switch is per strip on length, so a nearly triangular panel
(a short edge, not a point) is caught too. Where the cutoff falls inside a band the
moments jump there (two stations at one `t`), and the jump moves with the geometry.

ENGINEERING JUDGMENT (0092 MT1): a deck or one-way slab as prismatic strips of one EI on
rigid, fastened supports; the moments are for full uniform load on every span; the
cutoff `_STRIP_TIP_CUTOFF` (its value pending the user, register).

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
    return _strip_line_moments(outlines, axes, edge_types, holes)
end

"""
    _STRIP_TIP_CUTOFF

`k` of the near-tip rule (user, 22 Dec 2026): a strip supported at both ends and shorter
than `k ×` the longest strip of its line takes the half split ([`strip_line_moments`](@ref)).
ENGINEERING JUDGMENT; the value is proposed in the 0092 piece 1 report and awaits the user.
"""
const _STRIP_TIP_CUTOFF = 0.2

"""
    strip_line_moments_tangent(end_moments, outlines, doutlines, axes, edge_types;
                               holes, dholes) -> dend_moments

The derivative of [`strip_line_moments`](@ref)`(outlines, axes, edge_types; holes)`
(`end_moments`, as it returned them) when the panels' vertices move by `doutlines` and the
holes' by `dholes` (m per unit of the parameter, one `(dx, dy)` per vertex, as the
outlines): per panel, per edge, `(dt, dm)` per station, in the layout of `end_moments`,
for [`strip_split_tangent`](@ref)'s `dend_moments`.

How: the line solve runs once in dual numbers, every comparison and every refinement
decision taken on the values, so the stations are the same fractions of the same bands
and the values equal `end_moments` bit for bit (checked; a mismatch throws). A cutoff
jump (the near-tip rule) moves with the geometry and carries its `dt`. The derivative is
exact for the stations Asap applies (as `strip_split_tangent`'s profiles).

Throws an `ArgumentError` for a seed that tears the group (two panels' coincident vertices
seeded differently), for a seed that separates two vertices of one axis class on one strip
line (a band line splits: the derivative is one-sided), and where a strip's length ties
the cutoff at a band line or along a band and the seed moves it across (one-sided: the
jump would appear or vanish), naming the panel. Needs ForwardDiff loaded.
"""
function strip_line_moments_tangent(end_moments::Vector{Vector{Vector{NTuple{2, Float64}}}},
                                    outlines::Vector{Vector{NTuple{2, Float64}}},
                                    doutlines::Vector{Vector{NTuple{2, Float64}}},
                                    axes::Vector{Vector{NTuple{2, Float64}}},
                                    edge_types::Vector{Vector{Symbol}};
                                    holes::Vector{Vector{Vector{NTuple{2, Float64}}}} =
                                        [Vector{NTuple{2, Float64}}[] for _ in outlines],
                                    dholes::Vector{Vector{Vector{NTuple{2, Float64}}}} =
                                        [Vector{NTuple{2, Float64}}[] for _ in outlines])
    _require_tangent_backend()
    np = length(outlines)
    (length(doutlines) == np && all(p -> length(doutlines[p]) == length(outlines[p]), 1:np) &&
     length(holes) == np && length(dholes) == np &&
     all(p -> length(dholes[p]) == length(holes[p]) &&
              all(k -> length(dholes[p][k]) == length(holes[p][k]), eachindex(holes[p])), 1:np)) ||
        throw(ArgumentError("strip_line_moments_tangent: doutlines and dholes need one (dx, dy) per " *
                            "vertex, panel by panel and hole by hole, as outlines and holes."))
    pts = [(p, k, j, P, dP) for p in 1:np for (k, (loop, dloop)) in
           enumerate(Iterators.flatten(((zip([outlines[p]], [doutlines[p]])), zip(holes[p], dholes[p]))))
           for (j, (P, dP)) in enumerate(zip(loop, dloop))]
    all(x -> all(isfinite, x[5]), pts) || throw(ArgumentError(
        "strip_line_moments_tangent: doutlines and dholes must be finite."))
    scale = maximum(x -> maximum(abs, x[5]), pts; init = 0.0)
    name((p, k, j)) = k == 1 ? "panel $p vertex $j" : "panel $p hole $(k - 1) vertex $j"
    ltol = _partition_length_tol(reduce(vcat, outlines; init = NTuple{2, Float64}[]), 1e-6)
    near(a, b) = abs(a[1] - b[1]) <= 1e-12 * scale && abs(a[2] - b[2]) <= 1e-12 * scale
    for a in eachindex(pts), b in (a + 1):length(pts)
        (pa, ka, ja, A, dA), (pb, kb, jb, B, dB) = pts[a], pts[b]
        pa != pb && hypot(A[1] - B[1], A[2] - B[2]) <= ltol && !near(dA, dB) && throw(ArgumentError(
            "strip_line_moments_tangent: $(name((pa, ka, ja))) and $(name((pb, kb, jb))) coincide " *
            "but are seeded $dA and $dB; the seed would tear the group apart."))
    end
    reps, class = _strip_line_classes(axes, np)
    for (c, u) in enumerate(reps)
        nrm = (-u[2], u[1])
        ts = sort!([(P[1] * nrm[1] + P[2] * nrm[2], dP[1] * nrm[1] + dP[2] * nrm[2], (p, k, j))
                    for (p, k, j, P, dP) in pts if class[p] == c]; by = first)
        for i in 1:(length(ts) - 1)
            ts[i + 1][1] - ts[i][1] <= ltol && abs(ts[i + 1][2] - ts[i][2]) > 1e-12 * scale && throw(ArgumentError(
                "strip_line_moments_tangent: $(name(ts[i][3])) and $(name(ts[i + 1][3])) lie on one " *
                "strip line across the axis $u and the seed separates them; the band lines change " *
                "along this seed, so the derivative is one-sided."))
        end
    end
    dual(p, d) = (_split_number(p[1], d[1]), _split_number(p[2], d[2]))
    D = typeof(_split_number(0.0, 0.0))
    dem = _strip_line_moments([dual.(o, d) for (o, d) in zip(outlines, doutlines)], axes, edge_types,
                              [Vector{NTuple{2, D}}[dual.(h, dh) for (h, dh) in zip(hs, dhs)]
                               for (hs, dhs) in zip(holes, dholes)])
    val(x) = (_tangent_value(x[1]), _tangent_value(x[2]))
    part(x) = (_tangent_part(x[1]), _tangent_part(x[2]))
    (length(dem) == length(end_moments) &&
     all(p -> length(dem[p]) == length(end_moments[p]) &&
              all(i -> isequal(val.(dem[p][i]), end_moments[p][i]), eachindex(dem[p])), eachindex(dem))) ||
        throw(ArgumentError("strip_line_moments_tangent: end_moments were not built by " *
                            "strip_line_moments from these outlines, axes, edge types and holes " *
                            "(they differ from the dual run's values)."))
    return [[part.(st) for st in dem[p]] for p in eachindex(dem)]
end

"""Axis classes of the panels (axes equal up to sign): the unit representatives and each
panel's class."""
function _strip_line_classes(axes, np)
    unit(a) = (a[1] / hypot(a[1], a[2]), a[2] / hypot(a[1], a[2]))
    reps = NTuple{2, Float64}[]
    class = zeros(Int, np)
    for p in 1:np
        u = unit(axes[p][1])
        c = findfirst(r -> abs(r[1] * u[2] - r[2] * u[1]) <= 1e-12, reps)
        c === nothing && (push!(reps, u); c = length(reps))
        class[p] = c
    end
    return reps, class
end

"""`strip_line_moments` in the coordinate type `T` (Float64, or the dual numbers of
`strip_line_moments_tangent`); validation and every decision on the values."""
function _strip_line_moments(outlines::Vector{Vector{NTuple{2, T}}}, axes, edge_types,
                             holes::Vector{Vector{Vector{NTuple{2, T}}}}) where {T}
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
    end
    plain(loop) = T === Float64 ? loop : [(_plain_value(q[1]), _plain_value(q[2])) for q in loop]
    vout = map(plain, outlines)
    for p in 1:np
        lo = (minimum(first, vout[p]), minimum(last, vout[p]))
        _check_polygon([(q[1] - lo[1], q[2] - lo[2]) for q in vout[p]], "strip_line_moments: panel $p")
    end
    out = [[NTuple{2, T}[(zero(T), zero(T)), (one(T), zero(T))] for _ in outlines[p]] for p in 1:np]
    np == 0 && return out
    ltol = _partition_length_tol(reduce(vcat, vout), 1e-6)
    reps, class = _strip_line_classes(axes, np)
    partners = _strip_line_partners(vout, edge_types, class, ltol)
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
    T = eltype(eltype(eltype(outlines)))
    v = _plain_value
    segs = [Tuple{NTuple{2, T}, NTuple{2, T}, Int}[] for _ in outlines]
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
    pieces = [[Tuple{Vector{T}, Vector{T}}[] for _ in o] for o in outlines]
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
            # τ = 1 is t1 itself: t0 + (t1 − t0) can round past it, out of the band (B2).
            tat(τ) = τ == 1 ? t1 : t0 + τ * (t1 - t0)
            lengths(τ) = (t = tat(τ);
                          [max(zero(T), s_at(p, iR, t) - s_at(p, iL, t)) for (p, iL, iR) in line])
            free_ends = (ty(line[1][1], line[1][2]) === :free, ty(line[end][1], line[end][3]) === :free)
            solve(τ) = _strip_line_solve(lengths(τ), free_ends)
            peak = maximum(maximum(abs, solve(τ); init = zero(T)) for τ in (0.0, 0.25, 0.5, 0.75, 1.0))
            for (τa, τb, short) in _strip_tip_pieces(lengths, free_ends, line, ltol)
                f(_, τ) = (M = solve(τ);
                           for r in eachindex(short)
                               short[r] && (M[2r - 1] = zero(T); M[2r] = zero(T))
                           end; M)
                τs, Ms = _refine_profile(f, Vector{T}, [(τa, τb, nothing)], 1e-4 * peak, ltol / (t1 - t0))
                for (r, (p, iL, iR)) in enumerate(line), (side, i) in ((1, iL), (2, iR))
                    id = segs[p][i][3]
                    (id > 0 && edge_types[p][id] === :continuous) || continue
                    (_, tP), (_, tQ), _ = segs[p][i]
                    αs = [(tat(τ) - tP) / (tQ - tP) for τ in τs]
                    ms = [M[2r - 2 + side] for M in Ms]
                    if αs[end] < αs[1]
                        reverse!(αs); reverse!(ms)
                    end
                    push!(pieces[p][id], (αs, ms))
                end
            end
        end
    end
    for p in ps, i in eachindex(outlines[p])
        list = pieces[p][i]
        isempty(list) && continue
        sort!(list; by = x -> x[1][1])
        stations = NTuple{2, T}[]
        for (αs, ms) in list, k in eachindex(αs)
            x = (clamp(αs[k], zero(T), one(T)), ms[k])
            isempty(stations) || stations[end] != x || continue
            push!(stations, x)
        end
        len = hypot(outlines[p][mod1(i + 1, length(outlines[p]))][1] - outlines[p][i][1],
                    outlines[p][mod1(i + 1, length(outlines[p]))][2] - outlines[p][i][2])
        (v(stations[1][1]) * len <= ltol && (1 - v(stations[end][1])) * len <= ltol) || throw(ArgumentError(
            "strip_line_moments: the strip lines reach panel $p edge $i only from t = " *
            "$(v(stations[1][1])) to $(v(stations[end][1])); this is a defect."))
        stations[1] = (zero(T), stations[1][2])
        stations[end] = (one(T), stations[end][2])
        out[p][i] = stations
    end
    return out
end

"""
The pieces `(τa, τb, short)` of a band (`τ` from 0 to 1 across it) on which the near-tip
rule is fixed for the strips of one `line`: `short[r]` when strip `r` is supported at both
ends and shorter than `_STRIP_TIP_CUTOFF ×` the longest strip of the line. In a band every
strip length is affine in `τ`, so the rule changes only at a root of `L_r − k·L_j`
(`f₀/(f₀ − f₁)` from its band-end values): those roots are the cuts, carrying the
geometry's derivative in a dual run (the jump moves). Cuts between pieces with the same
rule are dropped. In a dual run a tie `L_r = k·max L` at a band end (or along the band)
that the seed moves throws, naming the panel: the jump would enter or leave the band, a
one-sided derivative. A band end where every strip vanishes (a common tip) is exempt: the
moments vanish there with the lengths, so no jump moves.
"""
function _strip_tip_pieces(lengths, free_ends, line, ltol)
    k = _STRIP_TIP_CUTOFF
    v = _plain_value
    L0, L1 = lengths(0.0), lengths(1.0)
    T = eltype(L0)
    n = length(L0)
    supported(r) = !((r == 1 && free_ends[1]) || (r == n && free_ends[2]))
    function rule(τ)
        L = [v(L0[r]) + τ * (v(L1[r]) - v(L0[r])) for r in 1:n]
        Lm = maximum(L)
        return Bool[supported(r) && L[r] < k * Lm for r in 1:n]
    end
    for (τ, L) in ((0.0, L0), (1.0, L1))
        Lm = L[argmax(v.(L))]
        v(Lm) > ltol || continue
        for r in 1:n
            g = L[r] - k * Lm
            supported(r) && abs(v(g)) <= 1e-12 * v(Lm) && _part0(g) != 0 && throw(ArgumentError(
                "strip_line_moments_tangent: on panel $(line[r][1]) a strip's length ties the near-tip " *
                "cutoff ($k × the longest strip of its line) at the band end τ = $τ (t across the " *
                "axis) and the seed moves it across; the derivative is one-sided there."))
        end
    end
    cuts = T[]
    for r in 1:n, j in 1:n
        (r != j && supported(r)) || continue
        f0, f1 = L0[r] - k * L0[j], L1[r] - k * L1[j]
        (v(f0) < 0 < v(f1) || v(f1) < 0 < v(f0)) && push!(cuts, f0 / (f0 - f1))
    end
    sort!(cuts; by = v)
    ends = [zero(T); cuts; one(T)]
    pieces = Tuple{T, T, Vector{Bool}}[]
    for i in 1:(length(ends) - 1)
        a, b = ends[i], ends[i + 1]
        v(b) > v(a) || continue
        c = rule((v(a) + v(b)) / 2)
        if !isempty(pieces) && pieces[end][3] == c
            pieces[end] = (pieces[end][1], b, c)
        else
            push!(pieces, (a, b, c))
        end
    end
    return pieces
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
function _strip_line_solve(L::Vector{T}, free_ends::NTuple{2, Bool}) where {T}
    n = length(L)
    m = zeros(T, 2n)
    n == 1 && all(free_ends) && return m
    M = zeros(T, n + 1)                      # support moments, supports 0..n
    ka, kb = free_ends[1] ? 2 : 1, free_ends[2] ? n - 2 : n - 1
    free_ends[1] && (M[2] = L[1]^2 / 2)
    free_ends[2] && (M[n] = L[n]^2 / 2)
    if free_ends[1] && free_ends[2] && n == 2
        # Two cantilevers on one support: each root its own moment (no span between).
        return T[0.0, L[1]^2 / 2, L[2]^2 / 2, 0.0]
    end
    nu = kb - ka + 1
    if nu > 0
        a, b, c, d = zeros(T, nu), zeros(T, nu), zeros(T, nu), zeros(T, nu)
        for r in 1:nu
            k = ka + r - 1                   # support k: between strips k and k + 1
            L1, L2 = L[k], L[k + 1]
            if L1 + L2 == 0
                b[r] = one(T)                # the limit: both spans vanish, M → 0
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
    free_ends[1] && (m[1] = zero(T))
    free_ends[2] && (m[2n] = zero(T))
    return m
end
