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
`:continuous` and on edges along the axis. The `m` are share-equivalent moments, not support
moments: the line solve's support moment `M` times `L/L_eff` of the strip on that side
(below; `= M` wherever the lever cap is inactive), so that `strip_split`'s `L/2 + Δm/L` is the
capped share. Read as a hogging moment (for design or deflection) they are wrong wherever a
strip is capped; the support moments themselves are not returned.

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

Stations: between the projected vertices of every panel joined to it through `:continuous`
edges (its group) the lines' make-up is fixed and each strip length is affine in `t`, so the
moments are smooth there; the stations are the nodes of [`_refine_profile`](@ref) on each such interval (all of a line's moments
at once, `m/L` per strip within `1e-4 ×` the line's sampled peak share: the share
`strip_split` makes of the interpolated moments). Rectangular framing gives constant moments
between vertices, exact. At a vertex the moments can jump (the line's make-up changes):
two stations at one `t`.

Near tips, the chained lever cap (the user's decisions of 23 and 24 Dec 2026): the moments
are the line solve's, but a supported strip's share divides `ΔM` by
`L_eff,r = max(L_r, k·max(L_eff of r's adjacent strips))`, `k = _STRIP_LEVER_K`, over the
strips adjacent to it across its two ends on the line at the same `t` (a cantilever counted,
with `L_eff = L`: cantilevers are not capped; none at a `:discontinuous` end). A neighbour's
capped length stands in for its length, so `L_eff,r = max_j k^|r − j|·L_j` along the line:
a strip vanishing beside another vanishing strip is still capped by the nearest strip of
finite length (the round-3 critic's fan, where `k·L_adj → 0` with `L`). The lists carry
`M·L/L_eff` at both ends of a capped strip (`M` where `L_eff = L`), so `strip_split`'s
`L/2 + (mᵢ − mⱼ)/L` is `L/2 + (Mᵢ − Mⱼ)/L_eff` and each strip still carries `L`; near a tip
the listed `m` vanish with `L`. Without the cap a strip shrinking to a tip beside a longer
one carries `ΔM/L → ∞` (its span holds the neighbour's finite support moment over a lever arm
going to zero) and the uplift diverges like `ln(1/L)`. `L_eff` is continuous in the
geometry; its kinks (two of the `k^|r − j|·L_j` equal and largest) are station breaks that
move with the geometry.

ENGINEERING JUDGMENT (0092 MT1): a deck or one-way slab as prismatic strips of one EI on
rigid, fastened supports; the moments are for full uniform load on every span; the
lever cap's `k = _STRIP_LEVER_K` (0.2: below `r ≈ 0.21`–`0.26` the short span of two
lifts off its far support by more than its own load, so it acts as a lever, not a span; the
0092 piece 1 report, §8.2) and its chaining (each step another factor `k`; report §10).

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
    strip_line_support_moments(spans, EI, loads, ends) -> M

The support moments of one continuous one-way strip on rigid knife-edge supports, per load
case: the three-moment solve of [`strip_line_moments`](@ref), for any uniform load and any
flexural stiffness per span and without its lever cap. These are the hogging support
moments (for design and deflection); `strip_line_moments` returns share-equivalent moments
for one EI, which differ wherever a strip is capped.

- `spans::Vector{Float64}`: the span lengths along the line, in order, m, each finite and
  positive.
- `EI::Vector{<:Real}`: the flexural stiffness of each span, N·m² (per unit strip width,
  N·m²/m), each finite and positive (a dual number's value must be); the strip is prismatic within a span. Only the ratios
  between spans matter (scaling every EI by one factor leaves `M` unchanged), but the
  moments do depend on them: a strip running through cells of different thickness `h`
  carries the ratios of their `EI` (with `h³` for a slab).
- `loads::Matrix{<:Real}`: a load basis, `size(loads) == (length(spans), ncol)`: column `j`
  one load case, `loads[k, j]` the uniform load on span `k` per unit length along the strip,
  N/m (per unit strip width, the pressure in Pa). A live-load pattern (one span loaded,
  alternate spans) is one column; the moments are linear in the loads, so load
  combinations are taken after, on the columns.
- `ends::NTuple{2, Symbol}`: the first and last end of the line. `:discontinuous`: the line
  ends on a knife-edge support (a pinned, simple support: no moment, `M = 0`), so the end
  span is a supported span. `:free`: the line ends at a free tip, so the end span is a
  cantilever (an overhang past the last support, no support at its tip): `M = w·a²/2` at
  its root (the support), `0` at its tip.

Returns `M::Matrix{T}` (`T` the promotion of Float64 and the element types of `EI` and
`loads`), `(length(spans) + 1) × ncol`: row `i` the moment at span end
point `i − 1` (the tip of a cantilever included, 0), hogging positive, N·m (per unit width
N·m/m). Span moments and shears follow by statics on each span:
`M(x) = w·x·(L − x)/2 − M_i·(1 − x/L) − M_{i+1}·x/L` (sagging positive).

For the support between spans `L₁`, `L₂` (flexibilities `f = L/EI`) with far moments `M₀`,
`M₂`: `M₀·f₁ + 2·M₁·(f₁ + f₂) + M₂·f₂ = (w₁L₁²f₁ + w₂L₂²f₂)/4` (Clapeyron). Equal spans and
EI, uniform `w`: `wL²/8` at the middle of two (aisc-scm-14th Table 3-23 case 29, PDF p. 414).

Derivatives: by dual numbers through the generic inputs. `EI` and `loads` may hold dual
numbers (ForwardDiff): the solve runs in their type and the output carries the exact
`∂M/∂EI` (the moments depend on `h` through the EI ratios) and `∂M/∂loads` (linear: the
derivative in a load is also the call with the load's derivative as a column, e.g.
d(self-weight)/dh). `spans` are Float64: no derivative in the geometry.

ENGINEERING JUDGMENT (0092 MT1): a strip prismatic on each span on rigid, bilateral
supports; an end has no rotational restraint (a spandrel's torsional restraint is not
modelled).

Throws an `ArgumentError` naming the span, load column or end for: a span or an EI not
finite and positive, an EI or load count that does not match the spans, a load not
finite, an end condition other than `:discontinuous` or `:free`, and a line with no span
between two supports.
"""
function strip_line_support_moments(spans::Vector{Float64}, EI::Vector{<:Real}, loads::Matrix{<:Real},
                                    ends::NTuple{2, Symbol})
    n = length(spans)
    n >= 1 || throw(ArgumentError("strip_line_support_moments: no spans; a line needs at least one."))
    length(EI) == n || throw(ArgumentError(
        "strip_line_support_moments: $n spans but $(length(EI)) EI values; give one EI per span."))
    size(loads, 1) == n || throw(ArgumentError(
        "strip_line_support_moments: $n spans but $(size(loads, 1)) load rows; give one row per span."))
    for (k, L) in enumerate(spans)
        (isfinite(L) && L > 0) || throw(ArgumentError(
            "strip_line_support_moments: span $k has length $L m; a span needs a finite positive length."))
        (isfinite(EI[k]) && EI[k] > 0) || throw(ArgumentError(
            "strip_line_support_moments: span $k has EI = $(EI[k]) N·m²; EI must be finite and positive."))
    end
    for j in axes(loads, 2), k in 1:n
        isfinite(loads[k, j]) || throw(ArgumentError(
            "strip_line_support_moments: the load on span $k in load column $j is $(loads[k, j]); it must be finite."))
    end
    for (i, e) in enumerate(ends)
        (e === :discontinuous || e === :free) || throw(ArgumentError(
            "strip_line_support_moments: the $(i == 1 ? "first" : "last") end is :$e; " *
            "expected :discontinuous (knife-edge support) or :free (cantilever tip)."))
    end
    free_ends = (ends[1] === :free, ends[2] === :free)
    n - count(free_ends) >= 1 || throw(ArgumentError(           # a cantilever on one knife edge: a mechanism
        "strip_line_support_moments: $n span(s) with ends $ends leave no span between two " *
        "supports; a cantilever needs a supported span beside it."))
    T = promote_type(Float64, eltype(EI), eltype(loads))
    return _strip_line_solve!(zeros(T, n + 1, size(loads, 2)), spans, EI, free_ends, loads)
end

"""
    _STRIP_LEVER_K

The lever factor `k` of the chained near-tip lever cap (user, 23 and 24 Dec 2026): a
supported strip's share divides `ΔM` by `max(L, k·max(L_eff of its adjacent strips))`
([`strip_line_moments`](@ref)). ENGINEERING JUDGMENT: 0.2, from the two-span lever
criterion (0092 piece 1 report §8.2).
"""
const _STRIP_LEVER_K = 0.2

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
and the values equal `end_moments` bit for bit (checked; a mismatch throws). A kink of the
lever cap moves with the geometry and carries its `dt`; at a tie at a single point the
derivative is taken in the seed's direction. The derivative is exact for the stations Asap
applies (as `strip_split_tangent`'s profiles).

Throws an `ArgumentError` for a seed that tears the group (two panels' coincident vertices
seeded differently), for a seed that separates two vertices of one connected group of
panels on one strip line (a band line splits: the derivative is one-sided), and where the
lever cap ties along a finite length (two of the `k^|r − j|·L_j` equal and largest) and
the seed moves the two branches apart (one-sided), naming the panel. Needs ForwardDiff loaded.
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
    group = _strip_line_groups(_strip_line_partners(outlines, edge_types, class, ltol))
    for g in unique(group)                    # band lines split only their own group's lines (B1)
        u = reps[class[findfirst(==(g), group)]]
        nrm = (-u[2], u[1])
        ts = sort!([(P[1] * nrm[1] + P[2] * nrm[2], dP[1] * nrm[1] + dP[2] * nrm[2], (p, k, j))
                    for (p, k, j, P, dP) in pts if group[p] == g]; by = first)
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
    group = _strip_line_groups(partners)
    for g in unique(group)
        ps = findall(==(g), group)
        _strip_line_class!(out, ps, reps[class[ps[1]]], outlines, edge_types, holes, partners, ltol)
    end
    return out
end

"""The connected groups of panels (joined by `:continuous` partners, so of one axis class):
a group id per panel. A group's strip lines and band lines are its own."""
function _strip_line_groups(partners)
    group = collect(eachindex(partners))
    function root(p)
        while group[p] != p
            p = group[p]
        end
        return p
    end
    for p in eachindex(partners), es in partners[p], (q, _) in es
        group[root(p)] = root(q)
    end
    return [root(p) for p in eachindex(partners)]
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

"""The stations of the panels `ps` of one connected group (unit axis `u`) into `out`."""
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
            f(_, τ) = (L = lengths(τ); _strip_lever_cap!(_strip_line_solve(L, free_ends), L, free_ends))
            # Refined on m/L (each strip's moments over its length, ≥ ltol): the share
            # strip_split makes of the interpolated moments, within 1e-4 × its sampled peak.
            scale(_, τ) = (L = lengths(τ); T[max(L[(q + 1) ÷ 2], ltol) for q in 1:(2 * length(L))])
            peak = zero(T)
            for τ in (0.0, 0.25, 0.5, 0.75, 1.0)
                Lτ, Mτ = lengths(τ), f(nothing, τ)
                for r in eachindex(Lτ)
                    peak = max(peak, Lτ[r] / 2 + abs(Mτ[2r - 1] - Mτ[2r]) / max(Lτ[r], ltol))
                end
            end
            for (τa, τb) in _strip_lever_pieces(lengths, free_ends, line)
                τs, Ms = _refine_profile(f, Vector{T}, [(τa, τb, nothing)], 1e-4 * peak, ltol / (t1 - t0), scale)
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
`L_eff` of strip `r` of a line (lengths `L` in order, `free_ends` as `_strip_line_solve`),
the chained lever cap (user, 24 Dec 2026): `L_eff,r = max(L_r, k·max(L_eff of r's adjacent
strips))`, a cantilever keeping `L`. With `k < 1` that is `max_j k^|r − j|·L_j` over the
line (the unique solution: a neighbour's capped length stands in for its length, and a
cantilever, at a line end, is never passed through). Returns `(L_eff, j)` with `j` the
strip it comes from (`r`: `L` itself, uncapped). Chosen on the values (the first of a tie
within `1e-12 ×` the longest, own length first); in a dual run a tie takes the derivative
of the branch with the larger one, the seed's direction, and keeps the value (so the values
stay the Float64 run's bit for bit).
"""
function _strip_lever(L, free_ends, r)
    v = _plain_value
    n = length(L)
    ((r == 1 && free_ends[1]) || (r == n && free_ends[2])) && return (L[r], r)
    tie = 1e-12 * maximum(v, L)
    best = (L[r], r)                  # by value, as the Float64 run (the first of a tie)
    for j in 1:n
        j == r && continue
        c = _STRIP_LEVER_K^abs(r - j) * L[j]
        v(c) - v(best[1]) > tie && (best = (c, j))
    end
    eltype(L) === Float64 && return best
    dir = best                        # a tie's derivative: the seed's direction
    for j in 1:n
        c = j == r ? L[r] : _STRIP_LEVER_K^abs(r - j) * L[j]
        abs(v(c) - v(best[1])) <= tie && _part0(c) > _part0(dir[1]) && (dir = (c, j))
    end
    dir === best && return best
    return (_split_number(_tangent_value(best[1]), _tangent_part(dir[1])), dir[2])
end

"""The line's end moments `m` (`_strip_line_solve`) as the shares use them: `m·L/L_eff` at
both ends of each capped strip (`_strip_lever`), unchanged elsewhere."""
function _strip_lever_cap!(m, L, free_ends)
    for r in eachindex(L)
        Le, j = _strip_lever(L, free_ends, r)
        j == r && continue
        m[2r - 1] *= L[r] / Le
        m[2r] *= L[r] / Le
    end
    return m
end

"""
The pieces `(τa, τb)` of a band (`τ` from 0 to 1 across it) on which every strip of `line`
keeps one branch of its chained lever cap (`_strip_lever`: `max_j k^|r − j|·L_j`). In a band
the lengths are affine in `τ`, so a branch changes only at a root (`f₀/(f₀ − f₁)` from the
band-end values) of `k^|r − i|·L_i − k^|r − j|·L_j`, kept where the tied pair is the largest:
those roots are the cuts (kept against the largest within the root test's absolute tie;
coinciding cuts give empty pieces, skipped), carrying the geometry's derivative
in a dual run (the kink moves). In a dual run a tie along a whole piece whose branches the
seed moves apart throws, naming the panel (the derivative is one-sided there).
"""
function _strip_lever_pieces(lengths, free_ends, line)
    k = _STRIP_LEVER_K
    v = _plain_value
    L0, L1 = lengths(0.0), lengths(1.0)
    T = eltype(L0)
    n = length(L0)
    cantilever(r) = (r == 1 && free_ends[1]) || (r == n && free_ends[2])
    lin(j, τ) = v(L0[j]) + τ * (v(L1[j]) - v(L0[j]))
    tie = 1e-12 * max(maximum(v, L0), maximum(v, L1))       # a tie at a band end is no cut
    cuts = T[]
    for r in 1:n
        cantilever(r) && continue
        top(τ) = maximum(j -> k^abs(r - j) * lin(j, τ), 1:n)
        for i in 1:n, j in (i + 1):n
            ci, cj = k^abs(r - i), k^abs(r - j)
            f0, f1 = ci * L0[i] - cj * L0[j], ci * L1[i] - cj * L1[j]
            (v(f0) < -tie && v(f1) > tie || v(f1) < -tie && v(f0) > tie) || continue
            τc = f0 / (f0 - f1)
            ci * lin(i, v(τc)) >= top(v(τc)) - tie && push!(cuts, τc)   # absolute: lin cancels at a tip
        end
    end
    sort!(cuts; by = v)
    ends = [zero(T); cuts; one(T)]
    pieces = Tuple{T, T}[]
    for i in 1:(length(ends) - 1)
        a, b = ends[i], ends[i + 1]
        v(b) > v(a) || continue
        if T !== Float64
            L = lengths((v(a) + v(b)) / 2)
            tiem = 1e-12 * maximum(v, L)
            for r in 1:n
                cantilever(r) && continue
                Le, w = _strip_lever(L, free_ends, r)
                for j in 1:n
                    j == w && continue
                    c = j == r ? L[r] : k^abs(r - j) * L[j]
                    abs(v(c) - v(Le)) <= tiem && _part0(c) != _part0(Le) && throw(ArgumentError(
                        "strip_line_moments_tangent: on panel $(line[r][1]) a strip's lever cap " *
                        "(max(L, $k × its adjacent strips' capped lengths)) ties along τ ∈ " *
                        "($(v(a)), $(v(b))) of a band and the seed moves the branches apart; the " *
                        "derivative is one-sided there."))
                end
            end
        end
        push!(pieces, (a, b))
    end
    return pieces
end

"""
    _strip_line_solve(L, free_ends) -> m

The end moments of the strips of one strip line at unit pressure, `m[2k − 1]` at the start
and `m[2k]` at the end of strip `k` (lengths `L`, in order along the line), hogging
positive: the three-moment solve of [`_strip_line_solve!`](@ref) under unit load on every
strip. A line of one strip free at both ends has no support: zeros (`strip_split` refuses
it); two cantilevers on one support each take their own root moment. Both have no span
between two supports, so their end moments have no one-moment-per-point form: they are
returned here, not by `_strip_line_solve!` (which refuses them).
"""
function _strip_line_solve(L::Vector{T}, free_ends::NTuple{2, Bool}) where {T}
    n = length(L)
    m = zeros(T, 2n)
    n == 1 && all(free_ends) && return m
    if free_ends[1] && free_ends[2] && n == 2
        # Two cantilevers on one support: each root its own moment (no span between).
        return T[0.0, L[1]^2 / 2, L[2]^2 / 2, 0.0]
    end
    M = zeros(T, n + 1, 1)
    _strip_line_solve!(M, L, nothing, free_ends, nothing)
    for k in 1:n
        m[2k - 1], m[2k] = M[k, 1], M[k + 1, 1]
    end
    free_ends[1] && (m[1] = zero(T))
    free_ends[2] && (m[2n] = zero(T))
    return m
end

"""
    _strip_line_solve!(M, L, EI, free_ends, W) -> M

The support moments of one strip line (lengths `L`, in order), hogging positive, into the
zeroed `M` (`(n + 1) × ncol`, row `i` the span end point `i − 1`), one column per load
column of `W` (`n × ncol`, the uniform load on each strip; `nothing`: unit load, one
column). `EI` per strip (`nothing`: one EI, which cancels). The three-moment equation of a
strip prismatic on each span on rigid supports over the supports between two spans, with
`f = L/EI`: `M₀·f₁ + 2·M₁·(f₁ + f₂) + M₂·f₂ = (w₁L₁²f₁ + w₂L₂²f₂)/4`
(tridiagonal, diagonally dominant, Thomas: swept once, each column solved in place), `0`
at a `:discontinuous` line end, `w·a²/2` at the root of an end strip that is a cantilever
(`free_ends`: the line's first / last end is free), `0` at its tip. A support between two
strips of zero length takes the limit, 0. Throws an `ArgumentError` for a line free at
both ends with no span between two supports (one strip, or two cantilevers on one
support): `M` has one moment per point and cannot hold those lines' end moments
(`_strip_line_solve` returns them itself). With `W = nothing` every operation is the unit-load
solve's, in its order (no factor 1 or EI inserted: `strip_line_moments` stays bitwise).
"""
function _strip_line_solve!(M::AbstractMatrix{T}, L::AbstractVector, EI::Union{Nothing, AbstractVector},
                            free_ends::NTuple{2, Bool}, W::Union{Nothing, AbstractMatrix}) where {T}
    n = length(L)
    (all(free_ends) && n <= 2) && throw(ArgumentError(
        "strip line of $n span(s) free at both ends: no span between two supports; " *
        "a cantilever needs a supported span beside it."))
    ka, kb = free_ends[1] ? 2 : 1, free_ends[2] ? n - 2 : n - 1
    nu = kb - ka + 1
    zrow(k) = L[k] + L[k + 1] == 0           # the limit: both spans vanish, M → 0
    wL2(k, j) = W === nothing ? L[k]^2 / 2 : W[k, j] * L[k]^2 / 2
    wL3(k, j) = (x = W === nothing ? L[k]^3 : W[k, j] * L[k]^3; EI === nothing ? x : x / EI[k])
    f(k) = EI === nothing ? L[k] : L[k] / EI[k]   # flexibility of strip k (L itself for one EI)
    b = zeros(T, max(nu, 0))
    for r in 1:nu                            # row r: support k between strips k and k + 1
        k = ka + r - 1
        b[r] = zrow(k) ? one(T) : 2 * (f(k) + f(k + 1))
    end
    a(r) = (k = ka + r - 1; zrow(k) ? zero(T) : f(k))
    c(r) = (k = ka + r - 1; zrow(k) ? zero(T) : f(k + 1))
    for r in 2:nu                            # Thomas forward sweep of the matrix
        b[r] -= a(r) / b[r - 1] * c(r - 1)
    end
    for j in axes(M, 2)
        free_ends[1] && (M[2, j] = wL2(1, j))
        free_ends[2] && (M[n, j] = wL2(n, j))
        nu > 0 || continue
        for r in 1:nu                        # M index k + 1 is support k
            k = ka + r - 1
            M[k + 1, j] = zrow(k) ? zero(T) : (wL3(k, j) + wL3(k + 1, j)) / 4
        end
        M[ka + 1, j] -= a(1) * M[ka, j]      # known neighbours
        M[kb + 1, j] -= c(nu) * M[kb + 2, j]
        for r in 2:nu                        # forward sweep of the right side
            M[ka + r, j] -= a(r) / b[r - 1] * M[ka + r - 1, j]
        end
        M[kb + 1, j] /= b[nu]
        for r in (nu - 1):-1:1
            M[ka + r, j] = (M[ka + r, j] - c(r) * M[ka + r + 1, j]) / b[r]
        end
    end
    return M
end
