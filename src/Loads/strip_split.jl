# =============================================================================
# Strip split of a cell's slab pressure onto its edge beams (A-47 3b)
# =============================================================================

"""
    TributarySplit

The [`TributaryLoad`](@ref)s of one cell, one per edge beam in the order the beams
were given, built by [`strip_split`](@ref) at its pressure. A new pressure or new
geometry is a new split; do not mutate its loads (`TributaryLoad` is mutable).
"""
struct TributarySplit
    loads::Vector{TributaryLoad}
end

"""
    strip_split(outline, beams, axes, edge_types, pressure) -> TributarySplit

The slab pressure on one cell, split onto the beams along its edges by strips parallel
to one axis (one-way) or two perpendicular axes (two-way, fixity-weighted
Rankine–Grashof).

- `outline::Vector{NTuple{2,Float64}}`: the cell as an ordered loop of `(x, y)` in m
  (either winding, no closing copy of the first vertex); edge `i` runs from vertex
  `i` to vertex `i + 1`.
- `beams::Vector{<:FrameElement}`: `beams[i]` lies on edge `i`, either way round;
  both its ends within the tolerance of the edge's ends. All beam ends at one
  elevation (the cell is horizontal).
- `axes::Vector{NTuple{2,Float64}}`: the strip directions in plan (any nonzero
  length): one axis, or two perpendicular axes (`|cos| ≤ 1e-12` between them; the
  second then enters as the exact perpendicular of the first).
- `edge_types::AbstractVector{Symbol}`: `:continuous` (the slab continues over the
  beam into the next panel: the strip end is fixed) or `:discontinuous` (pinned) per
  edge, in the caller's edge order. With one axis every strip takes share 1 and the
  type does not change the split. `:free` (an opening, no beam) throws until piece 3b-4.
- `pressure::Float64`: Pa, acting in −z.

One axis: each strip runs between two edges and goes half to each (its nearer end):
the one-way partition [`get_tributary_polygons_one_way`](@ref) with equal weights,
turned into loads by the AreaLoad conversion `_pieces_to_tributary_loads`, on the
outline turned counterclockwise (as the AreaLoad boundary is), so the result is
bitwise that of an `AreaLoad` with the same axis and no interior beams.

Two axes: through each point run one strip per axis, the segment of the line along
that axis inside the cell that contains the point, between its two edge crossings.
Its length `L_k` and its end edges' types (coefficient `c_k`, below) give the axis-k
share `c_o·L_o⁴ / (c_k·L_k⁴ + c_o·L_o⁴)` (`o` the other axis), which goes to the
strip's nearer end as in one-way. A stretch of depth `D` along an axis reaching an
edge at angle θ to it loads the edge with `D·|sin θ|` per unit length. Each beam's
width profile (load / pressure, m) is piecewise linear with a node at every kink of
the exact profile, within `1e-4` × its peak (see `_grashof_profile`); for a
rectangle aligned with the axes the shares are constant and the profile is exact.

A beam laid from the edge's end to its start gets the profile in its own direction
(A-26). Interior beams are not taken: the caller splits cells at beams.

Throws an `ArgumentError` naming the edge or beam for: lengths that do not match,
an unknown or `:free` edge type, other than one or two axes, an axis that is not a
finite nonzero direction, two axes that are not perpendicular, a pressure that is
not finite, an outline that is not a simple polygon of nonzero area, an edge shorter
than the tolerance, a beam off its edge, or beam ends at different elevations. The
length tolerance is `1e-6` × the outline's bounding-box diagonal (at least 1 m), as
for `AreaLoad`.
"""
function strip_split(outline::Vector{NTuple{2, Float64}}, beams::Vector{<:FrameElement},
                     axes::Vector{NTuple{2, Float64}}, edge_types::AbstractVector{Symbol},
                     pressure::Float64)
    m = length(outline)
    m >= 3 || throw(ArgumentError("strip_split: the cell outline has $m vertices; a cell needs at least 3."))
    (length(beams) == m && length(edge_types) == m) || throw(ArgumentError(
        "strip_split: the cell has $m edges but $(length(beams)) beams and " *
        "$(length(edge_types)) edge types; give one of each per edge."))
    for (i, e) in enumerate(edge_types)
        e === :free && throw(ArgumentError("strip_split: edge $i is :free; free edges: piece 3b-4."))
        (e === :continuous || e === :discontinuous) || throw(ArgumentError(
            "strip_split: edge $i has edge type :$e; expected :continuous, :discontinuous or :free."))
    end
    na = length(axes)
    (na == 1 || na == 2) || throw(ArgumentError(
        "strip_split: $na axes given; give one (one-way) or two perpendicular axes (two-way)."))
    for axis in axes
        (all(isfinite, axis) && hypot(axis[1], axis[2]) >= 1e-12) || throw(ArgumentError(
            "strip_split: the axis $axis is not a finite nonzero direction."))
    end
    unit(a) = (a[1] / hypot(a[1], a[2]), a[2] / hypot(a[1], a[2]))
    u = unit(axes[1])
    if na == 2
        v = unit(axes[2])
        abs(u[1] * v[1] + u[2] * v[2]) <= 1e-12 || throw(ArgumentError(
            "strip_split: the axes $(axes[1]) and $(axes[2]) are not perpendicular."))
    end
    isfinite(pressure) || throw(ArgumentError("strip_split: the pressure $pressure Pa is not finite."))
    lo = (minimum(first, outline), minimum(last, outline))
    # Validation only: the loop `_check_polygon` returns is discarded on purpose; repeated
    # vertices are refused below by the edge-length check.
    _check_polygon([(p[1] - lo[1], p[2] - lo[2]) for p in outline], "strip_split: the cell outline")
    ltol = _partition_length_tol(outline, 1e-6)
    z0 = beams[1].nodeStart.position[3]
    near(X, Y) = hypot(X[1] - Y[1], X[2] - Y[2]) <= ltol
    for (i, b) in enumerate(beams)
        P, Q = outline[i], outline[mod1(i + 1, m)]
        near(P, Q) && throw(ArgumentError(
            "strip_split: edge $i ($P → $Q) is no longer than the tolerance $ltol m."))
        for z in (b.nodeStart.position[3], b.nodeEnd.position[3])
            abs(z - z0) <= ltol || throw(ArgumentError(
                "strip_split: the cell is not horizontal: beam :$(b.id) (elementID " *
                "$(b.elementID)) on edge $i has an end at z = $z m, beam 1 starts at z = $z0 m."))
        end
        A, B = _beam_ends_xy(b)
        ((near(A, P) && near(B, Q)) || (near(A, Q) && near(B, P))) || throw(ArgumentError(
            "strip_split: beam :$(b.id) (elementID $(b.elementID)) runs $A → $B, which is " *
            "not edge $i ($P → $Q) within $ltol m."))
    end
    # The loop is turned counterclockwise, as the AreaLoad boundary is, so the one-axis
    # result is bitwise the AreaLoad result. Loop edge j is the caller's edge `caller(j)`
    # run backward when the outline is clockwise; edge types follow their edges.
    cw = _polygon_area(outline) < 0
    loop = cw ? reverse(outline) : outline
    caller(j) = cw ? (j < m ? m - j : m) : j
    if na == 1
        # The core matches edges to beams by geometry and returns the loads in `beams` order.
        loads, touched = _pieces_to_tributary_loads([loop], beams, pressure;
                                                    axis = [axes[1][1], axes[1][2]], ltol = ltol)
    else
        types = [edge_types[caller(j)] for j in 1:m]
        loads = Vector{TributaryLoad}(undef, m)
        touched = falses(m)
        total = bound = 0.0
        for j in 1:m
            α, w, tol = _grashof_profile(loop, types, u, j)
            i = caller(j)
            A, _ = _beam_ends_xy(beams[i])
            near(A, loop[j]) || ((α, w) = (reverse!(1.0 .- α), reverse(w)))
            loads[i] = TributaryLoad(beams[i], α, w, pressure)
            touched[i] = any(>(0.0), w)
            Lb = hypot(loop[mod1(j + 1, m)][1] - loop[j][1], loop[mod1(j + 1, m)][2] - loop[j][2])
            total += Lb * _trapezoid(α, w)
            bound += Lb * tol
        end
        # The profiles carry the cell's area to within their interpolation tolerance.
        area = abs(_polygon_area(outline))
        abs(total - area) <= bound + 1e-12 * area || throw(ArgumentError(
            "strip_split: the beam loads sum to $total m² of floor on a cell of $area m²."))
    end
    for (i, t) in enumerate(touched)
        t || throw(ArgumentError("strip_split: beam :$(beams[i].id) (elementID " *
                                 "$(beams[i].elementID)) on edge $i got no load from the split."))
    end
    return TributarySplit(loads)
end

# =============================================================================
# Two axes: fixity-weighted Rankine–Grashof
# =============================================================================
#
# ENGINEERING JUDGMENT (no textbook or code statement of the split was found in the
# corpus). Hand derivation: at a point, the two crossing strips carry w₁ + w₂ = p and
# must have the same mid-span deflection, c₁w₁L₁⁴/EI = c₂w₂L₂⁴/EI, so
#     w₁ = p·c₂L₂⁴ / (c₁L₁⁴ + c₂L₂⁴),   w₂ = p − w₁.
# This takes the slab as equally stiff (same EI) in both directions, which is also
# judgment. Each strip's mid-span coefficient is used (classical Grashof), not the
# deflection at the point. L is the strip's full beam-to-beam length.
#
# Coefficients c (mid-span deflection of a uniformly loaded strip, × wL⁴/EI):
# - pinned–pinned 5/384 and fixed–fixed 1/384: corpus
#   `textbook-mccormac-reinforced-concrete-9e`, McCormac & Brown 9e, Fig. 6.2(a) and
#   6.2(b), PDF p. 177 (printed p. 157).
# - fixed–pinned 1/192 (mid-span), hand calculation: the fixed-end moment of a propped
#   cantilever under UDL is M = wℓ²/8 (equal end rotations, wℓ³/24EI = Mℓ/3EI);
#   superposing Fig. 6.2(a) with Fig. 6.2(g) (end moment on a simple beam, mid-span
#   deflection Mℓ²/16EI; PDF p. 178) gives 5/384 − (1/8)(1/16) = 2/384 = 1/192.
#   Fig. 6.2(g) prints Mℓ³/16EI, a typo (dimensionally wrong): the same superposition
#   at both ends with M = wℓ²/12 gives back Fig. 6.2(b)'s 1/384 only with ℓ². 1/185 is
#   the maximum (not mid-span) deflection of a propped cantilever and is not used.
# A strip end is fixed where the slab is continuous over that beam into the next panel
# (`:continuous`) and pinned at a discontinuous edge (beam torsional stiffness ignored).
_grashof_c(a::Symbol, b::Symbol) = a !== b ? 1 / 192 : a === :continuous ? 1 / 384 : 5 / 384

"""`∫ dx / (1 + x⁴)` from `x0` to `x1` (both ≥ 0), from the antiderivative
`ln((x² + √2x + 1)/(x² − √2x + 1))/(4√2) + (atan(√2x + 1) + atan(√2x − 1))/(2√2)`, written
as differences (`log1p`, two-argument `atan`) so it keeps its relative accuracy as
`x1 → x0`."""
function _quartic_integral(x0::Float64, x1::Float64)
    r = sqrt(2.0)
    d = x1 - x0
    lg = log1p(d * (x1 + x0 + r) / (x0 * (x0 + r) + 1)) - log1p(d * (x1 + x0 - r) / (x0 * (x0 - r) + 1))
    at = atan(r * d, 1 + (r * x1 + 1) * (r * x0 + 1)) + atan(r * d, 1 + (r * x1 - 1) * (r * x0 - 1))
    return lg / (4r) + at / (2r)
end

"""`∫ c_o·L_o⁴ / (c_k·L_k⁴ + c_o·L_o⁴) da` over a stretch of length `Δa` along axis k
(the axis-k share), where the crossing strips' length `L_o` runs linearly from `Lo0`
to `Lo1`. With `L_o = κx`, `κ = L_k·(c_k/c_o)^¼`, the integrand is `1 − 1/(1 + x⁴)`."""
function _grashof_width(Δa, Lk, ck, Lo0, Lo1, co)
    iszero(Δa) && return 0.0                    # no stretch (at a vertex L_k may be 0 too)
    κ = Lk * (ck / co)^0.25
    x0, x1 = Lo0 / κ, Lo1 / κ
    x0 == x1 && return Δa * (co * Lo0^4 / (ck * Lk^4 + co * Lo0^4))
    return Δa - Δa / (x1 - x0) * _quartic_integral(x0, x1)
end

# A piece of one axis on an edge (`_grashof_profile`): its stretch (iL, iR), whether the
# edge is its left end, c_k, the other axis's band lines inside the half-stretch, and per
# part of the half-stretch the crossing stretch (jL, jR) and c_o.
const _GrashofPiece = @NamedTuple{iL::Int, iR::Int, left::Bool, ck::Float64, cuts::Vector{Float64},
                                  jL::Vector{Int}, jR::Vector{Int}, co::Vector{Float64}}

"""
    _grashof_profile(loop, types, u, e) -> (α, w, tol)

The two-axis width profile (m) on edge `e` of the counterclockwise `loop`, at positions
`α` along the edge (0 at `loop[e]`), and its interpolation tolerance `tol` (m).

Frame 1 is `(s, t) = (X·u, X·v)`, frame 2 its swap (`v` ⟂ `u`), so frame 2's band lines
(its `t` values at the vertices) are frame 1's vertex `s` values and the reverse. On edge
`e`, axis k's profile breaks at its own band lines and where the edge end or the
midline of the stretch it receives crosses a band line of the other axis. Between
breaks the stretch, its receiving end, `L_k` (affine in `t`) and, on each part of the
half-stretch between the other axis's band lines, the crossing stretch and its `L_o`
(affine in `a`) are fixed, so the width is the closed form `_grashof_width`, smooth.

Nodes: every break of both axes (both one-sided values where they differ), then
bisection until the profile is within `tol/2` of the closed form at the quarter, mid and
three-quarter points of every segment, `tol = 1e-4 × peak`, the peak being the largest
value seen before refining (at most the true peak). This is a sampled check against the
closed form, not a proven bound between the checked points. The half margin covers
the variation of w″ along a segment: accepting at `tol` itself left up to 1.08 × tol
between the checked points on random cells, accepting at `tol/2` at most 0.54 × tol
(374 random concave and convex cells, dense comparison with the independent reference
of the tests).
"""
function _grashof_profile(loop::Vector{NTuple{2, Float64}}, types::Vector{Symbol},
                          u::NTuple{2, Float64}, e::Int)
    m = length(loop)
    v = (-u[2], u[1])
    st1 = [(p[1] * u[1] + p[2] * u[2], p[1] * v[1] + p[2] * v[2]) for p in loop]
    sts = (st1, [(q[2], q[1]) for q in st1])
    segs = ntuple(k -> [(sts[k][i], sts[k][mod1(i + 1, m)], i) for i in 1:m], 2)
    # Band lines closer than 1e-9 m are one line: rounding can put two vertex lines of an
    # axis-aligned edge ~1e-16 apart, and the sliver between them has no strip in it.
    bands = ntuple(k -> (b = sort!(unique!([q[2] for q in sts[k]])); b[[true; diff(b) .> 1e-9]]), 2)
    s_at(k, i, t) = _seg_s_at_t(segs[k][i], t)
    function ends(k, P::_GrashofPiece, t)
        sL, sR = s_at(k, P.iL, t), s_at(k, P.iR, t)
        mid = (sL + sR) / 2
        return sL, sR, P.left ? (sL, mid) : (mid, sR)
    end
    function width(k, P::_GrashofPiece, t)
        o = 3 - k
        sL, sR, (a0, hi) = ends(k, P, t)
        W = 0.0
        for j in eachindex(P.co)
            a1 = j < length(P.co) ? clamp(P.cuts[j], a0, hi) : hi
            Lo(a) = s_at(o, P.jR[j], a) - s_at(o, P.jL[j], a)
            # ≥ 0 exactly; at a vertex, where the stretch shrinks to nothing, rounding can
            # give −1 ulp (as in one-way, `max.(ws, 0.0)`).
            W += max(0.0, _grashof_width(a1 - a0, sR - sL, P.ck, Lo(a0), Lo(a1), P.co[j]))
            a0 = a1
        end
        return W
    end
    found(e) = throw(ArgumentError("strip_split: no strip reaches edge $e of the cell; this is a defect."))
    # Pieces per axis on the edge: (α0, α1, piece), and |sin θ| of the edge to the axis.
    pieces = ntuple(_ -> Tuple{Float64, Float64, _GrashofPiece}[], 2)
    sinθ = zeros(2)
    for k in 1:2
        o = 3 - k
        (sP, tP), (sQ, tQ) = sts[k][e], sts[k][mod1(e + 1, m)]
        abs(tQ - tP) < 1e-12 && continue                     # the edge runs along axis k
        sinθ[k] = abs(tQ - tP) / hypot(sQ - sP, tQ - tP)
        tlo, thi = minmax(tP, tQ)
        # Band lines and crossings within 1e-9 m of a band end or a half-stretch end are
        # not breaks (as in one-way): rounding would make slivers with no strip in them.
        tb = [tlo; filter(t -> tlo + 1e-9 < t < thi - 1e-9, bands[k]); thi]
        for b in 1:(length(tb) - 1)
            t0, t1 = tb[b], tb[b + 1]
            tm = (t0 + t1) / 2
            stretches = _strip_stretches(segs[k], tm)
            st = findfirst(((iL, iR),) -> segs[k][iL][3] == e || segs[k][iR][3] == e, stretches)
            st === nothing && found(e)
            iL, iR = stretches[st]
            left = segs[k][iL][3] == e
            ck = _grashof_c(types[segs[k][iL][3]], types[segs[k][iR][3]])
            proto = _GrashofPiece((iL, iR, left, ck, Float64[], Int[], Int[], Float64[]))
            # Where the half-stretch's ends cross the other axis's band lines.
            tc = [t0, t1]
            for f in 1:2
                f0, f1 = ends(k, proto, t0)[3][f], ends(k, proto, t1)[3][f]
                for c in bands[o]
                    min(f0, f1) < c < max(f0, f1) || continue
                    t = t0 + (c - f0) / (f1 - f0) * (t1 - t0)
                    t0 + 1e-9 < t < t1 - 1e-9 && push!(tc, t)
                end
            end
            sort!(unique!(tc))
            for q in 1:(length(tc) - 1)
                ta, tz = tc[q], tc[q + 1]
                tz > ta || continue
                tq = (ta + tz) / 2
                _, _, (lo, hi) = ends(k, proto, tq)
                cuts = filter(c -> lo + 1e-9 < c < hi - 1e-9, bands[o])
                as = [lo; cuts; hi]
                jL, jR, co = Int[], Int[], Float64[]
                for r in 1:(length(as) - 1)
                    am = (as[r] + as[r + 1]) / 2
                    crossing = _strip_stretches(segs[o], am)
                    x = findfirst(((a, b),) -> s_at(o, a, am) <= tq <= s_at(o, b, am), crossing)
                    x === nothing && found(e)
                    a, b = crossing[x]
                    push!(jL, a); push!(jR, b)
                    push!(co, _grashof_c(types[segs[o][a][3]], types[segs[o][b][3]]))
                end
                α0, α1 = minmax((ta - tP) / (tQ - tP), (tz - tP) / (tQ - tP))
                push!(pieces[k], (clamp(α0, 0.0, 1.0), clamp(α1, 0.0, 1.0),
                                  _GrashofPiece((iL, iR, left, ck, cuts, jL, jR, co))))
            end
        end
    end
    # Elementary intervals: between consecutive breaks of both axes.
    br = sort!(unique!([0.0; 1.0; [x for k in 1:2 for (a, b, _) in pieces[k] for x in (a, b)]]))
    tk(k, α) = (P = sts[k][e]; Q = sts[k][mod1(e + 1, m)]; P[2] + α * (Q[2] - P[2]))
    function on(k, αm)
        x = findfirst(((a, b, _),) -> a <= αm <= b, pieces[k])
        x === nothing && found(e)
        return pieces[k][x][3]
    end
    ivs = Tuple{Float64, Float64, NTuple{2, Union{Nothing, _GrashofPiece}}}[]
    for q in 1:(length(br) - 1)
        a, b = br[q], br[q + 1]
        b > a || continue
        αm = (a + b) / 2
        push!(ivs, (a, b, (sinθ[1] > 0 ? on(1, αm) : nothing, sinθ[2] > 0 ? on(2, αm) : nothing)))
    end
    f(Ps, α) = sum(sinθ[k] * width(k, Ps[k], tk(k, α)) for k in 1:2 if Ps[k] !== nothing; init = 0.0)
    peak = maximum(f(Ps, a + r * (b - a)) for (a, b, Ps) in ivs for r in (0.0, 0.25, 0.5, 0.75, 1.0))
    tol = 1e-4 * peak
    α, w = Float64[], Float64[]
    function refine!(Ps, a, fa, b, fb, depth)
        q1, q2, q3 = f(Ps, a + (b - a) / 4), f(Ps, (a + b) / 2), f(Ps, a + 3(b - a) / 4)
        err = max(abs(q1 - (3fa + fb) / 4), abs(q2 - (fa + fb) / 2), abs(q3 - (fa + 3fb) / 4))
        if err > tol / 2
            depth < 40 || throw(ArgumentError(
                "strip_split: the profile on edge $e did not reach 1e-4 of its peak in 40 bisections."))
            mid = (a + b) / 2
            refine!(Ps, a, fa, mid, q2, depth + 1)
            refine!(Ps, mid, q2, b, fb, depth + 1)
        else
            push!(α, b); push!(w, fb)
        end
    end
    for (a, b, Ps) in ivs
        fa = f(Ps, a)
        (isempty(α) || α[end] != a || w[end] != fa) && (push!(α, a); push!(w, fa))
        refine!(Ps, a, fa, b, f(Ps, b), 0)
    end
    return α, w, tol
end
