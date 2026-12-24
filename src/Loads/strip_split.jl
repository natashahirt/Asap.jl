# =============================================================================
# Strip split of a cell's slab pressure onto its edge beams (A-47 3b)
# =============================================================================

"""
    TributarySplit

The [`TributaryLoad`](@ref)s of one cell, one per edge beam in edge order (a `:free`
edge has no beam and no load), and the `node_loads` of its unsupported zones (a
[`NodeForce`](@ref) and a [`NodeMoment`](@ref) per zone, at its beam-end node; empty for
most cells), built by [`strip_split`](@ref) at its pressure. The cell's load is both:
model loads and basis column `AbstractLoad[split.loads; split.node_loads]`. A new
pressure or new geometry is a new split; do not mutate its loads (they are mutable).
The node loads have id `:tributary_zone`; a pressure derivative seeds them with the beam
loads ([`pressure_seed`](@ref)).
"""
struct TributarySplit
    loads::Vector{TributaryLoad}
    node_loads::Vector{NodeLoad}
end

"""
    pressure_seed(split::TributarySplit, dp) -> Vector{Pair}

The `loads` entries of a [`ParameterSeed`](@ref) for a change `dp` (Pa, a plain number)
of the cell's slab pressure: `dp` on each beam `TributaryLoad` and `value · dp / p` on
each node load (`p` the split's pressure). Every load of the split is linear in `p`, so
this is the exact derivative of the whole cell load. The sensitivity throws when a seeded
`TributaryLoad` leaves a `:tributary_zone` node load at one of its beam's ends unseeded.
"""
function pressure_seed(split::TributarySplit, dp::Real)
    seeds = Pair{AbstractLoad, Any}[l => dp for l in split.loads]
    isempty(split.node_loads) && return seeds
    p = split.loads[1].pressure
    p == 0 && throw(ArgumentError("pressure_seed: the split's pressure is zero, so its node " *
                                  "loads give no derivative per pressure; build it at a nonzero pressure."))
    for l in split.node_loads
        push!(seeds, l => l.value .* (dp / p))
    end
    return seeds
end

"""
    strip_split_tangent(split, outline, doutline, beams, axes, edge_types;
                        holes = [], dholes = [], nodes = (), end_moments = nothing,
                        dend_moments = nothing, envelope = false) -> Vector{Pair{AbstractLoad, Any}}

The `loads` entries of a [`ParameterSeed`](@ref) for one direction of the cell's geometry
(A-9 G5c): the derivative of `split`, built by `strip_split(outline, beams, axes,
edge_types, p; holes)`, when the outline's vertices move by `doutline` (d(vertex)/dp, m
per unit of the parameter, one `(dx, dy)` per vertex) and the holes' by `dholes` (one
loop per hole, likewise).

- each beam load `l => (; positions, widths, moment_positions, moments)`: the derivative
  of its profile (`positions` normalised, `widths` m, `moment_positions` normalised,
  `moments` m² per Pa, each of the load's own length; no pressure key: the pressure is
  held);
- each unsupported-zone node load `l => dvalue` (N or N·m, a 3-vector).

The beams are not moved here: the caller seeds their nodes in the same `ParameterSeed`
(`nodes`), and passes those node seeds here too (`node => (dx, dy, dz)`, a node not listed
is held). A beam-end node sits on an outline vertex, so its plan seed must be that
vertex's `doutline`; otherwise the seed would move the vertex off its beam's end. This is
checked for both ends of every beam, componentwise to `1e-12 ×` the largest seed
component, and an `ArgumentError` names the edge, the beam and the vertex. The node
seeds also move the zone loads' moment arms (`c − x_node`). `dz` is not used (the cell is
horizontal; the split is in plan).

How: the split's own computation ([`_strip_split`](@ref)) runs once in dual numbers
carrying `doutline`, with every comparison and every accept/refine decision of the
profile bisection taken on the values. Its nodes are therefore the same nodes as
`split`'s, their positions and values moving with the geometry, and its values equal
`split`'s bit for bit; this is checked, and a split not built from these arguments throws.

Exactness. For a rectangle along the axes (one or two axes) the profile is exact, so this
is the exact derivative of the true load. Elsewhere it is the exact derivative of the
profile Asap applies, which is within `1e-4` of its peak of the true load (the profile's
own tolerance, [`strip_split`](@ref)); the derivative of that interpolation error is not
bounded by the same number, though in the tests it stays at that order. The edge types
and the split's topology (which edges each strip reaches, the band lines, which zone node
is nearest) are held. A seed that separates two vertices lying on one strip line across an
axis (within the split's length tolerance, its band-line merge, [`strip_split`](@ref)),
such as one that turns an edge along an axis or moves one grid node of an orthogonal grid, changes that topology: the derivative is one-sided there, and this
throws an `ArgumentError` naming the vertices (and the edge).

End moments (0092 MT1): `end_moments` and `envelope` as `split` was built with them, and
`dend_moments` their derivative in the same layout, `(dt, dm)` per station
([`strip_line_moments_tangent`](@ref) gives them for a geometry seed). `nothing` holds the
moments, which is allowed only when the seed moves no geometry (`doutline`, `dholes` and
the node seeds all zero); a geometry seed with `end_moments` and no `dend_moments` throws.
The crossings of the envelope state move with the geometry and the moments and are
carried. Where the half and corrected shares tie at a point (a break of the profile) the
envelope takes each side's branch from the sign of `Δm` inside that side: this is the
derivative in the seed's direction, exact, since a crossing that leaves the point bounds
a sliver whose area is second order in the seed. Where they tie along a stretch (a finite
length) and the seed moves them apart, the derivative is one-sided and this throws,
naming the cell. A tie the seed keeps passes.

Needs ForwardDiff loaded (the dual numbers of `AsapForwardDiffExt`).
"""
function strip_split_tangent(split::TributarySplit, outline::Vector{NTuple{2, Float64}},
                             doutline::Vector{NTuple{2, Float64}},
                             beams::AbstractVector{<:Union{Nothing, FrameElement}},
                             axes::Vector{NTuple{2, Float64}}, edge_types::AbstractVector{Symbol};
                             holes::Vector{Vector{NTuple{2, Float64}}} = Vector{NTuple{2, Float64}}[],
                             dholes::Vector{Vector{NTuple{2, Float64}}} = Vector{NTuple{2, Float64}}[],
                             nodes = (),
                             end_moments::Union{Nothing, Vector{Vector{NTuple{2, Float64}}}} = nothing,
                             dend_moments::Union{Nothing, Vector{Vector{NTuple{2, Float64}}}} = nothing,
                             envelope::Bool = false)
    _require_tangent_backend()
    m = length(outline)
    length(doutline) == m || throw(ArgumentError(
        "strip_split_tangent: the outline has $m vertices but doutline has $(length(doutline))."))
    (length(dholes) == length(holes) && all(k -> length(dholes[k]) == length(holes[k]), eachindex(holes))) ||
        throw(ArgumentError("strip_split_tangent: dholes must have one (dx, dy) per hole vertex, " *
                            "hole by hole, as holes."))
    all(d -> all(isfinite, d), Iterators.flatten((doutline, Iterators.flatten(dholes)))) ||
        throw(ArgumentError("strip_split_tangent: doutline and dholes must be finite."))
    length(beams) == m || throw(ArgumentError(
        "strip_split_tangent: the cell has $m edges but $(length(beams)) beams."))
    # Plan seed of each beam-end node (zero when not listed), checked against its vertex.
    seeded = collect(nodes)
    function dnode(n)
        k = findfirst(pr -> pr.first === n, seeded)
        k === nothing && return (0.0, 0.0)
        v = seeded[k].second
        length(v) == 3 || throw(ArgumentError(
            "strip_split_tangent: a node seed needs 3 components (dx, dy, dz); got $(length(v))."))
        return (Float64(v[1]), Float64(v[2]))
    end
    scale = maximum(abs, Iterators.flatten(doutline); init = 0.0)
    for b in beams, n in (b === nothing ? () : (b.nodeStart, b.nodeEnd))
        scale = max(scale, maximum(abs, dnode(n)))
    end
    ltol = _partition_length_tol(outline, 1e-6)
    for i in 1:m
        b = beams[i]
        b === nothing && continue
        A, _ = _beam_ends_xy(b)
        P = outline[i]
        forward = hypot(A[1] - P[1], A[2] - P[2]) <= ltol
        for (n, v) in ((b.nodeStart, forward ? i : mod1(i + 1, m)), (b.nodeEnd, forward ? mod1(i + 1, m) : i))
            dn, dv = dnode(n), doutline[v]
            (abs(dn[1] - dv[1]) <= 1e-12 * scale && abs(dn[2] - dv[2]) <= 1e-12 * scale) ||
                throw(ArgumentError("strip_split_tangent: edge $i: beam :$(b.id) (elementID " *
                    "$(b.elementID)) has its end node at vertex $v seeded by $dn in plan, but " *
                    "doutline moves that vertex by $dv; the seed would move the vertex off its " *
                    "beam's end. Seed the beam's nodes and the outline together."))
        end
    end
    # Topology held: every value tie that sets the split's topology is a tie of two vertex
    # coordinates across a strip axis (a band line, a one-way strip boundary, an edge
    # along the axis, a stretch shrinking to nothing at a vertex). Ties are taken within
    # `ltol`, the widest merge the split makes (band lines, A-47 3b-6); a seed that separates tied
    # vertices (turns an edge off the axis, splits a band line) changes the topology, and
    # the split's derivative is one-sided there.
    # Vertices as (loop, index): loop 0 the outline, k ≥ 1 hole k.
    pts = [(0, j, outline[j], doutline[j]) for j in 1:m]
    for (k, h) in enumerate(holes), j in eachindex(h)
        push!(pts, (k, j, h[j], dholes[k][j]))
    end
    scale = max(scale, maximum(abs, Iterators.flatten(Iterators.flatten(dholes)); init = 0.0))
    name(k, j) = k == 0 ? "vertex $j of the outline" : "vertex $j of hole $k"
    for a in axes
        nrm = (-a[2], a[1]) ./ hypot(a[1], a[2])
        ts = sort!([(P[1] * nrm[1] + P[2] * nrm[2], dP[1] * nrm[1] + dP[2] * nrm[2], k, j) for (k, j, P, dP) in pts];
                   by = first)
        for p in eachindex(ts)
            q = p + 1
            q <= length(ts) && ts[q][1] - ts[p][1] <= ltol || continue     # sorted: neighbours suffice
            (_, dt1, k1, j1), (_, dt2, k2, j2) = ts[p], ts[q]
            abs(dt2 - dt1) <= 1e-12 * scale && continue
            n = k1 == 0 ? m : length(holes[k1])
            e = k1 != k2 ? 0 : mod1(j1 + 1, n) == j2 ? j1 : mod1(j2 + 1, n) == j1 ? j2 : 0
            throw(ArgumentError("strip_split_tangent: $(name(k1, j1)) and $(name(k2, j2)) lie on one " *
                "strip line across axis $a" * (e == 0 ? "" : " (edge $e" * (k1 == 0 ? "" : " of hole $k1") *
                " runs along the axis)") * " and the seed separates them; the split's topology changes " *
                "along this seed (an edge turns off the axis or a band line splits), so its derivative is one-sided."))
        end
    end
    end_moments !== nothing && dend_moments === nothing && scale > 0 && throw(ArgumentError(
        "strip_split_tangent: the seed moves the geometry but dend_moments is not given; the " *
        "end moments move with the geometry (strip_line_moments_tangent gives their " *
        "derivative). Pass zeros to hold them on purpose."))
    D = typeof(_split_number(0.0, 0.0))
    dual(p, d) = (_split_number(p[1], d[1]), _split_number(p[2], d[2]))
    dems = nothing
    if end_moments !== nothing
        dend = dend_moments === nothing ? [fill((0.0, 0.0), length(st)) for st in end_moments] : dend_moments
        (length(dend) == length(end_moments) && all(k -> length(dend[k]) == length(end_moments[k]), eachindex(end_moments))) ||
            throw(ArgumentError("strip_split_tangent: dend_moments must have one (dt, dm) per station, " *
                                "edge by edge, as end_moments."))
        all(d -> all(isfinite, d), Iterators.flatten(dend)) ||
            throw(ArgumentError("strip_split_tangent: dend_moments must be finite."))
        dems = [dual.(st, dst) for (st, dst) in zip(end_moments, dend)]
    else
        dend_moments === nothing || throw(ArgumentError(
            "strip_split_tangent: dend_moments given without end_moments."))
    end
    profiles = Tuple{FrameElement, Vector{D}, Vector{D}, Vector{D}, Vector{NTuple{3, D}}}[]
    zones = Tuple{Node, Vector{D}, Vector{D}}[]
    _strip_split(dual.(outline, doutline), beams, axes, edge_types, split.loads[1].pressure,
                 Vector{NTuple{2, D}}[dual.(h, dh) for (h, dh) in zip(holes, dholes)],
                 n -> dual((n.position[1], n.position[2]), dnode(n)),
                 (i, α, w, μ, M) -> push!(profiles, (beams[i], α, w, μ, M)), (n, F, C) -> push!(zones, (n, F, C));
                 end_moments = dems, envelope)
    # The dual run's values are `split`'s, bit for bit.
    val(x::AbstractVector) = Float64[_tangent_value(y) for y in x]
    val(x::Tuple) = map(_tangent_value, x)
    part(x::AbstractVector) = Float64[_tangent_part(y) for y in x]
    part(x::Tuple) = map(_tangent_part, x)
    mismatch() = throw(ArgumentError("strip_split_tangent: the split was not built by " *
        "strip_split from this outline, these beams, axes, edge types, holes and end moments (its loads " *
        "differ from the dual run's values)."))
    (length(profiles) == length(split.loads) && 2 * length(zones) == length(split.node_loads)) || mismatch()
    seeds = Pair{AbstractLoad, Any}[]
    for (l, (b, α, w, μ, M)) in zip(split.loads, profiles)
        (l.element === b && isequal(l.positions, val(α)) && isequal(l.widths, val(w)) &&
         isequal(l.moment_positions, val(μ)) && isequal(l.moments, map(val, M))) || mismatch()
        push!(seeds, l => (; positions = part(α), widths = part(w), moment_positions = part(μ),
                           moments = NTuple{3, Float64}[part(c) for c in M]))
    end
    for (k, (n, F, C)) in enumerate(zones)
        lF, lC = split.node_loads[2k - 1], split.node_loads[2k]
        (lF.node === n && lC.node === n && isequal(lF.value, Tuple(val(F))) && isequal(lC.value, Tuple(val(C)))) || mismatch()
        push!(seeds, lF => part(F), lC => part(C))
    end
    return seeds
end

"""
    strip_split(outline, beams, axes, edge_types, pressure; holes = [],
                end_moments = nothing, envelope = false) -> TributarySplit

The slab pressure on one cell, split onto the beams along its edges by strips parallel
to one axis (one-way) or two perpendicular axes (two-way, fixity-weighted
Rankine–Grashof).

- `outline::Vector{NTuple{2,Float64}}`: the cell as an ordered loop of `(x, y)` in m
  (either winding, no closing copy of the first vertex); edge `i` runs from vertex
  `i` to vertex `i + 1`.
- `beams`: one entry per edge. `beams[i]` is the `FrameElement` on edge `i`, either way
  round, both its ends within the tolerance of the edge's ends, or `nothing` on a
  `:free` edge. All beam ends at one elevation (the cell is horizontal).
- `axes::Vector{NTuple{2,Float64}}`: the strip directions in plan (any nonzero
  length): one axis, or two perpendicular axes (`|cos| ≤ 1e-12` between them; the
  second then enters as the exact perpendicular of the first).
- `edge_types::AbstractVector{Symbol}`: per edge, in the caller's edge order,
  `:continuous` (the slab continues over the beam into the next panel: the strip end is
  fixed), `:discontinuous` (pinned) or `:free` (an opening with no beam: the strip end
  is free).
- `pressure::Float64`: Pa, acting in −z.
- `holes::Vector{Vector{NTuple{2,Float64}}}`: unbeamed openings inside the cell, each a
  vertex loop in m (either winding); every hole edge is free. Holes lie strictly
  inside the outline, more than the tolerance from it and from each other, and do not
  nest. A beamed opening is not a hole: the caller splits cells at beams.

Returns one load per beam, in edge order, free edges skipped, and the node loads of the
unsupported zones (below).

One axis: each strip runs between two edges and goes half to each (its nearer end);
a strip that ends on a free edge or a hole is a cantilever and goes wholly to its other
end (its root). This is the one-way partition (`_one_way_profiles`), weight 0 on free
edges and the holes as openings, on the outline turned counterclockwise.

Two axes: through each point run one strip per axis, the segment of the line along
that axis inside the cell (holes excluded) that contains the point, between its two
edge crossings. Its length `L_k` and its end types (coefficient `c_k`, below) give the
axis-k share `c_o·L_o⁴ / (c_k·L_k⁴ + c_o·L_o⁴)` (`o` the other axis). A strip supported
at both ends carries `p·s_k(ξ)` (`ξ` from one end, length `L`) as a simple span: its ends
take the statics reactions `p∫ s_k (L − ξ)/L dξ` and `p∫ s_k ξ/L dξ` (lever rule; half
each where the share is constant along it, as in one-way). A cantilever (the other end
free) goes wholly to its root. A strip free at both ends takes nothing (its axis's share
is 0, the other axis takes all). A strip delivering `D` (m: its reaction per unit strip
width per unit pressure) to an edge at angle θ to its axis loads the edge with `D·|sin θ|`
per unit length. Each beam's width profile (load / pressure, m) is piecewise linear with
a node at every kink of the exact profile, within `1e-4` × its peak (see
`_grashof_profile`); for a rectangle aligned with the axes the shares are constant and
the profile is exact.

Root moments: a cantilever strip (one end on a free edge or a hole) rooted on a
`:discontinuous` beam also gives that beam its root moment, the moment of the strip's
load about its root: per unit beam length `|sin θ_k| · p ∫₀^a ξ s_k(ξ) dξ` along
`n_k × (0, 0, −1)` (`a` the strip's length, `ξ` the distance from the root along it,
`s_k` the axis share, 1 with one axis, `n_k` the strip's plan direction from the root),
a global vector: a torque about the beam (∝ sin²θ) and, with skew, a couple about the
beam's horizontal normal (∝ sin θ cos θ). It is the load's `moments` profile (per unit
pressure, its own breakpoints: piecewise linear within `1e-4` × its peak norm, sampled
as the width, `_cantilever_moment_profile`). On a `:continuous` root the next panel
holds the moment and the beam gets none; a strip supported at both ends gives none.
The force profile is the same with or without moments.

Unsupported zones (two axes, A-47 3b-7): where both strips through a point are free at
both ends, no beam takes its load. Each connected such zone (the band overlay's pieces,
connected where they share an edge longer than the tolerance) goes whole to the beam-end node
nearest its centroid in plan (over the end nodes of the cell's beams), rigidly: a
`NodeForce` `p·A·(0, 0, −1)` and a `NodeMoment` `p·A·(c − x_node) × (0, 0, −1)`, `A` and
`c` the zone's area and centroid (exact polygon integrals). Typically the slab corner past
both beam ends at a building corner, taken by the corner column node. The node loads hold
N and N·m at `pressure` (a node load has no pressure field): a new pressure is a new
split, and a pressure seed on the cell's loads must seed them too (value / pressure).

A beam laid from the edge's end to its start gets the profiles in its own direction
(A-26). Interior beams are not taken: the caller splits cells at beams.

End moments (one axis; 0092 MT1). Without `end_moments` (`nothing`, the default) the split
is the half state above, unchanged. With them each strip supported at both ends takes, at
end i, `L/2 + (mᵢ − mⱼ)/L` per unit strip width at unit pressure (the corrected state:
the statics of the span with hogging end moments, aisc-scm-14th Table 3-23 case 12, PDF
p. 407: fixed–pinned 5/8 and 3/8), or with `envelope = true` the larger of that and `L/2`
(the envelope state, the user's rule of 21 Dec 2026); a cantilever strip still goes wholly
to its root. A corrected share can be negative (a short span beside a long one on a
fastened deck): the load is then upward there (a negative width).
- `end_moments::Vector{Vector{NTuple{2,Float64}}}`: per edge, in the caller's edge order
  and winding (entry `i` is the edge from `outline[i]` to `outline[i + 1]`, as `beams[i]`;
  remapped with the edges when the outline is clockwise), a station list `(t, m)`: `t`
  from 0 at `outline[i]` to 1, non-decreasing, a `t` repeated once a jump (left value,
  then right value); `m` the strip-end moment the share uses, per unit strip width
  (measured across the axis) at unit pressure, hogging positive (negative, sagging, at a
  support with net uplift): N·m/m per Pa, m² in SI; the strip's end takes `L/2 + Δm/L`.
  Linear between stations. Zero on every edge that is not `:continuous`.
  [`strip_line_moments`](@ref) builds them as share-equivalent moments (the support moment
  × `L/L_eff` where its lever cap acts: not support moments there); a caller with
  Quantities converts with a named unit.
- `envelope::Bool`: the envelope state; needs `end_moments`.
The profile breaks at every projected vertex, every station of the strip's two edges and
(envelope) every point where the half and corrected shares cross, then refines as the
two-axis widths (`_refine_profile`, `1e-4 ×` its peak). Its balance check expects the area
(corrected) or the area plus the surplus `∫ |mᵢ − mⱼ|/L` over the strips, computed in closed
form from the end moments (envelope). Throws an `ArgumentError` for `end_moments` with two
axes (naming the cell; an interim refusal), `envelope` without `end_moments`, a station
list that breaks the rules above (naming the edge), and a supported strip that shrinks to
nothing (`L ≤ ltol`) where its end moments differ by more than `L ×` the largest station
moment `/ ltol` (`Δm/L` unbounded there, naming the cell). End moments from
[`strip_line_moments`](@ref) are share-equivalent, `ΔM·L/L_eff`, and vanish with `L` at a
tip: its chained lever cap keeps `L_eff ≥ k^d ×` the nearest strip of finite length on the
line (`d` strips away), so they pass this check in every case tested, the round-3 critic's
fan included.

Throws an `ArgumentError` naming the edge, beam, hole, strip or point for: lengths that
do not match, an unknown edge type, a beam on a free edge or none on another edge,
other than one or two axes, an axis that is not a finite nonzero direction, two axes
that are not perpendicular, a pressure that is not finite, an outline or hole that is
not a simple polygon of nonzero area, an edge shorter than the tolerance, a beam off
its edge, beam ends at different elevations, a hole that is not inside the outline or
comes within the tolerance of it or of another hole, a one-axis strip free at both ends
(one axis: an unsupported strip, not taken to a node), an unsupported zone whose centroid is
equally near (within 1e-9 relative) two beam-end nodes, or a `:freefree` beam (torsion
released at both ends) that roots a cantilever. The length
tolerance is `1e-6` × the outline's bounding-box diagonal (at least 1 m). It is the one length rule of the split: points, band lines and crossings
within it are one; two edges are parallel when each one's extent across the other is within
it; a profile segment no longer than it along its beam is not refined (it misplaces at most
its largest width × the tolerance of load, `_refine_profile`). An edge runs along an axis
only to rounding (`|Δt| < 1e-12` m): taking it within the tolerance would drop a thin
cell's short-edge load and tighten its profile tolerance (3b-6 report). With two axes
turned β from the edges of an Lx × Ly rectangle, each beam's total moves from β = 0 by at
most p·(Lx² + Ly²)·tan β (A-47 3b-6, relation H6).
"""
function strip_split(outline::Vector{NTuple{2, Float64}},
                     beams::AbstractVector{<:Union{Nothing, FrameElement}},
                     axes::Vector{NTuple{2, Float64}}, edge_types::AbstractVector{Symbol},
                     pressure::Float64;
                     holes::Vector{Vector{NTuple{2, Float64}}} = Vector{NTuple{2, Float64}}[],
                     end_moments::Union{Nothing, Vector{Vector{NTuple{2, Float64}}}} = nothing,
                     envelope::Bool = false)
    loads, node_loads = TributaryLoad[], NodeLoad[]
    _strip_split(outline, beams, axes, edge_types, pressure, holes, n -> (n.position[1], n.position[2]),
                 (i, α, w, μ, M) -> push!(loads, TributaryLoad(beams[i], α, w, pressure; moment_positions = μ, moments = M)),
                 (n, F, C) -> push!(node_loads, NodeForce(n, F; id = :tributary_zone), NodeMoment(n, C; id = :tributary_zone));
                 end_moments, envelope)
    return TributarySplit(loads, node_loads)
end

"""
    _strip_split(outline, beams, axes, edge_types, pressure, holes, node_xy, beam_load!, zone_load!)

The body of [`strip_split`](@ref), generic in the coordinate type `T` of `outline` and
`holes` (Float64, or the dual numbers of [`strip_split_tangent`](@ref)). It calls
`zone_load!(node, force, moment)` per unsupported zone (N and N·m at `pressure`), then
`beam_load!(edge, positions, widths, moment_positions, moments)` per beam in edge order.
`node_xy(n)` is a beam-end node's plan position as a `T` pair (its moment arm).
Validation runs on the values; every comparison and every accept/refine decision is on
values, so a dual run makes the same nodes as the Float64 run, with the same values.
"""
function _strip_split(outline::Vector{NTuple{2, T}},
                      beams::AbstractVector{<:Union{Nothing, FrameElement}},
                      axes::Vector{NTuple{2, Float64}}, edge_types::AbstractVector{Symbol},
                      pressure::Float64, holes::Vector{Vector{NTuple{2, T}}}, node_xy,
                      beam_load!, zone_load!; end_moments = nothing, envelope::Bool = false) where {T <: Real}
    m = length(outline)
    m >= 3 || throw(ArgumentError("strip_split: the cell outline has $m vertices; a cell needs at least 3."))
    (length(beams) == m && length(edge_types) == m) || throw(ArgumentError(
        "strip_split: the cell has $m edges but $(length(beams)) beams and " *
        "$(length(edge_types)) edge types; give one of each per edge."))
    for (i, e) in enumerate(edge_types)
        (e === :continuous || e === :discontinuous || e === :free) || throw(ArgumentError(
            "strip_split: edge $i has edge type :$e; expected :continuous, :discontinuous or :free."))
        (e === :free) == (beams[i] === nothing) || throw(ArgumentError(e === :free ?
            "strip_split: edge $i is :free but has beam :$(beams[i].id) (elementID $(beams[i].elementID))." :
            "strip_split: edge $i is :$e but has no beam (nothing); only a :free edge has none."))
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
    envelope && end_moments === nothing && throw(ArgumentError(
        "strip_split: envelope = true needs end_moments (the envelope is of the half and the " *
        "moment-corrected shares)."))
    end_moments === nothing || _check_end_moments(end_moments, edge_types, na, outline)
    # Validation on the values (the outline itself when T is Float64).
    plain(loop) = T === Float64 ? loop : [(_plain_value(p[1]), _plain_value(p[2])) for p in loop]
    voutline, vholes = plain(outline), T === Float64 ? holes : map(plain, holes)
    lo = (minimum(first, voutline), minimum(last, voutline))
    # Validation only: the loops `_check_polygon` returns are discarded on purpose; repeated
    # vertices are refused below by the edge-length check.
    shifted(loop) = [(p[1] - lo[1], p[2] - lo[2]) for p in loop]
    _check_polygon(shifted(voutline), "strip_split: the cell outline")
    ltol = _partition_length_tol(voutline, 1e-6)
    near(X, Y) = hypot(X[1] - Y[1], X[2] - Y[2]) <= ltol
    for (k, h) in enumerate(vholes)
        _check_polygon(shifted(h), "strip_split: hole $k")
        for j in eachindex(h)
            near(h[j], h[mod1(j + 1, length(h))]) && throw(ArgumentError(
                "strip_split: edge $j of hole $k is no longer than the tolerance $ltol m."))
        end
    end
    # Holes inside the outline, apart from it and from each other: no edges crossing or
    # touching (`_crossing_xs`), no vertex within `ltol` of the other loop's edges, one
    # vertex inside the outline, and no hole inside another.
    gap(A, B) = minimum(_point_segment_distance(p, B[j], B[mod1(j + 1, length(B))]) for p in A, j in eachindex(B))
    apart(A, B) = isempty(_crossing_xs(A, B, ltol)) && gap(A, B) > ltol && gap(B, A) > ltol
    for (k, h) in enumerate(vholes)
        apart(voutline, h) || throw(ArgumentError(
            "strip_split: hole $k crosses or comes within $ltol m of the cell outline."))
        _point_in_polygon(h[1], voutline) || throw(ArgumentError(
            "strip_split: hole $k is not inside the cell outline."))
        for l in (k + 1):length(vholes)
            h2 = vholes[l]
            apart(h, h2) || throw(ArgumentError(
                "strip_split: holes $k and $l cross or come within $ltol m of each other."))
            (_point_in_polygon(h[1], h2) || _point_in_polygon(h2[1], h)) && throw(ArgumentError(
                "strip_split: holes $k and $l overlap (one lies inside the other)."))
        end
    end
    first_beam = findfirst(!isnothing, beams)
    first_beam === nothing && throw(ArgumentError("strip_split: every edge is :free; the cell has no beam."))
    z0 = beams[first_beam].nodeStart.position[3]
    for i in 1:m
        P, Q = voutline[i], voutline[mod1(i + 1, m)]
        near(P, Q) && throw(ArgumentError(
            "strip_split: edge $i ($P → $Q) is no longer than the tolerance $ltol m."))
        b = beams[i]
        b === nothing && continue
        for z in (b.nodeStart.position[3], b.nodeEnd.position[3])
            abs(z - z0) <= ltol || throw(ArgumentError(
                "strip_split: the cell is not horizontal: beam :$(b.id) (elementID " *
                "$(b.elementID)) on edge $i has an end at z = $z m, beam " *
                "$first_beam starts at z = $z0 m."))
        end
        A, B = _beam_ends_xy(b)
        ((near(A, P) && near(B, Q)) || (near(A, Q) && near(B, P))) || throw(ArgumentError(
            "strip_split: beam :$(b.id) (elementID $(b.elementID)) runs $A → $B, which is " *
            "not edge $i ($P → $Q) within $ltol m."))
    end
    # The loop is turned counterclockwise. Loop edge j is the caller's edge `caller(j)`
    # run backward when the outline is clockwise (and the reverse: `caller` is its own
    # inverse); edge types follow their edges.
    cw = _polygon_area(voutline) < 0
    loop = cw ? reverse(outline) : outline
    vloop = cw ? reverse(voutline) : voutline
    caller(j) = cw ? (j < m ? m - j : m) : j
    types = [edge_types[caller(j)] for j in 1:m]
    # Cantilever strips (a free edge or a hole) rooted on a :discontinuous edge give that
    # beam their root moment; the band overlay finds them for one axis too.
    rooted = (!isempty(holes) || :free in types) && :discontinuous in types
    total = bound = zero(T)
    if na == 1 && end_moments === nothing
        profs = _one_way_profiles(loop, holes, [axes[1][1], axes[1][2]],
                                  [t === :free ? 0.0 : 1.0 for t in types])
        rooted && ((segs, bands) = _grashof_frames(loop, holes, u, ltol))
    elseif end_moments !== nothing           # one axis (`_check_end_moments`)
        # Moment-corrected shares (0092 MT1): end moments in loop order, each station list
        # run backward with its edge on a clockwise outline (t → 1 − t; a jump keeps its
        # left and right values in the new direction).
        segs, bands = _grashof_frames(loop, holes, u, ltol)
        ems = [cw ? reverse!([(1 - t, μ) for (t, μ) in end_moments[caller(j)]]) : end_moments[j] for j in 1:m]
        surplus = _moment_sweep(segs, bands, types, ems, ltol, voutline)
    else
        segs, bands = _grashof_frames(loop, holes, u, ltol)
        # Unsupported zones, each whole to its nearest beam-end node (the note at
        # `_unsupported_zones`). Per unit pressure the force is A·(0, 0, −1) and the moment
        # A·(r × (0, 0, −1)) = A·(−r₂, r₁, 0), r = c − x_node in plan; times `pressure`
        # as a TributaryLoad's widths are (`intensities`), here once at construction.
        zone_area = zero(T)
        for (A, (s, t)) in _unsupported_zones(segs, bands, types, ltol)
            c = (s * u[1] - t * u[2], s * u[2] + t * u[1])
            n = _zone_node(beams, A, c, voutline)
            xn = node_xy(n)
            r = (c[1] - xn[1], c[2] - xn[2])
            zone_load!(n, [0.0, 0.0, -A] .* pressure, [-A * r[2], A * r[1], 0.0] .* pressure)
            zone_area += A
        end
    end
    # n × (0, 0, −1) for the plan directions of the frames' +s (axis 1 along u, axis 2
    # along v = (−u₂, u₁), as `_grashof_frames`).
    dirs = ((-u[2], u[1], 0.0), (-u[1], -u[2], 0.0))
    for i in 1:m
        b = beams[i]
        b === nothing && continue
        j = caller(i)
        Lb = hypot(loop[mod1(j + 1, m)][1] - loop[j][1], loop[mod1(j + 1, m)][2] - loop[j][2])
        if na == 1 && end_moments === nothing
            α, w = profs[j][1], max.(profs[j][2], 0.0)
        elseif end_moments !== nothing
            α, w, tol = _moment_profile(segs, bands, types, ems, j, envelope, ltol, voutline)
            bound += Lb * tol
        else
            ivs, sinθ = _grashof_pieces(segs, bands, types, j, 2, ltol)
            α, w, tol = _grashof_profile(segs, ivs, sinθ, j, ltol)
            any(>(0.0), w) || throw(ArgumentError("strip_split: beam :$(b.id) (elementID " *
                                                  "$(b.elementID)) on edge $i got no load from the split."))
            bound += Lb * tol
        end
        total += Lb * _trapezoid(α, w)
        μ, M = _NO_MOMENT_POSITIONS, _NO_MOMENTS
        if rooted && types[j] === :discontinuous
            na == 1 && ((ivs, sinθ) = _grashof_pieces(segs, bands, types, j, 1, ltol))
            μ, M = _cantilever_moment_profile(segs, ivs, sinθ, j, dirs, ltol)
            P, Q = loop[j], loop[mod1(j + 1, m)]
            x = (Q[1] - P[1], Q[2] - P[2]) ./ hypot(Q[1] - P[1], Q[2] - P[2])
            (b isa FrameElement{FreeFree} && any(c -> abs(c[1] * x[1] + c[2] * x[2]) > 1e-12 * _pnorm(c), M)) &&
                throw(ArgumentError("strip_split: beam :$(b.id) (elementID $(b.elementID)) on " *
                    "edge $i of the cell $voutline is :freefree (torsion released at both ends) but " *
                    "roots a cantilever strip, whose root moment twists it; nothing would hold it."))
        end
        A, _ = _beam_ends_xy(b)
        if !near(A, vloop[j])
            α, w = reverse!(1.0 .- α), reverse(w)
            isempty(μ) || ((μ, M) = (reverse!(1.0 .- μ), reverse(M)))
        end
        beam_load!(i, α, w, μ, M)
    end
    # The profiles carry the cell's net area (less its unsupported zones) to within their
    # interpolation tolerance (two axes, and one axis with end moments) or exactly up to
    # rounding (one axis: the one-way partition's balance tolerance). The corrected state
    # conserves the load (each strip's shares sum to p·L); the envelope state carries the
    # area plus the surplus, computed independently of the profiles from the end moments
    # in closed form (`_moment_sweep`, 0092 MT1 balance check).
    area = abs(_polygon_area(voutline)) - sum(h -> abs(_polygon_area(h)), vholes; init = 0.0) -
           (na == 2 ? _plain_value(zone_area) : 0.0)
    na == 1 && end_moments === nothing && (bound = 1e-6 * max(area, 1.0))
    expected = envelope ? area + surplus : area
    abs(total - expected) <= bound + 1e-12 * expected || throw(ArgumentError(
        "strip_split: the beam loads sum to $total m² of floor on a cell of $area m²" *
        (envelope ? " whose envelope surplus is $surplus m² (expected $expected m²)." : ".")))
    return nothing
end

# =============================================================================
# One axis with end moments: moment-corrected shares (0092 MT1)
# =============================================================================
#
# A strip supported at both ends, length L, under uniform p, with hogging end moments
# Mᵢ, Mⱼ (positive hogging) takes at end i, by the statics of the span (moment
# equilibrium about end j), Vᵢ = p·L/2 + (Mᵢ − Mⱼ)/L: aisc-scm-14th Table 3-23 case 12,
# PDF p. 407, gives the fixed–pinned check (Mⱼ = 0, Mᵢ = pL²/8: Vᵢ = 5pL/8, Vⱼ = 3pL/8).
# Per unit strip width, at unit pressure, the moments are m (m²) and the share is
# L/2 + (mᵢ − mⱼ)/L (m), onto the edge × |sin θ| as every one-way share. The envelope state
# takes max(L/2, that) per strip end (the user, 21 Dec 2026, deci-6aaf8f34). A cantilever
# (the other end free or a hole) goes wholly to its root in every state.

"""Throw unless `end_moments` is a valid station list per edge (`strip_split`'s
`end_moments`): one per edge, each at least two `(t, m)` stations, `t` from 0 to 1,
non-decreasing with any `t` repeated at most once (a jump), all finite, `m` zero on every
edge that is not `:continuous`, and one axis."""
function _check_end_moments(end_moments, edge_types, na::Int, outline)
    v = _plain_value
    na == 1 || throw(ArgumentError("strip_split: end_moments with two axes on the cell " *
        "$([(v(p[1]), v(p[2])) for p in outline]): a two-axis strip carries a varying share, " *
        "so the uniform-load line solve is not its statics (0092 MT1, an interim refusal)."))
    length(end_moments) == length(edge_types) || throw(ArgumentError(
        "strip_split: $(length(end_moments)) end_moments entries for $(length(edge_types)) edges; give one station list per edge."))
    for (i, st) in enumerate(end_moments)
        n = length(st)
        (n >= 2 && v(st[1][1]) == 0.0 && v(st[n][1]) == 1.0) || throw(ArgumentError(
            "strip_split: end_moments of edge $i must have at least two stations, from t = 0 to t = 1."))
        all(x -> isfinite(v(x[1])) && isfinite(v(x[2])), st) || throw(ArgumentError(
            "strip_split: end_moments of edge $i are not finite."))
        for k in 1:(n - 1)
            v(st[k + 1][1]) >= v(st[k][1]) || throw(ArgumentError(
                "strip_split: end_moments of edge $i: t decreases at station $(k + 1)."))
            k + 2 <= n && v(st[k + 2][1]) == v(st[k][1]) && throw(ArgumentError(
                "strip_split: end_moments of edge $i: t = $(v(st[k][1])) appears three times; a jump is one repeat."))
        end
        edge_types[i] === :continuous || all(x -> v(x[2]) == 0.0, st) || throw(ArgumentError(
            "strip_split: edge $i is :$(edge_types[i]) but its end_moments are not zero; only a " *
            ":continuous edge carries a support moment."))
    end
    return nothing
end

"""The moment `m` of the station list `st` (`(t, m)`, `t` non-decreasing, a repeat a jump)
at `α` ∈ [0, 1], on the station segment that holds `hint` (an interior point of the
caller's interval, so a jump at `α` gives the value on the interval's side), linear
between its stations."""
function _station_m(st, α, hint = α)
    n = length(st)
    k = clamp(searchsortedlast(st, (hint, zero(hint)); by = first), 1, n - 1)
    (t0, m0), (t1, m1) = st[k], st[k + 1]
    t1 > t0 || return m1
    return m0 + (α - t0) / (t1 - t0) * (m1 - m0)
end

"""Derivative part of a split number (0 for a Float64)."""
_part0(x::Float64) = 0.0
_part0(x) = _tangent_part(x)

"""The frame-1 `t` of the point at `α` along segment `i`, and back."""
_seg_t_at(segs, i, α) = ((P, Q, _) = segs[1][i]; P[2] + α * (Q[2] - P[2]))
_seg_α_at(segs, i, t) = ((P, Q, _) = segs[1][i]; (t - P[2]) / (Q[2] - P[2]))

"""
    _moment_sweep(segs, bands, types, ems, ltol, outline) -> surplus (m²)

One sweep over every one-axis strip of the cell (frame 1 of [`_grashof_frames`](@ref),
`ems` the end moments per loop edge): refuses a strip free at both ends (as the one-way
partition), refuses a supported strip that shrinks to nothing (length ≤ `ltol`) at a point
where its end moments differ by more than `L·mscale/ltol` (`mscale` the largest station
moment; `Δm/L` is unbounded there; `strip_line_moments`' share-equivalent moments
`ΔM·L/L_eff` vanish with `L` near a tip, its chained lever cap keeping `L_eff` away from
zero, so they pass in every case tested),
and returns the envelope state's surplus over the area, `∫ |mᵢ − mⱼ|/L dt` over the supported strips (one end gains
`max(0, (mᵢ − mⱼ)/L)` per unit width, the other none). Exact: between the strip band
lines and the stations of both end edges, `Δm` and `L` are affine in `t`, so each piece
(split at the root of `Δm`) is `∫ (a + b·x)/(c + d·x) dx` in closed form (`_affine_ratio_integral`).
On values; independent of the profiles it checks.
"""
function _moment_sweep(segs, bands, types, ems, ltol::Float64, outline)
    v = _plain_value
    ty(i) = _grashof_type(types, segs[1][i][3])
    mscale = maximum(abs(v(μ)) for st in ems for (_, μ) in st; init = 0.0)
    s_at(i, t) = v(_seg_s_at_t(segs[1][i], t))
    surplus = 0.0
    tb = bands[1]
    for b in 1:(length(tb) - 1)
        t0, t1 = v(tb[b]), v(tb[b + 1])
        for (iL, iR) in _strip_stretches(segs[1], (tb[b] + tb[b + 1]) / 2)
            fL, fR = ty(iL) === :free, ty(iR) === :free
            fL && fR && throw(ArgumentError("strip_split: the one-way strip between t = " *
                "$t0 and $t1 m (along the axis normal) runs between two edges that are not " *
                "supports (an opening, or an edge with no beam), so nothing carries it; cell $outline."))
            (fL || fR) && continue
            eL, eR = segs[1][iL][3], segs[1][iR][3]
            cuts = [t0, t1]
            for (i, e) in ((iL, eL), (iR, eR)), (t, _) in ems[e]
                τ = v(_seg_t_at(segs, i, v(t)))
                t0 < τ < t1 && push!(cuts, τ)
            end
            sort!(unique!(cuts))
            # Δm at t on the station segments holding tm (one-sided at a jump).
            Δ(t, tm) = v(_station_m(ems[eL], _seg_α_at(segs, iL, t), _seg_α_at(segs, iL, tm))) -
                       v(_station_m(ems[eR], _seg_α_at(segs, iR, t), _seg_α_at(segs, iR, tm)))
            L(t) = s_at(iR, t) - s_at(iL, t)
            for k in 1:(length(cuts) - 1)
                ta, tz = cuts[k], cuts[k + 1]
                h = tz - ta
                h > 0 || continue
                tm = (ta + tz) / 2
                Da, Dz = Δ(ta, tm), Δ(tz, tm)
                La, Lz = L(ta), L(tz)
                for (Lx, Dx, tx) in ((La, Da, ta), (Lz, Dz, tz))
                    Lx <= ltol && abs(Dx) > 1e-12 * mscale + Lx * mscale / ltol && throw(ArgumentError(
                        "strip_split: the one-way strip at t = $tx m (along the axis normal) shrinks " *
                        "to nothing between edges $eL and $eR of the cell $outline, whose end moments " *
                        "differ there ($Dx m²): its moment-corrected share Δm/L is unbounded. End moments " *
                        "must vanish with L at a tip, as strip_line_moments' share-equivalent ΔM·L/L_eff do " *
                        "(its chained lever cap, 0092 MT1)."))
                end
                surplus += _abs_ratio_integral(Da, Dz, La, Lz, h, 1e-12 * mscale)
            end
        end
    end
    return surplus
end

"""`∫₀ʰ |Δ(x)|/L(x) dx` for `Δ`, `L` affine from `(Da, La)` at 0 to `(Dz, Lz)` at `h`
(`L ≥ 0`), split at the root of `Δ`; a `|Δ| ≤ tie` end counts as zero."""
function _abs_ratio_integral(Da, Dz, La, Lz, h, tie)
    abs(Da) <= tie && (Da = 0.0)
    abs(Dz) <= tie && (Dz = 0.0)
    (Da == 0 && Dz == 0) && return 0.0
    if Da * Dz < 0
        r = Da / (Da - Dz)
        Lr = La + r * (Lz - La)
        return _abs_ratio_integral(Da, 0.0, La, Lr, r * h, tie) + _abs_ratio_integral(0.0, Dz, Lr, Lz, (1 - r) * h, tie)
    end
    sgn = (Da + Dz) > 0 ? 1.0 : -1.0
    return sgn * _affine_ratio_integral(Da, (Dz - Da) / h, La, (Lz - La) / h, h)
end

"""
`∫₀ʰ (a + b x)/(c + d x) dx` (`c + d x > 0` inside): `(b/d)·h + ((a d − b c)/d²)·ln(1 + d h/c)`
in closed form. Where `d h` is small against `c` the two terms cancel, so there (|d h| ≤
1e-2 c) five-point Gauss–Legendre is used instead, exact to degree 9 in the series of the
integrand (relative error below 1e-20). An end where `c + d x = 0` has `a + b x = 0` there
(refused otherwise, `_moment_sweep`): the integrand is then the constant `b/d`.
"""
function _affine_ratio_integral(a, b, c, d, h)
    cz = c + d * h
    (c <= 0 || cz <= 0) && return (b / d) * h          # Δ = b·(c + d x)/d: a vanishing end
    if abs(d * h) <= 1e-2 * c
        return h * sum(w * (a + b * h * τ) / (c + d * h * τ) for (τ, w) in zip(_GAUSS5_τ, _GAUSS5_W))
    end
    return (b / d) * h + ((a * d - b * c) / d^2) * log1p(d * h / c)
end

"""
    _moment_profile(segs, bands, types, ems, e, envelope, ltol, outline) -> (α, w, tol)

The one-axis width profile (m) of loop edge `e` with end moments `ems` (per loop edge):
the corrected state (`envelope = false`), each strip end `L/2 + (m_e − m_far)/L`, or the
envelope state, `max(L/2, that)`; a cantilever's root takes `L` in both. × |sin θ| onto
the edge. Breaks: the edge's strip intervals (`_grashof_pieces`: every projected vertex of
the cell), the stations of this edge and of each strip's far edge, and (envelope) every
point where the half and the corrected shares cross (the root of `Δm`, affine between the
other breaks, so exact). Then [`_refine_profile`](@ref) to `1e-4 ×` the sampled peak.

In dual numbers (`strip_split_tangent`) the crossings move with the geometry and the
stations. The envelope's max is not differentiable where the two shares tie at a break or
along a stretch (|Δm| ≤ 1e-12 × the largest station moment) and the seed moves them apart
(the derivative of `Δm` nonzero): there it throws, naming the cell. A tie the seed keeps
(equal spans moved together) passes.
"""
function _moment_profile(segs, bands, types, ems, e::Int, envelope::Bool, ltol::Float64, outline)
    v = _plain_value
    ivs, sinθ = _grashof_pieces(segs, bands, types, e, 1, ltol)
    T = eltype(sinθ)
    s1 = sinθ[1]
    s1 > 0 || return T[0.0, 1.0], T[0.0, 0.0], 0.0      # an edge along the axis takes nothing
    tie = 1e-12 * maximum(abs(v(μ)) for st in ems for (_, μ) in st; init = 0.0)
    far(P) = P.left ? P.iR : P.iL
    # (L, Δm) of piece P's strip at α along edge e, on the station segments holding αm
    # (an interior point of α's interval: one-sided at a jump).
    function strip(P, α, αm)
        τ = _seg_t_at(segs, e, α)
        sL, sR = _piece_ends(segs, 1, P, τ)
        L = sR - sL
        P.whole && return L, zero(L)
        f = far(P)
        return L, _station_m(ems[e], α, αm) -
                  _station_m(ems[f], _seg_α_at(segs, f, τ), _seg_α_at(segs, f, _seg_t_at(segs, e, αm)))
    end
    # Ps = (piece, a point inside the station segment, the envelope's branch on the
    # interval: corrected where Δm > 0 inside it). The branch is the interval's, not the
    # point's: at a tie point each side takes its own (the seed's direction, B3).
    function width(Ps, α)
        P = Ps[1]
        L, Δ = strip(P, α, Ps[2])
        P.whole && return s1 * L
        h = L / 2
        (L > 0 && (!envelope || Ps[3])) || return s1 * h
        return s1 * (h + Δ / L)
    end
    nodes = Tuple{T, T, Tuple{_GrashofPiece{T}, T, Bool}}[]
    # The envelope's branch on (x, y) ⊂ a station interval with hint xm (Δm affine there):
    # refused where Δm ties along the whole interval and the seed moves it.
    function branch(P, x, y, xm)
        D = strip(P, (x + y) / 2, xm)[2]
        abs(v(D)) <= tie && _part0(D) != 0 && throw(ArgumentError(
            "strip_split_tangent: on the cell $([(v(p[1]), v(p[2])) for p in outline]), edge " *
            "$e: the half and the moment-corrected shares tie on α ∈ ($(v(x)), $(v(y))) along the " *
            "edge and the seed moves them apart; the envelope's derivative is one-sided there."))
        return abs(v(D)) > tie && D > 0
    end
    for (a, b, Ps) in ivs
        P = Ps[1]::_GrashofPiece{T}         # axis 1 crosses the edge (s1 > 0): a piece everywhere
        if P.whole
            push!(nodes, (a, b, (P, (a + b) / 2, false)))
            continue
        end
        f = far(P)
        cuts = T[a, b]
        for (t, _) in ems[e]
            a < t < b && push!(cuts, t)
        end
        for (t, _) in ems[f]
            α = _seg_α_at(segs, e, _seg_t_at(segs, f, t))
            a < α < b && push!(cuts, α)
        end
        sort!(unique!(cuts))
        if envelope
            # A tie at a break where Δm is continuous and changes branch (B3): the two sides
            # share one node, whose derivative is taken from one side's formula. It is the
            # crossing, value exactly z, moving at −dΔm/Δm′ with Δm′ the slope on the
            # corrected side: then the half side's formula (which has no Δm) and the
            # corrected side's give the node the same derivative, and each side's profile
            # has its own branch's derivative. Where the crossing truly moves differs only
            # in a sliver whose area is second order in the seed.
            for i in 2:(length(cuts) - 1)
                x, z, y = cuts[i - 1], cuts[i], cuts[i + 1]
                Dl, Dr = strip(P, z, (x + z) / 2)[2], strip(P, z, (z + y) / 2)[2]
                (abs(v(Dl)) <= tie && abs(v(Dr)) <= tie) || continue
                bl, br = branch(P, x, z, (x + z) / 2), branch(P, z, y, (z + y) / 2)
                bl == br && continue
                zf = bl ? x : y
                Dz = bl ? Dl : Dr
                slope = (strip(P, zf, (z + zf) / 2)[2] - Dz) / (zf - z)
                cuts[i] = z - (Dz - v(Dz)) / slope
            end
        end
        for k in 1:(length(cuts) - 1)
            x, y = cuts[k], cuts[k + 1]
            y > x || continue
            xm = (x + y) / 2
            if envelope
                Dx, Dy = strip(P, x, xm)[2], strip(P, y, xm)[2]
                if abs(v(Dx)) > tie && abs(v(Dy)) > tie && (Dx > 0) != (Dy > 0)
                    # Δm is affine on (x, y): the shares cross at its root, which moves.
                    c = x + Dx / (Dx - Dy) * (y - x)
                    push!(nodes, (x, c, (P, xm, branch(P, x, c, xm))), (c, y, (P, xm, branch(P, c, y, xm))))
                    continue
                end
            end
            push!(nodes, (x, y, (P, xm, envelope && branch(P, x, y, xm))))
        end
    end
    peak = maximum(abs(v(width(Ps, a + r * (b - a)))) for (a, b, Ps) in nodes for r in (0.0, 0.25, 0.5, 0.75, 1.0))
    tol = 1e-4 * peak
    α, w = _refine_profile(width, T, nodes, tol, _edge_lα(segs, e, ltol))
    return α, w, tol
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
# - cantilever 1/8 (one end free: an unbeamed edge or a hole), the tip deflection of a
#   uniformly loaded cantilever: corpus `textbook-mccormac-reinforced-concrete-9e`,
#   Fig. 6.2(c), PDF p. 177. Mixing this tip coefficient with the mid-span ones of the
#   supported strips is the user's choice (7 Dec 2026). L is the strip's full length from
#   its root to the free end, and the strip's share goes wholly to its root.
# - free at both ends: no support, c = ∞ (the strip takes nothing; the crossing strip
#   takes all).
# - fixed–pinned 1/192 (mid-span), hand calculation: the fixed-end moment of a propped
#   cantilever under UDL is M = wℓ²/8 (equal end rotations, wℓ³/24EI = Mℓ/3EI);
#   superposing Fig. 6.2(a) with Fig. 6.2(g) (end moment on a simple beam, mid-span
#   deflection Mℓ²/16EI; PDF p. 178) gives 5/384 − (1/8)(1/16) = 2/384 = 1/192.
#   Fig. 6.2(g) prints Mℓ³/16EI, a typo (dimensionally wrong): the same superposition
#   at both ends with M = wℓ²/12 gives back Fig. 6.2(b)'s 1/384 only with ℓ². 1/185 is
#   the maximum (not mid-span) deflection of a propped cantilever and is not used.
# A strip end is fixed where the slab is continuous over that beam into the next panel
# (`:continuous`) and pinned at a discontinuous edge (beam torsional stiffness ignored).
# A cantilever's root type does not change c.
#
# Root moments (A-47 3b-5). A cantilever strip's root carries the moment of the strip's
# load about the root, ∫ ξ·(load) dξ: statics, given the strip's load. Which load the
# strip carries (the share s_k above, and the strip directions) is the same ENGINEERING
# JUDGMENT as the split. Where it goes: on a `:discontinuous` root the beam takes it (as
# torsion and, with skew, bending about its horizontal normal); on a `:continuous` root
# the slab continues into the next panel, which takes it, and the beam gets none (the
# user's design, 7 Dec 2026). A strip supported at both ends gives its ends no moment.
#
# Reactions (A-47 3b-8). A strip supported at both ends carries p·s_k(ξ) along it and
# sends it to its ends as a simple span, by statics (the lever rule): R_A = p∫ s_k (L − ξ)/L dξ,
# R_B = p∫ s_k ξ/L dξ (ξ from end A, L its length), so the beam loads keep the strip load's
# total and its moment about any point, also where s_k varies along the strip (user,
# 7 Dec 2026: "definitely statics over rules of thumb"). Which load a strip carries remains
# the ENGINEERING JUDGMENT of the split; its reactions are statics.
# The 7 Dec rule that no reaction is fixity-weighted is superseded by the user's decision
# of 21 Dec 2026 (deci-6aaf8f34; proposal 0092 MT1): the strip-end rule is reopened,
# one-way splits keep half and half for analysis (the half state, no `end_moments`), and
# design reads take the envelope of the half share and the moment-corrected share
# (`end_moments`, from `strip_line_moments`: V = p·L/2 + ΔM/L, fixed–pinned 5/8 and 3/8).
# What the 7 Dec comment said stays true for two axes: there fixity already enters
# between the axes (the c coefficients above), and end moments must not be counted again;
# so `end_moments` with two axes is refused.
function _grashof_c(a::Symbol, b::Symbol)
    a === :free && b === :free && return Inf
    (a === :free || b === :free) && return 1 / 8
    return a !== b ? 1 / 192 : a === :continuous ? 1 / 384 : 5 / 384
end

"""The edge type of segment id `i` of `_grashof_frames`: a hole edge (id 0) is free."""
_grashof_type(types::Vector{Symbol}, i::Int) = i == 0 ? :free : types[i]

"""`∫ dx / (1 + x⁴)` from `x0` to `x1` (both ≥ 0), from the antiderivative
`ln((x² + √2x + 1)/(x² − √2x + 1))/(4√2) + (atan(√2x + 1) + atan(√2x − 1))/(2√2)`, written
as differences (`log1p`, two-argument `atan`) so it keeps its relative accuracy as
`x1 → x0`."""
function _quartic_integral(x0::Real, x1::Real)
    r = sqrt(2.0)
    d = x1 - x0
    lg = log1p(d * (x1 + x0 + r) / (x0 * (x0 + r) + 1)) - log1p(d * (x1 + x0 - r) / (x0 * (x0 - r) + 1))
    at = atan(r * d, 1 + (r * x1 + 1) * (r * x0 + 1)) + atan(r * d, 1 + (r * x1 - 1) * (r * x0 - 1))
    return lg / (4r) + at / (2r)
end

"""`∫ c_o·L_o⁴ / (c_k·L_k⁴ + c_o·L_o⁴) da` over a stretch of length `Δa` along axis k
(the axis-k share), where the crossing strips' length `L_o` runs linearly from `Lo0`
to `Lo1`. With `L_o = κx`, `κ = L_k·(c_k/c_o)^¼`, the integrand is `1 − 1/(1 + x⁴)`. A
crossing strip with no support (`c_o = ∞`) takes nothing: the share is 1. `q` is
`(c_k/c_o)^¼`, passed in by the pieces, which compute it once per part (`_grashof_pieces`)."""
function _grashof_width(Δa, Lk, ck, Lo0, Lo1, co, q = (ck / co)^0.25)
    iszero(Δa) && return 0.0                    # no stretch (at a vertex L_k may be 0 too)
    isinf(co) && return Δa
    κ = Lk * q
    x0, x1 = Lo0 / κ, Lo1 / κ
    x0 == x1 && return _constant_share(Δa * (co * (Lo0^2)^2 / (ck * (Lk^2)^2 + co * (Lo0^2)^2)),
                                       () -> Δa * (1 - _gauss_quartic(x0, x1 - x0)[1]))
    return Δa - Δa / (x1 - x0) * _quartic_integral(x0, x1)
end

"""
    _constant_share(v, smooth) -> v, or its derivative from `smooth()`

A constant-share branch (`x0 == x1`, the crossing strips all of one length): `v` itself
in Float64. In dual numbers its value is `v`'s, bit for bit, and its derivative is
`smooth()`'s, the same integral by the five-point rule, which follows the crossing
length's derivative at both ends: `v` uses `L_o` at one end only, so a seed that makes
the crossing length start to vary along the stretch (a parallelogram's side turned)
would lose `(dL_o1 − dL_o0)`'s part.
"""
_constant_share(v::Float64, smooth) = v
_constant_share(v, smooth) = _split_number(_tangent_value(v), _tangent_part(smooth()))

"""`(I₀, I₁) = (∫₀¹ dτ/(1 + x⁴), ∫₀¹ τ dτ/(1 + x⁴))`, `x = x0 + d·τ`, by five-point
Gauss–Legendre (exact to degree 9 in τ)."""
function _gauss_quartic(x0, d)
    I0 = I1 = 0.0
    for (τ, w) in zip(_GAUSS5_τ, _GAUSS5_W)
        g = w / (1 + ((x0 + d * τ)^2)^2)
        I0 += g
        I1 += τ * g
    end
    return I0, I1
end

"""
    _grashof_first_moment(Δa, ξ0, ξ1, Lk, ck, Lo0, Lo1, co, q = (ck / co)^0.25)

`∫ ξ · c_o·L_o⁴ / (c_k·L_k⁴ + c_o·L_o⁴) da` over a stretch of length `Δa` along axis k,
where `ξ` (the distance from a cantilever's root, or from a supported strip's far end for
its lever-rule reaction) runs linearly from `ξ0` to `ξ1` and the
crossing strips' `L_o` from `Lo0` to `Lo1` (`c_o` finite). With `x = L_o/κ` as in
[`_grashof_width`](@ref) and `τ ∈ [0, 1]` along the stretch, the integrand is
`ξ (1 − 1/(1 + x⁴))`, so the integral is `Δa ((ξ0 + ξ1)/2 − ξ0·I₀ − (ξ1 − ξ0)·I₁)`,
`I₀ = ∫ dτ/(1 + x⁴) = Q₀/d` and `I₁ = ∫ τ dτ/(1 + x⁴) = (Q₁ − x0·Q₀)/d²` (`d = x1 − x0`,
`Q₀ = ∫ dx/(1 + x⁴)` by [`_quartic_integral`](@ref), `Q₁ = ∫ x dx/(1 + x⁴) =
atan(x1²) − atan(x0²)` halved, written as one `atan` of the difference). `Q₁ − x0·Q₀`
cancels as `d → 0` (relative error ≈ eps·x0/|d|), so for `|d| ≤ 1e-3·max(x0, x1)` `I₀`,
`I₁` are taken by five-point Gauss–Legendre in `τ`: the integrand is then smooth on a short
range of `x`, and the rule is exact to degree 9. For `d = 0` (a constant share) the
integral is `Δa (ξ0 + ξ1)/2 ×` the share, as in `_grashof_width`.
"""
function _grashof_first_moment(Δa, ξ0, ξ1, Lk, ck, Lo0, Lo1, co, q = (ck / co)^0.25)
    iszero(Δa) && return 0.0
    κ = Lk * q
    x0, x1 = Lo0 / κ, Lo1 / κ
    d = x1 - x0
    # A constant share (as `_grashof_width`): the τ integrals below take it as 1 − 1/(1 + x⁴),
    # which loses ~eps/share relative where the share is small.
    gauss(I0, I1) = Δa * ((ξ0 + ξ1) / 2 - ξ0 * I0 - (ξ1 - ξ0) * I1)
    x0 == x1 && return _constant_share(Δa * (ξ0 + ξ1) / 2 * (co * (Lo0^2)^2 / (ck * (Lk^2)^2 + co * (Lo0^2)^2)),
                                       () -> gauss(_gauss_quartic(x0, d)...))
    if abs(d) <= 1e-3 * max(abs(x0), abs(x1))     # also at a vertex (L_k can round below 0)
        I0, I1 = _gauss_quartic(x0, d)
    else
        Q0 = _quartic_integral(x0, x1)
        Q1 = atan(d * (x0 + x1), 1 + x0^2 * x1^2) / 2
        I0 = Q0 / d
        I1 = (Q1 - x0 * Q0) / d^2
    end
    return gauss(I0, I1)
end

# Five-point Gauss–Legendre on [0, 1]: nodes τ and weights (summing to 1).
const _GAUSS5_τ = ((1 - sqrt(5 + 2sqrt(10 / 7)) / 3) / 2, (1 - sqrt(5 - 2sqrt(10 / 7)) / 3) / 2, 0.5,
                   (1 + sqrt(5 - 2sqrt(10 / 7)) / 3) / 2, (1 + sqrt(5 + 2sqrt(10 / 7)) / 3) / 2)
const _GAUSS5_W = ((322 - 13sqrt(70)) / 1800, (322 + 13sqrt(70)) / 1800, 128 / 450,
                   (322 + 13sqrt(70)) / 1800, (322 - 13sqrt(70)) / 1800)

# A piece of one axis on an edge (`_grashof_profile`): its stretch (iL, iR), whether the
# edge is its left end, whether it receives the whole stretch (the other end is free: a
# cantilever) or its lever-rule reaction, c_k, the other axis's band lines inside the
# stretch, and per part of it the crossing stretch (jL, jR) and (c_o, (c_k/c_o)^¼): the
# root is taken once per part here, not at every profile evaluation.
const _GrashofPiece{T} = @NamedTuple{iL::Int, iR::Int, left::Bool, whole::Bool, ck::Float64,
                                     cuts::Vector{T}, jL::Vector{Int}, jR::Vector{Int},
                                     co::Vector{NTuple{2, Float64}}}

"""
    _grashof_frames(loop, holes, u, ltol) -> (segs, bands)

The boundary segments `(P, Q, id)` of the counterclockwise `loop` and the `holes` in
frame 1, `(s, t) = (X·u, X·v)` with `v = (-u₂, u₁)`, and frame 2, its swap; loop edge
`i` is segment `i` with id `i`, hole edges follow with id 0. `bands[k]` are frame k's
band lines, the `t` values of all vertices, so frame 2's band lines are frame 1's vertex
`s` values and the reverse. Band lines within `ltol` (m, the cell's length tolerance) of
the one before are one line.
"""
function _grashof_frames(loop::Vector{NTuple{2, T}}, holes::Vector{Vector{NTuple{2, T}}},
                         u::NTuple{2, Float64}, ltol::Float64) where {T <: Real}
    v = (-u[2], u[1])
    segs = ntuple(_ -> Tuple{NTuple{2, T}, NTuple{2, T}, Int}[], 2)
    for (h, l) in enumerate(Iterators.flatten(((loop,), holes)))
        st1 = [(p[1] * u[1] + p[2] * u[2], p[1] * v[1] + p[2] * v[2]) for p in l]
        n = length(l)
        for i in 1:n
            P, Q, id = st1[i], st1[mod1(i + 1, n)], h == 1 ? i : 0
            push!(segs[1], (P, Q, id))
            push!(segs[2], ((P[2], P[1]), (Q[2], Q[1]), id))
        end
    end
    bands = ntuple(k -> (b = sort!(unique!([q[1][2] for q in segs[k]])); b[[true; diff(b) .> ltol]]), 2)
    return segs, bands
end

"""
    _unsupported_zones(segs, bands, types, ltol) -> [(A, (s, t))]

Area (m²) and centroid (frame 1 of [`_grashof_frames`](@ref)) of each connected zone with
no support along either axis (two axes). Pieces of the band overlay: each axis-1 stretch
free at both ends between two band lines (a quadrilateral), cut at frame 2's band lines,
where the crossing stretch can change; a part is unsupported when its crossing stretch
(checked at a point inside it) is free at both ends too. Areas and centroids are
exact polygon integrals of the pieces (`_polygon_area`, `_poly_centroid`); pieces sharing
an edge longer than `ltol` (the band-line tolerance) are one zone.

ENGINEERING JUDGMENT (A-47 3b-7, user, 7 Dec 2026, "New mechanism, option A"): the strip
method gives such a zone no support (no strip through it reaches a beam), as the slab
corner past both beam ends at a building corner. The slab, a two-way plate, carries it to
the corner it hangs from; the model takes it whole to the beam-end node nearest its
centroid (normally the corner column node). The transfer is statics: a rigid zone's load
p·A at its centroid c is a force p·A and a moment p·A·(c − x_node) × (0, 0, −1) at the node,
so the node loads reproduce the zone load's total and its moment about any point exactly.
"""
function _unsupported_zones(segs, bands, types::Vector{Symbol}, ltol::Float64)
    free(k, i) = _grashof_type(types, segs[k][i][3]) === :free
    T = _seg_type(segs[1])
    zones = Tuple{T, NTuple{2, T}}[]
    any(i -> free(1, i), eachindex(segs[1])) || return zones
    s_at(k, i, t) = _seg_s_at_t(segs[k][i], t)
    pieces = Vector{NTuple{2, T}}[]
    for b in 1:(length(bands[1]) - 1)
        t0, t1 = bands[1][b], bands[1][b + 1]
        for (iL, iR) in _strip_stretches(segs[1], (t0 + t1) / 2)
            (free(1, iL) && free(1, iR)) || continue
            L0, L1, R0, R1 = s_at(1, iL, t0), s_at(1, iL, t1), s_at(1, iR, t0), s_at(1, iR, t1)
            lo, hi = min(L0, L1), max(R0, R1)
            cs = [lo; filter(c -> lo + ltol < c < hi - ltol, bands[2]); hi]
            for r in 1:(length(cs) - 1)
                a = (cs[r] + cs[r + 1]) / 2
                # The stretch on the line s = a: sL(t) ≤ a ≤ sR(t), t in [t0, t1].
                ta, tz = t0, t1
                for (s0, s1, left) in ((L0, L1, true), (R0, R1, false))
                    s0 == s1 && continue
                    τ = t0 + (a - s0) / (s1 - s0) * (t1 - t0)
                    (s1 > s0) == left ? (tz = min(tz, τ)) : (ta = max(ta, τ))
                end
                t = (ta + tz) / 2
                crossing = _strip_stretches(segs[2], a)
                x = findfirst(((c, d),) -> s_at(2, c, a) <= t <= s_at(2, d, a), crossing)
                x === nothing && throw(ArgumentError(
                    "strip_split: no crossing strip found at ($a, $t) in the axis frame; this is a defect."))
                c, d = crossing[x]
                (free(2, c) && free(2, d)) || continue
                quad = [(L0, t0), (R0, t0), (R1, t1), (L1, t1)]
                push!(pieces, _clip_halfplane(_clip_halfplane(quad, (cs[r], 0.0), (-1.0, 0.0)),
                                              (cs[r + 1], 0.0), (1.0, 0.0)))
            end
        end
    end
    filter!(P -> _polygon_area(P) > 0, pieces)
    isempty(pieces) && return zones
    # Connected zones: merge the labels of every two pieces that share an edge.
    label = collect(eachindex(pieces))
    for i in eachindex(pieces), j in (i + 1):length(pieces)
        label[i] != label[j] && _pieces_touch(pieces[i], pieces[j], ltol) &&
            replace!(label, label[j] => label[i])
    end
    for l in unique(label)
        A, S = zero(T), (zero(T), zero(T))
        for i in findall(==(l), label)
            a = _polygon_area(pieces[i])
            A += a
            S = S .+ a .* _poly_centroid(pieces[i])
        end
        push!(zones, (A, S ./ A))
    end
    return zones
end

"""True when the loops `P` and `Q` (frame 1) share a stretch longer than `tol` of a
horizontal or vertical edge (band and cut lines are the only edges pieces share)."""
function _pieces_touch(P, Q, tol::Float64)
    for i in eachindex(P), j in eachindex(Q), k in 1:2
        a, b, c, d = P[i], P[mod1(i + 1, length(P))], Q[j], Q[mod1(j + 1, length(Q))]
        all(z -> abs(z[k] - a[k]) <= tol, (b, c, d)) || continue      # one line x_k = const
        o = 3 - k
        min(max(a[o], b[o]), max(c[o], d[o])) - max(min(a[o], b[o]), min(c[o], d[o])) > tol && return true
    end
    return false
end

"""The beam-end node of `beams` nearest the plan point `c` (an unsupported zone's centroid,
area `A`); throws, naming the cell and both nodes, when two are equally near (within 1e-9
relative)."""
function _zone_node(beams, A::Real, c::NTuple{2, Real}, outline)
    nodes = Node[]
    for b in beams, n in (b === nothing ? () : (b.nodeStart, b.nodeEnd))
        any(m -> m === n, nodes) || push!(nodes, n)
    end
    d = [hypot(n.position[1] - c[1], n.position[2] - c[2]) for n in nodes]
    i, j = partialsortperm(d, 1:2)
    xy(n) = (n.position[1], n.position[2])
    d[j] - d[i] <= 1e-9 * d[j] && throw(ArgumentError(
        "strip_split: the unsupported zone of the cell $outline ($A m², centroid $c m) is " *
        "equally near the beam-end nodes at $(xy(nodes[i])) and $(xy(nodes[j])) m; which " *
        "corner carries it is ambiguous."))
    return nodes[i]
end

"""
    _grashof_profile(segs, ivs, sinθ, e, ltol) -> (α, w, tol)

The two-axis width profile (m) on the beamed edge `e` of the counterclockwise loop of
[`_grashof_frames`](@ref), at positions `α` along the edge (0 at its start), and its
interpolation tolerance `tol` (m); `ivs, sinθ` are the edge's two-axis pieces
(`_grashof_pieces(segs, bands, types, e, 2, ltol)`).

On edge `e`, axis k's profile breaks at its own band lines and where either end of the
stretch crosses a band line of the other axis. Between breaks the stretch, its receiving
end, `L_k` (affine in `t`) and, on each part of the stretch between the other axis's band
lines, the crossing stretch and its `L_o` (affine in `a`) are fixed, so the width is a
closed form, smooth: `_grashof_width` for a cantilever, the lever-rule reaction
(`_grashof_first_moment` about the far end, / `L_k`) for a strip supported at both ends
([`_grashof_pieces`](@ref), `_piece_width`).

Nodes: every break of both axes (both one-sided values where they differ), then
bisection until the profile is within `tol/2` of the closed form at the quarter, mid and
three-quarter points of every segment longer than `ltol` along the edge, `tol = 1e-4 ×
peak`, the peak being the largest value seen before refining (at most the true peak); a
segment no longer than `ltol` is accepted as is and misplaces at most (its largest width) ×
`ltol` of load ([`_refine_profile`](@ref)). This is a sampled check against the closed
form, not a proven bound between the checked points.
The half margin covers the variation of w″ along a segment: accepting at `tol` itself
left up to 1.08 × tol between the checked points on random cells, accepting at `tol/2`
at most 0.54 × tol (374 random concave and convex cells, dense comparison with the
independent reference of the tests).
"""
function _grashof_profile(segs, ivs, sinθ, e::Int, ltol::Float64)
    f(Ps, α) = sum(sinθ[k] * _piece_width(segs, k, Ps[k], _edge_t(segs, k, e, α)) for k in 1:2
                   if Ps[k] !== nothing; init = zero(eltype(sinθ)))
    peak = maximum(f(Ps, a + r * (b - a)) for (a, b, Ps) in ivs for r in (0.0, 0.25, 0.5, 0.75, 1.0))
    tol = 1e-4 * peak
    α, w = @inline _refine_profile(f, eltype(sinθ), ivs, tol, _edge_lα(segs, e, ltol))    # inlined: no boxed return
    return α, w, tol
end

"""
    _cantilever_moment_profile(segs, ivs, sinθ, e, dirs, ltol) -> (α, M)

The root moment (per unit length per unit pressure, a global vector, m²) of the
cantilever strips rooted on the beamed edge `e` of the counterclockwise loop of
[`_grashof_frames`](@ref), at positions `α` along the edge; empty when no cantilever is
rooted there. `ivs, sinθ` are the edge's pieces (`_grashof_pieces`, the same ones as the
width with two axes); `dirs[k] = n_k × (0, 0, −1)` for the unit plan direction `n_k`
of axis k's `+s`.

A cantilever strip along axis k with its root on `e` carries `p·s_k(ξ)` at the distance
`ξ` from the root along it (`s_k` the axis-k share, 1 with one axis), so its root
moment per unit strip width is `p ∫₀^a ξ s_k dξ` (`a` its length) about the root, along
`±n_k × d` (`+` when the strip runs in `+s` from its root); per unit edge length × |sin θ_k|,
as the width. Each axis's `∫ ξ s_k dξ` is the closed form `_grashof_first_moment` on the
pieces of `_grashof_pieces`, between the same breaks as the width.

Nodes as for the width ([`_refine_profile`](@ref)): every break, then bisection until the
profile is within `tol/2` of the closed form (in norm) at the quarter points of every
segment longer than `ltol`, `tol = 1e-4 ×` the largest norm seen before refining; a
shorter segment is accepted as is (at most 2 × its largest norm × `ltol` misplaced). A
sampled check, as for the width; where the profile is linear (a constant cantilever
length, one axis) no node is added.
"""
function _cantilever_moment_profile(segs, ivs, sinθ, e::Int, dirs::NTuple{2, NTuple{3, Float64}}, ltol::Float64)
    any(((_, _, Ps),) -> any(P -> P !== nothing && P.whole, Ps), ivs) ||
        return _NO_MOMENT_POSITIONS, _NO_MOMENTS
    T = eltype(sinθ)
    function f(Ps, α)
        M = (zero(T), zero(T), zero(T))
        for k in 1:2
            P = Ps[k]
            (P === nothing || !P.whole) && continue
            sL, sR = _piece_ends(segs, k, P, _edge_t(segs, k, e, α))
            c = sinθ[k] * _piece_first_moment(segs, k, P, sL, sR, true)
            M = M .+ (P.left ? c : -c) .* dirs[k]
        end
        return M
    end
    peak = maximum(_pnorm(f(Ps, a + r * (b - a))) for (a, b, Ps) in ivs for r in (0.0, 0.25, 0.5, 0.75, 1.0))
    peak == 0 && return _NO_MOMENT_POSITIONS, _NO_MOMENTS
    return _refine_profile(f, NTuple{3, T}, ivs, 1e-4 * peak, _edge_lα(segs, e, ltol))
end

"""`t` (frame k) of the point at `α` along segment `e`."""
_edge_t(segs, k, e, α) = ((P, Q, _) = segs[k][e]; P[2] + α * (Q[2] - P[2]))

"""Norm of a profile value (a width or a moment vector)."""
_pnorm(x::Real) = abs(x)
_pnorm(x::Union{Tuple, AbstractVector}) = sqrt(sum(abs2, x))

"""`ltol` (m) as a fraction of segment `e`'s length: the shortest segment
[`_refine_profile`](@ref) refines on that edge."""
_edge_lα(segs, e, ltol) = ((P, Q, _) = segs[1][e]; ltol / hypot(Q[1] - P[1], Q[2] - P[2]))

"""
    _refine_profile(f, V, ivs, tol, lα[, scale]) -> (α, v)

Nodes of the piecewise-linear profile of `f(Ps, α)` (a width, a moment vector, or the
support moments of a strip line, of type `V`) on the elementary intervals
`ivs = [(α0, α1, Ps)]` (those of `_grashof_pieces`, or any sorted, contiguous intervals
of a parameter): both ends of every interval (one node where the one-sided values agree),
then bisection until the profile is within `tol/2` (in norm) of `f` at the quarter, mid
and three-quarter points of every segment longer than `lα` (`ltol`, the cell's length
tolerance, as a fraction of the parameter's length, `_edge_lα`). The quarter points are
the halves' midpoints, so a bisected segment passes its values on. With `scale(Ps, α)` (a
vector like `f`'s) the deviation is measured componentwise divided by it: the strip line
passes its strips' lengths, so the check is on `m/L`, the share `strip_split` makes of
interpolated moments (near a tip `L → 0` would otherwise magnify an error in `m`).

A segment no longer than `ltol` is accepted as is, within `tol/2` or not: the split resolves
nothing below `ltol` (A-47 3b-6). What that costs: the segment's end values are `f`'s, so its
linear interpolant is a convex combination of them and its norm is at most `W`, the largest
norm of `f` on the segment. A width of the half state is ≥ 0, so `f` and the interpolant
both lie in `[0, W]`: they differ by at most `W` at every point, and the load the segment
misplaces is at most `W·ℓ ≤ W·ltol` (`ℓ` its length), its moment about a point `o` at most
`W·ltol·r` (`r` the largest distance from `o` to the segment). A moment vector, or a
moment-corrected width (0092 MT1), can change sign: at most `2W·ltol`. `W` is the true largest value, which the samples can miss (the sampled peak is
not a bound). Every other segment holds `tol/2` at its check points (a sampled check, not a
proven bound between them). The recursion ends: a segment no longer than `ltol` is
accepted and no edge is longer than the bounding-box diagonal, `≤ 10⁶·ltol`, so the depth
is at most about 20.
"""
function _refine_profile(f, ::Type{V}, ivs, tol, lα, scale = nothing) where {V}
    α, v = eltype(V)[], V[]          # eltype: the number type of a width or a moment vector
    dev(Ps, x, d) = scale === nothing ? _pnorm(d) : _pnorm(d ./ scale(Ps, x))
    # Recursion through the argument `r`: a closure that names itself is boxed.
    function refine!(r, Ps, a, fa, m, fm, b, fb)        # m = (a + b) / 2, fm = f(Ps, m)
        l, h = (a + m) / 2, (m + b) / 2
        fl, fh = f(Ps, l), f(Ps, h)
        err = max(dev(Ps, l, fl .- (3 .* fa .+ fb) ./ 4), dev(Ps, m, fm .- (fa .+ fb) ./ 2),
                  dev(Ps, h, fh .- (fa .+ 3 .* fb) ./ 4))
        if err > tol / 2 && b - a > lα
            r(r, Ps, a, fa, l, fl, m, fm)
            r(r, Ps, m, fm, h, fh, b, fb)
        else
            push!(α, b); push!(v, fb)
        end
        return nothing
    end
    # One call per interval: `Ps` (a tuple of unions in `ivs`) is concrete inside it.
    function interval!(Ps, a, b)
        fa = f(Ps, a)
        (isempty(α) || α[end] != a || v[end] != fa) && (push!(α, a); push!(v, fa))
        m = (a + b) / 2
        return refine!(refine!, Ps, a, fa, m, f(Ps, m), b, f(Ps, b))
    end
    for (a, b, Ps) in ivs
        interval!(Ps, a, b)
    end
    return α, v
end

"""`(sL, sR)`: piece `P`'s stretch at `t`."""
_piece_ends(segs, k, P::_GrashofPiece, t) = (_seg_s_at_t(segs[k][P.iL], t), _seg_s_at_t(segs[k][P.iR], t))

"""The axis-k width (m) the edge receives from piece `P` at `t`. A cantilever (`P.whole`):
the share integrated over the stretch (`_grashof_width`, per part between the other axis's
band lines). A strip supported at both ends: its reaction at the edge by the lever rule,
`∫ s_k(a)·ξ_far(a)/L da` (`ξ_far` the distance from the strip's other end, `L` its length;
`_piece_first_moment` about the far end), 0 where the stretch shrinks to nothing."""
function _piece_width(segs, k, P::_GrashofPiece, t)
    o = 3 - k
    sL, sR = _piece_ends(segs, k, P, t)
    P.whole || return sR > sL ? _piece_first_moment(segs, k, P, sL, sR, false) / (sR - sL) : 0.0
    a0 = sL
    W = 0.0
    for j in eachindex(P.co)
        a1 = j < length(P.co) ? clamp(P.cuts[j], a0, sR) : sR
        Lo(a) = _seg_s_at_t(segs[o][P.jR[j]], a) - _seg_s_at_t(segs[o][P.jL[j]], a)
        # ≥ 0 exactly; at a vertex, where the stretch shrinks to nothing, rounding can
        # give −1 ulp (as in one-way, `max.(ws, 0.0)`).
        W += max(0.0, _grashof_width(a1 - a0, sR - sL, P.ck, Lo(a0), Lo(a1), P.co[j]...))
        a0 = a1
    end
    return W
end

"""`∫ ξ s_k ds` (m²) over piece `P`'s stretch `(sL, sR)` (`_piece_ends`), `ξ` the distance
from the stretch's end on the edge (`near`: a cantilever's root) or from its other end
(`!near`: the lever arm of the edge's reaction) (`_grashof_first_moment` per part; share 1
where the crossing strip has no support, `c_o = ∞`, which is every part with one axis)."""
function _piece_first_moment(segs, k, P::_GrashofPiece, sL, sR, near::Bool)
    o = 3 - k
    a0 = sL
    root = P.left == near ? sL : sR
    W = 0.0
    for j in eachindex(P.co)
        a1 = j < length(P.co) ? clamp(P.cuts[j], a0, sR) : sR
        ξ0, ξ1 = abs(a0 - root), abs(a1 - root)
        if isinf(P.co[j][1])
            W += (a1 - a0) * (ξ0 + ξ1) / 2
        else
            Lo(a) = _seg_s_at_t(segs[o][P.jR[j]], a) - _seg_s_at_t(segs[o][P.jL[j]], a)
            W += max(0.0, _grashof_first_moment(a1 - a0, ξ0, ξ1, sR - sL, P.ck, Lo(a0), Lo(a1), P.co[j]...))
        end
        a0 = a1
    end
    return W
end

"""
    _grashof_pieces(segs, bands, types, e, na, ltol) -> (ivs, sinθ)

The pieces of the `na` axes on the beamed edge `e` (see `_grashof_profile`), cut into
elementary intervals `ivs = [(α0, α1, (piece of axis 1, piece of axis 2))]` along the
edge (`nothing` for an axis that runs along the edge or is not used), and `|sin θ|` of
the edge to each axis. An edge runs along an axis only to rounding (`1e-12` m across it;
not `ltol`, see `strip_split`). With one axis the crossing strips are not looked up: each piece
has one part with `c_o = ∞` (share 1).
"""
function _grashof_pieces(segs, bands, types::Vector{Symbol}, e::Int, na::Int, ltol::Float64)
    s_at(k, i, t) = _seg_s_at_t(segs[k][i], t)
    ty(k, i) = _grashof_type(types, segs[k][i][3])
    found(e) = throw(ArgumentError("strip_split: no strip reaches edge $e of the cell; this is a defect."))
    # Pieces per axis on the edge: (α0, α1, piece), and |sin θ| of the edge to the axis.
    T = _seg_type(segs[1])
    pieces = ntuple(_ -> Tuple{T, T, _GrashofPiece{T}}[], 2)
    sinθ = zeros(T, 2)
    # Each axis's stretches between two of its band lines (one list per band), looked up
    # per part below rather than rebuilt.
    bandstretches = ntuple(o -> [_strip_stretches(segs[o], (bands[o][i] + bands[o][i + 1]) / 2)
                                 for i in 1:(na == 2 ? length(bands[o]) - 1 : 0)], 2)
    for k in 1:na
        o = 3 - k
        (sP, tP), (sQ, tQ), _ = segs[k][e]
        abs(tQ - tP) < 1e-12 && continue                     # the edge runs along axis k
        sinθ[k] = abs(tQ - tP) / hypot(sQ - sP, tQ - tP)
        tlo, thi = minmax(tP, tQ)
        # Band lines and crossings within `ltol` of a band end or a stretch end are
        # not breaks: the sliver between them has no strips of its own.
        tb = [tlo; filter(t -> tlo + ltol < t < thi - ltol, bands[k]); thi]
        for b in 1:(length(tb) - 1)
            t0, t1 = tb[b], tb[b + 1]
            tm = (t0 + t1) / 2
            stretches = _strip_stretches(segs[k], tm)
            st = findfirst(((iL, iR),) -> segs[k][iL][3] == e || segs[k][iR][3] == e, stretches)
            st === nothing && found(e)
            iL, iR = stretches[st]
            left = segs[k][iL][3] == e
            whole = ty(k, left ? iR : iL) === :free
            ck = _grashof_c(ty(k, iL), ty(k, iR))
            if na == 1
                α0, α1 = minmax((t0 - tP) / (tQ - tP), (t1 - tP) / (tQ - tP))
                push!(pieces[k], (clamp(α0, 0.0, 1.0), clamp(α1, 0.0, 1.0),
                                  _GrashofPiece{T}((iL, iR, left, whole, ck, T[], [0], [0], [(Inf, 0.0)]))))
                continue
            end
            proto = _GrashofPiece{T}((iL, iR, left, whole, ck, T[], Int[], Int[], NTuple{2, Float64}[]))
            # Where the stretch's ends cross the other axis's band lines.
            tc = [t0, t1]
            for f in 1:2
                f0, f1 = _piece_ends(segs, k, proto, t0)[f], _piece_ends(segs, k, proto, t1)[f]
                for c in bands[o]
                    min(f0, f1) < c < max(f0, f1) || continue
                    t = t0 + (c - f0) / (f1 - f0) * (t1 - t0)
                    t0 + ltol < t < t1 - ltol && push!(tc, t)
                end
            end
            sort!(unique!(tc))
            for q in 1:(length(tc) - 1)
                ta, tz = tc[q], tc[q + 1]
                tz > ta || continue
                tq = (ta + tz) / 2
                lo, hi = _piece_ends(segs, k, proto, tq)
                cuts = filter(c -> lo + ltol < c < hi - ltol, bands[o])
                as = [lo; cuts; hi]
                jL, jR, co = Int[], Int[], NTuple{2, Float64}[]
                for r in 1:(length(as) - 1)
                    am = (as[r] + as[r + 1]) / 2
                    crossing = bandstretches[o][searchsortedlast(bands[o], am)]
                    x = findfirst(((a, b),) -> s_at(o, a, am) <= tq <= s_at(o, b, am), crossing)
                    x === nothing && found(e)
                    a, b = crossing[x]
                    push!(jL, a); push!(jR, b)
                    c = _grashof_c(ty(o, a), ty(o, b))
                    push!(co, (c, (ck / c)^0.25))
                end
                α0, α1 = minmax((ta - tP) / (tQ - tP), (tz - tP) / (tQ - tP))
                push!(pieces[k], (clamp(α0, 0.0, 1.0), clamp(α1, 0.0, 1.0),
                                  _GrashofPiece{T}((iL, iR, left, whole, ck, cuts, jL, jR, co))))
            end
        end
    end
    # Elementary intervals: between consecutive breaks of both axes.
    br = sort!(unique!([0.0; 1.0; [x for k in 1:2 for (a, b, _) in pieces[k] for x in (a, b)]]))
    function on(k, αm)
        x = findfirst(((a, b, _),) -> a <= αm <= b, pieces[k])
        x === nothing && found(e)
        return pieces[k][x][3]
    end
    ivs = Tuple{T, T, NTuple{2, Union{Nothing, _GrashofPiece{T}}}}[]
    for q in 1:(length(br) - 1)
        a, b = br[q], br[q + 1]
        b > a || continue
        αm = (a + b) / 2
        push!(ivs, (a, b, (sinθ[1] > 0 ? on(1, αm) : nothing, sinθ[2] > 0 ? on(2, αm) : nothing)))
    end
    return ivs, sinθ
end

"""
    _clip_halfplane(poly, m, g) -> Vector{NTuple{2,Float64}}

Sutherland-Hodgman clip of the closed loop `poly` to the half-plane
`s(x) = (x − m)·g ≤ 0` (`m` a point of its boundary line, `g` its outward
normal). Valid for non-convex loops.
"""
function _clip_halfplane(poly::Vector{NTuple{2,T}}, m::NTuple{2,Real}, g::NTuple{2,Float64}) where {T <: Real}
    mx, my = m
    dx, dy = g
    s(x) = (x[1] - mx) * dx + (x[2] - my) * dy
    out = NTuple{2,T}[]
    n = length(poly)
    for k in 1:n
        a, b = poly[k], poly[mod1(k + 1, n)]
        sa, sb = s(a), s(b)
        sa <= 0 && push!(out, a)
        if (sa <= 0) != (sb <= 0)
            t = sa / (sa - sb)  # signs differ, so sa ≠ sb
            push!(out, (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])))
        end
    end
    return out
end

"""
Internal: plan coordinates (m) of a beam's start and end nodes.
"""
function _beam_ends_xy(beam::FrameElement)
    s = beam.nodeStart.position::NTuple{3, Float64}   # FrameElement is abstract: pin the type
    e = beam.nodeEnd.position::NTuple{3, Float64}
    return (s[1], s[2]), (e[1], e[2])
end

"""
Internal: length tolerance of the partition, `tol` times the outline's
bounding-box diagonal (at least 1 m).
"""
function _partition_length_tol(polygon::Vector{NTuple{2, Float64}}, tol::Float64)
    xs = (p[1] for p in polygon)
    ys = (p[2] for p in polygon)
    return tol * max(hypot(maximum(xs) - minimum(xs), maximum(ys) - minimum(ys)), 1.0)
end
