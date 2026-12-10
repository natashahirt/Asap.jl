# A supported hole (a beam ring) is a second wavefront. Its edges move into
# the slab at the same unit speed as the outer boundary, and the straight
# skeleton is where those fronts meet. A free opening is not a wavefront:
# the caller still cuts it out of the area, and it carries nothing.

"""Clockwise hole front. Edge `j` of `loop`, as given, keeps face id `id0 + j`."""
function _cw_hole_front(loop::Vector{NTuple{2,Float64}}, id0::Int)
    nh = length(loop)
    if _polygon_area(loop) > 0
        pts = reverse(loop)
        # reverse(loop) walks each given edge backwards. Edge i of `pts`
        # is given edge mod1(nh - i, nh).
        em = Int[id0 + mod1(nh - i, nh) for i in 1:nh]
    else
        pts = copy(loop)
        em = collect((id0 + 1):(id0 + nh))
    end
    return pts, em
end

"""Boundary halfedges of one clockwise hole. The face sits on the left."""
function _add_hole_boundary!(dcel::DCEL, registry::VertexRegistry, pts, em)
    vs = Int[get_or_create_vertex!(registry, p) for p in pts]
    n = length(pts)
    for i in 1:n
        create_halfedge_pair!(dcel, vs[i], vs[mod1(i + 1, n)], em[i], 0)
    end
    return
end

_rot_front(pts, em, k) = k == 1 ? (pts, em) :
    (vcat(pts[k:end], pts[1:(k - 1)]), vcat(em[k:end], em[1:(k - 1)]))

"""Frame of front edge `i`, or `nothing` if it is no longer than `ε`."""
function _edge_frame(pts, i, ε)
    a = pts[i]
    b = pts[mod1(i + 1, length(pts))]
    dx, dy = b[1] - a[1], b[2] - a[2]
    L = hypot(dx, dy)
    L <= ε && return nothing
    return (a = a, b = b, u = (dx / L, dy / L), n = (-dy / L, dx / L), L = L)
end

"""
Time until two anti-parallel edges meet, or `Inf`. The edges face each other,
both ends of B are more than `ε` (the identity length) ahead of A, a gap of `ε`
or less being contact already, and B is parallel to A: its ends' gaps differ by
`ε` or less. At the meeting time the moving edges must overlap along the line
by more than `ε`, as [`_line_overlap`](@ref) then requires; otherwise they pass
beside each other.
"""
function _edge_meet_time(ptsA, i, motA, ptsB, j, motB, ε)
    ea = _edge_frame(ptsA, i, ε)
    eb = _edge_frame(ptsB, j, ε)
    (ea === nothing || eb === nothing) && return Inf
    ea.n[1] * eb.n[1] + ea.n[2] * eb.n[2] < 0 || return Inf
    g1 = (eb.a[1] - ea.a[1]) * ea.n[1] + (eb.a[2] - ea.a[2]) * ea.n[2]
    g2 = (eb.b[1] - ea.a[1]) * ea.n[1] + (eb.b[2] - ea.a[2]) * ea.n[2]
    (g1 > ε && g2 > ε) || return Inf
    abs(g1 - g2) > ε && return Inf
    t = (g1 + g2) / 4
    # Position along A's direction of vertex k of a front at time t.
    s(pts, (bis, spd), k) = (pts[k][1] + bis[k][1] * spd[k] * t - ea.a[1]) * ea.u[1] +
                            (pts[k][2] + bis[k][2] * spd[k] * t - ea.a[2]) * ea.u[2]
    a1, a2 = s(ptsA, motA, i), s(ptsA, motA, mod1(i + 1, length(ptsA)))
    b1, b2 = s(ptsB, motB, j), s(ptsB, motB, mod1(j + 1, length(ptsB)))
    min(max(a1, a2), max(b1, b2)) - max(min(a1, a2), min(b1, b2)) > ε || return Inf
    return t
end

function _earliest_edge_meet(fronts, motions, ε)
    t = Inf
    for a in eachindex(fronts), b in (a + 1):length(fronts)
        pa, pb = fronts[a][1], fronts[b][1]
        for i in eachindex(pa), j in eachindex(pb)
            t = min(t, _edge_meet_time(pa, i, motions[a], pb, j, motions[b], ε))
        end
    end
    return t
end

"""
Overlap of two anti-parallel edges that already occupy the same line: both ends
of B within `tol` of A's line, `tol` being the identity length `ε` (contact).
"""
function _line_overlap(ptsA, i, ptsB, j, tol::Float64)
    ea = _edge_frame(ptsA, i, tol)
    eb = _edge_frame(ptsB, j, tol)
    (ea === nothing || eb === nothing) && return nothing
    ea.n[1] * eb.n[1] + ea.n[2] * eb.n[2] < 0 || return nothing
    g1 = (eb.a[1] - ea.a[1]) * ea.n[1] + (eb.a[2] - ea.a[2]) * ea.n[2]
    g2 = (eb.b[1] - ea.a[1]) * ea.n[1] + (eb.b[2] - ea.a[2]) * ea.n[2]
    max(abs(g1), abs(g2)) > tol && return nothing
    s(p) = (p[1] - ea.a[1]) * ea.u[1] + (p[2] - ea.a[2]) * ea.u[2]
    lo = max(0.0, min(s(eb.a), s(eb.b)))
    hi = min(ea.L, max(s(eb.a), s(eb.b)))
    hi - lo < tol && return nothing
    plo = (ea.a[1] + ea.u[1] * lo, ea.a[2] + ea.u[2] * lo)
    phi = (ea.a[1] + ea.u[1] * hi, ea.a[2] + ea.u[2] * hi)
    contained = lo <= tol && hi >= ea.L - tol
    contains = s(eb.a) >= -tol && s(eb.a) <= ea.L + tol &&
               s(eb.b) >= -tol && s(eb.b) <= ea.L + tol
    return (plo = plo, phi = phi, a_contains_b = contains, b_contains_a = contained)
end

function _coincident_pairs(fronts, tol::Float64)
    pairs = Tuple{Int,Int,Int,Int}[]
    used = Set{Tuple{Int,Int}}()
    for a in eachindex(fronts), b in (a + 1):length(fronts)
        pa, pb = fronts[a][1], fronts[b][1]
        for i in eachindex(pa), j in eachindex(pb)
            ((a, i) in used || (b, j) in used) && continue
            _line_overlap(pa, i, pb, j, tol) === nothing && continue
            push!(pairs, (a, i, b, j))
            push!(used, (a, i), (b, j))
        end
    end
    return pairs
end

function _covers_all(fronts, pairs)
    used = [Set{Int}() for _ in fronts]
    for (a, i, b, j) in pairs
        push!(used[a], i)
        push!(used[b], j)
    end
    return all(f -> length(used[f]) == length(fronts[f][1]), eachindex(fronts))
end

"""
Record the contact and drop both fronts when every edge has met its partner.
Walking against edge A's direction leaves A's face on the left.
"""
function _consume_pairs!(dcel, registry, fronts, pairs)
    for (a, i, b, j) in pairs
        pa, ea = fronts[a]
        a1, a2 = pa[i], pa[mod1(i + 1, length(pa))]
        _record_skeleton_arc!(dcel, registry, a2, a1, ea[i], fronts[b][2][j])
    end
    return Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[]
end

"""
Splice the shorter edge's front into the longer edge's front along their
overlap. The shorter edge is removed; the longer edge keeps a stub on each
side that still has length, with the same face id.
"""
function _stitch_overlap(longer, il, shorter, is_, dcel, registry)
    ε = registry.tol
    pa, ea = _rot_front(longer[1], longer[2], il)
    pb, eb = _rot_front(shorter[1], shorter[2], is_)
    ov = _line_overlap(pa, 1, pb, 1, ε)
    ov === nothing && error("beam-ring wavefronts were paired where their edges do not meet")
    ov.a_contains_b || error(
        "a beam ring met a slab edge in a partial overlap the skeleton does not stitch")
    # Against A's direction: A's face on the left, B's face on the right.
    _record_skeleton_arc!(dcel, registry, ov.phi, ov.plo, ea[1], eb[1])

    s(p) = begin
        ea1 = _edge_frame(pa, 1, ε)
        (p[1] - ea1.a[1]) * ea1.u[1] + (p[2] - ea1.a[2]) * ea1.u[2]
    end
    at_lo_is_b2 = abs(s(pb[2]) - s(ov.plo)) <= abs(s(pb[1]) - s(ov.plo))
    chain = vcat(pb[2:end], pb[1:1])
    chain_em = eb[2:end]
    if !at_lo_is_b2
        reverse!(chain)
        reverse!(chain_em)
    end

    segs = Tuple{NTuple{2,Float64}, NTuple{2,Float64}, Int}[]
    add(p, q, f) = _dist(p, q) > ε && push!(segs, (p, q, f))
    add(pa[1], ov.plo, ea[1])
    for k in 1:(length(chain) - 1)
        add(chain[k], chain[k + 1], chain_em[k])
    end
    add(ov.phi, pa[2], ea[1])
    for k in 2:(length(pa) - 1)
        add(pa[k], pa[k + 1], ea[k])
    end
    add(pa[end], pa[1], ea[end])
    isempty(segs) && return (NTuple{2,Float64}[], Int[])

    return _join_segments(segs, "beam-ring stitch", ε)
end

"""
Join segments `(p, q, face)` end to end into one closed front. A front may
pass through its start point more than once; only the last segment closes it.
Each segment starts, and the last ends, within `ε` (the identity length) of
where the front is, or this throws.
"""
function _join_segments(segs, what::AbstractString, ε::Float64)
    pts = NTuple{2,Float64}[segs[1][1]]
    em = Int[]
    for (p, q, f) in segs
        _dist(pts[end], p) > ε && error("$what left a gap in the wavefront")
        push!(em, f)
        push!(pts, q)
    end
    _dist(pop!(pts), pts[1]) > ε && error("$what did not close the wavefront")
    return _drop_tiny_edges(pts, em, ε)
end

function _move_fronts!(dcel, registry, fronts, motions, t)
    out = Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[]
    for (f, (pts, em)) in enumerate(fronts)
        bis, spd = motions[f]
        n = length(pts)
        moved = NTuple{2,Float64}[(pts[i][1] + bis[i][1] * spd[i] * t,
                                   pts[i][2] + bis[i][2] * spd[i] * t) for i in 1:n]
        for i in 1:n
            _record_skeleton_arc!(dcel, registry, pts[i], moved[i],
                                  em[mod1(i - 1, n)], em[i])
        end
        push!(out, (moved, em))
    end
    return out
end

"""
A vertex of one front hitting another front's edge: the vertex starts more than
`ε` (the identity length) off the edge's line and lands on the moving edge,
its ends included (within `ε`), so a vertex meeting a vertex head-on is a hit.
"""
function _earliest_vertex_hit(fronts, motions, ε)
    best_t = Inf
    best = (0, 0, 0, 0, (0.0, 0.0))
    for a in eachindex(fronts)
        pa = fronts[a][1]
        bis, spd = motions[a]
        for i in eachindex(pa)
            spd[i] > 0 || continue
            w = bis[i] .* spd[i]
            p = pa[i]
            for b in eachindex(fronts)
                a == b && continue
                pb = fronts[b][1]
                bisb, spdb = motions[b]
                for j in eachindex(pb)
                    k = mod1(j + 1, length(pb))
                    ea, ebpt = pb[j], pb[k]
                    L = _dist(ea, ebpt)
                    L <= ε && continue
                    u = ((ebpt[1] - ea[1]) / L, (ebpt[2] - ea[2]) / L)
                    nrm = (-u[2], u[1])
                    d0 = (p[1] - ea[1]) * nrm[1] + (p[2] - ea[2]) * nrm[2]
                    # den: closing speed of vertex and edge (unit-free).
                    den = 1.0 - (w[1] * nrm[1] + w[2] * nrm[2])
                    (d0 > ε && den > _GEOM_RTOL) || continue
                    t = d0 / den
                    t < best_t || continue
                    hit = (p[1] + w[1] * t, p[2] + w[2] * t)
                    at = pb[j] .+ (bisb[j] .* (spdb[j] * t))
                    bt = pb[k] .+ (bisb[k] .* (spdb[k] * t))
                    span = (bt[1] - at[1]) * u[1] + (bt[2] - at[2]) * u[2]
                    s = (hit[1] - at[1]) * u[1] + (hit[2] - at[2]) * u[2]
                    (span > ε && -ε <= s <= span + ε) || continue
                    best_t = t
                    best = (a, i, b, j, hit)
                end
            end
        end
    end
    return (t = best_t, a = best[1], ia = best[2], b = best[3], jb = best[4], hit = best[5])
end

"""Insert front A's vertex into the interior of front B's edge, one wavefront."""
function _merge_vertex_hit(A, ia, B, jb, hit, ε)
    pb, eb = _rot_front(B[1], B[2], jb)
    pa, ea = _rot_front(A[1], A[2], ia)
    na, nb = length(pa), length(pb)
    segs = Tuple{NTuple{2,Float64}, NTuple{2,Float64}, Int}[]
    add(p, q, f) = _dist(p, q) > ε && push!(segs, (p, q, f))
    add(pb[1], hit, eb[1])
    add(hit, pa[2], ea[1])
    for k in 2:(na - 1)
        add(pa[k], pa[k + 1], ea[k])
    end
    add(pa[na], hit, ea[na])
    add(hit, pb[2], eb[1])
    for k in 2:(nb - 1)
        add(pb[k], pb[k + 1], eb[k])
    end
    add(pb[nb], pb[1], eb[nb])
    return _join_segments(segs, "beam-ring vertex hit", ε)
end

function _earliest_intra(fronts, motions, ε)
    t = Inf
    for (f, (pts, _)) in enumerate(fronts)
        length(pts) < 3 && continue
        bis, spd = motions[f]
        tc, _ = _find_all_collapses(pts, length(pts), bis, spd, ε)
        ts, _ = _split_events(pts, bis, spd, ε)
        t = min(t, tc, ts)
    end
    return t
end

"""Move every front to `t` and apply the intra-front event on each one."""
function _apply_intra(dcel, registry, fronts, motions, t)
    out = Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[]
    for (f, (fp, em)) in enumerate(fronts)
        _step_front!(out, dcel, registry, fp, em, motions[f]..., t)
    end
    return out
end

"""
Cut front edge `i` at `points` that lie on it.

Each piece keeps the edge's face id. A point within `ε` (the identity length)
of an endpoint, or of a cut already made, is not a cut. Returns the same front
when nothing was inserted.
"""
function _split_front_edge(front, i::Int, points, ε::Float64)
    pts, em = front
    n = length(pts)
    ea = _edge_frame(pts, i, ε)
    ea === nothing && return front
    fracs = Float64[]
    for p in points
        s = (p[1] - ea.a[1]) * ea.u[1] + (p[2] - ea.a[2]) * ea.u[2]
        t = s / ea.L
        ε < s < ea.L - ε && all(f -> abs(t - f) * ea.L > ε, fracs) && push!(fracs, t)
    end
    sort!(fracs)
    isempty(fracs) && return front
    a, b = pts[i], pts[mod1(i + 1, n)]
    mids = [(a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])) for t in fracs]
    new_pts = NTuple{2, Float64}[]
    new_em = Int[]
    for k in 1:n
        push!(new_pts, pts[k])
        if k == i
            append!(new_pts, mids)
            for _ in 1:(length(mids) + 1)
                push!(new_em, em[i])
            end
        else
            push!(new_em, em[k])
        end
    end
    return (new_pts, new_em)
end

"""
    _ring_along(a, b, loop, ε)

Whether the beam ring `loop` runs along the whole segment `a`–`b`: cut at the
feet of the ring's vertices, every piece of the segment has both ends within
`ε` of one ring edge (so all of it is, the distance to a segment being convex).
"""
function _ring_along(a::NTuple{2,Float64}, b::NTuple{2,Float64},
                     loop::Vector{NTuple{2,Float64}}, ε::Float64)
    r = (b[1] - a[1], b[2] - a[2])
    L2 = r[1]^2 + r[2]^2
    ts = sort!([0.0; 1.0; [t for q in loop
                           for t in (((q[1] - a[1]) * r[1] + (q[2] - a[2]) * r[2]) / L2,) if 0 < t < 1]])
    at(t) = (a[1] + t * r[1], a[2] + t * r[2])
    nl = length(loop)
    return all(any(max(_point_segment_distance(at(ts[k]), loop[j], loop[mod1(j + 1, nl)]),
                       _point_segment_distance(at(ts[k + 1]), loop[j], loop[mod1(j + 1, nl)])) <= ε
                   for j in 1:nl) for k in 1:length(ts) - 1)
end

"""
Shrink the outer front and each hole front together.

An edge of one front meeting an edge of another is removed and the fronts
are joined along that contact. A vertex hitting another front's edge or
vertex joins the fronts at that point. Every contact present after an event,
or at the start (loops that touch), is joined before time moves on
([`_join_contacts`](@ref)). With one front left, the ordinary skeleton
finishes it. Every tolerance comes from `registry.tol`, the identity length
`ε` ([`VertexRegistry`](@ref)); events within [`_event_window`](@ref)`(ε)`
are simultaneous.
"""
function _propagate_with_holes!(dcel::DCEL, registry::VertexRegistry,
                                outer_pts::Vector{NTuple{2,Float64}}, outer_em::Vector{Int},
                                hole_fronts)
    ε = registry.tol
    τ = _event_window(ε)
    fronts = Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[(copy(outer_pts), copy(outer_em))]
    for (pts, em) in hole_fronts
        push!(fronts, (copy(pts), copy(em)))
    end
    # Event bound. The skeleton of a floor of n vertices with h rings is a
    # planar graph with one face per input edge; by Euler's formula it has
    # n - 2 + 2h nodes of degree 3 (a node of higher degree stands for several
    # and lowers the count). Each event at t > 0 makes at least one node, and
    # each event at t = 0 changes the fronts (checked below); twice the node
    # count bounds both. Measured: 600 events for 200 rings (n + 2h = 1204).
    n = length(outer_pts) + sum(length(p) for (p, _) in hole_fronts)
    max_events = 2 * (n + 2 * length(hole_fronts))
    n_events = 0
    prev_event = nothing    # (kind, time, fronts before it)
    while true
        # A front that turns straight back on itself (a split piece whose
        # incoming edge lies on the edge it split) loses the spike, as in
        # `_propagate_isotropic!`; then fronts in contact now (at the start:
        # loops that touch) are joined before time moves on.
        fronts = [(p, e) for (fp, em) in fronts
                  for (p, e) in (_drop_reversals(fp, em, dcel, registry),) if length(p) >= 3]
        fronts = _join_contacts(dcel, registry, fronts)
        if prev_event !== nothing
            # Every event makes progress: fronts due to meet are joined (one
            # front fewer); an intra-front event changes its front.
            kind, t, before = prev_event
            done = kind === :intra ? fronts != before : length(fronts) < length(before)
            done || error("straight skeleton: a $kind at t = $t made no progress " *
                          "($(length(before)) fronts of $(map(f -> length(f[1]), before)) vertices)")
        end
        if length(fronts) <= 1
            if length(fronts) == 1 && length(fronts[1][1]) >= 3
                _propagate_isotropic!(dcel, registry, fronts[1][1], fronts[1][2])
            elseif length(fronts) == 1
                _record_ridge!(dcel, registry, fronts[1][1], fronts[1][2])
            end
            return dcel
        end
        n_events += 1
        n_events <= max_events || error(
            "straight skeleton: more than $max_events wavefront events, twice the skeleton's " *
            "node bound for $n vertices and $(length(hole_fronts)) beam rings " *
            "($(length(fronts)) fronts of $(map(f -> length(f[1]), fronts)) vertices left)")
        motions = [_compute_bisectors(fp, length(fp), ε) for (fp, _) in fronts]
        t_edge = _earliest_edge_meet(fronts, motions, ε)
        hit = _earliest_vertex_hit(fronts, motions, ε)
        t_in = _earliest_intra(fronts, motions, ε)
        isfinite(min(t_edge, hit.t, t_in)) ||
            error("straight skeleton: a beam ring's wavefront has no further event")
        before = fronts
        if t_edge <= hit.t + τ && t_edge <= t_in + τ
            fronts = _move_fronts!(dcel, registry, fronts, motions, t_edge)
            prev_event = (:edge_meet, t_edge, before)
        elseif hit.t <= t_in + τ
            fronts = _move_fronts!(dcel, registry, fronts, motions, hit.t)
            prev_event = (:vertex_hit, hit.t, before)
        else
            fronts = _apply_intra(dcel, registry, fronts, motions, t_in)
            prev_event = (:intra, t_in, before)
        end
    end
end

"""
Join every pair of fronts in contact now, until none is: two edges on one line
([`_coincident_pairs`](@ref)) are stitched, or all consumed when every edge has
met its partner; a vertex on another front's edge ([`_vertex_on_edge`](@ref))
is merged into it. An event can bring more than two fronts into contact at
once (two beam rings meeting the outer front together), and each join is one
pair, so this repeats; each join leaves one front fewer.

A vertex joined at another front's vertex moves on to it, up to √2 ε; the
faces beside its two edges change by at most a triangle of that height on each
edge, ½ √2 ε (ℓ₁ + ℓ₂), below the balance tolerance 1e-6 × floor area (about
1.6e-5 m² in a 20 × 12 m bay with ε = 2.3e-6 m, against 2.1e-4 m²
for its 212 m² floor).
"""
function _join_contacts(dcel, registry, fronts)
    ε = registry.tol
    while length(fronts) >= 2
        pairs = _coincident_pairs(fronts, ε)
        if !isempty(pairs)
            _covers_all(fronts, pairs) && return _consume_pairs!(dcel, registry, fronts, pairs)
            a, i, b, j = pairs[1]
            ov_ab = _line_overlap(fronts[a][1], i, fronts[b][1], j, ε)
            # Each edge sticks out past the other. Cut both at the overlap
            # so the contained stitch meets two equal edges. The fronts
            # are already on the contact line, so the pair is recomputed
            # here rather than on the next event.
            if !ov_ab.a_contains_b && !ov_ab.b_contains_a
                fa = _split_front_edge(fronts[a], i, (ov_ab.plo, ov_ab.phi), ε)
                fb = _split_front_edge(fronts[b], j, (ov_ab.plo, ov_ab.phi), ε)
                if fa === fronts[a] && fb === fronts[b]
                    error("a beam ring met a slab edge in a partial overlap the skeleton does not stitch")
                end
                fronts[a] = fa
                fronts[b] = fb
                pairs = _coincident_pairs(fronts, ε)
                isempty(pairs) && error(
                    "straight skeleton: splitting a partial overlap left no coincident edges")
                a, i, b, j = pairs[1]
                ov_ab = _line_overlap(fronts[a][1], i, fronts[b][1], j, ε)
            end
            longer, il, shorter, is_ = ov_ab.a_contains_b ?
                (fronts[a], i, fronts[b], j) : (fronts[b], j, fronts[a], i)
            joined = _stitch_overlap(longer, il, shorter, is_, dcel, registry)
        else
            hit = _vertex_on_edge(fronts, ε)
            hit === nothing && return fronts
            a, ia, b, jb, pt = hit
            # A vertex meeting another front's vertex moves on to it (up to
            # √2 ε): its arc ends there, where the joined front goes on from.
            pa, ea = fronts[a]
            na = length(pa)
            _record_skeleton_arc!(dcel, registry, pa[ia], pt, ea[mod1(ia - 1, na)], ea[ia])
            joined = _merge_vertex_hit(fronts[a], ia, fronts[b], jb, pt, ε)
        end
        keep = [fronts[k] for k in eachindex(fronts) if k != a && k != b]
        length(joined[1]) >= 3 && push!(keep, joined)
        fronts = keep
    end
    return fronts
end

"""
A vertex of one front in contact with another front: within `ε` (the identity
length) of the line of one of its edges and at most `ε` past the edge's ends,
the box [`_earliest_vertex_hit`](@ref) lands a hit in. Against each edge a
vertex is in this box (contact), more than `ε` in front of the edge's line
(where that search looks), or not at the edge, so no vertex near an edge is
missed by both, at a corner as along an edge. Within
`ε` of an end the contact is at that end vertex. Returns `(a, i, b, j, pt)`:
vertex `i` of front `a` meets front `b` at `pt` on edge `j` (`pt` is edge
`j`'s start for a contact at a vertex).

Two fronts touching at a point are in contact only if the slab on their left
lies on both sides there: their wedges at the point overlap
([`_wedges_overlap`](@ref)). The two pieces of a split share the split point
with disjoint wedges; they are apart.
"""
function _vertex_on_edge(fronts, ε)
    for a in eachindex(fronts), b in eachindex(fronts)
        a == b && continue
        pa, pb = fronts[a][1], fronts[b][1]
        for i in eachindex(pa), j in eachindex(pb)
            k = mod1(j + 1, length(pb))
            ea, eb = pb[j], pb[k]
            L = _dist(ea, eb)
            L <= ε && continue
            u = ((eb[1] - ea[1]) / L, (eb[2] - ea[2]) / L)
            nrm = (-u[2], u[1])
            p = pa[i]
            d = (p[1] - ea[1]) * nrm[1] + (p[2] - ea[2]) * nrm[2]
            abs(d) > ε && continue
            s = (p[1] - ea[1]) * u[1] + (p[2] - ea[2]) * u[2]
            -ε <= s <= L + ε || continue
            jb, pt, wb = if ε < s < L - ε
                (j, p, (u, (-u[1], -u[2])))
            elseif s <= ε
                (j, ea, _front_wedge(pb, j))
            else
                (k, eb, _front_wedge(pb, k))
            end
            _wedges_overlap(_front_wedge(pa, i), wb) || continue
            return (a, i, b, jb, pt)
        end
    end
    return nothing
end

"""
Wedge of front vertex `k`: the directions to its next and previous vertices.
The slab on the front's left lies counterclockwise from the first to the second.
"""
function _front_wedge(pts, k)
    n = length(pts)
    p, q, r = pts[k], pts[mod1(k + 1, n)], pts[mod1(k - 1, n)]
    return ((q[1] - p[1], q[2] - p[2]), (r[1] - p[1], r[2] - p[2]))
end

"""
Whether two wedges `(start, end)` at one point, each running counterclockwise
from its start direction to its end direction, share an interior direction:
one's start lies inside the other, or both start along one direction.
Directions closer than `_GEOM_RTOL` (rad) are one direction.
"""
function _wedges_overlap(wa, wb)
    ccw(x, y) = mod(atan(x[1] * y[2] - x[2] * y[1], x[1] * y[1] + x[2] * y[2]), 2π)
    inside(w, d) = _GEOM_RTOL < ccw(w[1], d) < ccw(w[1], w[2]) - _GEOM_RTOL
    same_start = min(ccw(wa[1], wb[1]), ccw(wb[1], wa[1])) <= _GEOM_RTOL
    return inside(wa, wb[1]) || inside(wb, wa[1]) || same_start
end

"""
Tributary polygons of the ring edges. `rings` holds each ring wavefront face
as `(face id, ring edge numbers, chain)`; a chain's face is cut per edge
([`split_collinear_face`](@ref)). Each piece loses its part inside the free
openings `holes`, as the outer edges' pieces do (a free opening next to a ring
lies in the ring's swept face).
"""
function _ring_tributaries(dcel::DCEL, pts_orig, rings,
                           ends::Vector{NTuple{2, NTuple{2,Float64}}}, ε::Float64, holes)
    out = TributaryPolygon[]
    m = length(pts_orig)
    for (face, ks, chain_pts) in rings
        poly = extract_face_polygon_by_edges(dcel, face)
        pieces = length(poly) < 3 ? [poly for _ in ks] : split_collinear_face(poly, chain_pts, ε)
        for (k, p) in zip(ks, pieces)
            area = length(p) < 3 ? 0.0 : abs(_polygon_area(p))
            push!(out, _make_tributary_with_depths(m + k, p, pts_orig, area, 0.0; ends = ends[k],
                                                   holes = holes))
        end
    end
    return out
end

function _outer_and_ring_lengths(pts_orig, ends)
    n = length(pts_orig)
    L = Float64[hypot(pts_orig[mod1(i + 1, n)][1] - pts_orig[i][1],
                      pts_orig[mod1(i + 1, n)][2] - pts_orig[i][2]) for i in 1:n]
    for (a, b) in ends
        push!(L, hypot(b[1] - a[1], b[2] - a[2]))
    end
    return L
end
