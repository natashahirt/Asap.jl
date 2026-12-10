"""Cross product helper: cross of (b-a) x (c-b)."""
function _cross(a, b, c)
    return (b[1]-a[1])*(c[2]-b[2]) - (b[2]-a[2])*(c[1]-b[1])
end

"""
    _event_window(ε, vmax) -> Float64

Time within which two wavefront events are simultaneous: the time in which no
vertex moves more than `ε`, the identity length ([`VertexRegistry`](@ref)), so
an event merged from later leaves every point within identity of where the
later event would have put it. `vmax` is the fastest vertex speed over all the
fronts: the window `τ` is computed once per step and passed to every event
search of that step. Fronts close at relative speed 2, so the window is at
most `ε / 2`, in which they close a gap of `ε`, the widest gap still counted
as contact.
Vertex speed is `1 / sin(φ / 2)` at a corner of angle `φ`, at most 2 for
`φ ≥ 60°`; the tip of a sliver of angle `φ` runs at about `2 / φ`, and taking a
window of `ε / 2` there would carry it far past the earlier event.
"""
_event_window(ε::Float64, vmax::Float64) = ε / max(2.0, vmax)

"""
Compute bisectors and speeds for active vertices (isotropic, all weights = 1).
A vertex on an edge no longer than `ε` (the identity length), or where the front
turns straight back (`|n_in + n_out|` below `_GEOM_RTOL`), does not move.
"""
function _compute_bisectors(pts::Vector{NTuple{2,Float64}}, n::Int, ε::Float64)
    bisectors = Vector{NTuple{2,Float64}}(undef, n)
    speeds = Vector{Float64}(undef, n)
    
    for i in 1:n
        prev_i = mod1(i - 1, n)
        next_i = mod1(i + 1, n)
        
        p_prev = pts[prev_i]
        p_curr = pts[i]
        p_next = pts[next_i]
        
        v_in = (p_curr[1] - p_prev[1], p_curr[2] - p_prev[2])
        v_out = (p_next[1] - p_curr[1], p_next[2] - p_curr[2])
        
        len_in = hypot(v_in...)
        len_out = hypot(v_out...)
        
        if len_in <= ε || len_out <= ε
            bisectors[i] = (0.0, 0.0)
            speeds[i] = 0.0
            continue
        end
        
        v_in = v_in ./ len_in
        v_out = v_out ./ len_out
        
        # Inward normals (90° CCW rotation)
        n_in = (-v_in[2], v_in[1])
        n_out = (-v_out[2], v_out[1])
        
        bx, by = n_in[1] + n_out[1], n_in[2] + n_out[2]
        blen = hypot(bx, by)
        
        if blen < _GEOM_RTOL
            bisectors[i] = (0.0, 0.0)
            speeds[i] = 0.0
        else
            bisectors[i] = (bx / blen, by / blen)
            speeds[i] = 2.0 / blen
        end
    end
    
    return bisectors, speeds
end

# =============================================================================
# Isotropic wavefront with split events
# =============================================================================

"""
    _split_events(pts, bisectors, speeds, ε, τ) -> (t_min, events)

Split events of one CCW wavefront: a reflex vertex `i` reaching the moving
offset of a non-adjacent edge `j` (vertex `j` to `j + 1`) at time `t`.
`events` holds every `(i, j, t, hit)` with `t` within `τ` of `t_min`
(simultaneous: the step's [`_event_window`](@ref)), earliest first. The vertex may start up to `ε`
behind the edge's line and must land within `ε` of the moving edge.
"""
function _split_events(pts::Vector{NTuple{2,Float64}}, bisectors, speeds, ε::Float64, τ::Float64)
    n = length(pts)
    found = Tuple{Int, Int, Float64, NTuple{2,Float64}}[]
    for i in 1:n
        a = pts[mod1(i - 1, n)]
        p = pts[i]
        c = pts[mod1(i + 1, n)]
        _cross(a, p, c) < 0 || continue
        speeds[i] > 0 || continue
        w = bisectors[i] .* speeds[i]
        for j in 1:n
            (j == i || j == mod1(i - 1, n)) && continue
            k = mod1(j + 1, n)
            ea, eb = pts[j], pts[k]
            L = _dist(ea, eb)
            L <= ε && continue
            u = ((eb[1] - ea[1]) / L, (eb[2] - ea[2]) / L)
            nrm = (-u[2], u[1])
            d0 = (p[1] - ea[1]) * nrm[1] + (p[2] - ea[2]) * nrm[2]
            # den: closing speed of vertex and edge (unit-free).
            den = 1.0 - (w[1] * nrm[1] + w[2] * nrm[2])
            (d0 >= -ε && den > _GEOM_RTOL) || continue
            t = max(d0 / den, 0.0)
            hit = (p[1] + w[1] * t, p[2] + w[2] * t)
            # The offset edge at time t runs between its moving end vertices.
            at = pts[j] .+ (bisectors[j] .* (speeds[j] * t))
            bt = pts[k] .+ (bisectors[k] .* (speeds[k] * t))
            span = (bt[1] - at[1]) * u[1] + (bt[2] - at[2]) * u[2]
            s = (hit[1] - at[1]) * u[1] + (hit[2] - at[2]) * u[2]
            (span > ε && -ε <= s <= span + ε) || continue
            push!(found, (i, j, t, hit))
        end
    end
    isempty(found) && return (Inf, found)
    t_min = minimum(e[3] for e in found)
    events = sort!([e for e in found if e[3] <= t_min + τ]; by = e -> e[3])
    return (t_min, events)
end

"""
Drop a vertex where the boundary reverses along the same line.

The walk goes out to that vertex and comes straight back, so the vertex
encloses no area. The two edges touch along the shorter one: that segment
is recorded as the skeleton arc between their faces. The rest runs on from
the vertex before the tip to the vertex after it, with the face of the
longer edge, which it lies on. Zero-length edges are dropped first, so a
reversal across one is still found. A front left with two edges is recorded
as their ridge.

A reversal is a tip within `ε` (the identity length) of the line through its
neighbours that turns back (the two edges point apart). Every edge is longer
than `ε` here, so such a tip encloses no area beyond the identity length.
"""
function _drop_reversals(pts::Vector{NTuple{2,Float64}}, em::Vector{Int},
                         dcel::DCEL, registry::VertexRegistry)
    ε = registry.tol
    pts, em = _drop_tiny_edges(pts, em, ε)
    changed = true
    while changed && length(pts) >= 3
        changed = false
        n = length(pts)
        for i in 1:n
            prev = pts[mod1(i - 1, n)]
            curr = pts[i]
            nxt = pts[mod1(i + 1, n)]
            vin = (curr[1] - prev[1], curr[2] - prev[2])
            vout = (nxt[1] - curr[1], nxt[2] - curr[2])
            lin, lout = hypot(vin...), hypot(vout...)
            vin[1] * vout[1] + vin[2] * vout[2] < 0 || continue
            chord = (nxt[1] - prev[1], nxt[2] - prev[2])
            Lc = hypot(chord...)
            dist = Lc <= ε ? 0.0 :
                abs(chord[1] * (curr[2] - prev[2]) - chord[2] * (curr[1] - prev[1])) / Lc
            dist <= ε || continue
            # Edge `ein` runs prev → curr, edge `i` curr → nxt; a front edge's
            # swept face is on its right. Walking from the tip along edge i,
            # edge i's face is on the right and edge ein's on the left.
            ein = mod1(i - 1, n)
            em[ein] != em[i] && _record_skeleton_arc!(dcel, registry, curr,
                                                      lin <= lout ? prev : nxt, em[ein], em[i])
            lout > lin && (em[ein] = em[i])
            deleteat!(pts, i)
            deleteat!(em, i)
            pts, em = _drop_tiny_edges(pts, em, ε)
            changed = true
            break
        end
    end
    # Two edges left lie on each other: the last contact.
    _record_ridge!(dcel, registry, pts, em)
    return pts, em
end

"""
Drop the zero-length edges of a wavefront: edges no longer than `ε`, the
identity length. Removing edge `k` merges vertices `k` and `k + 1`; the merged
vertex sits between edges `k - 1` and `k + 1`.
"""
function _drop_tiny_edges(pts::Vector{NTuple{2,Float64}}, em::Vector{Int}, ε::Float64)
    pts = copy(pts)
    em = copy(em)
    k = 1
    while length(pts) >= 2 && k <= length(pts)
        if _dist(pts[k], pts[mod1(k + 1, length(pts))]) <= ε
            # Vertex k coincides with k + 1, so it goes with edge k.
            deleteat!(em, k)
            deleteat!(pts, k)
            k = 1
        else
            k += 1
        end
    end
    return pts, em
end

"""
Record a two-vertex wavefront as the ridge between its two edges. Front edge
`em[1]` runs from `pts[1]` to `pts[2]` with its swept face on its right.
"""
function _record_ridge!(dcel, registry, pts, em)
    length(pts) == 2 || return
    em[1] == em[2] && return
    _dist(pts[1], pts[2]) > registry.tol || return
    _record_skeleton_arc!(dcel, registry, pts[1], pts[2], em[2], em[1])
end

"""
    _propagate_isotropic!(dcel, registry, pts, edge_map; max_events)

Shrink the CCW polygon `pts` at unit speed and record the skeleton arcs in
`dcel`. `edge_map[k]` is the face of edge `k` (vertex `k` to `k + 1`).

Edge events remove an edge whose ends meet. Split events cut a front in two
where a reflex vertex reaches another edge of the same front; that edge then
lies in both pieces. Both kinds make the result the straight skeleton of a
concave polygon, not only of a convex one.

Every tolerance comes from `registry.tol`, the identity length `ε`
([`VertexRegistry`](@ref)).
"""
function _propagate_isotropic!(dcel::DCEL, registry::VertexRegistry,
                               pts::Vector{NTuple{2,Float64}}, edge_map::Vector{Int};
                               max_events::Int = 50 * length(pts) + 100)
    ε = registry.tol
    pts, edge_map = _drop_reversals(pts, edge_map, dcel, registry)
    length(pts) < 3 && return dcel
    # A stitched ring can come back clockwise. The shrink walks with the
    # slab on the left, so a clockwise front is reversed, edge faces with it.
    if _polygon_area(pts) < 0
        n0 = length(pts)
        reverse!(pts)
        edge_map = [edge_map[mod1(n0 - i, n0)] for i in 1:n0]
    end
    fronts = [(copy(pts), copy(edge_map))]
    n_events = 0
    while !isempty(fronts)
        fronts = [(p, e) for (fp, em) in fronts
                  for (p, e) in (_drop_reversals(fp, em, dcel, registry),)
                  if length(p) >= 3]
        isempty(fronts) && break
        n_events += 1
        n_events <= max_events || error(
            "straight skeleton: no convergence after $max_events wavefront events")
        motion = map(fronts) do (fp, _)
            _compute_bisectors(fp, length(fp), ε)
        end
        τ = _event_window(ε, maximum(maximum(m[2]) for m in motion))
        t_min = Inf
        for (f, (fp, _)) in enumerate(fronts)
            bis, spd = motion[f]
            tc, _ = _find_all_collapses(fp, length(fp), bis, spd, ε, τ)
            ts, _ = _split_events(fp, bis, spd, ε, τ)
            t_min = min(t_min, tc, ts)
        end
        if t_min == Inf
            shown = length(fronts[1][1]) <= 12 ?
                [(round(p[1]; digits = 3), round(p[2]; digits = 3)) for p in fronts[1][1]] :
                length(fronts[1][1])
            error("straight skeleton: a wavefront has no further event ($shown)")
        end
        next_fronts = Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[]
        for (f, (fp, em)) in enumerate(fronts)
            _step_front!(next_fronts, dcel, registry, fp, em, motion[f]..., t_min, τ)
        end
        fronts = next_fronts
    end
    return dcel
end

"""
    _step_front!(out, dcel, registry, fp, em, bis, spd, t, τ)

Move the front `fp` (edge faces `em`) to time `t`, apply its event there, and
push the pieces with three or more vertices to `out` (a two-vertex piece is
recorded as its ridge). A split event (the first, if several) cuts the front
in two at its hit point; edges collapsing within `τ` (the step's
[`_event_window`](@ref)) of `t` merge their end vertices at the collapse point. Each vertex's arc ends
where the event puts it, the point the next arc starts from: an event merged
from later sits up to a vertex speed times the window from the vertex's
position at `t`, and an arc ending there instead could leave the two more
than the identity length apart.
"""
function _step_front!(out, dcel::DCEL, registry::VertexRegistry, fp, em, bis, spd, t, τ)
    ε = registry.tol
    n = length(fp)
    moved = [(fp[i][1] + bis[i][1] * spd[i] * t,
              fp[i][2] + bis[i][2] * spd[i] * t) for i in 1:n]
    target = copy(moved)
    ts, splits = _split_events(fp, bis, spd, ε, τ)
    pieces = if !isempty(splits) && ts <= t + τ
        i, j, _, hit = splits[1]
        # Vertex i becomes `hit` in both pieces; edge j is in both.
        target[i] = hit
        ring(a, b) = a <= b ? collect(a:b) : vcat(collect(a:n), collect(1:b))
        one = ring(mod1(i + 1, n), j)
        two = ring(mod1(j + 1, n), mod1(i - 1, n))
        [(vcat([hit], moved[one]), vcat([em[i]], em[one])),
         (vcat([hit], moved[two]), vcat([em[j]], em[two]))]
    else
        tc, collapses = _find_all_collapses(fp, n, bis, spd, ε, τ)
        if isempty(collapses) || tc > t + τ
            [(moved, em)]
        else
            cset = Set(c[1] for c in collapses)
            cpt = Dict(c[1] => c[2] for c in collapses)
            # A vertex on a collapsing edge goes to the collapse point of the
            # last edge in its run of collapsing edges, the point the new
            # front keeps; if the whole front collapses, to one point.
            for v in 1:n
                (v in cset || mod1(v - 1, n) in cset) || continue
                e, k = v, 0
                while e in cset && k < n
                    e, k = mod1(e + 1, n), k + 1
                end
                target[v] = k == n ? collapses[1][2] : cpt[mod1(e - 1, n)]
            end
            if length(cset) == n
                Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[]
            else
                np, nem, _ = _build_collapsed_polygon_weighted(moved, em, ones(n), n, cset, cpt)
                [(np, nem)]
            end
        end
    end
    for i in 1:n
        _record_skeleton_arc!(dcel, registry, fp[i], target[i], em[mod1(i - 1, n)], em[i])
    end
    for (pp, pe) in pieces
        pp, pe = _drop_tiny_edges(pp, pe, ε)
        if length(pp) >= 3
            push!(out, (pp, pe))
        else
            _record_ridge!(dcel, registry, pp, pe)
        end
    end
    return out
end

