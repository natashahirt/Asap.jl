# =============================================================================
# One-Way Directed Tributary Areas
# =============================================================================

"""
    _one_way_profiles(loop, holes, axis, weights) -> [(positions, widths)]

The width profile (m) of each edge of the counterclockwise `loop` under the one-way
partition along `axis`, with the `holes` as free openings. Each strip across the axis runs
between two edges and is split between them in the ratio of their `weights` (half each at
equal weights); a strip ending on an edge of weight 0 or on a hole goes wholly to its other
end, and a strip with no carrying end throws. Generic in the coordinate type, so
[`strip_split_tangent`](@ref) runs it in dual numbers; every comparison is on values.
"""
function _one_way_profiles(pts_orig::Vector{NTuple{2, T}}, hole_loops::Vector{Vector{NTuple{2, T}}},
                           axis::AbstractVector{<:Real}, w::Vector{Float64}) where {T <: Real}
    m = length(pts_orig)
    # u = load direction, n = perpendicular (sweep direction). The sign of n does not
    # change the split: each stretch goes to its ends by `s`; `t` only orders the strips.
    vx, vy = Float64(axis[1]), Float64(axis[2])
    u = (vx / hypot(vx, vy), vy / hypot(vx, vy))
    n = (-u[2], u[1])
    pts_st = [_to_st(p, u, n) for p in pts_orig]
    holes_st = [NTuple{2,T}[_to_st(p, u, n) for p in h] for h in hole_loops]

    # Boundary segments in (s, t): outer edge i has id i; a hole edge has id 0 (free).
    segs = Tuple{NTuple{2,T}, NTuple{2,T}, Int}[]
    for i in 1:m
        push!(segs, (pts_st[i], pts_st[mod1(i + 1, m)], i))
    end
    for h in holes_st, j in eachindex(h)
        push!(segs, (h[j], h[mod1(j + 1, length(h))], 0))
    end

    # Strip boundaries: every vertex, and every place an opening crosses the
    # outline or another opening, so each strip has one arrangement of stretches.
    swap(loop) = NTuple{2,T}[(p[2], p[1]) for p in loop]
    t_lo = minimum(p[2] for p in pts_st)
    t_hi = maximum(p[2] for p in pts_st)
    t_all = T[p[2] for p in pts_st]
    for (k, h) in enumerate(holes_st)
        append!(t_all, (p[2] for p in h))
        append!(t_all, _crossing_xs(swap(pts_st), swap(h), 0.0))
        for h2 in holes_st[k+1:end]
            append!(t_all, _crossing_xs(swap(h), swap(h2), 0.0))
        end
    end
    t_vals = sort!(unique!(clamp.(t_all, t_lo, t_hi)))
    none() = (T[0.0, 1.0], T[0.0, 0.0])
    length(t_vals) < 2 && return [none() for _ in 1:m]

    edge_areas = zeros(T, m)
    edge_pieces = [NTuple{4,T}[] for _ in 1:m]  # (α0, w0, α1, w1) along the edge
    holds(e) = e > 0 && w[e] > 1e-12
    function credit!(e, d0, d1, t0, t1)
        (d0 > 1e-12 || d1 > 1e-12) || return
        edge_areas[e] += (d0 + d1) / 2 * (t1 - t0)
        (sa, ta), (sb, tb) = pts_st[e], pts_st[mod1(e + 1, m)]
        Δt = tb - ta
        k = abs(Δt) / hypot(sb - sa, Δt)
        push!(edge_pieces[e], ((t0 - ta) / Δt, d0 * k, (t1 - ta) / Δt, d1 * k))
    end

    for k in 1:(length(t_vals) - 1)
        t0, t1 = t_vals[k], t_vals[k + 1]
        t1 - t0 < 1e-12 && continue
        for (iL, iR) in _strip_stretches(segs, (t0 + t1) / 2)
            sL0, sL1 = _seg_s_at_t(segs[iL], t0), _seg_s_at_t(segs[iL], t1)
            sR0, sR1 = _seg_s_at_t(segs[iR], t0), _seg_s_at_t(segs[iR], t1)
            (sR0 - sL0 > 1e-9 || sR1 - sL1 > 1e-9) || continue
            eL, eR = segs[iL][3], segs[iR][3]
            holdL, holdR = holds(eL), holds(eR)
            if holdL && holdR
                split0 = _weighted_split(sL0, sR0, w[eL], w[eR])
                split1 = _weighted_split(sL1, sR1, w[eL], w[eR])
            elseif holdL
                split0, split1 = sR0, sR1
            elseif holdR
                split0, split1 = sL0, sL1
            else
                tm = (t0 + t1) / 2
                ends = [round.(_to_xy(_seg_s_at_t(segs[i], tm), tm, u, n), digits=4) for i in (iL, iR)]
                throw(ArgumentError(
                    "One-way strip between t = $(round(t0, digits=4)) and $(round(t1, digits=4)) m " *
                    "(its middle line from $(ends[1]) to $(ends[2]) m) runs between two edges " *
                    "that are not supports (an opening, or an edge with no beam or wall), so " *
                    "nothing carries it; cell outline (counterclockwise): $pts_orig."))
            end
            holdL && credit!(eL, max(0.0, split0 - sL0), max(0.0, split1 - sL1), t0, t1)
            holdR && credit!(eR, max(0.0, sR0 - split0), max(0.0, sR1 - split1), t0, t1)
        end
    end
    return [edge_areas[i] < 1e-12 ? none() : _assemble_profile(edge_pieces[i]) for i in 1:m]
end

"""`s` where segment `seg = (p1, p2, id)` meets the line at `t` (clamped to the segment)."""
function _seg_s_at_t(seg, t::Real)
    (s1, t1), (s2, t2), _ = seg
    abs(t2 - t1) < 1e-12 && return (s1 + s2) / 2
    α = clamp((t - t1) / (t2 - t1), 0.0, 1.0)
    return s1 + α * (s2 - s1)
end

"""
Stretches of floor on the line at `t`, as `(left, right)` indices into `segs`.
The outline's spans minus the openings' spans; openings do not overlap each other.
"""
function _strip_stretches(segs, t::Real)
    S = promote_type(typeof(t), _seg_type(segs))
    outer = Tuple{S, Int}[]
    voids = Tuple{S, Int}[]
    for (k, ((s1, t1), (s2, t2), id)) in enumerate(segs)
        abs(t2 - t1) < 1e-12 && continue
        if (t1 <= t < t2) || (t2 <= t < t1)
            push!(id > 0 ? outer : voids, (s1 + (t - t1) / (t2 - t1) * (s2 - s1), k))
        end
    end
    sort!(outer; by = first)
    sort!(voids; by = first)
    stretches = Tuple{Int, Int}[]
    for a in 1:2:(length(outer) - 1)
        lo, hi = outer[a], outer[a + 1]
        for b in 1:2:(length(voids) - 1)
            c, d = voids[b], voids[b + 1]
            (d[1] <= lo[1] || c[1] >= hi[1]) && continue
            c[1] > lo[1] && push!(stretches, (lo[2], c[2]))
            lo = d
        end
        hi[1] > lo[1] && push!(stretches, (lo[2], hi[2]))
    end
    return stretches
end

"""Coordinate type of the segments `(P, Q, id)` of a sweep."""
_seg_type(segs) = fieldtype(fieldtype(eltype(segs), 1), 1)

"""
Width profile on `[0, 1]` from `(α0, w0, α1, w1)` pieces along one edge.
Pieces from different strips do not overlap. Gaps carry zero.
"""
function _assemble_profile(pieces::Vector{NTuple{4,T}}) where {T <: Real}
    spans = [a0 <= a1 ? (a0, w0, a1, w1) : (a1, w1, a0, w0) for (a0, w0, a1, w1) in pieces]
    sort!(spans; by = first)
    pos = T[]
    w = T[]
    cursor = 0.0
    for (a, wa, b, wb) in spans
        a = max(clamp(a, 0.0, 1.0), cursor)
        b = clamp(b, 0.0, 1.0)
        b < a && continue
        if a > cursor + 1e-12
            push!(pos, cursor, a)
            push!(w, 0.0, 0.0)
        end
        if !isempty(pos) && pos[end] == a && w[end] == wa
            push!(pos, b)
            push!(w, wb)
        else
            push!(pos, a, b)
            push!(w, wa, wb)
        end
        cursor = b
    end
    if cursor < 1.0 - 1e-12
        push!(pos, cursor, 1.0)
        push!(w, 0.0, 0.0)
    end
    isempty(pos) && return (T[0.0, 1.0], T[0.0, 0.0])
    pos[1] = 0.0
    pos[end] = 1.0
    return pos, w
end

_to_st(p::NTuple{2,Real}, u::NTuple{2,Float64}, n::NTuple{2,Float64}) = 
    (p[1]*u[1] + p[2]*u[2], p[1]*n[1] + p[2]*n[2])

_to_xy(s::Real, t::Real, u::NTuple{2,Float64}, n::NTuple{2,Float64}) = 
    (s*u[1] + t*n[1], s*u[2] + t*n[2])

# =============================================================================
# Weighted Split
# =============================================================================

"""Compute weighted split point between sL and sR based on edge weights."""
function _weighted_split(sL::Real, sR::Real, wL::Float64, wR::Float64)
    denom = wL + wR
    denom < 1e-12 && return (sL + sR) / 2
    α = wR / denom
    return (1 - α) * sL + α * sR
end
