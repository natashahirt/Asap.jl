"""
Internal: Split a polygon along interior beam lines. Returns the pieces.

Collinear beams that meet end to end form one joist line
([`_joist_lines`](@ref)); the panel is split by whole lines, and the A-25
matching then gives each element its part. A line that ends on another line
(a T-junction) cuts only the piece that line bounds, so the lines are applied
until no piece splits: the result does not depend on their order.

Throws an `ArgumentError` naming the beams when a line has a free end, an end
inside the panel that touches neither the outline nor another line (within
[`_partition_length_tol`](@ref)): extending it would put load on a cut with no
member under it. Throws too when a beam lies along no piece edge after the
split, so that it would carry nothing.
"""
function _split_polygon_by_beams(
    polygon::Vector{NTuple{2, Float64}},
    beams::Vector{<:FrameElement};
    tol::Float64 = 1e-6,
    plane::_SlabPlane = _PLAN
)::Vector{Vector{NTuple{2, Float64}}}
    isempty(beams) && return [polygon]
    # One length and one area tolerance, the outline's, for every piece.
    ltol = _partition_length_tol(polygon, tol)
    atol = 1e-6 * max(abs(_polygon_area(polygon)), 1.0)
    lines = _joist_lines(beams, ltol, plane)
    m = length(polygon)
    near_outline(p) = any(k -> _point_segment_distance(p, polygon[k], polygon[mod1(k + 1, m)]) <= ltol, 1:m)
    for (li, (a, b, members)) in enumerate(lines), p in (a, b)
        near_outline(p) && continue
        _point_in_polygon(p, polygon) || continue
        any(lj -> lj != li && _point_segment_distance(p, lines[lj][1], lines[lj][2]) <= ltol,
            eachindex(lines)) && continue
        throw(ArgumentError("Interior beam(s) $([beams[k].id for k in members]) end at $p inside " *
            "the panel, touching neither its outline nor another interior beam. A free end " *
            "cannot split the panel; end the joist on a support line."))
    end

    pieces = [polygon]
    changed = true
    while changed
        changed = false
        for (a, b, _) in lines
            next = Vector{NTuple{2, Float64}}[]
            for poly in pieces
                parts = _split_polygon_by_line(poly, a, b; tol=tol, ltol=ltol, atol=atol)
                changed |= length(parts) > 1
                append!(next, parts)
            end
            pieces = next
        end
    end

    for beam in beams
        A, B = _beam_ends_xy(beam, plane)
        any(sp -> any(i -> !isnothing(_edge_on_beam(sp[i], sp[mod1(i + 1, length(sp))], A, B, ltol)),
                      eachindex(sp)), pieces) && continue
        throw(ArgumentError("Interior beam $(beam.id) $A→$B lies along no edge of the split " *
            "panel, so it would carry no load: its line does not cut the panel from support to support."))
    end
    return pieces
end

"""
Internal: collinear interior beams that meet end to end, joined into lines.
Two beams join when each lies on the other's line and they share an end, both
within `ltol`. Returns `(start, end, member indices)` per line, its ends the
extreme member ends along it.
"""
function _joist_lines(beams::Vector{<:FrameElement}, ltol::Float64, plane::_SlabPlane = _PLAN)
    ends = [_beam_ends_xy(b, plane) for b in beams]
    n = length(beams)
    root = collect(1:n)
    find(i) = (while root[i] != i; i = root[i]; end; i)
    near(p, q) = hypot(p[1] - q[1], p[2] - q[2]) <= ltol
    online(p, (a, b)) = (L = hypot(b[1] - a[1], b[2] - a[2]);
                         abs((b[1] - a[1]) * (p[2] - a[2]) - (b[2] - a[2]) * (p[1] - a[1])) / L <= ltol)
    for i in 1:n, j in (i + 1):n
        (ai, bi), (aj, bj) = ends[i], ends[j]
        (near(ai, aj) || near(ai, bj) || near(bi, aj) || near(bi, bj)) || continue
        (online(aj, ends[i]) && online(bj, ends[i]) && online(ai, ends[j]) && online(bi, ends[j])) || continue
        root[find(j)] = find(i)
    end
    lines = Tuple{NTuple{2, Float64}, NTuple{2, Float64}, Vector{Int}}[]
    for g in unique(find.(1:n))
        members = [k for k in 1:n if find(k) == g]
        a0, b0 = ends[members[1]]
        ux, uy = b0[1] - a0[1], b0[2] - a0[2]
        pts = [p for k in members for p in ends[k]]
        t = [(p[1] - a0[1]) * ux + (p[2] - a0[2]) * uy for p in pts]
        push!(lines, (pts[argmin(t)], pts[argmax(t)], members))
    end
    return lines
end

"""
Internal: Split a polygon by a line segment.

The segment meets the boundary at points. A point at a vertex is met by both
edges there; it counts once, as that vertex. A point within
[`_partition_length_tol`](@ref) of a vertex is that vertex, whichever edge
found it (`ltol`; a split piece is cut with its outline's `ltol` and `atol`).
With exactly two distinct points the chord between them cuts the
polygon in two. The cut is kept only when both pieces have positive area on
the polygon's side, above the area tolerance of `assert_tributary_balance`:
a chord along the boundary (a zero-area piece) or outside the polygon does not
split it. A sliver below that tolerance rejects the whole split, not just the
sliver. That is harmless only because such a joist lies on (within a few µm
of) the edge beam, which then carries the sliver's load. Otherwise returns
`[polygon]`.
"""
function _split_polygon_by_line(
    polygon::Vector{NTuple{2, Float64}},
    line_start::NTuple{2, Float64},
    line_end::NTuple{2, Float64};
    tol::Float64 = 1e-6,
    ltol::Float64 = _partition_length_tol(polygon, tol),
    atol::Float64 = 1e-6 * max(abs(_polygon_area(polygon)), 1.0)
)::Vector{Vector{NTuple{2, Float64}}}
    
    n = length(polygon)
    n < 3 && return [polygon]
    
    # Points where the segment meets the boundary: (edge_idx, s_along_edge, point).
    # s == 0 is the vertex polygon[edge_idx] itself.
    intersections = Tuple{Int, Float64, NTuple{2, Float64}}[]
    
    for i in 1:n
        j = mod1(i + 1, n)
        e1, e2 = polygon[i], polygon[j]
        
        result = _line_segment_intersection(line_start, line_end, e1, e2; tol=tol)
        if !isnothing(result)
            s, pt = result
            di = hypot(pt[1] - e1[1], pt[2] - e1[2])
            dj = hypot(pt[1] - e2[1], pt[2] - e2[2])
            hit = if min(di, dj) <= ltol
                di <= dj ? (i, 0.0, polygon[i]) : (j, 0.0, polygon[j])
            else
                (i, s, pt)
            end
            any(h -> h[1] == hit[1] && h[2] == hit[2], intersections) || push!(intersections, hit)
        end
    end
    
    # Need exactly 2 distinct points to split
    length(intersections) != 2 && return [polygon]
    
    # Sort along the boundary
    sort!(intersections, by=x->(x[1], x[2]))
    
    idx1, t1, pt1 = intersections[1]
    idx2, t2, pt2 = intersections[2]
    
    # Build two sub-polygons
    # Polygon A: from pt1 along edges to pt2, then back via the split line
    # Polygon B: from pt2 along edges to pt1, then back via the split line
    # A point at a vertex (s == 0) is that vertex, so the walks leave it out.
    
    poly_a = NTuple{2, Float64}[]
    poly_b = NTuple{2, Float64}[]
    
    # Add first intersection point to both
    push!(poly_a, pt1)
    push!(poly_b, pt1)
    
    # Walk from vertex idx1+1 to vertex idx2 (vertex idx2 only if pt2 is not it)
    last_a = t2 == 0.0 ? idx2 : mod1(idx2 + 1, n)
    i = mod1(idx1 + 1, n)
    while i != last_a
        push!(poly_a, polygon[i])
        i = mod1(i + 1, n)
    end
    
    # Add second intersection point to poly_a, then close with pt1
    push!(poly_a, pt2)
    
    # The other piece walks the same vertices, but from pt1 the boundary
    # reaches them in reverse. Forward order bows the piece across itself
    # (a trapezoid cut by a joist came back as a bowtie and the one-way
    # partition then counted its area twice).
    mid = NTuple{2, Float64}[]
    last_b = t1 == 0.0 ? idx1 : mod1(idx1 + 1, n)
    i = mod1(idx2 + 1, n)
    while i != last_b
        push!(mid, polygon[i])
        i = mod1(i + 1, n)
    end
    append!(poly_b, reverse(mid))
    push!(poly_b, pt2)
    
    # poly_b runs against the polygon's winding. Keep the cut only when both
    # pieces lie on the polygon's side with positive area.
    length(poly_a) >= 3 && length(poly_b) >= 3 || return [polygon]
    a = _polygon_area(polygon)
    (sign(a) * _polygon_area(poly_a) > atol && -sign(a) * _polygon_area(poly_b) > atol) ||
        return [polygon]
    return [poly_a, poly_b]
end

"""
Internal: length tolerance of the partition, `tol` times the outline's
bounding-box diagonal (at least 1 m). The diagonal bounds every edge, so a hit
that the parametric test in [`_line_segment_intersection`](@ref) admits past an
edge's end lies within this distance of that end.
"""
function _partition_length_tol(polygon::Vector{NTuple{2, Float64}}, tol::Float64)
    xs = (p[1] for p in polygon)
    ys = (p[2] for p in polygon)
    return tol * max(hypot(maximum(xs) - minimum(xs), maximum(ys) - minimum(ys)), 1.0)
end

"""
Internal: Find intersection of two line segments.
Returns (t, point) where t is parameter along first segment, or nothing if no intersection.
"""
function _line_segment_intersection(
    a1::NTuple{2, Float64}, a2::NTuple{2, Float64},
    b1::NTuple{2, Float64}, b2::NTuple{2, Float64};
    tol::Float64 = 1e-6
)::Union{Nothing, Tuple{Float64, NTuple{2, Float64}}}
    
    dx_a = a2[1] - a1[1]
    dy_a = a2[2] - a1[2]
    dx_b = b2[1] - b1[1]
    dy_b = b2[2] - b1[2]
    
    denom = dx_a * dy_b - dy_a * dx_b
    abs(denom) < tol && return nothing  # Parallel
    
    dx_ab = b1[1] - a1[1]
    dy_ab = b1[2] - a1[2]
    
    t = (dx_ab * dy_b - dy_ab * dx_b) / denom
    s = (dx_ab * dy_a - dy_ab * dx_a) / denom
    
    # Check if intersection is within both segments (with tolerance at endpoints)
    if t >= -tol && t <= 1 + tol && s >= -tol && s <= 1 + tol
        t_clamped = clamp(t, 0.0, 1.0)
        pt = (a1[1] + t_clamped * dx_a, a1[2] + t_clamped * dy_a)
        return (s, pt)  # Return s (position along polygon edge) and intersection point
    end
    
    return nothing
end
