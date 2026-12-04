
"""
Internal: Split a polygon along interior beam lines.
Returns a vector of sub-polygons.
"""
function _split_polygon_by_beams(
    polygon::Vector{NTuple{2, Float64}},
    beams::Vector{<:FrameElement};
    tol::Float64 = 1e-6
)::Vector{Vector{NTuple{2, Float64}}}
    
    # Start with the original polygon
    current_polygons = [polygon]
    
    for beam in beams
        # Get beam endpoints
        p1 = (Float64(ustrip(u"m", beam.nodeStart.position[1])),
              Float64(ustrip(u"m", beam.nodeStart.position[2])))
        p2 = (Float64(ustrip(u"m", beam.nodeEnd.position[1])),
              Float64(ustrip(u"m", beam.nodeEnd.position[2])))
        
        # Split each current polygon by this beam line
        new_polygons = Vector{NTuple{2, Float64}}[]
        
        for poly in current_polygons
            # Try to split this polygon
            split_result = _split_polygon_by_line(poly, p1, p2; tol=tol)
            append!(new_polygons, split_result)
        end
        
        current_polygons = new_polygons
    end
    
    return current_polygons
end

"""
Internal: Split a polygon by a line segment.

The segment meets the boundary at points. A point at a vertex is met by both
edges there; it counts once, as that vertex. A point within
[`_partition_length_tol`](@ref) of a vertex is that vertex, whichever edge
found it. With exactly two distinct points the chord between them cuts the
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
    tol::Float64 = 1e-6
)::Vector{Vector{NTuple{2, Float64}}}
    
    n = length(polygon)
    n < 3 && return [polygon]
    
    # Points where the segment meets the boundary: (edge_idx, s_along_edge, point).
    # s == 0 is the vertex polygon[edge_idx] itself.
    intersections = Tuple{Int, Float64, NTuple{2, Float64}}[]
    ltol = _partition_length_tol(polygon, tol)
    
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
    atol = 1e-6 * max(abs(a), 1.0)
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
