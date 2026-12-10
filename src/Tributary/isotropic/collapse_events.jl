"""
Find all edges collapsing at the minimum time: every edge whose collapse time
is within [`_event_window`](@ref)`(ε, vmax)` of it.
"""
function _find_all_collapses(pts::Vector{NTuple{2,Float64}}, n::Int, bisectors, speeds, ε::Float64)
    # First pass: find t_min
    t_min = Inf
    for i in 1:n
        next_i = mod1(i + 1, n)
        p1 = pts[i]
        p2 = pts[next_i]
        d1 = bisectors[i] .* speeds[i]
        d2 = bisectors[next_i] .* speeds[next_i]
        t = _ray_ray_intersect_time(p1, d1, p2, d2, ε)
        t < t_min && (t_min = t)
    end
    
    t_min == Inf && return (Inf, Tuple{Int, NTuple{2,Float64}}[])
    
    # Second pass: collect all edges collapsing at t_min
    tol = _event_window(ε, maximum(speeds))
    collapses = Tuple{Int, NTuple{2,Float64}}[]
    
    for i in 1:n
        next_i = mod1(i + 1, n)
        p1 = pts[i]
        p2 = pts[next_i]
        d1 = bisectors[i] .* speeds[i]
        d2 = bisectors[next_i] .* speeds[next_i]
        t = _ray_ray_intersect_time(p1, d1, p2, d2, ε)
        
        if isfinite(t) && abs(t - t_min) <= tol
            pt = (p1[1] + d1[1] * t, p1[2] + d1[2] * t)
            push!(collapses, (i, pt))
        end
    end
    
    return (t_min, collapses)
end

"""
Time `t > 0` when p1 + t*d1 == p2 + t*d2 (edge-collapse event), or Inf.

This is the 2D system: (p1 - p2) + t*(d1 - d2) = 0, solved by least squares.
Inf when the vertices move together (`|d1 - d2|` below `_GEOM_RTOL`), when `t`
is not in the future, or when the two points at `t` are more than `ε` (the
identity length) apart: the rays then miss each other.
"""
function _ray_ray_intersect_time(p1, d1, p2, d2, ε::Float64)
    # Solve (p1 - p2) + t*(d1 - d2) = 0 in least-squares sense
    ax = d1[1] - d2[1]
    ay = d1[2] - d2[2]
    bx = p2[1] - p1[1]
    by = p2[2] - p1[2]
    
    denom = ax*ax + ay*ay
    denom < _GEOM_RTOL^2 && return Inf
    
    # Least-squares t
    t = (bx*ax + by*ay) / denom
    t <= 0 && return Inf
    
    # Residual check: p1 + t*d1 should equal p2 + t*d2
    rx = (p1[1] + t*d1[1]) - (p2[1] + t*d2[1])
    ry = (p1[2] + t*d1[2]) - (p2[2] + t*d2[2])
    return hypot(rx, ry) <= ε ? t : Inf
end

"""Build new polygon after batch collapse, also tracking weights."""
function _build_collapsed_polygon_weighted(
    advanced_pts::Vector{NTuple{2,Float64}},
    edge_map::Vector{Int},
    weight_map::Vector{Float64},
    n_active::Int,
    collapse_set::Set{Int},
    collapse_pt_for::Dict{Int, NTuple{2,Float64}}
)
    new_pts = NTuple{2,Float64}[]
    new_edge_map = Int[]
    new_weight_map = Float64[]
    
    for i in 1:n_active
        prev_edge = mod1(i - 1, n_active)
        curr_edge = i
        
        prev_collapsed = prev_edge in collapse_set
        curr_collapsed = curr_edge in collapse_set
        
        if prev_collapsed && curr_collapsed
            continue
        elseif prev_collapsed && !curr_collapsed
            push!(new_pts, collapse_pt_for[prev_edge])
            push!(new_edge_map, edge_map[curr_edge])
            push!(new_weight_map, weight_map[curr_edge])
        elseif !prev_collapsed && curr_collapsed
            continue
        else
            push!(new_pts, advanced_pts[i])
            push!(new_edge_map, edge_map[curr_edge])
            push!(new_weight_map, weight_map[curr_edge])
        end
    end
    
    return new_pts, new_edge_map, new_weight_map
end
