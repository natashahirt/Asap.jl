# =============================================================================
# Straight Skeleton using DCEL (Equal-Weight Tributary Areas)
# =============================================================================

"""
    get_tributary_polygons_isotropic(vertices; holes=nothing, hole_supports=nothing)

Compute tributary polygons using the equal-weight straight skeleton with DCEL data
structure. Every edge's wavefront moves at the same speed; there are no edge weights.

## Arguments
- `vertices::Vector{NTuple{2, Float64}}`: Polygon vertices as (x, y) in m. With Meshes
  loaded, `AsapMeshesExt` also accepts a `Vector` of `Meshes.Point`s (any length unit),
  converted to m.
- `holes`: Optional openings, each a vertex loop of `(x, y)` in m (or `Meshes.Point`s, with
  Meshes loaded).
  A free opening is not a support. The skeleton grows from the supported
  edges only, and each edge's region loses the part inside an opening.
- `hole_supports`: One flag per hole. `true` is a beam ring: its edges are
  wavefront edges and carry the slab between the ring and the skeleton.
  `false`, or `nothing`, leaves the hole a void.

## Returns
`Vector{TributaryPolygon}` in parametric form. All length values (`d`, `area`) are in meters.
Use `vertices(trib, beam_start, beam_end)` with beam coords in meters to get absolute coords.
Areas are net of openings and sum to the net floor area; this throws otherwise.

At a re-entrant corner an edge's region runs past the edge's end. That part
is folded back onto the edge about the end ([`_edge_slice_profile`](@ref)).
The wavefront has edge and split events ([`_propagate_isotropic!`](@ref)),
so a concave face gets its true straight skeleton.

Result `i` is the caller's edge `vertices[i] → vertices[i+1]`, in that
direction, whichever way the loop winds.
"""
function get_tributary_polygons_isotropic(
    vertices::Vector{NTuple{2, Float64}};
    holes = nothing,
    hole_supports::Union{Nothing, AbstractVector{Bool}} = nothing
)
    return _in_caller_orientation(vertices, nothing) do v, _
        _isotropic_ccw(v; holes = holes, hole_supports = hole_supports)
    end
end

"""[`get_tributary_polygons_isotropic`](@ref) on a counterclockwise loop."""
function _isotropic_ccw(
    vertices::Vector{NTuple{2, Float64}};
    holes = nothing,
    hole_supports::Union{Nothing, AbstractVector{Bool}} = nothing
)
    m = length(vertices)  # Original vertex count
    m >= 3 || return TributaryPolygon[]
    
    pts_orig = copy(vertices)
    
    # Ensure CCW orientation (algorithm assumes interior is on LEFT)
    pts_orig = _ensure_ccw(pts_orig)
    original_pts = copy(pts_orig)  # Keep for area calculation
    # Openings with three or more vertices, and which are beam rings.
    hole_loops, hole_flags = _supported_holes(holes, hole_supports)
    # The identity length: points closer than ε are one point. Every tolerance
    # of the skeleton is ε or derived from it, and travels in `registry`.
    ε = _geom_length_tol(vcat([pts_orig], hole_loops))
    _check_openings(pts_orig, hole_loops, hole_flags, ε,
                    "two-way straight skeleton")
    net_area = _net_area(original_pts, hole_loops)
    
    # Simplify collinear vertices (removes 180° degeneracies)
    pts, keep_idx = simplify_collinear_polygon(pts_orig; tol = ε)
    n = length(pts)
    n >= 3 || net_area <= 0 || error(
        "two-way straight skeleton of a $m-vertex panel starting at $(original_pts[1]): " *
        "it encloses $net_area m² but simplifies to $n vertices at ε = $ε m (its outline " *
        "lies within ε of a line), so it has no edges to take tributaries")
    n >= 3 || return TributaryPolygon[]
    
    # Initialize DCEL and vertex registry
    dcel = DCEL()
    registry = VertexRegistry(dcel; tol = ε)
    
    # =========================================================================
    # Step 1: Build boundary halfedges for the simplified polygon
    # =========================================================================
    boundary_vertices = Int[]
    for i in 1:n
        v_idx = get_or_create_vertex!(registry, pts[i])
        push!(boundary_vertices, v_idx)
    end
    
    # Create boundary halfedge pairs
    # Edge i (from vertex i to vertex i+1) has:
    #   - Inner halfedge with face = i (tributary face for simplified edge i)
    #   - Outer halfedge with face = 0 (outside)
    boundary_inner = Int[]  # Inner halfedges (one per simplified edge)
    boundary_outer = Int[]  # Outer halfedges
    
    for i in 1:n
        v1 = boundary_vertices[i]
        v2 = boundary_vertices[mod1(i + 1, n)]
        h_inner, h_outer = create_halfedge_pair!(dcel, v1, v2, i, 0)
        push!(boundary_inner, h_inner)
        push!(boundary_outer, h_outer)
    end
    
    # =========================================================================
    # Step 2: Wavefront propagation with skeleton arc recording
    # =========================================================================
    
    # Current wavefront state
    current_pts = copy(pts)
    
    # edge_map[i] = which original edge the current wavefront edge i represents
    edge_map = collect(1:n)

    # Each ring wavefront face: (face id, ring edge numbers, collinear chain).
    rings = Tuple{Int, Vector{Int}, Vector{NTuple{2,Float64}}}[]
    ring_ends = NTuple{2, NTuple{2,Float64}}[]
    supported = [loop for (loop, flag) in zip(hole_loops, hole_flags) if flag]

    if !isempty(supported)
        id0 = n
        hole_fronts = Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[]
        for loop in supported
            # A ring's 180° vertices leave its wavefront as the outer loop's
            # do; each chain's face is cut per edge afterwards.
            _, keep = simplify_collinear_polygon(loop; tol = ε)
            sort!(keep)
            hpts, hem = _cw_hole_front(loop[keep], id0)
            _add_hole_boundary!(dcel, registry, hpts, hem)
            push!(hole_fronts, (hpts, hem))
            for (j, (idxs, chain_pts)) in enumerate(_collinear_chains(loop, keep))
                push!(rings, (id0 + j, (id0 - n) .+ idxs, chain_pts))
            end
            nh = length(loop)
            append!(ring_ends, [(loop[j], loop[mod1(j + 1, nh)]) for j in 1:nh])
            id0 += nh
        end
        _propagate_with_holes!(dcel, registry, current_pts, edge_map, hole_fronts)
    else
        _propagate_isotropic!(dcel, registry, current_pts, edge_map)
    end
    
    # =========================================================================
    # Step 3: Every face's arcs join end to end, or this throws
    # =========================================================================
    _check_face_chains(dcel)
    
    # =========================================================================
    # Step 4: Extract tributary polygons for simplified faces
    # =========================================================================
    simp_results = Vector{Tuple{Vector{NTuple{2,Float64}}, Float64}}(undef, n)
    
    for i in 1:n
        poly_verts = extract_face_polygon_by_edges(dcel, i)
        # A face whose every arc lies within ε of its edge swept no slab beyond
        # the identity length (a beam ring along the edge, a slab tooth or
        # sliver narrower than about 2ε): it is empty, as a ring edge's can be,
        # and its true area is under 4ε L + 4π ε² ([`_face_on_edge`](@ref)).
        # Any other face with fewer than 3 vertices is a defect.
        if length(poly_verts) < 3
            _face_on_edge(dcel, i, pts[i], pts[mod1(i + 1, n)], ε) || error(
                "two-way straight skeleton of a $m-vertex panel: face $i of $n (simplified " *
                "edge $i) has $(length(poly_verts)) vertices, not a polygon")
            poly_verts = NTuple{2,Float64}[]
        end
        simp_results[i] = (poly_verts, isempty(poly_verts) ? 0.0 : abs(_polygon_area(poly_verts)))
    end
    
    # =========================================================================
    # Step 5: One result per original edge, each chain's face cut at its
    # interior (180°) vertices
    # =========================================================================
    results = TributaryPolygon[]
    piece(i, poly, area) = _make_tributary_with_depths(i, poly, pts_orig, area, 0.0; holes = hole_loops)
    for (k, (idxs, chain_pts)) in enumerate(_collinear_chains(pts_orig, keep_idx))
        poly, area_k = simp_results[k]
        if isempty(poly) || area_k <= 0
            for i in idxs
                push!(results, piece(i, NTuple{2,Float64}[], 0.0))
            end
            continue
        end
        for (i, split_poly) in zip(idxs, split_collinear_face(poly, chain_pts, ε))
            push!(results, piece(i, split_poly, abs(_polygon_area(split_poly))))
        end
    end
    
    isempty(ring_ends) || append!(results, _ring_tributaries(dcel, pts_orig, rings, ring_ends, ε,
        [l for (l, ring) in zip(hole_loops, hole_flags) if !ring]))

    # Sort results by edge index
    sort!(results, by=r -> r.local_edge_idx)
    results = [_with_fraction(r, net_area > 0 ? r.area / net_area : 0.0) for r in results]
    lengths = isempty(ring_ends) ? nothing : _outer_and_ring_lengths(pts_orig, ring_ends)
    assert_tributary_balance(results, pts_orig, net_area; context = " (two-way)",
                             edge_lengths = lengths)
    return results
end

