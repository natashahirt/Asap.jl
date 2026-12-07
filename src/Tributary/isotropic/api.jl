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
    _, hole_loops = _span_region(pts_orig, holes)
    net_area = _net_area(original_pts, hole_loops)
    
    # Simplify collinear vertices (removes 180° degeneracies)
    pts, keep_idx = simplify_collinear_polygon(pts_orig; tol=1e-12)
    n = length(pts)
    n >= 3 || return TributaryPolygon[]  # Degenerate after simplification
    
    # Build mapping: orig_to_simp[i] = simplified edge that contains original edge i
    orig_to_simp = fill(0, m)
    n_s = length(keep_idx)
    
    for k in 1:n_s
        a = keep_idx[k]
        b = keep_idx[mod1(k + 1, n_s)]
        i = a
        while i != b
            orig_to_simp[i] = k
            i = mod1(i + 1, m)
        end
    end
    
    # Initialize DCEL and vertex registry
    dcel = DCEL()
    registry = VertexRegistry(dcel; tol=1e-9)
    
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

    ring_face = Int[]
    ring_ends = NTuple{2, NTuple{2,Float64}}[]
    hole_loops_s, hole_flags = _supported_holes(holes, hole_supports)
    supported = [loop for (loop, flag) in zip(hole_loops_s, hole_flags) if flag]

    if !isempty(supported)
        id0 = n
        hole_fronts = Tuple{Vector{NTuple{2,Float64}}, Vector{Int}}[]
        for loop in supported
            hpts, hem, ends = _cw_hole_front(loop, id0)
            _add_hole_boundary!(dcel, registry, hpts, hem)
            push!(hole_fronts, (hpts, hem))
            append!(ring_face, (id0 + 1):(id0 + length(loop)))
            append!(ring_ends, ends)
            id0 += length(loop)
        end
        _propagate_with_holes!(dcel, registry, current_pts, edge_map, hole_fronts)
    else
        _propagate_isotropic!(dcel, registry, current_pts, edge_map)
    end
    
    # =========================================================================
    # Step 3: Compute next/prev pointers using DCEL rotation system
    # =========================================================================
    compute_next_prev!(dcel)
    
    # =========================================================================
    # Step 3b: Insert artificial bisectors (micro-spokes, not self-loops)
    # =========================================================================
    n_bisectors = insert_artificial_bisectors!(dcel, registry)
    if n_bisectors > 0
        # Recompute next/prev after inserting bisectors
        compute_next_prev!(dcel)
    end
    
    # =========================================================================
    # Step 3c: Validate DCEL
    # =========================================================================
    valid, errs = validate_dcel(dcel)
    valid || error("two-way straight skeleton of a $m-vertex panel: the DCEL failed " *
                   "validation ($(length(errs)) errors): " * join(errs, "; "))
    
    # =========================================================================
    # Step 4: Extract tributary polygons for simplified faces
    # =========================================================================
    simp_results = Vector{Tuple{Vector{NTuple{2,Float64}}, Float64}}(undef, n)
    
    for i in 1:n
        # Use cycle walking as primary (rotation system ensures correctness)
        poly_verts = extract_face_polygon(dcel, i)
        
        if isempty(poly_verts) || length(poly_verts) < 3
            # Fallback: try edge-based extraction for debugging
            poly_verts = extract_face_polygon_by_edges(dcel, i)
        end
        
        if isempty(poly_verts) || length(poly_verts) < 3
            simp_results[i] = (NTuple{2,Float64}[], 0.0)
        else
            area = abs(_polygon_area(poly_verts))
            simp_results[i] = (poly_verts, area)
        end
    end
    
    # =========================================================================
    # Step 5: Map simplified results back to original edges
    # =========================================================================
    
    # Original edges of each simplified edge k, in chain order. A chain that
    # wraps past vertex 1 lists its last edges first, which is the order of
    # `split_collinear_face`'s pieces.
    groups = [Int[] for _ in 1:n]  # n = simplified edge count
    for k in 1:n
        i = keep_idx[k]
        b = keep_idx[mod1(k + 1, n)]
        while i != b
            push!(groups[k], i)
            i = mod1(i + 1, m)
        end
    end
    
    # Map results back to original edges, using geometric splitting for collinear chains
    results = TributaryPolygon[]
    piece(i, poly, area) = _make_tributary_with_depths(i, poly, pts_orig, area, 0.0; holes = hole_loops)
    
    # Process each simplified edge k and its corresponding original edges
    for k in 1:n
        idxs = groups[k]
        isempty(idxs) && continue
        
        poly, area_k = simp_results[k]
        if isempty(poly) || area_k <= 0
            # No valid polygon for this simplified edge
            for i in idxs
                push!(results, piece(i, NTuple{2,Float64}[], 0.0))
            end
            continue
        end
        
        # Extract chain of vertices from original polygon for this collinear chain
        # The simplified edge k corresponds to original vertices from keep_idx[k] to keep_idx[k+1]
        a = keep_idx[k]
        b = keep_idx[mod1(k + 1, n)]
        
        # Build chain of vertices (in original polygon order)
        chain_pts = NTuple{2,Float64}[]
        i_chain = a
        while true
            push!(chain_pts, pts_orig[i_chain])
            if i_chain == b
                break
            end
            i_chain = mod1(i_chain + 1, m)
        end
        
        if length(idxs) == 1
            # Single edge: no splitting needed, use full polygon
            push!(results, piece(idxs[1], poly, area_k))
        else
            # One piece per sub-edge, cut at the chain's interior vertices.
            split_polys = split_collinear_face(poly, chain_pts)
            for (j, i) in enumerate(idxs)
                split_poly = split_polys[j]
                push!(results, piece(i, split_poly, abs(_polygon_area(split_poly))))
            end
        end
    end
    
    # Handle any original edges that didn't map to a simplified edge
    # (should be rare, but handle for completeness)
    processed_edges = Set(r.local_edge_idx for r in results)
    for i in 1:m
        if i ∉ processed_edges && (orig_to_simp[i] == 0 || orig_to_simp[i] > n)
            push!(results, piece(i, NTuple{2,Float64}[], 0.0))
        end
    end
    
    isempty(ring_ends) || append!(results, _ring_tributaries(dcel, pts_orig, ring_face, ring_ends))

    # Sort results by edge index
    sort!(results, by=r -> r.local_edge_idx)
    results = [_with_fraction(r, net_area > 0 ? r.area / net_area : 0.0) for r in results]
    lengths = isempty(ring_ends) ? nothing : _outer_and_ring_lengths(pts_orig, ring_ends)
    assert_tributary_balance(results, pts_orig, net_area; context = " (two-way)",
                             edge_lengths = lengths)
    return results
end

