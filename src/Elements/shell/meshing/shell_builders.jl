# ============================================================================
# Shell() - Create shell elements
# ============================================================================

"""
    Shell(corners, section; edge_support_type, n = nothing, target_edge_length = nothing, id = :shell, ...)
    Shell(corners, n, section; edge_support_type, target_edge_length = nothing, ...)

Create triangular shell elements from any polygon with support conditions.

# Arguments
- `corners`: Tuple or vector of corner `Node`s around the outline, either orientation.
  Every triangle is counter-clockwise seen from +Z (shell normal +Z); the mesher throws,
  naming the triangle, if one is not (register C-6).
- `section`: `ShellSection` defining thickness and material properties
- `n`: Subdivision level. Higher = finer mesh. `n` and `target_edge_length` size the mesh
  two ways and are exclusive in both forms: giving both throws an `ArgumentError` (0067).
  Keyword form: with neither the mesh is sized by `target_edge_length = 0.25`. Positional
  form: pass `n = nothing` to size by `target_edge_length`; neither throws.

# Keyword Arguments — mesh sizing
- `target_edge_length`: Target element size in m (exclusive with `n`, above). For rectangular panels with no features and no
  refinement, uses the structured mesh (45°); otherwise Ruppert refinement with a 30°
  minimum angle, uniform at this size or graded to `refinement_edge_length` (area D Q3).
- `mesh_density_warn_shortest_side_m`: Optional. When set (meters), mesh-density warnings use this as the
  reference shortest side instead of the polygon bounding-box `min(Lx, Ly)`. Use for one shell covering
  many structural cells so warnings reflect per-cell `n`, not divisions across the full outline.

# Keyword Arguments — refinement (the size field, 0033 D206)
The Ruppert path's triangle-area limit at a triangle's centroid is
`A = min(A_far, A_near + clamp(d / r, 0, 1) (A_far - A_near))`, `A_x = (√3/4) h_x²`
(an equilateral triangle of edge `h_x`), `d` the distance to the nearest refinement
target, `r` the `refinement_radius` and `h_far` the far size there (`target_edge_length`,
or a region's `region_edge_length`). Constrained lines and region and patch outlines are
first cut at the far size at each segment's midpoint.
- `refinement_edge_length`: Element size `h_near` at the refinement targets, in m (e.g., `0.1`).
  When set, mesh is graded: fine near targets, coarse elsewhere. It must have targets to
  refine around: with none (`:auto` on a slab with no interior node or patch, or an empty
  vector) it throws; pass `refinement_targets = :none` for a uniform mesh.
- `refinement_radius`: Transition distance from fine to coarse, in m (default: auto = 5× refinement_edge_length).
- `refinement_targets`: Controls where to refine. Default `:auto`.
  - `:auto` — the `interior_nodes` and the `interior_patches` centroids. Constrained
    lines are not targets (user, 15 Dec 2026): list a line to refine along it.
    Boundary conditions (`edge_support_type`) are NOT considered — mesh refinement and DOF fixity are orthogonal.
  - `:none` — no refinement targets, even if `refinement_edge_length` is set (uniform mesh).
  - a vector of targets, each a `Node` (its plan point) or a polyline (a vector of
    `(x, y)` points in m; `d` is the distance to its nearest segment), for example a
    strip centreline or a cut. Needs `refinement_edge_length`.
- `region_edge_length`: far sizes by region, `[:id => h, …]` (m), each `:id` the id of
  exactly one region in `regions`. Inside that region (its outline included) the far size
  is `h`; where sized regions overlap the smallest applies.

Mesh sizes are plain numbers in m (SI); a `Unitful` quantity is refused, so convert at
the call site naming the unit (`ustrip(u"m", h)`).

# Keyword Arguments — supports
- `id::Symbol`: Element identifier (default: `:shell`)
- `material_axis`, `reference_normal`: set on every triangle, as the [`ShellTri3`](@ref)
  keywords (Material orientation there). An anisotropic section needs `material_axis`.
- `interior_nodes::Vector{Node}`: Actual Node objects to embed in the mesh. These exact
  node objects are used (not copies), enabling true structural connectivity with frame
  elements sharing the same nodes.
- `interior_constrained_lines::Vector{Vector{NTuple{2, Float64}}}`: Interior polylines
  (each a sequence of `(x, y)` points, in meters) whose consecutive-vertex edges become
  **constrained edges** of the Delaunay triangulation. These guarantee triangle edges
  align with the polyline — used for joist / framing lines the slab mesh must respect.
  Without refinement each segment is cut into pieces no longer than the mesh size, so
  the line carries nodes along its length. A piece along the outline or a hole edge is
  already mesh edges: its vertices join the boundary (register A-267). No boundary conditions are imposed: a wall
  line under a slab is a constrained line plus supports set on the nodes that land on
  it. Combine with `interior_nodes` for DOF sharing.
- `regions::Vector{ShellRegion}`: design regions (0037 D220); every region outline and
  hole becomes mesh edges, and the mesh is checked with [`region_triangles`](@ref) before
  it is returned (it throws, naming the region, if a family does not tile the slab).
- `edge_support_type`: fixity of the outline nodes (a support type below). **Required**,
  no default (register A-268): omitting it throws an `ArgumentError`, so a slab edge is
  never pinned by accident.

# Support Types
- `:pinned` - x, y, z translations fixed, rotations free (simply-supported)
- `:zfixed` - only z translation fixed (vertical support, free to slide)
- `:fixed` - all 6 DOFs fixed (clamped)
- `:free` - no constraints (for edges that aren't supported)
- `Vector{Bool}` - a DOF mask [ux, uy, uz, θx, θy, θz] in `Node.dof`'s convention:
  **`true` = free**, `false` = restrained (e.g. a symmetry edge normal to x:
  `[false, true, true, true, false, false]`). Six entries, else `Node` throws. It
  applies to the generated outline nodes; the corner `Node`s keep their own fixity
  (register A-789).

# Examples
```julia
section = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)

# Target edge length (uniform mesh)
shells = Shell((n1, n2, n3, n4), section; edge_support_type=:pinned, target_edge_length=0.5)

# With graded refinement near columns
shells = Shell((n1, n2, n3, n4), section;
    edge_support_type = :pinned,
    target_edge_length = 0.5,
    interior_nodes = [col_top],
    refinement_edge_length = 0.1
)

# Legacy: subdivision level
shells = Shell((n1, n2, n3, n4), 6, section; edge_support_type = :pinned)
```
"""
function Shell(
    corners::Union{NTuple{N, Node}, Vector{Node}},
    n::Union{Int, Nothing},
    section::ShellSection;
    id::Symbol = :shell,
    interior_nodes::Vector{Node} = Node[],
    interior_patches::Vector{ShellPatch} = ShellPatch[],
    regions::Vector{ShellRegion} = ShellRegion[],
    interior_constrained_lines::Vector{Vector{NTuple{2, Float64}}} = Vector{NTuple{2, Float64}}[],
    holes::Vector = [],
    edge_support_type::Union{Symbol, Vector{Bool}, Nothing} = nothing,
    target_edge_length::Union{Real, Nothing} = nothing,
    refinement_edge_length::Union{Real, Nothing} = nothing,
    refinement_radius::Union{Real, Nothing} = nothing,
    refinement_targets::Union{Symbol, AbstractVector} = :auto,
    region_edge_length::AbstractVector{<:Pair} = Pair{Symbol, Float64}[],
    mesh_density_warn_shortest_side_m::Union{Float64, Nothing} = nothing,
    material_axis = nothing,
    reference_normal = (0.0, 0.0, 1.0),
) where N
    nc = length(corners)
    
    # ===========================================================================
    # Input Validation
    # ===========================================================================
    nc >= 3 || throw(ArgumentError("Shell requires at least 3 corner nodes, got $nc."))
    edge_support_type === nothing && throw(ArgumentError(
        "Shell: edge_support_type is required (no default, register A-268): pass the outline " *
        "fixity, e.g. edge_support_type = :pinned, :fixed, :zfixed, :free or a Vector{Bool}."))
    _check_mesh_size(n, target_edge_length)
    
    # Extract corner positions for validation
    boundary_pts = [(node.position[1], node.position[2]) 
                    for node in corners]
    # Either orientation: the mesh is counter-clockwise from +Z (normal +Z) either
    # way, as the structured path and `remesh_region` already were.
    if _polygon_area(boundary_pts) < 0
        corners = reverse(corners)   # same container type
        reverse!(boundary_pts)
    end
    
    hole_loops = [_as_hole_loop(h) for h in holes]
    filter!(h -> !isempty(h), hole_loops)

    # A simple polygon: no crossing, touching or overlapping edges (checked in a
    # local frame, as `_check_polygon` expects).
    x0, y0 = minimum(first, boundary_pts), minimum(last, boundary_pts)
    _check_polygon([(p[1] - x0, p[2] - y0) for p in boundary_pts], "Shell outline")
    all_loops = vcat([boundary_pts], hole_loops)   # outline then holes, in hole_loops' order
    tol_geom = _geom_length_tol(all_loops)
    _check_shell_input(boundary_pts, hole_loops, interior_constrained_lines, interior_patches, tol_geom)
    sort!(hole_loops; by = minimum)   # holes in any order give one mesh (after the check, which names them in the caller's order)
    all_loops[2:end] .= hole_loops

    # Constrained lines (the caller's and the patch outlines inside the slab), with
    # every vertex near the boundary or another line exactly on it (register A-61).
    # Before the refinement targets are sampled along them, so near-equal inputs
    # give the same mesh.
    ns = length(interior_constrained_lines)
    snapped = _snap_line_vertices(
        vcat(interior_constrained_lines,
             _outline_lines([[p.vertices for p in interior_patches]; [l for r in regions for l in _region_loops(r)]],
                            boundary_pts, hole_loops)),
        all_loops)
    node_pts = [(nd.position[1], nd.position[2]) for nd in interior_nodes]
    interior_constrained_lines = _split_lines_at_points(_canonical_lines(snapped[1:ns]), node_pts, tol_geom)
    patch_lines = _split_lines_at_points(_canonical_lines(snapped[(ns + 1):end]), node_pts, tol_geom)
    
    # ===========================================================================
    # Mesh sizes (SI numbers, m)
    # ===========================================================================
    h_far = if target_edge_length !== nothing
        Float64(target_edge_length)
    else
        nothing
    end
    
    h_near = if refinement_edge_length !== nothing
        Float64(refinement_edge_length)
    else
        nothing
    end
    
    r_trans = if refinement_radius !== nothing
        Float64(refinement_radius)
    elseif h_near !== nothing
        5.0 * h_near  # default: transition over 5× refinement size
    else
        nothing
    end
    
    # ===========================================================================
    # Resolve refinement targets (points are one-point polylines) and region sizes
    # ===========================================================================
    refinement_targets isa Symbol && !(refinement_targets in (:auto, :none)) && throw(ArgumentError(
        "Shell: refinement_targets = :$refinement_targets; use :auto, :none or a vector of Nodes and polylines"))
    refine_lines = if refinement_targets isa AbstractVector
        h_near === nothing && throw(ArgumentError(
            "Shell: refinement_targets are given without refinement_edge_length, the size at them"))
        _refinement_lines(refinement_targets)
    elseif h_near !== nothing && refinement_targets === :auto
        _collect_refinement_targets(interior_nodes, interior_patches)
    else
        Vector{NTuple{2, Float64}}[]
    end
    h_near !== nothing && refinement_targets !== :none && isempty(refine_lines) && throw(ArgumentError(
        "Shell: refinement_edge_length = $h_near m has no targets to refine around " *
        "(no interior node or patch, and none listed in refinement_targets); " *
        "pass refinement_targets = :none for a uniform mesh"))
    sized = _sized_regions(region_edge_length, regions)
    
    # ===========================================================================
    # Bounding box
    # ===========================================================================
    xmin = minimum(p[1] for p in boundary_pts)
    xmax = maximum(p[1] for p in boundary_pts)
    ymin = minimum(p[2] for p in boundary_pts)
    ymax = maximum(p[2] for p in boundary_pts)
    Lx = xmax - xmin
    Ly = ymax - ymin
    
    # Warn if mesh density looks unreasonable
    if h_far !== nothing
        _warn_mesh_density(h_far, Lx, Ly; reference_shortest_side=mesh_density_warn_shortest_side_m)
    end
    
    # ===========================================================================
    # Decide meshing strategy
    # ===========================================================================
    # Structured mesh only for uniform rectangular panels (no refinement).
    # When refinement is requested, Delaunay + rings is always better because it
    # refines radially/locally instead of creating axis-aligned dense bands.
    # Constrained lines require the Delaunay path (structured T3 meshing cannot
    # honor arbitrary interior constrained edges), so exclude it here.
    use_structured = h_far !== nothing && h_near === nothing && _is_rectangular(boundary_pts) && isempty(interior_nodes) && isempty(interior_patches) && isempty(regions) && isempty(interior_constrained_lines) && isempty(hole_loops)
    
    if use_structured
        # ── Structured mesh (T3blockx), uniform: refinement takes the Delaunay path ──
        xs = _uniform_spacing(xmin, xmax, h_far)
        ys = _uniform_spacing(ymin, ymax, h_far)

        return _set_orientation!(_create_shells_from_structured(
            xs, ys, corners, boundary_pts, section, id,
            edge_support_type), material_axis, reference_normal)
    else
        # ── Delaunay mesh: Ruppert refinement from a minimal seed ──
        # Seed: the outline, interior Nodes and constrained lines; DT.refine!
        # places every other point. Its 30° minimum angle holds away from input
        # angles under 60° (Ruppert; Shewchuk 2002), and the area limit is uniform
        # (`far_h`) unless refinement targets ask for `h_near` near them (user,
        # 13 Dec 2026, area D Q3: the dense-grid path had no angle bound).
        far_h = h_far !== nothing ? h_far : max(Lx, Ly) / (n::Int)
        # The far size at a plan point: far_h, or a region's size.
        far_size = p -> isempty(sized) ? far_h : _far_size(sized, far_h, p, tol_geom)
        interior_node_pts = Tuple{Float64, Float64}[(node.position[1], node.position[2])
                             for node in interior_nodes]
        want_refinement = h_near !== nothing && !isempty(refine_lines)
        patch_lines, interior_constrained_lines = _split_at_crossings(patch_lines, interior_constrained_lines)
        points, interior_node_map = _generate_mesh_points(boundary_pts, interior_node_pts)
        # Lines cut at the far size, so they carry nodes along their length (A-50).
        lines = _split_constrained_lines(vcat(interior_constrained_lines, patch_lines), far_size)

        # Constrained-line vertices and their segments for a constrained
        # Delaunay triangulation. Patch outlines are among them, so
        # _apply_patches!'s centroid test tags exactly the patch area.
        line_segments = isempty(lines) ? Set{Tuple{Int,Int}}() :
            _add_constrained_line_geometry!(points, lines, boundary_pts)

        points, remap = _drop_hole_interior(points, nc, hole_loops)
        interior_node_map = Dict(k => remap[v] for (k, v) in interior_node_map if haskey(remap, v))
        line_segments = _remap_pairs(line_segments, remap)
        line_segments = _drop_boundary_segments(line_segments, points, all_loops)
        boundary_nodes = _boundary_curves!(points, nc, hole_loops)
        hole_points = [i for c in boundary_nodes[2:end] for chain in c for i in chain]
        loops = (boundary_pts, hole_loops)
        tri, inv = _triangulate(points, boundary_nodes, line_segments)
        
        # Area limit: A_far (the region's, with region sizes) everywhere, graded to
        # A_near at the refinement targets.
        A_far  = 0.433 * far_h^2
        A_near = want_refinement ? 0.433 * h_near^2 : A_far
        r_transition = want_refinement ? r_trans : 1.0   # unused without targets

        refine_grid = _SegmentGrid(want_refinement ? refine_lines : Vector{NTuple{2, Float64}}[], r_transition)
        function _needs_refine(_tri, T)
            i, j, k = DT.triangle_vertices(T)
            p, q, r = DT.get_point(_tri, i, j, k)
            A = abs(DT.triangle_area(p, q, r))
            cx = (p[1] + q[1] + r[1]) / 3
            cy = (p[2] + q[2] + r[2]) / 3
            A_f = 0.433 * far_size((cx, cy))^2
            α = clamp(_target_dist(refine_grid, cx, cy) / r_transition, 0.0, 1.0)
            A_limit = min(A_f, A_near + α * (A_f - A_near))
            return A > A_limit
        end

        plan_area = abs(_polygon_area(boundary_pts)) - sum(h -> abs(_polygon_area(h)), hole_loops; init=0.0)
        A_min = 0.433 * minimum(last, sized; init = far_h)^2
        line_len = sum(l -> sum(k -> hypot(l[k + 1][1] - l[k][1], l[k + 1][2] - l[k][2]), 1:(length(l) - 1); init = 0.0),
                       refine_lines; init = 0.0)
        estimate = _refine_point_estimate(plan_area, length(points), want_refinement ? length(refine_lines) : 0,
                                          want_refinement ? line_len : 0.0, A_min, min(A_near, A_min), r_transition)
        cap = _refine_point_cap(estimate)
        _check_refine_prediction(points, boundary_nodes, line_segments, estimate, cap, loops)
        DT.refine!(tri; min_angle=30.0, custom_constraint=_needs_refine,
                   max_points=cap, rng=_mesh_rng())
        _check_refine_cap(tri, cap, loops)
        
        # Nodes: the corners and interior Nodes themselves; generated points at
        # the corners' z, with the edge fixity on the outer boundary.
        z_val = _level_z(corners)
        _check_interior_nodes_level(interior_nodes, z_val)
        tri_points = DT.get_points(tri)
        node_map = Dict{Int, Node}()
        for (i, corner) in enumerate(corners)
            node_map[inv[i]] = corner
        end
        for (input_idx, point_idx) in interior_node_map
            _place_interior_node!(node_map, inv[point_idx], interior_nodes[input_idx])
        end
        tol = 1e-6
        for i in eachindex(tri_points)
            haskey(node_map, i) && continue
            pt = tri_points[i]
            fixity = !_on_hole_edge(pt, hole_loops, tol) && _is_on_boundary_edge(pt, boundary_pts, tol) ?
                edge_support_type : :free
            node_map[i] = Node([pt[1], pt[2], z_val], fixity; id)
        end
        
        # Protected from welding: the caller's Nodes and the hole loops' points
        # (the outer loop's vertices are the corners).
        protected = Base.IdSet{Node}(Iterators.flatten((corners, interior_nodes,
                                                        (node_map[inv[i]] for i in hole_points))))
        shells = _create_shells_from_tri(tri, node_map, section, id; protected, loops)
        _check_nodes_kept(shells, corners, interior_nodes, loops)
        
        if !isempty(interior_patches)
            _apply_patches!(shells, interior_patches)
        end
        isempty(regions) || region_triangles(shells, regions)   # 0037 D220's assertions
        
        return _set_orientation!(shells, material_axis, reference_normal)
    end
end

# Keyword form: `n` or `target_edge_length`, not both (0067 critic, 22 Dec 2026: `n` was
# ignored under a 0.25 m default); neither gives target_edge_length = 0.25 m.
function Shell(
    corners::Union{NTuple{N, Node}, Vector{Node}},
    section::ShellSection;
    n::Union{Int, Nothing} = nothing,
    id::Symbol = :shell,
    interior_nodes::Vector{Node} = Node[],
    interior_patches::Vector{ShellPatch} = ShellPatch[],
    regions::Vector{ShellRegion} = ShellRegion[],
    interior_constrained_lines::Vector{Vector{NTuple{2, Float64}}} = Vector{NTuple{2, Float64}}[],
    holes::Vector = [],
    edge_support_type::Union{Symbol, Vector{Bool}, Nothing} = nothing,
    target_edge_length::Union{Real, Nothing} = nothing,
    refinement_edge_length::Union{Real, Nothing} = nothing,
    refinement_radius::Union{Real, Nothing} = nothing,
    refinement_targets::Union{Symbol, AbstractVector} = :auto,
    region_edge_length::AbstractVector{<:Pair} = Pair{Symbol, Float64}[],
    mesh_density_warn_shortest_side_m::Union{Float64, Nothing} = nothing,
    material_axis = nothing,
    reference_normal = (0.0, 0.0, 1.0),
) where N
    n === nothing && target_edge_length === nothing && (target_edge_length = 0.25)   # both: throws below
    return Shell(corners, n, section; 
        id=id, 
        interior_nodes=interior_nodes,
        interior_patches=interior_patches,
        regions=regions,
        interior_constrained_lines=interior_constrained_lines,
        holes=holes,
        edge_support_type=edge_support_type,
        target_edge_length=target_edge_length,
        refinement_edge_length=refinement_edge_length,
        refinement_radius=refinement_radius,
        refinement_targets=refinement_targets,
        region_edge_length=region_edge_length,
        mesh_density_warn_shortest_side_m=mesh_density_warn_shortest_side_m,
        material_axis=material_axis,
        reference_normal=reference_normal,
    )
end

"""Throw unless every interior Node is on the shell plane `z_val` (within 1e-3 m, as
[`_level_z`](@ref) for the corners); `Shell` and `remesh_region`."""
function _check_interior_nodes_level(interior_nodes::Vector{Node}, z_val::Float64)
    for nd in interior_nodes
        abs(nd.position[3] - z_val) <= 1e-3 || throw(ArgumentError(
            "interior node at z = $(nd.position[3]) m is not on the shell plane z = $z_val m"))
    end
    return nothing
end

"""`n` (subdivision level, ≥ 1) or `target_edge_length` (m) sizes a `Shell` mesh: exactly one
(0067 critic, 22 Dec 2026: the other was silently ignored)."""
function _check_mesh_size(n, target_edge_length)
    n === nothing || target_edge_length === nothing || throw(ArgumentError(
        "Shell: n = $n and target_edge_length = $target_edge_length are both given; pass one " *
        "(n: subdivision level; target_edge_length: element size in m)."))
    n === nothing && target_edge_length === nothing && throw(ArgumentError(
        "Shell: pass n (subdivision level) or target_edge_length (element size in m) to size the mesh."))
    n === nothing || n >= 1 || throw(ArgumentError("Shell: n = $n; the subdivision level must be at least 1"))
    return nothing
end

"""Set `material_axis` and `reference_normal` (the `ShellTri3` keywords; the assignment
checks them the same way) on every shell of a new mesh; returns `shells`."""
function _set_orientation!(shells::Vector{ShellTri3}, material_axis, reference_normal)
    for sh in shells
        sh.material_axis = material_axis
        sh.reference_normal = reference_normal
    end
    return shells
end

"""
    remesh_region(chain, section; target_edge_length, min_angle, patches = ShellPatch[],
                  constrained_lines = [], interior_nodes = Node[], id = :shell,
                  material_axis = nothing, reference_normal = (0.0, 0.0, 1.0)) -> Vector{ShellTri3}

Triangulate the inside of a closed chain of existing `Node`s without adding a point
on the chain: every chain segment is an edge of exactly one new triangle, so the
triangles splice into the mesh around the chain. The chain's Node objects are the new
triangles' corners, and so are the `interior_nodes`; every other node is new, `:free`,
with id `id`.

- `chain`: the Nodes in order around the region, closed by repeating the first
  (`chain[end] === chain[1]`), either orientation, level (z within 1 mm, as
  [`Shell`](@ref)).
- `target_edge_length`: mesh size `h` in m. A grid of interior points, spacing at
  most `h` in x and in y, fills the inside; grid points within `_CHAIN_CLEARANCE · h` of
  the chain or of a constrained line or patch outline are dropped (register A-65(b)
  on this path). This does not bound the triangles' angles (see
  `_CHAIN_CLEARANCE` for measured angles against chain spacing); `min_angle` does.
  Ruppert refinement is not used: it splits
  boundary segments, which would put points on the chain.
- `min_angle`: the smallest interior angle the caller accepts (rad, required, in
  `(0, π/3]`). Every new triangle is checked with [`shell_shape_ok`](@ref) against
  +z; if any fails, the call throws `AsapAnalysisError(:zone_shape, …)` naming the worst
  triangle, as `move_zones!` does (A-1087). `remesh_region` has no zone id, so
  `data.zones` is empty: the caller names the zone (one call per zone).
- `patches`, `regions`, `constrained_lines`: as in `Shell` (plan coordinates, m).
  Patch and region outlines are mesh edges, so each patch's tagged area is exact. A
  remeshed region is part of a mesh, so `region_triangles` is not run here; run it on
  the spliced mesh.
- `interior_nodes`: existing `Node`s (a column's Node, so `footprint_links` can tie the
  rebuilt zone to it) that become triangle corners at their own positions, as in
  `Shell`: the same objects, so their DOFs are shared (register A-1087). Each must be on
  the level plane (1e-3 m), strictly inside the chain and off every patch or region
  outline: more than 1e-6 m (the mesher's point-merge distance) from each. A Node within
  1e-6 m of a constrained line (on it, at a vertex or at a crossing) is a vertex of the
  line, as in `Shell`: the line is split at the Node's own position, and a vertex within
  1e-6 m merges onto it, so the line's mesh edges run through the Node (A-1087 amendment:
  column Nodes on cell and panel lines). A grid point closer than
  `_NODE_CLEARANCE · h` to a Node is dropped, so the Node takes its place.

Throws `ArgumentError` for an open chain, fewer than 3 nodes, a self-crossing or
touching chain, nodes off the level plane, a constrained line with a non-finite
vertex or a piece outside the chain, a patch vertex outside the chain, a patch outline or constrained line that
meets the chain away from a chain node, and when the triangulation leaves a chain
segment in other than exactly one triangle, and, naming the node and its position, for an
interior Node given twice, off the plane, not strictly inside the chain, on a
patch or region outline, or within 1e-6 m of another.
"""
function remesh_region(
    chain::Vector{Node},
    section::ShellSection;
    target_edge_length::Real,
    min_angle::Real,
    patches::Vector{ShellPatch} = ShellPatch[],
    regions::Vector{ShellRegion} = ShellRegion[],
    constrained_lines::Vector{Vector{NTuple{2, Float64}}} = Vector{NTuple{2, Float64}}[],
    interior_nodes::Vector{Node} = Node[],
    id::Symbol = :shell,
    material_axis = nothing,
    reference_normal = (0.0, 0.0, 1.0),
)
    h = Float64(target_edge_length)
    h > 0 || throw(ArgumentError("remesh_region: target_edge_length = $h m must be positive"))
    length(chain) >= 4 && chain[end] === chain[1] || throw(ArgumentError(
        "remesh_region: the chain is not closed (its last Node must be its first, " *
        "chain[end] === chain[1]); got $(length(chain)) Nodes from $(chain[1].position) " *
        "to $(chain[end].position)"))
    nodes = chain[1:end-1]
    nc = length(nodes)
    z_val = _level_z(nodes)
    pts = [(nd.position[1], nd.position[2]) for nd in nodes]
    x0, y0 = minimum(first, pts), minimum(last, pts)
    length(_check_polygon([(p[1] - x0, p[2] - y0) for p in pts], "remesh_region chain")) == nc ||
        throw(ArgumentError("remesh_region: two consecutive chain Nodes are at the same point: $pts"))
    if _polygon_area(pts) < 0                       # DT wants the boundary counter-clockwise
        reverse!(nodes)
        reverse!(pts)
    end

    tol = 1e-6
    inside(p) = _point_in_polygon(p, pts) || _is_on_boundary_edge(p, pts, tol)
    for patch in patches, v in patch.vertices
        inside(v) || throw(ArgumentError(
            "remesh_region: patch $(patch.id) has a vertex at $v m outside the chain"))
    end
    _check_shell_input(pts, Vector{Tuple{Float64, Float64}}[], constrained_lines, ShellPatch[],
                       _geom_length_tol((pts,)); what = "remesh_region")

    # Patch outlines and constrained lines as constrained edges, cut at the mesh
    # size, in a grid of interior points only.
    patch_lines = _canonical_lines(_outline_lines(
        [[p.vertices for p in patches]; [l for r in regions for l in _region_loops(r)]], pts, []))
    patch_lines, lines = _split_at_crossings(patch_lines, _canonical_lines(constrained_lines))
    chain_dist(p) = minimum(_point_segment_distance(p, pts[i], pts[mod1(i + 1, nc)]) for i in 1:nc)

    # Interior Nodes (A-1087): checked, then seeded and placed as in `Shell`.
    _check_interior_nodes_level(interior_nodes, z_val)
    node_pts = [(nd.position[1], nd.position[2]) for nd in interior_nodes]
    for (k, nd) in enumerate(interior_nodes)
        p = node_pts[k]
        what = "remesh_region: interior node :$(nd.id) at $(nd.position) m"
        findfirst(x -> x === nd, interior_nodes) == k || throw(ArgumentError("$what is given twice"))
        _point_in_polygon(p, pts) && chain_dist(p) > tol || throw(ArgumentError(
            "$what is not strictly inside the chain (distance to it $(chain_dist(p)) m, tolerance $tol m)"))
        _near_constrained_line(p, patch_lines, tol) && throw(ArgumentError(
            "$what is on a patch or region outline"))
    end
    lines = _split_lines_at_points(lines, node_pts, tol)   # a Node on a line is its vertex, as in `Shell`

    lines = _split_constrained_lines(vcat(lines, patch_lines), h)
    xmax, ymax = maximum(first, pts), maximum(last, pts)
    nx, ny = max(1, ceil(Int, (xmax - x0) / h)), max(1, ceil(Int, (ymax - y0) / h))
    dx, dy = (xmax - x0) / nx, (ymax - y0) / ny
    points, interior_node_map = _generate_mesh_points(pts, node_pts)
    for j in 1:(ny - 1), i in 1:(nx - 1)
        p = (x0 + i * dx, y0 + j * dy)
        _point_in_polygon(p, pts) && chain_dist(p) >= _CHAIN_CLEARANCE * h &&
            !_near_constrained_line(p, lines, _CHAIN_CLEARANCE * h) &&
            all(q -> hypot(p[1] - q[1], p[2] - q[2]) >= _NODE_CLEARANCE * h, node_pts) && push!(points, p)
    end
    segments = isempty(lines) ? Set{Tuple{Int, Int}}() :
        _add_constrained_line_geometry!(points, lines, pts)
    for p in points[(nc + 1):end]
        chain_dist(p) > tol || throw(ArgumentError(
            "remesh_region: a patch outline or constrained line meets the chain at $p m, " *
            "away from a chain Node; the chain would gain a point there"))
    end
    tri, inv = _triangulate(points, [collect(1:nc); 1], segments)

    node_map = Dict{Int, Node}(inv[i] => nodes[i] for i in 1:nc)
    for (input_idx, point_idx) in interior_node_map
        _place_interior_node!(node_map, inv[point_idx], interior_nodes[input_idx])
    end
    tri_points = DT.get_points(tri)
    for i in eachindex(tri_points)
        haskey(node_map, i) && continue
        node_map[i] = Node([tri_points[i][1], tri_points[i][2], z_val], :free; id)
    end
    loops = (pts, Vector{Tuple{Float64, Float64}}[])
    shells = _create_shells_from_tri(tri, node_map, section, id;
                                     protected = Base.IdSet{Node}(Iterators.flatten((nodes, interior_nodes))), loops)
    # Every chain segment is an edge of exactly one new triangle.
    count = Dict{Tuple{UInt64, UInt64}, Int}()
    key(a, b) = minmax(objectid(a), objectid(b))
    for s in shells, (a, b) in ((1, 2), (2, 3), (3, 1))
        k = key(s.nodes[a], s.nodes[b])
        count[k] = get(count, k, 0) + 1
    end
    for i in 1:nc
        a, b = nodes[i], nodes[mod1(i + 1, nc)]
        c = get(count, key(a, b), 0)
        c == 1 || throw(ArgumentError(
            "remesh_region: chain segment $(a.position) → $(b.position) is an edge of $c " *
            "new triangles, not 1"))
    end

    up = (0.0, 0.0, 1.0)                            # DT triangles are counter-clockwise
    bad = [s for s in shells if !shell_shape_ok(s, min_angle; normal = up)]
    if !isempty(bad)
        worst = bad[argmin(_shell_min_angle.(bad))]
        where_ = [nd.position for nd in worst.nodes]
        throw(AsapAnalysisError(:zone_shape,
            "remesh_region: $(length(bad)) of $(length(shells)) new triangles fail " *
            "shell_shape_ok with min_angle = $(rad2deg(min_angle))°; the worst, with nodes at " *
            "$where_ m, has a smallest angle of $(rad2deg(_shell_min_angle(worst)))°",
            (zones = Symbol[], worst = [where_], min_angle = Float64(min_angle))))
    end

    _apply_patches!(shells, patches)
    return _set_orientation!(shells, material_axis, reference_normal)
end

"""
Grid points closer than this fraction of the mesh size `h` to the chain are dropped
by [`remesh_region`](@ref); without it a grid point can sit next to the chain (smallest
angles of 1–8° measured on slanted chains). It does not bound the angles. Measured
(10 Dec 2026; eight chains, convex and notched, h = 0.2, 0.25, 0.4 m, chain segments
s = 0.3h to 1.8h): the smallest angle is at least 16.9° for s = 0.5h to 1.0h and as low
as 11.4° outside it; no range of s gave 20° on every chain. `min_angle` makes a
mesh that falls short throw.
"""
const _CHAIN_CLEARANCE = 0.3

"""
Grid points closer than this fraction of the mesh size `h` to an interior Node are dropped
by [`remesh_region`](@ref): within `h/2` the Node takes the grid point's place (A-1087).
Measured (31 Dec 2026; one Node at 225 positions within ±0.35 m of the centre of five chains,
squares, a rotated square, an octagon and a 2.1 × 1.65 m rectangle, h = 0.2–0.35 m: 4500
meshes): with `_CHAIN_CLEARANCE` (0.3) 640 of 2704 positions within ±0.3 m fell under 20°
where the mesh without the Node passed; with 0.5 the smallest angle is at least 20.8°
except on the octagon at h = 0.3 (18.8°, 12 positions), whose mesh without a Node is
already at 20.6°: there the dropped grid point flips a diagonal by the chain, in a triangle
without the Node, 1.4–1.6h from it. 0.4 gave 17.7°, 0.6 the same worst case as 0.5.
`min_angle` still makes any mesh that falls short throw.
"""
const _NODE_CLEARANCE = 0.5

# ============================================================================
# get_nodes - Extract unique nodes from shells
# ============================================================================

"""
    get_nodes(shells)

Extract all unique nodes from shell elements.

```julia
shells = Shell(corners, section; edge_support_type = :pinned)
model = Model(get_nodes(shells), shells, loads)
```
"""
function get_nodes(shells::AbstractVector{ShellTri3})
    seen = Set{UInt64}()
    nodes = Node[]
    
    for shell in shells
        for node in shell.nodes
            id = objectid(node)
            if !(id in seen)
                push!(seen, id)
                push!(nodes, node)
            end
        end
    end
    
    return nodes
end

function get_nodes(elements::AbstractVector{<:AbstractElement})
    seen = Set{UInt64}()
    nodes = Node[]
    
    for elem in elements
        if hasproperty(elem, :nodes)
            for node in elem.nodes
                id = objectid(node)
                if !(id in seen)
                    push!(seen, id)
                    push!(nodes, node)
                end
            end
        elseif hasproperty(elem, :node_i) && hasproperty(elem, :node_j)
            for node in (elem.node_i, elem.node_j)
                id = objectid(node)
                if !(id in seen)
                    push!(seen, id)
                    push!(nodes, node)
                end
            end
        end
    end
    
    return nodes
end

"""
    _collect_refinement_targets(interior_nodes, patches) -> Vector{Vector{NTuple{2,Float64}}}

`refinement_targets = :auto`: the interior nodes (column connection points) and the
patch centroids (column footprints), as one-point polylines (m), duplicates dropped.
Constrained lines are not targets (user, 15 Dec 2026, B2 Gate A1: a line is refined only
when listed, so a beam line is fine at its ends and coarse at mid-span, 0033 D206), and
boundary conditions are not considered: refinement and fixity are orthogonal.
"""
function _collect_refinement_targets(interior_nodes::Vector{Node}, patches::Vector)
    pts = Tuple{Float64, Float64}[]
    for node in interior_nodes
        push!(pts, (node.position[1], node.position[2]))
    end
    for patch in patches
        push!(pts, patch.center)
    end
    return [[p] for p in unique(pts)]
end
