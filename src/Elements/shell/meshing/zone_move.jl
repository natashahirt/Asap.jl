# ============================================================================
# Column-zone move: the frozen straight-line ring map (register A-191)
# ============================================================================

"""
    ZoneMap

The frozen straight-line ring map of one column zone (register A-191; 0037 D219, user
10 Dec 2026 deci-d99d1805; A-61 answer 3: "exact straight-line map of the ring between
column face and the zone's fixed outline; no smoothing"; `docs/mesh_layout_derivatives.md`
§3.1 and §7.1). Built once by [`zone_map`](@ref) on the first mesh and never recomputed,
so a move is linear in the loop vertices: `X = W V`, and `dX/dp = W dV/dp` exactly.

- `id`: the zone's name, used in every refusal.
- `centre` (m, plan): the point the rays start from (the column centre).
- `loops` (m, plan): the control loops at build, innermost first (the footprint, then any
  loop between, such as a d/2 section), the last the zone's outline, which never moves.
- `nodes`: the zone nodes the map places: every node of the zone's triangles strictly
  inside the outline, in the order of `W`'s rows (a node seed through a move is
  `nodes[i] => W[i, :] · dV/dp`). Nodes on the outline are not listed and never move.
- `W`: `length(nodes) × (1 + Σ length(loops))`, at most four entries per row, each row
  summing to 1. Column 1 is the centre; then the loops' vertices in order.

The fields are read-only: the map is frozen at build, and a changed field (a vector
edited in place) would place the nodes by a map that is no longer the build's.
"""
struct ZoneMap
    id::Symbol
    centre::NTuple{2, Float64}
    loops::Vector{Vector{NTuple{2, Float64}}}
    nodes::Vector{Node}
    W::SparseMatrixCSC{Float64, Int}
    _shells::Vector{ShellTri3}   # the triangles with a node in `nodes`, checked by move_zones!
end

"""
    zone_map(shells, centre, loops; id) -> ZoneMap

The frozen ring map of a column zone of the mesh `shells` (see [`ZoneMap`](@ref)).
`loops` are closed plan polygons (m, either orientation, each vertex once), nested,
innermost first, every one star-shaped from `centre` and the last the zone's fixed outline;
each should be a chain of mesh edges (a region or patch outline), so that the nodes on it
stay on it.

Each node `X` strictly inside the outline lies on the ray from `centre` through it. The ray
meets loop `k` at `P` (edge `e`, fraction `σ` along it) and loop `k + 1` at `Q` (edge `f`,
fraction `τ`), with `X` between them, or meets loop `k` at `X` itself. The node keeps
`σ`, `τ` and its fraction `t` from `P` to `Q`:
`X = (1 − t)((1 − σ) A_e + σ B_e) + t((1 − τ) A_f + τ B_f)`, with `A`, `B` an edge's ends.
Inside the innermost loop `P` is the centre itself. A node on a loop has `t = 0`: it stays
on that loop's edge at its fraction, so a loop's corners stay its corners and a chain of
mesh edges stays one. These rows are `W`.

**The exact derivative contract.** `W` depends only on the mesh at build and the loops
given here; it is never recomputed. Every later placement of the zone's nodes is
`X = W V` (by [`move_zones!`](@ref)), `V` the stacked centre and loop vertices, so the node
positions are linear in `V` and, for any parameter `p` the new loops depend on,
`dX/dp = W dV/dp` exactly (no finite differences, no remeshing): `W` is the Jacobian of the
nodes in the loop vertices, while the connectivity holds.

Throws an `ArgumentError` naming the zone when a loop has fewer than 3 vertices or a
non-finite one, a ray meets a loop at more than one point (not star-shaped from `centre`),
the loops are not nested along a ray, the centre is not strictly inside the innermost
loop, or the zone's nodes are not level (z within 1 mm, as [`Shell`](@ref)): the map is in
plan, so a sloped zone or the zones of several floors in one `shells` would move off their
plane.
"""
function zone_map(shells::AbstractVector{ShellTri3}, centre, loops::Vector{Vector{NTuple{2, Float64}}}; id::Symbol)
    name = "zone_map: zone $id"
    length(centre) == 2 && all(isfinite, centre) || throw(ArgumentError("$name: centre $centre is not a finite plan point"))
    c = (Float64(centre[1]), Float64(centre[2]))
    isempty(loops) && throw(ArgumentError("$name: no loops"))
    for (k, l) in enumerate(loops)
        length(l) >= 3 && all(p -> all(isfinite, p), l) || throw(ArgumentError(
            "$name: loop $k needs at least 3 finite vertices; got $l"))
    end
    outline = loops[end]
    tol = _mesh_plan_tol(shells)
    _point_in_polygon(c, loops[1]) && !_is_on_boundary_edge(c, loops[1], tol) || throw(ArgumentError(
        "$name: centre $c is not strictly inside the innermost loop"))
    inside(p) = _point_in_polygon(p, outline) && !_is_on_boundary_edge(p, outline, tol)
    offs = cumsum([1; length.(loops)])               # column of loop k's first vertex is offs[k] + 1
    # The ray c + s·d meets loop l once: (s, edge, fraction along it).
    function hit(l, d, k, X)
        best = nothing
        for e in eachindex(l)
            a, b = l[e], l[mod1(e + 1, length(l))]
            ex, ey = b[1] - a[1], b[2] - a[2]
            den = d[1] * ey - d[2] * ex
            den == 0 && continue
            qx, qy = a[1] - c[1], a[2] - c[2]
            s = (qx * ey - qy * ex) / den
            σ = (qx * d[2] - qy * d[1]) / den
            (s > 0 && -1e-12 <= σ <= 1 + 1e-12) || continue
            σ = clamp(σ, 0.0, 1.0)
            if best === nothing
                best = (s, e, σ)
            elseif abs(s - best[1]) * hypot(d[1], d[2]) > tol
                throw(ArgumentError("$name: the ray from $c through the node at $X meets loop $k twice; " *
                                    "loop $k is not star-shaped from the centre"))
            end
        end
        best === nothing && throw(ArgumentError("$name: the ray from $c through the node at $X misses loop $k"))
        return best
    end
    nodes = Node[]; seen = IdDict{Node, Nothing}()
    I, J, V = Int[], Int[], Float64[]
    ztri = ShellTri3[]
    for s in shells
        moved = false
        for nd in s.nodes
            X = (nd.position[1], nd.position[2])
            inside(X) || continue
            moved = true
            haskey(seen, nd) && continue
            seen[nd] = nothing
            push!(nodes, nd); r = length(nodes)
            d = (X[1] - c[1], X[2] - c[2])
            if hypot(d[1], d[2]) <= tol
                push!(I, r); push!(J, 1); push!(V, 1.0)
                continue
            end
            hits = [hit(l, d, k, X) for (k, l) in enumerate(loops)]
            for k in 2:length(hits)
                hits[k][1] > hits[k - 1][1] || throw(ArgumentError(
                    "$name: along the ray through the node at $X, loop $k is not outside loop $(k - 1)"))
            end
            L = hypot(d[1], d[2])
            function add(k, w)                         # w × the point at fraction σ on loop k's edge e
                _, e_, σ_ = hits[k]
                push!(I, r, r); push!(J, offs[k] + e_, offs[k] + mod1(e_ + 1, length(loops[k])))
                push!(V, w * (1 - σ_), w * σ_)
            end
            k_on = findfirst(h -> abs(h[1] - 1) * L <= tol, hits)
            if k_on !== nothing
                add(k_on, 1.0)
                continue
            end
            k = findlast(h -> h[1] < 1, hits)          # P on loop k (the centre when nothing)
            sP = k === nothing ? 0.0 : hits[k][1]
            sQ = hits[k === nothing ? 1 : k + 1][1]
            t = (1 - sP) / (sQ - sP)
            if k === nothing
                push!(I, r); push!(J, 1); push!(V, 1 - t)
            else
                add(k, 1 - t)
            end
            add(k === nothing ? 1 : k + 1, t)
        end
        moved && push!(ztri, s)
    end
    if !isempty(nodes)
        zlo, zhi = extrema(nd.position[3] for nd in nodes)
        zhi - zlo <= 1e-3 || throw(ArgumentError(
            "$name: its nodes span z = $zlo to $zhi m; a zone is level (one floor, z within 1 mm)"))
    end
    W = sparse(I, J, V, length(nodes), offs[end])
    return ZoneMap(id, c, [copy(l) for l in loops], nodes, W, ztri)
end

"""
    move_zones!(model, shells, regions, moves; min_angle = deg2rad(20)) -> Dict{Symbol, Vector{Int}}

Move column zones to new loops by their frozen ring maps (register A-191; 0037 D219), all
in one step: `moves` is a vector of `zone::ZoneMap => new_loops`, `new_loops` the zone's
loops at the new sizes (m, plan, the same vertices in the same order; the engine places
them from the column's c1 × c2 in its local axes, A-126). Then, once for all zones:

1. every zone node is placed at `W · V_new` (z kept); nodes off the zones are not touched;
2. every triangle of a zone is checked against its normal before the move: a positive
   signed area (not inverted) and no interior angle under `min_angle` (rad, in (0, π/3]);
3. `region_triangles(shells, regions)` with `regions` at the new sizes (D220's four
   assertions; a topology change fails here);
4. `update!(model; geometry = true)`: same connectivity, so the stiffness keeps its
   sparsity pattern (a factor refactors on its symbolic analysis while the link pattern
   holds).

**The exact derivative contract** (see [`ZoneMap`](@ref)): the moved positions are
`X = W V_new` exactly, so `dX/dp = W dV_new/dp` for any parameter of the new loops (a column
size, say): the derivative of every quantity of the moved mesh is exact through `W`, with
no remeshing, as long as the move is accepted (steps 2 and 3 pass, the connectivity holds).

Returns the classification of step 3, for [`region_cut`](@ref). If step 2 or 3 fails,
every node is put back where it was (bitwise) and the call throws, naming the zone (step 2)
or the region (step 3): the caller remeshes (a restart point per A-131; graded rebuild
register A-192). The statics link (0037 D222, 2% per cut) is the
caller's, after the solve, with the same remedy.

Throws `ArgumentError` when the model was never processed (nothing moves), and naming the
zone when `new_loops` does not match the zone's loops in
count or vertex counts, has a non-finite vertex, moves the outline (the last loop must
equal the build's, bitwise) or moves the footprint's centre (the mean of the first loop's
vertices; register A-204), and when two moves name the same zone or share a node.

Column resize, in order (A-190 convention): this call (move and `update!`), then the
column's footprint links again for the new footprint (a [`RigidLink`](@ref) from the
column node to every node of the footprint's triangles), replacing its old links in
`model.links`, then `update!(model; values_only = true)` and [`refactor!`](@ref)
(proposal 0061: a factor from before the re-link refuses until then).
"""
function move_zones!(model::Model, shells::AbstractVector{ShellTri3}, regions::Vector{ShellRegion},
                     moves::AbstractVector{<:Pair{ZoneMap}}; min_angle::Real = deg2rad(20))
    # before any node moves: the restore's update! would refuse an unprocessed model and
    # hide this error (critic, 25 Dec 2026)
    model._processed || throw(ArgumentError(
        "move_zones!: the model was never processed; call process!(model) first. Nothing moved."))
    ids = [z.id for (z, _) in moves]
    allunique(ids) || throw(ArgumentError("move_zones!: a zone is moved twice: $ids"))
    owner = IdDict{Node, Symbol}()
    for (z, new) in moves
        name = "move_zones!: zone $(z.id)"
        length(new) == length(z.loops) && all(k -> length(new[k]) == length(z.loops[k]), eachindex(new)) ||
            throw(ArgumentError("$name: new loops have $(length.(new)) vertices; the zone's have $(length.(z.loops))"))
        all(l -> all(p -> all(isfinite, p), l), new) || throw(ArgumentError("$name: a new loop has a non-finite vertex"))
        Tuple.(new[end]) == z.loops[end] || throw(ArgumentError(
            "$name: the outline moved; a zone's outline is fixed (0037 D219)"))
        # The centre is a fixed vertex of W: a resize that moves the footprint's centre
        # (an eccentric resize) would leave the column node behind (register A-204).
        mean(l) = (sum(first, l) / length(l), sum(last, l) / length(l))
        m0, m1 = mean(z.loops[1]), mean(new[1])
        hypot(m1[1] - m0[1], m1[2] - m0[2]) <= _GEOM_RTOL * hypot(m0[1], m0[2], 1.0) || throw(ArgumentError(
            "$name: the footprint's centre moves from $m0 to $m1 m; an eccentric resize is not a zone move (A-204)"))
        for nd in z.nodes
            haskey(owner, nd) && throw(ArgumentError("$name: node at $(nd.position) is also in zone $(owner[nd])"))
            owner[nd] = z.id
        end
    end
    saved = [[nd.position for nd in z.nodes] for (z, _) in moves]
    # Putting the nodes back is an edit too (0060 §2.4: an undo is an edit), so the
    # restore ends with the update that covers it: the model reads as before the call.
    function restore()
        for ((z, _), ps) in zip(moves, saved), (nd, p) in zip(z.nodes, ps)
            nd.position = p
        end
        update!(model; geometry = true)
    end
    for (z, new) in moves
        Vx = [z.centre[1]; [p[1] for l in new for p in l]]
        Vy = [z.centre[2]; [p[2] for l in new for p in l]]
        x, y = z.W * Vx, z.W * Vy
        for (i, nd) in enumerate(z.nodes)
            nd.position = (x[i], y[i], nd.position[3])
        end
    end
    for (z, _) in moves
        bad = [s for s in z._shells if !shell_shape_ok(s, min_angle)]
        if !isempty(bad)
            where_ = [nd.position for nd in argmin(_shell_min_angle, bad).nodes]
            restore()
            throw(ArgumentError("move_zones!: zone $(z.id): $(length(bad)) triangle(s) inverted or under " *
                                "$(rad2deg(min_angle))°; the worst, now at $where_ m; nothing moved. Rebuild the zone"))
        end
    end
    tri = try
        region_triangles(shells, regions)
    catch
        restore()
        rethrow()
    end
    update!(model; geometry = true)
    return tri
end
