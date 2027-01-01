# =============================================================================
# The recovery map: demands D = R·U + C (docs/solve_plan.md §2.1, §2.4; Register A-8)
# =============================================================================
#
# Every row is affine in (u, loads) and separable. R is the existing kernel applied to
# each unit vector of the row's DOFs with no loads, composed with the rigid-link map
# `G[:, dofs]` (or the selection of `dofs`); C is the kernel with u = 0 and the column's
# loads. No new formula: the kernels are `_internal_forces!`, `_deflections!` (piece 2),
# the reaction rows `Gᵀ(S·u − F)` of `_restrained_rows!` and the shell resultant map
# `Br` stored with each ShellTri3's stiffness (piece 4).

"""
    RecoveryRow(quantity, target, k, ξ, part = 0)

One demand row of a [`RecoveryMap`](@ref) (docs/solve_plan.md §2.4):

| `quantity` | `target` | `k` | row |
|---|---|---|---|
| `:u` | node | 1–6 | nodal displacement, global axes (m, rad) |
| `:reaction` | node | 1–6, a restrained DOF | the force the support applies to the structure, `(Gᵀ(S·u − F))[d]` (N, N·m), as `reactions!` |
| `:spring_force` | spring | 1–6 | force the spring exerts on the structure, `−stiffness[k]·u` (N, N·m); 0 on a restrained DOF |
| `:link_force` | rigid link | 1–6, a component the link ties | the force the link applies to its slave node b, `(S·u − F)[d]` at b's DOF d (N, N·m): the `c = K u − F` of the links' own geometric stiffness ([`_link_fr`](@ref)) |
| `:P, :Vy, :Vz, :T, :Mz, :My` | frame element | 0 | internal force at `x = ξ·L` (N, N·m; [`_internal_forces!`](@ref)) |
| `:deflection` | frame element | 1–3 global X, Y, Z; 4–6 local x, y, z | member displacement at `x = ξ·L` (m; [`_deflections!`](@ref)) |
| `:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz` | ShellTri3 | 0 (the element's material frame) | centroid resultant (N/m, N·m/m; [`_shell_resultants!`](@ref)) |
| `:cut` | a [`ShellCut`](@ref) (index in `recovery_map`'s `cuts`) | 1 force along ẑ, 2 moment about t, 3 moment about ν | free-body section read (N, N·m) |

`target` is a position in `model.nodes`, in `model.frame_elements`, in
`model.shell_elements`, in `model.springs`, in `model.links` or, for `:cut`, in the `cuts` passed to
[`recovery_map`](@ref). `ξ` is the station as a fraction of the
element length, in [0, 1] (as `PointLoad.position`), and `0.0` for node, spring, link and
shell rows. Shell rows are centroid values (Q6; a point value is the caller's
weighted sum of centroid rows); a `membrane_only` shell's M and Q rows are 0, as its
stiffness. Shell rows are in each element's material frame, as `ShellInternalForces`
(x the projected `material_axis`, global X by default; z on the `reference_normal` side,
+Z by default; user decision 16 Dec 2026, A-497): the same axes for every element of a
plane with the same keywords, whatever the node order, so rows of neighbouring elements
sum (a point read sums them, G-3). On a floor with the defaults they are global X, Y,
hogging-positive (+z face in tension). The element-axis and plan-axis frames (`k = 1`)
were deleted with it: a frame the material frame does not give is the caller's rotation
of these rows. End forces are the rows at `ξ = 0` and `ξ = 1`. At a point load's position a shear row gives the value just right
of the load. On an eccentric member, force rows are the member-end forces on the offset
line and deflection rows the displacements of that line (Q16); members with axial
offsets throw.

`part` selects a part of a split `:cut` row (register A-202, A-265; Asap 1.6.0): `0` (the
default) is the whole cut, `p ≥ 1` the terms of the side elements in part `p` of the cut's
`part` ([`ShellCut`](@ref)). It is `0` on every other row.
"""
struct RecoveryRow
    quantity::Symbol
    target::Int
    k::Int
    ξ::Float64
    part::Int
    RecoveryRow(quantity, target, k, ξ, part = 0) = new(quantity, target, k, ξ, part)
end

"""
    ShellCut(nodes, elements, origin, axis; part = nothing)

A free-body section of a shell region for `:cut` rows of [`recovery_map`](@ref)
(G-1; proposal 0037 D217; user decision 15 Dec 2026). `nodes` are the cut nodes (positions in
`model.nodes`), `elements` the ShellTri3 on the named side (positions in
`model.shell_elements`), `origin` the point O (m) and `axis` the cut direction t (a
nonzero vector in the plane of the side; normalised here). ẑ is the side's common
element normal (every side element wound the same way), ν = t × ẑ.

The row is the force and moment exerted on the side's body (its elements and the rigid
links internal to it) by the rest of the structure, through the cut nodes and through the
model's rigid links (`model.links`; proposal 0061 §5.1, approved 16 Dec 2026):
`Σ_e Σ_{n ∈ cut ∩ e} (K_e u_e − f_e)_n + Σ_ℓ s_ℓ f_ℓ`, the first sum over the side elements
e (`K_e + K_G,e` on a factor with a geometric stiffness, [`recovery_map`](@ref)), with forces
taken about O: k = 1 the force along ẑ, k = 2 the moment about t through O, k = 3 the
moment about ν through O, all in global axes, from the element's stored stiffness `K`
and its share `f_e` of each `AreaLoad` (`p·area/3` per node, as the load assembly). When
nothing but side shells attaches to the side's off-cut nodes, the equilibrium of each of
them makes this equal to minus the loads on the side elements and the reactions and node
loads at those nodes (a free body). A frame member or a spring at an off-cut side node is
not part of the row: the row stays the force on the side's shells alone, and the free-body
equality then needs that member's or spring's end force too (the caller adds it). On a
factor with a geometric stiffness, `K_G,e` vanishes on a rigid translation but not on a
rigid rotation, so the force row keeps this free body and the moment rows differ from it
by the side's membrane term `Σ_e ρᵀ K_G,e u_e` (`ρ` the rigid rotation about the row's
axis through O): moments are taken about the undeformed positions. Loads and reactions applied at the cut nodes themselves are not counted (the
caller adds them).

The link term (audit S-3, made exact): for a link ℓ with master m and slave b, `f_ℓ` is the
force and moment ℓ applies to b, `((S + K_G)u − F)_b` on ℓ's tied components (the ones it
does not release; zero on the others), with `S + K_G` the matrix
the factor solved and `F = P − Pf` the node loads and the equivalent nodal loads of
element loads at b, taken about O with b's arm, and
`s_ℓ = [b is an off-cut node of the side] − [m is an off-cut node of the side]` (a node of a
side element that is not a cut node). So a link with its master off the cut in the side
and its slave at a cut node (a column footprint, column side) gives `−f_ℓ`, the push of
the cut node on the link; a link internal to the side, with both ends at cut nodes, or
with its slave at a cut node and its master off the side gives nothing; a link from an
off-cut side node across the cut or off the mesh gives the force it applies to the side.
Without links the row is unchanged. Two sides of one cut are equal and opposite when every
link end is a node of one side or a cut node (0061 §5.2). The link term's derivative
(0061 §5.4) is in [`demand_tangent`](@ref) and [`demand_adjoint`](@ref). Asap's
own signs: nothing is converted (0037 D225 converts at the floor service).

Parts (register A-202, A-265; Asap 1.6.0): `part[i]` is the part id of side element
`elements[i]` (ids exactly `1:P`, each used, P ≤ 255), stored in `part` (empty: not split). A
`:cut` row with `RecoveryRow.part = p` keeps only the terms of part `p`: the `K_e u_e − f_e`
of its side elements at the cut nodes, their `AreaLoad` shares, and the link terms whose
off-cut side end (b for `s = +1`, m for `s = −1`) is on part `p`'s elements. The parts'
rows sum to the whole row (`part = 0`) to round-off. They partition the whole row's terms
and are not free bodies of the parts (the force between parts through off-cut nodes, and
a link with both ends off the cut in different parts, `s = 0`, are in no row). The side
and separation checks stay on the whole side. A split cut whose link term has its off-cut
side end on elements of two parts is refused (`ArgumentError` naming the link).

`ShellCut` throws `DimensionMismatch` when `part` and `elements` differ in length and
`ArgumentError` when the part ids are not exactly `1:P` or P > 255.
`recovery_map` throws `ArgumentError` when a cut node or side element is out of range or
repeated, a side element is not a ShellTri3, the side elements are not coplanar to
`FLOOR_PLANAR_RTOL` with one winding, `axis` is not in their plane, or a side node off
the cut belongs to a shell element not on the side (the cut does not separate the side).
"""
struct ShellCut
    nodes::Vector{Int}
    elements::Vector{Int}
    origin::NTuple{3, Float64}
    axis::NTuple{3, Float64}
    part::Vector{Int}
    function ShellCut(nodes::AbstractVector{<:Integer}, elements::AbstractVector{<:Integer},
                      origin, axis; part::Union{Nothing, AbstractVector{<:Integer}} = nothing)
        (length(origin) == 3 && length(axis) == 3) || throw(DimensionMismatch(
            "ShellCut: origin and axis need 3 components."))
        t = (Float64(axis[1]), Float64(axis[2]), Float64(axis[3]))
        n = sqrt(_dot3(t, t))
        (n > 0 && isfinite(n)) || throw(ArgumentError("ShellCut: axis $axis is zero or not finite."))
        pt = part === nothing ? Int[] : collect(Int, part)
        if part !== nothing
            length(pt) == length(elements) || throw(DimensionMismatch(
                "ShellCut: part has $(length(pt)) entries; elements has $(length(elements))."))
            np = isempty(pt) ? 0 : maximum(pt)
            (np >= 1 && minimum(pt) >= 1 && all(p -> p in pt, 1:np)) || throw(ArgumentError(
                "ShellCut: part ids must be exactly 1:P, each used (got $(sort!(unique(pt))))."))
            np <= typemax(UInt8) || throw(ArgumentError(
                "ShellCut: $np parts; at most $(Int(typemax(UInt8))) (the cut frame stores them as UInt8)."))
        end
        return new(collect(Int, nodes), collect(Int, elements),
                   (Float64(origin[1]), Float64(origin[2]), Float64(origin[3])),
                   (t[1] / n, t[2] / n, t[3] / n), pt)
    end
end

"""The number of parts of `cut` (0 when not split)."""
_nparts(cut::ShellCut) = isempty(cut.part) ? 0 : maximum(cut.part)

"""
    region_cut(model, shells, regions, tri, id, edges; loop = 1, origin = nothing, axis = nothing) -> ShellCut

The [`ShellCut`](@ref) along a chain of region `id`'s outline edges, with that region's
triangles as the named side (0037 D221: a cut is a chain of region-boundary edges). The
caller names the region and the edges; the mesh work (which nodes lie on the chain, which
triangles are the region's) happens here.

- `shells`, `regions`: the floor's triangles (in `model`) and the regions it was meshed
  with; `tri = region_triangles(shells, regions)`, run once per mesh by the caller (D220's
  four assertions run there) and passed to every cut, so the side is the region's
  triangles by their vertices, never by centroid. `tri` must come from the current mesh:
  re-run it after a remesh or a node move (`move_zone!`). A `tri` of another size than
  `shells` is refused; one from the same mesh before a move is the caller's contract.
- `edges`: edge indices of the region's loop `loop` (1 the outline, `1 + k` hole `k`);
  edge `k` runs from vertex `k` to vertex `k + 1` (the last to the first). Each must
  follow the one before it around the loop (cyclically); all of them is the closed loop.
- `origin`, `axis` (m; 3-vectors): as in `ShellCut`. Left out, the chain must be one
  straight open line of the outline (`loop = 1`): `origin` is its first point (at the z of a
  cut node: the side is level to `FLOOR_PLANAR_RTOL`, register A-201) and `axis` runs along it
  with the region on its left seen from +z, whatever the orientation the region's vertices
  were given in, so the moment about the axis has one sign.

The cut nodes are the model positions of the side triangles' nodes on the chain (within
the mesh's snap tolerance, as `region_triangles`). Throws an `ArgumentError` naming the
region when it is not in `regions`, `loop` or an edge is out of range or repeated, the
edges are not contiguous, no node lies on the chain, a triangle is not in `model`, or
`origin`/`axis` are left out of a chain that is not one straight open line of the outline,
and when `id` names more than one region (ids are not unique across families otherwise).
The checks `recovery_map` makes on every cut (coplanar side, the cut separates the side)
still apply: a chain whose region also borders other triangles off the chain is refused
there. A frame member or spring at an off-cut side node is not refused: the row is then the
force on the side's shells alone and the caller adds that member's force ([`ShellCut`](@ref)).
"""
function region_cut(model::Model, shells::AbstractVector{ShellTri3}, regions::Vector{ShellRegion},
                    tri::Dict{Symbol, Vector{Int}}, id::Symbol, edges::AbstractVector{<:Integer};
                    loop::Integer = 1, origin = nothing, axis = nothing)
    _check_synced(model._log, _GEOMETRY, "region_cut")   # 0060 §2.7
    hits = findall(r -> r.id === id, regions)
    isempty(hits) && throw(ArgumentError("region_cut: region $id is not in `regions`"))
    length(hits) == 1 || throw(ArgumentError(
        "region_cut: region id $id names $(length(hits)) regions (families $([regions[i].family for i in hits])); ids must be unique"))
    ri = hits[1]
    r = regions[ri]
    name = "region_cut: region $id (family $(r.family))"
    loops = _region_loops(r)
    1 <= loop <= length(loops) || throw(ArgumentError(
        "$name: loop $loop is out of range 1:$(length(loops)) (1 the outline, then the holes)"))
    v = loops[loop]
    n = length(v)
    isempty(edges) && throw(ArgumentError("$name: no edges"))
    all(k -> 1 <= k <= n, edges) || throw(ArgumentError("$name: edges $edges are out of range 1:$n of loop $loop"))
    allunique(edges) || throw(ArgumentError("$name: edges $edges repeat an edge"))
    for i in 2:length(edges)
        edges[i] == mod1(edges[i - 1] + 1, n) || throw(ArgumentError(
            "$name: edges $edges are not contiguous: edge $(edges[i]) does not follow edge $(edges[i - 1]) around loop $loop"))
    end
    pts = [v[mod1(edges[1] + i, n)] for i in 0:length(edges)]   # the chain's vertices, in order
    haskey(tri, r.family) && length(tri[r.family]) == length(shells) || throw(ArgumentError(
        "$name: `tri` has no family $(r.family) for these $(length(shells)) shells; pass region_triangles(shells, regions) of the current mesh"))
    fam = tri[r.family]
    tol = _mesh_plan_tol(shells)
    on(p) = any(k -> _point_on_segment(p, pts[k], pts[k + 1], tol), 1:(length(pts) - 1))
    elements, nodes = Int[], Int[]
    for (e, s) in enumerate(shells)
        fam[e] == ri || continue
        _is_model_shell(model, s) || throw(ArgumentError("$name: triangle $e of `shells` is not in the model"))
        push!(elements, s.elementID - model.nFrameElements)
        for nd in s.nodes
            on((nd.position[1], nd.position[2])) && push!(nodes, nd.nodeID)   # model.nodes[nodeID] === nd: Model merged it
        end
    end
    unique!(nodes)
    isempty(nodes) && throw(ArgumentError("$name: no mesh node lies on edges $edges of loop $loop"))
    if origin === nothing || axis === nothing
        (origin === nothing && axis === nothing) || throw(ArgumentError("$name: pass both origin and axis, or neither"))
        a, b = pts[1], pts[end]
        L = hypot(b[1] - a[1], b[2] - a[2])
        straight = loop == 1 && length(edges) < n && L > tol &&
                   all(p -> abs((b[1] - a[1]) * (p[2] - a[2]) - (b[2] - a[2]) * (p[1] - a[1])) <= tol * L, pts)
        straight || throw(ArgumentError(
            "$name: edges $edges of loop $loop are not one straight open line of the outline; pass origin and axis"))
        s = _polygon_area(v) > 0 ? 1.0 : -1.0   # the region on the left of the axis
        z = model.nodes[nodes[1]].position[3]
        origin = (a[1], a[2], z)
        axis = (s * (b[1] - a[1]), s * (b[2] - a[2]), 0.0)
    end
    return ShellCut(nodes, elements, origin, axis)
end

const _CutFrame = NamedTuple{(:ẑ, :t, :ν, :iscut, :part),
    Tuple{NTuple{3, Float64}, NTuple{3, Float64}, NTuple{3, Float64}, BitVector, Vector{UInt8}}}

"""
    RecoveryMap

The affine demand map of [`recovery_map`](@ref): for basis column `j`,
`D[:, j] = R·U[:, j] + C[:, j]` ([`demands!`](@ref)).

- `rows`: the caller's [`RecoveryRow`](@ref)s, in the caller's order;
- `R`: `length(rows) × length(dofs)`, the rows on the solve DOFs; reading it throws
  `ArgumentError` on a map with near-rigid clusters (proposal 0107 §5.1, [`recovery_map`](@ref));
- `C`: `length(rows) × nb`, the load term (member-load fields and sag, applied loads at
  supports, and the loads at a near-rigid cluster's nodes on its routed rows);
- `dofs`: the factor's solve DOFs (rows of `U`);
- `_generation`: the factor's stiffness generation at build;
- `_edits`: the model's edit-log counts at build (levels 1–5, proposal 0060 §2.8); its
  readers refuse it after any later edit of the model, a load edit included (C holds
  loads);
- `_cuts`: the [`ShellCut`](@ref)s of its `:cut` rows (their derivative re-reads them);
- `_frames`: each cut's checked frame (`_cut_frame`), built once with the map;
- `_dep`, `_Rdep`: the factor's tied slave DOFs and the rows on them before the link
  reduction (`R = Rfull·T`, `Rdep = Rfull[:, dep]`; empty without links): a seed that
  moves a link's slave relative to its master changes `u` there by `δ = dT u_r` beyond
  `T du_r` (0061 §4.2).

R and C hold stiffness, geometry and load values: rebuild after any size or geometry
change, or any change to a basis load's value (docs/solve_plan.md §2.4, rebuild rule).
The map owns its basis loads (0060 §2.5), so an edit of one, as of any object of the
model, is refused through `_edits`. Underscored fields are internal (0067 §5.5).
"""
struct RecoveryMap
    rows::Vector{RecoveryRow}
    R::SparseMatrixCSC{Float64, Int}
    C::Matrix{Float64}
    dofs::Vector{Int}
    _generation::Int
    _edits::NTuple{5, Int}
    _cuts::Vector{ShellCut}               # the `cuts` the map was built with (`:cut` rows)
    _frames::Vector{_CutFrame}            # their frames, as built (audit S-6)
    _dep::Vector{Int}                     # tied slave DOFs (0061 §4.2)
    _Rdep::SparseMatrixCSC{Float64, Int}  # the rows on them before the reduction
    _geometric::Bool                      # reaction rows with a caller's K_G (`geometric_stiffness`)
    _clusters::Vector{Vector{Int}}        # members of the clusters its rows re-solve (0107 §5.1); read only (`_NONE_SOLVED` when none)
end

# 0107 §5.1: a row routed through a cluster is `H·z_B + y·F_U`, the load on the cluster's own
# DOFs in C, so on such a map R·u is not a load-free linear map of u: reading `R` throws.
function Base.getproperty(m::RecoveryMap, s::Symbol)
    (s === :R && !isempty(getfield(m, :_clusters))) && _throw_cluster_R(m)
    return getfield(m, s)
end

@noinline _throw_cluster_R(m::RecoveryMap) = throw(ArgumentError(
    "RecoveryMap.R: the map routes rows through the near-rigid cluster(s) of frame elements " *
    "$(getfield(m, :_clusters)) (proposal 0107 §5.1). On those rows R·U is exact only with the " *
    "map's C for the same loads, which holds the loads at the clusters' nodes, so R alone is " *
    "not a linear map of displacements: use demands!, with every load pattern as a basis column."))

const _FORCE_ROWS = (:P, :Vy, :Vz, :T, :Mz, :My)
const _NO_CUT_LINKS = Vector{NTuple{3, Int}}[]   # the cuts' link terms of a factor without links (never written)
const _SHELL_ROWS = (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)

"""
    recovery_map(model, f::StiffnessFactor, rows, basis; cuts, geometric_stiffness) -> RecoveryMap

The recovery map of `rows` (a vector of [`RecoveryRow`](@ref)) for the load basis
`basis` (one vector of loads of `model` per column, as [`load_matrix`](@ref)) on the
factor `f` (docs/solve_plan.md §2.4):

- R: row `r` is `Σₖ cₖ · Gs[gidₖ, :]`, `Gs = G[:, f._dofs]` (or the selection of
  `f._dofs` with nothing tied), where `cₖ` is the row's kernel on the k-th unit vector of
  its DOFs with no loads: 1 for `:u`, `−stiffness[k]` for `:spring_force`, the row `d` of
  `Gᵀ S` for `:reaction` (so `R[r, :] = (Gᵀ S G)[d, f._dofs]`),
  `_internal_forces!`/`_deflections!` on each of the element's 12 unit vectors, for
  shell rows the row of the element's `Br` (its kernel on the 18 unit vectors), and for
  `:link_force` the row `d` of `S` at the slave's DOF, before the link reduction (so
  `R[r, :] = (S G)[d, f._dofs]`).
- C: for column `j`, the kernel with `u = 0` and column `j`'s loads: the member loads on
  the row's element (`accumulate_force!`, `accumulatedisp!`) for member rows,
  `−(Gᵀ (p_j − pf_j))[d]` for `:reaction`, `−(p_j − pf_j)[d]` (not projected: the node
  loads and the equivalent nodal loads of element loads at the slave) for `:link_force`,
  0 for `:u`, `:spring_force` and shell rows.
- `:cut` rows (G-1): R is `w·K_e` on the 6 rows of each cut node of each side element
  (of the row's part, when `RecoveryRow.part ≥ 1`: each term below likewise),
  with `w` the row's weights on that node's force and moment ([`ShellCut`](@ref)); C
  is `−w·f_e` for each `AreaLoad` of column `j` on a side element; on a factor with rigid
  links each link term adds `s·w·(S + K_G)[b's tied DOFs, :]` to R and
  `−s·w·(p_j − pf_j)[b's tied DOFs]` to C ([`ShellCut`](@ref)). `cuts` holds the
  [`ShellCut`](@ref)s the rows' targets index.

On a factor with a geometric stiffness the reaction rows use the matrix it solved,
`S + K_G` (`r = (S + K_G)u − p`, from the factor's copy of `K_G`); displacement, spring and
shell rows take it as they are. `:cut`, member force and `:deflection` rows are refused on
every such factor (proposal 0062 Q5): a caller's `K_G` has first-order loads and no share
per element (no member N, so no exact P-Δ in-span field; critic S2). `:link_force` rows are refused there and with `geometric_stiffness` (below):
their second-order term is the chord term of
[`unreduced_chord_geometric_stiffness`](@ref) at the slave (proposal 0096 §3.3). Second-order member forces come from `solve_pdelta!`'s state
(`ElementInternalForces(element, model)`, register A-469).

`geometric_stiffness`, on a factor without one, is the `K_G` of a second-order solve the
map's `U` comes from (`solve_condensed(…; geometric_stiffness)`, the storey P-Δ of proposal
0096 D475, [`chord_geometric_stiffness`](@ref)): the reaction rows use `S + K_G`, so they
are that solve's `(S + K_G)u − p`, and every other row is as on the factor (member rows the
first-order `k_e u` of D475). Pass the same `K_G` and `U` as that solve: a map built with
one `K_G` does not check that `U` came from it. With D475's stiffness factor β (system
`(βS + K_G)u = F`) the rows hold `S` and `K_G` in one matrix and cannot scale them apart:
build the map with `K_G/β` and take reactions `β·(R·U) + C`, which is `(βS + K_G)u − p`.
`R·U + C` there is wrong (25% at β = 0.8 on the 0096 test frame). Equivalently, without
this keyword: reactions `β·(R·U) + C + (K_G u)[d]` from a first-order map, `u` the full
displacements (`K_G` linear in the combination factors, so per gravity key it superposes). `:cut` and `:link_force` rows are refused with it, as on a factor with one; a
map built with it is refused by [`demand_tangent`](@ref) and [`demand_adjoint`](@ref) (its
`K_G` depends on the axial forces, which the first-order tangent does not carry), and so is
a map with `:link_force` rows (their partials are not built).

Near-rigid clusters (proposal 0107 §5.1): when a basis column's `U` on `f` has a cluster the
decision pass solves, its members' force rows, its reaction rows and the link rows at its tied
slave DOFs are formed from its 256-bit block by elimination: R holds `H = a_B − K_BU K_UU⁻¹ a_U`
on the block's boundary (rounded once) and C adds `a_Uᵀ K_UU⁻¹ F_U`, so `R·U + C` is the
block's statics with its boundary at `U`. `RecoveryMap._clusters` lists their members (every
column; a zero-load column changes nothing); [`demand_tangent`](@ref) and
[`demand_adjoint`](@ref) differentiate the same rows. On such a map `R·u` is not the rows for
a `u` whose loads reach a cluster's nodes (they are in C, column by column), so reading
`m.R` throws `ArgumentError`: put every load pattern in the basis and use [`demands!`](@ref).

With `exclude_shells` the reaction rows use `S` without the shell stiffness, the matrix
the factor solved, and shell and cut rows are 0: shells not in the solved stiffness carry
nothing. Writes nothing but its output.

Throws `ArgumentError`, naming the row or load: `f` not usable with `model` (as
`load_matrix`), a condensation's internal factor, a basis load not of `model`, an unknown
quantity, a target, `k` or `ξ` out of range, a reaction row on an unrestrained DOF, a
`:link_force` row on a component its link releases, a
member row on an element that is not an `Element` or has axial offsets, a shell row on an
element that is not a `ShellTri3`, `:cut`, `:link_force` or member force rows on a factor with a
geometric stiffness, and `geometric_stiffness` on such a factor or with a `:cut` or `:link_force` row
(above); `DimensionMismatch` when `geometric_stiffness` is not `nDOFs × nDOFs`. Throws
`AsapAnalysisError` (kind `:recovery`) on a factor with a geometric stiffness or with
`geometric_stiffness` when a basis column's `U` has a near-rigid cluster that proposal 0107
re-solves (§3, §6; register A-1086): those rows have no near-rigid recovery.
"""
function recovery_map(model::Model, f::StiffnessFactor,
                      rows::AbstractVector{RecoveryRow},
                      basis::AbstractVector{<:AbstractVector{<:AbstractLoad}};
                      cuts::AbstractVector{ShellCut} = ShellCut[],
                      geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing)
    _check_no_hold(f, "recovery_map")
    _check_factor_use(f, model, "recovery_map")
    for (j, loads) in enumerate(basis), load in loads
        _check_basis_load(model, load, j, "recovery_map")
    end
    for loads in basis, load in loads
        _own!(model._log, load)                # C holds it: its edits are model edits (0060 §2.5)
    end
    nparts = Int[_nparts(c) for c in cuts]          # once per cut, not per row
    for (r, row) in enumerate(rows)
        _check_row(model, model._freeDOFs, row, r, nparts)
    end
    cutfr = map(c -> _cut_frame(model, c), cuts)      # (ẑ, t, ν, …) of each cut, checked
    # Each cut's link terms (k, s_k, part) (0061 §5.1); none (and no allocation) without
    # links or shells.
    # The links are the factor's: a link edit since factoring is refused above (0060).
    cutlinks = (f._G === nothing || f._exclude_shells) ? _NO_CUT_LINKS :
        Vector{NTuple{3, Int}}[_cut_link_terms(model, fr, model.links) for fr in cutfr]
    f.has_geometric && _check_no_geometric_rows(rows)
    if f.has_geometric || geometric_stiffness !== nothing
        r = findfirst(row -> row.quantity === :link_force, rows)
        r === nothing || throw(ArgumentError(
            "recovery_map: row $r (:link_force, RigidLink $(rows[r].target)) with a geometric " *
            "stiffness: build link rows on a first-order map (S u − p) and add the chord term " *
            "at the slave from unreduced_chord_geometric_stiffness (proposal 0096 §3.3)."))
    end
    Kg = f._Kg
    if geometric_stiffness !== nothing
        f.has_geometric && throw(ArgumentError(
            "recovery_map: geometric_stiffness given on a factor that already has one; the " *
            "reaction rows use the factor's. Pass it to one of them."))
        size(geometric_stiffness) == (model.nDOFs, model.nDOFs) || throw(DimensionMismatch(
            "recovery_map: geometric_stiffness is $(size(geometric_stiffness)); the model has " *
            "$((model.nDOFs, model.nDOFs))."))
        r = findfirst(row -> row.quantity === :cut, rows)
        r === nothing || throw(ArgumentError(
            "recovery_map: row $r (:cut) with geometric_stiffness: a cut's link terms would " *
            "read the caller's K_G, which has no share per element (0062 Q5)."))
        Kg = sparse(geometric_stiffness)
    end
    # 0107 §6 (critic R3-1, A-1086): the second-order rows have no near-rigid recovery.
    (f.has_geometric || geometric_stiffness !== nothing) && _check_no_near_rigid(model, f, basis)
    rec = (f.has_geometric || geometric_stiffness !== nothing) ? nothing :
        _map_recovery(model, f, rows, basis)             # 0107 §5.1: rows of solved clusters
    nr = length(rows)
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, 12nr); sizehint!(J, 12nr); sizehint!(V, 12nr)   # a member row has ≤ 12 entries
    C = zeros(nr, length(basis))
    St = nothing                                  # (Gᵀ S)ᵀ: column d is row d of Gᵀ S
    Sl = nothing                                  # (S + K_G)ᵀ: column d is row d of S + K_G
    sc = _row_scratch()
    tr_e, Tr = 0, zero(SMatrix{8, 8, Float64, 64})   # resultant rotation of shell tr_e
    for (r, row) in enumerate(rows)
        (rec !== nothing && rec.own[r] != 0) && continue          # 0107: `_map_cluster_rows!`
        q = row.quantity
        if q === :u
            push!(I, r); push!(J, model.nodes[row.target].globalID[row.k]); push!(V, 1.0)
        elseif q === :spring_force
            s = model.springs[row.target]
            push!(I, r); push!(J, s.globalID[row.k]); push!(V, -s.stiffness[row.k])
        elseif q === :link_force
            Sl === nothing && (Sl = sparse(transpose(_link_force_S(model, f))))
            d = model.links[row.target].nodeB.globalID[row.k]
            rv = rowvals(Sl); nz = nonzeros(Sl)
            for p in nzrange(Sl, d)
                push!(I, r); push!(J, rv[p]); push!(V, nz[p])
            end
        elseif q === :reaction
            St === nothing && (St = sparse(transpose(_reaction_rows(model, f, Kg))))
            d = model.nodes[row.target].globalID[row.k]
            rv = rowvals(St); nz = nonzeros(St)
            for p in nzrange(St, d)
                push!(I, r); push!(J, rv[p]); push!(V, nz[p])
            end
        elseif q in _SHELL_ROWS
            if !f._exclude_shells
                sh = model.shell_elements[row.target]::ShellTri3
                # once per element, not per row (a shell's rows are usually consecutive)
                row.target == tr_e ||
                    (Tr = _resultant_rotation(_material_frame(sh, _stored_axes(sh)...)...); tr_e = row.target)
                _shell_coefficients!(I, J, V, r, sh, _shell_row_window(q, Tr)...)
            end
        elseif q === :cut
            if !f._exclude_shells
                c = row.target
                _cut_coefficients!(I, J, V, r, row.k, row.part, model, cuts[c], cutfr[c])
                if !isempty(cutlinks) && !isempty(cutlinks[c])
                    Sl === nothing && (Sl = sparse(transpose(_link_force_S(model, f))))
                    _cut_link_coefficients!(I, J, V, r, row.k, row.part, model, cuts[c], cutfr[c], model.links, cutlinks[c], Sl)
                end
            end
        else
            el = model.frame_elements[row.target]
            _member_coefficients!(I, J, V, r, row, el, sc)
        end
    end
    _load_terms!(C, model, f, rows, basis, sc)
    f._exclude_shells || _cut_load_terms!(C, model, rows, basis, cuts, cutfr, model.links, cutlinks)
    Rz = rec === nothing ? nothing : _map_cluster_rows!(C, model, f, rows, basis, rec)
    Rfull = sparse(I, J, V, nr, model.nDOFs)
    G = f._G
    R = G === nothing ? Rfull[:, f._dofs] : Rfull * G[:, f._dofs]
    Rz === nothing || (R = R + Rz[:, f._dofs])
    dep = G === nothing ? Int[] : copy(model._T.dependent)
    return RecoveryMap(collect(rows), R, C, copy(f._dofs), f._generation, _counts(model._log),
                       collect(cuts), cutfr, dep, Rfull[:, dep], geometric_stiffness !== nothing,
                       rec === nothing ? _NONE_SOLVED : [c.members for c in rec.cls])
end

"""
    demands!(D, m::RecoveryMap, f::StiffnessFactor, U) -> D

`D = m.R·U + m.C` (`length(m.rows) × nb`), for the displacements `U` on the solve DOFs
(`solve(f, load_matrix(model, f, basis))` for the basis `m` was built with). Throws
`ArgumentError` when `f`'s model changed its stiffness or DOF set since factoring, when
the model was edited after `m` was built (any level) or after `f` was factored (levels
2–5; proposal 0060 §2.7), or `m` was built at another stiffness state or on other solve
DOFs (rebuild it); and `DimensionMismatch` on sizes.
"""
function demands!(D::StridedMatrix{Float64}, m::RecoveryMap, f::StiffnessFactor,
                  U::StridedMatrix{Float64})
    model = f._model
    f._generation == (model._stiffness_generation::Int) || throw(ArgumentError(
        "demands!: the factor's model changed its stiffness or DOF set since factoring; " *
        "refactor!(f, model), rebuild the recovery map and solve again."))
    (m._generation == f._generation && m.dofs == f._dofs) || throw(ArgumentError(
        "demands!: the recovery map was built at another stiffness state or on other " *
        "solve DOFs than the factor; rebuild it with recovery_map."))
    _check_map_edits(m, f, model, "demands!")
    size(U, 1) == length(m.dofs) || throw(DimensionMismatch(
        "demands!: U has $(size(U, 1)) rows; the map has $(length(m.dofs)) solve DOFs."))
    size(U, 2) == size(m.C, 2) || throw(DimensionMismatch(
        "demands!: U has $(size(U, 2)) columns; the map's basis has $(size(m.C, 2))."))
    size(D) == (length(m.rows), size(U, 2)) || throw(DimensionMismatch(
        "demands!: D is $(size(D)); expected $((length(m.rows), size(U, 2)))."))
    mul!(D, getfield(m, :R), U)
    D .+= m.C
    return D
end

"""The map's snapshot at every level and the factor's at levels 2–5 equal the live
counts of the model's log (0060 §2.8); throws naming the edit otherwise."""
@inline function _check_map_edits(m::RecoveryMap, f::StiffnessFactor, model::Model, who::String)
    log = model._log
    _check_snapshot(log, m._edits, _LOADS, who, "RecoveryMap", "Rebuild it with recovery_map.")
    _check_snapshot(log, f._edits, _VALUES, who, "StiffnessFactor",
                    "Call refactor!(f, model), rebuild the recovery map and solve again.")
    return nothing
end

"""
    _check_row(model, free, row, r, nparts = Int[], who = "recovery_map")

The row checks of [`recovery_map`](@ref) (docs/solve_plan.md §2.1), `free` the free DOFs
(sorted). Throws `ArgumentError` naming `who` and row `r`.
"""
function _check_row(model::Model, free::AbstractVector{<:Integer}, row::RecoveryRow, r::Int,
                    nparts::AbstractVector{Int} = Int[], who::String = "recovery_map")
    q = row.quantity; t = row.target; k = row.k; ξ = row.ξ
    bad(msg) = throw(ArgumentError(
        "$who: row $r (:$q, target $t, k $k, ξ $ξ$(row.part == 0 ? "" : ", part $(row.part)")): $msg"))
    (q === :cut || row.part == 0) || bad("part must be 0 on a row that is not :cut.")
    if q === :u || q === :reaction || q === :spring_force
        ξ == 0.0 || bad("ξ must be 0.0 for a node or spring row.")
        if q === :spring_force
            n = length(model.springs)
            1 <= t <= n || bad("spring index outside 1:$n.")
            1 <= k <= 6 || bad("k must be in 1:6.")
            return nothing
        end
        n = length(model.nodes)
        1 <= t <= n || bad("node index outside 1:$n.")
        gid = model.nodes[t].globalID
        1 <= k <= length(gid) || bad("k must be in 1:$(length(gid)).")
        q === :reaction && insorted(gid[k], free) && bad(
            "DOF $(gid[k]) is not restrained; a reaction row needs a fixed DOF.")
        return nothing
    elseif q in _FORCE_ROWS || q === :deflection
        els = model.frame_elements
        1 <= t <= length(els) || bad("frame element index outside 1:$(length(els)).")
        els[t] isa Element || bad("the element is not an Element; only Element rows are built.")
        if q === :deflection
            1 <= k <= 6 || bad("k must be in 1:6 (1–3 global X, Y, Z; 4–6 local x, y, z).")
        else
            k == 0 || bad("k must be 0 for a force row.")
        end
        0.0 <= ξ <= 1.0 || bad("ξ must be in [0, 1].")
        return nothing
    elseif q === :link_force
        ξ == 0.0 || bad("ξ must be 0.0 for a link row.")
        n = length(model.links)
        1 <= t <= n || bad("link index outside 1:$n (model.links).")
        1 <= k <= 6 || bad("k must be in 1:6.")
        _link_ties(model.links[t], k) || bad(
            "RigidLink $t (slave node $(model.links[t].nodeB.nodeID)) releases component $k; " *
            "a link force row needs a tied component.")
        return nothing
    elseif q === :cut
        ncuts = length(nparts)
        1 <= t <= ncuts || bad("cut index outside 1:$ncuts (the `cuts` keyword).")
        1 <= k <= 3 || bad("k must be 1 (force along ẑ), 2 (moment about t) or 3 (moment about ν).")
        ξ == 0.0 || bad("ξ must be 0.0 for a cut row.")
        np = nparts[t]
        0 <= row.part <= np || bad(np == 0 ? "the cut is not split (no `part`); part must be 0." :
                                   "part outside 0:$np (0 is the whole cut).")
        return nothing
    elseif q in _SHELL_ROWS
        els = model.shell_elements
        1 <= t <= length(els) || bad("shell element index outside 1:$(length(els)).")
        els[t] isa ShellTri3 || bad("the element is not a ShellTri3.")
        k == 0 || bad("k must be 0 for a shell row (the element's material frame; the plan-axis " *
                      "frame k = 1 was deleted, A-497).")
        ξ == 0.0 || bad("ξ must be 0.0 for a shell row (centroid).")
        return nothing
    end
    bad("unknown quantity.")
end

"""Scratch of [`recovery_map`](@ref), its own per call: the frame kernels' scratch, one
station, a unit vector, the one-station kernel outputs, and the force kernel on the 12 unit
vectors of the last (element, ξ) a force row was built at (`tab`, columns in `_FORCE_ROWS`
order; `key` = (row target, ξ), target 0 before the first). The key does not name the model:
the scratch must not outlive one `recovery_map` call."""
_row_scratch() = (ws = _frame_scratch(), xs = [0.0], e = zeros(12), zero_u = zeros(12),
                  fo = _forces_out(1), dout = _deflections_out(1),
                  tab = zeros(12, 6), key = Ref((0, 0.0)))

"""Row `d` of `Gᵀ S` (`S` without the shells for an `exclude_shells` factor, plus `Kg`: the
factor's copy of `K_G` when it has one, the matrix it solved, or `recovery_map`'s
`geometric_stiffness`), as a matrix whose rows are the reaction coefficients over the full
DOFs."""
function _reaction_rows(model::Model, f::StiffnessFactor, Kg = f._Kg)
    S = _factored_S(model, f)
    Kg === nothing || (S = S + Kg)
    G = f._G
    return G === nothing ? S : transpose(G) * S
end
_factored_S(model::Model, f::StiffnessFactor) = f._exclude_shells ?
    first(_exclude_shells(model.S, model.frame_elements, model.shell_elements, _NO_DOFS)) : model.S

"""
    _member_coefficients!(I, J, V, r, row, el, sc)

R coefficients of member row `r`: the kernel on each unit vector `e_k` of `el`'s 12
DOFs with no loads, pushed at `el.globalID[k]` (exact zeros are not stored). The force
kernel gives all six force quantities at once, so a force row reads them from `sc.tab`,
evaluated once per (element, ξ) run of rows (the same calls `_member_row` makes, so the
same values); a deflection row evaluates its own.
"""
function _member_coefficients!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int,
                               row::RecoveryRow, el::Element, sc)
    gid = el.globalID
    e = sc.e
    qi = findfirst(==(row.quantity), _FORCE_ROWS)
    if qi !== nothing
        tab = sc.tab
        key = (row.target, row.ξ)
        if !isequal(sc.key[], key)                 # the same (element, station) as the last row
            sc.xs[1] = row.ξ * el.length           # as `_member_row`
            for k in 1:12
                fill!(e, 0.0)
                e[k] = 1.0
                F = _internal_forces!(sc.fo, el, e, (), sc.xs, sc.ws)
                tab[k, 1] = F.P[1]; tab[k, 2] = F.Vy[1]; tab[k, 3] = F.Vz[1]
                tab[k, 4] = F.T[1]; tab[k, 5] = F.Mz[1]; tab[k, 6] = F.My[1]
            end
            sc.key[] = key
        end
        for k in 1:12
            c = tab[k, qi]
            c == 0.0 || (push!(I, r); push!(J, gid[k]); push!(V, c))
        end
        return nothing
    end
    for k in 1:12
        fill!(e, 0.0)
        e[k] = 1.0
        c = _member_row(row, el, e, (), sc)
        c == 0.0 || (push!(I, r); push!(J, gid[k]); push!(V, c))
    end
    return nothing
end

"""
    _cut_frame(model, cut) -> (ẑ, t, ν, iscut, part)

The checks of [`ShellCut`](@ref) `cut` and its frame: ẑ the side's common normal, `t`
the axis, `ν = t × ẑ`; `iscut` flags the cut nodes by position, `part` gives each shell
element's part (0 off the side, 1 for every side element of an unsplit cut). Throws `ArgumentError` naming the cut node or element.
"""
function _cut_frame(model::Model, cut::ShellCut)
    bad(msg) = throw(ArgumentError("recovery_map: ShellCut: $msg"))
    nn = length(model.nodes); ne = length(model.shell_elements)
    isempty(cut.nodes) && bad("no cut nodes.")
    isempty(cut.elements) && bad("no side elements.")
    iscut = falses(nn); side = falses(ne)
    part = zeros(UInt8, ne)              # each side element's part (1 on an unsplit cut; ≤ 255, ShellCut)
    for n in cut.nodes
        1 <= n <= nn || bad("cut node $n outside 1:$nn.")
        iscut[n] && bad("cut node $n repeated.")
        iscut[n] = true
    end
    e1 = first(cut.elements)
    (1 <= e1 <= ne && model.shell_elements[e1] isa ShellTri3) || bad("side element $e1 is out of range or not a ShellTri3.")
    l = model.shell_elements[e1].LCS[3]
    ẑ = (l[1], l[2], l[3])
    for (i, e) in enumerate(cut.elements)
        1 <= e <= ne || bad("side element $e outside 1:$ne.")
        side[e] && bad("side element $e repeated.")
        side[e] = true
        part[e] = isempty(cut.part) ? 0x01 : UInt8(cut.part[i])
        el = model.shell_elements[e]
        el isa ShellTri3 || bad("side element $e is not a ShellTri3.")
        _dot3(el.LCS[3], ẑ) >= 1 - FLOOR_PLANAR_RTOL || bad(
            "side element $e is not coplanar with element $e1 with the same winding " *
            "(normals $(el.LCS[3]), $ẑ).")
    end
    t = cut.axis
    abs(_dot3(t, ẑ)) <= FLOOR_PLANAR_RTOL || bad("axis $t is not in the side's plane (normal $ẑ).")
    # The cut separates the side: an off-cut node of a side element is on no shell
    # element off the side.
    onside = falses(nn)
    for e in cut.elements, nd in model.shell_elements[e].nodes
        onside[nd.nodeID] = true
    end
    for (e, el) in enumerate(model.shell_elements)
        side[e] && continue
        for nd in el.nodes
            i = nd.nodeID
            (onside[i] && !iscut[i]) && bad("node $i is on a side element and on shell element $e, " *
                "which is not on the side, and is not a cut node: the cut does not separate the side.")
        end
    end
    return (ẑ = ẑ, t = t, ν = _cross3(t, ẑ), iscut = iscut, part = part)
end

"""
    _cut_link_terms(model, fr, links) -> Vector{NTuple{3, Int}}

The links of a cut with a term in its rows (0061 §5.1): `(k, s, p)` for each link `k` with
`s = [slave off the cut in the side] − [master off the cut in the side] ≠ 0`, an off-cut
node of the side being a node of a side element (frame `fr`) that is not a cut node, and
`p` the part of the side elements at the term's off-cut end (b for `s = +1`, m for
`s = −1`; 1 on an unsplit cut). Throws `ArgumentError` when that node is on elements of two
parts ([`ShellCut`](@ref)).
"""
function _cut_link_terms(model::Model, fr, links::AbstractVector{RigidLink})
    nodepart = zeros(Int, length(model.nodes))    # part of an off-cut side node; −1 on two
    for (e, p) in enumerate(fr.part)
        p == 0 && continue
        for nd in model.shell_elements[e].nodes
            i = nd.nodeID
            fr.iscut[i] && continue
            nodepart[i] = nodepart[i] == 0 || nodepart[i] == p ? p : -1
        end
    end
    terms = NTuple{3, Int}[]
    for (k, l) in enumerate(links)
        s = Int(nodepart[l.nodeB.nodeID] != 0) - Int(nodepart[l.nodeA.nodeID] != 0)
        s == 0 && continue
        n = s == 1 ? l.nodeB.nodeID : l.nodeA.nodeID
        nodepart[n] == -1 && throw(ArgumentError(
            "recovery_map: ShellCut: RigidLink $k has its off-cut side end at node $n, which is " *
            "on side elements of two parts: its link term has no part. Move the part boundary " *
            "off the link's node."))
        push!(terms, (k, s, nodepart[n]))
    end
    return terms
end

"""The full-DOF matrix the factor `f` solved, before the link reduction (`Gᵀ(S + K_G)G`):
`model.S` (without the shells for an `exclude_shells` factor), plus the factor's copy of
`K_G` when it has one."""
function _link_force_S(model::Model, f::StiffnessFactor)
    Kg = f._Kg
    S = _factored_S(model, f)
    return Kg === nothing ? S : S + Kg
end

"""Whether link `l` ties its slave's component `i`: as `_build_link_reduction` builds
`G`, a component it does not release (a tied component is never a support: refused)."""
_link_ties(l::RigidLink, i::Int) = !l.release[i]

"""R coefficients of the link terms of `:cut` row `r` (component `k`, part `pr`): `s·w(x_b)`
on row `gid` of `S + K_G` for each tied component of each link term `(ℓ, s, p)` of the part
(0061 §5.3); `Sl` is `(S + K_G)ᵀ`, so its column is the row. Exact zeros are not stored."""
function _cut_link_coefficients!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int,
                                 k::Int, pr::Int, model::Model, cut::ShellCut, fr, links::AbstractVector{RigidLink},
                                 terms::Vector{NTuple{3, Int}}, Sl::SparseMatrixCSC{Float64, Int})
    rv = rowvals(Sl); nz = nonzeros(Sl)
    for (ℓ, s, p) in terms
        _in_part(p, pr) || continue
        l = links[ℓ]
        b = l.nodeB
        wF, wM = _cut_weights(k, b.position, cut.origin, fr)
        for i in 1:6
            _link_ties(l, i) || continue
            w = s * (i <= 3 ? wF[i] : wM[i - 3])
            w == 0.0 && continue
            for p in nzrange(Sl, b.globalID[i])
                c = w * nz[p]
                c == 0.0 || (push!(I, r); push!(J, rv[p]); push!(V, c))
            end
        end
    end
    return nothing
end

"""Weights of `:cut` component `k` on a cut node's force F and moment m (global axes), for
the node at `x`: `k = 1` (ẑ, 0); `k = 2, 3` with `a` = t or ν, the moment about `a`
through O, `a·((x − O) × F + m) = (a × (x − O))·F + a·m` (scalar triple product)."""
function _cut_weights(k::Int, x, O, fr)
    k == 1 && return (fr.ẑ, (0.0, 0.0, 0.0))
    a = k == 2 ? fr.t : fr.ν
    return (_cross3(a, (x[1] - O[1], x[2] - O[2], x[3] - O[3])), a)
end

"""Whether a term of part `p` is in a row of part `pr` (0: the whole cut)."""
_in_part(p::Integer, pr::Int) = pr == 0 || p == pr

"""R coefficients of `:cut` row `r` (component `k`, part `pr`): `w·K_e[rows of the node, :]`
for each cut node of each side element of the part, pushed at `el.globalID` (exact zeros
are not stored)."""
function _cut_coefficients!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int, k::Int,
                            pr::Int, model::Model, cut::ShellCut, fr)
    for e in cut.elements
        _in_part(fr.part[e], pr) || continue
        el = model.shell_elements[e]::ShellTri3
        _cut_element_rows!(I, J, V, r, k, el, el.K, cut, fr)
    end
    return nothing
end

"""`w·Ke` on the rows of each cut node of side element `el` (`Ke` its 18×18 `K` or
`K_G,e`, global axes), pushed at `el.globalID` (exact zeros are not stored)."""
function _cut_element_rows!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int, k::Int,
                            el::ShellTri3, Ke::Matrix{Float64}, cut::ShellCut, fr)
    for (a, nd) in enumerate(el.nodes)
        fr.iscut[nd.nodeID] || continue
        wF, wM = _cut_weights(k, nd.position, cut.origin, fr)
        o = 6 * (a - 1)
        for j in 1:18
            c = 0.0
            for d in 1:3
                c += wF[d] * Ke[o + d, j] + wM[d] * Ke[o + 3 + d, j]
            end
            c == 0.0 || (push!(I, r); push!(J, el.globalID[j]); push!(V, c))
        end
    end
    return nothing
end

"""On a factor with a geometric stiffness, `:cut` and member force rows are refused (0062
Q5, user decision 17 Dec 2026): the one second-order state is `solve_pdelta!`'s, read through
`ElementInternalForces` and the element forces; a factor's `K_G` is a caller's matrix with
first-order loads and no share per element. `:deflection` rows likewise (critic S2, 31 Dec
2026): with no member N the exact P-Δ in-span field cannot be built."""
function _check_no_geometric_rows(rows::AbstractVector{RecoveryRow})
    for (r, row) in enumerate(rows)
        row.quantity === :deflection && throw(ArgumentError(
            "recovery_map: row $r (:deflection) on a factor with a geometric stiffness: the " *
            "factor carries no member axial force N, so the exact P-Δ in-span field cannot be " *
            "built (proposal 0062 Q5). Read second-order member deflections from solve_pdelta!'s " *
            "state (ElementDisplacements(element, model))."))
        (row.quantity === :cut || row.quantity in _FORCE_ROWS) && throw(ArgumentError(
            "recovery_map: row $r ($(row.quantity)) on a factor with a geometric stiffness: " *
            ":cut and member force rows are not defined through a caller's K_G (proposal 0062 " *
            "Q5). Read second-order member forces from solve_pdelta!'s state " *
            "(ElementInternalForces(element, model), element.forces), and their derivatives " *
            "with pdelta_demand_tangent / pdelta_demand_adjoint."))
    end
    return nothing
end

"""C of the `:cut` rows: `−w·f_e` at each cut node of each side element in an `AreaLoad`
of column `j` (`f_e = p·area/3 · direction` per node, [`_shell_node_force`](@ref)); and
for each link term `(ℓ, s)` of the row's cut, `−s·w(x_b)·(p_j − pf_j)` on ℓ's tied
components at its slave b (0061 §5.3: node loads and the equivalent nodal loads of every
element load at b, as `load_matrix` assembles them, before the link projection)."""
function _cut_load_terms!(C::Matrix{Float64}, model::Model, rows::AbstractVector{RecoveryRow},
                          basis, cuts::AbstractVector{ShellCut}, cutfr,
                          links::AbstractVector{RigidLink}, cutlinks::Vector{Vector{NTuple{3, Int}}})
    any(row -> row.quantity === :cut, rows) || return C
    for (j, loads) in enumerate(basis), load in loads
        load isa AreaLoad || continue
        for (r, row) in enumerate(rows)
            row.quantity === :cut || continue
            C[r, j] -= _cut_area_load(load, parent(load.shells), row.k, row.part, model, cuts[row.target], cutfr[row.target])::Float64
        end
    end
    (!isempty(cutlinks) && any(row -> row.quantity === :cut && !isempty(cutlinks[row.target]), rows)) || return C
    p = Vector{Float64}(undef, model.nDOFs)
    pf = Vector{Float64}(undef, model.nDOFs)
    buf = Vector{Float64}(undef, 12)
    for (j, loads) in enumerate(basis)
        F = _basis_rhs!(p, pf, loads, buf, nothing)               # p_j − pf_j, full DOFs
        for (r, row) in enumerate(rows)
            row.quantity === :cut || continue
            cut = cuts[row.target]; fr = cutfr[row.target]
            for (ℓ, s, p) in cutlinks[row.target]
                _in_part(p, row.part) || continue
                l = links[ℓ]
                b = l.nodeB
                wF, wM = _cut_weights(row.k, b.position, cut.origin, fr)
                for i in 1:6
                    _link_ties(l, i) || continue
                    C[r, j] -= s * (i <= 3 ? wF[i] : wM[i - 3]) * F[b.globalID[i]]
                end
            end
        end
    end
    return C
end

"""`w·f_e` of the `AreaLoad` `load` summed over its shells on the cut's side in part `pr`
(0: every part), at their cut nodes. `shells` (the load's) is stored as `Vector{<:ShellElement}`; the barrier makes it
concrete (as `_accumulate_shell_pressure!`)."""
function _cut_area_load(load::AreaLoad, shells::AbstractVector{S}, k::Int, pr::Int, model::Model,
                        cut::ShellCut, fr) where {S}
    ne = length(model.shell_elements)
    s = 0.0
    for shell in shells
        e = shell.elementID - model.nFrameElements          # shell ids follow the frames'
        (1 <= e <= ne && fr.part[e] != 0 && model.shell_elements[e] === shell) || continue
        _in_part(fr.part[e], pr) || continue
        F = _shell_node_force(load.pressure, shell.area, load.direction)
        for nd in shell.nodes
            fr.iscut[nd.nodeID] || continue
            wF, _ = _cut_weights(k, nd.position, cut.origin, fr)
            s += _dot3(wF, F)
        end
    end
    return s
end

"""
    _shell_coefficients!(I, J, V, r, el::ShellTri3, o, w1, w2, w3)

R coefficients of shell row `r` in the material frame: `w·el._Br`, pushed at `el.globalID`
(exact zeros are not stored), where row `r`'s weights are `w1, w2, w3` on `el._Br` rows
`o + 1 … o + 3` ([`_shell_row_window`](@ref)).
"""
function _shell_coefficients!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int,
                              el::ShellTri3, o::Int, w1::Float64, w2::Float64, w3::Float64)
    Br = el._Br; g = el.globalID
    checkbounds(Br, 8, 18); checkbounds(g, 18)        # once; 0 ≤ o ≤ 5 (_shell_row_window)
    @inbounds for j in 1:18
        c = 0.0 + w1 * Br[o + 1, j] + w2 * Br[o + 2, j] + w3 * Br[o + 3, j]
        c == 0.0 || (push!(I, r); push!(J, g[j]); push!(V, c))
    end
    return nothing
end

"""
    _shell_row_window(q, Tr) -> (o, w1, w2, w3)

The weights of quantity `q` on the element-axis resultants `el._Br` (rows `o + 1 … o + 3`),
from `Tr`, the element's `_resultant_rotation(_material_frame(el, _stored_axes(el)...)...)`
(formed once per element in `recovery_map`; it throws there, naming the element, where the
frame is undefined). Tr is block diagonal (N, M: 3×3; Q: 2×2), so row `q` is non-zero only
in those three columns (for Q, column 6 is an exact zero): `w·el._Br` over them skips only
exact-zero terms of the full row, bitwise.
"""
function _shell_row_window(q::Symbol, Tr::SMatrix{8, 8, Float64})
    i = findfirst(==(q), _SHELL_ROWS)::Int
    o = i <= 3 ? 0 : i <= 6 ? 3 : 5
    return o, Tr[i, o + 1], Tr[i, o + 2], Tr[i, o + 3]
end

"""
    _shell_row_weights(q, el, x̂, ẑ) -> NTuple{8}

Weights on the element-axis resultants `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (`el._Br`
rows) giving quantity `q` in the element's material frame: row `q` of
`_resultant_rotation(_material_frame(el, x̂, ẑ)...)`, with the dual axes of `_dual_shell`
(so coordinate tangents include the frame; the primal rows take the rotation once per
element in `recovery_map`). Throws, naming the element, where the frame is undefined.
"""

function _shell_row_weights(q::Symbol, el::ShellTri3, x̂, ẑ)
    i = findfirst(==(q), _SHELL_ROWS)::Int
    Tr = _resultant_rotation(_material_frame(el, x̂, ẑ)...)
    return ntuple(j -> Tr[i, j], 8)
end

"""
    _member_row(row, el, u_e, loads, sc) -> Float64

The value of member row `row` at `x = row.ξ · L` (written to `sc.xs[1]`): the
`row.quantity` entry of [`_internal_forces!`](@ref), or for `:deflection` the
`_deflections!` entry, local
(`k` 4–6) or rotated to global by the element's local axes (`k` 1–3), as
`ElementDisplacements` does.
"""
function _member_row(row::RecoveryRow, el::Element, u_e::AbstractVector{Float64}, loads, sc)
    sc.xs[1] = row.ξ * el.length
    q = row.quantity
    q === :deflection &&
        return _deflection_entry(_deflections!(sc.dout, el, u_e, loads, sc.xs, sc.ws), row.k, el.R)
    return _force_entry(_internal_forces!(sc.fo, el, u_e, loads, sc.xs, sc.ws), q)
end

"""Entry `k` of a one-station deflection output `D`: local x, y, z for `k` 4–6, global
X, Y, Z for `k` 1–3 through the rows of the element rotation `Rm` (its local axes, the
rows of `el.LCS`)."""
function _deflection_entry(D, k::Int, Rm::AbstractMatrix)
    dx, dy, dz = D.Dx[1], D.Dy[1], D.Dz[1]
    k == 4 && return dx
    k == 5 && return dy
    k == 6 && return dz
    return dx * Rm[1, k] + dy * Rm[2, k] + dz * Rm[3, k]
end

"""The `q` entry (`:P`, `:Vy`, `:Vz`, `:T`, `:Mz`, `:My`) of a one-station force output."""
function _force_entry(F, q::Symbol)
    q === :P && return F.P[1]
    q === :Vy && return F.Vy[1]
    q === :Vz && return F.Vz[1]
    q === :T && return F.T[1]
    q === :Mz && return F.Mz[1]
    return F.My[1]
end

"""
    _load_terms!(C, model, f, rows, basis, sc) -> C

C of [`recovery_map`](@ref), column by column: the reaction rows from the projected
right-hand side `Gᵀ (p_j − pf_j)` (`_basis_rhs!`, as `load_matrix`), the link rows from
`p_j − pf_j` before the projection, the member rows from
the kernel with `u = 0` and the column's member loads on the row's element, in load order
(the basis checks have run: every member load is on a frame element of the model).
"""
function _load_terms!(C::Matrix{Float64}, model::Model, f::StiffnessFactor,
                      rows::AbstractVector{RecoveryRow},
                      basis::AbstractVector{<:AbstractVector{<:AbstractLoad}}, sc)
    nel = length(model.frame_elements)
    by_el = [AbstractLoad[] for _ in 1:nel]
    p = Vector{Float64}(undef, model.nDOFs)
    pf = Vector{Float64}(undef, model.nDOFs)
    buf = Vector{Float64}(undef, 12)
    G = f._G
    for (j, loads) in enumerate(basis)
        c = _basis_rhs!(p, pf, loads, buf, G)
        for load in loads
            load isa ElementLoad && push!(by_el[load.element.elementID::Int], load)
        end
        for (r, row) in enumerate(rows)
            q = row.quantity
            if q === :reaction
                C[r, j] = -c[model.nodes[row.target].globalID[row.k]]
            elseif q === :link_force                       # p: p_j − pf_j, not projected
                C[r, j] = -p[model.links[row.target].nodeB.globalID[row.k]]
            elseif q in _FORCE_ROWS || q === :deflection
                el_loads = by_el[row.target]
                isempty(el_loads) && continue
                el = model.frame_elements[row.target]       # function barrier: _member_row
                C[r, j] = _member_row(row, el, sc.zero_u, el_loads, sc)
            end
        end
        for load in loads
            load isa ElementLoad && empty!(by_el[load.element.elementID::Int])
        end
    end
    return C
end

# =============================================================================
# The demand tangent dD = R·dU + dR·U + dC (0010 §3.3; Register A-9 G2)
# =============================================================================

"""
    demand_tangent(model, f::StiffnessFactor, rm::RecoveryMap, U, dU, basis,
                   seeds::AbstractVector{ParameterSeed}) -> Array{Float64, 3}

Tangent of the demands `D = rm.R·U + rm.C` ([`demands!`](@ref)) for the load basis
`basis` the map was built with: `dD[:, b, j] = R·dU[:, b, j] + (dR/dp_j)·U[:, b] +
dC[:, b]/dp_j`, `length(rm.rows) × nb × ns` (0010 §3.3), with `dU` from the basis method
of [`displacement_tangent`](@ref). The partial `(dR·U + dC)` (each row at fixed element
displacements) is:

- `:u`: 0;
- `:spring_force`: `−(dk/dp)[k]·u_b` at the spring's DOF, for a `springs` seed on it
  (`_foreach_spring_partial`);
- `:reaction`: `((dK/dp)·u_b − dF_b/dp)[d]`, the negated restrained rows of the
  tangent right-hand side (`_basis_tangent_rhs`);
- member force rows on element `e` (A-9 G5a): when the seed moves a node of `e`, seeds
  its section, or seeds one of column `b`'s loads on `e`, the row is evaluated once in
  dual numbers carrying the seed, at `u_e` fixed: `K_e`, the rotation `Λ_e` and the
  length `L_e` from dual end positions and section (`_dK_element`, `_frame_geometry`);
  the loads at that geometry with their dual magnitudes and profiles
  (`_dual_magnitude`, G5b); the station `x = ξ·L_e`; through the production kernels
  (`_internal_forces_Ku!`, `accumulate_force!`). Its partial is the row's. A point
  load stays at its fraction of the member and a tributary profile at its normalised
  breakpoints and widths unless the seed moves them;
- `:deflection` rows: the same, through the deflection kernel (`_deflections!`,
  `accumulatedisp!`) at the dual rotation, properties (the in-span sag's EI and shear
  areas) and load data, the global components through the dual local axes.
- shell and `:cut` rows: [`_foreach_shell_partial`](@ref) (dual `Br`, `K_e`, axes, arms
  and load shares);
- the link terms of `:cut` rows (0061 §5.4): `s·w·((dK/dp) u_b − dF_b/dp)` on each link's tied
  components at its slave b, the negated unprojected right side at b (every element, spring
  and load at b, both sides of the cut), and the arm's change `s·(a × dx_b)·f_b` of a moment
  row when the seed moves b (O and the cut frame held).

With rigid links (`model.links`, proposal 0061 §4) `dU` is on the reduced system and the
reaction partial is `−(Gᵀ rhs)[d]`; a seed that moves a link's slave relative to its master
adds `Rdep·δ` to every row (`δ = dT u_r`, the change of the slaves' displacements beyond
`T dU`) and `(dTᵀc)[d]` to the reaction rows (`c` the link forces; §4.2).

Throws `ArgumentError` for: a node seed along the normal of a `:cut` row's side (the cut frame is held), a shear-area seed on a Bernoulli–Euler member, a profile seed that opens a
zero-length segment, a magnitude seed on a zero-pressure `TributaryLoad`, a map not
built at `f`'s stiffness state, and what the basis method of `displacement_tangent`
refuses; `DimensionMismatch` on sizes. Requires `using ForwardDiff`.
"""
function demand_tangent(model::Model, f::StiffnessFactor, rm::RecoveryMap,
                        U::StridedMatrix{Float64}, dU::AbstractArray{Float64, 3},
                        basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                        seeds::AbstractVector{ParameterSeed})
    who = "demand_tangent"
    nb, ns, nr = length(basis), length(seeds), length(rm.rows)
    _check_demand_sens(f, rm, nb, who)
    size(dU) == (length(f._dofs), nb, ns) || throw(DimensionMismatch(
        "$who: dU is $(size(dU)); expected $((length(f._dofs), nb, ns))."))
    # Checks of U, the factor, the basis and the seeds; the reaction partials.
    rhs, X, lt, cl = _basis_tangent_rhs(model, f, U, basis, seeds, who; clusters = rm._clusters)
    own = cl === nothing ? nothing : _row_owner(model, rm.rows, cl.st.cls, cl.st.lk)   # 0107 §5.2
    dD = Array{Float64}(undef, nr, nb, ns)
    for j in 1:ns
        mul!(view(dD, :, :, j), getfield(rm, :R), view(dU, :, :, j))
        moves = _moves(lt, j)
        isempty(moves) && continue                   # a seed that moves a link (0061 §4.2):
        δ = _link_delta!(zeros(model.nDOFs, nb), model, moves, X)
        mul!(view(dD, :, :, j), rm._Rdep, δ[rm._dep, :], 1.0, 1.0)      # + Rdep δ
        γ = _link_dGt!(zeros(model.nDOFs, nb), model, moves, lt.force, 1.0)
        for (r, row) in enumerate(rm.rows)           # + (dTᵀc)[d] on reaction rows
            row.quantity === :reaction &&
                (@views dD[r, :, j] .+= γ[model.nodes[row.target].globalID[row.k], :])
        end
    end
    pc = _partial_context(model, f, rm, basis)
    lk = _cut_link_entries(model, f, rm)
    force = lt === nothing ? nothing : lt.force
    for (j, s) in enumerate(seeds)
        _foreach_member_partial(model, rm, X, pc, s; own) do r, b, v
            dD[r, b, j] += v
        end
        cl === nothing || _foreach_cluster_partial(model, rm, own, cl.st, cl.sds[j], pc, s) do r, b, v
            dD[r, b, j] += v
        end
        _foreach_shell_partial(model, rm, X, pc, s) do r, b, v
            dD[r, b, j] += v
        end
        _foreach_spring_partial(model, rm, X, s) do r, b, v
            dD[r, b, j] += v
        end
        _foreach_cut_link_arm(model, rm, lk, force, s) do r, b, v
            dD[r, b, j] += v
        end
    end
    _foreach_cut_link_coef(model, rm, lk) do r, d, w     # s·w·((dK/dp) u − dF/dp)_b
        @views dD[r, :, :] .-= w .* rhs[d, :, :]
    end
    return _add_reaction_partials!(dD, model, f, rm, rhs; own)
end

"""
    demand_adjoint(model, f::StiffnessFactor, rm::RecoveryMap, U, W, basis,
                   seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}

Adjoint of [`demand_tangent`](@ref): entry j is `Σ_{r,b} W[r, b] · dD[r, b, j]`, the
derivative of the scalar `J = Σ W ⊙ D` (`W` the size of `rm.C`) for every seed at once,
with the same terms read the other way (one function per term, shared with the tangent):

- through U: [`displacement_adjoint`](@ref) on `∂J/∂U = rm.Rᵀ W` (one multi-RHS
  back-substitution);
- the reaction-row partial `−((dK/dp)·u_b − dF_b/dp)[d]`: the same per-seed right-hand-side
  terms (`_foreach_basis_rhs`) contracted with `−W` placed at the rows' restrained DOFs, in
  the same pass as the adjoint (λ − W_reaction);
- member force, deflection, shell, `:cut` and `:spring_force` rows: the partials of
  `demand_tangent` (`_foreach_member_partial`, `_foreach_shell_partial`,
  `_foreach_spring_partial`, `_foreach_cut_link_arm`), weighted by `W[r, b]`;
- the link terms of `:cut` rows: `−s·w` times the unprojected right side at the slave, so
  `W[r, b]·s·w` is subtracted from the adjoint weight at the slave's DOF, after the
  expansion `λ = Tλ_r` (0061 §5.4);
- a seed that moves a link's slave relative to its master (0061 §4.2): `Rdepᵀ W` is the
  weight on `δ` (`μ` of `_basis_adjoint`), and the reaction rows' `dTᵀc` term enters
  through `Λ' = λ_r − W_reaction`.

So one call costs one back-substitution plus one pass over each seed's terms, whatever
the number of rows. Same seeds, requirements and errors as `demand_tangent`;
`DimensionMismatch` when `W` is not `length(rm.rows) × length(basis)`. Requires
`using ForwardDiff`.
"""
function demand_adjoint(model::Model, f::StiffnessFactor, rm::RecoveryMap,
                        U::StridedMatrix{Float64}, W::AbstractMatrix{<:Real},
                        basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                        seeds::AbstractVector{ParameterSeed})
    who = "demand_adjoint"
    nb = length(basis)
    _check_demand_sens(f, rm, nb, who)
    size(W) == size(rm.C) || throw(DimensionMismatch(
        "$who: W is $(size(W)); expected $(size(rm.C)) (rows × basis columns)."))
    Wf = Matrix{Float64}(W)
    own = nothing                                    # rows routed through 0107 clusters (§5.2)
    if !isempty(rm._clusters)
        lkc = _link_maps(model)
        own = _row_owner(model, rm.rows, _cluster_groups(model, reduce(vcat, rm._clusters), lkc, _Decision[]), lkc)
    end
    Wres = zeros(model.nDOFs, nb)                    # W of the reaction rows at their DOFs
    for (r, row) in enumerate(rm.rows)
        (row.quantity === :reaction && (own === nothing || own[r] == 0)) || continue
        @views Wres[model.nodes[row.target].globalID[row.k], :] .+= Wf[r, :]
    end
    lk = _cut_link_entries(model, f, rm)
    Wlink = nothing                                  # W of the cut link terms at the slaves' DOFs
    if !isempty(lk)
        Wlink = zeros(model.nDOFs, nb)
        _foreach_cut_link_coef(model, rm, lk) do r, d, w
            @views Wlink[d, :] .+= w .* Wf[r, :]
        end
    end
    μ = nothing                                      # W on the slaves' displacements (Rdep)
    if !isempty(rm._dep)
        μ = zeros(model.nDOFs, nb)
        μ[rm._dep, :] = transpose(rm._Rdep) * Wf
    end
    g, X, lt, cl = _basis_adjoint(model, f, U, basis, Matrix(transpose(getfield(rm, :R)) * Wf), Wres, Wlink, μ,
                                  seeds, who; clusters = rm._clusters)
    force = lt === nothing ? nothing : lt.force
    pc = _partial_context(model, f, rm, basis)
    for (j, s) in enumerate(seeds)
        _foreach_member_partial(model, rm, X, pc, s; own) do r, b, v
            g[j] += Wf[r, b] * v
        end
        cl === nothing || _foreach_cluster_partial(model, rm, own, cl.st, cl.sds[j], pc, s) do r, b, v
            g[j] += Wf[r, b] * v
        end
        _foreach_shell_partial(model, rm, X, pc, s) do r, b, v
            g[j] += Wf[r, b] * v
        end
        _foreach_spring_partial(model, rm, X, s) do r, b, v
            g[j] += Wf[r, b] * v
        end
        _foreach_cut_link_arm(model, rm, lk, force, s) do r, b, v
            g[j] += Wf[r, b] * v
        end
    end
    return g
end

"""Checks shared by `demand_tangent` and `demand_adjoint`: the map at `f`'s state and its
basis width."""
function _check_demand_sens(f::StiffnessFactor, rm::RecoveryMap, nb::Int, who::String)
    rm._geometric && throw(ArgumentError(
        "$who: the recovery map's reaction rows carry a caller's geometric_stiffness; its " *
        "partials (K_G through the axial forces) are not in the first-order tangent. Build " *
        "the map without geometric_stiffness for sensitivities."))
    r = findfirst(row -> row.quantity === :link_force, rm.rows)
    r === nothing || throw(ArgumentError(
        "$who: row $r (:link_force, RigidLink $(rm.rows[r].target)): the link-force rows' " *
        "partials are not built; build the map without them for sensitivities."))
    (rm._generation == f._generation && rm.dofs == f._dofs) || throw(ArgumentError(
        "$who: the recovery map was built at another stiffness state or on other solve " *
        "DOFs than the factor; rebuild it with recovery_map."))
    _check_map_edits(rm, f, f._model, who)
    size(rm.C, 2) == nb || throw(DimensionMismatch(
        "$who: the map's basis has $(size(rm.C, 2)) columns; basis has $nb."))
    return nothing
end

"""`:spring_force` row partials of seed `s`: `fn(r, b, −dk[k]·X[gid[k], b])` for each row
on a spring the seed lists (X the full basis displacements; 0 on a restrained DOF)."""
function _foreach_spring_partial(fn, model::Model, rm::RecoveryMap, X::AbstractMatrix{Float64},
                                 s::ParameterSeed)
    isempty(s.springs) && return nothing
    idx = _SeedIndex(s)
    for (r, row) in enumerate(rm.rows)
        row.quantity === :spring_force || continue
        sp = model.springs[row.target]
        dks = get(idx.springs, sp, nothing)
        dks === nothing && continue
        dk = dks[row.k]
        dk == 0 && continue
        g = sp.globalID[row.k]
        for b in axes(X, 2)
            fn(r, b, -dk * X[g, b])
        end
    end
    return nothing
end

"""Whether `q` is a member row (force or deflection) of [`_foreach_member_partial`](@ref)."""
_is_member_row(q::Symbol) = q in _FORCE_ROWS || q === :deflection

"""
    _partial_context(model, f, rm, basis)

What the member and shell partials of every seed share, built once per
`demand_tangent` / `demand_adjoint` call (register A-147, A-148): each basis column's
element loads by frame element and the dual scratch (`nothing` without member rows), and
each column's `AreaLoad`s by shell element and the map's cut frames (`nothing` without `:cut`
rows or on an `exclude_shells` factor, whose shell rows are 0).
"""
function _partial_context(model::Model, f::StiffnessFactor, rm::RecoveryMap, basis)
    nb = length(basis)
    member = nothing
    if any(row -> _is_member_row(row.quantity), rm.rows)
        els = model.frame_elements
        by_el = [[AbstractLoad[] for _ in eachindex(els)] for _ in 1:nb]
        for (b, loads) in enumerate(basis), load in loads
            load isa ElementLoad && push!(by_el[b][load.element.elementID::Int], load)
        end
        Td = typeof(_tangent_number(0.0, 0.0))
        member = (by_el = by_el, buf = _FrameKBuffers(Td), sc = _dual_row_scratch(Td))
    end
    cut = nothing
    if !f._exclude_shells && any(row -> row.quantity === :cut, rm.rows)
        areas = [IdDict{ShellTri3, Vector{AreaLoad}}() for _ in 1:nb]
        for (b, loads) in enumerate(basis), load in loads
            load isa AreaLoad || continue
            for sh in load.shells
                sh isa ShellTri3 && push!(get!(() -> AreaLoad[], areas[b], sh), load)
            end
        end
        cut = (areas = areas, frames = rm._frames)
    end
    return (nb = nb, member = member, cut = cut, shells = !f._exclude_shells)
end

"""The one-station scratch of a member row evaluated in the dual number type `Td`
(`_dual_member_row`, `_pdelta_member_row`)."""
_dual_row_scratch(::Type{Td}) where {Td} =
    (ws = (a = zeros(Td, 12), b = zeros(Td, 12), Te = zeros(12, 12)), Ku = zeros(Td, 12),
     xs = zeros(Td, 1), fo = (P = zeros(Td, 1), Vy = zeros(Td, 1), Vz = zeros(Td, 1),
                              T = zeros(Td, 1), Mz = zeros(Td, 1), My = zeros(Td, 1)),
     dout = (Dx = zeros(Td, 1), Dy = zeros(Td, 1), Dz = zeros(Td, 1)))

"""
    _foreach_member_partial(fn, model, rm, X, pc, s)

The member-force-row partials of seed `s` at fixed element displacements (`X` the full
displacements of the basis columns): for each force row `r` and column `b` that the seed
touches (it moves a node of the row's element, seeds its section, or seeds one of column
`b`'s loads on it), calls `fn(r, b, v)` with `v = ∂D[r, b]/∂p`, the row evaluated once in
dual numbers (`_dual_member`, `_dual_member_row`), with the loads and scratch of the
call's context `pc` ([`_partial_context`](@ref)). The one source of these partials for
`demand_tangent` and `demand_adjoint`.
"""
function _foreach_member_partial(fn, model::Model, rm::RecoveryMap, X::Matrix{Float64},
                                 pc, s::ParameterSeed; own = nothing)
    pc.member === nothing && return nothing
    els = model.frame_elements
    nb = pc.nb
    by_el, buf, sc = pc.member.by_el, pc.member.buf, pc.member.sc
    idx = _SeedIndex(s)
    members = IdDict{Element, Any}()               # dual K, rotation and properties, per element
    for (r, row) in enumerate(rm.rows)
        _is_member_row(row.quantity) || continue
        (own !== nothing && own[r] != 0) && continue  # 0107: `_foreach_cluster_partial`
        el = els[row.target]::Element
        moved = haskey(idx.frames, el) || _seed_of(idx, el.nodeStart) != _ZERO3 ||
                _seed_of(idx, el.nodeEnd) != _ZERO3
        for b in 1:nb
            loads = by_el[b][row.target]
            (moved || any(l -> haskey(idx.loads, l), loads)) || continue
            g = get!(() -> _dual_member(el, idx, buf), members, el)
            fn(r, b, _tangent_part(_dual_member_row(row, el, g, view(X, el.globalID, b),
                                                     loads, idx, sc)))
        end
    end
    return nothing
end

"""The reaction-row partials `−(Gᵀ rhs)[d, b, j]` added into `dD` (`rhs` unprojected; with
nothing tied, `−rhs[d, b, j]`). Column `d` of `G` is the identity plus each slave tied to a
supported master's DOF d (0061 §4.1)."""
function _add_reaction_partials!(dD, model, f::StiffnessFactor, rm::RecoveryMap, rhs::Array{Float64, 3};
                                 own = nothing)
    G = f._G
    for (r, row) in enumerate(rm.rows)
        row.quantity === :reaction || continue
        (own !== nothing && own[r] != 0) && continue  # 0107: `_foreach_cluster_partial`
        d = model.nodes[row.target].globalID[row.k]
        if G === nothing
            @views dD[r, :, :] .-= rhs[d, :, :]
        else
            rv = rowvals(G); nz = nonzeros(G)
            for p in nzrange(G, d)
                @views dD[r, :, :] .-= nz[p] .* rhs[rv[p], :, :]
            end
        end
    end
    return dD
end

"""
    _cut_link_entries(model, f, rm) -> Vector{NTuple{4, Int}}

The link terms of `rm`'s `:cut` rows (0061 §5.1) for their derivative: a `(r, k, ℓ, s)` per
link term of row `r` (component `k`) in the row's part, empty without links (an `exclude_shells` factor, whose
cut rows are 0, is refused by the sensitivities).
"""
function _cut_link_entries(model::Model, f::StiffnessFactor, rm::RecoveryMap)
    entries = NTuple{4, Int}[]
    f._G === nothing && return entries
    terms = Dict{Int, Vector{NTuple{3, Int}}}()
    for (r, row) in enumerate(rm.rows)
        row.quantity === :cut || continue
        c = row.target
        for (ℓ, s, p) in get!(() -> _cut_link_terms(model, rm._frames[c], model.links), terms, c)
            _in_part(p, row.part) && push!(entries, (r, row.k, ℓ, s))
        end
    end
    return entries
end

"""`fn(r, d, w)` for each tied component of each link term in `lk`: `w = s·w(x_b)`, the
coefficient of `:cut` row `r` on the link force at the slave DOF `d` (as
`_cut_link_coefficients!`)."""
function _foreach_cut_link_coef(fn, model::Model, rm::RecoveryMap, lk)
    for (r, k, ℓ, s) in lk
        l = model.links[ℓ]
        b = l.nodeB
        c = rm.rows[r].target
        wF, wM = _cut_weights(k, b.position, rm._cuts[c].origin, rm._frames[c])
        for i in 1:6
            _link_ties(l, i) || continue
            w = s * (i <= 3 ? wF[i] : wM[i - 3])
            w == 0.0 || fn(r, b.globalID[i], w)
        end
    end
    return nothing
end

"""`fn(r, b, v)`: the arm's change of each link term of a `:cut` moment row (k = 2, 3) when
seed `s` moves the slave b, `v = s·(a × dx_b)·f_b` over b's tied translations (`a` = t or ν;
0061 §5.4: `a·((x_b − O) × f)`, O and the cut frame held). `force` is the link force
(`_link_terms`: built whenever a seed moves a linked node)."""
function _foreach_cut_link_arm(fn, model::Model, rm::RecoveryMap, lk, force, s::ParameterSeed)
    (isempty(lk) || isempty(s.nodes)) && return nothing
    idx = _SeedIndex(s)
    for (r, k, ℓ, sg) in lk
        k == 1 && continue
        l = model.links[ℓ]
        dx = _seed_of(idx, l.nodeB)
        dx == _ZERO3 && continue
        fr = rm._frames[rm.rows[r].target]
        da = _cross3(k == 2 ? fr.t : fr.ν, dx)
        gB = l.nodeB.globalID
        for b in axes(rm.C, 2)
            v = 0.0
            for i in 1:3
                _link_ties(l, i) && (v += da[i] * force(gB[i], b))
            end
            fn(r, b, sg * v)
        end
    end
    return nothing
end

"""
    _dual_member(el, idx, buf) -> (K, Rm, ep)

Frame element `el` at the dual end positions and section of seed `idx`: its global
stiffness `K` (`_dK_element`, after the stored-vs-recomputed check), its 12×12 rotation
`Rm` and its [`ElementProps`](@ref) `ep` (dual `L`, direction cosines and section, which
the deflection kernels and the shear parameters of the load fields read), from the same
`_frame_geometry` and `_frame_dual_props` that `_dK_element` and the load kernels use.
"""
function _dual_member(el::Element, idx::_SeedIndex, buf::_FrameKBuffers{Td}) where {Td}
    K = copy(_dK_element(el, idx, buf))
    Xs, Xe = _frame_dual_ends(el, idx)
    L, _, Λ = _frame_geometry(Xs, Xe, el.Ψ)
    Rm = _fill_R12!(zeros(Td, 12, 12), Λ)
    E, G, A, Iz, Iy, _, Ay, Az = _frame_dual_props(el, idx)
    ep = ElementProps(view(Rm, 1:3, 1:3), L, E, G, A, Iz, Iy, Ay, Az)
    return (K = K, Rm = Rm, ep = ep)
end

"""
    _foreach_shell_partial(fn, model, rm, X, pc, s)

The partials of the shell and `:cut` rows of seed `s` at fixed displacements `X` (full,
one column per basis column): calls `fn(r, b, v)` with `v = ∂D[r, b]/∂p`. Zero for an
`exclude_shells` factor (the rows are 0 there).

- Shell row on element e, touched by the seed (its section, or a node): `w·Br·u_e`
  with `Br` from the shell kernel at the dual node coordinates and section
  (`_dual_shell`), and the material-frame weights from the dual element axes (A-109, A-497). Shell rows
  have no load term (`C = 0`).
- `:cut` row: for each side element of the row's part touched by the seed, or carrying an `AreaLoad` of
  column `b` that the seed scales, `Σ_{n ∈ cut} w(x_n)·(K_e u_e − f_e)_n` in dual numbers:
  dual `K_e`, cut-node positions in the moment arms and load share `p·area/3` (the
  `AreaLoad` assembly, `_shell_pressure_node_force`). The frame (ẑ, t, ν) and O are held:
  a node seed with a component along ẑ on a side node throws `ArgumentError` (the frame's
  derivative is not built; in-plane moves leave ẑ fixed, as `condense_floor_tangent`).
"""
function _foreach_shell_partial(fn, model::Model, rm::RecoveryMap, X::Matrix{Float64},
                                pc, s::ParameterSeed)
    pc.shells || return nothing
    any(row -> row.quantity in _SHELL_ROWS || row.quantity === :cut, rm.rows) || return nothing
    idx = _SeedIndex(s)
    shells = model.shell_elements
    nb = pc.nb
    touched(el) = haskey(idx.shells, el) || any(n -> _seed_of(idx, n) != _ZERO3, el.nodes)
    duals = IdDict{ShellTri3, Any}()
    dual(el) = get!(() -> _dual_shell(el, idx), duals, el)
    for (r, row) in enumerate(rm.rows)
        row.quantity in _SHELL_ROWS || continue
        el = shells[row.target]::ShellTri3
        touched(el) || continue
        g = dual(el)
        w = _shell_row_weights(row.quantity, el, g.x̂, g.ẑ)
        for b in 1:nb
            u = view(X, el.globalID, b)
            v = zero(eltype(g.Br))
            for j in 1:18, i in 1:8
                v += w[i] * g.Br[i, j] * u[j]
            end
            fn(r, b, _tangent_part(v))
        end
    end
    pc.cut === nothing && return nothing
    areas, frames = pc.cut.areas, pc.cut.frames       # the map's, built once (A-148, S-6)
    for (r, row) in enumerate(rm.rows)
        row.quantity === :cut || continue
        cut, fr = rm._cuts[row.target], frames[row.target]
        for e in cut.elements
            el = shells[e]::ShellTri3
            moved = touched(el)
            for nd in el.nodes
                _dot3(_seed_of(idx, nd), fr.ẑ) == 0 || throw(ArgumentError(
                    "demand_tangent: a :cut row's side node $(nd.nodeID) is moved along the " *
                    "cut's normal ẑ; only in-plane node seeds are differentiated for :cut rows."))
            end
            _in_part(fr.part[e], row.part) || continue
            for b in 1:nb
                lds = get(areas[b], el, AreaLoad[])
                scaled = any(l -> haskey(idx.loads, l), lds)
                (moved || scaled) || continue
                g = dual(el)
                Ku = g.K * view(X, el.globalID, b)
                v = zero(eltype(Ku))
                for (a, nd) in enumerate(el.nodes)
                    fr.iscut[nd.nodeID] || continue
                    x = ntuple(c -> g.X[a, c], 3)
                    wF, wM = _cut_weights(row.k, x, cut.origin, fr)
                    o = 6 * (a - 1)
                    for d in 1:3
                        v += wF[d] * Ku[o + d] + wM[d] * Ku[o + 3 + d]
                    end
                    for l in lds
                        P = _tangent_number(l.pressure, get(idx.loads, l, _ZERO_LOAD_SEED)[1])
                        F = _shell_pressure_node_force(g.X, P, l.direction)
                        v -= wF[1] * F[1] + wF[2] * F[2] + wF[3] * F[3]
                    end
                end
                fn(r, b, _tangent_part(v))
            end
        end
    end
    return nothing
end

"""
    _dual_shell(el, idx) -> (X, K, Br, x̂, ẑ)

`ShellTri3` `el` at the dual node coordinates and section stiffnesses of seed `idx`: coordinates
`X` (3×3), global stiffness `K` and centroid resultant map `Br` (`_shell_K_global`, both
checked against the stored ones) and the element axes x̂, ẑ (`_shell_frame`).
"""
function _dual_shell(el::ShellTri3, idx::_SeedIndex)
    X = _shell_dual_coords(el, idx)
    s = _dual_section(el, get(idx.shells, el, _ZERO_SHELL_SEED))
    Br = zeros(eltype(s.A), 8, 18)
    K = _shell_K_global(el, X, s, Br)
    _check_primal_K(K, el.K, "shell element", el)
    _check_primal_K(Br, el._Br, "shell element", el, ", resultant map")
    E_G, _, _ = _shell_frame(X)
    return (X = X, K = K, Br = Br, x̂ = (E_G[1, 1], E_G[2, 1], E_G[3, 1]),
            ẑ = (E_G[1, 3], E_G[2, 3], E_G[3, 3]))
end

"""Member row `row` of `el` in dual numbers at the station `ξ·L`, with the loads `loads`
at their dual data (`_dual_magnitude`): a force row is the force kernel on `K·u_e`, a
`:deflection` row the deflection kernel at the dual rotation and properties."""
function _dual_member_row(row::RecoveryRow, el::Element, g, u_e::AbstractVector{Float64},
                          loads, idx::_SeedIndex, sc)
    sc.xs[1] = row.ξ * g.ep.L
    magof(l) = _dual_magnitude(l, get(idx.loads, l, _ZERO_LOAD_SEED), idx)
    row.quantity === :deflection && return _deflection_entry(
        _deflections!(sc.dout, el, u_e, loads, sc.xs, sc.ws, g.Rm, g.ep, magof), row.k, g.Rm)
    mul!(sc.Ku, g.K, u_e)
    F = _internal_forces_Ku!(sc.fo, el, sc.Ku, loads, sc.xs, sc.ws, g.Rm, g.ep, magof)
    return _force_entry(F, row.quantity)
end
