#=
Floor Diaphragm Superelement (in-plane static condensation)
===========================================================

Condenses the in-plane (membrane) stiffness of one planar floor's shell mesh
onto a set of retained boundary nodes (where the floor meets columns / walls).

Partition the floor's in-plane DOFs into retained (b) and interior (i) sets:

    [f_b]   [K_bb  K_bi] [u_b]
    [f_i] = [K_ib  K_ii] [u_i]

With no load on the interior DOFs (f_i = 0), eliminating u_i gives the exact
reduced stiffness on the retained DOFs (static condensation / Schur complement):

    u_i = −K_ii⁻¹ K_ib u_b
    f_b = S u_b,     S = K_bb − K_bi K_ii⁻¹ K_ib

This is the same block elimination used for member end releases in `K.jl`
(`_condense_released_dofs`; McGuire, Gallagher & Ziemian, "Matrix Structural
Analysis", 2nd ed., §7.4) and for the rigid-link lateral condensation in
`rigidlink.jl` (Bathe, "Finite Element Procedures", §4.4; Guyan 1965). It is
exact for linear statics provided loads act only on retained DOFs. `K_ii` is
factored with sparse Cholesky (CHOLMOD); no dense inverse is formed.

In-plane DOFs
-------------
The floor must be planar (checked, see `planar_rtol`). Each node carries two
in-plane translations along an orthonormal in-plane basis (e1, e2) of the
floor's plane. A horizontal floor (constant z) uses exactly e1 = global X,
e2 = global Y, normal = global Z. A tilted planar floor uses the best-fit plane
normal n (smallest principal axis of the node cloud), e1 = the projection of
global X onto the plane (global Y if X is nearly normal to the plane), and
e2 = n × e1.

The element membrane stiffness is the one `local_K` assembles for each element
type — the constant-strain triangle K_m = A_e · B_mᵀ A B_m on the element-local
(u, v) DOFs, with A the section's membrane stiffness (`ShellSection`) — rotated from the element frame into (e1, e2). Bending,
transverse shear and the drilling penalty are NOT included: the out-of-plane
DOFs are not condensed here, and the drilling penalty is a numerical
stabilisation tied to the bending stiffness, not part of the membrane
constitutive law.

Scaling
-------
K_m is linear in the membrane stiffness A, so if every element's A is scaled by
the same factor α, S(α) = α·S(1) exactly (both K_bb and K_bi K_ii⁻¹ K_ib are
homogeneous of degree one in α). `scaled_floor_stiffness` uses this. It is only
offered when the floor is membrane–bending decoupled in every element
(section coupling matrix B = 0; an isotropic section always is): for a coupled
laminate the in-plane response is not the membrane stiffness alone, so the
scaled shortcut refuses. The per-factor path `condense_floor(...; factor = α)` still
runs for such a floor but also ignores B, so it is an approximation there; see the
`condense_floor` docstring (Limitation).
=#

# -----------------------------------------------------------------------------
# Tolerances (all ENGINEERING JUDGMENT — not from a code or reference)
# -----------------------------------------------------------------------------

"""Default planarity tolerance: max out-of-plane node offset ≤ `planar_rtol`·(bounding
box diagonal), and |sin(angle)| between each element normal and the floor normal ≤
`planar_rtol`. Engineering judgment: loose enough for coordinates rounded to ~1 µm on
a 1 m floor, tight enough that the in-plane projection error is negligible."""
const FLOOR_PLANAR_RTOL = 1e-6

"""Singularity tolerance on Cholesky pivots: a squared pivot below `PIVOT_RTOL`·(its
diagonal entry) is treated as a mechanism. The one limit for `condense_floor`'s `K_ii` and
for a factor without a geometric stiffness (`factor_stiffness`, `refactor!`; Register
A-10). Engineering judgment: a true mechanism leaves a pivot at round-off level (~1e-13
or smaller); well-shaped meshes give ratios of order 1e-3–1."""
const PIVOT_RTOL = 1e-10

"""Laminate coupling B is treated as zero when ‖B‖ ≤ `FLOOR_COUPLING_RTOL`·√(‖A‖‖D‖).
Engineering judgment: a symmetric stack leaves B at round-off (~1e-16 relative)."""
const FLOOR_COUPLING_RTOL = 1e-10

"""Triangles with area ≤ `FLOOR_SLIVER_RTOL`·(longest edge)² are rejected as
degenerate. Engineering judgment."""
const FLOOR_SLIVER_RTOL = 1e-12

# -----------------------------------------------------------------------------
# Result type and cache
# -----------------------------------------------------------------------------

"""
    FloorCondensation

Condensed in-plane stiffness of one floor on its retained nodes, from
[`condense_floor`](@ref).

Fields (underscored ones are internal and may change without notice, 0067 §5.5)
- `S::Matrix{Float64}`: condensed stiffness on the retained DOFs [N/m, N, N·m/rad]. Symmetric.
- `retained::Vector{Node}`: retained nodes, in the order given by the caller.
- `dofs::Vector{Tuple{Int,Int}}`: `dofs[r] = (k, a)` — row/column `r` of `S` is DOF `a` of
  `retained[k]`: its translation along in-plane axis `a` (1 → `e1`, 2 → `e2`), or, for a
  master of a rigid link tied to the floor, its rotation about the normal (`a = 3`) or about
  `e1`, `e2` (`a = 4, 5`, a master off the floor plane only). In node order, axes ascending;
  without links, rows `2k-1 => (k, 1)`, `2k => (k, 2)`.
- `e1`, `e2`, `normal`: the floor's in-plane basis and unit normal (global coordinates).
  A horizontal floor has `e1 = X`, `e2 = Y`, `normal = Z` exactly.
- `factor::Float64`: membrane stiffness factor α the matrix was condensed at.
- `decoupled::Bool`: every element's section has coupling B = 0 (always true for an
  isotropic section); required by [`scaled_floor_stiffness`](@ref).
- `_key::UInt`: content hash (see [`FloorCondensationCache`](@ref)).
- `nodes::Vector{Node}`: every floor node, in local order (first appearance in element
  order). Full-floor vectors (loads, recovered displacements) have length `2·length(nodes)`
  with entries `2j-1` (e1) and `2j` (e2) for `nodes[j]`; see [`floor_load_index`](@ref).
- `_bdofs`, `_idofs`: retained and interior positions in the reduced coordinates z.
- `T`: the map `q = T z` from the reduced coordinates to a full-floor vector q
  (`_floor_link_map`); `nothing` when no link ties the floor, and then z = q.
- `_F`, `_K_ib`, `_F_factor`: Cholesky factor of `K_ii` and the coupling block `K_ib`, both
  assembled at stiffness factor `_F_factor`, kept for [`recover_floor_displacements`](@ref)
  and [`condense_floor_load`](@ref). `_F === nothing` when every node is retained.
- `_log`, `_edits`: the edit log of the floor's model and its counts at condensation (proposal
  0060 §2.8); its readers refuse it after an edit at the value level or above.

Use [`floor_dof_index`](@ref) to find the row of a (node, axis) pair.
"""
struct FloorCondensation
    S::Matrix{Float64}
    retained::Vector{Node}
    dofs::Vector{Tuple{Int, Int}}
    e1::NTuple{3, Float64}
    e2::NTuple{3, Float64}
    normal::NTuple{3, Float64}
    factor::Float64
    decoupled::Bool
    _key::UInt
    nodes::Vector{Node}
    _bdofs::Vector{Int}
    _idofs::Vector{Int}
    T::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    _F::Union{Nothing, Factorization{Float64}}
    _K_ib::SparseMatrixCSC{Float64, Int}
    _F_factor::Float64
    _log::EditLog
    _edits::NTuple{5, Int}
end

"""Cached content of one condensed floor. The signature vectors are compared in full
on a hash hit, so a hash collision can never return another floor's stiffness."""
struct _FloorCacheEntry
    fsig::Vector{Float64}
    isig::Vector{Int}
    S::Matrix{Float64}
    e1::NTuple{3, Float64}
    e2::NTuple{3, Float64}
    normal::NTuple{3, Float64}
    decoupled::Bool
    bdofs::Vector{Int}
    idofs::Vector{Int}
    T::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    F::Union{Nothing, Factorization{Float64}}
    K_ib::SparseMatrixCSC{Float64, Int}
end

"""
    FloorCondensationCache()

Caller-owned cache of condensed floor stiffnesses, keyed by a **content hash** of the
floor (never object identity):

- node coordinates relative to the floor's first node (so floors that differ only by
  a rigid translation — identical storeys stacked in z — share an entry),
- element connectivity (local node numbering by first appearance in element order),
- element type and membrane / coupling stiffness (the section's A and B matrices),
- the retained node set and its order,
- the stiffness factor α and the tolerances.

Any change to coordinates, connectivity, thickness, material, retained set, factor
or tolerance changes the key and misses. Nothing is stored by reference, so mutating
a node or element after a call can never make the cache return stale data: the key
is recomputed from current content on every call. On a hash hit the full signature
is compared, so a 64-bit hash collision cannot return the wrong matrix.

A hit for a different (translated) floor returns a `FloorCondensation` that shares the
stored `S` matrix but is bound to the caller's own retained `Node`s. Treat `S` as
read-only.
"""
mutable struct FloorCondensationCache
    entries::Dict{UInt, Vector{_FloorCacheEntry}}
    hits::Int
    misses::Int
end
FloorCondensationCache() = FloorCondensationCache(Dict{UInt, Vector{_FloorCacheEntry}}(), 0, 0)

"""Drop every cached floor."""
clear!(cache::FloorCondensationCache) = (empty!(cache.entries); cache.hits = 0; cache.misses = 0; cache)

Base.length(cache::FloorCondensationCache) = sum(length, values(cache.entries); init = 0)

# -----------------------------------------------------------------------------
# Topology, geometry and per-element constitutive data
# -----------------------------------------------------------------------------

_floor_type_code(::ShellTri3) = 1

"""Membrane stiffness A (3×3, element-local axes, N/m) and coupling B (N) of one element,
exactly as `local_K` uses them (the section placed in the element axes,
`_element_section`), and whether B is negligible (`FLOOR_COUPLING_RTOL`)."""
function _floor_AB(elem::ShellTri3)
    (x, _, z), _, _ = _shell_axes(_shell_positions(elem)...)
    A, B, D = _element_section(elem, x, z)
    decoupled = iszero(B) || norm(B) <= FLOOR_COUPLING_RTOL * sqrt(norm(A) * norm(D))
    return A, B, decoupled
end

"""Local node numbering, connectivity and coordinates (metres, 3×n) of a floor."""
function _floor_topology(elements::AbstractVector)
    isempty(elements) && throw(ArgumentError("condense_floor: the floor has no elements."))
    index = IdDict{Node, Int}()
    nodes = Node[]
    conn = Vector{NTuple{3, Int}}(undef, length(elements))
    for (k, el) in enumerate(elements)
        conn[k] = ntuple(3) do a
            nd = el.nodes[a]
            get!(index, nd) do
                push!(nodes, nd)
                length(nodes)
            end
        end
        allunique(conn[k]) || throw(ArgumentError(
            "condense_floor: element $k repeats a node; collapse degenerate shells first " *
            "(see `collapse_degenerate_shells!`)."))
    end
    coords = Matrix{Float64}(undef, 3, length(nodes))
    for (j, nd) in enumerate(nodes), d in 1:3
        coords[d, j] = nd.position[d]
    end
    return nodes, index, conn, coords
end

_cross3(a, b) = (a[2]*b[3] - a[3]*b[2], a[3]*b[1] - a[1]*b[3], a[1]*b[2] - a[2]*b[1])
_dot3(a, b) = a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
_sub3(a, b) = (a[1] - b[1], a[2] - b[2], a[3] - b[3])
_unit3(a) = (n = sqrt(_dot3(a, a)); (a[1]/n, a[2]/n, a[3]/n))

"""
    _plane_axes(normal) -> (e1, e2)

The in-plane axes of a plane with unit normal `normal`: e1 = global X projected on the
plane (global Y when |normal·X| ≥ 0.9), e2 = normal × e1. For normal = +Z exactly,
e1 = X and e2 = Y exactly. The rule for a floor's axes in `condense_floor`
(docs/conventions.md §7). Shell resultants do not use it: they are in each element's
material frame (A-497, `_material_frame`).
"""
function _plane_axes(normal)
    ref = abs(normal[1]) < 0.9 ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)
    p = _dot3(ref, normal)
    e1 = _unit3((ref[1] - p*normal[1], ref[2] - p*normal[2], ref[3] - p*normal[3]))
    return e1, _cross3(normal, e1)
end

"""
    _floor_plane(rel, conn, planar_rtol) -> (e1, e2, normal, tol)

Fit and check the floor plane from node coordinates `rel` (relative to the first
node). Throws `ArgumentError` if any node is off the plane by more than
`planar_rtol`·(bounding-box diagonal) or any element normal deviates from the floor
normal by |sin θ| > `planar_rtol`. `tol` is that distance limit [m].
"""
function _floor_plane(rel::Matrix{Float64}, conn, planar_rtol::Float64)
    n = size(rel, 2)
    lo = minimum(rel; dims = 2); hi = maximum(rel; dims = 2)
    diagL = norm(hi .- lo)
    diagL > 0 || throw(ArgumentError("condense_floor: all floor nodes coincide."))
    tol = planar_rtol * diagL
    c = sum(rel; dims = 2) ./ n

    if hi[3] - lo[3] <= tol
        # Horizontal floor: use the global axes exactly.
        normal = (0.0, 0.0, 1.0); e1 = (1.0, 0.0, 0.0); e2 = (0.0, 1.0, 0.0)
    else
        C = zeros(3, 3)
        for j in 1:n
            d = view(rel, :, j) .- c
            C .+= d * d'
        end
        v = eigen(Symmetric(C)).vectors[:, 1]       # smallest principal axis
        # Deterministic orientation: largest-magnitude component positive.
        v .*= sign(v[argmax(abs.(v))])
        normal = (v[1], v[2], v[3])
        e1, e2 = _plane_axes(normal)
    end

    worst = 0.0; wj = 0
    for j in 1:n
        off = abs((rel[1, j] - c[1])*normal[1] + (rel[2, j] - c[2])*normal[2] + (rel[3, j] - c[3])*normal[3])
        off > worst && (worst = off; wj = j)
    end
    worst <= tol || throw(ArgumentError(
        "condense_floor: the floor is not planar. Node $wj (local numbering) is " *
        "$(worst) m off the best-fit plane; the limit is planar_rtol·diag = $(tol) m. " *
        "The in-plane DOF definition assumes a single plane."))

    for (k, (a, b, cc)) in enumerate(conn)
        ab = (rel[1, b] - rel[1, a], rel[2, b] - rel[2, a], rel[3, b] - rel[3, a])
        ac = (rel[1, cc] - rel[1, a], rel[2, cc] - rel[2, a], rel[3, cc] - rel[3, a])
        nrm = _cross3(ab, ac)
        area2 = sqrt(_dot3(nrm, nrm))
        lmax2 = max(_dot3(ab, ab), _dot3(ac, ac),
                    (ab[1]-ac[1])^2 + (ab[2]-ac[2])^2 + (ab[3]-ac[3])^2)
        area2 > 2 * FLOOR_SLIVER_RTOL * lmax2 || throw(ArgumentError(
            "condense_floor: element $k is degenerate (zero or sliver area); collapse " *
            "degenerate shells first (see `collapse_degenerate_shells!`)."))
        s = _cross3(_unit3(nrm), normal)
        sinθ = sqrt(_dot3(s, s))
        sinθ <= planar_rtol || throw(ArgumentError(
            "condense_floor: the floor is not planar. Element $k is tilted from the " *
            "floor plane by sin θ = $(sinθ) > planar_rtol = $(planar_rtol)."))
    end
    return e1, e2, normal, tol
end

"""Workspace for the per-element membrane stiffness, in number type `T` (Float64 for
assembly; a dual number type when the kernel is differentiated)."""
struct _FloorElemWS{T}
    E_G::Matrix{T}       # 3×3
    ecoords_e::Matrix{T} # 3×2
    gradN::Matrix{T}     # 3×2
    Bm::Matrix{T}        # 3×18
    ABm::Matrix{T}       # 3×18
    Kl::Matrix{T}        # 6×6 element-local (u,v)
    Kf::Matrix{T}        # 6×6 floor (e1,e2)
end
_FloorElemWS(::Type{T} = Float64) where {T} =
    _FloorElemWS{T}(zeros(T, 3, 3), zeros(T, 3, 2),
                    zeros(T, 3, 2), zeros(T, 3, 18), zeros(T, 3, 18), zeros(T, 6, 6), zeros(T, 6, 6))

# Columns of the 18-DOF shell B_m holding the element-local u, v of each node.
const _MEMBRANE_UV = (1, 2, 7, 8, 13, 14)

"""
Membrane stiffness of one triangle in floor axes (6×6, DOF order u₁ v₁ u₂ v₂ u₃ v₃
along e1/e2), scaled by `α`. Uses the same element frame and B_m as `local_K`
(`_shell_axes`, `_compute_gradN_Ae!`,
`_Bmmat!`), so K_local = A_e·B_mᵀ (αA) B_m restricted to (u, v); then each 2×2 node
block is rotated as Tᵀ K_ab T with T = [x̂·e1 x̂·e2; ŷ·e1 ŷ·e2].
"""
function _floor_element_K!(ws::_FloorElemWS{T}, rel::AbstractMatrix, tri::NTuple{3, Int},
                           A::AbstractMatrix, α::Real, e1, e2) where {T}
    pos(a) = (T(rel[1, tri[a]]), T(rel[2, tri[a]]), T(rel[3, tri[a]]))
    E, ec, _ = _shell_axes(pos(1), pos(2), pos(3))
    @inbounds for j in 1:3, i in 1:3
        ws.E_G[i, j] = E[j][i]
    end
    @inbounds for i in 1:3, j in 1:2
        ws.ecoords_e[i, j] = ec[i][j]
    end
    _, Ae = _compute_gradN_Ae!(ws.gradN, ws.ecoords_e)
    _Bmmat!(ws.Bm, ws.gradN)
    mul!(ws.ABm, A, ws.Bm)
    f = α * Ae
    Kl = ws.Kl
    @inbounds for q in 1:6, p in 1:q
        cp = _MEMBRANE_UV[p]; cq = _MEMBRANE_UV[q]
        s = zero(T)
        for k in 1:3
            s += ws.Bm[k, cp] * ws.ABm[k, cq]
        end
        Kl[p, q] = f * s
        Kl[q, p] = f * s
    end
    # T[r, s]: element-local axis r (x̂, ŷ) dotted with floor axis s (e1, e2).
    t11 = ws.E_G[1,1]*e1[1] + ws.E_G[2,1]*e1[2] + ws.E_G[3,1]*e1[3]
    t12 = ws.E_G[1,1]*e2[1] + ws.E_G[2,1]*e2[2] + ws.E_G[3,1]*e2[3]
    t21 = ws.E_G[1,2]*e1[1] + ws.E_G[2,2]*e1[2] + ws.E_G[3,2]*e1[3]
    t22 = ws.E_G[1,2]*e2[1] + ws.E_G[2,2]*e2[2] + ws.E_G[3,2]*e2[3]
    Kf = ws.Kf
    @inbounds for bj in 0:2, bi in 0:2
        oi = 2bi; oj = 2bj
        k11 = Kl[oi+1, oj+1]; k12 = Kl[oi+1, oj+2]
        k21 = Kl[oi+2, oj+1]; k22 = Kl[oi+2, oj+2]
        # W = K_ab T
        w11 = k11*t11 + k12*t21; w12 = k11*t12 + k12*t22
        w21 = k21*t11 + k22*t21; w22 = k21*t12 + k22*t22
        # Tᵀ W
        Kf[oi+1, oj+1] = t11*w11 + t21*w21
        Kf[oi+1, oj+2] = t11*w12 + t21*w22
        Kf[oi+2, oj+1] = t12*w11 + t22*w21
        Kf[oi+2, oj+2] = t12*w12 + t22*w22
    end
    return Kf
end

"""
    _assemble_floor_membrane(rel, conn, As, α, e1, e2) -> SparseMatrixCSC

Sparse in-plane stiffness of the whole floor on 2 DOFs per local node
(DOF 2j-1 = e1, 2j = e2 of local node j), membrane stiffness scaled by `α`.
"""
function _assemble_floor_membrane(rel::Matrix{Float64}, conn::Vector{NTuple{3, Int}},
                                  As::Vector{Matrix{Float64}}, α::Float64, e1, e2)
    ne = length(conn)
    nnzc = 36 * ne
    I = Vector{Int}(undef, nnzc); J = Vector{Int}(undef, nnzc); V = Vector{Float64}(undef, nnzc)
    ws = _FloorElemWS()
    p = 0
    for (k, tri) in enumerate(conn)
        Kf = _floor_element_K!(ws, rel, tri, As[k], α, e1, e2)
        @inbounds for b in 1:3, sb in 1:2, a in 1:3, sa in 1:2
            p += 1
            I[p] = 2tri[a] - 2 + sa
            J[p] = 2tri[b] - 2 + sb
            V[p] = Kf[2a - 2 + sa, 2b - 2 + sb]
        end
    end
    n = 2 * size(rel, 2)
    return sparse(I, J, V, n, n)
end

"""Union-find components of the element graph joined by the `pairs` (slave, master) of the
floor's links (a master off the floor is entry `nnodes + m`); the component id of each entry."""
function _floor_components(nnodes::Int, conn, pairs)
    parent = collect(1:max(nnodes, maximum(last, pairs; init = 0)))
    find(x) = (while parent[x] != x; parent[x] = parent[parent[x]]; x = parent[x]; end; x)
    for (a, b, c) in conn
        ra = find(a)
        rb = find(b); rb != ra && (parent[rb] = ra)
        rc = find(c); rc != ra && (parent[rc] = ra)
    end
    for (a, b) in pairs
        ra = find(a); rb = find(b); rb != ra && (parent[rb] = ra)
    end
    return [find(j) for j in eachindex(parent)]
end

_fmt_xyz(nd::Node) = "(" * join((string(round(p; sigdigits = 6)) for p in nd.position), ", ") * ") m"

# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

"""
    _condense_floor(elements, retained, links, log; factor, cache, planar_rtol, pivot_rtol)

The condensation behind [`condense_floor`](@ref) (its public form takes the model): the
membrane stiffness of `elements` (the model's shells) on the floor's reduced coordinates z
(`_floor_link_map`: the free in-plane DOFs, and what `links` ties to them), condensed onto
the DOFs of `retained`. `log` is the model's edit log, checked here and kept in the result.
"""
function _condense_floor(elements::AbstractVector, retained::AbstractVector{<:Node},
                         links::AbstractVector{RigidLink}, log::EditLog;
                         factor::Real = 1.0,
                         cache::Union{Nothing, FloorCondensationCache} = nothing,
                         planar_rtol::Real = FLOOR_PLANAR_RTOL,
                         pivot_rtol::Real = PIVOT_RTOL)
    α = Float64(factor)
    (isfinite(α) && α > 0) || throw(ArgumentError(
        "condense_floor: factor must be finite and positive; got $factor."))
    prt = Float64(planar_rtol); pvt = Float64(pivot_rtol)
    (prt > 0 && pvt > 0) || throw(ArgumentError(
        "condense_floor: planar_rtol and pivot_rtol must be positive."))

    nodes, index, conn, coords = _floor_topology(elements)
    nn = length(nodes)
    _check_synced(log, _VALUES, "condense_floor")
    edits = _counts(log)

    isempty(retained) && throw(ArgumentError(
        "condense_floor: the retained node set is empty; nothing to condense onto."))

    # Coordinates relative to the first node: translation-invariant content.
    rel = coords .- coords[:, 1]

    # The plane is needed before the key only when a link ties a floor node in plane.
    plane = _floor_ties_any(links, index) ? _floor_plane(rel, conn, prt) : nothing
    lk = _floor_link_map(links, index, nodes, retained, plane)

    ABs = map(_floor_AB, elements)
    As = Matrix{Float64}[ab[1] for ab in ABs]
    decoupled = all(ab -> ab[3], ABs)

    # ---- content key -------------------------------------------------------
    fsig = Float64[α, prt, pvt]
    append!(fsig, vec(rel))
    for ab in ABs
        append!(fsig, vec(ab[1])); append!(fsig, vec(ab[2]))
    end
    isig = Int[nn, length(conn)]
    for (k, tri) in enumerate(conn)
        push!(isig, _floor_type_code(elements[k]), tri...)
    end
    append!(isig, lk.bdofs)
    if lk.T !== nothing          # the link map: its pattern and coefficients
        push!(isig, size(lk.T, 2)); append!(isig, lk.T.colptr); append!(isig, lk.T.rowval)
        append!(fsig, lk.T.nzval)
    end
    key = hash(isig, hash(fsig))

    if cache !== nothing
        bucket = get(cache.entries, key, nothing)
        if bucket !== nothing
            for e in bucket
                if isequal(e.fsig, fsig) && e.isig == isig
                    cache.hits += 1
                    return FloorCondensation(e.S, collect(Node, retained), lk.dofs, e.e1, e.e2,
                        e.normal, α, e.decoupled, key, collect(Node, nodes), e.bdofs, e.idofs,
                        e.T, e.F, e.K_ib, α, log, edits)
                end
            end
        end
        cache.misses += 1
    end

    # ---- geometry, assembly ------------------------------------------------
    e1, e2, normal, _ = plane === nothing ? _floor_plane(rel, conn, prt) : plane
    Kq = _assemble_floor_membrane(rel, conn, As, α, e1, e2)
    T = lk.T
    K = T === nothing ? Kq : transpose(T) * Kq * T

    # ---- topological mechanism check --------------------------------------
    comp = _floor_components(nn, conn, lk.pairs)
    nret = Dict{Int, Int}()
    for j in 1:nn
        lk.anchored[j] && (nret[comp[j]] = get(nret, comp[j], 0) + 1)
    end
    for r in unique(view(comp, 1:nn))
        nr = get(nret, r, 0)
        if nr < 2
            ne_r = count(tri -> comp[tri[1]] == r, conn)
            nd = nodes[findfirst(==(r), comp)]
            throw(ArgumentError(
                "condense_floor: the interior block K_ii is singular — a connected part " *
                "of the floor ($ne_r elements, containing the node at $(_fmt_xyz(nd))) " *
                (nr == 0 ? "has no retained node, so it is free to translate and rotate in plane." :
                           "has only one retained node, so it is free to rotate in plane about it.") *
                " Each connected part needs at least two retained nodes" *
                (T === nothing ? "." : " (a slave rigidly linked to a retained master counts).")))
        end
    end

    # ---- partition and condense -------------------------------------------
    bdofs = lk.bdofs
    nz = size(K, 1)
    isret = falses(nz); isret[bdofs] .= true
    idofs = findall(!, isret)

    K_bb = Matrix(K[bdofs, bdofs])
    F = nothing
    K_ib = spzeros(length(idofs), length(bdofs))
    if isempty(idofs)
        S = K_bb
    else
        K_ii = K[idofs, idofs]
        K_ib = K[idofs, bdofs]
        F = cholesky(Symmetric(K_ii); check = false)
        issuccess(F) || throw(ArgumentError(
            "condense_floor: the interior block K_ii is singular or not positive " *
            "definite (Cholesky failed) — the floor has an in-plane mechanism not held " *
            "by the retained nodes."))
        _check_floor_pivots(F, K_ii, idofs, lk.owner, pvt)
        W = F \ Matrix(K_ib)                    # K_ii⁻¹ K_ib (|i|×|b| back-substitutions)
        S = K_bb - transpose(K_ib) * W
    end
    # Symmetrise round-off (S is symmetric analytically).
    @inbounds for j in axes(S, 2), i in 1:(j - 1)
        s = 0.5 * (S[i, j] + S[j, i]); S[i, j] = s; S[j, i] = s
    end

    if cache !== nothing
        push!(get!(() -> _FloorCacheEntry[], cache.entries, key),
              _FloorCacheEntry(fsig, isig, S, e1, e2, normal, decoupled, bdofs, idofs, T, F, K_ib))
    end
    return FloorCondensation(S, collect(Node, retained), lk.dofs, e1, e2, normal, α, decoupled,
                             key, collect(Node, nodes), bdofs, idofs, T, F, K_ib, α, log, edits)
end

"""Whether any link ties a floor node (its slave is a floor node, with a translation tied)."""
_floor_ties_any(links, index) =
    any(l -> haskey(index, l.nodeB) && !all(l.release[i] for i in 1:3), links)

"""
    _floor_link_map(links, index, nodes, retained, plane)
        -> (T, bdofs, dofs, owner, anchored, pairs)

The floor's reduced coordinates z and the map `q = T z` from them to the in-plane DOFs q of
the floor nodes (q: `2j-1` along e1, `2j` along e2 of node j), from the model's rigid links
(proposal 0061 §3.3, register A-480). A link whose slave B is a floor node ties B's in-plane
translation along e_a to its master A (the link equation of `rigid_link_transformation`,
Bathe §4.4; Cook §6.3, projected on e_a):

    q_B,a = e_a·u_A + e_a·(θ_A × r),   r = x_B − x_A,
    e_a·(θ_A × r) = θ_n n·(r × e_a) + θ_1 e1·(r × e_a) + θ_2 e2·(r × e_a),

with θ_A written in the floor frame (θ_n about the normal, θ_1, θ_2 about e1, e2). On a
level floor this is `u_B = u_A − θ_n r_y`, `v_B = v_A + θ_n r_x`. The θ_1, θ_2 terms are
∓(r·n) and enter only for a retained master off the floor plane by more than its planarity
tolerance (`plane[4]`); within it the master is in the plane, as the floor's own nodes are.
r·n is the same for every slave of a master (the slaves are in the plane), so these terms
only move the master's in-plane translation by r·n (n × θ): a master that is not retained
is condensed with them set to zero, exactly (the energy sees only the sum, so keeping them
would add a zero-energy direction to K_ii); a retained master keeps them as rows of S,
which is then singular along that sum, as the floor's in-plane stiffness is.

z holds every floor DOF that is not tied, in q order, then each master's extra DOFs in link
order: its in-plane translations when it is not a floor node, and its rotations θ_n (axis 3),
θ_1 (axis 4), θ_2 (axis 5) that a tied row uses. Without a tie, z = q and `T === nothing`.
A tie along e_a needs every global translation with a component on e_a tied, or every one
released (always so on a level floor, where e1 = X, e2 = Y); a mix throws, naming the link.

Retained node k contributes its axes 1, 2 and, when it is a master of the floor, the axes of
its rotations: `dofs[r] = (k, axis)`, `bdofs[r]` its position in z. A retained node tied in
plane is a dependent DOF and throws (retain its master); a retained node that is neither a
floor node nor a master of the floor throws. `owner[z] = (node, axis)` names z's DOF;
`anchored[j]` marks floor node j retained or tied to a retained master, and `pairs` the
(slave, master) unions for the mechanism check.
"""
function _floor_link_map(links::AbstractVector{RigidLink}, index::IdDict{Node, Int},
                         nodes::Vector{Node}, retained::AbstractVector{<:Node}, plane)
    nn = length(nodes); nq = 2nn
    tq = zeros(Int, nq)                              # tq[g]: the link tying floor DOF g (0: free)
    coef = fill((0.0, 0.0, 0.0), nq)                 # (θ_n, θ_1, θ_2) coefficients of tied DOF g
    midx = IdDict{Node, Int}(); mnode = Node[]; muse = falses(5, 0)
    isret = IdDict{Node, Nothing}(nd => nothing for nd in retained)
    if plane !== nothing
        e1, e2, normal, tol = plane
        for (k, l) in enumerate(links)
            jB = get(index, l.nodeB, 0)
            jB == 0 && continue
            Tl = rigid_link_transformation(l.nodeA, l.nodeB)
            rn = (l.nodeB.position[1] - l.nodeA.position[1]) * normal[1] +
                 (l.nodeB.position[2] - l.nodeA.position[2]) * normal[2] +
                 (l.nodeB.position[3] - l.nodeA.position[3]) * normal[3]
            for (a, ea) in ((1, e1), (2, e2))
                nrel = count(i -> ea[i] != 0 && l.release[i], 1:3)
                ncmp = count(i -> ea[i] != 0, 1:3)
                nrel == ncmp && continue             # released along e_a: B's own DOF
                nrel == 0 || throw(ArgumentError(
                    "condense_floor: RigidLink $k (id :$(l.id)) releases some but not all " *
                    "of the global translations on the floor axis e$a = $ea of its slave at " *
                    "$(_fmt_xyz(l.nodeB)); the in-plane tie is then not one equation along " *
                    "e$a. Tie or release every component on a tilted floor."))
                # w = e_a·(θ × r) as a θ coefficient vector: the master-rotation block of the
                # link's translation rows, Tl[1:3, 4:6]ᵀ e_a.
                w = (Tl[1, 4] * ea[1] + Tl[2, 4] * ea[2] + Tl[3, 4] * ea[3],
                     Tl[1, 5] * ea[1] + Tl[2, 5] * ea[2] + Tl[3, 5] * ea[3],
                     Tl[1, 6] * ea[1] + Tl[2, 6] * ea[2] + Tl[3, 6] * ea[3])
                cn = _dot3(w, normal)
                c1, c2 = (abs(rn) <= tol || !haskey(isret, l.nodeA)) ? (0.0, 0.0) :
                         (_dot3(w, e1), _dot3(w, e2))
                g = 2jB - 2 + a
                tq[g] = k                            # one link per slave DOF (process! refuses two)
                coef[g] = (cn, c1, c2)
                m = get(midx, l.nodeA, 0)
                if m == 0
                    push!(mnode, l.nodeA); m = midx[l.nodeA] = length(mnode)
                    muse = hcat(muse, falses(5))
                end
                muse[a, m] = true
                cn != 0 && (muse[3, m] = true)
                c1 != 0 && (muse[4, m] = true)
                c2 != 0 && (muse[5, m] = true)
            end
        end
    end
    nm = length(mnode)

    # z numbering: the free floor DOFs in q order, then the masters' extra DOFs.
    zq = zeros(Int, nq); nz = 0
    owner = Tuple{Node, Int}[]
    for g in 1:nq
        tq[g] == 0 || continue
        nz += 1; zq[g] = nz
        push!(owner, (nodes[(g + 1) ÷ 2], isodd(g) ? 1 : 2))
    end
    mz = zeros(Int, 5, nm)
    for m in 1:nm
        jA = get(index, mnode[m], 0)
        for ax in 1:5
            if ax <= 2 && jA > 0
                mz[ax, m] = zq[2jA - 2 + ax]         # a floor master: its own floor DOF (never tied: process! refuses a chain)
            elseif muse[ax, m]
                nz += 1; mz[ax, m] = nz
                push!(owner, (mnode[m], ax))
            end
        end
    end

    T = nothing
    pairs = Tuple{Int, Int}[]
    if nm > 0
        Is = Int[]; Js = Int[]; Vs = Float64[]
        for g in 1:nq
            k = tq[g]
            if k == 0
                push!(Is, g); push!(Js, zq[g]); push!(Vs, 1.0)
                continue
            end
            m = midx[links[k].nodeA]
            a = isodd(g) ? 1 : 2
            push!(Is, g); push!(Js, mz[a, m]); push!(Vs, 1.0)
            for (ax, c) in zip(3:5, coef[g])
                c == 0 || (push!(Is, g); push!(Js, mz[ax, m]); push!(Vs, c))
            end
            push!(pairs, ((g + 1) ÷ 2, nn + m))
        end
        T = sparse(Is, Js, Vs, nq, nz)
    end

    # Retained DOFs.
    bdofs = Int[]; dofs = Tuple{Int, Int}[]
    isretm = falses(nm)
    for (k, nd) in enumerate(retained)
        j = get(index, nd, 0); m = get(midx, nd, 0)
        (j == 0 && m == 0) && throw(ArgumentError(
            "condense_floor: retained node $k at $(_fmt_xyz(nd)) is not a node of any " *
            "floor element (nodes are matched by object identity)" *
            (nm == 0 ? "." : ", nor the master of a link tied to the floor.")))
        m > 0 && (isretm[m] = true)
        for ax in 1:5
            z = 0
            if ax <= 2 && j > 0
                g = 2j - 2 + ax
                tq[g] == 0 || throw(ArgumentError(
                    "condense_floor: retained node $k at $(_fmt_xyz(nd)) is the slave of " *
                    "RigidLink $(tq[g]) (id :$(links[tq[g]].id)) along e$ax: its in-plane " *
                    "translation follows the master's and is not a DOF of its own. Retain " *
                    "the master (at $(_fmt_xyz(links[tq[g]].nodeA)))."))
                z = zq[g]
            elseif m > 0
                z = mz[ax, m]
            end
            z == 0 && continue
            push!(bdofs, z); push!(dofs, (k, ax))
        end
    end
    allunique(bdofs) || throw(ArgumentError(
        "condense_floor: the retained node set lists the same node more than once."))

    anchored = falses(nn)
    for nd in retained
        j = get(index, nd, 0)
        j > 0 && (anchored[j] = true)
    end
    for g in 1:nq
        k = tq[g]
        k == 0 || !isretm[midx[links[k].nodeA]] || (anchored[(g + 1) ÷ 2] = true)
    end
    return (; T, bdofs, dofs, owner, anchored, pairs)
end

"""The floor's edits since `fc` was condensed (0060 §2.8): none at the value level or above."""
function _check_floor_edits(fc::FloorCondensation, who::String)
    _check_snapshot(fc._log, fc._edits, _VALUES, who, "FloorCondensation",
                    "Condense the floor again (condense_floor).")
    return nothing
end

"""Reject a numerically singular K_ii: a Cholesky pivot dᵢ² below `pivot_rtol`·K_ii[p,p]
means DOF p is (nearly) unrestrained given the DOFs eliminated before it. `owner[z]` is the
(node, axis) of reduced DOF z (`_floor_link_map`)."""
function _check_floor_pivots(F, K_ii, idofs, owner, pivot_rtol)
    d = diag(F)          # diagonal of the Cholesky factor L, in permuted order
    p = F.p
    worst = Inf; wj = 0
    @inbounds for j in eachindex(d)
        kd = K_ii[p[j], p[j]]
        r = kd > 0 ? d[j]^2 / kd : 0.0
        r < worst && (worst = r; wj = j)
    end
    if worst < pivot_rtol
        nd, ax = owner[idofs[p[wj]]]
        what = ax <= 2 ? "e$ax translation" :
               ("rotation about the floor normal", "rotation about e1", "rotation about e2")[ax - 2]
        throw(ArgumentError(
            "condense_floor: the interior block K_ii is singular (in-plane mechanism). " *
            "The pivot of the $what at the node at " *
            "$(_fmt_xyz(nd)) is $(worst) of its diagonal (limit pivot_rtol = $(pivot_rtol)). " *
            "Check for hinged or disconnected regions and add retained nodes."))
    end
    return nothing
end

"""
    scaled_floor_stiffness(fc::FloorCondensation, α) -> Matrix{Float64}

Exact scaling path: return α·S(1), the condensed in-plane stiffness for a membrane
stiffness scaled uniformly by α over the whole floor (e.g. the semirigid-diaphragm
bounds α = 1.0 and α = 0.35).

Exact because the membrane stiffness is linear in A and the Schur complement is then
homogeneous of degree one in α (a link map `T` does not depend on α). Requires every element to be membrane–bending
decoupled (section B = 0; always true for an isotropic section); throws `ArgumentError` for a
coupled laminate — condense once per factor with `condense_floor(...; factor = α)`
instead. `fc` must have been condensed at `factor = 1`. A single scalar α is the
uniform-factor requirement; a non-uniform factor needs a fresh condensation.

Only the matrix is scaled: `fc` still holds the interior blocks at factor 1. Recovery
through `fc` of boundary displacements solved with α·S(1) is exact without interior
loads (u_i = −K_ii⁻¹K_ib u_b does not depend on α), but [`recover_floor_displacements`](@ref)
applies interior `loads` at factor 1. With interior loads, condense at α instead:
`condense_floor(model, retained; factor = α)`.
"""
function scaled_floor_stiffness(fc::FloorCondensation, α::Real)
    a = Float64(α)
    (isfinite(a) && a > 0) || throw(ArgumentError(
        "scaled_floor_stiffness: factor must be finite and positive; got $α."))
    _check_floor_edits(fc, "scaled_floor_stiffness")
    fc.decoupled || throw(ArgumentError(
        "scaled_floor_stiffness: the floor has membrane–bending coupling (laminate " *
        "B ≠ 0, e.g. an unsymmetric or offset layup), so S(α) = α·S(1) is not a valid " *
        "shortcut. condense_floor(...; factor = α) runs per factor but also ignores B, " *
        "so it is only an approximation for this floor (see the condense_floor docstring)."))
    fc.factor == 1.0 || throw(ArgumentError(
        "scaled_floor_stiffness: expects a condensation at factor = 1; this one was " *
        "condensed at factor = $(fc.factor)."))
    return a .* fc.S
end

# -----------------------------------------------------------------------------
# Interior loads and displacement recovery
# -----------------------------------------------------------------------------
#
# With loads f_i on interior DOFs, the partitioned equations
#     K_bb u_b + K_bi u_i = f_b,    K_ib u_b + K_ii u_i = f_i
# give (same block elimination as the header; McGuire, Gallagher & Ziemian §7.4):
#     S u_b = f_b − K_bi K_ii⁻¹ f_i                 (condensed load)
#     u_i   = K_ii⁻¹ (f_i − K_ib u_b)               (recovery)
# in the reduced coordinates z; a full-floor load q-vector f enters as Tᵀf and the floor's
# displacements are q = T z (`_floor_link_map`; z = q without links).
# The stored blocks are at factor α_F (F_factor); the floor is at factor α. Every
# block is linear in the membrane stiffness, so K(α) = (α/α_F)·K(α_F) and
#     K_bi(α) K_ii(α)⁻¹ = K_bi(α_F) K_ii(α_F)⁻¹      (the ratio cancels)
#     u_i = K_ii(α_F)⁻¹ ((α_F/α) f_i − K_ib(α_F) u_b).
# Every FloorCondensation is built at its own factor since 0067 D-1 deleted the scaled
# FloorCondensation form, so α = α_F and the ratio is 1.0 on every path today.

"""
    floor_load_index(fc::FloorCondensation, node::Node, axis::Integer) -> Int

Position of the translation of floor `node` (any node, retained or interior) along
in-plane axis `axis` (1 → `fc.e1`, 2 → `fc.e2`) in a full-floor vector of length
`2·length(fc.nodes)`. Throws `ArgumentError` if `node` is not a floor node.
"""
function floor_load_index(fc::FloorCondensation, node::Node, axis::Integer)
    axis in (1, 2) || throw(ArgumentError("floor_load_index: axis must be 1 or 2; got $axis."))
    j = findfirst(n -> n === node, fc.nodes)
    j === nothing && throw(ArgumentError("floor_load_index: node is not a node of this floor."))
    return 2j - 2 + axis
end

function _check_full_floor_vector(fc::FloorCondensation, f::AbstractVector, who::String)
    n = 2 * length(fc.nodes)
    length(f) == n || throw(ArgumentError(
        "$who: the load vector has length $(length(f)); a full-floor vector has length " *
        "2·(number of floor nodes) = $n (see `floor_load_index`)."))
    all(isfinite, f) || throw(ArgumentError("$who: the load vector has non-finite entries."))
    return nothing
end

"""
    condense_floor_load(fc::FloorCondensation, f::AbstractVector) -> Vector{Float64}

Equivalent retained-node load for in-plane nodal loads `f` [N] on the whole floor
(full-floor vector, see [`floor_load_index`](@ref)):

    f_b* = f_b − K_bi K_ii⁻¹ f_i

so that `fc.S * u_b = f_b*` is exact when loads also act on interior nodes (e.g. a
distributed diaphragm force lumped to the mesh). Rows follow `fc.dofs`. On a floor with
rigid links the load is first carried to the reduced coordinates, `Tᵀf` (a force on a tied
slave reaches its master as the force and its moment about the master).
"""
function condense_floor_load(fc::FloorCondensation, f::AbstractVector)
    _check_floor_edits(fc, "condense_floor_load")
    _check_full_floor_vector(fc, f, "condense_floor_load")
    fz = fc.T === nothing ? f : transpose(fc.T) * Vector{Float64}(f)
    fb = Vector{Float64}(fz[fc._bdofs])
    if fc._F !== nothing
        fi = Vector{Float64}(fz[fc._idofs])
        fb .-= transpose(fc._K_ib) * (fc._F \ fi)
    end
    return fb
end

"""
    recover_floor_displacements(fc::FloorCondensation, u_b::AbstractVector;
                                loads = nothing) -> Vector{Float64}

In-plane displacements [m] of every floor node from the retained-node displacements
`u_b` (rows as `fc.dofs`, e.g. from a lateral solve using `fc.S`):

    u_i = K_ii⁻¹ (f_i − K_ib u_b),   then q = T u   (floors with rigid links)

`loads`, if given, is the full-floor in-plane load vector [N] the retained solve used
(through [`condense_floor_load`](@ref)); only its interior entries enter here.
`fc` must be the condensation whose `S` the retained solve used: for the scaled
shortcut, pass the `FloorCondensation` returned by the second form of
[`scaled_floor_stiffness`](@ref), not the factor-1 one (the interior loads act on the
stiffness at `fc.factor`). Returns
a full-floor vector (see [`floor_load_index`](@ref)) with `u_b` copied into the retained
positions. Uses the factorization kept from condensation: one back-substitution, no
re-assembly.
"""
function recover_floor_displacements(fc::FloorCondensation, u_b::AbstractVector;
                                     loads::Union{Nothing, AbstractVector} = nothing)
    _check_floor_edits(fc, "recover_floor_displacements")
    nb = length(fc.dofs)
    length(u_b) == nb || throw(ArgumentError(
        "recover_floor_displacements: u_b has length $(length(u_b)); expected " *
        "$nb, one per retained DOF (rows as `fc.dofs`)."))
    all(isfinite, u_b) || throw(ArgumentError(
        "recover_floor_displacements: u_b has non-finite entries."))
    loads === nothing || _check_full_floor_vector(fc, loads, "recover_floor_displacements")

    T = fc.T
    u = zeros(T === nothing ? 2 * length(fc.nodes) : size(T, 2))
    u[fc._bdofs] .= u_b
    if fc._F !== nothing
        rhs = -(fc._K_ib * Vector{Float64}(u_b))
        if loads !== nothing
            fz = T === nothing ? loads : transpose(T) * Vector{Float64}(loads)
            rhs .+= (fc._F_factor / fc.factor) .* Vector{Float64}(fz[fc._idofs])
        end
        u[fc._idofs] .= fc._F \ rhs
    end
    return T === nothing ? u : T * u
end

"""
    floor_dof_index(fc::FloorCondensation, node::Node, axis::Integer) -> Int

Row/column of `fc.S` for DOF `axis` of retained `node`: its translation along in-plane axis
1 → `fc.e1`, 2 → `fc.e2`, or a link master's rotation about the normal (3), `e1` (4) or
`e2` (5) (see [`FloorCondensation`](@ref)). Throws `ArgumentError` if `node` is not retained
or has no such DOF.
"""
function floor_dof_index(fc::FloorCondensation, node::Node, axis::Integer)
    axis in 1:5 || throw(ArgumentError("floor_dof_index: axis must be 1 to 5; got $axis."))
    k = findfirst(n -> n === node, fc.retained)
    k === nothing && throw(ArgumentError("floor_dof_index: node is not a retained node of this floor."))
    r = findfirst(==((k, Int(axis))), fc.dofs)
    r === nothing && throw(ArgumentError("floor_dof_index: the retained node has no DOF $axis " *
        "(axes 3–5 are the rotations of a master of a link tied to the floor)."))
    return r
end
