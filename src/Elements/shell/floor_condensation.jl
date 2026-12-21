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

Fields
- `S::Matrix{Float64}`: condensed stiffness, size `2nb × 2nb` [N/m]. Symmetric.
- `retained::Vector{Node}`: retained nodes, in the order given by the caller.
- `dofs::Vector{Tuple{Int,Int}}`: `dofs[r] = (k, a)` — row/column `r` of `S` is the
  translation of `retained[k]` along in-plane axis `a` (1 → `e1`, 2 → `e2`). Rows are
  `2k-1 => (k, 1)`, `2k => (k, 2)`.
- `e1`, `e2`, `normal`: the floor's in-plane basis and unit normal (global coordinates).
  A horizontal floor has `e1 = X`, `e2 = Y`, `normal = Z` exactly.
- `factor::Float64`: membrane stiffness factor α the matrix was condensed at.
- `decoupled::Bool`: every element's section has coupling B = 0 (always true for an
  isotropic section); required by [`scaled_floor_stiffness`](@ref).
- `key::UInt`: content hash (see [`FloorCondensationCache`](@ref)).
- `nodes::Vector{Node}`: every floor node, in local order (first appearance in element
  order). Full-floor vectors (loads, recovered displacements) have length `2·length(nodes)`
  with entries `2j-1` (e1) and `2j` (e2) for `nodes[j]`; see [`floor_node_dof`](@ref).
- `bdofs`, `idofs`: retained and interior positions in a full-floor vector.
- `F`, `K_ib`, `F_factor`: Cholesky factor of `K_ii` and the coupling block `K_ib`, both
  assembled at stiffness factor `F_factor`, kept for [`recover_floor_displacements`](@ref)
  and [`condense_floor_load`](@ref). `F === nothing` when every node is retained.
- `log`, `edits`: the edit log of the model owning the floor's elements and its counts at
  condensation (proposal 0060 §2.8); its readers refuse it after an edit at the value
  level or above. Unowned elements (`log === nothing`) are not tracked.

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
    key::UInt
    nodes::Vector{Node}
    bdofs::Vector{Int}
    idofs::Vector{Int}
    F::Union{Nothing, Factorization{Float64}}
    K_ib::SparseMatrixCSC{Float64, Int}
    F_factor::Float64
    log::Union{Nothing, EditLog}
    edits::NTuple{5, Int}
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

_floor_supported(::ShellTri3) = true
_floor_supported(::Any) = false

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
    for (k, el) in enumerate(elements)
        _floor_supported(el) || throw(ArgumentError(
            "condense_floor: element $k is a $(typeof(el)); only ShellTri3 " *
            "floor elements are supported (frames, springs and other " *
            "elements must not be passed as part of a floor)."))
    end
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
    _floor_plane(rel, conn, planar_rtol) -> (e1, e2, normal)

Fit and check the floor plane from node coordinates `rel` (relative to the first
node). Throws `ArgumentError` if any node is off the plane by more than
`planar_rtol`·(bounding-box diagonal) or any element normal deviates from the floor
normal by |sin θ| > `planar_rtol`.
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
    return e1, e2, normal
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

"""Union-find components of the element graph; returns the component id of each node."""
function _floor_components(nnodes::Int, conn)
    parent = collect(1:nnodes)
    find(x) = (while parent[x] != x; parent[x] = parent[parent[x]]; x = parent[x]; end; x)
    for (a, b, c) in conn
        ra = find(a)
        rb = find(b); rb != ra && (parent[rb] = ra)
        rc = find(c); rc != ra && (parent[rc] = ra)
    end
    return [find(j) for j in 1:nnodes]
end

_fmt_xyz(nd::Node) = "(" * join((string(round(p; sigdigits = 6)) for p in nd.position), ", ") * ") m"

# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

"""
    condense_floor(elements, retained; factor = 1.0, cache = nothing,
                   planar_rtol = FLOOR_PLANAR_RTOL, pivot_rtol = PIVOT_RTOL)
        -> FloorCondensation

Condense the in-plane (membrane) stiffness of one planar floor onto its `retained`
nodes by static condensation (Schur complement, see the file header):

    S = K_bb − K_bi K_ii⁻¹ K_ib

`elements` are the floor's `ShellTri3` elements (nodes shared
by object identity); `retained` are the boundary nodes, each of which must belong to
the floor. Only the two in-plane translations per node are included (see
[`FloorCondensation`](@ref) for the DOF map); bending and out-of-plane DOFs are not
condensed. Elements need not be `process!`ed — geometry is read from node positions.

`factor = α` scales every element's membrane stiffness A by α *before* condensation
(the per-factor path). For a decoupled floor (`decoupled == true`), prefer one
`factor = 1` condensation and [`scaled_floor_stiffness`](@ref).

**Limitation — coupled (unsymmetric) laminates.** Only the membrane stiffness A enters;
the membrane–bending coupling B of an unsymmetric ply-stack section (e.g. a
concrete topping on timber) is ignored on every path. Such a floor still condenses on
the per-factor path, but the result is then an approximation (the true in-plane
stiffness lies between that of `A − B D⁻¹ B` and `A`), and `decoupled == false` flags
it. Callers must check `decoupled` and must not use the result as exact. Options to
remove the limitation are recorded in menegroth `engine/docs/proposals/0002-floor-family.md`,
open item Q-m.

`cache`, a [`FloorCondensationCache`](@ref), reuses a previous condensation of a floor
with identical content (see its docstring for what the key covers).

Throws `ArgumentError` if: the floor is empty, an element type is unsupported, an
element is degenerate, the floor is not planar (`planar_rtol`), `retained` is empty,
repeats a node, or names a node not in the floor, `factor` is not finite and
positive, or the interior block `K_ii` is singular (a part of the floor not held by
at least two retained nodes, or any other in-plane mechanism; the message names the
offending node), or if the elements belong to a `Model`: an owned floor may carry rigid
links, which this form cannot see, so it is condensed through its model,
`condense_floor(model, retained)` (proposal 0061 §3.3), which refuses a floor a link touches.
"""
function condense_floor(elements::AbstractVector, retained::AbstractVector{<:Node}; kw...)
    isempty(elements) || !(first(elements) isa ShellTri3) || getfield(first(elements), :_log) === nothing ||
        throw(ArgumentError("condense_floor: the elements belong to a Model, whose rigid links " *
            "this form cannot see; condense the floor with condense_floor(model, retained) " *
            "(proposal 0061 §3.3)."))
    return _condense_floor(elements, retained; kw...)
end

"""The condensation itself (`condense_floor`), on elements of one model or of none."""
function _condense_floor(elements::AbstractVector, retained::AbstractVector{<:Node};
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
    log, edits = _floor_log(elements)     # after the element-type check

    isempty(retained) && throw(ArgumentError(
        "condense_floor: the retained node set is empty; nothing to condense onto."))
    bloc = Vector{Int}(undef, length(retained))
    for (k, nd) in enumerate(retained)
        j = get(index, nd, 0)
        j == 0 && throw(ArgumentError(
            "condense_floor: retained node $k at $(_fmt_xyz(nd)) is not a node of any " *
            "floor element (nodes are matched by object identity)."))
        bloc[k] = j
    end
    allunique(bloc) || throw(ArgumentError(
        "condense_floor: the retained node set lists the same node more than once."))

    # Coordinates relative to the first node: translation-invariant content.
    rel = coords .- coords[:, 1]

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
    append!(isig, bloc)
    key = hash(isig, hash(fsig))

    if cache !== nothing
        bucket = get(cache.entries, key, nothing)
        if bucket !== nothing
            for e in bucket
                if isequal(e.fsig, fsig) && e.isig == isig
                    cache.hits += 1
                    return _floor_result(e.S, retained, e.e1, e.e2, e.normal, α, e.decoupled, key,
                                         nodes, e.bdofs, e.idofs, e.F, e.K_ib, log, edits)
                end
            end
        end
        cache.misses += 1
    end

    # ---- geometry, assembly ------------------------------------------------
    e1, e2, normal = _floor_plane(rel, conn, prt)
    K = _assemble_floor_membrane(rel, conn, As, α, e1, e2)

    # ---- topological mechanism check --------------------------------------
    comp = _floor_components(nn, conn)
    nret = Dict{Int, Int}()
    for j in bloc
        nret[comp[j]] = get(nret, comp[j], 0) + 1
    end
    for r in unique(comp)
        nr = get(nret, r, 0)
        if nr < 2
            ne_r = count(tri -> comp[tri[1]] == r, conn)
            nd = nodes[findfirst(==(r), comp)]
            throw(ArgumentError(
                "condense_floor: the interior block K_ii is singular — a connected part " *
                "of the floor ($ne_r elements, containing the node at $(_fmt_xyz(nd))) " *
                (nr == 0 ? "has no retained node, so it is free to translate and rotate in plane." :
                           "has only one retained node, so it is free to rotate in plane about it.") *
                " Each connected part needs at least two retained nodes."))
        end
    end

    # ---- partition and condense -------------------------------------------
    bdofs = Vector{Int}(undef, 2 * length(bloc))
    for (k, j) in enumerate(bloc)
        bdofs[2k - 1] = 2j - 1; bdofs[2k] = 2j
    end
    isret = falses(2nn); isret[bdofs] .= true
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
        _check_floor_pivots(F, K_ii, idofs, nodes, pvt)
        W = F \ Matrix(K_ib)                    # K_ii⁻¹ K_ib (|i|×|b| back-substitutions)
        S = K_bb - transpose(K_ib) * W
    end
    # Symmetrise round-off (S is symmetric analytically).
    @inbounds for j in axes(S, 2), i in 1:(j - 1)
        s = 0.5 * (S[i, j] + S[j, i]); S[i, j] = s; S[j, i] = s
    end

    if cache !== nothing
        push!(get!(() -> _FloorCacheEntry[], cache.entries, key),
              _FloorCacheEntry(fsig, isig, S, e1, e2, normal, decoupled, bdofs, idofs, F, K_ib))
    end
    return _floor_result(S, retained, e1, e2, normal, α, decoupled, key,
                         nodes, bdofs, idofs, F, K_ib, log, edits)
end

"""The one edit log of the floor's elements and its counts (0060 §2.8): every element is
owned by the same model, which has no pending edit at the value level or above, or none
is owned (`nothing`). Throws `ArgumentError` naming the element otherwise."""
function _floor_log(elements::AbstractVector)
    isempty(elements) && return nothing, (0, 0, 0, 0, 0)
    log = getfield(first(elements), :_log)
    for (k, el) in enumerate(elements)
        getfield(el, :_log) === log || throw(ArgumentError(
            "condense_floor: element $k (id :$(el.id)) belongs to " *
            (log === nothing ? "a model while element 1 belongs to none" :
             "another model than element 1, or to none") *
            "; condense the elements of one model (or of none)."))
    end
    log === nothing && return nothing, (0, 0, 0, 0, 0)
    _check_synced(log, _VALUES, "condense_floor")
    return log, _counts(log)
end

"""The floor's elements were not edited at the value level or above since `fc` was
condensed (0060 §2.8)."""
function _check_floor_edits(fc::FloorCondensation, who::String)
    fc.log === nothing || _check_snapshot(fc.log, fc.edits, _VALUES, who, "FloorCondensation",
                                          "Condense the floor again (condense_floor).")
    return nothing
end

# The cached F and K_ib were assembled at the same factor α as S (α is in the key).
function _floor_result(S, retained, e1, e2, normal, α, decoupled, key,
                       nodes, bdofs, idofs, F, K_ib, log, edits)
    nb = length(retained)
    dofs = Vector{Tuple{Int, Int}}(undef, 2nb)
    for k in 1:nb
        dofs[2k - 1] = (k, 1); dofs[2k] = (k, 2)
    end
    return FloorCondensation(S, collect(Node, retained), dofs, e1, e2, normal, α, decoupled, key,
                             collect(Node, nodes), bdofs, idofs, F, K_ib, α, log, edits)
end

"""Reject a numerically singular K_ii: a Cholesky pivot dᵢ² below `pivot_rtol`·K_ii[p,p]
means DOF p is (nearly) unrestrained given the DOFs eliminated before it."""
function _check_floor_pivots(F, K_ii, idofs, nodes, pivot_rtol)
    d = diag(F)          # diagonal of the Cholesky factor L, in permuted order
    p = F.p
    worst = Inf; wj = 0
    @inbounds for j in eachindex(d)
        kd = K_ii[p[j], p[j]]
        r = kd > 0 ? d[j]^2 / kd : 0.0
        r < worst && (worst = r; wj = j)
    end
    if worst < pivot_rtol
        g = idofs[p[wj]]
        nd = nodes[(g + 1) ÷ 2]
        throw(ArgumentError(
            "condense_floor: the interior block K_ii is singular (in-plane mechanism). " *
            "The pivot of the e$(isodd(g) ? 1 : 2) translation at the node at " *
            "$(_fmt_xyz(nd)) is $(worst) of its diagonal (limit pivot_rtol = $(pivot_rtol)). " *
            "Check for hinged or disconnected regions and add retained nodes."))
    end
    return nothing
end

"""
    scaled_floor_stiffness(fc::FloorCondensation, α) -> Matrix{Float64}
    scaled_floor_stiffness(elements, retained, α; cache = nothing, kwargs...) -> FloorCondensation

Exact scaling path: return α·S(1), the condensed in-plane stiffness for a membrane
stiffness scaled uniformly by α over the whole floor (e.g. the semirigid-diaphragm
bounds α = 1.0 and α = 0.35).

Exact because the membrane stiffness is linear in A and the Schur complement is then
homogeneous of degree one in α. Requires every element to be membrane–bending
decoupled (section B = 0; always true for an isotropic section); throws `ArgumentError` for a
coupled laminate — condense once per factor with `condense_floor(...; factor = α)`
instead. `fc` must have been condensed at `factor = 1`. A single scalar α is the
uniform-factor requirement; a non-uniform factor needs a fresh condensation.

The second form condenses at α = 1 (through `cache` if given, so S(1) is computed
once per distinct floor) and returns a `FloorCondensation` with `S = α·S(1)`.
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

function scaled_floor_stiffness(elements::AbstractVector, retained::AbstractVector{<:Node},
                                α::Real; kwargs...)
    fc = condense_floor(elements, retained; factor = 1.0, kwargs...)
    S = scaled_floor_stiffness(fc, α)
    return FloorCondensation(S, fc.retained, fc.dofs, fc.e1, fc.e2, fc.normal,
                             Float64(α), fc.decoupled, fc.key,
                             fc.nodes, fc.bdofs, fc.idofs, fc.F, fc.K_ib, fc.F_factor,
                             fc.log, fc.edits)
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
# The stored blocks are at factor α_F (F_factor); the floor is at factor α. Every
# block is linear in the membrane stiffness, so K(α) = (α/α_F)·K(α_F) and
#     K_bi(α) K_ii(α)⁻¹ = K_bi(α_F) K_ii(α_F)⁻¹      (the ratio cancels)
#     u_i = K_ii(α_F)⁻¹ ((α_F/α) f_i − K_ib(α_F) u_b).
# α ≠ α_F only arises from `scaled_floor_stiffness`, which requires a decoupled floor.

"""
    floor_node_dof(fc::FloorCondensation, node::Node, axis::Integer) -> Int

Position of the translation of floor `node` (any node, retained or interior) along
in-plane axis `axis` (1 → `fc.e1`, 2 → `fc.e2`) in a full-floor vector of length
`2·length(fc.nodes)`. Throws `ArgumentError` if `node` is not a floor node.
"""
function floor_node_dof(fc::FloorCondensation, node::Node, axis::Integer)
    axis in (1, 2) || throw(ArgumentError("floor_node_dof: axis must be 1 or 2; got $axis."))
    j = findfirst(n -> n === node, fc.nodes)
    j === nothing && throw(ArgumentError("floor_node_dof: node is not a node of this floor."))
    return 2j - 2 + axis
end

function _check_full_floor_vector(fc::FloorCondensation, f::AbstractVector, who::String)
    n = 2 * length(fc.nodes)
    length(f) == n || throw(ArgumentError(
        "$who: the load vector has length $(length(f)); a full-floor vector has length " *
        "2·(number of floor nodes) = $n (see `floor_node_dof`)."))
    all(isfinite, f) || throw(ArgumentError("$who: the load vector has non-finite entries."))
    return nothing
end

"""
    condense_floor_load(fc::FloorCondensation, f::AbstractVector) -> Vector{Float64}

Equivalent retained-node load for in-plane nodal loads `f` [N] on the whole floor
(full-floor vector, see [`floor_node_dof`](@ref)):

    f_b* = f_b − K_bi K_ii⁻¹ f_i

so that `fc.S * u_b = f_b*` is exact when loads also act on interior nodes (e.g. a
distributed diaphragm force lumped to the mesh). Rows follow `fc.dofs`.
"""
function condense_floor_load(fc::FloorCondensation, f::AbstractVector)
    _check_floor_edits(fc, "condense_floor_load")
    _check_full_floor_vector(fc, f, "condense_floor_load")
    fb = Vector{Float64}(f[fc.bdofs])
    if fc.F !== nothing
        fi = Vector{Float64}(f[fc.idofs])
        fb .-= transpose(fc.K_ib) * (fc.F \ fi)
    end
    return fb
end

"""
    recover_floor_displacements(fc::FloorCondensation, u_b::AbstractVector;
                                loads = nothing) -> Vector{Float64}

In-plane displacements [m] of every floor node from the retained-node displacements
`u_b` (rows as `fc.dofs`, e.g. from a lateral solve using `fc.S`):

    u_i = K_ii⁻¹ (f_i − K_ib u_b)

`loads`, if given, is the full-floor in-plane load vector [N] the retained solve used
(through [`condense_floor_load`](@ref)); only its interior entries enter here.
`fc` must be the condensation whose `S` the retained solve used: for the scaled
shortcut, pass the `FloorCondensation` returned by the second form of
[`scaled_floor_stiffness`](@ref), not the factor-1 one (the interior loads act on the
stiffness at `fc.factor`). Returns
a full-floor vector (see [`floor_node_dof`](@ref)) with `u_b` copied into the retained
positions. Uses the factorization kept from condensation: one back-substitution, no
re-assembly.
"""
function recover_floor_displacements(fc::FloorCondensation, u_b::AbstractVector;
                                     loads::Union{Nothing, AbstractVector} = nothing)
    _check_floor_edits(fc, "recover_floor_displacements")
    nb2 = 2 * length(fc.retained)
    length(u_b) == nb2 || throw(ArgumentError(
        "recover_floor_displacements: u_b has length $(length(u_b)); expected " *
        "2·(number of retained nodes) = $nb2 (rows as `fc.dofs`)."))
    all(isfinite, u_b) || throw(ArgumentError(
        "recover_floor_displacements: u_b has non-finite entries."))
    loads === nothing || _check_full_floor_vector(fc, loads, "recover_floor_displacements")

    u = zeros(2 * length(fc.nodes))
    u[fc.bdofs] .= u_b
    fc.F === nothing && return u
    rhs = -(fc.K_ib * Vector{Float64}(u_b))
    if loads !== nothing
        rhs .+= (fc.F_factor / fc.factor) .* Vector{Float64}(loads[fc.idofs])
    end
    u[fc.idofs] .= fc.F \ rhs
    return u
end

"""
    floor_dof_index(fc::FloorCondensation, node::Node, axis::Integer) -> Int

Row/column of `fc.S` for the translation of retained `node` along in-plane axis
`axis` (1 → `fc.e1`, 2 → `fc.e2`). Throws `ArgumentError` if `node` is not retained.
"""
function floor_dof_index(fc::FloorCondensation, node::Node, axis::Integer)
    axis in (1, 2) || throw(ArgumentError("floor_dof_index: axis must be 1 or 2; got $axis."))
    k = findfirst(n -> n === node, fc.retained)
    k === nothing && throw(ArgumentError("floor_dof_index: node is not a retained node of this floor."))
    return 2k - 2 + axis
end
