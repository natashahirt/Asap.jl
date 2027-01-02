#=
Rigid Link Element for Asap.jl
==============================

`RigidLink` is a two-node kinematic-offset primitive: it ties a *slave* node
(`nodeB`) to a *master* node (`nodeA`) through a rigid body so that the slave
follows the master's motion exactly (up to selectively released DOFs). It is
NOT a stiffness-bearing element — it contributes no `K`. Instead it is resolved
during the solve by *master/slave DOF reduction*: the constrained slave DOFs are
algebraically substituted out of the global system before the solve, and their
displacements are recovered by back-substitution afterwards.

Kinematics (small-rotation rigid-body transformation):
    u_B = u_A + θ_A × r_AB
    θ_B = θ_A
with r_AB = position_B − position_A (the offset from master to slave).

Why reduction (not penalty springs or Lagrange multipliers):
- A stiff penalty spring introduces a large stiffness ratio that ill-conditions
  the global matrix; the answer depends on an arbitrary penalty value.
- Lagrange multipliers enlarge the system and make it indefinite (no longer SPD),
  losing the fast Cholesky path.
- Master/slave reduction is exact, keeps the reduced system SPD, and shrinks it.
  See Bathe, "Finite Element Procedures" §4.4 (constraint / rigid-link handling)
  and Cook et al., "Concepts and Applications of Finite Element Analysis" §6.3.

Applications: rigid diaphragm master nodes, eccentric brace/gusset working
points, composite-slab kinematic coupling, coupled-wall link beams, and hinged
connections at offsets (via the per-DOF release vector).
=#

using LinearAlgebra: I, Symmetric
using SparseArrays: sparse, SparseMatrixCSC

"""
    rigid_link_transformation(nodeA, nodeB) -> Matrix{Float64}

Return the 6×6 rigid-body transformation `T` mapping the master node's DOFs to
the slave node's DOFs in the global coordinate system: `[u_B; θ_B] = T [u_A; θ_A]`.

Derived from the standard 6×6 rigid-offset (Te) matrix used in FE textbooks
(Bathe §4.4; Cook §6.3) and mirrors `eccentricity_transformation!` in `K.jl`.

Small-rotation rigid-body transformation:  u_B = u_A + θ_A × r_AB,  θ_B = θ_A,
with r_AB = (rx, ry, rz) = position_B − position_A. Expanding θ_A × r_AB:
    u_Bx = u_Ax + θ_Ay·rz − θ_Az·ry
    u_By = u_Ay + θ_Az·rx − θ_Ax·rz
    u_Bz = u_Az + θ_Ax·ry − θ_Ay·rx
"""
function rigid_link_transformation(nodeA::Node, nodeB::Node)
    rx = nodeB.position[1] - nodeA.position[1]
    ry = nodeB.position[2] - nodeA.position[2]
    rz = nodeB.position[3] - nodeA.position[3]

    T = Matrix{Float64}(I, 6, 6)
    # Translation ← master rotation coupling (θ_A × r_AB); rotation rows are identity.
    T[1, 5] = rz;   T[1, 6] = -ry
    T[2, 4] = -rz;  T[2, 6] = rx
    T[3, 4] = ry;   T[3, 5] = -rx
    return T
end

"""
    _check_link_nodes(model, links)

Every link's master and slave are nodes of `model` (the same objects): a link reads its
nodes' `globalID`, which only `process!` of the model holding the node sets, so a node of
another model, or one never processed, would tie arbitrary DOFs. `process!` numbers the
nodes (`make_ids!`: `model.nodes[i].nodeID = i`), so membership is
`model.nodes[node.nodeID] === node`: O(1), allocation-free. Throws `ArgumentError`
naming the link.
"""
function _check_link_nodes(model::Model, links::AbstractVector{RigidLink})
    nodes = model.nodes
    for (k, l) in enumerate(links)
        for (node, role) in ((l.nodeA, "master (nodeA)"), (l.nodeB, "slave (nodeB)"))
            i = node.nodeID
            (1 <= i <= length(nodes) && nodes[i] === node) || throw(ArgumentError(
                "RigidLink $k (id :$(l.id)): its $role is not a node of this model " *
                "(a node of another model, or one never processed). Link nodes must be " *
                "in model.nodes; process!(model) after adding them."))
        end
    end
    return nothing
end

"""
    diaphragm_links(model, master, nodes) -> Vector{RigidLink}

The rigid in-plane diaphragm of a floor (proposal 0096 D471): one [`RigidLink`](@ref) from
`master` to each of `nodes`, tying u_x, u_y and θ_z, the release
`(false, false, true, true, true, false)`, so each slave moves with the master as a rigid
body in the global x–y plane and keeps its own u_z, θ_x and θ_y. The master's θ_x and θ_y
must be supports: a link ties u_x and u_y to the master's whole rotation (u_B = u_A + θ_A × r),
so with them free a slave off the master's elevation would follow the master's tilt and the
floor would not be planar. Put the links in `model.links` (proposal 0061: the model owns
its links) and `process!` or `update!` the model, which validates them.

Throws `ArgumentError` when `master` is not a node of `model` or its θ_x or θ_y is free.
"""
function diaphragm_links(model::Model, master::Node, nodes::AbstractVector{Node})
    i = master.nodeID
    (1 <= i <= length(model.nodes) && model.nodes[i] === master) || throw(ArgumentError(
        "diaphragm_links: the master (node :$(master.id)) is not a node of this model; " *
        "add it to model.nodes and process!(model) first."))
    (master.dof[4] || master.dof[5]) && throw(ArgumentError(
        "diaphragm_links: the master (node $i) has θ_x or θ_y free; a planar diaphragm needs " *
        "them held (dof = [true, true, false, false, false, true] for a floor master), or the " *
        "slaves off its elevation follow its tilt."))
    return [RigidLink(master, nd; release = (false, false, true, true, true, false), id = :diaphragm)
            for nd in nodes]
end

"""
    _build_link_reduction(model) -> Union{Nothing, _LinkReduction}

The model's rigid-link reduction `model._T` (proposal 0061 §2.1–§2.3), from
`model.links`, the DOF numbering and the supports: `nothing` when no link ties a DOF
(every reader then takes its unlinked branch). Run by `process!` and by every `update!`
except `loads_only`, after the DOF numbering.

`G` (`nDOFs × nDOFs`) maps the retained displacements into the full DOF space,
`u = G u`: the identity on retained DOFs; each tied slave DOF's row holds the
master-DOF combination of `rigid_link_transformation`, so `u_slave = T u_master` holds
exactly (Bathe §4.4; Cook §6.3). Zero offsets are not stored.

Validation (§2.3), each an `ArgumentError` naming the link (its index in `model.links`
and id): a node that is not a node of the model (`_check_link_nodes`); a tied slave DOF
that is a support (release that DOF in the link, or remove the support: Q4, approved 16
Dec 2026; it was a warning that dropped the tie); a slave DOF tied by two links; a chained
link (a master DOF, with a nonzero coefficient, that is itself a tied slave); an in-plane
released footprint link (`_FOOTPRINT_IN_PLANE`, `footprint_links(…; release = :in_plane)`)
whose column node and slave do not both have u_x, u_y and θ_z tied to one master by other
links (`_check_in_plane_footprints`): without that diaphragm the shells' membrane and drilling
stiffness hold the footprint in-plane and it is silently flexible (0120 D-0120-2).
"""
function _build_link_reduction(model::Model)
    links = model.links
    isempty(links) && return nothing
    _check_link_nodes(model, links)
    n = model.nDOFs
    tie = zeros(Int, n)                  # tie[d]: the link tying slave DOF d (0: retained)
    comp = zeros(Int, n)                 # comp[d]: the slave component (1–6) d is
    ntied = 0
    for (k, l) in enumerate(links)
        gB = l.nodeB.globalID
        for i in 1:6
            l.release[i] && continue     # released: the slave DOF stays independent
            d = gB[i]
            model._DOFs[d] || _throw_link(links, k, "its slave's $(_DOF_NAMES[i]) (global " *
                "DOF $d) is a support. A tied slave DOF cannot be a support: release that " *
                "DOF in the link (release[$i] = true) or remove the support")
            tie[d] == 0 || _throw_link(links, k, "its slave's $(_DOF_NAMES[i]) (global DOF " *
                "$d) is already tied by RigidLink $(tie[d]) (id :$(links[tie[d]].id)); a " *
                "slave DOF is tied by one link (release it in one of them)")
            tie[d] = k
            comp[d] = i
            ntied += 1
        end
    end
    _check_in_plane_footprints(links, tie)
    ntied == 0 && return nothing
    # COO in row order: identity on retained rows, the master combination on tied rows.
    Is = Vector{Int}(undef, 0); Js = Vector{Int}(undef, 0); Vs = Vector{Float64}(undef, 0)
    sizehint!(Is, n + 2ntied); sizehint!(Js, n + 2ntied); sizehint!(Vs, n + 2ntied)
    dependent = Vector{Int}(undef, 0)
    sizehint!(dependent, ntied)
    Tk, kT = Matrix{Float64}(I, 6, 6), 0     # the transformation of link kT (a slave's DOFs are consecutive)
    for d in 1:n
        k = tie[d]
        if k == 0
            push!(Is, d); push!(Js, d); push!(Vs, 1.0)
            continue
        end
        push!(dependent, d)
        l = links[k]
        i = comp[d]
        k == kT || (Tk = rigid_link_transformation(l.nodeA, l.nodeB); kT = k)
        gA = l.nodeA.globalID
        for j in 1:6
            c = Tk[i, j]
            c == 0.0 && continue
            m = gA[j]
            tie[m] == 0 || _throw_link(links, k, "its master's $(_DOF_NAMES[j]) (global " *
                "DOF $m) is a slave DOF tied by RigidLink $(tie[m]) (id " *
                ":$(links[tie[m]].id)); chained links are not supported")
            push!(Is, d); push!(Js, m); push!(Vs, c)
        end
    end
    return _LinkReduction(sparse(Is, Js, Vs, n, n), dependent)
end

"The release of an in-plane released footprint link (`footprint_links(…; release = :in_plane)`): u_z, θ_x, θ_y tied."
const _FOOTPRINT_IN_PLANE = (true, true, false, false, false, true)

"""
    _check_in_plane_footprints(links, tie)

Every link with release `_FOOTPRINT_IN_PLANE` ties only its slave's out-of-plane block, so the
footprint is rigid in-plane only if another link (a diaphragm, `diaphragm_links`) ties u_x,
u_y and θ_z of its column node (the master) and of its slave, all to one master node. Throws
`ArgumentError` naming the link, its column and the first DOF that is not so tied. `tie[d]` is
the link tying DOF d (0: none), from `_build_link_reduction`.
"""
function _check_in_plane_footprints(links::AbstractVector{RigidLink}, tie::Vector{Int})
    for (k, l) in enumerate(links)
        l.release == _FOOTPRINT_IN_PLANE || continue
        owner = nothing
        for (node, role) in ((l.nodeA, "column node (master)"), (l.nodeB, "slave")), i in (1, 2, 6)
            d = node.globalID[i]
            t = tie[d]
            m = t == 0 ? nothing : links[t].nodeA
            owner === nothing && (owner = m)
            (m !== nothing && m === owner) || _throw_link(links, k, "it is an in-plane released footprint " *
                "link (footprint_links release = :in_plane, column at $(l.nodeA.position) m), but its " *
                "$role's $(_DOF_NAMES[i]) (global DOF $d) is " *
                (m === nothing ? "not tied by any link" : "tied to a different master ($(m.position) m)") *
                ". It needs a diaphragm: a link tying u_x, u_y and θ_z of the column node and of every " *
                "footprint node to one master (diaphragm_links)")
        end
    end
    return nothing
end

@noinline _throw_link(links, k::Int, what::String) = throw(ArgumentError(
    "RigidLink $k (id :$(links[k].id)): $what."))

"""
    _eigen_reduction(model) -> (G, dofs)

The reduction the eigen analyses solve on (proposal 0061 §3.1): `dofs`, the free DOFs that
are not tied slaves, and `G`, the model's link map (`nothing` without links), so a reduced
matrix is `(Gᵀ A G)[dofs, dofs]` (`_reduce_pencil`) and a reduced vector `x_r` expands to
`G x` with `x[dofs] = x_r` (`_expand`). Exact: the columns of `T = G[:, dofs]` span the null
space of the link constraints (§3.2), and `φᵀMφ = φ_rᵀM_rφ_r`.
"""
const _EigenReduction = NamedTuple{(:G, :dofs), Tuple{Union{Nothing, SparseMatrixCSC{Float64, Int}}, Vector{Int}}}
_eigen_reduction(model::Model) = model._T === nothing ? _EigenReduction((nothing, model._freeDOFs)) :
    _EigenReduction((model._T.G, setdiff(model._freeDOFs, model._T.dependent)))

"""`(Gᵀ A G)[dofs, dofs]` of a reduction `red` (`_eigen_reduction`, or a factor); `A[dofs, dofs]`
without links."""
function _reduce_pencil(red, A::AbstractMatrix)
    G = red.G                    # a local, so the branch narrows it (JET)
    return G === nothing ? A[red.dofs, red.dofs] : (transpose(G) * A * G)[red.dofs, red.dofs]
end

"""
    _link_kg(model, c) -> Union{Nothing, SparseMatrixCSC{Float64, Int}}

The links' own geometric stiffness (proposal 0061 §3.2, "the limit of the claim"; Q2, user
decisions 21 Dec 2026, register A-765). The linear constraint `u_B = u_A + θ_A × r` omits the
second-order part of a rigid offset, `u_B = u_A + (R(θ_A) − I) r`. With the link force f at
the slave the term of the constrained energy is `f·(R(θ_A) − I) r`; of its Hessian in θ_A,
½(f rᵀ + r fᵀ) − (f·r) I, Asap keeps the part of the axial component `(f·r̂) r̂`,

    H = −(f·r) (I − r̂ r̂ᵀ),     r = x_B − x_A,

on the master's three rotations: the term a very stiff frame member on the same offset gives
(its ΔK_e(N) with N = −f·r̂), so a link and a stiff member agree. The part of f across r is
left out because Asap's frame K_G is N-only and has no matching end-moment term (user, D1:
the full Hessian buckles 11.6 % above the stiff-member model on the D7 frame).
H is added to `TᵀK_G T` wherever K_G comes from a solved state (load-driven buckling, P-Δ,
`assemble_geometric_stiffness(model; state)`), not in the prescribed-stress σ form. f is `c`
at the slave's tied translations, `c = K u − F` (§4 notation: the forces the links apply,
the full residual at the tied slave rows), and zero on a released one. Checked against the
stiff-member frame (test_link_stability.jl). `nothing` when no link ties a DOF.
"""
function _link_kg(model::Model, c::AbstractVector{Float64})
    model._T === nothing && return nothing
    Is = Int[]; Js = Int[]; Vs = Float64[]
    for l in model.links
        f, r = _link_fr(l, c)
        _push_link_kg!(Is, Js, Vs, l, f, r)
    end
    return sparse(Is, Js, Vs, model.nDOFs, model.nDOFs)
end

"""Append link `l`'s H = −(f·r)(I − r̂r̂ᵀ) at its master's rotations to the triplets (f, r
from [`_link_fr`](@ref)); nothing for a zero-length link (H = 0: f·r = 0, r̂ undefined)."""
function _push_link_kg!(Is::Vector{Int}, Js::Vector{Int}, Vs::Vector{Float64}, l::RigidLink,
                        f::NTuple{3, Float64}, r::NTuple{3, Float64})
    gA = l.nodeA.globalID
    fr, ρ = _dot3(f, r), _dot3(r, r)
    ρ == 0 && return nothing
    for b in 1:3, a in 1:3
        v = -fr * ((a == b ? 1.0 : 0.0) - r[a] * r[b] / ρ)
        v == 0 || (push!(Is, gA[3 + a]); push!(Js, gA[3 + b]); push!(Vs, v))
    end
    return nothing
end

"""
    _link_kg_state(model, u, c, Jn) -> (Hu, Jn′)

The links' own term in a P-Δ state u ([`_link_kg`](@ref), 0061 Q2, A-765): `Hu = H(c)u`
(over all DOFs, nonzero at the masters' rotations) and the Jacobian `Jn′ = Jn + H(c) +
∂(H(c)u)/∂c · Jn`, with `c` the residual without the term (`c = (S + K_G)u − F`; its link
forces at the tied slave rows) and `Jn` its Jacobian ∂c/∂u. Per link, with θ the master's
rotations and P = I − r̂r̂ᵀ, Hθ = −(f·r) Pθ, so ∂(Hθ)/∂f = −(Pθ) rᵀ on the tied components.
"""
function _link_kg_state(model::Model, u::AbstractVector{Float64}, c::AbstractVector{Float64},
                        Jn::SparseMatrixCSC{Float64, Int})
    n = model.nDOFs
    Hu = zeros(n)
    Is = Int[]; Js = Int[]; Vs = Float64[]               # H
    Im = Int[]; Jm = Int[]; Vm = Float64[]               # ∂(Hu)/∂c
    for l in model.links
        f, r = _link_fr(l, c)
        _dot3(r, r) == 0 && continue                       # a zero-length link: H = 0
        _push_link_kg!(Is, Js, Vs, l, f, r)
        gA, gB = l.nodeA.globalID, l.nodeB.globalID
        Pθ = _link_Pθ(r, ntuple(a -> u[gA[3 + a]], 3))
        fr = _dot3(f, r)
        for a in 1:3
            Hu[gA[3 + a]] -= fr * Pθ[a]
            for i in 1:3
                l.release[i] && continue
                v = -Pθ[a] * r[i]
                v == 0 || (push!(Im, gA[3 + a]); push!(Jm, gB[i]); push!(Vm, v))
            end
        end
    end
    return Hu, Jn + sparse(Is, Js, Vs, n, n) + sparse(Im, Jm, Vm, n, n) * Jn
end

"""(I − r̂r̂ᵀ) θ."""
@inline function _link_Pθ(r::NTuple{3, Float64}, θ::NTuple{3, Float64})
    k = _dot3(r, θ) / _dot3(r, r)
    return ntuple(a -> θ[a] - k * r[a], 3)
end

"""Add the links' own term to a P-Δ right-hand side `rhs = −∂_p c` at fixed u (0061 Q2,
A-765): `−∂_p(H(c)θ) = −(∂(Hθ)/∂f ∂_p f + ∂(Hθ)/∂r dr)` at each master's rotations, with
`∂_p f = −rhs` at the tied slave rows (so `rhs` must be complete there), `c` the state's
residual and `dr` the seed's move of the slave less its master's (`idx`). A seed that moves
a zero-length link's slave off its master is refused: H(r) = −(f·r)(I − r̂r̂ᵀ) is not
differentiable at r = 0 (its change along d, −(f·d)(I − d̂d̂ᵀ), is not linear in d). With Hθ =
−(f·r)Pθ, ρ = r·r: ∂(Hθ)/∂f = −(Pθ) rᵀ, ∂(Hθ)/∂r = −(Pθ) fᵀ + (f·r)((r·θ)/ρ I + r θᵀ/ρ −
2(r·θ) r rᵀ/ρ²)."""
function _link_kg_rhs!(rhs::AbstractVector{Float64}, model::Model, c::AbstractVector{Float64},
                       u::AbstractVector{Float64}, idx::_SeedIndex)
    for (k, l) in enumerate(model.links)
        f, r = _link_fr(l, c)
        dr = _link_dr(model, k, l, idx)
        _dot3(r, r) == 0 && continue                       # H = 0, and dr = 0 (_link_dr)
        gA, gB = l.nodeA.globalID, l.nodeB.globalID
        θ = ntuple(a -> u[gA[3 + a]], 3)
        Pθ = _link_Pθ(r, θ)
        fr, rθ, ρ = _dot3(f, r), _dot3(r, θ), _dot3(r, r)
        for a in 1:3, i in 1:3
            Mai = l.release[i] ? 0.0 : -Pθ[a] * r[i]
            Dai = -Pθ[a] * f[i] + fr * ((a == i ? rθ / ρ : 0.0) + r[a] * θ[i] / ρ - 2 * rθ * r[a] * r[i] / ρ^2)
            rhs[gA[3 + a]] += Mai * rhs[gB[i]] - Dai * dr[i]
        end
    end
    return rhs
end

"""The seed's move of link `l`'s slave less its master's (link `k` of `model`); refuses a
nonzero move of a zero-length link (its own geometric stiffness has no derivative there,
register A-771)."""
function _link_dr(model::Model, k::Int, l::RigidLink, idx::_SeedIndex)
    sB, sA = _seed_of(idx, l.nodeB), _seed_of(idx, l.nodeA)
    dr = ntuple(i -> sB[i] - sA[i], 3)
    (dr == (0.0, 0.0, 0.0) || l.nodeB.position != l.nodeA.position) || throw(ArgumentError(
        "a seed moves the slave of RigidLink $k (zero length: its nodes coincide) off its " *
        "master: the link's own geometric stiffness −(f·r)(I − r̂r̂ᵀ) is not differentiable at " *
        "r = 0, so the buckling and P-Δ derivatives are not defined there (register A-771). " *
        "Seed both nodes together, or give the link a length."))
    return dr
end

"""The link force f of link `l` at its slave from `c` (`c = K u − F`, zero on a released
translation) and its offset `r = x_B − x_A`."""
@inline function _link_fr(l::RigidLink, c::AbstractVector{<:Real})
    gB = l.nodeB.globalID
    f = ntuple(i -> l.release[i] ? zero(eltype(c)) : c[gB[i]], 3)
    r = ntuple(i -> l.nodeB.position[i] - l.nodeA.position[i], 3)
    return f, r
end

"""
    condense_floor(model, retained; factor = 1.0, cache = nothing,
                   planar_rtol = FLOOR_PLANAR_RTOL, pivot_rtol = PIVOT_RTOL)
        -> FloorCondensation

Condense the in-plane (membrane) stiffness of the floor `model.shell_elements` onto its
`retained` nodes by static condensation (Schur complement, see the header of
`floor_condensation.jl`):

    S = K_bb − K_bi K_ii⁻¹ K_ib

`model.shell_elements` are the floor's `ShellTri3` elements (nodes shared by object
identity); `retained` are the boundary nodes. Only the two in-plane translations per node
are included (see [`FloorCondensation`](@ref) for the DOF map); bending and out-of-plane DOFs
are not condensed. Geometry is read from node positions; without links a model never
`process!`ed can be condensed until its first edit, after which it must be `process!`ed
(the refusal says so; `update!` refuses a model never processed).

**Rigid links** (proposal 0061 §3.3, register A-480). A link of `model.links` whose slave is
a floor node ties the slave's in-plane translations to its master: the condensation runs on
the reduced coordinates `q = T z` of `_floor_link_map`, `S = Zᵀ(TᵀK T)Z` on the retained z,
exact under the link constraint (the same Ritz projection onto its null space as §3.2). A
retained master gets its rotation about the floor normal as a third row (`dofs` axis 3), and
about `e1`, `e2` (axes 4, 5) when it lies off the floor plane; a master need not be a floor
node, and need not be retained (it is then condensed with the interior). A tied slave
cannot be retained (it has no in-plane DOF of its own: retain the master). The model must
be `process!`ed with its links (their validation, §2.3, runs there). Links whose slave is
not a floor node do not touch the floor's in-plane stiffness.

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

Throws `ArgumentError` if: the model has no shells, an element is degenerate, the floor is
not planar (`planar_rtol`), `retained` is empty, repeats a node, or names a node that is
neither a floor node nor a master of a link tied to the floor, a retained node is a tied
slave, `factor` is not finite and positive, the model has links and is not processed or
was edited since (at the value level or above), a link on a tilted floor ties some but not
all translations on an in-plane axis, or the interior block `K_ii` is singular (a part of
the floor not held by at least two retained nodes, or any other in-plane mechanism; the
message names the offending node).
"""
condense_floor(model::Model, retained::AbstractVector{<:Node}; factor::Real = 1.0,
               planar_rtol::Real = FLOOR_PLANAR_RTOL, pivot_rtol::Real = PIVOT_RTOL) =
    _condense_floor(model, retained; factor, cache = nothing, planar_rtol, pivot_rtol)

"""[`condense_floor`](@ref) with an internal `cache`, a [`FloorCondensationCache`](@ref),
which reuses a previous condensation of a floor with identical content (see its docstring
for what the key covers; with links, the link map is part of the key). Not public (0067
§7 item 2: the cache has no named consumer)."""
function _condense_floor(model::Model, retained::AbstractVector{<:Node};
                         factor::Real, cache::Union{Nothing, FloorCondensationCache},
                         planar_rtol::Real, pivot_rtol::Real)
    isempty(model.links) || model._processed || throw(ArgumentError(
        "condense_floor: the model has rigid links and is not processed; process!(model) " *
        "first (it validates the links, proposal 0061 §2.3)."))
    # Break-it B2: edited and never processed, the covering call is process! (update! refuses it)
    model._processed || all(iszero, _pending(model._log)) || throw(ArgumentError(
        "condense_floor: the model was edited and never processed; call process!(model), " *
        "then condense again."))
    return _condense_floor(model.shell_elements, retained, model.links, model._log;
                           factor, cache, planar_rtol, pivot_rtol)
end

"""Degrees of freedom that belong to a shell node and to no frame element."""
function _shell_only_dofs(frames::AbstractVector{F}, shells::AbstractVector{Sh}) where {F, Sh}
    frame_ids = Set{UInt}()
    for el in frames
        push!(frame_ids, objectid(el.nodeStart), objectid(el.nodeEnd))
    end
    dofs = Int[]
    seen = Set{UInt}()
    for el in shells
        for nd in el.nodes
            id = objectid(nd)
            (id in frame_ids || id in seen) && continue
            push!(seen, id)
            append!(dofs, nd.globalID)
        end
    end
    return dofs
end

# ==============================================================================
# Axis 3a — exact static (Guyan/Schur) condensation of the lateral solve
# ==============================================================================
#
# The lateral second-order sweep re-solves the rigid-link reduced system
# `Krr = (Gᵀ (S + K_G) G)[retained_free, retained_free]` once per gravity key,
# where the story geometric stiffness `K_G` (Wilson & Habibullah 1987) is placed
# ONLY on the rigid-diaphragm master DOFs (`u_x`, `u_y`, `θ_z` per floor). Within
# a stage `S` is fixed and only the small master block of `Krr` changes across
# keys. Static condensation exploits this exactly.
#
# Partition `retained_free` into master DOFs `M` (the ones `K_G` touches and
# drift reads) and internal DOFs `I` (everything else — frame rotations, vertical
# translations, non-slaved wall-mesh DOFs, the large block):
#
#     Krr0 = (Gᵀ S G)[retained_free, retained_free] = [ K_MM  K_MI ]
#                                                      [ K_IM  K_II ]
#
# `K_G` adds terms only to the `M×M` block (the masters map through `G` as the
# identity, since a master is retained and is never a tied slave). Exact block
# Gaussian elimination of the internal DOFs (Bathe, "Finite Element Procedures"
# §4.4; Guyan 1965 with load condensation — exact for linear statics, nothing is
# dropped) gives, for each gravity key,
#
#     S_MM = K_MM − K_MI K_II⁻¹ K_IM                 (Schur complement, |M|×|M|)
#     g_M  = f_M  − K_MI K_II⁻¹ f_I                  (condensed load, per case)
#     (S_MM + K_G) u_M = g_M                         (tiny |M|×|M| solve per key)
#     u_I  = K_II⁻¹ f_I − K_II⁻¹ K_IM u_M            (internal recovery)
#
# `K_II` (the large block) is factored ONCE per section state and reused across
# every gravity key and load case, as a `StiffnessFactor` from
# `_factor_stiffness(model; exclude_shells, hold = masters)` (docs/solve_plan.md
# §2.5; Q8; register L-7); `S_MM` and the per-case `K_II⁻¹ f_I` are also
# computed once. The per-key work is then a dense `|M|×|M|` solve plus one
# back-substitution for recovery — independent of the full system size. The
# recovered `u = G·[u_M; u_I]` equals the uncondensed `solve` result to rounding,
# so drift, P-Δ, and member-force recovery are unchanged.

"""
    RigidLinkCondensation

Precomputed exact static condensation of the rigid-link reduced lateral system
onto a set of master DOFs (the rigid-diaphragm `u_x, u_y, θ_z` per floor). Built
once for a fixed stiffness `S`, the model's links, and `exclude_shells` choice by
[`build_condensation`](@ref); reused across a gravity-key / load-case sweep by
[`solve_condensed`](@ref).

Holds the factored internal block `K_II` (a [`StiffnessFactor`](@ref) whose `hold` is
the masters, so its solve DOFs are the internal DOFs in `ipos` order), the Schur
complement `S_MM`, the master–internal coupling `K_MI`, and the index bookkeeping that
maps the master and internal partitions back into `retained_free` and the full DOF
space. [`solve_condensed`](@ref) checks `fact_II` against the model (`_check_factor_use`),
so a condensation is used only at the stiffness state it was built from.

Legacy lateral path (register L-7; deleted with legacy only after the re-check at M3,
docs/solve_plan.md Q8). See the module-level derivation above (Bathe §4.4; Guyan 1965).
"""
struct RigidLinkCondensation
    "The model's link reduction at build (`model._T.G`); `nothing` when nothing is tied."
    G::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    retained_free::Vector{Int}
    "Full-space DOF indices of the condensation masters, in `retained_free` order."
    masters_full::Vector{Int}
    "Positions of the master DOFs within `retained_free`."
    mpos::Vector{Int}
    "Positions of the internal DOFs within `retained_free`."
    ipos::Vector{Int}
    "Factor of the internal block `K_II` (reused across keys and cases); `hold` = the masters."
    fact_II::StiffnessFactor
    "Schur complement `S_MM = K_MM − K_MI K_II⁻¹ K_IM` (dense, |M|×|M|)."
    S_MM::Matrix{Float64}
    "Master–internal coupling block `K_MI` (|M|×|I|)."
    K_MI::SparseMatrixCSC{Float64, Int}
    nDOFs::Int
    "The model's stiffness generation at build: `S_MM` and `K_MI` are of that stiffness."
    generation::Int
    "The model's edit-log counts at build (proposal 0060 §2.8); levels 2–5 are compared at use."
    edits::NTuple{5, Int}
end

"""
    build_condensation(model, master_dofs; exclude_shells = false, factor = nothing)
        -> RigidLinkCondensation

Condense the rigid-link reduced elastic stiffness of `model` (its links, `model.links`,
proposal 0061) onto `master_dofs` (full-space DOF indices), factoring the internal block
once for reuse across a lateral sweep.

`master_dofs` must be free retained DOFs (not tied slaves, not supports, not
shell-only DOFs held by `exclude_shells`) — typically the `u_x, u_y, θ_z` DOFs
of each rigid-diaphragm master, i.e. exactly the DOFs the story geometric
stiffness `K_G` writes to. `exclude_shells` mirrors [`solve`](@ref): the shell
stiffness is dropped and shell-only DOFs are held, so the frame-only reduced
system is condensed instead. The resulting object is passed to
[`solve_condensed`](@ref) with each gravity key's `K_G` and load cases.

The retained block `(Gᵀ S G)[retained_free, retained_free]` is the one
[`factor_stiffness`](@ref) builds (`_solve_stiffness`, register S-7: one reduction, not
two), and `K_II` is factored by `_factor_stiffness(model; exclude_shells, hold =
masters)` (the one Cholesky factorisation). `factor`, the `fact_II` of an earlier
condensation of this model, this `exclude_shells` and these masters, is reused instead:
as is at an unchanged stiffness generation (its edit snapshot checked), else refactored
in place with [`refactor!`](@ref) (`cholesky!` on the stored symbolic analysis while the
pattern holds). The caller holds it across wall-stage passes (same mesh, changed section
values); a `factor` of anything else throws `ArgumentError`.

Legacy lateral path (register L-7).
"""
function build_condensation(model::Model, master_dofs::AbstractVector{<:Integer};
                            exclude_shells::Bool = false,
                            factor::Union{Nothing, StiffnessFactor} = nothing)
    model._processed || process!(model)
    log = model._log
    _check_synced(log, _VALUES, "build_condensation")   # S and T hold the inputs (0060 §2.7)

    K, G, dofs = _solve_stiffness(model, nothing, exclude_shells, _NO_DOFS)
    retained_free = dofs === model._freeDOFs ? copy(dofs) : dofs

    # Partition retained_free into masters M and internal I, in retained_free
    # order so the master ordering is self-consistent with the K_G block lookup.
    mset = Set{Int}(master_dofs)
    rset = Set(retained_free)
    for d in mset
        d in rset || throw(ArgumentError(
            "build_condensation: master DOF $d is not a free retained DOF (it is a " *
            "tied slave, a support, or a held shell-only DOF). The condensation " *
            "masters must carry the geometric stiffness and be retained."))
    end
    mpos = [p for p in eachindex(retained_free) if retained_free[p] in mset]
    ipos = [p for p in eachindex(retained_free) if !(retained_free[p] in mset)]
    isempty(mpos) && throw(ArgumentError(
        "build_condensation: no master DOF falls in retained_free; nothing to condense onto."))
    masters_full = retained_free[mpos]

    KrrS = K.data                                  # the whole block, both triangles
    K_MM = Matrix(KrrS[mpos, mpos])
    K_MI = KrrS[mpos, ipos]
    K_IM = KrrS[ipos, mpos]

    fact_II = _condensation_factor!(model, exclude_shells, masters_full, factor)
    # W = K_II⁻¹ K_IM, an (|I|×|M|) dense matrix: |M| back-substitutions against
    # the internal factor (|M| is small — 3 DOFs per floor).
    W = solve(fact_II, Matrix(K_IM))
    S_MM = K_MM - Matrix(K_MI) * W

    return RigidLinkCondensation(G, retained_free, masters_full, mpos, ipos,
                                 fact_II, S_MM, K_MI, model.nDOFs,
                                 model._stiffness_generation::Int, _counts(log))
end

"""The internal-block factor of `build_condensation`: `factor` reused (checked, and
refactored after a stiffness change) or a fresh `_factor_stiffness(…; hold = masters)`."""
function _condensation_factor!(model::Model, exclude_shells::Bool, masters::Vector{Int},
                               factor::Union{Nothing, StiffnessFactor})
    factor === nothing && return _factor_stiffness(model; exclude_shells = exclude_shells,
                                                   hold = masters)
    factor._model === model || throw(ArgumentError(
        "build_condensation: the StiffnessFactor passed as `factor` was factored from " *
        "another model."))
    (factor._exclude_shells == exclude_shells && !factor.has_geometric &&
     factor._hold == masters) || throw(ArgumentError(
        "build_condensation: the StiffnessFactor passed as `factor` is not the internal " *
        "factor of this condensation (another exclude_shells, a geometric stiffness, or " *
        "other masters)."))
    if factor._generation == model._stiffness_generation
        _check_factor_edits(factor, model, _VALUES, "build_condensation")
        return factor
    end
    return refactor!(factor, model)
end

"""Throw `ArgumentError` naming the first DOF pair of free DOFs where `Kg` has a nonzero
entry outside the master block of `cond` (`solve_condensed` uses that block only; F-1).
Entries on a supported DOF are allowed: no displacement solve reads them (the uncondensed
solve takes the free block too), and they carry K_G's share of the reactions
(`chord_geometric_stiffness`: a column's base shear)."""
function _check_kg_masters(Kg::AbstractMatrix, cond, model::Model)
    ism = falses(cond.nDOFs)
    ism[cond.masters_full] .= true
    isfree = falses(cond.nDOFs)
    isfree[model._freeDOFs] .= true
    S = sparse(Kg)
    rows = rowvals(S); vals = nonzeros(S)
    for j in axes(S, 2), k in nzrange(S, j)
        i = rows[k]
        (ism[i] && ism[j]) || !(isfree[i] && isfree[j]) || iszero(vals[k]) || throw(ArgumentError(
            "solve_condensed: geometric_stiffness has a nonzero entry ($(vals[k])) at DOFs " *
            "($i, $j), outside the master DOFs of the condensation; only the master block is " *
            "used, so the entry would be dropped. Put every DOF K_G touches among the masters."))
    end
    return nothing
end

"""Throw unless the dense Cholesky `F` of the master system `A` succeeded with every
squared pivot at least [`PIVOT_RTOL`](@ref) of its diagonal (the sparse factor's test,
`_small_pivots`): `:indefinite` with a geometric stiffness (`_throw_buckled`), else
`:mechanism` (`_throw_mechanism`), naming the master DOF."""
function _check_master_pivots(F::Cholesky, A::Symmetric, cond, model::Model, has_geometric::Bool)
    all(isfinite, A) || throw(ArgumentError(
        "solve_condensed: the master system has a non-finite entry; a section, spring or " *
        "geometric-stiffness value is not finite."))
    bad = Int[]
    if !issuccess(F)
        push!(bad, F.info)               # unpivoted: the failing column is the master position
    else
        @inbounds for j in axes(A, 1)
            kd = A[j, j]
            (kd > 0 ? F.U[j, j]^2 / kd : 0.0) < PIVOT_RTOL && push!(bad, j)
        end
    end
    isempty(bad) && return nothing
    dofs = cond.masters_full
    has_geometric && _throw_buckled(model, dofs, bad)
    _throw_mechanism(model, dofs, bad)
end

"""
    solve_condensed(cond, model, cases; geometric_stiffness=nothing)
        -> Vector{Vector{Float64}}

Non-mutating multi-case solve on a precomputed [`RigidLinkCondensation`](@ref).

`geometric_stiffness`, when given, is the same signed `nDOFs × nDOFs` story
geometric stiffness `K_G` passed to [`solve`](@ref); only its master block is
used, and a nonzero entry outside it on free DOFs throws `ArgumentError` (register
F-1; entries on supported DOFs, the reactions' share, are allowed). The dense
master system `S_MM + K_GMM` is factored by Cholesky only: a non-positive pivot, or one
below [`PIVOT_RTOL`](@ref), throws an [`AsapAnalysisError`](@ref) of kind `:indefinite`
with K_G (the loads are at or beyond the first elastic buckling load; A-102) or
`:mechanism` without, naming the master DOF and node. Each result is a full displacement vector
(slaves included, `u = G u_retained`, in metres), identical to
`solve(model, cases; geometric_stiffness=K_G, exclude_shells=...)` up to
rounding. The internal factor and condensed loads are reused, so the only
per-key cost is the dense `|M|×|M|` master solve plus internal recovery.

Throws `ArgumentError` when `cond` is stale: the model's stiffness or DOF set changed
since `build_condensation` (`cond.generation`; `S_MM` and `K_MI` are of the old stiffness
even when `cond.fact_II` has since been refactored in place by a later
`build_condensation(…; factor = cond.fact_II)`), and when `cond.fact_II` is not usable
with `model` (`_check_factor_use`: another model, a deepcopy, or a pending edit), and
when the model was edited at the value level or above after the build (`cond.edits`;
proposal 0060 §2.8). Legacy lateral path (register L-7); API unchanged.
"""
function solve_condensed(cond::RigidLinkCondensation, model::Model,
                         cases::AbstractVector{<:AbstractVector{<:AbstractLoad}};
                         geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing)
    cond.generation == model._stiffness_generation || throw(ArgumentError(
        "solve_condensed: the condensation is stale: the model's stiffness or DOF set " *
        "changed since build_condensation (generation $(cond.generation) → " *
        "$(model._stiffness_generation)); rebuild it with build_condensation."))
    _check_factor_use(cond.fact_II, model, "solve_condensed")
    _check_snapshot(model._log, cond.edits, _VALUES, "solve_condensed", "RigidLinkCondensation",
                    "Rebuild it with build_condensation.")
    ncases = length(cases)
    nm = length(cond.mpos)

    # Master block of K_G. The masters map through G as the identity, so the
    # reduced K_G is exactly K_G restricted to the master full-space DOFs.
    if geometric_stiffness === nothing
        KgMM = zeros(nm, nm)
    else
        size(geometric_stiffness) == (cond.nDOFs, cond.nDOFs) || throw(DimensionMismatch(
            "geometric_stiffness is $(size(geometric_stiffness)); the model has " *
            "$((cond.nDOFs, cond.nDOFs))."))
        _check_kg_masters(geometric_stiffness, cond, model)
        KgMM = Matrix(geometric_stiffness[cond.masters_full, cond.masters_full])
    end
    # Tiny dense master system; factored once, reused across cases. Cholesky only (A-102,
    # as A-82 for the sparse factor): with K_II positive definite, the retained S + K_G is
    # positive definite exactly when this Schur complement is, so a failed factor or a
    # pivot below PIVOT_RTOL means the loads are at or beyond the first elastic buckling
    # load and throws `:indefinite`; without K_G it is a mechanism of the masters.
    A_MM = Symmetric(cond.S_MM + KgMM)
    factA = cholesky(A_MM; check = false)
    _check_master_pivots(factA, A_MM, cond, model, geometric_stiffness !== nothing)
    fII = cond.fact_II

    K_IM = transpose(cond.K_MI)
    results = Vector{Vector{Float64}}(undef, ncases)
    p = Vector{Float64}(undef, cond.nDOFs)
    pf = Vector{Float64}(undef, cond.nDOFs)
    buf = Vector{Float64}(undef, 12)
    for j in 1:ncases
        Fr = _basis_rhs!(p, pf, cases[j], buf, cond.G)[cond.retained_free]   # Gᵀ(P − Pf) of case j
        f_M = Fr[cond.mpos]
        f_I = Fr[cond.ipos]

        y   = solve(fII, f_I)                    # K_II⁻¹ f_I
        g_M = f_M - cond.K_MI * y                # condensed load
        u_M = factA \ g_M                        # master displacements
        u_I = y - solve(fII, K_IM * u_M)         # internal recovery

        u_ret = zeros(length(cond.retained_free))
        u_ret[cond.mpos] = u_M
        u_ret[cond.ipos] = u_I
        u_full = zeros(cond.nDOFs)
        u_full[cond.retained_free] = u_ret
        results[j] = cond.G === nothing ? u_full : Vector(cond.G * u_full)
    end
    return results
end
