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
link (a master DOF, with a nonzero coefficient, that is itself a tied slave).
"""
_build_link_reduction(model::Model) = _link_reduction(model, model.links)

function _link_reduction(model::Model, links::AbstractVector{RigidLink})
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
            model.DOFs[d] || _throw_link(links, k, "its slave's $(_DOF_NAMES[i]) (global " *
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
    ntied == 0 && return nothing
    # COO in row order: identity on retained rows, the master combination on tied rows.
    Is = Vector{Int}(undef, 0); Js = Vector{Int}(undef, 0); Vs = Vector{Float64}(undef, 0)
    sizehint!(Is, n + 2ntied); sizehint!(Js, n + 2ntied); sizehint!(Vs, n + 2ntied)
    dependent = Vector{Int}(undef, 0)
    sizehint!(dependent, ntied)
    for d in 1:n
        k = tie[d]
        if k == 0
            push!(Is, d); push!(Js, d); push!(Vs, 1.0)
            continue
        end
        push!(dependent, d)
        l = links[k]
        i = comp[d]
        A = l.nodeA.position; B = l.nodeB.position
        r = (B[1] - A[1], B[2] - A[2], B[3] - A[3])
        gA = l.nodeA.globalID
        for j in 1:6
            c = _offset_coefficient(r, i, j)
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

"""Entry `(i, j)` of `rigid_link_transformation` for the offset `r = x_B − x_A`, without
the 6×6 matrix: 1 on the diagonal, the `θ_A × r` terms in rows 1–3, columns 4–6."""
@inline function _offset_coefficient(r::NTuple{3, Float64}, i::Int, j::Int)
    i == j && return 1.0
    rx, ry, rz = r
    i == 1 && return j == 5 ? rz : j == 6 ? -ry : 0.0
    i == 2 && return j == 4 ? -rz : j == 6 ? rx : 0.0
    i == 3 && return j == 4 ? ry : j == 5 ? -rx : 0.0
    return 0.0
end

@noinline _throw_link(links, k::Int, what::String) = throw(ArgumentError(
    "RigidLink $k (id :$(links[k].id)): $what."))

"""
    _build_rigidlink_reduction(model, links) -> (G, dependent)

[`_link_reduction`](@ref) for the `links` argument paths, with `G` the identity when
nothing is tied.
"""
function _build_rigidlink_reduction(model::Model, links::AbstractVector{RigidLink})
    r = _link_reduction(model, links)
    r === nothing && return sparse(1:model.nDOFs, 1:model.nDOFs, 1.0, model.nDOFs, model.nDOFs), Int[]
    return r.G, r.dependent
end

"""Degrees of freedom that belong to a shell node and to no frame element."""
_shell_only_dofs(model::Model) = _shell_only_dofs(model.frame_elements, model.shell_elements)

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
# `_factor_stiffness(model; links, exclude_shells, hold = masters)` (docs/solve_plan.md
# §2.5; Q8; register L-7); `S_MM` and the per-case `K_II⁻¹ f_I` are also
# computed once. The per-key work is then a dense `|M|×|M|` solve plus one
# back-substitution for recovery — independent of the full system size. The
# recovered `u = G·[u_M; u_I]` equals the uncondensed `solve` result to rounding,
# so drift, P-Δ, and member-force recovery are unchanged.

"""
    RigidLinkCondensation

Precomputed exact static condensation of the rigid-link reduced lateral system
onto a set of master DOFs (the rigid-diaphragm `u_x, u_y, θ_z` per floor). Built
once for a fixed stiffness `S`, link set, and `exclude_shells` choice by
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
    G::SparseMatrixCSC{Float64, Int}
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
    build_condensation(model, links, master_dofs; exclude_shells = false, factor = nothing)
        -> RigidLinkCondensation

Condense the rigid-link reduced elastic stiffness onto `master_dofs` (full-space
DOF indices), factoring the internal block once for reuse across a lateral sweep.

`master_dofs` must be free retained DOFs (not tied slaves, not supports, not
shell-only DOFs held by `exclude_shells`) — typically the `u_x, u_y, θ_z` DOFs
of each rigid-diaphragm master, i.e. exactly the DOFs the story geometric
stiffness `K_G` writes to. `exclude_shells` mirrors [`solve`](@ref): the shell
stiffness is dropped and shell-only DOFs are held, so the frame-only reduced
system is condensed instead. The resulting object is passed to
[`solve_condensed`](@ref) with each gravity key's `K_G` and load cases.

`K_II` is factored by `_factor_stiffness(model; links, exclude_shells, hold = masters)`
(the one Cholesky factorisation). `factor`, the `fact_II` of an earlier
condensation of this model, these links (the same objects, in order), this
`exclude_shells` and these masters, is reused instead: as is at an unchanged stiffness
generation (its edit snapshot checked), else refactored in place with [`refactor!`](@ref)
(`cholesky!` on the stored symbolic analysis while the pattern holds). The caller holds
it across wall-stage passes (same mesh, changed section values); a `factor` of anything
else throws `ArgumentError`.

Legacy lateral path (register L-7).
"""
function build_condensation(model::Model, links::AbstractVector{RigidLink},
                            master_dofs::AbstractVector{<:Integer};
                            exclude_shells::Bool = false,
                            factor::Union{Nothing, StiffnessFactor} = nothing)
    model.processed || process!(model)
    log = model._log
    for l in links
        _own!(log, l)                    # an edit of a link is a model edit (0060 §2.5)
    end
    _check_synced(log, _VALUES, "build_condensation")   # S holds the inputs (0060 §2.7)

    G, dependent = _build_rigidlink_reduction(model, links)

    S = model.S
    if exclude_shells && !isempty(model.shell_elements)
        S = S - assemble_stiffness(model.shell_elements, model.nDOFs)
    end
    held = exclude_shells ? setdiff(_shell_only_dofs(model), dependent) : Int[]

    Gt = transpose(G)
    Sc = Gt * S * G
    retained_free = setdiff(model.freeDOFs, dependent, held)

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

    KrrS = Sc[retained_free, retained_free]
    K_MM = Matrix(KrrS[mpos, mpos])
    K_MI = KrrS[mpos, ipos]
    K_IM = KrrS[ipos, mpos]

    fact_II = _condensation_factor!(model, links, exclude_shells, masters_full, factor)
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
function _condensation_factor!(model::Model, links::AbstractVector{RigidLink},
                               exclude_shells::Bool, masters::Vector{Int},
                               factor::Union{Nothing, StiffnessFactor})
    factor === nothing && return _factor_stiffness(model; links = links,
                                                   exclude_shells = exclude_shells,
                                                   hold = masters)
    factor.model === model || throw(ArgumentError(
        "build_condensation: the StiffnessFactor passed as `factor` was factored from " *
        "another model."))
    _same_links(factor.links, links) || throw(ArgumentError(
        "build_condensation: the StiffnessFactor passed as `factor` was factored with " *
        "other rigid links (the same link objects, in order, are required)."))
    (factor.exclude_shells == exclude_shells && !factor.has_geometric &&
     factor.hold == masters) || throw(ArgumentError(
        "build_condensation: the StiffnessFactor passed as `factor` is not the internal " *
        "factor of this condensation (another exclude_shells, a geometric stiffness, or " *
        "other masters)."))
    if factor.generation == model._stiffness_generation
        _check_factor_edits(factor, model, _VALUES, "build_condensation")
        return factor
    end
    return refactor!(factor, model)
end

"""Throw `ArgumentError` naming the first DOF pair where `Kg` has a nonzero entry
outside the master block of `cond` (`solve_condensed` uses that block only; F-1)."""
function _check_kg_masters(Kg::AbstractMatrix, cond, model::Model)
    ism = falses(cond.nDOFs)
    ism[cond.masters_full] .= true
    S = sparse(Kg)
    rows = rowvals(S); vals = nonzeros(S)
    for j in axes(S, 2), k in nzrange(S, j)
        i = rows[k]
        (ism[i] && ism[j]) || iszero(vals[k]) || throw(ArgumentError(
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
used, and a nonzero entry outside it throws `ArgumentError` (register F-1). The dense
master system `S_MM + K_GMM` is factored by Cholesky only: a non-positive pivot, or one
below [`PIVOT_RTOL`](@ref), throws an [`AsapAnalysisError`](@ref) of kind `:indefinite`
with K_G (the loads are at or beyond the first elastic buckling load; A-102) or
`:mechanism` without, naming the master DOF and node. Each result is a full displacement vector
(slaves included, `u = G u_retained`, in metres), identical to
`solve(model, cases, links; geometric_stiffness=K_G, exclude_shells=...)` up to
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
        results[j] = Vector(cond.G * u_full)
    end
    return results
end
