# =============================================================================
# Recovery at near-rigid members (proposal 0107, register A-1083)
# =============================================================================
#
# Next to a member much stiffer than its neighbours that moves rigidly, Asap's recovery
# K_e u_e cancels and loses about ε·|K_e||u_e| (Higham 2002, §3.5). 0107: flag (§3), decide
# per cluster in Float64 (§3), re-solve the decided clusters in 256 bits (§4), route their
# end forces and reaction rows (§5.1), the recovery map's rows (§5.1) and the derivatives
# (§5.2), all from one block build (`_cluster_block`). Every other output stays Asap's, bitwise.
#
# What is bounded: a recovered output's error is at most u's own error carried into it plus
# the recovery floor (§3: a solved cluster leaves its ring's γ; a skipped one, its e_C ≤
# floor_C). The re-solve removes the cancellation, not the error u already carries, so the
# result is not bounded by 2·e_u or by the ordinary members' error (round-2 model 13912).

"""η of 0107 §3: a member with β > η is flagged."""
const _RECOVERY_ETA = 1e-9

"""Precision (bits) of the cluster solve (0107 §4.5)."""
const _RECOVERY_BITS = 256

"""c of the rigid-split bound b = c·ε·|K_e||u_d| (0107 §3), the rounding of `element.K`
against the exact K̂. Tested, not proved (0107 deviation 1): the entrywise count it was meant
to come from fails under rotation, so T-bound checks e_e ≥ the true loss on the fixtures."""
const _RECOVERY_C = 24

"""The work backstop (0107 §3): Σ c_j² over the column counts of the block's L, ≈ 10 s."""
const _RECOVERY_WORK = 4e7

# -----------------------------------------------------------------------------
# 1. Flag
# -----------------------------------------------------------------------------

"""`(F_ref, M_ref)` of 0107 §3 for the loads `p − pf` (`p` when `pf === nothing`; N, N·m); ℓ
from `_eq_model_box`."""
function _recovery_scales(model::Model, p::AbstractVector{Float64}, pf::Union{Nothing, AbstractVector{Float64}})
    fF = fM = 0.0
    @inbounds for d in eachindex(p)
        v = abs(pf === nothing ? p[d] : p[d] - pf[d])
        (d - 1) % 6 < 3 ? (fF = max(fF, v)) : (fM = max(fM, v))
    end
    ℓ = _eq_model_box(model)[2]
    Fr = max(fF, fM / ℓ)
    return Fr, Fr * ℓ
end

"""β_e of 0107 §3 from the element's fields (no dispatch on the element)."""
@inline function _member_beta(K::Matrix{Float64}, gid::Vector{Int}, u::AbstractVector{Float64},
                              Fr::Float64, Mr::Float64)
    bF = bM = 0.0
    @inbounds for i in 1:12
        s = 0.0
        for j in 1:12; s += abs(K[i, j]) * abs(u[gid[j]]); end
        (i - 1) % 6 < 3 ? (bF = max(bF, s)) : (bM = max(bM, s))
    end
    return eps(Float64) * max(bF / Fr, bM / Mr)
end

"""Whether any frame member of `model` has β > η at displacements `u` (allocation-free)."""
function _any_flagged(model::Model, u::AbstractVector{Float64}, Fr::Float64, Mr::Float64)
    for el in model.frame_elements
        _member_beta(el.K, el.globalID, u, Fr, Mr) > _RECOVERY_ETA && return true
    end
    return false
end

"""`model._recovery` if written at the current edit counts for a current first-order `u`, else
`nothing` (0107 §5.1). A `solve_pdelta!` state has none (A-1086); `add_springs!` keeps the
edit counts but marks `u` stale (`_u_generation`), and then the record is not used."""
@inline function _live_recovery(model::Model)
    rec = model._recovery
    (rec === nothing || model._u_generation <= 0 || rec.edits != _counts(model._log)) && return nothing
    return rec
end

"""Whether `u` is `model.u` and `post_process!` found no member flagged at it in the model's
current state (0107 §3): a call at that `u` then needs no β pass (it gives the same answer)."""
_known_unflagged(model::Model, u) = u === model.u &&
    model._unflagged == (model._u_generation, _counts(model._log))   # written at a generation > 0

"""What `post_process!` writes into `model._recovery` (0107 §3–§4): `nothing` unless a member
flags. `f`: the factor of `u` (`nothing`: factored here, only when a member flags)."""
function _cluster_recovery(model::Model, f::Union{Nothing, StiffnessFactor})
    isempty(model.frame_elements) && return nothing   # only frame members flag
    Fr, Mr = _recovery_scales(model, model._P, model._Pf)
    Fr > 0 || return nothing                     # no loads: u = 0, nothing can cancel
    _any_flagged(model, model.u, Fr, Mr) || return nothing
    return _cluster_recovery_flagged(model, f, Fr, Mr)
end

@noinline function _cluster_recovery_flagged(model::Model, f::Union{Nothing, StiffnessFactor},
                                             Fr::Float64, Mr::Float64)
    f === nothing && (f = factor_stiffness(model))
    F = model._P .- model._Pf
    dec = _recovery_decide(model, model.u, F, f, Fr, Mr)
    lk = _link_maps(model)
    excl = f._exclude_shells
    recs = _ClusterRecord[]
    routed = Int[]
    for c in dec
        if c.solve
            Ku, r, nU = setprecision(BigFloat, _RECOVERY_BITS) do
                _cluster_solve(model, c, lk, F, excl)
            end::Tuple{Matrix{Float64}, Vector{Float64}, Int}
            push!(recs, _ClusterRecord(c.members, c.β, c.reactions, true, c.e, c.floor, nU, Ku, r))
            append!(routed, c.members)
        else
            push!(recs, _ClusterRecord(c.members, c.β, c.reactions, false, c.e, c.floor, 0,
                                       zeros(12, 0), Float64[]))
        end
    end
    return _ClusterRecovery(sort!(routed), recs, _counts(model._log))
end

"""The clusters of the live record (0107 §3; internal): `members`, `status` (`:solved` or
`:skipped`), `e` (e_C), `floor` (floor_C; 0 for an empty ring) and `unknowns` (|U|)."""
function _recovery_clusters(model::Model)
    rec = _live_recovery(model)
    rec === nothing && return NamedTuple[]
    return [(members = copy(c.members), status = c.solved ? :solved : :skipped, e = c.e,
             floor = c.floor, unknowns = c.nU) for c in rec.clusters]
end

# -----------------------------------------------------------------------------
# 2. Decide (Float64)
# -----------------------------------------------------------------------------

"""`G` (identity without ties), `Gᵀ` and `tie` (`tie[d]`: the link tying slave DOF d, or 0)."""
function _link_maps(model::Model)
    n = model.nDOFs
    lt = model._T
    G = lt === nothing ? sparse(1.0I, n, n) : lt.G
    tie = zeros(Int, n)
    if lt !== nothing
        for (k, l) in enumerate(model.links), c in 1:6
            l.release[c] || (tie[l.nodeB.globalID[c]] = k)
        end
    end
    return (G = G, Gt = sparse(transpose(G)), tie = tie)
end

"""Root of `x` in the union–find forest `p`, halving the path."""
function _uf_root(p::Vector{Int}, x::Int)
    while p[x] != x
        p[x] = p[p[x]]
        x = p[x]
    end
    return x
end

"""The clusters of 0107 §3 (flagged members joined through shared nodes and through `G`) and
the node union–find forest `p`."""
function _member_clusters(model::Model, flagged::Vector{Int}, Gt::SparseMatrixCSC{Float64, Int})
    p = collect(1:model.nNodes)
    rv = rowvals(Gt)
    for e in flagged
        gid = model.frame_elements[e].globalID
        r0 = _uf_root(p, (gid[1] - 1) ÷ 6 + 1)
        for d in gid, k in nzrange(Gt, d)
            r = _uf_root(p, (rv[k] - 1) ÷ 6 + 1)
            r == r0 || (p[r] = r0)
        end
    end
    roots = [_uf_root(p, (model.frame_elements[e].globalID[1] - 1) ÷ 6 + 1) for e in flagged]
    return [flagged[roots .== r] for r in unique(roots)], p
end

"""The unknowns U (§4.1) and the reaction rows (§4.3) of `members`, ascending."""
function _cluster_dofs(model::Model, members::Vector{Int}, Gt::SparseMatrixCSC{Float64, Int},
                       tie::Vector{Int})
    free = model._DOFs
    rv = rowvals(Gt)
    U = Int[]; reac = Int[]
    for e in members, d in model.frame_elements[e].globalID, k in nzrange(Gt, d)
        j = rv[k]
        free[j] ? (tie[j] == 0 && push!(U, j)) : push!(reac, j)
    end
    return sort!(unique!(U)), sort!(unique!(reac))
end

@inline _two_sum(a::Float64, b::Float64) = (s = a + b; z = s - a; (s, (a - (s - z)) + (b - z)))
@inline _two_prod(a::Float64, b::Float64) = (p = a * b; (p, fma(a, b, -p)))
"""One Dot2 step: `(s, c)` plus the product `x·y`, `s + c` its compensated sum."""
@inline _dot2(s::Float64, c::Float64, x::Float64, y::Float64) =
    (pq = _two_prod(x, y); ss = _two_sum(s, pq[1]); (ss[1], c + pq[2] + ss[2]))

"""`F − A u` by Dot2 (Ogita, Rump and Oishi 2005, Alg. 4.5), rounded once (0107 §3)."""
function _residual2(A::SparseMatrixCSC{Float64, Int}, u::AbstractVector{Float64}, F::Vector{Float64})
    hi = copy(F); lo = zeros(length(F))
    rv = rowvals(A); nz = nonzeros(A)
    @inbounds for j in axes(A, 2)
        uj = u[j]
        for k in nzrange(A, j)
            i = rv[k]
            hi[i], lo[i] = _dot2(hi[i], lo[i], -nz[k], uj)
        end
    end
    return hi .+ lo
end

"""`G·(f \\ (Gᵀ r)[dofs])`: one back-substitution, every DOF."""
function _back_substitute(f::StiffnessFactor, r::Vector{Float64})
    G = f._G
    rr = G === nothing ? r[f._dofs] : (transpose(G) * r)[f._dofs]
    return vec(full_displacements(f, reshape(solve(f, rr), :, 1)))
end

"""The matrix `f` solved, full length (S, less held-out shells, plus K_G)."""
function _factor_matrix(model::Model, f::StiffnessFactor)
    lt = model._T
    A = f._exclude_shells ? _exclude_shells(model.S, model.frame_elements, model.shell_elements,
                                            lt === nothing ? _NO_DOFS : lt.dependent)[1] : model.S
    Kg = f._Kg
    return Kg === nothing ? A : A + Kg
end

"""Largest `|v_i|` over force rows / `Fr` and moment rows / `Mr` (6 rows per node)."""
@inline function _rowmax(v::AbstractVector{Float64}, Fr::Float64, Mr::Float64)
    m = 0.0
    @inbounds for i in eachindex(v)
        m = max(m, abs(v[i]) / ((i - 1) % 6 < 3 ? Fr : Mr))
    end
    return m
end

"""γ = `rowmax(K δ_e)` (0107 §3) of every frame, then every shell."""
function _gammas(model::Model, δ::Vector{Float64}, Fr::Float64, Mr::Float64)
    g = Float64[]
    for el in model.frame_elements; push!(g, _rowmax(el.K * δ[el.globalID], Fr, Mr)); end
    for el in model.shell_elements; push!(g, _rowmax(el.K * δ[el.globalID], Fr, Mr)); end
    return g
end

"""floor per union–find root: the largest γ over the ring (0107 §3), the unflagged elements
with a node under that root and a node outside it (they hold its boundary; a spring, grounded,
holds none), −1 where there is none."""
function _ring_floor(model::Model, p::Vector{Int}, isfl::BitVector, γ::Vector{Float64})
    fl = fill(-1.0, model.nNodes)
    k = _ring_add!(fl, p, isfl, γ, 0, model.frame_elements)
    _ring_add!(fl, p, isfl, γ, k, model.shell_elements)
    return fl
end

function _ring_add!(fl::Vector{Float64}, p::Vector{Int}, isfl::BitVector, γ::Vector{Float64}, k::Int, els)
    for el in els
        k += 1
        k <= length(isfl) && isfl[k] && continue
        gid = el.globalID; ends = 1:6:length(gid)
        for a in ends
            r = _uf_root(p, (gid[a] - 1) ÷ 6 + 1)
            any(b -> _uf_root(p, (gid[b] - 1) ÷ 6 + 1) != r, ends) && (fl[r] = max(fl[r], γ[k]))
        end
    end
    return k
end

"""The rigid split of 0107 §3 (3d) for `el` at `u`: `v = fl(K_e u_e) − K_e u_d` (Asap's
product, minus a Dot2 of K_e u_d, with u_d = u_e less the start node's rigid motion over the
exact chord) and `b = c·ε·|K_e||u_d|`, per row (N, N·m)."""
function _rigid_split_estimate!(v::AbstractVector{Float64}, b::AbstractVector{Float64}, el::Element,
                                u::AbstractVector{Float64})
    K = el.K; gid = el.globalID
    ue = [u[gid[i]] for i in 1:12]
    a = K * ue                                              # Asap's product, its order
    xs = el.nodeStart.position; xe = el.nodeEnd.position
    rh = zeros(3); rl = zeros(3)
    for k in 1:3; rh[k], rl[k] = _two_sum(xe[k], -xs[k]); end   # the chord, exact as hi + lo
    urh = zeros(12); url = zeros(12)
    for k in 1:3
        urh[k] = ue[k]; urh[3 + k] = ue[3 + k]; urh[9 + k] = ue[3 + k]
        i, j = mod1(k + 1, 3), mod1(k + 2, 3)                # (θ × r)_k = θ_i r_j − θ_j r_i
        s = 0.0; c = 0.0
        for (x, y) in ((ue[3 + i], rh[j]), (ue[3 + i], rl[j]), (-ue[3 + j], rh[i]), (-ue[3 + j], rl[i]))
            s, c = _dot2(s, c, x, y)
        end
        t, te = _two_sum(ue[k], s)
        urh[6 + k] = t; url[6 + k] = te + c
    end
    ud = zeros(12)
    for i in 1:12
        d, de = _two_sum(ue[i], -urh[i]); ud[i] = d + (de - url[i])
    end
    for i in 1:12
        s = 0.0; c = 0.0; m = 0.0
        for j in 1:12
            s, c = _dot2(s, c, K[i, j], ud[j])
            m += abs(K[i, j]) * abs(ud[j])
        end
        v[i] = (a[i] - s) - c
        b[i] = _RECOVERY_C * eps(Float64) * m
    end
    return nothing
end

const _Decision = @NamedTuple{members::Vector{Int}, β::Vector{Float64}, reactions::Vector{Int},
                              solve::Bool, e::Float64, floor::Float64}

"""
    _recovery_decide(model, u, F, f, Fr, Mr) -> Vector{_Decision}

The Float64 decision pass of 0107 §3 (3d/3e) for `u`, the solution of factor `f` for loads
`F`. e_C: the members' rigid-split estimates plus bounds, and the cluster's reaction rows
(signed sum through Gᵀ plus the bounds). floor_C: the largest γ = rowmax(K δ) over the ring
(`_ring_floor`). Solve iff e_C > floor_C, or the ring is empty (P2-1: the cluster's own γ is
the order of its loss, not a floor); δ is one step of refinement, a second only in the close
band floor/4 < e_C ≤ floor.
"""
function _recovery_decide(model::Model, u::AbstractVector{Float64}, F::Vector{Float64},
                          f::StiffnessFactor, Fr::Float64, Mr::Float64)
    els = model.frame_elements
    βall = [_member_beta(el.K, el.globalID, u, Fr, Mr) for el in els]
    flagged = findall(>(_RECOVERY_ETA), βall)
    lk = _link_maps(model)
    groups, p = _member_clusters(model, flagged, lk.Gt)
    A = _factor_matrix(model, f)
    r1 = _residual2(A, u, F)
    δ1 = _back_substitute(f, r1)
    γ1 = _gammas(model, δ1, Fr, Mr)
    isfl = falses(length(els)); isfl[flagged] .= true
    ring1 = _ring_floor(model, p, isfl, γ1)
    ring2 = nothing
    # Per flagged member: the estimate v and its bound b (columns), and e_e.
    V = zeros(12, length(els)); Bd = zeros(12, length(els)); ee = zeros(length(els))
    for e in flagged
        _rigid_split_estimate!(view(V, :, e), view(Bd, :, e), els[e]::Element, u)
        ee[e] = maximum(i -> (abs(V[i, e]) + Bd[i, e]) / ((i - 1) % 6 < 3 ? Fr : Mr), 1:12)
    end
    rv = rowvals(lk.Gt); gv = nonzeros(lk.Gt)
    out = _Decision[]
    for C in groups
        _, reac = _cluster_dofs(model, C, lk.Gt, lk.tie)
        eC = maximum(ee[C])
        for d in reac                                     # reaction rows (3e)
            s = 0.0; c = 0.0; bsum = 0.0
            for e in C, (i, g) in enumerate(els[e].globalID), k in nzrange(lk.Gt, g)
                rv[k] == d || continue
                s, c = _dot2(s, c, gv[k], V[i, e])
                bsum += abs(gv[k]) * Bd[i, e]
            end
            eC = max(eC, (abs(s + c) + bsum) / ((d - 1) % 6 < 3 ? Fr : Mr))
        end
        root = _uf_root(p, (els[C[1]].globalID[1] - 1) ÷ 6 + 1)
        floor1 = ring1[root]
        if floor1 < 0                                     # empty ring: solve
            solve = true; floorC = 0.0
        elseif floor1 / 4 < eC <= floor1                  # the close band: confirm δ (3e)
            if ring2 === nothing
                δ2 = δ1 .+ _back_substitute(f, r1 .- A * δ1)
                ring2 = _ring_floor(model, p, isfl, _gammas(model, δ2, Fr, Mr))
            end
            floor2 = ring2[root]
            solve = !(floor2 <= 2floor1 && floor1 <= 2floor2) || eC > floor2
            floorC = floor2
        else
            solve = eC > floor1; floorC = floor1
        end
        push!(out, (members = C, β = βall[C], reactions = reac, solve = solve, e = eC,
                    floor = floorC))
    end
    return out
end

# -----------------------------------------------------------------------------
# 3. Solve (256 bits)
# -----------------------------------------------------------------------------

"""Elimination tree and column counts of L for the pattern of the symmetric `A` (Davis,
"Algorithm 849", ACM TOMS 31(4), 2005, `ldl_symbolic`)."""
function _ldl_symbolic(A::SparseMatrixCSC)
    n = size(A, 1)
    parent = zeros(Int, n); flag = zeros(Int, n); Lnz = zeros(Int, n)
    rv = rowvals(A)
    for k in 1:n
        flag[k] = k
        for q in nzrange(A, k)
            i = rv[q]
            i < k || continue
            while flag[i] != k
                parent[i] == 0 && (parent[i] = k)
                Lnz[i] += 1; flag[i] = k
                i = parent[i]
            end
        end
    end
    return parent, Lnz
end

"""Up-looking LDLᵀ of the symmetric `A` in its number type (Davis 2005, `ldl_numeric`): `(Lp,
Li, Lx, D, k)`, `k` the first column with a pivot ≤ 0, else 0."""
function _ldl_numeric(A::SparseMatrixCSC{T}, parent::Vector{Int}, Lnz::Vector{Int}) where {T}
    n = size(A, 1)
    Lp = ones(Int, n + 1)
    for k in 1:n; Lp[k + 1] = Lp[k] + Lnz[k]; end
    Li = zeros(Int, Lp[n + 1] - 1); Lx = zeros(T, Lp[n + 1] - 1)
    D = zeros(T, n); Y = zeros(T, n)
    flag = zeros(Int, n); pattern = zeros(Int, n); cnt = zeros(Int, n)
    rv = rowvals(A); nz = nonzeros(A)
    for k in 1:n
        top = n + 1; flag[k] = k
        for q in nzrange(A, k)
            i = rv[q]
            i <= k || continue
            Y[i] += nz[q]
            len = 0
            while flag[i] != k
                len += 1; pattern[len] = i; flag[i] = k
                i = parent[i]
            end
            while len > 0
                top -= 1; pattern[top] = pattern[len]; len -= 1
            end
        end
        D[k] = Y[k]; Y[k] = zero(T)
        for t in top:n
            i = pattern[t]; yi = Y[i]; Y[i] = zero(T)
            p2 = Lp[i] + cnt[i]
            for p in Lp[i]:(p2 - 1)
                Y[Li[p]] -= Lx[p] * yi
            end
            lki = yi / D[i]
            D[k] -= lki * yi
            Li[p2] = k; Lx[p2] = lki; cnt[i] += 1
        end
        D[k] > 0 || return Lp, Li, Lx, D, k
    end
    return Lp, Li, Lx, D, 0
end

"""`x ← L⁻ᵀ D⁻¹ L⁻¹ x` with the factor of `_ldl_numeric`."""
function _ldl_solve!(x::Vector{T}, Lp::Vector{Int}, Li::Vector{Int}, Lx::Vector{T}, D::Vector{T}) where {T}
    n = length(D)
    for j in 1:n, p in Lp[j]:(Lp[j + 1] - 1); x[Li[p]] -= Lx[p] * x[j]; end
    x ./= D
    for j in n:-1:1, p in Lp[j]:(Lp[j + 1] - 1); x[j] -= Lx[p] * x[Li[p]]; end
    return x
end

"""A frame element's K̂ in `T` from its positions and section (function barrier)."""
_frame_K_big(buf::_FrameKBuffers{T}, el::Element) where {T} =
    copy(_frame_K_global!(buf, el, T.(collect(el.nodeStart.position)), T.(collect(el.nodeEnd.position)),
                          T.(_frame_section_props(el))...))

"""A shell element's K̂ in `T` from its node positions."""
function _shell_K_big(el::ShellTri3, ::Type{T}) where {T}
    X = Matrix{T}(undef, 3, 3)
    for a in 1:3, k in 1:3; X[a, k] = T(el.nodes[a].position[k]); end
    return _shell_K_global(el, X)
end

"""
    _cluster_block(model, c, lk, excl, who) -> NamedTuple

The 256-bit block of cluster `c` (0107 §4.1) in the current `BigFloat` precision: the
elements touching U or a reaction row (no shells when `excl`, an `exclude_shells` factor),
rebuilt from the production kernels; each one's `K̂`, its `G` rows over its coordinates and
`K_z = GᵀK̂G`; the LDLᵀ of `K_z,UU` on CHOLMOD's order of its pattern, the backstop before any
256-bit work. The one build behind the statics, the map rows and the derivatives (§5).
"""
function _cluster_block(model::Model, c, lk, excl::Bool, who::String)
    T = BigFloat
    n = model.nDOFs
    free = model._DOFs
    G, Gt, tie = lk.G, lk.Gt, lk.tie
    rv, gv = rowvals(Gt), rowvals(G)
    vt = nonzeros(Gt)
    U, _ = _cluster_dofs(model, c.members, Gt, tie)
    nU = length(U)
    zpos = zeros(Int, n); zpos[U] = 1:nU                 # U first, then B as met
    onrow = falses(n)                                    # i with G[i, d] ≠ 0, d a reaction row
    for d in c.reactions, q in nzrange(G, d); onrow[gv[q]] = true; end
    touches(gid) = any(d -> onrow[d] || any(k -> zpos[rv[k]] in 1:nU, nzrange(Gt, d)), gid)
    blk = Tuple{Symbol, Int}[]
    for (e, el) in enumerate(model.frame_elements); touches(el.globalID) && push!(blk, (:frame, e)); end
    excl || for (e, el) in enumerate(model.shell_elements); touches(el.globalID) && push!(blk, (:shell, e)); end
    for (e, s) in enumerate(model.springs); touches(s.globalID) && push!(blk, (:spring, e)); end
    gidof(b) = b[1] === :frame ? model.frame_elements[b[2]].globalID :
               b[1] === :shell ? model.shell_elements[b[2]].globalID : model.springs[b[2]].globalID
    # Each block element's reduced coordinates (retained, free) and G entries, B numbered after U.
    nz = nU; zlist = Int[]
    coords = Vector{Vector{Int}}(undef, length(blk))
    for (q, b) in enumerate(blk)
        cs = Int[]
        for d in gidof(b), k in nzrange(Gt, d)
            j = rv[k]
            (free[j] && tie[j] == 0) || continue
            if zpos[j] == 0
                nz += 1; zpos[j] = nz; push!(zlist, j)
            end
            push!(cs, zpos[j])
        end
        coords[q] = unique!(cs)
    end
    # Pattern of K_z,UU, its fill-reducing order and symbolic factor: no 256-bit work yet.
    I = Int[]; J = Int[]
    for cs in coords, a in cs, b in cs
        (a <= nU && b <= nU) && (push!(I, a); push!(J, b))
    end
    P0 = sparse(I, J, ones(length(I)), nU, nU)
    perm = SparseArrays.CHOLMOD.get_perm(SparseArrays.CHOLMOD.symbolic(
        SparseArrays.CHOLMOD.Sparse(Symmetric(P0, :L))))
    parent, Lnz = _ldl_symbolic(P0[perm, perm])
    work = sum(x -> Float64(x + 1)^2, Lnz; init = 0.0)
    work > _RECOVERY_WORK && _throw_recovery(model, c, who,
        "its 256-bit re-solve needs Σc² = $(work) > $(_RECOVERY_WORK) (|U| = $nU), about " *
        "$(round(work / 4e6; sigdigits = 2)) s at the measured rate; refused before any 256-bit " *
        "work (the backstop of proposal 0107 §3)",
        :work, work)
    # The block in 256 bits: element stiffness K̂, G rows over each element's coordinates.
    buf = _FrameKBuffers(T)
    Kel = Vector{Matrix{T}}(undef, length(blk)); Gel = Vector{Matrix{T}}(undef, length(blk))
    Kz = Vector{Matrix{T}}(undef, length(blk)); KG = Vector{Matrix{T}}(undef, length(blk))
    for (q, b) in enumerate(blk)
        kind, e = b
        if kind === :frame
            Kel[q] = _frame_K_big(buf, model.frame_elements[e])
        elseif kind === :shell
            Kel[q] = _shell_K_big(model.shell_elements[e], T)
        else
            Kel[q] = diagm(T.(collect(model.springs[e].stiffness)))
        end
        gid = gidof(b); cs = coords[q]
        Ge = zeros(T, length(gid), length(cs))
        sel = zeros(Int, length(cs))                     # G a selection: the row of each coordinate
        for (a, d) in enumerate(gid), k in nzrange(Gt, d)
            j = rv[k]
            (free[j] && tie[j] == 0) || continue
            c = findfirst(==(zpos[j]), cs)
            Ge[a, c] = T(vt[k])
            sel[c] = (vt[k] == 1 && sel[c] == 0 && count(i -> free[rv[i]] && tie[rv[i]] == 0,
                                                         nzrange(Gt, d)) == 1) ? a : -1
        end
        Gel[q] = Ge
        if all(>(0), sel)                                # exact: products with 1 and 0 only
            KG[q] = Kel[q][:, sel]; Kz[q] = KG[q][sel, :]
        else
            KG[q] = Kel[q] * Ge; Kz[q] = transpose(Ge) * Kel[q] * Ge
        end
    end
    V = T[]
    for (q, cs) in enumerate(coords), (a, za) in enumerate(cs), (b, zb) in enumerate(cs)
        (za <= nU && zb <= nU) && push!(V, Kz[q][a, b])
    end
    Lp, Li, Lx, D, bad = _ldl_numeric(sparse(I, J, V, nU, nU)[perm, perm], parent, Lnz)
    bad == 0 || _throw_recovery(model, c, who,
        "the 256-bit LDLᵀ of its block has a pivot ≤ 0 at unknown $(U[perm[bad]]), which cannot " *
        "happen while Asap's factor exists (a defect)", :pivot, work)
    return (U = U, nU = nU, nz = nz, zlist = zlist, blk = blk, gids = map(gidof, blk),
            coords = coords, Kel = Kel, Gel = Gel, KG = KG, Kz = Kz, onrow = onrow, perm = perm,
            Lp = Lp, Li = Li, Lx = Lx, D = D)
end

"""`K_z,UU⁻¹ a` for the block `B` (`a` over U, in U's order), in 256 bits."""
function _block_solve(B, a::Vector{BigFloat})
    y = similar(a)
    y[B.perm] = _ldl_solve!(a[B.perm], B.Lp, B.Li, B.Lx, B.D)
    return y
end

"""`F_z,U = (Gᵀ F)[U]` in 256 bits, `F = p − pf` over every DOF."""
function _block_FU(B, lk, F::AbstractVector{Float64})
    G = lk.G; gv = rowvals(G); vg = nonzeros(G)
    T = BigFloat
    rhs = zeros(T, B.nU)
    for (k, j) in enumerate(B.U), q in nzrange(G, j)
        rhs[k] += T(vg[q]) * T(F[gv[q]])
    end
    return rhs
end

"""z on the block's coordinates (0107 §4.2): `x_U` from `K_UU x_U = F_U − K_UB z_B`, with
`z_B = u[B]` held at the Float64 `u` (every DOF)."""
function _block_z(B, lk, F::AbstractVector{Float64}, u::AbstractVector{Float64})
    T = BigFloat
    nU = B.nU
    z = zeros(T, B.nz)
    for (k, j) in enumerate(B.zlist); z[nU + k] = T(u[j]); end
    rhs = _block_FU(B, lk, F)
    for (q, cs) in enumerate(B.coords), (a, za) in enumerate(cs), (b, zb) in enumerate(cs)
        (za <= nU && zb > nU) && (rhs[za] -= B.Kz[q][a, b] * z[zb])
    end
    z[1:nU] = _block_solve(B, rhs)
    return z
end

"""
    _cluster_solve(model, c, lk, F, excl) -> (Ku, r, nU)

The statics of cluster `c` (0107 §4): its block, z with `z_B = model.u`, and
`Ku[:, k] = K̂_e u_e` of member k and `r[k] = (Gᵀ(K u − F))[d]` at reaction row k, rounded once.
"""
function _cluster_solve(model::Model, c, lk, F::Vector{Float64}, excl::Bool)
    T = BigFloat
    B = _cluster_block(model, c, lk, excl, "post_process!")
    z = _block_z(B, lk, F, model.u)
    fe = [B.Kel[q] * (B.Gel[q] * z[B.coords[q]]) for q in eachindex(B.blk)]
    Ku = zeros(12, length(c.members))
    for (q, b) in enumerate(B.blk)
        k = b[1] === :frame ? findfirst(==(b[2]), c.members) : nothing
        k === nothing || (Ku[:, k] = Float64.(fe[q]))
    end
    return Ku, _block_reactions(B, c, lk, q -> fe[q], F), B.nU
end

"""The reaction rows of cluster `c`, `(Gᵀ(Σ_q L_qᵀ w(q) − F))[d]` (256 bits, rounded once),
`w(q)` the end vector of block element q (`K̂_q u_q`, or its derivative)."""
function _block_reactions(B, c, lk, w, F::AbstractVector{Float64})
    T = BigFloat; G = lk.G; gv = rowvals(G); vg = nonzeros(G)
    acc = Dict{Int, T}()
    for q in eachindex(B.blk)
        any(d -> B.onrow[d], B.gids[q]) || continue
        wq = w(q)
        for (a, d) in enumerate(B.gids[q]); B.onrow[d] && (acc[d] = get(acc, d, zero(T)) + wq[a]); end
    end
    return map(c.reactions) do d
        s = zero(T)
        for p in nzrange(G, d); s += T(vg[p]) * (get(acc, gv[p], zero(T)) - T(F[gv[p]])); end
        Float64(s)
    end
end

# -----------------------------------------------------------------------------
# 4. Route, and the guards
# -----------------------------------------------------------------------------

"""`forces = R·(K̂_e u_e + Q)` for the solved clusters' members (0107 §5.1)."""
function _route_member_forces!(model::Model, rec::_ClusterRecovery)
    a = Vector{Float64}(undef, 12)
    for c in rec.clusters
        c.solved || continue
        for (k, e) in enumerate(c.members)
            el = model.frame_elements[e]
            for i in 1:12; a[i] = c.Ku[i, k] + el.Q[i]; end
            mul!(el.forces, el.R, a)
        end
    end
    return nothing
end

"""Overwrite the reaction rows the solved clusters own (0107 §4.3)."""
function _route_reactions!(out::Vector{Float64}, model::Model, rec::_ClusterRecovery)
    for c in rec.clusters
        c.solved || continue
        for (k, d) in enumerate(c.reactions); out[d] = c.r[k]; end
    end
    return out
end

"""The P-Δ guard (0107 §6, A-1086): throws on a solved cluster in the live record."""
function _check_no_solved_cluster(model::Model, who::String)
    rec = _live_recovery(model)
    rec === nothing && return nothing
    for c in rec.clusters
        c.solved && _throw_recovery(model, c, who, _RECOVERY_GUARD, :pdelta, NaN)
    end
    return nothing
end

const _RECOVERY_GUARD = "second-order analysis with a near-rigid member: outside 0107's scope (A-1086)"

"""The guard of `recovery_map` with a K_G (0107 §6, A-1086): throws when a basis column's
decision pass solves a cluster."""
function _check_no_near_rigid(model::Model, f::StiffnessFactor,
                              basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    d = _map_decisions(model, f, basis)
    isempty(d) || _throw_recovery(model, d[1], "recovery_map", _RECOVERY_GUARD, :geometric, NaN)
    return nothing
end

# -----------------------------------------------------------------------------
# 5. Recovery-map rows (0107 §5.1)
# -----------------------------------------------------------------------------

"""The clusters the decision pass solves in some basis column (§5.1, B3): per column, its `U`
on `f` (one multi-RHS solve), the β pass and, if a member flags, the decision."""
function _map_decisions(model::Model, f::StiffnessFactor,
                        basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    out = _Decision[]
    (isempty(basis) || isempty(model.frame_elements)) && return out   # only frame members flag
    U = full_displacements(f, solve(f, load_matrix(model, f, basis)))
    Fs = _basis_loads(model, basis)
    for j in axes(Fs, 2)
        Fr, Mr = _recovery_scales(model, view(Fs, :, j), nothing)
        Fr > 0 || continue                           # a zero column: u = 0, nothing to recover
        u = view(U, :, j)
        _any_flagged(model, u, Fr, Mr) || continue
        for c in _recovery_decide(model, u, Fs[:, j], f, Fr, Mr)
            c.solve && push!(out, c)
        end
    end
    return out
end

"""
    _map_recovery(model, f, rows, basis) -> Union{Nothing, NamedTuple}

The clusters of `recovery_map` (§5.1): the members of the clusters solved in any basis column,
joined again (`_cluster_groups`), and `own[r]`, the cluster row `r` is routed through
(`_row_owner`). `nothing` when no cluster is solved.
"""
function _map_recovery(model::Model, f::StiffnessFactor, rows::AbstractVector,
                       basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    isempty(model.frame_elements) && return nothing  # only frame members flag
    # The basis of the model's own loads on the model's own stiffness has U = model.u.
    (!f._exclude_shells && length(basis) == 1 && basis[1] === model.loads &&
     _known_unflagged(model, model.u)) && return nothing
    decs = _map_decisions(model, f, basis)
    isempty(decs) && return nothing
    lk = _link_maps(model)
    cls = _cluster_groups(model, reduce(vcat, [d.members for d in decs]), lk, decs)
    return (cls = cls, own = _row_owner(model, rows, cls, lk), lk = lk)
end

"""The clusters of `members` (joined through nodes and `G`, §3), each with its reaction rows
and, for `_throw_recovery`, the largest β, e and floor of the decisions `decs` it holds
(0 without)."""
function _cluster_groups(model::Model, members::Vector{Int}, lk, decs)
    groups, _ = _member_clusters(model, sort!(unique(members)), lk.Gt)
    return map(groups) do C
        _, reac = _cluster_dofs(model, C, lk.Gt, lk.tie)
        ds = filter(d -> !isdisjoint(d.members, C), decs)
        β = [maximum((d.β[i] for d in ds for (i, m) in enumerate(d.members) if m == e); init = 0.0)
             for e in C]
        (members = C, β = β, reactions = reac, e = maximum(d -> d.e, ds; init = 0.0),
         floor = maximum(d -> d.floor, ds; init = 0.0))
    end
end

"""The cluster each row is routed through (§5.1), else 0: member force rows of its members,
its reaction rows, link rows at its tied slave DOFs."""
function _row_owner(model::Model, rows::AbstractVector, cls, lk)
    els = model.frame_elements
    owner_e = zeros(Int, length(els)); owner_d = zeros(Int, model.nDOFs)
    for (k, c) in enumerate(cls)
        for e in c.members
            owner_e[e] = k
            for d in els[e].globalID; lk.tie[d] == 0 || (owner_d[d] = k); end
        end
        owner_d[c.reactions] .= k
    end
    return map(rows) do row
        q = row.quantity
        q in _FORCE_ROWS && return owner_e[row.target]
        q === :reaction && return owner_d[model.nodes[row.target].globalID[row.k]]
        q === :link_force && return owner_d[model.links[row.target].nodeB.globalID[row.k]]
        return 0
    end
end

"""
    _map_cluster_rows!(C, model, f, rows, basis, rec) -> Rz

The routed rows of `recovery_map` (0107 §5.1), each a functional `a·z` of its cluster's
block: a member force row, its kernel `w` (`_internal_forces_Ku!` on the unit vectors) on
`K̂_e G_e`; a reaction row, row d of `Gᵀ K̂ G`; a link row, row d of `K̂ G`. With
`y = K_UU⁻¹ a_U` and `H = a_B − K_BU y` in 256 bits, the row is `H·z_B + y·F_U` (block
elimination, §4.2): `Rz` (rows × DOFs, on the reduced coordinates) gets H rounded once, and
`C[r, j]` gets `y·F_U` of column j added in 256 bits.
"""
function _map_cluster_rows!(C::Matrix{Float64}, model::Model, f::StiffnessFactor,
                            rows::AbstractVector,
                            basis::AbstractVector{<:AbstractVector{<:AbstractLoad}}, rec)
    I = Int[]; J = Int[]; V = Float64[]
    setprecision(BigFloat, _RECOVERY_BITS) do
        _map_cluster_rows_big!(I, J, V, C, model, f, rows, basis, rec)
    end
    return sparse(I, J, V, length(rows), model.nDOFs)
end

function _map_cluster_rows_big!(I, J, V, C, model, f, rows, basis, rec)
    T = BigFloat
    lk = rec.lk; G = lk.G; gv = rowvals(G); vg = nonzeros(G)
    Fs = _basis_loads(model, basis)
    sc = _row_scratch(); w = zeros(12)
    for (k, c) in enumerate(rec.cls)
        rs = findall(==(k), rec.own)
        isempty(rs) && continue
        B = _cluster_block(model, c, lk, f._exclude_shells, "recovery_map")
        nU = B.nU
        FU = [_block_FU(B, lk, view(Fs, :, j)) for j in axes(Fs, 2)]
        for r in rs
            row = rows[r]; q = row.quantity
            a = zeros(T, B.nz)
            if q in _FORCE_ROWS
                el = model.frame_elements[row.target]
                sc.xs[1] = row.ξ * el.length
                for i in 1:12
                    fill!(sc.e, 0.0); sc.e[i] = 1.0
                    w[i] = _force_entry(_internal_forces_Ku!(sc.fo, el, sc.e, (), sc.xs, sc.ws), q)
                end
                qe = findfirst(==((:frame, row.target)), B.blk)
                a[B.coords[qe]] .+= transpose(B.KG[qe]) * T.(w)
            else
                d = q === :reaction ? model.nodes[row.target].globalID[row.k] :
                    model.links[row.target].nodeB.globalID[row.k]
                ws = q === :reaction ? [(gv[p], T(vg[p])) for p in nzrange(G, d)] : [(d, one(T))]
                for (qe, gid) in enumerate(B.gids), (ia, i) in enumerate(gid), (ii, g) in ws
                    i == ii || continue
                    a[B.coords[qe]] .+= g .* view(B.KG[qe], ia, :)
                end
            end
            y = _block_solve(B, a[1:nU])
            h = a[(nU + 1):end] .- _block_cross(B, y, false)
            for (t, j) in enumerate(B.zlist)
                v = Float64(h[t])
                v == 0.0 || (push!(I, r); push!(J, j); push!(V, v))
            end
            for j in axes(C, 2)
                C[r, j] = Float64(T(C[r, j]) + sum(y .* FU[j]))
            end
        end
    end
    return nothing
end


# -----------------------------------------------------------------------------
# 6. Derivatives (0107 §5.2)
# -----------------------------------------------------------------------------

"""`K_UB x_B` (over U) when `toU`, else `K_BU x_U` (over B), from the block's `K_z`."""
function _block_cross(B, x::AbstractVector, toU::Bool)
    nU = B.nU
    out = zeros(BigFloat, toU ? nU : B.nz - nU)
    for (q, cs) in enumerate(B.coords), (ia, za) in enumerate(cs), (ib, zb) in enumerate(cs)
        (za <= nU && zb > nU) || continue
        toU ? (out[za] += B.Kz[q][ia, ib] * x[zb - nU]) : (out[zb - nU] += B.Kz[q][ia, ib] * x[za])
    end
    return out
end

"""`members` of `_sens_state` when no cluster is solved (read only)."""
const _NONE_SOLVED = Vector{Int}[]

"""The element of block entry `b`."""
_block_el(model::Model, b::Tuple{Symbol, Int}) = b[1] === :frame ? model.frame_elements[b[2]] :
    b[1] === :shell ? model.shell_elements[b[2]] : model.springs[b[2]]

"""
    _sens_state(model, f, X, loads, members, who) -> Union{Nothing, NamedTuple}

The solved clusters of a sensitivity call (0107 §5.2): those of `members` (a map's
`_clusters`; empty: none) or, when `nothing`, those the decision pass solves in some column of
the full displacements `X` under the loads `Fs` (`p − pf`, every DOF; `loads` is `Fs` or the
basis it is assembled from, only when needed); each with its block and, per
column, z (`_block_z`) and each member's K̂_e u_e (`Ku`, rounded once). Also `pos` (DOF → solve position) and `skip`, the block elements,
whose terms the 256-bit pass replaces. `nothing` when there is none.
"""
function _sens_state(model::Model, f::StiffnessFactor, X::AbstractMatrix{Float64},
                     loads, members, who::String)
    (isempty(model.frame_elements) || (members !== nothing && isempty(members))) && return nothing
    return _sens_clusters(model, f, X, loads isa AbstractMatrix ? loads : _basis_loads(model, loads),
                          members, who)
end
function _sens_clusters(model::Model, f::StiffnessFactor, X::AbstractMatrix{Float64},
                        Fs::AbstractMatrix{Float64}, members, who::String)
    decs = _Decision[]
    if members === nothing
        for b in axes(X, 2)
            Fr, Mr = _recovery_scales(model, view(Fs, :, b), nothing)
            Fr > 0 || continue                       # a zero column (B3)
            u = view(X, :, b)
            _any_flagged(model, u, Fr, Mr) || continue
            for c in _recovery_decide(model, u, Fs[:, b], f, Fr, Mr)
                c.solve && push!(decs, c)
            end
        end
        isempty(decs) && return nothing
        all_members = reduce(vcat, [d.members for d in decs])
    else
        isempty(members) && return nothing
        all_members = reduce(vcat, members)
    end
    lk = _link_maps(model)
    cls = _cluster_groups(model, all_members, lk, decs)
    blocks, Z, Ku = setprecision(BigFloat, _RECOVERY_BITS) do
        bl = [_cluster_block(model, c, lk, false, who) for c in cls]
        zs = [[_block_z(B, lk, view(Fs, :, b), view(X, :, b)) for b in axes(X, 2)] for B in bl]
        kus = map(eachindex(cls)) do k                # K̂_e u_e of each member, per column
            B = bl[k]
            map(cls[k].members) do e
                q = findfirst(==((:frame, e)), B.blk)
                [Float64.(B.Kel[q] * (B.Gel[q] * zs[k][b][B.coords[q]])) for b in axes(X, 2)]
            end
        end
        bl, zs, kus
    end
    pos = zeros(Int, model.nDOFs); pos[f._dofs] = eachindex(f._dofs)
    skip = IdSet{AbstractElement}()
    for B in blocks, b in B.blk; push!(skip, _block_el(model, b)); end
    return (cls = cls, lk = lk, blocks = blocks, Z = Z, Ku = Ku, pos = pos, skip = skip, X = X)
end

"""Whether seed `idx` moves or seeds element `el` (as `_touched_elements`)."""
_seed_touches(el::Element, idx) = haskey(idx.frames, el) ||
    _seed_of(idx, el.nodeStart) != _ZERO3 || _seed_of(idx, el.nodeEnd) != _ZERO3
_seed_touches(el::ShellTri3, idx) = haskey(idx.shells, el) || any(n -> _seed_of(idx, n) != _ZERO3, el.nodes)
_seed_touches(el::Spring, idx) = haskey(idx.springs, el)

"""A Float64 tangent number as the 256-bit one (exact)."""
_big_dual(d) = _tangent_number(BigFloat(_tangent_value(d)), BigFloat(_tangent_part(d)))

"""The element's K̂ in `Dual{BigFloat}` carrying seed `idx` (the dual inputs of `_dK_element`,
widened exactly), after the stored-vs-recomputed check."""
function _dK_big(el::Element, idx, buf, bufB)
    Xs, Xe = _frame_dual_ends(el, idx)
    K = copy(_frame_K_global!(bufB, el, _big_dual.(Xs), _big_dual.(Xe), map(_big_dual, _frame_dual_props(el, idx))...))
    _check_primal_K(K, el.K, "frame element", el)
    return K
end
function _dK_big(el::ShellTri3, idx, buf, bufB)
    s = _dual_section(el, get(idx.shells, el, _ZERO_SHELL_SEED))
    sB = (A = _big_dual.(s.A), B = _big_dual.(s.B), D = _big_dual.(s.D), As = _big_dual.(s.As), need = s.need)
    K = _shell_K_global(el, _big_dual.(_shell_dual_coords(el, idx)), sB)
    _check_primal_K(K, el.K, "shell element", el)
    return K
end
_dK_big(el::Spring, idx, buf, bufB) = _big_dual.(_dK_element(el, idx, buf))

"""
    _sens_seed(model, st, s, Fl, buf) -> Vector{NamedTuple}

Seed `s` on each cluster of `st` (0107 §5.2), per column b, in 256 bits:
- `E[q][b] = −(dK̂_q/dp) u_loc` of each block element q the seed touches (`nothing` else), on
  its DOFs, with `u_loc = G_q z_b`;
- `vU[b] = (Gᵀ Fl[:, b])[U] + Σ_q (G_qᵀ E[q][b])[U]`, `Fl` the Float64 right-hand side of the
  call's other terms (at U only loads: every element on U is in the block), and
  `y[b] = K_UU⁻¹ vU[b]`, the change of x_U at fixed z_B;
- `dKu[i][b]`, member i's `d(K̂_e u_e)/dp` at fixed z_B (`−E + K̂G [y; 0]`), and `rp[k][b]`,
  reaction row k's partial `(Gᵀ(d(K̂ u) − dF))[d]` at fixed z_B, both rounded once.
"""
function _sens_seed(model::Model, st, s, Fl::AbstractMatrix{Float64}, buf)
    idx = _SeedIndex(s)
    nb = size(Fl, 2)
    G = st.lk.G; gv = rowvals(G)
    return setprecision(BigFloat, _RECOVERY_BITS) do
        T = BigFloat
        bufB = _FrameKBuffers(typeof(_tangent_number(big(0.0), big(0.0))))
        map(eachindex(st.cls)) do k
            B = st.blocks[k]; c = st.cls[k]; nU = B.nU
            # a cluster the seed leaves alone (no block element touched, `Fl` zero on the rows
            # of U and of the reactions): every term is zero, exactly
            quiet(j) = all(q -> all(iszero, view(Fl, gv[q], :)), nzrange(G, j))
            if !any(b -> _seed_touches(_block_el(model, b), idx), B.blk) && all(quiet, B.U) &&
               all(quiet, c.reactions)
                z = [zeros(T, nU) for _ in 1:nb]
                return (E = Nothing[nothing for _ in B.blk], vU = z, y = z,
                        dKu = [zeros(12, nb) for _ in c.members], rp = zeros(length(c.reactions), nb))
            end
            E = map(eachindex(B.blk)) do q
                el = _block_el(model, B.blk[q])
                _seed_touches(el, idx) || return nothing
                Kd = _dK_big(el, idx, buf, bufB)
                [-_tangent_part.(Kd * (B.Gel[q] * st.Z[k][b][B.coords[q]])) for b in 1:nb]
            end
            vU = map(1:nb) do b
                v = _block_FU(B, st.lk, view(Fl, :, b))
                for q in eachindex(B.blk)
                    E[q] === nothing && continue
                    g = transpose(B.Gel[q]) * E[q][b]
                    for (ia, za) in enumerate(B.coords[q]); za <= nU && (v[za] += g[ia]); end
                end
                v
            end
            y = [_block_solve(B, vU[b]) for b in 1:nb]
            # d(K̂_q u_loc) at fixed z_B, per block element and column
            dKu(q, b) = (yq = [za <= nU ? y[b][za] : zero(T) for za in B.coords[q]];
                         E[q] === nothing ? B.KG[q] * yq : B.KG[q] * yq .- E[q][b])
            dK = [Matrix{Float64}(undef, 12, nb) for _ in c.members]
            for (i, e) in enumerate(c.members), b in 1:nb
                dK[i][:, b] = Float64.(dKu(findfirst(==((:frame, e)), B.blk), b))
            end
            rp = reduce(hcat, [_block_reactions(B, c, st.lk, q -> dKu(q, b), view(Fl, :, b)) for b in 1:nb];
                        init = zeros(length(c.reactions), 0))
            (E = E, vU = vU, y = y, dKu = dK, rp = rp)
        end
    end
end

"""`rhs[gid, b] += E` of the block elements the seed touches (rounded once): the call's
right-hand side with the 256-bit terms in place of the skipped ones."""
function _sens_add_rhs!(rhs::AbstractMatrix{Float64}, st, sd)
    for (k, B) in enumerate(st.blocks), q in eachindex(B.blk)
        E = sd[k].E[q]
        E === nothing && continue
        for b in axes(rhs, 2); @views rhs[B.gids[q], b] .+= Float64.(E[b]); end
    end
    return rhs
end

"""The rows `P` (solve DOFs × columns) condensed onto each block's boundary (§5.2):
`P_B −= K_BU y`, `P_U = 0`, `y` the seed pass's (`sd`: a right-hand side) or `K_UU⁻¹ P_U`
(`sd = nothing`: adjoint weights). Returns each block's `P_U` per column (256 bits)."""
function _sens_condense!(P::AbstractMatrix{Float64}, st, sd = nothing)
    return setprecision(BigFloat, _RECOVERY_BITS) do
        map(enumerate(st.blocks)) do (k, B)
            map(axes(P, 2)) do b
                pU = [BigFloat(P[st.pos[j], b]) for j in B.U]
                h = _block_cross(B, sd === nothing ? _block_solve(B, pU) : sd[k].y[b], false)
                for (t, j) in enumerate(B.zlist); P[st.pos[j], b] -= Float64(h[t]); end
                for j in B.U; P[st.pos[j], b] = 0.0; end
                pU
            end
        end
    end
end

"""`x_U = K_UU⁻¹(v_U − K_UB x_B)` of each block and column after the condensed solve (§5.2,
256 bits), `x_B` read from `X` at rows `row(j)`: written into X's U rows rounded once
(`write`: du) or returned with those rows zeroed (λ̃_U)."""
function _sens_solve_U!(X::AbstractMatrix{Float64}, st, vs, row, write::Bool)
    return setprecision(BigFloat, _RECOVERY_BITS) do
        map(enumerate(st.blocks)) do (k, B)
            xs = map(axes(X, 2)) do b
                _block_solve(B, vs[k][b] .- _block_cross(B, [BigFloat(X[row(j), b]) for j in B.zlist], true))
            end
            for (t, j) in enumerate(B.U), b in axes(X, 2); X[row(j), b] = write ? Float64(xs[b][t]) : 0.0; end
            xs
        end
    end
end

"""The adjoint terms of the 256-bit pass of one seed: `Σ_b Σ_q Λ[gid_q, b]·E[q][b] +
λ̃_U·vU` (§5.2), rounded once. `Λ` the full-DOF weights (zero on the DOFs of U)."""
function _sens_adjoint_terms(st, sd, Λ::AbstractMatrix{Float64}, λU)
    setprecision(BigFloat, _RECOVERY_BITS) do
        acc = zero(BigFloat)
        for (k, B) in enumerate(st.blocks), b in axes(Λ, 2)
            for q in eachindex(B.blk)
                E = sd[k].E[q]
                E === nothing && continue
                for (ia, d) in enumerate(B.gids[q]); acc += BigFloat(Λ[d, b]) * E[b][ia]; end
            end
            acc += sum(λU[k][b] .* sd[k].vU[b])
        end
        Float64(acc)
    end
end

"""Throws when a seed moves a link that ties a node of a solved cluster's block (0061 §4.2's
δ terms are Float64 products with the stiff block: no 256-bit form, 0107 §5.2)."""
function _check_sens_moves(model::Model, st, moves, who::String)
    isempty(moves) && return nothing
    for (k, _) in moves, (i, B) in enumerate(st.blocks)
        l = model.links[k]
        any(g -> l.nodeB.globalID ⊆ g || l.nodeA.globalID ⊆ g, B.gids) || continue
        _throw_recovery(model, st.cls[i], who, "a seed moves RigidLink $k on its block, whose δ terms " *
                        "(0061 §4.2) have no 256-bit form", :link_seed, NaN)
    end
    return nothing
end

"""
    _foreach_cluster_partial(fn, model, rm, own, st, sd, pc, s)

The partials at fixed z_B of the rows routed through clusters (0107 §5.2 step 3):
`fn(r, b, v)`. A member force row is its kernel in dual numbers (`_dual_member`) on the dual
`Ku` of value `K̂_e u_e` and partial `dKu` (`_sens_seed`); a reaction row is `rp`.
"""
function _foreach_cluster_partial(fn, model::Model, rm, own, st, sd, pc, s)
    idx = _SeedIndex(s)
    for (r, row) in enumerate(rm.rows)
        k = own[r]
        k == 0 && continue
        c = st.cls[k]
        if row.quantity === :reaction
            kk = findfirst(==(model.nodes[row.target].globalID[row.k]), c.reactions)
            for b in 1:pc.nb; fn(r, b, sd[k].rp[kk, b]); end
            continue
        end
        e = row.target; el = model.frame_elements[e]::Element
        i = findfirst(==(e), c.members)
        g = _dual_member(el, idx, pc.member.buf)
        sc = pc.member.sc
        for b in 1:pc.nb
            Kud = _tangent_number.(st.Ku[k][i][b], sd[k].dKu[i][:, b])
            loads = pc.member.by_el[b][e]
            sc.xs[1] = row.ξ * g.ep.L
            magof(l) = _dual_magnitude(l, get(idx.loads, l, _ZERO_LOAD_SEED), idx)
            F = _internal_forces_Ku!(sc.fo, el, Kud, loads, sc.xs, sc.ws, g.Rm, g.ep, magof)
            fn(r, b, _tangent_part(_force_entry(F, row.quantity)))
        end
    end
    return nothing
end

"""The 0107 refusal `AsapAnalysisError(:recovery, …)`, naming the member of largest β."""
@noinline function _throw_recovery(model::Model, c, who::String, why::String, reason::Symbol,
                                   work::Float64)
    k = argmax(c.β)
    e = c.members[k]
    el = model.frame_elements[e]
    throw(AsapAnalysisError(:recovery,
        "$who: frame element $e (id :$(el.id)) is near-rigid: its recovery bound ε·|K_e||u_e| " *
        "is β = $(c.β[k]) of the load scale (η = $_RECOVERY_ETA), in a cluster of " *
        "$(length(c.members)) member(s) that proposal 0107 re-solves (recovery loss e = $(c.e) " *
        "against floor $(c.floor)): $why.",
        (reason = reason, members = copy(c.members), β = c.β[k], e = c.e, floor = c.floor,
         work = work)))
end
