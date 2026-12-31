# =============================================================================
# Recovery at near-rigid members (proposal 0107, register A-1083)
# =============================================================================
#
# Asap recovers end forces as R·(K_e u_e + Q) and reactions as (Gᵀ(S u − F))[d]. Next to a
# member much stiffer than its neighbours that moves rigidly, |u_e| far exceeds the
# deformation and K_e u_e cancels: its rounding is about ε·|K_e||u_e| (Higham, "Accuracy and
# Stability of Numerical Algorithms", 2nd ed. 2002, §3.5), which can be several per cent of
# the force with no warning.
#
# 1. Flag (§3): β_e = ε·|K_e||u_e| over the load scale; a member is flagged when β_e > η.
#    Nothing else runs when nothing flags.
# 2. Decide (§3), per cluster of flagged members, in Float64: the measured recovery loss e_C
#    (rigid split, reaction rows included) against floor_C, the u error the re-solve would
#    inherit from its held boundary (one compensated residual and back-substitution on the
#    factor of u, a second step only in the close band). Solve iff e_C > floor_C; a skip is
#    recorded (`_recovery_clusters`).
# 3. Solve (§4): the cluster's statics in 256 bits from Asap's own element kernels, boundary
#    held at `model.u`, tied components mapped through G rebuilt from positions; a sparse
#    LDLᵀ on CHOLMOD's fill-reducing order, with a loud work backstop.
# 4. Route (§5.1): the solved members' end forces and reaction rows replace Asap's; every
#    other output is Asap's, bitwise. The result is as accurate as the ordinary members next
#    to the cluster (§4.4): no recovery beats the error of the `u` it starts from.

"""Flagging threshold η of proposal 0107 §3: a member with β above it is flagged. Unflagged
members keep a recovery error of about β (measured 0.2–1.0 β), below the accepted A-81/A-1050
floor."""
const _RECOVERY_ETA = 1e-9

"""Precision (bits) of the cluster solve (0107 §4.5): about 77 digits against stiffness
ratios up to 1e28."""
const _RECOVERY_BITS = 256

"""The constant c of the rigid-split bound b_e = c·ε·|K_e||u_d| (0107 §3): the rounding of
Asap's Float64 `element.K` against the exact stiffness of the same geometry and section
(Higham 2002, Lemma 3.1). See test/rigidlink/test_stiff_recovery.jl (T-bound)."""
const _RECOVERY_C = 24

"""The work backstop of the cluster solve (0107 §3, rev 3d): Σ_j c_j² of the block's LDLᵀ
(c_j the column counts of L from the symbolic analysis), about 10 s of 256-bit work."""
const _RECOVERY_WORK = 4e7

# -----------------------------------------------------------------------------
# 1. Flag
# -----------------------------------------------------------------------------

"""
    _recovery_scales(model, p, pf) -> (F_ref, M_ref)

The load scales of 0107 §3 for the loads `p − pf` (full length, N and N·m):
`F_ref = max(max over force DOFs |F_d|, max over moment DOFs |F_d| / ℓ)` (N) and
`M_ref = F_ref·ℓ` (N·m), with ℓ the diagonal of the nodes' bounding box (m, `_eq_model_box`,
the scale of `check_equilibrium`). Loads are input data, never computed noise (rev 3b, D1).
"""
function _recovery_scales(model::Model, p::Vector{Float64}, pf::Vector{Float64})
    fF = fM = 0.0
    @inbounds for d in eachindex(p)
        v = abs(p[d] - pf[d])
        (d - 1) % 6 < 3 ? (fF = max(fF, v)) : (fM = max(fM, v))
    end
    ℓ = _eq_model_box(model)[2]
    Fr = max(fF, fM / ℓ)
    return Fr, Fr * ℓ
end

"""β of one frame element (0107 §3) from its fields (no dispatch on the element):
`ε·(|K||u_e|)_i` over force rows (1–3, 7–9) divided by `Fr`, over moment rows by `Mr`, the
larger."""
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

"""`model._recovery` if it was written at the model's current edit counts, else `nothing`
(0107 §5.1: a record is never read for a model edited since)."""
@inline function _live_recovery(model::Model)
    rec = model._recovery
    (rec === nothing || rec.edits != _counts(model._log)) && return nothing
    return rec
end

"""
    _cluster_recovery(model, f) -> Union{Nothing, _ClusterRecovery}

What `post_process!` writes into `model._recovery` for `model.u` (0107 §3–§4): `nothing`
when no member is flagged (the β pass only), else the decided and solved clusters. `f` is
the factor that produced `u` (`nothing`: one is factored here, only when a member flags).
"""
function _cluster_recovery(model::Model, f::Union{Nothing, StiffnessFactor})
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
    recs = _ClusterRecord[]
    routed = Int[]
    for c in dec
        if c.solve
            Ku, r, nU = setprecision(BigFloat, _RECOVERY_BITS) do
                _cluster_solve(model, c, lk, F)
            end::Tuple{Matrix{Float64}, Vector{Float64}, Int}
            push!(recs, _ClusterRecord(c.members, c.β, c.reactions, true, c.e, c.floor, c.a, nU, Ku, r))
            append!(routed, c.members)
        else
            push!(recs, _ClusterRecord(c.members, c.β, c.reactions, false, c.e, c.floor, c.a, 0,
                                       zeros(12, 0), Float64[]))
        end
    end
    return _ClusterRecovery(sort!(routed), recs, _counts(model._log))
end

"""
    _recovery_clusters(model) -> Vector{NamedTuple}

The near-rigid clusters of the post-processed `model.u` (proposal 0107 §3; internal, not
exported): per cluster `members` (positions in `model.frame_elements`), `status`
(`:solved` or `:skipped`), `e` (the measured recovery loss e_C, reaction rows included),
`floor` (floor_C, the u error the re-solve inherits), `a` (a_C, Asap's measured end-force
error in the cluster: recovery loss plus u's own error) and `unknowns` (|U| of the solve,
0 when skipped); e, floor and a over F_ref (forces) or M_ref (moments). A skipped cluster has
e ≤ floor and keeps Asap's recovery. Empty when nothing is flagged or the record is stale.
"""
function _recovery_clusters(model::Model)
    rec = _live_recovery(model)
    rec === nothing && return NamedTuple[]
    return [(members = copy(c.members), status = c.solved ? :solved : :skipped, e = c.e,
             floor = c.floor, a = c.a, unknowns = c.nU) for c in rec.clusters]
end

# -----------------------------------------------------------------------------
# 2. Decide (Float64)
# -----------------------------------------------------------------------------

"""The model's link map `G` (identity without ties), `Gᵀ` (column d is row d of G) and
`tie` (`tie[d]`: the link tying slave DOF d, 0 elsewhere)."""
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

"""
    _member_clusters(model, flagged, Gt) -> (groups, p)

The clusters of 0107 §3: connected components of the flagged members through shared nodes
and through the masters their tied components map to (`Gt`: column d is row d of G).
`p` is the node union–find forest: a node belongs to a cluster when its root is the
cluster's.
"""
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

"""The unknowns U (the free reduced coordinates the members' DOFs depend on through G, §4.1)
and the reaction rows (every restrained DOF whose Gᵀ row touches a member's DOF, §4.3), both
ascending."""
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

"""`F − A u`, compensated (Dot2, Ogita, Rump and Oishi 2005, SIAM J. Sci. Comput. 26(6),
Alg. 4.5): as accurate as twice the working precision, then rounded (0107 §3)."""
function _residual2(A::SparseMatrixCSC{Float64, Int}, u::AbstractVector{Float64}, F::Vector{Float64})
    hi = copy(F); lo = zeros(length(F))
    rv = rowvals(A); nz = nonzeros(A)
    @inbounds for j in axes(A, 2)
        uj = u[j]
        for k in nzrange(A, j)
            i = rv[k]
            p, pe = _two_prod(-nz[k], uj)
            s, se = _two_sum(hi[i], p)
            hi[i] = s; lo[i] += pe + se
        end
    end
    return hi .+ lo
end

"""One back-substitution on the factor `f` of the full-length residual `r`, mapped to every
DOF: `G·(f \\ (Gᵀ r)[dofs])` (`full_displacements`)."""
function _back_substitute(f::StiffnessFactor, r::Vector{Float64})
    G = f._G
    rr = G === nothing ? r[f._dofs] : (transpose(G) * r)[f._dofs]
    return vec(full_displacements(f, reshape(solve(f, rr), :, 1)))
end

"""The matrix `f` solved, full length (`S` less the shells when `f` holds them out, plus
its K_G): the residual's matrix."""
function _factor_matrix(model::Model, f::StiffnessFactor)
    lt = model._T
    A = f._exclude_shells ? _exclude_shells(model.S, model.frame_elements, model.shell_elements,
                                            lt === nothing ? _NO_DOFS : lt.dependent)[1] : model.S
    Kg = f._Kg
    return Kg === nothing ? A : A + Kg
end

"""Largest of `|v_i|` over force rows / `Fr` and moment rows / `Mr` (12-vector rows)."""
@inline function _rowmax(v::AbstractVector{Float64}, Fr::Float64, Mr::Float64)
    m = 0.0
    @inbounds for i in 1:12
        m = max(m, abs(v[i]) / ((i - 1) % 6 < 3 ? Fr : Mr))
    end
    return m
end

"""γ_e of every frame element: `rowmax(K_e δ_e)` (0107 §3), the end-force error u's error
δ gives it."""
function _gammas(model::Model, δ::Vector{Float64}, Fr::Float64, Mr::Float64)
    g = zeros(length(model.frame_elements))
    de = Vector{Float64}(undef, 12); kd = Vector{Float64}(undef, 12)
    for (k, el) in enumerate(model.frame_elements)
        for i in 1:12; de[i] = δ[el.globalID[i]]; end
        mul!(kd, el.K, de)
        g[k] = _rowmax(kd, Fr, Mr)
    end
    return g
end

"""
    _rigid_split_estimate!(v, b, el, u)

The measured recovery loss of frame element `el` at `u` without a 256-bit K̂ (0107 §3, 3d):
`u_e = u_r + u_d` with `u_r` the rigid motion of the start node carried to the end node by
the exact chord (TwoSum, θ × r compensated). Every element stiffness annihilates rigid
motion exactly (releases, offsets and Timoshenko alike), so
`e = fl(K_e u_e) − K̂_e u_e = [fl(K_e u_e) − K_e u_d] + (K_e − K̂_e) u_d`: `v` is the bracket
(Asap's own product in `post_process_elements!`'s order, minus a Dot2 of `K_e u_d`) and `b`
the bound `c·ε·|K_e||u_d|` of the last term, per row (N, N·m).
"""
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
            p, pe = _two_prod(x, y); s, se = _two_sum(s, p); c += pe + se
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
            p, pe = _two_prod(K[i, j], ud[j]); s, se = _two_sum(s, p); c += pe + se
            m += abs(K[i, j]) * abs(ud[j])
        end
        v[i] = (a[i] - s) - c
        b[i] = _RECOVERY_C * eps(Float64) * m
    end
    return nothing
end

"""One cluster's decision (§3): `_recovery_decide`'s element type."""
const _Decision = @NamedTuple{members::Vector{Int}, β::Vector{Float64}, reactions::Vector{Int},
                              solve::Bool, e::Float64, floor::Float64, a::Float64}

"""
    _recovery_decide(model, u, F, f, Fr, Mr) -> Vector{_Decision}

The decision pass of 0107 §3 (rev 3d/3e, all Float64) for displacements `u` (the solution
of factor `f` for loads `F`, full length) at scales `Fr`, `Mr`: per cluster of flagged
members, `(members, β, reactions, solve, e, floor, a)`.

- δu: r₁ = F − A u compensated (`A` the matrix `f` solved), δ₁ = one back-substitution on
  `f` (Higham 2002 §12.1). Only for a cluster in the band floor₁/4 < e_C ≤ floor₁: r₂ = r₁ −
  A δ₁, δ₂ = δ₁ + one more; the cluster is then solved when floor₁ and floor₂ differ by more
  than 2× (δu not trusted) or e_C > floor₂.
- e_C: the largest rigid-split estimate plus bound over the members' rows, and over the
  cluster's reaction rows the signed sum of the members' estimates carried through Gᵀ
  (compensated) plus the sum of their bounds (3e).
- floor_C: the largest γ over the ring (unflagged frame members with a node in the
  cluster), or over the cluster itself when the ring is empty.
- a_C: the largest (estimate + bound) + γ over the members (recorded only).

Solve iff e_C > floor_C.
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
    γ2 = nothing; f2all = nothing
    # Per flagged member: the estimate v and its bound b (columns), and e_e.
    V = zeros(12, length(els)); Bd = zeros(12, length(els)); ee = zeros(length(els))
    for e in flagged
        _rigid_split_estimate!(view(V, :, e), view(Bd, :, e), els[e]::Element, u)
        ee[e] = maximum(i -> (abs(V[i, e]) + Bd[i, e]) / ((i - 1) % 6 < 3 ? Fr : Mr), 1:12)
    end
    isfl = falses(length(els)); isfl[flagged] .= true
    rv = rowvals(lk.Gt); gv = nonzeros(lk.Gt)
    out = _Decision[]
    for C in groups
        _, reac = _cluster_dofs(model, C, lk.Gt, lk.tie)
        eC = maximum(ee[C])
        for d in reac                                     # reaction rows (3e)
            s = 0.0; c = 0.0; bsum = 0.0
            for e in C, (i, g) in enumerate(els[e].globalID), k in nzrange(lk.Gt, g)
                rv[k] == d || continue
                s, se = _two_sum(s, gv[k] * V[i, e]); c += se
                bsum += abs(gv[k]) * Bd[i, e]
            end
            eC = max(eC, (abs(s + c) + bsum) / ((d - 1) % 6 < 3 ? Fr : Mr))
        end
        root = _uf_root(p, (els[C[1]].globalID[1] - 1) ÷ 6 + 1)
        inC(el) = _uf_root(p, (el.globalID[1] - 1) ÷ 6 + 1) == root ||
                  _uf_root(p, (el.globalID[7] - 1) ÷ 6 + 1) == root
        ring = [k for (k, el) in enumerate(els) if !isfl[k] && inC(el)]
        S_ = isempty(ring) ? C : ring
        floor1 = maximum(γ1[S_])
        if floor1 / 4 < eC <= floor1                      # the close band: confirm δu (3e)
            if γ2 === nothing
                δ2 = δ1 .+ _back_substitute(f, r1 .- A * δ1)
                γ2 = _gammas(model, δ2, Fr, Mr)
            end
            floor2 = maximum(γ2[S_])
            solve = !(floor2 <= 2floor1 && floor1 <= 2floor2) || eC > floor2
            floorC = floor2; γ = γ2
        else
            solve = eC > floor1
            floorC = floor1; γ = γ1
        end
        a = maximum(ee[e] + γ[e] for e in C)
        push!(out, (members = C, β = βall[C], reactions = reac, solve = solve, e = eC,
                    floor = floorC, a = a))
    end
    return out
end

# -----------------------------------------------------------------------------
# 3. Solve (256 bits)
# -----------------------------------------------------------------------------

"""
    _link_coefficient(model, tie, i, j, T) -> T

`G[i, j]` in number type `T` (0107 §4.1): 1 on a retained DOF (`i == j`); at a tied slave DOF
`i` (`tie[i]`: its link), the master combination of `rigid_link_transformation` with the
offset taken from the positions in `T`, not the Float64 offset.
"""
function _link_coefficient(model::Model, tie::Vector{Int}, i::Int, j::Int, ::Type{T}) where {T}
    i == j && return one(T)
    l = model.links[tie[i]]
    return rigid_link_transformation(l.nodeA, l.nodeB, T)[i - l.nodeB.globalID[1] + 1,
                                                          j - l.nodeA.globalID[1] + 1]
end

"""
    _ldl_symbolic(A) -> (parent, Lnz)

The elimination tree and the below-diagonal column counts of L for the symmetric pattern of
`A` (both triangles stored), from the pattern alone (Davis, "Algorithm 849: A concise sparse
Cholesky factorization package", ACM TOMS 31(4), 2005, `ldl_symbolic`).
"""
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

"""
    _ldl_numeric(A, parent, Lnz) -> (Lp, Li, Lx, D, k)

The up-looking LDLᵀ of the symmetric `A` (both triangles stored) on the symbolic analysis of
its pattern (Davis 2005, `ldl_numeric`), in `A`'s number type. `k` is 0, or the first column
whose pivot is not positive (the factor is then incomplete).
"""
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

"""A frame element's global K̂ in `T`, from its positions and section (function barrier)."""
_frame_K_big(buf::_FrameKBuffers{T}, el::Element) where {T} =
    copy(_frame_K_global!(buf, el, T.(collect(el.nodeStart.position)), T.(collect(el.nodeEnd.position)),
                          T.(_frame_section_props(el))...))

"""A shell element's global K̂ in `T`, from its node positions."""
function _shell_K_big(el::ShellTri3, ::Type{T}) where {T}
    X = Matrix{T}(undef, 3, 3)
    for a in 1:3, k in 1:3; X[a, k] = T(el.nodes[a].position[k]); end
    return _shell_K_global(el, X)
end

"""
    _cluster_solve(model, c, lk, F) -> (Ku, r, nU)

The 256-bit re-solve of decided cluster `c` (0107 §4), in the current `BigFloat` precision,
for loads `F = P − Pf` (full length).

- **Block.** U are the cluster's unknowns (§4.1); the block is every frame, shell and spring
  whose G-mapped DOFs touch U or a reaction row's `Gᵀ` row; B, its other free reduced
  coordinates, is held at `model.u`. Element stiffnesses are rebuilt in `BigFloat` from the
  production kernels (`_frame_K_global!`, `_shell_K_global`), G from the positions
  (`_link_coefficient`).
- **Factor.** `K_z,UU x_U = F_z,U − K_z,UB z_B` by a sparse LDLᵀ (no pivoting: K_z,UU is a
  principal submatrix of Asap's SPD reduced stiffness) on CHOLMOD's fill-reducing order of
  the pattern alone (`symbolic`; 3e). Before any 256-bit work, Σc² > `_RECOVERY_WORK`
  throws `AsapAnalysisError(:recovery)`; so does a pivot that is not positive.
- **Outputs**, rounded once: `Ku[:, k] = K̂_e u_e` of member k (global, N and N·m) and
  `r[k] = (Gᵀ(K u − F))[d]` at reaction row `c.reactions[k]` (§4.2, §4.3).
"""
function _cluster_solve(model::Model, c, lk, F::Vector{Float64})
    T = BigFloat
    n = model.nDOFs
    free = model._DOFs
    G, Gt, tie = lk.G, lk.Gt, lk.tie
    rv, gv = rowvals(Gt), rowvals(G)
    U, _ = _cluster_dofs(model, c.members, Gt, tie)
    nU = length(U)
    zpos = zeros(Int, n); zpos[U] = 1:nU                 # U first, then B as met
    onrow = falses(n)                                    # i with G[i, d] ≠ 0, d a reaction row
    for d in c.reactions, q in nzrange(G, d); onrow[gv[q]] = true; end
    touches(gid) = any(d -> onrow[d] || any(k -> zpos[rv[k]] in 1:nU, nzrange(Gt, d)), gid)
    blk = Tuple{Symbol, Int}[]
    for (e, el) in enumerate(model.frame_elements); touches(el.globalID) && push!(blk, (:frame, e)); end
    for (e, el) in enumerate(model.shell_elements); touches(el.globalID) && push!(blk, (:shell, e)); end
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
    work > _RECOVERY_WORK && _throw_recovery(model, c, "post_process!",
        "its 256-bit re-solve needs Σc² = $(work) > $(_RECOVERY_WORK) (|U| = $nU), about " *
        "$(round(work / 4e6; sigdigits = 2)) s at the measured rate; refused before any 256-bit " *
        "work (the backstop of proposal 0107 §3)",
        :work, work)
    # The block in 256 bits: element stiffness K̂, G rows over each element's coordinates.
    buf = _FrameKBuffers(T)
    Kel = Vector{Matrix{T}}(undef, length(blk)); Gel = Vector{Matrix{T}}(undef, length(blk))
    V = T[]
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
        for (a, d) in enumerate(gid), k in nzrange(Gt, d)
            j = rv[k]
            (free[j] && tie[j] == 0) || continue
            Ge[a, findfirst(==(zpos[j]), cs)] = _link_coefficient(model, tie, d, j, T)
        end
        Gel[q] = Ge
    end
    zval = zeros(T, nz)                                  # z: x_U (solved below), z_B = model.u
    for j in zlist; zval[zpos[j]] = T(model.u[j]); end
    rhs = zeros(T, nU)
    for (k, j) in enumerate(U), q in nzrange(G, j)       # F_z,U = (Gᵀ F)[U], G in T
        rhs[k] += _link_coefficient(model, tie, gv[q], j, T) * T(F[gv[q]])
    end
    for (q, cs) in enumerate(coords)
        kz = transpose(Gel[q]) * Kel[q] * Gel[q]
        for (a, za) in enumerate(cs), (b, zb) in enumerate(cs)
            za <= nU || continue
            zb <= nU ? push!(V, kz[a, b]) : (rhs[za] -= kz[a, b] * zval[zb])
        end
    end
    Kuu = sparse(I, J, V, nU, nU)
    Lp, Li, Lx, D, bad = _ldl_numeric(Kuu[perm, perm], parent, Lnz)
    bad == 0 || _throw_recovery(model, c, "post_process!",
        "the 256-bit LDLᵀ of its block has a pivot ≤ 0 at unknown $(U[perm[bad]]), which cannot " *
        "happen while Asap's factor exists (a defect)", :pivot, work)
    x = _ldl_solve!(rhs[perm], Lp, Li, Lx, D)
    zval[perm] = x                                       # U holds coordinates 1:nU
    # Outputs: member end forces K̂_e u_e and reaction rows (Gᵀ(K u − F))[d], rounded once.
    Ku = zeros(12, length(c.members))
    rL = Dict{Int, T}()
    for (q, b) in enumerate(blk)
        f_e = Kel[q] * (Gel[q] * zval[coords[q]])
        gid = gidof(b)
        for (a, d) in enumerate(gid)
            onrow[d] && (rL[d] = get(rL, d, zero(T)) + f_e[a])
        end
        if b[1] === :frame
            k = findfirst(==(b[2]), c.members)
            k === nothing || (Ku[:, k] = Float64.(f_e))
        end
    end
    r = zeros(length(c.reactions))
    for (k, d) in enumerate(c.reactions)
        s = zero(T)
        for q in nzrange(G, d)
            i = gv[q]
            s += _link_coefficient(model, tie, i, d, T) * (get(rL, i, zero(T)) - T(F[i]))
        end
        r[k] = Float64(s)
    end
    return Ku, r, nU
end

# -----------------------------------------------------------------------------
# 4. Route, and the guards
# -----------------------------------------------------------------------------

"""Overwrite the end forces of the solved clusters' members, `forces = R·(K̂_e u_e + Q)`, in
`post_process_elements!`'s order (0107 §5.1)."""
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

"""The P-Δ guard (0107 §6, register A-1086): throws `AsapAnalysisError(:recovery)` when the
live record of the first-order state has a solved cluster. A model whose clusters are all
skipped runs."""
function _check_no_solved_cluster(model::Model, who::String)
    rec = _live_recovery(model)
    rec === nothing && return nothing
    for c in rec.clusters
        c.solved && _throw_recovery(model, c, who, _RECOVERY_GUARD, :pdelta, NaN)
    end
    return nothing
end

const _RECOVERY_GUARD = "second-order analysis with a near-rigid member: outside 0107's scope (A-1086)"

"""
    _check_no_near_rigid(model, f, basis)

The guard of `recovery_map` on a factor with a K_G or with `geometric_stiffness` (0107 §6,
critic R3-1; register A-1086): per basis column, the flag of §3 on `U = solve(f, F_basis)`
at that column's load scale (a zero-load column is skipped, B3), and the decision pass on
`f`; throws `AsapAnalysisError(:recovery)` when a cluster would be solved.
"""
function _check_no_near_rigid(model::Model, f::StiffnessFactor,
                              basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    isempty(basis) && return nothing
    U = full_displacements(f, solve(f, load_matrix(model, f, basis)))
    n = model.nDOFs
    p = Vector{Float64}(undef, n); pf = Vector{Float64}(undef, n); z0 = zeros(n)
    buf = Vector{Float64}(undef, 12)
    for (j, loads) in enumerate(basis)
        F = copy(_basis_rhs!(p, pf, loads, buf, nothing))     # p − pf, full length
        Fr, Mr = _recovery_scales(model, F, z0)
        Fr > 0 || continue
        u = view(U, :, j)
        _any_flagged(model, u, Fr, Mr) || continue
        for c in _recovery_decide(model, u, F, f, Fr, Mr)
            c.solve && _throw_recovery(model, c, "recovery_map", _RECOVERY_GUARD, :geometric, NaN)
        end
    end
    return nothing
end

"""The one 0107 refusal, `AsapAnalysisError(:recovery, …)`, naming the cluster's member of
largest β. `data`: `(reason, members, β, e, floor, work)` (see `ANALYSIS_ERROR_KINDS`)."""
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
