# =============================================================================
# Recovery at near-rigid members (proposal 0107, register A-1083)
# =============================================================================
#
# Next to a member much stiffer than its neighbours that moves rigidly, Asap's recovery
# K_e u_e cancels and loses about ε·|K_e||u_e| (Higham 2002, §3.5). 0107: flag (§3), decide
# per cluster in Float64 (§3), re-solve the decided clusters in 256 bits (§4), route their
# end forces and reaction rows (§5.1). Every other output stays Asap's, bitwise.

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

"""`(F_ref, M_ref)` of 0107 §3 for the loads `p − pf` (N, N·m); ℓ from `_eq_model_box`."""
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

"""`model._recovery` if written at the current edit counts, else `nothing` (0107 §5.1)."""
@inline function _live_recovery(model::Model)
    rec = model._recovery
    (rec === nothing || rec.edits != _counts(model._log)) && return nothing
    return rec
end

"""What `post_process!` writes into `model._recovery` (0107 §3–§4): `nothing` unless a member
flags. `f`: the factor of `u` (`nothing`: factored here, only when a member flags)."""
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
    _cluster_solve(model, c, lk, F) -> (Ku, r, nU)

The 256-bit re-solve of cluster `c` (0107 §4) in the current `BigFloat` precision: the block
of elements touching U or a reaction row, rebuilt from the production kernels, B held at
`model.u`, a sparse LDLᵀ on CHOLMOD's order of the pattern, the backstop before any 256-bit
work. `Ku[:, k] = K̂_e u_e` of member k and `r[k]` at reaction row k, rounded once.
"""
function _cluster_solve(model::Model, c, lk, F::Vector{Float64})
    T = BigFloat
    n = model.nDOFs
    free = model._DOFs
    G, Gt, tie = lk.G, lk.Gt, lk.tie
    rv, gv = rowvals(Gt), rowvals(G)
    vt, vg = nonzeros(Gt), nonzeros(G)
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
            Ge[a, findfirst(==(zpos[j]), cs)] = T(vt[k])
        end
        Gel[q] = Ge
    end
    zval = zeros(T, nz)                                  # z: x_U (solved below), z_B = model.u
    for j in zlist; zval[zpos[j]] = T(model.u[j]); end
    rhs = zeros(T, nU)
    for (k, j) in enumerate(U), q in nzrange(G, j)       # F_z,U = (Gᵀ F)[U]
        rhs[k] += T(vg[q]) * T(F[gv[q]])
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
            s += T(vg[q]) * (get(rL, i, zero(T)) - T(F[i]))
        end
        r[k] = Float64(s)
    end
    return Ku, r, nU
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

"""The guard of `recovery_map` with a K_G (0107 §6, A-1086): per non-zero basis column (B3),
throws when the decision pass would solve a cluster."""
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
