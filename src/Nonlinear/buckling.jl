#=
Buckling Analysis
=================

Frame models (proposal 0062 §4): the n smallest load factors λ > 0 with

    K(λ) φ = 0,     K(λ) = S + Σ_frames ΔK_e(λ N⁰_e) + λ K_G,shell + λ H_links,

N⁰_e the axial forces of the first-order state, ΔK_e the exact stiffness change of the
stability-function element (`stability_functions.jl`), H_links the rigid links' own term at
the first-order link forces (`_link_kg`, proposal 0061 Q2), all reduced through the links. K is transcendental in λ: roots are
isolated by the Wittrick–Williams count J(λ) = J₀(λ) + s{K(λ)} (Wittrick & Williams 1971,
eq. (19) p. 273; 0062 §4.2) and polished by a bracketed Newton step (§4.3); the starting
estimates are the linear pencil (K + λ K′(0))φ = 0, today's first-order K_G, whose roots
bound the exact ones from above (Ritz, 0062 A.7). A model without frame elements has
K(λ) = S + λ K_G exactly, so the pencil is its exact problem and is solved alone.

The eigenvalues λ are the buckling load factors - multipliers on the current
load level at which the structure becomes unstable.

Interpretation:
- λ > 1.0: Structure is stable under current loads
- λ < 1.0: Structure will buckle before reaching current load level
- λ = 1.0: Structure is at critical load

References:
- Cook et al. "Concepts and Applications of FEA" Ch. 14
- AISC 360-16 Appendix 7 (Direct Analysis Method)
=#

using LinearAlgebra: eigen, Symmetric, dot, norm, cholesky
using SparseArrays: nnz

"""
    _first_order_state!(model, who)

The first-order (linear) state that `solve_buckling!` and `solve_pdelta!` start from, on
the pure path (docs/solve_plan.md §5.2; register A-14): factor S on the free DOFs
(`factor_stiffness`, shells kept), solve U = S⁻¹(P − Pf) by `solve(f, F)`, and
write `model.u` (m, rad), `model._compliance` and the post-processed element forces and
reactions: the operations of the legacy writer's `solve!` (deleted, 0067 D14) in its
order. The factor is not kept. Through the model's rigid links (proposal
0061 §3.1) the load is `(Gᵀ(P − Pf))[dofs]` and `u = G u_r`. Processes the model first if
needed. `who` names the public caller in its refusals (the stale-edit message).
"""
function _first_order_state!(model::Model, who::String)
    model._processed || process!(model)
    _check_synced(model._log, _LOADS, who)     # before the factor, so its refusal names `who`
    f = factor_stiffness(model)
    red = _reduction(f)
    F = vec(_reduce(red, reshape(model._P .- model._Pf, :, 1)))
    U = solve(f, F)
    model._compliance = dot(U, F)
    model.u = vec(_expand(red, reshape(U, :, 1), model.nDOFs))
    _mark_u_solved!(model)
    _post_process!(model, :all, f)
    return nothing
end

"""The K_G of the buckling pencils (the linear term in λ): the frames' first-order
`N·∂ΔK_e/∂N|₀` and the shells' K_G of the first-order state, and the links' own term at its
link forces ([`_first_order_link_kg`](@ref))."""
function _first_order_kg(model::Model)
    Kg = _assemble_geometric_stiffness(model, false; first_order = true)
    H = _first_order_link_kg(model)
    return H === nothing ? Kg : Kg + H
end

"""The links' own geometric stiffness ([`_link_kg`](@ref), 0061 Q2, A-765) at the link
forces of the first-order state, `c = S u − (P − Pf)`: at load factor λ they are λc, so the
term is linear in λ, with K_G."""
_first_order_link_kg(model::Model) =
    model._T === nothing ? nothing : _link_kg(model, model.S * model.u .- (model._P .- model._Pf))

# =============================================================================
# Core Eigenvalue Solve
# =============================================================================

"""
Internal helper: solve the buckling eigenvalue problem of `model.S` and `Kg` on the free
DOFs for up to `n_requested` modes (the linear pencil: exact when K is linear in λ, the
starting estimates of the exact frame solve otherwise), through the model's rigid links
(`TᵀST`, `TᵀKgT`, `φ = Tφ_r`; proposal 0061 §3.1). Returns a `BucklingResult`.
"""
function _solve_buckling_eigen(model::Model, Kg::AbstractMatrix{Float64}, n_requested::Int)
    eigvals, eigvecs, bound, cnt, _ = _buckling_pencil(model, Kg, n_requested)
    if isempty(eigvals)
        @warn "No valid buckling modes found"
        return BucklingResult(Float64[], zeros(model.nDOFs, 0), Int[], bound, cnt)
    end
    n = length(eigvals)
    mode_shapes_full = _expand(_eigen_reduction(model), eigvecs, model.nDOFs)
    _normalize_modes!(mode_shapes_full)
    return BucklingResult(eigvals, mode_shapes_full, zeros(Int, n), bound, cnt)
end

"""Normalize each column to unit maximum displacement (a zero column, a member's own mode,
stays zero)."""
function _normalize_modes!(Φ::Matrix{Float64})
    for i in axes(Φ, 2)
        max_val = mapreduce(abs, max, @view Φ[:, i])
        if max_val > 1e-10
            Φ[:, i] ./= max_val
        end
    end
    return Φ
end

"""The buckling cutoff's fraction of the spectral radius (0066 §2.4): μ below
`_BUCKLING_MU_CUT`·ρ is round-off, its λ = 1/μ not a buckling factor."""
const _BUCKLING_MU_CUT = 1e-10

"""
    _buckling_pencil(model, Kg, n) -> (λ, Φ_free, bound, count, λmax)

The up to `n` smallest positive load factors of the pencil `(S + λ Kg)φ = 0` on the free DOFs
and their eigenvectors (free DOFs, columns, S-orthonormal), sorted, with their certificate:
exactly `count` load factors lie in (0, `bound`). Through the model's rigid links the pencil is
`(TᵀST, TᵀKgT)` on the DOFs no link ties (`_eigen_reduction`, 0061 §3.1) and the vectors are on
those DOFs. Throws an `ArgumentError` (0067 R-2) unless `1 ≤ n ≤` those DOFs.

The certified sparse solve (proposal 0066 §2.4): on the stiffness factor, C = L⁻¹(−Kg)L⁻ᵀ has
μ = 1/λ, compression μ > 0 and tension μ < 0. A factor above λ_max = 1/μ_cut, μ_cut =
`_BUCKLING_MU_CUT`·ρ (ρ the spectral radius of C, the largest tension or compression effect), is
round-off, not buckling. The count of `S + λ_max Kg` (SSIDS) gives the number of factors below
λ_max: none returns an empty result certified "no load factor in (0, λ_max)"; fewer than `n`
returns those, with that bound. `Kg = 0` returns `(Inf, 0)`. A stiffness that is not
positive definite throws at the factor (fail loudly). `λmax` is returned too (`Inf` when
`Kg = 0`): the exact frame solve's round-off cutoff ([`_buckling_upper`](@ref)).
"""
function _buckling_pencil(model::Model, Kg::AbstractMatrix{Float64}, n_requested::Int)
    _check_synced(model._log, _VALUES, "solve_buckling!")   # S and K_G hold the inputs (0060)
    red = _eigen_reduction(model)
    n_free = length(red.dofs)
    n_free == 0 && throw(ArgumentError("solve_buckling!: the model has no free DOFs (every DOF is " *
                                       "fixed or tied); it cannot buckle."))   # 0067 R-2 (i)
    1 <= n_requested <= n_free || throw(ArgumentError(
        "solve_buckling!: n = $n_requested, but the pencil has $n_free free DOFs (not tied by a " *
        "link); ask for 1 to $n_free."))
    # 0067 R-9: a pencil whose K is not positive definite throws :indefinite, `data` (;);
    # the factor's own message, which names the DOFs, is kept
    f = try
        factor_stiffness(model)
    catch err
        err isa AsapAnalysisError && err.kind in (:mechanism, :indefinite) || rethrow()
        throw(AsapAnalysisError(:indefinite, "solve_buckling!: the stiffness on the free DOFs " *
            "is not positive definite, so the buckling pencil cannot be solved: " * err.message, (;)))
    end
    K_r = _reduce_pencil(red, model.S)
    B = sparse(-_reduce_pencil(red, Kg))
    none = (Float64[], zeros(n_free, 0))
    ρ = _spectral_radius(f._F, B, "solve_buckling!")
    ρ == 0 && return none..., Inf, 0, Inf                  # no geometric stiffness at all
    λmax = 1 / (_BUCKLING_MU_CUT * ρ)
    νtop = _with_inertia_data(() -> _inertia_count(K_r .- λmax .* B, "solve_buckling!",
                                                   _stiffness_scale(K_r, "solve_buckling!")),
                              _eig_data(:inertia, 0, -1, λmax))
    νtop == 0 && return none..., λmax, 0, λmax             # nothing compressed below λ_max
    return _certified_lowest(f._F, K_r, B, min(n_requested, νtop), λmax, νtop, "solve_buckling!")..., λmax
end

# =============================================================================
# Buckling Analysis
# =============================================================================

"""
    solve_buckling!(model; n=6) -> BucklingResult

Perform linear buckling analysis to find critical load factors and mode shapes.

Solves the eigenvalue problem: (K + λ·Kg)φ = 0

# Arguments
- `model`: Structural model
- `n::Int`: Number of buckling modes to compute (default: 6)

# Returns
- `BucklingResult`: Contains load factors and mode shapes

# Prerequisites
- Model must have loads applied
- Static analysis is automatically run to get internal forces for Kg

# Example
```julia
# Cantilever column under axial load
model = Model(nodes, columns, [NodeForce(top_node, [0, 0, -P])])
result = solve_buckling!(model; n=4)

# Check stability
if result.load_factors[1] > 1.0
    println("Column is stable under load P")
else
    println("Column will buckle at ", result.load_factors[1], " × P")
end

```

# Notes
- Only positive eigenvalues are returned (compression buckling modes)
- Mode shapes are normalized to unit maximum
- For accuracy, use sufficient mesh refinement in slender members
"""
function solve_buckling!(model::Model; n::Int = 6)
    _first_order_state!(model, "solve_buckling!")  # processes the model first if needed
    # Without frame elements K(λ) = S + λK_G exactly: the pencil is the problem (0062 §4).
    isempty(model.frame_elements) &&
        return _solve_buckling_eigen(model, _first_order_kg(model), n)
    return _exact_buckling(model, n)
end

"""
    solve_buckling!(model::Model, σ_uniform::Vector{Float64}; n=6) -> BucklingResult

Perform linear buckling analysis with prescribed uniform membrane forces.

This is useful for validation against analytical solutions where you know
the stress state (e.g., uniform compression).

# Arguments
- `model::Model`: Processed shell-only model (must have BCs applied via node.dof; a frame
  element throws, see `assemble_geometric_stiffness(model, σ_uniform)`)
- `σ_uniform::Vector{Float64}`: [Nxx, Nyy, Nxy] membrane forces [N/m] in each element's
  material frame (x = `material_axis` or global X, projected; z on the `reference_normal`
  side; see [`ShellTri3`](@ref)), so the same state on every element of a plane
  - Nxx < 0 for compression in x
  - Nyy < 0 for compression in y
- `n::Int`: Number of buckling modes to compute (default: 6)

# Returns
- `BucklingResult`: Contains load factors and mode shapes

# Example
```julia
# Simply supported square plate under uniform uniaxial compression
# Analytical Ncr = 4π²D/a² for square plate

D = E * t^3 / (12 * (1 - ν^2))
Ncr_analytical = 4 * π^2 * D / a^2

# Apply unit compression and find load factor
σ_unit = [-1.0, 0.0, 0.0]  # Unit compression in x
result = solve_buckling!(model, σ_unit; n=4)

# Critical load is λ * |σ_unit|
Ncr_computed = result.load_factors[1] * 1.0
```
"""
function solve_buckling!(model::Model, σ_uniform::Vector{Float64}; n::Int = 6)
    model._processed || process!(model)
    _check_synced(model._log, _VALUES, "solve_buckling!")   # S and K_G hold the inputs (0060)
    return _solve_buckling_eigen(model, assemble_geometric_stiffness(model, σ_uniform), n)
end

# =============================================================================
# Exact frame buckling: K(λ)φ = 0 (proposal 0062 §4)
# =============================================================================

"""Relative width of a converged root's bracket, and the relative step off a root or a pole
for a count (0062 §4.2, §4.3; ENGINEERING JUDGMENT, fixed by T3 and T7)."""
const _BUCKLING_TAU = 1e-12

"""
The bordering threshold θ of the exact frame solve (0066 §9c.3; user decision 24 Dec 2026):
a slot's term is bordered at λ when |D(λ)| ≥ θ·EI/L, i.e. |d| ≤ (EI/L)/θ, d = −(EI/L)²/D.
ENGINEERING JUDGMENT: it picks which of two exact forms is factored and enters no root's
value; the critic's 256-bit check found every θ from about 4 to 1e4 exact. θ ≥ 4 keeps small
t, where D_s ≈ EI/L, D_a ≤ 3EI/L and κ ≤ 3EI/(4L), out of the border.
"""
const _BUCKLING_BORDER_THETA = 100.0

"""
The border slots of the exact frame solve (0066 §9c.3): one per term of each plane of a
compressed frame element (N⁰ < 0) whose natural vector v survives on the reduced DOFs,
‖T_fᵀ v_f‖ > `_BUCKLING_RANK_CUT`·‖v‖ (below that the column is rounding in R, a zero column) —
term 1 `D_s a aᵀ` and term 2 `D_a b bᵀ` of a `FixedFixed` plane, term 1 `κ e eᵀ` of a plane
with one end released ([`_plane_vector`](@ref)); none for both ends released (no K term).
`V` holds each slot's v on the reduced DOFs (`T_fᵀ` of Rᵀ Teᵀ v on the free DOFs), `k` its
EI/L, and `at[e][p][term]` the slot of element e's plane p term (0 none). The slots are
candidates; B has a row only for those active so far (`_BucklingProblem.rows`), and an inactive
slot among them is decoupled (v = 0, d = +k).
"""
struct _BucklingBorder
    elem::Vector{Int}
    plane::Vector{Int}
    term::Vector{Int}
    k::Vector{Float64}
    V::SparseMatrixCSC{Float64, Int}
    Vf::SparseMatrixCSC{Float64, Int}           # the same on the free DOFs, before T_fᵀ
    at::Vector{NTuple{2, NTuple{2, Int}}}
end

function _BucklingBorder(model::Model, N0::Vector{Float64}, free::Vector{Int},
                         T::Union{Nothing, SparseMatrixCSC{Float64, Int}})
    els = model.frame_elements
    fpos = zeros(Int, model.nDOFs)
    fpos[free] = 1:length(free)
    elem, plane, term, k = Int[], Int[], Int[], Float64[]
    Ir, Jr, Vr, If, Jf, Vfv = Int[], Int[], Float64[], Int[], Int[], Float64[]   # V, V_f by triplets
    at = fill(((0, 0), (0, 0)), length(els))
    for (e, el) in enumerate(els)
        N0[e] < 0 || continue
        s = [[0, 0], [0, 0]]
        for p in 1:2, t in 1:2
            v = _border_vector(el, p, t)
            v === nothing && continue
            vf = sparsevec([fpos[g] for (i, g) in enumerate(el.globalID) if fpos[g] > 0 && v[i] != 0],
                           [v[i] for (i, g) in enumerate(el.globalID) if fpos[g] > 0 && v[i] != 0],
                           length(free))
            vr = dropzeros!(T === nothing ? vf : sparsevec(transpose(T) * vf))
            norm(vr) > _BUCKLING_RANK_CUT * norm(v) || continue   # zero on the reduced DOFs: no pole of K
            push!(elem, e); push!(plane, p); push!(term, t)
            push!(k, _frame_EI(el)[p] / el.length)
            j = length(elem)
            append!(Ir, SparseArrays.nonzeroinds(vr)); append!(Vr, nonzeros(vr)); append!(Jr, fill(j, nnz(vr)))
            append!(If, SparseArrays.nonzeroinds(vf)); append!(Vfv, nonzeros(vf)); append!(Jf, fill(j, nnz(vf)))
            s[p][t] = j
        end
        at[e] = ((s[1][1], s[1][2]), (s[2][1], s[2][2]))
    end
    nr = T === nothing ? length(free) : size(T, 2)
    V = sparse(Ir, Jr, Vr, nr, length(elem))
    Vf = sparse(If, Jf, Vfv, length(free), length(elem))
    return _BucklingBorder(elem, plane, term, k, V, Vf, at)
end

"""The global 12-vector `Rᵀ Teᵀ v` of term `t` of plane `p` of a frame element
([`_plane_vector`](@ref) on (v₁, ψ₁, v₂, ψ₂), ψ = s·θ), at length `L` and rotation `Rm`
(the element's own, or dual ones carrying a seed); `nothing` when the release has no such
term (both ends released, or term 2 of a released plane)."""
function _border_vector(el::FrameElement{R}, p::Int, t::Int, L = el.length, Rm = el.R) where {R}
    (R <: Union{FreeFree, Joist} || (R !== FixedFixed && t == 2)) && return nothing
    d, s = p == 1 ? ((2, 6, 8, 12), 1) : ((3, 5, 9, 11), -1)
    w = _plane_vector(R, L, t)
    v = zeros(typeof(w[1]), 12)
    for i in 1:4
        v[d[i]] = (i == 2 || i == 4 ? s : 1) * w[i]
    end
    if el isa Element && has_eccentricity(el)
        v = transpose(_offset_Te!(Matrix{Float64}(undef, 12, 12), el, "geometric stiffness")) * v
    end
    return transpose(Rm) * v
end

"""
    _border_d(el, p, t, N; deriv = false) -> d

The border pivot of term `t` of plane `p` at the axial force `N` (0066 §9c.3), `d = −k²/D`
with k = EI/L, from closed forms that stay finite at the term's pole: with q = 1/f
(`tan t/t` beyond the series radius), `d = −k q` (D_s), `−k(h + c)` (D_a), `−k(q + h + c)`
(κ, one end released: −k²(1/D_s + 1/D_a)). With `deriv` its derivative in N: `q′ = (1 + z q²
− q)/(2z)` (beyond the series radius, from f′ of [`_stability_fhg_dz`](@ref); −f′/f² on it),
times z′ = dz/dN.
"""
_border_d(el::FrameElement{R}, p::Int, t::Int, N::Float64, deriv::Bool) where {R} =
    _border_d(R, _frame_EI(el)[p], el.length, _shear_params(el)[p], N, t, deriv)

function _border_d(::Type{R}, EIp, L, Φp, N, t::Int, deriv::Bool) where {R<:Release}
    k, c = EIp / L, Φp / 3
    r = _engesser_ratio(EIp, L, Φp, N)
    z = -N * L^2 / (4 * EIp * r)
    f, h, g = _stability_fhg(z)
    ser = z <= _STAB_SERIES_RADIUS
    q = !ser ? (τ = sqrt(z); tan(τ) / τ) : 1 / f
    ws, wa = R === FixedFixed ? (t == 1 ? (1, 0) : (0, 1)) : (1, 1)
    deriv || return -k * (ws * q + wa * (h + c))
    f′, h′ = _stability_fhg_dz(z, f, h, g)
    q′ = !ser ? (1 + z * q^2 - q) / (2z) : -f′ / f^2
    z′ = -L^2 / (4 * EIp * r^2)
    return -k * (ws * q′ + wa * h′) * z′
end


"""The step limit of the exact search's loops, which their `:nonconvergence` errors report
(`steps`): Newton or bisection steps isolating a root (`_newton_root!`). ENGINEERING JUDGMENT;
no fixture reaches the limit."""
const _BUCKLING_MAX_STEPS = 200


"""
The reference state of the exact buckling solve (0062 §4.1): the model after its
first-order state, each frame element's axial force `N0` (the most compressive end,
[`_element_axial_force`](@ref)), the free DOFs, the shells' K_G on the free DOFs (`Kgs`, linear in λ), and
`λmax = min S_e/|N⁰_e|` over the compressed shear-flexible planes (Inf without one; no
count exists at or past it, §4.2 item 3). With rigid links (proposal 0061 §3.1) K(λ) is
reduced to `T_fᵀ K(λ) T_f`, `T_f = G[free, dofs]` (`T`; `nothing` without links), on the
DOFs no link ties (`dofs`; the free DOFs without links), and the count, the factors and the
modes are on those: `J₀` counts each member clamped at its nodes, which the constraint keeps
(Wittrick & Williams 1971 p. 273: the count holds for the reduced stiffness).
"""
struct _BucklingProblem{M<:Model}
    model::M
    N0::Vector{Float64}
    free::Vector{Int}
    dofs::Vector{Int}
    G::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    T::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    Kgs::SparseMatrixCSC{Float64, Int}
    λmax::Float64
    # K(λ)'s fixed sparsity pattern on the free DOFs (S ∪ the frame blocks ∪ K_G,shell), the
    # values of S and K_G,shell on it, and each frame entry's slot (column e: entry (i, j) of
    # element e at 12(j − 1) + i; 0 restrained)
    colptr::Vector{Int}
    rowval::Vector{Int}
    Snz::Vector{Float64}
    Kgnz::Vector{Float64}
    slot::Matrix{Int}
    border::_BucklingBorder
    # B(λ)'s pattern (0066 §9c.3): its border rows, the slots active at a count so far in the
    # order they joined (row r is slot rows[r]; grown by `_buckling_B`, never shrunk or
    # reordered), and the same set as a mask (`_buckling_count` re-analyses when the pattern
    # has outgrown the search's SSIDS analysis)
    rows::Vector{Int}
    pat::BitVector
    # the SSIDS scaling on the reduced DOFs (0066 §2.7 D5): 1/√ of the reference stiffness's
    # diagonal, T_fᵀ S T_f (positive definite, checked above)
    scale::Vector{Float64}
end

function _BucklingProblem(model::Model)
    _check_solved(model, "solve_buckling!")   # S, K_G and N⁰ (element.forces) hold the inputs (0060 §2.7a)
    free = model._freeDOFs
    isempty(free) && throw(ArgumentError("solve_buckling!: the model has no free DOFs (every DOF " *
                                         "is fixed or tied); it cannot buckle."))   # 0067 R-2 (i)
    N0 = Float64[_element_axial_force(el.forces) for el in model.frame_elements]   # forces: concrete field
    I, J, V = _kg_contributions(324 * length(model.shell_elements))
    _push_shells_Kg!(I, J, V, model.shell_elements, model)
    Kgs = sparse(I, J, V, model.nDOFs, model.nDOFs)
    H = _first_order_link_kg(model)                  # the links' own term (0061 Q2, A-765)
    Kgs = (H === nothing ? Kgs : Kgs + H)[free, free]
    λmax = Inf
    for (e, el) in enumerate(model.frame_elements)
        λmax = min(λmax, _engesser_limit(el, N0[e])::Float64)
    end
    S = model.S[free, free]
    red = _eigen_reduction(model)
    G = red.G
    T = G === nothing ? nothing : G[free, red.dofs]
    # J(0) = 0: K(0) = S positive definite, else localised
    Sr = T === nothing ? S : _link_reduce(T, S)
    _factor_spd(Symmetric(Sr), model, red.dofs, false)
    colptr, rowval, Snz, Kgnz, slot = _buckling_pattern(model, free, S, Kgs)
    bd = _BucklingBorder(model, N0, free, T)
    return _BucklingProblem(model, N0, free, red.dofs, red.G, T, Kgs, λmax, colptr, rowval, Snz, Kgnz,
                            slot, bd, Int[], falses(length(bd.elem)),
                            _stiffness_scale(Sr, "solve_buckling!"))
end

"""`T_fᵀ A T_f` (0061 §3.1): `A` on the free DOFs reduced by the links' map."""
_link_reduce(T::SparseMatrixCSC{Float64, Int}, A::SparseMatrixCSC{Float64, Int}) = transpose(T) * A * T

"""K(λ)'s pattern on the free DOFs and the slots of `_BucklingProblem` (see its fields)."""
function _buckling_pattern(model::Model, free::Vector{Int}, S::SparseMatrixCSC{Float64, Int},
                           Kgs::SparseMatrixCSC{Float64, Int})
    nf = length(free)
    fpos = zeros(Int, model.nDOFs)
    fpos[free] = 1:nf
    els = model.frame_elements
    I, J = Int[], Int[]
    for el in els, j in 1:12, i in 1:12
        p, q = fpos[el.globalID[i]], fpos[el.globalID[j]]
        p > 0 && q > 0 && (push!(I, p); push!(J, q))
    end
    Si, Sj, _ = findnz(S)
    Gi, Gj, _ = findnz(Kgs)
    P = sparse(vcat(I, Si, Gi), vcat(J, Sj, Gj), zeros(length(I) + length(Si) + length(Gi)), nf, nf)
    at(p, q) = P.colptr[q] - 1 + searchsortedfirst(view(P.rowval, P.colptr[q]:P.colptr[q + 1] - 1), p)
    Snz, Kgnz = zeros(nnz(P)), zeros(nnz(P))
    for (A, out) in ((S, Snz), (Kgs, Kgnz)), q in 1:nf, k in nzrange(A, q)
        out[at(A.rowval[k], q)] = A.nzval[k]
    end
    slot = zeros(Int, 144, length(els))
    for (e, el) in enumerate(els), j in 1:12, i in 1:12
        p, q = fpos[el.globalID[i]], fpos[el.globalID[j]]
        p > 0 && q > 0 && (slot[12(j - 1) + i, e] = at(p, q))
    end
    return P.colptr, P.rowval, Snz, Kgnz, slot
end

"""The load factor at which the element's axial force `λN⁰` reaches its shear stiffness
`S = 12EI/(ΦL²)` in a plane (1 + λN⁰/S = 0, §4.2 item 3); Inf in tension or without shear."""
function _engesser_limit(el::Element, N0::Float64)
    N0 < 0 || return Inf
    EI, Φ = _frame_EI(el), _shear_params(el)
    λ = Inf
    for p in 1:2
        Φ[p] > 0 && (λ = min(λ, 12 * EI[p] / (Φ[p] * el.length^2) / -N0))
    end
    return λ
end

"""The member's own count J₀ at the axial force `N` ([`_member_J0`](@ref))."""
_element_J0(el::Element{R}, N::Float64) where {R} =
    _member_J0(R, el.length, N, _frame_EI(el), _shear_params(el))

"""
    _on_release(f, el) -> f(el)

`f(el)` with `el` at its concrete type, one branch per release type: the per-element loops of
the buckling solve run over the model's abstract frame vector, and a dynamic call there
boxes its `Float64` arguments and its result (6.4M allocations per `solve_buckling!` on the
8k-DOF benchmark frame). The elements keep their order and the calls are the same, so the
results are too. A frame element of another type falls through to the dynamic call.
"""
@inline function _on_release(f::F, el::FrameElement) where {F}
    el isa Element{FixedFixed} && return f(el)
    el isa Element{FixedFree} && return f(el)
    el isa Element{FreeFixed} && return f(el)
    el isa Element{FreeFree} && return f(el)
    el isa Element{Joist} && return f(el)
    el isa Element{FixedFreeTorsion} && return f(el)
    el isa Element{FreeFixedTorsion} && return f(el)
    return f(el)
end

"""J₀(λ) = Σ_e J₀,e(λN⁰_e) (0062 §4.2)."""
function _buckling_J0(prob::_BucklingProblem, λ::Float64)
    J = 0
    for (e, el) in enumerate(prob.model.frame_elements)
        N = λ * prob.N0[e]
        J += _on_release(x -> _element_J0(x, N), el)::Int
    end
    return J
end

"""
    _buckling_K(prob, λ; deriv = false) -> SparseMatrixCSC

K(λ) = S + Σ_e ΔK_e(λN⁰_e) + λ K_G,shell on the free DOFs; with `deriv`, K′(λ) =
Σ_e (∂ΔK_e/∂N)(λN⁰_e) N⁰_e + K_G,shell (0062 §4.3). Reduced by the links, `T_fᵀ K T_f`
(0061 §3.1), when the model has any.
"""
function _buckling_K(prob::_BucklingProblem, λ::Float64; deriv::Bool = false,
                     act::Union{Nothing, BitVector} = nothing)
    K = _buckling_K_free(prob, λ; deriv = deriv, act = act)
    return prob.T === nothing ? K : _link_reduce(prob.T, K)
end

"""K(λ) (or K′(λ)) on the free DOFs before the links' reduction (`_buckling_K`); with `act`
(the border slots in A, [`_buckling_B`](@ref)) K_r, the bordered terms taken out."""
function _buckling_K_free(prob::_BucklingProblem, λ::Float64; deriv::Bool = false,
                          act::Union{Nothing, BitVector} = nothing)
    nz = zeros(length(prob.Snz))                     # Σ_e ΔK_e, in element order, on the pattern
    buf = Matrix{Float64}(undef, 12, 12)
    ws = _kg_scratch()
    at = prob.border.at
    on(i) = act !== nothing && i > 0 && act[i]
    for (e, el) in enumerate(prob.model.frame_elements)
        s = at[e]
        mask = ((on(s[1][1]), on(s[1][2])), (on(s[2][1]), on(s[2][2])))
        N0, sl = prob.N0[e], view(prob.slot, :, e)
        _on_release(x -> _add_buckling_Ke!(nz, buf, x, λ, N0, ws, sl, deriv, mask), el)
    end
    vals = deriv ? nz .+ prob.Kgnz : prob.Snz .+ nz .+ λ .* prob.Kgnz
    n = length(prob.free)
    return SparseMatrixCSC(n, n, prob.colptr, prob.rowval, vals)
end

"""ΔK_e(λN⁰) (or, with `deriv`, N⁰·∂ΔK_e/∂N at λN⁰) of one element added into the pattern's
values `nz` at its slots (function barrier over the abstract frame vector, positional so no
keyword call is dispatched)."""
function _add_buckling_Ke!(nz::Vector{Float64}, buf::Matrix{Float64}, el::Element, λ::Float64,
                           N0::Float64, ws, slot::AbstractVector{Int}, deriv::Bool,
                           border::NTuple{2, NTuple{2, Bool}})
    _frame_Kg_global!(buf, el, λ * N0, ws; deriv = deriv, border = border)
    deriv && lmul!(N0, buf)
    @inbounds for k in 1:144
        slot[k] == 0 || buf[k] == 0 || (nz[slot[k]] += buf[k])
    end
    return nothing
end

"""
    _buckling_B(prob, λ; deriv = false) -> (B, nneg)

The bordered matrix of the exact frame solve at λ (0066 §9c.3): the slots in A(λ), |d| ≤
k/θ, each add one row and column,

    B = [K_r   k V_A ]       K_r = K(λ) with the A terms taken out (`_local_ΔK!`'s `border`)
        [k V_Aᵀ diag(d)],

and an inactive slot the decoupled pivot +k. Its Schur complement on the pivots is K(λ), so
s{K} = s{B} − #{A: d < 0} (Haynsworth 1968), `nneg` that number, computed from the same d.
B's border rows are the pattern's slots, `prob.rows`, which this grows to include A(λ), a new
slot appended as the next row: a slot outside it would be an inactive pivot +k with no
coupling, which adds nothing to s{B}, so the count is the same for any pattern ⊇ A(λ) (§9c.3).
With `deriv`, B′(λ) on the same rows: K_r′ (the bordered terms constant), zero border,
d′ = N⁰ dd/dN on A; it follows a count at the same λ, so A(λ) is already in the pattern.
Without slots or with an empty pattern, B = K(λ).
"""
function _buckling_B(prob::_BucklingProblem, λ::Float64; deriv::Bool = false)
    bd = prob.border
    m = length(bd.elem)
    act, dv = _border_state(prob, λ, deriv)
    K = _buckling_K(prob, λ; deriv = deriv, act = act)
    m == 0 && return K, 0
    nneg = deriv ? 0 : count(i -> act[i] && dv[i] < 0, 1:m)
    for i in 1:m
        (act[i] && !prob.pat[i]) || continue
        deriv && error("_buckling_B: slot $i is active at λ = $λ but not in B's pattern (B′ " *
                       "is taken after a count at the same λ, 0066 §9c.3)")
        push!(prob.rows, i)
        prob.pat[i] = true
    end
    rows = prob.rows
    isempty(rows) && return K, nneg
    W = deriv ? spzeros(size(K, 1), length(rows)) : _border_W(bd.V, rows, i -> act[i] ? bd.k[i] : 0.0)
    return [K W; transpose(W) spdiagm(0 => dv[rows])]::SparseMatrixCSC{Float64, Int}, nneg
end

"""The columns `rows` of `V` in that order, column j scaled by `s(j)` (a stored zero where
s(j) = 0): B's coupling block ([`_buckling_B`](@ref))."""
function _border_W(V::SparseMatrixCSC{Float64, Int}, rows::Vector{Int}, s)
    colptr = ones(Int, length(rows) + 1)
    for (r, j) in enumerate(rows)
        colptr[r + 1] = colptr[r] + length(nzrange(V, j))
    end
    rowval, nzval = Vector{Int}(undef, colptr[end] - 1), Vector{Float64}(undef, colptr[end] - 1)
    for (r, j) in enumerate(rows)
        sj = s(j)
        for (q, k) in zip(colptr[r]:(colptr[r + 1] - 1), nzrange(V, j))
            rowval[q] = V.rowval[k]; nzval[q] = sj * V.nzval[k]
        end
    end
    return SparseMatrixCSC(size(V, 1), length(rows), colptr, rowval, nzval)
end

"""The border's state at λ (0066 §9c.3), the one place A(λ) is decided: `act[i]` when slot i's
|d| ≤ k/θ, and the pivots of B(λ), d on A and +k off it; with `deriv` their λ-derivatives
N⁰ dd/dN on A and 0 off it (on the same A)."""
function _border_state(prob::_BucklingProblem, λ::Float64, deriv::Bool = false)
    bd = prob.border
    m = length(bd.elem)
    act = falses(m)
    dv = zeros(m)
    for i in 1:m
        e = bd.elem[i]
        p, t, N0, k = bd.plane[i], bd.term[i], prob.N0[e], bd.k[i]
        act[i], dv[i] = _on_release(x -> _slot_pivot(x, p, t, N0, λ, k, deriv),
                                    prob.model.frame_elements[e])::Tuple{Bool, Float64}
    end
    return act, dv
end

"""One slot's (active, pivot) for [`_border_state`](@ref) (function barrier)."""
function _slot_pivot(el::Element, p::Int, t::Int, N0::Float64, λ::Float64, k::Float64, deriv::Bool)
    d = _border_d(el, p, t, λ * N0, false)
    on = abs(d) <= k / _BUCKLING_BORDER_THETA
    return on, !on ? (deriv ? 0.0 : k) : deriv ? N0 * _border_d(el, p, t, λ * N0, true) : d
end

"""SSIDS's analysis of B(λ)'s pattern (K(λ)'s on the DOFs no link ties, bordered by the
pattern's slots `prob.rows`, [`_buckling_B`](@ref)), reused at every λ until the pattern grows
(0066 §2.5, §9c.3): its size is `length(prob.dofs) + length(prob.rows)` at the analysis."""
function _buckling_ldl(prob::_BucklingProblem)
    n = length(prob.free)
    P = SparseMatrixCSC(n, n, prob.colptr, prob.rowval, ones(length(prob.rowval)))
    P = prob.T === nothing ? P : _link_reduce(prob.T, P)
    m = length(prob.rows)
    m == 0 && return _ssids_analyse(P, "solve_buckling!", prob.scale)
    W = _border_W(prob.border.V, prob.rows, _ -> 1.0)
    return _ssids_analyse([P W; transpose(W) sparse(1.0I, m, m)], "solve_buckling!", _buckling_scale(prob))
end

"""B(λ)'s SSIDS scaling (0066 §2.7 D5): the reduced DOFs' `prob.scale`, and 1/√k for each
border row (its pivot's own scale, d = +k off A)."""
_buckling_scale(prob::_BucklingProblem) =
    [prob.scale; inv.(sqrt.(prob.border.k[prob.rows]))]

"""Re-analyse the search's factor `F` in place for B's grown pattern ([`_buckling_ldl`](@ref)):
a count depends on λ alone for any pattern ⊇ A(λ) (§9c.3), so every count and bracket taken
before stays valid; only the factor's pattern changes."""
function _buckling_reanalyse!(F::_SsidsLDL, prob::_BucklingProblem)
    G = _buckling_ldl(prob)
    F.n, F.colptr, F.rowval, F.ptr, F.row, F.val = G.n, G.colptr, G.rowval, G.ptr, G.row, G.val
    F.scale = G.scale
    F.num_neg = -1    # no factor yet on the new analysis: `F \ b` refuses until one
    F.akeep, G.akeep = G.akeep, F.akeep
    F.fkeep, G.fkeep = G.fkeep, F.fkeep
    _ssids_free!(G)   # G now holds F's old analysis and factor
    return F
end

"""The count J(λ) = J₀(λ) + s{K(λ)} = J₀(λ) − #{A: d < 0} + s{B(λ)} (s the number of
negative eigenvalues, SSIDS's inertia of the sparse B(λ) on the analysis `F`; 0062 §4.2,
0066 §2.5, §9c.3), the factor `F` now holding B(λ), and B(λ). J = −1 when B(λ) is singular
(no count, `F` holds no factor): λ is then a root to working precision (0066 §9b N6)."""
function _buckling_count(prob::_BucklingProblem, F::_SsidsLDL, λ::Float64)
    B, nneg = _buckling_B(prob, λ)
    length(prob.dofs) + length(prob.rows) == F.n || _buckling_reanalyse!(F, prob)   # A(λ) left the pattern
    s = _ssids_factor!(F, B, true)
    return (s < 0 ? -1 : _buckling_J0(prob, λ) - nneg + s), F, B
end

"""The count J(λ) at a point the search does not expect to be a root (a bracket end, a
check point): throws when B(λ) is singular there."""
function _buckling_J(prob::_BucklingProblem, F::_SsidsLDL, λ::Float64)
    J = _buckling_count(prob, F, λ)[1]
    J >= 0 || throw(AsapAnalysisError(:nonconvergence,
        "solve_buckling!: K(λ) is singular at λ = $λ, a count point that is not a Newton " *
        "iterate; its count is not defined (0066 §9b N6).",
        (reason = :singular_count_point, bracket = (λ, λ), steps = 0)))
    return J
end

"""One Newton step on the eigenvalue of B(λ) nearest zero (0062 §4.3): three steps of inverse
iteration from `v` on SSIDS's factor `F` of B = B(λ) (`v` is updated; 0066 §9c.3, smooth
across a pole of K), μ = vᵀBv, `λ − μ/(vᵀB′(λ)v)`. `λ` itself when `F` is `nothing` (B(λ)
singular: λ is a root, 0066 §9b N6); NaN when the step is not defined (non-finite iterate,
zero denominator)."""
function _buckling_newton(prob::_BucklingProblem, λ::Float64, F, K, v::Vector{Float64})
    F === nothing && return λ
    length(v) < F.n && append!(v, zeros(F.n - length(v)))   # B's rows added since v: appended
    _inverse_iterate(F, v) === nothing && return NaN
    d = dot(v, _buckling_B(prob, λ; deriv = true)[1] * v)
    d == 0 && return NaN
    return λ - dot(v, K * v) / d
end

"""
Relative offset of the count check on a polished root (0062 §4.2): the count resolves a root
only to its own rounding, ε‖K‖ against an eigenvalue moving at φᵀK′φ, which on frames with
‖K‖ dominated by the axial EA/L is a few τ (measured 2–4e-12 on one cantilever element,
1e-11 on a portal) while Newton converges to the closed form to 1e-16. ENGINEERING JUDGMENT;
proposal 0062 §4.2 amended to 1e-10 (user, 18 Dec 2026, register A-724): two roots closer
than this are one double root.
"""
const _BUCKLING_TAU_CHECK = 1e-10

"""
    _polish(prob, ldl, x, v) -> Float64

Newton steps on the eigenvalue of B(λ) nearest zero from `x` (vector `v`, updated) until a
step is below τλ (at most 8), on the factor `ldl` ([`_buckling_newton`](@ref)): by quadratic
convergence that iterate is at the rounding floor of the step itself (measured 1e-16 to
1e-13 of λ); NaN when it does not converge.
"""
function _polish(prob::_BucklingProblem, ldl::_SsidsLDL, x::Float64, v::Vector{Float64})
    for _ in 1:8
        J, F, B = _buckling_count(prob, ldl, x)
        xn = _buckling_newton(prob, x, J < 0 ? nothing : F, B, v)
        isfinite(xn) || return NaN
        abs(xn - x) <= _BUCKLING_TAU * abs(xn) && return xn
        x = xn
    end
    return NaN
end

"""The root returned for the converged bracket `[a, b]` (0062 §4.3): the Newton fixed point
`xc` polished from `x0` when the count check at xc(1 ∓ `_BUCKLING_TAU_CHECK`) gives `Ja` and
`Jb`, else `x0` if inside the bracket, else the midpoint."""
function _root_in(prob::_BucklingProblem, ldl::_SsidsLDL, a::Float64, Ja::Int, b::Float64,
                  Jb::Int, x0::Float64, v::Vector{Float64})
    xs = a <= x0 <= b ? x0 : (a + b) / 2
    xc = _polish(prob, ldl, xs, v)
    t = _BUCKLING_TAU_CHECK
    isfinite(xc) && _buckling_J(prob, ldl, xc * (1 - t)) == Ja &&
        _buckling_J(prob, ldl, xc * (1 + t)) == Jb && return xc
    return xs
end

"""For each frame element whose count changes on `(a, b]`, the first point of change found
by bisection on that element's own J₀ (cheap, no factorization) to a width τ·b/8; the smallest
such point, or `nothing`. A jump is a member's clamped pole (J₀ up, s down, J unchanged) or a
member root (J up, K nonsingular; §4.2)."""
function _first_J0_jump(prob::_BucklingProblem, a::Float64, b::Float64)
    p = Inf
    for (e, el) in enumerate(prob.model.frame_elements)
        N0 = prob.N0[e]
        p = min(p, _on_release(x -> _element_J0_jump(x, N0, a, b), el)::Float64)
    end
    return isfinite(p) ? p : nothing
end

"""The first point of change of one element's J₀ on `(a, b]` for [`_first_J0_jump`](@ref),
or `Inf` when it does not change."""
function _element_J0_jump(el::Element, N0::Float64, a::Float64, b::Float64)
    Ja = _element_J0(el, a * N0)
    _element_J0(el, b * N0) == Ja && return Inf
    lo, hi = a, b
    while hi - lo > _BUCKLING_TAU / 8 * hi
        mid = (lo + hi) / 2
        _element_J0(el, mid * N0) == Ja ? (lo = mid) : (hi = mid)
    end
    return hi
end

"""The roots found so far, and what the search needs: `n` wanted, the pencil's estimates and
vectors (free DOFs) as starting points."""
mutable struct _BucklingSearch{P<:_BucklingProblem}
    prob::P
    n::Int
    λhat::Vector{Float64}
    Vhat::Matrix{Float64}
    λ::Vector{Float64}
    modes::Vector{Vector{Float64}}          # free DOFs; zero for a member's own mode
    members::Vector{Int}
    ldl::_SsidsLDL                          # K(λ)'s SSIDS analysis, reused at every λ
end

_found(st::_BucklingSearch) = length(st.λ)

"""
Find the roots in the bracket `[a, b]`, `J(a) = Ja < J(b) = Jb`, left to right until `n` are
recorded (0062 §4.3). A member's own count jump inside is isolated first (a member root or a
pole); with none, K(λ) is analytic on the bracket and its lowest root (or cluster narrower
than τ·b) is converged by [`_newton_root!`](@ref), and the rest of the bracket searched.
"""
function _isolate!(st::_BucklingSearch, a::Float64, Ja::Int, b::Float64, Jb::Int)
    (_found(st) >= st.n || Jb <= Ja) && return nothing
    τ = _BUCKLING_TAU
    p = b - a <= τ * b ? nothing : _first_J0_jump(st.prob, a, b)
    if p !== nothing
        # the jump's bracket at the count's resolution (A-724), its end counts on B (0066 §9c.3)
        tc = _BUCKLING_TAU_CHECK
        pl, pr = max(a, p * (1 - tc)), min(b, p * (1 + tc))
        Jl = pl == a ? Ja : _buckling_J(st.prob, st.ldl, pl)
        Jr = pr == b ? Jb : _buckling_J(st.prob, st.ldl, pr)
        _isolate!(st, a, Ja, pl, Jl)
        Jr > Jl && _record_jump_roots!(st, pl, Jl, pr, Jr, p)
        return _isolate!(st, pr, Jr, b, Jb)
    end
    a1, b1, J1 = _newton_root!(st, a, Ja, b, Jb)
    return _isolate!(st, b1, J1, b, Jb)
end

"""The lowest root in `[a, b]`, K(λ) analytic there: Newton steps on the eigenvalue of K
nearest zero, kept only inside the bracket (else bisection), each followed by the count that
replaces `a` or `b`. A Newton step below τλ is closed by the counts at λ(1 ∓ τc)
(`_BUCKLING_TAU_CHECK`, the count's resolution, as `_root_in` checks): when they bracket the
step the loop ends, else they narrow the bracket and bisection goes on. The root is the last
Newton iterate inside the final bracket, else its midpoint, with multiplicity J(b) − J(a)
there (0062 §4.3; a cluster narrower than the final bracket, τc·λ after a Newton close, τ·λ
after bisection, is one root of that multiplicity); it is recorded and the final bracket
`(a, b, J(b))` returned. Throws when `_BUCKLING_MAX_STEPS` steps neither close it nor bring
it below τ·b."""
function _newton_root!(st::_BucklingSearch, a::Float64, Ja::Int, b::Float64, Jb::Int)
    τ = _BUCKLING_TAU
    b0, Jb0 = b, Jb                              # the bracket as given (no member jump inside)
    k = Ja + 1
    x = k <= length(st.λhat) && a < st.λhat[k] < b ? st.λhat[k] : (a + b) / 2
    nr = length(st.prob.dofs)
    v = zeros(nr + length(st.prob.rows))           # on B: the pencil's vector, zero border
    v[1:nr] = k <= size(st.Vhat, 2) ? st.Vhat[:, k] : ones(nr)
    v ./= norm(v)
    xbest = NaN
    closed = false
    for _ in 1:_BUCKLING_MAX_STEPS
        J, F, K = _buckling_count(st.prob, st.ldl, x)
        if J >= 0
            J > Ja ? (b = x; Jb = J) : (a = x)
            xr = _buckling_newton(st.prob, x, F, K, v)
        else
            xr = x       # K(x) singular: x is a root, closed by the counts below (0066 §9b N6)
        end
        a <= xr <= b && (xbest = xr)
        b - a <= τ * b && break
        if abs(xr - x) <= τ * abs(xr) / 2
            # Newton at its rounding floor: close by the counts at xr(1 ∓ τc), the count's own
            # resolution (`_BUCKLING_TAU_CHECK`); bisecting below it follows count rounding
            tc = _BUCKLING_TAU_CHECK
            lo, hi = xr * (1 - tc), xr * (1 + tc)
            Jlo = a < lo < b ? _buckling_J(st.prob, st.ldl, lo) : (lo <= a ? Ja : Jb)
            Jhi = a < hi < b ? _buckling_J(st.prob, st.ldl, hi) : (hi >= b ? Jb : Ja)
            if Jlo == Ja && Jhi > Ja                    # the lowest root(s) lie in (lo, hi]
                a, b, Jb = max(a, lo), min(b, hi), Jhi
                closed = true
                break
            end
            Jlo > Ja ? (b = min(b, lo); Jb = Jlo) : (a = max(a, lo))
            Jhi > Ja ? (b = min(b, hi); Jb = min(Jb, Jhi)) : (a = max(a, hi))
            b - a <= τ * b && break
            xn = (a + b) / 2
        else
            xn = a < xr < b ? xr : (a + b) / 2
        end
        x = xn
    end
    closed || b - a <= τ * b || throw(AsapAnalysisError(:nonconvergence,
        "solve_buckling!: buckling root $k not isolated to a relative width $τ in " *
        "$_BUCKLING_MAX_STEPS steps (bracket [$a, $b]).",
        (reason = :not_isolated, bracket = (a, b), steps = _BUCKLING_MAX_STEPS)))
    # Roots within τc above the root are the same root (A-724, user 18 Dec 2026): a count
    # point between them (exact under SSIDS) may have closed the bracket below the second;
    # extend it to xbest(1 + τc) inside the bracket as given.
    if isfinite(xbest)
        hi = xbest * (1 + _BUCKLING_TAU_CHECK)
        if b < hi < b0
            Jhi = _buckling_J(st.prob, st.ldl, hi)
            Jhi > Jb && ((b, Jb) = (hi, Jhi))
        end
    end
    λr = _root_in(st.prob, st.ldl, a, Ja, b, Jb, xbest, v)
    _push_nodal!(st, λr, Jb - Ja, v)
    return a, b, Jb
end

"""
Relative cut on the singular values of the member-root columns V_q (unit columns, 0066 §9c.3;
user decision 24 Dec 2026): structural dependence gives σ at rounding, independent geometry
σ = O(1). ENGINEERING JUDGMENT; geometry nearly but not structurally dependent moves a root
between the member and nodal labels, not its value (register line, critic F5).
"""
const _BUCKLING_RANK_CUT = 1e-8

"""
    _member_roots(prob, lo, hi) -> Vector{Int}

The member roots in `(lo, hi]` (0066 §9c.3), each by the `elementID` it is named after. Per
element plane, each unit of net rise of its own count is one column of V_q: `FixedFixed` Δn_s
→ a, Δn_a → b; one end released, the plane's total → e; both released, the total → a zero
column (no K term). A column is the slot's v on the reduced DOFs, zero without a slot. Member
roots = z + q_nz − rank(V_nz): each zero column is its member's own root; each null vector of
the nonzero columns (unit, rank cut `_BUCKLING_RANK_CUT`·σ₁) is a combined root of the
members whose v's cancel, named by the lowest `elementID` among them (user decision 24 Dec
2026: "one of the members").
"""
function _member_roots(prob::_BucklingProblem, lo::Float64, hi::Float64)
    els = prob.model.frame_elements
    zero, slots = _root_columns(prob, lo, hi)
    ids = [els[e].elementID for (e, _, _) in zero]
    for y in _combined_roots(prob, slots)
        push!(ids, minimum(els[prob.border.elem[slots[i]]].elementID for i in eachindex(y)
                           if abs(y[i]) > _BUCKLING_RANK_CUT * maximum(abs, y)))
    end
    return ids
end

"""The columns of V_q on `(lo, hi]` ([`_member_roots`](@ref)): the zero columns, by (element,
plane, term), and the nonzero ones, by slot (repeated per unit of rise)."""
function _root_columns(prob::_BucklingProblem, lo::Float64, hi::Float64)
    zero, slots = NTuple{3, Int}[], Int[]
    for (e, el) in enumerate(prob.model.frame_elements)
        for (p, t, Δ) in _element_rises(el, lo * prob.N0[e], hi * prob.N0[e])
            Δ >= 0 || throw(AsapAnalysisError(:nonconvergence,
                "solve_buckling!: frame element $(el.elementID)'s own count falls in plane $p " *
                "on ($lo, $hi]; a member count does not fall (0062 §4.2).",
                (reason = :member_count_falls, bracket = (lo, hi), steps = 0)))
            s = prob.border.at[e][p][t]
            for _ in 1:Δ
                s == 0 ? push!(zero, (e, p, t)) : push!(slots, s)
            end
        end
    end
    return zero, slots
end

"""The combined member roots of the nonzero columns `slots` (0066 §9c.3): the null vectors y
of [k_i v_i] (rank by SVD of the unit columns, cut `_BUCKLING_RANK_CUT`·σ₁), each scaled so
that Σ y_i k_i v_i = 0 for the unscaled columns, as B's null vector (0, y) at the pole."""
function _combined_roots(prob::_BucklingProblem, slots::Vector{Int})
    isempty(slots) && return Vector{Float64}[]
    bd = prob.border
    nrm = [norm(view(bd.V, :, s)) for s in slots]
    F = svd(reduce(hcat, [Vector(bd.V[:, s]) ./ nrm[i] for (i, s) in enumerate(slots)]))
    r = count(>(_BUCKLING_RANK_CUT * F.S[1]), F.S)
    return [F.V[:, j] ./ (nrm .* bd.k[slots]) for j in (r + 1):length(slots)]
end

"""The rises of a frame element's own count from axial force `Nlo` to `Nhi` as (plane, term,
units) ([`_member_roots`](@ref)): term 1 n_s and term 2 n_a for `FixedFixed`, term 1 the plane's
net total otherwise (its parts step in opposite directions at one N, 0066 §9c.3, critic F3).
Function barrier over the abstract frame vector."""
function _element_rises(el::Element{R}, Nlo::Float64, Nhi::Float64) where {R}
    L, EI, Φ = el.length, _frame_EI(el), _shear_params(el)
    a, b = _member_J0_parts(R, L, Nlo, EI, Φ), _member_J0_parts(R, L, Nhi, EI, Φ)
    R === FixedFixed && return ((1, 1, b[1][1] - a[1][1]), (1, 2, b[1][2] - a[1][2]),
                                (2, 1, b[2][1] - a[2][1]), (2, 2, b[2][2] - a[2][2]))
    return ((1, 1, sum(b[1]) - sum(a[1])), (1, 2, 0), (2, 1, sum(b[2]) - sum(a[2])), (2, 2, 0))
end

"""
Record the roots in the bracket `[pl, pr]` (width τc, A-724) around the member count jump `p`
(0066 §9c.3): `Jr − Jl` of them. The member roots ([`_member_roots`](@ref)) are recorded at p
with zero nodal mode; more of them than J rises by is a contradiction and throws. The rest
are nodal: Newton on B(λ) from p, polished as `_polish` (p itself when that leaves the
bracket), their vectors by [`_push_nodal!`](@ref). Roots are recorded in increasing order.
"""
function _record_jump_roots!(st::_BucklingSearch, pl::Float64, Jl::Int, pr::Float64, Jr::Int, p::Float64)
    prob = st.prob
    mult = Jr - Jl
    ids = _member_roots(prob, pl, pr)
    length(ids) <= mult || throw(AsapAnalysisError(:nonconvergence,
        "solve_buckling!: $(length(ids)) member roots at λ = $p (elements $ids) but the count " *
        "rises by $mult there (0066 §9c.3).", (reason = :member_roots, bracket = (pl, pr), steps = 0)))
    nodal = mult - length(ids)
    x, v = p, nothing
    if nodal > 0
        w = ones(length(prob.dofs) + length(prob.rows)); w ./= norm(w)
        xc = _polish(prob, st.ldl, p, w)
        isfinite(xc) && pl <= xc <= pr && ((x, v) = (xc, w))
    end
    nodal > 0 && x < p && _push_nodal!(st, x, nodal, v)
    for id in ids
        _found(st) >= st.n && return nothing
        push!(st.λ, p); push!(st.modes, zeros(length(prob.dofs))); push!(st.members, id)
    end
    nodal > 0 && x >= p && _push_nodal!(st, x, nodal, v)
    return nothing
end

"""
Record `m` nodal roots at `λ` (0066 §2.5, D5; §9b N6; §9c.3): their vectors are eigenvectors
of K(λ) for the eigenvalues nearest zero, on the reduced DOFs, through K⁻¹x = the u-part of
B⁻¹[x; 0]. One root with a Newton vector `v` (on B) given: three steps of inverse iteration
on K⁻¹ from v's u-part (|μ₁| at rounding against |μ₂| ≥ the bracket's separation from the
next root); a cluster, a non-finite iterate, or a singular B(λ) takes
[`_root_vectors`](@ref). That path works in the scaled metric W = S⁻² (§2.7), so a cluster
whose mode runs through a short member can lose digits of its vectors that the simple path,
on K⁻¹ with unit metric, keeps; the counts and the certificate do not depend on it.
"""
function _push_nodal!(st::_BucklingSearch, λ::Float64, m::Int, v::Union{Nothing, Vector{Float64}})
    _found(st) >= st.n && return nothing
    nr = length(st.prob.dofs)
    J, F, B = _buckling_count(st.prob, st.ldl, λ)
    if J >= 0 && m == 1 && v !== nothing && norm(view(v, 1:nr)) > 0
        # K⁻¹ itself (unit S): the null vector of a simple root is metric-free, and K's own
        # residual keeps the mode's digits through a short member (0104 seeds 20261285783925, 20261285784002)
        φ = v[1:nr] ./ norm(view(v, 1:nr))
        φ = _inverse_iterate(_SsidsInverse(F, nr, ones(nr)), φ)
        if φ !== nothing
            push!(st.λ, λ); push!(st.modes, φ); push!(st.members, 0)
            return nothing
        end
    end
    V = _root_vectors(F, B, m, J < 0, nr)
    for i in axes(V, 2)
        _found(st) >= st.n && return nothing
        push!(st.λ, λ); push!(st.modes, V[:, i]); push!(st.members, 0)
    end
    return nothing
end

"""`x ↦ K⁻¹x` on an SSIDS factor of the symmetric (indefinite) B = [K_r, kV; kVᵀ, diag(d)]
whose Schur complement on its last `F.n − n` pivots is K (0066 §9c.3), in the factor's metric
(§2.7 D5): x ↦ S⁻¹ K⁻¹ S⁻¹ x = K̃⁻¹x for K̃ = S K S, S the u-block of `F.scale`, K⁻¹y the
first `n` entries of B⁻¹[y; 0]. An eigenvector φ̃ of K̃ is the vector φ = S φ̃ of the pencil
(K, S⁻²). `n = F.n` without a border (B = K)."""
struct _SsidsInverse
    F::_SsidsLDL
    n::Int
    s::Vector{Float64}          # S on the u-block
end
_SsidsInverse(F::_SsidsLDL, n::Int) = _SsidsInverse(F, n, F.scale[1:n])
Base.size(op::_SsidsInverse) = (op.n, op.n)
Base.size(op::_SsidsInverse, ::Int) = op.n
Base.eltype(::_SsidsInverse) = Float64
LinearAlgebra.issymmetric(::_SsidsInverse) = true
Base.:\(op::_SsidsInverse, x::AbstractVector{Float64}) =
    (op.n == op.F.n ? op.F \ (x ./ op.s) : (op.F \ vcat(x ./ op.s, zeros(op.F.n - op.n)))[1:op.n]) ./ op.s
LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_SsidsInverse, x::AbstractVector{Float64}) =
    (y .= op \ x; y)

"""
    _root_vectors(F, K, m, singular, n = F.n) -> Matrix{Float64}

The `m` vectors (columns, orthonormal, spanning the null space) of the symmetric K = K(λ) at
a root of multiplicity `m` (0066 §2.5, §2.7 D5), `F` its SSIDS analysis holding K's factor,
in the factor's metric W = S⁻² (S = `F.scale`'s u-block: W is the reference stiffness's
diagonal): the eigenvalues μ of K̃ = S K S nearest zero. Krylov–Schur on K̃⁻¹ (largest |θ|,
θ = 1/μ; [`_SsidsInverse`](@ref)) for m + 1 pairs from the vector of ones, or K̃⁻¹ formed
whole when the Krylov space would be the whole space (§2.6); Rayleigh–Ritz; the columns are
S φ̃, orthonormalised (the same span: at a root K's null space is S times K̃'s). When K is
`singular` (no factor; §9b N6, user 24 Dec 2026) the same on (K + σW)⁻¹, σ =
`_BUCKLING_TAU_CHECK`·‖S_B B S_B‖₁: the same vectors, eigenvalues μ + σ. The multiplicity is
certified by the count on the same analysis: exactly m eigenvalues of K̃ in (−ρ, ρ),
ρ = √(max(|μ_m|, f) max(|μ_{m+1}|, f)), the inertia of K − ρW less that of K + ρW (Sylvester:
K ∓ ρW = S⁻¹(K̃ ∓ ρI)S⁻¹). f is the rounding floor of K̃'s eigenvalues, n·ε·‖K̃‖₁ (with a
border n·ε·‖S_B B S_B‖₁, as for σ), on both paths: below it an eigenvalue is zero to working
precision whether or not SSIDS flagged the pivot, so a double zero on the nonsingular path
refuses instead of being certified simple with one vector of the pair returned (A-1070, user
29 Dec 2026). It is not σ: a model with a
soft direction can have a real |μ_{m+1}| below σ, which a window floored at σ would count as a
second root (A-1068, user 27 Dec 2026). μ_{m+1} is floored at f too: the Krylov value of a
second zero can fall far below its own error, and a window under f is decided by rounding
(A-1068 critic: dense double zeros certified simple). `F` is left holding K + ρW. Throws unless the
Krylov solve converged and the count is m.

With a border (0066 §9c.3) `K` is B and `n` the size of its u-block: K⁻¹ is B⁻¹'s u-block,
and every shift is on the u-block only, `B ± ρ diag(W, 0)`, whose Schur complement is
K ± ρW: the [d < 0] pivots cancel in the certificate.
"""
function _root_vectors(F::_SsidsLDL, K::SparseMatrixCSC{Float64, Int}, m::Int, singular::Bool,
                       n::Int = F.n)
    who = "solve_buckling!"
    Iu = spdiagm(F.n, F.n, 0 => [i <= n ? 1 / F.scale[i]^2 : 0.0 for i in 1:F.n])   # diag(W, 0)
    nK = opnorm(Diagonal(F.scale) * K * Diagonal(F.scale), 1)    # ‖K̃‖₁
    σ = singular ? _BUCKLING_TAU_CHECK * nK : 0.0
    singular && _ssids_factor!(F, K .+ σ .* Iu)
    nev = min(m + 1, n)
    op = _SsidsInverse(F, n)
    if _eig_maxdim(nev) >= n
        Q = Matrix{Float64}(I, n, n)
    else
        dec, hist = _partialschur(op, who, (reason = :krylov, bracket = nothing, steps = 0);
                                  nev = nev, which = :LM, tol = _EIG_KRYLOV_TOL, v1 = ones(n))
        hist.converged || throw(AsapAnalysisError(:nonconvergence,
            "$who: the Krylov–Schur solve for a root's vectors did not converge " *
            "($(hist.nconverged) of $nev pairs).",
            (reason = :krylov, bracket = nothing, steps = hist.mvproducts)))
        Q = Matrix{Float64}(dec.Q)
    end
    CQ = reduce(hcat, [op \ Q[:, c] for c in axes(Q, 2)])
    H = transpose(Q) * CQ
    E = eigen(Symmetric((H .+ transpose(H)) ./ 2))
    p = sortperm(abs.(E.values); rev = true)
    V = Matrix{Float64}(qr(op.s .* (Q * E.vectors[:, p[1:m]])).Q)
    if nev > m
        # θ = 1/μ of the next eigenvalue at its rounding floor (n·ε·|θ₁|): K's eigenvalue is
        # beyond what K⁻¹ resolves (on a pole, 0066 §9c.3), at least 1/that; the count checks ρ
        θ = E.values[p[m + 1]]
        θn = copysign(max(abs(θ), size(H, 1) * eps() * abs(E.values[p[1]])), θ)
        μm, μn = abs(1 / E.values[p[m]] - σ), abs(1 / θn - σ)
        f = n * eps() * nK                       # K̃'s rounding floor, on both paths (A-1070)
        ρ = sqrt(max(μm, f) * max(μn, f))
        Iρ = ρ .* Iu
        c = _ssids_factor!(F, K .- Iρ) - _ssids_factor!(F, K .+ Iρ)
        c == m || throw(AsapAnalysisError(:nonconvergence,
            "$who: a root of multiplicity $m (from the bracket's counts) has $c eigenvalues " *
            "of K(λ) in (−$ρ, $ρ); the root's vectors are not certified.",
            (reason = :multiplicity, bracket = nothing, steps = 0)))
    end
    return V
end

"""Three steps of inverse iteration on the factor `F` from `v` (`v` is updated to unit
iterates); `nothing` when an iterate is not finite."""
function _inverse_iterate(F, v::Vector{Float64})
    for _ in 1:3
        w = F \ v
        all(isfinite, w) || return nothing
        v .= w ./ norm(w)
    end
    return v
end

"""
    _buckling_upper(prob, λhat, λc, n, count) -> (λhi, Jhi) or nothing

A load factor below `λmax` with at least `n` roots under it, `J(λhi) = Jhi ≥ n`
(`count(λ)` the count): the smaller of the pencil's n-th estimate (a Ritz bound, 0062 A.7) and
the point where Σ J₀ reaches n (J ≥ J₀), each checked by the count; else the count just below
`λmax` (fewer than n roots there). `nothing` when nothing is compressed (no positive root).
Without `λmax` (no shear-flexible member in compression), the count doubles from the last
estimate up to the pencil's round-off cutoff `λc` (its `λmax`, [`_buckling_pencil`](@ref),
0066 §2.7; `Inf` when K′(0) = 0) and returns the count there, which is 0 when nothing buckles below it (register A-783).
"""
function _buckling_upper(prob::_BucklingProblem, λhat::Vector{Float64}, λc::Float64, n::Int, count)
    τ = _BUCKLING_TAU
    (any(<(0), prob.N0) || nnz(prob.Kgs) > 0) || return nothing
    cap = isfinite(prob.λmax) ? prob.λmax * (1 - 1e-9) : Inf
    cands = Float64[]
    length(λhat) >= n && λhat[n] * (1 + τ) < cap && push!(cands, λhat[n] * (1 + τ))
    if any(<(0), prob.N0)                        # Σ J₀ ≥ n: doubling, then bisection on J₀
        b = isempty(λhat) ? 1.0 : λhat[1]
        for _ in 1:2000
            (b >= cap || _buckling_J0(prob, b) >= n) && break
            b = isfinite(cap) ? min(2b, (b + cap) / 2) : 2b
        end
        if b < cap && _buckling_J0(prob, b) >= n
            lo = 0.0
            while b - lo > τ * b
                mid = (lo + b) / 2
                _buckling_J0(prob, mid) >= n ? (b = mid) : (lo = mid)
            end
            push!(cands, b * (1 + τ))
        end
    end
    for λ in sort!(cands)
        λ < cap || continue
        J = count(λ)
        J >= n && return λ, J
    end
    isfinite(cap) && return cap, count(cap)
    isfinite(λc) || return nothing                # K′(0) = 0: no geometric stiffness at all
    b = isempty(λhat) ? 1.0 : λhat[end]          # no member count: double on J below λc
    while b < λc
        J = count(b)
        J >= n && return b, J
        b *= 2
    end
    return λc, count(λc)
end

"""
    _exact_buckling(model, n) -> BucklingResult

The n smallest roots of K(λ)φ = 0 of a model whose first-order state is written (0062 §4):
counts and modes on one SSIDS analysis of K(λ)'s pattern (0066 §2.5). Fewer when fewer lie
below `λmax` (or the pencil's cutoff, [`_buckling_upper`](@ref)); none (with the warning)
when nothing is compressed.

The certificate (proposal 0066 §2.7): `count` = J(`bound`), the roots in (0, `bound`).
`bound = λ_n(1 + 2·_EIG_CLUSTER_RTOL)` when n roots were found, or the search's upper bound
(the cap below `λmax`) when that is lower or fewer were found; `(Inf, 0)` when nothing is
compressed (no root at any λ).
"""
function _exact_buckling(model::Model, n::Int)
    prob = _BucklingProblem(model)
    # the pencil's factors are the starting estimates (a frame may have more roots than DOFs)
    λhat, Vhat, _, _, λc = _buckling_pencil(model, _first_order_kg(model), min(n, length(prob.dofs)))
    # an SSIDS failure in the search carries the search's shape (A-1061)
    st, bound, cnt = _with_inertia_data((reason = :inertia, bracket = nothing, steps = 0)) do
        ldl = _buckling_ldl(prob)
        up = _buckling_upper(prob, λhat, λc, n, λ -> _buckling_J(prob, ldl, λ))
        s = _BucklingSearch(prob, n, λhat, Vhat, Float64[], Vector{Float64}[], Int[], ldl)
        up === nothing || _isolate!(s, 0.0, 0, up[1], up[2])
        kf = _found(s)
        b, c = up === nothing ? (Inf, 0) : up
        if kf == n && s.λ[kf] * (1 + 2 * _EIG_CLUSTER_RTOL) < b
            b = s.λ[kf] * (1 + 2 * _EIG_CLUSTER_RTOL)
            c = _buckling_J(prob, ldl, b)
        end
        s, b, c
    end
    k = _found(st)
    if k == 0
        @warn "No valid buckling modes found"
        return BucklingResult(Float64[], zeros(model.nDOFs, 0), Int[], bound, cnt)
    end
    Φ = _expand(prob, reduce(hcat, st.modes), model.nDOFs)       # φ = Tφ_r (0061 §3.1)
    return BucklingResult(st.λ, _normalize_modes!(Φ), st.members, bound, cnt)
end

# =============================================================================
# Utility Functions
# =============================================================================

"""
    critical_load_factor(model) -> Float64

The first (most critical) buckling load factor: the root [`solve_buckling!`](@ref)`(model; n = 1)`
returns, by the same search on the same SSIDS factor and count (0066 §9c.4; the pencil without
frame elements). `Inf` (with the warning) when nothing is compressed or no root lies below
`λmax`.

Overwrites the model's solution: `model.u`, the reactions and the element forces become the
first-order (linear) state, as `solve_buckling!` writes them. A P-Δ state from
`solve_pdelta!` is replaced; read it before calling this.
"""
function critical_load_factor(model::Model)
    _first_order_state!(model, "critical_load_factor")  # processes the model first if needed
    if isempty(model.frame_elements)
        result = _solve_buckling_eigen(model, _first_order_kg(model), 1)
        return isempty(result.load_factors) ? Inf : result.load_factors[1]
    end
    r = _exact_buckling(model, 1)
    return isempty(r.load_factors) ? Inf : r.load_factors[1]
end

"""
    is_stable(model) -> Bool

Whether the structure is stable under its current loads (`critical_load_factor(model) > 1`).
Overwrites the model's solution with the first-order state, as
[`critical_load_factor`](@ref) does.
"""
function is_stable(model::Model)
    return critical_load_factor(model) > 1.0
end
