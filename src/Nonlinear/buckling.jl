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

using LinearAlgebra: eigen, Symmetric, dot, norm, cholesky, issuccess, lu
using SparseArrays: nnz

"""
    _first_order_state!(model)

The first-order (linear) state that `solve_buckling!` and `solve_pdelta!` start from, on
the pure path (docs/solve_plan.md §5.2; register A-14): factor S on the free DOFs
(`factor_stiffness`, shells kept), solve U = S⁻¹(P − Pf) by `solve(f, F)`, and
write `model.u` (m, rad), `model.compliance` and the post-processed element forces and
reactions, the operations of the writer's `solve!` in its order without the writer's
factor slot (`model._factor` is not filled). Through the model's rigid links (proposal
0061 §3.1) the load is `(Gᵀ(P − Pf))[dofs]` and `u = G u_r`. Processes the model first if
needed.
"""
function _first_order_state!(model::Model)
    model.processed || process!(model)
    f = factor_stiffness(model)
    _check_synced(model._log, _LOADS, "solve")
    red = _reduction(f)
    F = vec(_reduce(red, reshape(model._P .- model._Pf, :, 1)))
    U = solve(f, F)
    model.compliance = dot(U, F)
    model.u = vec(_expand(red, reshape(U, :, 1), model.nDOFs))
    _mark_u_solved!(model)
    post_process!(model)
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
    n_free = length(_eigen_reduction(model).dofs)
    1 <= n_requested <= n_free || throw(ArgumentError(
        "solve_buckling!: n = $n_requested, but the model has $n_free free DOFs (not tied by a " *
        "link); ask for 1 to $n_free."))
    eigvals, eigvecs, bound, cnt = _buckling_pencil(model, Kg, n_requested)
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
    _buckling_pencil(model, Kg, n) -> (λ, Φ_free, bound, count)

The up to `n` smallest positive load factors of the pencil `(S + λ Kg)φ = 0` on the free DOFs
and their eigenvectors (free DOFs, columns, S-orthonormal), sorted, with their certificate:
exactly `count` load factors lie in (0, `bound`). Through the model's rigid links the pencil is
`(TᵀST, TᵀKgT)` on the DOFs no link ties (`_eigen_reduction`, 0061 §3.1) and the vectors are on
those DOFs. `1 ≤ n ≤` those DOFs (the callers check it).

The certified sparse solve (proposal 0066 §2.4): on the stiffness factor, C = L⁻¹(−Kg)L⁻ᵀ has
μ = 1/λ, compression μ > 0 and tension μ < 0. A factor above λ_max = 1/μ_cut, μ_cut =
`_BUCKLING_MU_CUT`·ρ (ρ the spectral radius of C, the largest tension or compression effect), is
round-off, not buckling. The count of `S + λ_max Kg` (SSIDS) gives the number of factors below
λ_max: none returns an empty result certified "no load factor in (0, λ_max)"; fewer than `n`
returns those, with that bound. `Kg = 0` returns `(Inf, 0)`. A stiffness that is not
positive definite throws at the factor (fail loudly).
"""
function _buckling_pencil(model::Model, Kg::AbstractMatrix{Float64}, n_requested::Int)
    _check_synced(model._log, _VALUES, "solve_buckling!")   # S and K_G hold the inputs (0060)
    red = _eigen_reduction(model)
    n_free = length(red.dofs)
    n_free == 0 && error("No free DOFs - cannot perform buckling analysis")
    1 <= n_requested <= n_free || throw(ArgumentError(
        "solve_buckling!: n = $n_requested, but the pencil has $n_free free DOFs (not tied by a " *
        "link); ask for 1 to $n_free."))
    f = factor_stiffness(model)
    K_r = _reduce_pencil(red, model.S)
    B = sparse(-_reduce_pencil(red, Kg))
    none = (Float64[], zeros(n_free, 0))
    ρ = _spectral_radius(f._F, B, "solve_buckling!")
    ρ == 0 && return none..., Inf, 0                       # no geometric stiffness at all
    λmax = 1 / (_BUCKLING_MU_CUT * ρ)
    νtop = _inertia_count(K_r .- λmax .* B, "solve_buckling!")
    νtop == 0 && return none..., λmax, 0                   # nothing compressed below λ_max
    return _certified_lowest(f._F, K_r, B, min(n_requested, νtop), λmax, νtop, "solve_buckling!")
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
    _first_order_state!(model)  # processes the model first if needed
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
    model.processed || process!(model)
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
end

function _BucklingProblem(model::Model)
    _check_solved(model, "solve_buckling!")   # S, K_G and N⁰ (element.forces) hold the inputs (0060 §2.7a)
    free = model.freeDOFs
    isempty(free) && error("No free DOFs - cannot perform buckling analysis")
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
    _factor_spd(Symmetric(T === nothing ? S : _link_reduce(T, S)), model, red.dofs, false)
    colptr, rowval, Snz, Kgnz, slot = _buckling_pattern(model, free, S, Kgs)
    return _BucklingProblem(model, N0, free, red.dofs, red.G, T, Kgs, λmax, colptr, rowval, Snz, Kgnz, slot)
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

"""J₀(λ) = Σ_e J₀,e(λN⁰_e) (0062 §4.2)."""
function _buckling_J0(prob::_BucklingProblem, λ::Float64)
    J = 0
    for (e, el) in enumerate(prob.model.frame_elements)
        J += _element_J0(el, λ * prob.N0[e])
    end
    return J
end

"""
    _buckling_K(prob, λ; deriv = false) -> SparseMatrixCSC

K(λ) = S + Σ_e ΔK_e(λN⁰_e) + λ K_G,shell on the free DOFs; with `deriv`, K′(λ) =
Σ_e (∂ΔK_e/∂N)(λN⁰_e) N⁰_e + K_G,shell (0062 §4.3). Reduced by the links, `T_fᵀ K T_f`
(0061 §3.1), when the model has any.
"""
function _buckling_K(prob::_BucklingProblem, λ::Float64; deriv::Bool = false)
    K = _buckling_K_free(prob, λ; deriv = deriv)
    return prob.T === nothing ? K : _link_reduce(prob.T, K)
end

"""K(λ) (or K′(λ)) on the free DOFs before the links' reduction (`_buckling_K`)."""
function _buckling_K_free(prob::_BucklingProblem, λ::Float64; deriv::Bool = false)
    nz = zeros(length(prob.Snz))                     # Σ_e ΔK_e, in element order, on the pattern
    buf = Matrix{Float64}(undef, 12, 12)
    ws = _kg_scratch()
    for (e, el) in enumerate(prob.model.frame_elements)
        _add_buckling_Ke!(nz, buf, el, λ, prob.N0[e], ws, view(prob.slot, :, e), deriv)
    end
    vals = deriv ? nz .+ prob.Kgnz : prob.Snz .+ nz .+ λ .* prob.Kgnz
    n = length(prob.free)
    return SparseMatrixCSC(n, n, prob.colptr, prob.rowval, vals)
end

"""ΔK_e(λN⁰) (or, with `deriv`, N⁰·∂ΔK_e/∂N at λN⁰) of one element added into the pattern's
values `nz` at its slots (function barrier over the abstract frame vector, positional so no
keyword call is dispatched)."""
function _add_buckling_Ke!(nz::Vector{Float64}, buf::Matrix{Float64}, el::Element, λ::Float64,
                           N0::Float64, ws, slot::AbstractVector{Int}, deriv::Bool)
    _frame_Kg_global!(buf, el, λ * N0, ws; deriv = deriv)
    deriv && lmul!(N0, buf)
    @inbounds for k in 1:144
        slot[k] == 0 || buf[k] == 0 || (nz[slot[k]] += buf[k])
    end
    return nothing
end

"""SSIDS's analysis of K(λ)'s fixed pattern (on the DOFs no link ties), done once per
search and reused at every λ (0066 §2.5)."""
function _buckling_ldl(prob::_BucklingProblem)
    n = length(prob.free)
    P = SparseMatrixCSC(n, n, prob.colptr, prob.rowval, ones(length(prob.rowval)))
    return _ssids_analyse(prob.T === nothing ? P : _link_reduce(prob.T, P), "solve_buckling!")
end

"""The count J(λ) = J₀(λ) + s{K(λ)} (s the number of negative eigenvalues of the sparse
K(λ), SSIDS's inertia on the analysis `F`; 0062 §4.2, 0066 §2.5), the factor `F` now holding
K(λ), and K(λ). J = −1 when K(λ) is singular (no count, `F` holds no factor): λ is then a
root to working precision (0066 §9b N6)."""
function _buckling_count(prob::_BucklingProblem, F::_SsidsLDL, λ::Float64)
    K = _buckling_K(prob, λ)
    s = _ssids_factor!(F, K, true)
    return (s < 0 ? -1 : _buckling_J0(prob, λ) + s), F, K
end

"""The count J(λ) at a point the search does not expect to be a root (a bracket end, a
check point): throws when K(λ) is singular there."""
function _buckling_J(prob::_BucklingProblem, F::_SsidsLDL, λ::Float64)
    J = _buckling_count(prob, F, λ)[1]
    J >= 0 || error(
        "solve_buckling!: K(λ) is singular at λ = $λ, a count point that is not a Newton " *
        "iterate; its count is not defined (0066 §9b N6).")
    return J
end

"""One Newton step on the eigenvalue of K(λ) nearest zero (0062 §4.3): three steps of inverse
iteration from `v` on the factor `F` of K(λ) (`v` is updated), μ = vᵀKv,
`λ − μ/(vᵀK′(λ)v)`. `λ` itself when `F` is `nothing` (K(λ) singular: λ is a root, 0066 §9b
N6); NaN when the step is not defined (non-finite iterate, zero denominator)."""
function _buckling_newton(prob::_BucklingProblem, λ::Float64, F, K, v::Vector{Float64})
    F === nothing && return λ
    _inverse_iterate(F, v) === nothing && return NaN
    d = dot(v, _buckling_K(prob, λ; deriv = true) * v)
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
    _polish(prob, x, v, factor) -> Float64

Newton steps on the eigenvalue of K(λ) nearest zero from `x` (vector `v`, updated) until a
step is below τλ (at most 8): by quadratic convergence that iterate is at the rounding floor
of the step itself (measured 1e-16 to 1e-13 of λ). `factor(λ) -> (F, K)` is the factor of
K(λ) to solve with; NaN when it does not converge.
"""
function _polish(prob::_BucklingProblem, x::Float64, v::Vector{Float64}, factor)
    for _ in 1:8
        F, K = factor(x)
        xn = _buckling_newton(prob, x, F, K, v)
        isfinite(xn) || return NaN
        abs(xn - x) <= _BUCKLING_TAU * abs(xn) && return xn
        x = xn
    end
    return NaN
end

"""The root returned for the converged bracket `[a, b]` (0062 §4.3): the Newton fixed point
`xc` polished from `x0` when the count check at xc(1 ∓ `_BUCKLING_TAU_CHECK`) gives `Ja` and
`Jb` (`count(λ)` the count), else `x0` if inside the bracket, else the midpoint."""
function _root_in(prob::_BucklingProblem, a::Float64, Ja::Int, b::Float64, Jb::Int, x0::Float64,
                  v::Vector{Float64}, factor, count)
    xs = a <= x0 <= b ? x0 : (a + b) / 2
    xc = _polish(prob, xs, v, factor)
    t = _BUCKLING_TAU_CHECK
    isfinite(xc) && count(xc * (1 - t)) == Ja && count(xc * (1 + t)) == Jb && return xc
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
        Ja = _element_J0(el, a * N0)
        _element_J0(el, b * N0) == Ja && continue
        lo, hi = a, b
        while hi - lo > _BUCKLING_TAU / 8 * hi
            mid = (lo + hi) / 2
            _element_J0(el, mid * N0) == Ja ? (lo = mid) : (hi = mid)
        end
        p = min(p, hi)
    end
    return isfinite(p) ? p : nothing
end

"""Relative distance from a member's clamped pole within which a nodal root is refused
(interim guard, user 24 Dec 2026, until 0066 piece 2b's subdivision): K(λ)'s pole entries grow
as 1/|t| there while the nodal eigenvalue goes to zero, and no Float64 factorization resolves
the count (measured on 0062 T3 pinned: counts wrong or singular for |t| ≲ 1e-8, right at
≥ 1e-8). ENGINEERING JUDGMENT: 100× margin."""
const _BUCKLING_POLE_GUARD = 1e-6

"""
    _pole_guard(prob, p, a, Ja, b, Jb, count)

Throw the named interim error when a nodal root lies within `_BUCKLING_POLE_GUARD` of the
clamped pole `p` of a member whose clamped mode has end forces on free DOFs (a pole of K(λ),
not a member root: [`_J0_movers`](@ref)'s test): the count at p(1 ∓ δ) (inside `[a, b]`)
rises by more than the members' own roots there. Interim until 0066 piece 2b (user 24 Dec
2026); a nodal root on a pole (0062 T3 pinned, root 4π²EI/L²) is refused, never returned
inexact (d30711e returned it 1.1e-8 high).
"""
function _pole_guard(prob::_BucklingProblem, p::Float64, a::Float64, Ja::Int, b::Float64, Jb::Int,
                     count)
    δ = _BUCKLING_POLE_GUARD
    lo, hi = max(a, p * (1 - δ)), min(b, p * (1 + δ))
    poles = Int[]
    for (e, el) in enumerate(prob.model.frame_elements)
        N0 = prob.N0[e]
        _element_J0(el, hi * N0) > _element_J0(el, lo * N0) && push!(poles, el.elementID)
    end
    # the member roots at p, read on the τ-wide bracket at p (`_J0_movers`' ratio test reads
    # 1e-7 and 1e-5 below its lower end, so that end must sit at the pole)
    τ = _BUCKLING_TAU
    movers = _J0_movers(prob, max(a, p * (1 - τ / 4)), min(b, p * (1 + τ / 4)))
    for id in movers
        i = findfirst(==(id), poles)
        i === nothing || deleteat!(poles, i)
    end
    isempty(poles) && return nothing
    Jlo = lo == a ? Ja : count(lo)
    Jhi = hi == b ? Jb : count(hi)
    Jhi - Jlo > length(movers) && throw(AsapAnalysisError(:nonconvergence,
        "solve_buckling!: a buckling root lies within a relative $δ of the clamped buckling " *
        "load λ = $p of frame element $(first(poles)) (a pole of K(λ) on free DOFs); the count " *
        "cannot resolve a root this close to a pole. Interim guard (user 24 Dec 2026, register " *
        "A-797) until 0066 piece 2b subdivides the member.", (; element = first(poles), pole = p)))
    return nothing
end

"""The `elementID` of each frame element whose own count rises on `(a, b]` with no pole of
its stiffness on the free DOFs there, once per unit of rise: the member roots a jump of J
there can hold (two planes of one member give two). A jump of J₀ whose clamped mode has end
forces on free DOFs is a pole of K(λ) (s{K} falls by one, J does not move; Wittrick &
Williams 1971 p. 273), not a root: it is told apart by the free-DOF block of ΔK_e(λN⁰), which
grows as 1/d at a distance d below a pole and stays bounded otherwise, read at d = 1e-5 and
1e-7 of λ (a ratio near 100 against near 1; ENGINEERING JUDGMENT, cut at 10). With rigid
links the block is the reduced one, `T_eᵀ ΔK_e T_e` (`T_e` the element's rows of `T_f`;
0061 §3.1): a clamped mode whose end forces the links carry to a support is no pole."""
function _J0_movers(prob::_BucklingProblem, a::Float64, b::Float64)
    out = Int[]
    buf = Matrix{Float64}(undef, 12, 12); ws = _kg_scratch()
    for (e, el) in enumerate(prob.model.frame_elements)
        N0 = prob.N0[e]
        d = _element_J0(el, b * N0) - _element_J0(el, a * N0)
        d > 0 || continue
        Te = prob.T === nothing ? nothing : _element_T(prob, el)
        free_norm(λ) = (_frame_Kg_global!(buf, el, λ * N0, ws);
                        Te === nothing ?
                            sqrt(sum(abs2(buf[k]) for k in 1:144 if prob.slot[k, e] != 0; init = 0.0)) :
                            norm(transpose(Te) * buf * Te))
        free_norm(a * (1 - 1e-7)) > 10 * free_norm(a * (1 - 1e-5)) && continue
        for _ in 1:d
            push!(out, el.elementID)
        end
    end
    return out
end

"""`T_e`, 12 × k: the rows of `T_f` at frame element `el`'s DOFs (zero on a restrained DOF),
on the k reduced DOFs they touch (0061 §3.1)."""
function _element_T(prob::_BucklingProblem, el)
    fpos = zeros(Int, prob.model.nDOFs)
    fpos[prob.free] = 1:length(prob.free)
    rows = [fpos[g] for g in el.globalID]
    Tr = prob.T[[p for p in rows if p > 0], :]
    cols = unique!(sort!(rowvals(sparse(transpose(Tr)))))
    Te = zeros(12, length(cols))
    Te[rows .> 0, :] = Matrix(Tr[:, cols])
    return Te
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
        _pole_guard(st.prob, p, a, Ja, b, Jb, λ -> _buckling_J(st.prob, st.ldl, λ))
        pl, pr = max(a, p * (1 - τ / 4)), min(b, p * (1 + τ / 4))
        Jl = pl == a ? Ja : _buckling_J(st.prob, st.ldl, pl)
        Jr = pr == b ? Jb : _buckling_J(st.prob, st.ldl, pr)
        _isolate!(st, a, Ja, pl, Jl)
        Jr > Jl && _record_root!(st, pl, Jl, pr, Jr, p)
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
`(a, b, J(b))` returned. Throws when 200 steps neither close it nor bring it below τ·b."""
function _newton_root!(st::_BucklingSearch, a::Float64, Ja::Int, b::Float64, Jb::Int)
    τ = _BUCKLING_TAU
    b0, Jb0 = b, Jb                              # the bracket as given (no member jump inside)
    k = Ja + 1
    x = k <= length(st.λhat) && a < st.λhat[k] < b ? st.λhat[k] : (a + b) / 2
    v = k <= size(st.Vhat, 2) ? st.Vhat[:, k] : ones(length(st.prob.dofs))
    v ./= norm(v)
    xbest = NaN
    closed = false
    for _ in 1:200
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
    closed || b - a <= τ * b || error(
        "solve_buckling!: buckling root $k not isolated to a relative width $τ in 200 steps " *
        "(bracket [$a, $b]).")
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
    factor(λ) = (c = _buckling_count(st.prob, st.ldl, λ); (c[1] < 0 ? nothing : c[2], c[3]))
    λr = _root_in(st.prob, a, Ja, b, Jb, xbest, v, factor, λ -> _buckling_J(st.prob, st.ldl, λ))
    _record_root!(st, a, Ja, b, Jb, λr, v)
    return a, b, Jb
end

"""Record the root(s) in the converged bracket `[a, b]` at `λ`: multiplicity `Jb − Ja`; as many
of them as members whose own count jumps there are those members' own modes (zero nodal
part, the member named, §4.2); the rest are the eigenvectors of K(λ) with the smallest |μ|.
One such vector, with a Newton vector `v` given, is converged from `v` by three steps of inverse
iteration on the factor of K(λ) at the root (the eigenvalue nearest zero, |μ₁| at rounding
against |μ₂| ≥ the bracket's separation from the next root); a cluster, a non-finite
iterate, or a singular K(λ) takes [`_root_vectors`](@ref) (0066 §2.5, D5; §9b N6)."""
function _record_root!(st::_BucklingSearch, a::Float64, Ja::Int, b::Float64, Jb::Int, λ::Float64,
                       v::Union{Nothing, Vector{Float64}} = nothing)
    mult = Jb - Ja
    movers = _J0_movers(st.prob, a, b)
    nm = min(mult, length(movers))
    nfree = length(st.prob.dofs)
    for i in 1:nm
        _found(st) >= st.n && return nothing
        push!(st.λ, λ); push!(st.modes, zeros(nfree)); push!(st.members, movers[i])
    end
    mult - nm > 0 || return nothing
    J, F, K = _buckling_count(st.prob, st.ldl, λ)
    if J >= 0 && mult - nm == 1 && v !== nothing && _found(st) < st.n
        φ = copy(v)
        φ ./= norm(φ)
        φ = _inverse_iterate(F, φ)
        if φ !== nothing
            push!(st.λ, λ); push!(st.modes, φ); push!(st.members, 0)
            return nothing
        end
    end
    V = _root_vectors(F, K, mult - nm, J < 0)
    for i in axes(V, 2)
        _found(st) >= st.n && return nothing
        push!(st.λ, λ); push!(st.modes, V[:, i]); push!(st.members, 0)
    end
    return nothing
end

"""`x ↦ K⁻¹x` on an SSIDS factor of the symmetric (indefinite) K."""
struct _SsidsInverse
    F::_SsidsLDL
end
Base.size(op::_SsidsInverse) = (op.F.n, op.F.n)
Base.size(op::_SsidsInverse, ::Int) = op.F.n
Base.eltype(::_SsidsInverse) = Float64
LinearAlgebra.issymmetric(::_SsidsInverse) = true
LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_SsidsInverse, x::AbstractVector{Float64}) =
    (y .= op.F \ x; y)

"""
    _root_vectors(F, K, m, singular) -> Matrix{Float64}

The `m` eigenvectors (columns, orthonormal) of the symmetric K = K(λ) at a root of multiplicity
`m` whose eigenvalues μ lie nearest zero (0066 §2.5, D5), `F` its SSIDS analysis holding K's
factor: Krylov–Schur on K⁻¹ (largest |θ|, θ = 1/μ) for m + 1 pairs from the vector of ones,
or K⁻¹ formed whole when the Krylov space would be the whole space (§2.6); Rayleigh–Ritz.
When K is `singular` (no factor; §9b N6, user 24 Dec 2026) the same on (K + σI)⁻¹,
σ = `_BUCKLING_TAU_CHECK`·‖K‖₁: the same eigenvectors, eigenvalues μ + σ. The multiplicity is
certified by the count on the same analysis: exactly m eigenvalues of K in (−ρ, ρ),
ρ = √(max(|μ_m|, σ) |μ_{m+1}|) (σ = 0 without the shift), the inertia of K − ρI less that of
K + ρI. `F` is left holding K + ρI. Throws unless the Krylov solve converged and the count
is m.
"""
function _root_vectors(F::_SsidsLDL, K::SparseMatrixCSC{Float64, Int}, m::Int, singular::Bool)
    who = "solve_buckling!"
    n = F.n
    σ = singular ? _BUCKLING_TAU_CHECK * opnorm(K, 1) : 0.0
    singular && _ssids_factor!(F, K .+ σ .* sparse(1.0I, n, n))
    nev = min(m + 1, n)
    op = _SsidsInverse(F)
    if _eig_maxdim(nev) >= n
        Q = Matrix{Float64}(I, n, n)
    else
        dec, hist = partialschur(op; nev = nev, which = :LM, tol = _EIG_KRYLOV_TOL, v1 = ones(n))
        hist.converged || throw(AsapAnalysisError(:nonconvergence,
            "$who: the Krylov–Schur solve for a root's vectors did not converge " *
            "($(hist.nconverged) of $nev pairs).", (dofs = Int[], nodes = Int[], local_dofs = Int[])))
        Q = Matrix{Float64}(dec.Q)
    end
    CQ = reduce(hcat, [F \ view(Q, :, c) for c in axes(Q, 2)])
    H = transpose(Q) * CQ
    E = eigen(Symmetric((H .+ transpose(H)) ./ 2))
    p = sortperm(abs.(E.values); rev = true)
    V = Q * E.vectors[:, p[1:m]]
    if nev > m
        μm, μn = abs(1 / E.values[p[m]] - σ), abs(1 / E.values[p[m + 1]] - σ)
        ρ = sqrt(max(μm, σ) * μn)
        Iρ = ρ .* sparse(1.0I, n, n)
        c = _ssids_factor!(F, K .- Iρ) - _ssids_factor!(F, K .+ Iρ)
        c == m || throw(AsapAnalysisError(:nonconvergence,
            "$who: a root of multiplicity $m (from the bracket's counts) has $c eigenvalues " *
            "of K(λ) in (−$ρ, $ρ); the root's vectors are not certified.",
            (dofs = Int[], nodes = Int[], local_dofs = Int[])))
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

"""A count point at or above `λ` at least `_BUCKLING_POLE_GUARD` away from every member's
clamped pole (each J₀ jump within it steps the point to 2δ above the jump), so an upper bound
is never counted inside a pole's unresolved band (interim, with [`_pole_guard`](@ref)). Gives
up after 64 steps (poles accumulating below an Engesser limit) and returns the last point."""
function _off_pole(prob::_BucklingProblem, λ::Float64)
    δ = _BUCKLING_POLE_GUARD
    for _ in 1:64
        p = _first_J0_jump(prob, λ * (1 - δ), λ * (1 + δ))
        p === nothing && return λ
        λ = max(λ, p) * (1 + 2δ)
    end
    return λ
end

"""
    _buckling_upper(prob, λhat, n, count) -> (λhi, Jhi) or nothing

A load factor below `λmax` with at least `n` roots under it, `J(λhi) = Jhi ≥ n`
(`count(λ)` the count): the smaller of the pencil's n-th estimate (a Ritz bound, 0062 A.7) and
the point where Σ J₀ reaches n (J ≥ J₀), each checked by the count; else the count just below
`λmax` (fewer than n roots there). `nothing` when nothing is compressed (no positive root).
Without `λmax` (no shear-flexible member in compression), the count doubles from the last
estimate up to the pencil's round-off cutoff ([`_buckling_cutoff`](@ref), 0066 §2.7) and
returns the count there, which is 0 when nothing buckles below it (register A-783).
"""
function _buckling_upper(prob::_BucklingProblem, λhat::Vector{Float64}, n::Int, count)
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
    for λ0 in sort!(cands)
        λ = _off_pole(prob, λ0)
        λ < cap || continue
        J = count(λ)
        J >= n && return λ, J
    end
    isfinite(cap) && return cap, count(cap)
    λc = _buckling_cutoff(prob)
    isfinite(λc) || return nothing                # K′(0) = 0: no geometric stiffness at all
    b = isempty(λhat) ? 1.0 : λhat[end]          # no member count: double on J below λc
    while b < λc
        b = _off_pole(prob, b)
        J = count(b)
        J >= n && return b, J
        b *= 2
    end
    return λc, count(λc)
end

"""The cutoff of the linear pencil (K(0), −K′(0)) of the exact solve, λ_c = 1/(μ_cut),
μ_cut = `_BUCKLING_MU_CUT`·ρ, ρ the spectral radius of L⁻¹(−K′(0))L⁻ᵀ on the Cholesky factor
of K(0) (0066 §2.4, as `_buckling_pencil`): a factor above it is round-off, not buckling.
`Inf` when K′(0) = 0."""
function _buckling_cutoff(prob::_BucklingProblem)
    F = cholesky(Symmetric(_buckling_K(prob, 0.0)))
    ρ = _spectral_radius(F, -_buckling_K(prob, 0.0; deriv = true), "solve_buckling!")
    return ρ == 0 ? Inf : 1 / (_BUCKLING_MU_CUT * ρ)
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
    λhat, Vhat, _, _ = _buckling_pencil(model, _first_order_kg(model), min(n, length(prob.dofs)))
    ldl = _buckling_ldl(prob)
    up = _buckling_upper(prob, λhat, n, λ -> _buckling_J(prob, ldl, λ))
    st = _BucklingSearch(prob, n, λhat, Vhat, Float64[], Vector{Float64}[], Int[], ldl)
    up === nothing || _isolate!(st, 0.0, 0, up[1], up[2])
    k = _found(st)
    bound, cnt = up === nothing ? (Inf, 0) : up
    if k == n && st.λ[k] * (1 + 2 * _EIG_CLUSTER_RTOL) < bound
        bound = st.λ[k] * (1 + 2 * _EIG_CLUSTER_RTOL)
        cnt = _buckling_J(prob, ldl, bound)
    end
    if k == 0
        @warn "No valid buckling modes found"
        return BucklingResult(Float64[], zeros(model.nDOFs, 0), Int[], bound, cnt)
    end
    Φ = _expand(prob, reduce(hcat, st.modes), model.nDOFs)       # φ = Tφ_r (0061 §3.1)
    return BucklingResult(st.λ, _normalize_modes!(Φ), st.members, bound, cnt)
end

"""Whether J(λ) = 0 (0062 §4.2, sparse backend): J₀(λ) = 0 and the sparse Cholesky factor of
K(λ) succeeds; with the factor and K(λ) when it does. `F0`, a factor on K(λ)'s fixed pattern
(that of K(0)), is copied and refactored numerically: its ordering and symbolic analysis are
reused."""
function _buckling_spd(prob::_BucklingProblem, λ::Float64, F0)
    _buckling_J0(prob, λ) == 0 || return false, nothing, nothing
    K = _buckling_K(prob, λ)
    F = cholesky!(copy(F0), Symmetric(K); check = false)
    return issuccess(F) ? (true, F, K) : (false, nothing, nothing)
end

"""
    _exact_first_root(model) -> Float64

The smallest root of K(λ)φ = 0 by the sparse backend (0062 §4.2, Q4): J(λ) = 0 exactly when
J₀(λ) = 0 and the sparse Cholesky factor of K(λ) succeeds; Newton from below by inverse
iteration on that factor; a step the count rejects is polished on the LU factor and returned
when the counts certify it (J = 0 at λ(1 − τc), 1 at λ(1 + τc), `_BUCKLING_TAU_CHECK`), else
followed by bisection; a step at Newton's rounding floor is closed by the count at λ(1 + τc);
the upper bound from a pencil Rayleigh quotient (power iteration on
the factor of S) or the first member count jump. Inf (with the warning) when nothing is
compressed or no root lies below `λmax`.
"""
function _exact_first_root(model::Model)
    τ = _BUCKLING_TAU
    prob = _BucklingProblem(model)
    K = _buckling_K(prob, 0.0)
    F = cholesky(Symmetric(K))                   # succeeds: S was checked positive definite
    F0 = F                                       # the pattern's ordering and analysis, reused
    # pencil Rayleigh quotients from a few power steps on S⁻¹(−K′(0)): an upper bound (A.7)
    Kp0 = _buckling_K(prob, 0.0; deriv = true)
    v = ones(length(prob.dofs))
    λhat = Float64[]
    for _ in 1:8
        w = F \ (-(Kp0 * v))
        all(isfinite, w) && norm(w) > 0 || break
        v = w ./ norm(w)
        den = -dot(v, Kp0 * v)
        den > 0 && (λhat = [dot(v, K * v) / den])
    end
    up = _buckling_upper(prob, λhat, 1, λ -> _buckling_spd(prob, λ, F0)[1] ? 0 : 1)
    if up === nothing || up[2] < 1
        @warn "No valid buckling modes found"
        return Inf
    end
    a, b = 0.0, up[1]
    p = _first_J0_jump(prob, a, b)
    if p !== nothing
        b = min(b, p * (1 + τ / 4))
        _pole_guard(prob, p, a, 0, b, 1, λ -> _buckling_spd(prob, λ, F0)[1] ? 0 : 1)
    end
    x, xbest = a, NaN
    closed, rejected = false, false
    sparse_lu(λ) = (Kλ = _buckling_K(prob, λ); (lu(Kλ), Kλ))
    tc = _BUCKLING_TAU_CHECK
    for _ in 1:400
        # Newton from the last point below the root; after a rejected step, bisection (the same
        # factor would predict the same point again)
        xr = rejected ? NaN : _buckling_newton(prob, x, F, K, v)
        a <= xr <= b && (xbest = xr)
        b - a <= τ * b && break
        if abs(xr - x) <= τ * abs(xr) / 2
            # Newton at its rounding floor: close by the count at xr(1 + τc), the count's own
            # resolution (`_BUCKLING_TAU_CHECK`), as the dense path
            hi = xr * (1 + _BUCKLING_TAU_CHECK)
            hi < b || (closed = true; break)
            ok, Fn, Kn = _buckling_spd(prob, hi, F0)
            ok || (b = hi; closed = true; break)
            a, x, F, K = hi, hi, Fn, Kn
            continue
        end
        xn = a < xr < b ? xr : (a + b) / 2
        ok, Fn, Kn = _buckling_spd(prob, xn, F0)
        if ok
            a, x, F, K = xn, xn, Fn, Kn
        else
            b = xn
            # a rejected Newton step lands just past the root (from below on a concave μ(λ)):
            # polish from it on the LU factor and certify as `_root_in` does, J = 0 at
            # xc(1 − τc) and J = 1 at xc(1 + τc); else bisection goes on
            if xn == xr
                xc = _polish(prob, xn, copy(v), sparse_lu)
                if isfinite(xc) && a < xc * (1 - tc) && xc < b
                    _buckling_spd(prob, xc * (1 - tc), F0)[1] &&
                        (xc * (1 + tc) >= b || !_buckling_spd(prob, xc * (1 + tc), F0)[1]) &&
                        return xc
                end
            end
        end
        rejected = !ok
    end
    closed || b - a <= τ * b || error(
        "critical_load_factor: the first buckling root was not isolated to a relative width $τ " *
        "in 400 steps (bracket [$a, $b]).")
    return _root_in(prob, a, 0, b, 1, xbest, v, sparse_lu, λ -> _buckling_spd(prob, λ, F0)[1] ? 0 : 1)
end

# =============================================================================
# Utility Functions
# =============================================================================

"""
    critical_load_factor(model) -> Float64

The first (most critical) buckling load factor: the root [`solve_buckling!`](@ref)`(model; n = 1)`
returns, found alone (`_exact_first_root`; the pencil without frame elements).

Overwrites the model's solution: `model.u`, the reactions and the element forces become the
first-order (linear) state, as `solve_buckling!` writes them. A P-Δ state from
`solve_pdelta!` is replaced; read it before calling this.
"""
function critical_load_factor(model::Model)
    _first_order_state!(model)  # processes the model first if needed
    if isempty(model.frame_elements)
        result = _solve_buckling_eigen(model, _first_order_kg(model), 1)
        return isempty(result.load_factors) ? Inf : result.load_factors[1]
    end
    return _exact_first_root(model)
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
