# =============================================================================
# The certified sparse eigen solve (proposal 0066, approved 22 Dec 2026)
# =============================================================================
#
# One routine for the modal pencil (K, M_r) and the linear buckling pencil (K, −K_G,r):
# Krylov–Schur (ArnoldiMethod) on C = L⁻¹BL⁻ᵀ, K = PᵀLLᵀP the stiffness factor (shift-invert
# at σ = 0, §1.1), Rayleigh–Ritz, checks on the pairs, and an inertia count of K − σB by
# SPRAL's SSIDS (Sylvester's law of inertia, §2.2) that certifies no eigenvalue below the
# returned bound is missing. The count's binding is the first half of this file.

# -----------------------------------------------------------------------------
# SPRAL SSIDS: the inertia count (§1.3)
# -----------------------------------------------------------------------------

# Mirrors of `struct spral_ssids_options` and `struct spral_ssids_inform` (spral_ssids.h of
# SPRAL_jll 2025.9.18, field for field).
struct _SsidsOptions
    array_base::Cint
    print_level::Cint
    unit_diagnostics::Cint
    unit_error::Cint
    unit_warning::Cint
    ordering::Cint
    nemin::Cint
    ignore_numa::Bool
    use_gpu::Bool
    min_gpu_work::Int64
    max_load_inbalance::Cfloat
    gpu_perf_coeff::Cfloat
    scaling::Cint
    small_subtree_threshold::Int64
    cpu_block_size::Cint
    action::Bool
    pivot_method::Cint
    small::Cdouble
    u::Cdouble
    unused::NTuple{80, UInt8}
end

struct _SsidsInform
    flag::Cint
    matrix_dup::Cint
    matrix_missing_diag::Cint
    matrix_outrange::Cint
    matrix_rank::Cint
    maxdepth::Cint
    maxfront::Cint
    num_delay::Cint
    num_factor::Int64
    num_flops::Int64
    num_neg::Cint
    num_sup::Cint
    num_two::Cint
    stat::Cint
    cuda_error::Cint
    cublas_error::Cint
    maxsupernode::Cint
    unused::NTuple{76, UInt8}
end

"""The SSIDS options, pinned (0066 §1.3) so that a SPRAL update cannot change them: 1-based
CSC, no output, METIS ordering (`ordering = 1`), the caller's diagonal scaling (`scaling = 0`
with the factor's `scale`, [`_SsidsLDL`](@ref)), threshold partial pivoting
(`pivot_method = 2`, `u = 0.01`, `small = 1e-20` on the scaled matrix), and
`action = false`: a singular matrix stops the factorization instead of continuing (its count
is not an inertia). Every other field (block sizes, GPU, NUMA) is SPRAL's default and affects
speed only."""
function _ssids_options()
    o = Ref{_SsidsOptions}()
    ccall((:spral_ssids_default_options, SPRAL_jll.libspral), Cvoid, (Ref{_SsidsOptions},), o)
    x = o[]
    return _SsidsOptions(Cint(1), Cint(-1), x.unit_diagnostics, x.unit_error, x.unit_warning,
        Cint(1), x.nemin, x.ignore_numa, false, x.min_gpu_work, x.max_load_inbalance,
        x.gpu_perf_coeff, Cint(0), x.small_subtree_threshold, x.cpu_block_size, false,
        Cint(2), 1e-20, 0.01, x.unused)
end

"""The OpenMP variables SSIDS needs (flag −53 without `OMP_CANCELLATION`, warning +50
without `OMP_PROC_BIND`). Both must be `TRUE` before Asap loads (0066 §9b N1, user 24 Dec
2026): the OpenMP runtime reads them when SPRAL_jll loads, before `__init__` runs, so setting
them in-process has no effect."""
const _SSIDS_OMP = ("OMP_CANCELLATION", "OMP_PROC_BIND")

"""At load (`__init__`): forward the LP64 OpenBLAS (SSIDS calls `dgemm_` with 32-bit
integers) to libblastrampoline beside Julia's ILP64 one, replacing nothing (`clear = false`).
The OpenMP variables are not set here (`_SSIDS_OMP`)."""
function _ssids_init!()
    LinearAlgebra.BLAS.lbt_forward(OpenBLAS32_jll.libopenblas_path; clear = false)
    return nothing
end

"""Throw unless SSIDS can run here: both OpenMP variables `TRUE` and an LP64 BLAS loaded in
libblastrampoline (another package may have cleared it after load)."""
function _ssids_check_environment(who::String)
    for v in _SSIDS_OMP
        uppercase(get(ENV, v, "")) == "TRUE" || error(
            "$who: the inertia count (SPRAL SSIDS) needs the environment variable $v=TRUE " *
            "before Julia loads Asap; it is $(repr(get(ENV, v, nothing))). Start Julia with " *
            "both set, e.g. `OMP_CANCELLATION=TRUE OMP_PROC_BIND=TRUE julia`; setting them " *
            "after `using Asap` has no effect (0066 §9b N1).")
    end
    any(l -> l.interface === :lp64, LinearAlgebra.BLAS.get_config().loaded_libs) || error(
        "$who: no LP64 BLAS is loaded in libblastrampoline, which the inertia count (SPRAL " *
        "SSIDS) needs; something cleared the one Asap forwards at load. Reload it with " *
        "`LinearAlgebra.BLAS.lbt_forward(OpenBLAS32_jll.libopenblas_path; clear = false)`.")
    return nothing
end

"""
    _SsidsLDL

SSIDS's analysis of a symmetric sparse pattern, done once (`_ssids_analyse`), and the factor
of the latest matrix on it (`_ssids_factor!`, which returns the matrix's inertia count;
`F \\ b` solves with that factor). The pattern is the lower triangle of the symmetrized
pattern with the full diagonal; a matrix with an entry outside it is refused. One analysis
reused at every λ of the exact frame solve (0066 §2.5; 0064 L8).

Every factor is of `S A S`, S = Diagonal(`scale`) (positive, fixed per analysis, from the
problem's reference stiffness: 0066 §2.7 D5). Its inertia is A's (Sylvester), and SSIDS
solves with A itself (`F \\ b` returns A⁻¹b); the scaling only makes the pivot threshold
`small` relative to each DOF's own stiffness instead of absolute in the model's units.
"""
mutable struct _SsidsLDL
    n::Int
    colptr::Vector{Int}                 # the lower-triangle pattern (CSC, 1-based)
    rowval::Vector{Int}
    ptr::Vector{Int64}                  # the same, as SSIDS takes it
    row::Vector{Cint}
    val::Vector{Float64}                # the latest matrix's values on the pattern
    akeep::Base.RefValue{Ptr{Cvoid}}
    fkeep::Base.RefValue{Ptr{Cvoid}}
    opt::Base.RefValue{_SsidsOptions}
    num_neg::Int                        # −1 until a factor succeeds
    who::String
    scale::Vector{Float64}              # S: SSIDS factors S A S (0066 §2.7 D5)
end

"""SSIDS's analysis (ordering, symbolic factor) of the pattern of `P + Pᵀ` with the full
diagonal, for factors scaled by `scale` ([`_SsidsLDL`](@ref)); freed by its finalizer or
`_ssids_free!`."""
function _ssids_analyse(P::SparseMatrixCSC{Float64, Int}, who::String, scale::Vector{Float64})
    n = size(P, 1)
    size(P, 2) == n || throw(DimensionMismatch("$who: the inertia count needs a square matrix"))
    length(scale) == n && all(s -> isfinite(s) && s > 0, scale) || throw(ArgumentError(
        "$who: the factor's scaling must be $n positive finite numbers."))
    _ssids_check_environment(who)
    I, J, _ = findnz(P)
    L = sparse(vcat(max.(I, J), 1:n), vcat(min.(I, J), 1:n), 1.0, n, n)
    F = _SsidsLDL(n, L.colptr, L.rowval, Vector{Int64}(L.colptr), Vector{Cint}(L.rowval),
                  zeros(nnz(L)), Ref{Ptr{Cvoid}}(C_NULL), Ref{Ptr{Cvoid}}(C_NULL),
                  Ref(_ssids_options()), -1, who, scale)
    finalizer(_ssids_free!, F)
    inf = Ref{_SsidsInform}()
    ccall((:spral_ssids_analyse, SPRAL_jll.libspral), Cvoid,
        (Bool, Cint, Ptr{Cint}, Ptr{Int64}, Ptr{Cint}, Ptr{Cdouble}, Ref{Ptr{Cvoid}},
         Ref{_SsidsOptions}, Ref{_SsidsInform}),
        false, Cint(n), C_NULL, F.ptr, F.row, C_NULL, F.akeep, F.opt, inf)
    _ssids_flag(inf[], who, "analyse")
    return F
end

function _ssids_free!(F::_SsidsLDL)
    ccall((:spral_ssids_free, SPRAL_jll.libspral), Cint, (Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}),
          F.akeep, F.fkeep)
    F.akeep[] = C_NULL; F.fkeep[] = C_NULL; F.num_neg = -1      # safe to call twice
    return nothing
end

"""SSIDS's flag for a singular matrix under `action = false` (SSIDS_ERROR_SINGULAR)."""
const _SSIDS_SINGULAR = -5

"""
    _ssids_factor!(F, A, allow_singular = false) -> Int

Factor the symmetric sparse matrix `A` on `F`'s analysed pattern by SSIDS's threshold-pivoted
LDLᵀ (1×1 and 2×2 pivots; backward stable, so its count is the inertia of a matrix near `A`,
0066 §1.3) and return the number of negative eigenvalues. `A` is symmetrized here,
`(A + Aᵀ)/2`, and only that symmetrization is used anywhere (its lower triangle goes to
SSIDS). Throws on an entry outside the pattern, on any nonzero SSIDS flag, warnings
included, and unless the factor has full rank; with `allow_singular`, a singular `A`
(SSIDS's flag `_SSIDS_SINGULAR`, or a rank below n) returns −1 instead, and `F` holds no
factor (0066 §9b N6: the exact frame solve's singular K(λ) is a root).
"""
function _ssids_factor!(F::_SsidsLDL, A::SparseMatrixCSC{Float64, Int}, allow_singular::Bool = false)
    size(A) == (F.n, F.n) || throw(DimensionMismatch(
        "$(F.who): the matrix is $(size(A)); the analysed pattern is $(F.n) × $(F.n)."))
    val = F.val
    fill!(val, 0.0)
    @inbounds for j in 1:F.n, k in nzrange(A, j)
        i = A.rowval[k]
        r, c = max(i, j), min(i, j)
        lo, hi = F.colptr[c], F.colptr[c + 1] - 1
        p = searchsortedfirst(view(F.rowval, lo:hi), r) + lo - 1
        (p <= hi && F.rowval[p] == r) || throw(ArgumentError(
            "$(F.who): entry ($i, $j) of the matrix lies outside the analysed pattern."))
        val[p] += i == j ? A.nzval[k] : A.nzval[k] / 2
    end
    F.num_neg = -1
    F.fkeep[] == C_NULL || ccall((:spral_ssids_free_fkeep, SPRAL_jll.libspral), Cint,
                                 (Ref{Ptr{Cvoid}},), F.fkeep)
    F.fkeep[] = C_NULL
    inf = Ref{_SsidsInform}()
    ccall((:spral_ssids_factor, SPRAL_jll.libspral), Cvoid,
        (Bool, Ptr{Int64}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}, Ref{Ptr{Cvoid}},
         Ref{_SsidsOptions}, Ref{_SsidsInform}),
        false, F.ptr, F.row, val, F.scale, F.akeep[], F.fkeep, F.opt, inf)
    singular = inf[].flag == _SSIDS_SINGULAR || (inf[].flag == 0 && inf[].matrix_rank < F.n)
    singular && allow_singular && return -1
    _ssids_flag(inf[], F.who, "factor")
    inf[].matrix_rank == F.n || throw(AsapAnalysisError(:nonconvergence,
        "$(F.who): the inertia count's factor has rank $(inf[].matrix_rank) < $(F.n): the " *
        "matrix is singular, so its count is not an inertia.", _INERTIA_DATA))
    F.num_neg = Int(inf[].num_neg)
    return F.num_neg
end

"""`F \\ b`: the solve with the latest factor on `F` (`_ssids_factor!`)."""
function Base.:\(F::_SsidsLDL, b::AbstractVector{Float64})
    F.num_neg >= 0 || throw(ArgumentError("$(F.who): no factor to solve with."))
    length(b) == F.n || throw(DimensionMismatch("$(F.who): the right-hand side has $(length(b)) entries; the factor $(F.n)."))
    x = Vector{Float64}(b)
    inf = Ref{_SsidsInform}()
    ccall((:spral_ssids_solve1, SPRAL_jll.libspral), Cvoid,
        (Cint, Ptr{Cdouble}, Ptr{Cvoid}, Ptr{Cvoid}, Ref{_SsidsOptions}, Ref{_SsidsInform}),
        Cint(0), x, F.akeep[], F.fkeep[], F.opt, inf)
    _ssids_flag(inf[], F.who, "solve")
    return x
end

"""
    _inertia_count(A, who, scale) -> Int

The number of negative eigenvalues of the symmetric sparse matrix `A`: one SSIDS analysis
and factor (`_ssids_factor!`) of `S A S`, S = Diagonal(`scale`), freed at once.
"""
function _inertia_count(A::SparseMatrixCSC{Float64, Int}, who::String, scale::Vector{Float64})
    F = _ssids_analyse(A, who, scale)
    try
        return _ssids_factor!(F, A)
    finally
        _ssids_free!(F)
    end
end

"""The SSIDS scaling of a positive definite stiffness `K` (0066 §2.7 D5): `1/√Kᵢᵢ`, each
DOF's own stiffness, so that `S K S` has a unit diagonal. Throws on a diagonal entry that is
not positive (K is then not positive definite)."""
function _stiffness_scale(K::SparseMatrixCSC{Float64, Int}, who::String)
    d = Vector{Float64}(diag(K))
    all(x -> isfinite(x) && x > 0, d) || throw(ArgumentError(
        "$who: the stiffness has a diagonal entry that is not positive; it is not positive " *
        "definite, so it cannot scale the inertia counts."))
    return 1 ./ sqrt.(d)
end

@noinline function _ssids_flag(inf::_SsidsInform, who::String, phase::String)
    inf.flag == 0 && return nothing
    hint = inf.flag == -53 ? " (OMP_CANCELLATION was not TRUE when the OpenMP runtime loaded: start Julia with OMP_CANCELLATION=TRUE OMP_PROC_BIND=TRUE)" :
           inf.flag == 50 ? " (OMP_PROC_BIND was not TRUE when the OpenMP runtime loaded: start Julia with OMP_CANCELLATION=TRUE OMP_PROC_BIND=TRUE)" : ""
    throw(AsapAnalysisError(:nonconvergence,
        "$who: SPRAL SSIDS $phase returned flag $(inf.flag)$hint; the inertia count needs flag 0.",
        _INERTIA_DATA))
end

"""The `data` of an SSIDS failure where it is raised (`_ssids_factor!`, `_ssids_flag`):
`(reason = :inertia,)`. The callers own the shape (A-1061): the pencil count rethrows it as
`(reason, found, counted, bound)`, the exact frame search as `(reason, bracket, steps)`
(`_with_inertia_data`)."""
const _INERTIA_DATA = (reason = :inertia,)

"""`f()`, with an SSIDS failure (`data === _INERTIA_DATA`) rethrown with the caller's `data`
(A-1061); any other exception passes unchanged."""
function _with_inertia_data(f, data::NamedTuple)
    try
        return f()
    catch err
        err isa AsapAnalysisError && err.data === _INERTIA_DATA || rethrow()
        e = err::AsapAnalysisError
        throw(AsapAnalysisError(e.kind, e.message, data))
    end
end

# -----------------------------------------------------------------------------
# The operator C = L⁻¹BL⁻ᵀ on the stiffness factor, and its deflation
# -----------------------------------------------------------------------------

"""`C x = L⁻¹ B L⁻ᵀ x` on the CHOLMOD factor `F` of K (`K = PᵀLLᵀP`): symmetric; its
eigenvalues are μ = 1/λ of the pencil (K, B), its vectors y with φ = L⁻ᵀy (`F.UP \\ y`).
`Q`, when given, deflates: `(I − QQᵀ) C (I − QQᵀ)`."""
struct _ShiftInvert{TF}
    F::TF
    B::SparseMatrixCSC{Float64, Int}
    Q::Matrix{Float64}
end
Base.size(op::_ShiftInvert) = (size(op.B, 1), size(op.B, 1))
Base.size(op::_ShiftInvert, i::Int) = size(op.B, 1)
Base.eltype(::_ShiftInvert) = Float64
LinearAlgebra.issymmetric(::_ShiftInvert) = true
_deflate(Q::Matrix{Float64}, x) = isempty(Q) ? x : x .- Q * (transpose(Q) * x)
_apply(op::_ShiftInvert, x::AbstractVector{Float64}) =
    _deflate(op.Q, op.F.PtL \ (op.B * (op.F.UP \ _deflate(op.Q, Vector{Float64}(x)))))
LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_ShiftInvert, x::AbstractVector{Float64}) =
    (y .= _apply(op, x); y)

"""ArnoldiMethod's `partialschur(op; kw...)`, its Hessenberg QR's iteration limit rethrown as
an [`AsapAnalysisError`](@ref) `(:nonconvergence, …, data)`: it throws a bare String, seen on
exact clusters of ~200 equal eigenvalues (identical unconnected components, whose Krylov
breakdowns ArnoldiMethod refills with unseeded `rand!`). An interim guard (coordinator, 26 Dec
2026); the robust fix is block or deterministic restarts (register)."""
function _partialschur(op, who::String, data::NamedTuple; kw...)
    try
        return partialschur(op; kw...)
    catch err
        err == "QR algorithm did not converge" || rethrow()
        throw(AsapAnalysisError(:nonconvergence, "$who: ArnoldiMethod's QR iteration did not " *
            "converge on a Krylov space for $(kw[:nev]) pairs of the $(size(op, 1))-DOF operator; " *
            "an exact cluster of that order of equal eigenvalues (identical unconnected " *
            "components) causes this.", data))
    end
end

"""An orthonormal basis of the wanted invariant subspace of `op` from Krylov–Schur, `nev`
pairs of largest real part, start vector `v1`. Throws unless ArnoldiMethod converged."""
function _krylov_basis(op::_ShiftInvert, nev::Int, v1::Vector{Float64}, who::String)
    # subspace: ArnoldiMethod's default, min(max(20, 2nev), n) (`_eig_maxdim`)
    dec, hist = _partialschur(op, who, _eig_data(:krylov, 0, -1, NaN);
                              nev = nev, which = :LR, tol = _EIG_KRYLOV_TOL, v1 = v1)
    hist.converged || throw(AsapAnalysisError(:nonconvergence,
        "$who: the Krylov–Schur eigen solve did not converge ($(hist.nconverged) of $nev " *
        "pairs after $(hist.mvproducts) operator products).",
        _eig_data(:krylov, hist.nconverged, -1, NaN)))
    return Matrix{Float64}(dec.Q)
end

"""The Krylov–Schur tolerance on C, relative (0066 §8: fixed, no keyword; the checks on the
pairs and the count decide acceptance, not this)."""
const _EIG_KRYLOV_TOL = 1e-12
"""The extra pairs computed beyond the k wanted (0066 §2.2); the gap search then doubles the
basis (at least this many more) until the cluster closes or the basis is the whole space."""
const _EIG_EXTRA = 2

"""The `data` of the certified eigen solve's `:nonconvergence` errors (0066 §2.2; documented in
[`AsapAnalysisError`](@ref)): `reason`; `found`, the pairs found that pass the checks;
`counted`, the inertia count (−1 when none was taken); `bound`, the λ the count was taken at or
the λ the failure concerns (`NaN` when none)."""
_eig_data(reason::Symbol, found::Int, counted::Int, bound::Float64) =
    (reason = reason, found = found, counted = counted, bound = bound)
"""ArnoldiMethod's subspace for `nev` pairs; the Krylov space is the whole space when it
reaches n (§2.6)."""
_eig_maxdim(nev::Int) = max(20, 2 * nev)

# -----------------------------------------------------------------------------
# The certified solve (§2.2)
# -----------------------------------------------------------------------------

"""
    _certified_lowest(F, K, B, k, λtop, νtop, who) -> (λ, Φ, bound, count)

The `k` lowest eigenvalues λ > 0 of the symmetric pencil `(K − λB)φ = 0` (K positive definite
with CHOLMOD factor `F`; B symmetric, semi-definite for modes, indefinite for buckling) and
their vectors (columns of `Φ`, K-orthonormal), with the certificate: exactly `count`
eigenvalues lie in (0, `bound`) (Sylvester's law of inertia on `K − bound·B`, SSIDS).
`λtop` is the largest λ of interest (`Inf` for modes; the buckling cutoff λ_max) and `νtop`
the number of eigenvalues below it (for modes the rank r of the mass, its DOFs with mass; for
buckling the count at λ_max), so that k ≤ νtop; Ritz values past the νtop-th are round-off
and dropped. Proposal 0066 §2.2:

1. Krylov–Schur on C for k + 2 pairs from the start vector of ones (deterministic); throws
   unless converged. Ritz values μ ≤ `_EIG_GHOST`·max|μ| are round-off, not eigenvalues,
   and dropped (`_rayleigh_ritz`). When the Krylov space would be the whole space (`maxdim ≥ n`) the basis
   is the identity (§2.6): the same operator and checks.
2. Rayleigh–Ritz on the basis, so the pairs are those of a symmetric problem; each λ the
   Rayleigh quotient on the pencil (`_rayleigh_ritz`).
3. Each pair's normwise backward error on the pencil ≤ `_EIG_RESULT_RTOL`, and the basis
   orthonormal to the same.
4. The gap: j = the first index ≥ k with λ_{j+1} ≥ λ_j(1 + 4·rtol) (rtol =
   `_EIG_CLUSTER_RTOL`); bound σ_c = λ_j(1 + 2·rtol). Without a gap among the pairs found, the
   basis doubles (at least 2 more pairs) from a start it does not hold, until the cluster
   closes or the basis is the whole space. Stop rule: a growth that keeps no new pair met only
   ghost-cut values, so the next eigenvalue lies past the resolution; the cluster closes at j,
   and the count decides (a count above j restarts as in 5, then throws `:unresolved`). Fewer than k pairs
   throws (F-2, `:unresolved`): a converged basis holds the largest μ, so the missing ones lie
   past the ghost cut, more than 1/`_EIG_GHOST` above λ₁. When every eigenvalue below a finite λtop is found, the bound is λtop and the count
   νtop. For modes (λtop = `Inf`) the count is taken at λ_j(1 + 2·rtol), and the bound is
   `Inf` only when j = νtop (the DOFs with mass bound the finite eigenvalues from above):
   ghost-cut Ritz values may be real eigenvalues, so a smaller j keeps the finite bound.
5. The count ν = inertia of `K − σ_c B`: ν = j certifies; ν > j restarts on the deflated
   operator from (I − QQᵀ)·1, then (I − QQᵀ)·(1, …, n)/n, then a vector of
   `MersenneTwister(66)` (a start the basis already holds, norm ≤ 1e-8 of the vector's, is
   skipped), joining the bases; then throws. ν < j throws.
"""
function _certified_lowest(F, K::SparseMatrixCSC{Float64, Int}, B::SparseMatrixCSC{Float64, Int},
                           k::Int, λtop::Float64, νtop::Int, who::String)
    n = size(K, 1)
    rt = _EIG_CLUSTER_RTOL
    nK = opnorm(K, 1); nB = opnorm(B, 1)
    sK = _stiffness_scale(K, who)          # the counts' scaling (D5)
    full = _eig_maxdim(k + _EIG_EXTRA) >= n
    op = _ShiftInvert(F, B, zeros(n, 0))
    starts = (ones(n), collect(1.0:n) ./ n, randn(MersenneTwister(66), n))
    nev = k + _EIG_EXTRA
    Q = full ? Matrix{Float64}(I, n, n) : _krylov_basis(op, min(nev, n), ones(n), who)
    kept = 0                               # pairs kept before the last growth of the basis
    closed = false                         # the next eigenvalue is known past the resolution
    restarts = 0
    while true
        λ, Y, Φ = _rayleigh_ritz(op, Q, λtop, K, B)
        # The pencil has only νtop eigenvalues below λtop: any further Ritz value is round-off
        # (a massless direction of a singular mass), not an eigenvalue.
        length(λ) > νtop && ((λ, Y, Φ) = (λ[1:νtop], Y[:, 1:νtop], Φ[:, 1:νtop]))
        complete = full || size(Q, 2) >= n || length(λ) >= νtop   # every Ritz value kept is in λ
        # F-2: never fewer than asked. Fewer than k pairs: either the start vector missed an
        # eigenspace (one direction of a multiple eigenvalue), which the restarts on the deflated
        # operator find (as for a count above the pairs, step 5), or the rest are ghost-cut, more
        # than 1/`_EIG_GHOST` above λ₁, past what C resolves (critic B-1: both paths). Once the
        # restarts are used up, the count at σg = min(λtop, λ₁/`_EIG_GHOST`) tells which: no more
        # eigenvalues below σg than the pairs kept proves the second (A-1062 critic).
        if length(λ) < k
            m = length(λ)
            v1, restarts = _fresh_start(Q, starts, restarts + 1)
            if !isempty(v1)
                Qd = _krylov_basis(_ShiftInvert(F, B, Q), min(k - m + _EIG_EXTRA, n - size(Q, 2)), v1, who)
                Q = Matrix{Float64}(qr(hcat(Q, Qd)).Q)
                continue
            end
            σg = isempty(λ) ? λtop : min(λtop, λ[1] / _EIG_GHOST)
            νg = σg >= λtop ? νtop : let σ = σg
                _with_inertia_data(() -> _inertia_count(K .- σ .* B, who, sK), _eig_data(:inertia, m, -1, σ))
            end
            νg > m && throw(AsapAnalysisError(:nonconvergence,
                "$who: only $m of the $k eigenvalues asked are resolved, but the inertia count " *
                "found $νg below $σg: the count was not reached after the $(length(starts)) " *
                "start vectors (0066 §2.2); ask for at most $m.", _eig_data(:count_above, m, νg, σg)))
            throw(AsapAnalysisError(:nonconvergence,
                "$who: only $m of the $k eigenvalues asked are resolved: the rest lie more " *
                "than 1/(16ε) ≈ $(round(1 / _EIG_GHOST; sigdigits = 2)) times λ₁ = $(isempty(λ) ? NaN : λ[1]) " *
                "above it, past the solve's resolution (0066 §2.2; the count below $σg is $νg); " *
                "ask for at most $m.", _eig_data(:unresolved, m, νg, σg)))
        end
        j = min(k, length(λ))
        while j >= 1 && j < length(λ) && λ[j + 1] < λ[j] * (1 + 4 * rt)
            j += 1
        end
        if j == length(λ) && !complete && !closed
            # no gap among the pairs found: the basis doubles (at least `_EIG_EXTRA` more) until
            # the cluster closes or the basis is the whole space (§2.2, critic B2: identical bays).
            # Stop rule: a growth that kept no new pair met only ghost-cut values, so the next
            # eigenvalue lies past the resolution, more than 1/(16ε) times λ₁ above λ_j: the
            # cluster closes at j, and the count at λ_j(1 + 2·rtol) below certifies it or throws
            # (critic on df7397a: growth toward n × n on a chain with a 1e-12 tip mass).
            if length(λ) <= kept
                closed = true                  # the pairs on this Q stand: on to the count
            else
                kept = length(λ)
                v1, _ = _fresh_start(Q, starts)
                isempty(v1) && throw(AsapAnalysisError(:nonconvergence,
                    "$who: eigenvalues $(k)–$(j) form a cluster with no relative gap of $(4rt) and " *
                    "no start vector extends the basis (values $(λ[k:j])).",
                    _eig_data(:cluster, j, -1, λ[j])))
                Qd = _krylov_basis(_ShiftInvert(F, B, Q), min(max(_EIG_EXTRA, size(Q, 2)), n - size(Q, 2)), v1, who)
                Q = Matrix{Float64}(qr(hcat(Q, Qd)).Q)
                continue
            end
        end
        _check_pairs(K, B, nK, nB, λ, Y, Φ, j, who)
        if j == length(λ) && complete && isfinite(λtop)   # complete: everything below λtop
            bound, ν = λtop, νtop
        elseif j == length(λ) && complete             # complete, λtop = Inf: still counted
            # Inf only when j = νtop, an upper bound on the finite eigenvalues (the DOFs with
            # mass): Ritz values the ghost cut dropped may be real eigenvalues (critic A1/B1)
            bound = λ[j] * (1 + 2 * rt)
            ν = let σ = bound                  # a fresh binding: `bound` is reassigned (no Core.Box)
                _with_inertia_data(() -> _inertia_count(K .- σ .* B, who, sK), _eig_data(:inertia, j, -1, σ))
            end
            ν == j == νtop && (bound = Inf)
        else
            bound = λ[j] * (1 + 2 * rt)
            ν = bound >= λtop ? νtop : let σ = bound
                _with_inertia_data(() -> _inertia_count(K .- σ .* B, who, sK), _eig_data(:inertia, j, -1, σ))
            end
            bound = min(bound, λtop)
        end
        if ν == j
            kk = min(k, j)
            return λ[1:kk], Φ[:, 1:kk], bound, ν
        end
        ν < j && throw(AsapAnalysisError(:nonconvergence,
            "$who: certified eigen solve: the inertia count found $ν eigenvalues below " *
            "$bound, but $j pairs that pass the residual and orthonormality checks lie below " *
            "it; the count or the factor is wrong (values $(λ[1:j])).",
            _eig_data(:count_below, j, ν, bound)))
        # Missed eigenvalues below bound: Krylov on (I − QQᵀ)C(I − QQᵀ), joined to the basis,
        # from the next start vector that the basis does not already contain. Each start once:
        # a Krylov–Schur basis holds converged Schur vectors, not its start, so a start is never
        # used up by the basis (the bound on the restarts). A cluster closed by the stop rule
        # restarts too: a start vector that misses an eigenspace (one direction of a multiple
        # eigenvalue) leaves the count above the pairs as well (A-1062 (1)); only once the
        # restarts are used up do the rest lie at the resolution.
        v1, restarts = _fresh_start(Q, starts, restarts + 1)
        isempty(v1) && closed && throw(AsapAnalysisError(:nonconvergence,
            "$who: the inertia count found $ν eigenvalues below $bound but $j are resolved after " *
            "$restarts restarts: the rest lie at the solve's resolution, 1/(16ε) ≈ " *
            "$(round(1 / _EIG_GHOST; sigdigits = 2)) times λ₁ = $(λ[1]) (0066 §2.2); ask for " *
            "fewer than $(j + 1).",
            _eig_data(:unresolved, j, ν, bound)))
        isempty(v1) && throw(AsapAnalysisError(:nonconvergence,
            "$who: certified eigen solve: the inertia count found $ν eigenvalues below " *
            "$bound but the solve found $j after $restarts restarts on the deflated operator " *
            "(values $(λ[1:j])).", _eig_data(:count_above, j, ν, bound)))
        Qd = _krylov_basis(_ShiftInvert(F, B, Q), min(ν - j + _EIG_EXTRA, n - size(Q, 2)), v1, who)
        Q = Matrix{Float64}(qr(hcat(Q, Qd)).Q)
    end
end

"""The first of `starts[first:end]` that the orthonormal basis `Q` does not already hold (its
deflated part above 1e-8 of its norm), deflated, and its index; empty and `length(starts)`
when none does."""
function _fresh_start(Q::Matrix{Float64}, starts, first::Int = 1)
    for i in first:length(starts)
        v = _deflate(Q, starts[i])
        norm(v) > 1e-8 * norm(starts[i]) && return v, i
    end
    return Float64[], length(starts)
end

"""Ritz values μ of C at or below `_EIG_GHOST`·max|μ| are round-off of C (whose eigenvalues
carry an absolute error of order ε‖C‖ = ε·max|μ|), not eigenvalues: a massless direction's
μ ≈ 1e-32 would otherwise be λ ≈ 1e31, or negative (critic A1 on piece 1). 16ε, the
per-entry floor of the snapshot rules; ENGINEERING JUDGMENT. A value cut may also be a real
eigenvalue more than 1/(16ε) times λ₁: the certificate never claims past the pairs kept
(`Inf` only when they are all νtop), and asking for more throws (critic A1/B1). A count
threshold, not an accuracy one: a kept pair has relative error of order ε·λᵢ/λ₁ (critic A-1:
2.5e-4 at λᵢ/λ₁ = 8.4e13)."""
const _EIG_GHOST = 16 * eps()

"""Rayleigh–Ritz of `op` on the orthonormal basis `Q`: the eigenvalues λ = 1/μ of the pencil
for the Ritz values μ > 1/λtop and μ > `_EIG_GHOST`·max|μ| (`_EIG_GHOST` only for λtop = Inf
in effect), ascending, with their Ritz vectors
(y coordinates, orthonormal columns) and φ = L⁻ᵀy. Each λ is the Rayleigh quotient φᵀKφ/φᵀBφ
on the pencil itself, not 1/μ: 1/μ carries the error of C, relative ε·μ₁/μᵢ for a high mode,
while the quotient's is ε·κᵢ (§3.1) plus the square of the vector's error."""
function _rayleigh_ritz(op::_ShiftInvert, Q::Matrix{Float64}, λtop::Float64,
                        K::SparseMatrixCSC{Float64, Int}, B::SparseMatrixCSC{Float64, Int})
    CQ = similar(Q)
    for c in axes(Q, 2)
        CQ[:, c] = _apply(op, view(Q, :, c))
    end
    H = transpose(Q) * CQ
    E = eigen(Symmetric((H .+ transpose(H)) ./ 2))
    μlow = max(isfinite(λtop) ? 1 / λtop : 0.0, _EIG_GHOST * maximum(abs, E.values; init = 0.0))
    keep = findall(>(μlow), E.values)
    Y = Q * E.vectors[:, keep]
    Φ = op.F.UP \ Y
    λ = [dot(view(Φ, :, i), K, view(Φ, :, i)) / dot(view(Φ, :, i), B, view(Φ, :, i)) for i in axes(Φ, 2)]
    p = sortperm(λ)
    return λ[p], Y[:, p], Φ[:, p]
end

"""Throw unless each of the first `j` pairs has a normwise backward error on the pencil
`(K − λB)φ` ≤ `_EIG_RESULT_RTOL` and the Ritz vectors are orthonormal to the same (0066
§2.2 step 3): a ghost or wrong pair cannot stand in for a missed one in the count."""
function _check_pairs(K, B, nK, nB, λ, Y, Φ, j::Int, who::String)
    for i in 1:j
        φ = view(Φ, :, i)
        η = norm(K * φ .- λ[i] .* (B * φ)) / ((nK + abs(λ[i]) * nB) * norm(φ))
        η <= _EIG_RESULT_RTOL || throw(AsapAnalysisError(:nonconvergence,
            "$who: eigenpair $i (λ = $(λ[i])) has backward error $η > $(_EIG_RESULT_RTOL).",
            _eig_data(:backward_error, i - 1, -1, λ[i])))
    end
    E = transpose(view(Y, :, 1:j)) * view(Y, :, 1:j) - I
    maximum(abs, E; init = 0.0) <= _EIG_RESULT_RTOL || throw(AsapAnalysisError(:nonconvergence,
        "$who: the Ritz vectors are not orthonormal (max |YᵀY − I| = $(maximum(abs, E)))).",
        _eig_data(:orthonormality, j, -1, λ[j])))
    return nothing
end

"""The spectral radius ρ = max|μ| of C = L⁻¹BL⁻ᵀ (0066 §2.4: the scale of the buckling
cutoff): 0 when B is zero; Krylov–Schur for the largest |μ|, or the dense C when the Krylov
space would be the whole space. Throws unless converged."""
function _spectral_radius(F, B::SparseMatrixCSC{Float64, Int}, who::String)
    all(iszero, nonzeros(B)) && return 0.0
    n = size(B, 1)
    op = _ShiftInvert(F, B, zeros(n, 0))
    if _eig_maxdim(1) >= n
        Id = Matrix{Float64}(I, n, n)
        C = reduce(hcat, [_apply(op, view(Id, :, c)) for c in 1:n])
        return maximum(abs, eigvals(Symmetric((C .+ transpose(C)) ./ 2)))
    end
    dec, hist = _partialschur(op, who, _eig_data(:krylov, 0, -1, NaN);
                              nev = 1, which = :LM, tol = _EIG_KRYLOV_TOL, v1 = ones(n))
    hist.converged || throw(AsapAnalysisError(:nonconvergence,
        "$who: the Krylov–Schur estimate of the spectral radius did not converge.",
        _eig_data(:krylov, hist.nconverged, -1, NaN)))
    return abs(dec.eigenvalues[1])
end
