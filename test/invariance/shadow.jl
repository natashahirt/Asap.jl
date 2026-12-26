# High-precision shadow of a frame Spec (proposal 0104 §2.4), written without Asap's code.
#
# oracle: this file — differs from the code by: higher precision (BigFloat, SHADOW_BITS)
# and different algorithms throughout:
#   - element stiffness: the exact Euler–Bernoulli beam-column element built here from the
#     solution of EI v'''' − N v'' = 0 in the basis {1, x, C(x), S(x)} (C, S power series,
#     valid for tension, compression and N = 0), the stiffness read from the boundary terms
#     of the energy (Asap: stability functions f, h, g of 0062 App. A);
#   - consistent mass: cubic-Hermite integrals by 4-point Gauss–Legendre quadrature (Asap:
#     closed-form coefficients); lumped mass as Asap's docstring states it;
#   - eigenvalues and buckling roots: bisection on Sylvester inertia counts, with the
#     Wittrick–Williams member term J₀ for the exact element (Asap: LAPACK dense eigen and
#     its own root search), so every root below a value is counted, none skipped.
# Shared with the code (inputs, not methods): the Spec numbers, and the documented frame
# axis rule (Asap conventions §3.1, review U-5), retyped here from its docstring.
#
# Domain: frame-only Specs (generators.jl): Euler–Bernoulli members, no releases, no
# eccentricity, nodal loads, nodal springs.

using LinearAlgebra, ForwardDiff

const SHADOW_BITS = 192          # ~57 digits; the series and the counts lose < 20 (README)

# -----------------------------------------------------------------------------
# Parameterized model: the Spec's numbers in type T, optionally moved along one seed
# -----------------------------------------------------------------------------

"""One derivative direction (T9): `kind` ∈ (:node, :E, :Iz, :ρ, :load), `index` (node,
member or force index) and `dir` (a 3-vector for :node and :load, ignored otherwise)."""
struct SeedDir
    kind::Symbol
    index::Int
    dir::NTuple{3, Float64}
end

struct ShadowModel{T}
    X::Vector{NTuple{3, T}}
    props::Vector{NTuple{7, T}}       # (A, E, G, Iz, Iy, J, ρ)
    Ψ::Vector{Float64}
    ends::Vector{Tuple{Int, Int}}
    free::Vector{Int}                 # free global DOFs, 6(k − 1) + d
    restrained::Vector{Int}
    springs::Vector{Tuple{Int, NTuple{6, T}}}
    P::Vector{T}                      # global nodal load vector
end

function shadow_model(s::Spec, ::Type{T}; seed::Union{Nothing, SeedDir} = nothing, t = zero(T)) where {T}
    X = [T.(x) for x in s.X]
    props = [T.((m.A, m.E, m.G, m.Iz, m.Iy, m.J, m.ρ)) for m in s.members]
    fx = [(k, T.(f)) for (k, f) in s.forces]
    if seed !== nothing
        if seed.kind === :node
            X[seed.index] = X[seed.index] .+ t .* T.(seed.dir)
        elseif seed.kind in (:E, :Iz, :ρ)
            p = collect(props[seed.index])
            p[seed.kind === :E ? 2 : seed.kind === :Iz ? 4 : 7] += t
            props[seed.index] = Tuple(p)
        elseif seed.kind === :load
            k, f = fx[seed.index]
            fx[seed.index] = (k, f .+ t .* T.(seed.dir))
        else
            error("shadow_model: unknown seed kind $(seed.kind)")
        end
    end
    n = ndofs(s)
    P = zeros(T, n)
    for (k, f) in fx
        P[6(k-1)+1:6(k-1)+3] .+= f
    end
    for (k, f) in s.moments
        P[6(k-1)+4:6(k-1)+6] .+= T.(f)
    end
    free = [6(k-1) + d for k in eachindex(s.free) for d in 1:6 if s.free[k][d]]
    restrained = [6(k-1) + d for k in eachindex(s.free) for d in 1:6 if !s.free[k][d]]
    springs = [(k, T.(c)) for (k, c) in s.springs]
    return ShadowModel{T}(X, props, [m.Ψ for m in s.members], [(m.i, m.j) for m in s.members],
                          free, restrained, springs, P)
end

# -----------------------------------------------------------------------------
# Local axes: the documented rule (conventions §3.1, U-5), retyped from the docstring
# -----------------------------------------------------------------------------

_unit3(v) = (n = sqrt(v[1]^2 + v[2]^2 + v[3]^2); (v[1] / n, v[2] / n, v[3] / n))
_cross(a, b) = (a[2]*b[3] - a[3]*b[2], a[3]*b[1] - a[1]*b[3], a[1]*b[2] - a[2]*b[1])
_fval(x::Real) = Float64(x)
_fval(x::ForwardDiff.Dual) = _fval(ForwardDiff.value(x))
"""Zero in value and in every partial (a dual with a zero value may still move)."""
_allzero(x::Real) = iszero(x)
_allzero(x::ForwardDiff.Dual) = _allzero(ForwardDiff.value(x)) && all(_allzero, ForwardDiff.partials(x))

"""Rows x̂, ŷ, ẑ of a member with unit chord `x` and roll `Ψ`: z̄ = unit(Z − (x·Z)x) unless
vertical (‖x × Z‖ < 1e-6: z̄ = unit(X − (x·X)x)); ȳ = unit(z̄ × x); ŷ = cosΨ ȳ + sinΨ z̄,
ẑ = −sinΨ ȳ + cosΨ z̄. The refused band 1e-6 ≤ h < 1e-3 throws (the generator avoids it)."""
function shadow_axes(x::NTuple{3, T}, Ψ::Float64) where {T}
    h2 = x[1]^2 + x[2]^2
    if _fval(h2) >= 1e-6
        zb = _unit3((-x[3] * x[1], -x[3] * x[2], h2))
    elseif _fval(h2) < 1e-12
        zb = _unit3((x[2]^2 + x[3]^2, -x[1] * x[2], -x[1] * x[3]))
    else
        throw(ArgumentError("shadow_axes: member in the refused near-vertical band"))
    end
    yb = _unit3(_cross(zb, x))
    c, s = cos(T(Ψ)), sin(T(Ψ))
    y = c .* yb .+ s .* zb
    z = (-s) .* yb .+ c .* zb
    return x, y, z
end

function _geometry(sm::ShadowModel{T}, e::Int) where {T}
    i, j = sm.ends[e]
    d = sm.X[j] .- sm.X[i]
    L = sqrt(d[1]^2 + d[2]^2 + d[3]^2)
    x, y, z = shadow_axes(d ./ L, sm.Ψ[e])
    Λ = T[x[1] x[2] x[3]; y[1] y[2] y[3]; z[1] z[2] z[3]]
    return L, Λ
end

# -----------------------------------------------------------------------------
# The exact beam-column plane, from the ODE
# -----------------------------------------------------------------------------

"""Eⱼ(s, x) = Σ_{m≥0} s^m x^{2m+j}/(2m+j)!, j = 0…3, for s = N/EI of either sign (E₀ is
cosh/cos, …): E₀′ = s E₁, Eⱼ′ = Eⱼ₋₁. Summed until a term is below 1e-75 of the sum."""
function _E03(s, x)
    out = ntuple(_ -> zero(s * x), 4)
    for j in 0:3
        term = x^j / factorial(j)
        acc = term
        m = 0
        while true
            term = term * s * x^2 / ((2m + j + 1) * (2m + j + 2))
            acc += term
            m += 1
            mag = abs(_fval(term)); tot = abs(_fval(acc))
            (mag <= 1e-75 * tot || (tot == 0 && mag == 0)) && m > 2 && break
            m > 5000 && error("_E03: series did not converge (s x² = $(_fval(s * x^2)))")
        end
        out = Base.setindex(out, acc, j + 1)
    end
    return out
end

"""
    plane_stiffness(EI, L, N) -> 4×4 on (v₁, ψ₁, v₂, ψ₂), ψ = dv/dx

Exact: the shape functions φᵢ solve EI v'''' − N v'' = 0 (N tension positive) with unit
end values, and Kᵢⱼ = ∫ EI φᵢ''φⱼ'' + N φᵢ'φⱼ' = [EI φᵢ'' φⱼ' − (EI φᵢ''' − N φᵢ') φⱼ]₀ᴸ
(integration by parts; φᵢ solves the ODE). Singular at the member's clamped poles.
"""
function plane_stiffness(EI, L, N)
    s = N / EI
    E0, E1, E2, E3 = _E03(s, L)
    # coefficients (c1..c4) of φ on {1, x, C = E₂, S = E₃}: c1 = v1, c2 = ψ1 and
    # [E2 E3; E1 E2][c3; c4] = [v2 − v1 − Lψ1; ψ2 − ψ1]
    D = E2 * E2 - E1 * E3
    T = typeof(D)
    K = zeros(T, 4, 4)
    for i in 1:4
        e = (i == 1, i == 2, i == 3, i == 4)
        v1, ψ1, v2, ψ2 = map(b -> b ? one(T) : zero(T), e)
        r1 = v2 - v1 - L * ψ1; r2 = ψ2 - ψ1
        c3 = (E2 * r1 - E3 * r2) / D
        c4 = (-E1 * r1 + E2 * r2) / D
        # derivatives at 0 (E₀(0) = 1, E₁(0) = E₂(0) = 0) and at L
        d1_0 = ψ1; d2_0 = c3; d3_0 = c4                    # φ', φ'', φ''' at 0 (C''' = sE₁ = 0)
        d1_L = ψ1 + c3 * E1 + c4 * E2
        d2_L = c3 * E0 + c4 * E1
        d3_L = c3 * s * E1 + c4 * E0
        K[i, 1] = EI * d3_0 - N * d1_0
        K[i, 2] = -EI * d2_0
        K[i, 3] = -(EI * d3_L - N * d1_L)
        K[i, 4] = EI * d2_L
    end
    return K
end

"""The 12×12 local exact stiffness under the axial force N (tension positive)."""
function local_stiffness(p, L, N)
    A, E, G, Iz, Iy, J, _ = p
    T = promote_type(typeof(L), typeof(N), typeof(E))
    K = zeros(T, 12, 12)
    ka = E * A / L; kt = G * J / L
    K[1, 1] = K[7, 7] = ka; K[1, 7] = K[7, 1] = -ka
    K[4, 4] = K[10, 10] = kt; K[4, 10] = K[10, 4] = -kt
    for (d, sg, EI) in (((2, 6, 8, 12), (1, 1, 1, 1), E * Iz), ((3, 5, 9, 11), (1, -1, 1, -1), E * Iy))
        Kp = plane_stiffness(EI, L, N)
        for a in 1:4, b in 1:4
            K[d[a], d[b]] += sg[a] * sg[b] * Kp[a, b]
        end
    end
    return K
end

# -----------------------------------------------------------------------------
# Mass: cubic-Hermite consistent (Gauss–Legendre) or lumped (Asap's docstring)
# -----------------------------------------------------------------------------

function _gauss4(::Type{T}) where {T}
    a = sqrt(T(3) / 7 - T(2) / 7 * sqrt(T(6) / 5)); b = sqrt(T(3) / 7 + T(2) / 7 * sqrt(T(6) / 5))
    wa = (18 + sqrt(T(30))) / 36; wb = (18 - sqrt(T(30))) / 36
    return ((1 - b) / 2, (1 - a) / 2, (1 + a) / 2, (1 + b) / 2), (wb / 2, wa / 2, wa / 2, wb / 2)
end

"""Local 12×12 mass: `consistent` = ρA∫hᵢhⱼ + ρI∫hᵢ'hⱼ' per bending plane (rotary inertia, as
MASS_CONSISTENT), ρA·L(1/3, 1/6) axial and ρJ·L(1/3, 1/6) torsion (Asap's documented
torsional mass uses J); lumped: ρAL/2 translations, ρ(J, Iy, Iz)L/2 rotations."""
function local_mass(p, L, consistent::Bool)
    A, _, _, Iz, Iy, J, ρ = p
    T = promote_type(typeof(L), typeof(ρ), typeof(A))
    M = zeros(T, 12, 12)
    if !consistent
        for d in (1, 2, 3, 7, 8, 9); M[d, d] = ρ * A * L / 2; end
        M[4, 4] = M[10, 10] = ρ * J * L / 2
        M[5, 5] = M[11, 11] = ρ * Iy * L / 2
        M[6, 6] = M[12, 12] = ρ * Iz * L / 2
        return M
    end
    for (a, b) in ((1, 7), (4, 10))
        c = a == 1 ? ρ * A * L : ρ * J * L
        M[a, a] += c / 3; M[b, b] += c / 3; M[a, b] += c / 6; M[b, a] += c / 6
    end
    ξs, ws = _gauss4(T)
    for (d, sg, I) in (((2, 6, 8, 12), (1, 1, 1, 1), Iz), ((3, 5, 9, 11), (1, -1, 1, -1), Iy))
        for (ξ, w) in zip(ξs, ws)
            h = (1 - 3ξ^2 + 2ξ^3, L * (ξ - 2ξ^2 + ξ^3), 3ξ^2 - 2ξ^3, L * (-ξ^2 + ξ^3))
            hp = ((-6ξ + 6ξ^2) / L, (1 - 4ξ + 3ξ^2), (6ξ - 6ξ^2) / L, (-2ξ + 3ξ^2))
            for i in 1:4, j in 1:4
                M[d[i], d[j]] += sg[i] * sg[j] * w * L * (ρ * A * h[i] * h[j] + ρ * I * hp[i] * hp[j])
            end
        end
    end
    return M
end

# -----------------------------------------------------------------------------
# Assembly
# -----------------------------------------------------------------------------

_dofs(i, j) = [6(i-1) .+ (1:6); 6(j-1) .+ (1:6)]

function _rotate12(Λ::AbstractMatrix{T}, Kl::AbstractMatrix) where {T}
    R = zeros(T, 12, 12)
    for b in 0:3
        R[3b+1:3b+3, 3b+1:3b+3] .= Λ
    end
    return R' * Kl * R
end

"""Global stiffness (all DOFs) with member axial forces `N` (tension positive) and springs."""
function shadow_K(sm::ShadowModel{T}, N::AbstractVector) where {T}
    n = 6 * length(sm.X)
    S = promote_type(T, eltype(N))
    K = zeros(S, n, n)
    for e in eachindex(sm.ends)
        L, Λ = _geometry(sm, e)
        Kg = _rotate12(Λ, local_stiffness(sm.props[e], L, N[e]))
        d = _dofs(sm.ends[e]...)
        K[d, d] .+= Kg
    end
    for (k, c) in sm.springs, a in 1:6
        K[6(k-1)+a, 6(k-1)+a] += c[a]
    end
    return K
end

function shadow_M(sm::ShadowModel{T}, consistent::Bool) where {T}
    n = 6 * length(sm.X)
    M = zeros(T, n, n)
    for e in eachindex(sm.ends)
        L, Λ = _geometry(sm, e)
        d = _dofs(sm.ends[e]...)
        M[d, d] .+= _rotate12(Λ, local_mass(sm.props[e], L, consistent))
    end
    return M
end

"""Unpivoted LDLᵀ of a symmetric matrix: (number of negative pivots, product of pivots).
Used for inertia (Sylvester) and determinants; an exact zero pivot throws."""
function ldlt_info(A0::AbstractMatrix{T}) where {T}
    A = Matrix{T}(A0); n = size(A, 1); neg = 0; det = one(T)
    for k in 1:n
        d = A[k, k]
        _fval(d) == 0 && throw(ArgumentError("ldlt_info: exact zero pivot at $k"))
        _fval(d) < 0 && (neg += 1)
        det *= d
        for j in (k + 1):n
            f = A[j, k] / d
            _allzero(f) && continue
            @inbounds for i in j:n
                A[i, j] -= f * A[i, k]
            end
            A[j, k] = f
        end
    end
    return neg, det
end

"""Solve the symmetric system A x = b (unpivoted LDLᵀ, A positive definite here)."""
function ldlt_solve(A0::AbstractMatrix, b::AbstractVector)
    T = promote_type(eltype(A0), eltype(b))
    A = Matrix{T}(A0); x = Vector{T}(b); n = size(A, 1)
    for k in 1:n, j in (k + 1):n
        f = A[j, k] / A[k, k]
        @inbounds for i in j:n
            A[i, j] -= f * A[i, k]
        end
        x[j] -= f * x[k]
        A[j, k] = f
    end
    for k in n:-1:1                     # D z = y, then Lᵀ x = z
        s = x[k] / A[k, k]
        for j in (k + 1):n
            s -= A[j, k] * x[j]
        end
        x[k] = s
    end
    return x
end

# -----------------------------------------------------------------------------
# First-order state, statics outputs
# -----------------------------------------------------------------------------

"""Linear first-order state: u (all DOFs), member axial forces N (tension positive)."""
function shadow_first_order(sm::ShadowModel{T}) where {T}
    K = shadow_K(sm, zeros(T, length(sm.ends)))
    f = sm.free
    u = zeros(eltype(K), size(K, 1))
    u[f] = ldlt_solve(K[f, f], sm.P[f])
    N = map(eachindex(sm.ends)) do e
        L, Λ = _geometry(sm, e)
        i, j = sm.ends[e]
        ui = Λ * u[6(i-1) .+ (1:3)]; uj = Λ * u[6(j-1) .+ (1:3)]
        sm.props[e][1] * sm.props[e][2] / L * (uj[1] - ui[1])
    end
    return u, N, K
end

"""True when the free stiffness is positive definite beyond rounding of the shadow's
precision: every LDLᵀ pivot (BigFloat) above 1e-40 of its diagonal entry. A mechanism has an
exact zero pivot, which shows as ~1e-57 here."""
function shadow_stable(s::Spec)
    setprecision(BigFloat, SHADOW_BITS) do
        sm = shadow_model(s, BigFloat)
        A = shadow_K(sm, zeros(BigFloat, length(sm.ends)))[sm.free, sm.free]
        d = [A[k, k] for k in axes(A, 1)]
        n = size(A, 1)
        for k in 1:n
            A[k, k] > big(1e-40) * d[k] || return false
            for j in (k + 1):n
                f = A[j, k] / A[k, k]
                iszero(f) && continue
                @inbounds for i in j:n
                    A[i, j] -= f * A[i, k]
                end
            end
        end
        true
    end
end

"""Smallest eigenvalue of D^{-1/2} K D^{-1/2} on the free DOFs (Float64): every LDLᵀ pivot
in any order is at least this fraction of its DOF's diagonal (a Schur complement of the
scaled matrix is bounded below by its smallest eigenvalue). Used by the PIVOT_RTOL row of
absolute_tolerances.toml."""
function scaled_min_eig(s::Spec)
    sm = shadow_model(s, Float64)
    K = shadow_K(sm, zeros(length(sm.ends)))[sm.free, sm.free]
    d = 1 ./ sqrt.(diag(K))
    return eigmin(Symmetric(d .* K .* d'))
end

"""Smallest ω² of the modal pencil over the mass types `mass` (true = consistent, false =
lumped; both by default), from the shadow's Float64 matrices: the quantity Asap's modal
mechanism threshold tests (the threshold regime's tuning and check, the allow-list condition)."""
function shadow_min_omega2(s::Spec; mass = (true, false))
    sm = shadow_model(s, Float64)
    K = Symmetric(shadow_K(sm, zeros(length(sm.ends)))[sm.free, sm.free])
    return minimum(minimum(eigvals(K, Symmetric(shadow_M(sm, c)[sm.free, sm.free]))) for c in mass)
end

"""Float64 axial forces of the first-order state (the near-pole regime's draw)."""
shadow_axial_forces(s::Spec) = Float64.(shadow_first_order(shadow_model(s, Float64))[2])

"""
    shadow_statics(s) -> NamedTuple

u (all DOFs), reactions K u − P at the restrained DOFs (the support force on the
structure, Asap's `:reaction` sign), member axial force P and torque T at ξ = 1 (end-2
forces on the positive face: P = f₇, T = f₁₀ of the local end forces K_l T u), in BigFloat.
"""
function shadow_statics(s::Spec)
    setprecision(BigFloat, SHADOW_BITS) do
        sm = shadow_model(s, BigFloat)
        u, N, K = shadow_first_order(sm)
        R = (K * u .- sm.P)[sm.restrained]
        # recovery scales |K||u| (+|P| for reactions): a force recovered from u in floating
        # point carries an error ~ ε|K||u|, which can far exceed ε‖R‖ (a short stiff member,
        # cancelling loads), so the recovered-force checks measure against it
        Ku = (abs.(Float64.(K)) * abs.(Float64.(u)) .+ abs.(Float64.(sm.P)))[sm.restrained]
        rf = [d <= 3 for d in mod1.(sm.restrained, 6)]
        efs = zeros(2)
        PT = map(eachindex(sm.ends)) do e
            L, Λ = _geometry(sm, e)
            d = _dofs(sm.ends[e]...)
            ul = zeros(BigFloat, 12)
            for b in 0:3; ul[3b+1:3b+3] = Λ * u[d[3b+1:3b+3]]; end
            kl = local_stiffness(sm.props[e], L, zero(BigFloat))
            ks = abs.(Float64.(kl)) * abs.(Float64.(ul))
            efs[1] = max(efs[1], maximum(ks[[1, 2, 3, 7, 8, 9]])); efs[2] = max(efs[2], maximum(ks[[4, 5, 6, 10, 11, 12]]))
            fl = kl * ul
            (fl[7], fl[10])
        end
        rscale = Dict("Rf" => maximum(Ku[rf]; init = 0.0), "Rm" => maximum(Ku[.!rf]; init = 0.0),
                      "ef_force" => efs[1], "ef_moment" => efs[2])
        (; u, R, N, P = first.(PT), T = last.(PT), K = Float64.(K[sm.free, sm.free]), rscale)
    end
end

"""Skeel (componentwise) condition ‖ |K⁻¹| |K| |u| ‖ / ‖u‖ on the free DOFs (0104 §2.3),
dense Float64, models ≤ 600 free DOFs."""
function skeel_condition(Kff::AbstractMatrix{Float64}, uf::AbstractVector)
    Ki = inv(Kff)
    u = abs.(Float64.(uf))
    nu = norm(u)
    nu == 0 && return 1.0
    return max(1.0, norm(abs.(Ki) * (abs.(Kff) * u)) / nu)
end

# -----------------------------------------------------------------------------
# Eigenvalues and buckling roots by counting
# -----------------------------------------------------------------------------

"""Number of the clamped-clamped buckling loads of one plane below the compression
P = λ|N|: φ = L√(P/EI); symmetric family φ = 2πm, antisymmetric tan(φ/2) = φ/2."""
function _clamped_count(EI, L, P)
    P <= 0 && return 0
    φ = L * sqrt(P / EI)
    n = floor(Int, φ / (2 * big(π)))
    x = φ / 2
    m = 1
    while m * big(π) < x
        if x >= m * big(π) + big(π) / 2 || tan(x) - x > 0
            n += 1
        end
        m += 1
    end
    return n
end

"""Wittrick–Williams J₀(λ): Σ over members and planes of the clamped counts at λN⁰."""
function _J0(sm::ShadowModel, N0, λ)
    J = 0
    for e in eachindex(sm.ends)
        λ * N0[e] < 0 || continue
        L, _ = _geometry(sm, e)
        A, E, G, Iz, Iy, Jt, ρ = sm.props[e]
        J += _clamped_count(E * Iz, L, -λ * N0[e]) + _clamped_count(E * Iy, L, -λ * N0[e])
    end
    return J
end

"""Buckling count J(λ) = s{K(λ)} + J₀(λ): the number of load factors in (0, λ)."""
function buckling_count(sm::ShadowModel, N0, λ)
    for t in 0:3        # an exact zero pivot sits on a root of a leading block: step off it
        μ = λ * (1 + big(10.0)^(-45 + 5t) * t)
        K = shadow_K(sm, μ .* N0)
        neg = try
            ldlt_info(K[sm.free, sm.free])[1]
        catch err
            err isa ArgumentError || rethrow()
            continue
        end
        return neg + _J0(sm, N0, μ)
    end
    error("buckling_count: zero pivots at λ = $λ and every step off it")
end

"""Modal count: the number of eigenvalues ω² of (K, M) below λ."""
function modal_count(Kff, Mff, λ)
    for t in 0:3        # an exact zero pivot sits on a root of a leading block: step off it
        μ = λ * (1 + big(10.0)^(-45 + 5t) * t)
        try
            return ldlt_info(Kff .- μ .* Mff)[1]
        catch err
            err isa ArgumentError || rethrow()
        end
    end
    error("modal_count: zero pivots at λ = $λ and every step off it")
end

"""
    kth_root(count, k, hint; δ = 1e-9, rtol = 1e-24) -> (lo, hi)

inf{λ > 0 : count(λ) ≥ k}, bracketed to relative width `rtol` by bisection on the count.
`hint` (the code's value, or NaN) only places the first bracket; the bracket is verified
by the counts, so a wrong hint costs time, never the answer.
"""
function kth_root(count, k::Int, hint; δ = 1e-9, rtol = 1e-24)
    lo, hi = big(0.0), big(0.0)
    if isfinite(hint) && hint > 0
        a, b = big(hint) * (1 - δ), big(hint) * (1 + δ)
        if count(a) < k && count(b) >= k
            lo, hi = a, b
        end
    end
    if hi == 0
        h = (isfinite(hint) && hint > 0) ? big(hint) : big(1.0)
        while count(h) < k
            h *= 4
            h > big(1e300) && return (big(Inf), big(Inf))
        end
        l = h / 4
        while l > big(1e-300) && count(l) >= k
            l /= 4
        end
        lo, hi = l, h
    end
    while (hi - lo) > rtol * hi
        mid = (lo + hi) / 2
        count(mid) >= k ? (hi = mid) : (lo = mid)
    end
    return lo, hi
end

"""
    shadow_buckling(s, hints, n) -> NamedTuple

The `n` smallest positive load factors (BigFloat brackets), the first-order N⁰, and a
count function, for checking `solve_buckling!`. `hints` are the code's factors. `monotone` is
false when any two counts evaluated (bisection and a 12-point probe) decrease with λ: with
members in tension K(λ) need not be monotone, the Wittrick–Williams count does not count
roots, and the buckling checks are out of domain (0104 assumes a monotone count).
"""
function shadow_buckling(s::Spec, hints::AbstractVector, n::Int)
    setprecision(BigFloat, SHADOW_BITS) do
        sm = shadow_model(s, BigFloat)
        _, N0, _ = shadow_first_order(sm)
        seen = Tuple{BigFloat, Int}[]
        cnt = λ -> (c = buckling_count(sm, N0, λ); push!(seen, (big(λ), c)); c)
        roots = [kth_root(cnt, k, k <= length(hints) ? hints[k] : NaN) for k in 1:n]
        hi = maximum(last, roots)
        foreach(t -> cnt(hi * t / 8), 1:12)              # probe up to 1.5× the last root
        sort!(seen; by = first)
        monotone = all(i -> seen[i][2] <= seen[i+1][2], 1:length(seen)-1)
        (; roots = [(lo + hi) / 2 for (lo, hi) in roots], brackets = roots, N0, count = cnt, sm, monotone)
    end
end

"""The `n` smallest ω² of (K, M) on the free DOFs, as `shadow_buckling`."""
function shadow_modal(s::Spec, hints::AbstractVector, n::Int, consistent::Bool)
    setprecision(BigFloat, SHADOW_BITS) do
        sm = shadow_model(s, BigFloat)
        K = shadow_K(sm, zeros(BigFloat, length(sm.ends)))[sm.free, sm.free]
        M = shadow_M(sm, consistent)[sm.free, sm.free]
        cnt = λ -> modal_count(K, M, λ)
        roots = [kth_root(cnt, k, k <= length(hints) ? hints[k] : NaN) for k in 1:n]
        (; roots = [(lo + hi) / 2 for (lo, hi) in roots], brackets = roots, count = cnt)
    end
end

# -----------------------------------------------------------------------------
# Derivative reference (T9): dual numbers through the forward computation
# -----------------------------------------------------------------------------

"""
    root_derivative(s, seed, λ, problem; consistent) -> BigFloat

dλ/dp of the eigenvalue or load factor λ (a simple root, BigFloat) along `seed`, from
ForwardDiff duals pushed through the whole forward computation in BigFloat: the
implicit function theorem on g(λ, p) = det A(λ, p), dλ/dp = −(∂g/∂p)/(∂g/∂λ), with
A = K(λN⁰(p)) on the free DOFs for buckling (N⁰(p) from the dual first-order solve) and
K − λM for modal. The code uses φᵀ(dK)φ formulas and an adjoint for dN⁰/du instead.
A member root (λ at a member's clamped pole, where det A has a pole) uses the closed form
λ = φ_c² EI/(L² |N⁰_e|) differentiated with duals.
"""
function root_derivative(s::Spec, seed::SeedDir, λ::BigFloat, problem::Symbol; consistent::Bool = true,
                         member_root = nothing)
    setprecision(BigFloat, SHADOW_BITS) do
        if problem === :buckling
            if member_root !== nothing
                e, plane, φc = member_root
                return ForwardDiff.derivative(big(0.0)) do t
                    sm = shadow_model(s, typeof(t); seed, t)
                    _, N0, _ = shadow_first_order(sm)
                    L, _ = _geometry(sm, e)
                    p = sm.props[e]
                    EI = p[2] * (plane == 1 ? p[4] : p[5])
                    φc^2 * EI / (L^2 * (-N0[e]))
                end
            end
            g = (t, l) -> begin
                sm = shadow_model(s, typeof(t * l); seed, t)
                _, N0, _ = shadow_first_order(sm)
                K = shadow_K(sm, l .* N0)
                ldlt_info(K[sm.free, sm.free])[2]
            end
        else
            g = (t, l) -> begin
                sm = shadow_model(s, typeof(t * l); seed, t)
                K = shadow_K(sm, zeros(typeof(t), length(sm.ends)))[sm.free, sm.free]
                M = shadow_M(sm, consistent)[sm.free, sm.free]
                ldlt_info(K .- l .* M)[2]
            end
        end
        gp = ForwardDiff.derivative(t -> g(t, λ), big(0.0))
        gλ = ForwardDiff.derivative(l -> g(big(0.0), l), λ)
        -gp / gλ
    end
end

"""The member-root data `(e, plane, φ_c)` when λ sits on a clamped pole of member e
(within `rtol`), else `nothing`."""
function member_root_at(sm::ShadowModel, N0, λ; rtol = 1e-15)
    for e in eachindex(sm.ends)
        λ * N0[e] < 0 || continue
        L, _ = _geometry(sm, e)
        A, E, G, Iz, Iy, Jt, ρ = sm.props[e]
        for (plane, EI) in ((1, E * Iz), (2, E * Iy))
            φ = L * sqrt(-λ * N0[e] / EI)
            for φc in _clamped_poles_near(φ)
                abs(φ - φc) <= rtol * φc && return (e, plane, φc)
            end
        end
    end
    return nothing
end

function _clamped_poles_near(φ)
    out = BigFloat[]
    m = round(Int, φ / (2 * big(π)))
    m >= 1 && push!(out, 2 * m * big(π))
    x = φ / 2
    m = floor(Int, x / big(π))
    if m >= 1
        a, b = m * big(π) + big(1e-30), m * big(π) + big(π) / 2 - big(1e-30)
        for _ in 1:200       # bisection on tan x − x
            c = (a + b) / 2
            tan(c) - c > 0 ? (b = c) : (a = c)
        end
        push!(out, a + b)
    end
    return out
end
