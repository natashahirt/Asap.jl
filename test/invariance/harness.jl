# The invariance harness (proposal 0104 §2.3–§2.4): observe a Spec through Asap's exported
# API, compare against transformations, the BigFloat shadow and dual-number derivatives.
#
# Include order: generators.jl, shadow.jl, transformations.jl, tolerances.jl, this file.

using Asap, LinearAlgebra, ForwardDiff, Random, StableRNGs, Printf, TOML

const EF_QUANTITIES = (:P, :Vy, :Vz, :T, :Mz, :My)

"""
    observe(s; mass_consistent, n_modes, n_buck) -> NamedTuple

Statics (pure path: `factor_stiffness`, `load_matrix`, `solve`, `full_displacements`, a
`recovery_map` for reactions and end forces), modal (`modal_analysis`) and buckling
(`solve_buckling!`) of `s`, exported names only. Also T8: the loads split into A and B
(by `split`, a Bool per load) and solved as three columns of one factor.
Throws whatever Asap throws.
"""
function observe(s::Spec; mass_consistent::Bool = true, n_modes::Int = 6, n_buck::Int = 4,
                 split::Union{Nothing, Vector{Bool}} = nothing, eigen::Bool = true)
    model, nodes, els, loads = build_asap(s)
    nn, ne = length(nodes), length(els)
    f = factor_stiffness(model)
    A = [l for (l, b) in zip(loads, split === nothing ? fill(true, length(loads)) : split) if b]
    B = [l for (l, b) in zip(loads, split === nothing ? fill(false, length(loads)) : split) if !b]
    basis = [collect(loads), A, B]
    U = solve(f, load_matrix(model, f, basis))
    u = full_displacements(f, U)
    restrained = [(k, d) for k in 1:nn for d in 1:6 if !s.free[k][d]]
    rows = RecoveryRow[]
    for (k, d) in restrained
        push!(rows, RecoveryRow(:reaction, k, d, 0.0))
    end
    for e in 1:ne, ξ in (0.0, 1.0), q in EF_QUANTITIES
        push!(rows, RecoveryRow(q, e, 0, ξ))
    end
    rm = recovery_map(model, f, rows, basis)
    D = zeros(length(rows), 3)
    demands!(D, rm, f, U)
    function unpack(c)
        ut = reshape(u[:, c], 6, nn)[1:3, :]; ur = reshape(u[:, c], 6, nn)[4:6, :]
        R = zeros(6, nn)
        for (r, (k, d)) in enumerate(restrained)
            R[d, k] = D[r, c]
        end
        ef = permutedims(reshape(D[length(restrained)+1:end, c], 12, ne))
        return (; ut, ur, Rf = R[1:3, :], Rm = R[4:6, :], ef)
    end
    st = unpack(1)
    sup = (unpack(2), unpack(3))
    ω = Float64[]; ωbound = NaN; ωcount = -1
    λ = Float64[]; λbound = NaN; λcount = -1; members = Int[]
    if eigen
        nm = min(n_modes, nfree(s))
        mr = modal_analysis(model; n_modes = nm, mass_type = mass_consistent ? MASS_CONSISTENT : MASS_LUMPED)
        ω, ωbound, ωcount = mr.omegas, mr.bound, mr.count
        br = solve_buckling!(model; n = min(n_buck, nfree(s)))
        λ, λbound, λcount, members = br.load_factors, br.bound, br.count, br.members
    end
    return (; st..., ω, ωbound, ωcount, λ, λbound, λcount, members, sup, model, f, els, nodes, loads,
            mass_consistent)
end

# -----------------------------------------------------------------------------
# The calibrated rule (0104 §2.3)
# -----------------------------------------------------------------------------

"""One check outcome. `ratio = ‖x − y‖ / (κ ε max(‖x‖, ‖y‖, s))`; for a bitwise check the
number of differing entries (`ratio = 0` passes). `pass` is decided by the caller from τ."""
struct Outcome
    check::String
    quantity::String
    seed::Int64
    regime::Symbol
    ratio::Float64
    κ::Float64
    pass::Bool
    note::String
end

"""Normwise ratio over the entries where `y` is not NaN."""
function normwise_ratio(x::AbstractArray, y::AbstractArray, κ::Real, s::Real)
    size(x) == size(y) || return Inf
    m = .!isnan.(y)
    any(m) || return 0.0
    xv, yv = x[m], y[m]
    any(isnan, xv) && return Inf
    den = κ * eps(Float64) * max(norm(xv), norm(yv), s)
    num = norm(xv .- yv)
    num == 0 && return 0.0
    return den == 0 ? Inf : num / den
end

"""Bitwise: the number of entries where x ≠ y (NaN in y: not compared)."""
function bitwise_mismatch(x::AbstractArray, y::AbstractArray)
    size(x) == size(y) || return typemax(Int)
    return count(i -> !isnan(y[i]) && x[i] !== y[i] && !(x[i] == y[i] == 0), eachindex(y))
end

_scale(v) = maximum((abs(x) for x in v if !isnan(x)); init = 0.0)

"""The statics quantity groups and their natural scale s (0104: the largest nodal
displacement norm, max |end force|), so a result zero by symmetry is measured against its
siblings."""
function statics_groups(o)
    nrm(B) = maximum((norm(c) for c in eachcol(B) if !any(isnan, c)); init = 0.0)
    F = o.ef[:, [1, 2, 3, 7, 8, 9]]; M = o.ef[:, [4, 5, 6, 10, 11, 12]]
    return (("ut", o.ut, nrm(o.ut)), ("ur", o.ur, nrm(o.ur)), ("Rf", o.Rf, nrm(o.Rf)),
            ("Rm", o.Rm, max(nrm(o.Rm), _scale(M))), ("ef_force", F, _scale(F)), ("ef_moment", M, _scale(M)))
end

_efsplit(ef) = (ef[:, [1, 2, 3, 7, 8, 9]], ef[:, [4, 5, 6, 10, 11, 12]])

"""Compare an observation `x` with the expected `y` (same shapes), all quantity groups.
Bitwise checks compare entries exactly; others use the calibrated rule with `κ`."""
function compare_obs(name, x, y, κ, κω, seed, regime; bitwise::Bool, modal::Bool, note = "",
                     rscale = Dict{String, Float64}(), κstat = κ, κλ = κ)
    out = Outcome[]
    ys = statics_groups(y)
    xs = statics_groups(x)
    for ((q, yv, sy), (_, xv, sx)) in zip(ys, xs)
        push!(out, _outcome(name, q, xv, yv, κstat, max(sx, sy, get(rscale, q, 0.0)), seed, regime, bitwise, note))
    end
    if !isempty(y.λ) || !isempty(x.λ)
        # Never bitwise: the exact search starts its power iteration from v = ones, which the
        # DOF-wise 4^k scaling of T4/T5 does not map to itself (0104 §2.3 assumed bitwise).
        # Two Asap solves, each within A-724's root tolerance 2e-10, may differ by 4e-10.
        push!(out, buckling_outcome(name, x.λ, y.λ, κλ, 4e-10, seed, regime, note))
        push!(out, _cert(name, "buckling_count", x.λcount, y.λcount, seed, regime, note))
    end
    if modal && (!isempty(y.ω) || !isempty(x.ω))
        push!(out, _outcome(name, "modal_ω", x.ω, y.ω, κω, 0.0, seed, regime, bitwise, note; eig = true))
        push!(out, _cert(name, "modal_count", x.ωcount, y.ωcount, seed, regime, note))
    end
    return out
end

function _outcome(name, q, x, y, κ, s, seed, regime, bitwise, note; eig = false)
    if bitwise
        nm = bitwise_mismatch(x, y)
        return Outcome(name, q, seed, regime, Float64(nm), maximum(κ), nm == 0, note)
    end
    r = eig ? eig_ratio(x, y, κ) : normwise_ratio(x, y, κ, s)
    return Outcome(name, q, seed, regime, r, maximum(κ), r <= tau(name, q), note)
end

"""
Eigenvalue rule: max over values of |x − y| / (κᵢ ε |y|); a length mismatch is Inf.

0104 §2.3 sets κ_c = 1 for eigenvalues. That is wrong for a near-singular pencil: a
backward-stable dense solve has |δλᵢ| ≈ ε λ_max, so the relative error of a small λᵢ is
≈ ε λ_max/λᵢ (Golub & Van Loan, 4th ed., §8.7.2, the symmetric-definite perturbation
bound with B well conditioned). The harness uses κᵢ = λ_max/λᵢ for modal values, λ_max the
pencil's largest eigenvalue from the shadow's matrices (`eigen_conditioning`), and for
buckling factors the first-order state's Skeel κ (the factors scale N⁰, solved with it).
"""
function eig_ratio(x, y, κ = 1.0)
    length(x) == length(y) || return Inf
    isempty(y) && return 0.0
    κs = κ isa AbstractVector ? κ : fill(Float64(κ), length(y))
    length(κs) >= length(y) || return Inf
    return maximum(abs(Float64(a) - Float64(b)) / (κs[i] * eps(Float64) * abs(Float64(b)))
                   for (i, (a, b)) in enumerate(zip(x, y)))
end

"""
    modal_backward(λ, λᵢ) -> η

The backward error scale of a computed modal pair λᵢ (suite 5; README correction 19):
η = max(λ_max, λᵢ²/λ_min) over the pencil's eigenvalues λ. A dense solve leaves a residual
≈ ε λ_max (Golub & Van Loan, as `eig_ratio`). Asap's shift-invert solve (σ = 0) works on
K⁻¹M, whose norm is 1/λ_min: its Ritz residual is ≈ ε|θ|/λ_min in θ = 1/λ, i.e.
|δλᵢ| ≈ ε λᵢ²/λ_min in λ, larger than ε λ_max when λᵢ² > λ_max λ_min, a near-mechanism
first mode under stiff higher ones. Measured (suite 4 false-alarm seeds, near_singular,
λ₁ = 2e-5–7e-6): mode 2 relative errors 2e-9–1.5e-7 against ε λ₂/λ₁ = 1.4e-7–4.5e-7.
"""
modal_backward(λ, λi) = max(maximum(filter(isfinite, λ)), λi^2 / minimum(x -> x > 0 && isfinite(x) ? x : Inf, λ))

"""κᵢ = η(λᵢ)/λᵢ of the modal pencil (K, M) on the free DOFs (`modal_backward`), from the
shadow's Float64 matrices (LAPACK), for the returned ω."""
function eigen_conditioning(s::Spec, ω, consistent::Bool)
    sm = shadow_model(s, Float64)
    K = shadow_K(sm, zeros(length(sm.ends)))[sm.free, sm.free]
    M = shadow_M(sm, consistent)[sm.free, sm.free]
    λ = eigvals(Symmetric((K + K') / 2), Symmetric((M + M') / 2))
    return [max(1.0, modal_backward(λ, w^2) / w^2) for w in ω]
end

"""
    buckling_conditioning(s, λs, κ) -> Vector

Per load factor λᵢ, max(κ, cᵢ), cᵢ the componentwise condition of λᵢ as a root of
T(λ) = K(λN⁰) (suite 5; README correction 20): to first order a perturbation |δT| ≤ ε|T|
moves λ by |xᵀ δT x|/|xᵀT′x| (x the null vector), so

    cᵢ = |x|ᵀ (Σₑ |Rₑ|ᵀ|kₑ(λN⁰ₑ)||Rₑ|) |x| / (λ |xᵀ T′(λ) x|),

and κ, the first-order state's, covers the error of N⁰ that scales every factor. cᵢ is
large when the mode bends a short member, whose stiffness cancels in xᵀT x (measured on
the suite 4 buckling failures, Asap 1.2.0 against a 384-bit shadow: every error ≤ 3.4 ε cᵢ,
up to 3.7e-7 relative where κ alone allowed 5e-11). From the shadow's Float64 matrices: x
by two steps of inverse iteration at λ(1 + 1e-10), T′ by a central difference (h = 1e-6 λ);
an estimate, κ where it is not finite (a member root, where T has a pole).
"""
function buckling_conditioning(s::Spec, λs, κ)
    isempty(λs) && return Float64[]
    sm = shadow_model(s, Float64)
    _, N0, _ = shadow_first_order(sm)
    f = sm.free
    Tf(λ) = shadow_K(sm, λ .* N0)[f, f]
    return map(λs) do λ
        F = lu(Tf(λ * (1 + 1e-10)); check = false)
        issuccess(F) || return κ
        x = F \ ones(length(f)); x = F \ (x / norm(x)); x /= norm(x)
        h = 1e-6 * λ
        Tp = (Tf(λ + h) - Tf(λ - h)) / (2h)
        A = zeros(6length(sm.X), 6length(sm.X))
        for e in eachindex(sm.ends)
            L, Λ = _geometry(sm, e)
            R = zeros(12, 12); for b in 0:3; R[3b+1:3b+3, 3b+1:3b+3] .= abs.(Λ); end
            d = _dofs(sm.ends[e]...)
            A[d, d] .+= R' * abs.(local_stiffness(sm.props[e], L, λ * N0[e])) * R
        end
        for (k, c) in sm.springs, a in 1:6; A[6(k-1)+a, 6(k-1)+a] += abs(c[a]); end
        c = abs.(x)' * A[f, f] * abs.(x) / (λ * abs(x' * Tp * x))
        isfinite(c) ? max(κ, c) : κ
    end
end

"""Skeel κ of `s` at the displacement field (ut, ur), from the shadow's Float64 K."""
function statics_condition(s::Spec, ut, ur)
    sm = shadow_model(s, Float64)
    K = shadow_K(sm, zeros(length(sm.ends)))[sm.free, sm.free]
    return skeel_condition(K, vec(vcat(ut, ur))[sm.free])
end

"""
    modal_derivative_conditioning(s, i, seeds, consistent) -> κ

κ of the scaled derivative vector [dλᵢ/dp_k · p_k/λᵢ]_k (A-962). The code evaluates
dλᵢ/dp = φᵢᵀ A_p φᵢ, A_p = K_p − λᵢ M_p, at a computed pair with backward error ≈ ε λ_max
(M-inner product), η = `modal_backward` (λ_max for a dense solve, λᵢ²/λ_min for a
shift-invert one when larger). To first order λᵢ moves by ≲ ε η and φᵢ by Σⱼ cⱼ φⱼ with
|cⱼ| ≲ ε η/|λᵢ − λⱼ|, so the derivative's error is at most

    ε η ( |φᵢᵀ M_p φᵢ| + 2 Σ_{j≠i} |φᵢᵀ A_p φⱼ| / |λᵢ − λⱼ| ).

The second term is the eigenvector term: near-coincident neighbours make it large while
λ_max/λᵢ stays small. κ = ‖bound · p/λᵢ‖ / (ε ‖dλ/dp · p/λᵢ‖) over the seeds, from the
shadow's Float64 pencil (all eigenpairs, LAPACK) and its dual-number K_p, M_p; at least 1.
"""
function modal_derivative_conditioning(s::Spec, i::Int, seeds, consistent::Bool)
    sm = shadow_model(s, Float64)
    f = sm.free
    sym(A) = Symmetric((A + A') / 2)
    K = shadow_K(sm, zeros(length(sm.ends)))[f, f]
    M = shadow_M(sm, consistent)[f, f]
    λ, Φ = eigen(sym(K), sym(M))                    # M-orthonormal Φ
    η = modal_backward(λ, λ[i])
    φ = view(Φ, :, i)
    bound = zeros(length(seeds)); deriv = zeros(length(seeds))
    for (k, sd) in enumerate(seeds)
        Kp, Mp = ForwardDiff.derivative(0.0) do t
            smt = shadow_model(s, typeof(t); seed = sd, t)
            Kt = shadow_K(smt, zeros(typeof(t), length(smt.ends)))[f, f]
            vcat(vec(Kt), vec(shadow_M(smt, consistent)[f, f]))
        end |> v -> (reshape(v[1:end÷2], size(K)), reshape(v[end÷2+1:end], size(K)))
        A = Kp - λ[i] * Mp
        Aφ = A * φ
        vec_term = sum(abs(dot(view(Φ, :, j), Aφ)) / abs(λ[i] - λ[j])
                       for j in eachindex(λ) if j != i && isfinite(λ[j]); init = 0.0)
        bound[k] = η * (abs(dot(φ, Mp * φ)) + 2 * vec_term) * seed_scale(s, sd) / λ[i]
        deriv[k] = dot(φ, Aφ) * seed_scale(s, sd) / λ[i]
    end
    return max(1.0, norm(bound) / max(norm(deriv), floatmin()))
end

"""
    propagated_scales(s, ut, ur) -> Dict

The componentwise first-order error bound of each statics group (suite 5), from the
shadow's Float64 matrices of `s` and a displacement field u (an observation's ut, ur).

Why (a first-order bound, Skeel's componentwise analysis; README correction 18). A
backward-stable solve returns û with (K + δK) û = P + δP, |δK| ≤ cε|K|, |δP| ≤ cε|P|
(measured on the false-alarm seeds of suite 4: componentwise backward error 0.8–2.5 ε).
To first order û − u = K⁻¹(δP − δK u), so entrywise

    |û − u| ≤ cε w,   w = |K⁻¹| (|K||u| + |P|)   (free DOFs).

A recovered quantity q = r·u (an end force, r a row of kₑTₑ; a reaction, r a row of K
less the load) adds its own rounding cε|r||û|, so

    |q̂ − q| ≤ cε |r| (|u| + w)          (+ cε|P_r| for a reaction).

The group scale is the largest bound in the group: B = max |r|(|u| + w). The rule's scale
s ≈ max|K||u| (correction 2) is |r||u| alone; it misses |r| w, the error that a recovered
quantity inherits from the displacements. That term dominates when the quantity is small
against the forces that produced it: a reaction moment that the loads cancel (seed
1_000_003·20270102 + 194: true −2.8e-55, Asap −5.3e-13, |r||u| 2.7e-14, |r|w 8e-12) or a
short member's axial force (relative errors up to 1.4e-6 on degenerate frames, within
0.9 of B). The checks divide by κε·max(‖x‖, ‖y‖, s, B/κ), i.e. by at least εB: no κ
on this term, it already holds the conditioning. Measured on the 65 shadow statics
failures of the suite 4 false-alarm run (Asap 1.2.0, shadow at 384 bits): every error
≤ 0.9 εB. Two models: a transformation is judged with the larger of its two bounds.
"""
function propagated_scales(s::Spec, ut, ur)
    sm = shadow_model(s, Float64)
    K = shadow_K(sm, zeros(length(sm.ends)))
    u = vec(vcat(ut, ur)); P = sm.P; f = sm.free
    w = zeros(length(u))
    w[f] = abs.(inv(K[f, f])) * (abs.(K[f, :]) * abs.(u) .+ abs.(P[f]))
    a = abs.(u) .+ w
    rot = [mod1(i, 6) > 3 for i in eachindex(u)]
    R = abs.(K[sm.restrained, :]) * a .+ abs.(P[sm.restrained])
    rr = rot[sm.restrained]
    ef = [0.0, 0.0]
    for e in eachindex(sm.ends)
        L, Λ = _geometry(sm, e)
        d = _dofs(sm.ends[e]...)
        ae = vcat((abs.(Λ) * a[d[3b+1:3b+3]] for b in 0:3)...)
        ks = abs.(local_stiffness(sm.props[e], L, 0.0)) * ae
        ef[1] = max(ef[1], maximum(ks[[1, 2, 3, 7, 8, 9]])); ef[2] = max(ef[2], maximum(ks[[4, 5, 6, 10, 11, 12]]))
    end
    mx(v) = maximum(v; init = 0.0)
    return Dict("ut" => mx(a[.!rot]), "ur" => mx(a[rot]), "Rf" => mx(R[.!rr]), "Rm" => mx(R[rr]),
                "ef_force" => ef[1], "ef_moment" => ef[2])
end

"""The rule's scales `rscale` with the propagated bounds `B` (÷ κ) as a floor, per group."""
floor_scales(rscale, B, κ) = mergewith(max, rscale, Dict(q => b / κ for (q, b) in B))

"""
    geometry_term(s, s2) -> g

The input-representation term of T2 and T3 (A-1052): g = X∞ / l_min, X∞ the largest
coordinate magnitude of the original and the transformed model, l_min the shortest member.
The T2/T3 statics groups use κ + g in place of κ.

Why (an order estimate, not a proven bound; README correction 17). T2 and T3 compute the
transformed coordinates in Float64, so Asap solves the exact transform of a model whose
nodes moved by |δX| ≲ c ε X∞. A member's chord d = Xⱼ − Xᵢ moves by ≲ 2c ε X∞, a relative
change η ≲ 2c ε g of its length and direction; its stiffness depends on X only through l
and d/l (powers up to l⁻³), so δKₑ ≲ c′ η |Kₑ|. This is not a solve error but a different
model, and it reaches the results in two ways:
- directly, in member e's end forces, as δKₑ u: ≲ c′ ε g |kₑ||uₑ| ≤ c′ ε g s, s = max|K||u|
  the force scale the rule already uses (README correction 2);
- through δu = −K⁻¹ δKₑ u. δKₑ u is a self-equilibrated load on member e's nodes (δKₑ keeps
  the rigid-body modes of the moved member), so its response energy is at most its energy
  on member e alone: adding the rest of the frame only stiffens (qᵀK⁻¹q ≤ qᵀKₑ⁺q for q in
  range(Kₑ)). Member e's forces then change by ≲ c′ η |kₑ||uₑ| again: same order, not κ
  times it.
So a T2/T3 statics difference is ≲ ε s (a κ + b g), a from the two solves, b from the
geometry. Dividing by ε s (κ + g) leaves a ratio ≤ max(a, b): one constant, set by τ in
calibration, none chosen here. Displacements far from member e move by less than this.
Measured on day-25 degenerate seeds + 4 and + 204 (κ 780 and 526; g 2.8e6 and 9.6e5 on T2,
larger on T3, whose X∞ includes the translation): with κ alone they fail end forces
(ratios 4.9 and 8.6 on ef_force, 70 and 520 on ef_moment); with κ + g every T2/T3 statics
ratio is ≤ 0.036, and the displacement ratios (≤ 0.4 with κ alone) show no g term. For a
plain frame g is 2–4 (p10–p50 of day-25 seeds 1–200), so the plain scale barely changes;
for a µm member g reaches ~1e6. The multiplicative form κ (1 + g) (the Skeel bound for a
componentwise backward error ε g |K|) also covers these seeds but by a further factor κ
(ratios ≤ 7e-5), which would blind T2/T3 statics on them.
"""
function geometry_term(s::Spec, s2::Spec)
    xinf = max(maximum(x -> maximum(abs, x), s.X), maximum(x -> maximum(abs, x), s2.X))
    return xinf / minimum(m -> _len(s, m), s.members)
end

"""Pass limit of a buckling-factor ratio: the calibrated τ, or Asap's stated root tolerance
`rtol` (A-724: 2e-10 per solve) as a relative error, whichever is larger (r κ ε ≤ rtol)."""
buckling_limit(name, κ, rtol) = max(tau(name, "buckling_λ"), rtol / (κ * eps(Float64)))

"""Buckling factors x against y with a κ per factor (`buckling_conditioning`): the ratio is
the largest per-factor ratio; each factor must pass its own limit."""
function buckling_outcome(name, x, y, κs, rtol, seed, regime, note)
    κv = κs isa AbstractVector ? κs : fill(Float64(κs), length(y))
    r = eig_ratio(x, y, κv)
    ok = isfinite(r) && all(eig_ratio(x[i:i], y[i:i], κv[i]) <= buckling_limit(name, κv[i], rtol) for i in eachindex(y))
    return Outcome(name, "buckling_λ", seed, regime, r, maximum(κv; init = 1.0), ok, note)
end

_cert(name, q, a, b, seed, regime, note) =
    Outcome(name, q, seed, regime, a == b ? 0.0 : Inf, 1.0, a == b, "$note; code $a, expected $b")

# -----------------------------------------------------------------------------
# Shadow checks (0104 §2.4)
# -----------------------------------------------------------------------------

const SHADOW_MAX_FREE = 300

function shadow_checks(s::Spec, o, seed, κ, κω, st, rscale = st.rscale, κλ = κ)
    out = Outcome[]
    reg = s.regime
    nn = length(s.X)
    U = Float64.(reshape(st.u, 6, nn))
    y = (; ut = U[1:3, :], ur = U[4:6, :])
    for (q, xv, yv) in (("ut", o.ut, y.ut), ("ur", o.ur, y.ur))
        sc = max(maximum(norm, eachcol(yv); init = 0.0), get(rscale, q, 0.0))
        r = normwise_ratio(xv, yv, κ, sc)
        push!(out, Outcome("shadow", q, seed, reg, r, κ, r <= tau("shadow", q), ""))
    end
    # reactions at the restrained DOFs, as one vector
    xr = [d <= 3 ? o.Rf[d, k] : o.Rm[d-3, k] for k in 1:nn for d in 1:6 if !s.free[k][d]]
    yr = Float64.(st.R)
    rf = [d <= 3 for k in 1:nn for d in 1:6 if !s.free[k][d]]
    for (q, m) in (("Rf", rf), ("Rm", .!rf))
        any(m) || continue
        r = normwise_ratio(xr[m], yr[m], κ, max(_scale(yr[m]), rscale[q]))
        push!(out, Outcome("shadow", q, seed, reg, r, κ, r <= tau("shadow", q), ""))
    end
    rP = normwise_ratio(o.ef[:, 7], Float64.(st.P), κ, max(_scale(o.ef[:, [1, 2, 3, 7, 8, 9]]), rscale["ef_force"]))
    push!(out, Outcome("shadow", "P", seed, reg, rP, κ, rP <= tau("shadow", "P"), ""))
    # buckling: every returned factor has its shadow partner (the k-th root); the count
    if !isempty(o.λ)
        sb = shadow_buckling(s, o.λ, length(o.λ))
        if !sb.monotone
            push!(out, Outcome("shadow", "out_of_domain", seed, reg, 0.0, κ, true,
                               "buckling: count not monotone in λ (members in tension), WW does not count roots"))
            @goto modal
        end
        push!(out, buckling_outcome("shadow", o.λ, Float64.(sb.roots), κλ, 2e-10, seed, reg, ""))
        if isfinite(o.λbound)
            # Asap counts the factors of the problem it solved; a true factor within the
            # factors' own allowed error of the bound may sit on either side (README
            # correction 21): the count must lie between the true counts at bound(1 ∓ m)
            κl = κλ isa AbstractVector ? κλ[end] : κλ
            m = max(tau("shadow", "buckling_λ") * κl * eps(Float64), 2e-10)
            lo, hi = setprecision(() -> (sb.count(big(o.λbound) * (1 - big(m))), sb.count(big(o.λbound) * (1 + big(m)))), BigFloat, SHADOW_BITS)
            ok = lo <= o.λcount <= hi
            push!(out, Outcome("shadow", "buckling_count", seed, reg, ok ? 0.0 : Inf, 1.0, ok,
                               "bound $(o.λbound) ± $(m); code $(o.λcount), expected $(lo)–$(hi)"))
        end
    end
    @label modal
    if !isempty(o.ω)
        sm = shadow_modal(s, o.ω .^ 2, length(o.ω), o.mass_consistent)
        r = eig_ratio(o.ω .^ 2, Float64.(sm.roots), κω)
        push!(out, Outcome("shadow", "modal_ω2", seed, reg, r, 1.0, r <= tau("shadow", "modal_ω2"), ""))
        if isfinite(o.ωbound)
            c = setprecision(() -> sm.count(big(o.ωbound)), BigFloat, SHADOW_BITS)
            push!(out, _cert("shadow", "modal_count", o.ωcount, c, seed, reg, "bound $(o.ωbound)"))
        end
    end
    return out
end

# -----------------------------------------------------------------------------
# T9: derivatives against dual numbers (0104 §2.3.1)
# -----------------------------------------------------------------------------

"""The seeds T9 draws for `s`: E of a member, Iz of a member (buckling only), ρ of a member
(modal only), a free node's coordinate, a load's magnitude (buckling only)."""
function t9_seeds(s::Spec, rng, problem::Symbol)
    seeds = SeedDir[]
    e = rand(rng, eachindex(s.members))
    push!(seeds, SeedDir(:E, e, (0.0, 0.0, 0.0)))
    push!(seeds, SeedDir(problem === :modal ? :ρ : :Iz, rand(rng, eachindex(s.members)), (0.0, 0.0, 0.0)))
    fr = [k for k in eachindex(s.free) if all(s.free[k][1:3] .| (s.dim == 2 ? (false, true, false) : (false, false, false)))]
    if !isempty(fr)
        k = rand(rng, fr)
        d = s.dim == 2 ? (randn(rng), 0.0, randn(rng)) : Tuple(randn(rng, 3))
        push!(seeds, SeedDir(:node, k, d ./ norm(collect(d))))
    end
    if problem === :buckling && !isempty(s.forces)
        l = rand(rng, eachindex(s.forces))
        f = s.forces[l][2]
        push!(seeds, SeedDir(:load, l, f ./ max(norm(collect(f)), 1e-300)))
    end
    return seeds
end

"""The Asap ParameterSeed of a SeedDir in the model of `o`."""
function asap_seed(o, sd::SeedDir)
    sd.kind === :node && return ParameterSeed(; nodes = [o.nodes[sd.index] => sd.dir])
    sd.kind === :E && return ParameterSeed(; frames = [o.els[sd.index] => (; E = 1.0)])
    sd.kind === :Iz && return ParameterSeed(; frames = [o.els[sd.index] => (; Iz = 1.0)])
    sd.kind === :ρ && return ParameterSeed(; frames = [o.els[sd.index] => (; ρ = 1.0)])
    sd.kind === :load && return ParameterSeed(; loads = [o.loads[sd.index] => sd.dir])
    error("asap_seed: $(sd.kind)")
end

"""Parameter scale p_j: each derivative is compared as dλ/dp · p/λ (dimensionless)."""
function seed_scale(s::Spec, sd::SeedDir)
    sd.kind === :E && return s.members[sd.index].E
    sd.kind === :Iz && return s.members[sd.index].Iz
    sd.kind === :ρ && return s.members[sd.index].ρ
    sd.kind === :node && return _median([_len(s, m) for m in s.members])
    sd.kind === :load && return norm(collect(s.forces[sd.index][2]))
end

"""
    short_member_term(s, sd) -> t

The T9 buckling-tangent term of seed direction `sd` (suite 5; README correction 22), from
`buckling_tangent`'s documented accuracy limit: through a member of length l in a frame of
extent L, a nodal root's derivative carries an absolute error ≈ ε(L/l)²·λ/L for a
coordinate of the member's ends and ε(L/l)·λ/p for its own property p. The harness compares
dλ/dp · p/λ, p the median member length L_med for a coordinate, so the scaled error is
≈ ε(L/l)² L_med/L + ε L/l. Only the members the seed touches enter: for a node seed l is
the shortest member at that node, t = L L_med/l² + L/l; for a member property, t = L/l of
that member; a load seed gets 0. L is the bounding-box diagonal. Measured (suite 4 seed
+ 6422, l/L ≈ 1e-4): the node seed off by 5.6e-4 relative, the E, Iz and load seeds by
≤ 5e-10. Per direction, not the frame's shortest member: a frame-wide l made the check
blind on degenerate models (t ≈ 1e12; a 57% node-seed error passed, + 14035).
"""
function short_member_term(s::Spec, sd::SeedDir)
    sd.kind === :load && return 0.0
    lo = [minimum(x[k] for x in s.X) for k in 1:3]; hi = [maximum(x[k] for x in s.X) for k in 1:3]
    L = norm(hi .- lo)
    if sd.kind === :node
        l = minimum(_len(s, m) for m in s.members if sd.index in (m.i, m.j))
        return L * _median([_len(s, m) for m in s.members]) / l^2 + L / l
    end
    return L / _len(s, s.members[sd.index])
end

"""Simple modes with a relative gap > 1e-6 on both sides, never the last returned one
(the code refuses clusters and the last mode)."""
simple_modes(v) = [i for i in 1:(length(v) - 1) if (i == 1 || v[i] - v[i-1] > 1e-6 * v[i]) && v[i+1] - v[i] > 1e-6 * v[i]]

function t9_checks(s::Spec, o, seed, rng, κ, κω)
    out = Outcome[]
    reg = s.regime
    for problem in (:modal, :buckling)
        vals = problem === :modal ? o.ω .^ 2 : o.λ
        modes = simple_modes(vals)
        isempty(modes) && continue
        modes = modes[1:min(2, length(modes))]
        seeds = t9_seeds(s, rng, problem)
        ps = [asap_seed(o, sd) for sd in seeds]
        code = try
            if problem === :modal
                mr = modal_analysis(o.model; n_modes = length(o.ω), mass_type = o.mass_consistent ? MASS_CONSISTENT : MASS_LUMPED)
                modal_tangent(o.model, mr, modes, ps)
            else
                br = solve_buckling!(o.model; n = length(o.λ))
                buckling_tangent(o.model, factor_stiffness(o.model), br, modes, ps)
            end
        catch err
            err isa ArgumentError || err isa AsapAnalysisError || rethrow()
            push!(out, Outcome("T9", "$(problem)_refused", seed, reg, 0.0, 1.0, true, sprint(showerror, err)[1:min(end, 160)]))
            continue
        end
        sh = problem === :modal ? shadow_modal(s, vals, maximum(modes), o.mass_consistent) :
                                  shadow_buckling(s, vals, maximum(modes))
        if problem === :buckling && !sh.monotone
            push!(out, Outcome("T9", "out_of_domain", seed, reg, 0.0, κ, true, "buckling: count not monotone in λ"))
            continue
        end
        for (a, i) in enumerate(modes)
            λ = sh.roots[i]
            mroot = nothing
            if problem === :buckling
                mroot = setprecision(() -> member_root_at(sh.sm, sh.N0, λ; rtol = 1e-20), BigFloat, SHADOW_BITS)
            end
            ref = [root_derivative(s, sd, λ, problem; consistent = o.mass_consistent, member_root = mroot) for sd in seeds]
            sc = [seed_scale(s, sd) / Float64(λ) for sd in seeds]
            x = code[a, :] .* sc; y = Float64.(ref) .* sc
            if problem === :modal
                κi = modal_derivative_conditioning(s, i, seeds, o.mass_consistent)
                r = normwise_ratio(x, y, κi, 1.0)
            else
                # each direction's error divided by its own κ (correction 22), then normwise
                κv = [κ + short_member_term(s, sd) for sd in seeds]
                κi = maximum(κv)
                r = normwise_ratio(x ./ (κv ./ κ), y ./ (κv ./ κ), κ, max(norm(x), norm(y), 1.0))
            end
            # a buckling tangent is computed from a root and mode certified only to Asap's root
            # tolerance (A-724, 2e-10 relative), so it inherits that floor as buckling_λ does
            # (measured: tangent error 0.1–0.5 × the root's error on the tail cases)
            # in a tight cluster the code's mode belongs to its own root, which may sit 2e-10·λ
            # from the true one: its vector mixes the neighbours by ≈ 2e-10·λ/gap (suite 5,
            # README correction 23; seed + 5269, gap 3e-5 λ: tangents off by 2.7e-9–4.6e-9)
            gap = minimum(abs(vals[j] - vals[i]) for j in (i - 1, i + 1) if checkbounds(Bool, vals, j); init = Inf)
            ρ = 2e-10 * max(1.0, vals[i] / gap)
            lim = problem === :modal ? tau("T9", "modal_tangent") :
                  max(tau("T9", "buckling_tangent"), ρ / (κi * eps(Float64)))
            push!(out, Outcome("T9", "$(problem)_tangent", seed, reg, r, κi, r <= lim,
                               "mode $i" * (mroot === nothing ? "" : " (member root)")))
        end
    end
    return out
end

# -----------------------------------------------------------------------------
# One case
# -----------------------------------------------------------------------------

"""
    run_case(seed; shadow = true, t9 = true, transforms = TRANSFORMS) -> (outcomes, info)

Draw the model of `seed`, observe it, then run every transformation (with its domain),
T8 superposition, the shadow (≤ 300 free DOFs) and T9. A refusal by Asap of the original
model ends the case (logged); a refusal of a transformed model is a failure unless an
allow-listed absolute threshold explains it (absolute_tolerances.toml).
"""
function run_case(seed::Integer; shadow::Bool = true, t9::Bool = true, transforms = TRANSFORMS)
    out = Outcome[]
    s, attempts = generate_stable(seed)
    s === nothing && return out, (; seed, status = "no stable draw", κ = NaN, κω = NaN, regime = :none, nfree = 0)
    rng = StableRNG(seed + 17)
    mc = rand(rng) < 0.5
    split = [rand(rng) < 0.5 for _ in 1:(length(s.forces) + length(s.moments))]
    o = try
        observe(s; mass_consistent = mc, split)
    catch err
        (err isa AsapAnalysisError || err isa ArgumentError) || rethrow()
        msg = sprint(showerror, err)
        allowed = allow_listed(msg, s)
        push!(out, Outcome("original", allowed === nothing ? "refused" : "allow_listed", seed, s.regime,
                           allowed === nothing ? Inf : 0.0, NaN, allowed !== nothing,
                           (allowed === nothing ? "" : allowed * ": ") * msg[1:min(end, 160)]))
        return out, (; seed, status = "original refused" * (allowed === nothing ? "" : " (allow-listed)"),
                     κ = NaN, κω = NaN, regime = s.regime, nfree = nfree(s))
    end
    st = setprecision(() -> shadow_statics(s), BigFloat, SHADOW_BITS)
    uf = st.u[[6(k-1) + d for k in eachindex(s.free) for d in 1:6 if s.free[k][d]]]
    κ = skeel_condition(st.K, uf)
    κω = eigen_conditioning(s, o.ω, mc)
    rs = floor_scales(st.rscale, propagated_scales(s, o.ut, o.ur), κ)
    κλ = buckling_conditioning(s, o.λ, κ)
    # T8: superposition on one factor
    for ((q, a, _), (_, b, _), (_, c, sc)) in zip(statics_groups(o.sup[1]), statics_groups(o.sup[2]), statics_groups(o))
        r = normwise_ratio(c, a .+ b, κ, max(sc, get(rs, q, 0.0)))
        push!(out, Outcome("T8", q, seed, s.regime, r, κ, r <= tau("T8", q), T8_NOTE))
    end
    for T in transforms
        tr = T(s, rng)
        if tr isa OutOfDomain
            push!(out, Outcome(tr.name, "out_of_domain", seed, s.regime, 0.0, κ, true, tr.reason))
            continue
        end
        o2 = try
            observe(tr.spec; mass_consistent = mc, eigen = true)
        catch err
            (err isa AsapAnalysisError || err isa ArgumentError) || rethrow()
            msg = sprint(showerror, err)
            allowed = allow_listed(msg, tr.spec)
            push!(out, Outcome(tr.name, allowed === nothing ? "refused" : "allow_listed", seed, s.regime,
                               allowed === nothing ? Inf : 0.0, κ, allowed !== nothing,
                               (allowed === nothing ? "" : allowed * ": ") * msg[1:min(end, 160)]))
            continue
        end
        κstat = tr.name in ("T2", "T3") ? κ + geometry_term(s, tr.spec) : κ
        rt = tr.bitwise ? rs : floor_scales(rs, propagated_scales(tr.spec, o2.ut, o2.ur), κ)
        # the transformed model is solved too: its own conditioning bounds its side
        κλ2 = length(o2.λ) == length(κλ) ?
              max.(κλ, buckling_conditioning(tr.spec, o2.λ, statics_condition(tr.spec, o2.ut, o2.ur))) : κλ
        append!(out, compare_obs(tr.name, o2, tr.expected(o), κ, κω, seed, s.regime;
                                 bitwise = tr.bitwise, modal = tr.modal, note = tr.note, rscale = rt, κλ = κλ2,
                                 κstat))
    end
    if shadow && nfree(s) <= SHADOW_MAX_FREE
        append!(out, shadow_checks(s, o, seed, κ, κω, st, rs, κλ))
        t9 && append!(out, t9_checks(s, o, seed, rng, κ, κω))
    end
    return out, (; seed, status = "ok", κ, κω = maximum(κω; init = 1.0), regime = s.regime, nfree = nfree(s))
end

"""κ bin of 0104 §2.3: < 1e4, 1e4–1e8, > 1e8."""
κbin(κ) = κ < 1e4 ? "κ<1e4" : κ <= 1e8 ? "1e4≤κ≤1e8" : "κ>1e8"
