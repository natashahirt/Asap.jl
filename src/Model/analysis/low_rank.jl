# =============================================================================
# Exact low-rank updates for changing members (proposal 0039, revision 4)
# =============================================================================
#
# A change set (members removed, added, re-sectioned or re-released; springs added,
# removed or changed) moves the stiffness on the solve DOFs to K + U ΔK Uᵀ: ΔK is block
# diagonal, one symmetric ΔK_e per change in global axes, and U_e = (G[g_e, dofs])ᵀ maps
# change e's global DOFs g_e onto the solve DOFs through the link map (a unit column per
# free DOF when nothing is tied, a zero column on a fixed DOF). With the factor of K held,
# the Sherman–Morrison–Woodbury identity in the form that needs no inverse of ΔK (Golub &
# Van Loan, Matrix Computations, 4th ed., §2.1.4; Kirsch, Reanalysis of Structures,
# ch. 2), so releases, rank lost through G and ΔK_e → 0 need no rank decision:
#
#     W = K⁻¹U,   M = I + ΔK UᵀW,   u' = K⁻¹F' − W M⁻¹ ΔK Uᵀ K⁻¹F'
#
# det(K + UΔKUᵀ) = det K · det M, so the changed stiffness is singular exactly when M is.
# M is dimensionless (a removal's eigenvalues are 1 − μ, μ the share of the load path
# through the member). With B = UᵀW = UᵀK⁻¹U = RᵀR (symmetric positive semidefinite),
# M = I + ΔK RᵀR has the eigenvalues of the symmetric I + R ΔK Rᵀ, which are computed
# backward-stably, and K + UΔKUᵀ is positive definite exactly when all of them are > 0.
# The smallest (signed: a negative one is an indefinite change) below τ marks a suspect;
# a suspect is factored (`_check_spd`: a mechanism or an indefinite matrix throws) and,
# if it passes, solved with that factor. τ sits above the round-off of the
# back-substituted W, eps·cond(K)·‖ΔK‖‖B‖ (cond(K) by Hager's 1-norm estimate). The ranking is the
# adjoint derivative along a change (Haftka & Gürdal, Elements of Structural
# Optimization, 3rd ed., §7.2): y = cᵀu, λ = K⁻¹c, dy/ds of K + sΔK at s = 0 is −λᵀΔK u.

# Normwise backward error allowed for u' (see changed_solve). ENGINEERING JUDGMENT: the
# test fixtures measure 1e-23 to 2.6e-16 (12 Dec 2026); the Woodbury branch runs only with
# the smallest eigenvalue of M above τ ≥ √eps, so its round-off grows by at most ~1/τ.
const _CHANGE_RESIDUAL_TOL = 1e-8

"""
    ElementChange(element, ΔK)
    ElementChange(element, new)

One change of a frame `Element` or a `Spring` for [`changed_solve`](@ref) and
[`change_ranking`](@ref).

- `ΔK`: the symmetric change of its global stiffness (12×12 for an element, 6×6 for a
  spring, global axes, N/m and N·m/rad). The element may be in the model or a candidate
  whose nodes are model nodes.
- `new`, for an element in the model: a `Section` (a section swap, or a cracked section:
  ΔK = K_e(new) − K_e) or a release `Symbol` (`:fixedfree`, …: ΔK = K_e(new release) −
  K_e), both from the element kernel at the node positions; `:removed` (ΔK = −K_e). For
  a candidate not in the model, `:added` (ΔK = +K_e, its own section and release). A
  spring takes `:removed` (in the model) or `:added` (not in it).

Throws `ArgumentError` naming the element for a non-finite or unsymmetric `ΔK` or an
unknown `new`; a change that does not fit the model throws when it is used.
"""
struct ElementChange{E<:Union{Element, Spring}}
    element::E
    ΔK::Matrix{Float64}                         # explicit ΔK, empty when `new` gives it
    new::Union{Nothing, Section, Symbol}
    function ElementChange(el::E, ΔK::AbstractMatrix{<:Real}) where {E<:Union{Element, Spring}}
        n = el isa Element ? 12 : 6
        size(ΔK) == (n, n) || throw(DimensionMismatch(
            "ElementChange: $(_change_name(el)): ΔK is $(size(ΔK)); it must be $n × $n."))
        all(isfinite, ΔK) || _change_error(el, "ΔK has a non-finite entry.")
        s = maximum(abs, ΔK; init = 0.0)
        all(abs(ΔK[i, j] - ΔK[j, i]) <= 1e-8 * s for j in 1:n, i in 1:n) ||
            _change_error(el, "ΔK is not symmetric.")
        return new{E}(el, (ΔK .+ transpose(ΔK)) ./ 2, nothing)
    end
    ElementChange(el::E, s::Section) where {E<:Element} = new{E}(el, zeros(0, 0), s)
    function ElementChange(el::E, kind::Symbol) where {E<:Union{Element, Spring}}
        (kind === :removed || kind === :added || (el isa Element && haskey(_ReleaseDict, kind))) ||
            _change_error(el, ":$kind is not :removed, :added" *
                          (el isa Element ? " or a release $(Tuple(keys(_ReleaseDict)))." : "."))
        return new{E}(el, zeros(0, 0), kind)
    end
end

_change_name(el::Element) = "frame element (id :$(el.id), elementID $(el.elementID))"
_change_name(s::Spring) = "spring (id :$(s.id)) at node $(s.node.nodeID)"
@noinline _change_error(el, msg) = throw(ArgumentError("ElementChange: $(_change_name(el)): $msg"))

"""Global DOFs and ΔK (global axes) of change `ch` in `model`; throws naming the element
when it does not fit the model."""
function _change_block(model::Model, ch::ElementChange{<:Element})
    el = ch.element
    ns, ne = el.nodeStart, el.nodeEnd
    (_is_model_node(model, ns) && _is_model_node(model, ne)) ||
        _change_error(el, "a node is not a node of this model.")
    g = vcat(ns.globalID, ne.globalID)
    new = ch.new
    new === nothing && return g, ch.ΔK
    in_model = _is_model_frame_element(model, el)
    in_model == (new !== :added) || _change_error(el, in_model ?
        "is in the model; :added is for a candidate." :
        "is not in the model; a candidate takes :added or an explicit ΔK.")
    new === :added && return g, _frame_K_at_nodes(el, el.section)
    new === :removed && return g, -el.K         # el.K: what S holds (the factor record checks it)
    new isa Section && return g, _frame_K_at_nodes(el, new) .- el.K
    t = Element(ns, ne, el.section; id = el.id, release = new, eccentricity = el.eccentricity)
    t.Ψ = el.Ψ
    return g, _frame_K_at_nodes(t, el.section) .- el.K
end

function _change_block(model::Model, ch::ElementChange{Spring})
    s = ch.element
    _is_model_node(model, s.node) || _change_error(s, "its node is not a node of this model.")
    ch.new === nothing && return s.node.globalID, ch.ΔK
    in_model = any(x -> x === s, model.springs)
    in_model == (ch.new === :removed) || _change_error(s, in_model ?
        "is in the model; :added is for a new spring." : "is not in the model to remove.")
    return s.node.globalID, diagm(collect(ch.new === :added ? s.stiffness : .-s.stiffness))
end

_frame_K_at_nodes(el::Element, s::Section) =
    _frame_K_global(el, collect(el.nodeStart.position), collect(el.nodeEnd.position),
                    s.E, s.G, s.A, s.Iz, s.Iy, s.J, s.Ay, s.Az)

"""
    changed_solve(model, f::StiffnessFactor, changes, loads) -> Vector{Float64}

The exact linear static displacements on every DOF (m, rad) of `model` with `changes`
(a vector of [`ElementChange`](@ref)) applied, under `loads` (one load case: a vector of
loads of `model`, as one [`load_matrix`](@ref) basis column; loads dropped, moved or added
with the change are the caller's to put in or leave out), from the held factor `f` of
the unchanged stiffness by the Woodbury identity: no factorization unless a mechanism is
suspected. The model is not changed; recover any output on the changed model.

`loads` is the member-load basis, and it is checked (surface audit DS-2): the fixed-end
forces of a member load depend on its member's release and shear parameter
(`_q_release`), which the update does not move in the right-hand side. An element load on
an element that a change removes, or whose release or section (through its shear
parameter Φ) changes the load's fixed-end forces, is refused (`ArgumentError` naming the
element): leave a removed member's loads out; rebuild and `refactor!` for the others.
A change given as an explicit ΔK is a stiffness change only: the member's loads keep the
model's fixed-end forces. A load on an element of a candidate (`:added`) is not a load of
`model` and is refused by `load_matrix`.

Throws `AsapAnalysisError(:mechanism)` naming the DOF and node when the change leaves a
mechanism, and `:indefinite` when it leaves a negative stiffness (the smallest eigenvalue
of M below τ, confirmed by factoring the changed stiffness; a suspect that the factor does
not confirm is solved with that factor), and
`AsapAnalysisError(:equilibrium)` when the normwise backward error
‖(K + ΔK)u' − F'‖∞ / (‖K + ΔK‖∞‖u'‖∞ + ‖F'‖∞) (K applied as Gᵀ S G, the norm bounded
above) exceeds $(_CHANGE_RESIDUAL_TOL). Refuses (`ArgumentError`) the factors
`_check_consumer_factor` refuses, and factors with a geometric stiffness or excluded
shells; throws `ArgumentError` when an element or spring appears in two changes (combine
them into one ΔK).
"""
function changed_solve(model::Model, f::StiffnessFactor,
                       changes::AbstractVector{<:ElementChange},
                       loads::AbstractVector{<:AbstractLoad})
    _check_change_factor(f, model, "changed_solve")
    isempty(changes) && throw(ArgumentError("changed_solve: no changes; use solve(f, F)."))
    seen = IdDict{Any, Nothing}()
    for ch in changes
        haskey(seen, ch.element) && _change_error(ch.element, "appears in two changes; " *
            "give one change per element (one ΔK, or rebuild for compound changes).")
        seen[ch.element] = nothing
    end
    _check_change_loads(changes, loads)
    F = load_matrix(model, f, [loads])[:, 1]
    blocks = [_change_block(model, ch) for ch in changes]
    U = _change_basis(f, model, first.(blocks))
    D = cat(last.(blocks)...; dims = (1, 2))
    Z = solve(f, hcat(Matrix(U), F))            # [W  K⁻¹F'], one multi-RHS back-substitution
    W = Z[:, 1:end-1]
    u0 = Z[:, end]
    B = transpose(U) * W
    B = (B .+ transpose(B)) ./ 2                # UᵀK⁻¹U, symmetric up to round-off
    Λ, Q = eigen(Symmetric(B))
    R = sqrt.(max.(Λ, 0.0)) .* transpose(Q)     # B = RᵀR
    μmin = eigmin(Symmetric(I + R * D * transpose(R)))   # the smallest eigenvalue of M
    knorm = _stiffness_norm_bound(f, model)
    scale = max(1.0, maximum(abs, eigvals(Symmetric(D))) * maximum(Λ))
    τ = max(sqrt(eps()), 100 * eps() * knorm * _inv_norm1_estimate(f) * scale)
    u = μmin < τ ? _confirm_change(f, model, U, D) \ F :
                   u0 - W * ((I + D * B) \ (D * (transpose(U) * u0)))
    # The residual by products only: S·(G·u) then Gᵀ, plus U ΔK Uᵀ u.
    x = zeros(model.nDOFs)
    x[f._dofs] = u
    G = f._G                                     # model._T.G: a link edit refuses the factor
    y = G === nothing ? model.S * x : transpose(G) * (model.S * (G * x))
    r = y[f._dofs] .+ U * (D * (transpose(U) * u)) .- F
    kn = knorm + opnorm(U, Inf) * opnorm(D, Inf) * opnorm(U, 1)
    η = norm(r, Inf) / (kn * norm(u, Inf) + norm(F, Inf))
    η <= _CHANGE_RESIDUAL_TOL || throw(AsapAnalysisError(:equilibrium,
        "changed_solve: the changed displacements do not satisfy (K + ΔK)u = F (normwise " *
        "backward error $η > $(_CHANGE_RESIDUAL_TOL)): the factor does not match model.S, " *
        "or the change is too ill-conditioned for the update; rebuild and refactor!.",
        (balance = :changed_solve, backward_error = η, rtol = _CHANGE_RESIDUAL_TOL)))
    return vec(full_displacements(f, reshape(u, :, 1)))
end

"""
    change_ranking(model, f::StiffnessFactor, u, c, changes) -> Vector{Float64}

First-order effects dy/ds = −λᵀ ΔK u of each change on the output y = cᵀu (one per
change, units of y), for the stiffness K + sΔK at s = 0: `u` the full displacements
(nDOFs) of the unchanged model solved with `f`, `c` the full-length weights of y, and
λ = K⁻¹c one back-substitution (Haftka & Gürdal §7.2). For ΔK = −K_e (a removal) it is
the first-order estimate of the removal's Δy, smaller than the exact one by about
1/(1 − μ); it ranks candidates and is not a result: the effect of a change is
[`changed_solve`](@ref)'s. The loads are held fixed: a change that moves a member load's
fixed-end forces (a release or section change of a loaded member) is not seen here.
Refuses the factors [`changed_solve`](@ref) refuses.
"""
function change_ranking(model::Model, f::StiffnessFactor, u::AbstractVector{<:Real},
                        c::AbstractVector{<:Real}, changes::AbstractVector{<:ElementChange})
    _check_change_factor(f, model, "change_ranking")
    (length(u) == model.nDOFs && length(c) == model.nDOFs) || throw(DimensionMismatch(
        "change_ranking: u and c must have the model's $(model.nDOFs) DOFs; they have " *
        "$(length(u)) and $(length(c))."))
    G = f._G
    cr = G === nothing ? Vector{Float64}(c) : transpose(G) * Vector{Float64}(c)
    λ = vec(full_displacements(f, reshape(solve(f, cr[f._dofs]), :, 1)))
    out = zeros(length(changes))
    for (k, ch) in enumerate(changes)
        g, ΔK = _change_block(model, ch)
        out[k] = -dot(view(λ, g), ΔK * view(u, g))
    end
    return out
end

"""DS-2: refuse an element load that a change leaves with other fixed-end forces than the
ones in the model's `loads` basis: its element removed, or its release or section changed
so that `q(load)` differs (compared with the load's own forces, to 1e-12 of their size).
A UDL on a fixed-fixed member under a section swap is unchanged and passes."""
function _check_change_loads(changes::AbstractVector{<:ElementChange},
                             loads::AbstractVector{<:AbstractLoad})
    for ch in changes
        el = ch.element
        (el isa Element && ch.new !== nothing && ch.new !== :added) || continue
        for l in loads
            (l isa ElementLoad && l.element === el) || continue
            what = "carries a member load ($(nameof(typeof(l))) :$(l.id))"
            ch.new === :removed && _change_error(el, "$what and is removed; leave the " *
                "loads of a removed member out of `loads`.")
            Φ = ch.new isa Section ?
                _shear_params(ch.new.E, ch.new.G, ch.new.Iz, ch.new.Iy, ch.new.Ay, ch.new.Az,
                              el.length) : _shear_params(el)
            R = ch.new isa Section ? _load_release(l) : _ReleaseDict[ch.new]
            qn = collect(_q_release(R, q_local(l), el.length, Φ, _couple_total(l)))
            qo = q(l)
            maximum(abs, qn .- qo) <= 1e-12 * max(maximum(abs, qo), maximum(abs, qn)) ||
                _change_error(el, "$what whose fixed-end forces change with this change " *
                    "(release or shear parameter); rebuild the model and refactor!.")
        end
    end
    return nothing
end
_load_release(::ElementLoad{R}) where {R} = R

function _check_change_factor(f::StiffnessFactor, model::Model, who::String)
    _check_consumer_factor(f, model, who)
    f.has_geometric && throw(ArgumentError("$who: the factor includes a geometric " *
        "stiffness K_G, which a member change does not update (a removed member's K_G would " *
        "stay); use factor_stiffness(model) without one."))
    f._exclude_shells && throw(ArgumentError("$who: the factor excludes the shells " *
        "(exclude_shells = true), which the residual check does not apply; use a factor " *
        "of the whole stiffness."))
    return nothing
end

"""U (sparse, solve DOFs × Σ block sizes): column j of block e is row g_e[j] of the link
map `f._G` on the solve DOFs, or the unit vector of g_e[j] when nothing is tied (a zero
column on a fixed DOF)."""
function _change_basis(f::StiffnessFactor, model::Model, gs::Vector{Vector{Int}})
    pos = zeros(Int, model.nDOFs)
    pos[f._dofs] = 1:length(f._dofs)
    Gt = f._G === nothing ? nothing : sparse(transpose(f._G))      # column d of Gt = row d of G
    Is, Js, Vs = Int[], Int[], Float64[]
    col = 0
    for g in gs, d in g
        col += 1
        if Gt === nothing
            pos[d] > 0 && (push!(Is, pos[d]); push!(Js, col); push!(Vs, 1.0))
        else
            for k in nzrange(Gt, d)
                r = pos[rowvals(Gt)[k]]
                r > 0 && (push!(Is, r); push!(Js, col); push!(Vs, nonzeros(Gt)[k]))
            end
        end
    end
    return sparse(Is, Js, Vs, length(f._dofs), col)
end

"""An upper bound of ‖K‖∞ = ‖K‖₁ (K symmetric) on the solve DOFs, ‖Gᵀ‖∞‖S‖∞‖G‖∞ (‖S‖∞
alone when nothing is tied)."""
_stiffness_norm_bound(f::StiffnessFactor, model::Model) = opnorm(model.S, Inf) *
    (f._G === nothing ? 1.0 : opnorm(f._G, 1) * opnorm(f._G, Inf))

"""Hager's estimate of ‖K⁻¹‖₁ (Hager, SIAM J. Sci. Stat. Comput. 5 (1984) 311–316; the
LAPACK xLACON iteration), by back-substitutions on the held factor; K is symmetric, so
the transposed solves are solves."""
function _inv_norm1_estimate(f::StiffnessFactor)
    n = length(f._dofs)
    x = fill(1.0 / n, n)
    est = 0.0
    for k in 1:5
        y = solve(f, x)
        e = norm(y, 1)
        k > 1 && e <= est && break
        est = e
        z = solve(f, map(v -> v >= 0 ? 1.0 : -1.0, y))
        j = argmax(abs.(z))
        k > 1 && abs(z[j]) <= dot(z, x) && break
        x = zeros(n)
        x[j] = 1.0
    end
    return est
end

"""Factor the changed stiffness (K + UΔKUᵀ on the solve DOFs) and throw through
`_check_spd` when it has a mechanism (naming the DOF and node) or is indefinite; return
the factor otherwise."""
function _confirm_change(f::StiffnessFactor, model::Model, U, D)
    K, _, dofs = _solve_stiffness(model, nothing, false, _NO_DOFS)
    Kc = Symmetric(K.data + U * sparse(D) * transpose(U))
    fact = cholesky(Kc; check = false)
    _check_spd(fact, Kc, model, dofs, false)    # no geometric stiffness here (A-82)
    return fact
end
