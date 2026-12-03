#=
Sensitivities of linear statics by implicit differentiation
===========================================================

Linear statics on the free DOFs: K(p) u = F(p), K symmetric positive definite.
Differentiating with respect to a parameter p:

    K du/dp = dF/dp − (dK/dp) u

Tangent (forward) mode: one back-substitution per parameter with the factor the
analysis already holds,

    du/dp = K⁻¹ ( dF/dp − (dK/dp) u ).

Adjoint (reverse) mode, for a scalar output J(u) (K symmetric, same factor):

    K λ = ∂J/∂u,      dJ/dp = λᵀ ( dF/dp − (dK/dp) u )

No new factorisation and no global matrix of dual numbers: (dK/dp) u is assembled
element by element, Σ_e L_eᵀ (dK_e/dp) u_e, and dK_e/dp is one evaluation of the
element's generic stiffness kernel (`_frame_K_global`, `_shell_K_global`,
`_floor_element_K!`) with dual-number inputs (value + derivative seed). The dual
type comes from ForwardDiff through the package extension `AsapForwardDiffExt`;
without `using ForwardDiff` these functions throw.

Scope of this round (Asap/docs/derivatives_plan.md §2.4 pieces 2–4):
- parameters that enter K: node coordinates, frame section properties
  (E, G, A, Ix, Iy, J, Ay, Az) per element, ShellTri3 thickness and E per element,
  and (for `condense_floor_tangent` only) the membrane stiffness factor α;
- loads: fixed nodal loads only (`NodeForce`, `NodeMoment`), dF/dp = 0. Every other
  load type (element loads, area loads) depends on geometry or section and throws.

Reference: the implicit-function derivative of a linear system (e.g. Haftka &
Gürdal, "Elements of Structural Optimization", 3rd ed., §7.2, direct and adjoint
methods). The formulas above are that result with dF/dp = 0.
=#

const _FRAME_SEED_KEYS = (:E, :G, :A, :Ix, :Iy, :J, :Ay, :Az)
const _SHELL_SEED_KEYS = (:thickness, :E)

"""
    ParameterSeed(; nodes = (), frames = (), shells = (), factor = 0.0)

One design parameter p, given as the derivative of the model inputs with respect to
p at the current design (a direction in input space). Plain SI numbers per unit of p:

- `nodes`: `node => (dx, dy, dz)`, d(position)/dp in metres. A node moved by several
  elements moves once: list it once.
- `frames`: `element => (; E = …, A = …)`, d(section property)/dp for that `Element`,
  keys from `(:E, :G, :A, :Ix, :Iy, :J, :Ay, :Az)` in Pa, m², m⁴. Seeded per element
  (not per `Section`: `Section` is immutable, so equal sections are indistinguishable);
  a section group is a list of its elements. `G` is a separate property: seeding `E`
  does not move `G`.
- `shells`: `shell => (; thickness = …, E = …)` for `ShellTri3` elements, in m and Pa.
- `factor`: dα/dp for the floor membrane factor α; used by
  [`condense_floor_tangent`](@ref) only.

Objects are matched by identity (`===`). Seeding an object that is not in the model or
floor passed later is an error, never a silent zero.
"""
struct ParameterSeed
    nodes::Vector{Tuple{Node, NTuple{3, Float64}}}
    frames::Vector{Tuple{Element, NTuple{8, Float64}}}
    shells::Vector{Tuple{ShellTri3, NTuple{2, Float64}}}
    factor::Float64
end

function ParameterSeed(; nodes = (), frames = (), shells = (), factor::Real = 0.0)
    ns = Tuple{Node, NTuple{3, Float64}}[]
    for pr in nodes
        v = pr.second
        length(v) == 3 || throw(ArgumentError("ParameterSeed: a node seed needs 3 components (dx, dy, dz); got $(length(v))."))
        push!(ns, (pr.first, (Float64(v[1]), Float64(v[2]), Float64(v[3]))))
    end
    fs = Tuple{Element, NTuple{8, Float64}}[]
    for pr in frames
        push!(fs, (pr.first, _named_seed(pr.second, _FRAME_SEED_KEYS, "frame")))
    end
    ss = Tuple{ShellTri3, NTuple{2, Float64}}[]
    for pr in shells
        push!(ss, (pr.first, _named_seed(pr.second, _SHELL_SEED_KEYS, "shell")))
    end
    allunique(objectid(first(x)) for x in ns) || throw(ArgumentError("ParameterSeed: a node is listed more than once."))
    allunique(objectid(first(x)) for x in fs) || throw(ArgumentError("ParameterSeed: a frame element is listed more than once."))
    allunique(objectid(first(x)) for x in ss) || throw(ArgumentError("ParameterSeed: a shell element is listed more than once."))
    seed = ParameterSeed(ns, fs, ss, Float64(factor))
    all(isfinite, (seed.factor, (v for x in ns for v in x[2])..., (v for x in fs for v in x[2])...,
                   (v for x in ss for v in x[2])...)) ||
        throw(ArgumentError("ParameterSeed: seeds must be finite."))
    return seed
end

function _named_seed(nt::NamedTuple, keys_ok::NTuple{N, Symbol}, what) where {N}
    for k in keys(nt)
        k in keys_ok || throw(ArgumentError(
            "ParameterSeed: unknown $what seed key :$k; allowed keys are $(keys_ok)."))
    end
    return ntuple(i -> Float64(get(nt, keys_ok[i], 0.0)), N)
end

# -----------------------------------------------------------------------------
# Dual-number backend (methods added by ext/AsapForwardDiffExt.jl)
# -----------------------------------------------------------------------------

"""`_tangent_number(x, dx)`: a dual number with value `x` and one partial `dx`."""
function _tangent_number end
"""`_tangent_value(y)`: value of a dual number from `_tangent_number`."""
function _tangent_value end
"""`_tangent_part(y)`: the partial of a dual number from `_tangent_number`."""
function _tangent_part end

function _require_tangent_backend()
    hasmethod(_tangent_number, Tuple{Float64, Float64}) || throw(ErrorException(
        "Asap sensitivities need ForwardDiff for the element-level dual evaluations: " *
        "load it with `using ForwardDiff` (it activates the AsapForwardDiffExt extension)."))
    return nothing
end

# -----------------------------------------------------------------------------
# Seed lookup
# -----------------------------------------------------------------------------

struct _SeedIndex
    nodes::IdDict{Node, NTuple{3, Float64}}
    frames::IdDict{Element, NTuple{8, Float64}}
    shells::IdDict{ShellTri3, NTuple{2, Float64}}
end
_SeedIndex(s::ParameterSeed) = _SeedIndex(
    IdDict{Node, NTuple{3, Float64}}(x[1] => x[2] for x in s.nodes),
    IdDict{Element, NTuple{8, Float64}}(x[1] => x[2] for x in s.frames),
    IdDict{ShellTri3, NTuple{2, Float64}}(x[1] => x[2] for x in s.shells))

const _ZERO3 = (0.0, 0.0, 0.0)
_seed_of(idx::_SeedIndex, n::Node) = get(idx.nodes, n, _ZERO3)

"""Throw unless every object a seed names is among `nodes` / `frames` / `shells`."""
function _check_seed_targets(s::ParameterSeed, nodes, frames, shells, where_)
    nset = IdDict{Any, Nothing}(n => nothing for n in nodes)
    fset = IdDict{Any, Nothing}(e => nothing for e in frames)
    sset = IdDict{Any, Nothing}(e => nothing for e in shells)
    for (n, _) in s.nodes
        haskey(nset, n) || throw(ArgumentError(
            "ParameterSeed: a seeded node at $(_fmt_xyz(n)) is not a node of the $where_."))
    end
    for (e, _) in s.frames
        haskey(fset, e) || throw(ArgumentError(
            "ParameterSeed: a seeded frame element (id :$(e.id)) is not in the $where_."))
    end
    for (e, _) in s.shells
        haskey(sset, e) || throw(ArgumentError(
            "ParameterSeed: a seeded shell element (id :$(e.id)) is not in the $where_."))
    end
    return nothing
end

"""Relative tolerance for the stored-vs-recomputed element stiffness check. ENGINEERING
JUDGMENT: the generic kernel and the Float64 workspace path differ only by round-off
(~1e-15 relative); a larger gap means the model changed after it was processed."""
const _SENS_PRIMAL_RTOL = 1e-10

function _check_primal_K(Kd, Kstored, what)
    Kv = _tangent_value.(Kd)
    norm(Kv .- Kstored) <= _SENS_PRIMAL_RTOL * norm(Kstored) || throw(ArgumentError(
        "sensitivity: the stored stiffness of $what does not match its current geometry " *
        "and properties (relative difference $(norm(Kv .- Kstored) / norm(Kstored))). " *
        "Re-process and re-solve the model after changing it."))
    return nothing
end

# -----------------------------------------------------------------------------
# (dK_e/dp) u_e per element
# -----------------------------------------------------------------------------

"""(dK_e/dp)·u_e of a frame element (12-vector), or `nothing` when the seed does not
touch it."""
function _dK_u_element(el::Element, idx::_SeedIndex, u::AbstractVector{Float64})
    dxs = _seed_of(idx, el.nodeStart); dxe = _seed_of(idx, el.nodeEnd)
    dpr = get(idx.frames, el, nothing)
    (dxs == _ZERO3 && dxe == _ZERO3 && dpr === nothing) && return nothing
    dpr === nothing && (dpr = ntuple(_ -> 0.0, 8))
    props = _frame_section_props(el)
    for k in 1:8
        (dpr[k] != 0 && !isfinite(props[k])) && throw(ArgumentError(
            "sensitivity: frame element (id :$(el.id)) seeds :$(_FRAME_SEED_KEYS[k]), " *
            "which is infinite (Bernoulli–Euler); it has no derivative."))
    end
    xs = _node_position_m(el.nodeStart); xe = _node_position_m(el.nodeEnd)
    d = xe .- xs
    if _frame_Y_aligned(d ./ norm(d))
        # Along global Y the local axes are set by sign(x_y) alone (see `_frame_Λ`), so a
        # transverse move of one end rotates the member with no derivative of its axes.
        dd = collect(dxe .- dxs)
        norm(cross(dd, d)) <= 1e-12 * norm(dd) * norm(d) || throw(ArgumentError(
            "sensitivity: frame element (id :$(el.id)) lies along global Y, where its " *
            "local axes are not differentiable for a transverse move of its ends; only " *
            "moves along the member are supported."))
    end
    Xs = _tangent_number.(xs, collect(dxs)); Xe = _tangent_number.(xe, collect(dxe))
    P = ntuple(k -> _tangent_number(props[k], dpr[k]), 8)
    Kd = _frame_K_global(el, Xs, Xe, P...)
    _check_primal_K(Kd, el.K, "frame element (id :$(el.id))")
    return _tangent_part.(Kd * u[el.globalID])
end

"""(dK_e/dp)·u_e of a ShellTri3 (18-vector), or `nothing` when the seed does not touch it."""
function _dK_u_element(el::ShellTri3, idx::_SeedIndex, u::AbstractVector{Float64})
    dX = map(n -> _seed_of(idx, n), el.nodes)
    ds = get(idx.shells, el, (0.0, 0.0))
    (all(==(_ZERO3), dX) && ds == (0.0, 0.0)) && return nothing
    X = [_tangent_number(to_meters(el.nodes[a].position[c]), dX[a][c]) for a in 1:3, c in 1:3]
    Kd = _shell_K_global(el, X, _tangent_number(el.thickness, ds[1]), _tangent_number(el.E, ds[2]))
    _check_primal_K(Kd, el.K, "shell element (id :$(el.id))")
    return _tangent_part.(Kd * u[el.globalID])
end

"""Element types without a generic kernel: an error if the seed touches them."""
function _dK_u_element(el::AbstractElement, idx::_SeedIndex, u::AbstractVector{Float64})
    touched = el isa ShellElement ? any(n -> _seed_of(idx, n) != _ZERO3, el.nodes) :
              (_seed_of(idx, el.nodeStart) != _ZERO3 || _seed_of(idx, el.nodeEnd) != _ZERO3)
    touched && throw(ArgumentError(
        "sensitivity: the parameter moves a node of a $(typeof(el)) (id :$(el.id)); " *
        "derivatives are implemented for Element and ShellTri3 only."))
    return nothing
end

_sens_frames(m::Model) = m.frame_elements
_sens_shells(m::Model) = m.shell_elements
_sens_frames(::ShellModel) = Element[]
_sens_shells(m::ShellModel) = m.elements
_sens_free_load(m::Model) = m.P[m.freeDOFs] .- m.Pf[m.freeDOFs]
_sens_free_load(m::ShellModel) = m.P[m.freeDOFs]

"""Σ_e L_eᵀ (dK_e/dp) u_e over the whole model (length nDOFs)."""
function _dK_u(model, s::ParameterSeed, u::Vector{Float64})
    s.factor == 0 || throw(ArgumentError(
        "ParameterSeed: `factor` (the floor membrane factor α) applies to " *
        "condense_floor_tangent only; it is not a model parameter."))
    _check_seed_targets(s, model.nodes, _sens_frames(model), _sens_shells(model), "model")
    idx = _SeedIndex(s)
    r = zeros(model.nDOFs)
    for el in _sens_frames(model)
        v = _dK_u_element(el, idx, u)
        v === nothing || (r[el.globalID] .+= v)
    end
    for el in _sens_shells(model)
        v = _dK_u_element(el, idx, u)
        v === nothing || (r[el.globalID] .+= v)
    end
    return r
end

"""Throw for any load whose dF/dp is not implemented (every load but fixed nodal ones)."""
function _check_sensitivity_loads(model)
    for (k, load) in enumerate(model.loads)
        (load isa NodeForce || load isa NodeMoment) && continue
        throw(ArgumentError(
            "sensitivity: load $k is a $(nameof(typeof(load))). Its nodal forces depend on " *
            "geometry or section (dF/dp ≠ 0), which is not implemented; only fixed nodal " *
            "loads (NodeForce, NodeMoment) are supported."))
    end
    return nothing
end

"""The factorization of the free-DOF stiffness held by a solved model, and u."""
function _sensitivity_state(model)
    _require_tangent_backend()
    model.processed || throw(ArgumentError("sensitivity: process! and solve! the model first."))
    fact = model._factorization
    (fact === nothing || model._factorization_stale) && throw(ArgumentError(
        "sensitivity: the model holds no current factorization; call solve!(model) first " *
        "(the sensitivities reuse its factor and never factor themselves)."))
    size(fact, 1) == length(model.freeDOFs) || throw(ArgumentError(
        "sensitivity: the held factorization is not of the free-DOF stiffness (size " *
        "$(size(fact, 1)) vs $(length(model.freeDOFs)) free DOFs), e.g. a rigid-link " *
        "reduced system; not supported."))
    _check_sensitivity_loads(model)
    u = zeros(model.nDOFs)
    u[model.freeDOFs] = fact \ _sens_free_load(model)
    return fact, u
end

"""
    displacement_tangent(model, seeds::AbstractVector{ParameterSeed}) -> Matrix{Float64}

Tangent-mode sensitivities du/dp of a solved `Model` or `ShellModel`: column j is
du/dp_j over all `nDOFs` (zero on fixed DOFs), from

    K du/dp_j = dF/dp_j − (dK/dp_j) u,     dF/dp_j = 0 (fixed nodal loads).

Reuses the factorization `solve!` left in the model (one multi-RHS back-substitution;
no new factorisation); u is recomputed from that factor and the current loads.
Requires `using ForwardDiff`. Throws for loads other than `NodeForce`/`NodeMoment`, for
seeds that name objects not in the model, for seeds on unsupported elements, and if an
element's stored stiffness no longer matches its geometry (model changed after solving).
"""
function displacement_tangent(model::Union{Model, ShellModel}, seeds::AbstractVector{ParameterSeed})
    fact, u = _sensitivity_state(model)
    free = model.freeDOFs
    rhs = zeros(length(free), length(seeds))
    for (j, s) in enumerate(seeds)
        rhs[:, j] .= .-(_dK_u(model, s, u)[free])     # dF/dp − (dK/dp) u with dF/dp = 0
    end
    du = zeros(model.nDOFs, length(seeds))
    du[free, :] = fact \ rhs
    return du
end

"""
    displacement_adjoint(model, dJdu::AbstractVector, seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}

Adjoint-mode sensitivities of a scalar output J(u) of a solved `Model` or `ShellModel`:
entry j is the part of dJ/dp_j that flows through u,

    K λ = ∂J/∂u,      dJ/dp_j = λᵀ (dF/dp_j − (dK/dp_j) u),     dF/dp_j = 0,

with one back-substitution for λ on the model's factor (K is symmetric). `dJdu` is
∂J/∂u over all `nDOFs`; its fixed-DOF entries do not matter (u is fixed there). An
explicit dependence of J on p (∂J/∂p) is not included: add it. Same requirements and
errors as [`displacement_tangent`](@ref).
"""
function displacement_adjoint(model::Union{Model, ShellModel}, dJdu::AbstractVector{<:Real},
                              seeds::AbstractVector{ParameterSeed})
    length(dJdu) == model.nDOFs || throw(DimensionMismatch(
        "displacement_adjoint: dJdu has length $(length(dJdu)); the model has $(model.nDOFs) DOFs."))
    fact, u = _sensitivity_state(model)
    free = model.freeDOFs
    λ = fact \ Vector{Float64}(dJdu[free])
    return [-dot(λ, _dK_u(model, s, u)[free]) for s in seeds]
end

# -----------------------------------------------------------------------------
# condense_floor (plan §2.2)
# -----------------------------------------------------------------------------

"""
    condense_floor_tangent(fc::FloorCondensation, elements, seeds::AbstractVector{ParameterSeed})
        -> Vector{Matrix{Float64}}

dS/dp_j of a floor condensation `fc = condense_floor(elements, retained; factor = α)`.
With W = K_ii⁻¹ K_ib and K_ii symmetric,

    dS/dp = dK_bb − dK_ibᵀ W − Wᵀ dK_ib + Wᵀ dK_ii W

(differentiate S = K_bb − K_ibᵀ K_ii⁻¹ K_ib, using d(K_ii⁻¹) = −K_ii⁻¹ dK_ii K_ii⁻¹).
W comes from the factor `fc.F` held by `fc` (|b| back-substitutions, no new
factorisation); dK is assembled from dual evaluations of `_floor_element_K!` over the
elements each seed touches. Seeds: floor node coordinates (horizontal floors only, and
in-plane: dz = 0), `ShellTri3` thickness and E, and `factor` (dα/dp). For α alone,
dS/dα = S(α)/α = S(1), since S is homogeneous of degree one in α.

Requires `using ForwardDiff`. Throws if `fc` is not the condensation of `elements` at
their current data (checked by recomputing S from `fc.F`), for frame seeds, for
coordinate seeds on a tilted floor or out of plane, and for seeds on
`CompositeShellTri3` elements.
"""
function condense_floor_tangent(fc::FloorCondensation, elements::AbstractVector,
                                seeds::AbstractVector{ParameterSeed})
    _require_tangent_backend()
    nodes, _, conn, coords = _floor_topology(elements)
    (length(nodes) == length(fc.nodes) && all(a === b for (a, b) in zip(nodes, fc.nodes))) ||
        throw(ArgumentError("condense_floor_tangent: `elements` are not the floor `fc` was condensed from."))
    rel = coords .- coords[:, 1]
    α = fc.F_factor
    e1, e2 = fc.e1, fc.e2
    bd, id = fc.bdofs, fc.idofs
    nb = length(bd)

    # W = K_ii⁻¹ K_ib from the held factor, and a check that fc matches the elements now.
    W = fc.F === nothing ? zeros(0, nb) : fc.F \ Matrix(fc.K_ib)
    As = Matrix{Float64}[_floor_AB(el)[1] for el in elements]
    K = _assemble_floor_membrane(rel, conn, As, α, e1, e2)
    S_now = Matrix(K[bd, bd]) .- transpose(Matrix(K[id, bd])) * W
    norm(S_now .- fc.S) <= _SENS_PRIMAL_RTOL * norm(fc.S) || throw(ArgumentError(
        "condense_floor_tangent: `fc` is not the condensation of `elements` at their current " *
        "coordinates, properties and factor (relative difference " *
        "$(norm(S_now .- fc.S) / norm(fc.S))). Condense again."))

    horizontal = fc.normal == (0.0, 0.0, 1.0)
    T = typeof(_tangent_number(0.0, 0.0))
    ws = _FloorElemWS(T)
    n = 2 * length(nodes)
    out = Vector{Matrix{Float64}}(undef, length(seeds))
    for (j, s) in enumerate(seeds)
        isempty(s.frames) || throw(ArgumentError("condense_floor_tangent: frame seeds do not apply to a floor."))
        _check_seed_targets(s, nodes, (), elements, "floor")
        idx = _SeedIndex(s)
        for (nd, dx) in s.nodes
            dx == _ZERO3 && continue
            horizontal || throw(ArgumentError(
                "condense_floor_tangent: coordinate seeds are supported on horizontal floors " *
                "only (a tilted floor's in-plane axes move with its nodes)."))
            dx[3] == 0 || throw(ArgumentError(
                "condense_floor_tangent: the seed moves the node at $(_fmt_xyz(nd)) out of " *
                "the floor plane (dz ≠ 0); the condensation is defined for a planar floor only."))
        end
        d1 = _seed_of(idx, nodes[1])                 # rel is measured from nodes[1]
        I = Int[]; J = Int[]; V = Float64[]
        for (k, tri) in enumerate(conn)
            el = elements[k]
            dX = ntuple(a -> _seed_of(idx, nodes[tri[a]]), 3)
            dsh = el isa ShellTri3 ? get(idx.shells, el, (0.0, 0.0)) : (0.0, 0.0)
            touched = s.factor != 0 || dsh != (0.0, 0.0) || any(!=(d1), dX)
            touched || continue
            el isa ShellTri3 || throw(ArgumentError(
                "condense_floor_tangent: element $k is a $(typeof(el)); derivatives are " *
                "implemented for ShellTri3 floors only."))
            rel_e = [_tangent_number(rel[c, tri[a]], dX[a][c] - d1[c]) for c in 1:3, a in 1:3]
            A = _shell_membrane_A(_tangent_number(el.thickness, dsh[1]),
                                  _tangent_number(el.E, dsh[2]), el.ν)
            Kf = _floor_element_K!(ws, rel_e, (1, 2, 3), A, _tangent_number(α, s.factor), e1, e2)
            @inbounds for b in 1:3, sb in 1:2, a in 1:3, sa in 1:2
                push!(I, 2tri[a] - 2 + sa); push!(J, 2tri[b] - 2 + sb)
                push!(V, _tangent_part(Kf[2a - 2 + sa, 2b - 2 + sb]))
            end
        end
        dK = sparse(I, J, V, n, n)
        dS = Matrix(dK[bd, bd])
        if !isempty(id)
            dK_ib = Matrix(dK[id, bd])
            dS .+= .-(transpose(dK_ib) * W) .- transpose(W) * dK_ib .+ transpose(W) * (dK[id, id] * W)
        end
        @inbounds for c in axes(dS, 2), r in 1:(c - 1)       # symmetric analytically
            v = 0.5 * (dS[r, c] + dS[c, r]); dS[r, c] = v; dS[c, r] = v
        end
        out[j] = dS
    end
    return out
end
