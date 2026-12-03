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
# Unit of each seed key (its dimension is checked) and the existing SI converter.
const _FRAME_SEED_UNITS = (u"Pa", u"Pa", u"m^2", u"m^4", u"m^4", u"m^4", u"m^2", u"m^2")
const _FRAME_SEED_TO_SI = (to_pascals, to_pascals, to_meters_squared, to_meters_fourth,
                           to_meters_fourth, to_meters_fourth, to_meters_squared, to_meters_squared)
const _SHELL_SEED_UNITS = (u"m", u"Pa")
const _SHELL_SEED_TO_SI = (to_meters, to_pascals)

"""
    ParameterSeed(; nodes = (), frames = (), shells = (), factor = 0.0)

One design parameter p, given as the derivative of the model inputs with respect to
p at the current design (a direction in input space). Seeds are Unitful quantities:
each is d(input)/dp in the input's own dimension, so p is treated as dimensionless and
every returned derivative is per unit of p. (To differentiate with respect to E in Pa,
seed `E = 1.0u"Pa"`: the result is per Pa.) They are converted to SI here, once; a
plain number or a wrong dimension throws.

- `nodes`: `node => (dx, dy, dz)`, d(position)/dp, lengths. A node moved by several
  elements moves once: list it once.
- `frames`: `element => (; E = …, A = …)`, d(section property)/dp for that `Element`,
  keys from `(:E, :G, :A, :Ix, :Iy, :J, :Ay, :Az)`: pressures for E and G, areas for A,
  Ay and Az, length⁴ for Ix, Iy and J. Seeded per element (not per `Section`: `Section`
  is immutable, so equal sections are indistinguishable); a section group is a list of
  its elements. `G` is a separate property: seeding `E` does not move `G`.
- `shells`: `shell => (; thickness = …, E = …)` for `ShellTri3` elements: a length and
  a pressure.
- `factor`: dα/dp for the floor membrane factor α (dimensionless, a plain `Real`); used
  by [`condense_floor_tangent`](@ref) only.

Objects are matched by identity (`===`). Seeding an object that is not in the model or
floor passed later is an error, never a silent zero.
"""
struct ParameterSeed
    nodes::Vector{Tuple{Node, NTuple{3, Float64}}}
    frames::Vector{Tuple{Element, NTuple{8, Float64}}}
    shells::Vector{Tuple{ShellTri3, NTuple{2, Float64}}}
    factor::Float64
end

function ParameterSeed(; nodes = (), frames = (), shells = (), factor = 0.0)
    ns = Tuple{Node, NTuple{3, Float64}}[]
    for pr in nodes
        v = pr.second
        length(v) == 3 || throw(ArgumentError("ParameterSeed: a node seed needs 3 components (dx, dy, dz); got $(length(v))."))
        push!(ns, (pr.first, ntuple(c -> _seed_si(v[c], u"m", to_meters, "node", (:dx, :dy, :dz)[c]), 3)))
    end
    fs = Tuple{Element, NTuple{8, Float64}}[]
    for pr in frames
        push!(fs, (pr.first, _named_seed(pr.second, _FRAME_SEED_KEYS, _FRAME_SEED_UNITS, _FRAME_SEED_TO_SI, "frame")))
    end
    ss = Tuple{ShellTri3, NTuple{2, Float64}}[]
    for pr in shells
        push!(ss, (pr.first, _named_seed(pr.second, _SHELL_SEED_KEYS, _SHELL_SEED_UNITS, _SHELL_SEED_TO_SI, "shell")))
    end
    factor isa Real || throw(ArgumentError("ParameterSeed: `factor` (dα/dp) is dimensionless; give a plain number, got $factor."))
    allunique(objectid(first(x)) for x in ns) || throw(ArgumentError("ParameterSeed: a node is listed more than once."))
    allunique(objectid(first(x)) for x in fs) || throw(ArgumentError("ParameterSeed: a frame element is listed more than once."))
    allunique(objectid(first(x)) for x in ss) || throw(ArgumentError("ParameterSeed: a shell element is listed more than once."))
    seed = ParameterSeed(ns, fs, ss, Float64(factor))
    all(isfinite, (seed.factor, (v for x in ns for v in x[2])..., (v for x in fs for v in x[2])...,
                   (v for x in ss for v in x[2])...)) ||
        throw(ArgumentError("ParameterSeed: seeds must be finite."))
    return seed
end

"""One seed component in SI: `x` must be a Quantity with the dimension of `unit`."""
function _seed_si(x, unit, to_si, what, key)
    x isa Unitful.Quantity || throw(ArgumentError(
        "ParameterSeed: the $what seed :$key must be a Unitful quantity with the dimension " *
        "of $unit (e.g. 1.0$unit); got the plain number $x."))
    dimension(x) == dimension(unit) || throw(ArgumentError(
        "ParameterSeed: the $what seed :$key must have the dimension of $unit; got $x."))
    return Float64(to_si(x))
end

function _named_seed(nt::NamedTuple, keys_ok::NTuple{N, Symbol}, units, to_si, what) where {N}
    for k in keys(nt)
        k in keys_ok || throw(ArgumentError(
            "ParameterSeed: unknown $what seed key :$k; allowed keys are $(keys_ok)."))
    end
    return ntuple(i -> haskey(nt, keys_ok[i]) ?
        _seed_si(nt[keys_ok[i]], units[i], to_si[i], what, keys_ok[i]) : 0.0, N)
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
# Seed lookup and per-call context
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

_elem_nodes(el::ShellElement) = el.nodes
_elem_nodes(el::AbstractElement) = (el.nodeStart, el.nodeEnd)

"""
Built once per call: object → position maps (seed targets are validated against them)
and node → element adjacency, so the work per seed is proportional to the elements it
touches, not to the model.
"""
struct _SensContext
    node_pos::IdDict{Node, Int}
    elems::Vector{AbstractElement}
    elem_pos::IdDict{AbstractElement, Int}
    adj::Vector{Vector{Int}}            # node position → positions in `elems`
end

function _SensContext(nodes, elems::Vector{AbstractElement})
    node_pos = IdDict{Node, Int}()
    for (i, n) in enumerate(nodes)
        node_pos[n] = i
    end
    elem_pos = IdDict{AbstractElement, Int}()
    adj = [Int[] for _ in eachindex(nodes)]
    for (k, el) in enumerate(elems)
        elem_pos[el] = k
        for n in _elem_nodes(el)
            i = get(node_pos, n, 0)
            i == 0 && throw(ArgumentError(
                "sensitivity: element (id :$(el.id)) has a node that is not in the node list."))
            push!(adj[i], k)
        end
    end
    return _SensContext(node_pos, elems, elem_pos, adj)
end

"""Throw unless every object the seed names is in `ctx`, then return the elements it
touches (adjacent to a moved node, or seeded directly), each once."""
function _touched_elements(ctx::_SensContext, s::ParameterSeed, where_)
    for (n, _) in s.nodes
        haskey(ctx.node_pos, n) || throw(ArgumentError(
            "ParameterSeed: a seeded node at $(_fmt_xyz(n)) is not a node of the $where_."))
    end
    for (e, _) in s.frames
        haskey(ctx.elem_pos, e) || throw(ArgumentError(
            "ParameterSeed: a seeded frame element (id :$(e.id)) is not in the $where_."))
    end
    for (e, _) in s.shells
        haskey(ctx.elem_pos, e) || throw(ArgumentError(
            "ParameterSeed: a seeded shell element (id :$(e.id)) is not in the $where_."))
    end
    ks = Int[]
    for (n, dx) in s.nodes
        dx == _ZERO3 || append!(ks, ctx.adj[ctx.node_pos[n]])
    end
    for (e, _) in s.frames
        push!(ks, ctx.elem_pos[e])
    end
    for (e, _) in s.shells
        push!(ks, ctx.elem_pos[e])
    end
    return unique!(sort!(ks))
end

"""Relative tolerance for the stored-vs-recomputed element stiffness check. ENGINEERING
JUDGMENT: the generic kernel and the Float64 workspace path differ only by round-off
(~1e-15 relative); a larger gap means the element changed after it was processed."""
const _SENS_PRIMAL_RTOL = 1e-10

"""Check one seeded (touched) element: its stored stiffness must match a fresh
evaluation from its current geometry and properties. Only elements a seed touches are
checked; this is not a whole-model staleness check."""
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

"""(dK_e/dp)·u_e of a frame element (12-vector) for a seed that touches it."""
function _dK_u_element(el::Element, idx::_SeedIndex, u::AbstractVector{Float64})
    dxs = _seed_of(idx, el.nodeStart); dxe = _seed_of(idx, el.nodeEnd)
    dpr = get(idx.frames, el, ntuple(_ -> 0.0, 8))
    props = _frame_section_props(el)
    for k in 1:8
        (dpr[k] != 0 && !isfinite(props[k])) && throw(ArgumentError(
            "sensitivity: frame element (id :$(el.id)) seeds :$(_FRAME_SEED_KEYS[k]), " *
            "which is infinite (Bernoulli–Euler); it has no derivative."))
    end
    # Shear deformation is used only when both Ay and Az are finite (`natural_stiffness!`):
    # with either infinite the element is Bernoulli–Euler and K does not depend on Ay, Az.
    ((dpr[7] != 0 || dpr[8] != 0) && !(isfinite(props[7]) && isfinite(props[8]))) &&
        throw(ArgumentError(
            "sensitivity: frame element (id :$(el.id)) seeds a shear area while Ay or Az is " *
            "infinite, so the element is Bernoulli–Euler and ignores both shear areas; the " *
            "derivative would be a silent zero."))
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

"""(dK_e/dp)·u_e of a ShellTri3 (18-vector) for a seed that touches it."""
function _dK_u_element(el::ShellTri3, idx::_SeedIndex, u::AbstractVector{Float64})
    dX = map(n -> _seed_of(idx, n), el.nodes)
    ds = get(idx.shells, el, (0.0, 0.0))
    X = [_tangent_number(to_meters(el.nodes[a].position[c]), dX[a][c]) for a in 1:3, c in 1:3]
    Kd = _shell_K_global(el, X, _tangent_number(el.thickness, ds[1]), _tangent_number(el.E, ds[2]))
    _check_primal_K(Kd, el.K, "shell element (id :$(el.id))")
    return _tangent_part.(Kd * u[el.globalID])
end

"""Element types without a generic kernel: touching one is an error."""
_dK_u_element(el::AbstractElement, ::_SeedIndex, ::AbstractVector{Float64}) = throw(ArgumentError(
    "sensitivity: the parameter moves a node of a $(typeof(el)) (id :$(el.id)); " *
    "derivatives are implemented for Element and ShellTri3 only."))

_sens_elements(m::Model) = AbstractElement[m.frame_elements; m.shell_elements]
_sens_elements(m::ShellModel) = AbstractElement[m.elements...]

"""
Calls `f(globalID, (dK_e/dp)·u_e)` for each element seed `s` touches; together these
are Σ_e L_eᵀ (dK_e/dp) u_e.
"""
function _foreach_dK_u(f, ctx::_SensContext, s::ParameterSeed, u::Vector{Float64})
    s.factor == 0 || throw(ArgumentError(
        "ParameterSeed: `factor` (the floor membrane factor α) applies to " *
        "condense_floor_tangent only; it is not a model parameter."))
    ks = _touched_elements(ctx, s, "model")
    idx = _SeedIndex(s)
    for k in ks
        el = ctx.elems[k]
        f(el.globalID, _dK_u_element(el, idx, u))
    end
    return nothing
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

"""The factorization held by a solved model, its solution `model.u`, and the context."""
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
    length(model.u) == model.nDOFs || throw(ArgumentError(
        "sensitivity: model.u has no solution for the current DOFs; call solve!(model) first."))
    _check_sensitivity_loads(model)
    return fact, model.u, _SensContext(model.nodes, _sens_elements(model))
end

"""
    displacement_tangent(model, seeds::AbstractVector{ParameterSeed}) -> Matrix{Float64}

Tangent-mode sensitivities du/dp of a solved `Model` or `ShellModel`: column j is
du/dp_j over all `nDOFs` (zero on fixed DOFs), from

    K du/dp_j = dF/dp_j − (dK/dp_j) u,     dF/dp_j = 0 (fixed nodal loads).

The result is the derivative of the last-solved state: u is `model.u` and K is the
factorization `solve!` left in the model (one multi-RHS back-substitution; no new
factorisation). Each element a seed touches is checked against its current geometry
and properties; no other element is checked, so after any change to the model,
re-process and re-solve before calling this. Requires `using ForwardDiff`. Throws for
loads other than `NodeForce`/`NodeMoment`, for seeds that name objects not in the
model, for seeds on unsupported elements, and if a seeded element's stored stiffness
does not match its current geometry and properties.
"""
function displacement_tangent(model::Union{Model, ShellModel}, seeds::AbstractVector{ParameterSeed})
    fact, u, ctx = _sensitivity_state(model)
    rhs = zeros(model.nDOFs, length(seeds))
    for (j, s) in enumerate(seeds)
        _foreach_dK_u(ctx, s, u) do gid, v
            @views rhs[gid, j] .-= v                  # dF/dp − (dK/dp) u with dF/dp = 0
        end
    end
    free = model.freeDOFs
    du = zeros(model.nDOFs, length(seeds))
    du[free, :] = fact \ rhs[free, :]
    return du
end

"""
    displacement_adjoint(model, dJdu::AbstractVector, seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}

Adjoint-mode sensitivities of a scalar output J(u) of a solved `Model` or `ShellModel`:
entry j is the part of dJ/dp_j that flows through u,

    K λ = ∂J/∂u,      dJ/dp_j = λᵀ (dF/dp_j − (dK/dp_j) u),     dF/dp_j = 0,

with one back-substitution for λ on the model's factor (K is symmetric), and
λᵀ (dK/dp_j) u accumulated element by element, Σ_e λ_eᵀ (dK_e/dp_j) u_e, over the
elements seed j touches. `dJdu` is ∂J/∂u over all `nDOFs`; its fixed-DOF entries do not
matter (u is fixed there). An explicit dependence of J on p (∂J/∂p) is not included:
add it. Same state, requirements and errors as [`displacement_tangent`](@ref).
"""
function displacement_adjoint(model::Union{Model, ShellModel}, dJdu::AbstractVector{<:Real},
                              seeds::AbstractVector{ParameterSeed})
    length(dJdu) == model.nDOFs || throw(DimensionMismatch(
        "displacement_adjoint: dJdu has length $(length(dJdu)); the model has $(model.nDOFs) DOFs."))
    fact, u, ctx = _sensitivity_state(model)
    free = model.freeDOFs
    λ = zeros(model.nDOFs)                            # zero on fixed DOFs
    λ[free] = fact \ Vector{Float64}(dJdu[free])
    out = zeros(length(seeds))
    for (j, s) in enumerate(seeds)
        acc = Ref(0.0)
        _foreach_dK_u(ctx, s, u) do gid, v
            acc[] -= dot(view(λ, gid), v)
        end
        out[j] = acc[]
    end
    return out
end

# -----------------------------------------------------------------------------
# condense_floor (plan §2.2)
# -----------------------------------------------------------------------------

"""
    condense_floor_tangent(fc::FloorCondensation, elements, seeds::AbstractVector{ParameterSeed})
        -> Vector{Matrix{Float64}}

dS/dp_j of a floor condensation `fc`, from `condense_floor(elements, retained; factor = α)`
or `scaled_floor_stiffness(elements, retained, α)`. With W = K_ii⁻¹ K_ib and K_ii
symmetric,

    dS/dp = dK_bb − dK_ibᵀ W − Wᵀ dK_ib + Wᵀ dK_ii W  =  Zᵀ dK Z,    Z = [I; −W]

(differentiate S = K_bb − K_ibᵀ K_ii⁻¹ K_ib, using d(K_ii⁻¹) = −K_ii⁻¹ dK_ii K_ii⁻¹).
W comes from the factor `fc.F` held by `fc` (|b| back-substitutions, no new
factorisation); dK is assembled from dual evaluations of `_floor_element_K!` over the
elements each seed touches, and only the rows of Z at their DOFs enter the product.

Seeds: floor node coordinates (horizontal floors only, and in-plane: dz = 0),
`ShellTri3` thickness and E, and `factor` (dα/dp). K is linear in α, so S is
homogeneous of degree one in α and dS/dα = S(1); a condensation held at factor α_F
and scaled to α (`scaled_floor_stiffness`, decoupled floors only) has
S = (α/α_F)·S(α_F), and its derivative is that ratio times the derivative at α_F.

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
    rel = coords .- coords[:, 1]       # the floor kernel uses coordinate differences only
    αF = fc.F_factor
    r = fc.factor / αF                 # S(fc) = r·S(α_F); r ≠ 1 only from scaled_floor_stiffness
    (r == 1 || fc.decoupled) || throw(ArgumentError(
        "condense_floor_tangent: a scaled condensation of a coupled floor is not valid."))
    e1, e2 = fc.e1, fc.e2
    bd, id = fc.bdofs, fc.idofs
    nb = length(bd)
    n = 2 * length(nodes)

    # Z = [I; −W] over all floor DOFs, W = K_ii⁻¹ K_ib from the held factor.
    Z = zeros(n, nb)
    for (p, g) in enumerate(bd)
        Z[g, p] = 1.0
    end
    isempty(id) || (Z[id, :] .= .-(fc.F \ Matrix(fc.K_ib)))

    # S at α_F from the elements now, checked against fc (whole floor, once per call).
    As = Matrix{Float64}[_floor_AB(el)[1] for el in elements]
    K = _assemble_floor_membrane(rel, conn, As, αF, e1, e2)
    S_now = transpose(Z) * (K * Z)
    S_now .= 0.5 .* (S_now .+ transpose(S_now))
    norm(r .* S_now .- fc.S) <= _SENS_PRIMAL_RTOL * norm(fc.S) || throw(ArgumentError(
        "condense_floor_tangent: `fc` is not the condensation of `elements` at their current " *
        "coordinates, properties and factor (relative difference " *
        "$(norm(r .* S_now .- fc.S) / norm(fc.S))). Condense again."))
    S1 = S_now ./ αF                   # dS/dα

    ctx = _SensContext(nodes, AbstractElement[elements...])
    horizontal = fc.normal == (0.0, 0.0, 1.0)
    T = typeof(_tangent_number(0.0, 0.0))
    ws = _FloorElemWS(T)
    loc = zeros(Int, n)                # floor DOF → row in the touched block (0 = none)
    out = Vector{Matrix{Float64}}(undef, length(seeds))
    for (j, s) in enumerate(seeds)
        isempty(s.frames) || throw(ArgumentError("condense_floor_tangent: frame seeds do not apply to a floor."))
        ks = _touched_elements(ctx, s, "floor")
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
        # Touched DOFs and the dense block of dK on them, at α_F (α held fixed here).
        dofs = Int[]
        for k in ks, a in conn[k], sa in 1:2
            g = 2a - 2 + sa
            loc[g] == 0 || continue
            push!(dofs, g); loc[g] = length(dofs)
        end
        dKt = zeros(length(dofs), length(dofs))
        for k in ks
            el = elements[k]
            el isa ShellTri3 || throw(ArgumentError(
                "condense_floor_tangent: element $k is a $(typeof(el)); derivatives are " *
                "implemented for ShellTri3 floors only."))
            tri = conn[k]
            dX = ntuple(a -> _seed_of(idx, nodes[tri[a]]), 3)
            dsh = get(idx.shells, el, (0.0, 0.0))
            rel_e = [_tangent_number(rel[c, tri[a]], dX[a][c]) for c in 1:3, a in 1:3]
            A = _shell_membrane_A(_tangent_number(el.thickness, dsh[1]),
                                  _tangent_number(el.E, dsh[2]), el.ν)
            Kf = _floor_element_K!(ws, rel_e, (1, 2, 3), A, αF, e1, e2)
            @inbounds for b in 1:3, sb in 1:2, a in 1:3, sa in 1:2
                dKt[loc[2tri[a] - 2 + sa], loc[2tri[b] - 2 + sb]] +=
                    _tangent_part(Kf[2a - 2 + sa, 2b - 2 + sb])
            end
        end
        Zt = Z[dofs, :]
        dS = transpose(Zt) * (dKt * Zt)
        dS .*= r
        s.factor == 0 || (dS .+= s.factor .* S1)
        @inbounds for c in axes(dS, 2), q in 1:(c - 1)       # symmetric analytically
            v = 0.5 * (dS[q, c] + dS[c, q]); dS[q, c] = v; dS[c, q] = v
        end
        out[j] = dS
        loc[dofs] .= 0
    end
    return out
end
