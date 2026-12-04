# =============================================================================
# Global equilibrium check (Register A-11)
# =============================================================================

"""
    EquilibriumError(model_type, force_residual, moment_residual, force_scale,
                     moment_scale, rtol)

Thrown by [`check_equilibrium`](@ref) when the support reactions and the applied loads
of a solved model do not balance to the stated tolerance. Residuals are about the global
origin, in N and N·m; `force_scale` (N) and `moment_scale` (N·m) are the gross load
measures the relative tolerance `rtol` multiplies (see `check_equilibrium`).
"""
struct EquilibriumError <: Exception
    model_type::Symbol
    force_residual::NTuple{3, Float64}
    moment_residual::NTuple{3, Float64}
    force_scale::Float64
    moment_scale::Float64
    rtol::Float64
end

function Base.showerror(io::IO, e::EquilibriumError)
    nf = _norm3(e.force_residual)
    nm = _norm3(e.moment_residual)
    print(io, "EquilibriumError: the reactions and applied loads of the solved ",
          e.model_type, " do not balance. ",
          "Force residual ", e.force_residual, " N (|R| = ", nf, " N, limit ",
          e.rtol * e.force_scale, " N = ", e.rtol, " × force scale ", e.force_scale, " N); ",
          "moment residual about the origin ", e.moment_residual, " N·m (|R| = ", nm,
          " N·m, limit ", e.rtol * e.moment_scale, " N·m = ", e.rtol, " × moment scale ",
          e.moment_scale, " N·m).")
end

# Accumulator: net force and moment about the origin, and the gross sums of the terms:
# Fg = Σ‖f‖ (N), Cg = Σ‖couple‖ (N·m), Rg = Σ ρ‖f‖ (N·m, ρ the lever arm from the origin).
mutable struct _EqSum
    F::NTuple{3, Float64}
    M::NTuple{3, Float64}
    Fg::Float64
    Cg::Float64
    Rg::Float64
end
_EqSum() = _EqSum((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0, 0.0)

# 3-vector helpers on tuples; `_cross3`, `_dot3` (floor_condensation.jl) and `_sub3`
# (shell_loads/boundary.jl) are the existing ones.
@inline _norm3(a) = sqrt(_dot3(a, a))
@inline _add3(a, b) = (a[1] + b[1], a[2] + b[2], a[3] + b[3])
@inline _scale3(s, a) = (s * a[1], s * a[2], s * a[3])

"""
Add a force `f` (N) and a moment `m` (N·m, about the origin, including the moment of `f`)
to the sums. `ρ` (m) is the largest distance from the origin of the points `f` acts at;
`c` (N·m) is the norm of the term's couple, if any.
"""
@inline function _eq_add!(acc::_EqSum, f, m, ρ::Float64, c::Float64)
    acc.F = _add3(acc.F, f)
    acc.M = _add3(acc.M, m)
    nf = _norm3(f)
    acc.Fg += nf
    acc.Cg += c
    acc.Rg += ρ * nf
    return acc
end

"""A force `f` (N) acting at point `p` (m), plus a couple `c` (N·m)."""
@inline _eq_point!(acc::_EqSum, p, f, c = (0.0, 0.0, 0.0)) =
    _eq_add!(acc, f, _add3(_cross3(p, f), c), _norm3(p), _norm3(c))

# -----------------------------------------------------------------------------
# Applied loads: resultants from each load's own definition (never from P or Pf)
# -----------------------------------------------------------------------------

_eq_load!(acc::_EqSum, load::AbstractLoad) = throw(ArgumentError(
    "check_equilibrium: load type $(nameof(typeof(load))) (id :$(load.id)) has no " *
    "resultant definition; the check cannot be made exactly."))

function _eq_load!(acc::_EqSum, load::NodeForce)
    f = (load.value[1], load.value[2], load.value[3])
    _eq_point!(acc, load.node.position, f)
end

function _eq_load!(acc::_EqSum, load::NodeMoment)
    _eq_point!(acc, load.node.position, (0.0, 0.0, 0.0),
               (load.value[1], load.value[2], load.value[3]))
end

"""The end points (m) of the member an element load acts on, from its node positions."""
function _eq_member_ends(load::ElementLoad)
    el = load.element
    el isa Element || throw(ArgumentError(
        "check_equilibrium: $(nameof(typeof(load))) :$(load.id) acts on a " *
        "$(nameof(typeof(el))); only loads on a processed `Element` have a defined line " *
        "of action."))
    has_eccentricity(el) && throw(ArgumentError(
        "check_equilibrium: $(nameof(typeof(load))) :$(load.id) acts on eccentric element " *
        ":$(el.id) (elementID $(el.elementID), eccentricity $(el.eccentricity) m). Whether " *
        "the load acts on the node-to-node line or on the offset member axis is not " *
        "defined, so its moment cannot be checked exactly."))
    return el.nodeStart.position, el.nodeEnd.position
end

"""
A distributed load of total `Ftot` (N, a 3-vector) whose first moment along the member is
`Fs` (N, ∫ s dF with s ∈ [0, 1] from the start node): moment about the origin
x0 × Ftot + (x1 − x0) × Fs.
"""
function _eq_member!(acc::_EqSum, x0, x1, Ftot, Fs)
    m = _add3(_cross3(x0, Ftot), _cross3(_sub3(x1, x0), Fs))
    _eq_add!(acc, Ftot, m, max(_norm3(x0), _norm3(x1)), 0.0)
end

function _eq_load!(acc::_EqSum, load::LineLoad)
    x0, x1 = _eq_member_ends(load)
    L = _norm3(_sub3(x1, x0))
    Ftot = _scale3(L, (load.value[1], load.value[2], load.value[3]))
    _eq_member!(acc, x0, x1, Ftot, _scale3(0.5, Ftot))     # uniform: ∫ s ds = 1/2
end

function _eq_load!(acc::_EqSum, load::GravityLoad)
    x0, x1 = _eq_member_ends(load)
    L = _norm3(_sub3(x1, x0))
    s = load.element.section
    Ftot = (0.0, 0.0, -s.ρ * s.A * load.factor * L)         # w = ρ A g along global −Z
    _eq_member!(acc, x0, x1, Ftot, _scale3(0.5, Ftot))
end

function _eq_load!(acc::_EqSum, load::PointLoad)
    x0, x1 = _eq_member_ends(load)
    p = _add3(x0, _scale3(load.position, _sub3(x1, x0)))
    _eq_point!(acc, p, (load.value[1], load.value[2], load.value[3]))
end

function _eq_load!(acc::_EqSum, load::TributaryLoad)
    x0, x1 = _eq_member_ends(load)
    L = _norm3(_sub3(x1, x0))
    s, w, p = load.positions, load.widths, load.pressure
    # Exact integrals of the piecewise-linear intensity q(s) = w(s)·p over s ∈ [0, 1]:
    # ∫ q ds and ∫ s q ds, segment by segment.
    I0 = 0.0
    I1 = 0.0
    @inbounds for i in 1:(length(s) - 1)
        sa, sb = s[i], s[i + 1]
        qa, qb = w[i] * p, w[i + 1] * p
        h = sb - sa
        I0 += h * (qa + qb) / 2
        I1 += h * (qa * (2sa + sb) + qb * (sa + 2sb)) / 6
    end
    d = load.direction
    _eq_member!(acc, x0, x1, _scale3(L * I0, d), _scale3(L * I1, d))
end

function _eq_load!(acc::_EqSum, load::AreaLoad)
    load.distribute_to === :nodes || throw(ArgumentError(
        "check_equilibrium: AreaLoad :$(load.id) is distributed to frame elements " *
        "(tributary split). Whether its applied resultant is the pressure on the shells " *
        "or the tributary member loads is not yet decided (open question, Register A-11), " *
        "so the check refuses it."))
    d = load.direction
    for sh in load.shells
        _eq_shell_pressure!(acc, sh, load.pressure, d)
    end
    return acc
end

"""
Uniform pressure `p` (Pa) in direction `d` over one triangular shell: force p·A·d at
the triangle's centroid, with the true area A from the current node positions.
"""
function _eq_shell_pressure!(acc::_EqSum, sh::ShellElement, p::Float64, d)
    nodes = sh.nodes
    length(nodes) == 3 || throw(ArgumentError(
        "check_equilibrium: AreaLoad on a $(length(nodes))-node shell; only triangles " *
        "have a resultant defined here."))
    a, b, c = nodes[1].position, nodes[2].position, nodes[3].position
    A = 0.5 * _norm3(_cross3(_sub3(b, a), _sub3(c, a)))
    centroid = _scale3(1 / 3, _add3(_add3(a, b), c))
    _eq_point!(acc, centroid, _scale3(p * A, d))
end

# -----------------------------------------------------------------------------
# Reactions: supports (model.reactions) and grounded springs (−k u)
# -----------------------------------------------------------------------------

function _eq_reactions!(acc::_EqSum, model::Union{FrameModel, ShellModel, Model})
    r = model.reactions
    for node in model.nodes
        g = node.globalID
        _eq_point!(acc, node.position, (r[g[1]], r[g[2]], r[g[3]]),
                   (r[g[4]], r[g[5]], r[g[6]]))
    end
    return acc
end

function _eq_reactions!(acc::_EqSum, model::TrussModel)
    r = model.reactions
    for node in model.nodes
        g = node.globalID
        _eq_point!(acc, node.position, (r[g[1]], r[g[2]], r[g[3]]))
    end
    return acc
end

_eq_springs!(acc::_EqSum, ::Union{ShellModel, TrussModel}) = acc
function _eq_springs!(acc::_EqSum, model::Union{FrameModel, Model})
    u = model.u
    for sp in model.springs
        g = sp.node.globalID
        k = sp.stiffness
        _eq_point!(acc, sp.node.position,
                   (-k[1] * u[g[1]], -k[2] * u[g[2]], -k[3] * u[g[3]]),
                   (-k[4] * u[g[4]], -k[5] * u[g[5]], -k[6] * u[g[6]]))
    end
    return acc
end

"""The diagonal (m) of the bounding box of the model's nodes."""
function _eq_model_size(model::AbstractModel)
    lo = (Inf, Inf, Inf)
    hi = (-Inf, -Inf, -Inf)
    for node in model.nodes
        p = node.position
        lo = (min(lo[1], p[1]), min(lo[2], p[2]), min(lo[3], p[3]))
        hi = (max(hi[1], p[1]), max(hi[2], p[2]), max(hi[3], p[3]))
    end
    return _norm3(_sub3(hi, lo))
end

"""
    check_equilibrium(model; rtol = 1e-8) -> NamedTuple

Check global static equilibrium of a solved linear static `model`: Σ reactions + Σ
applied loads = 0, as three forces and three moments about the global origin. Returns
`(force_residual, moment_residual, force_scale, moment_scale, rtol)` (N, N·m) when it
holds; throws [`EquilibriumError`](@ref) when it does not. It is not called by `solve!`.

# What is summed
- **Applied loads**, each from its own definition and the current node positions, never
  from the assembled `P` or `Pf` (so an assembly defect cannot cancel):
  `NodeForce` at its node; `NodeMoment` as a couple; `PointLoad` at
  `position × (x_end − x_start)` from the start node; `LineLoad` (w·L at the member
  midpoint); `GravityLoad` (ρ·A·g·L along −Z at the midpoint); `TributaryLoad` (the
  exact integrals ∫q ds and ∫s q ds of its piecewise-linear intensity widths × pressure,
  along `direction`); `AreaLoad` with `distribute_to = :nodes` (pressure × true triangle
  area from the node positions, along `direction`, at each triangle's centroid). Member
  geometry is the node-to-node line.
- **Support reactions**: `model.reactions` at every node, forces at the node position
  and the rotational entries as couples (6-DOF nodes). They are what the last solve
  wrote (`solve!` with the default post-processing); reactions and `u` from an older
  solve than the current loads do not balance them and fail the check.
- **Grounded springs** (`FrameModel`, `Model`): each spring is a support, its reaction
  on the structure is −k ⊙ u at its node (forces at the node position, rotational terms
  as couples), from `spring.stiffness` and `model.u`. A spring on a fixed DOF adds zero
  (u = 0 there; the fixed DOF's reaction already carries the load).
- **Rigid links** are internal constraints: their forces are self-equilibrated and are
  not summed. A link is not stored on the model, so a link force that does not reach
  the reactions shows up as a residual.

Refused with an `ArgumentError` (never skipped): an unprocessed model; any load type
not listed above; an `AreaLoad` distributed to frame elements (open question, Register
A-11); an element load on an eccentric element or on anything but an `Element`.

The check is for a linear static solution: after a P-Δ solve the moments do not
balance in the undeformed geometry, and the check does not apply.

# Tolerance
‖ΣF‖ ≤ rtol · W and ‖ΣM‖ ≤ rtol · (R + C), over every applied and reaction term:
F = Σ‖fᵢ‖ (N), C = Σ‖cᵢ‖ for the couples (N·m), R = Σ ρᵢ‖fᵢ‖ with ρᵢ the largest distance
from the origin of the points force i acts at (N·m), ℓ the diagonal of the bounding box
of the nodes (m), and W = F + C/ℓ (N), the gross load in force units. These bound the
rounding error of the sums; C/ℓ gives a model loaded by couples alone a force scale
(its reaction forces are couples divided by lever arms of order ℓ). `rtol = 1e-8`
allows the solve residual (≈ machine epsilon × an effective condition number) up to
10⁸ machine epsilons, while one wrong load among up to 10⁶ equal loads is a relative
residual of at least 10⁻⁶.
"""
function check_equilibrium(model::AbstractModel; rtol::Float64 = 1e-8)
    model.processed || throw(ArgumentError(
        "check_equilibrium: the $(nameof(typeof(model))) is not processed or solved."))
    ℓ = _eq_model_size(model)
    ℓ > 0 || throw(ArgumentError(
        "check_equilibrium: the $(nameof(typeof(model)))'s nodes all coincide; no length scale."))
    acc = _EqSum()
    for load in model.loads
        _eq_load!(acc, load)
    end
    _eq_reactions!(acc, model)
    _eq_springs!(acc, model)
    fscale = acc.Fg + acc.Cg / ℓ
    mscale = acc.Rg + acc.Cg
    ok = _norm3(acc.F) <= rtol * fscale && _norm3(acc.M) <= rtol * mscale
    ok || throw(EquilibriumError(nameof(typeof(model)), acc.F, acc.M, fscale, mscale, rtol))
    return (force_residual = acc.F, moment_residual = acc.M, force_scale = fscale,
            moment_scale = mscale, rtol = rtol)
end
