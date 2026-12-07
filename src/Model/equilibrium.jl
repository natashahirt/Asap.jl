# =============================================================================
# Global equilibrium check (Register A-11)
# =============================================================================

"""
    EquilibriumError(balance, model_type, about, force_residual, moment_residual,
                     force_scale, moment_scale, rtol)

Thrown by [`check_equilibrium`](@ref) when a balance does not hold to the stated
tolerance. `balance` is `:global` (support and spring reactions against the applied
loads) or `:tributary_split` (the member loads of a beam-distributed `AreaLoad` against
its pressure × true area). Moments are about the point `about` (m), the centre of the
bounding box of the model's nodes. Residuals are in N and N·m; `force_scale` (N) and
`moment_scale` (N·m) are the measures the relative tolerance `rtol` multiplies.
"""
struct EquilibriumError <: Exception
    balance::Symbol
    model_type::Symbol
    about::NTuple{3, Float64}
    force_residual::NTuple{3, Float64}
    moment_residual::NTuple{3, Float64}
    force_scale::Float64
    moment_scale::Float64
    rtol::Float64
end

function Base.showerror(io::IO, e::EquilibriumError)
    what = e.balance === :global ?
        "the reactions and applied loads of the solved $(e.model_type) do not balance" :
        "in the solved $(e.model_type), the member loads of a beam-distributed AreaLoad's " *
        "tributary split do not match its pressure × true area"
    print(io, "EquilibriumError: ", what, ". ",
          "Force residual ", e.force_residual, " N (|R| = ", _norm3(e.force_residual),
          " N, limit ", e.rtol * e.force_scale, " N = ", e.rtol, " × force scale ",
          e.force_scale, " N); moment residual about ", e.about, " m ", e.moment_residual,
          " N·m (|R| = ", _norm3(e.moment_residual), " N·m, limit ", e.rtol * e.moment_scale,
          " N·m = ", e.rtol, " × moment scale ", e.moment_scale, " N·m).")
end

# Accumulator: net force, net moment about the reference point `o`, and the gross sums of
# the terms: Fg = Σ‖f‖ (N), Cg = Σ‖couple‖ (N·m), Rg = Σ ρ‖f‖ (N·m, ρ the lever arm
# from `o`). `rtol` is carried for the tributary-split balance.
mutable struct _EqSum
    o::NTuple{3, Float64}
    rtol::Float64
    F::NTuple{3, Float64}
    M::NTuple{3, Float64}
    Fg::Float64
    Cg::Float64
    Rg::Float64
end
_EqSum(o, rtol) = _EqSum(o, rtol, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0, 0.0)

# 3-vector helpers on tuples; `_cross3`, `_dot3` (floor_condensation.jl) and `_sub3`
# (shell_loads/boundary.jl) are the existing ones.
@inline _norm3(a) = sqrt(_dot3(a, a))
@inline _add3(a, b) = (a[1] + b[1], a[2] + b[2], a[3] + b[3])
@inline _scale3(s, a) = (s * a[1], s * a[2], s * a[3])

"""
Add a force `f` (N) and a moment `m` (N·m, about `acc.o`, including the moment of `f`)
to the sums. `ρ` (m) is the largest distance from `acc.o` of the points `f` acts at;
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

"""Add the sums of `b` (same reference point) to `acc`."""
function _eq_merge!(acc::_EqSum, b::_EqSum)
    acc.F = _add3(acc.F, b.F)
    acc.M = _add3(acc.M, b.M)
    acc.Fg += b.Fg
    acc.Cg += b.Cg
    acc.Rg += b.Rg
    return acc
end

"""A force `f` (N) acting at point `p` (m), plus a couple `c` (N·m)."""
@inline function _eq_point!(acc::_EqSum, p, f, c = (0.0, 0.0, 0.0))
    r = _sub3(p, acc.o)
    _eq_add!(acc, f, _add3(_cross3(r, f), c), _norm3(r), _norm3(c))
end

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
`Fs` (N, ∫ s dF with s ∈ [0, 1] from the start node): moment about `acc.o`
(x0 − o) × Ftot + (x1 − x0) × Fs.
"""
function _eq_member!(acc::_EqSum, x0, x1, Ftot, Fs)
    r0 = _sub3(x0, acc.o)
    m = _add3(_cross3(r0, Ftot), _cross3(_sub3(x1, x0), Fs))
    _eq_add!(acc, Ftot, m, max(_norm3(r0), _norm3(_sub3(x1, acc.o))), 0.0)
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
    # The distributed moment, a couple: ∫ m dx, exact for piecewise linear (trapezoids);
    # its gross scale Σ ∫ ‖m‖ is bounded by the trapezoids of ‖m‖.
    ms, sm = load.moments, load.moment_positions
    C = (0.0, 0.0, 0.0)
    Cg = 0.0
    @inbounds for i in 1:(length(sm) - 1)
        h = L * (sm[i + 1] - sm[i]) * p / 2
        C = _add3(C, _scale3(h, _add3(ms[i], ms[i + 1])))
        Cg += abs(h) * (_norm3(ms[i]) + _norm3(ms[i + 1]))
    end
    _eq_add!(acc, (0.0, 0.0, 0.0), C, 0.0, Cg)
end

function _eq_load!(acc::_EqSum, load::AreaLoad)
    load.distribute_to === :nodes && return _eq_pressure!(acc, load)
    # Distributed to frame elements: the applied loads are the member loads of the split
    # the model was assembled with (not rebuilt here).
    split = load._tributary_loads
    (split === nothing || !load._split_assembled) && throw(ArgumentError(
        "check_equilibrium: AreaLoad :$(load.id) (loadID $(load.loadID)) is distributed to " *
        "frame elements but has no assembled tributary split; process and solve the model."))
    _split_matches(load) || throw(ArgumentError(
        "check_equilibrium: AreaLoad :$(load.id) (loadID $(load.loadID)): its geometry " *
        "changed since its tributary split was assembled; re-process and solve the model."))
    members = _EqSum(acc.o, acc.rtol)
    for t in split
        _eq_load!(members, t)
    end
    # The split must carry pressure × true area: the same total force always, and the same
    # moment when no piece of a region was folded back from past an edge end. Folds happen
    # only at re-entrant corners (`_edge_slice_profile`), so the moment is compared when the
    # panel boundary is convex (interior beams cut a convex panel into convex pieces); on a
    # non-convex panel the fold moves the moment (Register A-41(e)) and only the force is
    # compared.
    pressure = _eq_pressure!(_EqSum(acc.o, acc.rtol), load)
    convex = is_convex_polygon(_get_shell_panel_boundary(load.shells;
                                                         plane = _slab_plane(load.shells)))
    dF = _sub3(members.F, pressure.F)
    dM = convex ? _sub3(members.M, pressure.M) : (0.0, 0.0, 0.0)
    (_norm3(dF) <= acc.rtol * pressure.Fg && _norm3(dM) <= acc.rtol * pressure.Rg) ||
        throw(EquilibriumError(:tributary_split, :AreaLoad, acc.o, dF, dM, pressure.Fg,
                               pressure.Rg, acc.rtol))
    return _eq_merge!(acc, members)
end

"""The pressure × true area resultant of an `AreaLoad`, triangle by triangle."""
function _eq_pressure!(acc::_EqSum, load::AreaLoad)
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

"""
The centre (m) and the diagonal (m) of the bounding box of the model's nodes.
"""
function _eq_model_box(model::AbstractModel)
    lo = (Inf, Inf, Inf)
    hi = (-Inf, -Inf, -Inf)
    for node in model.nodes
        p = node.position
        lo = (min(lo[1], p[1]), min(lo[2], p[2]), min(lo[3], p[3]))
        hi = (max(hi[1], p[1]), max(hi[2], p[2]), max(hi[3], p[3]))
    end
    return _scale3(0.5, _add3(lo, hi)), _norm3(_sub3(hi, lo))
end

"""
    check_equilibrium(model; rtol = 1e-8) -> NamedTuple

Check global static equilibrium of a model after a linear static solve: Σ reactions +
Σ applied loads = 0, as three forces and three moments about `about`, the centre of the
bounding box of the model's nodes. Returns `(about, force_residual, moment_residual,
force_scale, moment_scale, rtol)` (m, N, N·m) when it holds; throws
[`EquilibriumError`](@ref) when it does not. It is not called by `solve!`.

# What is summed
- **Applied loads**, each from its own definition and the current node positions, never
  from the assembled `P` or `Pf` (so an assembly defect cannot cancel):
  `NodeForce` at its node; `NodeMoment` as a couple; `PointLoad` at
  `position × (x_end − x_start)` from the start node; `LineLoad` (w·L at the member
  midpoint); `GravityLoad` (ρ·A·g·L along −Z at the midpoint); `TributaryLoad` (the
  exact integrals ∫q ds and ∫s q ds of its piecewise-linear intensity widths × pressure,
  along `direction`, and its distributed moment ∫ moments × pressure as a couple); `AreaLoad` with `distribute_to = :nodes` (pressure × true triangle
  area from the node positions, along `direction`, at each triangle's centroid). Member
  geometry is the node-to-node line.
- **`AreaLoad` distributed to frame elements**: the member loads of the tributary split
  the model was assembled with, summed as `TributaryLoad`s. Separately, the split must
  match pressure × true area (`EquilibriumError` with `balance = :tributary_split`): in
  total force always, and in moment when the panel boundary is convex. On a non-convex
  panel the split folds regions that run past an edge end back onto the edge at
  re-entrant corners, which moves the moment (Register A-41(e)), so only the force is
  compared there.
- **Support reactions**: `model.reactions` at every node, forces at the node position
  and the rotational entries as couples (6-DOF nodes), as written by the last linear
  solve's post-processing. Reactions and `u` from a solve older than the current loads
  do not balance them and fail the check.
- **Grounded springs** (`FrameModel`, `Model`): each spring is a support, its reaction
  on the structure is −k ⊙ u at its node (forces at the node position, rotational terms
  as couples), from `spring.stiffness` and `model.u`. A spring on a fixed DOF adds zero
  (u = 0 there; the fixed DOF's reaction already carries the load).
- **Rigid links** are internal constraints: their forces are self-equilibrated and are
  not summed. A link is not stored on the model, so a link force that does not reach
  the reactions shows up as a residual.

Refused with an `ArgumentError` (never skipped): an unprocessed model; reactions not
written by a linear solve (`model._reactions_from`, set by `post_process!` and by the
P-Δ solve: after a P-Δ solve, or a solve with `postprocess` other than `:all` or
`:nodes`); any load type not listed above; a
beam-distributed `AreaLoad` without a current assembled split; an element load on an
eccentric element (Register A-41(d)) or on anything but an `Element`.

A P-Δ solve's reactions include the geometric-stiffness term K_G·u (Register A-41(f),
fixed by A-40): they balance the loads in the deformed configuration, up to the
linearisation of K_G (on the snapshot portal frame ΣF ≈ 1e-10 N and the moment residual
about the deformed positions ≈ 141 N·m, from 2533 N·m before A-40). This check sums
moments about the undeformed positions, which leaves out P·Δ, so it refuses them.

# What it cannot see
The check is necessary, not sufficient. A defect that is itself self-equilibrated is
invisible to it: a wrong fixed-end moment magnitude with mz1 = −mz2, a wrong split of a
member load between its ends that keeps the resultant and its line of action, a lumping
of a pressure to nodes that keeps the force and the centroid.

# Tolerance
‖ΣF‖ ≤ rtol · W and ‖ΣM‖ ≤ rtol · (R + C), over every applied and reaction term:
F = Σ‖fᵢ‖ (N), C = Σ‖cᵢ‖ for the couples (N·m), R = Σ ρᵢ‖fᵢ‖ with ρᵢ the largest distance
from `about` of the points force i acts at (N·m), ℓ the diagonal of the bounding box
(m), and W = F + C/ℓ (N). These bound the rounding error of the sums; C/ℓ gives a model
loaded by couples alone a force scale (its reaction forces are couples over lever arms
of order ℓ). Taking moments about the model's own centre keeps R independent of where
the model sits in the global frame. `rtol = 1e-8` allows the solve residual
(≈ machine epsilon × an effective condition number) up to 10⁸ machine epsilons. The
reactions roughly double the gross sums, so a relative defect δ in one of N equal loads
is caught only when δ > 2N · rtol (about δ > 2 % for N = 10⁶).
"""
function check_equilibrium(model::AbstractModel; rtol::Float64 = 1e-8)
    model.processed || throw(ArgumentError(
        "check_equilibrium: the $(nameof(typeof(model))) is not processed or solved."))
    kind = model._reactions_from
    kind === :pdelta && throw(ArgumentError(
        "check_equilibrium: the $(nameof(typeof(model)))'s reactions come from a P-Δ solve. " *
        "They include K_G·u (Register A-41(f), A-40) and balance the loads in the deformed " *
        "configuration, to the linearisation of K_G; this check takes moments about the " *
        "undeformed positions, so it applies to a linear static solve only."))
    kind === :linear || throw(ArgumentError(
        "check_equilibrium: the $(nameof(typeof(model)))'s reactions were not written by " *
        "its last solve (post-processing other than :all or :nodes, or not solved)."))
    o, ℓ = _eq_model_box(model)
    ℓ > 0 || throw(ArgumentError(
        "check_equilibrium: the $(nameof(typeof(model)))'s nodes all coincide; no length scale."))
    acc = _EqSum(o, rtol)
    for load in model.loads
        _eq_load!(acc, load)
    end
    _eq_reactions!(acc, model)
    _eq_springs!(acc, model)
    fscale = acc.Fg + acc.Cg / ℓ
    mscale = acc.Rg + acc.Cg
    ok = _norm3(acc.F) <= rtol * fscale && _norm3(acc.M) <= rtol * mscale
    ok || throw(EquilibriumError(:global, nameof(typeof(model)), o, acc.F, acc.M,
                                 fscale, mscale, rtol))
    return (about = o, force_residual = acc.F, moment_residual = acc.M,
            force_scale = fscale, moment_scale = mscale, rtol = rtol)
end
