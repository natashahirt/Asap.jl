#=
Sensitivities of linear statics by implicit differentiation
===========================================================

Linear statics on the free DOFs: K(p) u = F(p), K symmetric positive definite.
Differentiating with respect to a parameter p:

    K du/dp = dF/dp − (dK/dp) u

Tangent (forward) mode: one back-substitution per parameter with the factor the
caller holds (a `StiffnessFactor` from `factor_stiffness`, passed with the solution `u`;
A-8 piece 1c, docs/solve_plan.md §2.6),

    du/dp = K⁻¹ ( dF/dp − (dK/dp) u ).

Adjoint (reverse) mode, for a scalar output J(u) (K symmetric, same factor):

    K λ = ∂J/∂u,      dJ/dp = λᵀ ( dF/dp − (dK/dp) u )

No new factorisation and no global matrix of dual numbers: (dK/dp) u is assembled
element by element, Σ_e L_eᵀ (dK_e/dp) u_e, and dK_e/dp is one evaluation of the
element's generic stiffness kernel (`_frame_K_global`, `_shell_K_global`,
`_floor_element_K!`) with dual-number inputs (value + derivative seed). dF/dp is
assembled the same way, load by load, from the generic load kernels the production
assembly calls (`_q_local_udl`, `_q_local_point`, `_q_local_trib`, `_q_release`,
`_shell_frame` + `_shell_pressure_per_node`). The dual type comes from ForwardDiff
through the package extension `AsapForwardDiffExt`; without `using ForwardDiff` these
functions throw.

Scope (Asap/docs/derivatives_plan.md §2.4 pieces 2–4, and §3):
- parameters: node coordinates, frame section properties (E, G, A, Iz, Iy, J, Ay, Az)
  per element, ShellTri3 section stiffnesses (A, B, D, As) per element, load magnitudes, the profile of a
  `TributaryLoad` (its breakpoints, widths and moment profile; A-9 G5b), and (for
  `condense_floor_tangent` only) the membrane stiffness factor α;
- outputs: displacements (`displacement_tangent`, `displacement_adjoint`) and, for the
  basis path, demands (`demand_tangent` in `Analysis/recovery_map.jl`: member-force rows
  under every seed above, node moves included, A-9 G5a; reaction rows; not
  `:deflection` rows);
- loads: every Asap load type (see `_dF_load`), with the exceptions that throw an
  `ArgumentError` naming the load: a magnitude seed on a tributary load whose
  pressure is zero. A load listed more than once in `model.loads` counts once per
  listing, as in the assembly.

Reference: the implicit-function derivative of a linear system (e.g. Haftka &
Gürdal, "Elements of Structural Optimization", 3rd ed., §7.2, direct and adjoint
methods).
=#

const _FRAME_SEED_KEYS = (:E, :G, :A, :Iz, :Iy, :J, :Ay, :Az, :ρ)
const _SHELL_SEED_KEYS = (:A, :B, :D, :As, :m, :I, :S)
# SI unit of each seed key (seeds are plain numbers in these units).
const _FRAME_SEED_UNITS = ("Pa", "Pa", "m^2", "m^4", "m^4", "m^4", "m^2", "m^2", "kg/m^3")
const _SHELL_SEED_UNITS = ("N/m", "N", "N*m", "N/m", "kg/m^2", "kg", "kg/m")

"""d(section field)/dp of a `ShellTri3`'s [`ShellSection`](@ref): `A`, `B`, `D` (3×3),
`As` (2×2), `m`, `I`, `S`, SI units of the fields (see [`ParameterSeed`](@ref))."""
struct _ShellSeed
    A::SMatrix{3, 3, Float64, 9}
    B::SMatrix{3, 3, Float64, 9}
    D::SMatrix{3, 3, Float64, 9}
    As::SMatrix{2, 2, Float64, 4}
    m::Float64
    I::Float64
    S::Float64
end
const _ZERO_SHELL_SEED = _ShellSeed(zero(SMatrix{3, 3, Float64, 9}), zero(SMatrix{3, 3, Float64, 9}),
                                    zero(SMatrix{3, 3, Float64, 9}), zero(SMatrix{2, 2, Float64, 4}), 0.0, 0.0, 0.0)
_seed_values(s::_ShellSeed) = (s.A..., s.B..., s.D..., s.As..., s.m, s.I, s.S)

"""A shell seed: a NamedTuple with keys from `_SHELL_SEED_KEYS` (missing keys are zero);
matrices of the field's size, symmetric like the field, plain SI numbers."""
function _shell_seed(nt)
    nt isa NamedTuple || throw(ArgumentError(
        "ParameterSeed: a shell seed is a NamedTuple with keys from $(_SHELL_SEED_KEYS); got $(repr(nt))."))
    for k in keys(nt)
        k in _SHELL_SEED_KEYS || throw(ArgumentError(
            "ParameterSeed: unknown shell seed key :$k; allowed keys are $(_SHELL_SEED_KEYS)."))
    end
    function mat(k, n)
        haskey(nt, k) || return zero(SMatrix{n, n, Float64, n * n})
        M = nt[k]
        (M isa AbstractMatrix{<:Real} && size(M) == (n, n) && M == transpose(M)) || throw(ArgumentError(
            "ParameterSeed: shell seed :$k must be a symmetric $n×$n matrix of plain numbers (SI); got $(repr(M))."))
        return SMatrix{n, n, Float64, n * n}(M)
    end
    num(k, u) = haskey(nt, k) ? _si_number(nt[k], "ParameterSeed shell seed :$k", u) : 0.0
    return _ShellSeed(mat(:A, 3), mat(:B, 3), mat(:D, 3), mat(:As, 2), num(:m, "kg/m^2"), num(:I, "kg"),
                      num(:S, "kg/m"))
end

"""The section stiffnesses of `el` as dual numbers carrying its shell seed `ds`, in the
section's own axes: a NamedTuple with `A`, `B`, `D`, `As` and `need`, the orientation the
section or the seed needs (`_orientation_need` of each, or-ed), so an anisotropic seed on
an isotropic section is placed by the element's material axis too (`_element_section`)."""
function _dual_section(el::ShellTri3, ds::_ShellSeed)
    s = el.section
    na, ns = _orientation_need(s)
    sa, ss = _orientation_need(ds.A, ds.B, ds.D, ds.As)
    return (A = _tangent_number.(s.A, ds.A), B = _tangent_number.(s.B, ds.B),
            D = _tangent_number.(s.D, ds.D), As = _tangent_number.(s.As, ds.As),
            need = (na || sa, ns || ss))
end
const _SPRING_SEED_UNITS = ("N/m", "N/m", "N/m", "N*m", "N*m", "N*m")   # per rad for 4–6

"""The profile part of a `TributaryLoad` seed (see [`ParameterSeed`](@ref)): d/dp of its
breakpoints (normalised), widths (m), moment breakpoints (normalised) and moments (m²),
each of the load's own length (zeros where the seed gives none). Its pressure seed is
the load's `loads` entry."""
struct _TribProfileSeed
    positions::Vector{Float64}
    widths::Vector{Float64}
    moment_positions::Vector{Float64}
    moments::Vector{NTuple{3, Float64}}
end

"""
    ParameterSeed(; nodes = (), frames = (), shells = (), springs = (), loads = (), factor = 0.0)

One design parameter p, given as the derivative of the model inputs with respect to
p at the current design (a direction in input space). Each seed is d(input)/dp in the
input's own SI unit (m, m², m⁴, Pa, N, N·m, N/m, m/s²), so p is treated as
dimensionless and every returned derivative is per unit of p. (To differentiate with
respect to E in Pa, seed `E = 1.0`: the result is per Pa.) Seed components are plain
numbers in SI only: a `Unitful` quantity throws an `ArgumentError` (convert it at the
call site, naming the unit, e.g. `ustrip(u"Pa", 1u"GPa")`).

- `nodes`: `node => (dx, dy, dz)`, d(position)/dp, lengths (m). A node moved by several
  elements moves once: list it once.
- `frames`: `element => (; E = …, A = …)`, d(section property)/dp for that `Element`,
  keys from `(:E, :G, :A, :Iz, :Iy, :J, :Ay, :Az, :ρ)`: pressures for E and G, areas for
  A, Ay and Az, length⁴ for Iz, Iy and J, a density (kg/m³) for ρ. ρ enters the mass
  only (Asap makes no self-weight load), so it moves modal outputs and nothing static. Seeded per element (not per `Section`: `Section`
  is immutable, so equal sections are indistinguishable); a section group is a list of
  its elements. `G` is a separate property: seeding `E` does not move `G`.
- `shells`: `shell => (; A = …, B = …, D = …, As = …, m = …, I = …, S = …)` for `ShellTri3`
  elements: d(field)/dp of the element's [`ShellSection`](@ref), any subset of the keys
  (a missing key is zero): symmetric 3×3 matrices for `A` (N/m), `B` (N) and `D` (N·m),
  a symmetric 2×2 for `As` (N/m), and numbers for `m` (kg/m²), `I` (kg) and `S` (kg/m,
  the first mass moment), which enter the mass only (a superimposed dead load carried as added mass is the `m` seed, Q3).
  Seeded per element, like frames. For the thickness t of an isotropic section
  (A, As, m ∝ t; D, I ∝ t³) the seed for dt is `A = A/t·dt, D = 3D/t·dt, As = As/t·dt,
  m = m/t·dt, I = 3I/t·dt` (S = 0 stays 0); for its modulus E (A, D, As ∝ E at fixed ν),
  `A = A/E·dE, D = D/E·dE, As = As/E·dE`. The thickness `t` itself is not a seed key:
  no derivative path reads `section.t` (the element's K, resultant rows and mass read
  only A, B, D, As, m, I and S; `t` enters only `stress` = N/t and `volume`, which have no
  tangent). A derivative path that comes to read `t` (a stress demand, say) must add the
  key and its FD test, since dt would otherwise be silently zero. A slab self-weight is
  the caller's load: seed its `AreaLoad` pressure (−ρ·g·dt) alongside.
- `springs`: `spring => (dk₁, …, dk₆)` (or 3 translational components, as the `Spring`
  constructor), d(stiffness)/dp of a `Spring` per DOF: N/m for 1–3, N·m/rad for 4–6.
- `loads`: `load => d(magnitude)/dp`, in the dimension of the load's magnitude:
  `NodeForce`, `PointLoad`: a 3-vector of forces; `NodeMoment`: 3 moments; `LineLoad`:
  3 forces per length; `TributaryLoad`,
  `AreaLoad`: a pressure. Geometry-dependent loads also move with `nodes` seeds
  without being listed here. A `TributaryLoad` seed may instead be a
  NamedTuple with any of the keys `pressure` (Pa), `positions` (normalised), `widths`
  (m), `moment_positions` (normalised) and `moments` (m², one 3-vector per breakpoint):
  d/dp of its pressure and of its profile, each vector of the load's own length; a
  missing key is zero, and a scalar seed `dp` means `(; pressure = dp)`. Under a node
  seed the profile is otherwise held as given (normalised breakpoints, widths in m)
  while the member moves; a profile seed is how a split that moves with the geometry
  (`strip_split`) enters. A seed that opens or closes a segment of zero length (two
  breakpoints within 1e-12 of each other, normalised or in m, seeded apart) changes the
  profile's topology and throws.
- `factor`: dα/dp for the floor membrane factor α (dimensionless, a plain `Real`); used
  by [`condense_floor_tangent`](@ref) only.

Objects are matched by identity (`===`). Seeding an object that is not in the model or
floor passed later is an error, never a silent zero.
"""
struct ParameterSeed
    nodes::Vector{Tuple{Node, NTuple{3, Float64}}}
    frames::Vector{Tuple{Element, NTuple{9, Float64}}}
    _shells::Vector{Tuple{ShellTri3, _ShellSeed}}             # internal seed type: the keyword form is the input
    springs::Vector{Tuple{Spring, NTuple{6, Float64}}}
    loads::Vector{Tuple{AbstractLoad, NTuple{3, Float64}}}   # scalar magnitudes in slot 1
    _profiles::Vector{Tuple{TributaryLoad, _TribProfileSeed}} # profile part of a TributaryLoad seed (internal, 0067 U-b)
    factor::Float64
    # the keyword form is the only constructor: no positional one takes the internal types
    ParameterSeed(; nodes = (), frames = (), shells = (), springs = (), loads = (), factor = 0.0) =
        new(_seed_fields(nodes, frames, shells, springs, loads, factor)...)
end

# The fields of `ParameterSeed(; …)`, checked (its docstring).
function _seed_fields(nodes, frames, shells, springs, loads, factor)
    ns = Tuple{Node, NTuple{3, Float64}}[]
    for pr in nodes
        v = pr.second
        length(v) == 3 || throw(ArgumentError("ParameterSeed: a node seed needs 3 components (dx, dy, dz); got $(length(v))."))
        push!(ns, (pr.first, ntuple(c -> _si_number(v[c], "ParameterSeed node seed", "m"), 3)))
    end
    fs = Tuple{Element, NTuple{9, Float64}}[]
    for pr in frames
        push!(fs, (pr.first, _named_seed(pr.second, _FRAME_SEED_KEYS, _FRAME_SEED_UNITS, "frame")))
    end
    ss = Tuple{ShellTri3, _ShellSeed}[]
    for pr in shells
        push!(ss, (pr.first, _shell_seed(pr.second)))
    end
    ks = Tuple{Spring, NTuple{6, Float64}}[]
    for pr in springs
        pr.first isa Spring || throw(ArgumentError(
            "ParameterSeed: a `springs` seed must name a Spring; got $(typeof(pr.first))."))
        v = pr.second
        length(v) in (3, 6) || throw(ArgumentError(
            "ParameterSeed: a spring seed needs 3 or 6 components; got $(length(v))."))
        push!(ks, (pr.first, ntuple(c -> c <= length(v) ?
            _si_number(v[c], "ParameterSeed spring seed", _SPRING_SEED_UNITS[c]) : 0.0, 6)))
    end
    ls = Tuple{AbstractLoad, NTuple{3, Float64}}[]
    ps = Tuple{TributaryLoad, _TribProfileSeed}[]
    for pr in loads
        pr.first isa AbstractLoad || throw(ArgumentError(
            "ParameterSeed: a `loads` seed must name a load; got $(typeof(pr.first))."))
        if pr.second isa NamedTuple
            pr.first isa TributaryLoad || throw(ArgumentError(
                "ParameterSeed: a NamedTuple (profile) seed applies to a TributaryLoad only; " *
                "got one for a $(nameof(typeof(pr.first)))."))
            dp, prof = _trib_seed(pr.first, pr.second)
            push!(ls, (pr.first, (dp, 0.0, 0.0)))
            prof === nothing || push!(ps, (pr.first, prof))
        else
            push!(ls, (pr.first, _load_seed(pr.first, pr.second)))
        end
    end
    factor isa Real || throw(ArgumentError("ParameterSeed: `factor` (dα/dp) is dimensionless; give a plain number, got $factor."))
    allunique(objectid(first(x)) for x in ns) || throw(ArgumentError("ParameterSeed: a node is listed more than once."))
    allunique(objectid(first(x)) for x in fs) || throw(ArgumentError("ParameterSeed: a frame element is listed more than once."))
    allunique(objectid(first(x)) for x in ss) || throw(ArgumentError("ParameterSeed: a shell element is listed more than once."))
    allunique(objectid(first(x)) for x in ks) || throw(ArgumentError("ParameterSeed: a spring is listed more than once."))
    allunique(objectid(first(x)) for x in ls) || throw(ArgumentError("ParameterSeed: a load is listed more than once."))
    all(isfinite, (Float64(factor), (v for x in ns for v in x[2])..., (v for x in fs for v in x[2])...,
                   (v for x in ss for v in _seed_values(x[2]))..., (v for x in ks for v in x[2])...,
                   (v for x in ls for v in x[2])...)) &&
        all(x -> all(isfinite, x[2].positions) && all(isfinite, x[2].widths) &&
                 all(isfinite, x[2].moment_positions) && all(m -> all(isfinite, m), x[2].moments), ps) ||
        throw(ArgumentError("ParameterSeed: seeds must be finite."))
    return ns, fs, ss, ks, ls, ps, Float64(factor)
end

const _TRIB_SEED_KEYS = (:pressure, :positions, :widths, :moment_positions, :moments)

"""`(dp, profile)` of a NamedTuple `TributaryLoad` seed `nt` (keys `_TRIB_SEED_KEYS`):
the pressure seed (Pa) and a `_TribProfileSeed`, or `nothing` when `nt` has no profile
key. Each vector must have the load's own length."""
function _trib_seed(load::TributaryLoad, nt::NamedTuple)
    for k in keys(nt)
        k in _TRIB_SEED_KEYS || throw(ArgumentError(
            "ParameterSeed: unknown TributaryLoad seed key :$k; allowed keys are $(_TRIB_SEED_KEYS)."))
    end
    dp = haskey(nt, :pressure) ? _load_seed(load, nt.pressure)[1] : 0.0
    any(k -> k !== :pressure, keys(nt)) || return dp, nothing
    seedvec(key, ref, unit) = begin
        haskey(nt, key) || return zeros(length(ref))
        v = nt[key]
        (v isa Union{AbstractVector, Tuple} && length(v) == length(ref)) || throw(ArgumentError(
            "ParameterSeed: the TributaryLoad seed :$key needs $(length(ref)) values (in $unit), " *
            "one per entry of the load's $key; got $(repr(v))."))
        [_si_number(x, "ParameterSeed TributaryLoad seed :$key", unit) for x in v]
    end
    mom = if haskey(nt, :moments)
        v = nt.moments
        (v isa Union{AbstractVector, Tuple} && length(v) == length(load.moments) &&
         all(m -> m isa Union{AbstractVector, Tuple} && length(m) == 3, v)) || throw(ArgumentError(
            "ParameterSeed: the TributaryLoad seed :moments needs $(length(load.moments)) " *
            "3-vectors (in m²), one per moment breakpoint; got $(repr(v))."))
        NTuple{3, Float64}[ntuple(c -> _si_number(m[c], "ParameterSeed TributaryLoad seed :moments", "m^2"), 3)
                           for m in v]
    else
        fill((0.0, 0.0, 0.0), length(load.moments))
    end
    return dp, _TribProfileSeed(seedvec(:positions, load.positions, "normalised units"),
                                seedvec(:widths, load.widths, "m"),
                                seedvec(:moment_positions, load.moment_positions, "normalised units"),
                                mom)
end

# Magnitude seed of each load type: (SI unit, number of components).
_load_seed_spec(::NodeForce) = ("N", 3)
_load_seed_spec(::NodeMoment) = ("N*m", 3)
_load_seed_spec(::PointLoad) = ("N", 3)
_load_seed_spec(::LineLoad) = ("N/m", 3)
_load_seed_spec(::TributaryLoad) = ("Pa", 1)
_load_seed_spec(::AreaLoad) = ("Pa", 1)
_load_seed_spec(load::AbstractLoad) = throw(ArgumentError(
    "ParameterSeed: magnitude seeds are not implemented for a $(nameof(typeof(load)))."))

function _load_seed(load::AbstractLoad, v)
    unit, n = _load_seed_spec(load)
    what = "$(nameof(typeof(load))) magnitude"
    if n == 1
        (v isa AbstractVector || v isa Tuple) && throw(ArgumentError(
            "ParameterSeed: the $what seed is one value (in $unit); got $v."))
        return (_si_number(v, "ParameterSeed $what seed", unit), 0.0, 0.0)
    end
    (v isa Union{AbstractVector, Tuple} && length(v) == 3) || throw(ArgumentError(
        "ParameterSeed: the $what seed needs 3 components (in $unit); got $v."))
    return ntuple(c -> _si_number(v[c], "ParameterSeed $what seed", unit), 3)
end

function _named_seed(nt::NamedTuple, keys_ok::NTuple{N, Symbol}, units, what) where {N}
    for k in keys(nt)
        k in keys_ok || throw(ArgumentError(
            "ParameterSeed: unknown $what seed key :$k; allowed keys are $(keys_ok)."))
    end
    return ntuple(i -> haskey(nt, keys_ok[i]) ? _si_number(nt[keys_ok[i]], "ParameterSeed $what seed :$(keys_ok[i])", units[i]) : 0.0, N)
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
"""`_split_number(x, dx)`: a dual number with value `x` and one partial `dx` whose
comparisons are on the value alone ([`strip_split_tangent`](@ref))."""
function _split_number end

function _require_tangent_backend()
    hasmethod(_tangent_number, Tuple{Float64, Float64}) || throw(ErrorException(
        "Asap sensitivities need ForwardDiff for the element-level dual evaluations: " *
        "load it with `using ForwardDiff` (it activates the AsapForwardDiffExt extension)."))
    return nothing
end

# -----------------------------------------------------------------------------
# Seed lookup and per-call context
# -----------------------------------------------------------------------------

# Shared by every seed without a profile seed, so a seed index costs no extra allocation
# (the sensitivity benchmarks gate allocation counts). Read only: never mutated.
const _NO_PROFILE_SEEDS = IdDict{TributaryLoad, _TribProfileSeed}()

struct _SeedIndex
    nodes::IdDict{Node, NTuple{3, Float64}}
    frames::IdDict{Element, NTuple{9, Float64}}
    shells::IdDict{ShellTri3, _ShellSeed}
    springs::IdDict{Spring, NTuple{6, Float64}}
    loads::IdDict{AbstractLoad, NTuple{3, Float64}}
    profiles::IdDict{TributaryLoad, _TribProfileSeed}
end
_SeedIndex(s::ParameterSeed) = _SeedIndex(
    IdDict{Node, NTuple{3, Float64}}(x[1] => x[2] for x in s.nodes),
    IdDict{Element, NTuple{9, Float64}}(x[1] => x[2] for x in s.frames),
    IdDict{ShellTri3, _ShellSeed}(x[1] => x[2] for x in s._shells),
    IdDict{Spring, NTuple{6, Float64}}(x[1] => x[2] for x in s.springs),
    IdDict{AbstractLoad, NTuple{3, Float64}}(x[1] => x[2] for x in s.loads),
    isempty(s._profiles) ? _NO_PROFILE_SEEDS :
        IdDict{TributaryLoad, _TribProfileSeed}(x[1] => x[2] for x in s._profiles))

const _ZERO3 = (0.0, 0.0, 0.0)
_seed_of(idx::_SeedIndex, n::Node) = get(idx.nodes, n, _ZERO3)

_elem_nodes(el::ShellElement) = el.nodes
_elem_nodes(el::Spring) = (el.node,)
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
    for (e, _) in s._shells
        haskey(ctx.elem_pos, e) || throw(ArgumentError(
            "ParameterSeed: a seeded shell element (id :$(e.id)) is not in the $where_."))
    end
    for (e, _) in s.springs
        haskey(ctx.elem_pos, e) || throw(ArgumentError(
            "ParameterSeed: a seeded spring (id :$(e.id)) is not in the $where_."))
    end
    ks = Int[]
    for (n, dx) in s.nodes
        dx == _ZERO3 || append!(ks, ctx.adj[ctx.node_pos[n]])
    end
    for (e, _) in s.frames
        push!(ks, ctx.elem_pos[e])
    end
    for (e, _) in s._shells
        push!(ks, ctx.elem_pos[e])
    end
    for (e, _) in s.springs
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
checked; this is not a whole-model staleness check. The element is named in the message
as "`kind` (id :…)`suffix`", built only when the check fails."""
function _check_primal_K(Kd, Kstored, kind::String, el, suffix::String = "")
    D = _tangent_value.(Kd) .- Kstored              # one fused pass: the same entries
    norm(D) <= _SENS_PRIMAL_RTOL * norm(Kstored) || _throw_primal_K(D, Kstored, kind, el, suffix)
    return nothing
end

@noinline function _throw_primal_K(D, Kstored, kind::String, el, suffix::String)
    what = "$kind (id :$(el.id))$suffix"
    throw(ArgumentError(
        "sensitivity: the stored stiffness of $what does not match its current geometry " *
        "and properties (relative difference $(norm(D) / norm(Kstored))). " *
        "The derivative kernel and the stored primal disagree; edits are refused " *
        "earlier, by the edit log (0060 §2.9)."))
end

# -----------------------------------------------------------------------------
# (dK_e/dp) u_e per element
# -----------------------------------------------------------------------------

"""End positions of a frame element (metres) as dual numbers carrying the node seeds.
The local axes are smooth in the end positions for every member the axis rule accepts
(`_lcs_unit`: vertical members and members beyond the near-vertical band)."""
function _frame_dual_ends(el::Element, idx::_SeedIndex)
    dxs = _seed_of(idx, el.nodeStart); dxe = _seed_of(idx, el.nodeEnd)
    xs = _node_position_m(el.nodeStart); xe = _node_position_m(el.nodeEnd)
    return _tangent_number.(xs, collect(dxs)), _tangent_number.(xe, collect(dxe))
end

"""(dK_e/dp)·u_e of an element (12- or 18-vector; a matrix, one column per column of
`u`, when `u` is a matrix) for a seed that touches it."""
_dK_u_element(el::AbstractElement, idx::_SeedIndex, u::AbstractVector{Float64}, buf::_FrameKBuffers) =
    _tangent_part.(_dK_element(el, idx, buf) * u[el.globalID])
_dK_u_element(el::AbstractElement, idx::_SeedIndex, u::AbstractMatrix{Float64}, buf::_FrameKBuffers) =
    _tangent_part.(_dK_element(el, idx, buf)) * u[el.globalID, :]

"""The frame section properties (E, G, A, Iz, Iy, J, Ay, Az) of `el` as dual numbers
carrying seed `idx`; throws when the seed names an infinite one (Bernoulli–Euler)."""
function _frame_dual_props(el::Element, idx::_SeedIndex)
    dpr = get(idx.frames, el, ntuple(_ -> 0.0, 9))
    props = _frame_section_props(el)
    for k in 1:8
        (dpr[k] != 0 && !isfinite(props[k])) && throw(ArgumentError(
            "sensitivity: frame element (id :$(el.id)) seeds :$(_FRAME_SEED_KEYS[k]), " *
            "which is infinite (Bernoulli–Euler); it has no derivative."))
    end
    return ntuple(k -> _tangent_number(props[k], dpr[k]), 8)
end

"""
    _dK_element(el, idx, buf) -> dual K_e

The element's global stiffness as dual numbers carrying seed `idx` (value: K_e, partial:
dK_e/dp), after the stored-vs-recomputed check. For a frame element it is `buf.K`, which
the next call overwrites (the rotation of this evaluation is left in `buf.Rm`).
"""
function _dK_element(el::Element, idx::_SeedIndex, buf::_FrameKBuffers)
    Xs, Xe = _frame_dual_ends(el, idx)
    P = _frame_dual_props(el, idx)
    Kd = _frame_K_global!(buf, el, Xs, Xe, P...)        # buf.K, overwritten by the next element
    _check_primal_K(Kd, el.K, "frame element", el)
    return Kd
end

function _dK_element(el::ShellTri3, idx::_SeedIndex, ::_FrameKBuffers)
    Kd = _shell_K_global(el, _shell_dual_coords(el, idx),
                         _dual_section(el, get(idx.shells, el, _ZERO_SHELL_SEED)))
    _check_primal_K(Kd, el.K, "shell element", el)
    return Kd
end

"""A `Spring`'s 6×6 stiffness `Diag(k)` (on `el.globalID`) as dual numbers carrying its
`springs` seed; a node seed does not move it."""
function _dK_element(el::Spring, idx::_SeedIndex, ::_FrameKBuffers)
    dk = get(idx.springs, el, ntuple(_ -> 0.0, 6))
    z = _tangent_number(0.0, 0.0)
    return [i == j ? _tangent_number(el.stiffness[i], dk[i]) : z for i in 1:6, j in 1:6]
end

"""Node coordinates of a shell (3×3, row = node, metres) as dual numbers carrying the
node seeds."""
_shell_dual_coords(el::ShellElement, idx::_SeedIndex) =
    [_tangent_number(Float64(el.nodes[a].position[c]), _seed_of(idx, el.nodes[a])[c])
     for a in 1:3, c in 1:3]


# -----------------------------------------------------------------------------
# dF/dp per load
# -----------------------------------------------------------------------------

"""
Which loads each seed target moves, built once per call from `model.loads`:
`by_node` (a load whose nodal forces depend on the node's position), `by_element` (an
element load, whose fixed-end forces depend on its Timoshenko member's section), each
load's first position `pos`, and `next[k]`, the position of the next listing of load
`k`'s load (0: none). A load listed k times in `model.loads`
is assembled k times, so each listing is evaluated (a magnitude seed then counts it k
times, as the assembly does).
"""
struct _LoadIndex
    loads::Vector{AbstractLoad}
    pos::IdDict{AbstractLoad, Int}
    next::Vector{Int}
    by_node::IdDict{Node, Vector{Int}}
    by_element::IdDict{Element, Vector{Int}}
end

_push_dep!(d::IdDict, key, k::Int) = push!(get!(() -> Int[], d, key), k)

function _LoadIndex(loads)
    ls = AbstractLoad[loads...]
    idx = _LoadIndex(ls, IdDict{AbstractLoad, Int}(), zeros(Int, length(ls)), IdDict{Node, Vector{Int}}(),
                     IdDict{Element, Vector{Int}}())
    last = IdDict{AbstractLoad, Int}()
    for (k, load) in enumerate(ls)
        haskey(idx.pos, load) || (idx.pos[load] = k)  # first listing
        k0 = get(last, load, 0)
        k0 == 0 || (idx.next[k0] = k)                 # chain the listings of one load
        last[load] = k
        _index_load!(idx, load, k)
    end
    return idx
end

_index_load!(::_LoadIndex, ::NodeLoad, ::Int) = nothing
function _index_load!(idx::_LoadIndex, load::ElementLoad, k::Int)
    el = load.element
    _push_dep!(idx.by_node, el.nodeStart, k); _push_dep!(idx.by_node, el.nodeEnd, k)
    el isa Element && _push_dep!(idx.by_element, el, k)
    return nothing
end
function _index_load!(idx::_LoadIndex, load::AreaLoad, k::Int)
    for sh in load.shells, n in sh.nodes
        _push_dep!(idx.by_node, n, k)
    end
    return nothing
end
_index_load!(::_LoadIndex, load::AbstractLoad, k::Int) = throw(ArgumentError(
    "sensitivity: load $k is a $(nameof(typeof(load))), whose dF/dp is not implemented."))

"""Throw unless every load the seed names is in the model (with `strict = false`, skip a
seeded load that is not in `lidx`: one basis column of several); return the loads the
seed moves (sorted positions), each once."""
function _touched_loads(lidx::_LoadIndex, s::ParameterSeed; strict::Bool = true)
    ks = Int[]
    for (ld, _) in s.loads
        k0 = get(lidx.pos, ld, 0)
        if k0 == 0
            strict && throw(ArgumentError(
                "ParameterSeed: a seeded $(nameof(typeof(ld))) is not a load of the model."))
            continue
        end
        k = k0
        while k != 0                                 # every listing of it
            push!(ks, k)
            k = lidx.next[k]
        end
    end
    for (n, dx) in s.nodes
        dx == _ZERO3 || append!(ks, get(lidx.by_node, n, Int[]))
    end
    for (e, dp) in s.frames
        _timoshenko(e) && _seeds_phi(dp) && append!(ks, get(lidx.by_element, e, Int[]))
    end
    return unique!(sort!(ks))
end

"""Relative tolerance of the stored-vs-recomputed load check (as `_SENS_PRIMAL_RTOL`)."""
function _check_primal_load(gd, prod, what)
    gv = _tangent_value.(gd)
    norm(gv .- prod) <= _SENS_PRIMAL_RTOL * norm(prod) || throw(ArgumentError(
        "sensitivity: the nodal forces of $what do not match its element's current " *
        "geometry and section (relative difference $(norm(gv .- prod) / norm(prod))). " *
        "The derivative kernel and the stored primal disagree; edits are refused " *
        "earlier, by the edit log (0060 §2.9)."))
    return nothing
end

const _ZERO_LOAD_SEED = (0.0, 0.0, 0.0)

"""
    _element_load_global(load::ElementLoad, xs, xe, mag, props) -> 12-vector

Global nodal-force vector Rᵀ Teᵀ q of an element load (what the assembly adds to `Pf`,
`_element_load_nodal!`; Teᵀ only on an eccentric element, `_offset_q`) from
the end positions `xs`, `xe` of its element (metres) and the load's data `mag` in the
form of [`_load_magnitude`](@ref)
(for a `TributaryLoad` its pressure and profile), and the element's section `props`
(E, G, A, Iz, Iy, J, Ay, Az; `_frame_dual_props`), which set the shear parameters of a
Timoshenko member's fixed-end forces. Roll, release, point-load position
and direction come from the load and its element. Generic in the number type: the same kernels as
`q(load)` (`_frame_geometry`, `_q_local_udl` / `_q_local_point` / `_q_local_trib`,
`_shear_params`, `_couple_total`, `_q_release`, `_offset_q`, `_fill_R12!`). The offsets are not parameters: Te is constant.
"""
function _element_load_global(load::ElementLoad{R}, xs::AbstractVector, xe::AbstractVector,
                              mag, props) where {R}
    el = load.element
    L, LCS, Λ = _frame_geometry(xs, xe, el.Ψ)
    R3 = [Λ[1] Λ[2] Λ[3]; Λ[4] Λ[5] Λ[6]; Λ[7] Λ[8] Λ[9]]
    E, G, _, Iz, Iy, _, Ay, Az = props
    q = _offset_q(el, [_q_release(R, _q_local_of(load, L, LCS, R3, mag), L,
                                  _shear_params(E, G, Iz, Iy, Ay, Az, L),
                                  _couple_total_of(load, L, R3, mag))...])
    T = promote_type(typeof(L), eltype(q))
    return transpose(_fill_R12!(zeros(T, 12, 12), Λ)) * q
end

_couple_total_of(::Union{LineLoad, PointLoad}, L, R3, mag) = (zero(L), zero(L))
_couple_total_of(::TributaryLoad, L, R3, m) =
    _couple_total(R3, m.moment_positions, m.moments, m.pressure, L)

_q_local_of(::LineLoad, L, LCS, R3, w) = _q_local_udl(L, LCS, R3, w)
_q_local_of(load::PointLoad, L, LCS, R3, P) = _q_local_point(L, LCS, R3, P, load.position)
_q_local_of(load::TributaryLoad, L, LCS, R3, m) =
    _q_local_trib(L, R3, m.positions, m.widths .* m.pressure, load.direction,
                  m.moment_positions, m.moments, m.pressure)

"""
    _dual_magnitude(load::ElementLoad, dm, idx) -> the load's data in dual numbers

[`_load_magnitude`](@ref) of `load` as dual numbers carrying its magnitude seed `dm` and,
for a `TributaryLoad`, its profile seed in `idx` (G5b; zero when absent). Throws when a
profile seed opens or closes a segment of (near) zero length: the kernels skip such a
segment (below 1e-12, normalised or in m), so its derivative would be lost.
"""
_dual_magnitude(load::Union{LineLoad, PointLoad}, dm, ::_SeedIndex) =
    [_tangent_number(load.value[c], dm[c]) for c in 1:3]
function _dual_magnitude(load::TributaryLoad, dm, idx::_SeedIndex)
    pr = get(idx.profiles, load, nothing)
    p = _tangent_number(load.pressure, dm[1])
    if pr === nothing
        z(v) = _tangent_number.(v, 0.0)
        return (pressure = p, positions = z(load.positions), widths = z(load.widths),
                moment_positions = z(load.moment_positions),
                moments = [ntuple(c -> _tangent_number(m[c], 0.0), 3) for m in load.moments])
    end
    _check_segments_kept(load, load.positions, pr.positions, "positions")
    _check_segments_kept(load, load.moment_positions, pr.moment_positions, "moment_positions")
    return (pressure = p, positions = _tangent_number.(load.positions, pr.positions),
            widths = _tangent_number.(load.widths, pr.widths),
            moment_positions = _tangent_number.(load.moment_positions, pr.moment_positions),
            moments = [ntuple(c -> _tangent_number(load.moments[i][c], pr.moments[i][c]), 3)
                       for i in eachindex(load.moments)])
end

function _check_segments_kept(load::TributaryLoad, s, ds, key)
    L = load.element.length
    for i in 1:(length(s) - 1)
        ℓ = s[i + 1] - s[i]
        (ℓ < 1e-12 || ℓ * L < 1e-12) && ds[i + 1] != ds[i] && throw(ArgumentError(
            "sensitivity: the profile seed of a TributaryLoad (element id :$(load.element.id)) " *
            "moves apart its $key $i and $(i + 1), which coincide ($(s[i]), $(s[i + 1])): it " *
            "opens a segment of zero length, which changes the profile's topology. Seed " *
            "coincident breakpoints equally."))
    end
    return nothing
end

"""
Calls `f(globalID, dF_e/dp, element)` for an element load: dF = −d(Rᵀ Teᵀ q)/dp (F = P − Pf), from
one dual evaluation of `_element_load_global` at the element's end positions and the
load's magnitude, each carrying its seed.
"""
function _dF_load(f, load::ElementLoad, idx::_SeedIndex, dm)
    el = load.element
    (load isa TributaryLoad && dm[1] != 0 && load.pressure == 0) && throw(ArgumentError(
        "sensitivity: a magnitude seed on a TributaryLoad (element id :$(el.id)) whose " *
        "pressure is zero: its fixed-end forces skip zero-intensity segments, so the " *
        "derivative is not available. Give the load a nonzero pressure."))
    Xs, Xe = _frame_dual_ends(el, idx)
    gd = _element_load_global(load, Xs, Xe, _dual_magnitude(load, dm, idx),
                              _frame_dual_props(el, idx))
    _check_primal_load(gd, _element_load_nodal!(zeros(12), load), "a $(nameof(typeof(load))) on element (id :$(el.id))")
    f(el.globalID, .-_tangent_part.(gd), el)       # el: whose Q the load adds to
    return nothing
end

"""
Calls `f(globalIDs, dF/dp, el)` for an `AreaLoad` (`el` as for `_foreach_rhs`).

Each node of each shell gets `p·area/nnodes` along the load direction
(`_shell_pressure_per_node`, as the assembly), with the area from `_shell_frame` at dual
node coordinates and p carrying the magnitude seed.
"""
function _dF_load(f, load::AreaLoad, idx::_SeedIndex, dm)
    p0 = load.pressure
    dp = dm[1]
    for sh in load.shells
        (dp == 0 && all(n -> _seed_of(idx, n) == _ZERO3, sh.nodes)) && continue
        P = _tangent_number(p0, dp)
        fd = _shell_pressure_node_force(_shell_dual_coords(sh, idx), P, load.direction)
        fp = collect(_shell_node_force(p0, sh.area, load.direction))
        _check_primal_load(fd, fp, "an AreaLoad (id :$(load.id)) on shell element (id :$(sh.id))")
        v = _tangent_part.(fd)
        for n in sh.nodes
            f(view(n.globalID, 1:3), v, nothing)
        end
    end
    return nothing
end

"""
    _shell_node_force(p, area, direction) -> NTuple{3}

Force on each node of a triangle of area `area` (m²) under pressure `p` (Pa) along
`direction`: `_shell_pressure_per_node(p, area, 3)·direction`, the quantity the
`AreaLoad` assembly adds at each shell node. Generic in the number type; the one
per-node force of the derivative and recovery paths (register A-149).
"""
function _shell_node_force(p, area, direction)
    fpn = _shell_pressure_per_node(p, area, 3)
    return (fpn * direction[1], fpn * direction[2], fpn * direction[3])
end

"""
    _shell_pressure_node_force(X, p, direction) -> 3-vector

[`_shell_node_force`](@ref) with the area of `_shell_frame(X)`, `X` the node coordinates
(3×3, row = node, metres), as a vector. Generic in the number type.
"""
_shell_pressure_node_force(X::AbstractMatrix, p, direction) =
    collect(_shell_node_force(p, _shell_frame(X)[3], direction))

"""
A slab pressure seed moves the cell's corner loads too (A-47 3b-7): `strip_split` puts an
unsupported zone's load on a beam-end node as `:tributary_zone` node loads at the split's
pressure, which no `TributaryLoad` seed reaches. Throw when a nonzero `TributaryLoad` seed
leaves such a load at one of its beam's end nodes unlisted ([`pressure_seed`](@ref) seeds
both; list it with a zero seed to hold it fixed).
"""
function _check_zone_seeds(lidx::_LoadIndex, s::ParameterSeed, idx::_SeedIndex)
    any(((l, v),) -> l isa TributaryLoad && v[1] != 0, s.loads) || return nothing
    ends = IdDict{Node, Nothing}()
    for (l, v) in s.loads
        l isa TributaryLoad || continue
        v[1] != 0 || continue
        ends[l.element.nodeStart] = nothing; ends[l.element.nodeEnd] = nothing
    end
    for l in lidx.loads
        (l isa NodeLoad && l.id === :tributary_zone && haskey(ends, l.node) && !haskey(idx.loads, l)) &&
            throw(ArgumentError("sensitivity: a TributaryLoad pressure seed leaves the " *
                "$(nameof(typeof(l))) :tributary_zone at node $(l.node.nodeID) unseeded; that " *
                "unsupported-zone load scales with the same pressure. Seed the whole split " *
                "with pressure_seed(split, dp), or list the node load with a zero seed to hold it fixed."))
    end
    return nothing
end

"""Fixed nodal loads: only a magnitude seed moves them."""
function _dF_load(f, load::NodeForce, idx::_SeedIndex, dm)
    f(view(load.node.globalID, 1:3), collect(dm), nothing)
    return nothing
end
function _dF_load(f, load::NodeMoment, idx::_SeedIndex, dm)
    f(view(load.node.globalID, 4:6), collect(dm), nothing)
    return nothing
end

_sens_elements(m::Model) = AbstractElement[m.frame_elements; m.shell_elements; m.springs]

const _NO_SKIP = IdSet{AbstractElement}()            # read only: no 0107 block elements
const _NO_SDS = Any[]                                 # read only: no 0107 seed passes
const _NO_FD = zeros(0, 0)                            # read only: no 0107 load terms

"""
Calls `f(globalIDs, v, el)` for each element and load seed `s` touches; together the `v`
are dF/dp − (dK/dp) u = Σ_loads dF_l/dp − Σ_e L_eᵀ (dK_e/dp) u_e. `el` is the frame
`Element` whose fixed-end vector `Q` an element load's `v` comes from (dQ_e = −v), and
`nothing` for every other contribution (stiffness terms, nodal and shell-node loads).
`skip`: elements left out (0107 §5.2, a solved cluster's block elements, formed by `_sens_seed`).
"""
function _foreach_rhs(f, ctx::_SensContext, lidx::Union{_LoadIndex, Nothing}, s::ParameterSeed,
                      u::VecOrMat{Float64}, buf::_FrameKBuffers; skip::IdSet{AbstractElement} = _NO_SKIP)
    s.factor == 0 || throw(ArgumentError(
        "ParameterSeed: `factor` (the floor membrane factor α) applies to " *
        "condense_floor_tangent only; it is not a model parameter."))
    ks = _touched_elements(ctx, s, "model")
    idx = _SeedIndex(s)
    for k in ks
        el = ctx.elems[k]
        (!isempty(skip) && el in skip) && continue       # a 0107 block element: `_sens_seed`
        f(el.globalID, .-(_dK_u_element(el, idx, u, buf)::Array{Float64, ndims(u)}), nothing)
    end
    lidx === nothing && return nothing              # no seed can move a load (see `_sensitivity_state`)
    _check_zone_seeds(lidx, s, idx)
    for k in _touched_loads(lidx, s)
        load = lidx.loads[k]
        _dF_load(f, load, idx, get(idx.loads, load, _ZERO_LOAD_SEED))
    end
    return nothing
end

"""
Check that `model.u` was solved from the loads as they are now: no edit is pending
(proposal 0060 §2.7), and `model.u` was written by a linear solve of the current load
generation. Otherwise, for example after `update!(model; loads_only = true)` without
a new solve, `u` belongs to older loads. Then every load must have a dF/dp
(`_check_load_types`).
"""
function _check_stored_loads(model)
    _check_synced(model._log, _LOADS, "sensitivity")
    model._u_generation == model._load_generation || throw(ArgumentError(
        "sensitivity: model.u was not solved from the current load assembly (the loads " *
        "were re-populated, e.g. by update!(model; loads_only = true), or u came from " *
        "a non-linear solve)."))
    return _check_load_types(model.loads)
end

"""Every load has a dF/dp (a type the sensitivities implement); the staleness of the
loads is the edit log's (0060). A function barrier: `model.loads` has an abstract field
type."""
function _check_load_types(loads::AbstractVector)
    for (k, l) in enumerate(loads)
        l isa Union{NodeForce, NodeMoment, LineLoad, PointLoad, TributaryLoad, AreaLoad} ||
            throw(ArgumentError("sensitivity: load $k is a $(nameof(typeof(l))), whose " *
                                "dF/dp is not implemented."))
    end
    return nothing
end

"""Whether a seed can move any load: a load magnitude, a node, or the section of a
Timoshenko member in a property Φ reads (its fixed-end forces depend on Φ, `_q_release`;
`_shear_params` reads E, G, Iz, Iy, Ay, Az: slots 1, 2, 4, 5, 7, 8 of `_FRAME_SEED_KEYS`).
Other seeds on stiffness properties alone, and ρ (mass only), cannot (register A-150)."""
_may_touch_loads(s::ParameterSeed) = !isempty(s.loads) || any(x -> x[2] != _ZERO3, s.nodes) ||
    any(x -> _timoshenko(x[1]) && _seeds_phi(x[2]), s.frames)

"""A Timoshenko member (finite Ay, as `_shear_params` switches): its fixed-end forces read
Φ, and so do their derivatives even where Φ = 0 (Iz = Iy = 0). Section seeds `dp` move them
only in the slots `_shear_params` reads (`_seeds_phi`: E, G, Iz, Iy, Ay, Az). Two
one-argument predicates: one call taking the abstract `Element` and the tuple together
allocates per seed entry (A-150 testset)."""
_timoshenko(el::Element) = isfinite(el.section.Ay)
_seeds_phi(dp::NTuple{9, Float64}) = any(k -> dp[k] != 0, (1, 2, 4, 5, 7, 8))

"""The factor the sensitivities differentiate: `factor_stiffness(model)`, the model's
stiffness on its solve DOFs, through the model's links (`f._G`) when they tie DOFs. A
geometric stiffness, excluded shells and held DOFs are refused."""
function _check_sens_factor(f::StiffnessFactor, who::String)
    (!f.has_geometric && !f._exclude_shells && isempty(f._hold)) || throw(ArgumentError(
        "$who: the StiffnessFactor is not of the model's stiffness alone (it has a " *
        "geometric stiffness, the shells excluded, or held DOFs); the sensitivities " *
        "support factor_stiffness(model). For a P-Δ state use pdelta_tangent / " *
        "pdelta_adjoint, and pdelta_demand_tangent / pdelta_demand_adjoint for its " *
        "demands (0062 §5.2)."))
    return nothing
end

"""
    _reduce(red, x) -> Matrix{Float64}

`Tᵀ x` on the solve DOFs, `x` over all `nDOFs` (one column per right side): `(Gᵀ x)[red.dofs]`
with the link reduction `red` (`_eigen_reduction`, or `_reduction(f)` of a factor) (`T = G[:, red.dofs]`, proposal 0061 §3.1), or
`x[red.dofs]` when nothing is tied. The right side of the reduced system `K_r du_r = Tᵀ(dF −
dK u)` (0061 §4.1): T is constant for every seed that moves no link node relative to its
master.
"""
function _reduce(red, x::AbstractMatrix{Float64})
    G = red.G                      # a local, so the branch narrows it (JET)
    return G === nothing ? x[red.dofs, :] : (transpose(G) * x)[red.dofs, :]
end

"""
    _expand(red, xr) -> Matrix{Float64}

`T xr` over all `nDOFs`, `xr` on the solve DOFs (zero on supports): `u = T u_r`
(`G·xr` placed at `red.dofs`; 0061 §3.1).
"""
function _expand(red, xr::AbstractMatrix{Float64}, n::Int)
    x = zeros(n, size(xr, 2))
    x[red.dofs, :] = xr
    G = red.G
    return G === nothing ? x : Matrix(G * x)
end

"""The link reduction `(G, dofs)` a factor solves on, in the form of `_eigen_reduction`."""
_reduction(f::StiffnessFactor) = _EigenReduction((f._G, f._dofs))

const _NO_MOVES = Tuple{Int, NTuple{3, Float64}}[]   # read only: never mutated

"""
    _link_moves(model, G, s) -> Vector{Tuple{Int, NTuple{3, Float64}}}

The links seed `s` moves (0061 §4.2): `(ℓ, dr)` for each link ℓ of `model.links` with a
tied translation and `dr = dx_B − dx_A ≠ 0`, the seed's partials of its slave B and
master A. T's rows for ℓ's tied translations are `u_B = u_A + θ_A × r` with `r = x_B − x_A`,
so `dT` has the entries of `θ_A × dr` (`_link_delta!`, `_link_dGt!`), formed from `dr`
directly and never from T's sparsity: G stores no zero offset (`r_z = 0` on a level
floor), whose derivative is not zero (the trap of §4.2). `dT` reads the master's rotations
as retained DOFs; a moved link whose master rotation is itself tied (a chain the reduction
accepts only at a zero offset) is refused. Empty without links. The derivative is of the
model at its current links (a seed does not change the tied set).
"""
function _link_moves(model::Model, G, s::ParameterSeed)
    (G === nothing || isempty(s.nodes)) && return _NO_MOVES
    idx = _SeedIndex(s)
    mv = Tuple{Int, NTuple{3, Float64}}[]
    for (k, l) in enumerate(model.links)
        (l.release[1] && l.release[2] && l.release[3]) && continue   # no tied translation: no r in T
        a = _seed_of(idx, l.nodeA); b = _seed_of(idx, l.nodeB)
        a == b && continue
        gA = l.nodeA.globalID
        all(j -> G[gA[3 + j], gA[3 + j]] == 1.0, 1:3) || throw(ArgumentError(
            "sensitivity: a node seed moves RigidLink $k (id :$(l.id))'s slave relative to " *
            "its master, whose rotation is tied by another link (a chained link at a zero " *
            "offset); its dT is not formed (proposal 0061 §4.2)."))
        push!(mv, (k, (b[1] - a[1], b[2] - a[2], b[3] - a[3])))
    end
    return mv
end

"""`θ_A × dr` of column `c` of `x` (`gA` the master's DOFs): `(dT x)_B` on a link's slave
translations (0061 §4.2)."""
_link_dtx(x::AbstractMatrix{Float64}, gA, c::Int, dr) = _cross3((x[gA[4], c], x[gA[5], c], x[gA[6], c]), dr)

"""`δ[:, c] += dT x[:, c]` (0061 §4.2): `θ_A × dr` on each moved link's tied slave
translations (`θ_A` the master's rotations in `x`, all `nDOFs`); zero elsewhere."""
function _link_delta!(δ::AbstractMatrix{Float64}, model::Model, moves, x::AbstractMatrix{Float64})
    for (k, dr) in moves
        l = model.links[k]
        gA = l.nodeA.globalID; gB = l.nodeB.globalID
        for c in axes(x, 2)
            v = _link_dtx(x, gA, c, dr)
            for i in 1:3
                l.release[i] || (δ[gB[i], c] += v[i])
            end
        end
    end
    return δ
end

"""`(dT x[:, c])ᵀ y` over a seed's moved links (0061 §4.2): `(θ_A × dr)·y_B` on each link's
tied slave translations, `y(d)` read at those DOFs only."""
function _link_dot(model::Model, moves, x::AbstractMatrix{Float64}, c::Int, y)
    v = 0.0
    for (k, dr) in moves
        l = model.links[k]
        gB = l.nodeB.globalID
        w = _link_dtx(x, l.nodeA.globalID, c, dr)
        for i in 1:3
            l.release[i] || (v += w[i] * y(gB[i]))
        end
    end
    return v
end

"""`γ[:, c] += sg · dTᵀ y[:, c]` (0061 §4.2), `y(d, c)` read at the moved links' tied slave
translations only: `dr × y_B` on the master's rotations (`yᵀ dT x = θ_A·(dr × y_B)`)."""
function _link_dGt!(γ::AbstractMatrix{Float64}, model::Model, moves, y, sg::Float64)
    for (k, dr) in moves
        l = model.links[k]
        gA = l.nodeA.globalID; gB = l.nodeB.globalID
        for c in axes(γ, 2)
            w = _cross3(dr, ntuple(i -> l.release[i] ? 0.0 : y(gB[i], c), 3))
            for j in 1:3
                γ[gA[3 + j], c] += sg * w[j]
            end
        end
    end
    return γ
end

"""
    _link_force(S, X, F) -> (d, c) -> (S X − F)[d, c]

The force on DOF `d` of column `c` that `S X` leaves over the loads `F` (`nDOFs × nb`): at a
tied slave DOF, the force the links apply to it (`c` of 0061 §4, `f_b` of §5.1). `S` is
the factor's matrix before the link reduction; symmetric, so its column `d` is its row.
"""
function _link_force(S::SparseMatrixCSC{Float64, Int}, X::AbstractMatrix{Float64}, F::AbstractMatrix{Float64})
    rv = rowvals(S); nz = nonzeros(S)
    return function (d::Int, c::Int)
        v = -F[d, c]
        for q in nzrange(S, d)
            v += nz[q] * X[rv[q], c]
        end
        return v
    end
end

"""
    _link_terms(model, f, X, Fcols, seeds) -> Union{Nothing, NamedTuple}

What the link terms of a sensitivity call read: `moves[j]` (`_link_moves`) per seed, and
`force` (`_link_force` at `X` and the loads `Fcols()`, built only when a seed moves a node of
a link: the dT terms and the cut link arm read it). `nothing` on an unlinked factor.
"""
function _link_terms(model::Model, f::StiffnessFactor, X::AbstractMatrix{Float64}, Fcols, seeds)
    G = f._G
    G === nothing && return nothing
    moves = [_link_moves(model, G, s) for s in seeds]
    all(s -> isempty(s.nodes), seeds) && return (moves = moves, force = nothing)
    linked = Base.IdSet{Node}()
    for l in model.links
        push!(linked, l.nodeA, l.nodeB)
    end
    moved = any(s -> any(((n, dx),) -> dx != _ZERO3 && n in linked, s.nodes), seeds)
    return (moves = moves, force = moved ? _link_force(model.S, X, Fcols()) : nothing)
end

_moves(lt, j::Int) = lt === nothing ? _NO_MOVES : lt.moves[j]

"""
    _reduce_moved(f, model, rhs, moves, X, force) -> (P, δ)

The reduced right side of a seed (0061 §4.2): `P = Tᵀ(rhs − Kδ) − dTᵀc` on the solve DOFs,
`δ = dT u_r` (`nDOFs × nb`; `nothing` when the seed moves no link, and then `P = Tᵀ rhs`),
`c = K u − F` the link forces (`force`), `K = model.S` (the factor's matrix: the
sensitivities refuse a K_G or excluded shells). Then `du = T du_r + δ`.
"""
function _reduce_moved(f::StiffnessFactor, model::Model, rhs::AbstractMatrix{Float64}, moves,
                       X::AbstractMatrix{Float64}, force)
    G = f._G
    (isempty(moves) || G === nothing) && return _reduce(_reduction(f), rhs), nothing
    # a seed that moves a link moves a linked node, so `_link_terms` built the force
    force === nothing && throw(ArgumentError("sensitivity: internal: a moved link without its link forces"))
    δ = _link_delta!(zeros(model.nDOFs, size(rhs, 2)), model, moves, X)
    P = transpose(G) * (rhs .- model.S * δ)
    _link_dGt!(P, model, moves, force, -1.0)
    return P[f._dofs, :], δ
end

"""
    _sensitivity_state(model, f, u, seeds) -> (ctx, lidx, buf, lt)

The checks and contexts of a sensitivity call on the caller's factor `f` and solution
`u` (docs/solve_plan.md §2.3, §2.6): the model is processed; `f` is a factor of the
model's stiffness on its solve DOFs (`factor_stiffness(model)`: through the model's rigid
links when they tie DOFs, proposal 0061 §4; no geometric stiffness, shells kept, no
`hold`); `u` has every DOF; the loads are those assembled and
`model.u` was solved from them (`_check_stored_loads`). `f` itself (model, generation,
record) is checked by `_check_consumer_factor` just before its first back-substitution, after
the per-element and per-load checks, so those name a stale element or load first. Returns
the contexts, one set of dual frame-kernel buffers (`_FrameKBuffers`) reused for every
element, and the link terms (`_link_terms`). The load index is built only when a seed can move a load (`_may_touch_loads`).
"""
function _sensitivity_state(model, f::StiffnessFactor, u::Vector{Float64}, seeds)
    _require_tangent_backend()
    model._processed || throw(ArgumentError("sensitivity: process! the model first."))
    _check_sens_factor(f, "sensitivity")
    length(u) == model.nDOFs || throw(DimensionMismatch(
        "sensitivity: u has length $(length(u)); the model has $(model.nDOFs) DOFs."))
    _check_stored_loads(model)
    lidx = any(_may_touch_loads, seeds) ? _LoadIndex(model.loads) : nothing
    # One dual frame-kernel buffer set per call, reused for every element (serial loop).
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    lt = _link_terms(model, f, reshape(u, :, 1), () -> reshape(model._P .- model._Pf, :, 1), seeds)
    return _SensContext(model.nodes, _sens_elements(model)), lidx, buf, lt
end

"""
    displacement_tangent(model, f::StiffnessFactor, u::Vector{Float64},
                         seeds::AbstractVector{ParameterSeed}) -> Matrix{Float64}

Tangent-mode sensitivities du/dp of a solved `Model`: column j is
du/dp_j over all `nDOFs` (zero on fixed DOFs), from

    K du/dp_j = dF/dp_j − (dK/dp_j) u,

with F = P − Pf over `model.loads` (nodal loads and the fixed-end forces of element
loads). With rigid links in `model.links` (proposal 0061 §4) K is the reduced
`K_r = TᵀKT` of the factor: `K_r du_r = Tᵀ(dF/dp_j − (dK/dp_j) u − Kδ) − dTᵀc` and
`du = T du_r + δ`, where `δ = dT u_r` and `c = K u − F` (the link forces) are nonzero only
for a node seed that moves a link's slave relative to its master (§4.2; `dT` from the
offset's own derivative). The derivative is of the model at its current links.

Near-rigid clusters (proposal 0107 §5.2) that the decision pass solves at `u` have their
block elements' terms formed in 256 bits from the block's local solve, condensed onto the
block's boundary before the solve, and du on the cluster's unknowns re-formed in 256 bits
after it; a seed that moves a rigid link on such a block throws `AsapAnalysisError`
(`:recovery`). The basis methods and the adjoints do the same.

The result is the derivative at the solved state the caller passes: `f` a factor of the
model's stiffness (`factor_stiffness(model)`, through its links; no `K_G`, shells kept) and `u`
(m, rad; all `nDOFs`) the solution on it of the assembled loads, as
`full_displacements(f, solve(f, load_matrix(model, f, [model.loads])))` (one multi-RHS
back-substitution on `f`; no new factorisation). Only the
elements a seed touches are checked for stale stiffness, so after any change to the
model, re-process, re-solve and refactor before calling this. Requires `using
ForwardDiff`. Throws for the unsupported load cases listed in `_dF_load` (each names the
load), for seeds that name objects not in the model, and for seeds on unsupported
elements. It also throws when the stored state does not match the current model:
- a seeded element's stored stiffness differs from its current geometry and properties;
- a moved load's nodal forces, recomputed at the current node positions, differ from
  those assembled from its element's stored geometry;
- a load changed after `model._P` / `model._Pf` were assembled, or `model.u` was not solved
  from the current load assembly (`_check_stored_loads`, on every call);
- `f` is not usable with `model` (`_check_consumer_factor`: another model, a stiffness or
  DOF-set change since factoring, a deepcopy, or an edit since factoring or one no `update!`/`process!` has covered (the edit log, 0060)), or is not of the free-DOF stiffness alone.
"""
function displacement_tangent(model::Model, f::StiffnessFactor,
                              u::Vector{Float64}, seeds::AbstractVector{ParameterSeed})
    ctx, lidx, buf, lt = _sensitivity_state(model, f, u, seeds)
    st = _known_unflagged(model, u) ? nothing :
        _sens_state(model, f, reshape(u, :, 1), reshape(model._P .- model._Pf, :, 1), nothing, "displacement_tangent")
    rhs = zeros(model.nDOFs, length(seeds))
    sds = st === nothing ? _NO_SDS : Any[]
    for (j, s) in enumerate(seeds)
        _foreach_rhs(ctx, lidx, s, u, buf; skip = st === nothing ? _NO_SKIP : st.skip) do gid, v, _
            @views rhs[gid, j] .+= v                  # dF/dp − (dK/dp) u
        end
        st === nothing && continue                    # 0107 §5.2: the block terms in 256 bits
        sd = _sens_seed(model, st, s, view(rhs, :, j:j), buf)
        _sens_add_rhs!(view(rhs, :, j:j), st, sd)
        push!(sds, sd)
    end
    _check_consumer_factor(f, model, "displacement_tangent")
    if st === nothing && (lt === nothing || all(isempty, lt.moves))
        return _expand(_reduction(f), solve(f, _reduce(_reduction(f), rhs)), model.nDOFs)     # du = T K_r⁻¹ Tᵀ rhs
    end
    du = zeros(model.nDOFs, length(seeds))
    x = reshape(u, :, 1)
    for j in eachindex(seeds)                       # du = T K_r⁻¹ (Tᵀ(rhs − Kδ) − dTᵀc) + δ (§4.2)
        moves = _moves(lt, j)
        st === nothing || _check_sens_moves(model, st, moves, "displacement_tangent")
        P, δ = _reduce_moved(f, model, view(rhs, :, j:j), moves, x, lt === nothing ? nothing : lt.force)
        st === nothing || _sens_condense!(P, st, sds[j])
        dz = solve(f, P)
        st === nothing || _sens_solve_U!(dz, st, [x.vU for x in sds[j]], i -> st.pos[i], true)
        du[:, j] = _expand(_reduction(f), dz, model.nDOFs)
        δ === nothing || (du[:, j] .+= view(δ, :, 1))
    end
    return du
end

"""
    displacement_tangent(model, f::StiffnessFactor, U::StridedMatrix{Float64}, basis,
                         seeds::AbstractVector{ParameterSeed};
                         delta::Union{Nothing, Array{Float64, 3}} = nothing) -> Array{Float64, 3}

Tangent-mode sensitivities of the pure-path displacements (0010 §3.3, Register A-9 G2):
`dU[:, b, j]` is dU[:, b]/dp_j on the solve DOFs `f._dofs`, `length(f._dofs) × nb × ns`,
for `U = solve(f, load_matrix(model, f, basis))`, from

    K dU[:, b]/dp_j = Tᵀ(dF_b/dp_j − (dK/dp_j) u_b),

(`Tᵀ x = x[dofs]` without links; with links `K = TᵀKT`, 0061 §4.1, and for a seed that moves
a link's slave relative to its master the terms `−TᵀKδ − dTᵀc` of §4.2; `dU` is then the
derivative of the retained DOFs, `du = T dU + δ`),

with `u_b = full_displacements(f, U)[:, b]` and F_b = P − Pf over basis column `b`'s
loads (not `model.loads`: nothing is read from `model.u` or the load assembly). One dual
evaluation of `dK_e` per touched element and seed serves every column; one multi-RHS
back-substitution on `f` per seed. Same seeds, factor requirements (the free-DOF
stiffness alone) and per-element and per-load checks as the single-case method; a seeded
load must be in some basis column. Throws `DimensionMismatch` on the size of `U`, and
`ArgumentError` for what `load_matrix` refuses.

`delta`, when given (`nDOFs × length(basis) × length(seeds)`, m and rad), is overwritten
with δ = dT u_b (register A-758): nonzero only at the tied slave translations of the links
a seed moves relative to their masters, zero otherwise. The full derivative of basis column
`b` is then exact: `full_displacements(f, dU[:, :, j]) .+ delta[:, :, j]`. Without it the
expansion `full_displacements(f, dU[:, :, j])` omits δ. `dU` is the same either way.
"""
function displacement_tangent(model::Model, f::StiffnessFactor,
                              U::StridedMatrix{Float64},
                              basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                              seeds::AbstractVector{ParameterSeed};
                              delta::Union{Nothing, Array{Float64, 3}} = nothing)
    delta === nothing || size(delta) == (model.nDOFs, length(basis), length(seeds)) ||
        throw(DimensionMismatch("displacement_tangent: delta has size $(size(delta)); it must be " *
                                "(nDOFs, length(basis), length(seeds)) = " *
                                "$((model.nDOFs, length(basis), length(seeds)))."))
    rhs, X, lt, cl = _basis_tangent_rhs(model, f, U, basis, seeds, "displacement_tangent")
    delta === nothing || fill!(delta, 0.0)
    dU = Array{Float64}(undef, length(f._dofs), length(basis), length(seeds))
    for j in eachindex(seeds)                    # K_r dU = Tᵀ(rhs − Kδ) − dTᵀc (0061 §4)
        P, δ = _reduce_moved(f, model, view(rhs, :, :, j), _moves(lt, j), X,
                             lt === nothing ? nothing : lt.force)
        cl === nothing || _sens_condense!(P, cl.st, cl.sds[j])           # 0107 §5.2
        dU[:, :, j] = solve(f, P)
        cl === nothing || _sens_solve_U!(view(dU, :, :, j), cl.st, [x.vU for x in cl.sds[j]], i -> cl.st.pos[i], true)
        (delta === nothing || δ === nothing) || (delta[:, :, j] .= δ)    # du = T dU + δ
    end
    return dU
end

"""
    _basis_tangent_rhs(model, f, U, basis, seeds, who; clusters) -> (rhs, X, lt, cl)

`rhs[:, b, j] = dF_b/dp_j − (dK/dp_j) u_b` over all `nDOFs`, unprojected (the right-hand
sides of [`displacement_tangent`](@ref)'s basis method; [`demand_tangent`](@ref) reads its
restrained rows for the reaction partials and the slaves' rows for the cut link terms),
after the checks named there, with `X = full_displacements(f, U)` and the link terms `lt`
(`_link_terms`). On the solved clusters of 0107 (`clusters`, a map's `_clusters`, or found
from `U` when `nothing`) the block elements' terms are the 256-bit ones (`_sens_seed`); `cl`
holds the clusters and each seed's pass (`nothing` without clusters).
"""
function _basis_tangent_rhs(model::Model, f::StiffnessFactor,
                            U::StridedMatrix{Float64},
                            basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                            seeds::AbstractVector{ParameterSeed}, who::String; clusters = nothing)
    X, ctx, lidxs, buf, lt = _basis_sens_setup(model, f, U, basis, seeds, who)
    st = _sens_state(model, f, X, basis, clusters, who)
    rhs = zeros(model.nDOFs, length(basis), length(seeds))
    sds = st === nothing ? _NO_SDS : Any[]
    for (j, s) in enumerate(seeds)
        _foreach_basis_rhs(ctx, lidxs, s, X, buf; skip = st === nothing ? _NO_SKIP : st.skip) do gid, v, b
            if b === nothing
                @views rhs[gid, :, j] .+= v           # −(dK/dp) u, every column at once
            else
                @views rhs[gid, b, j] .+= v           # dF_b/dp
            end
        end
        st === nothing && continue                    # 0107 §5.2: the block terms in 256 bits
        _check_sens_moves(model, st, _moves(lt, j), who)
        sd = _sens_seed(model, st, s, view(rhs, :, :, j), buf)
        _sens_add_rhs!(view(rhs, :, :, j), st, sd)
        push!(sds, sd)
    end
    return rhs, X, lt, st === nothing ? nothing : (st = st, sds = sds)
end

"""
    _basis_sens_setup(model, f, U, basis, seeds, who) -> (X, ctx, lidxs, buf, lt)

The checks of the basis-path sensitivities (the basis methods of
[`displacement_tangent`](@ref) and [`displacement_adjoint`](@ref)) and what their term
loop reads: `X = full_displacements(f, U)`, the element context, one `_LoadIndex` per
basis column (`nothing` when no seed can move a load) and the dual kernel buffers.
"""
function _basis_sens_setup(model::Model, f::StiffnessFactor,
                           U::StridedMatrix{Float64},
                           basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                           seeds::AbstractVector{ParameterSeed}, who::String)
    _require_tangent_backend()
    model._processed || throw(ArgumentError("$who: process! the model first."))
    _check_sens_factor(f, who)
    _check_consumer_factor(f, model, who)
    nb = length(basis)
    size(U) == (length(f._dofs), nb) || throw(DimensionMismatch(
        "$who: U is $(size(U)); expected $((length(f._dofs), nb)) (solve DOFs × basis columns)."))
    for (b, loads) in enumerate(basis), load in loads
        _check_basis_load(model, load, b, who)
    end
    lidxs = any(_may_touch_loads, seeds) ? [_LoadIndex(loads) for loads in basis] : nothing
    for s in seeds, (ld, _) in s.loads                # a seed with loads makes `lidxs` (`_may_touch_loads`)
        any(lidx -> haskey(lidx.pos, ld), lidxs) || throw(ArgumentError(
            "ParameterSeed: a seeded $(nameof(typeof(ld))) is not a load of any basis column."))
    end
    X = full_displacements(f, U)
    ctx = _SensContext(model.nodes, _sens_elements(model))
    buf = _FrameKBuffers(typeof(_tangent_number(0.0, 0.0)))
    lt = _link_terms(model, f, X, () -> _basis_loads(model, basis), seeds)
    return X, ctx, lidxs, buf, lt
end

"""`p_b − pf_b` of every basis column over all `nDOFs` (`_basis_rhs!`, unprojected)."""
function _basis_loads(model::Model, basis)
    p = Vector{Float64}(undef, model.nDOFs); pf = similar(p); buf = Vector{Float64}(undef, 12)
    F = zeros(model.nDOFs, length(basis))
    for (b, loads) in enumerate(basis)
        F[:, b] = _basis_rhs!(p, pf, loads, buf, nothing)
    end
    return F
end

"""
    _foreach_basis_rhs(g, ctx, lidxs, s, X, buf)

Seed `s`'s right-hand sides `dF_b/dp − (dK/dp) u_b` of every basis column, term by term,
the one body of the basis tangent and adjoint: `g(gid, v, nothing)` with `v` an
element's −(dK_e/dp) u block for every column at once (|gid| × nb), then `g(gid, v, b)`
with `v` one load's dF/dp for column `b`.
"""
function _foreach_basis_rhs(g, ctx::_SensContext, lidxs, s::ParameterSeed,
                            X::Matrix{Float64}, buf::_FrameKBuffers; skip::IdSet{AbstractElement} = _NO_SKIP)
    _foreach_rhs(ctx, nothing, s, X, buf; skip) do gid, v, _
        g(gid, v, nothing)
    end
    lidxs === nothing && return nothing
    idx = _SeedIndex(s)
    for (b, lidx) in enumerate(lidxs)
        _check_zone_seeds(lidx, s, idx)
        for k in _touched_loads(lidx, s; strict = false)
            load = lidx.loads[k]
            _dF_load(load, idx, get(idx.loads, load, _ZERO_LOAD_SEED)) do gid, v, _
                g(gid, v, b)
            end
        end
    end
    return nothing
end

"""
    displacement_adjoint(model, f::StiffnessFactor, u::Vector{Float64}, dJdu::AbstractVector,
                         seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}

Adjoint-mode sensitivities of a scalar output J(u) of a solved `Model`:
entry j is the part of dJ/dp_j that flows through u,

    K λ = ∂J/∂u,      dJ/dp_j = λᵀ (dF/dp_j − (dK/dp_j) u),

with F = P − Pf over `model.loads` (with links: `K_r λ_r = Tᵀ ∂J/∂u`, `λ = T λ_r`, and for
a seed that moves a link's slave relative to its master `− c_λᵀδ − cᵀδ_λ`,
`c_λ = K λ − ∂J/∂u`, `δ = dT u_r`, `δ_λ = dT λ_r`; 0061 §4.1, §4.2). `dJdu` is ∂J/∂u over all `nDOFs`; its fixed-DOF
entries do not matter (u is fixed there). An explicit dependence of J on p (∂J/∂p) is not
included: add it. Same `f`, `u`, requirements and errors as
[`displacement_tangent`](@ref). It is the basis method below on the one column
`model.loads`, with `u` on the solve DOFs (u is zero on the fixed DOFs, as every linear
solve writes it), after the checks that `u` belongs to the loads as assembled now (one
adjoint body); a seeded load outside `model.loads` is refused as "not a load of any basis
column".
"""
function displacement_adjoint(model::Model, f::StiffnessFactor,
                              u::Vector{Float64}, dJdu::AbstractVector{<:Real},
                              seeds::AbstractVector{ParameterSeed})
    length(dJdu) == model.nDOFs || throw(DimensionMismatch(
        "displacement_adjoint: dJdu has length $(length(dJdu)); the model has $(model.nDOFs) DOFs."))
    length(u) == model.nDOFs || throw(DimensionMismatch(
        "sensitivity: u has length $(length(u)); the model has $(model.nDOFs) DOFs."))
    model._processed || throw(ArgumentError("sensitivity: process! the model first."))
    _check_stored_loads(model)
    # u_r = u[dofs] (G is the identity on retained DOFs); ∂J/∂u_r = Tᵀ ∂J/∂u (0061 §4.1);
    # J reads the full u, so a moved link's δ enters through g (c_λ = Kλ − g, §4.2).
    g = reshape(Vector{Float64}(dJdu), :, 1)
    return first(_basis_adjoint(model, f, reshape(u[f._dofs], :, 1), [model.loads], _reduce(_reduction(f), g),
                                nothing, nothing, f._G === nothing ? nothing : g, seeds,
                                "displacement_adjoint"; clusters = _known_unflagged(model, u) ? _NONE_SOLVED : nothing))
end

"""
    displacement_adjoint(model, f::StiffnessFactor, U::StridedMatrix{Float64}, basis,
                         dJdU::AbstractMatrix, seeds::AbstractVector{ParameterSeed})
        -> Vector{Float64}

Adjoint-mode sensitivities of a scalar J of the pure-path displacements
`U = solve(f, load_matrix(model, f, basis))` (solve DOFs × basis columns), with
`dJdU = ∂J/∂U` of the same size: entry j is the part of dJ/dp_j that flows through U,

    K λ_b = ∂J/∂u_b,      dJ/dp_j = Σ_b λ_bᵀ (dF_b/dp_j − (dK/dp_j) u_b),

`u_b = full_displacements(f, U)[:, b]`, F_b = P − Pf over basis column `b`'s loads.
With rigid links K is `K_r = TᵀKT` and `λ_b = T K_r⁻¹ ∂J/∂U[:, b]` (0061 §4.1); `J` is a
function of `U`, the retained DOFs. One multi-RHS back-substitution on `f` gives every λ_b; each seed's right-hand sides are
then accumulated term by term against λ (`_foreach_basis_rhs`, the terms of the basis
`displacement_tangent`), with no `nDOFs × nb × ns` array. So one call serves one scalar
output for every seed (for example one recovered force against a magnitude seed on each
member's load), where the tangent serves one seed for every output. An explicit
dependence of J on p is not included: add it (for a recovered member force, the
member-load term on the row's own element, `RecoveryMap.C`). Same seeds, requirements
and errors as the basis `displacement_tangent`; `DimensionMismatch` when `dJdU` is not
the size of `U`.
"""
function displacement_adjoint(model::Model, f::StiffnessFactor, U::StridedMatrix{Float64},
                              basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                              dJdU::AbstractMatrix{<:Real}, seeds::AbstractVector{ParameterSeed})
    return first(_basis_adjoint(model, f, U, basis, dJdU, nothing, nothing, nothing, seeds,
                                "displacement_adjoint"))
end

"""
    _basis_adjoint(model, f, U, basis, dJdU, Wres, Wfull, μ, seeds, who; clusters) -> (g, X, lt, cl)

The body of the basis `displacement_adjoint`: `Λ = T([K_r⁻¹ dJdU] − Wres) − Wfull`
(`K_r⁻¹ dJdU` on the solve DOFs, zero on fixed DOFs; `T` the expansion, 0061 §4.1) contracted
with each seed's full right-hand sides (`_foreach_basis_rhs`). `Wres` (`nDOFs × nb`) weighs
the projected right sides `Tᵀ rhs`: the reaction rows of `demand_adjoint`, at restrained
DOFs, so `T` maps them as it maps `λ`. `Wfull` weighs the unprojected right sides: the
link terms of `:cut` rows (0061 §5.4). `nothing` for none. `μ` (`nDOFs × nb`, read at
tied slave DOFs) weighs the full displacements beyond `U`: `∂J/∂u` of the single method,
`R_depᵀW` of `demand_adjoint`. For a seed that moves a link (0061 §4.2) each column adds
`−c_λᵀδ − cᵀ dT Λ'`, `c_λ = K T λ_r − μ`, `δ = dT u_r`, `Λ' = λ_r − Wres` (`dT` reads the
masters' rotations, retained DOFs). On the solved clusters of 0107 (`clusters`, or found from
`U`) the weights are condensed onto each block's boundary, λ on U is re-formed in 256 bits and
the block elements' terms are the 256-bit ones (§5.2). Returns the derivatives, the setup's
`X`, the link terms and `cl` (the clusters and each seed's pass, or `nothing`).
"""
function _basis_adjoint(model::Model, f::StiffnessFactor, U::StridedMatrix{Float64},
                        basis, dJdU::AbstractMatrix{<:Real},
                        Wres::Union{Nothing, Matrix{Float64}}, Wfull::Union{Nothing, Matrix{Float64}},
                        μ::Union{Nothing, Matrix{Float64}},
                        seeds::AbstractVector{ParameterSeed}, who::String; clusters = nothing)
    X, ctx, lidxs, buf, lt = _basis_sens_setup(model, f, U, basis, seeds, who)
    size(dJdU) == size(U) || throw(DimensionMismatch(
        "$who: dJdU is $(size(dJdU)); expected $(size(U)) (the size of U)."))
    st = _sens_state(model, f, X, basis, clusters, who)
    w = Matrix{Float64}(dJdU)
    wU = st === nothing ? nothing : _sens_condense!(w, st)                # 0107 §5.2
    Λr = zeros(model.nDOFs, length(basis))           # λ_r placed, zero on fixed DOFs
    Λr[f._dofs, :] = solve(f, w)
    λU = (st === nothing || wU === nothing) ? nothing : _sens_solve_U!(Λr, st, wU, identity, false)
    Λ1 = Wres === nothing ? Λr : Λr .- Wres          # Λ'
    G = f._G
    Λ = G === nothing ? Λ1 : Matrix(G * Λ1)          # λ = T λ_r (0061 §4.1)
    Wfull === nothing || (Λ .-= Wfull)
    cλ = nothing                                     # (d, b) -> (K T λ_r − μ)[d, b]
    if G !== nothing && lt !== nothing && any(!isempty, lt.moves)
        cλ = _link_force(model.S, Matrix(G * Λr), μ === nothing ? zeros(model.nDOFs, length(basis)) : μ)
    end
    out = zeros(length(seeds))
    sds = st === nothing ? _NO_SDS : Any[]
    keep = st !== nothing                            # the load terms Fd (0107), else empty
    Fd = keep ? zeros(model.nDOFs, length(basis)) : _NO_FD
    for (j, s) in enumerate(seeds)
        acc = Ref(0.0)
        fill!(Fd, 0.0)
        _foreach_basis_rhs(ctx, lidxs, s, X, buf; skip = st === nothing ? _NO_SKIP : st.skip) do gid, v, b
            acc[] += b === nothing ? dot(view(Λ, gid, :), v) : dot(view(Λ, gid, b), v)
            (keep && b !== nothing) && (@views Fd[gid, b] .+= v)
        end
        moves = _moves(lt, j)
        if st !== nothing
            _check_sens_moves(model, st, moves, who)
            sd = _sens_seed(model, st, s, Fd, buf)
            acc[] += _sens_adjoint_terms(st, sd, Λ, λU)
            push!(sds, sd)
        end
        isempty(moves) || (acc[] += _link_adjoint_terms(model, moves, X, Λ1, cλ, lt.force))
        out[j] = acc[]
    end
    return out, X, lt, st === nothing ? nothing : (st = st, sds = sds)
end

"""`−Σ_b [c_λ,bᵀ (dT u_r)_b + c_bᵀ (dT Λ')_b]` over a seed's moved links (0061 §4.2): each
link's tied slave translations only, `(dT x)_B = θ_A(x) × dr`."""
function _link_adjoint_terms(model::Model, moves, X::Matrix{Float64}, Λ1::Matrix{Float64}, cλ, force)
    v = 0.0
    for (k, dr) in moves
        l = model.links[k]
        gA = l.nodeA.globalID; gB = l.nodeB.globalID
        for b in axes(X, 2)
            δu = _link_dtx(X, gA, b, dr)
            δλ = _link_dtx(Λ1, gA, b, dr)
            for i in 1:3
                l.release[i] && continue
                v -= cλ(gB[i], b) * δu[i] + force(gB[i], b) * δλ[i]
            end
        end
    end
    return v
end

"""
    compliance_gradient(model, f::StiffnessFactor, U, basis, seeds) -> Matrix{Float64}

Derivatives of the compliances `c_b = F_bᵀ u_b` of the pure-path displacements
`U = solve(f, load_matrix(model, f, basis))` (one per basis column; the value is
`vec(sum(load_matrix(model, f, basis) .* U; dims = 1))`), `nb × ns`:

    dc_b/dp_j = 2 u_bᵀ dF_b/dp_j − u_bᵀ (dK/dp_j) u_b

(c = uᵀKu at equilibrium; the output is self-adjoint, λ_b = u_b, so no solve; a seed that
moves a link's slave relative to its master adds `− 2 δᵀc`, `δ = dT u_r`, `c = Ku − F` the
link forces, 0061 §4.2). Each
seed's terms are those of the basis `displacement_tangent` (`_foreach_basis_rhs`): `dF_b`
weighted by `2u_b`, `−(dK/dp)u_b` by `u_b`. Same seeds, requirements and errors as
the basis `displacement_tangent`.
"""
function compliance_gradient(model::Model, f::StiffnessFactor, U::StridedMatrix{Float64},
                             basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                             seeds::AbstractVector{ParameterSeed})
    X, ctx, lidxs, buf, lt = _basis_sens_setup(model, f, U, basis, seeds, "compliance_gradient")
    nb = length(basis)
    out = zeros(nb, length(seeds))
    for (j, s) in enumerate(seeds)
        for (k, dr) in _moves(lt, j)                 # −2 δᵀc of a seed that moves a link (0061 §4.2)
            l = model.links[k]
            gA = l.nodeA.globalID; gB = l.nodeB.globalID
            for b in 1:nb
                δu = _link_dtx(X, gA, b, dr)
                for i in 1:3
                    l.release[i] || (out[b, j] -= 2 * δu[i] * lt.force(gB[i], b))
                end
            end
        end
        _foreach_basis_rhs(ctx, lidxs, s, X, buf) do gid, v, b
            if b === nothing                         # −(dK/dp)·u, every column
                for c in 1:nb
                    out[c, j] += dot(view(X, gid, c), view(v, :, c))
                end
            else                                     # dF_b/dp
                out[b, j] += 2 * dot(view(X, gid, b), v)
            end
        end
    end
    return out
end

# -----------------------------------------------------------------------------
# condense_floor (plan §2.2)
# -----------------------------------------------------------------------------

"""
    condense_floor_tangent(fc::FloorCondensation, elements, seeds::AbstractVector{ParameterSeed})
        -> Vector{Matrix{Float64}}

dS/dp_j of a floor condensation `fc`, from `condense_floor(model, retained; factor = α)`
or `scaled_floor_stiffness(model, retained, α)`; `elements` are its `model.shell_elements`. With W = K_ii⁻¹ K_ib and K_ii
symmetric,

    dS/dp = dK_bb − dK_ibᵀ W − Wᵀ dK_ib + Wᵀ dK_ii W  =  Zᵀ dK Z,    Z = [I; −W]

(differentiate S = K_bb − K_ibᵀ K_ii⁻¹ K_ib, using d(K_ii⁻¹) = −K_ii⁻¹ dK_ii K_ii⁻¹).
W comes from the factor `fc._F` held by `fc` (|b| back-substitutions, no new
factorisation); dK is assembled from dual evaluations of `_floor_element_K!` over the
elements each seed touches, and only the rows of Z at their DOFs enter the product.

Seeds: floor node coordinates (horizontal floors only, and in-plane: dz = 0),
`ShellTri3` membrane stiffness A (the other section seeds do not enter the in-plane
condensation), and `factor` (dα/dp). K is linear in α, so S is
homogeneous of degree one in α and dS/dα = S(1).

On a floor with rigid links (`fc.T`, `condense_floor(model, …)`), dS = (TZ)ᵀ dK (TZ): T
does not depend on section or factor seeds; coordinate seeds, which can move it, throw
(register A-770).

Requires `using ForwardDiff`. Throws if `fc` is not the condensation of `elements` at
their current data (checked by recomputing S from `fc._F`), for frame seeds, for
coordinate seeds on a floor with links, and for coordinate seeds on a tilted floor or out
of plane.
"""
function condense_floor_tangent(fc::FloorCondensation, elements::AbstractVector,
                                seeds::AbstractVector{ParameterSeed})
    st = _floor_sens_setup(fc, elements, "condense_floor_tangent")
    out = Vector{Matrix{Float64}}(undef, length(seeds))
    for (j, s) in enumerate(seeds)
        dofs, dKt = _floor_seed_dK(st, elements, s, "condense_floor_tangent")
        Zt = st.Z[dofs, :]
        dS = transpose(Zt) * (dKt * Zt)
        s.factor == 0 || (dS .+= s.factor .* st.S1)
        @inbounds for c in axes(dS, 2), q in 1:(c - 1)       # symmetric analytically
            v = 0.5 * (dS[q, c] + dS[c, q]); dS[q, c] = v; dS[c, q] = v
        end
        out[j] = dS
    end
    return out
end

"""
    condense_floor_adjoint(fc::FloorCondensation, elements, W::AbstractMatrix,
                           seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}

Adjoint of [`condense_floor_tangent`](@ref): entry j is `⟨W, dS/dp_j⟩ = Σ W ⊙ dS/dp_j` for
a weight `W` the size of `fc.S` (boundary DOFs × boundary DOFs), the derivative of the
scalar `⟨W, S⟩` for every seed at once. With Z = [I; −K_ii⁻¹K_ib] and dS = r·Zᵀ dK Z
(+ the factor term),

    ⟨W, dS/dp⟩ = r·⟨Z W Zᵀ, dK/dp⟩ + (dα/dp)·⟨W, S(1)⟩

(`dK` and `S(1)` are symmetric, so `W` need not be; the tangent's symmetrisation of `dS`
changes nothing here), summed over the DOFs each seed touches: `Z·W` is formed once, then each seed costs the
touched block of `dK` (`_floor_seed_dK`, shared with the tangent) and its contraction,
without the boundary × boundary product of the tangent. Same seeds, requirements and
errors as `condense_floor_tangent`; `DimensionMismatch` when `W` is not `size(fc.S)`.
"""
function condense_floor_adjoint(fc::FloorCondensation, elements::AbstractVector,
                                W::AbstractMatrix{<:Real}, seeds::AbstractVector{ParameterSeed})
    who = "condense_floor_adjoint"
    size(W) == size(fc.S) || throw(DimensionMismatch(
        "$who: W is $(size(W)); expected $(size(fc.S)) (the boundary DOFs of fc)."))
    st = _floor_sens_setup(fc, elements, who)
    Wf = Matrix{Float64}(W)
    ZW = st.Z * Wf
    wS1 = dot(Wf, st.S1)
    out = zeros(length(seeds))
    for (j, s) in enumerate(seeds)
        dofs, dKt = _floor_seed_dK(st, elements, s, who)
        M = view(ZW, dofs, :) * transpose(view(st.Z, dofs, :))   # (Z W Zᵀ) on the touched DOFs
        out[j] = dot(M, dKt) + s.factor * wS1
    end
    return out
end

"""The setup of `condense_floor_tangent` and `condense_floor_adjoint`: the topology,
`Z = [I; −W]` from the held factor, the check of `fc` against `elements` now, `S(1)`, and
the scratch the per-seed `dK` needs."""
function _floor_sens_setup(fc::FloorCondensation, elements::AbstractVector, who::String)
    _require_tangent_backend()
    _check_floor_edits(fc, who)
    nodes, _, conn, coords = _floor_topology(elements)
    (length(nodes) == length(fc.nodes) && all(a === b for (a, b) in zip(nodes, fc.nodes))) ||
        throw(ArgumentError("$who: `elements` are not the floor `fc` was condensed from."))
    rel = coords .- coords[:, 1]       # the floor kernel uses coordinate differences only
    α = fc.factor
    e1, e2 = fc.e1, fc.e2
    bd, id = fc._bdofs, fc._idofs
    nb = length(bd)
    n = 2 * length(nodes)

    # Z = [I; −W] over the reduced coordinates, W = K_ii⁻¹ K_ib from the held factor, then
    # carried to the floor DOFs by the link map (q = T z; dT = 0 for the seeds taken here).
    Zr = zeros(fc.T === nothing ? n : size(fc.T, 2), nb)
    for (p, g) in enumerate(bd)
        Zr[g, p] = 1.0
    end
    isempty(id) || (Zr[id, :] .= .-(fc._F \ Matrix(fc._K_ib)))
    Z = fc.T === nothing ? Zr : fc.T * Zr

    # S at α from the elements now, checked against fc (whole floor, once per call).
    As = Matrix{Float64}[_floor_AB(el)[1] for el in elements]
    K = _assemble_floor_membrane(rel, conn, As, α, e1, e2)
    S_now = transpose(Z) * (K * Z)
    S_now .= 0.5 .* (S_now .+ transpose(S_now))
    norm(S_now .- fc.S) <= _SENS_PRIMAL_RTOL * norm(fc.S) || throw(ArgumentError(
        "$who: `fc` is not the condensation of `elements` at their current " *
        "coordinates, properties and factor (relative difference " *
        "$(norm(S_now .- fc.S) / norm(fc.S))). Condense again."))
    T = typeof(_tangent_number(0.0, 0.0))
    return (nodes = nodes, conn = conn, rel = rel, α = α, e1 = e1, e2 = e2, Z = Z,
            S1 = S_now ./ α,          # dS/dα
            ctx = _SensContext(nodes, AbstractElement[elements...]),
            horizontal = fc.normal == (0.0, 0.0, 1.0), linked = fc.T !== nothing, ws = _FloorElemWS(T),
            loc = zeros(Int, n))       # floor DOF → row in the touched block (0 = none)
end

"""The DOFs seed `s` touches and the dense block of `dK/dp` on them, at α (α held)."""
function _floor_seed_dK(st, elements::AbstractVector, s::ParameterSeed, who::String)
    nodes, conn, rel, loc = st.nodes, st.conn, st.rel, st.loc
    isempty(s.frames) || throw(ArgumentError("$who: frame seeds do not apply to a floor."))
    isempty(s.loads) || throw(ArgumentError("$who: load seeds do not apply to a floor stiffness."))
    ks = _touched_elements(st.ctx, s, "floor")
    idx = _SeedIndex(s)
    for (nd, dx) in s.nodes
        dx == _ZERO3 && continue
        st.linked && throw(ArgumentError(
            "$who: coordinate seeds on a floor with rigid links are not built (a move of a " *
            "link node moves the link map, dT ≠ 0; register A-770). Section and factor seeds are."))
        st.horizontal || throw(ArgumentError(
            "$who: coordinate seeds are supported on horizontal floors " *
            "only (a tilted floor's in-plane axes move with its nodes)."))
        dx[3] == 0 || throw(ArgumentError(
            "$who: the seed moves the node at $(_fmt_xyz(nd)) out of " *
            "the floor plane (dz ≠ 0); the condensation is defined for a planar floor only."))
    end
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
            "$who: element $k is a $(typeof(el)); derivatives are " *
            "implemented for ShellTri3 floors only."))
        tri = conn[k]
        dX = ntuple(a -> _seed_of(idx, nodes[tri[a]]), 3)
        dsh = get(idx.shells, el, _ZERO_SHELL_SEED)
        rel_e = [_tangent_number(rel[c, tri[a]], dX[a][c]) for c in 1:3, a in 1:3]
        (xe, _, ze), _, _ = _shell_axes(ntuple(a -> (rel_e[1, a], rel_e[2, a], rel_e[3, a]), 3)...)
        A = _element_section(el, xe, ze, _dual_section(el, dsh)).A
        Kf = _floor_element_K!(st.ws, rel_e, (1, 2, 3), A, st.α, st.e1, st.e2)
        @inbounds for b in 1:3, sb in 1:2, a in 1:3, sa in 1:2
            dKt[loc[2tri[a] - 2 + sa], loc[2tri[b] - 2 + sb]] +=
                _tangent_part(Kf[2a - 2 + sa, 2b - 2 + sb])
        end
    end
    loc[dofs] .= 0
    return dofs, dKt
end
