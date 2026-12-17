# =============================================================================
# Which fields are inputs, and the one `setproperty!` that records their writes
# (proposal 0060 §2.2, §2.3)
# =============================================================================

"""The model input types whose field writes are tracked (0060 §2.2)."""
const _Tracked = Union{Node, Element, ShellTri3, Spring, RigidLink, NodeForce, NodeMoment,
                      LineLoad, PointLoad, TributaryLoad, AreaLoad}

# The field table. `_inputs(T)`: each input field and the level an edit of it needs (the
# cheapest `update!` that covers it; `_REFUSED` for a field that cannot be assigned).
# `_derived(T)`: every other field (derived state Asap writes, labels, the log). Every
# field of every tracked type is in exactly one of the two (test/edit_log/test_edit_log.jl).
const _REFUSED = -1

_inputs(::Type{Node}) = (position = _GEOMETRY, dof = _TOPOLOGY)
_derived(::Type{Node}) = (:nodeID, :globalID, :reaction, :displacement, :id, :_log)

_inputs(::Type{<:Element}) = (section = _VALUES, eccentricity = _VALUES, Ψ = _GEOMETRY,
                              nodeStart = _TOPOLOGY, nodeEnd = _TOPOLOGY)
_derived(::Type{<:Element}) = (:elementID, :globalID, :length, :K, :Q, :R, :LCS, :forces,
                               :id, :_log)

# Shell fields as of the stiffness-form section (16 Dec 2026): `global_K!`, which
# `update!(model; values_only = true)` reruns (`_recompute_shell_K!`), reads `section`,
# `drilling_scale`, `material_axis` and `reference_normal`. The A-44 attachment check that
# reads `membrane_only` runs only in the full `update!` branch. (`.M` is built only by
# `process!`, and nothing reads it: `modal_analysis` assembles the mass from the fields.)
_inputs(::Type{ShellTri3}) = (section = _VALUES, drilling_scale = _VALUES,
                              material_axis = _VALUES, reference_normal = _VALUES,
                              membrane_only = _FULL, nodes = _TOPOLOGY)
_derived(::Type{ShellTri3}) = (:elementID, :globalID, :area, :K, :Br, :M, :R, :LCS,
                               :ecoords_e, :id, :_log)

# `_update_S_values!` re-adds every spring at its node's `globalID`.
_inputs(::Type{Spring}) = (node = _VALUES, stiffness = _VALUES)
_derived(::Type{Spring}) = (:elementID, :globalID, :id, :_log)

# `update!` never reads links: the factor or condensation that captured them refuses.
_inputs(::Type{RigidLink}) = (nodeA = _VALUES, nodeB = _VALUES, release = _VALUES)
_derived(::Type{RigidLink}) = (:elementID, :id, :_log)

# A load's `node`, `element` and `shells` are refused: the fixed-end forces dispatch on
# the load's own release parameter, so a load is moved by building a new one.
_inputs(::Type{<:Union{NodeForce, NodeMoment}}) = (value = _LOADS, node = _REFUSED)
_inputs(::Type{<:LineLoad}) = (value = _LOADS, element = _REFUSED)
_inputs(::Type{<:PointLoad}) = (position = _LOADS, value = _LOADS, element = _REFUSED)
_inputs(::Type{<:TributaryLoad}) = (positions = _LOADS, widths = _LOADS, pressure = _LOADS,
                                    direction = _LOADS, moment_positions = _LOADS,
                                    moments = _LOADS, element = _REFUSED)
_inputs(::Type{AreaLoad}) = (pressure = _LOADS, direction = _LOADS, shells = _REFUSED)
_derived(::Type{<:AbstractLoad}) = (:loadID, :id, :_log)

"""The level of field `f` of `x` (0: not an input). Folds to a constant for a literal `f`."""
@inline _edit_level(x, f::Symbol) = _lookup(_inputs(typeof(x)), f)
@inline _lookup(nt::NamedTuple, f::Symbol) = hasfield(typeof(nt), f) ? getfield(nt, f)::Int : 0

"""
    setproperty!(x, f, v) for the tracked model inputs (0060 §2.3)

A write of an input field runs the field's normaliser (the rule its constructor applies),
stores the result and records the edit in the log of the model that owns `x` (none for an
unowned object). A write of any other field is the plain `setfield!` with `convert`.
"""
@inline function Base.setproperty!(x::_Tracked, f::Symbol, v)
    lv = _edit_level(x, f)
    lv == 0 && return setfield!(x, f, convert(fieldtype(typeof(x), f), v))
    lv == _REFUSED && _refuse_assign(x, f)
    setfield!(x, f, _normalise(x, Val(f), v))
    _mark!(getfield(x, :_log), lv, x, f)
    return v
end

@noinline _refuse_assign(x, f::Symbol) = throw(ArgumentError(
    "$(nameof(typeof(x))) :$(getfield(x, :id)): `$f` cannot be assigned (the fixed-end " *
    "forces and the load's type follow what it is applied to); build a new load instead."))

# Normalisers: the constructor's rules for one field (0060 §2.3). The fallback converts.
@inline _normalise(x, ::Val{f}, v) where {f} = convert(fieldtype(typeof(x), f), v)

_normalise(x::Node, ::Val{:position}, v) = _node_position(v, x.id)
_normalise(x::Node, ::Val{:dof}, v) = _node_dof(v, x.id)

_normalise(x::Element, ::Val{:eccentricity}, v) = _element_eccentricity(v, x.id)

_normalise(x::ShellTri3, ::Val{:drilling_scale}, v) = _shell_drilling_scale(v)
_normalise(x::ShellTri3, ::Val{:material_axis}, v) = _shell_material_axis(v)
_normalise(x::ShellTri3, ::Val{:reference_normal}, v) = _direction3(v, "reference_normal")
function _normalise(x::ShellTri3, ::Val{:section}, v)
    s = convert(ShellSection, v)
    _check_membrane_only(x.membrane_only, s)
    return s
end
function _normalise(x::ShellTri3, ::Val{:membrane_only}, v)
    b = convert(Bool, v)
    _check_membrane_only(b, x.section)
    return b
end

_normalise(x::Spring, ::Val{:stiffness}, v) = _spring_stiffness(v, x.id)

_normalise(x::Union{NodeForce, NodeMoment, LineLoad, PointLoad}, ::Val{:value}, v) =
    _load_value3(v)
_normalise(x::PointLoad, ::Val{:position}, v) = _point_position(v)
_normalise(x::TributaryLoad, ::Val{:positions}, v) = _trib_positions(v, length(x.widths))
_normalise(x::TributaryLoad, ::Val{:widths}, v) = _trib_widths(v, length(x.positions))
_normalise(x::TributaryLoad, ::Val{:direction}, v) = _unit_direction(v, "TributaryLoad")
function _normalise(x::TributaryLoad, ::Val{:moment_positions}, v)
    mp = _Frozen{Float64}(v, :TributaryLoad, :moment_positions)
    _check_moment_profile(x.element, mp, x.moments)
    return mp
end
function _normalise(x::TributaryLoad, ::Val{:moments}, v)
    ms = _Frozen{NTuple{3, Float64}}(v, :TributaryLoad, :moments)
    _check_moment_profile(x.element, x.moment_positions, ms)
    return ms
end
_normalise(x::AreaLoad, ::Val{:direction}, v) = _unit_direction(v, "AreaLoad")
