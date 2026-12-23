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
_derived(::Type{ShellTri3}) = (:elementID, :globalID, :area, :K, :_Br, :M, :R, :LCS,
                               :_ecoords_e, :id, :_log)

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

_note_id(x::_Tracked) = getfield(x, :id)::Symbol
_note_index(x::Node) = getfield(x, :nodeID)::Int
_note_index(x::Union{Element, ShellTri3, Spring, RigidLink}) = getfield(x, :elementID)::Int
_note_index(x::Union{NodeForce, NodeMoment, LineLoad, PointLoad, TributaryLoad, AreaLoad}) =
    getfield(x, :loadID)::Int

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

# =============================================================================
# ModelVector: a model's tracked container (0060 §2.3, decision 4: copy on entry)
# =============================================================================

"""
    ModelVector{T} <: AbstractVector{T}

A model's container (`model.nodes`, `frame_elements`, `shell_elements`, `loads`,
`springs`). It holds its own copy of the vector it was built from (the caller's vector is
not aliased), and every mutating method (`setindex!`, `push!`, `pushfirst!`, `append!`,
`insert!`, `deleteat!`, `pop!`, `popfirst!`, `empty!`, `resize!`, `splice!`) records an
edit at the container's level in the model's edit log, and makes the model's log the log
of each object that enters. Indexing and iteration forward to the wrapped `Vector`.
"""
struct ModelVector{T} <: AbstractVector{T}
    data::Vector{T}
    log::EditLog
    level::Int
    name::Symbol
    function ModelVector{T}(v::AbstractVector, log::EditLog, level::Int, name::Symbol) where {T}
        mv = new{T}(Vector{T}(v), log, level, name)        # copy on entry
        for x in mv.data
            _own_entry!(log, x)
        end
        return mv
    end
end
ModelVector(v::AbstractVector{T}, log::EditLog, level::Int, name::Symbol) where {T} =
    ModelVector{T}(v, log, level, name)

Base.size(v::ModelVector) = size(v.data)
Base.IndexStyle(::Type{<:ModelVector}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(v::ModelVector, i::Int) = v.data[i]
@inline Base.iterate(v::ModelVector, s...) = iterate(v.data, s...)
Base.parent(v::ModelVector) = v.data

"""The container edit: one edit at the container's level, noted as the container."""
@inline _mark_container!(v::ModelVector) =
    _mark!(v.log, v.level, v, v.name)
_note_id(v::ModelVector) = v.name

function Base.setindex!(v::ModelVector, x, i::Int)
    y = convert(eltype(v), x)
    _own_entry!(v.log, y)
    v.data[i] = y
    _mark_container!(v)
    return v
end
function Base.push!(v::ModelVector, xs...)
    for x in xs
        y = convert(eltype(v), x)
        _own_entry!(v.log, y)
        push!(v.data, y)
    end
    _mark_container!(v)
    return v
end
function Base.pushfirst!(v::ModelVector, xs...)
    for x in reverse(xs)
        y = convert(eltype(v), x)
        _own_entry!(v.log, y)
        pushfirst!(v.data, y)
    end
    _mark_container!(v)
    return v
end
function Base.append!(v::ModelVector, xs)
    n = length(v.data)
    append!(v.data, xs)
    for i in n+1:length(v.data)
        _own_entry!(v.log, v.data[i])
    end
    _mark_container!(v)
    return v
end
function Base.insert!(v::ModelVector, i::Integer, x)
    y = convert(eltype(v), x)
    _own_entry!(v.log, y)
    insert!(v.data, i, y)
    _mark_container!(v)
    return v
end
function Base.deleteat!(v::ModelVector, i)
    deleteat!(v.data, i)
    _mark_container!(v)
    return v
end
function Base.pop!(v::ModelVector)
    x = pop!(v.data)
    _mark_container!(v)
    return x
end
function Base.popfirst!(v::ModelVector)
    x = popfirst!(v.data)
    _mark_container!(v)
    return x
end
function Base.empty!(v::ModelVector)
    empty!(v.data)
    _mark_container!(v)
    return v
end
function Base.resize!(v::ModelVector, n::Integer)
    n > length(v.data) && throw(ArgumentError(
        "resize!: a model container ($(v.name)) cannot grow by resize! (the new entries " *
        "would be undefined); push! the objects instead."))
    resize!(v.data, n)
    _mark_container!(v)
    return v
end
function Base.splice!(v::ModelVector, i, ins = Base._default_splice)
    x = splice!(v.data, i, ins)
    for y in v.data
        _own_entry!(v.log, y)
    end
    _mark_container!(v)
    return x
end

"""
    _check_owner_synced(x, who)

A model-free reader of `x` (a shell or element given with a caller's `u`): when a model
owns `x`, that model has no pending edit (0060 §2.7). An unowned `x` is not checked.
"""
@inline function _check_owner_synced(x, who::String)
    log = getfield(x, :_log)
    log === nothing || _check_synced(log, _LOADS, who)
    return nothing
end

"""
    _own_entry!(log, x)

Own an object entering a model container (0060 §2.5): the object, and the element or
shells a load references. Objects of untracked types (a user's own load type) carry no log.
"""
_own_entry!(log::EditLog, x) = nothing
_own_entry!(log::EditLog, x::_Tracked) = (_own!(log, x); nothing)
function _own_entry!(log::EditLog, x::Union{LineLoad, PointLoad, TributaryLoad})
    _own!(log, x)
    _own!(log, x.element)
    return nothing
end
function _own_entry!(log::EditLog, x::AreaLoad)
    _own!(log, x)
    for s in parent(x.shells)
        _own!(log, s)
    end
    return nothing
end
