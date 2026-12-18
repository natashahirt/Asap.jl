# =============================================================================
# Edit tracking: one edit log per model (proposal 0060)
# =============================================================================
#
# Every write to a model input (a node position, a section, a load value, a container
# edit) increments one counter of the model's `EditLog`, the counter of the cheapest
# `update!` that covers it (the level). `update!` and `process!` record the counts they
# covered (`synced`); a reader of derived state compares counts, O(1); a derived object
# (factor, recovery map, condensation) stores the counts at build (`edits`) and compares
# them at use. Writes are caught by one `setproperty!` override over the tracked types
# (tracking.jl), by immutable field values (tuples, `_Frozen`) and by `ModelVector`
# containers. This file holds the log, the read-only vector and the container; it is
# included before the tracked types, which each hold `_log::Union{Nothing, EditLog}`.

# The levels: each `update!` mode covers every level at or below its own (0060 §2.1).
const _LOADS = 1       # update!(model; loads_only = true)
const _VALUES = 2      # update!(model; values_only = true)
const _GEOMETRY = 3    # update!(model; geometry = true)
const _FULL = 4        # update!(model)
const _TOPOLOGY = 5    # process!(model)

"""The call that covers an edit at each level, for messages."""
const _COVERING_CALL = ("update!(model; loads_only = true)",
                        "update!(model; values_only = true)",
                        "update!(model; geometry = true)",
                        "update!(model)",
                        "process!(model)")
const _LEVEL_NAME = ("load", "value", "geometry", "full", "topology")

"""One edit, for messages: the object's type name, its `id`, its index (`nodeID`,
`elementID` or `loadID`; 0 when it has none) and the field written."""
struct _EditNote
    type::Symbol
    id::Symbol
    index::Int
    field::Symbol
end
const _NO_NOTE = _EditNote(:none, :none, 0, :none)

"""
    EditLog

The edit log of one `Model` (proposal 0060): a monotonic count of tracked writes per
update level (`loads`, `values`, `geometry`, `full`, `topology`, levels 1–5), the counts
the last `update!`/`process!` covered (`synced`), and the first edit per level since then
(`first`, message text only). Counters are atomic, so writes from many tasks to different
objects of one model give the exact total; `update!`, `process!` and the readers do not
run at the same time as writes to the same model (A-9 batch rule).
"""
mutable struct EditLog
    @atomic loads::Int
    @atomic values::Int
    @atomic geometry::Int
    @atomic full::Int
    @atomic topology::Int
    synced::NTuple{5, Int}
    @atomic first::NTuple{5, _EditNote}
end
EditLog() = EditLog(0, 0, 0, 0, 0, (0, 0, 0, 0, 0), ntuple(_ -> _NO_NOTE, 5))

"""The live counts of `log`, levels 1–5."""
@inline _counts(log::EditLog) = ((@atomic :acquire log.loads), (@atomic :acquire log.values),
                                  (@atomic :acquire log.geometry), (@atomic :acquire log.full),
                                  (@atomic :acquire log.topology))

"""Increment the counter of `level`; returns the new count."""
@inline function _bump!(log::EditLog, level::Int)
    level == _LOADS && return @atomic log.loads += 1
    level == _VALUES && return @atomic log.values += 1
    level == _GEOMETRY && return @atomic log.geometry += 1
    level == _FULL && return @atomic log.full += 1
    return @atomic log.topology += 1
end

"""
    _mark!(log, level, x, f)

Record a write of field `f` of object `x` at `level` in `log`. An unowned object
(`log === nothing`: being built, mesh output, a case load) is not tracked. The first edit
of a level since its last sync is noted for messages (an atomic replace, taken only on
that transition).
"""
@inline _mark!(::Nothing, level::Int, x, f::Symbol) = nothing
@inline function _mark!(log::EditLog, level::Int, x, f::Symbol)
    n = _bump!(log, level)
    n == log.synced[level] + 1 && _note_first!(log, level, _EditNote(nameof(typeof(x)),
        _note_id(x), _note_index(x), f))
    return nothing
end

@noinline function _note_first!(log::EditLog, level::Int, note::_EditNote)
    modifyfield!(log, :first, (t, x) -> Base.setindex(t, x[1], x[2]), (note, level),
                 :sequentially_consistent)
    return nothing
end

# The note's id and index; the tracked types' methods are in tracking.jl.
_note_id(x) = :none
_note_index(x) = 0

"""The pending edit counts of `log` (live count minus synced), levels 1–5."""
_pending(log::EditLog) = map(-, _counts(log), log.synced)

"""Describe a note: `Node :n3 (index 3), field \`position\``."""
function _describe(note::_EditNote)
    note.field === :_taken && return "$(note.type) :$(note.id) (index $(note.index)) " *
        "was taken by another model"
    return "$(note.type) :$(note.id) (index $(note.index)), field `$(note.field)`"
end

"""
    _check_synced(log, lo, who)

Throw `ArgumentError` unless every edit at levels `lo`–5 of `log` is covered by the last
`update!`/`process!`, naming `who`, the first pending edit, how many are pending and the
call that covers them. `lo` is 1 for the readers of everything ("all"), 2 for the
stiffness, mass and K_G readers ("structure": load edits do not change them).
"""
@inline function _check_synced(log::EditLog, lo::Int, who::String)
    c = _counts(log)
    s = log.synced
    for k in lo:5
        @inbounds c[k] == s[k] || _throw_pending(log, lo, who)
    end
    return nothing
end

@noinline function _throw_pending(log::EditLog, lo::Int, who::String)
    p = _pending(log)
    hi = findlast(k -> k >= lo && p[k] != 0, 1:5)::Int     # called only with an edit pending
    k = findfirst(k -> k >= lo && p[k] != 0, 1:5)::Int
    n = sum(p[j] for j in lo:5)
    throw(ArgumentError("$who: the model was edited after its last update!/process!: " *
        _describe(log.first[k]) * " ($n edit$(n == 1 ? "" : "s") pending at the " *
        "$(_LEVEL_NAME[hi]) level). Call $(_COVERING_CALL[hi])" *
        (hi < _TOPOLOGY ? " or process!(model)" : "") * ", then rebuild derived objects " *
        "(refactor!, recovery_map, …) and solve again."))
end

"""
    _check_snapshot(log, edits, lo, who, what, fix)

Throw `ArgumentError` unless the counts of `log` at levels `lo`–5 equal `edits`, the
counts a derived object (`what`: "StiffnessFactor", "RecoveryMap", …) stored at build.
A pending edit is reported as by `_check_synced`; an edit covered since the build names
the edit and `fix`, the call that rebuilds the object.
"""
@inline function _check_snapshot(log::EditLog, edits::NTuple{5, Int}, lo::Int, who::String,
                                 what::String, fix::String)
    c = _counts(log)
    for k in lo:5
        @inbounds c[k] == edits[k] || _throw_snapshot(log, edits, lo, who, what, fix)
    end
    return nothing
end

@noinline function _throw_snapshot(log::EditLog, edits::NTuple{5, Int}, lo::Int, who::String,
                                   what::String, fix::String)
    _check_synced(log, lo, who)       # a pending edit is reported as such
    c = _counts(log)
    k = findfirst(k -> k >= lo && c[k] != edits[k], 1:5)::Int   # called only on a mismatch
    throw(ArgumentError("$who: the $what was built before an edit: " *
        _describe(log.first[k]) * " was written after it was built. $fix"))
end

"""
    _refuse_uncovered(log, hi, who)

`update!` covers levels 1–`hi` only: throw naming the first pending edit at a level above
`hi` and the call that covers it (0060 §2.4).
"""
@inline function _refuse_uncovered(log::EditLog, hi::Int, who::String)
    hi < _TOPOLOGY && _check_synced(log, hi + 1, who)
    return nothing
end

"""Record that levels 1–`hi` of `log` are covered (after the update has finished)."""
function _sync!(log::EditLog, hi::Int)
    c = _counts(log)
    log.synced = ntuple(k -> k <= hi ? c[k] : log.synced[k], 5)
    return log
end

"""
    _own!(log, x)

Make `log` the log `x` reports to (0060 §2.5). An object owned by another model's log is
moved: that log records a topology edit noting the object was taken, so the other model
refuses until it is re-processed. Sharing is never silent.
"""
@inline function _own!(log::EditLog, x)
    old = getfield(x, :_log)
    old === log && return x
    old === nothing || _mark_taken!(old, x)
    setfield!(x, :_log, log)
    return x
end

@noinline function _mark_taken!(old::EditLog, x)
    n = _bump!(old, _TOPOLOGY)
    n == old.synced[_TOPOLOGY] + 1 && _note_first!(old, _TOPOLOGY,
        _EditNote(nameof(typeof(x)), _note_id(x), _note_index(x), :_taken))
    return nothing
end

"""
The readers of a model's state (proposal 0060 §2.7) and the lowest level each checks: a
reader refuses an edit at that level or above made after the last `update!`/`process!`
(or after the derived object it is given was built). `_LOADS` is "all", `_VALUES`
"structure". test/edit_log/test_edit_log.jl runs every entry against a write at every
level (T1), and fails on an exported function taking a `Model`, a factor, a map or a
condensation that is in neither this list nor `_NON_READERS`.
"""
const _READERS = (
    # solves and the factor
    solve! = _LOADS, solve = _VALUES, factor_stiffness = _VALUES, refactor! = _VALUES,
    load_matrix = _LOADS, full_displacements = _LOADS, solve_condensed = _LOADS,
    build_condensation = _VALUES, cell_unit_basis = _VALUES,
    # recovery
    recovery_map = _LOADS, demands! = _LOADS, region_cut = _GEOMETRY,
    # the solved state (0060 §2.7a)
    post_process! = _LOADS, displacements = _LOADS, ElementInternalForces = _LOADS,
    ElementDisplacements = _LOADS, ElementForceAndDisplacement = _LOADS,
    ShellInternalForces = _LOADS, check_equilibrium = _LOADS,
    element_deflection_profiles = _LOADS, element_max_deflections = _LOADS,
    frame_loads_by_element = _LOADS, get_elemental_loads = _LOADS,
    # eigen and second order
    modal_analysis = _VALUES, natural_frequencies = _VALUES, mode_shapes = _VALUES,
    modal_participation = _VALUES, assemble_mass_matrix = _VALUES,
    assemble_mass_matrix! = _VALUES, assemble_geometric_stiffness = _VALUES,
    geometric_stiffness = _VALUES, solve_buckling! = _LOADS, critical_load_factor = _LOADS,
    is_stable = _LOADS, solve_pdelta! = _LOADS,
    # tangents and adjoints
    displacement_tangent = _LOADS, displacement_adjoint = _LOADS, compliance_gradient = _LOADS,
    demand_tangent = _LOADS, demand_adjoint = _LOADS, modal_tangent = _LOADS,
    modal_cluster_tangent = _LOADS, mode_shape_tangent = _LOADS,
    modal_participation_tangent = _LOADS, buckling_tangent = _LOADS, pdelta_tangent = _LOADS,
    pdelta_adjoint = _LOADS, changed_solve = _LOADS, change_ranking = _LOADS,
    drift_participation = _LOADS, linear_response = _LOADS,
    # the floor condensation (its snapshot)
    recover_floor_displacements = _VALUES, condense_floor_load = _VALUES,
    scaled_floor_stiffness = _VALUES, condense_floor_tangent = _VALUES,
    condense_floor_adjoint = _VALUES)

"""Exported functions that take a `Model` or a derived object but read no state an edit
can make stale: the updates themselves, counts and labels, index lookups, and the
`RigidLinkCondensation` field constructor (`build_condensation` is its reader)."""
const _NON_READERS = (:process!, :update!, :add_springs!, :all_elements, :has_frame_elements,
                      :has_shell_elements, :is_mixed, :n_elements, :floor_dof_index,
                      :floor_node_dof, :RigidLinkCondensation)

# =============================================================================
# _Frozen: a read-only vector for variable-length input fields (0060 §2.3)
# =============================================================================

"""
    _Frozen{T} <: AbstractVector{T}

A read-only vector holding a variable-length input field (`TributaryLoad.positions`,
`widths`, `moment_positions`, `moments`; `AreaLoad.shells`). It copies the vector it is
given, so the caller's own vector is not the field. An in-place write throws, naming the
field; edit the field by assigning a new vector (`load.widths = w`), which the edit log
records.
"""
struct _Frozen{T} <: AbstractVector{T}
    data::Vector{T}
    owner::Symbol
    field::Symbol
    _Frozen{T}(v::AbstractVector, owner::Symbol, field::Symbol) where {T} =
        new{T}(Vector{T}(v), owner, field)          # `Vector{T}(v)` always copies
end
_Frozen(v::AbstractVector{T}, owner::Symbol, field::Symbol) where {T} = _Frozen{T}(v, owner, field)

Base.size(v::_Frozen) = size(v.data)
Base.IndexStyle(::Type{<:_Frozen}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(v::_Frozen, i::Int) = v.data[i]
Base.parent(v::_Frozen) = v.data
Base.setindex!(v::_Frozen, x, i::Int) = throw(ArgumentError(
    "$(v.owner).$(v.field) is read-only in place: assign a new vector " *
    "(load.$(v.field) = …), which the model's edit log records."))
