# =============================================================================
# ElementInternalForces — sizehinted batch constructors
# =============================================================================


"""
    _push_member_loads!(element_to_loads, load) -> element_to_loads

Add `load`'s member loads to the per-element map: an element load under its own
element; an `AreaLoad` distributed to frame elements as the `TributaryLoad`s that
load assembly ([`populate_load!`](@ref)) built and applied to the load vector
(`load._tributary_loads`, the one conversion and cache). An `AreaLoad` on the
shell nodes (`distribute_to = :nodes`) and nodal loads carry no member load.

Throws when an `AreaLoad` is distributed to frame elements but its tributary loads
have not been built: the map must hold the loads assembly applied, so recovery
before `process!` (or of an `AreaLoad` no solve has assembled) is an error, not a
member with its span load missing. When the geometry has changed since the split was
built ([`_tributary_split!`](@ref), Register A-36), a split that a load assembly used
throws (re-assemble the model first: recovery never replaces the loads the solution
was computed with); a split only recovery built (a load-case vector's load) is rebuilt
from the load's own shells and beams. Throws
also when a tributary load's element is outside `1:length(element_to_loads)`.
"""
function _push_member_loads!(element_to_loads::Vector{Vector{AbstractLoad}}, load::AreaLoad)
    load.distribute_to === :nodes && return element_to_loads
    load._tributary_loads === nothing && throw(ArgumentError(
        "get_elemental_loads: AreaLoad :$(load.id) (loadID $(load.loadID)) is distributed " *
        "to frame elements but its tributary loads have not been built. Run process! (or " *
        "solve!) on the model that carries it first, so the member loads are the ones load " *
        "assembly applied."))
    tribs = _tributary_split!(load)
    n = length(element_to_loads)
    for t in tribs
        eid = t.element.elementID
        1 <= eid <= n || throw(ArgumentError(
            "get_elemental_loads: a tributary load of AreaLoad :$(load.id) is on frame " *
            "element $eid, outside 1:$n."))
        push!(element_to_loads[eid], t)
    end
    return element_to_loads
end

"""
    get_elemental_loads(model) -> Vector{Vector{AbstractLoad}}

Return a per-element load map: every load with an `element`, plus the tributary
member loads of each `AreaLoad` distributed to frame elements (see
[`_push_member_loads!`](@ref)). The result is lazily cached on the model
(`model._elemental_loads`) and invalidated automatically by `process!`.
"""
function get_elemental_loads(model::FrameModel)
    cache = model._elemental_loads
    cache !== nothing && return cache
    element_to_loads = [AbstractLoad[] for _ in 1:model.nElements]
    for load in model.loads
        if load isa AreaLoad
            _push_member_loads!(element_to_loads, load)
            continue
        end
        hasproperty(load, :element) || continue
        push!(element_to_loads[load.element.elementID], load)
    end
    model._elemental_loads = element_to_loads
    return element_to_loads
end

function get_elemental_loads(model::Model)
    cache = model._elemental_loads
    cache !== nothing && return cache
    element_to_loads = [AbstractLoad[] for _ in 1:model.nFrameElements]
    for load in model.loads
        if load isa AreaLoad
            _push_member_loads!(element_to_loads, load)
            continue
        end
        hasproperty(load, :element) || continue
        if load.element isa FrameElement
            push!(element_to_loads[load.element.elementID], load)
        end
    end
    model._elemental_loads = element_to_loads
    return element_to_loads
end

"""
    get_elemental_loads(loads, n_elements) -> Vector{Vector{AbstractLoad}}

Build a per-element load map from an arbitrary load vector (no model required).
Useful for post-processing displacement vectors from `solve(model, cases)` where
each case has its own load set. An `AreaLoad` distributed to frame elements adds
the tributary loads its assembly built, as in `get_elemental_loads(model)`.
"""
function get_elemental_loads(loads::Vector{<:AbstractLoad}, n_elements::Int)
    element_to_loads = [AbstractLoad[] for _ in 1:n_elements]
    for load in loads
        if load isa AreaLoad
            _push_member_loads!(element_to_loads, load)
            continue
        end
        hasproperty(load, :element) || continue
        eid = load.element.elementID
        (1 <= eid <= n_elements) && push!(element_to_loads[eid], load)
    end
    return element_to_loads
end

"""Invalidate the cached elemental loads map (call when loads or elements change)."""
function clear_elemental_loads!(model::AbstractModel)
    hasproperty(model, :_elemental_loads) && (model._elemental_loads = nothing)
end
