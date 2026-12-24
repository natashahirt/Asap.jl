"""
Define loads applied to structure/elements.

Every load value is a plain `Float64` in SI (N, N·m, N/m, m, Pa, m/s²). A caller
holding `Unitful` quantities converts each one at the call site with a named unit
(`ustrip.(u"N", f)`, `ustrip(u"Pa", p)`).
"""
abstract type AbstractLoad end
abstract type NodeLoad <: AbstractLoad end
"""
    ElementLoad{R}

The supertype of a load on a frame element with end-release type `R`: [`LineLoad`](@ref),
[`PointLoad`](@ref) and [`TributaryLoad`](@ref). Its fixed-end forces enter the load
assembly (`Pf`); a model's loads on a member are its loads of this type naming it.
"""
abstract type ElementLoad{R} <: AbstractLoad end

"""
    NodeForce(node::Node, value::AbstractVector{<:Real}; id = :force)
    NodeForce(nodes, index, value; id = :force)

A force vector [Fx, Fy, Fz] (N) in the global coordinate system applied to a node.
"""
mutable struct NodeForce <: NodeLoad
    node::Node
    value::NTuple{3, Float64}        # (Fx, Fy, Fz) [N]
    loadID::Int64
    id::Symbol
    _log::Union{Nothing, EditLog}    # the edit log of the model that owns it (0060)

    NodeForce(node::Node, value::AbstractVector{<:Real}; id::Symbol = :force) =
        new(node, _load_value3(value), 0, id, nothing)
end

NodeForce(nodes::Vector{Node}, index::Integer, value::AbstractVector; id::Symbol = :force) =
    NodeForce(nodes[index], value; id)

"""
    NodeMoment(node::Node, value::AbstractVector{<:Real}; id = :moment)

A moment vector [Mx, My, Mz] (N·m) in the global coordinate system applied to a node with rotational DOFs.
"""
mutable struct NodeMoment <: NodeLoad
    node::Node
    value::NTuple{3, Float64}        # (Mx, My, Mz) [N·m]
    loadID::Int64
    id::Symbol
    _log::Union{Nothing, EditLog}    # the edit log of the model that owns it (0060)

    NodeMoment(node::Node, value::AbstractVector{<:Real}; id::Symbol = :moment) =
        new(node, _load_value3(value), 0, id, nothing)
end

"""
    LineLoad(element::FrameElement, value::AbstractVector{<:Real}; id = :lineload)

A distributed line load [wx, wy, wz] (N/m) applied along an element in the global coordinate system.
"""
mutable struct LineLoad{R<:Release} <: ElementLoad{R}
    element::FrameElement
    value::NTuple{3, Float64}        # (wx, wy, wz) [N/m]
    loadID::Int64
    id::Symbol
    _log::Union{Nothing, EditLog}    # the edit log of the model that owns it (0060)

    LineLoad(element::FrameElement{R}, value::AbstractVector{<:Real}; id::Symbol = :lineload) where R =
        new{R}(element, _load_value3(value), 0, id, nothing)
end


"""
    PointLoad(element::FrameElement, position::Float64, value::AbstractVector{<:Real}; id = :pointload)

A point load [Px, Py, Pz] (N) applied in the global coordinate system at a distance `position` × `element.length` from the starting node.
`position` is dimensionless (fraction 0-1).
"""
mutable struct PointLoad{R<:Release} <: ElementLoad{R}
    element::FrameElement
    position::Float64  # Dimensionless fraction
    value::NTuple{3, Float64}        # (Px, Py, Pz) [N]
    loadID::Int64
    id::Symbol
    _log::Union{Nothing, EditLog}    # the edit log of the model that owns it (0060)

    PointLoad(element::FrameElement{R}, position::Float64, value::AbstractVector{<:Real};
              id::Symbol = :pointload) where R =
        new{R}(element, _point_position(position), _load_value3(value), 0, id, nothing)
end

# The constructors' rules, applied also by assignment (`load.value = …`; 0060 §2.3).
function _load_value3(value)
    length(value) == 3 || throw(DimensionMismatch(
        "load vector has length $(length(value)); it must be in R³ (GCS)"))
    return NTuple{3, Float64}(value)
end
function _point_position(position::Real)
    0 < position < 1 || throw(ArgumentError("PointLoad: position must be ∈ ]0, 1[; got $position"))
    return Float64(position)
end

# The "no moment" profile: the default keywords (copied into the load like any profile).
const _NO_MOMENT_POSITIONS = Float64[]
const _NO_MOMENTS = NTuple{3, Float64}[]

"""
    TributaryLoad(element, positions, widths, pressure, direction = (0, 0, -1);
                  id = :tributaryload, moment_positions = Float64[], moments = NTuple{3,Float64}[])

A piecewise-linear distributed load from a tributary polygon.

The load intensity at each position is `widths[i] * pressure`, varying linearly between 
breakpoints. This enables exact fixed-end force computation without discretization.

## Arguments
- `element::FrameElement`: The beam element
- `positions::Vector{Float64}`: Breakpoint positions along beam, normalized [0, 1]
- `widths::AbstractVector{<:Real}`: Tributary widths at each position (m), finite; a
  negative width loads the member against `direction` (an upward share, 0092 MT1)
- `pressure::Real`: Load intensity (Pa)
- `direction::NTuple{3, Float64}`: Unit load direction vector (default gravity: (0,0,-1))

## Distributed moment (keywords, SI)
- `moment_positions::Vector{Float64}`: breakpoints of the moment profile, normalized,
  sorted, in [0, 1]: at least 2, or empty (no moment, the default).
- `moments::Vector{NTuple{3,Float64}}`: at each breakpoint, the moment per unit length
  per unit pressure as a global vector (m²). The moment per length is
  `moments[i] .* pressure` (N·m/m), linear between breakpoints and zero outside
  `[moment_positions[1], moment_positions[end]]`; a repeated breakpoint is a jump. Its
  own breakpoints, so the force profile is untouched. In the element's local axes the
  x component is a distributed torque and the y and z components are distributed
  bending couples (`_fem_couple!`, Euler–Bernoulli).

Throws an `ArgumentError` for a moment profile that breaks the rules above, a
non-finite moment, or a torque (component along the member, above `1e-12` × the
moment's norm) on a `:freefree` element, whose torsion is released at both ends.

## Updating
Assign a field to edit it (`load.pressure = p` scales the force and the moments; a new
`positions`, `widths`, `moment_positions` or `moments` vector replaces the profile, of the
same length, under the constructor's rules). The vectors are stored as read-only copies:
an in-place write (`load.widths[1] = w`) throws. For a load of a model, the assignment is
recorded in the model's edit log (proposal 0060); `update!(model; loads_only = true)`
covers it. `element` is not assignable: build a new load to move it.
"""
mutable struct TributaryLoad{R<:Release} <: ElementLoad{R}
    element::FrameElement
    positions::_Frozen{Float64}      # Breakpoints [0, s1, s2, ..., 1], normalized
    widths::_Frozen{Float64}         # Tributary widths at each position [m]
    pressure::Float64                # Load intensity [Pa]
    direction::NTuple{3, Float64}    # Unit load direction
    moment_positions::_Frozen{Float64}          # Moment breakpoints, normalized (or empty)
    moments::_Frozen{NTuple{3, Float64}}        # Global moment per length per Pa [m²]
    loadID::Int64
    id::Symbol
    _log::Union{Nothing, EditLog}    # the edit log of the model that owns it (0060)

    function TributaryLoad(
        element::FrameElement{R},
        positions::Vector{Float64},
        widths::AbstractVector{<:Real},
        pressure::Real,
        direction::NTuple{3, Float64} = (0.0, 0.0, -1.0);
        id::Symbol = :tributaryload,
        moment_positions::Vector{Float64} = _NO_MOMENT_POSITIONS,
        moments::Vector{NTuple{3, Float64}} = _NO_MOMENTS
    ) where R
        x = _trib_positions(positions, length(widths))
        w = _trib_widths(widths, length(positions))
        dir_norm = _unit_direction(direction, "TributaryLoad")
        mp = _Frozen(moment_positions, :TributaryLoad, :moment_positions)
        ms = _Frozen(moments, :TributaryLoad, :moments)
        _check_moment_profile(element, mp, ms)
        return new{R}(element, x, w, pressure, dir_norm, mp, ms, 0, id, nothing)
    end
end

# The constructor's rules, applied also by assignment (`load.widths = …`; 0060 §2.3). A
# new profile keeps its length: the positions and widths are checked against each other.
function _trib_positions(positions::AbstractVector{<:Real}, nw::Int)
    n = length(positions)
    n >= 2 || throw(ArgumentError("TributaryLoad: positions must have at least 2 elements; got $n"))
    nw == n || throw(DimensionMismatch(
        "TributaryLoad: widths must have the same length as positions ($nw ≠ $n)"))
    all(0.0 .<= positions .<= 1.0) || throw(ArgumentError("TributaryLoad: positions must be in [0, 1]"))
    issorted(positions) || throw(ArgumentError("TributaryLoad: positions must be sorted"))
    return _Frozen{Float64}(positions, :TributaryLoad, :positions)
end
function _trib_widths(widths::AbstractVector{<:Real}, n::Int)
    length(widths) == n || throw(DimensionMismatch(
        "TributaryLoad: widths must have the same length as positions ($(length(widths)) ≠ $n)"))
    # Negative widths are upward loads (0092 MT1 Q6(b): a fastened deck's corrected shares).
    @assert all(isfinite, widths) "widths must be finite"
    return _Frozen{Float64}(widths, :TributaryLoad, :widths)
end

"""
    _unit_direction(direction, who) -> NTuple{3, Float64}

`direction` normalised to unit length, for the load types' `direction`. Throws
`ArgumentError` naming `who` when it is not finite or its length is 1e-12 or less (a
collapsed normal or a NaN would otherwise load the surface in some default direction;
audit S-4).
"""
function _unit_direction(direction::NTuple{3, Float64}, who::AbstractString)
    dir_len = sqrt(sum(direction .^ 2))
    (isfinite(dir_len) && dir_len > 1e-12) || throw(ArgumentError(
        "$who: direction $direction is not finite or has length 1e-12 or less; give a " *
        "nonzero load direction."))
    return direction ./ dir_len
end

"""Throw unless `moments` at `moment_positions` is a valid moment profile on `element`
(see [`TributaryLoad`](@ref))."""
function _check_moment_profile(element::FrameElement{R}, mpos::AbstractVector{Float64},
                               moments::AbstractVector{NTuple{3, Float64}}) where {R}
    n = length(mpos)
    what() = "TributaryLoad on element :$(element.id) (elementID $(element.elementID))"     # only on a throw
    length(moments) == n || throw(ArgumentError(
        "$(what()): $n moment positions but $(length(moments)) moments; give one per position."))
    n == 0 && return nothing
    (n >= 2 && issorted(mpos) && all(s -> 0.0 <= s <= 1.0, mpos)) || throw(ArgumentError(
        "$(what()): the moment positions $mpos are not at least 2 sorted values in [0, 1]."))
    all(m -> all(isfinite, m), moments) || throw(ArgumentError("$(what()): a moment is not finite."))
    if R === FreeFree
        X = element.nodeEnd.position .- element.nodeStart.position
        x = X ./ sqrt(sum(abs2, X))
        for m in moments
            abs(m[1] * x[1] + m[2] * x[2] + m[3] * x[3]) <= 1e-12 * sqrt(sum(abs2, m)) || throw(ArgumentError(
                "$(what()): the element is :freefree (torsion released at both ends) but the " *
                "moment $m has a torque about its axis; nothing would hold it."))
        end
    end
    return nothing
end

"""Compute line load intensities (N/m) at each breakpoint."""
function intensities(load::TributaryLoad)::Vector{Float64}
    return parent(load.widths) .* load.pressure
end

"""
    _load_magnitude(load::ElementLoad)

The data of a member load that its fixed-end forces and its in-span field are linear in
or move with, in SI, in the form `accumulate_force!` and the sensitivity kernels
(`_element_load_global`) take: the global 3-vector `value` of a `LineLoad` (N/m) or
`PointLoad` (N), and for a `TributaryLoad` the
NamedTuple `(; pressure, positions, widths, moment_positions, moments)` (Pa, normalised,
m, normalised, m²). The sensitivities pass the same forms in dual numbers.
"""
_load_magnitude(load::LineLoad) = load.value
_load_magnitude(load::PointLoad) = load.value
_load_magnitude(load::TributaryLoad) = (pressure = load.pressure,
                                        positions = parent(load.positions),
                                        widths = parent(load.widths),
                                        moment_positions = parent(load.moment_positions),
                                        moments = parent(load.moments))

# =============================================================================
# Area Loads (Pressure on Shell Elements)
# =============================================================================

"""
    AreaLoad(shells, pressure; direction=(0,0,-1))

A uniform pressure load over shell element surfaces, applied as equivalent nodal forces
on the shell nodes.

The pressure acts per true (sloped) area of the shells: the total load is
`pressure × true area`, in `direction`. A code load given per horizontal projection
(roof live or snow load, for example) must be converted to true area by the caller.

Completes the load type progression: `PointLoad` → `LineLoad` → `AreaLoad`

# Arguments
- `shells`: Shell elements defining the loaded area
  - Single element: `ShellTri3`
  - Multiple elements: `Vector{<:ShellElement}`
- `pressure::Real`: Load intensity (Pa)

# Keywords
- `direction::NTuple{3, Float64}`: Load direction vector (default: gravity)

# Examples
```julia
load = AreaLoad(shells, 5000.0)
load = AreaLoad(shells, ustrip(u"Pa", 5u"kPa"))   # a Unitful pressure, converted at the call site
```
"""
mutable struct AreaLoad <: AbstractLoad
    shells::_Frozen{<:ShellElement}
    pressure::Float64                # [Pa]
    direction::NTuple{3, Float64}
    loadID::Int64
    id::Symbol
    _log::Union{Nothing, EditLog}    # the edit log of the model that owns it (0060)

    function AreaLoad(
        shells::AbstractVector{S},
        pressure::Real;
        direction::NTuple{3, Float64} = (0.0, 0.0, -1.0),
        id::Symbol = :areaload
    ) where S <: ShellElement
        dir_norm = _unit_direction(direction, "AreaLoad")
        new(_Frozen(shells, :AreaLoad, :shells), pressure, dir_norm, 0, id, nothing)
    end
end

# Convenience: single shell element (a pressure or a load vector)
AreaLoad(shell::ShellElement, pressure::Real;
         direction::NTuple{3, Float64} = (0.0, 0.0, -1.0), id::Symbol = :areaload) =
    AreaLoad([shell], pressure; direction, id)
AreaLoad(shell::ShellElement, load_vector::AbstractVector{<:Real}; id::Symbol = :areaload) =
    AreaLoad([shell], load_vector; id)

"""
    AreaLoad(shells, load_vector; ...)

Create an area load from a 3D load vector (pressure × direction combined).

This is a convenience interface where the load vector encodes both magnitude
and direction: `[px, py, pz]` where the magnitude is `sqrt(px² + py² + pz²)`
and direction is the normalized vector.

# Examples
```julia
# 90 Pa downward (Z-)
load = AreaLoad(shells, [0.0, 0.0, -90.0])

# 50 Pa at 45° in XZ plane
load = AreaLoad(shells, [35.36, 0.0, -35.36])

# A Unitful load vector, converted at the call site
load = AreaLoad(shells, ustrip.(u"Pa", [0, 0, -5]u"kPa"))
```

This is equivalent to:
```julia
magnitude = norm([px, py, pz])
direction = [px, py, pz] / magnitude
AreaLoad(shells, magnitude; direction=Tuple(direction))
```
"""
function AreaLoad(
    shells::AbstractVector{S},
    load_vector::AbstractVector{<:Real};
    id::Symbol = :areaload
) where S <: ShellElement
    length(load_vector) == 3 || throw(DimensionMismatch(
        "AreaLoad: the load vector has length $(length(load_vector)); it must have 3 components [px, py, pz]"))
    
    px, py, pz = load_vector[1], load_vector[2], load_vector[3]
    
    # Compute magnitude and direction
    magnitude = sqrt(px^2 + py^2 + pz^2)
    
    if magnitude < 1e-12
        # Zero load - use default direction
        direction = (0.0, 0.0, -1.0)
        pressure = 0.0
    else
        direction = (px / magnitude, py / magnitude, pz / magnitude)
        pressure = magnitude
    end
    
    return AreaLoad(shells, pressure; direction=direction, id=id)
end

"""
    nodal_forces(load::AreaLoad) -> Vector{Tuple{Node, Vector{Float64}}}

Compute equivalent nodal forces for an area load (FEM distribution).
"""
function nodal_forces(load::AreaLoad)
    results = Tuple{Node, Vector{Float64}}[]
    
    for shell in load.shells
        force_per_node = _shell_pressure_per_node(load.pressure, shell.area, length(shell.nodes))
        fvec = [force_per_node * d for d in load.direction]
        
        for node in shell.nodes
            push!(results, (node, fvec))
        end
    end
    
    return results
end


# populate_load! for AreaLoad is defined in Model/preprocessing/load_assembly.jl
# to avoid circular dependency (loads.jl is included before model.jl)