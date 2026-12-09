"""
Define loads applied to structure/elements.

Every load value is a plain `Float64` in SI (N, N·m, N/m, m, Pa, m/s²). The `Unitful`
methods in `AsapUnitfulExt` accept quantities and convert them to these once.
"""
abstract type AbstractLoad end
abstract type NodeLoad <: AbstractLoad end
abstract type ElementLoad{R} <: AbstractLoad end

"""
    NodeForce(node::AbstractNode, value::AbstractVector{<:Real}, id = :force)
    NodeForce(nodes, index, value, id = :force)

A force vector [Fx, Fy, Fz] (N) in the global coordinate system applied to a node.
"""
mutable struct NodeForce <: NodeLoad
    node::Union{Node, TrussNode}
    value::Vector{Float64}           # [Fx, Fy, Fz] [N]
    loadID::Int64
    id::Symbol
    
    function NodeForce(node::AbstractNode, value::AbstractVector{<:Real}, id::Symbol = :force)
        @assert length(value) == 3 "load vector must be in R³ (GCS)"
        return new(node, Float64.(value), 0, id)
    end
end

NodeForce(nodes::Vector{<:AbstractNode}, index::Integer, value::AbstractVector, id::Symbol = :force) =
    NodeForce(nodes[index], value, id)

"""
    NodeMoment(node::Node, value::AbstractVector{<:Real}, id = :moment)

A moment vector [Mx, My, Mz] (N·m) in the global coordinate system applied to a node with rotational DOFs.
"""
mutable struct NodeMoment <: NodeLoad
    node::Node
    value::Vector{Float64}           # [Mx, My, Mz] [N·m]
    loadID::Int64
    id::Symbol
    
    function NodeMoment(node::Node, value::AbstractVector{<:Real}, id::Symbol = :moment)
        @assert length(value) == 3 "Moment vector must be in R³ (GCS)"
        return new(node, Float64.(value), 0, id)
    end
end

"""
    LineLoad(element::FrameElement, value::AbstractVector{<:Real}, id = :lineload)

A distributed line load [wx, wy, wz] (N/m) applied along an element in the global coordinate system.
"""
mutable struct LineLoad{R<:Release} <: ElementLoad{R}
    element::FrameElement
    value::Vector{Float64}           # [wx, wy, wz] [N/m]
    loadID::Int64
    id::Symbol

    function LineLoad(element::FrameElement{R}, value::AbstractVector{<:Real}, id::Symbol = :lineload) where R
        @assert length(value) == 3 "load vector must be in R³ (GCS)"
        return new{R}(element, Float64.(value), 0, id)
    end
end

"""
    GravityLoad(element::FrameElement, factor::Real, id = :gravityload)

A gravity load (negative global Z) applied along a member. 

Generates distributed load w = element.section.A * element.section.ρ * factor, where factor
should be the appropriate acceleration due to gravity (m/s²).
"""
mutable struct GravityLoad{R<:Release} <: ElementLoad{R}
    element::FrameElement
    factor::Float64                  # acceleration [m/s²]
    loadID::Int64
    id::Symbol

    function GravityLoad(element::FrameElement{R}, factor::Real, id::Symbol = :gravityload) where R
        return new{R}(element, factor, 0, id)
    end
end


"""
    PointLoad(element::FrameElement, position::Float64, value::AbstractVector{<:Real}, id = :pointload)

A point load [Px, Py, Pz] (N) applied in the global coordinate system at a distance `position` × `element.length` from the starting node.
`position` is dimensionless (fraction 0-1).
"""
mutable struct PointLoad{R<:Release} <: ElementLoad{R}
    element::FrameElement
    position::Float64  # Dimensionless fraction
    value::Vector{Float64}           # [Px, Py, Pz] [N]
    loadID::Int64
    id::Symbol

    function PointLoad(element::FrameElement{R}, position::Float64, value::AbstractVector{<:Real}, id::Symbol = :pointload) where R
        @assert 0 < position < 1 "position must be ∈ ]0, 1["
        @assert length(value) == 3 "load vector must be in R³ (GCS)"
        return new{R}(element, position, Float64.(value), 0, id)
    end
end

"""
    TributaryLoad(element, positions, widths, pressure, direction = (0, 0, -1), id = :tributaryload;
                  moment_positions = Float64[], moments = NTuple{3,Float64}[])

A piecewise-linear distributed load from a tributary polygon.

The load intensity at each position is `widths[i] * pressure`, varying linearly between 
breakpoints. This enables exact fixed-end force computation without discretization.

## Arguments
- `element::FrameElement`: The beam element
- `positions::Vector{Float64}`: Breakpoint positions along beam, normalized [0, 1]
- `widths::AbstractVector{<:Real}`: Tributary widths at each position (m)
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
The `pressure` field is mutable - update it and re-solve to change load magnitude
while keeping the same tributary geometry (it scales the moments too).
"""
# The "no moment" profile, shared by every load without one so that it costs no
# allocation. Never mutated in place (no code `push!`es into a load's vectors; the
# positions and widths a caller passes are stored uncopied on the same rule).
const _NO_MOMENT_POSITIONS = Float64[]
const _NO_MOMENTS = NTuple{3, Float64}[]

mutable struct TributaryLoad{R<:Release} <: ElementLoad{R}
    element::FrameElement
    positions::Vector{Float64}       # Breakpoints [0, s1, s2, ..., 1], normalized
    widths::Vector{Float64}          # Tributary widths at each position [m]
    pressure::Float64                # Load intensity [Pa]
    direction::NTuple{3, Float64}    # Unit load direction
    moment_positions::Vector{Float64}          # Moment breakpoints, normalized (or empty)
    moments::Vector{NTuple{3, Float64}}        # Global moment per length per Pa [m²]
    loadID::Int64
    id::Symbol

    function TributaryLoad(
        element::FrameElement{R},
        positions::Vector{Float64},
        widths::AbstractVector{<:Real},
        pressure::Real,
        direction::NTuple{3, Float64} = (0.0, 0.0, -1.0),
        id::Symbol = :tributaryload;
        moment_positions::Vector{Float64} = _NO_MOMENT_POSITIONS,
        moments::Vector{NTuple{3, Float64}} = _NO_MOMENTS
    ) where R
        n = length(positions)
        @assert n >= 2 "positions must have at least 2 elements"
        @assert length(widths) == n "widths must have same length as positions"
        @assert all(0.0 .<= positions .<= 1.0) "positions must be in [0, 1]"
        @assert issorted(positions) "positions must be sorted"
        @assert all(w -> w >= 0.0, widths) "widths must be non-negative"
        
        # Normalize direction
        dir_len = sqrt(sum(direction .^ 2))
        dir_norm = dir_len > 1e-12 ? direction ./ dir_len : (0.0, 0.0, -1.0)
        
        _check_moment_profile(element, moment_positions, moments)
        return new{R}(element, positions, Float64.(widths), pressure, dir_norm,
                      moment_positions, moments, 0, id)
    end
end

"""Throw unless `moments` at `moment_positions` is a valid moment profile on `element`
(see [`TributaryLoad`](@ref))."""
function _check_moment_profile(element::FrameElement{R}, mpos::Vector{Float64},
                               moments::Vector{NTuple{3, Float64}}) where {R}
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
    return load.widths .* load.pressure
end

"""
    _load_magnitude(load::ElementLoad)

The data of a member load that its fixed-end forces and its in-span field are linear in
or move with, in SI, in the form `accumulate_force!` and the sensitivity kernels
(`_element_load_global`) take: the global 3-vector `value` of a `LineLoad` (N/m) or
`PointLoad` (N), the `factor` of a `GravityLoad` (m/s²), and for a `TributaryLoad` the
NamedTuple `(; pressure, positions, widths, moment_positions, moments)` (Pa, normalised,
m, normalised, m²). The sensitivities pass the same forms in dual numbers.
"""
_load_magnitude(load::LineLoad) = load.value
_load_magnitude(load::PointLoad) = load.value
_load_magnitude(load::GravityLoad) = load.factor
_load_magnitude(load::TributaryLoad) = (pressure = load.pressure, positions = load.positions,
                                        widths = load.widths,
                                        moment_positions = load.moment_positions,
                                        moments = load.moments)

# =============================================================================
# Area Loads (Pressure on Shell Elements)
# =============================================================================

"""
    AreaLoad(shells, pressure; distribute_to=:nodes, interior_beams=[], axis=nothing, direction=(0,0,-1))

A uniform pressure load over shell element surfaces.

The pressure acts per true (sloped) area of the shells: the total load is
`pressure × true area`, in `direction`. A code load given per horizontal projection
(roof live or snow load, for example) must be converted to true area by the caller.
With `distribute_to` frame elements the shells must be coplanar; an inclined slab
is split into tributaries in its own plane and only two-way (`axis = nothing`)
distribution is supported on it.

Completes the load type progression: `PointLoad` → `LineLoad` → `AreaLoad`

# Arguments
- `shells`: Shell elements defining the loaded area
  - Single element: `ShellTri3`
  - Multiple elements: `Vector{<:ShellElement}`
- `pressure::Real`: Load intensity (Pa)

# Keywords
- `distribute_to`: How load is distributed
  - `:nodes` (default): FEM approach - equivalent nodal forces on shell nodes
  - `Vector{FrameElement}`: Tributary approach - distribute to supporting beams/columns
- `interior_beams`: Interior beams that split the slab region (for tributary distribution)
  - These beams receive tributary load from both sides
  - Only used when `distribute_to` is a beam vector
- `axis`: For tributary distribution, controls one-way vs two-way
  - `nothing` (default): Two-way isotropic (straight skeleton)
  - `(1.0, 0.0)`: One-way along X (load to Y-perpendicular edges)
  - `(0.0, 1.0)`: One-way along Y (load to X-perpendicular edges)
- `direction::NTuple{3, Float64}`: Load direction vector (default: gravity)

# Examples
```julia
# FEM approach: forces at shell nodes (for shell analysis)
load = AreaLoad(shells, 5000.0)
load = AreaLoad(shells, 5u"kPa")   # with Unitful loaded

# Tributary to edge beams only
load = AreaLoad(shells, 5000.0; distribute_to=edge_beams)

# Tributary to edge + interior beams (interior beams get load from both sides)
load = AreaLoad(shells, 5000.0; 
    distribute_to=vcat(edge_beams, interior_beam),
    interior_beams=[interior_beam]
)

# One-way slab spanning along X
load = AreaLoad(shells, 5000.0; distribute_to=beams, axis=(1.0, 0.0))
```
"""
mutable struct AreaLoad <: AbstractLoad
    shells::Vector{<:ShellElement}
    pressure::Float64                # [Pa]; NaN for a SelfWeight (see `_shell_pressure`)
    direction::NTuple{3, Float64}
    distribute_to::Union{Symbol, Vector{<:FrameElement}}
    interior_beams::Vector{<:FrameElement}
    axis::Union{Nothing, NTuple{2, Float64}}
    loadID::Int64
    id::Symbol
    
    # Internal: cached tributary loads (computed lazily during process!)
    _tributary_loads::Union{Nothing, Vector{TributaryLoad}}

    # Internal: the geometry the cached split was built from (Register A-36), checked
    # exactly at every use by `_tributary_split!`: the node positions of the shells,
    # beams and interior beams (m, in walk order), the identities of those shells,
    # frame elements and nodes (compared with ===), and the direction and axis.
    _split_pos::Vector{Float64}
    _split_shells::Vector{ShellElement}
    _split_frames::Vector{FrameElement}
    _split_nodes::Vector{Node}
    _split_dir::NTuple{3, Float64}
    _split_axis::Union{Nothing, NTuple{2, Float64}}
    # Internal: true once a load assembly used the cached split; recovery then refuses
    # to rebuild it after a geometry change (the model must be re-assembled).
    _split_assembled::Bool

    # Internal: the gravitational acceleration g (m/s²) of a load built by `SelfWeight`,
    # whose pressure on each shell is that shell's areal density × g, read when the load
    # is used (`_shell_pressure`); NaN for any other area load.
    _selfweight_g::Float64

    function AreaLoad(
        shells::Vector{S},
        pressure::Real;
        distribute_to::Union{Symbol, Vector{<:FrameElement}} = :nodes,
        interior_beams::Vector{<:FrameElement} = FrameElement[],
        axis::Union{Nothing, NTuple{2, <:Real}, Vector{<:Real}} = nothing,
        direction::NTuple{3, Float64} = (0.0, 0.0, -1.0),
        id::Symbol = :areaload
    ) where S <: ShellElement
        # Normalize direction
        dir_len = sqrt(sum(direction .^ 2))
        dir_norm = dir_len > 1e-12 ? direction ./ dir_len : (0.0, 0.0, -1.0)
        
        # Normalize axis to tuple
        axis_tuple = if isnothing(axis)
            nothing
        elseif axis isa Vector
            (Float64(axis[1]), Float64(axis[2]))
        else
            (Float64(axis[1]), Float64(axis[2]))
        end
        
        new(shells, pressure, dir_norm, distribute_to, interior_beams, axis_tuple, 0, id,
            nothing, Float64[], ShellElement[], FrameElement[], Node[], dir_norm,
            axis_tuple, false, NaN)
    end
end

# A SelfWeight has no one pressure: reading or writing `pressure` throws, so no reader
# can take a stored value that differs from the shells' current weight.
function _selfweight_pressure_error(load::AreaLoad)
    return ArgumentError(
        "AreaLoad :$(getfield(load, :id)) is a SelfWeight: its pressure on each shell is " *
        "that shell's areal density × g, read from the shell when the load is used " *
        "(`Asap._shell_pressure(load, shell)`), so it has no one `pressure` to read or set. " *
        "To factor it, build SelfWeight(shells; g = factor * g).")
end

function Base.getproperty(load::AreaLoad, name::Symbol)
    name === :pressure && !isnan(getfield(load, :_selfweight_g)) &&
        throw(_selfweight_pressure_error(load))
    return getfield(load, name)
end

"""Keep the cached child `TributaryLoad` pressures in sync when `pressure` is mutated."""
function Base.setproperty!(load::AreaLoad, name::Symbol, value)
    name === :pressure && !isnan(getfield(load, :_selfweight_g)) &&
        throw(_selfweight_pressure_error(load))
    setfield!(load, name, convert(fieldtype(AreaLoad, name), value))
    if name === :pressure && !isnothing(getfield(load, :_tributary_loads))
        for trib_load in getfield(load, :_tributary_loads)
            trib_load.pressure = getfield(load, :pressure)
        end
    end
end

# Convenience: single shell element (a pressure or a load vector)
AreaLoad(shell::ShellElement, pressure; kwargs...) = AreaLoad([shell], pressure; kwargs...)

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

# With Unitful loaded
load = AreaLoad(shells, [0, 0, -5]u"kPa")
```

This is equivalent to:
```julia
magnitude = norm([px, py, pz])
direction = [px, py, pz] / magnitude
AreaLoad(shells, magnitude; direction=Tuple(direction))
```
"""
function AreaLoad(
    shells::Vector{S},
    load_vector::AbstractVector{<:Real};
    distribute_to::Union{Symbol, Vector{<:FrameElement}} = :nodes,
    interior_beams::Vector{<:FrameElement} = FrameElement[],
    axis::Union{Nothing, NTuple{2, <:Real}, Vector{<:Real}} = nothing,
    id::Symbol = :areaload
) where S <: ShellElement
    length(load_vector) == 3 || error("Load vector must have 3 components [px, py, pz]")
    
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
    
    return AreaLoad(shells, pressure; 
        distribute_to=distribute_to, 
        interior_beams=interior_beams, 
        axis=axis, 
        direction=direction,
        id=id
    )
end

"""
    nodal_forces(load::AreaLoad) -> Vector{Tuple{Node, Vector{Float64}}}

Compute equivalent nodal forces for an area load (FEM distribution).
Only used when distribute_to=:nodes.
"""
function nodal_forces(load::AreaLoad)
    load.distribute_to != :nodes && error("nodal_forces only valid for distribute_to=:nodes")
    
    results = Tuple{Node, Vector{Float64}}[]
    
    for shell in load.shells
        p = _shell_pressure(load, shell)
        force_per_node = _shell_pressure_per_node(p, shell.area, length(shell.nodes))
        fvec = [force_per_node * d for d in load.direction]
        
        for node in shell.nodes
            push!(results, (node, fvec))
        end
    end
    
    return results
end

# =============================================================================
# Shell Self-Weight
# =============================================================================

"""
    SelfWeight(shells; g = 9.80665, id = :selfweight)

Create an AreaLoad representing the self-weight of shell elements, along global −Z.

Each shell carries its own pressure `p = (areal density) × g`: `ρ × t` for a
`ShellTri3`, the sum of ply `ρ × thickness` for a `CompositeShellTri3`. The pressure is
read from the shell's current fields whenever the load is assembled, recorded,
checked or differentiated, so shells of different thickness or density each get their
own weight and a thickness changed later (sizing) is carried at the next assembly. The
load stores g, not a pressure: reading or setting its `pressure` throws.

Distributed to frame elements (`distribute_to = beams`), its tributary split carries
one pressure, so every shell must then have the same areal density (checked exactly at
each assembly; otherwise an `ArgumentError`).

# Arguments
- `shells`: Shell elements (`ShellTri3` or `CompositeShellTri3`)
- `g`: Gravitational acceleration in m/s² (default: standard gravity 9.80665 m/s²); a
  `Unitful` acceleration is converted once (`AsapUnitfulExt`)

# Example
```julia
section = ShellSection(0.15, 30e9, 0.2; ρ=2400.0)
shells = Shell(corners, section)

# Self-weight load
sw = SelfWeight(shells)

# Or with custom g
sw = SelfWeight(shells; g=10.0)
```
"""
function SelfWeight(
    shells::Vector{<:ShellElement};
    g = _STANDARD_GRAVITY,
    id::Symbol = :selfweight
)
    isempty(shells) && error("SelfWeight requires at least one shell element")
    g_val = _si_number(g, "SelfWeight `g`", "m/s^2")
    isfinite(g_val) || throw(ArgumentError("SelfWeight: g must be finite, got $g_val m/s²."))
    # No stored pressure: each shell's is read live (`_shell_pressure`).
    load = AreaLoad(shells, NaN; direction=(0.0, 0.0, -1.0), id=id)
    load._selfweight_g = g_val
    return load
end

"""
    _areal_density(shell) -> Float64

Mass per unit area of a shell (kg/m²) from its current fields: ρ·t for a `ShellTri3`,
Σ ply ρ·thickness for a `CompositeShellTri3` (`laminate_inertias`).
"""
_areal_density(sh::ShellTri3) = sh.ρ * sh.thickness
_areal_density(sh::CompositeShellTri3) = laminate_inertias(sh.laminate)[1]

"""
    _shell_pressure(load::AreaLoad, shell) -> Float64

The pressure (Pa) that `load` applies to `shell`: the load's `pressure`, or for a
`SelfWeight` the shell's areal density × g, read now. Every reader of an area load's
pressure on a shell goes through this.
"""
@inline function _shell_pressure(load::AreaLoad, sh::ShellElement)
    g = getfield(load, :_selfweight_g)
    return isnan(g) ? getfield(load, :pressure) : _areal_density(sh) * g
end

"""
    _tributary_pressure(load::AreaLoad) -> Float64

The one pressure (Pa) of `load`'s tributary split onto frame elements: its `pressure`,
or for a `SelfWeight` the common areal density of its shells × g, read now. A
`SelfWeight` whose shells differ in areal density throws, naming the load and two
differing shells: the split carries one pressure per load.
"""
function _tributary_pressure(load::AreaLoad)
    g = getfield(load, :_selfweight_g)
    isnan(g) && return getfield(load, :pressure)
    shells = load.shells
    a1 = _areal_density(shells[1])
    for (i, sh) in enumerate(shells)
        a = _areal_density(sh)
        a == a1 || throw(ArgumentError(
            "SelfWeight :$(load.id) is distributed to frame elements, and its tributary " *
            "split carries one pressure, but its shells differ in areal density: shell 1 " *
            "(id :$(shells[1].id), elementID $(shells[1].elementID)) has $a1 kg/m², shell $i " *
            "(id :$(sh.id), elementID $(sh.elementID)) has $a kg/m². Distribute it to :nodes, " *
            "or split it into one SelfWeight per group of shells of equal areal density."))
    end
    return a1 * g
end

# Convenience: single shell
function SelfWeight(shell::ShellElement; kwargs...)
    SelfWeight([shell]; kwargs...)
end

# populate_load! for AreaLoad is defined in Model/preprocessing.jl
# to avoid circular dependency (loads.jl is included before model.jl)