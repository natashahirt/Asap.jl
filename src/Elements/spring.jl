#=
Spring Element for Asap.jl
==========================

Grounded spring elements that attach to nodes and provide elastic support.
Useful for modeling:
- Elastic foundations (soil springs)
- Partial fixity conditions
- Spring supports / isolators

Based on FinEtools grounded spring formulations.
=#

"""
    Spring(node; kx = 0, ky = 0, kz = 0, krx = 0, kry = 0, krz = 0, id = :spring)

Create a grounded spring element attached to a node.

Grounded springs connect a node to "ground" with specified stiffness values,
adding diagonal terms to the global stiffness matrix at that node's DOFs.
`stiffness` is the one record of the spring's stiffness: `S`, the recovery map and the
equilibrium check all read it, so an edit takes effect at the next `update!` or
`process!`. `stiffness` is an input: assign a whole new 6-tuple (`spring.stiffness = …`);
for a spring of a model the write is recorded in its edit log (proposal 0060), and
`spring.stiffness[3] = k` throws (a tuple has no `setindex!`).

# Arguments
- `node::Node`: Node to attach spring to

# Keyword Arguments (plain SI numbers; each defaults to 0, a free DOF)
- `kx`, `ky`, `kz`: translational stiffnesses along global X, Y, Z [N/m]
- `krx`, `kry`, `krz`: rotational stiffnesses about global X, Y, Z [N·m/rad]
- `id::Symbol`: Optional identifier (default: `:spring`)

Keywords take SI numbers only: a caller holding `Unitful` quantities converts each one
with a named unit, e.g. `kz = ustrip(u"N/m", k)`.

# Examples
```julia
# Pinned on an elastic support, the same stiffness in every translation
spring = Spring(node; kx = 1e6, ky = 1e6, kz = 1e6)

# Vertical spring only
spring = Spring(node; kz = 5e5)

# Translational springs and a rotational spring about Z
spring = Spring(node; kx = 1e5, ky = 1e5, kz = 5e5, krz = 1e6)
```

# Notes
- Zero stiffness means that DOF is free (no spring contribution)
- Combine with node fixity: a fixed DOF with a spring is still fixed
- Springs add to the stiffness matrix; they don't replace boundary conditions
"""
mutable struct Spring <: AbstractElement
    node::Node                          # Node to attach spring to
    stiffness::NTuple{6, Float64}       # (kx, ky, kz, krx, kry, krz) in SI units
    elementID::Int64                    # Element index
    globalID::Vector{Int64}             # Element global DOFs (6 for frame node)
    id::Symbol                          # Identifier
    _log::Union{Nothing, EditLog}       # the edit log of the model that owns it (0060)

    function Spring(node::Node; kx::Real = 0.0, ky::Real = 0.0, kz::Real = 0.0,
                    krx::Real = 0.0, kry::Real = 0.0, krz::Real = 0.0, id::Symbol = :spring)
        stiff = _spring_stiffness((kx, ky, kz, krx, kry, krz), id)
        new(node, stiff, 0, Vector{Int64}(undef, 6), id, nothing)
    end
end


"""The stiffness of spring `id` as an `NTuple{6, Float64}` (N/m, N·m/rad); throws naming
the spring unless `k` has 6 plain numbers. The rule of the constructor and of
`spring.stiffness = …` (0060 §2.3)."""
function _spring_stiffness(k, id)
    length(k) == 6 || throw(DimensionMismatch(
        "Spring :$id: stiffness has $(length(k)) entries; a spring has 6 (kx, ky, kz, krx, kry, krz)."))
    all(x -> x isa Real, k) || throw(ArgumentError(
        "Spring :$id: stiffness $(repr(k)) must be plain numbers in SI (N/m, N·m/rad)."))
    return NTuple{6, Float64}(k)
end

# =============================================================================
# Accessors
# =============================================================================

"""
    spring_stiffness(spring::Spring) -> NTuple{6, Float64}

Get the 6-DOF stiffness vector [kx, ky, kz, krx, kry, krz] in SI units.
"""
spring_stiffness(s::Spring) = s.stiffness

"""
    translational_stiffness(spring::Spring) -> NTuple{3, Float64}

Get translational stiffnesses [kx, ky, kz] in N/m.
"""
translational_stiffness(s::Spring) = s.stiffness[1:3]

"""
    rotational_stiffness(spring::Spring) -> NTuple{3, Float64}

Get rotational stiffnesses [krx, kry, krz] in N*m/rad.
"""
rotational_stiffness(s::Spring) = s.stiffness[4:6]
