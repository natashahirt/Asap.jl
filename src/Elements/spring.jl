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
    Spring(node, k, id=:spring)

Create a grounded spring element attached to a node.

Grounded springs connect a node to "ground" with specified stiffness values,
adding diagonal terms to the global stiffness matrix at that node's DOFs.
`stiffness` is the one record of the spring's stiffness: `S`, the recovery map and the
equilibrium check all read it, so an edit takes effect at the next `update!` or
`process!` (a `StiffnessFactor` built before the edit refuses to solve until then).

# Arguments
- `node::Node`: Node to attach spring to
- `k`: Stiffness - either a single value (applied to all translational DOFs),
       a 3-element vector [kx, ky, kz], or a 6-element vector [kx, ky, kz, krx, kry, krz]
- `id::Symbol`: Optional identifier (default: `:spring`)

# Order of `k`
`[kx, ky, kz]` in N/m, then `[krx, kry, krz]` in N·m/rad.

# Examples
```julia
# Uniform translational spring (pinned on elastic support)
spring = Spring(node, 1e6)

# Different stiffness per translational DOF
spring = Spring(node, [1e5, 1e5, 5e5])

# Full 6-DOF spring with rotational stiffness
spring = Spring(node, [1e5, 1e5, 5e5, 0.0, 0.0, 1e6])

# With Unitful loaded (Quantities only in the positional forms)
spring = Spring(node, [100u"kN/m", 100u"kN/m", 500u"kN/m"])
```

# Notes
- Stiffness values are plain numbers in SI (N/m for translation, N*m/rad for rotation);
  `Unitful` quantities are converted to these once (`AsapUnitfulExt`)
- Zero stiffness means that DOF is free (no spring contribution)
- Combine with node fixity: a fixed DOF with a spring is still fixed
- Springs add to the stiffness matrix; they don't replace boundary conditions
"""
mutable struct Spring <: AbstractElement
    node::Node                          # Node to attach spring to
    stiffness::Vector{Float64}          # [kx, ky, kz, krx, kry, krz] in SI units
    elementID::Int64                    # Element index
    globalID::Vector{Int64}             # Element global DOFs (6 for frame node)
    id::Symbol                          # Identifier

    # The one constructor for a stiffness vector: 3 (translational) or 6 values in SI.
    # (A separate `Vector{Float64}` inner method would be more specific than this one and
    # catch a plain 3-vector before it is padded.)
    function Spring(node::Node, k::AbstractVector{<:Real}, id::Symbol = :spring)
        if length(k) == 3
            stiff = Float64[k[1], k[2], k[3], 0.0, 0.0, 0.0]
        elseif length(k) == 6
            stiff = Vector{Float64}(k)
        else
            error("Stiffness vector must be length 3 or 6, got $(length(k))")
        end
        new(node, stiff, 0, Vector{Int64}(undef, 6), id)
    end
end

# =============================================================================
# Dimensionless constructors (assumes SI units)
# =============================================================================

function Spring(node::Node, k::Real, id::Symbol=:spring)
    k_f = Float64(k)
    stiff = [k_f, k_f, k_f, 0.0, 0.0, 0.0]
    Spring(node, stiff, id)
end


# =============================================================================
# Accessors
# =============================================================================

"""
    stiffness(spring::Spring) -> Vector{Float64}

Get the 6-DOF stiffness vector [kx, ky, kz, krx, kry, krz] in SI units.
"""
spring_stiffness(s::Spring) = s.stiffness

"""
    translational_stiffness(spring::Spring) -> Vector{Float64}

Get translational stiffnesses [kx, ky, kz] in N/m.
"""
translational_stiffness(s::Spring) = s.stiffness[1:3]

"""
    rotational_stiffness(spring::Spring) -> Vector{Float64}

Get rotational stiffnesses [krx, kry, krz] in N*m/rad.
"""
rotational_stiffness(s::Spring) = s.stiffness[4:6]
