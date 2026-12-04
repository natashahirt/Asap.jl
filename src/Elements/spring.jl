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

using LinearAlgebra: diagm

"""
    Spring(node, k, id=:spring)
    Spring(node; kx=0, ky=0, kz=0, krx=0, kry=0, krz=0, id=:spring)

Create a grounded spring element attached to a node.

Grounded springs connect a node to "ground" with specified stiffness values,
adding diagonal terms to the global stiffness matrix at that node's DOFs.

# Arguments
- `node::Node`: Node to attach spring to
- `k`: Stiffness - either a single value (applied to all translational DOFs),
       a 3-element vector [kx, ky, kz], or a 6-element vector [kx, ky, kz, krx, kry, krz]
- `id::Symbol`: Optional identifier (default: `:spring`)

# Keyword Constructor
- `kx, ky, kz`: Translational stiffnesses (N/m)
- `krx, kry, krz`: Rotational stiffnesses (N*m/rad)

# Examples
```julia
# Uniform translational spring (pinned on elastic support)
spring = Spring(node, 1e6)

# Different stiffness per translational DOF
spring = Spring(node, [1e5, 1e5, 5e5])

# Full 6-DOF spring with rotational stiffness
spring = Spring(node; kx=1e5, ky=1e5, kz=5e5, krz=1e6)

# With Unitful loaded
spring = Spring(node, [100u"kN/m", 100u"kN/m", 500u"kN/m"])
spring = Spring(node; kz=500u"kN/m", krz=1000u"kN*m/rad")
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
    K::Matrix{Float64}                  # 6×6 diagonal stiffness matrix
    id::Symbol                          # Identifier

    # Internal constructor
    function Spring(node::Node, stiff::Vector{Float64}, id::Symbol)
        @assert length(stiff) == 6 "Stiffness vector must have 6 elements"
        K = diagm(stiff)
        new(node, stiff, 0, Vector{Int64}(undef, 6), K, id)
    end
end

# =============================================================================
# Keyword constructor: each value in SI, or a `Unitful` quantity (`_kw_si`)
# =============================================================================

function Spring(node::Node; kx = 0.0, ky = 0.0, kz = 0.0, krx = 0.0, kry = 0.0, krz = 0.0,
                id::Symbol = :spring)
    stiff = [
        _kw_si(kx, Val(:N_per_m)),
        _kw_si(ky, Val(:N_per_m)),
        _kw_si(kz, Val(:N_per_m)),
        _kw_si(krx, Val(:Nm_per_rad)),
        _kw_si(kry, Val(:Nm_per_rad)),
        _kw_si(krz, Val(:Nm_per_rad))
    ]
    Spring(node, stiff, id)
end

# =============================================================================
# Dimensionless constructors (assumes SI units)
# =============================================================================

function Spring(node::Node, k::Real, id::Symbol=:spring)
    k_f = Float64(k)
    stiff = [k_f, k_f, k_f, 0.0, 0.0, 0.0]
    Spring(node, stiff, id)
end

function Spring(node::Node, k::AbstractVector{<:Real}, id::Symbol=:spring)
    if length(k) == 3
        stiff = Float64[k..., 0.0, 0.0, 0.0]
    elseif length(k) == 6
        stiff = Float64.(k)
    else
        error("Stiffness vector must be length 3 or 6, got $(length(k))")
    end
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
