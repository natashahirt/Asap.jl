#=
Element Definitions for Asap.jl
===============================

Core structural element types: frame beams and truss elements.

Eccentric connection support based on formulations from:
- FinEtoolsFlexStructures.jl by Petr Krysl - MIT License
=#

abstract type AbstractElement end
abstract type FrameElement{R} <: AbstractElement end

# Element release type parameters
abstract type Release end
struct FixedFixed <: Release end
struct FixedFree <: Release end
struct FreeFixed <: Release end
struct FreeFree <: Release end
struct Joist <: Release end

const _ReleaseDict = Dict(
    :fixedfixed => FixedFixed,
    :fixedfree => FixedFree,
    :freefixed => FreeFixed,
    :freefree => FreeFree,
    :joist => Joist
)

"""
    Element(nodeStart, nodeEnd, section, id=:element; release=:fixedfixed, eccentricity=nothing)

Create a frame element with an optional `id` tag.

# Arguments
- `nodeStart::Node`: Start node
- `nodeEnd::Node`: End node  
- `section::Section`: Cross-section properties
- `id::Symbol`: Optional identifier (default: `:element`)

# Keyword Arguments
- `release::Symbol`: End release condition (default: `:fixedfixed`)
- `eccentricity::Union{Nothing, NTuple{4}}`: Optional eccentric connection offsets, in m
  (`Unitful` lengths are converted once through `AsapUnitfulExt`)
  - `(e_start_axial, e_end_axial, e_transverse_y, e_transverse_z)`
  - When specified, the beam connects to nodes with these offsets from the node positions
  - Useful for modeling real connections where beam centroids don't align with nodes

# Available Releases
- `:fixedfixed` - all DOFs tied to nodes (default)
- `:fixedfree` - rotational DOFs released at end node
- `:freefixed` - rotational DOFs released at start node  
- `:freefree` - all rotational DOFs released (truss behavior)
- `:joist` - all rotational DOFs except torsion released

# Example
```julia
# Standard beam
Element(node1, node2, section)

# Beam with eccentric connection (offset 0.5m in Y direction)
Element(node1, node2, section; eccentricity=(0.0, 0.0, 0.5, 0.0))
```
"""
mutable struct Element{R<:Release} <: FrameElement{R}
    section::Section                    # Cross section
    nodeStart::Node                     # Start node
    nodeEnd::Node                       # End node
    elementID::Int64                    # Element index
    globalID::Vector{Int64}             # Element global DOFs
    length::Float64                     # Length of element [m]
    K::Matrix{Float64}                  # Stiffness matrix in GCS
    Q::Vector{Float64}                  # Fixed end forces in GCS
    R::Matrix{Float64}                  # Transformation matrix
    Ψ::Float64                          # Roll angle
    LCS::Vector{Vector{Float64}}        # Local coordinate frame (X, y, z)
    forces::Vector{Float64}             # Elemental forces in LCS
    id::Symbol                          # Optional identifier
    eccentricity::NTuple{4, Float64}    # (e_start_f1, e_end_f1, e_f2, e_f3) in meters

    function Element(nodeStart::Node, nodeEnd::Node, section::Section, id = :element; 
                     release = :fixedfixed, eccentricity = nothing)

        @assert in(release, keys(_ReleaseDict)) "Release not recognized; choose from: :fixedfixed, :freefixed, :fixedfree, :freefree, :joist"

        # Eccentricity in m, or zeros
        ecc = eccentricity === nothing ? (0.0, 0.0, 0.0, 0.0) : _eccentricity_m(eccentricity)

        element = new{_ReleaseDict[release]}(
            section,
            nodeStart,
            nodeEnd,
            0,
            Vector{Int64}(undef, 12),
            0.0,  # length, set by process!
            zeros(12, 12),
            zeros(12),
            zeros(12, 12),
            pi/2,
            [zeros(3), zeros(3), zeros(3)],
            zeros(12),
            id,
            ecc
        )

        return element
    end
end

"""
Check if element has eccentric connections.
"""
has_eccentricity(elem::Element) = any(e != 0.0 for e in elem.eccentricity)

_release_symbol(::Element{FixedFixed}) = :fixedfixed
_release_symbol(::Element{FixedFree}) = :fixedfree
_release_symbol(::Element{FreeFixed}) = :freefixed
_release_symbol(::Element{FreeFree}) = :freefree
_release_symbol(::Element{Joist}) = :joist

"""
    TrussElement(nodeStart, nodeEnd, section, id=:element)

Create a truss element (axial force only, no bending).

# Example
```julia
TrussElement(node1, node2, TrussSection(0.01, 200e9))
```
"""
mutable struct TrussElement <: AbstractElement
    section::Union{TrussSection, Section}   # Cross section
    nodeStart::TrussNode                    # Start node
    nodeEnd::TrussNode                      # End node
    elementID::Int64                        # Element index
    globalID::Vector{Int64}                 # Element global DOFs
    length::Float64                         # Length of element [m]
    K::Matrix{Float64}                      # Stiffness matrix in GCS
    R::Matrix{Float64}                      # Transformation matrix
    forces::Vector{Float64}                 # Elemental forces in LCS
    Ψ::Float64
    LCS::Vector{Vector{Float64}}
    id::Union{Symbol, Nothing}              # Optional identifier

    function TrussElement(nodeStart::TrussNode, nodeEnd::TrussNode, section::AbstractCrossSection, id = :element)
        
        element = new(
            section,
            nodeStart,
            nodeEnd,
            0,
            Vector{Int64}(undef, 6),
            0.0,  # length, set by process!
            zeros(2, 2),
            zeros(2, 6),
            zeros(2),  # local axial end forces; R maps 6 global DOFs to 2
            pi/2,
            [zeros(3), zeros(3), zeros(3)],
            id
        )

        return element
    end
end

# The kinematics, the reduction and the solve are in rigidlink.jl. The type is defined
# here, before the model types, because a `StiffnessFactor` (model_common.jl) records links.
"""
    RigidLink(nodeA, nodeB; release=(false,false,false,false,false,false), id=:rigidlink)

Create a rigid kinematic link tying slave `nodeB` to master `nodeA`.

# Arguments
- `nodeA::Node`: master node — the retained node that drives the motion.
- `nodeB::Node`: slave node — its DOFs are constrained to follow `nodeA`.

# Keyword Arguments
- `release::NTuple{6, Bool}`: per-DOF relaxation of the constraint, ordered
  `(u_x, u_y, u_z, θ_x, θ_y, θ_z)` in the global coordinate system.
  `false` = rigid (tied to master), `true` = released (that slave DOF stays a
  free, independent DOF).
- `id::Symbol`: optional identifier (default `:rigidlink`).

# Release examples
- `(false, false, false, false, false, false)` — fully rigid link.
- `(false, false, false, false, true, true)` — pin-and-collar: rigid in
  translation, free to rotate about the global y and z axes.
- `(false, false, false, true, false, false)` — torsion release: rigid
  translation and y/z rotation, free about the global x axis.

# Notes
- The slave node must be a regular `Node` present in the model's node list; its
  fixities are ignored on any tied DOF (the tie governs), and a warning is
  emitted if a tied slave DOF is also a support.
- Chained links (a master node that is itself another link's slave) are not
  supported and raise an error.
"""
mutable struct RigidLink <: AbstractElement
    nodeA::Node                     # master
    nodeB::Node                     # slave
    release::NTuple{6, Bool}        # per-DOF: true = released (free), false = rigid
    elementID::Int64
    id::Symbol
end

function RigidLink(nodeA::Node, nodeB::Node;
                   release::NTuple{6, Bool} = (false, false, false, false, false, false),
                   id::Symbol = :rigidlink)
    return RigidLink(nodeA, nodeB, release, 0, id)
end
