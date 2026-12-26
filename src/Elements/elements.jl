#=
Element Definitions for Asap.jl
===============================

Core structural element types: frame elements and rigid links.

Eccentric connection support based on formulations from:
- FinEtoolsFlexStructures.jl by Petr Krysl - MIT License
=#

abstract type AbstractElement end
"""
    FrameElement{R}

The supertype of a frame element whose end releases are `R` (`FixedFixed`, `FixedFree`,
`FreeFixed`, `FreeFree` or `Joist`, from `Element`'s `release` keyword). [`Element`](@ref)
is the one concrete frame element; loads on a member ([`ElementLoad`](@ref)) and the
strip loads' beams name it by this type.
"""
abstract type FrameElement{R} <: AbstractElement end

# Element release type parameters
abstract type Release end
struct FixedFixed <: Release end
struct FixedFree <: Release end
struct FreeFixed <: Release end
struct FreeFree <: Release end
struct Joist <: Release end
struct FixedFreeTorsion <: Release end
struct FreeFixedTorsion <: Release end

# Releases that share one bending behaviour and differ only in torsion (register A-52(g)):
# `:fixedfree` / `:freefixed` drop torsion member-wide, the `_torsion` variants keep the
# St. Venant GJ/L (as `:joist` keeps it beside `:freefree`).
const _FixedFreeBending = Union{FixedFree, FixedFreeTorsion}
const _FreeFixedBending = Union{FreeFixed, FreeFixedTorsion}
# Releases whose local stiffness keeps the St. Venant torsion GJ/L member-wide.
const _TorsionKept = Union{Joist, FixedFreeTorsion, FreeFixedTorsion}

const _ReleaseDict = Dict(
    :fixedfixed => FixedFixed,
    :fixedfree => FixedFree,
    :freefixed => FreeFixed,
    :freefree => FreeFree,
    :joist => Joist,
    :fixedfree_torsion => FixedFreeTorsion,
    :freefixed_torsion => FreeFixedTorsion
)

"""
    Element(nodeStart, nodeEnd, section; id = :element, release = :fixedfixed, eccentricity = nothing)

Create a frame element.

# Arguments
- `nodeStart::Node`: Start node
- `nodeEnd::Node`: End node  
- `section::Section`: Cross-section properties

# Keyword Arguments
- `id::Symbol`: Optional identifier (default: `:element`)
- `release::Symbol`: End release condition (default: `:fixedfixed`)
- `eccentricity::Union{Nothing, NTuple{4}}`: Optional eccentric connection offsets, in m
  (plain SI numbers; a `Unitful` length is refused, so convert it at the call site)
  - `(e_start_axial, e_end_axial, e_transverse_y, e_transverse_z)`
  - The axial offsets must be zero: an `ArgumentError` is thrown otherwise, here and on
    every path that uses the offsets if the field is set later (`_offset_Te!`;
    conventions C-9). Rigid end zones are not defined.
  - When specified, the beam connects to nodes with these offsets from the node positions
  - Useful for modeling real connections where beam centroids don't align with nodes

# Available Releases
- `:fixedfixed` - all DOFs tied to nodes (default)
- `:fixedfree` - rotational DOFs released at end node (torsion dropped member-wide)
- `:freefixed` - rotational DOFs released at start node (torsion dropped member-wide)
- `:freefree` - all rotational DOFs released (truss behavior)
- `:joist` - all rotational DOFs except torsion released
- `:fixedfree_torsion` / `:freefixed_torsion` - bending as `:fixedfree` / `:freefixed`,
  St. Venant torsion GJ/L kept member-wide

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
    _log::Union{Nothing, EditLog}       # the edit log of the model that owns it (0060)

    function Element(nodeStart::Node, nodeEnd::Node, section::Section; id::Symbol = :element,
                     release = :fixedfixed, eccentricity = nothing)

        in(release, keys(_ReleaseDict)) || throw(ArgumentError(
            "Element: release $(repr(release)) not recognized; choose from: :fixedfixed, :freefixed, " *
            ":fixedfree, :freefree, :joist, :fixedfree_torsion, :freefixed_torsion"))

        ecc = _element_eccentricity(eccentricity, id)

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
            ecc,
            nothing
        )

        return element
    end
end

"""The eccentricity of element `id` in m, or zeros for `nothing`; throws for an axial
offset (rigid end zones are not defined; register A-41(d), conventions C-9). The rule of
the constructor and of `element.eccentricity = …` (0060 §2.3)."""
function _element_eccentricity(eccentricity, id)
    ecc = eccentricity === nothing ? (0.0, 0.0, 0.0, 0.0) : _eccentricity_m(eccentricity)
    (ecc[1] == 0 && ecc[2] == 0) || throw(ArgumentError(
        "Element (id :$id): axial offsets (e_start_f1, e_end_f1) = ($(ecc[1]), " *
        "$(ecc[2])) m are not defined (rigid end zones are not defined; register " *
        "A-41(d)). Use transverse offsets only."))
    return ecc
end

"""
Check if element has eccentric connections.
"""
has_eccentricity(elem::Element) = any(e != 0.0 for e in elem.eccentricity)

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
- The slave node must be a regular `Node` present in the model's node list. A tied
  slave DOF that is also a support is refused (release that DOF in the link, or
  remove the support; proposal 0061 Q4).
- Chained links (a master node that is itself another link's slave) are not
  supported and raise an error.
- Links belong to the model (`model.links`); every analysis reads them (proposal 0061).
"""
mutable struct RigidLink <: AbstractElement
    nodeA::Node                     # master
    nodeB::Node                     # slave
    release::NTuple{6, Bool}        # per-DOF: true = released (free), false = rigid
    elementID::Int64
    id::Symbol
    _log::Union{Nothing, EditLog}   # the edit log of the model that owns it (0060)
end

function RigidLink(nodeA::Node, nodeB::Node;
                   release::NTuple{6, Bool} = (false, false, false, false, false, false),
                   id::Symbol = :rigidlink)
    return RigidLink(nodeA, nodeB, release, 0, id, nothing)
end

"""
    element_release(element::Element) -> Symbol

The `release` keyword `element` was built with (`:fixedfixed`, `:joist`, …): the inverse
of the constructor's `_ReleaseDict` lookup, so a caller can write a model out and build it
again (G-7).
"""
element_release(::Element{R}) where {R} = only(k for (k, v) in _ReleaseDict if v === R)
