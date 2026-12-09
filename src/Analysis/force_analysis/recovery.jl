# =============================================================================
# ElementInternalForces  —  struct
# =============================================================================

"""
    ElementInternalForces

Internal force results for a frame element (beam/column).

# Fields
- `element::Element` - Reference to the frame element
- `resolution::Integer` - Number of sampling points
- `x::Vector{Float64}` - Position along element [m]
- `P::Vector{Float64}` - Axial force [N]
- `My::Vector{Float64}` - Bending moment about local Y [N·m]
- `Vy::Vector{Float64}` - Shear force in local Y [N]
- `Mz::Vector{Float64}` - Bending moment about local Z [N·m]
- `Vz::Vector{Float64}` - Shear force in local Z [N]
- `T::Vector{Float64}` - Torsion about the local x axis [N·m] (see [`_internal_forces!`](@ref))
"""
struct ElementInternalForces
    element::Element
    resolution::Integer
    x::Vector{Float64}
    P::Vector{Float64}
    My::Vector{Float64}
    Vy::Vector{Float64}
    Mz::Vector{Float64}
    Vz::Vector{Float64}
    T::Vector{Float64}
end

# =============================================================================
# The sampled-force kernel
# =============================================================================

"""
    _frame_scratch() -> NamedTuple

Scratch for the frame recovery kernels ([`_internal_forces!`](@ref),
[`_deflections!`](@ref)): two 12-vectors and a 12×12 matrix for `Te`. One per task;
the kernels share nothing else.
"""
_frame_scratch() = (a = zeros(12), b = zeros(12), Te = zeros(12, 12))

"""
    _forces_out(n) -> NamedTuple

Output vectors `(P, Vy, Vz, T, My, Mz)` of length `n` for [`_internal_forces!`](@ref).
"""
_forces_out(n::Integer) = (P = Vector{Float64}(undef, n), Vy = Vector{Float64}(undef, n),
                           Vz = Vector{Float64}(undef, n), T = Vector{Float64}(undef, n),
                           My = Vector{Float64}(undef, n), Mz = Vector{Float64}(undef, n))

"""
    _member_Te!(ws, element, quantity) -> Union{Nothing, Matrix{Float64}}

The eccentricity transform `Te` of `element` (`eccentricity_transformation!`, written into
`ws.Te`), or `nothing` when the element has no offset. An eccentric element is a member
on the offset line tied to its nodes by rigid arms, `u_member = Te·u_node` in local
coordinates (`_frame_K_to_global!`). Axial offsets (`e_start_f1`, `e_end_f1`) throw an
`ArgumentError` naming `quantity` and the element: the member's length and end positions
are not defined until rigid end zones are (solve_plan §2.4, Q16).
"""
function _member_Te!(ws, element::Element, quantity::String)
    has_eccentricity(element) || return nothing
    e = element.eccentricity
    (e[1] == 0 && e[2] == 0) || throw(ArgumentError(
        "$quantity of element (id :$(element.id), elementID $(element.elementID)) with " *
        "axial offsets (e_start_f1, e_end_f1) = ($(e[1]), $(e[2])) m: the member's length " *
        "and end positions are not defined for axial offsets (rigid end zones are not " *
        "defined). Use transverse offsets only."))
    return eccentricity_transformation!(ws.Te, e...)
end

"""
    _internal_forces!(out, element, u_e, loads, xs, ws) -> out

The one sampled-force kernel. Writes the internal forces of `element` at the stations
`xs` (m from the start node) into `out = (P, Vy, Vz, T, My, Mz)` (N, N·m), for the
global element displacement vector `u_e` (the 12 entries of `u` at `element.globalID`;
m, rad) and the member loads `loads` on the element. Reads no node or model field;
`ws` is the caller's [`_frame_scratch`](@ref).

The end-force part is `f̃ = Te⁻ᵀ·R·K·u_e` masked by `etype2DOF` (`Te⁻ᵀ` only on an
eccentric element: `R·K·u_e = Teᵀ·K_l·Te·R·u_e` is the force at the nodes, so
`f̃ = K_l·Te·R·u_e` is the force at the member ends on the offset line; `Te` is unit
upper triangular, so the solve is exact). With the start-end sign map

    P = −f̃₁,  Vy = f̃₂,  Vz = f̃₃,  T = −f̃₄,  My = Vy·x − f̃₆,  Mz = Vz·x + f̃₅,

then each load's field from `accumulate_force!`. The end-force part of the torsion is
zero by construction for `FixedFree`, `FreeFixed` and `FreeFree`, whose local K has
`G = J = 0` (`_frame_local_K!`; `Joist` and the `_torsion` one-end releases keep GJ); a `TributaryLoad` with a distributed torque adds its
own field (its start share after the release, less the torque applied up to `x`).
"""
function _internal_forces!(out, element::Element, u_e::AbstractVector{Float64},
                           loads, xs::AbstractVector{Float64}, ws)
    mul!(ws.a, element.K, u_e)
    return _internal_forces_Ku!(out, element, ws.a, loads, xs, ws)
end

"""
    _internal_forces_Ku!(out, element, Ku, loads, xs, ws, Rm = element.R,
                         ep = ElementProps(element), magof = _load_magnitude) -> out

[`_internal_forces!`](@ref) from `Ku = K·u_e` (N, N·m; the element's global end forces)
in place of `u_e`. `Ku` may be `ws.a`. Generic in the number type: the demand tangent
([`demand_tangent`](@ref)) evaluates a member row with dual `Ku`, stations `xs`,
rotation `Rm` and properties `ep` (the element's geometry and section at dual end
positions) and `magof(load)`, each load's data in the form of [`_load_magnitude`](@ref)
(the load's own by default; in dual numbers for the tangent).
`out` and `ws.a`, `ws.b` are then dual vectors; `ws.Te` stays `Float64` (the offsets are
not parameters).
"""
function _internal_forces_Ku!(out, element::Element, Ku::AbstractVector,
                              loads, xs::AbstractVector, ws, Rm::AbstractMatrix = element.R,
                              ep::ElementProps = ElementProps(element), magof = _load_magnitude)
    f = ws.b
    mul!(f, Rm, Ku)
    Te = _member_Te!(ws, element, "internal forces")
    Te === nothing || ldiv!(transpose(UnitUpperTriangular(Te)), f)
    mask = etype2DOF[typeof(element)]
    @inbounds for i in 1:12
        f[i] *= mask[i]
    end

    Pstart  = -f[1]
    Vystart =  f[2]
    Vzstart =  f[3]
    Tstart  = -f[4]
    Mystart =  f[6]
    Mzstart = -f[5]
    @inbounds for (j, x) in enumerate(xs)
        out.P[j]  = Pstart
        out.Vy[j] = Vystart
        out.Vz[j] = Vzstart
        out.T[j]  = Tstart
        out.My[j] = Vystart * x - Mystart
        out.Mz[j] = Vzstart * x - Mzstart
    end

    for load in loads
        accumulate_force!(load, xs, out.P, out.My, out.Vy, out.Mz, out.Vz, out.T, ep, magof)
    end
    return out
end

# =============================================================================
# ElementInternalForces  —  constructors
# =============================================================================

"""Sample `element` at `resolution` evenly spaced stations ([`_internal_forces!`](@ref))."""
function _element_internal_forces(element::Element, u_e::AbstractVector{Float64},
                                  loads, resolution::Integer)
    xs = range(0, element.length, resolution)
    o = _internal_forces!(_forces_out(resolution), element, u_e, loads, xs, _frame_scratch())
    return ElementInternalForces(element, resolution, collect(xs), o.P, o.My, o.Vy, o.Mz, o.Vz, o.T)
end

"""
    ElementInternalForces(element, model; resolution=20)

Internal force sampling for a frame element from a solved model (`model.u` and the
model's member loads on the element).
"""
function ElementInternalForces(element::AbstractElement, model::Model; resolution = 20)
    loads = get_elemental_loads(model)[element.elementID]
    return _element_internal_forces(element, model.u[element.globalID], loads, resolution)
end

"""
    ElementInternalForces(element::Element, loads; resolution = 20)

Internal force sampling for a frame element from its nodes' `displacement` fields and
the member loads `loads`.
"""
function ElementInternalForces(element::AbstractElement, loads::AbstractVector{<:AbstractLoad}; resolution = 20)
    u_e = _fill_uglobal!(Vector{Float64}(undef, 12), element)
    return _element_internal_forces(element, u_e, loads, resolution)
end

"""
    ElementInternalForces(model::Model, increment)

Get the internal forces of all frame elements in a Model.

# Arguments
- `model` - Model (may contain both frame and shell elements)
- `increment` - Distance between sampling points, a plain number in m (SI; convert a `Unitful` length at the call site, naming the unit)

# Returns
Vector of `ElementInternalForces`, one per frame element.
"""
function ElementInternalForces(model::Model, increment::Real)
    return [ElementInternalForces(element, model; resolution = max(Int(round(element.length / increment)), 2))
            for element in model.frame_elements]
end
