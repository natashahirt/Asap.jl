
# =============================================================================
# Helper: a global load vector in local axes, transverse components negated
# =============================================================================

"""
    _to_local_flip_yz(Rv, g1, g2, g3) -> (wx, −wy, −wz)

The global vector (g1, g2, g3) in the element's local axes, `Rv = element.R[1:3, 1:3]`
(rows x, y, z), with the **y and z components negated**: returns
`(x·g, −(y·g), −(z·g))`. The closed-form member-load fields (`VLine`, `MLine`, `DLine`,
`VPoint`, … in `force_functions.jl`, and the tributary fields) take a transverse load
as positive along local −y / −z and an axial load as positive along +x; this helper puts
a global load into that form, and only that (conventions C-7). It is not a rotation:
for the plain local components use `Rv * g`.
"""
@inline function _to_local_flip_yz(Rv, g1, g2, g3)
    @inbounds begin
        wx =  Rv[1,1]*g1 + Rv[1,2]*g2 + Rv[1,3]*g3
        wy = -(Rv[2,1]*g1 + Rv[2,2]*g2 + Rv[2,3]*g3)
        wz = -(Rv[3,1]*g1 + Rv[3,2]*g2 + Rv[3,3]*g3)
    end
    return wx, wy, wz
end

# =============================================================================
# ElementProps — pre-stripped element properties for hot-path loops
# =============================================================================

"""
    ElementProps{T, M}

Element properties read by `accumulate_force!` / `accumulatedisp!`, computed once per
element, all in number type `T` (`Float64` on the production path; dual numbers when the
demand tangent evaluates a member row at dual geometry and section, `demand_tangent`):
the 3×3 direction-cosine block `Rv`, the length `L` (m), and the section's `E`, `G`
(Pa), `A` (m²), `Ix`, `Iy` (m⁴), `Ay`, `Az` (m², `Inf` for Bernoulli–Euler): the
deflection kernels read `E`, `A` (axial span term), `Ix`, `Iy`; the shear parameters
([`_shear_params`](@ref)) `E`, `G`, `Ix`, `Iy`, `Ay`, `Az`.
"""
struct ElementProps{T <: Real, M <: AbstractMatrix{T}}
    Rv::M
    L::T
    E::T
    G::T
    A::T
    Ix::T   # I of the x–y plane (local y displacements), with Ay
    Iy::T   # I of the x–z plane (local z displacements), with Az
    Ay::T
    Az::T
end

"""Shear parameters `(Φy, Φz)` of the member ([`_shear_params`](@ref)), at `ep.L`."""
_shear_params(ep::ElementProps) = _shear_params(ep.E, ep.G, ep.Ix, ep.Iy, ep.Ay, ep.Az, ep.L)

"""Element properties of `element` from its processed geometry and section."""
@inline function ElementProps(element::AbstractElement)
    ElementProps(
        (@view element.R[1:3, 1:3]),
        element.length,
        element.section.E,
        element.section.G,
        element.section.A,
        element.section.Ix,
        element.section.Iy,
        element.section.Ay,
        element.section.Az,
    )
end

# =============================================================================
# _fill_uglobal! — fill 12-vec with nodal displacements (avoids [start; end] concat)
# =============================================================================

"""
    _fill_uglobal!(buf, element)

Fill a 12-element buffer with nodal displacements directly from element node
data.  DOFs 1-3 are translations (m), DOFs 4-6 are rotations (rad).
Avoids the `[start; end]` concatenation.
"""
@inline function _fill_uglobal!(buf::Vector{Float64}, element::AbstractElement)
    ds = element.nodeStart.displacement
    de = element.nodeEnd.displacement
    for i in 1:6  # bounds-checked: an unanalysed node has empty displacement
        buf[i]     = ds[i]
        buf[i + 6] = de[i]
    end
    return buf
end

