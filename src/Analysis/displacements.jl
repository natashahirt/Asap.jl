"""
    _deflections!(out, element, u_e, loads, xs, ws) -> out

The one member-deflection kernel. Writes the local displacements of `element` at the
stations `xs` (m from the start node) into `out = (Dx, Dy, Dz)` (m), for the global
element displacement vector `u_e` (the 12 entries of `u` at `element.globalID`; m, rad)
and the member loads `loads` on the element. Reads no node or model field; `ws` is the
caller's [`_frame_scratch`](@ref).

1. End motion: `ũ = Te·R·u_e` (`Te` only on an eccentric element, so `ũ` is the motion
   of the member ends on the offset line; axial offsets throw, `_member_Te!`), masked
   by `etype2DOF`, with the released ends' slopes from [`release_end_rotations!`](@ref).
   Axial: linear between `ũ₁` and `ũ₇`. Transverse: the Hermite cubic through
   `(v₁, θ₁, v₂, θ₂)`, in the local xy plane `(ũ₂, ũ₆, ũ₈, ũ₁₂)` and in the local xz
   plane `(ũ₃, −ũ₅, ũ₉, −ũ₁₁)`.
2. Span sag: each load's particular solution (`accumulatedisp!`), zero at both ends,
   transverse only.
"""
function _deflections!(out, element::Element, u_e::AbstractVector{Float64},
                       loads, xs::AbstractVector{Float64}, ws)
    ul = mul!(ws.a, element.R, u_e)
    Te = _member_Te!(ws, element, "deflections")
    Te === nothing || lmul!(UnitUpperTriangular(Te), ul)
    mask = etype2DOF[typeof(element)]
    @inbounds for i in 1:12
        ul[i] *= mask[i]
    end
    L = element.length
    release_end_rotations!(ul, element, L)

    uX1 = ul[1];  uX2 = ul[7]
    uY1 = ul[2];  uY2 = ul[6];  uY3 = ul[8];  uY4 = ul[12]
    uZ1 = ul[3];  uZ2 = -ul[5]; uZ3 = ul[9];  uZ4 = -ul[11]

    @inbounds for (i, x) in enumerate(xs)
        xL = x / L
        out.Dx[i] = (1 - xL) * uX1 + xL * uX2
        n1 = 1 - 3xL^2 + 2xL^3
        n2 = x * (1 - xL)^2
        n3 = 3xL^2 - 2xL^3
        n4 = x^2/L * (-1 + xL)
        out.Dy[i] = n1*uY1 + n2*uY2 + n3*uY3 + n4*uY4
        out.Dz[i] = n1*uZ1 + n2*uZ2 + n3*uZ3 + n4*uZ4
    end

    ep = ElementProps(element)
    for load in loads
        accumulatedisp!(load, xs, out.Dy, out.Dz, ep)
    end
    return out
end

"""`_deflections!` output vectors `(Dx, Dy, Dz)` of length `n`."""
_deflections_out(n::Integer) = (Dx = Vector{Float64}(undef, n), Dy = Vector{Float64}(undef, n),
                                Dz = Vector{Float64}(undef, n))

# =============================================================================
# accumulatedisp!  —  LineLoad
# =============================================================================

"""
Accumlate the internal forces cause by a line load to an element
"""
function accumulatedisp!(
    load::LineLoad, 
    xvals::AbstractVector{Float64}, 
    Dy::Vector{Float64},
    Dz::Vector{Float64},
    ep::ElementProps)

    v1 = load.value[1]
    v2 = load.value[2]
    v3 = load.value[3]
    _, wy, wz = _rotate_to_local(ep.Rv, v1, v2, v3)

    @inbounds for i in eachindex(xvals)
        Dy[i] -= DLine(load.element, wy, ep.L, xvals[i], ep.E, ep.Ix)
        Dz[i] -= DLine(load.element, wz, ep.L, xvals[i], ep.E, ep.Iy)
    end
end


# =============================================================================
# accumulatedisp!  —  PointLoad
# =============================================================================

"""
Accumlate the internal forces cause by a point load to an element
"""
function accumulatedisp!(
    load::PointLoad, 
    xvals::AbstractVector{Float64}, 
    Dy::Vector{Float64},
    Dz::Vector{Float64},
    ep::ElementProps)

    frac = load.position

    v1 = load.value[1]
    v2 = load.value[2]
    v3 = load.value[3]
    _, py, pz = _rotate_to_local(ep.Rv, v1, v2, v3)

    @inbounds for i in eachindex(xvals)
        Dy[i] -= DPoint(load.element, py, ep.L, xvals[i], frac, ep.E, ep.Ix)
        Dz[i] -= DPoint(load.element, pz, ep.L, xvals[i], frac, ep.E, ep.Iy)
    end
end


# =============================================================================
# accumulatedisp!  —  TributaryLoad
# =============================================================================

"""
Accumulate the displacement caused by a TributaryLoad to an element.
TributaryLoad represents a piecewise linear distributed load based on tributary widths.
The release-specific point-load deflection [`DPoint`](@ref) is integrated
against the load intensity, so the result is exact for every segment.
"""
function accumulatedisp!(
    load::TributaryLoad, 
    xvals::AbstractVector{Float64}, 
    Dy::Vector{Float64},
    Dz::Vector{Float64},
    ep::ElementProps)

    element = load.element
    L = ep.L

    d1, d2, d3 = load.direction
    _, uy, uz = _rotate_to_local(ep.Rv, d1, d2, d3)
    w = intensities(load)
    positions = load.positions

    for i in 1:(length(positions) - 1)
        a = positions[i] * L
        b = positions[i + 1] * L
        (b - a) < 1e-12 && continue
        wa, wb = w[i], w[i + 1]
        (abs(wa) + abs(wb)) < 1e-12 && continue
        wf(ξ) = wa + (wb - wa) * (ξ - a) / (b - a)
        @inbounds for j in eachindex(xvals)
            x = xvals[j]
            # DPoint is a polynomial in the load position on each side of x.
            fy(ξ) = wf(ξ) * DPoint(element, 1.0, L, x, ξ / L, ep.E, ep.Ix)
            fz(ξ) = wf(ξ) * DPoint(element, 1.0, L, x, ξ / L, ep.E, ep.Iy)
            lo, hi = a, b
            mid = clamp(x, lo, hi)
            Iy = _gauss3_integral(fy, lo, mid) + _gauss3_integral(fy, mid, hi)
            Iz = _gauss3_integral(fz, lo, mid) + _gauss3_integral(fz, mid, hi)
            Dy[j] -= uy * Iy
            Dz[j] -= uz * Iz
        end
    end
    isempty(load.moment_positions) || _accumulatedisp_couple!(load, xvals, Dy, Dz, ep)
    return nothing
end

"""
    _accumulatedisp_couple!(load::TributaryLoad, xvals, Dy, Dz, ep)

Add the span sag of the load's distributed moment: that of its equivalent transverse
loads (`_couple_piece`; exact, derivation at `_fem_couple!`), `Δ` along local +y (+z)
spread over each piece, against the release-specific point-load deflection `DPoint`
(Maxwell reciprocity). `DPoint` vanishes for a load at either end, so the jumps at the
member ends add nothing; a piece is split at `x`, where `DPoint` has a kink.
"""
function _accumulatedisp_couple!(load::TributaryLoad, xvals, Dy, Dz, ep::ElementProps)
    el, L, R3 = load.element, ep.L, ep.Rv
    mpos, ms, p = load.moment_positions, load.moments, load.pressure
    @inbounds for k in 0:length(mpos)
        a, b, Δy, Δz, _, _ = _couple_piece(R3, mpos, ms, p, L, k)
        for j in eachindex(xvals)
            x = xvals[j]
            if b > a
                m = clamp(x, a, b)
                Iy = (_gauss3_integral(ξ -> DPoint(el, 1.0, L, x, ξ / L, ep.E, ep.Ix), a, m) +
                      _gauss3_integral(ξ -> DPoint(el, 1.0, L, x, ξ / L, ep.E, ep.Ix), m, b)) / (b - a)
                Iz = (_gauss3_integral(ξ -> DPoint(el, 1.0, L, x, ξ / L, ep.E, ep.Iy), a, m) +
                      _gauss3_integral(ξ -> DPoint(el, 1.0, L, x, ξ / L, ep.E, ep.Iy), m, b)) / (b - a)
            else
                Iy = DPoint(el, 1.0, L, x, a / L, ep.E, ep.Ix)
                Iz = DPoint(el, 1.0, L, x, a / L, ep.E, ep.Iy)
            end
            Dy[j] += Δy * Iy                  # a load along +y: `Dy -= uy·I`, uy = −1
            Dz[j] += Δz * Iz
        end
    end
    return nothing
end

"""
    _gauss3_integral(f, lo, hi) -> Float64

Three-point Gauss–Legendre integral of `f` over `[lo, hi]`; exact for a
polynomial of degree ≤ 5.
"""
@inline function _gauss3_integral(f, lo, hi)
    hi - lo < 1e-15 && return 0.0
    h = (hi - lo) / 2
    m = (hi + lo) / 2
    s = 0.0
    @inbounds for k in 1:3
        s += _GAUSS3_W[k] * f(m + h * _GAUSS3_ξ[k])
    end
    return h * s
end


# =============================================================================
# accumulatedisp!  —  GravityLoad
# =============================================================================

"""
Accumulate the displacement cause by a GravityLoad (self-weight) to an element.
GravityLoad applies a distributed load equal to ρ * A * g in the global -Z direction.
"""
function accumulatedisp!(
    load::GravityLoad, 
    xvals::AbstractVector{Float64}, 
    Dy::Vector{Float64},
    Dz::Vector{Float64},
    ep::ElementProps)

    element = load.element

    ρ = element.section.ρ
    A = element.section.A
    g = load.factor
    w_mag = ρ * A * g

    _, wy, wz = _rotate_to_local(ep.Rv, 0.0, 0.0, -w_mag)

    @inbounds for i in eachindex(xvals)
        Dy[i] -= DLine(element, wy, ep.L, xvals[i], ep.E, ep.Ix)
        Dz[i] -= DLine(element, wz, ep.L, xvals[i], ep.E, ep.Iy)
    end
end


# =============================================================================
# ElementDisplacements
# =============================================================================

struct ElementDisplacements
    element::Element
    resolution::Integer
    x::Vector{Float64}
    ulocal::Matrix{Float64}
    uglobal::Matrix{Float64}
    basepositions::Matrix{Float64}
end

"""
    ElementDisplacements(element::Element, model; resolution = 20)

Get the local/global displacements of an element
"""
function ElementDisplacements(element::AbstractElement, model::Union{FrameModel, Model}; resolution = 20)
    element_loads = get_elemental_loads(model)
    return ElementDisplacements(element, element_loads[element.elementID]; resolution=resolution)
end

"""
    ElementDisplacements(element, loads; resolution=20)

Local and global displacements of `element` from its nodes' `displacement` fields and
the member loads `loads` ([`_deflections!`](@ref)).
"""
function ElementDisplacements(element::AbstractElement, loads_for_elem::AbstractVector{<:AbstractLoad}; resolution = 20)
    return _element_displacements((element,), (loads_for_elem,), resolution, resolution)
end

function ElementDisplacements(elements::AbstractVector{<:AbstractElement}, model::Union{FrameModel, Model}; resolution = 20)
    per_elem_res = max(Int(round(resolution / length(elements))), 2)
    by_id = get_elemental_loads(model)
    return _element_displacements(elements, [by_id[el.elementID] for el in elements],
                                  resolution, per_elem_res)
end

"""
    _element_displacements(elements, el_loads, resolution, per_elem_res)

The displacements of the ordered `elements` of one physical member, `per_elem_res`
stations each, from their nodes' `displacement` fields and the member loads
`el_loads[i]` of `elements[i]` ([`_deflections!`](@ref)).
"""
function _element_displacements(elements, el_loads, resolution::Integer, per_elem_res::Integer)
    total_pts = per_elem_res * length(elements)
    xstore        = Vector{Float64}(undef, total_pts)
    ulocal_all    = Matrix{Float64}(undef, 3, total_pts)
    uglobal_all   = Matrix{Float64}(undef, 3, total_pts)
    basepoint_all = Matrix{Float64}(undef, 3, total_pts)
    D = _deflections_out(per_elem_res)
    ws = _frame_scratch()
    u_e = Vector{Float64}(undef, 12)
    k = 0

    for (i, element) in enumerate(elements)
        rng = range(0, element.length, per_elem_res)
        _deflections!(D, element, _fill_uglobal!(u_e, element), el_loads[i], rng, ws)

        lx, ly, lz = element.LCS[1], element.LCS[2], element.LCS[3]
        px, py, pz = element.nodeStart.position
        x_offset = k > 0 ? xstore[k] : 0.0
        @inbounds for j in 1:per_elem_res
            k += 1
            xstore[k] = x_offset + rng[j]
            dx, dy, dz = D.Dx[j], D.Dy[j], D.Dz[j]
            ulocal_all[1,k] = dx
            ulocal_all[2,k] = dy
            ulocal_all[3,k] = dz
            # Rotate local → global using the LCS vectors
            uglobal_all[1,k] = dx*lx[1] + dy*ly[1] + dz*lz[1]
            uglobal_all[2,k] = dx*lx[2] + dy*ly[2] + dz*lz[2]
            uglobal_all[3,k] = dx*lx[3] + dy*ly[3] + dz*lz[3]
            # Base positions along the element axis
            basepoint_all[1,k] = px + lx[1] * rng[j]
            basepoint_all[2,k] = py + lx[2] * rng[j]
            basepoint_all[3,k] = pz + lx[3] * rng[j]
        end
    end

    return ElementDisplacements(elements[1], resolution, xstore, ulocal_all, uglobal_all, basepoint_all)
end

"""
    displacements(model, increment)

Get the displacements of all elements in a model.

# Arguments
- `model` - Structural model (FrameModel or Model)
- `increment` - Distance between sampling points, a plain number in m (SI; convert a `Unitful` length at the call site, naming the unit)
"""
function displacements(model::FrameModel, increment::Real)
    inc_m = Float64(increment)

    results = Vector{ElementDisplacements}()
    sizehint!(results, length(model.elements))
    for element in model.elements
        L = element.length
        n = max(Int(round(L / inc_m)), 2)

        push!(results, ElementDisplacements(element, model; resolution = n))
    end

    return results
end

function displacements(model::Model, increment::Real)
    inc_m = Float64(increment)
    
    if isempty(model.frame_elements)
        return ElementDisplacements[]
    end
    
    results = Vector{ElementDisplacements}()
    ids = groupbyid(model.frame_elements)
    sizehint!(results, length(ids))

    for id in ids
        elements = model.frame_elements[id]
        L = sum(el.length for el in elements)
        n = max(Int(round(L / inc_m)), 2)

        push!(results, ElementDisplacements(elements, model; resolution = n))
    end

    return results
end



# =============================================================================
# Vertical deflection from an arbitrary displacement vector and load case
# =============================================================================

"""
    deflection_axis_local(element) -> Union{Nothing, NTuple{2, Float64}}

Components `(n_y, n_z)`, along the element's local y and z axes, of the unit
vector `n` that is perpendicular to the element axis and lies in the vertical
plane containing it:

    n = (ẑ − (ẑ·x̂) x̂) / |ẑ − (ẑ·x̂) x̂|

with `ẑ` the global +Z axis and `x̂` the element axis. `n` depends only on the
element's direction, not on its roll angle Ψ, so a horizontal beam returns the
global vertical for the default Ψ = π/2 (local y vertical), for Ψ = 0 (local z
vertical), and for any other roll. Returns `nothing` for a vertical element,
which has no such plane.
"""
function deflection_axis_local(element::AbstractElement)
    lx, ly, lz = element.LCS[1], element.LCS[2], element.LCS[3]
    c = lx[3]
    nx = -c * lx[1]
    ny = -c * lx[2]
    nz = 1.0 - c * lx[3]
    nn = sqrt(nx^2 + ny^2 + nz^2)
    nn < 1e-6 && return nothing
    n_y = (nx * ly[1] + ny * ly[2] + nz * ly[3]) / nn
    n_z = (nx * lz[1] + ny * lz[2] + nz * lz[3]) / nn
    return (n_y, n_z)
end

"""
    element_deflection_profile(element, u, loads; resolution=20) -> Vector{Float64}

Transverse deflection (m) of `element` at `resolution` evenly spaced stations
from the start node to the end node, for the global displacement vector `u` and
the member loads `loads` that produced it.

Each station is the sum of
1. the Hermite cubic through the element's end translations and slopes, read
   from `u` after the `etype2DOF` mask and [`release_end_rotations!`](@ref) (on an
   eccentric element, of the member ends on the offset line), and
2. the member-load particular solution of every load in `loads`
   ([`accumulatedisp!`](@ref)), which is zero at both ends;

both from the one kernel [`_deflections!`](@ref).

Without part 2 a span modelled as one element reports no deflection from its own
load. `loads` must be the element loads of the same case as `u`, all on
`element`; a load on another element throws.

The returned value is the component along [`deflection_axis_local`](@ref): the
deflection in the vertical plane through the member, positive toward global +Z,
which is the deflection that span/δ serviceability limits measure. It is the
absolute displacement, so it includes movement of the member's end nodes. A
vertical element has no vertical plane; it returns the transverse magnitude
`√(Dy² + Dz²)` instead.
"""
function element_deflection_profile(element::AbstractElement,
                                    u::AbstractVector{<:Real},
                                    loads::AbstractVector{<:AbstractLoad};
                                    resolution::Int = 20)
    resolution >= 2 || throw(ArgumentError(
        "element_deflection_profile: resolution must be at least 2 (got $resolution)"))
    element.length > 0 || throw(ArgumentError(
        "element_deflection_profile: element $(element.elementID) has zero length"))
    for load in loads
        load.element === element || throw(ArgumentError(
            "element_deflection_profile: a load on element $(load.element.elementID) " *
            "was passed for element $(element.elementID)"))
    end
    u_e = Vector{Float64}(undef, 12)
    gid = element.globalID
    @inbounds for i in 1:12
        u_e[i] = u[gid[i]]
    end
    D = _deflections!(_deflections_out(resolution), element, u_e, loads,
                      range(0.0, element.length, resolution), _frame_scratch())
    Dy, Dz = D.Dy, D.Dz

    axis = deflection_axis_local(element)
    out = Vector{Float64}(undef, resolution)
    if axis === nothing
        @inbounds for i in 1:resolution
            out[i] = hypot(Dy[i], Dz[i])
        end
    else
        n_y, n_z = axis
        @inbounds for i in 1:resolution
            out[i] = n_y * Dy[i] + n_z * Dz[i]
        end
    end
    return out
end

"""
    frame_loads_by_element(model, loads) -> Vector{Vector{AbstractLoad}}

Member loads in `loads`, grouped by frame element in model order
(`model.elements` for a `FrameModel`, `model.frame_elements` for a `Model`).
Loads are matched to elements by identity, not `elementID`. An `AreaLoad`
distributed to frame elements contributes its tributary member loads; nodal
loads, nodal area loads, and shell-element loads carry no member load and are
skipped. A load on a frame element that is not in the model throws.
"""
function frame_loads_by_element(model::Union{FrameModel, Model},
                                loads::AbstractVector{<:AbstractLoad})
    elements = model isa FrameModel ? model.elements : model.frame_elements
    index = IdDict{Any, Int}()
    for (i, el) in enumerate(elements)
        index[el] = i
    end
    out = [AbstractLoad[] for _ in elements]
    function add!(load)
        i = get(index, load.element, 0)
        i == 0 && throw(ArgumentError(
            "frame_loads_by_element: a $(nameof(typeof(load))) is on a frame element " *
            "that is not in the model"))
        push!(out[i], load)
    end
    for load in loads
        if load isa AreaLoad
            load.distribute_to isa Symbol && continue
            foreach(add!, _tributary_split!(load))
        elseif hasproperty(load, :element) && load.element isa FrameElement
            add!(load)
        end
    end
    return out
end

"""
    element_deflection_profiles(model, u, loads; resolution=20) -> Vector{Vector{Float64}}

[`element_deflection_profile`](@ref) for every frame element, in model order,
for the displacement vector `u` of one load case and that case's `loads`.
Profiles of separate cases on the same stiffness add station by station.
"""
function element_deflection_profiles(model::Union{FrameModel, Model},
                                     u::AbstractVector{<:Real},
                                     loads::AbstractVector{<:AbstractLoad};
                                     resolution::Int = 20)
    length(u) == model.nDOFs || throw(DimensionMismatch(
        "element_deflection_profiles: u has length $(length(u)), the model has " *
        "$(model.nDOFs) DOFs"))
    elements = model isa FrameModel ? model.elements : model.frame_elements
    by_el = frame_loads_by_element(model, loads)
    return [element_deflection_profile(el, u, by_el[i]; resolution = resolution)
            for (i, el) in enumerate(elements)]
end

"""
    element_max_deflections(model, u, loads; resolution=20) -> Dict{Int, Float64}

Largest absolute [`element_deflection_profile`](@ref) value (m) of each frame
element, keyed by `elementID` (the largest over elements that share an ID), for
the displacement vector `u` of one load case and that case's `loads`.

`u` can be any solved vector (service dead, live, or their sum) and the model is
not mutated, apart from caching the tributary loads of an `AreaLoad`. Pass the
loads of the same case: the member-load term is what gives a span modelled as
one element its own deflection. For the deflection of a sum of cases, add the
profiles from [`element_deflection_profiles`](@ref) before taking the maximum.
"""
function element_max_deflections(model::Union{FrameModel, Model},
                                 u::AbstractVector{<:Real},
                                 loads::AbstractVector{<:AbstractLoad};
                                 resolution::Int = 20)
    elements = model isa FrameModel ? model.elements : model.frame_elements
    profiles = element_deflection_profiles(model, u, loads; resolution = resolution)
    result = Dict{Int, Float64}()
    sizehint!(result, length(elements))
    for (i, el) in enumerate(elements)
        δ = maximum(abs, profiles[i])
        eid = el.elementID
        result[eid] = max(get(result, eid, 0.0), δ)
    end
    return result
end
