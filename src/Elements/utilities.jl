"""
Extract all elements with a given ID
elements = Vector{Element}()
elements[:outerEdges]
"""
function Base.getindex(elements::Vector{<:AbstractElement}, i::Symbol)
    return [element for element in elements if element.id == i]
end

function Base.findall(elements::Vector{<:AbstractElement}, i::Symbol)
    return findall([element.id == i for element in elements])
end

function Base.getindex(elements::Vector{TrussElement}, i::Symbol)
    return [element for element in elements if element.id == i]
end

function Base.findall(elements::Vector{TrussElement}, i::Symbol)
    return findall([element.id == i for element in elements])
end

"""Chord `nodeEnd.position − nodeStart.position` of an element (m), a 3-tuple."""
@inline _chord(element::AbstractElement) = element.nodeEnd.position .- element.nodeStart.position

"""Length of an element in m: the distance between its end nodes (allocation-free)."""
Base.length(element::T) where {T<:AbstractElement} = norm(_chord(element))

function length!(element::T) where {T<:AbstractElement}
    L = length(element)
    L > 0 || error("Zero-length element detected between nodes at " *
        "$(element.nodeStart.position) — check for coincident nodes (id=:$(element.id))")
    element.length = L
end


"""
    local_x(element::AbstractElement; unit = true)

Get the local x vector of an element: element.nodeEnd.position - element.nodeStart.position.
`unit = true` gives the normalized vector.
"""
function local_x(element::T; unit = true) where {T<:AbstractElement}
    x = _chord(element)  # m
    collect(unit ? _normalize3(x) : x)
end

"""
    _normalize3(x) -> NTuple{3}

`LinearAlgebra.normalize` of a 3-vector, on a tuple and allocation-free: the same
operations (`norm`, then a multiply by `inv(norm)`, or the scaled branch for a tiny
norm; `LinearAlgebra.__normalize!`), so the result is bitwise `Tuple(normalize(x))`.
Generic in the number type.
"""
@inline function _normalize3(x)
    nrm = norm((x[1], x[2], x[3]))
    δ = inv(prevfloat(typemax(nrm)))
    if nrm ≥ δ
        s = inv(nrm)
        return (x[1] * s, x[2] * s, x[3] * s)
    end
    εδ = eps(one(nrm)) / δ
    s = inv(nrm * εδ)
    return ((x[1] * εδ) * s, (x[2] * εδ) * s, (x[3] * εδ) * s)
end

"""
    _lcs_unit(x, Ψ) -> (x̂, ŷ, ẑ)

Local coordinate system unit vectors of a frame member with unit local x vector `x`
and roll angle `Ψ`, as three 3-tuples (allocation-free). Generic in the number type.
A member along global Y (`_frame_Y_aligned`) has its x snapped to ±Y and y, z set by
sign(x_y) and Ψ; any other member has ẑ̄ = x × Y, ȳ = ẑ̄ × x rolled by Ψ. The
operations are the element-wise ones of the vector form it replaced (bitwise).
"""
function _lcs_unit(xvec, Ψ)
    c = cos(Ψ); s = sin(Ψ)
    if _frame_Y_aligned(xvec)
        # x̂ = CYx·Y, ŷ = −CYx·X·cos Ψ + sin Ψ·Z, ẑ = CYx·X·sin Ψ + cos Ψ·Z (component-wise)
        C = xvec[2] #cosine to global Y axis
        xv = (C * 0.0, C * 1.0, C * 0.0)
        yvec = ((-C * 1.0) * c + s * 0.0, (-C * 0.0) * c + s * 0.0, (-C * 0.0) * c + s * 1.0)
        zvec = ((C * 1.0) * s + c * 0.0, (C * 0.0) * s + c * 0.0, (C * 0.0) * s + c * 1.0)
        return (xv, yvec, zvec)
    end
    xv = (xvec[1], xvec[2], xvec[3])
    zb = _normalize3(_cross3(xv, (0, 1, 0)))
    yb = _normalize3(_cross3(zb, xv))
    yvec = (c * yb[1] + s * zb[1], c * yb[2] + s * zb[2], c * yb[3] + s * zb[3])
    zvec = (-s * yb[1] + c * zb[1], -s * yb[2] + c * zb[2], -s * yb[3] + c * zb[3])
    return (xv, yvec, zvec)
end

"""The stored form of local axes, `[x̂, ŷ, ẑ]` as vectors (`element.LCS`)."""
_lcs_vectors(axes) = [collect(axes[1]), collect(axes[2]), collect(axes[3])]

"""`true` when the local axes `axes` (three 3-tuples) equal the stored `LCS` exactly."""
_lcs_equal(axes, LCS::Vector{Vector{Float64}}) =
    length(LCS) == 3 && _axis_equal(axes[1], LCS[1]) && _axis_equal(axes[2], LCS[2]) &&
    _axis_equal(axes[3], LCS[3])
_axis_equal(a, v::AbstractVector) = length(v) == 3 && a[1] == v[1] && a[2] == v[2] && a[3] == v[3]

"""
    lcs!(element::AbstractElement, Ψ::Float64)

Store the local coordinate system unit vectors [local_x, local_y, local_z] of an
element at roll angle Ψ (`_lcs_unit` of its unit chord).
"""
lcs!(element::AbstractElement, Ψ::Float64) =
    (element.LCS = _lcs_vectors(_lcs_unit(_normalize3(_chord(element)), Ψ)))

"""
    lcs(xin::AbstractVector, Ψ::Real)

Local coordinate system unit vectors [local_x, local_y, local_z] of a member with
local x direction `xin` (a 3-vector of any length scale) and roll angle Ψ. Throws
`ArgumentError` unless `xin` has exactly 3 entries.
"""
function lcs(xin::AbstractVector, Ψ::Real)
    length(xin) == 3 || throw(ArgumentError(
        "lcs: the local x direction must have 3 entries; got $(length(xin))."))
    return _lcs_vectors(_lcs_unit(_normalize3(xin), Ψ))
end

"""
    _frame_geometry(xs, xe, Ψ) -> (L, LCS, Λ)

Length, local axes and direction cosines of a frame member from its end positions
`xs`, `xe` (metres, 3-vectors), generic in the number type: the quantities
`length!`, `lcs!` and `R!` store (`norm` of the chord, `_lcs_unit` of the unit chord,
`_frame_Λ` of the stored local x).
"""
function _frame_geometry(xs::AbstractVector, xe::AbstractVector, Ψ)
    d = xe .- xs
    axes = _lcs_unit(_normalize3(d), Ψ)
    return norm(d), _lcs_vectors(axes), _frame_Λ(axes[1], Ψ)
end

"""Eccentricity tuple `(e_start_f1, e_end_f1, e_f2, e_f3)`: plain numbers in m only; a
`Unitful` length throws an `ArgumentError` (convert at the call site)."""
_eccentricity_m(ecc) = ntuple(i -> _si_number(ecc[i], "Element `eccentricity`", "m"), 4)

# A unit local y this close to horizontal has no up/down sense. A truly
# vertical member lands here; a member with a real tilt does not.
const _UP_ECCENTRICITY_HORIZONTAL_TOL = 1e-8

"""
    orient_up_eccentricity(ecc, nodeStart, nodeEnd; roll = π/2) -> NTuple{4, Float64}

Sign a physical upward offset for the eccentricity tuple [`Element`](@ref) stores.

`ecc` is `(e_start_f1, e_end_f1, e_f2, e_f3)`, plain numbers in m (SI; a `Unitful` length is refused),
the argument order of [`eccentricity_transformation!`](@ref). That transform
is the rigid link `u_slave = u_master + θ × e` with `e = (e_f1, e_f2, e_f3)`
in the local frame, so slot 3 (`e_f2`) is the local-y offset and slot 4
(`e_f3`) is local z.

Pass the physical offset. A positive slot 3 means global up (global +Z).
Do not pass a tuple already signed for this member's local y. The returned
tuple is `ecc` in metres with slot 3 multiplied by `sign(local_y · global Z)`.
Local axes are [`lcs`](@ref) of the chord from `nodeStart` to `nodeEnd` at
`roll`, the same frame `process!` stores on the element. `roll` defaults to
`π/2`, the roll the element constructor stores until a caller sets `Ψ`.
This does not require `process!`.

A vertical member, `|local_y · Z| < 1e-8`, has no up/down seat: slot 3 is
left unchanged and the function does not throw. A zero-length chord has no
local y either, and is likewise returned unchanged.
"""
function orient_up_eccentricity(ecc::NTuple{4}, nodeStart, nodeEnd; roll::Real = pi / 2)
    stored = _eccentricity_m(ecc)
    chord = _node_position_m(nodeEnd) .- _node_position_m(nodeStart)
    norm(chord) > 1e-12 || return stored
    local_y = lcs(chord, Float64(roll))[2]
    dot_z = local_y[3]
    abs(dot_z) < _UP_ECCENTRICITY_HORIZONTAL_TOL && return stored
    sense = dot_z > 0 ? 1.0 : -1.0
    return (stored[1], stored[2], stored[3] * sense, stored[4])
end

"""Node position as metres, the units [`lcs`](@ref) consumes."""
function _node_position_m(node)
    return collect(node.position)
end

"""
    endpoints(element::AbstractElement)

Extract the start and end points as two vectors.
"""
function endpoints(element::T) where {T<:AbstractElement}
    return [collect(element.nodeStart.position), collect(element.nodeEnd.position)]
end

"""
    midpoint(element::AbstractElement)

Extract the centerpoint of an element as a vector.
"""
function midpoint(element::T) where {T<:AbstractElement}
    return collect((element.nodeStart.position .+ element.nodeEnd.position) ./ 2)
end

"""
    axial_force(element::TrussElement)

Extract the axial force of an element
"""
function axial_force(element::TrussElement)
    element.forces[2]
end

"""
    axial_force(element::Element)
    
Extract the axial force of an element
"""
function axial_force(element::Element)
    element.forces[7]
end

function nodeids(element::T) where {T<:AbstractElement}
    return [element.nodeStart.nodeID, element.nodeEnd.nodeID]
end