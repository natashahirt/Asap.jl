"""
The nodes or elements with a given `id`: `nodes[:support]`, `elements[:outerEdges]`.
"""
function Base.getindex(items::AbstractVector{<:Union{Node, AbstractElement}}, i::Symbol)
    return [x for x in items if x.id == i]
end

function Base.findall(items::AbstractVector{<:Union{Node, AbstractElement}}, i::Symbol)
    return findall([x.id == i for x in items])
end

"""Chord `nodeEnd.position − nodeStart.position` of an element (m), a 3-tuple."""
@inline _chord(element::AbstractElement) = element.nodeEnd.position .- element.nodeStart.position

"""Length of an element in m: the distance between its end nodes (allocation-free)."""
Base.length(element::T) where {T<:AbstractElement} = norm(_chord(element))

function length!(element::T) where {T<:AbstractElement}
    L = length(element)
    L > 0 || throw(ArgumentError("Zero-length element detected between nodes at " *
        "$(element.nodeStart.position) — check for coincident nodes (id=:$(element.id))"))
    element.length = L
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
Frame local-axis rule tolerances (conventions §3.1; review U-5, signed off 12 Dec 2026).
`h = ‖x × Z‖` is the sine of the angle between the unit local x and the global Z axis.

- `h < FRAME_VERTICAL_TOL` (1e-6): a vertical member; reference z̄ = +X (projected
  normal to x), so local y = +X at the default roll whichever way the column is drawn.
- `FRAME_VERTICAL_TOL ≤ h < FRAME_VERTICAL_BAND` (1e-3 rad, ≈ 1 mm per m): refused, naming
  the element. A member this close to vertical is a column out of plumb by a geometry
  error (snap it) or a raking member (make it steeper than the band); either axis rule
  would turn its strong axis on a rounding error.
- `h ≥ FRAME_VERTICAL_BAND`: the vertical-plane rule, local y up in the vertical plane
  through the member.
"""
const FRAME_VERTICAL_TOL = 1e-6
const FRAME_VERTICAL_BAND = 1e-3

@noinline function _throw_vertical_band(x, h, who)
    name = who === nothing ? "frame member" :
        "element (id :$(who.id), elementID $(who.elementID))"
    throw(ArgumentError(
        "$name with local x = $(Tuple(x)) is $(h) rad from vertical: between " *
        "FRAME_VERTICAL_TOL = $FRAME_VERTICAL_TOL and FRAME_VERTICAL_BAND = " *
        "$FRAME_VERTICAL_BAND, where the local axes are not defined. Snap a column to " *
        "vertical, or make a raking member steeper than the band (conventions §3.1)."))
end

"""
    _lcs_unit(x, Ψ, who = nothing) -> (x̂, ŷ, ẑ)

Local coordinate system unit vectors of a frame member with unit local x vector `x` and
roll angle `Ψ`, as three 3-tuples (allocation-free; generic in the number type). The one
frame axis rule (conventions §3.1; review U-5), with h = ‖x × Z‖:

1. `h ≥ FRAME_VERTICAL_BAND`: z̄ = unit(Z − (x·Z) x), the upward direction in the vertical
   plane through the member (exactly +Z for a horizontal member).
2. `h < FRAME_VERTICAL_TOL` (vertical): z̄ = unit(X − (x·X) x), global +X made normal to x.
3. In between: `ArgumentError` naming `who` (an element, or `nothing`).

Then ȳ = unit(z̄ × x), and the roll Ψ turns (ȳ, z̄) about x:
ŷ = cos Ψ·ȳ + sin Ψ·z̄, ẑ = −sin Ψ·ȳ + cos Ψ·z̄. At the default Ψ = π/2, ŷ = z̄: every
non-vertical member has ŷ up in its vertical plane and ẑ = x̂ × ŷ horizontal, so its
`Iz` plane (bending in x–y) is vertical, in any plan direction; a column has
ŷ = +X, ẑ = x̂ × X (+Y for a column along +Z, −Y along −Z).
"""
function _lcs_unit(xvec, Ψ, who = nothing)
    c = cos(Ψ); s = sin(Ψ)
    xv = (xvec[1], xvec[2], xvec[3])
    h2 = xv[1]^2 + xv[2]^2                     # ‖x × Z‖² (= 1 − x_Z² for a unit x)
    if h2 >= FRAME_VERTICAL_BAND^2
        # Z − (x·Z)x = (−x_Z x_X, −x_Z x_Y, 1 − x_Z²), its Z entry written as h² (no
        # cancellation near vertical); a horizontal member gets +Z exactly.
        zb = iszero(xv[3]) ? (zero(h2), zero(h2), one(h2)) :
             _normalize3((-xv[3] * xv[1], -xv[3] * xv[2], h2))
    elseif h2 < FRAME_VERTICAL_TOL^2
        # X − (x·X)x = (1 − x_X², −x_X x_Y, −x_X x_Z), its X entry written x_Y² + x_Z²;
        # an exactly vertical member gets +X exactly.
        zb = _normalize3((xv[2]^2 + xv[3]^2, -xv[1] * xv[2], -xv[1] * xv[3]))
    else
        _throw_vertical_band(xv, sqrt(h2), who)
    end
    yb = _normalize3(_cross3(zb, xv))
    yvec = (c * yb[1] + s * zb[1], c * yb[2] + s * zb[2], c * yb[3] + s * zb[3])
    zvec = (-s * yb[1] + c * zb[1], -s * yb[2] + c * zb[2], -s * yb[3] + c * zb[3])
    return (xv, yvec, zvec)
end

"""The stored form of local axes, `[x̂, ŷ, ẑ]` as vectors (`element.LCS`)."""
_lcs_vectors(axes) = [collect(axes[1]), collect(axes[2]), collect(axes[3])]

"""
    lcs!(element::AbstractElement, Ψ::Float64)

Store the local coordinate system unit vectors [local_x, local_y, local_z] of an
element at roll angle Ψ (`_lcs_unit` of its unit chord).
"""
lcs!(element::AbstractElement, Ψ::Float64) =
    (element.LCS = _lcs_vectors(_lcs_unit(_normalize3(_chord(element)), Ψ, element)))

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
and those axes as rows).
"""
function _frame_geometry(xs::AbstractVector, xe::AbstractVector, Ψ)
    d = xe .- xs
    axes = _lcs_unit(_normalize3(d), Ψ)
    return norm(d), _lcs_vectors(axes), _axes_Λ(axes)
end

"""Eccentricity tuple `(e_start_f1, e_end_f1, e_f2, e_f3)`: plain numbers in m only; a
`Unitful` length throws an `ArgumentError` (convert at the call site)."""
_eccentricity_m(ecc) = ntuple(i -> _si_number(ecc[i], "Element `eccentricity`", "m"), 4)

"""Node position as metres, the units [`lcs`](@ref) consumes."""
function _node_position_m(node)
    return collect(node.position)
end

"""
    _frame_Λ(x, Ψ, who = nothing) -> NTuple{9}

Direction-cosine matrix Λ (3×3, row-major tuple) of a frame member with unit local x
vector `x` and roll angle `Ψ`: the 3×3 block of `R!`, whose rows are the local axes
`_lcs_unit(x, Ψ, who)` (one rule, conventions §3.1), so `R`'s rows equal `element.LCS`
bitwise. Generic in the number type of `x`. Throws for a member in the near-vertical band
(`_lcs_unit`).
"""
_frame_Λ(x, Ψ, who = nothing) = _axes_Λ(_lcs_unit(x, Ψ, who))

"""Direction cosines Λ (row-major 9-tuple) whose rows are the local axes `axes`
(three 3-vectors or 3-tuples)."""
@inline _axes_Λ(a) = (a[1][1], a[1][2], a[1][3], a[2][1], a[2][2], a[2][3], a[3][1], a[3][2], a[3][3])

"""
    _fill_R12!(Rm, Λ) -> Rm

Write the direction cosines `Λ` (row-major 9-tuple) into the four 3×3 diagonal
blocks of the 12×12 frame rotation `Rm`; the off-diagonal blocks are not touched
(they are zero in every `Rm` this is called on).
"""
@inline function _fill_R12!(Rm::AbstractMatrix, Λ::NTuple{9})
    @inbounds for blk in (0, 3, 6, 9)
        for i in 1:3, j in 1:3
            Rm[blk + i, blk + j] = Λ[3(i - 1) + j]
        end
    end
    return Rm
end

"""
    R!(element::Element)

Store the 12×12 rotation of a frame element: its 3×3 blocks are the local axes
`element.LCS` (rows), so `R` equals the stored axes bitwise. Call it after `lcs!`
(`process!` does), which sets the axes from the chord and roll `Ψ` and refuses a member
in the near-vertical band; `R!` reads them and recomputes nothing.
"""
R!(element::Element) = _fill_R12!(element.R, _axes_Λ(element.LCS))
