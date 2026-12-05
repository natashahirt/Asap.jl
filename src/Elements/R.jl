"""
Tolerance of the global-Y special case for frame local axes: a member whose unit
local x satisfies ‖x × Y‖ < `FRAME_Y_ALIGNED_TOL` takes the Y-aligned branch of
[`_lcs_unit`](@ref) and [`_frame_Λ`](@ref), whose local axes are set by sign(x_y)
and the roll Ψ alone. One value for every frame axis computation (`lcs!`, `R!`,
the generic kernels). It has been 1e-6 on the production path since 2024-07
(`lcs!`, `R!`); the non-mutating `R(element; tol = 1e-4)` and `R(xvec, Ψ; tol = 1e-4)`
that kept 1e-4 had no callers and were removed (Asap A-4).
"""
const FRAME_Y_ALIGNED_TOL = 1e-6

"""`true` when the unit vector `x` is within `FRAME_Y_ALIGNED_TOL` of the global Y axis
(‖x × Y‖ < tol): the special branch of `_lcs_unit` and `_frame_Λ`. Allocation-free; the
same products as `cross(x, [0.0, 1.0, 0.0])`."""
_frame_Y_aligned(x) = norm(_cross3(x, (0.0, 1.0, 0.0))) < FRAME_Y_ALIGNED_TOL

"""
    _frame_Λ(x, Ψ) -> NTuple{9}

Direction-cosine matrix Λ (3×3, row-major tuple) of a frame member with unit local x
vector `x` and roll angle `Ψ`: the 3×3 block of `R!`. Generic in the number type of
`x`. A member along global Y (`_frame_Y_aligned`) takes the special branch, whose
local axes are fixed by the sign of `x[2]` alone.
"""
function _frame_Λ(x, Ψ)
    CXx, CYx, CZx = x[1], x[2], x[3]
    cΨ = cos(Ψ)
    sΨ = sin(Ψ)
    z = zero(CXx)
    if _frame_Y_aligned(x) # special case for horizontal members aligned with global Y
        return (z, CYx, z,
                -CYx*cΨ, z, sΨ + z,
                CYx*sΨ, z, cΨ + z)
    else # all other
        b1 = (-CXx * CYx * cΨ - CZx * sΨ) / sqrt(CXx^2 + CZx^2)
        b2 = sqrt(CXx^2 + CZx^2) * cΨ
        b3 = (-CYx * CZx * cΨ + CXx * sΨ) / sqrt(CXx^2 + CZx^2)

        c1 = (CXx * CYx * sΨ - CZx * cΨ) / sqrt(CXx^2 + CZx^2)
        c2 = -sqrt(CXx^2 + CZx^2) * sΨ
        c3 = (CYx * CZx * sΨ + CXx * cΨ) / sqrt(CXx^2 + CZx^2)

        return (CXx, CYx, CZx,
                b1, b2, b3,
                c1, c2, c3)
    end
end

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

Store the 12×12 rotation of a frame element from its local x axis (`element.LCS[1]`,
set by `lcs!`) and roll `Ψ`.
"""
R!(element::Element) = _fill_R12!(element.R, _frame_Λ(element.LCS[1], element.Ψ))

function R!(element::TrussElement)
    element.R[1, 1:3] = element.LCS[1]
    element.R[2, 4:6] = element.LCS[1]
end
