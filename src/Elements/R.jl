"""
    _frame_Λ(x, Ψ, who = nothing) -> NTuple{9}

Direction-cosine matrix Λ (3×3, row-major tuple) of a frame member with unit local x
vector `x` and roll angle `Ψ`: the 3×3 block of `R!`, whose rows are the local axes
`_lcs_unit(x, Ψ, who)` (one rule, conventions §3.1), so `R`'s rows equal `element.LCS`
bitwise. Generic in the number type of `x`. Throws for a member in the near-vertical band
(`_lcs_unit`).
"""
function _frame_Λ(x, Ψ, who = nothing)
    ex, ey, ez = _lcs_unit(x, Ψ, who)
    return (ex[1], ex[2], ex[3], ey[1], ey[2], ey[3], ez[1], ez[2], ez[3])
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
R!(element::Element) = _fill_R12!(element.R, _frame_Λ(element.LCS[1], element.Ψ, element))
