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
