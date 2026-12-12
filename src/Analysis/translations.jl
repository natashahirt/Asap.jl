const etype2DOF = Dict(
    Element{FixedFixed} => [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    Element{FreeFree} => [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0],
    Element{FixedFree} => [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    Element{FreeFixed} => [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    Element{Joist} => [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0],
    Element{FixedFreeTorsion} => [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    Element{FreeFixedTorsion} => [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1]
)

"""
    release_end_rotations!(ul, element, L, Φ) -> ul

Replace the bending rotations of `element`'s released ends in the local
12-vector `ul` (after the `etype2DOF` mask) with the member's own end rotations.

A released end carries no moment, so the member rotates independently of the
node there. Its end rotation θ (the section rotation; the slope for Bernoulli–Euler)
is the one that makes the end moment of the member's stiffness zero
(`_frame_local_K!`, end moment ∝ (4 + Φ)θ_rel + (2 − Φ)θ_other − 6(v₂ − v₁)/L):

- start released: θ₁ = (6(v₂ − v₁)/L − (2 − Φ)θ₂)/(4 + Φ)
- end released:   θ₂ = (6(v₂ − v₁)/L − (2 − Φ)θ₁)/(4 + Φ)
- both released:  θ₁ = θ₂ = (v₂ − v₁)/L (straight chord, for any Φ)

With Φ = 0: 3(v₂ − v₁)/(2L) − θ_other/2, the Bernoulli–Euler zero-curvature slope.
`Φ`: the tuple `(Φy, Φz)` from [`_shear_params`](@ref) (zeros for Bernoulli–Euler): Φy for the local xy plane, Φz for xz, where
the rotation is `-ul[5]` (`-ul[11]` at the end).
"""
function release_end_rotations!(ul::AbstractVector{Float64}, element::Element{R}, L::Real,
                                Φ) where {R}
    R === FixedFixed && return ul
    start_rel = R <: Union{_FreeFixedBending, FreeFree, Joist}
    end_rel = R <: Union{_FixedFreeBending, FreeFree, Joist}
    # (v₁, v₂, slope index at start, slope index at end, slope sign, Φ of the plane)
    for (i1, i2, s1, s2, sgn, ϕ) in ((2, 8, 6, 12, 1.0, Φ[1]), (3, 9, 5, 11, -1.0, Φ[2]))
        chord = (ul[i2] - ul[i1]) / L
        c, d = 6 / (4 + ϕ), (2 - ϕ) / (4 + ϕ)        # 3/2 and 1/2 for Bernoulli–Euler
        if start_rel && end_rel
            ul[s1] = sgn * chord
            ul[s2] = sgn * chord
        elseif start_rel
            ul[s1] = sgn * (c * chord - d * sgn * ul[s2])
        elseif end_rel
            ul[s2] = sgn * (c * chord - d * sgn * ul[s1])
        end
    end
    return ul
end
