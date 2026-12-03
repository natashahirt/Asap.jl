"""
    _build_R12(Λ::NTuple{9}) -> Matrix

Build the [12 × 12] block-diagonal rotation matrix from a flat 9-tuple
representing the 3×3 direction cosine matrix Λ (row-major).
Avoids 8 `zeros(3,…)` allocations from the old `[Λ zeros(3,9); …]` pattern.
"""
@inline function _build_R12(Λ::NTuple{9,T}) where {T}
    R = zeros(T, 12, 12)
    @inbounds for blk in (0, 3, 6, 9)          # four 3×3 blocks on the diagonal
        R[blk+1, blk+1] = Λ[1]; R[blk+1, blk+2] = Λ[2]; R[blk+1, blk+3] = Λ[3]
        R[blk+2, blk+1] = Λ[4]; R[blk+2, blk+2] = Λ[5]; R[blk+2, blk+3] = Λ[6]
        R[blk+3, blk+1] = Λ[7]; R[blk+3, blk+2] = Λ[8]; R[blk+3, blk+3] = Λ[9]
    end
    return R
end

"""
    R(element::Element; tol = 1e-4)

Get the [12 × 12] transformation matrix for a given element.

`tol` defines the threshold criteria for triggering special `R` computation for elements aligned with the global Y axis
"""
function R(element::Element; tol = 1e-4)
    
    xvec = local_x(element)
    CXx, CYx, CZx = xvec # local x cosines

    cΨ = cos(element.Ψ)
    sΨ = sin(element.Ψ)


    if norm(cross(xvec, globalY)) < tol #special case for horizontal members aligned with global Y
        Λ = (0., CYx, 0.,
            -CYx*cΨ, 0., sΨ,
            CYx*sΨ, 0., cΨ)
    else # all other
        b1 = (-CXx * CYx * cΨ - CZx * sΨ) / sqrt(CXx^2 + CZx^2)
        b2 = sqrt(CXx^2 + CZx^2) * cΨ
        b3 = (-CYx * CZx * cΨ + CXx * sΨ) / sqrt(CXx^2 + CZx^2)

        c1 = (CXx * CYx * sΨ - CZx * cΨ) / sqrt(CXx^2 + CZx^2)
        c2 = -sqrt(CXx^2 + CZx^2) * sΨ
        c3 = (CYx * CZx * sΨ + CXx * cΨ) / sqrt(CXx^2 + CZx^2)

        Λ = (CXx, CYx, CZx, 
            b1, b2, b3, 
            c1, c2, c3)
    end
    
    return _build_R12(Λ)
end

"""
    _frame_Λ(x, Ψ; tol = 1e-6) -> NTuple{9}

Direction-cosine matrix Λ (3×3, row-major tuple) of a frame member with unit local x
vector `x` and roll angle `Ψ`, as used by `R!`. Generic in the number type of `x`.
A member within `tol` of the global Y axis (‖x × Y‖ < tol) takes the special branch,
whose local axes are fixed by the sign of `x[2]` alone.
"""
function _frame_Λ(x, Ψ; tol = 1e-6)
    CXx, CYx, CZx = x[1], x[2], x[3]
    cΨ = cos(Ψ)
    sΨ = sin(Ψ)
    z = zero(CXx)
    if _frame_Y_aligned(x; tol = tol) # special case for horizontal members aligned with global Y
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

"""`true` when the unit vector `x` is within `tol` of the global Y axis (‖x × Y‖ < tol):
the special branch of `_frame_Λ` and `lcs!`."""
_frame_Y_aligned(x; tol = 1e-6) = norm(cross(x, globalY)) < tol

function R!(element::Element; tol = 1e-6)
    Λ = _frame_Λ(element.LCS[1], element.Ψ; tol = tol)
    Rm = element.R
    @inbounds for blk in (0, 3, 6, 9)
        for i in 1:3, j in 1:3
            Rm[blk + i, blk + j] = Λ[3(i - 1) + j]
        end
    end
    return Rm
end

"""
    R(xvec::Vector{Float64}, Ψ; tol = 1e-4)

Return the [12 × 12] transformation matrix given a local x vector `xvec`

`tol` defines the threshold criteria for triggering special `R` computation for elements aligned with the global Y axis
"""
function R(xvec::Vector{Float64}, Ψ; tol = 1e-4)

    CXx, CYx, CZx = normalize(xvec) # local x cosines

    cΨ = cos(Ψ)
    sΨ = sin(Ψ)


    if norm(cross(xvec, globalY)) < tol #special case for horizontal members aligned with global Y
        Λ = (0., CYx, 0.,
            -CYx*cΨ, 0., sΨ,
            CYx*sΨ, 0., cΨ)
    else # all other
        b1 = (-CXx * CYx * cΨ - CZx * sΨ) / sqrt(CXx^2 + CZx^2)
        b2 = sqrt(CXx^2 + CZx^2) * cΨ
        b3 = (-CYx * CZx * cΨ + CXx * sΨ) / sqrt(CXx^2 + CZx^2)

        c1 = (CXx * CYx * sΨ - CZx * cΨ) / sqrt(CXx^2 + CZx^2)
        c2 = -sqrt(CXx^2 + CZx^2) * sΨ
        c3 = (CYx * CZx * sΨ + CXx * cΨ) / sqrt(CXx^2 + CZx^2)

        Λ = (CXx, CYx, CZx, 
            b1, b2, b3, 
            c1, c2, c3)
    end
    
    return _build_R12(Λ)
end

"""
    R(element::TrussElement)

Get the [2 × 6] transformation matrix for a truss element.
"""
function R(element::TrussElement)
    Cx, Cy, Cz = element.LCS[1]
    return [Cx Cy Cz 0 0 0; 0 0 0 Cx Cy Cz]
end

function R!(element::TrussElement)
    element.R[1, 1:3] = element.LCS[1]
    element.R[2, 4:6] = element.LCS[1]
end

"""
    R(xvec::Vector{Float64})

Get the [2 × 6] transformation matrix given a local x vector `xvec`
"""
function R(xvec::Vector{Float64})
    Cx, Cy, Cz = normalize(xvec)
    return [Cx Cy Cz 0 0 0; 0 0 0 Cx Cy Cz]
end

function R(vec::SubArray)
    Cx, Cy, Cz = normalize(vec)
    return [Cx Cy Cz 0 0 0; 0 0 0 Cx Cy Cz]
end

