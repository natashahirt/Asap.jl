#=
The cubic consistent geometric stiffness of A-95, kept in test/ as an oracle (proposal 0062 §7)
================================================================================================

Asap's frame K_G before 0062: `P ∫ v′ᵀ v′` over the elastic (interdependent Timoshenko) shape
functions, with the elastic zero-moment map for one released end and the chord form for two.
Moved here verbatim when `src/` took the exact element. It serves two roles (0062 §9): the
first-order term of the exact element (T2: ∂ΔK/∂N at N = 0 equals it, every release), and the
element of the subdivided reference models (T6), which converge to the exact element.
=#

"""
    cubic_local_Kg(L, P, Φ) -> Matrix

Fixed-fixed cubic K_G (12×12 local), axial force `P` (tension positive), `Φ = (Φy, Φz)`. On
(v₁, θ₁, v₂, θ₂), θ = s·v′ (s = +1 for (v, θz), −1 for (w, θy)):

    P/(L(1 + Φ)²) · [ a  sb  −a  sb;  sb  d  −sb  e;  −a  −sb  a  −sb;  sb  e  −sb  d ]

a = 6/5 + 2Φ + Φ², b = L/10, d = L²(2/15 + Φ/6 + Φ²/12), e = −L²(1/30 + Φ/6 + Φ²/12)
(Przemieniecki 1968; Cook et al. at Φ = 0; the Φ terms ENGINEERING JUDGMENT, A-95).
"""
function cubic_local_Kg(L::Real, P::Real, Φ::Tuple{Real, Real})
    T = float(promote_type(typeof(L), typeof(P), typeof(Φ[1]), typeof(Φ[2])))
    Kg = zeros(T, 12, 12)
    for (v1, θ1, v2, θ2, s, ϕ) in ((2, 6, 8, 12, 1, Φ[1]), (3, 5, 9, 11, -1, Φ[2]))
        c = P / L
        den = (1 + ϕ)^2
        a = (6 / 5 + 2ϕ + ϕ^2) / den * c
        b = s * (L / 10 / den) * c
        d = (2 * L^2 / 15 + L^2 * ϕ / 6 + L^2 * ϕ^2 / 12) / den * c
        e = -(L^2 / 30 + L^2 * ϕ / 6 + L^2 * ϕ^2 / 12) / den * c
        Kg[v1, v1] = Kg[v2, v2] = a
        Kg[v1, v2] = Kg[v2, v1] = -a
        Kg[v1, θ1] = Kg[θ1, v1] = Kg[v1, θ2] = Kg[θ2, v1] = b
        Kg[v2, θ1] = Kg[θ1, v2] = Kg[v2, θ2] = Kg[θ2, v2] = -b
        Kg[θ1, θ1] = Kg[θ2, θ2] = d
        Kg[θ1, θ2] = Kg[θ2, θ1] = e
    end
    return Kg
end

"""
    cubic_local_Kg(R, L, P, Φ) -> Matrix

The cubic K_G of a member with end release `R` (A-50, A-95): `Tᵀ K_G T` with each released
bending rotation replaced by the elastic zero-moment map (one end:
θ_rel = s·c·(v₂ − v₁)/L − d·θ_other, c = 6/(4 + Φ), d = (2 − Φ)/(4 + Φ)); both ends
released (`FreeFree`, `Joist`): the chord form `(P/L)[1 −1; −1 1]` on each translation pair
(Wilson & Habibullah 1987, Eq. 7).
"""
cubic_local_Kg(::Type{Asap.FixedFixed}, L::Real, P::Real, Φ::Tuple{Real, Real}) = cubic_local_Kg(L, P, Φ)

function cubic_local_Kg(::Type{R}, L::Real, P::Real, Φ::Tuple{Real, Real}) where {R<:Union{Asap.FreeFree, Asap.Joist}}
    T = float(promote_type(typeof(L), typeof(P), typeof(Φ[1]), typeof(Φ[2])))
    Kg = zeros(T, 12, 12)
    c = P / L
    for (i, j) in ((2, 8), (3, 9))
        Kg[i, i] = c; Kg[j, j] = c; Kg[i, j] = -c; Kg[j, i] = -c
    end
    return Kg
end

function cubic_local_Kg(::Type{R}, L::Real, P::Real, Φ::Tuple{Real, Real}) where {R<:Asap.Release}
    Kff = cubic_local_Kg(L, P, Φ)
    E = eltype(Kff)
    T = Matrix{E}(I, 12, 12)
    for (v1, θ1, v2, θ2, s, ϕ) in ((2, 6, 8, 12, 1, Φ[1]), (3, 5, 9, 11, -1, Φ[2]))
        θr, θo = R <: Asap._FreeFixedBending ? (θ1, θ2) : (θ2, θ1)
        c, d = 6 / (4 + ϕ), (2 - ϕ) / (4 + ϕ)
        T[θr, θr] = 0
        T[θr, v1] = -s * c / L
        T[θr, v2] = s * c / L
        T[θr, θo] = -d
    end
    K = transpose(T) * Kff * T
    return (K + transpose(K)) / 2
end
