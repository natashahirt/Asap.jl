#=
BigFloat oracle for the exact beam-column element (proposal 0062 §9, T1/T9/T10)
===============================================================================

Independent of the element's closed form (Appendix A.2–A.5): one bending plane is the
first-order system of A.1's equilibrium equations in the state y = (v, ψ, V, M), with
M = EI ψ′ and V = S(v′ − ψ) − P v′ (P = −N, compression positive):

    v′ = (V + S ψ)/(S − P)     (Bernoulli–Euler, S = ∞:  v′ = ψ)
    ψ′ = M/EI
    V′ = −q
    M′ = −(V + P v′) − m

(from (E1) V′ = −q and (E2) EI ψ″ = −S(v′ − ψ) − m with S(v′ − ψ) = V + P v′), integrated
exactly over the member by the matrix exponential of the constant system, in BigFloat
(Taylor series with scaling and squaring). End forces work-conjugate to (v₁, ψ₁, v₂, ψ₂)
(A.1): (−V(0), −M(0), V(L), M(L)). Uniform q and m enter through an augmented constant state.
=#

"""exp(X) for a BigFloat matrix: scaling and squaring of a Taylor series to working precision."""
function _oracle_expm(X::Matrix{BigFloat})
    nrm = maximum(sum(abs, X; dims = 2))
    s = max(0, ceil(Int, log2(max(nrm, big(1)))) + 4)
    Y = X / big(2)^s
    E = Matrix{BigFloat}(I, size(X)...)
    term = Matrix{BigFloat}(I, size(X)...)
    for k in 1:200
        term = term * Y / k
        E += term
        maximum(abs, term) < big(10)^(-precision(BigFloat) * 0.30103 - 5) && break
    end
    for _ in 1:s
        E = E * E
    end
    return E
end

"""
    oracle_plane(EI, S, N, L; q = 0, m = 0) -> (K, Q)

The 4×4 plane stiffness on (v₁, ψ₁, v₂, ψ₂) and the fixed-end forces `Q` (forces of the clamped
member on its nodes' DOFs, element end forces = K d + Q) under uniform transverse load `q`
(force/length) and couple `m` (moment/length), BigFloat. `S = Inf` for Bernoulli–Euler.
"""
function oracle_plane(EI, S, N, L; q = 0, m = 0)
    EI, N, L, q, m = big(EI), big(N), big(L), big(q), big(m)
    P = -N
    A = zeros(BigFloat, 5, 5)                 # y = (v, ψ, V, M, 1)
    if isinf(S)
        A[1, 2] = 1
        A[4, 3] = -1; A[4, 2] = -P            # M′ = −(V + P ψ)
    else
        Sb = big(S)
        A[1, 3] = 1 / (Sb - P); A[1, 2] = Sb / (Sb - P)
        A[4, 3] = -1 - P / (Sb - P); A[4, 2] = -P * Sb / (Sb - P)
    end
    A[2, 4] = 1 / EI
    A[3, 5] = -q
    A[4, 5] = -m
    E = _oracle_expm(A * L)
    # unknowns V0, M0 from v(L), ψ(L)
    function forces(d)
        rhs = [d[3] - E[1, 1] * d[1] - E[1, 2] * d[2] - E[1, 5],
               d[4] - E[2, 1] * d[1] - E[2, 2] * d[2] - E[2, 5]]
        VM = [E[1, 3] E[1, 4]; E[2, 3] E[2, 4]] \ rhs
        y0 = [d[1], d[2], VM[1], VM[2], one(BigFloat)]
        yL = E * y0
        return [-y0[3], -y0[4], yL[3], yL[4]]
    end
    Q = forces(zeros(BigFloat, 4))
    K = zeros(BigFloat, 4, 4)
    for j in 1:4
        d = zeros(BigFloat, 4); d[j] = 1
        K[:, j] = forces(d) - Q
    end
    return K, Q
end

"""The 4×4 block of plane `p` (1: x–y on (v, θz), 2: x–z on (w, θy)) of a 12×12 local matrix,
in (v₁, ψ₁, v₂, ψ₂) with ψ = s·θ (s = +1, −1)."""
function plane_block(K12::AbstractMatrix, p::Int)
    d = p == 1 ? (2, 6, 8, 12) : (3, 5, 9, 11)
    sg = p == 1 ? (1, 1, 1, 1) : (1, -1, 1, -1)
    return [sg[i] * sg[j] * K12[d[i], d[j]] for i in 1:4, j in 1:4]
end

"""Condense DOF `c` out of the 4×4 `K` (exact Schur complement, any number type), zeroing its
row and column."""
function condense4(K::AbstractMatrix, c::Int)
    K = copy(K)
    kcc = K[c, c]
    for j in 1:4, i in 1:4
        (i == c || j == c) && continue
        K[i, j] -= K[i, c] * K[c, j] / kcc
    end
    K[c, :] .= 0; K[:, c] .= 0
    return K
end

"""The determinant of the clamped transfer block `[E₁₃ E₁₄; E₂₃ E₂₄]` of the plane system
(the end values v(L), ψ(L) from V(0), M(0) with v(0) = ψ(0) = 0): zero exactly at the member's
clamped buckling loads, independent of Appendix A.8."""
function oracle_clamped_det(EI, S, N, L)
    EI, N, L = big(EI), big(N), big(L)
    P = -N
    A = zeros(BigFloat, 4, 4)
    if isinf(S)
        A[1, 2] = 1; A[4, 3] = -1; A[4, 2] = -P
    else
        Sb = big(S)
        A[1, 3] = 1 / (Sb - P); A[1, 2] = Sb / (Sb - P)
        A[4, 3] = -1 - P / (Sb - P); A[4, 2] = -P * Sb / (Sb - P)
    end
    A[2, 4] = 1 / EI
    E = _oracle_expm(A * L)
    return E[1, 3] * E[2, 4] - E[1, 4] * E[2, 3]
end
