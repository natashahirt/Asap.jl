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

"""
    oracle_plane_loads(EI, S, N, L, pieces; d = zeros(4), stations = ()) -> (Q, v)

The fixed-fixed fixed-end forces `Q` (as [`oracle_plane`](@ref)'s) under piecewise loads, and the
deflection `v` at `stations` of the member with end data `d` = (v₁, ψ₁, v₂, ψ₂) under the same
loads, BigFloat. `pieces`: tuples `(kind, xa, xb, wa, wb)`, `kind = 0` a point force `wa` at `xa`
(along +v), `1` a transverse force and `2` a couple (sense of ψ) linear from `wa` at `xa` to `wb`
at `xb`. The member is cut at every breakpoint and station; on each interval the load is
q₀ + q₁x, m₀ + m₁x (x from the start), carried by the augmented state y = (v, ψ, V, M, 1, x),
x′ = 1, and the interval's map is its matrix exponential; a point force is the jump V ← V − F
(applied on leaving its cut, so a station on a point force sees the value before it: v is
continuous there).
"""
function oracle_plane_loads(EI, S, N, L, pieces; d = zeros(4), stations = ())
    EI, N, L = big(EI), big(N), big(L)
    P = -N
    xs = sort(unique(vcat(big(0), L, [big(p[2]) for p in pieces], [big(p[3]) for p in pieces],
                          [big(x) for x in stations])))
    function intensity(kind, x0, x1)     # (c₀, c₁) of the pieces of `kind` covering [x0, x1]
        c0 = c1 = big(0)
        for (k, xa, xb, wa, wb) in pieces
            k == kind || continue
            (big(xa) <= x0 && x1 <= big(xb)) || continue
            s = (big(wb) - big(wa)) / (big(xb) - big(xa))
            c1 += s; c0 += big(wa) - s * big(xa)
        end
        return c0, c1
    end
    T = Matrix{BigFloat}(I, 6, 6)
    Ts = Dict{BigFloat, Matrix{BigFloat}}()      # the map from 0 to each cut, before its jumps
    for i in 1:length(xs)
        x = xs[i]
        Ts[x] = copy(T)
        for (k, xa, xb, wa, _) in pieces          # point forces at this cut
            k == 0 && big(xa) == x || continue
            Jm = Matrix{BigFloat}(I, 6, 6); Jm[3, 5] = -big(wa)
            T = Jm * T
        end
        i == length(xs) && break
        x1 = xs[i + 1]
        q0, q1 = intensity(1, x, x1)
        m0, m1 = intensity(2, x, x1)
        A = zeros(BigFloat, 6, 6)
        if isinf(S)
            A[1, 2] = 1; A[4, 3] = -1; A[4, 2] = -P
        else
            Sb = big(S)
            A[1, 3] = 1 / (Sb - P); A[1, 2] = Sb / (Sb - P)
            A[4, 3] = -1 - P / (Sb - P); A[4, 2] = -P * Sb / (Sb - P)
        end
        A[2, 4] = 1 / EI
        A[3, 5] = -q0; A[3, 6] = -q1
        A[4, 5] = -m0; A[4, 6] = -m1
        A[6, 5] = 1
        T = _oracle_expm(A * (x1 - x)) * T
    end
    function start_state(d)                      # V0, M0 from v(L) = d₃, ψ(L) = d₄
        d = big.(d)
        VM = [T[1, 3] T[1, 4]; T[2, 3] T[2, 4]] \
             [d[3] - T[1, 1] * d[1] - T[1, 2] * d[2] - T[1, 5],
              d[4] - T[2, 1] * d[1] - T[2, 2] * d[2] - T[2, 5]]
        return [d[1], d[2], VM[1], VM[2], big(1), big(0)]
    end
    y0 = start_state(zeros(4))
    yL = T * y0
    Q = [-y0[3], -y0[4], yL[3], yL[4]]
    yd = start_state(d)
    v = [(Ts[big(x)] * yd)[1] for x in stations]
    return Q, v
end
