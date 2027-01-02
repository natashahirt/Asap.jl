# L5 S6a (register A-1372, with A-951): strip_line_support_moments, the uncapped support
# moments of a continuous strip on knife-edge supports per load column. Oracle: an Asap
# frame beam (FrameElement) of the same prismatic strip on rigid supports, its support
# moments from the frame's reactions by statics. Hand check: aisc-scm-14th Table 3-23 case
# 29 (PDF p. 414), wL²/8 at the middle of two equal spans.

using Test
using Asap

const _SSM_SEC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 1e-4, J = 2e-5, ρ = 7850.0)

"""The oracle: hogging moments (N·m, positive) at the span end points of an Asap frame beam
along x, spans `L` on knife edges (rotation about y free; a `:free` end has no support),
span `k` under the downward uniform load `w[k]` (N/m): from the frame's reactions, by
statics on the free body left of each point."""
function _ssm_frame(L, w, ends)
    xs = cumsum([0.0; L])
    n = length(L)
    ns = Node[]
    for (i, x) in enumerate(xs)
        free = (i == 1 && ends[1] === :free) || (i == n + 1 && ends[2] === :free)
        dofs = free ? fill(true, 6) :
               i == (ends[1] === :free ? 2 : 1) ? [false, false, false, false, true, false] :
               [true, false, false, false, true, false]
        push!(ns, Node([x, 0.0, 0.0], dofs))
    end
    els = [Element(ns[k], ns[k + 1], _SSM_SEC) for k in 1:n]
    loads = [LineLoad(els[k], [0.0, 0.0, -w[k]]) for k in 1:n if w[k] != 0]
    model = Model(ns, els, loads)
    Asap._first_order_state!(model, "test")   # 0067 D14: the first-order state
    R = [nd.reaction[3] for nd in ns]
    return [-(sum(R[j] * (xs[i] - xs[j]) for j in 1:(i - 1); init = 0.0) -
              sum(w[k] * L[k] * (xs[i] - (xs[k] + xs[k + 1]) / 2) for k in 1:(i - 1); init = 0.0))
            for i in 1:(n + 1)]
end

"""Load columns: uniform on every span, each span alone, odd spans, even spans (N/m)."""
function _ssm_basis(n; w = 7.3e3)
    cols = [fill(w, n)]
    for k in 1:n
        c = zeros(n); c[k] = w; push!(cols, c)
    end
    n >= 2 && push!(cols, [isodd(k) ? w : 0.0 for k in 1:n], [iseven(k) ? w : 0.0 for k in 1:n])
    return reduce(hcat, cols)
end

_ssm_throws(f, pat) = try
    f()
    false
catch e
    e isa ArgumentError && occursin(pat, sprint(showerror, e))
end

@testset "strip_line_support_moments (L5 S6a)" begin
    @testset "equals an Asap frame solve: uniform, single-span, alternate-span loads" begin
        # Unequal spans; short spans beside long ones so the lever cap of strip_line_moments
        # is active (1.0 < 0.2 × 6, 0.6 < 0.2 × 5, 0.9 < 0.2 × 5.5): the capped value differs.
        lines = [([5.0], (:discontinuous, :discontinuous)),
                 ([1.0, 6.0], (:discontinuous, :discontinuous)),
                 ([4.0, 0.6, 5.0], (:discontinuous, :discontinuous)),
                 ([3.0, 5.5, 0.9, 4.2, 6.1], (:discontinuous, :discontinuous)),
                 ([1.5, 6.0], (:free, :discontinuous)),
                 ([4.0, 0.6, 5.0], (:discontinuous, :free)),
                 ([1.2, 5.5, 0.9, 4.2, 2.0], (:free, :discontinuous)),
                 ([1.2, 5.5, 0.9, 4.2, 2.0], (:free, :free))]
        for (L, ends) in lines
            W = _ssm_basis(length(L))
            M = strip_line_support_moments(L, W, ends)
            @test size(M) == (length(L) + 1, size(W, 2))
            for j in axes(W, 2)
                Mf = _ssm_frame(L, W[:, j], ends)
                scale = maximum(W[:, j] .* L .^ 2) / 8        # the column's simple-span wL²/8
                @test maximum(abs, M[:, j] - Mf) <= 1e-9 * scale
            end
            ends[1] === :discontinuous && @test all(iszero, M[1, :])
            @test all(iszero, M[end, :])                  # a knife edge or a cantilever tip
        end
    end

    @testset "hand check: wL²/8 at the middle of two equal spans (Table 3-23 case 29)" begin
        w, L = 5.0e3, 4.0
        M = strip_line_support_moments([L, L], fill(w, 2, 1), (:discontinuous, :discontinuous))
        @test M[:, 1] ≈ [0.0, w * L^2 / 8, 0.0] atol = 1e-9        # sagging −wL²/8
        # One span loaded: the three-moment equation 2M(2L) = wL³/4 gives wL²/16.
        M = strip_line_support_moments([L, L], [w 0.0; 0.0 w], (:discontinuous, :discontinuous))
        @test M[2, :] ≈ [w * L^2 / 16, w * L^2 / 16] rtol = 1e-14
        # Cantilever root w·a²/2; linear in the loads (columns superpose).
        M = strip_line_support_moments([1.5, 6.0, 4.0], [2.0 1.0 3.0; 0.5 0.0 0.5; 1.0 4.0 5.0], (:free, :discontinuous))
        @test M[2, :] ≈ [2.0, 1.0, 3.0] .* 1.5^2 ./ 2 rtol = 1e-14
        @test M[:, 3] ≈ M[:, 1] + M[:, 2] rtol = 1e-13
    end

    @testset "not the capped share-equivalent moments (A-951)" begin
        # spans 1 : 6: M = 217/56 at the middle support (unit load); strip_line_moments lists
        # M·L/L_eff = M/1.2 for the capped 1 m strip.
        M = strip_line_support_moments([1.0, 6.0], ones(2, 1), (:discontinuous, :discontinuous))
        @test M[:, 1] ≈ [0.0, 217 / 56, 0.0] rtol = 1e-14
        outs = [[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], [(1.0, 0.0), (7.0, 0.0), (7.0, 1.0), (1.0, 1.0)]]
        types = [[:discontinuous, :continuous, :discontinuous, :discontinuous],
                 [:discontinuous, :discontinuous, :discontinuous, :continuous]]
        em = strip_line_moments(outs, [[(1.0, 0.0)], [(1.0, 0.0)]], types)
        @test em[1][2][1][2] ≈ 217 / 56 / 1.2 rtol = 1e-14
        @test em[2][4][1][2] ≈ 217 / 56 rtol = 1e-14
    end

    @testset "strip_line_moments' solve bitwise unchanged" begin
        # Literal values of _strip_line_solve at Asap da72d1f (before S6a), printed with repr.
        @test isequal(Asap._strip_line_solve([5.0, 0.5, 2.0, 7.0, 1.0], (false, false)),
                      [0.0, 2.902643866733973, 2.902643866733973, -1.2956650681474002, -1.2956650681474002,
                       3.5291267036850074, 3.5291267036850074, 3.831007067137809, 3.831007067137809, 0.0])
        @test isequal(Asap._strip_line_solve([3.0, 5.5, 0.9, 4.2], (true, false)),
                      [0.0, 4.5, 4.5, 1.208719653179191, 1.208719653179191, 1.7270982658959537,
                       1.7270982658959537, 0.0])
        # The unit-load column of the new output is the same solve.
        L = [5.0, 0.5, 2.0, 7.0, 1.0]
        M = strip_line_support_moments(L, ones(5, 1), (:discontinuous, :discontinuous))
        m = Asap._strip_line_solve(L, (false, false))
        @test isequal(M[1:5, 1], m[1:2:end]) && isequal(M[2:6, 1], m[2:2:end])
    end

    @testset "no allocation per load column" begin
        L = [3.0, 5.5, 0.9, 4.2, 6.1]
        W = repeat(_ssm_basis(5), 1, 5)
        M = zeros(6, size(W, 2))
        Asap._strip_line_solve!(M, L, (false, false), W)
        fill!(M, 0.0)
        a = @allocated Asap._strip_line_solve!(M, L, (false, false), W)
        @test a <= 128                                  # the one scratch vector, not per column
    end

    @testset "refusals name the entity" begin
        d = (:discontinuous, :discontinuous)
        @test _ssm_throws(() -> strip_line_support_moments([4.0, 0.0], ones(2, 1), d), "span 2")
        @test _ssm_throws(() -> strip_line_support_moments([4.0, -1.0], ones(2, 1), d), "span 2")
        @test _ssm_throws(() -> strip_line_support_moments([4.0, NaN], ones(2, 1), d), "span 2")
        @test _ssm_throws(() -> strip_line_support_moments([4.0, 5.0], ones(3, 1), d), "2 spans but 3 load rows")
        @test _ssm_throws(() -> strip_line_support_moments([4.0, 5.0], [1.0 Inf; 1.0 1.0], d), "span 1 in load column 2")
        @test _ssm_throws(() -> strip_line_support_moments([4.0, 5.0], ones(2, 1), (:discontinuous, :fixed)), "last end is :fixed")
        @test _ssm_throws(() -> strip_line_support_moments([4.0], ones(1, 1), (:free, :discontinuous)), "no span between two")
        @test _ssm_throws(() -> strip_line_support_moments([4.0, 5.0], ones(2, 1), (:free, :free)), "no span between two")
        @test _ssm_throws(() -> strip_line_support_moments(Float64[], zeros(0, 1), d), "no spans")
    end
end
