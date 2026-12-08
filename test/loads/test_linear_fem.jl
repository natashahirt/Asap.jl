using Asap
using Test

# `_fem_linear_partial`: fixed-fixed end forces (R_A, R_B, M_A, M_B) of a transverse load
# linear on [a, b], by three-point Gauss–Legendre (exact for the degree-4 integrand).

"""Reference by exact polynomial integration in 512-bit BigFloat: w(x) = c0 + k x times
the unit point-force kernels, ∫ xⁿ⁻¹ dx = (bⁿ − aⁿ)/n."""
function _ref_linear_fem(L, a, b, wa, wb)
    setprecision(BigFloat, 512) do
        L, a, b, wa, wb = big.((L, a, b, wa, wb))
        k = (wb - wa) / (b - a); c0 = wa - k * a
        kernels = ([L^3, 0, -3L, 2] ./ L^3, [0, 0, 3L, -2] ./ L^3,     # R_A, R_B
                   -[0, L^2, -2L, 1] ./ L^2, [0, 0, L, -1] ./ L^2)       # M_A, M_B
        map(kernels) do p
            q = vcat(c0 .* p, 0) .+ vcat(0, k .* p)
            Float64(sum(q[n] * (b^n - a^n) / n for n in eachindex(q)))
        end
    end
end

@testset "linear fixed-end forces (_fem_linear_partial)" begin
    # Textbook fixed-beam end forces over the full span.
    L, w = 10.0, 1000.0
    RA, RB, MA, MB = Asap._fem_linear_partial(L, 0.0, L, w, w)          # uniform
    @test RA ≈ w * L / 2 rtol = 1e-14
    @test RB ≈ w * L / 2 rtol = 1e-14
    @test MA ≈ -w * L^2 / 12 rtol = 1e-14
    @test MB ≈ w * L^2 / 12 rtol = 1e-14
    RA, RB, MA, MB = Asap._fem_linear_partial(L, 0.0, L, 0.0, w)        # 0 at A, w at B
    @test RA ≈ 3w * L / 20 rtol = 1e-14
    @test RB ≈ 7w * L / 20 rtol = 1e-14
    @test MA ≈ -w * L^2 / 30 rtol = 1e-14
    @test MB ≈ w * L^2 / 20 rtol = 1e-14

    # Partial segments against exact integration, including very short segments on a
    # 10 m member (audit tributary S1: the closed form I(b) − I(a) it replaces erred by
    # 1.1e-3 N on a 1e-8 m segment, 7x the segment's own load). Error ≤ 1e-12·W·L, W the
    # segment's load.
    for (a, ℓ) in ((1.0, 4.0), (2.0, 4.0), (5.0, 1e-3), (9.9999, 1e-6), (9.9999999, 1e-8),
                   (5.0, 1e-8), (3.0, 1e-12), (9.99, 1e-12))
        b = a + ℓ
        wa, wb = 1.0e3, 2.0e3
        W = (wa + wb) / 2 * (b - a)
        got = Asap._fem_linear_partial(L, a, b, wa, wb)
        ref = _ref_linear_fem(L, a, b, wa, wb)
        @test maximum(abs.(got .- ref)) <= 1e-12 * W * L
    end

    # The 12-vector accumulator: R and M along local y and z with the LineLoad signs.
    fem = zeros(12)
    Asap._fem_linear_segment!(fem, 8.0, 0.25, 0.75, 100.0, 150.0, 0.0, 0.0, -1.0)
    RA, RB, MA, MB = _ref_linear_fem(8.0, 2.0, 6.0, 100.0, 150.0)
    @test fem[[3, 9, 5, 11]] ≈ -[RA, RB, MA, MB] rtol = 1e-14
    @test all(iszero, fem[[1, 2, 4, 6, 7, 8, 10, 12]])
end
