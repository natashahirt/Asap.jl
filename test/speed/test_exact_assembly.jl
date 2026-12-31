# B6.speed-pass: the faster assembly paths equal the operations they replace, bitwise
# (isequal on every array: +0.0 ≠ -0.0, the stored pattern included).
using SparseArrays, Random

@testset "B6 speed pass: exact assembly" begin
    @testset "_sparse_scatter == sparse(I, J, V) and its scatter map" begin
        rng = Xoshiro(20261231)
        for (n, N) in ((1, 1), (5, 40), (60, 3000), (400, 20_000))
            I = rand(rng, 1:n, N); J = rand(rng, 1:n, N)
            V = randn(rng, N)
            V[rand(rng, 1:N, N ÷ 7)] .= 0.0            # stored zeros
            V[rand(rng, 1:N, N ÷ 11)] .= -0.0          # signed zeros
            k = rand(rng, 1:N, N ÷ 5)                  # repeats whose sum depends on order
            V[k] .= 1e16 .* sign.(randn(rng, length(k)))
            S, idx = Asap._sparse_scatter(I, J, V, n)
            R = sparse(I, J, V, n, n)
            @test isequal(S.colptr, R.colptr) && isequal(S.rowval, R.rowval) &&
                  isequal(S.nzval, R.nzval)
            @test all(p -> S.rowval[idx[p]] == I[p] &&
                           S.colptr[J[p]] <= idx[p] < S.colptr[J[p] + 1], 1:N)
        end
        S, idx = Asap._sparse_scatter(Int[], Int[], Float64[], 3)
        @test isequal(S, sparse(Int[], Int[], Float64[], 3, 3)) && isempty(idx)
        @test_throws ArgumentError Asap._sparse_scatter([4], [1], [1.0], 3)
        @test_throws ArgumentError Asap._sparse_scatter([1], [0], [1.0], 3)
    end
end
