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

    @testset "assemble_mass_matrix == assemble_mass_matrix!(spzeros) (frames and shells)" begin
        sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
        corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
        shells = Shell(corners, sec; target_edge_length = 0.7, edge_support_type = :pinned,
                       interior_nodes = [Node([2.0, 1.5, 0.0], :free)])
        nodes = Asap.get_nodes(shells)
        mid = only(filter(nd -> nd.position[1] == 2.0 && nd.position[2] == 1.5, nodes))
        base = Node([2.0, 1.5, -3.0], :fixed)
        tip = Node([2.0, 4.5, 1.0], :free)              # an inclined, released member too
        colsec = Section(; A = 0.09, E = 30e9, G = 12.5e9, Iz = 6.75e-4, Iy = 6.75e-4, J = 1.1e-3, ρ = 2400.0)
        els = Asap.FrameElement[Element(base, mid, colsec), Element(mid, tip, colsec; release = :fixedfree)]
        m = Model([nodes; base; tip], els, shells, Asap.AbstractLoad[NodeForce(tip, [0.0, 0.0, -1.0e3])])
        process!(m)
        for t in instances(Asap.MassMatrixType)
            ref = try
                Asap.assemble_mass_matrix!(spzeros(m.nDOFs, m.nDOFs), m; type = t)
            catch err
                @test_throws typeof(err) assemble_mass_matrix(m; type = t)
                continue
            end
            M = assemble_mass_matrix(m; type = t)
            @test isequal(M.colptr, ref.colptr) && isequal(M.rowval, ref.rowval) &&
                  isequal(M.nzval, ref.nzval)
            @test nnz(M) > 0
        end
    end
end
