# The error contract of the frozen surface (proposal 0067 §6.3, piece P2).
#
# Convention (analysis_error.jl): bad input throws `ArgumentError`, a wrong size
# `DimensionMismatch`, an analysis that cannot produce a valid result `AsapAnalysisError`.
# One `@test_throws` per row that is not already pinned elsewhere; each names the type.
# Rows pinned in other files: R-1 (`test_new_api.jl`, modal_analysis on an unprocessed
# model), R-4 load checks (`edit_log/test_edit_log.jl`), R-8
# (`elements/shell/test_floor_condensation.jl`).

using Test
using Asap

@testset "Error contract (0067 §6.3)" begin
    sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-5, Iy = 1e-5, J = 2e-5, ρ = 0.0)
    shsec = ShellSection(; t = 0.01, E = 200e9, ν = 0.3, ρ = 0.0)

    @testset "the analysis-error kinds and the abstract types the engine reads are exported (P4)" begin
        # :zone_shape added in Asap 1.3.0 (register A-1087, the engine's request: move_zones! step 2);
        # :recovery: proposal 0107 (A-1083)
        @test ANALYSIS_ERROR_KINDS == (:mechanism, :indefinite, :equilibrium, :nonconvergence, :zone_shape, :recovery)
        @test all(n -> n in names(Asap), (:ANALYSIS_ERROR_KINDS, :FrameElement, :ElementLoad))
    end

    @testset "R-3: AreaLoad load vector size; zero-length element" begin
        a, b, c = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed), Node([0.0, 1.0, 0.0], :fixed)
        sh = ShellTri3((a, b, c), shsec)
        @test_throws DimensionMismatch AreaLoad([sh], [0.0, -1.0])
        @test AreaLoad([sh], [0.0, 0.0, -1.0]) isa AreaLoad
        # `length!` directly: through `process!` the local-axis check (`lcs!`, which runs
        # first) already refuses a zero-length element with an ArgumentError of its own
        n1, n2 = Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, 0.0], :free)
        @test_throws ArgumentError Asap.length!(Element(n1, n2, sec))
        @test Asap.length!(Element(n1, Node([3.0, 4.0, 0.0], :free), sec)) == 5.0
    end

    @testset "R-4: Element release" begin
        n1, n2 = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :free)
        @test_throws ArgumentError Element(n1, n2, sec; release = :hinged)
        @test Element(n1, n2, sec; release = :freefixed) isa Element
    end

    @testset "R-2 (i): no free DOFs is bad input" begin
        a, b, c = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed), Node([0.0, 1.0, 0.0], :fixed)
        frame() = (m = Model([a, b], [Element(a, b, sec)], AbstractLoad[NodeForce(b, [0.0, 0.0, -1.0])]);
                   process!(m); m)
        shell() = (m = Model([a, b, c], ShellTri3[ShellTri3((a, b, c), shsec)], AbstractLoad[]); process!(m); m)
        @test_throws ArgumentError modal_analysis(frame())
        @test_throws ArgumentError solve_buckling!(frame())
        @test_throws ArgumentError solve_pdelta!(frame())          # A-955: was PDeltaResult(0, NaN)
        @test_throws ArgumentError solve_buckling!(shell(), [-1.0, 0.0, 0.0])
        # the σ path names the cause, not "ask for 1 to 0" (critic B5)
        @test_throws "no free DOFs" solve_buckling!(shell(), [-1.0, 0.0, 0.0])
    end

    @testset "R-9: solve_buckling! on a stiffness that is not positive definite" begin
        # a 2 × 2 plate held out of plane on its edges and nowhere in plane: the free
        # stiffness has the three in-plane rigid modes, so the pencil's K is singular
        function plate(inplane::Bool)
            g = [Node([x, y, 0.0], :free) for x in 0.0:1.0:2.0, y in 0.0:1.0:2.0]
            shells = ShellTri3[]
            for i in 1:2, j in 1:2
                p, q, r, s = g[i, j], g[i+1, j], g[i+1, j+1], g[i, j+1]
                push!(shells, ShellTri3((p, q, r), shsec), ShellTri3((p, r, s), shsec))
            end
            for i in 1:3, j in 1:3
                (i in (1, 3) || j in (1, 3)) && (g[i, j].dof = [true, true, false, true, true, true])
            end
            if inplane
                g[1, 1].dof = [false, false, false, true, true, true]
                g[3, 1].dof = [true, false, false, true, true, true]
            end
            m = Model(vec(g), shells, AbstractLoad[]); process!(m)
            return m
        end
        @test solve_buckling!(plate(true), [-1.0, 0.0, 0.0]; n = 1).load_factors[1] > 0
        err = try
            solve_buckling!(plate(false), [-1.0, 0.0, 0.0]; n = 1); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError
        @test err isa AsapAnalysisError && err.kind === :indefinite
    end
end
