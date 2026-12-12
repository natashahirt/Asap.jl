# Asap production review, step 3 area A (model and solve): the claims of
# engine/docs/asap_review_plan.md §2 step 3 A, each by a test that can fail.

using LinearAlgebra, SparseArrays

"""The message of the exception `f()` throws (fails the test if it throws none)."""
function _a_msg(f)
    try
        f()
    catch e
        return sprint(showerror, e)
    end
    error("expected a throw")
end

@testset "Area A: model and solve claims" begin
    @testset "Node input errors name the node (I-4)" begin
        @test_throws DimensionMismatch Node([0.0, 0.0], :fixed, :n7)
        @test_throws DimensionMismatch Node([0.0, 0.0, 0.0], Bool[true, true], :n7)
        @test_throws ArgumentError Node([0.0, NaN, 0.0], :free, :n7)
        @test_throws ArgumentError Node([Inf, 0.0, 0.0], Bool[true, true, true, true, true, true], :n7)
        @test_throws ArgumentError Node([0.0, 0.0, 0.0], :fixd, :n7)
        @test occursin(":n7", _a_msg(() -> Node([0.0, 0.0], :fixed, :n7)))
        @test occursin(":n7", _a_msg(() -> Node([0.0, NaN, 0.0], :free, :n7)))
        m = _a_msg(() -> Node([0.0, 0.0, 0.0], :fixd, :n7))
        @test occursin(":n7", m) && occursin(":fixd", m) && occursin("pinned", m)
        n = Node([1.0, 2.0, 3.0], :pinned, :n8)
        @test_throws ArgumentError fixnode!(n, :fixd)
        @test n.dof == [false, false, false, true, true, true]     # unchanged by the throw
        fixnode!(n, :free)
        @test n.dof == fill(true, 6)
        # Each node gets its own DOF vector, not the shared table entry.
        a, b = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed)
        a.dof[1] = true
        @test b.dof[1] == false && Asap.fixDict[:fixed][1] == false
    end
end
