# Helpers shared by the test files, included once by runtests.jl (and by
# test_type_stability.jl, which runs on its own). To run one test file alone, include
# this file first, e.g. from test/:
#   julia --project=<env> -e 'using Asap, Test, Unitful, LinearAlgebra;
#       include("test_helpers.jl"); include("loads/test_area_load.jl")'

"""
    assert_equilibrium(model)

Register A-11: assert that a solved linear static `model` is in global equilibrium
(Σ reactions + Σ applied loads = 0, forces and moments about the origin) at the
default tolerance of [`check_equilibrium`](@ref). An imbalance or a model the check
refuses is recorded as a test error carrying the residuals or the reason.
"""
assert_equilibrium(model) = @test (check_equilibrium(model); true)
