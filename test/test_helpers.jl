# Helpers shared by the test files (included once by runtests.jl).

"""
    assert_equilibrium(model)

Register A-11: assert that a solved linear static `model` is in global equilibrium
(Σ reactions + Σ applied loads = 0, forces and moments about the origin) at the
default tolerance of [`check_equilibrium`](@ref). An imbalance or a model the check
refuses is recorded as a test error carrying the residuals or the reason.
"""
assert_equilibrium(model) = @test (check_equilibrium(model); true)
