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

"""
    planarize_xy!(model)

Restrict `model` to the global XY plane (out-of-plane z translation and x, y rotations
fixed at every node; every frame element's roll Ψ = 0), for the 2-D test models. Asap's
`planarize!` was a test-only helper and was deleted in review step 2a (D7).
"""
function planarize_xy!(model)
    foreach(n -> n.dof[[3, 4, 5]] .= false, model.nodes)
    foreach(el -> el.Ψ = 0.0, model.frame_elements)
    return model
end

"""
    factor_events(action, getf) -> (kinds, value)

The factorizations `action()` ran on the `StiffnessFactor` that `getf()` returns, seen
from the factor itself (review step 3 A, D3: replaces the deleted analysis log): `[]` when
`getf()` is afterwards the same factor holding the same CHOLMOD/UMFPACK object at the same
generation (used as it was); `[:refactor]` when it is the same factor and factor object at
a new generation (refactored in place on its stored symbolic analysis); `[:factor]` when
there was no factor before, or it is another `StiffnessFactor` or holds another factor
object (the factor ladder ran); `[]` too when there is no factor afterwards. `value` is
what `action()` returned. A refactor at an unchanged generation (a factor with a
geometric stiffness) shows as `[]`.
"""
function factor_events(action, getf)
    f0 = getf()
    F0, g0 = f0 === nothing ? (nothing, 0) : (f0.factor, f0.generation)
    v = action()
    f1 = getf()
    kinds = f1 === nothing ? Symbol[] :
            (f0 === nothing || f1 !== f0 || f1.factor !== F0) ? [:factor] :
            f1.generation == g0 ? Symbol[] : [:refactor]
    return kinds, v
end
