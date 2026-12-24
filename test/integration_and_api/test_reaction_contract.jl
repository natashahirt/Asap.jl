using Asap
using Asap: solve!   # internal (0067: not exported)
using Test
using Unitful

function _restrained_frame_model(model_type)
    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :free)
    section = Section(;
        A = 0.01, E = ustrip(u"Pa", 200.0u"GPa"), G = ustrip(u"Pa", 80.0u"GPa"),
        Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
    )
    element = Element(n1, n2, section)
    load = NodeForce(n1, ustrip.(u"N", [10.0u"N", -20.0u"N", 30.0u"N"]))
    return model_type([n1, n2], [element], [load]), n1
end

@testset "Restrained-DOF nodal-load reactions" begin
    @testset "mixed Model" begin
        model, loaded_support = _restrained_frame_model(Model)
        solve!(model)
        assert_equilibrium(model)
        dofs = loaded_support.globalID[1:3]
        @test model.reactions[dofs] ≈ [-10.0, 20.0, -30.0]
    end
end
