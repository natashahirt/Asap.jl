# The legacy writer is gone (0067 D14): `solve!`, the model-path `solve(model, …)`, the
# model-only drift and linear-response adapters, their internals and the slot
# `model._factor`. What stays of its state is `model._elemental_loads`, the lazy load index
# of `get_elemental_loads`; its invalidation on a load edit is the edit-log test's
# `:get_elemental_loads` case (test/edit_log/test_readers.jl, T1).

using Test
using Asap

@testset "the writer is gone (0067 D14)" begin
    for n in (:solve!, :_writer_factor!, :_writer_solve!, :_adapter_solve, :_adapter_factor!, :_drift_factor!)
        @test (n, isdefined(Asap, n)) == (n, false)
    end
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([3.0, 0.0, 0.0], :free)
    sec = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)
    m = Model([n1, n2], [Element(n1, n2, sec)], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0e3])])
    process!(m)
    v = zeros(m.nDOFs); v[n2.globalID[3]] = 1.0
    @test !hasfield(typeof(m), :_factor)
    @test_throws MethodError solve(m, m.loads)
    @test_throws MethodError solve(m, [m.loads])
    @test_throws MethodError Asap.drift_participation(m, v)
    @test_throws MethodError Asap.drift_participation(m, n2.globalID[3])
    @test_throws MethodError Asap.drift_participation(m, reshape(v, :, 1))
    @test_throws MethodError Asap.linear_response(m, v)
    # the pure path is what stays
    f = factor_stiffness(m)
    @test Asap.linear_response(m, f, v) isa Vector{Float64}
end
