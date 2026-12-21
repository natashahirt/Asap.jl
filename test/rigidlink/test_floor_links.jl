#=
L6 (proposal 0061 §3.3, §8; piece 6): `condense_floor(model, retained)`
======================================================================

A footprint is rigid in plane, so condensing a linked floor without its links would give a
softer diaphragm, silently. The model form refuses, naming the link, when any link touches
a floor node (an interim guard; the in-plane reduction is register A-480, M3). A floor no
link touches equals the element form bitwise: the model form only reads the model's shells.
Fixture: the linked p2 plate of link_fixtures.jl (8 footprint links, all touching the slab).
=#

@isdefined(_ls_model) || include(joinpath(@__DIR__, "..", "derivatives", "link_fixtures.jl"))   # shared: included once per run

@testset "L6: condense_floor through the model (0061 piece 6)" begin
    h = _ls_model(:spring)
    m = h.m
    edge(nd) = any(p -> abs(p) < 1e-9 || abs(p - 6.0) < 1e-9, nd.position[1:2])
    floor = unique(nd for sh in m.shell_elements for nd in sh.nodes)
    retained = [nd for nd in floor if edge(nd)]

    @testset "a linked floor is refused, naming the link" begin
        err = try condense_floor(m, retained); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("RigidLink 1", err.msg) && occursin("0061 §3.3", err.msg)
        # one link touching the floor is enough
        keep = m.links[3]
        empty!(m.links); push!(m.links, keep); update!(m; values_only = true)
        @test_throws "RigidLink 1" condense_floor(m, retained)
    end

    @testset "an unlinked floor equals the element form bitwise" begin
        empty!(m.links); update!(m; values_only = true)
        fm = condense_floor(m, retained)
        fe = condense_floor(m.shell_elements, retained)
        @test fm.S == fe.S && fm.dofs == fe.dofs
        # and with keywords passed through
        @test condense_floor(m, retained; factor = 0.5).S == condense_floor(m.shell_elements, retained; factor = 0.5).S
    end
end
