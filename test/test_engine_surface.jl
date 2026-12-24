# The engine check of the freeze policy (proposal 0067 §7, piece P7): code outside Asap uses
# only exported names and no private (underscore) field of an Asap type. The check itself,
# snapshot/check_engine_surface.jl, runs on the engine in the cluster gate; here it runs on
# fixture files, each of which it must pass or fail.

using Test
using Asap

include(joinpath(pkgdir(Asap), "snapshot", "check_engine_surface.jl"))

"""The check's findings on a file holding `src` (one fixture per call)."""
function _es_check(src::String)
    dir = mktempdir()
    path = joinpath(dir, "fixture.jl")
    write(path, src)
    files, bad = AsapEngineSurface.check([dir])
    @assert files == [path]
    return bad
end

@testset "Engine surface check (0067 §7)" begin
    @testset "clean: exported names, public fields, the code's own names" begin
        @test isempty(_es_check("""
            using Asap
            using Asap: Node, solve
            n = Asap.Node([0.0, 0.0, 0.0], :fixed)
            m = Model([n], Element[], AbstractLoad[])
            x = m.nodes[1].position
            struct Own; _T::Int; end                 # an engine field of the same name
            y = Own(1)._T
            z = (; _log = 2)._log                    # a named tuple's name
            w = SteelMember._G                       # a module's constant
            """))
    end
    @testset "fails: an unexported name, qualified or imported" begin
        bad = _es_check("a = Asap.get_nodes(m)\n")
        @test length(bad) == 1 && occursin(":1: Asap.get_nodes is not exported", only(bad))
        bad = _es_check("using Asap: footprint_links, Node\n")
        @test length(bad) == 1 && occursin("Asap.footprint_links is not exported", only(bad))
        bad = _es_check("import Asap.solve!\n")
        @test length(bad) == 1 && occursin("Asap.solve! is not exported", only(bad))
    end
    @testset "fails: a private field of an Asap type" begin
        bad = _es_check("x = 1\nT = model._T\n")
        @test length(bad) == 1 && occursin(":2: ._T is a private field of an Asap type", only(bad))
    end
end
