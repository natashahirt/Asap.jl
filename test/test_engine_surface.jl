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

"""The check's findings on several files: `relpath => source`, an empty source for a
Project.toml (a package root)."""
function _es_check(files::Vector{Pair{String, String}})
    dir = mktempdir()
    for (rel, src) in files
        mkpath(dirname(joinpath(dir, rel)))
        write(joinpath(dir, rel), src)
    end
    return AsapEngineSurface.check([dir])[2]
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
            module SteelMember; const _G = 1; end
            w = SteelMember._G                       # a module's constant
            using StructuralSizer: Catalogue
            v = Catalogue._F                         # an imported module's or type's
            const SS = StructuralSizer
            u = SS._F                                # an alias of a loaded module
            """))
    end
    @testset "fails: an unexported name, qualified or imported" begin
        bad = _es_check("a = Asap.get_nodes(m)\n")
        @test length(bad) == 1 && occursin(":1: Asap.get_nodes is not exported", only(bad))
        bad = _es_check("using Asap: rigid_link_transformation, Node\n")
        @test length(bad) == 1 && occursin("Asap.rigid_link_transformation is not exported", only(bad))
        bad = _es_check("import Asap.solve!\n")
        @test length(bad) == 1 && occursin("Asap.solve! is not exported", only(bad))
        bad = _es_check("const A = Asap\nconst B = A\nB.get_nodes(m)\n")    # an alias, chained
        @test length(bad) == 1 && occursin(":3: Asap.get_nodes is not exported", only(bad))
        bad = _es_check("import Asap as AA\nAA.rigid_link_transformation(m)\n")
        @test length(bad) == 1 && occursin(":2: Asap.rigid_link_transformation is not exported", only(bad))
    end
    @testset "fails: a private field of an Asap type" begin
        bad = _es_check("x = 1\nT = model._T\n")
        @test length(bad) == 1 && occursin(":2: ._T is a private field of an Asap type", only(bad))
        bad = _es_check("F = factor_stiffness(m)\nF._F\n")             # a capitalised variable
        @test length(bad) == 1 && occursin(":2: ._F is a private field of an Asap type", only(bad))
        # a field name the engine defines in another package does not cover this one
        bad = _es_check(["a/Project.toml" => "", "a/src/own.jl" => "struct Own; _T::Int; end\n",
                         "b/Project.toml" => "", "b/test/t.jl" => "x = m._T\n"])
        @test length(bad) == 1 && occursin("t.jl:1: ._T is a private field of an Asap type", only(bad))
    end
end
