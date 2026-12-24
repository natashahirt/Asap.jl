# The frozen public surface (proposal 0067 §5.1, piece P5).
#
# snapshot/surface.jl records the export list, every exported type's parameters and
# supertype, the public fields of every exported struct type, every method of every
# exported function or type and every exported constant, as snapshot/snapshot_surface.jl
# prints them. The live surface must equal it: a difference is a surface change, made only
# in a commit that regenerates the file and names the change (§5.6). An extension may add
# no method to an exported name (§5.3): ForwardDiff is loaded here so its extension is
# active while the surface is read.

using Test
using Asap
using ForwardDiff

include(joinpath(pkgdir(Asap), "snapshot", "snapshot_surface.jl"))

@testset "Frozen surface (0067 §5.1)" begin
    @testset "the live surface equals snapshot/surface.jl" begin
        @test Base.get_extension(Asap, :AsapForwardDiffExt) !== nothing
        d = AsapSurface.diff_lines(AsapSurface.recorded(), AsapSurface.surface())
        foreach(l -> println("  surface: ", l), d)
        @test isempty(d)
    end

    # The printer's refusals, on methods defined here
    @testset "a method from outside Asap and a varargs keyword are refused" begin
        mod = Module()
        Core.eval(mod, :(f(a::Int; k...) = a))
        Core.eval(mod, :(g(a::Int, b::Float64 = 1.0; k2 = 2, k1 = 1) = a))
        ms_f = collect(methods(mod.f))
        @test_throws ErrorException AsapSurface.check_method_module(:f, only(ms_f))
        @test AsapSurface.check_method_module(:solve, first(methods(solve))) === nothing
        @test_throws ErrorException AsapSurface.method_string(:f, only(ms_f), ms_f)
        ms_g = collect(methods(mod.g))   # the forwarder for the omitted `b` takes g's keywords
        @test sort!([AsapSurface.method_string(:g, m, ms_g) for m in ms_g]) ==
              ["g(a::Int64, b::Float64; k1, k2)", "g(a::Int64; k1, k2)"]
    end
end
