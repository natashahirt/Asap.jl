# Every test file sits in exactly one tier (B6.suite-split-ci). runtests.jl puts each include in
# an `if tier(:fast)`, `if tier(:guard)` or `if tier(:slow)` block: a file outside one runs in
# every tier, and a test file runtests.jl does not include runs in none, so CI never runs it.
# This test parses runtests.jl and requires each include to sit under exactly one tier block,
# each file to be included once, and every test_*.jl under test/ to be included (except
# test_helpers.jl, included before the tiers; test_type_stability.jl, run by the JET job; and
# the separate environments core_only/ and typestability/).

using Test

const _TIERS = (:fast, :guard, :slow)

"""`file => tiers` for each `include("file")` of the runtests.jl at `path`, in order: the
tiers of the `if tier(:x)` blocks around it."""
function _tier_includes(path::String)
    out = Pair{String, Vector{Symbol}}[]
    walk(x, tiers) = nothing
    function walk(ex::Expr, tiers)
        if ex.head === :call && ex.args[1] === :include && length(ex.args) == 2 && ex.args[2] isa String
            push!(out, ex.args[2] => tiers)
        elseif ex.head === :if && ex.args[1] isa Expr && ex.args[1].head === :call &&
               ex.args[1].args[1] === :tier
            t = ex.args[1].args[2]
            walk(ex.args[2], [tiers; t isa QuoteNode ? t.value : Symbol(:invalid_, t)])
            foreach(a -> walk(a, tiers), ex.args[3:end])
        else
            foreach(a -> walk(a, tiers), ex.args)
        end
    end
    walk(Meta.parseall(read(path, String)), Symbol[])
    return out
end

"""The tier defects of the runtests.jl at `path` for the test folder `dir`, one line each."""
function _tier_problems(path::String, dir::String)
    incs = _tier_includes(path)
    bad = String[]
    for (f, ts) in incs
        f == "test_helpers.jl" && continue
        (length(ts) == 1 && only(ts) in _TIERS) || push!(bad, "$f: tiers $ts, not exactly one of $_TIERS")
    end
    files = first.(incs)
    for f in unique(files)
        n = count(==(f), files)
        n > 1 && push!(bad, "$f: included $n times")
    end
    for (root, _, fs) in walkdir(dir)
        rel = splitpath(relpath(root, dir))
        rel == ["."] && (rel = String[])
        !isempty(rel) && first(rel) in ("core_only", "typestability") && continue
        for f in fs
            (startswith(f, "test_") && endswith(f, ".jl")) || continue
            p = join([rel; f], "/")
            p in ("test_helpers.jl", "test_type_stability.jl") && continue
            p in files || push!(bad, "$p: not included by runtests.jl")
        end
    end
    return bad
end

@testset "test tiers: every test file in exactly one" begin
    @test _tier_problems(joinpath(@__DIR__, "runtests.jl"), @__DIR__) == String[]

    # The check fails on planted defects: a file outside every tier, one in two nested tiers,
    # one included twice, and two test files runtests.jl never includes.
    mktempdir() do d
        mkpath(joinpath(d, "sub"))
        for f in ("test_a.jl", "sub/test_b.jl", "test_c.jl", "test_d.jl", "sub/test_e.jl")
            touch(joinpath(d, f))
        end
        write(joinpath(d, "runtests.jl"), """
            include("test_helpers.jl")
            @testset "x" begin
                if tier(:fast)
                    include("test_a.jl")
                    if tier(:slow)
                        include("test_c.jl")
                    end
                end
                include("sub/test_b.jl")
                if tier(:guard)
                    include("test_a.jl")
                end
            end
            """)
        p = _tier_problems(joinpath(d, "runtests.jl"), d)
        @test length(p) == 5
        @test any(startswith("sub/test_b.jl: tiers Symbol[]"), p)
        @test any(startswith("test_c.jl: tiers [:fast, :slow]"), p)
        @test "test_a.jl: included 2 times" in p
        @test "test_d.jl: not included by runtests.jl" in p
        @test "sub/test_e.jl: not included by runtests.jl" in p
    end
end
