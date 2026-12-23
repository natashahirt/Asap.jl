# compare.jl's listed-additions rule (ADDED_<base>, user 21 Dec 2026), on small synthetic
# snapshots: the verdict (0 pass, 1 fail) of `judge` with LEAF_COUNTS and MIN_LEAVES given
# here. Included by test/runtests.jl; compare.jl does not run its main when included.
module _SnapshotCompareTest                  # compare.jl's names (main, judge, …) stay here
using Test
include(joinpath(@__DIR__, "compare.jl"))

@testset "snapshot compare: listed additions only" begin
    ref() = Dict("blk" => Dict("old" => [1.0, 2.0], "kept" => 3.0), "other" => Dict("x" => 1.0))
    head() = (h = ref(); h["blk"]["new"] = Dict("a" => [1.0], "b" => 2.0); h)
    counts = Dict("blk" => 4, "other" => 1)                # the head's: old, kept, new/a, new/b
    v(a, b, added; floor = 5) = redirect_stdout(devnull) do
        judge(a, b, nothing, added, counts, floor, Rule[], String[])
    end
    function out(a, b, added)                              # the printed lines
        p = Pipe(); Base.link_pipe!(p)
        redirect_stdout(() -> judge(a, b, nothing, added, counts, 5, Rule[], String[]), p)
        close(p.in); return read(p, String)
    end
    @test v(head(), head(), Vector{String}[]) == 0          # nothing added: as before
    @test v(ref(), head(), [["blk", "new"]]) == 0           # the listed addition passes
    @test v(ref(), head(), Vector{String}[]) == 1           # an unlisted addition fails
    # … as a missing key, not only through the counts (which an unlisted addition also misses)
    @test occursin("MISSING in ref: blk/new", out(ref(), head(), Vector{String}[]))
    @test occursin("ADDED in new (listed): blk/new, 2 leaves", out(ref(), head(), [["blk", "new"]]))
    @test !occursin("MISSING", out(ref(), head(), [["blk", "new"]]))
    h = head(); h["blk"]["new2"] = 1.0                      # one listed, another not
    @test v(ref(), h, [["blk", "new"]]) == 1
    @test v(ref(), head(), [["blk", "new"], ["blk", "nwe"]]) == 1   # listed, head lacks it (typo/stale)
    @test v(head(), head(), [["blk", "new"]]) == 1          # listed, ref has it: not an addition
    r = ref(); r["blk"]["old"] = [1.0, nextfloat(2.0)]         # common leaves stay bitwise
    @test v(r, head(), [["blk", "new"]]) == 1
    # the floor: ref's is MIN_LEAVES less the listed leaves (the pass above, floor 5 > ref's 3,
    # needs that); a head below MIN_LEAVES fails (ref is then below its lowered floor too)
    @test v(ref(), head(), [["blk", "new"]]; floor = 6) == 1
    @test v(ref(), head(), [["blk", "new", "a"]]) == 1      # ref's count less only what is listed
    # the file: matched by a leading part of the full sha, comments skipped
    mktempdir() do d
        write(joinpath(d, "ADDED_75c2580"), "# c\nblk/new\n\n")
        @test load_added(d, "75c2580ce602de9712cab59df9b43e5384884a99") == [["blk", "new"]]
        @test load_added(d, "8611dae9adb75759934834b82bbcb11d9e875d13") == Vector{String}[]
        @test load_added(d, nothing) == Vector{String}[]
        write(joinpath(d, "ADDED_75c2580ce"), "blk/new\n")
        @test_throws ErrorException load_added(d, "75c2580ce602de9712cab59df9b43e5384884a99")
    end
    # every committed ADDED file parses to at least one key path (ADDED_75c2580 was deleted
    # when BASE_REF moved past 75c2580, A-767)
    for fn in filter(startswith("ADDED_"), readdir(@__DIR__))
        @test !isempty(load_added(@__DIR__, String(fn[7:end])))
    end
end
end
