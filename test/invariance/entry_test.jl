# Mutation entry test (proposal 0104 P2 item 6, A6 step 0): does Asap's own suite, with no
# invariance check, catch at least three of the mutants in mutations.toml?
#
#   julia test/invariance/entry_test.jl WORKDIR NPROC [MUTANT_ID …]
#
# For `clean` and each mutant: a detached `git worktree` of HEAD in WORKDIR/<id>, the one
# replacement of mutations.toml applied (it must match exactly once), then `Pkg.test()` under a
# 3-hour cap. The clean run must pass, or no mutant is judged. A mutant is caught when its
# Pkg.test fails (a test failure or error); a timeout is reported, not counted. Writes
# WORKDIR/entry.toml; the worktrees are removed afterwards (logs kept).

using TOML

const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", ".."))

function run_one(work, row)
    id = row["id"]; dir = joinpath(work, id); log = joinpath(work, "$id.log")
    isdir(dir) && run(`git -C $ROOT worktree remove --force $dir`)
    run(`git -C $ROOT worktree add --detach $dir HEAD`)
    try
        if id != "clean"
            path = joinpath(dir, row["file"]); text = read(path, String)
            n = length(findall(row["old"], text))
            n == 1 || error("mutant $id: `old` occurs $n times in $(row["file"]) (must be once)")
            write(path, replace(text, row["old"] => row["new"]))
        end
        t0 = time()
        p = run(pipeline(ignorestatus(`perl -e 'alarm shift; exec @ARGV' 10800 $(Base.julia_cmd()) --project=$dir -e 'using Pkg; Pkg.test()'`);
                         stdout = log, stderr = log))
        code = p.exitcode; sig = p.termsignal
        status = sig != 0 ? "timeout or signal $sig" : code == 0 ? "pass" : "fail"
        summary = filter(l -> occursin(r"^Asap Tests\s*\|", l), readlines(log))
        return Dict("id" => id, "status" => status, "seconds" => round(time() - t0),
                    "summary" => isempty(summary) ? "" : strip(last(summary)))
    finally
        run(`git -C $ROOT worktree remove --force $dir`)
    end
end

function main(args)
    work, nproc = abspath(args[1]), parse(Int, args[2]); mkpath(work)
    rows = TOML.parsefile(joinpath(HERE, "mutations.toml"))["mutant"]
    ids = args[3:end]
    isempty(ids) || (rows = filter(r -> r["id"] in ids, rows))
    rows = [Dict{String, Any}("id" => "clean"); rows]
    res = Vector{Any}(undef, length(rows))
    queue = Channel{Int}(length(rows)); foreach(i -> put!(queue, i), eachindex(rows)); close(queue)
    @sync for _ in 1:nproc
        @async for i in queue
            res[i] = try run_one(work, rows[i]) catch err
                Dict("id" => rows[i]["id"], "status" => "harness error: " * sprint(showerror, err)[1:min(end, 300)])
            end
            println(rpad(res[i]["id"], 26), res[i]["status"], "  ", get(res[i], "summary", ""))
        end
    end
    clean_ok = res[1]["status"] == "pass"
    caught = count(r -> r["id"] != "clean" && r["status"] == "fail", res)
    out = Dict("clean_passes" => clean_ok, "caught" => caught, "mutants" => length(rows) - 1,
               "entry_bar" => 3, "met" => clean_ok && caught >= 3, "run" => res)
    open(io -> TOML.print(io, out), joinpath(work, "entry.toml"), "w")
    println(clean_ok ? "Asap's suite catches $caught of $(length(rows) - 1) mutants (entry bar 3)" :
                       "clean main does not pass its own suite: no mutant judged")
end

main(ARGS)
