# Hit rate of the seeded mutants (proposal 0104 §10).
#
#   julia test/invariance/run_mutations.jl WORKDIR DAY SETS SIZE NPROC [MUTANT_ID …] [-- RUN_SEEDS_ARGS …]
#
# For each mutant of mutations.toml (or the ids given; `clean` runs unmutated main as the
# baseline): copy Asap's Project.toml, src/ and ext/ to WORKDIR/<id>/Asap, apply the one
# replacement (it must match exactly once), make an environment beside it holding a copy of
# this suite, and run SETS independent seed sets of SIZE cases each (set k takes case
# indices (k − 1)·SIZE + 1 … k·SIZE of day DAY, seed formula of 0104 §2.2) in NPROC
# processes. A set catches the mutant when an expected check fails in it on a seed where it
# does not fail on clean main (the baseline runs first on the same seeds, so open findings
# are not credited to a mutant); "any" counts any failure not in the baseline. Arguments
# after `--` go to every run_seeds.jl call (e.g. `--no-t9` for mutants no derivative check
# expects). P6's sets are nightly-sized (240); SIZE 5 is the cheap screen. Writes
# WORKDIR/<id>/hitrate.toml and prints the rate overall and per κ bin.
#
# The same in three steps, for a Slurm array of one-CPU tasks (cluster/recalibrate.sh):
#   run_mutations.jl prepare WORKDIR                       set up clean and every mutant
#   run_mutations.jl set WORKDIR DAY SIZE T SETS [-- …]    task T: mutant T ÷ SETS, set T % SETS + 1
#                                                           (clean first, then mutations.toml order)
#   run_mutations.jl tally WORKDIR DAY SETS SIZE           the rates from the set files

using TOML, Pkg

const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", ".."))
const SUITE_FILES = ["generators.jl", "shadow.jl", "transformations.jl", "tolerances.jl", "harness.jl",
                     "suite.jl", "run_seeds.jl", "absolute_tolerances.toml", "tolerances.toml"]
# (every mutant run gets this suite's calibrated tolerances.toml: calibrate first)

function setup(work, row)
    id = row["id"]
    dir = joinpath(work, id); asap = joinpath(dir, "Asap"); env = joinpath(dir, "env")
    rm(dir; force = true, recursive = true); mkpath(asap); mkpath(env)
    for f in ("Project.toml", "src", "ext")
        cp(joinpath(ROOT, f), joinpath(asap, f))
    end
    if id != "clean"
        path = joinpath(asap, row["file"])
        text = read(path, String)
        n = length(findall(row["old"], text))
        n == 1 || error("mutant $id: `old` occurs $n times in $(row["file"]) (must be once)")
        write(path, replace(text, row["old"] => row["new"]))
    end
    for f in SUITE_FILES
        isfile(joinpath(HERE, f)) && cp(joinpath(HERE, f), joinpath(env, f))
    end
    proj = TOML.parsefile(joinpath(HERE, "Project.toml"))
    proj["sources"] = Dict("Asap" => Dict("path" => asap))
    open(io -> TOML.print(io, proj), joinpath(env, "Project.toml"), "w")
    run(`$(Base.julia_cmd()) --project=$env -e 'using Pkg; Pkg.instantiate(); using Asap, ForwardDiff, StableRNGs'`)
    return dir, env
end

# The CPUs this process may run on (Linux; empty elsewhere). SPRAL needs OMP_PROC_BIND=TRUE, under
# which libgomp pins each process's first thread to the first place of its mask, so NPROC sets
# started from one mask all run on one core (Engaging, 30 Dec 2026: Cpus_allowed_list 0 in each
# of 6 concurrent runs, each twice as slow as one alone). Each worker gets a CPU of its own.
function cpus()
    Sys.islinux() || return Int[]
    line = only(filter(startswith("Cpus_allowed_list"), readlines("/proc/self/status")))
    ranges = (parse.(Int, split(r, "-")) for r in split(strip(split(line, ":")[2]), ","))
    return reduce(vcat, (first(r):last(r) for r in ranges); init = Int[])
end

κbin(κ) = !(κ isa Real) || isnan(κ) ? "refused" : κ < 1e4 ? "κ<1e4" : κ <= 1e8 ? "1e4≤κ≤1e8" : "κ>1e8"

"""Run set `k` (SIZE cases of day DAY) of the mutant in `dir` (its environment `env`)."""
function run_set(dir, env, k, day, size, extra; cpu = nothing)
    a = 1_000_003 * day + (k - 1) * size + 1
    cap = 72 * size                             # s per set: recalibrate.sh's 7200 s per 100 cases
    cmd = `perl -e 'alarm shift; exec @ARGV' $cap $(Base.julia_cmd()) --project=$env $(joinpath(env, "run_seeds.jl")) $a $(a + size - 1) $(joinpath(dir, "set$k.toml")) $extra`
    cpu === nothing || (cmd = addenv(cmd, "OMP_PLACES" => "{$cpu}"))
    run(pipeline(cmd; stdout = joinpath(dir, "set$k.log"), stderr = joinpath(dir, "set$k.log")); wait = true)
end

function measure(work, row, day, sets, size, nproc, baseline = Set{Tuple{Int64, String}}(); extra = String[])
    dir, env = setup(work, row)
    queue = Channel{Int}(sets); foreach(k -> put!(queue, k), 1:sets); close(queue)
    mask = cpus()
    @sync for w in 1:nproc
        @async for k in queue
            run_set(dir, env, k, day, size, extra; cpu = isempty(mask) ? nothing : mask[mod1(w, length(mask))])
        end
    end
    return tally(dir, row, day, sets, size, baseline)
end

"""The hit rate of the mutant in `dir` from its set files, against the clean `baseline`."""
function tally(dir, row, day, sets, size, baseline = Set{Tuple{Int64, String}}())
    expected = Set(get(row, "expected", String[]))
    caught = 0; caught_any = 0
    seen = Set{Tuple{Int64, String}}()                # (seed, check) failing here: the baseline when clean
    bins = Dict{String, Vector{Int}}()          # bin => [sets with a case there, sets caught there]
    for k in 1:sets
        f = joinpath(dir, "set$k.toml")
        isfile(f) || (println("  set $k: no results (see set$k.log)"); continue)
        r = TOML.parsefile(f)
        κof = Dict(c["seed"] => get(c, "kappa", NaN) for c in r["case"])
        hit = false; hitany = false
        seenbins = Set(κbin(get(c, "kappa", NaN)) for c in r["case"])
        hitbins = Set{String}()
        for fl in r["failure"]
            key = fl["check"] * "/" * fl["quantity"]
            (fl["seed"], key) in baseline && continue
            hitany = true
            push!(seen, (fl["seed"], key))
            if key in expected
                hit = true; push!(hitbins, κbin(get(κof, fl["seed"], NaN)))
            end
        end
        caught += hit; caught_any += hitany
        for b in seenbins
            v = get!(bins, b, [0, 0]); v[1] += 1; v[2] += b in hitbins
        end
    end
    res = Dict("id" => row["id"], "sets" => sets, "size" => size, "day" => day,
               "caught_expected" => caught, "caught_any" => caught_any,
               "rate_expected" => caught / sets, "rate_any" => caught_any / sets,
               "bins" => Dict(b => Dict("sets" => v[1], "caught" => v[2]) for (b, v) in bins),
               "expected" => collect(expected))
    open(io -> TOML.print(io, res), joinpath(dir, "hitrate.toml"), "w")
    println(rpad(row["id"], 26), " expected-check hit rate $(caught)/$sets, any-failure $(caught_any)/$sets, ",
            join(["$b: $(v[2])/$(v[1])" for (b, v) in sort(collect(bins))], ", "))
    return res, seen
end

const CLEAN = Dict{String, Any}("id" => "clean", "expected" => String[])
allrows() = [CLEAN; TOML.parsefile(joinpath(HERE, "mutations.toml"))["mutant"]]

function main(args)
    dd = findfirst(==("--"), args)
    extra = dd === nothing ? String[] : args[dd+1:end]
    args = dd === nothing ? args : args[1:dd-1]
    if args[1] == "prepare"
        foreach(row -> setup(abspath(args[2]), row), allrows())
        return
    elseif args[1] == "set"
        work, day, size, t = abspath(args[2]), parse(Int, args[3]), parse(Int, args[4]), parse(Int, args[5])
        sets = parse(Int, args[6])
        id = allrows()[t ÷ sets + 1]["id"]
        run_set(joinpath(work, id), joinpath(work, id, "env"), t % sets + 1, day, size, extra)
        return
    elseif args[1] == "tally"
        work, day, sets, size = abspath(args[2]), parse(Int, args[3]), parse(Int, args[4]), parse(Int, args[5])
        rows = allrows()
        _, baseline = tally(joinpath(work, "clean"), CLEAN, day, sets, size)
        foreach(row -> tally(joinpath(work, row["id"]), row, day, sets, size, baseline), rows[2:end])
        return
    end
    work, day, sets, size, nproc = abspath(args[1]), parse(Int, args[2]), parse(Int, args[3]), parse(Int, args[4]), parse(Int, args[5])
    rows = allrows()[2:end]
    ids = args[6:end]
    isempty(ids) || (rows = filter(r -> r["id"] in ids, rows))
    _, baseline = measure(work, CLEAN, day, sets, size, nproc; extra)
    for row in rows
        measure(work, row, day, sets, size, nproc, baseline; extra)
    end
end

main(ARGS)
