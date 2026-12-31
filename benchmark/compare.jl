# Asap's speed benchmarks, run in worker processes: two modes on one mechanism (the same
# benchmarks.jl, the same worker, tuning and timing code below).
#
#   julia --project=benchmark benchmark/compare.jl --base=<base Asap tree> [--rounds=N]
#       the merge gate (paired): exit 1 on a regression
#   julia --project=benchmark benchmark/compare.jl --save-baseline [--out=run.json]
#   julia --project=benchmark benchmark/compare.jl --merge-baseline run*.json
#       the benchmark history (baseline.json), recorded on the reserved node type only; never a gate
#
# Paired gate. Its configuration (tolerance, re-runs, rounds, allocation jitter) is the BASE
# tree's benchmark/gate.toml, and its benchmark list is the base's: the commit being judged
# does not set its own judge. Both trees' suites (each tree's own benchmark/benchmarks.jl, in its own
# benchmark/ environment, instantiated beforehand) are loaded in two worker processes
# (`-t 1`). Each benchmark is tuned once on this tree and the base gets the same evals; then,
# in each of `rounds` rounds, every benchmark runs `seconds_per_run` on each side, the side that
# goes first alternating. Each side keeps its minimum time and allocation count per benchmark.
# Fails, naming each benchmark, when min(this)/min(base) exceeds 1 + time_tolerance and stays
# above it through `confirm_reruns` fresh paired measurements of that benchmark, or its
# allocation count grew beyond its measured jitter (alloc_jitter; 0 unless listed), or a base
# benchmark is missing or throws in this tree and this tree's gate.toml does not name it in
# `removed`. Allocated bytes are printed, not gated. Benchmarks new in this tree, removed by it,
# or throwing on the base are not gated, and listed as such. Both sides run on the same machine at
# the same time, so the gate reads no stored baseline and needs no particular CPU.
#
# History. One worker on this tree; each benchmark tuned, then run for RECORD_SECONDS: its
# median and minimum time, allocation count and bytes, with the machine, to --out and (with
# --save-baseline) baseline.json. --merge-baseline makes baseline.json the per-benchmark
# median over runs from separate processes. See README.md.

using BenchmarkTools, JSON, LinearAlgebra
import TOML

const RECORD_SECONDS = 3.0    # history: per benchmark, one run
const BASELINE = joinpath(@__DIR__, "baseline.json")

# ---- worker: `compare.jl --worker <tree>`, run by the driver in <tree>'s environment ----
# Line protocol, tab-separated: the worker announces its benchmark names, then answers
# `info`, `tune`, `evals` and `run` requests on stdin with one `@@ ` line each on stdout.
const WORKER = length(ARGS) == 2 && ARGS[1] == "--worker"
WORKER && include(joinpath(ARGS[2], "benchmark", "benchmarks.jl"))

function serve(suite)
    bench = Dict(join(p, "/") => b for (p, b) in BenchmarkTools.leaves(suite))
    reply(xs...) = (println(stdout, "@@ ", join(xs, '\t')); flush(stdout))
    reply("names", sort(collect(keys(bench)))...)
    for line in eachline(stdin)
        req = split(line, '\t')
        if req[1] == "info"   # the machine and versions this worker times on
            reply("info", "julia=$VERSION", "cpu=$(Sys.cpu_info()[1].model)", "os=$(Sys.KERNEL)", "arch=$(Sys.ARCH)",
                  "julia_threads=$(Threads.nthreads())", "blas_threads=$(BLAS.get_num_threads())",
                  "asap=$(isdefined(Main, :Asap) ? pkgversion(Main.Asap) : "none")")
            continue
        end
        b = bench[req[2]]
        try   # a benchmark that throws is answered `err`, with the first line of the error
            if req[1] == "tune"
                tune!(b)
                reply("evals", b.params.evals)
            elseif req[1] == "evals"
                b.params.evals = parse(Int, req[3]); b.params.evals_set = true
                BenchmarkTools.warmup(b)
                reply("ok")
            elseif req[1] == "run"   # run <name> <seconds>
                b.params.seconds = parse(Float64, req[3])
                t = run(b; warmup = false)
                reply("res", minimum(t.times), t.allocs, t.memory, median(t.times), length(t.times))
            else
                error("compare.jl worker: unknown request $(repr(line))")
            end
        catch e
            reply("err", first(split(sprint(showerror, e), '\n')))
        end
    end
end

# ---- driver ------------------------------------------------------------------------------
function start_worker(tree)
    isfile(joinpath(tree, "benchmark", "benchmarks.jl")) || error("compare.jl: no benchmark/benchmarks.jl in $tree")
    cmd = `$(Base.julia_cmd()) -t 1 --startup-file=no --project=$(joinpath(tree, "benchmark")) $(@__FILE__) --worker $tree`
    return open(pipeline(cmd; stderr), "r+")
end

"""Send `req` (unless `nothing`) and return the fields of the worker's next `@@ ` line,
passing any other output through."""
function ask(w, req)
    req === nothing || (println(w, req); flush(w))
    while true
        eof(w) && error("compare.jl: a worker exited (its output is above)")
        line = readline(w)
        startswith(line, "@@ ") && return split(line[4:end], '\t')
        println(line)
    end
end

"""Paired measurement: `rounds` rounds over `names`, each benchmark run once per side per
round, the side going first alternating. Returns name => (min time, min allocs, min bytes)
per side (1 base, 2 this tree)."""
function measure(workers, names, rounds, seconds; progress = false)
    best = Dict(n => [(Inf, typemax(Int), typemax(Int)) for _ in 1:2] for n in names)
    t0 = time()
    for r in 1:rounds
        for (i, n) in enumerate(names), s in (isodd(r + i) ? (1, 2) : (2, 1))
            res = ask(workers[s], "run\t$n\t$seconds")
            res[1] == "err" && error("compare.jl: $n threw on the $(("base", "this tree")[s]) after its warm-up: $(res[2])")
            _, t, a, m = res
            b = best[n][s]
            best[n][s] = (min(b[1], parse(Float64, t)), min(b[2], parse(Int, a)), min(b[3], parse(Int, m)))
        end
        progress && println("round $r/$rounds done, ", round(Int, time() - t0), " s")
        flush(stdout)
    end
    return best
end

"""History: one record of this tree's suite (tuned, RECORD_SECONDS each) to `out`, and with
`save` to baseline.json."""
function record(out, save)
    w = start_worker(dirname(@__DIR__))
    names = ask(w, nothing)[2:end]
    machine = Dict{String, Any}(split(kv, "="; limit = 2) for kv in ask(w, "info")[2:end])
    for k in ("julia_threads", "blas_threads") machine[k] = parse(Int, machine[k]) end
    bm = Dict{String, Any}()
    for n in names
        r = ask(w, "tune\t$n"); r[1] == "err" && error("compare.jl: $n throws: $(r[2])")
        r = ask(w, "run\t$n\t$RECORD_SECONDS"); r[1] == "err" && error("compare.jl: $n throws: $(r[2])")
        _, tmin, a, m, tmed, k = r
        bm[n] = Dict("median_ns" => parse(Float64, tmed), "min_ns" => parse(Float64, tmin), "allocs" => parse(Int, a),
                     "memory_bytes" => parse(Int, m), "samples" => parse(Int, k))
        println(rpad(n, 48), BenchmarkTools.prettytime(bm[n]["median_ns"]), "  allocs=", a)
    end
    close(w)
    rec = JSON.json(Dict("machine" => machine, "benchmarks" => bm), 2)
    out === nothing || write(out, rec)
    save && (write(BASELINE, rec); println("baseline written to ", BASELINE))
    return 0
end

"""Baseline from several `--out` files: per benchmark, the median of the medians, the
smallest allocation count and the median of the allocated bytes."""
function merge_baseline(files)
    runs = [JSON.parsefile(f) for f in files]
    names = keys(runs[1]["benchmarks"])
    all(r -> keys(r["benchmarks"]) == names && r["machine"] == runs[1]["machine"], runs) ||
        error("compare.jl: the runs differ in benchmarks or machine; merge only like runs.")
    pick(n, k) = [r["benchmarks"][n][k] for r in runs]
    bm = Dict(n => Dict("median_ns" => median(pick(n, "median_ns")), "min_ns" => minimum(pick(n, "min_ns")),
                        "allocs" => minimum(pick(n, "allocs")), "memory_bytes" => median(pick(n, "memory_bytes")),
                        "run_spread_pct" => round(100 * (maximum(pick(n, "median_ns")) - minimum(pick(n, "median_ns"))) /
                                                  median(pick(n, "median_ns")); digits = 1))
              for n in names)
    rec = Dict("machine" => runs[1]["machine"], "benchmarks" => bm,
               "recorded_as" => "per-benchmark median over $(length(runs)) separate julia processes")
    write(BASELINE, JSON.json(rec, 2))
    println("baseline written to ", BASELINE, " from ", length(runs), " runs")
    return 0
end

"""The judge: the base tree's gate.toml (this tree's, loudly, only if the base predates it), and
the `removed` list of this tree's."""
function gate_config(base, here)
    f = joinpath(base, "benchmark", "gate.toml")
    if !isfile(f)
        println("!!!! the base has no benchmark/gate.toml (it predates the paired gate): this gate uses ",
                "THIS tree's configuration !!!!")
        f = joinpath(here, "benchmark", "gate.toml")
    end
    c = TOML.parsefile(f)
    mine = joinpath(here, "benchmark", "gate.toml")
    removed = isfile(mine) ? String.(get(TOML.parsefile(mine), "removed", String[])) : String[]
    return (; tol = Float64(c["time_tolerance"]), reruns = Int(c["confirm_reruns"]), rounds = Int(c["rounds"]),
            seconds = Float64(c["seconds_per_run"]), jitter = Dict{String, Int}(c["alloc_jitter"]), removed, file = f)
end

"""Shared dependencies whose versions differ between the two benchmark environments (Asap
aside), from their Manifests: the base's is pinned to this tree's, so any left is Asap's own."""
function dependency_diff(base, here)
    versions(t) = (f = joinpath(t, "benchmark", "Manifest.toml");
                   isfile(f) ? Dict(k => get(v[1], "version", "path " * get(v[1], "path", "?"))
                                    for (k, v) in TOML.parsefile(f)["deps"]) : nothing)
    b, h = versions(base), versions(here)
    (b === nothing || h === nothing) && return ["no Manifest.toml on one side: dependency versions not compared"]
    return ["$k $(b[k]) (base) vs $(h[k]) (this)" for k in sort(collect(intersect(keys(b), keys(h))))
            if k != "Asap" && b[k] != h[k]]
end

function main(args)
    opt(key, default) = (i = findfirst(startswith("--$key="), args); i === nothing ? default : split(args[i], "="; limit = 2)[2])
    !isempty(args) && args[1] == "--merge-baseline" && return merge_baseline(args[2:end])
    ("--save-baseline" in args || opt("out", nothing) !== nothing) &&
        return record(opt("out", nothing), "--save-baseline" in args)
    base = opt("base", nothing)
    base === nothing && error("compare.jl: give the base Asap tree (--base=<path>), or record (--save-baseline, --out=, --merge-baseline)")
    here = dirname(@__DIR__)
    cfg = gate_config(base, here)
    rounds = parse(Int, opt("rounds", string(cfg.rounds)))
    println("base ", abspath(base), "\nthis ", here, "\nconfiguration ", cfg.file, ": tolerance ",
            round(100cfg.tol; digits = 1), " %, ", cfg.reruns, " re-runs, ", rounds, " rounds, ", cfg.seconds,
            " s per benchmark, side and round; CPU ", Sys.cpu_info()[1].model, ", Julia ", VERSION)
    foreach(d -> println("dependency versions differ between the sides: ", d), dependency_diff(base, here))
    workers = (start_worker(base), start_worker(here))
    names = [Set(ask(w, nothing)[2:end]) for w in workers]
    # The base's list is gated. The same evals on both sides, tuned on this tree.
    failures, notgated, common = String[], String[], String[]
    for n in sort(collect(names[1]))
        if n ∉ names[2]
            n in cfg.removed ? push!(notgated, "$n: removed by this tree (gate.toml `removed`)") :
                push!(failures, "$n: in the base, missing in this tree (name it in gate.toml `removed` to remove it)")
            continue
        end
        r = ask(workers[2], "tune\t$n")
        if r[1] == "err"
            n in cfg.removed ? push!(notgated, "$n: throws in this tree, named in gate.toml `removed`") :
                push!(failures, "$n: throws: $(r[2])")
            continue
        end
        r = ask(workers[1], "evals\t$n\t$(r[2])")
        r[1] == "err" && (push!(notgated, "$n: throws on the base: $(r[2])"); continue)
        push!(common, n)
    end
    foreach(n -> push!(notgated, "$n: new in this tree"), sort(collect(setdiff(names[2], names[1]))))
    best = measure(workers, common, rounds, cfg.seconds; progress = true)

    println()
    println(rpad("benchmark", 48), lpad("base", 12), lpad("this", 12), lpad("ratio", 8),
            lpad("allocs base→this", 22), lpad("bytes ratio", 13))
    for n in common
        (tb, ab, mb), (tc, ac, mc) = best[n]
        ratio = tc / tb
        println(rpad(n, 48), lpad(BenchmarkTools.prettytime(tb), 12), lpad(BenchmarkTools.prettytime(tc), 12),
                lpad(string(round(ratio; digits = 3)), 8), lpad("$ab→$ac", 22),
                lpad(string(round(mc / max(mb, 1); digits = 3)), 13))
        if ratio > 1 + cfg.tol
            ratios = [ratio]
            for _ in 1:cfg.reruns
                (tb2, _, _), (tc2, _, _) = measure(workers, [n], rounds, cfg.seconds)[n]
                push!(ratios, tc2 / tb2)
                last(ratios) <= 1 + cfg.tol && break
            end
            println("    re-runs: ", join(round.(ratios; digits = 3), ", "))
            all(>(1 + cfg.tol), ratios) &&
                push!(failures, "$n: minimum time above base by " *
                                join(string.(round.(100 .* (ratios .- 1); digits = 1)), " %, ") *
                                " % on $(length(ratios)) paired runs (tolerance $(round(100cfg.tol; digits = 1)) %)")
        end
        ac > ab + get(cfg.jitter, n, 0) && push!(failures, "$n: allocations grew $ab → $ac")
    end
    foreach(close, workers)
    isempty(notgated) || println("\n", length(notgated), " benchmarks not gated: ", join(first.(split.(notgated, ": ")), "; "))
    foreach(n -> println("not gated: ", n), notgated)
    if isempty(failures)
        println("\nspeed gate passed (", length(common), " benchmarks, ", rounds, " rounds)")
        return 0
    end
    println("\nspeed gate FAILED:")
    foreach(f -> println("  ", f), failures)
    return 1
end

WORKER ? serve(SUITE) : exit(main(ARGS))
