# Speed gate: run the suite and compare with benchmark/baseline.json.
#
#   julia -t 1 --project=benchmark benchmark/compare.jl                  # gate (exit 1 on a regression)
#   julia -t 1 --project=benchmark benchmark/compare.jl --save-baseline  # record a new baseline
#   ... --out=run.json                                                   # also write this run's numbers
#   julia --project=benchmark benchmark/compare.jl --merge-baseline run*.json
#       # baseline = per-benchmark median over runs from separate processes (recommended)
#
# Fails, naming each benchmark, when its median time stays more than TIME_TOLERANCE
# above the baseline through CONFIRM_RERUNS re-runs, or its allocation count grew
# beyond its measured jitter (ALLOC_JITTER; 0 unless listed). Allocated bytes are
# printed, not gated. See README.md for the noise measurements behind these numbers.

include(joinpath(@__DIR__, "benchmarks.jl"))
using JSON

const TIME_TOLERANCE = 0.15   # README.md, "Noise and the threshold"
const CONFIRM_RERUNS = 2      # a time failure must repeat on every re-run
# Allocation counts that vary between identical runs (README.md): the largest
# run-to-run range seen, which growth must exceed to fail.
const ALLOC_JITTER = Dict("derivatives/displacement_tangent(10)" => 6,
                          "modal/modal_tangent(1:3, 5)" => 8,
                          "mesh/Shell(U-8 floor)" => 3,                          # 1522245–1522248 on identical code (B2 merge, 15 Dec 2026)
                          "mesh/Shell(U-8 floor, strips + region sizes)" => 4,   # 1674101–1674105 on identical code
                          "nonlinear/buckling_tangent(1, 5)" => 4,
                          "nonlinear/pdelta_tangent(5)" => 2,
                          "eigen/critical_load_factor(8k)" => 3,         # 504661–504664 over 5 processes (0066 T12); 1466005 with 2b and the SSIDS scaling
                          "eigen/solve_buckling!(σ, 6, 49k)" => 45)      # 377781–377826 over 5 processes
const BASELINE = joinpath(@__DIR__, "baseline.json")

function machine_info()
    return Dict("julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model,
                "os" => string(Sys.KERNEL), "arch" => string(Sys.ARCH),
                "julia_threads" => Threads.nthreads(), "blas_threads" => BLAS.get_num_threads(),
                "asap" => string(pkgversion(Asap)))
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

function main(args)
    if !isempty(args) && args[1] == "--merge-baseline"
        return merge_baseline(args[2:end])
    end
    save = "--save-baseline" in args
    outarg = findfirst(a -> startswith(a, "--out="), args)
    Threads.nthreads() == 1 || error("compare.jl: run with `julia -t 1`; allocation counts " *
                                     "depend on the thread count (got $(Threads.nthreads())).")
    results = run_suite(; verbose = true)
    rec = Dict("machine" => machine_info(),
               "benchmarks" => Dict(k => Dict(pairs(v)) for (k, v) in results))
    outarg === nothing || write(split(args[outarg], "="; limit = 2)[2], JSON.json(rec, 2))
    if save
        write(BASELINE, JSON.json(rec, 2))
        println("baseline written to ", BASELINE)
        return 0
    end

    base = JSON.parsefile(BASELINE)
    bm, here = base["machine"], machine_info()
    for key in ("julia", "cpu", "julia_threads")
        string(bm[key]) == string(here[key]) || error(
            "compare.jl: baseline $key is $(bm[key]), this run has $(here[key]). The baseline is " *
            "machine- and version-specific: record one with --save-baseline on the main " *
            "branch on this machine, then compare the branch against it.")
    end

    failures = String[]
    names = sort(collect(union(keys(results), keys(base["benchmarks"]))))
    println()
    println(rpad("benchmark", 42), lpad("base", 12), lpad("now", 12), lpad("ratio", 8),
            lpad("allocs base→now", 22), lpad("bytes ratio", 13))
    for name in names
        haskey(results, name) || (push!(failures, "$name: in the baseline but not in the suite"); continue)
        haskey(base["benchmarks"], name) || (push!(failures, "$name: not in the baseline (re-record it)"); continue)
        b, r = base["benchmarks"][name], results[name]
        ratio = r.median_ns / b["median_ns"]
        println(rpad(name, 42), lpad(BenchmarkTools.prettytime(b["median_ns"]), 12),
                lpad(BenchmarkTools.prettytime(r.median_ns), 12), lpad(string(round(ratio; digits = 3)), 8),
                lpad("$(b["allocs"])→$(r.allocs)", 22),
                lpad(string(round(r.memory_bytes / b["memory_bytes"]; digits = 3)), 13))
        if ratio > 1 + TIME_TOLERANCE
            ratios = [ratio]
            bench = BenchmarkTools.leaves(SUITE)[findfirst(p -> join(first(p), "/") == name,
                                                           BenchmarkTools.leaves(SUITE))][2]
            for _ in 1:CONFIRM_RERUNS
                push!(ratios, time(median(run(bench))) / b["median_ns"])
                last(ratios) <= 1 + TIME_TOLERANCE && break
            end
            println("    re-runs: ", join(round.(ratios; digits = 3), ", "))
            all(>(1 + TIME_TOLERANCE), ratios) &&
                push!(failures, "$name: median time above baseline by " *
                                join(string.(round.(100 .* (ratios .- 1); digits = 1)), " %, ") *
                                " % on $(length(ratios)) runs (tolerance $(round(Int, 100TIME_TOLERANCE)) %)")
        end
        r.allocs > b["allocs"] + get(ALLOC_JITTER, name, 0) &&
            push!(failures, "$name: allocations grew $(b["allocs"]) → $(r.allocs)")
    end
    if isempty(failures)
        println("\nspeed gate passed (", length(names), " benchmarks)")
        return 0
    end
    println("\nspeed gate FAILED:")
    foreach(f -> println("  ", f), failures)
    return 1
end

exit(main(ARGS))
