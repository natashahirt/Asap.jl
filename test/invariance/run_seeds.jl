# Run the suite on a seed range and write a results TOML (proposal 0104 §2.6).
#
#   julia --project=test/invariance test/invariance/run_seeds.jl FIRST LAST OUT.toml [--no-t9] [--fixtures DIR]
#
# Every outcome's ratio is kept (calibrate.jl reads them); failures are listed with their
# signature, and with --fixtures a standalone fixture (model as plain numbers, repro script,
# provenance) is written for each failing case, at most 3 per signature and 20 in all.

include(joinpath(@__DIR__, "suite.jl"))
using Dates, LinearAlgebra

function provenance()
    sha = try
        readchomp(`git -C $(joinpath(@__DIR__, "..", "..")) rev-parse HEAD`)
    catch
        "unknown"
    end
    return Dict("asap_sha" => sha, "suite_version" => SUITE_VERSION, "julia" => string(VERSION),
                "blas" => string(BLAS.get_config()), "threads" => Threads.nthreads(),
                "blas_threads" => BLAS.get_num_threads(), "cpu" => Sys.cpu_info()[1].model,
                "node" => gethostname(), "date" => string(today()))
end

"""Signature (0104 §2.6): check, quantity, regime and a hash of the model's structure (node
count, member connectivity, fixities), so repeats of one defect group together."""
function signature(o::Outcome, s)
    h = s === nothing ? UInt(0) : hash((length(s.X), [(m.i, m.j) for m in s.members], s.free, s.dim))
    return "$(o.check)/$(o.quantity)/$(o.regime)/" * string(h % 0xffff; base = 16, pad = 4)
end

"""A standalone fixture: model.jl (the Spec as numbers), repro.jl, meta.toml."""
function write_fixture(dir, seed, o::Outcome, s, prov)
    mkpath(dir)
    open(joinpath(dir, "model.jl"), "w") do io
        println(io, "# Spec of seed $seed (generators.jl), plain SI numbers")
        println(io, "spec = Spec(", repr(s.X), ",\n  ", repr(s.free), ",\n  ", repr(s.members), ",\n  ",
                repr(s.springs), ",\n  ", repr(s.forces), ",\n  ", repr(s.moments), ",\n  :", s.regime, ", ", s.dim, ")")
    end
    open(joinpath(dir, "repro.jl"), "w") do io
        println(io, "# Rerun the case of seed $seed: julia --project=test/invariance repro.jl")
        println(io, "include(joinpath(\"", @__DIR__, "\", \"suite.jl\"))")
        println(io, "include(joinpath(@__DIR__, \"model.jl\"))")
        println(io, "out, info = run_case($seed)")
        println(io, "foreach(println, filter(o -> !o.pass, out))")
    end
    open(joinpath(dir, "meta.toml"), "w") do io
        TOML.print(io, merge(prov, Dict("seed" => seed, "check" => o.check, "quantity" => o.quantity,
                                        "ratio" => o.ratio, "note" => o.note)))
    end
end

function main(args)
    first, last, outfile = parse(Int64, args[1]), parse(Int64, args[2]), args[3]
    t9 = !("--no-t9" in args)
    fixdir = (i = findfirst(==("--fixtures"), args)) === nothing ? nothing : args[i+1]
    BLAS.set_num_threads(1)
    prov = provenance()
    cases = Dict{String, Any}[]
    fails = Dict{String, Any}[]
    persig = Dict{String, Int}(); nfix = 0
    t0 = time()
    for seed in first:last
        tc = time()
        out, info = try
            run_case(seed; t9)
        catch err
            push!(cases, Dict("seed" => seed, "status" => "harness error: " * sprint(showerror, err)[1:min(end, 300)]))
            continue
        end
        push!(cases, Dict("seed" => seed, "status" => info.status, "regime" => string(info.regime),
                          "kappa" => info.κ, "kappa_omega" => info.κω, "nfree" => info.nfree,
                          "seconds" => round(time() - tc; digits = 2),
                          "ratios" => [Dict("check" => o.check, "quantity" => o.quantity, "ratio" => o.ratio,
                                            "kappa" => o.κ, "pass" => o.pass) for o in out if o.quantity != "out_of_domain"],
                          "out_of_domain" => [o.check * ": " * o.note for o in out if o.quantity == "out_of_domain"]))
        for o in out
            o.pass && continue
            s = generate_stable(seed)[1]
            sig = signature(o, s)
            push!(fails, Dict("check" => o.check, "quantity" => o.quantity, "regime" => string(o.regime),
                              "seed" => seed, "ratio" => o.ratio, "kappa" => o.κ, "signature" => sig, "note" => o.note))
            if fixdir !== nothing && s !== nothing && get(persig, sig, 0) < 3 && nfix < 20
                persig[sig] = get(persig, sig, 0) + 1; nfix += 1
                write_fixture(joinpath(fixdir, "$(seed)_$(o.check)_$(o.quantity)"), seed, o, s, prov)
            end
        end
    end
    nh = count(c -> startswith(c["status"], "harness error"), cases)
    res = merge(prov, Dict("first" => first, "last" => last, "seconds" => round(time() - t0; digits = 1),
                           "summary" => Dict("cases" => length(cases), "failures" => length(fails),
                                             "harness_errors" => nh),
                           "failure" => fails, "case" => cases))
    open(io -> TOML.print(io, res), outfile, "w")
    println("cases $(length(cases)), failures $(length(fails)), harness errors $nh, $(round(time() - t0; digits = 1)) s")
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
