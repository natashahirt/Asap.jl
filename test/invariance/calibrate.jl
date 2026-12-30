# Calibrate τ_c (proposal 0104 §2.3) from results files of clean main written by run_seeds.jl:
# τ = 20 × p99 of the ratios of each (check, quantity), floored at 1 (a check whose ratios
# are all 0 is exact; a floor of one ε-unit keeps it from failing on the first rounding).
# Bitwise checks (T4, T5 statics and modal) and certificate counts are exact and not
# calibrated. A case with a failed exact check (a count, a refusal, a bitwise T4/T5 check)
# is a finding, not rounding: it is left out of the calibration and listed in
# tolerances.toml. A failed ratio check, the shadow's included, is not: it is judged by the
# τ being fitted, so excluding it would truncate the fitted tail (suite 4: 453 cases left
# out under suite 3's τ, then 42 shadow/P false alarms above the truncated τ; suite 5,
# approved by the Asap coordinator 30 Dec 2026). Writes tolerances.toml with the SHA, date
# and seed count.
#
#   julia --project=test/invariance test/invariance/calibrate.jl OUT1.toml [OUT2.toml …]

using TOML, Dates

const EXACT = r"^(T4|T5)/(ut|ur|Rf|Rm|ef_force|ef_moment|modal_ω)$|_count$|refused|allow_listed"

function main(files)
    ratios = Dict{String, Vector{Float64}}()
    shas = Set{String}(); nseeds = 0; excluded = Int64[]
    for f in files
        r = TOML.parsefile(f)
        push!(shas, r["asap_sha"])
        for c in r["case"]
            haskey(c, "ratios") || continue
            if any(q -> !q["pass"] && occursin(EXACT, q["check"] * "/" * q["quantity"]), c["ratios"])
                push!(excluded, c["seed"]); continue
            end
            nseeds += 1
            for q in c["ratios"]
                key = q["check"] * "/" * q["quantity"]
                occursin(EXACT, key) && continue
                isfinite(q["ratio"]) || continue
                push!(get!(ratios, key, Float64[]), q["ratio"])
            end
        end
    end
    length(shas) == 1 || error("calibrate: results from several SHAs $(collect(shas))")
    tau = Dict{String, Any}(); stats = Dict{String, Any}()
    for (k, v) in sort(collect(ratios))
        sort!(v)
        p99 = v[clamp(ceil(Int, 0.99 * length(v)), 1, length(v))]
        tau[k] = max(1.0, 20 * p99)
        stats[k] = Dict("n" => length(v), "p50" => v[cld(length(v), 2)], "p99" => p99, "max" => v[end])
    end
    out = Dict("calibration" => Dict("asap_sha" => only(shas), "date" => string(today()), "seeds" => nseeds,
                                     "excluded_findings" => sort(excluded),
                                     "rule" => "tau = max(1, 20 * p99) of the ratios on clean main"),
               "tau" => tau, "stats" => stats)
    open(io -> TOML.print(io, out), joinpath(@__DIR__, "tolerances.toml"), "w")
    for (k, s) in sort(collect(stats); by = first)
        println(rpad(k, 32), " n=", lpad(s["n"], 5), "  p50=", round(s["p50"]; sigdigits = 3),
                "  p99=", round(s["p99"]; sigdigits = 3), "  max=", round(s["max"]; sigdigits = 3), "  τ=", round(tau[k]; sigdigits = 3))
    end
end

main(ARGS)
