# Summary of a false-alarm or nightly run (0104 P6, A2.2): cases by status and every failing
# (seed, check), split into oracle-confirmed findings and candidate false alarms.
#
#   julia --project=test/invariance test/invariance/summarize.jl OUT1.toml [OUT2.toml …]
#
# A failure is oracle-confirmed when the shadow or an exact check (a count, a refusal) fails,
# or a buckling factor misses Asap's stated root tolerance (calibrate.jl's exclusion rule);
# a case with one is a finding. Any other failure in a case without one is a candidate false
# alarm: a suite defect until triage shows otherwise. known_open.toml rows are named by seed.

using TOML

const EXACT = r"^(T4|T5)/(ut|ur|Rf|Rm|ef_force|ef_moment|modal_ω)$|_count$|refused|allow_listed"
confirmed(fl) = fl["check"] == "shadow" || fl["quantity"] == "buckling_λ" ||
                occursin(EXACT, fl["check"] * "/" * fl["quantity"])

function main(files)
    known = Dict(sd => row["id"] for row in TOML.parsefile(joinpath(@__DIR__, "known_open.toml"))["open"]
                 for sd in row["seeds"])
    status = Dict{String, Int}(); fails = Dict{Int64, Vector{Any}}(); regime = Dict{Int64, String}()
    shas = Set{String}(); ncase = 0
    for f in files
        r = TOML.parsefile(f); push!(shas, r["asap_sha"])
        for c in r["case"]
            ncase += 1
            s = startswith(c["status"], "harness error") ? "harness error" : c["status"]
            status[s] = get(status, s, 0) + 1
            regime[c["seed"]] = get(c, "regime", "?")
        end
        for fl in r["failure"]
            push!(get!(fails, fl["seed"], Any[]), fl)
        end
    end
    println("Asap ", join(shas, ", "), ": ", ncase, " cases")
    for (s, n) in sort(collect(status); by = last, rev = true)
        println("  ", rpad(s, 36), n)
    end
    findings = [sd for (sd, v) in fails if any(confirmed, v)]
    alarms = [sd for (sd, v) in fails if !any(confirmed, v)]
    println("\ncases with an oracle-confirmed failure (findings): ", length(findings))
    byclass = Dict{String, Int}()
    for sd in findings, fl in fails[sd]
        confirmed(fl) || continue
        k = fl["check"] * "/" * fl["quantity"] * " (" * fl["regime"] * ")"
        byclass[k] = get(byclass, k, 0) + 1
    end
    for (k, n) in sort(collect(byclass); by = last, rev = true)
        println("  ", rpad(k, 52), n)
    end
    println("\ncandidate false alarms (no oracle-confirmed failure in the case): ", length(alarms))
    for sd in sort(alarms), fl in fails[sd]
        println("  ", sd, " ", regime[sd], "  ", fl["check"], "/", fl["quantity"], "  ratio ",
                round(fl["ratio"]; sigdigits = 3), "  ", fl["note"], haskey(known, sd) ? "  [" * known[sd] * "]" : "")
    end
    harness = get(status, "harness error", 0)
    println("\nfalse alarms: ", length(alarms), " (bar 0, 0104 P6); harness errors: ", harness)
end

main(ARGS)
