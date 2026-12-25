# Smoke tier of the invariance suite (proposal 0104 §2.6): a fixed set of seeds covering every
# regime, run on each change; about 30 s after compilation on one core.
#
#   julia --project=test/invariance test/invariance/smoke.jl
#
# Every check of every case must pass, except the (seed, check) pairs known_open.toml lists,
# which are @test_broken: they fail while the defect is open and turn into an "Unexpected
# Pass" error once it is fixed (then delete the row).

include(joinpath(@__DIR__, "suite.jl"))
using Test

# The fastest case of each regime that passed every check in the calibration set (day
# 2026-12-25, `1_000_003 * 20261225 + i`); no degenerate or extreme case passed cleanly
# there, so those two regimes enter through an allow-listed refusal. Seed 3 carries finding
# F1 (known_open.toml) as @test_broken.
const DAY = 1_000_003 * 20261225
const SMOKE_SEEDS = Int64[DAY + 426, DAY + 423, DAY + 290,     # plain
                          DAY + 329,                           # tension
                          DAY + 442,                           # near_pole
                          DAY + 325, DAY + 289,                # cancellation
                          DAY + 135,                           # near_singular
                          DAY + 404,                           # degenerate (allow-listed refusal)
                          DAY + 174,                           # extreme (allow-listed refusal)
                          3]                                   # F1

const KNOWN = [(sd, c) for row in TOML.parsefile(joinpath(@__DIR__, "known_open.toml"))["open"]
                       for sd in row["seeds"] for c in row["checks"]]

@testset "0104 invariance smoke (suite $SUITE_VERSION)" begin
    for seed in SMOKE_SEEDS
        out, info = run_case(seed)
        @testset "seed $seed ($(info.regime), $(info.status))" begin
            @test !isempty(out)
            for o in out
                key = o.check * "/" * o.quantity
                if (seed, key) in KNOWN
                    @test_broken o.pass
                else
                    o.pass || @error "seed $seed $key: ratio $(o.ratio), κ $(o.κ)" o.note
                    @test o.pass
                end
            end
        end
    end
end
