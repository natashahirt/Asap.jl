# Loads the invariance suite (proposal 0104). Run from this directory's environment:
#   julia --project=test/invariance test/invariance/smoke.jl
"""Bumped whenever a check, a generator or a transformation changes (results provenance)."""
const SUITE_VERSION = "1"
include(joinpath(@__DIR__, "generators.jl"))
include(joinpath(@__DIR__, "shadow.jl"))
include(joinpath(@__DIR__, "transformations.jl"))
include(joinpath(@__DIR__, "tolerances.jl"))
include(joinpath(@__DIR__, "harness.jl"))
