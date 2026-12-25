# Calibrated tolerances τ_c (proposal 0104 §2.3): τ = 20 × p99 of the passing ratios
# ‖x − y‖ / (κ_c ε max(‖x‖, ‖y‖, s)) on clean main, per (check, quantity). Stored in
# tolerances.toml with the calibration SHA, date and seed count; written only by
# calibrate.jl. Recalibrating needs a reason in the commit (build-practices rule 17).

using TOML, LinearAlgebra

const TOL_FILE = joinpath(@__DIR__, "tolerances.toml")
const ABS_FILE = joinpath(@__DIR__, "absolute_tolerances.toml")

"""Before calibration every check uses this provisional τ (README)."""
const PROVISIONAL_TAU = 1.0e4

const _TAUS = Ref{Dict{String, Any}}()
function _taus()
    isassigned(_TAUS) || (_TAUS[] = isfile(TOL_FILE) ? TOML.parsefile(TOL_FILE) : Dict{String, Any}())
    return _TAUS[]
end

"""τ_c of (check, quantity): the calibrated value, else `PROVISIONAL_TAU`."""
function tau(check::AbstractString, quantity::AbstractString)
    t = get(get(_taus(), "tau", Dict{String, Any}()), "$check/$quantity", nothing)
    return t === nothing ? PROVISIONAL_TAU : Float64(t)
end

const _ABS = Ref{Vector{Any}}()

"""The conditions an allow-list row may name, evaluated on the shadow (never on Asap)."""
function _abs_condition(name::AbstractString, s)
    name == "never" && return false
    if name == "scaled_min_eig_lt_1e-10"
        return scaled_min_eig(s) < 1e-10
    elseif name == "min_omega2_le_1e-10"
        sm = shadow_model(s, Float64)
        K = shadow_K(sm, zeros(length(sm.ends)))[sm.free, sm.free]
        M = shadow_M(sm, true)[sm.free, sm.free]
        lumped = shadow_M(sm, false)[sm.free, sm.free]
        w = min(eigmin(Symmetric(K), Symmetric(M)), eigmin(Symmetric(K), Symmetric(lumped)))
        return w <= 1e-10 * (1 + 1e-6)
    end
    error("absolute_tolerances.toml: unknown condition $name")
end
LinearAlgebra.eigmin(A::Symmetric, B::Symmetric) = minimum(eigvals(A, B))

"""
    allow_listed(msg, s) -> Union{Nothing, String}

The allow-listed threshold whose pattern the error message matches and whose documented
condition holds for the Spec `s` (checked on the shadow), or `nothing`.
"""
function allow_listed(msg::AbstractString, s)
    isassigned(_ABS) || (_ABS[] = TOML.parsefile(ABS_FILE)["threshold"])
    for row in _ABS[]
        occursin(row["pattern"], msg) && _abs_condition(row["condition"], s) && return row["name"]
    end
    return nothing
end
