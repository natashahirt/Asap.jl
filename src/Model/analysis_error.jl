# =============================================================================
# The one analysis-failure exception (Register A-13)
# =============================================================================
#
# Bad input throws `ArgumentError` (or `DimensionMismatch` on sizes). An analysis that
# cannot produce a valid result throws `AsapAnalysisError` with a `kind`, which
# MenegrothAnalysis maps to a `CoreError` kind.

"""The kinds of [`AsapAnalysisError`](@ref)."""
const ANALYSIS_ERROR_KINDS = (:mechanism, :indefinite, :equilibrium, :nonconvergence)

"""
    AsapAnalysisError(kind, message, data)

An analysis failure (Register A-13). `kind` is one of [`ANALYSIS_ERROR_KINDS`](@ref):

- `:mechanism`: the stiffness of a factor without a geometric stiffness is singular to
  the pivot tolerance [`PIVOT_RTOL`](@ref) (`factor_stiffness`, `refactor!`). `data` is
  `(dofs, nodes, local_dofs)`: the global DOFs whose pivots fail, the node index in
  `model.nodes` of each and its DOF there (1–6: ux, uy, uz, rx, ry, rz).
- `:indefinite`: that stiffness is not positive semidefinite (a negative stiffness, so
  not a mechanism); or, for a factor with a geometric stiffness, `S + K_G` is not
  positive definite to `PIVOT_RTOL` (the loads are at or above an elastic critical load,
  Register A-80b); or, in [`solve_buckling!`](@ref)'s pencil, the stiffness on the free
  DOFs is not positive definite (0067 R-9). `data` is `(;)`.
- `:equilibrium`: [`check_equilibrium`](@ref) found reactions and loads out of balance.
  `data` is `(balance, model_type, about, force_residual, moment_residual, force_scale,
  moment_scale, rtol)` (`balance` `:global`; m, N, N·m).
- `:nonconvergence`: an iterative analysis stopped without converging. From
  [`solve_pdelta!`](@ref) (the iterate diverged, or `max_iter` iterations passed without the
  relative change falling below `tol`): `data` is `(reason, iterations, rel_change,
  max_iter, tol)`, `reason` `:diverged` or `:max_iter`, `rel_change` the last ‖Δu‖/‖u‖; the
  model is left in the first-order state the call started from (`_reactions_from =
  :linear`). From the exact frame buckling search of [`solve_buckling!`](@ref) and
  `critical_load_factor` (0067 R-2): `data` is `(reason, bracket, steps)`, `reason`
  `:not_isolated` (a root's bracket `(a, b)` did not narrow to the relative width in
  `steps` steps) or `:no_bracket` (no load factor with the requested number of roots below
  it was found in `steps` doublings; `bracket` is `nothing`).

`message` is the full explanation shown by `showerror`.
"""
struct AsapAnalysisError <: Exception
    kind::Symbol
    message::String
    data::NamedTuple
    function AsapAnalysisError(kind::Symbol, message::String, data::NamedTuple)
        kind in ANALYSIS_ERROR_KINDS || throw(ArgumentError(
            "AsapAnalysisError: unknown kind :$kind; the kinds are $(ANALYSIS_ERROR_KINDS)."))
        return new(kind, message, data)
    end
end

Base.showerror(io::IO, e::AsapAnalysisError) =
    print(io, "AsapAnalysisError (:", e.kind, "): ", e.message)
