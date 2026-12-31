# =============================================================================
# The one analysis-failure exception (Register A-13)
# =============================================================================
#
# Bad input throws `ArgumentError` (or `DimensionMismatch` on sizes). An analysis that
# cannot produce a valid result throws `AsapAnalysisError` with a `kind`, which
# MenegrothAnalysis maps to a `CoreError` kind.

"""The kinds of [`AsapAnalysisError`](@ref)."""
const ANALYSIS_ERROR_KINDS = (:mechanism, :indefinite, :equilibrium, :nonconvergence, :zone_shape, :recovery)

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
  `critical_load_factor` (0067 R-2): `data` is `(reason, bracket, steps)`, `bracket` the
  load-factor interval `(a, b)` concerned or `nothing`, `steps` the steps taken (0 for a
  check that failed at once). `reason`: `:not_isolated` (a root's bracket did not narrow to
  the relative width in `steps` steps); `:member_count_falls` (a member's own count falls on
  the bracket); `:member_roots` (more member roots than the count rises by);
  `:singular_count_point` (K(λ) singular at a count point, `bracket = (λ, λ)`); `:krylov`
  (the Krylov solve for a root's vectors did not converge, `steps` its operator products);
  `:multiplicity` (a root's vectors not certified at its multiplicity); `:inertia` (SPRAL
  SSIDS failed in the analysis, factor or solve of K(λ) or the bordered B(λ): a nonzero
  flag, or a factor of rank below n). [`buckling_tangent`](@ref) raises the same shape when
  SSIDS fails on B(λ) at a root (its border vector). A frame solve's pencil stage (the
  starting estimates) fails with the pencil's shape below. From the certified
  sparse eigen solve of [`modal_analysis`](@ref) and the buckling pencil (0066 §2.2):
  `data` is `(reason, found, counted, bound)`, `found` the pairs that pass the checks,
  `counted` the inertia count (−1 when none was taken), `bound` the λ (ω² for modes) it was
  taken at or that the failure concerns (`NaN` when none). `reason`: `:krylov` (Krylov–Schur
  did not converge, or its QR iteration failed on an exact cluster); `:unresolved` (fewer
  pairs than asked after the restarts, and an inertia count proves the rest lie past the
  solve's resolution, 1/(16ε) above λ₁); `:cluster` (no start vector extends the basis to
  close a cluster); `:count_below`, `:count_above` (the count disagrees with the pairs found,
  `:count_above` once the restarts are used up); `:backward_error`, `:orthonormality` (a pair fails its check);
  `:nonpositive` (a computed ω² ≤ 0 after a positive definite factor); `:inertia` (SPRAL
  SSIDS failed on the count's matrix: a nonzero flag, or a factor of rank below n).
- `:zone_shape`: [`move_zones!`](@ref) step 2: a moved zone has a triangle inverted or with
  an interior angle under `min_angle`, so the zone must be rebuilt (A-1087). Every zone is
  checked and every node is put back (bitwise) before the throw. `data` is `(zones, worst,
  min_angle)`: the ids (`Symbol`, `ZoneMap.id`) of the failing zones in the order of
  `moves`, for each the positions (m) its worst triangle's nodes would have taken, and
  `min_angle` (rad). `message` holds one line per failing zone. From
  `remesh_region` (a new triangle fails `shell_shape_ok(tri, min_angle)`): the same shape,
  with `zones` empty (`remesh_region` takes no zone id) and `worst` its worst triangle. A mesh-quality refusal, not
  bad input: the input is valid, and the remedy is a remesh, not a corrected call.

- `:recovery`: the near-rigid recovery of proposal 0107 (A-1083, A-1086) refuses: a cluster
  whose 256-bit re-solve exceeds the work backstop (`reason` `:work`; `:pivot` is a defect),
  or second-order analysis with a solved cluster (`:pdelta`, `:geometric`). `data` is
  `(reason, members, β, e, floor, work)` (`work` is `NaN` for the guards).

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
