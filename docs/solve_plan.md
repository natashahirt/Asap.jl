# A-8 / A-9: one solve path, an explicit factor, and a recovery map

Status: design note, draft 4 Dec 2026. Writing only; no `src/` change lands from it.
Register items A-8 (multi-case solve) and A-9 (non-mutating, batchable solve), with
A-19 (broken `load_envelopes`) absorbed. Spec: menegroth proposal 0010 §3; plan
`docs/plan_phase0_finish.md` §3. Section 3 below lists where this design differs from
0010 §3; those differences go back to menegroth before any piece lands.

**Where this sits in the frame.** Asap routine under framework §16.2 (the analysis
boundary). No slot code. MenegrothAnalysis calls it to build `DemandSet`s (0010 D77).

**User decisions this note follows (4 Dec 2026).**
1. Replace and consolidate. The model's hidden factor cache becomes a factor object the
   caller holds (symbolic reuse kept through `cholesky!(old, K; check = false)`). The
   `FrameModel`/`Model` multi-case solves and the rigid-link solve merge into one path.
   R is built from the existing per-element recovery code and absorbs `load_envelopes`.
2. Option (a): the mutating `solve!` stays as a thin writer over the pure solve, for
   legacy and the viewer, and is deleted with legacy (§5.2 gives the trigger).
3. A section headed "New mechanism" (§4).

All numbers inside are plain `Float64` SI (m, N, Pa, rad, N·m), as A-7 left them.

---

## 1. What exists today (integration/phase0 6247fbe)

| Concern | Where | Notes |
|---|---|---|
| Hidden factor cache | `_factorization`, `_factorization_stale`, `_factor_key` on all four model types (`frame_model.jl:31-35`, `mixed_model.jl:45-49`, `shell_model.jl:29-32`, `truss_model.jl:27-30`) | The rigid-link solve stores a factor of a *different* matrix (`Krr`) in the same slot (`factorization_cache.jl:139-147`), so the sensitivities need a size check (`sensitivity.jl:671-674`). |
| Caller-owned caches | `RigidLinkFactorCache` (`factorization_cache.jl:217`), `RigidLinkCondensationCache` (`:295`) | `Dict{UInt, CHOLMOD.Factor}` keyed by pattern + variant; SPD only. |
| Cholesky → LDLᵀ → LU ladder | 7 copies: `factorize!` (`factorization_cache.jl:14`), `_get_factorization` (`:64`), `_get_reduced_factorization!` (`:149`), `_cached_reduced_factor!` (`:238`), `_cached_internal_factor!` (`:320`), `_factor_internal_block` (`rigidlink.jl:476`), inline in `solve(model, cases, links)` (`rigidlink.jl:375-386`) | Plus generic `\` in P-Δ (`pdelta.jl:114, 193`) and floor condensation's own Cholesky-or-throw (`floor_condensation.jl:565`). |
| Linear static solve bodies | 9: `solve!` × 4 (`linear_static.jl:11, 40, 67, 96`), `_solve_static!` × 4, near-identical copies (`model_updates.jl:2, 26, 45, 69`, reached from `dispatch.jl:64`), rigid-link `solve!` (`rigidlink.jl:186`) | |
| Load-case solves | `solve(model, L)` × 3 (`load_case_solves.jl:11, 29, 141`), `solve(model, cases)` × 2 (`:48, :82`, identical bodies), `solve!(model, L)` × 3 (`:114, :127, :158`), `solve(model, cases, links; geometric_stiffness, exclude_shells, factor_cache)` (`rigidlink.jl:294`), `solve_condensed` (`rigidlink.jl:572`) | Return `Vector{Vector{Float64}}` of full-DOF vectors. `solve(model, cases)` already does one multi-RHS `fact \ F` (`load_case_solves.jl:63`). |
| Right-hand side | `populate_loads!` into `model.P`/`model.Pf` (`load_assembly.jl:185, 199, 213`); `create_F` × 3 for external sets (`load_vector_creation.jl:10, 30, 50`) | `create_F` throws on a beam-distributed `AreaLoad` (`load_assembly.jl:163-181`), so today's multi-case solves refuse them (register A-36 note). |
| Reactions | `reactions!` × 4 (`postprocessing.jl:20, 32, 43, 53`): `(S·u)[fixed] − P[fixed] (+ Pf[fixed])` | |
| Frame end forces | `post_process_elements!` × 3 (`postprocessing.jl:108, 125, 140`): `forces = R·(K·u_e + Q)`; trusses have no `Q` | `Q` is the element's fixed-end force vector, accumulated at load assembly (`load_assembly.jl:58-82`). |
| Sampled frame forces | `ElementInternalForces` × 2 near-identical kernels (`force_analysis/recovery.jl:40` reads `model.u`; `:89` reads `node.displacement`) | Start values from `R·K·u_e` masked by `etype2DOF` (`:50-62`), then the member-load field `accumulate_force!` (`load_contributions.jl:45, 111, 144, 179`). |
| Shell resultants | 3 kernels for one formula: `ShellInternalForces(::ShellTri3, u, ws)` (`shell_forces/recovery.jl:67`), `bending_moments` (`shell.jl:859`), `bending_moments!` (`shell.jl:931`) | Centroid values, pure functions of `u` (no load term). `CompositeShellTri3` path broken (A-20). |
| Envelopes | `load_envelopes` (`envelopes.jl:22-94`) | Calls `forces`, which Asap does not define (A-19). Mutates the model through `solve!` per load set. No callers in Asap or menegroth. |

## 2. Design

### 2.1 Objects and signatures

Two new types, one new file each. Everything else is existing code moved or merged.

**`StiffnessFactor`** (`src/Model/analysis/linear_solve.jl`, which replaces
`factorization_cache.jl`):

```julia
mutable struct StiffnessFactor
    factor::Union{SparseArrays.CHOLMOD.Factor{Float64}, SparseArrays.UMFPACK.UmfpackLU{Float64, Int}}
    kind::Symbol                  # :cholesky, :ldlt or :lu: the ladder rung that succeeded
    dofs::Vector{Int}             # solve DOFs = rows of U: free, minus tied slaves, minus held, ascending
    links::Vector{RigidLink}      # as given; G is rebuilt from them at every refactor (G depends on positions)
    G::Union{Nothing, SparseMatrixCSC{Float64, Int}}   # nDOFs × nDOFs master/slave map (rigidlink.jl:118); nothing when nothing is tied
    hold::Vector{Int}             # caller-held DOFs (exclude_shells' shell-only DOFs, condensation masters)
    exclude_shells::Bool
    has_geometric::Bool           # factored S + K_G (K_G is the caller's, passed again at refactor)
    nDOFs::Int
    pattern_key::UInt             # as _reduced_factor_pattern_key (factorization_cache.jl:125); 0 = not reusable
    generation::Int               # model._stiffness_generation it was factored from
    model_id::UInt                # objectid(model): refuses use with another model
end

factor_stiffness(model; links = RigidLink[], geometric_stiffness = nothing,
                 exclude_shells = false, hold = Int[]) -> StiffnessFactor
refactor!(f::StiffnessFactor, model; geometric_stiffness = nothing) -> f
```

`factor_stiffness` is today's rigid-link reduction generalised (`rigidlink.jl:316-350`,
including its check that `K_G` has no terms on a tied slave, `:338-348`):
`K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]`, with `G` the identity (and skipped)
when no DOF is tied. `hold` is the existing `held` set (`rigidlink.jl:336`) made a
keyword, so the condensation's internal block `K_II` is `factor_stiffness(model; links,
exclude_shells, hold = masters)` exactly (same DOFs in the same order as
`ipos`, `rigidlink.jl:530-531`). The name avoids `LinearAlgebra.factorize`, which Asap
calls (`rigidlink.jl:590`).

**Pure solve** (same file):

```julia
load_matrix(model, f::StiffnessFactor, basis::AbstractVector{<:AbstractVector{<:AbstractLoad}}) -> Matrix{Float64}   # length(f.dofs) × nb
solve(f::StiffnessFactor, F::AbstractMatrix{Float64}) -> Matrix{Float64}   # U = f.factor \ F, length(f.dofs) × nb
full_displacements(f::StiffnessFactor, U::AbstractMatrix{Float64}) -> Matrix{Float64}   # nDOFs × nb: pad to nDOFs, then G·u (today's ops, rigidlink.jl:395-401)
```

**`RecoveryMap`** (`src/Analysis/recovery_map.jl`):

```julia
struct RecoveryRow
    quantity::Symbol   # see §2.4
    target::Int        # node index (:u, :reaction), frame element index, or shell element index
    k::Int             # DOF 1–6 (:u, :reaction) or end-force entry 1–12 (:end_force); else 0
    ξ::Float64         # station on a frame element as a fraction of its length (as PointLoad.position); else 0.0
end

struct RecoveryMap
    rows::Vector{RecoveryRow}            # the caller's rows, in the caller's order
    R::SparseMatrixCSC{Float64, Int}     # nrows × length(f.dofs)
    C::Matrix{Float64}                   # nrows × nb: load-dependent term (§2.4)
    dofs::Vector{Int}                    # copy of f.dofs, checked at use
    generation::Int                      # model._stiffness_generation at build
end

recovery_map(model, f::StiffnessFactor, rows::AbstractVector{RecoveryRow}, basis) -> RecoveryMap
demands!(D::AbstractMatrix{Float64}, m::RecoveryMap, f::StiffnessFactor, U::AbstractMatrix{Float64}) -> D   # D = R·U + C
```

Element indices are positions in `_frame_elements(model)` (`parametricprocessing.jl:28`)
and `model.shell_elements`, the same ids `get_elemental_loads` uses. Unknown quantities,
out-of-range targets, a `ξ` outside [0, 1] and unsupported element types throw
`ArgumentError` naming the row.

### 2.2 The solve: right-hand side, supports, reactions

- **F as a matrix.** For each basis column j, `load_matrix` assembles the full-length
  vector `p_j − pf_j` with the existing vector kernels, in load order:
  `populate_load!(::Vector, ::NodeForce | ::NodeMoment | ::ElementLoad | ::AreaLoad)`
  (`load_assembly.jl:22, 46, 90, 163`), the kernels `create_F` uses. (For models without
  `Pf` the column is `p_j`, with no subtraction, as `linear_static.jl:49` does.) It
  then restricts: `F[:, j] = (Gᵀ (p_j − pf_j))[dofs]`, or `(p_j − pf_j)[dofs]` with no
  ties (`rigidlink.jl:392-393`). Columns are independent, so they may be filled on
  separate tasks, each writing only its own column.
  `create_F` is deleted. A beam-distributed `AreaLoad` in a basis throws, as today
  (open question 12).
- **Supports** are the model's fixed DOFs (`model.DOFs`, `model.fixedDOFs`), with
  zero displacement. They are not in `dofs`, so U has no rows for them.
- **Prescribed displacements.** Asap has none: no code applies a non-zero support
  displacement (grep for prescribed/settlement in `src/` finds only buckling
  docstrings). A-8 adds none. Open question 10.
- **Springs** are already in `S` (`_assemble_model_springs!`), so they are in `K`.
- **Reactions** are rows of the recovery map (§2.4): for fixed DOF d,
  `R[r, :] = (S·G)[d, dofs]` (or `S[d, dofs]` without ties) and
  `C[r, j] = −(p_j − pf_j)[d]`. That is today's formula
  `(S·u)[fixed] − P[fixed] + Pf[fixed]` (`postprocessing.jl:28-29`) on `u = G·U`.

### 2.3 The factor: validity, refactoring, ladder

- **Validity.** A factor is valid for the model that made it while the model's
  stiffness generation is unchanged. `model._stiffness_generation::Int` is new and is
  bumped wherever the code now sets `_factorization = nothing` or marks it stale:
  `process!` (`processing_pipeline.jl:25, 44, 70, 87`), every `update!` branch except
  `loads_only` (`model_updates.jl:159-175, 196-214, 230-241, 256-268`),
  `parametricprocessing.jl:322`, `clear_factorization!` callers (`spring_assembly.jl:44`).
  This is the existing load-generation mechanism (`_load_generation`/`_u_generation`,
  `load_assembly.jl:241`, `sensitivity.jl:631`) applied to S, not a new one.
  `load_matrix` and `recovery_map` check `f.model_id == objectid(model)`,
  `f.generation == model._stiffness_generation` and `length(model.freeDOFs)` and
  throw an `ArgumentError` naming both generations on a mismatch. They never refactor
  silently. `demands!` sees no model; it checks `m.generation == f.generation`,
  `m.dofs == f.dofs` and the sizes of `U` and `D`, so a map and a solution from
  different stiffness states cannot be combined. (`model_id` is best effort: an
  `objectid` can be reused after the model is freed.)
- **What invalidates.** Any write to S: section, material, thickness, release, spring,
  geometry, topology. Loads do not (`update!(; loads_only = true)` leaves the generation).
- **Refactor.** `refactor!(f, model)` rebuilds `G` from `f.links` and `K` as in
  `factor_stiffness`; if `pattern_key` matches and `f.kind == :cholesky` it calls
  `cholesky!(f.factor, K; check = false)` (symbolic reuse, `factorization_cache.jl:74`);
  on success it updates `generation`. Otherwise it runs the ladder fresh. This is
  `_get_reduced_factorization!` (`factorization_cache.jl:149-186`) with the cache slot
  replaced by the caller's object.
- **A-18 "refactor skipped when no stiffness-relevant size changed".** The caller skips
  both `update!` and `refactor!`; the generation then still matches. If the caller does
  update S, the generation check forces a refactor before any use. The exactness test
  (skipped vs refactored, to solver precision) belongs to A-18.
- **One ladder.** `_factor_ladder(K::Symmetric) -> (factor, kind)`: `cholesky(K;
  check = false)`, then `ldlt`, then `lu(K.data)`, with today's warnings
  (`factorization_cache.jl:87-107`, including the LU residual spot-check). A-8 does not
  change the policy, so results stay identical; `kind` is recorded so tests and callers
  can see which rung ran. **A-10 hook:** the ladder is the single place where a
  non-SPD linear-static K is detected; A-10 adds its "name the unrestrained DOFs" check
  there (using `f.dofs` to map pivots to nodes) without touching any caller. A-8 builds
  none of A-10. Open question 11.
- **Logging.** `factor_stiffness`/`refactor!` emit the existing `:factor`/`:refactor`
  events (`analysis_log.jl:58`), which legacy profiling runners read. The non-atomic
  global counter `_N_FACTORIZATIONS` (`factorization_cache.jl:62`, read only by
  `test_drift_participation.jl:121-124`) is deleted; that test counts log events.

### 2.4 The recovery map R and the load term C

**Rows.** Quantities, in the conventions the existing kernels already use (no new sign
convention is introduced):

| `quantity` | Row means | Source kernel (one source of truth) |
|---|---|---|
| `:u` | displacement of node `target`, DOF `k` (m or rad) | `u = G·U` (`rigidlink.jl:395-401`) |
| `:reaction` | reaction at a fixed DOF (N or N·m) | `reactions!` (`postprocessing.jl:28-29`) |
| `:end_force` | entry `k` of the local end-force vector `R·(K·u_e + Q)` | `post_process_elements!` (`postprocessing.jl:111-117`) |
| `:P, :Vy, :Vz, :My, :Mz` | sampled internal force at `x = ξ·L` | `ElementInternalForces` (`force_analysis/recovery.jl:50-80`) |
| `:Nxx … :Qyz` | ShellTri3 centroid resultant (N/m, N·m/m) | `ShellInternalForces` (`shell_forces/recovery.jl:67-106`) |

**Every recovery in Asap is affine in (u, loads) and separable.** Each kernel is a
linear function of the element displacements `u_e` plus a term that depends only on the
element's member loads, never on both:
- end forces: `R·K·u_e` plus `R·Q`, with `Q = Σ Rᵀ q(load)` over the element's loads;
- sampled forces: the start-force field from `R·K·u_e` (`recovery.jl:50-72`) plus
  `accumulate_force!` per member load (`:76-78`), which reads only the load and the
  element's stored geometry and section (`load_contributions.jl`);
- reactions: `S·u` plus `−(P − Pf)` at the fixed DOF;
- shell resultants and displacements: linear in `u`, no load term.

So for basis column j, `demand = R·U[:, j] + C[:, j]`. **`R·U` alone misses the
fixed-end and span-load terms of member loads**: midspan moment, shear and end forces
of any loaded beam, and every reaction under loads applied at supports. C carries them.
Leaving C out would make every member-loaded demand wrong; test T2's planted mutation
(drop C) must fail.

**How R is built (no new formulas).** The kernels are refactored (piece 2) to take an
element-DOF vector and a load list instead of reading `model.u` or `node.displacement`:
`_end_forces!(out, el, u_e, Q_e)`, `_internal_forces!(out, el, u_e, loads, xs)`,
`_shell_resultants!(out, el, u_e, ws)`. Then:
- **R row block of element e** = the kernel applied to each unit vector `e_k` of the
  element's DOFs (12 for frames, 6 for trusses, 18 for ShellTri3) **with no loads and
  `Q_e = 0`**, giving coefficients `c_k`; the row is `Σ_k c_k · Gs[gid_k, :]`, where
  `Gs = G[:, dofs]` (or the selection of `dofs` without ties). Because the kernel is
  linear in `u_e` once the load term is removed, this is exact in exact arithmetic; in
  floating point the products are summed in a different order, so `R·U` matches the
  kernel to the snapshot tolerances, not bitwise (§6).
- **C** = the kernel applied with `u_e = 0` and basis column j's loads on e (from
  `get_elemental_loads(basis[j], n)`, `elemental_load_index.jl:94`) and, for end forces,
  `Q_e^j = Σ Rᵀ q(load)` built as `populate_load!(::Vector, ::ElementLoad)` builds it
  (`load_assembly.jl:90-98`).
- Rows for one element share one probe pass (one kernel call per unit vector gives all
  its stations). R is assembled from COO triplets filled in row order, so its layout is
  deterministic.

**When R and C must be rebuilt.** R holds `K_e`, `R_e`, `L`, `E`, `I`, `t`, `ν`; C
holds `q(load)` (which uses A and ρ for `GravityLoad`, and geometry). So R and C depend
on the **stiffness and geometry**, not only on the mesh: a size change changes their
values; only the sparsity pattern is fixed per mesh. `recovery_map` records the
stiffness generation and `demands!` users get the same staleness check as F. This differs
from 0010 §3 ("built once per model and reused while the mesh holds"): §3 below.
An in-place value refresh into the fixed pattern is not built now; A-18 measures the
build cost and decides whether one is needed.

**Scope.** Frames, trusses, nodes and reactions first (piece 3). ShellTri3 resultant
rows next (piece 4): that path works today and A-17/X1 need it. `CompositeShellTri3`
rows throw `ArgumentError` until A-20 is fixed (its `ShellInternalForces` reads fields
`Laminate` lacks); `membrane_forces(::ShellTri3, u)` has no method, also A-20.

**`load_envelopes` (A-19).** Deleted with `ForceEnvelopes` (`envelopes.jl:1-94`, exports
`Asap.jl:341, 343`). An envelope is the extrema over columns of `D·W` (0008 D68:
envelopes are taken per check, by the core), so Asap needs no envelope function.
`moments!`/`shears!` (`envelopes.jl:106-127`) stay where they are.

### 2.5 Rigid links in the one path

Links enter only through `G` (`_build_rigidlink_reduction`, `rigidlink.jl:118`), held in
the factor: K is `(Gᵀ S G)[dofs, dofs]`, F is `(Gᵀ f)[dofs]`, slave displacements are
`G·u`, and R rows are composed with `G[:, dofs]`, so a slave's displacement or a member
attached to a slave is an ordinary row. There is no separate rigid-link solve. The
geometric-stiffness and frame-only (`exclude_shells`) variants are inputs to
`factor_stiffness`, so `RigidLinkFactorCache` becomes "hold one `StiffnessFactor` per
variant". The condensation (`build_condensation`/`solve_condensed`) keeps its Schur
algorithm but takes its `K_II` factor from `factor_stiffness(…; hold = masters)`, so
`RigidLinkCondensationCache` and `_factor_internal_block` go (open question 8).

### 2.6 Tangents (fit only; nothing built here)

0009 D72-D73 and `derivatives_plan.md` §2:
- `dU/dp_j = f \ (dF_j − dK_j·U)`, column by column over the basis, so it is
  `length(dofs) × nb` per partial, on the same factor. With links,
  `dK_j` is replaced by `(Gᵀ dK_j G)[dofs, dofs]`; today the sensitivities refuse a
  rigid-link factor (`sensitivity.jl:671-674`), and A-8 does not lift that.
- `dD/dp_j = R·dU_j + dR_j·U + dC_j`. `dR_j` and `dC_j` come from dual evaluation of the
  same probe construction, which needs the recovery kernels generic in `T`. They are
  `Float64` today (`ElementProps`, `force_analysis/types.jl:33-39`;
  `ShellForcesWorkspace`), so `dR`, `dC` are a later piece: a register row is added in
  piece 6, scheduled with A-14 / the first L2 service.
- Adjoint (D73): `λ = f \ (Rᵀ w)` reuses the factor (K symmetric).
- Piece 1c changes `displacement_tangent`/`displacement_adjoint`
  (`sensitivity.jl:708, 736`) to take the factor and `u` explicitly instead of reading
  `model._factorization` and `model.u` (`:667-676`). Output shapes are unchanged; the
  multi-column form lands with A-14. menegroth has no callers.

### 2.7 A-9: no hidden state, threads, batching, determinism

- **No writes.** `factor_stiffness`, `load_matrix`, `solve`, `full_displacements`,
  `recovery_map`, `demands!` read the model and loads and write only their outputs (and
  the scoped analysis log). Hidden writes on today's paths that the pure path avoids:
  `get_elemental_loads(model)` caches into `model._elemental_loads`
  (`elemental_load_index.jl:64, 81`) — the pure path uses the `(loads, n)` method;
  `populate_load!(model, ::AreaLoad)` writes the parent pressure into the cached
  tributary loads (`load_assembly.jl:117-120`) and `_tributary_split!` may rebuild a
  split (`tributary_conversion.jl:174`) — both unreachable, since beam-distributed
  AreaLoads throw in `load_matrix`; `stale_frame_elements` overwrites and restores
  `el.K` (`model_updates.jl:282-292`) — not called by the pure path.
- **Thread safety.** `solve(f, F)` only reads `f.factor`. In the Julia 1.12.4 stdlib,
  the CHOLMOD `Common` is task-local (`SparseArrays/src/solvers/cholmod.jl:176-181`),
  so concurrent solves on one CHOLMOD factor from separate tasks have separate
  workspaces; UMFPACK `lu` factors carry a lock (`umfpack.jl:238, 586-615`), so
  concurrent solves on an LU factor are serialised (correct, not parallel). This is
  verified by test T4, not assumed. `refactor!` mutates `f`; the rule is that no task
  solves on `f` while it is refactored (MenegrothAnalysis refactors between rounds, a
  serial point). Kernel scratch inside `load_matrix`/`recovery_map` is allocated per
  call, not taken from the `threadid()`-indexed pools (`threading.jl:30`).
- **Batching.** Same K across batch entries: one factor; the batch is more columns of F
  (0010 D78 keeps the batch in the weights, so within a round K does not vary across
  samples). Different K: one `StiffnessFactor` per distinct K; factors are independent
  objects and may be built on separate tasks. No stiffness-scaling API is added: a
  uniform scale α of K gives `U/α`, which the caller can apply (exact in real
  arithmetic; to rounding in floating point).
- **Determinism (A-12).** F columns are filled independently; R is assembled from
  triplets in row order; `R·U` is a sparse × dense product whose column j does not
  depend on the other columns (T4 checks this bitwise, since 0010 D77 relies on it).
  CHOLMOD's supernodal factor and solve call BLAS, so results across **BLAS** thread
  counts are not guaranteed identical by the library: open question 9.

## 3. Differences from 0010 §3 (to menegroth before any piece lands)

1. **Demands are affine: `D = R·U + C`.** 0010 says `R × U`. C (rows × basis) carries
   member-load and support-load terms (§2.4); without it demands are wrong. How C maps
   onto `DemandSet`'s `constant`/`linear`/`stiffness` split (D77) is the core's
   decision; this note does not guess.
2. **R depends on stiffness and geometry,** not only the mesh: rebuilt (values) after a
   size change; the pattern is fixed per mesh. `dR/dp ≠ 0` for section parameters, as
   0010 already allows ("plus `dR × U`").
3. **U's rows are the solve DOFs** (free minus rigid-link slaves minus held DOFs), not
   all free DOFs. Slave displacements are rows of R.

## 4. New mechanism

Two new pieces: the factor object (`StiffnessFactor`) and the recovery map
(`RecoveryMap`: R and C). The pure solve itself (`load_matrix`, `solve`) is an instance
of existing mechanisms (the load kernels and one multi-RHS back-substitution, as
`load_case_solves.jl:63` already does).

**Factor object: existing mechanisms tried.**
- *The model's cache* (`_factorization` + `_stale` + `_key`): hidden state on the model.
  Two batch entries or tasks with different K cannot each hold a factor of one model;
  every solve may write the cache; the rigid-link path stores a factor of a different
  matrix in the same slot. Fails 0010 §3.4 (no hidden state) and A-9.
- *`RigidLinkFactorCache` / `RigidLinkCondensationCache`*: caller-owned already, the
  closest precedent, but each is a `Dict` keyed by a hash of pattern and variant, SPD
  only, and specific to one solve variant. The new object is these generalised with the
  dictionary removed: the caller holds the objects directly.
- Absorbs: the three holders above and the seven ladder copies.

**Recovery map: existing mechanisms tried.**
- *`post_process!` / `ElementInternalForces` per case*: reads `model.u` or
  `node.displacement` and writes `element.forces` and node fields, so it is neither pure
  nor at requested rows; combinations need a recovery per combination, not a matrix
  product (0008 D68 requires the product).
- *`load_envelopes`*: broken (A-19), re-solves per load set by mutating, and envelopes
  are the core's per check (D68).
- *`drift_participation`'s virtual fields* (`drift_participation.jl:111`): an adjoint
  per output functional, one back-substitution per output; it computes participation,
  not recovery at given rows.
- Absorbs: `load_envelopes` + `ForceEnvelopes`; the per-case recovery loops legacy and
  the core would otherwise write; and it forces the duplicated kernels down to one each
  (R must be built from one kernel per quantity for "R·U equals post-processing" to mean
  anything).

**Before / after.** Count of functions or methods doing each job.

| Job | Before | After, while legacy lives | After legacy is deleted |
|---|---|---|---|
| Factor holders | 3 (model cache, 2 caller caches) | 1 `StiffnessFactor` (+ the writer's one-slot cache, §5.2) | 1 |
| Cholesky/LDLᵀ/LU ladders | 7 | 1 | 1 |
| Linear-static solve bodies | 9 | 1 pure `solve` + 1 writer `solve!` | 1 |
| Load-case solve entry points | 9 (`solve(model,L)` ×3, `solve(model,cases)` ×2, `solve!(model,L)` ×3, `solve(model,cases,links)`) | 2 legacy adapters: `solve!(model, L)`, `solve(model, cases[, links]; …)` (Q2) | 0 |
| RHS drivers for external load sets | 3 `create_F` | 1 `load_matrix` | 1 |
| Reactions kernels | 4 | 1 | 1 |
| Frame/truss end-force kernels | 3 | 1 | 1 |
| Sampled-force kernels | 2 | 1 | 1 |
| Shell resultant kernels | 3 | 1 | 1 |
| Envelope functions | 1 (broken) | 0 | 0 |
| Recovery map builder | 0 | 1 | 1 |
| **Total** | **44** | **12 (+1 cache slot)** | **9** |

`solve_condensed` (1) is outside the count; it stays as legacy-only (Q8).

**Cost.**
- *Code.* Deleted whole: `factorization_cache.jl` (343 lines), `load_case_solves.jl`
  (164), `linear_static.jl` (115), `_solve_static!` (`model_updates.jl:1-86`),
  `load_envelopes` + `ForceEnvelopes` (`envelopes.jl:1-94`), `create_F`
  (`load_vector_creation.jl`, 59). New: `linear_solve.jl`, `recovery_map.jl`,
  `legacy_writer.jl`. Budget (a planning limit, checked at the lean pass): `src/` net
  line count goes down.
- *Speed.* Factor and back-substitution: the same CHOLMOD calls as today. Recovery:
  building R costs one kernel call per element DOF (12, 6 or 18) per element touched by a
  row; `demands!` costs `nnz(R)·nb` multiply-adds plus C. A-18 measures both. Asap's
  `benchmark/` gate gets three entries (multi-RHS back-substitution, R build, `demands!`
  per row) at a fixed size; nothing may get slower.
- *Tests.* §6. The existing factor-cache, rigid-link and load-case tests are ported to
  the new calls with their assertions unchanged.

## 5. Migration

### 5.1 Asap `src/` callers

| Caller | Becomes |
|---|---|
| `solve!` ×4 (`linear_static.jl`), `_solve_static!` ×4 (`model_updates.jl`), `solve!(model, links)` (`rigidlink.jl:186`) | one writer `solve!(model[, links]; reprocess, postprocess)` in `legacy_writer.jl`; `dispatch.jl:64` calls it |
| `solve(model, L)`, `solve(model, cases)`, `solve(model, cases, links; …)` | one legacy adapter over `factor_stiffness`/`load_matrix`/`solve`/`full_displacements`, returning today's `Vector{Vector{Float64}}`; `factor_cache` keyword replaced by `factor::Union{Nothing, StiffnessFactor}` |
| `solve!(model, L)` ×3 | one writer method: `model.loads = L`, `process!`, `solve!` |
| `factorize!`, `clear_factorization!` (exported, no menegroth callers) | deleted; `spring_assembly.jl:44` bumps the generation |
| `_get_factorization`, `_get_reduced_factorization!` | deleted; their users take a `StiffnessFactor` |
| `drift_participation.jl:111-136` `_virtual_fields` | takes the factor of the model's (reduced) system |
| `sensitivity.jl:664-676` | takes the factor and `u` explicitly (§2.6) |
| `build_condensation` (`rigidlink.jl:506`) | `K_II` from `factor_stiffness(…; hold = masters)` |
| `post_process!` and kernels | unchanged API; bodies call the consolidated kernels |
| `pdelta.jl:114, 193` generic `\` | `factor_stiffness(model; geometric_stiffness = Kg)` then `refactor!` per iteration, if approved (Q7) |
| `floor_condensation.jl:565` | unchanged (a different operation with its own loud failure and cache) |
| Exports (`Asap.jl:269-271, 279-280, 341, 343`) | remove `RigidLinkFactorCache`, `RigidLinkCondensationCache`, `factorize!`, `clear_factorization!`, `ForceEnvelopes`, `load_envelopes`; add `StiffnessFactor`, `factor_stiffness`, `refactor!`, `load_matrix`, `full_displacements`, `RecoveryRow`, `RecoveryMap`, `recovery_map`, `demands!` |

### 5.2 The thin writer and its deletion trigger

`legacy_writer.jl` opens with this header, verbatim:

> Legacy writer. Deleted in the same commit that deletes the last legacy package
> (StructuralSizer / StructuralSynthesizer) from menegroth, or earlier if a grep of
> menegroth finds no caller; Asap's own allow-listed callers (below) must be gone by
> then. New code (engine, MenegrothAnalysis, Asap tests written after A-8) must not
> call anything in this file. Register row A-8w tracks it.

It holds: `solve!(model[, links]; reprocess, postprocess)`, `solve!(model, L)`, the
`solve(model, cases[, links]; …)` adapter (if Q2 is approved), and the model field
`_factor::Union{Nothing, StiffnessFactor}` that lets repeated `solve!` calls reuse the
symbolic analysis as today (Q3). The writer: `process!` if asked (with today's `Q`
reset, `linear_static.jl:13-17`; the defaults stay `reprocess = false` without links and
`reprocess = true` with links, `rigidlink.jl:187`); take `model._factor`, `refactor!` it
if its generation is stale (or `factor_stiffness` if absent or of other links); form F
from the model's assembled `P`/`Pf` exactly as today (`P[idx] − Pf[idx]`, `P[idx]` for
shell and truss models, `(Gᵀ (P .− Pf))[dofs]` with ties); `U = f.factor \ F` on a
vector; write `model.u` (padded, `G·u` with ties), `compliance`; call `_mark_u_solved!`
only without ties, as today (the sensitivities refuse a rigid-link `u`); `post_process!`.
These are today's operations in today's order, so the writer's results are bitwise
today's.

The non-linear drivers also call the writer: `solve_pdelta!` (`pdelta.jl:85, 170`) and
`solve_buckling!` (`buckling.jl:150, 181, 208, 261`). They mutate the model themselves.
The writer cannot be deleted until they move to the pure path (with A-14, which
rewrites their derivatives), so the deletion trigger is: **legacy deleted, and no
non-legacy caller left**. A CI grep (like `test_no_bare_ustrip.jl`) fails if any file
under `src/` outside `legacy_writer.jl` calls the writer, except an allow-list holding
exactly those six lines and `dispatch.jl:64`; the list may only shrink.

### 5.3 Legacy surface (grep, 4 Dec 2026; StructuralSizer, StructuralSynthesizer, scripts)

- `solve!(`: 187 lines in 94 files (125 are `solve!(model)`, about 33
  `solve!(model, links…)`, about 8 `solve!(model, loads)`; a few are other packages'
  `solve!` methods). Served by the writer unchanged.
- `Asap.solve(model, cases[, links]; …)`: 48 call lines in 27 files (19 library files).
  Served by the adapter unchanged, except `factor_cache` (below).
- `RigidLinkFactorCache` / `RigidLinkCondensationCache`: `story_pdelta.jl:296-356`, its
  three callers (`ordinary_wall_stage.jl:1006-1024`, `interactive_checks.jl:469-485,
  606-621`, `dual_frame_checks.jl:512-536`) and two runners. These hold
  `StiffnessFactor`s per variant instead: about 6 legacy files change, in the same
  piece as the Asap deletion, with the legacy tests run.
- `build_condensation`/`solve_condensed`: 3 library files + 1 runner; unchanged API.
- `post_process!` 7 lines / 6 files; `ElementInternalForces` 14 lines / 9 files;
  `node.displacement` reads 45 lines: unchanged.
- `factorize!`, `clear_factorization!`, `load_envelopes`, `displacement_tangent`,
  `displacement_adjoint`: no callers.

## 6. Tests

Each must be able to fail; each piece shows its planted mutation failing.

- **T1 multi-case vs looped single-case.** Column j of `solve(f, F)` against
  `solve(f, F[:, j:j])` and against the writer's `model.u` for basis `[model.loads]`.
  *Honest statement:* bitwise is not guaranteed. CHOLMOD's interface does not promise
  that a multi-column solve sums in the same order as a one-column solve (multi-column
  blocks may go through level-3 BLAS kernels). Piece 1b measures it on the CI machines
  and records the result. The test asserts the snapshot's primary-result tolerance
  (1e-12 relative, per entry and array-wide, `snapshot/TOLERANCES`) and, separately,
  that the writer path is bitwise today's (same vector operations). If the measurement
  shows columnwise bitwise equality, the test asserts bitwise too, with the measurement
  cited. This replaces the plan's "bitwise" wording only with the user's approval (Q1).
- **T2 R·U + C equals post-processing.** For every row kind: against
  `ElementInternalForces` at the same stations, `element.forces` from `post_process!`,
  `model.reactions`, node displacements and `ShellInternalForces`, on the same `u`.
  Tolerances: end forces per entry against `Σ|R||K||u_e| + |Q|`, sampled forces against
  the element's largest sample, as `snapshot/TOLERANCES` already defines. Fixtures: every
  member load type (`LineLoad`, `PointLoad`, `GravityLoad`, `TributaryLoad`), every
  release (`FixedFixed`, `FreeFixed`, `FixedFree`, `FreeFree`, `Joist`), trusses,
  springs, a rigid-link slave carrying a member, supports with applied nodal loads,
  ShellTri3. Planted mutations: drop C; drop the release mask.
- **T3 superposition and combination (D68).** `demands(Σ_j w_j column_j)` equals the
  recovery of one solve under the combined load set, to tolerance. This is also A-17's
  test shape.
- **T4 purity and concurrency.** A test-only digest (recursive walk over the model,
  nodes, elements and loads, hashing `Float64` bits, integers and symbols) is equal
  before and after `factor_stiffness`, `load_matrix`, `solve`, `recovery_map`,
  `demands!`. The pure result equals the writer's result (U to T1's tolerance, bitwise if
  T1's measurement shows it; D to T2's tolerance). Concurrency: 8 tasks solve different and identical F on one shared
  factor (CHOLMOD and LU), results bitwise equal to the serial run; run under `-t 1` and
  `-t 4` in the A-12 CI job. Column j of `R·U` bitwise independent of `nb`.
- **T5 validity.** `load_matrix`/`recovery_map` throw after `update!(; values_only =
  true)` without `refactor!`, and after `process!`; not after `loads_only`. `refactor!`
  with an unchanged pattern logs `:refactor` and equals a fresh factor's solve; a changed
  pattern logs `:factor`. A factor used with another model throws.
- **T6 snapshot harness.** `snapshot/` compares identical (bitwise where the operations
  are today's; otherwise inside `TOLERANCES` with the reordered operation named).
  `snapshot.jl:520-521, 623, 771-785` are switched to the adapter or the new calls
  without changing what is recorded.
- **T7 legacy.** The A-7 legacy comparison (94 files) and the legacy Asap-touching test
  suites are identical before and after each piece.
- **T8 suite, JET, speed.** Full suite under Meshes 0.57 and 0.60 and the CI 0.56 leg;
  JET counts do not rise (the pure path is type-stable: concrete fields, no `Any` in
  `solve`/`demands!`); `benchmark/compare.jl` no slower.

## 7. Pieces (one branch and one commit series each, critic before merge)

| Piece | Content | Pass |
|---|---|---|
| 0 | This note; user answers; menegroth amendment of 0010 §3 for §3 above | user approval |
| 1a | `StiffnessFactor`, `factor_stiffness`, `refactor!`, `_factor_ladder`, `_stiffness_generation`; model cache fields replaced; the two caller caches deleted and the ~6 legacy files moved to held factors | T5, T6 bitwise, T7, T8 |
| 1b | One solve path: `load_matrix`, `solve`, `full_displacements`; `legacy_writer.jl` (writer, adapters, header, CI grep); `linear_static.jl`, `_solve_static!`, `load_case_solves.jl`, `create_F` deleted; T1 measurement recorded | T1, T6 bitwise, T7, T8 |
| 1c | `drift_participation`, sensitivities and condensation on the factor; `_N_FACTORIZATIONS`, `factorize!`, `clear_factorization!` deleted | T6, existing derivative and drift tests, T8 |
| 1d | (if Q7) P-Δ on the factor | T6 within tolerance, reordered op named |
| 2 | Kernel consolidation: one end-force, sampled-force, shell and reactions kernel each; `AreaLoad` vector path on `_accumulate_shell_pressure!` | T6 (bitwise, or named reordering within tolerance), T7 |
| 3 | `RecoveryMap` for `:u`, `:reaction`, `:end_force`, sampled frame rows; `load_envelopes` deleted (closes A-19) | T2, T3, T4, T8 |
| 4 | ShellTri3 rows | T2 shells, T3 with shells |
| 5 | A-9 closure: T4 in the A-12 CI job; benchmark entries | T4, T8 |
| 6 | Register: close A-8, A-9, A-19; add A-8w (writer deletion trigger) and the dR/dC tangent row; README/docstrings | critic |

A-17 (per-cell basis through `load_matrix`/`solve`) and A-18 follow, as planned.

## 8. Open questions for the user

1. **T1 bitwise.** Plan §3 asks multi-case = looped single-case bitwise. CHOLMOD does not
   guarantee it. Accept "to the primary snapshot tolerance, bitwise if measured so" (my
   recommendation), or require bitwise and pay for it by solving column by column?
2. **Legacy non-mutating `solve(model, cases[, links]; …)`** (48 lines, 27 files). Keep as
   a thin adapter in `legacy_writer.jl` with the same deletion trigger as `solve!`
   (recommended), or migrate the call sites now?
3. **Writer factor cache.** The writer keeps one `StiffnessFactor` in `model._factor` so
   legacy keeps symbolic reuse and the speed gate holds. Hidden state, but only on the
   writer path, deleted with it. Approve?
4. **0010 §3 amendment** (§3 above): affine demands `R·U + C`; R rebuilt after size
   changes; U over solve DOFs. And where C goes in `DemandSet` (core's call).
5. **Rows for M1.** Both `:end_force` (local end-force convention, includes torsion) and
   sampled rows (`ElementInternalForces` convention, no torsion)? Member deflection rows
   (`accumulatedisp!`, `displacements.jl:101`) for serviceability now or later?
6. **Shell rows.** Centroid resultants only (the existing kernel). Point queries that
   average triangles (`shell_queries.jl:441`) are linear combinations of centroid rows;
   does X1 need them as row kinds?
7. **P-Δ and floor condensation.** Move P-Δ's generic `\` onto the factor (piece 1d;
   results may change within tolerance), and leave floor condensation separate?
   Recommended: yes and yes.
8. **Condensation** (`build_condensation`/`solve_condensed`): legacy-only lateral path,
   rebuilt on `factor_stiffness(…; hold)` and deleted with legacy; or does M3 need it?
9. **BLAS threads and A-12.** CHOLMOD results across BLAS thread counts are not
   guaranteed identical. Pin BLAS threads in the engine, or add BLAS thread counts to the
   A-12 test matrix?
10. **Prescribed support displacements** (settlement). Asap has none. Needed for M1? If so,
    a separate proposal (`F_s −= K_sf·u_f`; reactions add `K_ff·u_f`).
11. **Ladder policy.** Keep today's LDLᵀ/LU fallback with warnings unchanged in A-8 (so
    the snapshot stays identical) and leave the fail-loudly change to A-10/A-13?
12. **Beam-distributed `AreaLoad` in a basis.** Refused today by the multi-case solve;
    keep refusing (throw) in `load_matrix` until a target needs it?
