# A-8 / A-9: one solve path, an explicit factor, and a recovery map

Status: design note, revision 5, 4 Dec 2026 (critic rounds 1-4 and the user's
answers folded in). Writing only; no `src/` change lands from it. Register items A-8
(multi-case solve) and A-9 (non-mutating, batchable solve), with A-19 (broken
`load_envelopes`) fixed and A-38 closed on the way. A-40 (reactions at a supported
rigid-link master) and A-41(d) (member loads on eccentric members enter F as `RᵀTeᵀq`)
are being fixed ahead of A-8 on their own branches; this note treats both corrected
formulas as existing behaviour. Spec: menegroth proposal 0010 §3, amended by §3 below (user, 4 Dec 2026); plan
`docs/plan_phase0_finish.md` §3.

**Superseded in part (12 Dec 2026, Asap review step 3 area A).** The factor ladder
(Cholesky → LDLᵀ → LU, `_factor_ladder`, `StiffnessFactor.kind`) is gone: every factor
is Cholesky, checked, and one with `K_G` that is not positive definite throws
`:indefinite` (register A-80b). The analysis log and its `:factor`/`:refactor` events
are deleted (D3). Read §2.1, §2.3 and the tests below with that in mind.

**Where this sits in the frame.** Asap routine under framework §16.2 (the analysis
boundary). No slot code. MenegrothAnalysis calls it to build `DemandSet`s (0010 D77).

**User decisions this note follows (4 Dec 2026).**
1. Replace and consolidate. The model's hidden factor cache becomes a factor object the
   caller holds (symbolic reuse kept through `cholesky!(old, K; check = false)`). The
   multi-case solves and the rigid-link solve merge into one path. R is built from the
   existing per-element recovery code and absorbs `load_envelopes`.
2. Option (a): the mutating `solve!` stays as a thin writer over the pure solve, for
   legacy and the viewer, deleted under register row L-3 (§5.2).
3. A section headed "New mechanism" (§4).
4. The answers to the first revision's questions, recorded in §8.

All numbers inside are plain `Float64` SI (m, N, Pa, rad, N·m), as A-7 left them.

---

## 1. What exists today (integration/phase0 6247fbe)

| Concern | Where | Notes |
|---|---|---|
| Hidden factor cache | `_factorization`, `_factorization_stale`, `_factor_key` on the four model types (`frame_model.jl:31-35`, `mixed_model.jl:45-49`, `shell_model.jl:29-32`, `truss_model.jl:27-30`) | The rigid-link solve stores a factor of a different matrix (`Krr`) in the same slot (`factorization_cache.jl:139-147`); the sensitivities need a size check (`sensitivity.jl:671-674`). |
| Caller-owned caches | `RigidLinkFactorCache` (`factorization_cache.jl:217`), `RigidLinkCondensationCache` (`:295`) | `Dict{UInt, CHOLMOD.Factor}` keyed by a hash of pattern + variant; SPD only. |
| Cholesky → LDLᵀ → LU ladder | 7 copies: `factorize!` (`factorization_cache.jl:14`), `_get_factorization` (`:64`), `_get_reduced_factorization!` (`:149`), `_cached_reduced_factor!` (`:238`), `_cached_internal_factor!` (`:320`), `_factor_internal_block` (`rigidlink.jl:476`), inline in `solve(model, cases, links)` (`rigidlink.jl:375-386`) | Plus generic `\` in P-Δ (`pdelta.jl:114, 193`) and floor condensation's own Cholesky-or-throw (`floor_condensation.jl:565`). |
| Linear static solve bodies | 9: `solve!` × 4 (`linear_static.jl:11, 40, 67, 96`), `_solve_static!` × 4 near-copies (`model_updates.jl:2, 26, 45, 69`, reached from `dispatch.jl:64, 97`), rigid-link `solve!` (`rigidlink.jl:186`) | |
| Load-case solves | `solve(model, L)` × 3 (`load_case_solves.jl:11, 29, 141`), `solve(model, cases)` × 2 (`:48, :82`), `solve!(model, L)` × 3 (`:114, :127, :158`), `solve(model, cases, links; geometric_stiffness, exclude_shells, factor_cache)` (`rigidlink.jl:294`), `solve_condensed` (`rigidlink.jl:572`) | Return full-DOF vectors. `solve(model, cases)` already does one multi-RHS `fact \ F` (`load_case_solves.jl:63`). |
| Right-hand side | `populate_loads!` into `model.P`/`Pf` (`load_assembly.jl:185, 199, 213`); `create_F` × 3 (`load_vector_creation.jl:10, 30, 50`) | `create_F` throws on a beam-distributed `AreaLoad` (`load_assembly.jl:163-181`). |
| Reactions | `reactions!` × 4 (`postprocessing.jl:20, 32, 43, 53`): `(S·u)[fixed] − P[fixed] (+ Pf[fixed])` | At 6247fbe wrong at a supported rigid-link master (A-40: the link's constraint force is left out); fixed to `Gᵀ(S·u − F)` on a separate branch before A-8 lands. |
| Frame end forces | `post_process_elements!` × 3 (`postprocessing.jl:108, 125, 140`): `R·(K·u_e + Q)` | Read by geometric stiffness (`geometric_stiffness.jl:153, 515`). |
| Sampled frame forces | 4 copies: `ElementInternalForces` (`force_analysis/recovery.jl:40`, `:89`), the grouped constructor (`grouped_results.jl:6`, inline `:46-70`), `ElementForceAndDisplacement` (`force_displacement.jl:32`, `:45-103`). `grouped_results.jl:106` calls a 5-argument `ElementInternalForces` method that does not exist (register A-33) | No torsion. Field = `R·K·u_e` masked by `etype2DOF` + `accumulate_force!` per member load (`load_contributions.jl:45, 111, 144, 179`). |
| Member deflections | 4 copies: `ElementDisplacements(element, loads)` (`displacements.jl:325`; since A-718 `(element, model, loads)`), `ulocal` (`:253`), `element_deflection_profile` (`:538-575`, own mask and `release_end_rotations!` call), `ElementForceAndDisplacement`; built on `unodal` (`:44`, reads `node.displacement`) + `accumulatedisp!` (`:101, 127, 158, 221`) | Linear in `u_e` (`release_end_rotations!` is linear, `translations.jl:26`) plus load sag that depends on E and I. |
| Shell resultants | 3 kernels, one formula: `ShellInternalForces(::ShellTri3, u, ws)` (`shell_forces/recovery.jl:67`), `bending_moments` (`shell.jl:859`), `bending_moments!` (`shell.jl:931`) | Centroid values, linear in `u`, no load term. `CompositeShellTri3` path broken (A-20). |
| Envelopes | `load_envelopes` (`envelopes.jl:22-94`) | Calls undefined `forces` (A-19); mutates via `solve!`. No callers. |

## 2. Design

### 2.1 Objects and signatures

**`StiffnessFactor`** (`src/Model/analysis/linear_solve.jl`, replacing
`factorization_cache.jl`):

```julia
mutable struct StiffnessFactor
    factor::Union{SparseArrays.CHOLMOD.Factor{Float64}, SparseArrays.UMFPACK.UmfpackLU{Float64, Int}}
    kind::Symbol                  # :cholesky, :ldlt or :lu: the ladder rung that succeeded
    model::AbstractModel          # compared with ===; a strong reference on purpose (the factor keeps its model alive); not on a hot path, so the abstract type costs nothing
    positions::Vector{NTuple{3, Float64}}   # exact copy of every node position (the geometry record, §2.3)
    spring_k::Vector{Vector{Float64}}       # exact copy of spring.stiffness per spring, the one record S, :spring_force and equilibrium read (§2.3)
    sections::Vector{Section}               # every frame element's section at factoring, compared with === (§2.3; user decision 5 Dec 2026)
    eccentricities::Vector{NTuple{4, Float64}}  # every frame element's eccentricity at factoring, compared with === (same)
    generation::Int               # model._stiffness_generation it was factored from
    free::Vector{Int}             # exact copy of model._freeDOFs at factoring
    dofs::Vector{Int}             # solve DOFs = rows of U: free minus tied slaves minus held, ascending
    links::Vector{RigidLink}      # the links, plus the snapshot below
    link_state::Vector{Tuple{Node, Node, NTuple{6, Bool}}}  # master, slave, release
    G::Union{Nothing, SparseMatrixCSC{Float64, Int}}   # nDOFs × nDOFs master/slave map (rigidlink.jl:118); nothing when nothing is tied
    hold::Vector{Int}             # internal: condensation masters only (S8); empty for every public factor
    exclude_shells::Bool
    has_geometric::Bool           # factored S + K_G; K_G is the caller's, passed again at every refactor
    colptr::Vector{Int}           # exact copy of K's pattern (S13): symbolic reuse only when both match
    rowval::Vector{Int}
end

factor_stiffness(model; geometric_stiffness = nothing,
                 exclude_shells = false) -> StiffnessFactor
# Since proposal 0061 (Asap 0.8.0) the links are the model's (`model.links`, with the
# reduction `model._T` built by `process!`/`update!`); no reader takes a `links` argument.
refactor!(f::StiffnessFactor, model; geometric_stiffness = nothing) -> f
```

`factor_stiffness` throws `ArgumentError` on an unprocessed model (no silent
`process!`; S6). It is today's rigid-link reduction generalised (`rigidlink.jl:316-350`;
the check that `K_G` has no terms on a tied slave, `:338-348`, went with proposal 0061 §3.2:
`TᵀK_G T` maps those terms onto the masters exactly under the linear constraint):
`K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]`, with `G` skipped when nothing is tied.
The internal `_factor_stiffness(…; hold)` gives the condensation's `K_II` (same DOFs and
order as `ipos`, `rigidlink.jl:530-531`); only `build_condensation` calls it, and the
demand path refuses a factor with a non-empty `hold` (S8). The name avoids
`LinearAlgebra.factorize`, which Asap calls (`rigidlink.jl:590`).

**Pure solve** (same file):

```julia
load_matrix(model, f::StiffnessFactor, basis::AbstractVector{<:AbstractVector{<:AbstractLoad}}) -> Matrix{Float64}   # length(f.dofs) × nb
solve(f::StiffnessFactor, F::StridedVecOrMat{Float64}) -> Matrix or Vector   # f.factor \ F
full_displacements(f::StiffnessFactor, U::StridedMatrix{Float64}) -> Matrix{Float64}   # nDOFs × nb; pad, then G·u (today's ops, rigidlink.jl:395-401)
```

**`RecoveryMap`** (`src/Analysis/recovery_map.jl`):

```julia
struct RecoveryRow
    quantity::Symbol   # §2.4 table
    target::Int        # node index, frame element index, shell element index or spring index
    k::Int             # component, per quantity (§2.4); 0 where unused
    ξ::Float64         # station on a frame element as a fraction of its length (as PointLoad.position); else 0.0
end

struct RecoveryMap
    rows::Vector{RecoveryRow}            # caller's rows, caller's order
    R::SparseMatrixCSC{Float64, Int}     # nrows × length(f.dofs)
    C::Matrix{Float64}                   # nrows × nb: the load-dependent term (§2.4)
    dofs::Vector{Int}                    # copy of f.dofs
    generation::Int                      # f.generation at build
end

recovery_map(model, f::StiffnessFactor, rows::AbstractVector{RecoveryRow}, basis) -> RecoveryMap
demands!(D::StridedMatrix{Float64}, m::RecoveryMap, f::StiffnessFactor, U::StridedMatrix{Float64}) -> D   # D = R·U + C
```

Element indices are positions in `_frame_elements(model)` (`parametricprocessing.jl:28`)
and `model.shell_elements`; spring indices are positions in `model.springs`. Unknown
quantities, out-of-range targets, `ξ` outside [0, 1] and unsupported element types throw
`ArgumentError` naming the row.

### 2.2 The solve: right-hand side, supports, reactions

- **F as a matrix.** For basis column j, `load_matrix` assembles the full-length
  `p_j − pf_j` (or `p_j` for models without `Pf`) with the existing vector kernels, in
  load order (`load_assembly.jl:22, 46, 90, 163`), then restricts:
  `F[:, j] = (Gᵀ (p_j − pf_j))[dofs]`, or `(p_j − pf_j)[dofs]` with no ties
  (`rigidlink.jl:392-393`). Columns may be filled on separate tasks, each writing only its
  own column; scratch is passed explicitly, not taken from the `threadid()` pool
  `_POPULATE_LOAD_BUF` (`load_assembly.jl:93`; S3).
- **Basis loads must belong to the model** (S4): every element load's element must be
  `===` `_frame_elements(model)[eid]`, every node load's node `===`
  `model.nodes[nodeID]`, every shell `===` its model entry; otherwise `ArgumentError`
  naming the load. (Today `get_elemental_loads(loads, n)` drops an out-of-range id
  silently, `elemental_load_index.jl:103`; the pure path checks before calling it.)
- **Beam-distributed `AreaLoad`** in a basis: `load_matrix` and `recovery_map` both
  throw (S5; the AreaLoad path is legacy, L-11). The caller passes the `TributaryLoad`s
  of a `strip_split`, `split.loads`, as (part of) a column (3b-2, done).
- **Supports** are the model's fixed DOFs, with zero displacement; not in `dofs`.
- **Prescribed displacements**: none in Asap, none added (Q10 decided: register row only).
- **Springs** are in `S`, so in K; their forces are rows (§2.4).
- **Reactions** are rows (§2.4) on the reduced system: for fixed DOF d,
  `R[r, :] = (Gᵀ S G)[d, dofs]` and `C[r, j] = −(Gᵀ (p_j − pf_j))[d]`, i.e.
  `Gᵀ(S·u − F)` at d, the formula `reactions!` has after the A-40 fix (without ties it
  is `(S·u − F)[d]`, `postprocessing.jl:28-29`). The critic's A-40 fixture (supported
  master, rigid offset 0.5 m, 3 m column, load (1000, 0, −1000) N: reaction
  `(−1000, 0, 1000, 0, −3500, 0)` N, N·m) stays in T2.
  For a factor with `K_G`, reaction rows **include** the geometric-stiffness term:
  `R[r, :] = (Gᵀ (S + K_G) G)[d, dofs]` (Q13 decided), since the solved state is in
  equilibrium only with `S + K_G`.

### 2.3 The factor: validity, refactoring, ladder

> Superseded in part (A-82, user decision 12 Dec 2026, step 3 area B): there is no
> ladder. Every factor is Cholesky only; with a geometric stiffness a non-positive pivot
> throws `AsapAnalysisError(:indefinite)` naming the DOF, and `StiffnessFactor` has no
> `kind` field.
>
> Superseded in part (proposal 0060, edit tracking, approved 15 Dec 2026; Asap 0.7.0):
> the records below are deleted: the factor's `positions`, `spring_k`, `sections`,
> `eccentricities`, `link_state` and `free`, the geometry check `_check_geometry`, the load
> record and its replay, `model._spring_k`, `model._load_record` and the checked entry
> point `_model_path_state`. Each model has one edit log (`model._log`) counting the input
> writes at five levels (loads, values, geometry, full, topology). Inputs are written only
> by whole-field assignment (tuples and `_Frozen` vectors refuse in-place writes) and
> through the model's `ModelVector` containers, which copy the caller's vector on entry.
> `update!`/`process!` sync the levels they cover and refuse the rest, naming the edit.
> Every reader checks the log at its level (`_READERS`, src/Model/edit_log.jl), so an
> uncovered edit throws before any read; `StiffnessFactor`, `RecoveryMap`,
> `RigidLinkCondensation` and `FloorCondensation` keep a snapshot `edits` of the counts and
> refuse once the log moves past it. Readers of the solved state also require
> `|model._u_generation| == model._load_generation` (`_check_solved`; negative after a
> linked or P-Δ solve, which the sensitivities refuse). The generation checks, the refactor
> and the ladder text below otherwise stand. Direct field reads (`node.displacement`,
> `model.u`) are still not intercepted.

- **Generation, bumped at the writers** (B3). `model._stiffness_generation::Int` is new
  and is incremented unconditionally inside every function that writes `S` or the DOF
  set, not at call sites: `create_S!` (`stiffness_assembly.jl:6, 33, 75, 131`),
  `_assemble_S!` (`stiffness_scatter.jl:33, 46`, which `_update_S_values!` calls),
  `_assemble_springs!` (`spring_assembly.jl:34`, both the same-pattern branch at `:41`
  and the new-pattern branch), `_populate_DOFs_flat!` (`dof_indexing.jl:10`, reached by
  `process!` and `update_DOF!`/`updateDOF!`, `utilities.jl:82-88`). It is the existing
  load-generation mechanism (`_load_generation`, `load_assembly.jl:241`) applied to S.
- **Use-time checks** in `load_matrix`, `recovery_map` and `refactor!`, each throwing
  `ArgumentError` with the mismatch named: `f.model === model`;
  `f.generation == model._stiffness_generation`; `f.free == model._freeDOFs` exactly (a
  fixity swap keeps the length, so the length is not enough); every link's master and
  slave are the same objects with the same release tuple as in `link_state` (`RigidLink`
  is mutable, `rigidlink.jl:65-71`); link nodes must be model nodes
  (`_check_link_nodes`, A-8 1a), so the node-position check covers G's positions;
  every node position equals `f.positions` exactly and every spring's `stiffness` equals
  `f.spring_k`, and every frame element's
  `section` and `eccentricity` is `===` the one recorded in `f.sections` and
  `f.eccentricities` (both isbits, so `===` compares the values bit for bit)
  (O(nNodes + nSprings + nFrameElements), allocation-free). The section and
  eccentricity record is a user decision (5 Dec 2026, from the 1b critic review):
  assigning `element.section` or `element.eccentricity` changes the stiffness without
  writing S, so without `update!`/`process!` the factor and every result were silently
  of the old section; now `load_matrix`, the writer `solve!` and `refactor!` throw,
  naming the element. `update!`/`process!` reassemble S and bump the generation, and
  the next refactor refreshes the record. A fresh `factor_stiffness` has no record to
  compare with: it factors S as assembled.
  `spring.stiffness` is the spring's one stiffness record (A-41(g): the cached
  `Spring.K` is deleted); S, `:spring_force` and the equilibrium check read it, so an
  in-place edit is assembled by the next `update!`/`process!` and, like a section,
  refused by a factor recorded before it. The writer runs the same checks. A
  mismatch at an unchanged generation throws everywhere, the writer included: nothing
  refactors on a record mismatch, only after a generation change (below).
  `demands!` sees no model; it checks `m.generation == f.generation`, `m.dofs == f.dofs`
  and all sizes, so a map and a solution from different stiffness states cannot mix.
  Nothing refactors silently.
- **The geometry record (B2 of the second review; closes A-38).** `f.positions` is a
  content copy, not a stamp, so any node move after factoring is caught wherever the
  factor is used, whether or not `update!` was called. It lives in the factor (and, on the
  model path, in the writer's factor in the L-4 slot); the model holds no cache beyond the L-4 writer state (§5.2). It
  absorbs `AreaLoad._split_assembled` and the split fingerprint check
  (`tributary_conversion.jl:174-188`). A-38 sub-items:
  1. nodes moved without `update!`/`process!` leave P, lengths, LCS and
     `_elemental_loads` stale with no error: covered for every pure call, the writer and
     the model-path readers (`get_elemental_loads(model)`, `ElementInternalForces(el,
     model)`, `element_*_deflections`), all through the checked entry point below;
  2. `_split_assembled` replaced by the model's record: covered (field deleted, 3b);
  3. `with_releases(…; load_cases)` dead end: covered. The copy's AreaLoads no longer
     carry a split built on the original's beams (`release_copy.jl:73`), so the copy
     builds its own from its own geometry and its own record;
  4. `_tributary_split!` docstring: moot (deleted in 3b).
  Not covered: direct reads of result fields (`node.displacement`, `element.forces`,
  `model.u`) after a move; no check can intercept a field read. So: closes A-38 except
  direct field reads.
- **Geometry check before a new record** (third review, B1). `update!(; values_only =
  true)` recomputes K through `global_K!` but skips `lcs!`/`length!`
  (`model_updates.jl:160-168`) and still bumps the generation, so a node move followed by
  `values_only` would get a fresh record over stale element geometry. `factor_stiffness`
  and `refactor!` therefore run `_check_geometry(model)` before recording positions: for
  every frame element and every truss element (`TrussElement` is not a `FrameElement`,
  `elements.jl:12, 125`, and `update!(::TrussModel; values_only)` also runs `global_K!`
  over stale `length`/`R`, `model_updates.jl:257-262`), `length(el) == el.length` and the
  full frame `_lcs_unit(local_x(el), el.Ψ) == el.LCS` (`utilities.jl:52, 75`; all three
  axes, so an edited `Ψ` is caught, where `_check_beams_processed` compares only
  `LCS[1]`, `tributary_conversion.jl:218`); no `iszero(el.length)` skip, so an element
  never processed throws at factor time; for every shell, `_shell_axes(_shell_positions(el)...)` against the stored
  `area`, `LCS` and `ecoords_e` (`shell.jl:724-730`). Any mismatch throws with the
  element named; the factor is not built. `_check_geometry` absorbs
  `_check_beams_processed` (`tributary_conversion.jl:214-228`): one check, which the
  split builder (3b) calls on its beams.
- **Model-path readers: one checked entry point** (third review, S1, S3). After piece 2
  every model-path reader calls `_model_path_state(model)` once per public call (loops
  inside take the checked state, so the O(nNodes) check is not per element). It: (1) with
  a factor in the L-4 slot, runs that factor's use-time checks above against the model;
  (2) with the slot empty (legacy calls `get_elemental_loads` before any solve), runs
  `_check_geometry(model)`; (3) in both cases replays the load record with
  `_check_load_record(model)`, the replay half of `_check_stored_loads` split out
  (`sensitivity.jl:635-639`, against what `_record_loads!` wrote, `load_assembly.jl:348`),
  so a load edited after assembly throws; (4) only for readers of `u` or element forces,
  checks `model._u_generation == model._load_generation` (the other half,
  `sensitivity.jl:631-634`), so a `loads_only` update followed by a displacement read
  throws, while load-only readers (`get_elemental_loads`, `frame_loads_by_element`) work
  before any solve. `_check_stored_loads` stays the two halves together for the
  sensitivities, which from 1c take the factor and also reject a factor with links or
  `K_G` through it (`f.links`, `f.has_geometric`) rather than through the `u` stamp.
  Extensions: `_fp_load!(::AreaLoad)` (`load_assembly.jl:316-323`) records `axis`
  (missing today; the split depends on it, `tributary_conversion.jl:10`);
  `_load_record`, `_load_generation` and `_u_generation` are added to `FrameModel` and
  `TrussModel` (today only `Model` and `ShellModel` hold them, `mixed_model.jl:52-54`,
  `shell_model.jl:33-35`), so `_mark_u_solved!` has one method; the writer stamps `u`
  after every solve, linked included (today skipped with ties,
  `load_assembly.jl:357-358`, which as is would make every read after a linked solve
  throw). **Load geometry outside the model**: an `AreaLoad`'s shells on a `FrameModel`
  are not model elements and their nodes need not be model nodes (the centre node in
  `test_areaload_member_forces.jl:62-68`), so the position record cannot see them.
  Chosen: `_fp_shells!` (`load_assembly.jl:324-329`, today id and `area` only) also
  records each shell's node positions, so a moved load-geometry node fails the load
  replay; and at assembly a `distribute_to` or `interior_beams` element that is not the
  model's own (identity against the model's frame-element list: `model.elements` on a FrameModel, `model.frame_elements` on a mixed `Model`, `mixed_model.jl:27`) throws. Why: throwing on foreign
  shell nodes would reject supported fixtures, while a beam outside the model has no
  place in its results (today only a range check, `elemental_load_index.jl:35-38`).
  Readers routed through it:
  `get_elemental_loads(model)` (`elemental_load_index.jl:25-41`);
  `ElementDisplacements(el, model)` (`displacements.jl:315, 369`); `ulocal`
  (`displacements.jl:253`); `uglobal(element, model)` (`displacements.jl:275, 283`);
  `displacements(model, increment)` (`displacements.jl:443, 458`, checked once, then the
  per-element loop); `ShellDisplacements(model)` (`shell_forces/displacements.jl:24, 28`)
  and the `Displacements(model)` dispatch (`shell_forces/result_dispatch.jl:89, 93`); `ElementInternalForces(el, model)` and the grouped
  `ElementInternalForces` (`grouped_results.jl:6`); the `InternalForces` dispatch
  (`result_dispatch.jl:22-48`); `frame_loads_by_element` (`displacements.jl:630`) and so
  `element_deflection_profiles`/`element_max_deflections`; `ShellInternalForces(model)`
  (`shell_forces/recovery.jl:175, 179`); `bending_moments(model, …)`
  (`shell_queries.jl:222-350`); `post_process!` (`postprocessing.jl:167`); the drift
  adapters.
- **Refactor.** `refactor!(f, model; geometric_stiffness)` rebuilds G from the current
  links and K as in `factor_stiffness`; if `colptr`/`rowval` equal the stored copies and
  `f.kind == :cholesky`, it calls `cholesky!(f.factor, K; check = false)` (symbolic
  reuse, `factorization_cache.jl:74`), else it runs the ladder fresh; then it refreshes
  `generation`, `free`, `link_state` and the pattern. `refactor!` on a `has_geometric`
  factor with `geometric_stiffness = nothing` (or the reverse) throws (S7).
  **Demands from a `K_G` factor superpose only under that frozen `K_G`** (S7): they are
  linear in the loads for a fixed `K_G`, not across a change of axial forces.
- **A-18 "refactor skipped when no stiffness-relevant size changed."** The caller skips
  both `update!` and `refactor!`; the generation then still matches. Any write to S forces
  a refactor before use. The exactness test (skipped vs refactored) is A-18's.
- **One ladder** (superseded: Cholesky only, register A-80b). `_factor_ladder(K::Symmetric) -> (factor, kind)`: `cholesky(K; check =
  false)`, then `ldlt`, then `lu(K.data)`, with today's warnings and LU residual
  spot-check (`factorization_cache.jl:87-107`). Policy unchanged in A-8 (Q11 decided);
  `kind` is recorded. **A-10 hook:** the ladder is the one place a non-SPD K is seen; A-10
  (after A-8/A-9, Q14 decided) adds "name the unrestrained DOFs" there using `f.dofs`.
- **Logging.** `factor_stiffness`/`refactor!` emit the existing `:factor`/`:refactor`
  events (`analysis_log.jl:58`). The non-atomic global `_N_FACTORIZATIONS`
  (`factorization_cache.jl:62`) is deleted; it is read by `test_drift_participation.jl:
  121-124` in Asap and by 27 lines in 12 menegroth runner files (§5.3), which move to log
  events.

### 2.4 The recovery map R and the load term C

**Rows** (one force-row kind, Q5 decided):

| `quantity` | `k` | Row means | Source kernel |
|---|---|---|---|
| `:u` | 1–6 (1–3 for `TrussModel`) | nodal displacement, m or rad | `u = G·U` (`rigidlink.jl:395-401`) |
| `:reaction` | 1–6 (1–3 truss) | reaction at a fixed DOF, N or N·m, support on structure | `Gᵀ(S·u − F)` (§2.2) |
| `:spring_force` | 1–6 | force spring `target` exerts on the structure, `−k_k·u_k`, same convention as `:reaction` | `Spring.K` (`spring.jl:55-60`) |
| `:P, :Vy, :Vz, :T, :My, :Mz` | 0 | internal force at `x = ξ·L`; end forces are the rows at `ξ = 0` and `ξ = 1` | `ElementInternalForces` (`force_analysis/recovery.jl:50-80`) plus torsion |
| `:deflection` | 1–3 global X, Y, Z; 4–6 local x, y, z | member displacement at `x = ξ·L` (m) | `ElementDisplacements` (`displacements.jl:325-345`) |
| `:Nxx … :Qyz` | 0 | ShellTri3 centroid resultant, N/m or N·m/m | `ShellInternalForces` (`shell_forces/recovery.jl:67-106`) |

Conventions follow the existing kernels; no sign is changed. Points that need stating:
- **Torsion is new**: `T(x) = −f̃₄` (the masked local `R·K·u_e` entry 4), constant along
  the member, since Asap has no member torque loads (`LineLoad`/`PointLoad` carry forces
  only). Sign decided (Q15): same pattern as `P = −f̃₁` (`recovery.jl:58`). It is zero
  by construction for `FixedFree`, `FreeFixed` and `FreeFree`, whose local K carries
  `G = J = 0` (`K.jl:349-353`).
- **End forces vs samples** (Q5): today's end forces `R·(K·u_e + Q)` (unmasked, with
  `Q`) and the samples at `x = 0, L` (masked, with `accumulate_force!`, whose fixed-fixed
  formulas include the end values, e.g. `MLine_fixedfixed(w, L, 0) = −wL²/12`,
  `force_functions.jl:79-83`) are expected to agree up to the known sign map (start:
  `P = −f₁, Vy = f₂, Vz = f₃, My = −f₆, Mz = f₅`, `recovery.jl:58-72`; at the far end
  the node-force signs flip). Piece 2 proves this numerically for every release type and
  every member-load type (test T2-ends). Any entry that does not agree is reported as a
  **named result change** for the user before the merge; nothing is "fixed" silently.
  `post_process_elements!` stays as the one internal end-force kernel because geometric
  stiffness reads `element.forces[1]` (`geometric_stiffness.jl:153, 515`); it is not a
  row kind.
- **Shear at a point load** is the value just right of the load (`VPoint_*`, e.g.
  `force_functions.jl:297`: `x < a ? … : …`). Rows at `ξ` equal to a point load's
  position get that value; this is documented on `RecoveryRow`.
- **Eccentric members** (`has_eccentricity`, `K.jl:368-372`; Q16 decided: rows give
  member-end forces). `element.K = Teᵀ K_l Te`, so `R·element.K·u_e` is the force at the
  nodes; a released end's rotational entries there are physically non-zero (`e × V`).
  Rows give the forces at the member ends on the offset member line,
  `f_m = K_l·Te·R·u_e`, with `K_l` and `Te` recomputed by the existing `_frame_local_K!`
  (`K.jl:344, 349`) and `eccentricity_transformation!` (`K.jl:216`), no new formula
  (equivalently `Te⁻ᵀ·R·element.K·u_e`; `Te` is unit upper-triangular, identity plus the offset blocks above the diagonal, `K.jl:216-238`, so `Te⁻ᵀ` exists and is exact);
  the member-load terms `q` enter as for any member. `element.forces` stays nodal
  (geometric stiffness reads it). T2-ends asserts, on eccentric released fixtures and in
  element-local coordinates: `element.forces − R·Q = Teᵀ·(f_m − q)` to rounding; the
  released member-end moments of `f_m − q` are exactly 0; `element.forces[1] == f_m[1]`
  (axial unchanged, so `K_G` is unaffected). Deflection rows on eccentric members use
  `Te·R·u_e` (displacements of the member line), a named result change. Reaction rows
  stay nodal; a member-end row is compared with a reaction only after `Teᵀ`.
  Member loads enter F as `RᵀTeᵀq` (A-41(d), baseline like A-40; at 6247fbe `Rᵀq`,
  `load_assembly.jl:62, 78, 94`, which gives an offset cantilever a support torque of 0
  instead of `w·L·e`); A-41(d) must cover all three `ElementLoad` assembly paths,
  `populate_load!(::FrameModel, …)` (`:58`), `(::Model, …)` (`:74`) and
  `(Pf::Vector, …)` (`:90`, the path `create_F` and `load_matrix` use), so the equilibrium oracles hold for eccentric members with
  resultants on the offset member line. **Axial offsets** (`e_f1_1` or `e_f1_2 ≠ 0`,
  `K.jl:208-209`; user decision): force and deflection rows on such members throw,
  naming the element, until rigid end zones are defined.
- **Deflection** (Q5 decided, for accurate rendering): linear in `u_e` (`unodal` with
  `release_end_rotations!`) plus in-span sag from member loads (`accumulatedisp!`), which
  goes in C. Existing behaviour kept: the sag is transverse only (`Dy`, `Dz`); there is
  no axial in-span term.
- **Shells** (Q6 decided): centroid rows only; point values are caller-side weighted
  sums of centroid rows. `CompositeShellTri3` rows throw until A-20.
- **Modal use** of R: `R·Φ` is valid only when `f.dofs == model._freeDOFs` (no ties, no
  hold), since mode shapes are over free DOFs; otherwise `ArgumentError`.

**Every recovery is affine in (u, loads) and separable**, so for basis column j,
`demand = R·U[:, j] + C[:, j]`:
- sampled forces: masked `R·K·u_e` field plus `accumulate_force!` per member load;
- deflections: `unodal(u_e)` plus `accumulatedisp!` per member load;
- reactions: `Gᵀ S G·U` plus `−Gᵀ(p − pf)` at the fixed DOF;
- displacements, spring forces, shell resultants: linear, `C = 0`.

**`R·U` alone misses the member-load terms** (midspan moment, shear, end forces of every
loaded beam, in-span sag, reactions under loads at supports). C carries them; T2's
planted mutation (drop C) must fail.

**Construction (no new formulas).** Piece 2 merges every copy listed in §1 (four
sampled-force, four deflection, three shell) and makes `unodal` take `u_e` instead of
reading `node.displacement` (`displacements.jl:44`, used at `:331`); the kernels take an
element-DOF vector, a load list and explicit scratch (not the `threadid()` pools
`_SHELL_FORCES_WS`, `shell_forces/recovery.jl:58`, `_MOMENT_WS`; S3):
`_internal_forces!(out, el, u_e, loads, xs, ws)`, `_deflections!(out, el, u_e, loads,
xs, ws)`, `_shell_resultants!(out, el, u_e, ws)`. Then:
- **R block of element e** = the kernel on each unit vector `e_k` of the element's DOFs
  (12 frame, 6 truss, 18 ShellTri3) **with no loads**, giving coefficients `c_k`; the row
  is `Σ_k c_k · Gs[gid_k, :]` with `Gs = G[:, dofs]` (or the selection of `dofs`). Exact
  in real arithmetic because the kernel is linear once the load term is removed; in
  floating point the sums are reordered, so `R·U` matches the kernel to the snapshot
  tolerances, not bitwise.
- **C** = the kernel with `u_e = 0` and column j's loads on e.
- R is assembled from COO triplets filled in row order: deterministic layout.

**Rebuild rule.** R holds `K_e`, `R_e`, `L`, E, I, t, ν; C holds `q(load)` and the sag,
so it depends on A and ρ for `GravityLoad` (read at assembly) and on E, I for
deflections; `SelfWeight` froze `ρ·t·g` into a pressure when it was built
(`loads.jl:424-429`), so its C does not follow a later thickness change unless the
load is rebuilt. R and C must be rebuilt after any size or geometry change; only the
pattern is fixed per mesh (0010 §3 amendment 2). A value-only refresh into the fixed
pattern is not built; A-18 measures whether it is needed. If an element's stiffness is
changed by `global_K!` without `update!`, S, the factor and R disagree; that is the
existing `stale_frame_elements` hazard (`model_updates.jl:282`) and A-38's domain, not
checked per element here.

**`load_envelopes` (A-19)**: deleted with `ForceEnvelopes` (`envelopes.jl:1-94`,
exports `Asap.jl:341, 343`). Envelopes are extrema over columns of `D·W`, taken by the
core per check (0008 D68). `moments!`/`shears!` (`envelopes.jl:106-127`) stay.

### 2.5 Rigid links in the one path

Links enter only through `G` held in the factor: K is `(Gᵀ S G)[dofs, dofs]`, F is
`(Gᵀ f)[dofs]`, slave displacements are `G·u`, R rows are composed with `G[:, dofs]`,
reactions use `Gᵀ` (as `reactions!` after A-40). No separate rigid-link solve. Modal,
buckling and P-Δ read the same `G` (proposal 0061 §3.1, piece 5): `(TᵀST, TᵀMT)`,
`(TᵀST, TᵀK_G T)` and the exact `T_fᵀK(λ)T_f`, `Tᵀ(S + K_G)T` per P-Δ iteration, with
`φ = Tφ_r`, `u = T u_r`; their omission of the link's own second-order term
`½(f rᵀ + r fᵀ) − (f·r)I` is measured in the 0061 merge C report (Q2). The `K_G` and frame-only
variants are inputs to `factor_stiffness`, so `RigidLinkFactorCache` becomes "the caller
holds one `StiffnessFactor` per variant". The condensation keeps its Schur algorithm and
takes `K_II` from `_factor_stiffness(…; hold = masters)`; `RigidLinkCondensationCache`
and `_factor_internal_block` go; `RigidLinkCondensation.fact_II` holds a
`StiffnessFactor` (L-7). It is deleted with legacy only after a re-check at M3, since
0008 D69 (per-region retained nodes) may need a condensation of this kind (Q8).

### 2.6 Tangents (fit only; nothing built here)

0009 D72-D73 and `derivatives_plan.md` §2:
- `dU/dp_j = f \ (dF_j − dK_j·U)`, `length(dofs) × nb` per partial, same factor. With
  links, `dK_j → (Gᵀ dK_j G)[dofs, dofs]`; the sensitivities still refuse a tied factor
  (A-8 does not lift that).
- `dD/dp_j = R·dU_j + dR_j·U + dC_j`. `dR`, `dC` need the recovery kernels generic in `T`
  (they are `Float64` today: `ElementProps`, `force_analysis/types.jl:33-39`), so they
  are a later register row (piece 6), scheduled with A-14 / the first L2 service.
- Adjoint (D73): `λ = f \ (Rᵀ w)` on the same factor (K symmetric).
- Piece 1c: `displacement_tangent`/`displacement_adjoint` (`sensitivity.jl:708, 736`)
  take the factor and `u` explicitly instead of reading `model._factorization` and
  `model.u` (`:667-676`); no adapter (menegroth has no callers). They never read the
  writer cache (S9).

### 2.7 A-9: no hidden state, threads, batching, determinism

- **No writes.** The pure functions read the model and loads and write only their
  outputs (and the scoped analysis log). Hidden writes on today's paths that the pure path
  avoids: the `model._elemental_loads` cache (`elemental_load_index.jl:64, 81`; the pure
  path uses the `(loads, n)` method after the S4 checks); the tributary pressure write and
  split rebuild (`load_assembly.jl:117-120`, `tributary_conversion.jl:174`; unreachable
  before 3b because of S5, and removed by 3b); `stale_frame_elements` (`model_updates.jl:282-292`; not called); the
  `threadid()` scratch pools (S3, explicit scratch instead).
- **Thread safety.** `solve(f, F)` only reads `f.factor`. In the Julia 1.12.4 stdlib the
  CHOLMOD `Common` is task-local (`SparseArrays/src/solvers/cholmod.jl:176-181`); the
  UMFPACK solve runs under the factor's lock (`umfpack.jl:660`) and its workspace is
  fetched under the same lock (`umfpack.jl:266-267`), so concurrent LU solves are
  serialised. Verified by T4, not assumed. `refactor!` mutates `f`; no task may solve on
  `f` while it is refactored (MenegrothAnalysis refactors between rounds).
- **Batching.** Same K: one factor, the batch is more columns of F (0010 D78 keeps the
  batch in the weights). Different K: one `StiffnessFactor` per K; independent objects,
  may be built on separate tasks. No stiffness-scaling API. **One model per concurrent
  stiffness state** (user, 7 Dec 2026, A-9 note G3): a factor reads its model's `S` and a
  size change writes the model (`update!`), so two stiffness states in use at once need
  two models; on one model, `update!` → `refactor!` → solve run in sequence.
- **Determinism (A-12).** F columns are independent; R is assembled in row order; T1
  records whether column j of `solve(f, F)` depends on `nb`, and T4 asserts column j of
  `R·U` does not. BLAS is pinned to one thread in the engine and in CI (Q9 decided), and
  A-12 adds one leg at another BLAS thread count to show the pin is what makes results
  identical.

## 3. Amendment to 0010 §3 (user, 4 Dec 2026)

1. **Demands are affine: `D = R·U + C`.** C stays inside Asap's `RecoveryMap`; the
   core's `DemandSet` stores D.
2. **R and C depend on stiffness and geometry,** not only the mesh: rebuilt after a size
   change; the pattern is fixed per mesh.
3. **U's rows are the solve DOFs** (free minus rigid-link slaves); slave displacements are
   rows of R.

The menegroth side records the amendment in 0010 (piece 0).

## 4. New mechanism

Two new pieces: `StiffnessFactor` and `RecoveryMap` (R and C). The pure solve
(`load_matrix`, `solve`) is an instance of existing mechanisms (load kernels and one
multi-RHS back-substitution, as `load_case_solves.jl:63` already does).

**Factor object: existing mechanisms tried.**
- *The model's cache*: hidden state on the model; two batch entries or tasks with
  different K cannot each hold a factor of one model; the rigid-link path puts a factor of
  another matrix in the same slot. Fails 0010 §3.4 and A-9.
- *`RigidLinkFactorCache` / `RigidLinkCondensationCache`*: caller-owned (the precedent),
  but a `Dict` keyed by a hash that includes `objectid`, SPD only, one variant each. The
  new object is these generalised, the dictionary removed, the key replaced by exact
  pattern copies (S13).
- Absorbs: the three holders and the seven ladders; and, through its geometry record
  (an exact copy of node positions, not a new mechanism but a field of the factor), the
  split's `_split_assembled` flag and fingerprint check, and the A-38 stale-geometry gap.

**Recovery map: existing mechanisms tried.**
- *`post_process!` / `ElementInternalForces` per case*: reads `model.u` or
  `node.displacement`, writes `element.forces` and node fields; not at requested rows;
  combinations need a recovery per combination, not a product (0008 D68).
- *`load_envelopes`*: broken, mutating, and envelopes are the core's (D68).
- *`drift_participation`'s virtual fields* (`drift_participation.jl:111`): one
  back-substitution per output functional; participation, not recovery.
- Absorbs: `load_envelopes` + `ForceEnvelopes`, the per-case recovery loops, and forces
  one kernel per quantity.

**Before / after** (functions or methods doing each job):

| Job | Before | While legacy lives | After L-3 |
|---|---|---|---|
| Factor holders | 3 | 1 (+ L-4 writer slot, §5.2) | 1 (L-4 retired with L-3) |
| Cholesky/LDLᵀ/LU ladders | 7 | 1 | 1 |
| Linear-static solve bodies | 9 | 2 (pure `solve`, writer `solve!`) | 1 |
| Load-case solve entry points | 9 | 2 adapters (`solve!(model, L)`; `solve(model, L | cases[, links]; …)`) | 0 |
| Drift / linear-response entry points | 2 | 2 core (explicit factor) + 2 adapters | 2 |
| RHS drivers for external load sets | 3 `create_F` | 1 `load_matrix` | 1 |
| Reaction kernels | 4 | 1 | 1 |
| End-force kernels | 3 | 1 (internal; geometric stiffness, writer) | 1 |
| Sampled-force kernels | 4 | 1 (with torsion) | 1 |
| Member-deflection kernels | 4 | 1 | 1 |
| Tributary split holders | 1 (cache on `AreaLoad`, with `_split_assembled` logic) | 1 (`TributarySplit`, caller-held) | 1 |
| Shell-resultant kernels | 3 | 1 | 1 |
| Envelope functions | 1 (broken) | 0 | 0 |
| Recovery-map builder | 0 | 1 | 1 |
| **Total** | **53** | **18 (+ L-4: 1 slot, 1 relabelled cache, 1 conditional cache)** | **13** |

New jobs not counted (each is one function with no predecessor): `demands!`,
`full_displacements`, the `:spring_force` row, `tributary_split`, `_writer_factor!`,
`_model_path_state`, `_check_load_record` (split out of `_check_stored_loads`), and
`_check_geometry` (replaces `_check_beams_processed`, net zero).
Also excluded: `solve_condensed` and `RigidLinkCondensation.fact_II` (legacy
lateral, L-7; `fact_II` becomes a `StiffnessFactor`), `condense_floor`'s factor and cache
(a different operation with its own loud failure).

**Public API change.** Removed exports: `RigidLinkFactorCache`,
`RigidLinkCondensationCache`, `factorize!`, `clear_factorization!`, `ForceEnvelopes`,
`load_envelopes`, and (piece 3) `create_F` if exported. Added: `StiffnessFactor`,
`factor_stiffness`, `refactor!`, `load_matrix`, `full_displacements`, `RecoveryRow`,
`RecoveryMap`, `recovery_map`, `demands!`, `TributarySplit`, `tributary_split`, and
`solve(::StiffnessFactor, …)`.

**Cost.**
- *Code.* Deleted: `factorization_cache.jl` (343 lines), `load_case_solves.jl` (164),
  `linear_static.jl` (115), `_solve_static!` (`model_updates.jl:1-86`),
  `envelopes.jl:1-94`, `load_vector_creation.jl` (59). New: `linear_solve.jl`,
  `recovery_map.jl`, `legacy_writer.jl`. Planning limit, checked at the lean pass: `src/`
  net line count goes down.
- *Speed.* Same CHOLMOD calls; P-Δ gains symbolic reuse across iterations. R build: one
  kernel call per element DOF per touched element; `demands!`: `nnz(R)·nb` multiply-adds
  plus C. A-18 measures; `benchmark/` gets multi-RHS back-substitution, R build and
  `demands!` entries; nothing may get slower.
- *Tests.* §6; existing factor-cache, rigid-link and load-case tests ported with their
  assertions unchanged except the named result changes (P-Δ displacements and
  reactions, any T2-ends finding).

## 5. Migration

### 5.1 Asap `src/` callers

| Caller | Becomes | Piece |
|---|---|---|
| `solve!` ×4, `_solve_static!` ×4, rigid-link `solve!` | one writer `solve!(model[, links]; reprocess, postprocess)` in `legacy_writer.jl` | 1b |
| `solve(model, L)`, `solve(model, cases)`, `solve(model, cases, links; …)` | one adapter returning today's vectors; `factor_cache` → `factor::Union{Nothing, StiffnessFactor}`; with `geometric_stiffness` it refactors on every call, as today's cache does (`factorization_cache.jl:244-245`) | 1b |
| `solve!(model, L)` ×3 | one writer method | 1b |
| `factorize!`, `clear_factorization!`, `_get_factorization`, `_get_reduced_factorization!`, `_N_FACTORIZATIONS` | deleted | 1c |
| `drift_participation`, `linear_response` (`drift_participation.jl`) | core methods take a `StiffnessFactor`; the keyword forms `(model, V; links)` become adapters in `legacy_writer.jl` using the writer slot (S9) | 1c |
| sensitivities | explicit factor and `u` (§2.6) | 1c |
| `build_condensation` | `K_II` from `_factor_stiffness(…; hold)` | 1c |
| `solve_pdelta!` (`pdelta.jl:114, 193`) | `factor_stiffness(model; geometric_stiffness = Kg)` once, `refactor!` per iteration (Q7 decided); its writer reactions already add `(Kg·u)[fixed]`: done by A-40 (Register A-41(f); Q13), so 1d moves only the solve onto the factor; the named result change is the P-Δ displacements | 1d |
| `populate_load!(model, ::AreaLoad)`, the split cache (`tributary_conversion.jl:174-208`), `_push_member_loads!`/`get_elemental_loads` (`elemental_load_index.jl:25-41`), `frame_loads_by_element` (`displacements.jl:630`), `sensitivity.jl:528-531`, `setproperty!(::AreaLoad)` (`loads.jl:287-294`), `release_copy.jl:73` | per 3b (§7): splits built under the geometry record; cache fields and pressure sync deleted | 3b |
| `create_F` | deleted after its legacy callers move (§5.3) | 3 |
| `load_envelopes` | deleted | 3 |
| `condense_floor` | unchanged | — |

> 17 Dec 2026, proposal 0062: `solve_pdelta!` keeps this factor-and-refactor shape; the
> `K_G` it passes is the exact increment ΔK(N) and its right-hand side is P − Pf(N) (member
> loads at Q(N)). Its reactions and end forces read the same ΔK (A-469). A factor built with
> a caller's `K_G` refuses `:cut` and member force rows (0062 Q5); second-order demands and
> their derivatives come from the P-Δ state (`pdelta_demand_tangent` / `_adjoint`).

### 5.2 The thin writer and its deletion (register L-3, L-4)

Asap is a submodule of menegroth (`external/Asap`), so the trigger is stated in the
register, row **L-3**, with two conditions: (1) legacy is deleted from menegroth, and
(2) no non-legacy caller is left in Asap. `legacy_writer.jl` opens with a header naming
L-3 and saying new code (engine, MenegrothAnalysis, Asap tests written after A-8) must
not call it. (`solve_pdelta!` and `solve_buckling!` left the writer with A-14.)

It holds: `solve!(model; reprocess, postprocess)`, `solve!(model, L)`, the
`solve(model, L | cases; …)` adapter, the drift/linear-response adapters,
`_writer_factor!(model)` and the slot `model._factor::Union{Nothing,
StiffnessFactor}` (L-4, below). Since proposal 0061 (Asap 0.8.0) every one of them reads
the model's links (`model.links`, reduction `model._T`); none takes a `links` argument.
L-4 allows writer
functions to return the factor to their caller. The writer: `process!` if asked
(today's `Q` reset, `linear_static.jl:13-17`; `reprocess = false` by default, with or
without links since 0061); `_writer_factor!` takes the slot and refactors it
after a generation change (a link edit is one); any other use-time mismatch
at an unchanged generation (moved node, edited spring, changed link) throws (§2.3); F from the model's
assembled `P`/`Pf` exactly as today (`P[idx] − Pf[idx]`, `P[idx]` for shell and truss,
`(Gᵀ (P .− Pf))[dofs]` with ties); `U = f.factor \ F` on a vector; `model.u` (padded,
`G·u` with ties), `compliance`; `_mark_u_solved!` only without ties, as today;
`post_process!`. These are today's operations in today's order (with `reactions!` as
fixed by A-40), so results are bitwise those of the A-40- and A-41(d)-fixed head.

**L-4 writer state** (user decision, 4 Dec 2026; register §9 L-4): the slot
`model._factor`; `model._elemental_loads`, moved under the writer (relabelled, not
removed); and, only if 3b's speed measurement needs it, a split geometry cache keyed by
the geometry record. Written only by the writer; read by the writer, the adapters and the
model-path readers, every read through the checked entry point (§2.3: geometry and load
records). Count: +1 slot, +1 relabelled cache, +1 conditional cache. Allowed
invalidations (resets to `nothing`, not writes of content): the `process!`/`update!`
resets (`processing_pipeline.jl:26, 71`; `model_updates.jl:178, 217`) and
`_invalidate_parametric_caches!` (`parametricprocessing.jl:326`); the resets in
`load_case_solves.jl:116, 129` go with that file (1b). The exported
`clear_elemental_loads!` (`elemental_load_index.jl:109-110`) is deleted with its export
(`Asap.jl:344`): no caller in Asap's tests or menegroth, and the checked entry point makes
a manual invalidation unnecessary. Legacy writes of the state are in §5.3. L-4 retires
with L-3: the writer state is deleted with `legacy_writer.jl`.

**Allow-list** (CI grep like `test_no_bare_ustrip.jl`; may only shrink): calls to the
writer from `src/` outside `legacy_writer.jl` are allowed only from
`dispatch.jl` (`:static` at `:64` and `:all` at `:97`), `Base.copy(::TrussModel)`
(`utilities.jl:162`), `load_envelopes` (`envelopes.jl:27`, until piece 3) and the
condensation (L-7). `solve_pdelta!` and `solve_buckling!` left the list with A-14: their
first-order solve is `_first_order_state!` (`buckling.jl`) on `factor_stiffness` /
`solve(f, F)`. The rigid-link `solve!` fallbacks
(`rigidlink.jl:193, 200`) disappear into the writer in 1b. The list is checked at every
piece (entries by function, since line numbers move).

### 5.3 Legacy surface (grep, 4 Dec 2026; StructuralSizer, StructuralSynthesizer, StructuralStudies, scripts; comment lines excluded)

| Use | Count | Becomes | Piece |
|---|---|---|---|
| `solve!(` | 188 lines, 95 files (97 are `solve!(model)`; includes other packages' `solve!` methods and `pokertable/model.jl:228` `solve!(model, top.links; reprocess = true)`) | writer, unchanged | 1b |
| `Asap.solve(` (cases, links, and single-vector `solve(model, L)` in `composite/subdivision.jl`, `payloads.jl`, `test_composite_context.jl`) | 53 lines, 29 files (55 / 30 with the `ASAP.` alias) | adapter, unchanged | 1b |
| `RigidLinkFactorCache`/`RigidLinkCondensationCache`: `story_pdelta.jl:296-356` and callers `ordinary_wall_stage.jl:1006-1024`, `interactive_checks.jl:469-485, 606-621`, `dual_frame_checks.jl:512-536`; runners `test_rigidlink_factor_cache_phase2b.jl` | about 6 files | hold `StiffnessFactor`s per variant, passed as `factor` to the adapter (S11: in 1b, where the adapter exists) | 1b |
| `model._factorization` read/written: `core/snapshot.jl:186-195`, `story_shell_service.jl:683-690`, `efm/cache.jl:135`, `test_story_shell_beams.jl:188-195, 616-624`; runners `diag_not_spd.jl`, `check_asap_fast_update.jl`, `bench_asap_fea_slab.jl` | 4 library/test files + 3 runners | `model._factor` (L-4) | 1b |
| `model._elemental_loads` written: `core/snapshot.jl:187-196` (saved, set to `nothing` around `deepcopy`, restored; same for `_factorization`), `story_shell_service.jl:684-691` (same pattern), `composite/subdivision.jl:169` and `test_wall_story_cuts.jl:201` (reset after editing `model.loads`) | 4 | snapshot and shell service: the same save/clear/restore of the L-4 state (`_factor`, `_elemental_loads`, split cache), an allow-listed legacy write; the test (`process!` follows at `:202`): reset dropped; subdivision: reset dropped and its callers checked in 1b for a re-assembly before any read (without one, the load-record replay throws, naming the load) | 1b |
| `Asap._get_factorization`: `flat_plate/analysis/fea/load_cases.jl:362`; `bench_asap_fea_slab.jl:78`; `diag_not_spd.jl:186` (an `@eval` override) | 3 | `Asap._writer_factor!(model)` then `Asap.solve(f, x)`; the override runner is retired | 1b |
| `_N_FACTORIZATIONS` | 27 lines, 12 runner files | `:factor` log events | 1c |
| `drift_participation`/`linear_response` keyword forms: `drift_governor.jl:202, 242`, `selfweight_coupling.jl:263`, `size_struts.jl:328`; tests and 2 runners | 4 library files, 18 lines in all | adapters, unchanged | 1c |
| Load-set reactions: `_service_reactions` (`foundations/demands.jl`), `_case_reaction_vector` (`lateral/foundation_reactions.jl`, also called by the wall cuts in `wall_cuts.jl` with `links = nothing`), their tests; the `diag_beam_deflection.jl` runner | 2 library files, 2 tests, 1 runner | `_case_reaction_vector` computes `(Gᵀ (S u − (P − Pf)))[d]` at the fixed DOFs with `Asap._basis_rhs!` (`P − Pf`), `Asap._build_rigidlink_reduction` (`G`) and `Asap._restrained_rows!`, and `_service_reactions` calls it; no factor is built, because the wall cuts pass no links for a `u` solved with links, and a factor of the unlinked model is singular (a story master tied only by links is an unconnected free node; `test_story_pdelta.jl`). `Asap.reactions` (added by A-40 for this one caller) is deleted; the runner uses `load_matrix` | 3 |
| `build_condensation`/`solve_condensed` | 3 library files + 1 runner | unchanged API (L-7) | 1c |
| `post_process!` 7 lines/6 files; `ElementInternalForces` 14/9; `node.displacement` 45 lines | | unchanged | — |
| Beam-distributed AreaLoads built by legacy (`load_routing.jl:660`) | constructor unchanged | unchanged | 3b |
| `get_elemental_loads` / `element_*_deflections` callers | 18 StructuralSynthesizer `src` files | unchanged API; now throw on moved nodes (record check) as they do today on a moved split | 3b |
| `factorize!`, `clear_factorization!`, `load_envelopes`, `displacement_tangent`/`adjoint` | 0 | — | — |

Legacy files that change are edited in the same piece as the Asap change, with the legacy
tests and the 94-file comparison run.

## 6. Tests

Each must be able to fail; each piece shows its planted mutation failing.

- **T1 multi-case vs looped single-case** (Q1 decided): column j of `solve(f, F)` against
  `solve(f, F[:, j])` to the snapshot primary tolerance (1e-12 relative, per entry and
  array-wide, `snapshot/TOLERANCES`). Piece 1b records the measured difference and
  whether column j depends on `nb`. The writer path is asserted bitwise today's.
- **T2 recovery, against independent oracles.** Not only "R·U + C equals the kernel
  it was built from":
  - equilibrium residual on every fixture: Σ reactions + Σ spring forces + Σ applied
    loads = 0, forces and moments about the origin (A-11's helper when it lands, a test
    helper until then);
  - closed forms (SI fixtures, hand values in the test with their source): fixed-fixed
    beam under UDL, end moments `wL²/12` and midspan `wL²/24`; propped cantilever under
    UDL, fixed-end moment `wL²/8` and reaction `5wL/8` at the fixed end; cantilever with an
    end point load, root moment `PL` and tip deflection `PL³/(3EI)`;
  - the A-40 fixture (supported rigid-link master) checked against equilibrium and the
    hand value above, not only against `model.reactions`;
  - P-Δ, with independent statics (not "equilibrium with `S + K_G`", which is true by
    construction): (a) Σ horizontal reactions = −Σ applied horizontal loads, exact to
    rounding, because the element `K_G` annihilates rigid translations (and the
    reaction rows include `K_G`, Q13); (b) a cantilever column with only a tip horizontal load
    H and a tip axial compression P (no self-weight, no springs or grounded links, so P
    is constant in every element): base-moment magnitude from the reaction rows
    = `H·L + |P|·Δ_top` with the solved `Δ_top`. Checked on paper for Asap's consistent `K_G` (the `6/5`, `L/10`,
    `2L²/15` form, `geometric_stiffness.jl:69`): for a rigid rotation `r`, `K_G·r =
    P·(−1, 0, 1, 0)` per element, so `uᵀK_G r = P·(v_end − v_start)`, which telescopes
    to `P·Δ_top` over any subdivision. Expected agreement: to rounding (snapshot primary
    tolerance), under compression, where the P-Δ term adds to `H·L`. The
    moment-about-origin oracle is used only for factors without `K_G`. Member shear rows
    of a `K_G` factor are chord shears from the elastic `K_e` alone (they exclude
    `K_G,e·u_e`), so at a support they differ from the reaction row, which includes
    `K_G`; the test asserts that difference equals the `K_G` row term;
  - torsion (Q15): cantilever along +x with tip torque `M₀` about +x: `f₄ = −M₀` at the
    start, so `T = +M₀` along the member; T2-ends checks `T(L)` against `forces[10]`;
  - consistency with today's kernels on the same `u` (`ElementInternalForces`,
    `ElementDisplacements`, `ShellInternalForces`, node displacements, `model.reactions`),
    tolerances from `snapshot/TOLERANCES`;
  - **T2-ends**: samples at `ξ = 0, 1` against `element.forces` under the sign map, every
    release type and member-load type, trusses, and an eccentric released member
    under the exact relation of §2.4 (Q16 decided);
  - fixtures: `LineLoad`, `PointLoad`, `GravityLoad`, `TributaryLoad`; `FixedFixed`,
    `FreeFixed`, `FixedFree`, `FreeFree`, `Joist`; springs; a slave carrying a member;
    loads at supports; ShellTri3.
  - Planted mutations, each shown failing: drop C (in `recovery_map`); dispatch
    `MLine`/`VLine` as `FixedFixed` for released members (propped-cantilever closed
    form and T2-ends catch it); drop `release_end_rotations!` in the deflection kernel
    (a pinned beam spanning between the tips of two cantilevers of different lengths, so
    its ends translate differently and the chord rotation is non-zero; closed form from
    the tip deflections plus the simply supported sag. A pinned beam between fixed
    supports has chord 0 and could not fail); swap `_tributary_end_moments`
    between `FreeFixed` and `FixedFree` (`load_contributions.jl:13-17`; a released beam
    under a tributary load catches it). (Dropping the release mask cannot fail: the
    released rows and columns of the local K are exactly zero, `K.jl:283-310`, and the
    torsion mask matches `G = J = 0`, `K.jl:349-353`.)
- **T3 superposition and combination (D68)**: `demands(Σ w_j col_j)` equals one solve
  under the combined loads. Kept as a check; not counted as an oracle (both sides use the
  same R).
- **T4 purity and concurrency**: a test-only digest (recursive walk over model, nodes,
  elements, loads, springs, links; `Float64` bits, integers, symbols) equal before and
  after every pure call; pure U equals the writer's U to T1's tolerance; more tasks than
  threads (e.g. 16 tasks at `-t 4`) solving different and identical F on one CHOLMOD and
  one LU factor, bitwise equal to serial, under `-t 1` and `-t 4`; column j of `R·U`
  bitwise independent of `nb`.
- **T5 validity**, one fixture per path: `update!(; values_only)`, `update!(; geometry)`,
  `process!`, a spring added with the same pattern (`spring_assembly.jl:41` branch) and
  with a new pattern, a fixity swap followed by `update_DOF!` (same free-DOF count), a
  link's release changed, a link node moved, any node moved without `update!` (also
  through the writer and the model-path readers), a spring's stiffness edited in place, a node moved then `update!(; values_only)`
  (throws in `refactor!` and the writer through the geometry check; never refactored),
  the same on a `TrussModel`, a frame element's `Ψ` edited without `process!`, a load
  edited after assembly (load-record replay throws), `loads_only` then a displacement
  read before solving (throws) and a `get_elemental_loads` read (works), a read before
  any solve (load-only readers work, `u` readers throw), a read after a linked solve
  (works), an `AreaLoad` shell node moved (throws), a `distribute_to` beam not in the
  model (throws at assembly),
  a factor used with another model: each
  throws at `load_matrix`/`recovery_map`. `loads_only` does not. `refactor!` with an
  unchanged pattern logs `:refactor` and solves to a fresh factor's result; a new pattern
  logs `:factor`; `K_G` on/off mismatch throws; a non-empty `hold` factor is refused by the
  demand path; an unprocessed model is refused by `factor_stiffness`.
- **T6 snapshot** (baseline: the A-40- and A-41(d)-fixed head, whose P-Δ reactions include `(Kg·u)[fixed]`): identical (bitwise where the
  operations are today's) except the named result changes, each listed with its cause:
  P-Δ displacements on the factor (1d; P-Δ reactions already include `(Kg·u)[fixed]` in
  the baseline, done by A-40, Register A-41(f), so they change only through the displacements),
  any T2-ends finding (2), AreaLoad splits built per assembly (3b, expected bitwise). `snapshot.jl:520-521, 623, 771-785` switch to the
  adapter or new calls without changing what is recorded.
- **T7 legacy**: the 94-file comparison and the Asap-touching legacy suites identical
  (baseline: the A-40- and A-41(d)-fixed head), except legacy P-Δ results (1d, named).
- **T8 suite, JET, speed**: Meshes 0.57/0.60 and CI 0.56 legs; JET counts not up; the
  benchmark gate.

## 7. Pieces (one branch each, critic before merge)

| Piece | Content | Pass |
|---|---|---|
| 0 | This note; 0010 §3 amendment in menegroth | user approval (done 4 Dec 2026) |
| 1a | `StiffnessFactor`, `factor_stiffness`, `refactor!`, `_factor_ladder`, `_stiffness_generation` bumped in the S/DOF writers; model cache fields replaced; internal callers moved. Caller caches untouched. | T5, T6 bitwise, T7, T8 |
| 1b | One solve path: `load_matrix`, `solve`, `full_displacements`, `legacy_writer.jl` (writer, adapters, slot, allow-list grep); `linear_static.jl`, `_solve_static!`, `load_case_solves.jl` deleted; caller caches deleted and legacy moved (S11); T1 measurement | T1, T5, T6, T7, T8 |
| 1c | drift/linear-response, sensitivities, condensation on the factor; `_N_FACTORIZATIONS`, `factorize!`, `clear_factorization!` deleted | T6, derivative and drift tests, T8 |
| 1d | P-Δ on the factor (P-Δ reactions including `Kg·u`: done by A-40, Register A-41(f)) | T2 P-Δ fixture, T6 (P-Δ named), T8 |
| 2 | Kernels: one sampled-force (with torsion), deflection, shell, reactions kernel each, merging every copy in §1 (`unodal` takes `u_e`); explicit scratch; end-force kernel kept internal | T2-ends, T6, T7 |
| 3 | `RecoveryMap` for `:u`, `:reaction`, `:spring_force`, force and deflection rows; `create_F` and `load_envelopes` deleted (A-19); legacy `create_F` callers moved | T2, T3, T4, T7, T8 |
| 3b | `strip_split` → `TributarySplit` from polygons (one axis, Grashof, openings, torsion); splits in the basis; AreaLoad cache and skeleton go with legacy (L-10, L-11) (below) | below |
| 4 | ShellTri3 rows | T2 shells, T3 |
| 5 | T4 in the A-12 CI job (with the BLAS leg); benchmark entries | T4, T8 |
| 6 | `docs/plan_phase0_finish.md` §7 order updated (A-8/A-9 before A-10/A-13). Register: close A-8, A-9, A-19, A-38 (except direct field reads); L-3/L-7 updated (L-4 already states the approved scope); dR/dC tangent row; prescribed-displacement row (Q10); docstrings | critic |

**3b: tributary splits from polygons (replanned, user 7 Dec 2026; menegroth register A-47, L-11).**
- *What.* One splitter, `strip_split(cell, edges, axes, edge_types)`, for every split the
  engine uses: strips along the given axes, each strip's share weighted by 1/(c·L⁴) with L
  its full beam-to-beam length and c from its end types (mid-span coefficients, classical
  Grashof: 5/384 pinned–pinned, 1/192 fixed–pinned, 1/384 fixed–fixed, 1/8 cantilever tip),
  each share going to the strip's nearer end. One axis is today's one-way midpoint split
  (share 1); two axes is fixity-weighted Rankine–Grashof. Edge types: `:continuous`
  (fixed), `:discontinuous` (pinned), `:free` (opening, no beam). A cantilever root is
  fixed: on a discontinuous edge the beam receives the torque t = p·a²/2 (3b-5); on a
  continuous edge the next panel holds it and the beam gets none. Output: an immutable
  `TributarySplit` of `TributaryLoad`s built at the given pressure (keeps today's arithmetic
  bitwise). Non-rectangular two-axis cells: closed-form strip loads on the band overlay of
  both axes, fitted by a piecewise-linear profile to 1e-4 of the peak w; straight segments
  only.
- *Not the engine path (L-11).* The split cache on `AreaLoad` (`_tributary_loads`,
  `_split_*`, `_split_assembled`), the pressure sync and the model-path readers stay as they
  are for legacy and go with it; Q12's AreaLoad part is superseded. The straight skeleton,
  DCEL and wavefronts go with legacy too (L-10).
- *Pieces.* 3b-1 one-axis `strip_split` from polygon + edge beams + edge types (bitwise
  against the one-way split; whether the A-42 fold is reachable on this path); 3b-2
  `load_matrix`/`recovery_map` accept a split's loads in the basis (done: no new method,
  a column is `split.loads`; T2 slab on four beams in `test_recovery_map.jl` against
  equilibrium, Σ = p·area, simply supported hand values and the model path); 3b-3 two axes (done: `axes` a vector of one or two; coefficients cited from the corpus
  first; rectangle equal to constant Grashof shares; 6×8 m all-pinned 76/24 by hand; Σ =
  p·area; moment balance; convergence on skewed and L-shaped cells; mutation of the share);
  3b-4 free edges, the wild-geometry set and an SVG runner; 3b-5 torsion (short proposal
  first: a torque profile on `TributaryLoad`, end torques, internal torque, recovery C);
  3b-6 report (12b), lean pass, register.
- S5's refusals apply until 3b-2.

A-17 done: `cell_unit_basis(model, cells)` (beside `load_matrix`), one 1 Pa AreaLoad per
cell; the caller names each cell's shells (user, 8 Dec 2026); refuses empty cells, foreign
and repeated shells; tests `test_cell_unit_basis.jl`. A-18 follows.

## 8. Decisions and open questions

**Decided (user, 4 Dec 2026).**
- Q1: multi-case vs single-case to the snapshot tolerance, not bitwise; measure and
  record, including whether column j depends on `nb`.
- Q2: legacy `solve(model, L | cases[, links])` kept as a thin adapter (L-3).
- Q3: writer slot `model._factor` approved (L-4; scope widened by S2 below).
- Q4: amend 0010 §3 with §3's three points; C stays in Asap's recovery object; the core's
  `DemandSet` stores `D = R·U + C`.
- Q5: one force-row kind, sampled along members, with torsion; end forces are the samples
  at `ξ = 0, 1`. Member deflection rows now (affine, sag in C).
- Q6: ShellTri3 centroid rows only; point values are caller-side weighted sums.
- Q7: P-Δ moves onto the factor (piece 1d, named result change); `condense_floor` stays
  separate.
- Q8: `build_condensation`/`solve_condensed` rebuilt on the factor; deleted with legacy
  (L-7) only after a re-check at M3 (0008 D69, per-region retained nodes).
- Q9: BLAS pinned to one thread in the engine and CI; A-12 adds one BLAS-thread leg.
- Q10: no prescribed support displacements until much later; register row only.
- Q11: ladder fallback unchanged in A-8; fail-loudly in A-10, which runs after A-8/A-9
  and hooks the single ladder.
- Q12: beam-distributed AreaLoads supported now through the caller-held
  `TributarySplit`, piece 3b, right after frame R; closes A-38 except direct reads of
  result fields after a move (§2.3).
- Q13: reaction rows of a `K_G` factor include `(Gᵀ K_G G)[d, dofs]`; the writer's
  P-Δ reactions already do (done by A-40, Register A-41(f); in the T6 baseline).
- Q14: order A-8/A-9 before A-10/A-13; A-12 may run in parallel.
- Q15: torsion row `T = −f̃₄` (zero by construction for `FixedFree`, `FreeFixed`,
  `FreeFree`; closed-form tip-torque fixture in T2) and `:spring_force = −k·u` (force
  on the structure, like `:reaction`; a spring on a fixed DOF reads 0).
- Geometry record (coordinator, within the approved direction): exact node positions in
  the factor, checked at every use; closes A-38 except direct field reads.
- A-40: fixed ahead of A-8 on its own branch (Asap `reactions!` and the legacy footing
  path); A-8's baseline is that head.
- Q16 (third review, S5): rows give member-end forces on eccentric members; T2-ends
  relation, zero released end moments, unchanged axial, deflection rows `Te·R·u_e`
  (§2.4).
- A-41(d): member loads enter F as `RᵀTeᵀq`, fixed ahead of A-8 on its own branch; A-8's
  baseline includes it.
- Axial offsets (`e_f1 ≠ 0`): force and deflection rows throw until rigid end zones are
  defined.
- S2 (L-4 scope): writer state = {factor slot, `model._elemental_loads` moved under the
  writer, optional split geometry cache keyed by the record}; written only by the writer,
  read by the writer, adapters and model-path readers through the checked entry point;
  counted +1 slot, +1 relabelled cache, +1 conditional cache (§5.2).
- Q17 (user, 4 Dec 2026, option (a)): re-entrant corners (A-41(e)) move out of A-8 to
  their own register item A-42 (options there: keep the fold, lump at the beam-end node,
  or end force plus couple; settled against real L-shaped bays). 3b keeps today's fold.

**Open.** None.
