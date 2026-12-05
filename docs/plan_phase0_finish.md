# Asap: plan to finish Phase 0

Status: draft, 3 Dec 2026. It covers the Asap work that blocks menegroth M1:
- register items A-7 to A-14;
- the current wave of branches;
- cleanup, push and pin.

**Where this sits in the frame.** This is Asap work under framework §16.2 (the analysis
boundary). The core declares the L2/L3 services; MenegrothAnalysis implements them on
Asap. No slot code is built here. The M2 and M3 "Asap gates" in menegroth's
`engine/docs/implementation_plan.md` point to `docs/readiness.md`, which this plan
ends by writing.

**Rules for every piece.**
- One branch per piece, off `integration/phase0`.
- Its own tests, written to fail on the old code; the planted mutation is shown failing.
- A critic pass before merge.
- The full suite under Meshes 0.57 and 0.60, plus the CI's 0.56 leg.
- The `benchmark/compare.jl` gate. A slowdown caused by our change blocks the merge.
- The user's contingency defaults apply (menegroth memory `phase0-asap-status`).

## 1. Merge the current wave

| Branch | Head | Touches | State |
|---|---|---|---|
| `ci/tests-and-bench` | 228a852 | `.github/`, `benchmark/`, `test/typestability/` | done |
| `feat/geodesic-voronoi` | 9f28e67 | `src/Tributary/voronoi.jl`, its test | critic approved; fixes in |
| `test/dynamics-exact` | 27c9bed | `src/Dynamics/mass.jl`, `src/Nonlinear/*`, analysis dispatch, README, `Project.toml` (0.4.0) | critic approved with fixes; fixes in; re-check of 27c9bed pending |
| `feat/a3-a4` | 1bd290d + speed fix | `src/Elements/{K,R,utilities}.jl`, shells, loads, `sensitivity.jl`, `docs/derivatives_plan.md` | blocked: `_check_stored_loads` is 2.4–3.6× too slow |

The only file all four share is `test/runtests.jl` (include lines). Nothing else overlaps.

**Merge order:** CI, then Voronoi, then dynamics, then A-3/A-4. A-3/A-4 goes last because it is the
largest `src` change, and its merge must keep the version at 0.4.0.

After each merge, run the full suite in both envs. After the last merge:
- re-count the JET allow-list in `test/test_type_stability.jl`; A-4 removed several dispatch sites, so the counts go down;
- re-baseline `benchmark/baseline.json` from the merged head, with the same machine and settings, and record the before and after numbers.

## 2. A-7: plain-SI Float64 core

**Goal.** Asap's structs and kernels hold concrete `Float64` values in SI units, with no
`Quantity` fields and no `Unitful` in the hot paths. Results match the current code
bitwise, or within 1e-12 relative with the reordered operation named. Nothing may be slower.

### 2.1 What the inventory found (3 Dec 2026)

**Inside Asap:**
- 118 files in `src`, about 45 of which touch units. The heaviest are:
  - `Units/units.jl` (105 hits)
  - `Loads/loads.jl` (60)
  - `Sections/section.jl` (55)
  - `Elements/K.jl` (49)
  - shell meshing (about 140 over 7 files)
  - `Nodes/nodes.jl` (30)
- **Fields that cause run-time dispatch** (JET, `ci/tests-and-bench`):
  - `Section.A`, `E`, `G`, `Ix`, `Iy`, `J`, `ρ`, `Ay` and `Az` are the abstract `Quantity{T,D,U} where {T,U}`.
  - `Node.position` is `Vector{Length}`, and `reaction` and `displacement` are `Vector{Quantity}`.
  - `Element.length` is `Length`.
  - These are where the 9–46 allocations per `global_K!` come from.

**Asap as the home of the legacy unit vocabulary.** Asap defines and exports:
- the units `kip`, `ksi`, `psf`, `ksf`, `pcf` and `kgCO2e` (its own dimension `𝐗`);
- `GRAVITY`;
- the dimension aliases `Length`, `Area`, `Pressure`, …;
- the `*Quantity` aliases;
- the `to_*` converters;
- the `IN_TO_M`… constants;
- `asfloat`.

StructuralSizer re-exports them (`StructuralSizer.jl:27-38`), and legacy relies on them:

| What | Legacy files |
|---|---|
| US units | 535 |
| `kgCO2e` | 93 |
| dimension aliases | 405 |
| `to_*` | 76 |

Legacy `src` also has about 6,500 `u"…"` literals, about 130 Asap constructor calls, and
33 files that read `node.displacement` or `node.reaction`.

**Meshes brings Unitful in anyway.** Meshes depends on Unitful (through CoordRefSystems), and Asap
uses Meshes in 10 files: shell meshing adapters and `Tributary/`. While Asap depends on
Meshes, Unitful stays in its dependency tree whatever A-7 does. Removing it fully also
means removing Meshes from Asap's core (A-7b below).
(Done in A-7b, 4 Dec 2026: Meshes left the core; Meshes and Unitful are weak dependencies and Meshes inputs go through `AsapMeshesExt`.)

**Extensions can't carry exported names.** A Julia package extension can add methods
to Asap's functions but cannot add exported names to `Asap`. So `Asap.kip` and the
aliases cannot move into an extension; they have to move to a package.

### 2.2 Decisions needed before the code starts

These are the user's to make. My recommendations come first.

- **D-A7a. Where the legacy unit vocabulary goes.** DECIDED (user, 3 Dec 2026): move
  it into StructuralSizer.
  - **Recommended:** move `Units/units.jl`, all exports included, into legacy as a `Units` module of
    StructuralSizer, which already re-exports it. It is deleted along with legacy. The engine
    (`MenegrothRoot`) never uses it.
  - **Alternative:** a small separate package (`AsapUnits`). That is a new package to maintain,
    for code with no future.
- **D-A7b. How legacy keeps building models and reading results.** DECIDED (user, 3 Dec
  2026): the recommended option.
  - **Recommended:** an `AsapUnitfulExt` extension adds `Quantity`-accepting constructor methods
    (`Node`, `Section`, loads, springs, shells; and `ParameterSeed`, so seeds keep their units
    at the boundary and the A-7 snapshot runs unchanged, decided 3 Dec 2026 under D-A7b).
    The full list is the set of constructors `snapshot/snapshot.jl` calls with Quantities
    (listed in `snapshot/README.md`). Each converts to SI `Float64` once, at the
    boundary, so legacy model building keeps working unchanged.
  - Results (`displacement`, `reaction`, element forces) become `Float64` SI. The 33 legacy
    files that read them get units added at their call sites, in the same commit as the
    field change, with the legacy tests run.
  - **Alternative:** the extension adds `Quantity`-returning accessor methods. That keeps two
    ways to read a result, against rule 1.
- **D-A7c. Meshes in Asap's core.** DECIDED (user, 3 Dec 2026): the way out below, as its
  own step (A-7b) right after A-7. Inventory (3 Dec 2026): Asap uses Meshes only as
  an *input format*:
  - `Point`, `coords`, `Ring`, `Polygon`, `Ngon` and `SimpleMesh` (topology and indices) arrive
    in the shell mesh adapters, `ShellPatch(::Ngon)`, beam-edge matching and the `Tributary/`
    entry points;
  - the one geometric call is `centroid(::Ngon)`, which is replaceable by the polygon centroid
    Asap already has;
  - no Meshes algorithm is used.

  Way out: every core entry point takes plain coordinates (`NTuple{2/3,Float64}` vectors,
  index triples), and an `AsapMeshesExt` extension adds methods that convert Meshes types
  to plain coordinates. Extensions can add methods, so this works. Meshes and Unitful then
  become weak dependencies, Asap's Meshes version-range problem disappears, and legacy (40
  files use Meshes) keeps working whenever it loads Meshes.
  - **Recommended:** a separate step after A-7 (A-7b). It depends on the cleanup's
    single-Meshes-version try, and it should not block A-8 onward.
  - What it involves:
    - the geodesic Voronoi already works on plain coordinates;
    - the remaining uses are the mesh adapters (Meshes → Asap shells) and `Tributary/` helpers;
    - the adapters could move to a weak-dependency extension.

### 2.3 Steps

Each step is one commit. The legacy tests run at each step that changes a field
legacy can see.

0. **Snapshot harness.**
   - Extend A-4's bitwise snapshot (341 arrays) to every model type and analysis:
     - static: frame, truss, shell, mixed, with springs;
     - modal (all four mass types);
     - buckling and P-Δ;
     - the tangent and adjoint;
     - floor condensation, Voronoi and the straight skeleton.
   - Store it from the pre-A-7 head, plus a script that compares with `isequal` and reports any
     difference with its size.
   - Every later step must pass it.
1. **Sections and materials:** concrete `Float64` fields, with the `Quantity` constructors moved to the extension.
2. **Nodes:** `position` becomes `NTuple{3,Float64}` or `SVector`, if the snapshot passes; otherwise
   `Vector{Float64}`. `displacement` and `reaction` become `Float64`. The legacy call sites are updated (D-A7b).
   - Done on `a7/step1-sections` (critic: approve with fixes, 4 Dec 2026). The
     legacy runner env must load every file in the list (Meshes, JSON3, JuMP;
     `crit_a7s1/legacy_crit.jl`); count-only "same before and after" is not evidence
     for a file that never loaded.
3. **Elements, loads, springs and shells:**
   - **Keywords and seed values are SI only** (user, 4 Dec 2026, option c of the
     step 3 "New mechanism" question): no keyword conversion hook (`_kw_si` removed);
     callers convert explicitly with a named unit; the Spring keyword constructor is
     deleted (positional forms remain). CI fails on any one-argument `ustrip` in
     Asap; legacy gets a count ratchet.
   - `ShellMaterial` and `DiaphragmSection` get positional forms mirroring
     `ShellSection` (core `Real`, extension `Quantity`), one dispatch mechanism; no
     converter function (critic's recommendation, 4 Dec 2026; no legacy callers).
   - field types;
   - `ParameterSeed` stores plain `Float64` (SI); its Quantity method moves to the extension;
   - the derivative tests' seeds are updated at the same time.
4. **Shell meshing** (the largest unit user, about 140 hits) and `Tributary/` unit handling.
5. **Remove the vocabulary** (D-A7a):
   - move `units.jl` out;
   - delete `Unitful.register` and the `__init__` basefactor snapshot;
   - remove Unitful from `[deps]` and make it the extension's trigger.
6. **Type stability and speed:**
   - the JET allow-list should lose the `Section`, `Node` and `process!` dispatch findings, so tighten the counts;
   - re-run the benchmark gate, where allocations should fall (for example `global_K!` FixedFixed from 9 to 0).

**Pass condition.** All of these must hold:
- the snapshot is identical, or within tolerance with the reordered operation named.
  Tolerance (user, 3 Dec 2026):
  - primary results (K, P, Pf, u, reactions, element end forces, M, Kg, S) use 1e-12
    relative, both array-wide and per entry;
  - results that cancel are measured against the size of the cancelling terms, not
    against the result: the non-frame drift share against δ and Σ|c|, near-balanced axial
    force against the end forces, sampled internal forces against the element's
    largest sample;
  - near-repeated modes are compared by the subspace they span (principal angles), not
    vector by vector;
  - eigenvalues: |Δλ| ≤ 1e-12·λ_max (the solver's backward error) and also ≤ 1e-9
    relative (cap, ENGINEERING JUDGMENT: ~100× the measured 1-ulp noise; user, 3 Dec 2026);
    lone mode shapes:
    sin θ ≤ 1e-12·λ_max/gap, and every mode must also satisfy the residual
    ‖Kφ − λMφ‖/(‖K‖‖φ‖) ≤ 1e-12 (user, 3 Dec 2026);
  - element end forces (K_e·u_e − Q) are a cancelling result: measured per entry
    against |K_e·u_e| + |Q|;
  - default arrays also pass an entry within 16·eps·max|x| of the array (entries that are
    zero up to round-off; user, 3 Dec 2026);
  - the rule for each result path is listed in `snapshot/TOLERANCES`, and every mismatch
    is still printed with its cause;
- the suite passes in all envs;
- the legacy test suites pass (StructuralSizer and StructuralSynthesizer, at least their Asap-touching tests);
- JET counts go down;
- benchmarks are no slower;
- a critic has passed it.

Version 0.5.0.

## 3. A-8 multi-case solve and A-9 batchable solve

**Design note first.** It goes in `docs/` and is written while A-7 runs.

- **A-8.** Asap already has multi-case solves: `solve(model, cases)` in
  `src/Model/analysis/load_case_solves.jl` reuses the factorisation. What is missing:
  - one multi-right-hand-side back-substitution, instead of a loop of back-substitutions;
  - force recovery as a linear map, so member end forces for any combination of cases is
    a matrix product, not a re-solve.

  The note says whether this extends the existing `solve(model, cases)` or adds anything new.
- **A-9.** A solve that does not modify the model: it returns `u` and the forces without writing
  `model.u` or the node fields, and it can take a batch of right-hand sides or stiffness
  scalings. It needs:
  - a pure function of (factorisation, loads);
  - thread safety under concurrent calls;
  - the same results as the mutating `solve!`.

  The note must show it is an *instance* of existing mechanisms (factorisation cache plus
  back-substitution). If it needs a new one, the note becomes a proposal headed
  "New mechanism", the item pauses, and the user decides. A-10 onward continue.

**Tests:**
- multi-case results equal looped single-case results bitwise;
- recovered forces equal post-processing;
- the non-mutating solve equals `solve!` and leaves the model untouched (hash before and after);
- concurrent calls are deterministic.

**The boundary request** (menegroth proposal 0010 §3, approved 3 Dec 2026) is the spec the
note answers:
- displacements as one `free DOF × basis` matrix `U` from one factorisation and one
  multi-RHS solve;
- recovery as a sparse map `R` (rows in the caller's order over requested points, columns
  over DOFs), built once per model and reused while the mesh holds, so demands are `R × U`;
- tangents in the same shape (`dU/dp` is `free DOF × basis`; dual demands `R × dU + dR × U`);
- no hidden state (inputs → `U`, `R`), so samples and threads share a factorisation.

Where the design differs, the difference goes back to menegroth before either lands.
Symbolic reuse already exists: `factorization_cache.jl` refactors with
`cholesky!(old, K; check = false)`, keeping the symbolic analysis. A-8 keeps it.

### 3.1 A-17 per-cell unit loads, then A-18 the X1 harness

Both are register items added by the user on 3 Dec 2026, needed before X1 (menegroth plan
piece 1.0). They come after A-8, which they use.

- **A-17 (per-cell unit loads for D27 influence patterns).** From a floor's cells, one unit
  live load per cell (uniform pressure on the cell's shell elements), solved together through
  A-8 (one factorisation, one column per cell). It is an instance of A-8 with a generated
  basis, not a new mechanism. Summing the adverse cells is the core's job (0010 `:adverse`,
  M2); in X1 it lives in the benchmark script.
  - Tests: the sum of all cell columns equals the full-floor uniform-load solve (superposition,
    to solver precision); one column equals a separate single-load solve; cells partition the
    floor (each shell in exactly one cell, total area conserved).
- **A-18 (the X1 benchmark harness).** The floor model on B0 and nova e6c6, built two ways:
  - *plain*: one solve per load pattern, full recovery, refactor every round;
  - *optimised*: symbolic reuse, A-8 multi-RHS, A-17 influence solves, recovery only at the
    requested points through the A-8 map `R`, refactor skipped when no stiffness-relevant size
    changed.

  Each optimisation has an exactness test against the plain model (same displacements and
  recovered demands to solver precision; a skipped refactor is checked against a refactor).
  The harness reports measured time and the unit costs X1-t needs (numeric refactor,
  back-substitution, recovery per point, patterns per round).
  - Where it lives: the floor model and the B0/e6c6 inputs are menegroth's, so the harness
    is a menegroth runner (`scripts/runners/`) over Asap's public API. Asap carries only the
    pieces it calls (A-8, A-17) and their exactness tests, plus a small benchmark in
    `benchmark/` (multi-RHS back-substitution and recovery at a fixed size) so Asap's own speed
    gate covers them.
  - Pass: X1-t in the menegroth register. A miss blocks M2's floor pieces, not M1.

## 4. A-10 to A-13: small items, one branch each

| Item | Pass condition |
|---|---|
| A-10 mechanism detection | A singular or unstable model raises an error naming the unrestrained nodes and DOFs (from the factorisation pivot or a null-space check), never a bare `SingularException`/`PosDefException`. `condense_floor` already does this for floors; reuse its approach. Tests: a missing support, a pinned chain and a released beam each name the right DOFs. |
| A-11 equilibrium check | `check_equilibrium(model)`: Σ reactions + Σ applied loads = 0 (forces and moments about the origin) to a stated tolerance. It is used in every test model through a test helper, and is available at run time. Tests: it fails on a planted load-assembly defect. |
| A-12 thread determinism | S, u and the forces are bit-identical for `-t 1`, `-t 4` and `-t 8` (assembly and scatter are threaded: `threading.jl`, `stiffness_scatter.jl`, `element_processing.jl`, `scatter_map.jl`). There is a CI job that runs the suite at two thread counts and compares a snapshot. |
| A-13 error convention | `ArgumentError` for bad input; a named exception type (for example `AsapAnalysisError` with a `kind`) for analysis failures (mechanism, non-convergence, unsupported derivative). This replaces bare `error(...)` (71 sites) and `@warn`-and-continue paths. Example: P-Δ divergence currently warns and breaks; it must throw. MenegrothAnalysis maps the kinds to `CoreError`. Tests: each kind is raised by a fixture. |

## 5. A-14: derivatives for modes, P-Δ and buckling

A short design paragraph, then the code. All three reuse `ParameterSeed` and the
generic element kernels for dK/dp, plus a dM/dp kernel for mass.

- **Modes.** dλ/dp = φᵀ(dK − λ·dM)φ for simple eigenvalues, with mass-normalised φ.
  - Repeated or near-repeated eigenvalues (symmetric frames, which the dynamics tests
    show are common): a single eigenvalue's derivative inside a cluster throws an
    analysis error naming the modes; the gap threshold that defines a cluster is
    ENGINEERING JUDGMENT, documented with its reason.
  - **Cluster aggregate** (user, 3 Dec 2026): the derivative of the sum of a cluster's
    eigenvalues, d(Σλ)/dp = trace(Φᵀ(dK − λ̄·dM)Φ) with Φ the M-normalised cluster
    basis, which is well defined when the eigenvalues coincide. Tests: finite
    differences on a symmetric frame with an exactly repeated pair, and agreement with
    the sum of simple derivatives when the pair is split. A smooth aggregate of the
    lowest modes (KS) needs a parameter choice and waits for a target that asks for it.
  - Mode-shape derivatives only if a target needs them.
- **Buckling.** For (K + λ·Kg)φ = 0: dλ/dp = −φᵀ(dK + λ·dKg)φ / (φᵀ·Kg·φ). dKg/dp
  includes the dependence of the axial forces N on p (one tangent solve).
- **P-Δ.** Differentiate the converged state: (K + Kg(N(u)))·du/dp = dF/dp − (dK + dKg)·u. This
  includes ∂Kg/∂N · dN/du. Check it against central finite differences of the converged
  `solve_pdelta!` at a tight tolerance.
- **Tests:**
  - finite-difference checks (BigFloat where feasible);
  - closed forms: dω/dE = ω/(2E) and dP_cr/dI = P_cr/I.

A-16 (mass ignores eccentricity) should be fixed or ruled out first if eccentric members
are in scope, since the mass derivative inherits it.

## 6. Then

1. **Cleanup pass** (one agent, scope as approved):
   - dead code and near-duplicates;
   - naming;
   - stale docs and docstrings;
   - test structure and line endings;
   - the single newest Meshes version and a Julia 1.12 workspace;
   - Asap `Project.toml`: `julia` compat set to the tested version, and the unused FinEtools extras dropped;
   - in menegroth, the workflow and root-file deletions.
2. **Write `docs/readiness.md`.** For each analysis it gives:
   - what is verified, and against what;
   - the required discretisation (for example the dynamics convergence tables: n ≥ 8 per
     member for 1e-5 on buckling or modes);
   - the known limits (geometry-dependent loads, repeated eigenvalues, A-15, A-16).
3. **Push and pin** (pre-approved by the user, 3 Dec 2026). The pin-move commit must
   `Pkg.resolve` every menegroth Manifest (root, StructuralSizer, StructuralSynthesizer,
   StructuralStudies, MenegrothRoot, docs): without it `AsapUnitfulExt` does not load
   and every Quantity constructor throws MethodError (A-7 step 1 critic, B2). Only when:
   - everything above is merged with critic approval;
   - the suite passes in all envs;
   - the legacy menegroth tests pass with the new pin, landed together with
     `fix/springs-callers`.

   Then confirm GitHub CI is green.
4. **A-5 and A-6** (legacy coverage tests; the `vis_tributaries.jl:480` call).
5. **Prune** worktrees and branches, then write the **Phase 0 report**.

## 7. Order and parallelism

- **A-7 runs alone.** It touches nearly every file.
- **Alongside A-7:** the A-8/A-9 design note (writing only), and A-11's test helper, which is test-only.
- **After A-7:** A-10, A-12 and A-13 can run in parallel; they touch separate areas
  (factorisation errors, threading, exception types). A-13 merges last, because it
  touches the others' error sites. Then A-8/A-9, then A-17, then A-18 (menegroth runner;
  it can run alongside A-14, which touches different code), then A-14.
- **X1 needs A-8, A-17 and A-18.** If the budget runs short, these come before A-14: X1
  gates M2, while the A-14 derivatives are needed only when a target asks for them.
- **Budget.** This is several days of agent work. The monthly spend cap was hit twice on
  3 Dec. Each piece stops at a clean, committed point (contingency 11).

## 8. Open questions for the user

1. ~~D-A7a, D-A7b and D-A7c (§2.2)~~: all decided 3 Dec 2026.
2. ~~Near-repeated eigenvalues (A-14)~~: decided 3 Dec 2026: single eigenvalues in a
   cluster throw; the cluster-sum derivative is built now (§5).
