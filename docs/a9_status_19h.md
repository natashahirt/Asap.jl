<!-- Status, 7 Dec 2026: approved by the user ("Approve as recommended"); built on branch
a9/prereq-19h. G1: no Asap code (0029 amended in menegroth). G2: `displacement_tangent`
basis method and `demand_tangent`. G3: solve_plan §2.7 and the StiffnessFactor docstring.
A-10: Cholesky only without K_G, pivot test, `AsapAnalysisError(:mechanism)`, applied
strictly everywhere (user); 3 fixture mechanisms restrained, 4 defect fixtures (lone
ShellTri3, A-41(c); VaultShell sliver, A-43(a)) changed and pinned by throw tests.
A-11: pure-path `check_equilibrium(model, f, U, basis)`. A-12: subprocess -t 1/-t 4
test, CI leg, 16-task solve. A-13: `AsapAnalysisError`, EquilibriumError folded in.
The draft below is kept as written for the record. -->

# A-9 for piece 1.9h: what holds at Asap c491632, and the gaps

Draft, 7 Dec 2026, for the user's approval. Nothing is coded from it yet.

**Where it sits.** This is an Asap routine at the analysis boundary (framework §16.2), and
it covers only the functions D192 calls (A-8 rule 1). The boundary is 0010 §3 as amended
on 4 Dec 2026. The A-9 design itself was approved then, in Asap `docs/solve_plan.md` §2.7.
So this note does not redesign A-9. It checks the built code against that design and
lists what 1.9h still lacks.

## What already holds (c491632, with a test that can fail)

| 0010 §3 point | Function | Evidence |
|---|---|---|
| 1. U is one matrix (`dofs × nb`) from one factorization, solved in one multi-RHS solve | `factor_stiffness` → `load_matrix(model, f, basis)` → `solve(f, F)` | T1 (`test_recovery_map.jl` and the 1b tests) |
| 2. Demands are affine, D = R·U + C, rows in the caller's order | `recovery_map(model, f, rows, basis)` → `demands!(D, rm, f, U)` | T2 closed forms, equilibrium and T2-ends |
| 4. No hidden state | `load_matrix`, `solve`, `recovery_map` and `demands!` write only their outputs; `refactor!` mutates only `f` | T4 digest: the model is bitwise unchanged after each pure call |
| Threads | 16 tasks on `demands!` and 8 on `recovery_map` give bitwise the serial result; column j does not depend on `nb` | T4 |
| Stale-state refusal | `_check_factor_use`: generation, node positions, springs, sections (`===`), eccentricities, links | T5 |
| Refactor | `refactor!` reuses the symbolic analysis when the pattern is unchanged | T5 |

## Gaps for 1.9h

**G1. `linear_response` is not the multi-RHS path D192 describes.**
- It takes one full-length load vector and returns one full-length u.
- The multi-RHS basis path is `load_matrix` + `solve`, which is already built and tested.
- **Proposal:** 1.9h calls `load_matrix` + `solve`. D192's wording becomes "`load_matrix`
  + `solve` over every load-basis member at once". No Asap code changes. This is a
  one-line change to 0029, which is a core doc.

**G2. `displacement_tangent` is not in the basis shape (0010 §3.3), and it reads hidden
state.**
- It needs `u = model.u` from the mutating `solve!(model)` with `model.loads`. The check
  that enforces this is `_check_stored_loads`.
- It differentiates that one load case and returns `nDOFs × nseeds`.
- 0010 §3.3 asks for dU/dp per partial as `dofs × nb` over the load basis. It also asks
  for dD = R·dU + dR·U + dC.
- For ToyGrillage, all three terms are non-zero:
  - dU: K depends on I = A²/12, and the self-weight depends on A.
  - dR: member-force rows carry the element stiffness, so R depends on EI.
  - dC: the self-weight GravityLoad is ∝ A.
- It also refuses `FrameModel`, and factors with links. 1.9h's frame-only floor model
  must then be a `Model` with no shells. That works today, but it is a constraint to
  state.
- No register row tracks dR/dC yet. Piece 6 of solve_plan was meant to add one.
- **Proposal (two functions on the existing kernels, no new mechanism):**
  - `displacement_tangent(model, f, U, basis, seeds) -> Array{Float64,3}`
    (`dofs × nb × nseeds`). For each seed j and basis column b, the RHS is
    `dF_b/dp_j − (dK/dp_j)·u_b`, assembled with today's `_foreach_rhs`. It uses
    `full_displacements(f, U)` for u_b, then one multi-RHS solve on `f`.
    - It reads basis loads in place of `model.loads`, so the `model.u` requirement goes
      away for this method.
    - The single-case method stays for its existing callers.
  - `demand_tangent(model, f, rm, U, dU, basis, seeds) -> Array{Float64,3}`
    (`rows × nb × nseeds`): R·dU plus (dR·U + dC). The second term comes from the same
    member kernels `recovery_map` uses (`_internal_forces!`, `accumulate_force!`),
    evaluated on dual numbers along the seed direction.
  - Tests:
    - against central finite differences of D at a 1e-6 relative step, with the
      tolerance stated;
    - against the propped-cantilever closed form d(M_fixed)/dI = 0 under UDL, with
      dM/dw = L²/8;
    - against the single-case `displacement_tangent` on a 1-column basis, to rounding.
    - Mutation checks: drop dR, drop dC, drop the dK·u term.
- **Question for the user:** build G2 in Asap as part of this prerequisite work, or as
  its own piece just before 1.9h's derivative step?

**G3. The batch rule needs one sentence.**
- `refactor!` reads `model.S`, and changing sizes needs `update!(model)`, which writes the
  model.
- Different K values therefore cannot share one model concurrently. The rule is: **one
  model (and one factor) per concurrent stiffness state. Within one model, update! →
  refactor! → solve run in sequence.** Same K means more columns in the basis.
- This is the "stated one-model-per-batch-entry rule" that A-9 offers as an option. It
  is stated in solve_plan §2.7 only for factors, so the docstring and §2.7 gain this
  sentence. No code.

**G4. `solve(f, F)` under tasks has no test yet.**
- T4 covers `demands!` and `recovery_map` under tasks, but not `solve` on one CHOLMOD
  factor, nor at `-t 1` against `-t 4`.
- That belongs to A-12 (piece 5 of solve_plan), so it is listed under A-12, not here.

## Asking for approval of

1. G1: no Asap code; amend D192's wording (0029).
2. G2: the two functions and tests above, and when to build them.
3. G3: the batch-rule sentence in solve_plan §2.7 and the `StiffnessFactor` docstring.

---

# A-10 to A-13 for the same functions: what holds at c491632 (read-only check, 7 Dec 2026)

**A-10 mechanism detection: gap.**
- Probe (scratchpad `a10_probe.jl`): three models.
  - two beams with no support;
  - a pinned chain with every member released at both ends;
  - two fixed-fixed beams on one pinned support, with torsion free.
- In all three, `factor_stiffness` warns "not SPD → LDLᵀ", then "LDLᵀ failed → LU", and
  then throws a bare `LinearAlgebra.SingularException(0)`. No DOF is named.
- A *nearly* singular K would pass LU with only an `@error` log line. That is a silent
  path.
- `condense_floor` already has a relative-pivot test (`_check_floor_pivots`,
  `FLOOR_PIVOT_RTOL = 1e-10`, ENGINEERING JUDGMENT) that names the node and DOF.
- **Decisions needed:**
  - **(a)** For a factor without `K_G`, a failed Cholesky throws a mechanism error.
    The LDLᵀ/LU fallback stays only for `K_G` factors (P-Δ), or goes entirely.
    Recommended: drop the fallback for factors without `K_G`. A linear elastic K of a
    stable structure is SPD, so any other K is a mechanism or a bad input.
  - **(b)** The relative pivot limit on a *successful* Cholesky. Recommended: reuse
    `condense_floor`'s rule and its 1e-10, one constant for both.
  - **(c)** What "naming the DOFs" means. Recommended: name every DOF whose pivot fails.
    Use node id, position and DOF (ux…rz), found by a column-by-column dense LDLᵀ
    restricted to the DOFs where the sparse factor failed. The simpler alternative is
    the first failing pivot only.

**A-11 equilibrium: holds on the model path only.**
- `check_equilibrium(model; rtol)` and `EquilibriumError` (merged a11/equilibrium) read
  `model.reactions`, which the mutating `solve!` writes.
- The pure path that 1.9h uses (`load_matrix`/`solve`/`demands!`) has no runtime check.
- **Proposal:** add the method `check_equilibrium(model, f, U, basis; rtol)`, one balance
  per basis column.
  - Reactions come from `Gᵀ(S·u − F)` at the restrained DOFs, as `reactions!` computes
    them.
  - It reuses `_EqSum`, the same tolerance rule and `EquilibriumError`.
  - Tests: a planted load-assembly defect, and a planted dropped C, each failing.

**A-12 thread determinism: holds by construction, with no test.**
- S assembly writes fixed COO offsets per element, then calls `sparse()`. The in-place
  scatter uses a fixed order. So S should be bitwise independent of the thread count.
- T4 covers task concurrency for `demands!` and `recovery_map` only.
- There is no `-t 1` against `-t 4` comparison and no CI job. `solve(f, F)` under tasks
  is untested.
- One latent risk: the `threadid()`-indexed scratch pools (`_K_WS_POOL`,
  `_POPULATE_LOAD_BUF`) are safe only while no task yields inside a use.
- **Build:**
  - a test that runs the factor → solve → recovery_map → demands! path, plus `S`, in a
    subprocess at `-t 1` and `-t 4` and compares the bits;
  - one CI leg at `-t 4`;
  - `solve(f, F)` on one CHOLMOD factor from 16 tasks, bitwise equal to serial.

**A-13 error convention: gap.**
- Bad input in these functions is already `ArgumentError` or `DimensionMismatch`.
- No named analysis-failure type exists except `EquilibriumError`.
- **Proposal (plan §4 wording):**
  - `AsapAnalysisError <: Exception` with `kind::Symbol` (`:mechanism` for now; others
    are added with their first throw site), a message and the named DOFs.
  - `EquilibriumError` stays its own type. MenegrothAnalysis maps both: `kind` →
    `CoreError` kind, and EquilibriumError → one kind.
  - Scope stays the 1.9h functions only. The 71 bare `error(...)` sites are left as a
    register line (A-8 rule 1).
- **Decision needed:** whether `EquilibriumError` folds into `AsapAnalysisError`
  (`kind = :equilibrium`) to make one type. Recommended: fold it. It is new (A-11) and
  has no caller outside Asap tests yet, so this is the cheapest moment.
