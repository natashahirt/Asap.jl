# Invariance harness (proposal 0104, pilot)

The continuous quality loop of proposal 0104 (rev 3) for Asap's frame statics, modal
analysis and buckling. It draws random frames from integer seeds, solves them through
Asap's exported API, and checks the results against exact transformations of the same
model, a BigFloat shadow solve and dual-number derivatives. It is not part of
`Pkg.test()`: it has its own environment (this folder) and does not touch `src/`.

```
julia --project=test/invariance -e 'using Pkg; Pkg.instantiate()'
julia --project=test/invariance test/invariance/smoke.jl                          # fixed seeds, pass/fail
julia --project=test/invariance test/invariance/run_seeds.jl FIRST LAST out.toml   # a seed range, all ratios kept
julia --project=test/invariance test/invariance/calibrate.jl out*.toml             # writes tolerances.toml
julia test/invariance/run_mutations.jl WORKDIR DAY SETS SIZE NPROC [ids…]          # §10 hit rates
```

Seeds are integers; the nightly seed of case i on day yyyymmdd is
`1_000_003 * yyyymmdd + i` (§2.2). All randomness is `StableRNG(seed)`, so a seed means
the same model on every Julia version.

## Files

| file | what |
|---|---|
| `generators.jl` | `Spec` (a model as plain SI numbers), `generate(seed)`: 2D and 3D grid frames, 3–40 members, fixed or pinned bases, gravity, lateral and moment loads, in seven regimes (plain ⅓; tension, near_pole, degenerate, near_singular, cancellation, extreme ⅑ each). `generate_stable` redraws supports until the *shadow* certifies K positive definite. `build_asap` is the only place a Spec becomes an Asap model. |
| `shadow.jl` | The BigFloat (192-bit) oracle. Independent exact beam-column element (series basis {1, x, E₂, E₃}, boundary-term stiffness, own consistent and lumped mass), own assembly and LDLᵀ. Eigenvalues by Wittrick–Williams/Sylvester counting and bisection (no eigensolver); buckling counts include the clamped member term J₀. Derivatives by the implicit function theorem on det(K(λ, p)) with `ForwardDiff.Dual{BigFloat}`. |
| `transformations.jl` | T1 subdivision, T2 rotation about Z, T3 translation, T4 similitude, T5 material/load rescaling, T6 renumbering and member reversal, T7 mirror; each returns the transformed Spec, the map of expected results and its domain (`OutOfDomain` is logged, never a pass). |
| `harness.jl` | `observe` (Asap through exported names only), the calibrated rule, T8 superposition, shadow checks, T9 derivative checks, `run_case`. |
| `tolerances.jl`, `tolerances.toml`, `absolute_tolerances.toml` | τ per (check, quantity) from calibration; Asap's documented absolute thresholds, each with a condition the harness verifies on the shadow before it excuses a refusal. |
| `known_open.toml` | Findings not yet fixed in Asap; `smoke.jl` marks them `@test_broken`. |
| `mutations.toml`, `run_mutations.jl` | §10: seeded mutants replaying the defect classes, and the hit-rate runner. |

## Freeze adapter

One line in `harness.jl` isolates a name the freeze is changing:

```julia
adapter_buckling_tangent(m, f, r, modes, seeds) = buckling_tangent(m, f, m.u, r, modes, seeds)
```

After 1.0.0 `buckling_tangent` loses its `u` argument: drop `m.u`. Every other Asap name
used is exported on both main and `review/freeze-final` (Section, Node, Element, Spring,
add_springs!, NodeForce, NodeMoment, Model, process!, factor_stiffness, load_matrix, solve,
full_displacements, RecoveryRow, recovery_map, demands!, modal_analysis, MASS_CONSISTENT,
MASS_LUMPED, solve_buckling!, ParameterSeed, modal_tangent, buckling_tangent,
AsapAnalysisError). The harness reads `model.u` (only in the adapter) and sets
`element.Ψ`; if the freeze makes either private, those two lines change.

## Validity domains

| T | exact for | out of domain |
|---|---|---|
| T1 | statics, buckling (exact element); modal not compared (consistent mass is not exact under subdivision) | — (new nodes are free in all six DOFs, also in 2D) |
| T2 | everything, rotated | X/Y or θX/θY fixity differ at a node; a spring not isotropic in plan. Vertical members get roll Ψ ± θ (Asap's axis rule uses +X for them) |
| T3 | everything | — |
| T4 | bitwise statics and modal at β = 4^k; buckling to the calibrated rule | — |
| T5 | bitwise statics and modal at α, γ = 4^k; buckling to the calibrated rule | — |
| T6 | everything; P and T change sign only on reversed members | — |
| T7 | everything mirrored; T negated | a member with a non-default roll |
| T8 | statics: one factor, columns [all, A, B], all = A + B | — |

## The rule and its corrections to 0104

ratio = ‖x − y‖ / (κ ε max(‖x‖, ‖y‖, s)), τ = max(1, 20 × p99) on clean main. Things in
0104 rev 3 that turned out wrong or incomplete, and what the harness does instead:

1. **Eigenvalue κ.** 0104 sets κ = 1 for eigenvalues. For a near-singular pencil the
   error of a small λᵢ is ≈ ε λ_max, so κᵢ = λ_max/λᵢ (Golub & Van Loan §8.7.2). Modal
   uses that; buckling uses the first-order state's Skeel κ.
2. **Recovered forces.** ‖R‖ is the wrong scale for reactions and end forces: a force
   recovered from u carries an error ~ε|K||u|, which far exceeds ε‖R‖ next to a short stiff
   member or under cancelling loads. Force groups use s = max(|K||u|) from the shadow.
   Before this change the degenerate regime gave ratios up to 2e5 on every check alike.
3. **Buckling is never bitwise under T4/T5.** The exact search starts power iteration from
   v = ones, which DOF-wise scaling does not preserve. Statics and modal are bitwise.
4. **β = 4^k, not 2^k.** The mass Cholesky takes √ of β³ factors; 4^k keeps them exact.
5. **Asap's stated root tolerance.** Buckling factors are found to 2e-10 relative (A-724), so
   a buckling ratio passes when r ≤ τ or r κ ε ≤ 2e-10 (shadow) / 4e-10 (two Asap solves).
6. **T2 about Z** is not exact for vertical members as 0104 states: Asap's axis rule uses
   +X as the reference for them, so the roll is compensated.
7. **T1 new nodes** must be free in all six DOFs even in 2D; restraining them out of plane
   braces the member.
8. **Supports are drawn until the shadow certifies stability**, not Asap: otherwise Asap
   refusing a stable model is silently redrawn. A refusal is allow-listed only if its
   documented condition holds on the shadow's matrices (`absolute_tolerances.toml`).
9. **ForwardDiff cannot pass through the eigensolvers or the root search.** T9's reference
   is the implicit-function derivative of the shadow's root, in BigFloat duals.
10. **Calibration excludes oracle-confirmed defects.** On a main with known defects,
    20 × p99 of all cases would set τ at the defects (buckling ratios reach 1e13). A case
    with a failed shadow or exact check is left out and listed in `tolerances.toml`.
11. **The count is a certificate only when K(λ) is monotone.** With members in tension
    (N⁰ of both signs) K_G is indefinite, the eigenvalues of K(λ) are not monotone in λ and
    the Wittrick–Williams count can decrease (seed … + 406: 3, 2, 1 at λ = 56000, 56411,
    56412). The shadow records every count it evaluates and a 12-point probe; a decrease
    puts the shadow buckling and T9 buckling checks out of domain. Asap's certificate rests
    on the same inertia count, so for such models it certifies nothing either: an open
    question for Asap, not settled here.
12. **T1 points are stratified.** Unstratified draws gave near-coincident points: pieces
    of ~1e-3 L, the degenerate regime judged with the original's κ.
13. T3, T6, T7, T8 were built although rev 3 defers T6/T8 to after the pilot (the brief
    asked for them).

## Defects 0104 lists that cannot be replayed here

Pre-fix commits are not usable: defects 5 and 6 were caught on unmerged branches, defect 1
is a shell-only pencil (d30711e), defect 4 is a tributary/strip kink (de63650, outside the
frame scope), defect 7 a snapshot. Their classes are replayed as mutants instead
(`mutations.toml`); defect 4 has none.

## Local numbers (Asap main 80c04c1, Julia 1.12.4, Apple M-series, 1 BLAS thread)

**Calibration** (day 2026-12-25, cases 1–480): 438 ok, 42 refusals allow-listed by their
shadow-verified condition. 335 cases enter `tolerances.toml`; the rest carry an
oracle-confirmed finding (below) and are listed there. Statics τ: shadow/ut 8.9,
shadow/ur 102, shadow/Rf 5.6, T1/ut 40, T2/ut 30, T3/ut 19, T6/ut 9.4, T8/ut 5.4; T4/T5
statics and modal bitwise (0). Modal ω 18–30; T9/modal_tangent 132, T9/buckling_tangent 471.

**False alarms on clean main** (day 2026-12-26, cases 1–240, fresh seeds): 217 ok, 22
allow-listed refusals, 1 refusal not allow-listed (F3). Of 49 seeds with a failure, 47 are
findings F1–F3 (each confirmed against the shadow); **2 are suite false alarms**, both
T9/modal_tangent (ratios 160 and 140 against τ 132, plain regime). In calibration the same
quantity has p99 6.6 and max 246 (n 586): its tail is heavier than 20 × p99 allows. The
κ used for an eigen-derivative is the eigenvalue's own λ_max/λᵢ; an eigenvector term
(λ_max/gap) probably belongs in it. Open, not fixed here.

**Hit rates** (§10; day 2026-12-27, 20 sets × 5 cases; a set catches the mutant when an
expected check fails on a (seed, check) that is clean on unmutated main):

| mutant | expected check | any failure |
|---|---|---|
| M1 false certificate (modal count from the next eigenvalue) | 20/20 | 20/20 |
| M2 ghost mode | 20/20 | 20/20 |
| M4 dropped adjoint term in `buckling_tangent` | 20/20 | 20/20 |
| M5 root 1 returned for every root | 20/20 | 20/20 |
| M6 dropped rotation in one element's K | 20/20 | 20/20 |
| M7a modal mechanism threshold 1e-10 → 1e-7 | **5/20** | 5/20 |
| M7b `PIVOT_RTOL` 1e-10 → 1e-7 | **1/20** | 1/20 |
| M8 flipped sign of the K_G chord term | 20/20 | 20/20 |

Six of eight meet the ≥ 19/20 rule. The two threshold mutants do not: a threshold moves a
result only on models within three decades of it, which random frames rarely are (M7a is
caught only in the κ > 1e8 bin, 5/11 sets), and `PIVOT_RTOL` (the stiffness factor's
pivot test, `factor_stiffness`) moves a result only on a K within 1e-7 of singular, which
even the near_singular regime rarely draws (1/20). Catching them
needs a generator regime aimed at each threshold (models placed at 10×, 1× and 0.1× of it)
or a direct boundary test in Asap's unit tests; 0104 §10's expectation that random seeds
catch threshold shifts is wrong for this suite.

**Findings on clean main** (`known_open.toml`; repros in the notes of the session):

- **F1, buckling pole returned as a root.** `solve_buckling!` returns a member's clamped pole
  in place of the true root next to it (day-25 seeds 29, 124: 57.8697 for 57.2832,
  136.3221 for 134.6166; day-26 seed 29 after T1/T2/T6: 351.194 for 349.700), and under
  similitude β ≥ 16 its roots are 1e-8–2.2e-6 high. Suspect `_J0_movers` in
  `src/Nonlinear/buckling.jl` (β and β³ terms in one Frobenius test).
- **F2, extreme scales.** Wrong or duplicate buckling roots in the extreme regime.
- **F3, a very short member breaks both eigensolvers.** A member of 1e-6 L: first buckling
  factor 26898 against the true 2.5719 (unconservative ×1e4) with a certificate count of 4
  against 16; modal misses ω² 1467.8 and 8300.8; both mass types refuse a stable model as a
  mechanism (ω² < 0). 20/54 degenerate cases fail a buckling certificate, 13/54 a modal one.

**Smoke:** 11 seeds, 711 checks pass, 2 `@test_broken` (F1); 38 s inside the testset,
51 s wall with compilation (above the ~30 s target).

## Not yet

Slurm chain, email, weekly scheduled task (0104 §2.6); smoke in Asap's `runtests.jl`
(needs StableRNGs in Asap's test extras).
