# Invariance harness (proposal 0104, pilot)

The continuous quality loop of proposal 0104 (rev 7) for Asap's frame statics, modal
analysis and buckling. It draws random frames from integer seeds, solves them through
Asap's exported API, and checks the results against exact transformations of the same
model, a BigFloat shadow solve and dual-number derivatives. It is not part of
`Pkg.test()`: it has its own environment (this folder) and does not touch `src/`.

```
julia --project=test/invariance -e 'using Pkg; Pkg.instantiate()'
julia --project=test/invariance test/invariance/smoke.jl                          # fixed seeds, pass/fail
julia --project=test/invariance test/invariance/run_seeds.jl FIRST LAST out.toml   # a seed range, all ratios kept
julia --project=test/invariance test/invariance/calibrate.jl out*.toml             # writes tolerances.toml
julia test/invariance/run_mutations.jl WORKDIR DAY SETS SIZE NPROC [ids…] [-- run_seeds args]  # §10 hit rates
julia test/invariance/run_mutations.jl prepare|set|tally …   # the same as Slurm array steps (header)
julia test/invariance/entry_test.jl WORKDIR NPROC [ids…]                          # A6 step 0: Asap's own suite vs the mutants
julia --project=test/invariance test/invariance/summarize.jl out*.toml             # findings vs candidate false alarms
```

`SUITE_VERSION` (`suite.jl`) is 4: suite 4 (Asap 1.1.0) adds the T2/T3 geometry term
(correction 17, A-1052) and draws the same models as suites 2 and 3. Suite 2 (A-963's threshold regime) changed which model a
seed draws in suite 1's plain share, so seeds name models only within one suite version.
Suite 3 (Asap 0.19.0) draws the same models as suite 2 but drops the
`threshold/modal_not_refused` check, so its outcomes are not comparable with suite 2's.

Seeds are integers; the nightly seed of case i on day yyyymmdd is
`1_000_003 * yyyymmdd + i` (§2.2). All randomness is `StableRNG(seed)`, so a seed means
the same model on every Julia version.

## Files

| file | what |
|---|---|
| `generators.jl` | `Spec` (a model as plain SI numbers), `generate(seed)`: 2D and 3D grid frames, 3–40 members, fixed or pinned bases, gravity, lateral and moment loads, in eight regimes (plain 2/9; threshold, tension, near_pole, degenerate, near_singular, cancellation, extreme ⅑ each; threshold takes the upper third of suite 1's plain share, so the other regimes draw the same models as in suite 1). `generate_stable` redraws supports until the *shadow* certifies K positive definite. `build_asap` is the only place a Spec becomes an Asap model. |
| `shadow.jl` | The BigFloat (192-bit) oracle. Independent exact beam-column element (series basis {1, x, E₂, E₃}, boundary-term stiffness, own consistent and lumped mass), own assembly and LDLᵀ. Eigenvalues by Wittrick–Williams/Sylvester counting and bisection (no eigensolver); buckling counts include the clamped member term J₀. Derivatives by the implicit function theorem on det(K(λ, p)) with `ForwardDiff.Dual{BigFloat}`. |
| `transformations.jl` | T1 subdivision, T2 rotation about Z, T3 translation, T4 similitude, T5 material/load rescaling, T6 renumbering and member reversal, T7 mirror; each returns the transformed Spec, the map of expected results and its domain (`OutOfDomain` is logged, never a pass). |
| `harness.jl` | `observe` (Asap through exported names only), the calibrated rule, T8 superposition, shadow checks, T9 derivative checks, `run_case`. |
| `tolerances.jl`, `tolerances.toml`, `absolute_tolerances.toml` | τ per (check, quantity) from calibration; Asap's documented absolute thresholds, each with a condition the harness verifies on the shadow before it excuses a refusal. |
| `known_open.toml` | Findings not yet fixed in Asap; `smoke.jl` marks them `@test_broken`. |
| `mutations.toml`, `run_mutations.jl` | §10: seeded mutants replaying the defect classes, and the hit-rate runner. |
| `entry_test.jl` | A6 step 0: `Pkg.test()` of Asap in a detached worktree per mutant (3 h cap); clean must pass. |
| `summarize.jl` | Splits a run's failures into oracle-confirmed findings and candidate false alarms (the calibration's rule). |
| `cluster/recalibrate.sh`, `cluster/seeds.toml` | Engaging Slurm chain, submitted in three stages: `submit cal` (setup → calibration array → calibrate), then `submit fa <calibrate job>` (false-alarm array → summary), then `submit hitrate <calibrate job>` (prepare → one-CPU array, one task per (mutant, set) → tally). Engaging's `mit_preemptable` QOS caps a user at 256 submitted jobs (array elements count), so submit each stage after the previous array drains. First run 29–30 Dec 2026 on Asap 1.1.0 (§ Suite 4 recalibration). |

## Asap names used (no adapter)

The freeze adapter is gone (0104 §A6 step 2): the harness calls the 1.x
`buckling_tangent(model, f, r, modes, seeds)` directly, with no `u` argument. Checked on
Asap 1.1.0 (cbf8104): every Asap name the harness uses is defined and exported (Section,
Node, Element, Spring, add_springs!, NodeForce, NodeMoment, Model, process!,
factor_stiffness, load_matrix, solve, full_displacements, RecoveryRow, recovery_map,
demands!, modal_analysis, MASS_CONSISTENT, MASS_LUMPED, solve_buckling!, ParameterSeed,
modal_tangent, buckling_tangent, AsapAnalysisError, AbstractLoad), and every `old` anchor
in `mutations.toml` occurs exactly once in `src/`. The harness sets `element.Ψ` and reads
`BucklingResult` / `ModalResult` fields; it no longer reads `model.u`.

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
14. **Eigenvalue-derivative κ (A-962).** The error of dλᵢ/dp computed from a backward-stable
    eigensolve (backward error ε λ_max in the M-inner product) is to first order
    ≤ ε λ_max (|φᵢᵀM_pφᵢ| + 2 Σ_{j≠i} |φᵢᵀA_pφⱼ| / |λᵢ − λⱼ|), A_p = K_p − λᵢM_p: the
    eigenvector error enters through the gaps to the neighbouring eigenvalues. T9/modal_tangent
    uses κ = ‖bound · p/λ‖ / (ε ‖dλ/dp · p/λ‖) (floored at 1), from the shadow's Float64 pencil
    and dual-number K_p, M_p. τ was not raised: p99 fell from 6.6 to 0.22, max from 246 to 0.46.
15. **T9/buckling_tangent has the root tolerance as a floor.** Asap's tangent is evaluated at
    its own root, known to 2e-10 (A-724); its error measured 0.1–0.5 × the root error. It
    passes when r ≤ τ or the relative error ≤ 2e-10, as the buckling factors do.
16. **Threshold regime (A-963).** Random models rarely sit near a documented threshold, so
    the regime places one there: c = 10^u, u uniform on [−1, 1], |u| ≥ 0.02; `:modal` scales ρ
    so min ω² (both mass types, shadow) = c · 1e-10; `:pivot` tunes sway springs so the scaled
    λ_min(D^-½KD^-½) = c · 1e-10. Above `PIVOT_RTOL` no pivot can be under it (each pivot of
    the unit-diagonal K is ≥ λ_min), so a threshold moved up is caught. Below it a refusal is
    not guaranteed (a pivot can sit far above λ_min; day-25 seeds 75 and 121 have
    λ_min < 1e-10 and are rightly accepted), so a `PIVOT_RTOL` moved *down* is invisible to
    random models: the boundary test covers it with an exact pivot.
17. **T2/T3 are not exact in Float64 for near-coincident nodes.** Rotating or translating the
    coordinates changes a µm member's represented length and direction by ≈ ε |X| / l. On
    degenerate seeds (L/l ≈ 1e6) the T2/T3 end-moment differences equal the difference between
    the *exact* shadow solves of the two Float64 models; Asap matches its own shadow in every
    model to ≤ 1.5e-12 of |k||u|. **Suite 4 (A-1052): the T2/T3 statics groups use κ + g,
    g = X∞ / l_min** (`geometry_term` in `harness.jl`; X∞ the largest coordinate magnitude
    of the original and the transformed model, l_min the shortest member). Derivation, an
    order estimate: the rounded coordinates move a member's chord by ≲ c ε X∞, so its
    stiffness by δKₑ ≲ c′ ε g |Kₑ|. That reaches member e's end forces directly (δKₑ u
    ≲ c′ ε g s, s = max|K||u| the force scale of correction 2) and through δu = −K⁻¹ δKₑ u.
    δKₑ u is a self-equilibrated load on member e's nodes, and its response is at most its
    response on member e alone (the rest of the frame only stiffens: qᵀK⁻¹q ≤ qᵀKₑ⁺q), so
    the second path is of the same order, not κ times it. A T2/T3 statics difference is then
    ≲ ε s (a κ + b g); dividing by ε s (κ + g) leaves a ratio ≤ max(a, b), whose constant
    calibration sets through τ (none is hand-picked). Day-25 seeds + 4 and + 204, which fail
    T2/T3 end forces with κ alone (ef_force 4.9 and 8.6, ef_moment 70 and 520), give ≤ 0.036
    with κ + g; plain frames have g ≈ 2–4, so their scale barely moves. The Skeel form
    κ (1 + g) also covers these seeds, but by a further factor κ (ratios ≤ 7e-5), which would
    blind T2/T3 statics on them. Eigenvalue checks under T2/T3 keep κ: they pass on both
    seeds (buckling ≤ 0.22, modal ≤ 3e-13), and buckling has the A-724 root floor.
18. **Statics: the error a recovered quantity inherits from u (suite 5).** The rule's force
    scale s ≈ |r||u| (correction 2) bounds the rounding of q = r·u, not the error it inherits
    from û. A backward-stable solve gives (K + δK)û = P + δP with |δK| ≤ cε|K|, |δP| ≤ cε|P|
    (measured: componentwise backward error 0.8–2.5 ε on the suite 4 false-alarm seeds), so to
    first order |û − u| ≤ cε w, w = |K⁻¹|(|K||u| + |P|), and |q̂ − q| ≤ cε |r|(|u| + w)
    (+|P_r| for a reaction): Skeel's componentwise bound, exact to first order.
    `propagated_scales` computes B = max |r|(|u| + w) per statics group from the shadow's
    Float64 K, for the original and for each transformed model (each is solved), and every
    statics check divides by at least εB (B/κ joins max(‖x‖, ‖y‖, s); no κ on this term, w
    already holds the conditioning). It dominates where a quantity is small against the forces
    that made it: a reaction moment the loads cancel (day 20270102 + 194: true −2.8e-55,
    Asap −5.3e-13, |r||u| 2.7e-14), a short member's axial force (relative errors to 1.4e-6).
    All 65 shadow statics failures of the suite 4 false-alarm run are ≤ 0.9 εB on Asap 1.2.0
    against a 384-bit shadow; T1/T6/T7/T8 statics failures on the same seeds pass (≤ 1.1).
19. **Modal eigenvalues: the shift-invert backward error (suite 5).** Correction 1's κᵢ =
    λ_max/λᵢ assumes a residual ≈ ε λ_max. Asap's shift-invert solve (σ = 0) works on K⁻¹M,
    of norm 1/λ_min: a Ritz residual ε|θ|/λ_min in θ = 1/λ is |δλᵢ| ≈ ε λᵢ²/λ_min, larger
    when λᵢ² > λ_max λ_min (a near-mechanism first mode). `modal_backward` takes
    η = max(λ_max, λᵢ²/λ_min); κᵢ = η/λᵢ for ω, and η replaces λ_max in the T9 modal bound.
    Measured (near_singular, λ₁ 2e-5–7e-6): mode 2 tangents off by 2e-9–1.5e-7 against
    ε λ₂/λ₁ = 1.4e-7–4.5e-7.
20. **Buckling factors: each factor's own condition (suite 5).** κ (the first-order state's)
    covers the error of N⁰, which scales every factor alike. A factor whose mode bends a
    short member is worse: to first order |δλ|/λ ≤ ε cᵢ, cᵢ = |x|ᵀ(Σ|Rₑ|ᵀ|kₑ(λN⁰)||Rₑ|)|x|
    / (λ|xᵀT′(λ)x|), x the null vector of T(λ) = K(λN⁰). `buckling_conditioning` estimates
    cᵢ in Float64 (inverse iteration, central difference for T′) and every buckling_λ check
    uses max(κ, cᵢ) per factor, the larger of the two models' under a transformation (T1's
    subdivided model has κ 1.2e8 where the original has 2.8e5). Measured on the nine suite 4
    buckling failures (384-bit shadow): every error ≤ 3.4 ε(c_K + c_N), up to 3.7e-7 relative.
21. **Buckling count at the certificate bound (suite 5).** Asap counts the factors below its
    bound for the problem it solved; when all factors carry the same N⁰ error (κ 5e6–3e9 on
    the four suite 4 count failures, each factor 3.6e-11–4.2e-9 low, ≤ 0.14 κε), the true
    λ₄ lands just above a bound set just above Asap's λ₄. The shadow check now passes a count
    between the true counts at bound·(1 ∓ m), m = max(τ κ ε, 2e-10), the error the factor
    check itself allows.
22. **T9 buckling tangent: short members (suite 5).** `buckling_tangent` documents its
    accuracy limit: through a member l in a frame of extent L, ≈ ε(L/l)²·λ/L for an end-node
    coordinate, ε(L/l)·λ/p for its property p. On the harness's scale (dλ/dp · p/λ, p = the
    median length for a coordinate) that is ε(L L_med/l² + L/l) for a node seed, l the
    shortest member at that node, and ε L/l for a property of member l; a load seed gets 0.
    `short_member_term(s, sd)` adds it to κ per seed direction, each entry divided by its own
    κ before the norm. Measured: day 20270102 + 6422, node seed off by 5.6e-4, the others
    ≤ 5e-10. A frame-wide l (the first form) gave t ≈ 1e12 to every direction on degenerate
    models and let a 57% node-seed error pass (+ 14035); per direction, the 45 seeds that need
    the term still pass, and their large errors are all node seeds at µm members, where the
    check is blind by Asap's own stated limit.
23. **T9 buckling tangent: tight clusters (suite 5).** A mode is "simple" at a 1e-6 gap,
    but Asap's root may sit 2e-10·λ from the true one (A-724), so its vector mixes the
    neighbours by ≈ 2e-10·λ/gap. The floor is 2e-10·max(1, λ/gap). Measured: + 5269 (three
    factors within 3e-5 of each other), every seed off by 2.7e-9–4.6e-9; the floor allows
    6.7e-6, an over-cover confined to such clusters.

## Defects 0104 lists that cannot be replayed here

Pre-fix commits are not usable: defects 5 and 6 were caught on unmerged branches, defect 1
is a shell-only pencil (d30711e), defect 4 is a tributary/strip kink (de63650, outside the
frame scope), defect 7 a snapshot. Their classes are replayed as mutants instead
(`mutations.toml`); defect 4 has none.

## Local numbers (suite 2; Asap main 80c04c1 = harness base 5ebe896, Julia 1.12.4, Apple M-series, 1 BLAS thread)

**Calibration** (day 2026-12-25, cases 1–480): 420 ok, 60 refusals allow-listed by their
shadow-verified condition. 386 cases enter `tolerances.toml`; 94 carry an oracle-confirmed
finding (mostly F2, extreme) and are listed there. Statics τ: shadow/ut 8.9, shadow/ur 102,
shadow/Rf 4.0, T1/ut 29, T2/ut 30, T3/ut 14, T6/ut 9.0, T8/ut 4.7; end forces T2 2.2 / 18.5
(force / moment), T3 2.4 / 21.9; T4/T5 statics and modal bitwise. Modal ω 15–28;
T9/modal_tangent **4.3** (p99 0.22, max 0.46; suite 1: τ 132, max 246); T9/buckling_tangent
299 (with the A-724 floor). T4/buckling_λ is 3.2e6: under similitude buckling is checked by
the root-tolerance floor, not by τ (correction 3).

**False alarms on clean main** (day 2026-12-26, cases 1–240, fresh seeds): 210 ok, 29
allow-listed refusals, 1 refusal not allow-listed (F3). 45 cases carry oracle-confirmed
findings (F1–F3 classes). One candidate remains by ratio (seed + 26, T9/buckling_tangent
470 vs τ 299); its relative error is 1.2e-11 < 2e-10, so the A-724 floor passes it.
**0 suite false alarms in 240.** The suite-1 false alarms (T9/modal_tangent, seeds 160 and
140 vs τ 132) now give ratios 0.03–0.24.

**Hit rates** (§10; day 2026-12-27; a set catches the mutant when an expected check fails on a
(seed, check) that is clean on unmutated main). Screen at 20 sets × 5 cases:

| mutant | expected check (screen, 20 × 5) | nightly sets (20 × 240) |
|---|---|---|
| M1 false certificate (modal count from the next eigenvalue) | 20/20 | — |
| M2 ghost mode | 20/20 | — |
| M4 dropped adjoint term in `buckling_tangent` | 20/20 | — |
| M5 root 1 returned for every root | 20/20 | — |
| M6 dropped rotation in one element's K | 20/20 | — |
| M7a modal mechanism threshold 1e-10 → 1e-7 | 9/20 | **≥ 20/20** |
| M7b `PIVOT_RTOL` 1e-10 → 1e-7 | 3/20 | **≥ 20/20** |
| M7c modal threshold 1e-10 → 1e-13 | 3/20 | **≥ 20/20** |
| M7d `PIVOT_RTOL` 1e-10 → 1e-13 | 0/20 | not reachable (correction 16); boundary test |
| M8 flipped sign of the K_G chord term | 20/20 | — |

The threshold regime is ⅑ of the draws, so a 5-case set rarely holds one. The nightly
column ran, in each of the 20 sets of 240, only the threshold and near_singular seeds
(1069 of 4800, without T9) on clean, M7a, M7b and M7c: a set caught on that subset is caught
in full, so these are lower bounds. On clean, 9 of the 1069 seeds fail, all buckling; 8 also
fail a shadow buckling check (findings), one (+ 465, T2/buckling_λ alone) is unexplained.

**Boundary test** (`boundary/test_thresholds.jl`, proposed for Asap's `test/`): 18/18 on
clean main; it catches M7a (4 failures), M7b (3), M7c (4) and M7d (2).

**Entry test** (A6 step 0, `entry_test.jl`): clean main passes Asap's own suite (43041
tests). Asap's suite catches **7 of 8** mutants (M1, M2, M4, M5, M6, M7b, M8); M7a passes it.
Bar ≥ 3: met. (The first attempt ran 5 suites in parallel at load ~150; three of them,
clean included, lost test files from their worktrees mid-run and hung to the 3 h cap; they
were rerun.)

**Statics end forces at short members** (day-25 degenerate seeds + 4, + 204, and a sweep that
splits one member of six plain frames at ξ = 1/r): Asap matches its BigFloat shadow to
≤ 1.5e-12 of each member's |k||u| in the original, T2 and T3 models; at every L/l from 1e2 to
1e6 the end-force error stays ≲ 200 ε |k_l||u_l| (digit loss, no defect). Relative to the
short member's own forces it grows ~(L/l)²–³; relative to the frame's largest end force it is
≤ 7e-12 at L/l = 1e2, ≤ 4e-9 at 1e3, up to 6e-6 at 1e4 and 6.5e-6 at 1e6. From L/l ≈ 1e4
Asap refuses some shadow-certified stable frames as mechanisms (pivot ratio ~(l/L)³ under
`PIVOT_RTOL`), with a message naming a DOF and "Add a support": documented behaviour, but
the message misleads. The T2/T3 failures on those seeds are correction 17.

**Smoke:** 14 seeds (plain, threshold accepted and refused, tension, near_pole,
cancellation, near_singular, degenerate and extreme refusals, F1, F2): 798 pass, 9
`@test_broken`; 37.7 s inside the testset, 47 s wall (budget 45 / 60).

**Findings on clean main** (`known_open.toml`; repros in the notes of the session). All three
are open on main and flip when 0066 lands (0.19): F1 and F3 are fixed on
`review/0066-sparse-eigen`, F2 refuses there.

- **F1, buckling pole returned as a root.** `solve_buckling!` returns a member's clamped pole
  in place of the true root next to it (day-25 seeds 29, 124: 57.8697 for 57.2832,
  136.3221 for 134.6166; day-26 seed 29 after T1/T2/T6: 351.194 for 349.700), and under
  similitude β ≥ 16 its roots are 1e-8–2.2e-6 high.
- **F2, extreme scales.** Wrong or duplicate buckling roots in the extreme regime.
- **F3, a very short member breaks both eigensolvers.** A member of 1e-6 L: first buckling
  factor 26898 against the true 2.5719 (unconservative ×1e4) with a certificate count of 4
  against 16; modal misses ω² 1467.8 and 8300.8; both mass types refuse a stable model as a
  mechanism (ω² < 0).

## Not yet

0 false alarms on fresh seeds (P6): the suite 4 recalibration has 195 in 20000 (§ Suite 4
recalibration); each class needs its scale term. Email and the weekly scheduled task (0104 §2.6); smoke in Asap's `runtests.jl` (needs
StableRNGs in Asap's test extras).

## Suite 3: Asap 0.19.0 (95b4663, 27 Dec 2026)

Changes for 0.19 (0066 sparse eigen, the 1.0 freeze, the lean pass):

- **The modal ω² ≤ 1e-10 refusal is gone** (0066 §2.7). A mechanism is now decided by the
  pivot test alone. So the following are deleted: the `threshold/modal_not_refused` check,
  the allow-list row and its `min_omega2_le_1e-10` condition, and mutants M7a and M7c. The
  threshold regime's `:modal` draws are kept, so seeds are unchanged, as soft, heavy models
  the shadow checks.
- **`buckling_tangent` lost its `u` argument** (the freeze). The adapter is deleted and the
  harness calls it directly.
- **Mutants M1 and M2 were re-anchored.** The lean pass moved their lines. M1 now sits in the
  shared certificate `_certified_lowest` (src/Dynamics/sparse_eigen.jl), so it reaches
  buckling as well. M2 duplicates mode 1 after the certified solve in `modal_analysis`. The
  entry test has not been rerun on these re-anchored mutants.
- **`boundary/test_thresholds.jl` is deleted.** Its PIVOT_RTOL half is now Asap's
  test/integration_and_api/test_pivot_threshold.jl. Its modal half is obsolete.
- **The SSIDS `:nonconvergence` data now carry `reason = :inertia`** (A-1061). The harness
  matches refusals by message text and exception type, not by that data, so nothing changes.

Results on 0.19 (local, Julia 1.12.4):

- **Seeds of the closed findings.** These pass every check: F1 (seeds 3,
  1_000_003·20261225 + 29 and + 124), F2 (seed 7), F3 (+ 58 and + 304) and day-27 + 465.
  Rows F1–F3 are deleted.
- **The nine failing seeds from suite 2's clean nightly subset.** Five now pass. The other
  four fail `shadow/buckling_count` (+ 4147, + 5038, + 7169, + 8243 on day 27), with the same
  keys as on 0.16. This is a harness artefact:
  - Asap's λ₄ is 2–3e-6 low, inside κε for κ = 5e10–1.6e11.
  - Its certificate bound λ₄(1 + 2e-6) then lies below the true λ₄.
  - Asap's count is right for the rounded problem it solves. The check needs a bound margin
    scaled by κ.
- **+ 8243 also fails `T9/modal_tangent` (r = 424), which is new on 0.19 and also a harness
  scale problem.**
  - Mode 2's tangent agrees with the shadow to 1e-9 relative.
  - That model has ω₂²/ω₁² ≈ 2e9 (a near-mechanism mode 1).
  - The sparse shift-invert solve's error grows with that ratio, which the gap-based κ
    (A-962) leaves out.
- **New finding F4 (loud, A-1068).** On smoke seed + 440, the T1 model was refused with
  `:multiplicity`, although the shadow finds four simple roots. Fixed in Asap 0.19.1
  (b564a5d), which floors the singular-path window at K̃'s rounding; the row is deleted and
  the smoke passes with nothing broken.

## Suite 4 recalibration on Engaging (Asap 1.1.0, 29–30 Dec 2026)

Provenance: Asap commit 4cac75c (`review/quality-harness` = main cbf8104, Asap 1.1.0, plus
the suite 4 harness), Julia 1.12.4, one thread, `cluster/recalibrate.sh` on
`mit_preemptable`. Seeds from `cluster/seeds.toml`: calibration day 20270101 cases 1–20000
(200 blocks of 100), false alarms day 20270102 cases 1–20000, hit rate day 20270103, 20 sets
of 240. Jobs: setup 35229333; calibration array 35229339 (blocks 143–147 hit the 2 h cap on
node2621, which printed nothing; every other block took 19–56 min, and the five were rerun
once as 35244887 without that node); calibrate 35244888; false-alarm array 35244889;
summary 35244890.

**Hit rate: not measured.** Both attempts died on the clean baseline, all 20 sets of 240 at
the per-set cap. 35244901 (1 h cap): every set pinned to one CPU by OMP_PROC_BIND (2.2 h CPU
in 1 h wall), fixed in 6e7ba69. 35273670 (4.8 h cap, 72 s per case): sets on their own CPUs
(87.6 CPU-h in 4.8 h wall, ~18 cores busy), still none finished, i.e. > 72 s per case where
the 1-CPU calibration jobs took 12–33 s. Twenty sets on one node run 2–6× slower than one
set per node (shared cores or memory bandwidth, not yet separated). The way that is known to
run is the calibration's: one 1-CPU array task per (mutant, set).

**Calibration.** 20000 cases; 453 carry a failed shadow or exact check under suite 3's τ and
are excluded (`excluded_findings`), so `tolerances.toml` is fitted on 19547. τ = max(1,
20·p99) as before; the stats are in the file.

**False alarms (P6 bar 0): 195 of 20000. Not met.** No τ was widened. The count is what the
rule predicts from the calibration set itself: on the 19547 calibration cases, 1–4 per mille
of the ratios of most checks already exceed their own τ (T9/modal_tangent 79 of 36000,
T9/buckling_tangent 147 of 35910, T7/ur 19, T7/Rm 17, T8/ef_force 17 of 18000), because the
ratio tails run far past 20·p99 (calibration max/τ: 1e2–1e12). At 480 seeds (suite 2) those
tails were not sampled. Each tail is a scale term the error model lacks, as A-1052 was for
T2/T3. Candidate false alarms by class (cases; a case can be in two):

| class | cases | regimes | likely missing term |
|---|---|---|---|
| T9/modal_tangent, modes 2 and 4 | 76 | near_singular 52, threshold 24 | the near-mechanism ratio ω₂²/ω₁² (suite 3 note on day-27 + 8243) |
| T9/buckling_tangent, modes 1–2 | 44 | degenerate 41 | short members (the T9 short-member note) |
| T7 (x → −x), ur and Rm | 40 | cancellation 30 | reactions that cancel: the load scale, not the reaction scale |
| T8 superposition | 25 | cancellation 13, degenerate 12 | as T7, and short members for ef_force |
| T1 subdivision | 20 | degenerate 6, plain 5, cancellation 4 | to be found (plain frames included) |
| T6 member reversal, T3, T2 | 13, 7, 4 | degenerate, cancellation | short members, cancellation |

**Oracle-confirmed failures in the false-alarm run** (`summarize.jl` counts 483 cases):

- 412 cases are refusals of a model the shadow certifies (all `AsapAnalysisError
  (:nonconvergence)`, loud): solve_buckling! Krylov–Schur non-convergence (tension, 82),
  inertia certificate mismatch (near_singular and threshold, ~100), SSIDS flag −5 in the
  buckling factorization (near_singular and threshold, ~80), "K(λ) is singular" (degenerate,
  ~55), modal backward error on eigenpairs 3–6 (near_singular and threshold, ~90).
- 4 cases fail `shadow/buckling_count` with code 4 against 3 (day 20270102 + 96, + 1375,
  + 11171, + 17474). This is the class suite 3 traced to a certificate bound inside κε of λ₄,
  a harness margin.
- 67 cases fail a shadow ratio: `shadow/P` on degenerate frames (42, ratios 3.5–3560 against
  τ 3.34; suite 3's τ was 1.83, so these cases were excluded from the fit, which truncates
  the fitted tail), `shadow/Rm` and `shadow/ur` on cancellation (23; ten Rm ratios are
  ~1e14, i.e. reactions whose exact value is ~0 and whose scale has no load term), and one
  `shadow/modal_ω2` (near_singular, 48.6).
- 5 cases fail `buckling_λ` past Asap's root tolerance under T1/T2/T3 on degenerate frames
  (ratios 237–5150, κ 4.5e3–2.8e5).

So the "findings" count is itself partly a scale artefact: a shadow ratio is judged by the
same τ rule. Calibration should exclude only exact-check failures (refusal, count) and
judge shadow ratios with the scale terms above, not by suite 3's τ.
