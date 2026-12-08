# `strip_split` system report (rule 12b; register A-47 3b-6)

Status: **results filled** from the full run on Asap **ddd7064** and **re-run on
bdbae28** after the 3b-6 fixes (8 Dec 2026; §6 gives both side by side, §7 marks findings
1 and 2 fixed). The relations (§2) were written and committed before any run (f358ddf);
the one correction since then (I2's condition) is marked in §2 with its reason. §2 is
left as written: where it names the 1e-9 m band merge, bdbae28 replaced that with the
cell's ltol (§7). Shape: framework §11.2
(menegroth `engine/docs/framework.md`).

Marking used throughout:
- **[hand]**: proven by a hand derivation written out here.
- **[construction]**: follows from how the split is built (argument given); the run only
  measures rounding and the profile tolerance.
- **[tested]**: only tested. It is checked numerically on the cases listed, and no
  derivation covers it.

## 1. Setup and conditions

- **Code.** Asap `src/Loads/strip_split.jl` at **ddd7064** (integration/phase0 with
  3b-1 to 3b-8 merged, plus 3b-8b fix 1: fourth powers as squared squares, results
  changed at rounding only), then at **bdbae28** (the one length rule, §7, and A-9 G5:
  generic in T, `strip_split_tangent`). The report branch is `a47/3b6-report`. If `strip_split.jl`
  changes, this report is stale until it is re-run.
- **Runner.** menegroth `scripts/runners/strip_split_report.jl`, run with an env that
  `Pkg.develop`s this Asap checkout. It takes the case sets and the reference helpers
  from `test/loads/test_strip_split.jl` and evaluates only that file's top-level
  definitions, so no testset runs. Single thread, `P = 5e3` Pa, beams at z = 3 m, every
  even edge's beam laid backward (A-26). Seeded randomness only
  (`MersenneTwister(0x3b6)`, Julia 1.12.4).
- **Time cap.** Each case is capped by the process cap of the driver loop in the runner
  header (600 s). Every row is written as soon as its case finishes. If the cap fires,
  `--resume` writes the running case as `timeout` and continues after it.
- **Data**: see §6.0 for the path and the sha256 of each file.
  - `cases.csv`: one row per case, throws and timeouts included.
  - `beams.csv`: one row per beam of every case that ran.
  - `relations.csv`: one row per relation check.
  - `relations_declared.csv`: the table of §2, as the runner holds it.

**Outputs** (all SI, at `P`):

| column | meaning |
|---|---|
| `F_N` (beams.csv) | beam total, ∫ w·p along the beam (N), exact for the piecewise-linear profile |
| `peak_width_m` | peak of the width profile w (m = load per length / p) |
| `nodes`, `moment_nodes` | breakpoints of the width and root-moment profiles |
| `Cx_Nm, Cy_Nm, Cz_Nm` | ∫ root-moment profile × p along the beam: the global moment vector (N·m) |
| `tolF_N`, `tolC_Nm` | the bounds the profiles carry: 1e-4 × peak × length × p (widths: two axes only), + 1e-12·p·A (rounding) |
| `F_beams_N`, `F_zones_N`, `n_zones` | Σ beam totals; Σ zone `NodeForce` (positive down); number of zones |
| `total_err_N`, `total_bound_N` | F_beams + F_zones − p·A_net, and Σ tolF |
| `mom_res1/2`, `mom_bound1/2` | moment-balance residual and bound about o1 = (1.7, −2.3) and o2 = (−11, 5): `_ss_closure` of the test file with the withheld root moments added (I2, §2) |
| `withheld_Nm`, `withheld_edges` | ‖root moment withheld on `:continuous` roots‖ (N·m) and the number of `:continuous` edges rooting a cantilever (I2) |
| `rootM_norm_Nm` | ‖Σ beam root moments‖ |
| `runtime_s` | one `strip_split` call, after a warm-up. The first case on a new code path can include compilation (holes, zones), so read medians per family. |
| `I*`, `H1_hand_err` | invariant and hand checks (§2), per case |
| `status`, `message`, `expect`, `outcome_ok` | ran / threw / timeout; the message; the outcome expected by design (§2 I10) |

## 2. Expected relations (written before any run)

A violation is a finding to explain (§7), not an automatic failure.

### Invariants: every case, within the stated bound

| id | parameter | output | relation | conditions | basis |
|---|---|---|---|---|---|
| I1 | any | Σ beam force + Σ zone force | = p·A_net | bound Σ tolF | [construction]: each point's load is shared s_k + s_o = 1. A supported strip's lever reactions sum to its load. A cantilever gives all of it to its root. A zone goes whole to a node. With one axis, and on rectangles, the profiles are exact, so the bound is rounding only. |
| I2 | any | moment about o1, o2, with the withheld root moments W added back | residual ≤ `_ss_closure` bound + W's profile tolerance | profile tolerances | [construction] (statics of the lever rule, the cantilever root moment and the rigid zone). Two points, so force and moment balance both hold. **Corrected after the first run** (below). |
| I3 | p → 3p | profiles per unit p; zone node loads | profiles bitwise; node loads × 3 (rtol 1e-14) | all | [construction]: widths are per unit pressure; zone loads are p·A. |
| I4 | rotate 37° about the origin, translate (5.3, −2.1), axes rotated | per-beam totals; ‖root moment‖; zone force | unchanged | within both splits' bounds | [construction]: the split uses only relative geometry. Rounding can push near-degenerate cells across the absolute thresholds (band lines merged within 1e-9 m, \|cos\| ≤ 1e-12), so a violation there is expected at the §5 breakpoints. |
| I5 | vertex order reversed, same beam objects | per-beam loads | unchanged; bitwise recorded | within bounds | [construction]: the split runs on the CCW loop. |
| I6 | mirror x → −x, axes mirrored | per-beam totals; ‖root moment‖ | unchanged | within bounds | [construction] |
| I7 | axis order swapped | per-beam totals; ‖root moment‖ | unchanged | two axes | [construction]: the share is symmetric in k, o. The second axis enters as the exact perpendicular of the first, so a swap also flips one axis's sign. |
| I8 | plan × 2 | totals; ‖root moment‖ | × 4, × 8; bitwise recorded | bounding diagonal ≥ 1 m | [hand]: shares depend on L⁴ ratios (scale-free); width ∝ length; root moment per length ∝ length². The length tolerance has a 1 m floor (1e-6 × max(diag, 1 m)), so exact scaling holds only above it. The 1e-9 m band merge is absolute, so near-coincident band lines can break bitwise equality. |
| I9 | one axis | profiles | bitwise the `AreaLoad` split | one axis, no free edge, no hole | [tested] (3b-1 contract) |
| I10 | any | outcome | ran, or threw by design with the named message | `expect` column | the design's refusals (§5) |

**Correction to I2 (8 Dec 2026, after the first full run).** As written, I2 asked the
beam forces, the beams' root moments and the zone loads to reproduce the slab load's
moment in every cell. That condition was wrong. Under the 3b-5 design (user, 7 Dec 2026) a
cantilever strip rooted on a `:continuous` edge gives its root moment to the next panel
(the slab continues over the beam), and that beam gets none. In such a cell the loads
`strip_split` returns are not meant to balance the slab load's moment; they fall short by
exactly the withheld root moment W. The first run (data `data_ddd7064`) showed 106 of 860
cells violating I2 as written, every one of them with a cantilever on a `:continuous` root,
and none without.

I2 is restated exactly rather than restricted: W is added back as the beams' own root
moments are. W is the integral over each `:continuous` edge of the root-moment profile
that `strip_split` builds for a `:discontinuous` root (`_cantilever_moment_profile`, the
same loop, frames, pieces and edge types, so the shares are the cell's own); its bound is
1e-4 × that profile's peak × the edge length × p, as for the delivered profiles. The
runner's `withheld` does this. Two checks keep the correction honest:
- **[hand] on rectangles.** On the 224 fixity cells that run (6 × 8 m, all 81 edge
  strings, axes xy, x, y), W equals the hand moment of `rect_hand` (s·L²/2·W per
  `:continuous` root, at the cell's own share) to 1.8e-17 × p·A·D (probe
  `p3b6/probe/withheld_hand.jl`).
- **Nothing hides behind it.** The direction and the bound of I2 are unchanged; W is
  zero in every cell with no cantilever rooted on a `:continuous` edge, so there I2 is
  the original check. Counts are in §6.

W comes from the code under test, so I2 checks the statics of the reactions (forces, lever
rule, delivered and withheld root moments, zones) given the root-moment closed form. The
closed form itself is checked against the independent ray-cast reference
(`_ss_ref_moment`) in `test/loads/test_strip_split.jl`, not here.

**Correction to the rounding term (8 Dec 2026, after the bdbae28 run; I1, I4 to I8).**
Each per-beam bound carried a rounding term 1e-12·p·A (× D for a root moment). Rounding
does not scale with the area: a beam's total is built from coordinate differences whose
error is ~eps·D, D the farthest vertex from the origin, so it scales with D². On a needle
(case 826, triangle apex 0.001°, A = 8.7e-4 m², legs ~10 m) the area term is 1e5 × too
small, and I4 failed at 1.32 × the bound with the code not at fault (§7 finding 4). The
term is now 1e-12·p·max(A, D²) (× D for moments), in the runner's `summary`; bounds only
loosen (by the factor D²/A where D² > A). The relation and its direction are unchanged.

### Hand relations: aligned rectangles and the series built on them

Notation: rectangle [0, Lx] × [0, Ly]; edge 1 bottom, 2 right, 3 top, 4 left. Axes
along x and y. c(a, b) for strip end types a, b: 5/384 both pinned, 1/192 mixed, 1/384
both fixed, 1/8 with one end free, ∞ with both free (McCormac 9e Fig. 6.2, as cited in
`strip_split.jl`). c_x = c(t4, t2), c_y = c(t1, t3).

**H1 [hand]: per-beam totals and root moments of an aligned rectangle (`rect_hand`).**
Every x-strip has length Lx and the same end types, and likewise every y-strip, so the
shares are constant:
s_x = c_y Ly⁴ / (c_x Lx⁴ + c_y Ly⁴), and s_y = 1 − s_x (s_x = 1 if c_y = ∞, 0 if
c_x = ∞; one axis: s = 1 along it).
- Axis k strips supported at both ends: the lever rule with constant share puts half on
  each end, so beam totals are p·s_k·L_k·W/2 at each end (W the width across, A = L_k W).
- One end free: the root takes p·s_k·L_k·W. On a `:discontinuous` root it also takes
  the moment p·s_k·L_k²/2·W along n × (0, 0, −1), with n the strip direction from the root:
  edge 4 (0, 1, 0), edge 2 (0, −1, 0), edge 1 (−1, 0, 0), edge 3 (1, 0, 0). A
  `:continuous` root takes no moment.
- Holds for any edge types, one or two axes. Compared to 1e-12 relative to p·A (and
  p·A·D for moments). Used by: the aspect, fixity and overhang families; skew at ψ = 90°;
  parallel at β = 0; the weird high-aspect rectangles. Also checked: the 3b-8 hand L
  (shares 1/2, 1/82, 81/82; lever reactions 209/246, 49/246; per-edge totals
  p·(2a + 4c, 2b, 4c, 4c, 2b, 4c + 2a), where a, b, c = 209/246, 49/246, 81/82, from the
  test file).

**H2 [hand]: aspect.** Two axes, edge types fixed, r = Ly/Lx ≥ 1 increasing. The long
beams (edges 2, 4) carry the x-strips (the short span). Their fraction of p·A is
s_x = c_y r⁴ / (c_x + c_y r⁴), which strictly increases in r. Relation: the fraction is
not ↓ along r ∈ {1, 1.25, 1.5, 2, 3, 5, 10, 20, 50}. (The short beams' total
p·Lx·Ly·s_y/2 ∝ Ly/(c_y Ly⁴ + c_x Lx⁴) falls for Ly > (c_x/(3c_y))^¼·Lx, so for r ≥ 1
with equal c it falls too. This is not checked separately because H1 pins the values.)

**H3 [hand]: fixity.** Two axes, aligned rectangle. Edge e changes from `:discontinuous`
to `:continuous` while the opposite end stays supported. c of e's axis falls (5/384 → 1/192
or 1/192 → 1/384), so s_e's axis rises at every point. Relation: the beams on e and its
opposite edge (they receive e's axis) are not ↓; the two other beams are not ↑. This is
clean only where each beam receives one axis (rectilinear cells, axes along the edges). On
a slanted beam that receives both axes the direction of its total is ambiguous; there
it is to be observed, and it is not checked.

**H4 [hand]: cantilever root type.** Same rectangle, but e's opposite edge is free.
c = 1/8 whatever the root's type, so the forces are bitwise unchanged. The root moment
on e goes from p·s·L²/2·W to 0.

**H5 [hand]: overhang a ↑ (b = 6 m along x, a along y, edge 1 the root).**
- `ddfd`, two axes: the x-strips span 6 m pinned-pinned (c = 5/384); the y-strips are
  cantilevers (c = 1/8). s_y = K/(a⁴/8 + K) with K = (5/384)·b⁴ = 16.875 m⁴. Root moment
  M(a) = p·b·a²·s_y/2 ∝ a²/(a⁴/8 + K), and dM/da = 0 at a⁴ = 8K, so
  **a\* = (8·5/384)^¼·b = 3.409 m**. M rises to a\* and then falls; M → 0 as a → ∞,
  because the side beams take the slab. On the grid {…, 3, 3.4, 4, …}, by hand:
  M ∝ 0.333, 0.344, 0.327, so the argmax is 3.4.
- `dfff`, two axes (x-strips free at both ends, s_y = 1), and `ddfd` with one axis y:
  M = p·b·a²/2, monotone ↑; the beam total is p·a·b.
- So **"overhang ↑ ⇒ root moment not ↓" holds only without supported side edges.**

**H6 [hand]: near-alignment bound.** Rectangle, no free edge. Both axes are turned by β
from the edges. A point's x-strip still runs edge 4 → edge 2 unless the point lies in one
of the two corner triangles of area Lx² tan β / 2 swept by the tilted strips. Likewise
for y, with Ly² tan β / 2. Outside the triangles, both strips through a point have
lengths L/cos β with the same end types, so its share is unchanged (L⁴ ratio). Its lever
fraction is unchanged too, because the fraction along a line between two parallel edges is
x/Lx. A changed point moves at most its own load p per unit area off any one beam. So
**|F_e(β) − F_e(0)| ≤ p·(Lx² + Ly²)·tan β + tolF_e(β) + tolF_e(0)**. Grid
β ∈ {1e-12, …, 1e-4} rad on 20 × 0.5 and 6 × 8; one and two axes (one axis: the x
triangles only, so it is looser).

### To observe (no direction claimed)

| id | parameter | output | what is checked |
|---|---|---|---|
| O1 | skew ψ ∈ {90, 75, 60, 45, 30, 20, 15, 10, 5}° of a 6 × 4 parallelogram (base along x); axes x, y and axes along the slanted side; `dddd`, `cdcd` | per-beam totals | no jump between grid neighbours; ψ = 90° equals H1. With x, y axes, every x-strip has length 6 while the y-strips shorten into the end triangles, so the share to the slanted beams varies along them. The direction with ψ is not derived. |
| O2 | axis angle β (two axes 0:2.5:90°, one axis 0:5:180°) on rect 6 × 8, `lshape_big`, `trapezoid_skew`, `concave_10gon` | per-beam totals | Continuity: the totals are area integrals of shares whose jump lines move continuously with β, so no jumps are expected except at named breakpoints (§5). Screening rule: a step > 10 × both neighbouring steps and > 1e-6·p·A is flagged and inspected by hand. The rule's thresholds are a screen, not a criterion. |
| O3 | hole side h ∈ {0.5, …, 7} m, centred in a 10 × 8 bay, `cdcd`; axis x, axes x-y and 20° | per-beam totals | Recorded. The sum is I1: d(total)/dA_hole = −p exactly. |
| O4 | all | `nodes`, `moment_nodes`, `runtime_s` | Node count and time against geometry (slivers, misalignment, many vertices). |

Relations in the brief that were dropped or changed:
- "overhang ↑ ⇒ root moment not ↓" holds only without supported side edges (H5).
- "continuous ⇒ that axis's share not ↓" holds per point for strips supported at both
  ends. For cantilever strips there is no change (H4). For beam totals it holds only on
  rectilinear cells (H3).
- "hole size ↑ ⇒ total ↓ by p·ΔA" is I1.

## 3. Sweeps

All on `P = 5e3` Pa, beams on every non-free edge, even edges laid backward.

| family | grid | fixed | cases |
|---|---|---|---|
| aspect | Ly/Lx ∈ {1, 1.25, 1.5, 2, 3, 5, 10, 20, 50}, Lx = 6 m | two axes x, y; `dddd`, `cccc`, `cdcd`, `dcdc` | 36 |
| fixity | all 3⁴ edge-type strings over {c, d, f} | 6 × 8 m; axes x-y, x, y | 243 |
| overhang | a ∈ {0.5, 1, 2, 3, 3.4, 4, 5, 6, 8, 12, 20} m | b = 6; `ddfd` x-y, `dfff` x-y, `ddfd` y | 33 |
| skew | ψ ∈ {90, 75, 60, 45, 30, 20, 15, 10, 5}° | 6 × 4 parallelogram; `dddd`, `cdcd`; axes x-y or along the side | 36 |
| angle | β two axes 0:2.5:90° (4 cells); one axis 0:5:180° (rect, L) | cell types fixed (rect `dddd`, others alternating c/d) | 222 |
| parallel | β ∈ {0, 1e-12, 1e-11, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 1e-6, 1e-4} rad | 20 × 0.5 and 6 × 8 `dddd`; one and two axes | 40 |
| holes | side h (8 values × 3 axis sets); gap to edge 4 and between two holes d ∈ {1, 0.1, 1e-2, 1e-3, 1e-4, 3e-5, 2e-5, 1e-5, 5e-6} m | 10 × 8 `cdcd`, x-y axes for the gaps | 42 |

Recorded per case: the columns of §1 (per-beam total, peak width, node counts,
moment-balance error, zone loads, root moments, throw and message, runtime). Every
case also runs the invariants I3–I9, which means up to 7 `strip_split` calls per case.

## 4. Weird shapes (seeded, reproducible)

Built from the test file's own generators where they exist.

| set | source | cases |
|---|---|---|
| `_SS_CASES` × `_SS_AXES`, one axis and the perpendicular pair, alternating c/d | test file | 112 |
| `_SS_WILD` + `_SS_OVERHANG` with their axis sets (chevron, comb, dumbbell, spiral, sliver, holes, curved and sawtooth overhangs) | test file | 40 |
| `_SS_ZONES` (corner L, L ring, U ring, past both ends, hole in an overhang, hole notch) | test file | 11 |
| hand L (3b-8) | test file values | 1 |
| slivers: triangle with apex α ∈ {10, 1, 0.1, 0.01, 0.001}°, x-y and x | new | 10 |
| near-collinear vertex ε ∈ {1e-2, …, 1e-10, 0} m off an edge | new | 6 |
| short edge δ ∈ {1e-3, 1e-5, 1e-6} m (tolerance 7.2e-6 m) | new | 3 |
| high aspect 100 × 1, 1000 × 1, 0.05 × 50 (H1 applies) | new | 6 |
| deep L (10 m arms) and U (6 × 10 m), thickness t ∈ {2, 0.5, 0.1} m, x-y and 30°; U at t = 0.5 with free tips | new | 14 |
| many vertices: regular 8, 32, 128-gons; stars of 5, 12, 40 points; axes 0°, 17° | new | 12 |
| random star-shaped cells, 5–24 vertices, 15% free edges, random axis angle (seed 0x3b6) | new | 20 |

Total: **235 weird + 652 sweep = 887 cases** (`_SS_ZONES` holds 11 axis sets, not 10;
the skeleton's count was off by one).

## 5. Breakpoints and known limits (from register A-47)

Expected throws by design (the runner's `expect` column):
- **One axis, a strip free at both ends throws** (`one_way.jl`: "…runs between two edges
  that are not supports…"). A zone there would silently accept a wrong choice of axis, so
  this stays loud (3b-7). Fixity family: one axis x with edges 2 and 4 free, or y with
  edges 1 and 3 free.
- All edges free: "every edge is :free".
- A hole within the length tolerance (1e-6 × diagonal, ≥ 1 m floor) of the outline or of
  another hole: "comes within" / "come within". An edge no longer than the tolerance:
  "no longer than the tolerance".
- A zone centroid equally near (1e-9 relative) two beam-end nodes: "equally near" (ties).
  The random set lists it as a known limit.

Known limits, logged and not fixed:
- **Near-parallel axis:** a 20 × 0.5 m strip with the axis 1e-10 to 1e-9 rad off throws
  "did not reach 1e-4 of its peak in 40 bisections" (the register's statement before this
  report; on ddd7064. Fixed in bdbae28 for L·β ≤ ltol; the thin long cells after a motion
  just above ltol that still threw run since the follow-ups, §6.4 and §7 finding 1). The parallel family marks β > 0 as
  `limit:40 bisections`. The run measured the
  range and found the cause; the register's explanation (a cross extent under the 1e-9 m
  filter) was not it. See §7, finding 1.
- **`pressure_seed` reads p from the split** (`split.loads[1].pressure`; `TributaryLoad`
  is mutable). It is wrong only if the documented do-not-mutate rule is broken. Not
  exercised here.
- **A neighbour's zone gives a false positive:** seeding one cell's pressure throws when a
  neighbour's zone load sits on a shared node. This is loud; the workaround is to list it
  with a zero seed. Not exercised here.
- **Straight segments only** (user, 7 Dec 2026). w is arctan/log, so the profiles are
  piecewise linear within a *sampled* 1e-4 × peak (¼, ½, ¾ of each segment at tol/2).
  That is not a proven bound. The worst measured before this report was 0.54 × tol.
- **Nothing is resolved below ltol** (user, 8 Dec 2026, follow-up 1). A profile segment
  no longer than ltol along its beam is accepted unrefined. Its end values are exact, so
  its interpolant lies between them; a width is ≥ 0, so the true width and the
  interpolant both lie in [0, W] (W the largest true width on the segment) and the load
  it misplaces is at most W·ltol, its moment about o at most W·ltol·r (r the farthest
  point of the segment from o); 2W·ltol for a root-moment vector [hand]. W is the true
  largest value, which the samples can miss; strip_split's own total check
  (Σ Lb·tol + 1e-12·A) does not include this term, so a cell where it mattered would
  throw, not pass silently.
- **ENGINEERING JUDGMENT versus statics:** which load a strip carries (the
  fixity-weighted Grashof share, equal mid-span deflection of crossing strips, equal EI
  both ways) is ENGINEERING JUDGMENT; no textbook or code states the split. Its reactions
  are statics: the lever rule, the cantilever root moment, and the rigid zone to the
  nearest node. Fixity enters only through c and does not weight the reactions. The
  nearest-node choice for a zone is also ENGINEERING JUDGMENT. This report tests the
  split's consistency and its statics; it cannot validate the judgement.
- Also logged: the cantilever moment profile refines over supported pieces' breaks
  (extra nodes); eccentric beams take the root moment about the slab edge line;
  `scripts/runners/strip_split_svg.jl` does not draw zones.


## 6. Results

### 6.0 Run and data

Two code states were run with the same runner and the same 887 cases.

- **ddd7064 (first full run).** Asap **ddd7064** (integration/phase0), developed from
  `/private/tmp/claude-501/s/795240129687/scratchpad/asap-int`. Runner: menegroth
  `scripts/runners/strip_split_report.jl` at ffec426b (the I2 correction of §2). Data:
  `/private/tmp/claude-501/s/795240129687/scratchpad/p3b6/data_ddd7064b/`. The run before
  it, with I2 as first written (runner 9c3bdf47), is in `…/p3b6/data_ddd7064/`; apart from
  the I2 columns and the runtimes the two runs' `cases.csv` agree cell for cell, and their
  `beams.csv` files are identical.
- **bdbae28 (after the 3b-6 fixes).** Asap **bdbae28** (integration/phase0: the one length
  rule of §7 findings 1 and 2, and A-9 G5: `strip_split` generic in T,
  `strip_split_tangent`), developed from the same checkout. Runner: menegroth 526707af
  (ffec426b plus the `ltol` argument that `_grashof_frames` and `_grashof_pieces` take
  since bdbae28; no relation or case changed). Data:
  `/private/tmp/claude-501/s/795240129687/scratchpad/p3b6/data_bdbae28/`.
- Both: Julia 1.12.4, `-t 1`, `P = 5e3` Pa, 8 Dec 2026. Driver: the loop in the runner
  header, 600 s cap per process, `--resume`. Each run finished in one process with no
  timeout. The data folders are scratch: copy them before the scratchpad is cleared.

| file | ddd7064 (`data_ddd7064b`) sha256 | bdbae28 (`data_bdbae28`) sha256 |
|---|---|---|
| `cases.csv` | `244e7abde16ffaca8c7ae82890f68af908f721b8f7ed41e25fa5807087b1a803` | `fdeff9f84ab231c0f8b725264d88e666d397d9b1dcdcb1afc441f2d8ae9814a3` |
| `beams.csv` | `121ea1eca206dedf7e826d048db933b683c6d43489b2dc9126accb479e544401` | `507207e20e5d35f40f50d7a42eaca5cd543a4b9e028025ad1ac4d5dfa995028b` |
| `relations.csv` | `64f97469846f09cde1ba7e3257500ae3c51098503daebb4a3d4f133cf308cb62` | `9f24d021715d23eeaffbf2d4709f2f7fc8682e28380833284cb4ea0a37014c69` |
| `relations_declared.csv` | `d740657c4946a93289ff59b6464a7c222b8843301f6a5987370c1472df8380e1` | `d740657c4946a93289ff59b6464a7c222b8843301f6a5987370c1472df8380e1` (same) |

**What changed between the runs** (every `cases.csv` column but `runtime_s`, and every
`beams.csv` row, compared cell for cell). 866 of 887 cases are unchanged; in 844 of the
860 cases that ran both times the beam rows are identical. The 21 that changed:
- 574–576 (20 × 0.5, two axes, β = 1e-10 to 1e-9) threw on ddd7064 and run on bdbae28,
  with 2 nodes per beam.
- 577–580 and 595–600 (the parallel family, two axes, β ≥ 3e-9): beam totals move by at
  most 5.6e-7 p·A (579, β = 1e-6, where L·β equals ltol), within the per-beam profile
  tolerance (5.0e-5 p·A) and within H6's p·(Lx² + Ly²)·tan β. On 20 × 0.5 the beams now
  carry 2 nodes up to β = 1e-6 (L·β ≤ ltol; was ~5,600 from β = 3e-9).
- 644 (holes 1e-4 m apart): its I4 no longer throws (finding 2).
- 821, 829, 830, 859 (weird): totals move by at most 4.9e-8 p·A (829, vertex 1e-6 m off
  an edge); 823 and 825 change one beam's node count (3 → 2) with the same totals to
  1e-17 p·A.

The probes cited below are in `/private/tmp/claude-501/s/795240129687/scratchpad/p3b6/probe/`
(Asap ddd7064, same env). The post-fix sweep is
`/private/tmp/claude-501/s/795240129687/scratchpad/p3b6tol/sweep_c2.log` (Asap bdbae28's
branch head c2ff31f, same code as bdbae28 for `strip_split`).

### 6.1 Relations

887 cases. ddd7064: 860 ran, 27 threw. bdbae28: **863 ran, 24 threw**, 0 timed out in
either. "× bound" is the measure divided by the relation's own bound (§2), so ≤ 1 holds.
Where a cell shows one value, the two runs agree.

| relation | checked (ddd7064 → bdbae28) | violated (ddd7064 → bdbae28) | worst (case), bdbae28 | note | basis |
|---|---|---|---|---|---|
| I1 force total | 860 → 863 | 0 | 0.168 × bound (857: regular 8-gon, axes 17°, `cdcd…`; −6.79 N against 40.4 N on p·A = 3.54e5 N) | same worst in both runs. With one axis, and on rectangles, every error is rounding | [construction]; the two-axis bound is the sampled profile tolerance, [tested] |
| I2 moment balance (corrected) | 860 → 863 | 0 | 0.186 × bound (799: curved overhang, one axis y) | 139 cells root a cantilever on a `:continuous` edge (W added back; worst 0.163 × bound, 802); 475 cells have a `:continuous` edge and no cantilever rooted on it (checked as first written; worst 0.181 × bound; 98 of them with a free edge or a hole, worst 0.181); on ddd7064, 721 cells with W = 0 had the first run's residual unchanged to the last digit. Same counts and worst on bdbae28 | [construction]; W on rectangles [hand] (§2) |
| I2 as first written (ddd7064 only) | 860 | 106 | 3.6e11 × bound (201: fixity `fccc`, one axis y) | all 106 root a cantilever on a `:continuous` edge; 0 violations in the other 721 cells. The other 33 cells that root one balance by symmetry (centred holes: W ≤ 4.4e-11 N·m, 8 cells W = 0 exactly) | the condition was wrong (§2) |
| I3 p × 3 | 860 → 863 | 0 | 0 (profiles bitwise, node loads × 3 to rtol 1e-14 in all) | | [construction] |
| I4 rigid motion | 860 → 863 | **4 → 1** | 826: 1.32 × bound | ddd7064: 577, 578, 644 threw after the motion (§7 findings 1, 2) and 826. bdbae28: 577 and 578 at 3.3e-6 × bound, 644 at 5.9e-13; only 826 is left (finding 4, the runner's bound). Next worst, unchanged: the one-axis slivers, 0.33 × bound (824, apex 0.01°) and 0.018 (822, 0.1°), then 0.016 (839, 1000 × 1) | [construction] |
| I5 vertex order | 860 → 863 | 0 | 1.3e-12 × bound (634) | bitwise in 846 → 849; the 14 others are the 20° holes sweep (8) and `_SS_WILD` cells (6), in both runs | [construction] |
| I6 mirror | 860 → 863 | 0 | 1.5e-4 × bound (737: `bay_offset`, one axis 31°) | the one-axis bound is rounding only (1e-12·p·A per split), so this is ~3e-16·p·A | [construction] |
| I7 axis swap | 519 → 522 | 0 | 3.2e-5 × bound (807: corner L zone, 20°) | two axes only | [construction] |
| I8 plan × 2 | 860 → 863 | 0 | 1.5e-4 × bound (572: 20 × 0.5, β = 1e-12, two axes) | bitwise in 856 → 862. ddd7064: 572, 577, 594, 595 were not bitwise (the absolute 1e-9 m band merge, as §2 expected). bdbae28: only 572; the band merge is now ltol, which scales. 572 sits at the absolute 1e-12 m edge-along-axis rule (the short edges' extent across the near-y axis is 5e-13 m in place, 1e-12 m doubled); inferred, not probed | [hand] |
| I9 one axis = AreaLoad | 190 | 0 | bitwise in all 190 | | [tested] (3b-1 contract) |
| I10 outcome | 887 | 0 | | 27 → 24 throws, each by design (§6.3) | design |
| H1 hand rectangle | 308 | 0 | 1.6e-16 relative (287: overhang `ddfd`, 6 × 6, two axes) | aspect 36, fixity 224, overhang 33, skew ψ = 90° 4, parallel β = 0 4, weird 7 (high aspect 6, hand L 1) | [hand] |
| H2 aspect | 32 steps | 0 | fraction on the long beams rises at every step; smallest rise 1.2e-6 of p·A (36: `dcdc`, r 20 → 50) | | [hand] |
| H3 fixity d → c | 72 pairs | 0 | no wrong-way change (worst 0) | | [hand] |
| H4 cantilever root d → c | 104 pairs | 0 | forces bitwise equal, root moment on e exactly 0, in all | | [hand] |
| H5 overhang | 3 series | 0 | argmax a = 3.4 (`ddfd` xy), 20 (`dfff` xy), 20 (`ddfd` y) | as derived: a* = 3.409 m | [hand] |
| H6 near alignment | 33 → 36 | 0 | 0.25 × bound (590: 20 × 0.5, β = 1e-4, one axis) | ddd7064: 3 throws (574–576) not counted (no F(β)); bdbae28: they run and are counted | [hand] |
| O1 skew | 128 steps | 0 flags | | §6.2 | observed |
| O2 axis angle | 1224 steps | 0 flags | | §6.2 | observed |
| O3 hole size | 3 series | | | §6.2 | observed; the sum is I1 |

**Proven by hand vs only tested.** H1 to H6 and I8 rest on derivations in §2, and the run
measures rounding against them (H1 to 1.6e-16). I2's added term W is [hand] on
rectangles only. I1 to I7 are [construction] arguments; on two-axis cells their bounds
are the sampled profile tolerance (1e-4 × peak, a sampled check, not a proven bound, §5),
so a pass there is [tested]. I9 is [tested]. The O relations claim no direction. The
3b-6 fixes (§7) are [tested]: their regression tests and the sweep show the throws gone;
the load the length rule moves is bounded by H6 [hand] where H6 applies (aligned
rectangles turned β), and elsewhere only measured (≤ 4.9e-8 p·A in this run).

### 6.2 What was observed (O1 to O4)

O1 to O3 are the same in both runs (the cases they read did not change).

- **O1, skew (6 × 4 parallelogram).** No step was flagged. With axes x, y the slanted
  beams' (edges 2, 4) share of p·A rises steadily as ψ falls: `dddd` 0.165 → 0.332,
  `cdcd` 0.038 → 0.332 (ψ 90° → 5°). With the axes along the slanted side the share rises
  to a maximum near ψ = 30° (`dddd` 0.372, `cdcd` 0.360) and then falls to 0.335 at 5°.
  Both axis choices tend to the same ~1/3 as the cell flattens. [tested]
- **O2, axis angle.** No step was flagged. The largest step between grid neighbours is
  0.043 p·A with one axis on the 5° grid (rect 6 × 8 at β = 55°, L at 120°), and at most
  0.014 p·A with two axes on the 2.5° grid (trapezoid at 70°). [tested]
- **O3, hole size (10 × 8 `cdcd`, centred hole).** The sum is p·A_net exactly (I1). One
  beam's total is not monotone in h: with x-y axes the 8 m beams (edges 2, 4) rise from
  3.34 to 10.41 m²·p (h 0.5 → 6 m) and fall to 10.03 at h = 7; with 20° axes they peak at
  h = 5 (13.77). As the hole grows, the x-strips beside it shorten into cantilevers, which
  take a larger share. [tested]
- **O4, nodes and time** (one `strip_split` call; first case of a code path includes
  compilation, so read medians). bdbae28 run; ddd7064 in brackets where it differs:

| family | median | max (case) | max width nodes | max moment nodes |
|---|---|---|---|---|
| aspect | 0.017 ms [0.016] | 0.07 ms [0.10] | 2 | 0 |
| fixity | 0.009 ms [0.016] | 0.03 ms [0.10] | 2 | 2 |
| overhang | 0.010 ms [0.016] | 0.04 ms [0.03] | 2 | 2 |
| skew | 0.065 ms | 86 ms [90] (ψ = 75°, first two-axis skewed case: compilation) | 155 | 0 |
| angle | 0.70 ms [0.71] | 12 ms [2.6] (rect 6 × 8; ddd7064: concave 10-gon) | 260 | 0 |
| parallel | 0.016 ms [0.025] | 4.9 ms [9.2] (20 × 0.5, β = 1e-4) | **5,458** (20 × 0.5, β = 1e-4, two axes) [5,650 at β = 3e-9] | 0 |
| holes | 0.040 ms [0.044] | 76 ms [80] (first hole case: compilation) | 304 | 158 |
| weird | 0.051 ms [0.085] | 65 ms (star 40) | **19,478** (triangle apex 0.01°, two axes) | 1,357 |

  Timing differences between the runs are machine noise and compilation order, not
  measured as speed; the speed gate is `benchmark/compare.jl`. The node outliers are
  near-parallel geometry. ddd7064: the 20 × 0.5 cell carried ~5,600 nodes at every β from
  3e-9 to 1e-6 (2 at β = 0), the 6 × 8 cell 136 from β = 3e-10. bdbae28: both carry 2
  nodes up to β = 1e-6 (L·β ≤ ltol) and 5,458 and 137 at β = 1e-4. The sliver triangles
  with two axes are unchanged: 308, 1,937, 6,138, 19,478 nodes at apex 10°, 1°, 0.1°,
  0.01° (2 [3] at 0.001°, where the band lines merge). Same mechanism as §7 finding 1.

### 6.3 Throws

ddd7064: 27 of 887. bdbae28: **24 of 887**. Every one by design (I10), and all fail
loudly with the named message:

| ddd7064 | bdbae28 | cases | message | rule |
|---|---|---|---|---|
| 16 | 16 | fixity, one axis, both ends of the axis free | "…runs between two edges that are not supports…" | 3b-7 |
| 3 | 3 | fixity `ffff` (xy, x, y) | "every edge is :free" | |
| 4 | 4 | holes 1e-5 and 5e-6 m from edge 4 / apart | "…within 1.2806e-5 m…" | ltol = 1e-6 × 12.806 m; 2e-5 and up ran |
| 1 | 1 | short edge 1e-6 m | "no longer than the tolerance 7.2111e-6 m" | 1e-5 and 1e-3 ran |
| 3 | **0** | parallel 20 × 0.5, two axes, β = 1e-10, 3e-10, 1e-9 | "did not reach 1e-4 of its peak in 40 bisections" | §7 finding 1, FIXED in bdbae28 |

The 20 random stars were marked as a known limit ("equally near"); all 20 ran in both.

### 6.4 Follow-ups (8 Dec 2026, branch `a47/3b6-followups`)

Asap 61d965a (profile segments ≤ ltol accepted, follow-up 1) and 0b3df3c (the couple
deflection merged into the `TributaryLoad` loop, follow-up 2; no `strip_split` change);
runner menegroth 698dc9a2 (352160db plus the rounding correction of §2). Same 887 cases,
`-t 1`, 600 s cap, `--resume`; finished in one process. Data:
`/private/tmp/claude-501/s/795240129687/scratchpad/p3b6/data_followups/` (sha256:
`cases.csv` `ac67398f…`, `beams.csv` `c96b720d…`, `relations.csv` `17c2acbf…`,
`relations_declared.csv` `2649e714…`: the I1 and I4 conditions text records the
correction).

**863 ran, 24 threw (each by design, §6.3 unchanged), every relation holds:**

| relation | checked | violated | worst (case) |
|---|---|---|---|
| I1 | 863 | 0 | 0.168 × bound (857) |
| I2 | 863 | 0 | 0.186 × bound (799) |
| I3 | 863 | 0 | bitwise in all |
| I4 | 863 | **0** (was 1) | 1.25e-4 × bound (809); 826 (needle) 1.32 → 7.9e-6 × bound |
| I5 | 863 | 0 | 1.3e-12 × bound (634), bitwise in 849 |
| I6 | 863 | 0 | 2.9e-5 × bound (391) |
| I7 | 522 | 0 | 3.2e-5 × bound (807) |
| I8 | 863 | 0 | 5.3e-5 × bound (572), bitwise in 862 |
| I9 | 190 | 0 | bitwise in all |
| I10 | 887 | 0 | 24 throws, all by design |
| H1 | 308 | 0 | 1.6e-16 relative (287) |
| H2 | 32 | 0 | smallest rise 1.2e-6 p·A (36) |
| H3, H4 | 72, 104 | 0 | 0 |
| H5 | 3 series | 0 | argmax 3.4, 20, 20 as derived |
| H6 | 36 | 0 | 0.25 × bound (590), unchanged |

I4 to I8 moved because their bounds loosened (§2 correction); I1's worst is the same
case at the same ratio.

**What follow-up 1 changed** (every non-bound `cases.csv` column and every `beams.csv`
row against `data_bdbae28`): 7 cases, all near-parallel or sliver cells; the other 856
that ran are identical. Beam totals move by at most 2.4e-8 p·A (823), node counts fall:
580 (20 × 0.5, β = 1e-4) 5,458 → 103; 600 (6 × 8, β = 1e-4) 137 → 101; 784 (sliver)
3,642 → 3,044; 819, 821, 823 (triangles apex 1°, 0.1°, 0.01°, two axes) 1,937 → 1,595,
6,138 → 135, 19,478 → 18; 828 (vertex 1e-4 off an edge) 75 → 18. Their I1 and I2 ratios
stay ≤ 0.14 × bound (600, unchanged). Of the 825 cases the test file dumps, 822 are
bitwise unchanged; the 3 that change are the two-axis sliver (max profile difference
6.3e-7 × peak).

**Thin-cell sweep after follow-up 1** (`pfu/thin.jl`, log `pfu/thin_r1.log`; base
fd7a091 in `pfu/thin_base.log`; two axes, all edges pinned, p = 4 kPa, L·β from 1e-6 to
100 × ltol and the fixed β grid, in place and after the I4 motion). Bounds: "old" is the
profile tolerance Σ 1e-4·peak·len·p + 1e-12·p·A (and `_ss_closure`'s for the moment);
"new" adds p·W·Σ(segments ≤ ltol) (× the farthest beam end for the moment), W = √2·d
(every strip is a chord ≤ the diagonal d, |sin θ₁| + |sin θ₂| ≤ √2):

| cell | runs (fd7a091 → now) | max nodes per beam (fd7a091 → now) | total / old bound | moment / old bound |
|---|---|---|---|---|
| 20 × 0.5 in place, moved | 23, 23 → 23, 23 | 5,619, 5,620 → 103, 103 | 0.215, 0.220 | 0.148, 0.164 |
| 20 × 0.1 in place, moved | 23, **19** → 23, 23 | 62,778, 42,131 → 69, 69 | 0.222, 0.223 | 0.152, 0.166 |
| 20 × 0.05 in place, moved | 23, **16** → 23, 23 | 133,203, 37,891 → 49, 49 | 0.222, 0.222 | 0.153, 0.166 |
| 100 × 1 in place, moved | 23, 23 → 23, 23 | 21,948, 21,994 → 90, 90 | 0.221, 0.223 | 0.122, 0.123 |
| 100 × 0.3 in place, moved | 23, **19** → 23, 23 | 107,693, 81,666 → 53, 53 | 0.222, 0.222 | 0.122, 0.123 |
| 6 × 8 in place, moved | 23, 23 → 23, 23 | 137, 138 → 137, 138 | 0.230, 0.199 | 0.204, 0.169 |

Every case that threw on fd7a091 (15: 20 × 0.1 moved at 1.1 to 5·ltol, 20 × 0.05 moved at
1 to 10·ltol, 100 × 0.3 moved at 1 to 3·ltol) runs. Every case is within even the old
bound (worst 0.23); against the new bound the worst is 0.053 (total) and 0.045 (moment).
The total errors are the same as on fd7a091 where both ran (the largest ratios, 0.22, are
the same cases on both). H6 is unchanged (`pfu/sweep_rule1.log`: worst 0.098 × bound on
6 × 8 moved, 0.012 on 20 × 0.5), and the 20 × 0.5 parallel family runs in all 36 cases.

## 7. Findings

Triage (rule 15b): can it silently change an engineering result? None of the findings
below can: each either throws or is a bound in the runner. Each is tagged.

| # | case | relation | observation | explanation | disposition |
|---|---|---|---|---|---|
| 1 | parallel 574–576; I4 of 577, 578; probes `sweep.jl`, `beyond.jl`, `noise.jl`, `jump.jl`, `stoprule.jl` | I10 (limit), I4 | Two axes, a long thin cell, an axis β off an edge: throw "did not reach 1e-4 of its peak in 40 bisections". | Below. | **FIXED in bdbae28** for L·β ≤ ltol (fix (a)); the thin long cells after a motion above ltol that still threw run since follow-up 1 (61d965a, §6.4). Regression tests: `test/loads/test_strip_split.jl`, "strip_split, two axes β off the edges of a long thin cell (A-47 3b-6)" (20 × 0.5, β 1e-10 to 1e-8, in place and moved); "profile segments no longer than ltol are accepted: thin cells after a motion" (20 × 0.1 and 20 × 0.05 moved, L·β = 1.1, 2, 5 ltol; errors on fd7a091 and with the rule removed). |
| 2 | holes 644 (1e-4 apart), I4 | I4 | In place the holes pass; after the 37° rotation and translation the split throws "holes 1 and 2 cross or come within 1.78e-5 m". The gap is 1e-4 m, 5.6 × that tolerance. | Below: a defect in `_crossing_xs`, not the tolerance. | **FIXED in bdbae28** (2d3953a). Regression test: `test/loads/test_strip_split.jl`, "two aligned holes after a rigid motion: taken, no false crossing (A-47 3b-6)" (gaps 0.1, 0.01, 1e-4 m, 1,000 seeded motions each, none refused). |
| 3 | — | I4 | The length tolerance ltol = 1e-6 × max(axis-aligned bounding-box diagonal, 1 m) is taken in the input frame, so it changes under rotation: 1.2806e-5 m for the 10 × 8 bay in place, 1.7827e-5 m after the 37° turn. A gap in (1.28e-5, 1.78e-5] passes in place and throws once turned. | By design (the rule as documented); it is a limit on I4's exactness near the tolerance, of at most √2. No grid point of either run fell in that window. Since bdbae28 the same ltol also sets parallel edges, band-line merges, crossings, cuts and zone touch, so the same √2 frame dependence applies to those. | **register line** |
| 4 | weird 826 (triangle apex 0.001°, one axis x) | I4 | Beam totals change by 1.1e-11 N under the rigid motion: 1.32 × the bound 2 × 1e-12·p·A. Unchanged on bdbae28. | The runner's rounding term scales with the area, but the rounding of a needle scales with its coordinates: the motion changes the shoelace area by 1.0e-15 m² (1.2e-12 of A = 8.7e-4 m²; probe `needle.jl`). The code is not at fault; the bound is too tight for needles. | **RESOLVED** (runner correction, §2; 698dc9a2): 826 at 7.9e-6 × bound. |
| 5 | first run, 106 cells | I2 | I2 as first written fails in every cell with a cantilever on a `:continuous` root. | The relation's condition was wrong (3b-5 design); corrected in §2. | runner corrected; no code change |
| 6 | parallel, slivers | O4 | ddd7064: ~5,600 nodes on the 20 × 0.5 cell at every β from 3e-9 to 1e-6, 19,478 on the 0.01° sliver triangle. bdbae28: 2 nodes on 20 × 0.5 up to β = 1e-6; 5,458 at β = 1e-4 and the slivers unchanged; thin cells just above ltol carry up to 133,203 (`sweep_c2.log`). | Finding 1's sampled peak: the tolerance is set 570× below the spike it misses. The length rule removes it only where L·β ≤ ltol. | **RESOLVED** by follow-up 1: nothing is refined below ltol; at most 103 nodes in the sweep, 18 on the 0.01° triangle (§6.4). The sampled peak is still not a bound (§5). |

**Finding 1: near-parallel axis (root cause, as found on ddd7064).** Turn the axes of a
long thin rectangle by a small β. In each corner a sliver of width L·sin β appears in
which the strips of the near-x axis run from the short edge to the long edge, with lengths
from 0 to L. On the short edge's profile those strips form a spike, and the profile's far
end is found on the long edge, which runs at angle β to the strips. That location is
ill-conditioned: one ulp of the strip coordinate t moves the strip's far end along the
long edge by ulp(t)/sin β. Measured on 20 × 0.5, β = 1e-10, edge 4 (`jump.jl`): f(α) is a
staircase, constant over runs of α, with jumps of 2.8e-7 m at one-ulp steps of t
(5.6e-17 m) because the strip length jumps 5.6e-7 m there. The bisection asks for tol/2 =
1.25e-8 m, where tol = 1e-4 × the peak *sampled* at five points per interval (2.5e-4 m).
The true peak in the sliver is at least 0.1425 m, 570 × the sampled one (`noise.jl`).
Bisection cannot shrink a step, so it reaches depth 40 and throws. The step grows with
the coordinates (ulp(t)), which is why β = 3e-9 and 1e-8 run in place and throw after
I4's motion moves the cell to |t| ≈ 8–15.

Where it threw on ddd7064 (two axes; one axis never throws, `sweep.jl`, `beyond.jl`):

| cell | in place | after the I4 motion | runs, nodes |
|---|---|---|---|
| 20 × 0.5 | β 1e-10 – 1e-9 | 1e-10 – 1e-8 | β ≤ 5e-11 (L·β ≤ 1e-9 m: band lines merged), 2 nodes; β ≥ 3e-8, ~5,600 nodes |
| 6 × 8 | never | never | 136 nodes from β = 3e-10 |
| 100 × 1 | 3e-11 – 1e-8 | 1e-11 – 1e-7 | ~22,000 nodes above |
| 20 × 0.1 | 1e-10 – 1e-7 | 1e-10 – 5e-6 (L·β ≤ 5·ltol) | 40,000–65,000 nodes above |
| 20 × 0.05 | at L·β = 0.5·ltol (smaller β not run) | to β = 1e-5 (L·β ≤ 10·ltol) | up to 138,000 nodes |
| 100 × 0.3 | at L·β = 0.5·ltol (smaller β not run) | to L·β = 2·ltol | up to 119,000 nodes |

The two remedies proposed on ddd7064 were (a) one length rule, the cell's ltol, for
near-parallel geometry, and (b) a different profile-tolerance basis (a bisection to the
resolution of t: 1e5 to 2.7e7 nodes per beam, rejected; or a peak search that sees the
sliver: a design choice, not taken). **(a) was taken, in bdbae28** (21958d7, c2ff31f,
71dea44):
- Band lines within ltol of the one before are one line (was 1e-9 m). Band lines,
  crossings and cuts within ltol of a band end or stretch end are not breaks (the 1e-9 m
  filters in `_grashof_pieces` and `_unsupported_zones`). Zone pieces touch when they
  share an edge longer than ltol (was 1e-9 m). Two edges are parallel when each one's
  extent across the other is within ltol (`_crossing_xs`, finding 2). ltol is
  `_partition_length_tol(outline, 1e-6)`, as for the other length rules.
- **An edge runs along an axis only to rounding, `|Δt| < 1e-12` m, not within ltol
  (user, 8 Dec 2026).** 21958d7 first took this within ltol too. That dropped a thin
  cell's short-edge load and tightened its profile tolerance, so thin cells that ran on
  ddd7064 threw (c2ff31f). c2ff31f put it back to 1e-12; the user chose this over ltol. Kept at their
  rounding bounds as before: axis perpendicularity `|cos| ≤ 1e-12`, a nonzero axis ≥
  1e-12, `_zone_node`'s 1e-9 relative tie, and one_way.jl's 1e-12 Δt division guards.
- **`strip_split_tangent`'s topology tie** (A-9 G5c, bf84498) was 1e-9 m, "the widest
  merge the split makes"; it is now ltol, to stay the widest merge. A seed that separates
  two vertices within ltol across an axis throws (one-sided derivative). This widens the
  set of seeds the tangent refuses; it changes no value it returns.

After the fix (`sweep_c2.log`, two axes, all edges pinned, L·β from 1e-6 to 100 × ltol,
in place and after the I4 motion; H6 held in every run case, worst 0.098 × its bound on
6 × 8):
- **Runs:** every case of 20 × 0.5, 6 × 8 and 100 × 1, and every case in place. Up to
  L·β = ltol the band lines merge and each beam carries 2 nodes. Just above ltol the node
  counts of ddd7064 remain (in place): 5,619 on 20 × 0.5, 62,778 on 20 × 0.1 and 133,203
  on 20 × 0.05 at 1.1·ltol, falling to 5,458, 17,501 and 17,916 at 100·ltol (finding 6).
- **Threw (40 bisections) on bdbae28, as on ddd7064; run since follow-up 1 (§6.4):** thin
  long cells after the motion, just above ltol. 20 × 0.1 at L·β = 1.1 to 5·ltol; 20 × 0.05 at 1 to 10·ltol; 100 × 0.3 at 1
  to 3·ltol (L·β at ltol to rounding: the sweep's second "1·ltol" point is just above it).
  Below ltol and above these ranges they ran. The cause is (b): the staircase is below
  ltol, and the profile no longer refines there (user, 8 Dec 2026).
- What the snap moves is bounded by H6 [hand] on aligned rectangles: per beam ≤
  p·(Lx² + Ly²)·tan β with Lx·tan β ≤ ltol, e.g. 2 N of 5e4 N on 20 × 0.5. In this run the
  largest change was 5.6e-7 p·A (case 579, β = 1e-6, L·β = ltol).

**Finding 2: holes 1e-4 m apart threw after a rigid motion (ddd7064).** The message named
ltol, but ltol was not the cause: after the motion the gap is still 1.0e-4 m and ltol is
1.78e-5 m. `apart` also requires `_crossing_xs(A, B)` to be empty, and `_crossing_xs`
(`src/Tributary/utils.jl`) skipped a parallel pair only when |r × s| < 1e-15, an absolute
threshold not scaled by |r|·|s|. The two holes' top edges are collinear and disjoint, and
so are their bottom edges. After the rotation, rounding leaves r × s = −2.2e-15 and
1.8e-15 (|r||s| = 4). The quotients t, u are then ratios of rounding residues and can land
in [0, 1]: here t = 0.90, u = −0.0 and t = 0.0, u = 1.0, so two crossings were reported
(`holes2.jl`). Over 1,000 random rigid motions this happened for 30, 54 and 60 of them at
gaps of 0.1, 0.01 and 1e-4 m, and for none at 1 m or when the edges are parallel but not
collinear.

**Fixed in bdbae28** (2d3953a): two edges are parallel when each one's extent across the
other is within a length, `|r × s| ≤ ltol·min(|r|, |s|)`; `strip_split` passes its ltol.
A crossing this skips puts the nearer end of one edge within ltol of the other edge,
which the existing gap test then refuses, so no true crossing goes unrefused [construction].
The one-way callers (`_slice_profile`, `one_way.jl`) pass 0.0, so there only exact
parallels (r × s = 0) are skipped; on ddd7064 they skipped |r × s| < 1e-15. A near-parallel
pair there can now add one break where ddd7064 skipped it; a break changes no result as
long as the profile is linear across it, which is expected but not tested in isolation
(the suite passes on bdbae28). The regression test runs the 1,000 motions at each gap
and refuses none (on ddd7064 it refuses 30, 54, 60). In the bdbae28 run, case 644's I4 is
5.9e-13 × its bound.
