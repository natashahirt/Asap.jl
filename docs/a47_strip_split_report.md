# `strip_split` system report (rule 12b; register A-47 3b-6)

Status: **skeleton**. The relations (§2) were written and committed before any run;
the results (§6) are still placeholders. Shape: framework §11.2 (menegroth
`engine/docs/framework.md`).

Marking used throughout:
- **[hand]**: proven by a hand derivation written out here.
- **[construction]**: follows from how the split is built (argument given); the run only
  measures rounding and the profile tolerance.
- **[tested]**: only tested. It is checked numerically on the cases listed, and no
  derivation covers it.

## 1. Setup and conditions

- **Code.** Asap `src/Loads/strip_split.jl` at **fcb86ed** (integration/phase0 with
  3b-1 to 3b-8 merged). The report branch is `a47/3b6-report`. If `strip_split.jl` changes
  (for example the concurrent speed fix), this report is stale until it is re-run.
- **Runner.** menegroth `scripts/runners/strip_split_report.jl`, run with an env that
  `Pkg.develop`s this Asap checkout. It takes the case sets and the reference helpers
  from `test/loads/test_strip_split.jl` and evaluates only that file's top-level
  definitions, so no testset runs. Single thread, `P = 5e3` Pa, beams at z = 3 m, every
  even edge's beam laid backward (A-26). Seeded randomness only
  (`MersenneTwister(0x3b6)`, Julia 1.12.4).
- **Time cap.** Each case is capped by the process cap of the driver loop in the runner
  header (600 s). Every row is written as soon as its case finishes. If the cap fires,
  `--resume` writes the running case as `timeout` and continues after it.
- **Data** (default `/private/tmp/claude-501/s/795240129687/scratchpad/p3b6/data`; copy
  into the report's data folder when results are filled in):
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
| `mom_res1/2`, `mom_bound1/2` | moment-balance residual and bound (`_ss_closure` of the test file) about o1 = (1.7, −2.3) and o2 = (−11, 5) |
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
| I2 | any | moment about o1, o2 | residual ≤ `_ss_closure` bound | profile tolerances | [construction] (statics of the lever rule, the cantilever root moment and the rigid zone). Two points, so force and moment balance both hold. |
| I3 | p → 3p | profiles per unit p; zone node loads | profiles bitwise; node loads × 3 (rtol 1e-14) | all | [construction]: widths are per unit pressure; zone loads are p·A. |
| I4 | rotate 37° about the origin, translate (5.3, −2.1), axes rotated | per-beam totals; ‖root moment‖; zone force | unchanged | within both splits' bounds | [construction]: the split uses only relative geometry. Rounding can push near-degenerate cells across the absolute thresholds (band lines merged within 1e-9 m, \|cos\| ≤ 1e-12), so a violation there is expected at the §5 breakpoints. |
| I5 | vertex order reversed, same beam objects | per-beam loads | unchanged; bitwise recorded | within bounds | [construction]: the split runs on the CCW loop. |
| I6 | mirror x → −x, axes mirrored | per-beam totals; ‖root moment‖ | unchanged | within bounds | [construction] |
| I7 | axis order swapped | per-beam totals; ‖root moment‖ | unchanged | two axes | [construction]: the share is symmetric in k, o. The second axis enters as the exact perpendicular of the first, so a swap also flips one axis's sign. |
| I8 | plan × 2 | totals; ‖root moment‖ | × 4, × 8; bitwise recorded | bounding diagonal ≥ 1 m | [hand]: shares depend on L⁴ ratios (scale-free); width ∝ length; root moment per length ∝ length². The length tolerance has a 1 m floor (1e-6 × max(diag, 1 m)), so exact scaling holds only above it. The 1e-9 m band merge is absolute, so near-coincident band lines can break bitwise equality. |
| I9 | one axis | profiles | bitwise the `AreaLoad` split | one axis, no free edge, no hole | [tested] (3b-1 contract) |
| I10 | any | outcome | ran, or threw by design with the named message | `expect` column | the design's refusals (§5) |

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
| `_SS_ZONES` (corner L, L ring, U ring, past both ends, hole in an overhang, hole notch) | test file | 10 |
| hand L (3b-8) | test file values | 1 |
| slivers: triangle with apex α ∈ {10, 1, 0.1, 0.01, 0.001}°, x-y and x | new | 10 |
| near-collinear vertex ε ∈ {1e-2, …, 1e-10, 0} m off an edge | new | 6 |
| short edge δ ∈ {1e-3, 1e-5, 1e-6} m (tolerance 7.2e-6 m) | new | 3 |
| high aspect 100 × 1, 1000 × 1, 0.05 × 50 (H1 applies) | new | 6 |
| deep L (10 m arms) and U (6 × 10 m), thickness t ∈ {2, 0.5, 0.1} m, x-y and 30°; U at t = 0.5 with free tips | new | 14 |
| many vertices: regular 8, 32, 128-gons; stars of 5, 12, 40 points; axes 0°, 17° | new | 12 |
| random star-shaped cells, 5–24 vertices, 15% free edges, random axis angle (seed 0x3b6) | new | 20 |

Total: **234 weird + 652 sweep = 886 cases**.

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
  "did not reach 1e-4 of its peak in 40 bisections". The edge's cross extent is under the
  1e-9 m break filter, so this fails loudly. Slight misalignment makes a ~1e-9 m wide
  spike at a corner: the tolerance (1e-4 × that peak) is then loose for the rest of the
  beam, and the beam can carry ~7,800 nodes. The parallel family marks β > 0 as
  `limit:40 bisections`.
- **`pressure_seed` reads p from the split** (`split.loads[1].pressure`; `TributaryLoad`
  is mutable). It is wrong only if the documented do-not-mutate rule is broken. Not
  exercised here.
- **A neighbour's zone gives a false positive:** seeding one cell's pressure throws when a
  neighbour's zone load sits on a shared node. This is loud; the workaround is to list it
  with a zero seed. Not exercised here.
- **Straight segments only** (user, 7 Dec 2026). w is arctan/log, so the profiles are
  piecewise linear within a *sampled* 1e-4 × peak (¼, ½, ¾ of each segment at tol/2).
  That is not a proven bound. The worst measured before this report was 0.54 × tol.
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

*Placeholders until the full run.* Fill from `relations.csv` and `cases.csv`, each
number with its conditions (case, family, p, code commit).

| relation | checked | violated | worst (case) | note |
|---|---|---|---|---|
| I1 – I10 | _ | _ | _ | _ |
| H1 – H6 | _ | _ | _ | _ |
| O1 – O4 | _ | _ | _ | _ |

- Runtime per family (median, max): _
- Node counts (max per family; slivers, parallel): _
- Throws: by design _ / known limit _ / unexpected _ (list)
- Smoke run (8 cases, first of each family, 8 Dec 2026, fcb86ed): every invariant
  checked held. Worst I1 2.4e-12 × bound (angle, rect); I2 6.4e-5 × bound (one-axis
  rect); I4 3.4e-6 × bound; I5 and I8 bitwise on all 8; I9 bitwise; H1 worst 1.2e-16.
  H5 "violated" only because the smoke run has a single-point series (an artefact of
  `--smoke`, not a finding).

## 7. Findings

*None yet.* Each finding gets: the case(s) and conditions; the relation it breaks; the
explanation; and the disposition. Use the triage test (rule 15b): **can it silently
change an engineering result?** If yes, it becomes a register row and a regression test
in `test/loads/test_strip_split.jl`. If no (it fails loudly, or is a node-count or speed
matter), it gets one register line.

| # | case | relation | observation | explanation | disposition |
|---|---|---|---|---|---|
| | | | | | |
