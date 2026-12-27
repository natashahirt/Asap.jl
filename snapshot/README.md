# Bitwise snapshot harness (A-7 step 0)

Every A-7 step (plain-SI Float64 core, `docs/plan_phase0_finish.md` §2.3) must leave
Asap's results identical to the base: `isequal` on every array (so +0.0 ≠ -0.0, NaN
= NaN), or within the tolerance rule of each result path (`TOLERANCES`, below) with
the reordered operation named in the commit.

## Files

- `snapshot.jl` builds a fixed set of models from Unitful inputs, runs every public
  analysis, and serialises a nested `Dict` of plain arrays (Float64 in SI; Int for
  DOF numbers and sparse patterns; a few Bool/Symbol/String flags). Results pass
  through one helper, `_si` (`ustrip(upreferred(x))` for a Quantity, `Float64(x)`
  otherwise), and are copied into `Vector{Float64}`/`Matrix{Float64}`, so the script
  never depends on a field's type and runs unchanged before and after A-7.
- `compare.jl` compares two snapshots leaf by leaf and, with `--rtol`, judges each
  mismatch by its rule.
- `TOLERANCES` maps result paths to the rules for results that cancel, eigen results
  and mode shapes; every other path is primary (see "Tolerance rules").
- `run.sh` snapshots the base ref and the working tree with the same `snapshot.jl`
  and compares them.
- `BASE_REF` is the reference commit: f4e9d39 (Asap main at 0.12.0, 0061 merge C, 22 Dec
  2026; register A-767). Before it: 2608780, and 12bdf6a (`main` at the A-59 merge, 10 Dec 2026;
  moved in piece 0 of the Asap production review, 11 Dec 2026). History: c914b3f → 9c63f2e (after the A-24..A-28 fixes, which changed
  `step4`/`trib` results on purpose) → 8502621 (end of A-7; absorbs 753 named,
  critic-approved changes: A-40 (edf12d8, 15 P-Δ reaction leaves) and A-41d (2070380,
  738 `frame`, `sensitivity/frame_*` and `step4/parametric_*` leaves), listed in
  `named_changes_9c63f2e_to_8502621.txt`) → c1f6763. The move to c1f6763 absorbs the
  A-44 MITC3+ changes (1785 leaves, all in the design note's expected set, listed in
  `named_changes_75cfbee_to_a44.txt`) and the audit batch's 40 near-zero leaves
  (75cfbee, torsion and tributary noise on zero-valued quantities, max 2e-10 N·m).
  Leaf coverage changed on purpose between 8502621 and 75cfbee (blocks and leaves
  removed with deleted features; `LEAF_COUNTS` and `MIN_LEAVES` record it): 9690 leaves
  (9546 arrays and 144 non-array leaves) at c1f6763. A-50 (lean/mesher) deleted
  `mesh()` and `Shell(::DT.Triangulation)` and their 16 leaves (`meshing/mesh_points`,
  `step4/tri_*`): 9674 leaves (9530 arrays and 144 non-array leaves). A-50 (lean/truss)
  deleted `TrussModel` and the truss types and the `truss` block with them (151 leaves):
  9523 leaves. The A-50 Model merge added seven all-zero `Pf` leaves on shell-only models
  (`composite` +1, `meshing` +1, `shell` +3, `step4` +2): 9530 leaves.
  A-52(c) (lean/mesh-merge) gives the triangulator mesh points in insertion order, not Dict
  hash order, so 249 leaves in `meshing` and `step4/patched_*` change by node renumbering
  and diagonal flips on co-circular points; no point merges and the leaf count is
  unchanged (`named_changes_0ff2110_to_meshmerge.txt`).
  A-53(v) (lean/skel-lring) changes 13 `tributary/hole_iso_suptrue` leaves against 0ff2110 on
  purpose: ring faces 6 and 8 become the hand value 7.5 m² without micro-spoke drift, listed
  with the derivation in `named_changes_0ff2110_to_skellring.txt`.
  The move c1f6763 → 12bdf6a absorbs every change named since c1f6763
  (`named_changes_c7d8a70_to_kgbar.txt`, `named_changes_53df668_to_a8p4.txt`,
  `named_changes_0ff2110_to_meshmerge.txt`, `named_changes_0ff2110_to_skellring.txt`) and
  the merges after them up to the A-59 merge. It was overdue: `snapshot.jl` at 12bdf6a no
  longer runs at c1f6763 (it calls `solve_buckling!(::Model, ::Vector; n)`, which the A-50
  Model merge added), so no single c1f6763 → 12bdf6a comparison exists; each change was
  named against its own branch point when it merged, except A-59 (12bdf6a itself), which
  merged with its changes unnamed and `LEAF_COUNTS` stale (main's own gate failed on
  `step4`): its 236 changed and 2 new `step4/patched_*` nodes (re-meshed patch, 89 → 91
  nodes) are named in `named_changes_0df20e9_to_a59.txt`, `step4` goes 1042 → 1050 and
  the total 9530 → 9538 leaves (`MIN_LEAVES` 9518 → 9526, margin 12 kept). A run against
  12bdf6a is bitwise identical over all 9538 leaves.
  Review step 1 (11 Dec 2026) merged `integration/phase0` (A-61: boundary snap,
  `remesh_region`, `shell_shape_ok`) and `review/piece0` onto main: bitwise identical to
  12bdf6a over all 9538 leaves, so `BASE_REF` moves to that head, 2608780, with no named changes.
  Review step 2a (11 Dec 2026, user approvals U-1 and U-4) deleted vault_mesh, release_copy,
  the shell_forces read-outs, GravityLoad and SelfWeight, among others. 1592 leaves in 31
  subtrees went with them (`frame` 1720 → 1121, `meshing` 182 → 175, `mixed` 776 → 608,
  `shell` 1905 → 1087; 9538 → 7946 leaves, `MIN_LEAVES` 9526 → 7934, margin 12 kept).
  The models' self weights became the equal plain `LineLoad`/`AreaLoad`, which leaves every
  static, modal and buckling leaf bitwise unchanged. The 6 `sensitivity` leaves change only
  in the seed columns on section A and on the self-weight shells' thickness, which a plain
  load does not follow. All of these are listed in `named_changes_f18f54a_to_step2a.txt`. The
  gate against f18f54a, with this `snapshot.jl` on both trees, is bitwise identical over all
  7946 leaves.
  Review step 2b (11 Dec 2026, deletions D8–D13, user approval U-2) removes the blocks of
  the deleted features: Voronoi tributaries, spans, the straight skeleton and
  `get_tributary_polygons`, the one-way polygon API and `is_convex_polygon`, AreaLoad to
  beams (the whole `trib` block) and the Meshes inputs and plain-points `Shell`: 111 keys,
  2845 leaves, listed per key and deletion in `named_changes_f18f54a_to_step2b.txt`.
  Measured before the merge with 2a (f18f54a `snapshot.jl` on f18f54a against the step 2b
  `snapshot.jl` on the step 2b head: 9538 → 6693 leaves) and again after it (24727db
  `snapshot.jl` on 24727db against the merged `snapshot.jl` on the merged head: 7946 → 5101
  leaves); both times the same 111 keys are missing and the common leaves are bitwise
  identical. `LEAF_COUNTS`: `meshing` 175 → 170, `step4` 1050 → 604, `tributary` 2155 → 1,
  `trib` gone; `MIN_LEAVES` 7934 → 5089 (margin 12 kept); the `trib/frame_forces`
  TOLERANCES rule goes with its block. The step4 `ShellPatch` polygons are plain vertex
  loops now, with the same values.
  The stiffness-form `ShellSection` (16 Dec 2026, against 958e73b) deletes the ply
  recovery and the composite element: 44 `ply_stresses` leaves go, the composite shells
  gain the 24 `ShellTri3` keys, and every value change is round-off (element K within
  5.4e-16, amplified by the solve's conditioning), listed with the measurement in
  `named_changes_958e73b_to_shellsection.txt`; 4953 leaves, `MIN_LEAVES` 4941.
  Material orientation (16 Dec 2026, against a1ac250): the composite laminate's ply
  angles run from `material_axis` = X instead of each element's edge 1→2; 21 composite
  leaves change by design, listed in `named_changes_a1ac250_to_orientation.txt`.
  A-497 (16 Dec 2026, against a1ac250): shell resultant outputs are in each element's
  material frame and prescribed membrane states are read in it; 291 shell and mixed
  leaves change by design (frame invariants unchanged), listed in
  `named_changes_a1ac250_to_a497.txt`.
  A-705/A-706 (16 Dec 2026, against a1ac250): a coupled section's drilling penalty is weighted from
  D* = D − B·A⁻¹·B and tied at the section centroid; only the composite model moves (2 new leaves, 4e-4 on results):
  `named_changes_a1ac250_to_a706.txt`.
  A-469 (17 Dec 2026, against 692755d): P-Δ member end forces include R·K_G,e·u_e (the matrix
  solved) and the reactions use the final state's K_G; 23 P-Δ frame-force leaves beyond, 10 reaction
  leaves within rtol, displacements and all other blocks bitwise: `named_changes_692755d_to_a469.txt`.
- `LEAF_COUNTS` is the exact number of leaves expected in each top-level block;
  `compare.jl` requires it on both sides and names the block that differs (a dropped
  block, however small, fails). Regenerate it only when coverage changes on purpose.
- **Listed additions only** (user, 21 Dec 2026). A head that adds keys a base cannot
  produce lists them in `ADDED_<base>`, named for the base the gate compares against (a
  leading part, ≥ 7 hex, of its sha; `run.sh` passes the full sha to `compare.jl` as
  `--base=`). One key path per line (`block/key`), `#` comments. Only a listed key may be
  missing in ref (printed `ADDED in new (listed)`); the ref side's block counts and floor
  are `LEAF_COUNTS` and `MIN_LEAVES` less the listed keys' leaves, and the head is held to
  them as they stand. A listed key the head does not produce, or that ref already has, is an
  `ERROR` (the list can neither go stale nor hide a typo). Comparison over the common leaves
  is unchanged (bitwise without `--rtol`). The file is part of the change that adds the keys;
  once the base has them it no longer matches the gate's base and can be deleted. Tests:
  `test_compare.jl` (in Asap's test suite).
- `MIN_LEAVES` is the overall floor (5089; 5101 leaves after review step 2b). The margin
  of 12 is smaller than every block except `sensitivity` and `tributary`, which
  `LEAF_COUNTS` covers.
- 0062 piece 4 (17 Dec 2026): each buckling record gains a `members` leaf (`degenerate`,
  `mixed`, `portal`, `springs` +1, `shell` +2; 4953 → 4959 leaves, `MIN_LEAVES` 4941 → 4947,
  margin 12 kept). `portal/critical_load_factor` loses its `eigval` exemption: it is now the
  exact first root's own solve (`_exact_first_root`), equal to `solve_buckling!`'s λ₁ to
  ~4e-14 but not bitwise that record's leading entry, so the binding check (92ba867) cannot
  hold; it is compared at the run's rtol like any deterministic leaf.
- `solve_pdelta!` non-convergence throws (22 Dec 2026, 0067 critic): `PDeltaResult` loses
  `converged`, and `snapshot.jl` records `pdelta_result` as `iterations` and `amplification`
  on both trees (`_pdelta_rec`), so the always-true `converged` leaf goes from `portal` and
  `mixed` (740 → 739, 585 → 584; 4977 → 4975 leaves, `MIN_LEAVES` 4965 → 4963, margin 12 kept).
- `ModalResult` stores `omegas` only (22 Dec 2026, 0067 D-3): `snapshot.jl` records a modal
  result as `omegas`, `mode_shapes` and `mass_type` on both trees (`_modal_rec`), so the
  derived `frequencies`, `periods` and `n_modes` leaves go from every modal record, with
  their TOLERANCES lines; `frequencies_api` is now bound to ω/2π of its record's `omegas`
  (`BOUND_AS`). LEAF_COUNTS: `composite` 157 → 151, `degenerate` 18 → 15, `frame` 1121 → 1112,
  `mixed` 584 → 578, `portal` 739 → 715, `rigidlink` 281 → 278, `shell` 1002 → 996, `springs`
  283 → 280; 4975 → 4915 leaves, `MIN_LEAVES` 4963 → 4903, margin 12 kept. Every remaining
  leaf is bitwise identical.
- The eigen certificate (24 Dec 2026, proposal 0066 §2.7, `review/0066-fields`): `ModalResult`
  and `BucklingResult` gain `bound` and `count`. `_modal_rec` records them where the tree has
  them; `rec_buckling!` records every field. The 54 new keys (27 results × 2) are listed in
  `ADDED_40feb35`. LEAF_COUNTS: `composite` 151 → 155, `degenerate` 15 → 19, `frame`
  1112 → 1118, `mixed` 578 → 584, `portal` 715 → 733, `rigidlink` 278 → 282, `shell`
  996 → 1004, `springs` 280 → 284; 4915 → 4969 leaves, `MIN_LEAVES` 4903 → 4957, margin 12
  kept. Every common leaf is bitwise identical against 40feb35.
- `BucklingResult` drops `n_modes` (24 Dec 2026, 0067 D-6, `review/0066-fields`): it always
  equalled `length(load_factors)`. `rec_buckling!` deletes the `n_modes` leaf on both trees, so
  it goes from every buckling record. LEAF_COUNTS: `degenerate` 19 → 18, `mixed` 584 → 583,
  `portal` 733 → 732, `rigidlink` 282 → 281, `shell` 1004 → 1002, `springs` 284 → 283;
  4969 → 4962 leaves, `MIN_LEAVES` 4957 → 4950, margin 12 kept. Every common leaf is bitwise
  identical against 40feb35.
- The certified sparse eigen solve (24 Dec 2026, proposal 0066 piece 1,
  `review/0066-sparse-eigen`): modal and pencil eigenpairs move at round-off, and the exact
  frame solve's mode shapes with them (its starting estimates). 58 leaves, named in
  `named_changes_40feb35_to_0066p1.txt` with their `--rtol=1e-12` verdicts (51 within; the
  composite ω by 1.8e-9 and 2.7e-9 relative, where the sparse side matches a 256-bit Rayleigh
  quotient to 5e-13 and the dense side did not). No leaf count changes.
- Local bordering and `critical_load_factor` on the SSIDS search (25 Dec 2026, proposal 0066
  piece 2b, `review/0066-sparse-eigen`): `_exact_first_root` is deleted and
  `portal/critical_load_factor` is now `_exact_buckling(model, 1)`'s λ₁, still not bitwise
  `solve_buckling!`'s leading entry (a separate search, n = 1), so it stays at the
  run's rtol; it moves 4.8e-14 relative. 59 leaves, named in
  `named_changes_40feb35_to_0066p2b.txt` (piece 2's 58 plus that one; the same 7 beyond). No
  leaf count changes.
- 0061 piece 5 (21 Dec 2026): modal analysis and buckling read the model's links, so the
  `rigidlink` block gains a linked modal and a linked buckling case (`rigidlink/modal_links`,
  `rigidlink/buckling_links`; `rec_modal!`/`rec_buckling!` record the reduced pencil
  `(TᵀKT, TᵀBT)` on the DOFs no link ties). A base before it refused a linked model, so the
  keys are new (`named_changes_fd81860_to_0061c.txt`): `rigidlink` 263 → 281, 4959 → 4977
  leaves, `MIN_LEAVES` 4947 → 4965, margin 12 kept. Against fd81860 every common leaf is
  bitwise identical (4959). Against 75c2580 (Asap main, merge B) the two keys were listed in
  `ADDED_75c2580`, deleted when `BASE_REF` moved past 75c2580 (below).
- The move 2608780 → f4e9d39 (22 Dec 2026, A-767). `snapshot.jl` at f4e9d39 no longer runs at
  2608780 (keyword `Section`/`Spring`, `Iz`: 8362a87; the model form of `condense_floor`:
  a79bfca), so, as for 12bdf6a, no single comparison exists. The move absorbs the changes
  each merge named against its own branch point between them, all in this folder:
  review steps 2a and 2b (`named_changes_f18f54a_to_step2a.txt`, `…_to_step2b.txt`), A-50
  (`named_changes_f9ad7ab_to_a50.txt`), U-5 and the Timoshenko members
  (`named_changes_a50_to_u5.txt`, `named_changes_u5_to_timorel.txt`, `named_changes_a82_to_fef.txt`,
  `named_changes_fef_to_defl.txt`), review areas B–F (`named_changes_f9ad7ab_to_areab.txt`,
  `named_changes_fca7770_to_areac.txt`, `…_to_aread.txt`, `…_to_areae.txt`,
  `named_changes_00769cc_to_areaf.txt`), B2 (`named_changes_7d8b573_to_b2.txt`,
  `named_changes_7d8b573_to_b2stage.txt`), the shell section and its orientation, A-497 and
  A-706 (`named_changes_958e73b_to_shellsection.txt`, `named_changes_a1ac250_to_orientation.txt`,
  `named_changes_a1ac250_to_a497.txt`, `named_changes_a1ac250_to_a706.txt`), A-469 and A-710
  (`named_changes_692755d_to_a469.txt`, `named_changes_a9e1851_to_a710.txt`), 0062 pieces 2–6
  (`named_changes_219c82f_to_0062p2.txt`, `named_changes_0062p2_to_0062p3.txt`,
  `named_changes_0062p3_to_0062p4.txt`, `named_changes_0062p5_to_0062p6.txt`) and 0061 merge C
  (`named_changes_fd81860_to_0061c.txt`, `named_changes_8611dae_to_0061c_rework.txt`). Coverage
  at f4e9d39: 4977 leaves (`LEAF_COUNTS`), `MIN_LEAVES` 4965. A run of f4e9d39's head against
  `BASE_REF` with no explicit base is bitwise identical over all 4977 leaves.

No snapshot file is committed: `Serialization` output is not stable across Julia
versions, so the reference is regenerated from `BASE_REF` on every run.

## Run

    SNAP_ENV=<env with Asap, Unitful, ForwardDiff, Random> snapshot/run.sh [ref] [--rtol=1e-12]

`run.sh` copies `SNAP_ENV` twice, `Pkg.develop`s Asap from each tree (offline, all
other versions preserved), runs both snapshots at `SNAP_THREADS` (default 4), and
exits with `compare.jl`'s status. `KEEP=1` keeps the temporary directory. "Head" is
the working tree, uncommitted edits included. It fails (exit 2) unless the base log
says Asap was loaded from the temporary base worktree and the head log names the
working tree.

By hand:

    julia -t 4 --project=<env> snapshot/snapshot.jl out.jls
    julia snapshot/compare.jl ref.jls new.jls [--rtol=1e-12] [--base=<full sha of ref>]

## Reading the output

Each difference is one line:

    MISMATCH portal/static/u  size (72,)  entries 3  max|Δ| = 4.3e-19  max|Δ|/max|x| = 2.2e-16  max|Δᵢ|/|xᵢ| = 3.1e-16  rule rel = 3.1e-16  within rtol
    MISMATCH frame/drift_dof/nonframe  size (1,)  entries 1  …  rule scale=drift(δ,c) [max|Δᵢ|/max(|δ|, Σ|c|) with scale [0.0123]] = 2.1e-16  within rtol
    MISSING in new: shell/static/nodes/4/reaction

`entries` counts the differing entries, and every Δ is taken over those entries only
(a NaN or Inf on one side counts as Δ = Inf; NaN on both sides is equal). Two
relative measures are printed: `max|Δ|/max|x|`, against the largest finite |entry|
of the reference array, and `max|Δᵢ|/|xᵢ|`, entry by entry (Inf where the reference
entry is 0). The array-wide one mixes units inside one array (N with N·m,
translations with rotations), so the default rule needs both. With `--rtol` each
mismatch also names its rule (below), the rule's measure, and `within rtol` or
`BEYOND rtol`. The first line gives both leaf counts and the floor; the summary line
counts leaves checked, mismatches, missing keys and (with `--rtol`) the mismatches
within each rule and BEYOND; the last line is the verdict: `PASS (identical)`,
`PASS (every mismatch within its rule)` or `FAIL`. A signed zero shows as
max|Δ| = 0.

Exit status: without `--rtol` the gate is bitwise (any mismatch is exit 1). With
`--rtol`, exit 0 when every mismatch is within its rule; a within-rule change must
still be explained in the step's commit (which operation was reordered). Always exit
1 on a missing key not listed in `ADDED_<base>`, an `ADDED` error, a leaf count below the floor or off `LEAF_COUNTS`, or a
`TOLERANCES` error.

## Tolerance rules (`TOLERANCES`, user rule of 3 Dec 2026)

`docs/plan_phase0_finish.md` §2.3, pass condition; the per-entry floor and the eigen
backward-error rules were approved later the same day. The rtol is the one given with
`--rtol` (1e-12 for A-7); the rules change what it is measured against, never its
value. Scales are always read from the reference snapshot.

| rule | applies to | measure ≤ rtol |
|---|---|---|
| `rel` (default) | every path no pattern matches: K, P, Pf, Q, u, reactions, M, Kg, S, drift contributions c, displacement samples, tangents, … | max\|Δ\|/max\|x\| ≤ rtol AND, per entry, \|Δᵢ\| ≤ rtol·\|xᵢ\| or \|Δᵢ\| ≤ 16·eps·max\|x\| (the floor; max\|x\| of the reference array) |
| `scale=drift(δ,c)` | `DriftParticipation.nonframe` (= δ − Σc) | \|Δⱼ\| / max(\|δⱼ\|, Σᵢ\|cᵢⱼ\|), per virtual load j (batched: column j of c) |
| `scale=maxabs(forces)` | `axial_force` (Element `forces[7]`) | \|Δ\| / max\|forces\| of that element |
| `scale=terms(K,u_e,Q)` | element end forces `forces` = R·(K·u_e + Q) (`post_process_elements!`) | \|Δᵢ\| / Σⱼ\|Rᵢⱼ\|(Σₖ\|Kⱼₖ\|\|uₖ\| + \|Qⱼ\|) AND max\|Δ\|/max\|forces\|; K, R, Q from the reference, u_e = u[globalID] recorded per element |
| `normwise` | sampled internal forces P, Vy, Vz, My, Mz (T where a result has it) | max\|Δ\| / max\|x\| over that element's array (no per-entry measure) |
| `eigval spectrum=…` (`as=` derived) | ω, f, T, buckling factors, `frequencies_api`, `critical_load_factor`, the recorded `spectrum` | \|Δsᵢ\| ≤ rtol·S in the solver's units, carried to the recorded quantity (below), AND, except `spectrum`, \|Δqᵢ\|/\|qᵢ\| ≤ 1e-9 (cap) |
| `subspace eig=… spectrum=… system=… gap=… norm=…` | mode shapes (modal, buckling) | see below |

**End forces.** forces = R·(K·u_e + Q): entry i is the sum of the terms R_ij·K_jk·u_k
and R_ij·Q_j (K·u_e and Q in the element's global frame, rotated by R). The scale is
the size of all of them, Σⱼ\|Rᵢⱼ\|(Σₖ\|Kⱼₖ\|\|uₖ\| + \|Qⱼ\|). This is the user's
\|K_e u_e\|ᵢ + \|Qᵢ\| taken term by term, for two reasons measured on the 1-ulp
mutations: (1) K·u_e and Q are rotated by R, and the rotation's own sum cancels
(the literal local-frame \|(R K u_e)ᵢ\| + \|(R Q)ᵢ\| leaves the UDL change at 4.5 on
frame 13); (2) K·u_e is itself a cancelling sum: in unloaded directions (torsion,
weak-axis shear) it is ~1e-15 of the element's forces while each K_jk·u_k is not, so
\|R\|(\|K u_e\| + \|Q\|) still left 14 leaves of the GJ/L 1-ulp change BEYOND (up to 11,
on entries ~1e-17 of their array). With every term counted, both 1-ulp mutations pass
and the real ones still fail (below). In the clean snapshot every recorded `forces`
equals R(K u_e + Q) to 1e-13 (checked).

**Per-entry floor.** The measure printed is max_i \|Δᵢ\| / max(\|xᵢ\|, 16·eps·max\|x\|/rtol),
which is ≤ rtol exactly when every entry passes one of the two tests. An entry at
round-off level of its array (\|xᵢ\| below 16·eps/rtol ≈ 3.6e-3 of max\|x\| at rtol 1e-12)
is held to 16 ulps of the array's largest entry instead of to itself. The array-wide
test is unchanged. A real change survives: GJ/L × (1 + 1e-8) changes element K entries
of size 7e-5·max\|K\| by 1e-8 relative, so the floored measure is 1.9e-10 (array-wide
6.7e-13 would pass): BEYOND.

**Eigen results: the solver's backward error.** A dense symmetric eigensolve is
backward stable: each computed eigenvalue s is exact for a matrix perturbed by about
eps·S, S = max\|s\| over the whole spectrum of the problem it solves, so an eigenvalue
moves by up to ~eps·S however small it is, and an eigenvector by ~eps·S/gap. The low
modes sit far below S (light rotational DOFs make λ_max large), so a one-ulp change in
K moves them by eps·S/λᵢ relative, up to 1e-11 here. `snapshot.jl` records, next to each
eigen result, `spectrum`: every eigenvalue of the full problem the solver works on,
sorted, in the solver's own units, computed by a dense solve on the same matrices the
solver builds:
- modal: s = λ = ω² of K_ff φ = λ M_ff φ (rad²/s²), with model.S and
  `assemble_mass_matrix!` (the result's mass type) on the free DOFs, symmetrised, dense
  `eigvals(Symmetric(K), Symmetric(M))`, as `modal_analysis` does;
- buckling: s = μ = 1/λ_b, the eigenvalues of K_ff⁻¹(−Kg_ff) (real parts), with model.S
  and `assemble_geometric_stiffness(m[, σ])`, as `_solve_buckling_eigen` does (it
  inverts μ to report λ_b).
The snapshot stops if a recorded eigenvalue is not in its spectrum (1e-6 relative):
the spectrum must be the solver's own problem. With S = max\|spectrum\| (reference),
the rule is \|Δsᵢ\| ≤ rtol·S, carried to the recorded quantity to first order (exact
to O(rtol²)):

| recorded | from s | bound |
|---|---|---|
| `spectrum` (modal λ / buckling μ) | s | \|Δs\| ≤ rtol·S |
| `omegas` | ω = √λ | \|Δω\| ≤ rtol·S / (2ω) |
| `frequencies_api` | f = √λ / 2π | \|Δf\| ≤ rtol·S / (8π² f) |
| `load_factors`, `critical_load_factor` | λ_b = 1/μ | \|Δλ_b\| ≤ rtol·S·λ_b² |

**Cap (user rule; 1e-9 is ENGINEERING JUDGMENT).** The recorded results (`omegas`,
`frequencies_api`, `load_factors`, `critical_load_factor`)
must also satisfy \|Δqᵢ\|/\|qᵢ\| ≤ 1e-9 per entry, in their recorded units; a mismatch
passes only if both the backward-error bound and the cap hold. 1e-9 is about 100× the
largest 1-ulp eigenvalue change measured (1.19e-11, frame lumped modal ω/f/T under the
GJ/L 1-ulp mutation). It is not derived from the solver: it bounds what the gate will
accept without a person looking. A change above it, a mode reordering included, must be
investigated and named, never waved through. Each eigen mismatch line prints both
measures and which one governed.

`spectrum` is not capped (backward-error bound only). It is the solver's full problem,
recorded to set S, and it includes buckling entries at round-off level near zero: as
small as 7.5e-19 (|μ|/S = 2.4e-18) in springs buckling, where the GJ/L 1-ulp change
moved it by 4.1× its size, and 2.6e-12 in portal buckling (moved 1.1e-8 relative).
Over entries with |μ|/S > 1e-3 the same change is ≤ 1.3e-14 relative. The modes used
are capped through their recorded results.

**What this allows in practice** (rtol = 1e-12, clean snapshot). For the first mode the
backward-error bound allows a relative change of ½·rtol·S/λ₁ in ω (and f, T) and
rtol·S·λ_b1 in λ_b1; the effective allowance is min(1e-9, that bound). The bound alone
is far above rtol wherever S/λ₁ is large (the solver's real accuracy); the cap limits it:

| result | S/λ₁ | backward-error bound on Δω₁/ω₁ (Δλ_b1/λ_b1) | effective allowance | governed by |
|---|---|---|---|---|
| composite consistent modal | 3.4e7 | 1.7e-5 | 1e-9 | cap |
| composite lumped modal | 1.3e7 | 6.5e-6 | 1e-9 | cap |
| frame lumped modal | 4.4e5 | 2.2e-7 | 1e-9 | cap |
| frame consistent (and no_rot) modal | 5.0e4 | 2.5e-8 | 1e-9 | cap |
| degenerate, mixed, springs modal | 0.5e5 to 1.2e5 | 2.5e-8 to 6.1e-8 | 1e-9 | cap |
| portal consistent, modal_bang, shell consistent | ≈1e4 | 4.9e-9 to 5.1e-9 | 1e-9 | cap |
| portal lumped, modal_nonmut, shell lumped | 4.6e3 to 3.1e4 | 2.3e-9 to 1.6e-8 | 1e-9 | cap |
| portal/norot consistent (and no_rot) | 1.8e3 | 8.9e-10 | 8.9e-10 | backward error |
| portal/norot lumped (and no_rot) | 920 | 4.6e-10 | 4.6e-10 | backward error |
| buckling (all but springs) | (S = μ₁ = 1/λ_b1) | 1.0e-12 | 1.0e-12 | backward error |
| springs buckling | | 6.1e-12 | 6.1e-12 | backward error |

Higher modes sit closer to S, so their backward-error bound is tighter and the cap
governs less often. A 1e-8 relative change in frame consistent ω₁ (critic P1) is within
its backward-error bound (measure 4.0e-13) but FAILs the cap (1.0e-8).

**Options are derived and checked, not trusted.** `as` follows from the leaf name
(`omegas` → omega; `frequencies_api` → freq;
`load_factors`, `critical_load_factor` → loadfactor; `spectrum` → lambda when its record
holds `omegas`, mu when it holds `load_factors`; for `subspace`, from the `eig=` leaf).
An explicit `as=` that disagrees is an error. `spectrum=` must resolve to a leaf named
`spectrum` in a system record (one holding `K_ff`, `B_ff`, `free_dofs`) of the matching
kind (modal for ω/f/T/λ, buckling for λ_b/μ); `eig=` to the `omegas` or `load_factors`
leaf of such a record and `system=` to such a record. For `subspace`, `eig=`,
`spectrum=` and `system=` must name one record, and `norm=` must be mass for modal
shapes and max for buckling shapes. A leaf that itself lives in a system record must use
that record. Only three leaves sit outside one, and each is bound to the record that
produced it: on the reference, `frequencies_api` must equal ω/2π of the leading entries of
the named record's `omegas` (what `natural_frequencies` returns, 0067 D-3),
`critical_load_factor` its `load_factors[1]`, and
`mode_shapes_api/consistent` the leading columns of its `mode_shapes`, exactly
(`isequal`). Any other leaf outside a system record is refused. So a rule can no
longer measure an API result against another model's spectrum (a looser S).

**Subspace.** Eigenvalues (from `eig=`, the reference result's `omegas` or
`load_factors`) are split into clusters where the relative gap
\|λᵢ₊₁ − λᵢ\| / max(\|λᵢ\|, \|λᵢ₊₁\|) < `gap`. Each lone mode and each cluster J gets the
eigenvector backward-error bound rtol·S/g, where g is the absolute gap, in solver units,
from its eigenvalues to the nearest other eigenvalue of the full `spectrum` (the
spectrum entries nearest J's own eigenvalues are matched to J and left out; `as=`
converts the recorded ω or λ_b to s). It is judged by
(a) sin of the largest principal angle between the reference and new spans (a single
column for a lone mode),
‖Q_new − Q_ref Q_refᵀ Q_new‖₂ with orthonormal Q from QR (accurate for small angles,
unlike √(1 − σ_min²)), in the Euclidean inner product: the span does not depend on
the inner product, so no M is needed for this part), against rtol·S/g; and (b) its
normalisation, against rtol with no gap factor (normalisation is applied after the
solve and does not depend on the gap): `norm=mass` (modal, φᵀMφ = 1): on the new side,
with its own recorded mass matrix, max\|Y_fᵀ B_ff Y_f − I\| ≤ rtol, Y_f the cluster's
columns on `free_dofs` (\|φᵀMφ − 1\| for a lone mode); on the clean snapshot this is
≤ 8.4e-16 for every modal result. `norm=max` (buckling, unit max): any basis of the
eigenspace is valid and each column's max\|entry\| is exactly 1 after normalisation, so
it must agree with the reference to rtol. The printed measure is max((a)·g/S, (b)). If
g = 0 (a lone mode with an unrecorded repeated partner) the measure is Inf.

The angle is Euclidean while the backward-error bound S/g is natural in the M-inner
product (the generalized problem is symmetric in M). The two angles can differ by up
to a factor √cond(M), so for a badly scaled mass matrix the Euclidean angle alone could
pass a mode that is off by more than the bound in the M-metric. The residual below does
not depend on the inner product and backstops this.

**Residual (user rule).** Both the angle rule and a residual must pass. `snapshot.jl`
records with each eigen result the symmetrised free-DOF matrices the solver uses
(`K_ff`; `B_ff` = M_ff for modal, Kg_ff for buckling, unnegated) and `free_dofs`, dense.
For every column φ of the new mode shapes (free DOFs), with the new side's own
matrices and eigenvalue: r = ‖Kφ − λBφ‖₂ / (‖K‖₂‖φ‖₂) ≤ rtol, with λ = ω² and B = M for
modal and, for buckling, (K + λ_b Kg)φ = 0, i.e. λ = λ_b and B = −Kg. ‖K‖₂ is exact
(`opnorm`, a dense SVD of at most 150 rows). The scale is ‖K‖‖φ‖ only, not the usual
(‖K‖ + \|λ\|‖B‖)‖φ‖; that is stricter (r can only be larger), and the clean values
below show it costs nothing here. r is printed for every mode of a
mismatched mode-shape leaf. On the clean snapshot the largest r per result is
4.0e-15 (frame lumped modal); every modal result is ≤ 4.0e-15, every buckling result
≤ 5.2e-16 (table under "Can it fail?").

What the residual adds: a mode moved in a direction that is not an eigenvector shows
at once (a 1e-8 bump in one DOF of frame mode 1: r = 1.6e-9). A rotation toward a
neighbouring mode j does not: it leaves r ≈ θ·\|λⱼ − λᵢ\|·‖Mφⱼ‖/‖K‖₂, which is the
backward-error statement in another form, so a 1e-8 rotation of frame consistent mode 1
toward mode 2 gives r = 1.4e-13 and passes both rules.

The bound is the solver's: S/g is 1.5e5 for frame consistent mode 1 (allowed sin θ
1.5e-7) and up to 4e6 for frame lumped modes, but about 1 to 100 for the buckling
problems and 3.2e3 for the `degenerate` modal pair. A lone modal mode is therefore only
checked to its backward-error accuracy: a planted 1e-8 rotation of frame consistent
mode 1 passes, a 1e-6 one fails (see "Can it fail?").

**Cluster threshold: `gap = 1e-3`.** A rounding-level change (relative size δ ~ 1e-16
to 1e-15 of the eigenvalue) rotates two modes with relative gap g into each other by
an angle of about δ/g. Vector-by-vector comparison at 1e-12 therefore needs g ≳ δ/1e-12,
i.e. 1e-4 to 1e-3; below 1e-3 the pair is not resolvable at 1e-12 and is compared by
its span. At 1e-3 a genuinely distinct pair stays vector-by-vector. In this snapshot
the closest distinct pair is 6.7e-3 (frame consistent modes 4/5), so only the
`degenerate` block's exactly repeated pairs (relative gap ~1e-11 modal, ~1e-15
buckling) form clusters. The gap is tested on the eigenvalue recorded (ω for modal,
λ_b for buckling). For modal results it is therefore relative in ω: 1e-3 in ω is about
2e-3 in λ = ω² (ω's relative gap is half of λ's). With the backward-error bound the
threshold only decides whether a pair is compared by span or by direction: a
near-repeated pair left as two lone modes gets a tiny g and so a loose angle bound,
not a false alarm.

**Assumptions the eigen records rest on.** `rec_modal!` and `rec_buckling!` rebuild the
solver's matrices by calling `assemble_mass_matrix!` and
`assemble_geometric_stiffness` themselves, so they depend on those signatures (a
change there stops the snapshot with an error; it does not pass silently).

**Guards.** A pattern's segments are literal keys or `*` (one segment); the last is a
literal leaf name or names joined by `|` (one rule per name). Each rule governs only
its own leaf names (`nonframe`; `axial_force`; `P|Vy|Vz|My|Mz|T`;
`omegas|frequencies_api|load_factors|critical_load_factor|spectrum`;
`mode_shapes|consistent`) and only where the parent record has the rule's sibling
keys (drift: δ, c, element_ids; axial_force: forces, K, R, LCS; internal forces: x,
resolution), so a pattern cannot reach K, u, reactions, end forces or the model's P.
compare.jl fails on a pattern that matches nothing (stale), a leaf matched by two
patterns, an unknown rule or option, a rule on a leaf it may not govern, or eigen
options that fail the checks above. All of these are checked on every leaf a pattern
matches, mismatched or not. Planted bad lines, each rejected (`TOLERANCES ERROR`,
`VERDICT FAIL`, on an identical pair of snapshots):

| planted line | rejected because |
|---|---|
| `*/modal/*/result/omegas eigval as=loadfactor spectrum=spectrum` | as=loadfactor disagrees with the leaf name (12 leaves) |
| `*/modal/*/result/omegas eigval as=omega spectrum=/diaphragm/static/shells/3/E` | not the `spectrum` leaf of a system record; leaves the leaf's own record; not a modal record |
| `*/modal/*/result/mode_shapes subspace eig=/frame/modal/lumped/result/omegas … spectrum=/frame/modal/lumped/result/spectrum system=/frame/modal/lumped/result` | spectrum= and system= leave the leaf's own record (every leaf but frame lumped itself) |
| `portal/mode_shapes_api/consistent` with only `eig=` redirected to `/portal/modal/lumped/result/omegas` | eig=, spectrum= and system= must name one record |
| `*/modal/*/result/omegas eigval as=omega spectrum=/frame/modal/lumped/result/spectrum` (a valid modal spectrum, wrong record) | leaves the leaf's own record |
| `portal/critical_load_factor eigval as=loadfactor spectrum=/portal/modal/consistent/result/spectrum` | not a buckling record, but as=loadfactor |
| `*/buckling/result/mode_shapes subspace … norm=mass` | buckling shapes are unit-max (norm=max) |
| `portal/critical_load_factor eigval spectrum=/shell/buckling_uniform/result/spectrum` (critic X_crit) | not the leading entry of that record's `load_factors`: not the record that produced it |
| `portal/modal/*/frequencies_api eigval spectrum=/composite/modal/consistent/result/spectrum` (critic X_fapi) | not ω/2π of the leading entries of that record's `omegas` (3 leaves) |
| `portal/mode_shapes_api/consistent` with eig=, spectrum= and system= all redirected to `/portal/modal/lumped/result` | not the leading columns of that record's `mode_shapes` |

Each of the last three was also run against the critic's planted snapshot for it
(`X_crit`, `X_fapi`, `X_msapi`: the API leaf perturbed): the line is rejected and the
verdict is FAIL. With the committed TOLERANCES those snapshots FAIL on their measure.

Earlier planted lines (a rule on `K` or `u`, a pattern matching nothing, a leaf matched
twice, an unknown option) were each rejected too.

### False alarms to expect

- `_signfix` picks the first largest-|entry| of each eigenvector. If two entries tie
  in magnitude with opposite signs and a change moves the tie by one ulp, the whole
  column flips sign: a mismatch of about 2 max|x| that is not a real change.
- Degenerate or near-degenerate modes (modal or buckling) are not unique: any
  rounding change can rotate the basis of the eigenspace. The `subspace` rule
  handles clusters (relative gap < 1e-3); two modes swapping order across the gap
  are not handled and show as a mismatch.
- A lone mode rotated toward a near neighbour by less than its backward-error bound
  passes both the angle rule and the residual (see "Residual"): the gate cannot tell
  it from round-off, by construction.
- The margin between a genuine 1-ulp change and the rule is thin in places. On the
  1-ulp mutations the largest passing measures are `sensitivity/frame_tangent`
  5.3e-13 (floored per entry; about 1.9× below rtol), `frame/internal_forces_model/17/P`
  and the other normwise P of element 17 3.6e-13 (about 2.7×), and `frame/drift_node/c`
  2.6e-13 (about 3.9×). A rounding change a few times larger than one ulp could push
  these over: the gate would FAIL on round-off, which is the safe direction.

## Coverage

Top-level keys (array counts in the table below and in `snapshot.jl`'s output).

Quantities are used only where a constructor builds the model; query and meshing
arguments that already take plain numbers get plain SI numbers (`increment`,
`target_edge_length`, `refinement_*`). Constructors the snapshot calls
with Unitful quantities (converted at the call site with a named unit since 0067 D17,
which deleted `AsapUnitfulExt`):

- `Node` (m, ft);
- `Section` (keywords A, E, G, Iz, Iy, J, ρ, `Ay`, `Az` in SI since B6, 17 Dec 2026,
  US values converted at the call site; through `_section` a base ref before B6 gets the
  positional call with the same numbers);
- `Element` keyword `eccentricity` (a 4-tuple of lengths);
- `ShellTri3` (thickness, E; m/Pa and inch/psi), `ShellSection` (thickness, E,
  keyword ρ; SI and inch/psi/lb/ft³),
  `ShellPatch(cx, cy, c1, c2, section)` (m and ft);
- `Spring` (keywords kx…krz in SI since B6, US values converted at the call site;
  `_spring` gives a base ref before B6 the 6-vector with the same numbers);
- loads: `NodeForce` (N, kN, lbf), `NodeMoment` (N·m, kN·m, lbf·ft), `LineLoad` (N/m,
  kN/m, lbf/ft), `PointLoad` (N, kN, lbf), `TributaryLoad`
  (widths m/ft, pressure Pa/lbf/ft²), `AreaLoad` (pressure and 3-vector; Pa, kPa,
  lbf/ft²);
- `ParameterSeed` (every key in SI and in inch, inch², inch⁴, ft, psi, lbf, lbf/ft,
  lbf/ft², lbf·ft).

- `frame`: the A-4 frame (all five release types, eccentric with transverse offsets
  and member loads (no axial offsets: a member load on one throws, A-41(d)), rolled Ψ,
  Timoshenko,
  members along and near global Y, near-vertical, feet and US-unit inputs; LineLoad
  (incl. self weight), PointLoad, TributaryLoad, NodeForce, NodeMoment). Model state (S, P,
  Pf, u, reactions, nodes, element K/Q/R/LCS/forces/length, `global_K`,
  `axial_force`), per-element `ElementInternalForces`, `ElementDisplacements`,
  `ElementForceAndDisplacement`; model-level internal forces and
  displacements; `element_max_deflections`; `solve` for one and several load cases;
  `linear_response`; `drift_participation` (DOF, pair, node, batched); modal.
- `portal`: two-storey 3D frame (fixed and pinned bases, a brace, a released beam).
  Static, geometric stiffness (assembled, element, local), modal for every mass type
  plus `local_mass`/`global_mass`/`natural_frequencies`/`mode_shapes`/`modal_analysis`,
  buckling (`solve_buckling!`, `critical_load_factor`, `is_stable`), P-Δ
  (`solve_pdelta!` result fields and final state).
  `norot`: the same frame with every rotation restrained.
- `springs`: the portal on grounded springs (every `Spring` constructor, `add_springs!`):
  static, modal, buckling.
- `shell`: ShellTri3 bending plate (distorted, non-planar, two thicknesses, κ and
  drilling variants; AreaLoad pressure and vector (one a self weight), NodeForce, NodeMoment):
  static, `ShellInternalForces`, `stress`, `bending_moments` (element; the point,
  region and points reads and `shell_tris_*` went with D16, step 4 area C), AreaLoad `nodal_forces`, modal, mass matrices.
  Shell buckling (stress-based and prescribed membrane forces) and a `membrane_only`
  panel.
- `composite`: CompositeShellTri3 with an unsymmetric laminate: static, laminate
  ABD/shear/inertias, `membrane_forces`, `bending_moments`, `ply_stresses`, modal,
  mass, `local_geometric_stiffness`.
- `mixed`: A-4 slab on columns (shells + frames, every load type): static, shell and
  frame forces, modal, mass, geometric stiffness, buckling, P-Δ.
- `rigidlink`: storey masters with `RigidLink`s (one with released DOFs):
  `solve!(m, links)`, `solve(m, cases, links)` (since Asap 0.8.0 the links are
  `m.links` and these are `solve!(m)`, `solve(m, cases)`) with and without a master
  geometric stiffness, `build_condensation` + `solve_condensed`,
  `rigid_link_transformation`, drift participation and linear response with links.
- `meshing`: `Shell` from corners (n, graded, interior node with refinement, hole),
  `mesh`, a solved
  meshed plate.
- `floor`: `condense_floor` (factors 1 and 0.35, cache miss and hit, membrane-only),
  `scaled_floor_stiffness` (both forms), `floor_dof_index`, `condense_floor_load`,
  `recover_floor_displacements`, `condense_floor_tangent` (thickness, E, in-plane node
  moves, factor).
- `sensitivity`: `displacement_tangent` and `displacement_adjoint` on the frame Model
  (all eight section keys, node moves, every frame load type), the mixed Model (shell
  thickness and E, frame, node and load seeds incl. AreaLoad, LineLoad, PointLoad,
  TributaryLoad, NodeMoment) and the ShellModel.
- `tributary`: `intensities` of the frame's `TributaryLoad`s.

Eigenvectors (modal and buckling) keep Asap's normalisation; their sign is fixed by
making the largest-magnitude entry of each column (first such index) positive.

- `degenerate`: a vertical cantilever of square section (Iy = Iz), modal (consistent)
  and buckling, 4 modes each: exactly repeated pairs (sway in X and Y), so the
  `subspace` rule acts on real clusters (and a rounding change does rotate them: the
  1-ulp GJ/L mutation rotates the modal pair by up to max|Δ| = 0.05, sin θ = 1.5e-13).

- `step4` (for A-7 step 4, shell meshing units): `ShellPatch` (vertex loops given in m
  and ft and read in m, Quantity method in m and ft) and a patched, solved mesh;
  `collapse_degenerate_shells!`; a ShellTri3 model in feet/inch/psi with lbf/ft² area
  loads and a self-weight AreaLoad with g given in ft/s²; a US `ShellSection` mesh; a
  `TributaryLoad` with ft widths and a lbf/ft² pressure.

### Internal fields the snapshot reads

A-7 must keep these fields or update `snapshot.jl` in the same commit (with the
reason): `Node.position/displacement/reaction/globalID/dof`;
`Element.length/K/Q/R/LCS/forces/Ψ/eccentricity/elementID`;
`ShellTri3.area/K/M/R/LCS/ecoords_e/thickness/E/nodes`, the same less
thickness/E for `CompositeShellTri3`; `Spring.K/stiffness`; model
`S/P/Pf/u/reactions/compliance/freeDOFs/nDOFs/nodes/loads/springs/elements/frame_elements/shell_elements`;
`FloorCondensation.S/e1/e2/normal/factor/dofs/K_ib/bdofs/idofs/nodes`;
`ShellSection.thickness/E/ν/ρ`; `ShellPatch.vertices/center`;
`TributaryLoad.positions/widths/element`.

`u_e` reads `Element.globalID` and the model's `u`. The
`spectrum`, `K_ff` and `B_ff` leaves rebuild each eigen problem from exported pieces (`m.S`,
`m.freeDOFs`, `assemble_mass_matrix!`, `assemble_geometric_stiffness(m[, σ])`) the way
`modal_analysis` and `_solve_buckling_eigen` build it. If A-7 changes how those
solvers form their matrices, change `rec_modal!`/`rec_buckling!` in the same commit;
the in-spectrum check stops the snapshot when the two drift apart.

Result structs (`ModalResult`, `BucklingResult`, `PDeltaResult`,
`ElementInternalForces`, `ElementDisplacements`, `ShellInternalForces`,
`DriftParticipation`, …) are
harvested field by field, so a renamed field shows as MISSING.

### Not covered, and why

- `MASS_CONSISTENT_NO_ROTATION` on shell, composite and mixed models: it is the
  Euler–Bernoulli consistent mass for frames, and shells throw an
  `ArgumentError` (A-21). `MASS_LUMPED_NO_ROTATION` was deleted (A-21).
- `ShellInternalForces` for `CompositeShellTri3` (and so `geometric_stiffness(::CompositeShellTri3, model)`):
  reads `laminate.A`, `.B`, `.D`, `.h`, `.E_eq`, `.ν_eq`, which `Laminate` does not have.
- `membrane_forces(::ShellTri3, u)`: no such method (only for CompositeShellTri3).
- The unit vocabulary (`Units/units.jl`): A-7 moves it out of Asap; not an analysis.
  The snapshot uses only Unitful's own units (no `kip`, `ksi`, `psf`, …).

## Determinism (measured at c914b3f, Julia 1.12.4, Meshes 0.60)

- Two separate processes at `-t 4`: identical (10182 leaves at c5281aa, 0 mismatches).
- `run.sh --rtol=1e-12` with this harness (10500 leaves, `degenerate`, eigen systems
  and `u_e` included), base c914b3f against the working tree: 0 mismatches,
  `VERDICT PASS (identical)`.
- `-t 1` against `-t 4`: identical. Asap's threaded loops (element processing and
  stiffness assembly) do not change bits here, so the thread count is not pinned;
  `run.sh` still uses the same count (`SNAP_THREADS`, default 4) on both sides.
- Two inputs were not deterministic and are fixed in the snapshot, not in Asap:
  `DT.triangulate` called directly draws from `Random.default_rng()` (the snapshot
  passes a seeded `MersenneTwister`; Asap's own meshing already seeds), and the
  order of `AreaLoad._tributary_loads` from the polygon-partition path changes
  between processes (they are recorded sorted by element, positions, widths). The
  model state built from those loads (P, u, forces) was identical in every run.

## Can it fail?

Planted source mutations (each snapshotted, compared with `--rtol=1e-12` against the
clean snapshot of the same tree, then reverted), and eigenvector mutations planted
in a copy of the clean snapshot (reference untouched). All rules above, 10500 leaves.

| mutation | mismatched leaves | BEYOND its rule | verdict |
|---|---|---|---|
| `G J / L × (1 + eps())` (Bernoulli torsion) | 438 | 0 | PASS (42 eigen leaves; largest cap measure 1.19e-11, 84× below 1e-9; largest spectrum backward error 1.0e-15) |
| UDL fixed-end shear `vz × (1 + eps())` | 495 | 0 | PASS (no eigen leaf changes) |
| `G J / L × (1 + 1e-8)` | 1771 | 1451 (122 of 136 `forces` leaves, e.g. 6.1e-9 against their terms; element K floored per entry 1.9e-10) | FAIL |
| UDL fixed-end shear `vz × (1 + 1e-10)` | 938 | 830 (50 of 56 `forces` leaves, e.g. array-wide 3.6e-11) | FAIL |
| `MLine_fixedfixed` sign flipped (sampled moment) | 144 | 142 (all normwise My/Mz; the 2 within change only by round-off) | FAIL |
| frame consistent ω₁ × (1 + 1e-8) (critic P1) | 1 | 1 | FAIL by the cap (1.0e-8 > 1e-9; backward error 4.0e-13 is within) |
| degenerate modal pair rotated by 30° | 1 | 0 | PASS (sin θ 2.7e-16; r ≤ 4.7e-16) |
| degenerate buckling pair rotated by 36°, rescaled to unit max | 1 | 0 | PASS (sin θ 4.1e-16; r ≤ 7.6e-18) |
| degenerate modal mode 1 + 1e-8 · mode 3 (out of span) | 1 | 1 | FAIL (sin θ 1.0e-8 > 3.2e-9; r = 4.4e-12) |
| degenerate buckling mode 2 + 1e-8 · mode 3 | 1 | 1 | FAIL (sin θ 9.7e-9 > 1.1e-12; r = 3.5e-12) |
| degenerate modal pair × (1 + 1e-8) (normalisation broken) | 1 | 1 | FAIL (max\|YᵀMY − I\| 2.0e-8 > 1e-12) |
| degenerate modal pair × [1 1e-8; 0 1] (not M-orthonormal) | 1 | 1 | FAIL (max\|YᵀMY − I\| 1.0e-8 > 1e-12) |
| composite consistent mode 2 × (1 + 1e-6) (critic E2) | 1 | 1 | FAIL (\|φᵀMφ − 1\| 2.0e-6; passed before this check, S/g = 1.5e7) |
| frame consistent mode 1 × (1 + 1e-8) (critic E3) | 1 | 1 | FAIL (\|φᵀMφ − 1\| 2.0e-8) |
| lone mode (frame consistent mode 1) + 1e-8 · mode 2 | 1 | 0 | PASS: sin θ 1.2e-8 within its bound 1.5e-7, r = 1.4e-13 |
| the same lone mode + 1e-6 · mode 2 | 1 | 1 | FAIL (sin θ 1.2e-6; r = 1.4e-11; \|φᵀMφ − 1\| 1.0e-12) |
| the same lone mode, one free DOF + 1e-8 · max\|φ\| | 1 | 1 | FAIL by the residual (r = 1.6e-9; sin θ 6.9e-9 is within its bound) |

**Clean residuals** (largest r per result, base snapshot): modal: frame lumped 4.0e-15,
springs 1.9e-15, portal lumped / `modal_nonmut` 1.3e-15, all others ≤ 5.1e-16 (frame
consistent 2.6e-16, consistent_no_rot 2.9e-16; portal consistent 4.1e-16,
consistent_no_rot 5.1e-16, norot ≤ 3.2e-16; mixed ≤ 4.7e-16; shell ≤ 3.6e-16;
composite ≤ 4.9e-16; degenerate 4.7e-16). Buckling: mixed 5.2e-16, truss 1.8e-16,
portal and stability 1.3e-16, springs 1.3e-16, degenerate 7.6e-18, shell ≤ 8.8e-20.
None is above 1e-13.

## Leaf counts

Per block in `LEAF_COUNTS`; 10506 leaves at 9c63f2e (`step4` 1237 → 1243 from the
A-24..A-27 interior splits). At c914b3f: 10500 leaves in all (10345 arrays plus 155 flag leaves):
10224 at c914b3f, plus the `degenerate` block (9), plus `spectrum`, `K_ff`, `B_ff` and
`free_dofs` for each of the 28 eigen results (112), plus `u_e` for each of the 155
frame element records. The first two determinism numbers in "Determinism" were measured
at c5281aa (10182 leaves), before the `interior_split_*` records were added; the
mutation table above at 10500.
