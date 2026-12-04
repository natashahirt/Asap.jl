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
- `TOLERANCES` maps result paths to the rules for results that cancel and for
  near-repeated modes; every other path is primary (see "Tolerance rules").
- `run.sh` snapshots the base ref and the working tree with the same `snapshot.jl`
  and compares them.
- `BASE_REF` is the reference commit (c914b3f, `integration/phase0` before A-7).
- `LEAF_COUNTS` is the exact number of leaves expected in each top-level block;
  `compare.jl` requires it on both sides and names the block that differs (a dropped
  block, however small, fails). Regenerate it only when coverage changes on purpose.
- `MIN_LEAVES` is the overall floor (10199). With the `degenerate` block a snapshot has
  10233 leaves (10078 arrays, 155 flags); the margin of 34 is smaller than every block
  except `sensitivity` and `degenerate`, which `LEAF_COUNTS` covers.

No snapshot file is committed: `Serialization` output is not stable across Julia
versions, so the reference is regenerated from `BASE_REF` on every run.

## Run

    SNAP_ENV=<env with Asap, Unitful, ForwardDiff, Meshes, Random> snapshot/run.sh [ref] [--rtol=1e-12]

`run.sh` copies `SNAP_ENV` twice, `Pkg.develop`s Asap from each tree (offline, all
other versions preserved), runs both snapshots at `SNAP_THREADS` (default 4), and
exits with `compare.jl`'s status. `KEEP=1` keeps the temporary directory. "Head" is
the working tree, uncommitted edits included. It fails (exit 2) unless the base log
says Asap was loaded from the temporary base worktree and the head log names the
working tree.

By hand:

    julia -t 4 --project=<env> snapshot/snapshot.jl out.jls
    julia snapshot/compare.jl ref.jls new.jls [--rtol=1e-12]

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
1 on a missing key, a leaf count below the floor or off `LEAF_COUNTS`, or a
`TOLERANCES` error.

## Tolerance rules (`TOLERANCES`, user rule of 3 Dec 2026)

`docs/plan_phase0_finish.md` §2.3, pass condition. The rtol is the one given with
`--rtol` (1e-12 for A-7); the rules change what it is measured against, never its
value. Scales are always read from the reference snapshot.

| rule | applies to | measure ≤ rtol |
|---|---|---|
| `rel` (default) | every path no pattern matches: K, P, Pf, Q, u, reactions, element end forces `forces`, M, Kg, S, eigenvalues, displacement samples, … | max\|Δ\|/max\|x\| AND max\|Δᵢ\|/\|xᵢ\| |
| `scale=drift(δ,c)` | `DriftParticipation.nonframe` (= δ − Σc) | \|Δⱼ\| / max(\|δⱼ\|, Σᵢ\|cᵢⱼ\|), per virtual load j (batched: column j of c) |
| `scale=maxabs(forces)` | `axial_force` (Element `forces[7]`, TrussElement `forces[2]`) | \|Δ\| / max\|forces\| of that element |
| `normwise` | sampled internal forces P, Vy, Vz, My, Mz (T where a result has it) | max\|Δ\| / max\|x\| over that element's array (no per-entry measure) |
| `subspace eig=… gap=… norm=…` | mode shapes (modal, buckling) | see below |

**Subspace.** Eigenvalues (from `eig=`, the reference result's `omegas` or
`load_factors`) are split into clusters where the relative gap
\|λᵢ₊₁ − λᵢ\| / max(\|λᵢ\|, \|λᵢ₊₁\|) < `gap`. A lone mode is judged by `rel` over its
column (array-wide measure against the whole matrix). A cluster is judged by
(a) sin of the largest principal angle between the reference and new spans,
‖Q_new − Q_ref Q_refᵀ Q_new‖₂ with orthonormal Q from QR (accurate for small angles,
unlike √(1 − σ_min²)), in the Euclidean inner product: the span does not depend on
the inner product, so no M is needed for this part; and (b) its normalisation:
`norm=mass` (modal, φᵀMφ = 1): two M-orthonormal bases of one subspace differ by an
orthogonal matrix, so Q = X \ Y must have max\|QᵀQ − I\| ≤ rtol (equivalent to Y
being M-orthonormal when X is, without needing M); `norm=max` (buckling, unit max):
any basis of the eigenspace is valid, so each column's max\|entry\| must agree. The
cluster's measure is the larger of (a) and (b). Eigenvalues themselves stay `rel`.

**Cluster threshold: `gap = 1e-3`.** A rounding-level change (relative size δ ~ 1e-16
to 1e-15 of the eigenvalue) rotates two modes with relative gap g into each other by
an angle of about δ/g. Vector-by-vector comparison at 1e-12 therefore needs g ≳ δ/1e-12,
i.e. 1e-4 to 1e-3; below 1e-3 the pair is not resolvable at 1e-12 and is compared by
its span. At 1e-3 a genuinely distinct pair stays vector-by-vector. In this snapshot
the closest distinct pair is 6.7e-3 (frame consistent modes 4/5), so only the
`degenerate` block's exactly repeated pairs (relative gap ~1e-11 modal, ~1e-15
buckling) form clusters. The gap is tested on the eigenvalue recorded (ω for modal,
λ for buckling; ω's relative gap is half of ω²'s).

**Guards.** A pattern's segments are literal keys or `*` (one segment); the last is a
literal leaf name or names joined by `|` (one rule per name). Each rule governs only
its own leaf names (`nonframe`; `axial_force`; `P|Vy|Vz|My|Mz|T`;
`mode_shapes|consistent`) and only where the parent record has the rule's sibling
keys (drift: δ, c, element_ids; axial_force: forces, K, R, LCS; internal forces: x,
resolution), so a pattern cannot reach K, u, reactions, end forces or the model's P.
compare.jl fails on a pattern that matches nothing (stale), a leaf matched by two
patterns, an unknown rule or option, or a rule on a leaf it may not govern (checked
by planting such lines: each was rejected).

### False alarms to expect

- `_signfix` picks the first largest-|entry| of each eigenvector. If two entries tie
  in magnitude with opposite signs and a change moves the tie by one ulp, the whole
  column flips sign: a mismatch of about 2 max|x| that is not a real change.
- Degenerate or near-degenerate modes (modal or buckling) are not unique: any
  rounding change can rotate the basis of the eigenspace. The `subspace` rule
  handles clusters (relative gap < 1e-3); two modes swapping order across the gap
  are not handled and show as a mismatch.
- Primary results with noise-level entries still fail one-ulp changes per entry
  (see "Can it fail?"): end forces, Q and Pf entries that are zero up to round-off,
  and eigen results of the dense generalized eigensolve, whose accuracy is set by
  the largest eigenvalue of the whole problem, not by the mode's own. These are
  primary under the user's rule and are not loosened; each needs its explanation.

## Coverage

Top-level keys (array counts in the table below and in `snapshot.jl`'s output).

Quantities are used only where a constructor builds the model; query and meshing
arguments that already take plain numbers get plain SI numbers (`increment`,
`target_edge_length`, `refinement_*`, vault rise). Constructors the snapshot calls
with Unitful quantities, i.e. the methods `AsapUnitfulExt` must provide:

- `Node`, `TrussNode` (m, ft);
- `Section` (positional A, E, G, Ix, Iy, J, ρ and keywords `Ay`, `Az`; SI and inch,
  psi, lb/ft³), `TrussSection` (with and without ρ; SI and inch², psi);
- `Element` keyword `eccentricity` (a 4-tuple of lengths);
- `ShellTri3` (thickness, E; m/Pa and inch/psi), `ShellSection` (thickness, E,
  keyword ρ; SI and inch/psi/lb/ft³), `DiaphragmSection` (keywords E, thickness),
  `ShellPatch(cx, cy, c1, c2, section)` (m and ft);
- `Spring` (scalar, 3-vector, 6-vector with N·m/rad, keywords kx…krz; SI and lbf/ft);
- loads: `NodeForce` (N, kN, lbf), `NodeMoment` (N·m, kN·m, lbf·ft), `LineLoad` (N/m,
  kN/m, lbf/ft), `GravityLoad` (m/s²), `PointLoad` (N, kN, lbf), `TributaryLoad`
  (widths m/ft, pressure Pa/lbf/ft²), `AreaLoad` (pressure and 3-vector; Pa, kPa,
  lbf/ft²), `SelfWeight` (default g and keyword `g` in ft/s²);
- `ParameterSeed` (every key in SI and in inch, inch², inch⁴, ft, psi, lbf, lbf/ft,
  lbf/ft², lbf·ft, ft/s²);
- Meshes inputs (not Asap constructors, but unit-bearing): `Point` in m and ft for
  `get_tributary_polygons*`, `SpanInfo`, `get_polygon_span`, `is_convex_polygon`,
  `ShellPatch(::Ngon)`, `Shell(::SimpleMesh)`, and `Meshes.Ring` floor boundaries.

`SelfWeight(shells)` without `g` uses Asap's `GRAVITY`, which A-7 step 5 moves out of
Asap: the default must stay 9.80665 m/s² exactly or the snapshot shows it.

- `frame`: the A-4 frame (all five release types, eccentric, rolled Ψ, Timoshenko,
  members along and near global Y, near-vertical, feet and US-unit inputs; LineLoad,
  GravityLoad, PointLoad, TributaryLoad, NodeForce, NodeMoment). Model state (S, P,
  Pf, u, reactions, nodes, element K/Q/R/LCS/forces/length, `global_K`,
  `axial_force`), per-element `ElementInternalForces`, `ElementDisplacements`,
  `ElementForceAndDisplacement`, `InternalForces`; model-level internal forces and
  displacements; `element_max_deflections`; `solve` for one and several load cases;
  `linear_response`; `drift_participation` (DOF, pair, node, batched);
  `with_releases`; modal.
- `portal`: two-storey 3D frame (fixed and pinned bases, a brace, a released beam).
  Static, geometric stiffness (assembled, element, local), modal for every mass type
  plus `local_mass`/`global_mass`/`natural_frequencies`/`mode_shapes`/`modal!`/`modal`,
  buckling (`solve!(m, :buckling)`, `critical_load_factor`, `is_stable`), P-Δ
  (`solve_pdelta!` result fields and final state, `solve!(m, :pdelta)`, `:stability`).
  `norot`: the same frame with every rotation restrained, where all four mass types run.
- `springs`: the portal on grounded springs (every `Spring` constructor, `add_springs!`):
  static, modal, buckling.
- `truss`: 3D `TrussModel` (TrussSection, US units, a `Section` member): static,
  geometric stiffness, truss mass matrices, buckling, `solve` with a load case.
- `shell`: ShellTri3 bending plate (distorted, non-planar, two thicknesses, κ and
  drilling variants; AreaLoad pressure and vector, SelfWeight, NodeForce, NodeMoment):
  static, `ShellInternalForces`, principal values, von Mises, surface stresses,
  `ShellDisplacements`, `max_deflection`, `stress`, `bending_moments` (element, point,
  region, points), `shell_tris_*`, AreaLoad `nodal_forces`, modal, mass matrices.
  Shell buckling (stress-based and prescribed membrane forces) and a `membrane_only`
  panel.
- `composite`: CompositeShellTri3 with an unsymmetric laminate: static, laminate
  ABD/shear/inertias, `membrane_forces`, `bending_moments`, `ply_stresses`, modal,
  mass, `local_geometric_stiffness`.
- `mixed`: A-4 slab on columns (shells + frames, every load type): static, shell and
  frame forces, modal, mass, geometric stiffness, buckling, P-Δ.
- `trib`: AreaLoad distributed to edge beams, SelfWeight.
- `rigidlink`: storey masters with `RigidLink`s (one with released DOFs):
  `solve!(m, links)`, `solve(m, cases, links)` with and without a master
  geometric stiffness, `build_condensation` + `solve_condensed`,
  `rigid_link_transformation`, drift participation and linear response with links.
- `diaphragm`: `Diaphragm` elements on a column frame.
- `meshing`: `Shell` from corners (n, graded, interior node with refinement, hole),
  `mesh`, `Shell` from points/triangles, `VaultShell`, `get_vault_mesh_data`, a solved
  meshed plate.
- `floor`: `condense_floor` (factors 1 and 0.35, cache miss and hit, membrane-only),
  `scaled_floor_stiffness` (both forms), `floor_dof_index`, `condense_floor_load`,
  `recover_floor_displacements`, `condense_floor_tangent` (thickness, E, in-plane node
  moves, factor).
- `sensitivity`: `displacement_tangent` and `displacement_adjoint` on the frame Model
  (all eight section keys, node moves, every frame load type), the mixed Model (shell
  thickness and E, frame, node and load seeds incl. AreaLoad, GravityLoad, PointLoad,
  TributaryLoad, NodeMoment, SelfWeight via thickness) and the ShellModel.
- `tributary`: straight-skeleton and one-way edge tributaries (weights, skew axis,
  holes with and without ring supports) on seven polygons incl. reflex ones,
  `vertices`, `SpanInfo`, `get_polygon_span`, `governing_spans`, span accessors,
  `is_convex_polygon`; geodesic Voronoi (grid, irregular, L- and U-shaped floors with
  reflex corners, convex hull, Meshes ring boundary); `fem_quadratic_segment`,
  `intensities`.

Eigenvectors (modal and buckling) keep Asap's normalisation; their sign is fixed by
making the largest-magnitude entry of each column (first such index) positive.

- `degenerate`: a vertical cantilever of square section (Iy = Iz), modal (consistent)
  and buckling, 4 modes each: exactly repeated pairs (sway in X and Y), so the
  `subspace` rule acts on real clusters (and a rounding change does rotate them: the
  1-ulp GJ/L mutation rotates the modal pair by up to max|Δ| = 0.05, sin θ = 1.5e-13).

- `step4` (for A-7 step 4, shell meshing and `Tributary/` units): `ShellPatch` (Ngon
  in m and ft, Quantity method in m and ft) and a patched, solved mesh;
  `Shell(::SimpleMesh, …)` (default, index and `:none` supports, ft points);
  `Shell(::DT.Triangulation, section[, supports])`; `collapse_degenerate_shells!`;
  `ParametricFrameElement` processed in a `FrameModel` and a `Model`; `AreaLoad`
  polygon partition (`interior_beams` two-way and one-way, `direction`) with its
  tributary loads. The two `interior_beams` cases currently record the UNSPLIT
  result: `_split_polygon_by_beams` returns the 6-vertex outline unsplit when the
  beam ends sit on outline vertices, so the mid beam gets no load (register A-24).
  They are kept so a fix to A-24 shows up. `interior_split_*` calls
  `Asap._shell_to_tributary_loads_with_interior` on the plain rectangle, where the
  split happens and the depths are combined: the mid beam (element 7) is present at
  the base (two-way widths 0, 3, 3, 0 m at s = 0, 0.375, 0.625, 1; one-way 3 m
  uniform); a ShellTri3 model in feet/inch/psi with lbf/ft² area loads and a
  ft/s² SelfWeight; a US `ShellSection` mesh; a `TributaryLoad` with ft widths and a
  lbf/ft² pressure; Meshes Points in feet through the Tributary entry points.

At the base, ft Points give the same isotropic and one-way tributary areas and
`get_polygon_span` as the equivalent m Points (checked by hand; converted through
`_to_2d`, `ustrip(u"m", …)`).
`is_convex_polygon` reads them through `_poly_get_x` (`polygon_utils.jl:92`), which
strips without a unit and so works in feet; its answer is scale-invariant here, so
the two paths agree, but its 1e-10 tolerance is in the input's unit and a polygon
with mixed units would be wrong. Reported, not fixed.

### Internal fields the snapshot reads

A-7 must keep these fields or update `snapshot.jl` in the same commit (with the
reason): `Node.position/displacement/reaction/globalID/dof`;
`Element.length/K/Q/R/LCS/forces/Ψ/eccentricity/elementID`;
`TrussElement.length/K/R/LCS/forces/Ψ`;
`ShellTri3.area/K/M/R/LCS/ecoords_e/thickness/E/nodes`, the same less
thickness/E for `CompositeShellTri3`; `Spring.K/stiffness`; model
`S/P/Pf/u/reactions/compliance/freeDOFs/nDOFs/nodes/loads/springs/elements/frame_elements/shell_elements`;
`FloorCondensation.S/e1/e2/normal/factor/dofs/K_ib/bdofs/idofs/nodes`;
`ShellSection.thickness/E/ν/ρ`; `ShellPatch.vertices/center`;
`AreaLoad._tributary_loads`; `TributaryLoad.positions/widths/element`;
`VertexTributary.vertex_idx/polygon/area/position`; `TributaryPolygon.local_edge_idx`.

Internal functions the snapshot calls directly:
`Asap._shell_to_tributary_loads_with_interior(boundary, beams, interior_beams,
pressure; axis)` (the plain-rectangle interior-beam case, which reaches
`_combine_tributary_depths`). Today `pressure` is a `Quantity`
(`tributary_conversion.jl:96`). When A-7 makes it a plain SI `Float64` (steps 3/5),
change the one call in `snapshot.jl` from `4e3u"Pa"` to `4e3` in that same commit.
The value is identical, and the commit names the reason. There is no
run-time choice between the two forms: a silent fallback would weaken the gate.

Result structs (`ModalResult`, `BucklingResult`, `PDeltaResult`,
`ElementInternalForces`, `ElementDisplacements`, `ShellInternalForces`,
`ShellDisplacements`, `DriftParticipation`, `SpanInfo`, `TributaryPolygon`, …) are
harvested field by field, so a renamed field shows as MISSING.

### Not covered, and why

- Modal with `MASS_CONSISTENT_NO_ROTATION` / `MASS_LUMPED_NO_ROTATION` on a model with
  free rotational DOFs: Asap's dense generalized eigensolve needs M positive definite
  and throws `PosDefException`. These entries hold the string `"skipped: M singular"`;
  their mass matrices are still recorded, and `portal/norot` runs all four types.
- `load_envelopes`: calls `forces`, which Asap does not define (UndefVarError).
- `ShellInternalForces` for `CompositeShellTri3` (and so `geometric_stiffness(::CompositeShellTri3, model)`):
  reads `laminate.A`, `.B`, `.D`, `.h`, `.E_eq`, `.ν_eq`, which `Laminate` does not have.
- `membrane_forces(::ShellTri3, u)`: no such method (only for CompositeShellTri3).
- `GravityLoad` on a model with `ParametricFrameElement`s: parametric processing
  rejects it (ArgumentError; only NodeForce, NodeMoment, LineLoad, PointLoad).
- The unit vocabulary (`Units/units.jl`): A-7 moves it out of Asap; not an analysis.
  The snapshot uses only Unitful's own units (no `kip`, `ksi`, `psf`, …).

## Determinism (measured at c914b3f, Julia 1.12.4, Meshes 0.60)

- Two separate processes at `-t 4`: identical (10182 leaves at c5281aa, 0 mismatches).
- `run.sh --rtol=1e-12` with this harness (10233 leaves, `degenerate` included), base
  c914b3f against 6b93a37: 0 mismatches, `VERDICT PASS (identical)`.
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
in a copy of the clean snapshot (reference untouched). Measured at 6b93a37 + this
harness (10233 leaves).

| mutation | mismatched leaves | BEYOND its rule | verdict |
|---|---|---|---|
| `G J / L × (1 + eps())` (Bernoulli torsion) | 378 | 44 | FAIL (false alarms, below) |
| UDL fixed-end shear `vz × (1 + eps())` | 467 | 62 | FAIL (false alarms, below) |
| `G J / L × (1 + 1e-8)` | 1598 | 1363 | FAIL |
| UDL fixed-end shear `vz × (1 + 1e-10)` | 888 | 829 | FAIL |
| `MLine_fixedfixed` sign flipped (sampled moment) | 144 | 142 (all normwise My/Mz samples; the 2 within are arrays the flip changes only by round-off) | FAIL |
| degenerate modal pair rotated by 30° | 1 | 0 | PASS (subspace: sin θ = 2.7e-16, max\|QᵀQ − I\| = 4.4e-16) |
| degenerate buckling pair rotated by 36°, columns rescaled to unit max | 1 | 0 | PASS (sin θ = 4.1e-16) |
| degenerate modal mode 1 + 1e-8 · mode 3 (out of the pair's span) | 1 | 1 | FAIL (sin θ = 1.0e-8) |
| degenerate buckling mode 2 + 1e-8 · mode 3 | 1 | 1 | FAIL (sin θ = 9.7e-9) |
| degenerate modal pair × (1 + 1e-8) (same span, normalisation broken) | 1 | 1 | FAIL (max\|QᵀQ − I\| = 2e-8) |
| degenerate modal pair × [1 1e-8; 0 1] (same span, not M-orthonormal) | 1 | 1 | FAIL (max\|QᵀQ − I\| = 1e-8) |
| lone mode (frame consistent mode 1) + 1e-8 · mode 2 | 1 | 1 | FAIL (rel) |

The 1-ulp mutations still FAIL. What remains BEYOND is primary, and the rules do not
loosen primary results; none is a real change:

- `G J / L × (1 + eps())`, 44 leaves:
  - 21 eigenvalue leaves (`frequencies`, `omegas`, `periods`, `frequencies_api`) of
    frame lumped, portal lumped/`modal_nonmut`, springs and `degenerate` modal:
    1.1e-12 to 1.2e-11 relative. The dense generalized eigensolve is accurate to
    about eps·λ_max in absolute terms, and λ_max (light rotational DOFs) is far above
    the low modes, so a one-ulp change in K moves them by eps·λ_max/λᵢ.
  - 11 mode-shape leaves, every mode a lone mode (relative gaps ≥ 2.3e-2): array-wide
    up to 1.5e-10 (frame lumped), per entry up to 2e-9. Same cause (eps·λ_max/gap); the
    cluster rule does not apply, and no gap threshold would group these modes.
  - 16 element end-force leaves `forces`: max|Δ|/max|x| ≤ 8.2e-16, per entry up to 51,
    on entries that are zero up to round-off.
  - `rigidlink/drift_links/c`: one contribution of 6e-26 (array-wide 1.4e-22, per entry
    1e-3).
- UDL `vz × (1 + eps())`, 62 leaves:
  - 36 `Q` and 11 `Pf` leaves: fixed-end forces whose zero-by-geometry entries hold
    round-off (~1e-28 against loads of 1e4): array-wide ≤ 1.5e-16, per entry up to Inf
    (reference entry exactly 0).
  - 11 `forces` leaves: array-wide ≤ 1.2e-13, per entry up to 85 (noise-level entries).
  - 3 `ulocal` displacement-sample leaves (element 17): array-wide 9e-17, per entry
    1.9e-12.
  - `sensitivity/frame_tangent`: array-wide 4.1e-15, per entry 1.8e-12.

The rules for cancelling results do absorb what they target: under the 1-ulp
mutations `nonframe`, `axial_force`, the sampled internal forces and the rotated
`degenerate` modal pair are all within their rules (the table's within counts:
GJ/L 20 normwise, 1 drift, 6 axial, 1 subspace; UDL 210 normwise, 3 drift, 23 axial).

## Leaf counts

Per block in `LEAF_COUNTS`; 10233 leaves in all (10078 arrays plus 155 flag leaves):
10224 at c914b3f plus the `degenerate` block (9). The determinism numbers in
"Determinism" were measured at c5281aa (10182 leaves), before the `interior_split_*`
records were added; the mutation table above at 10233.
