# Bitwise snapshot harness (A-7 step 0)

Every A-7 step (plain-SI Float64 core, `docs/plan_phase0_finish.md` §2.3) must leave
Asap's results identical to the base: `isequal` on every array (so +0.0 ≠ -0.0, NaN
= NaN), or within 1e-12 relative with the reordered operation named in the commit.

## Files

- `snapshot.jl` builds a fixed set of models from Unitful inputs, runs every public
  analysis, and serialises a nested `Dict` of plain arrays (Float64 in SI; Int for
  DOF numbers and sparse patterns; a few Bool/Symbol/String flags). Results pass
  through one helper, `_si` (`ustrip(upreferred(x))` for a Quantity, `Float64(x)`
  otherwise), and are copied into `Vector{Float64}`/`Matrix{Float64}`, so the script
  never depends on a field's type and runs unchanged before and after A-7.
- `compare.jl` compares two snapshots leaf by leaf.
- `run.sh` snapshots the base ref and the working tree with the same `snapshot.jl`
  and compares them.
- `BASE_REF` is the reference commit (c914b3f, `integration/phase0` before A-7).
- `LEAF_COUNTS` is the exact number of leaves expected in each top-level block;
  `compare.jl` requires it on both sides and names the block that differs (a dropped
  block, however small, fails). Regenerate it only when coverage changes on purpose.
- `MIN_LEAVES` is the overall floor (10190). At c914b3f a snapshot has 10224 leaves
  (10070 arrays, 154 flags); the margin of 34 is smaller than every block except
  `sensitivity`, which `LEAF_COUNTS` covers.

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

    MISMATCH portal/static/u  size (72,)  entries 3  max|Δ| = 4.3e-19  max|Δ|/max|x| = 2.2e-16  max|Δᵢ|/|xᵢ| = 3.1e-16  within rtol
    MISSING in new: shell/static/nodes/4/reaction

`entries` counts the differing entries, and every Δ is taken over those entries only
(a NaN or Inf on one side counts as Δ = Inf; NaN on both sides is equal). Two
relative measures are printed: `max|Δ|/max|x|`, against the largest finite |entry|
of the reference array, and `max|Δᵢ|/|xᵢ|`, entry by entry (Inf where the reference
entry is 0). The array-wide one mixes units inside one array (N with N·m,
translations with rotations), so with `--rtol` a mismatch is tagged `within rtol`
only when both are ≤ rtol, else `BEYOND rtol`. It is still a mismatch and the exit
status is still 1: a within-tolerance change must be explained (which operation was
reordered). The first line gives both leaf counts and the floor; the last counts
leaves checked, mismatches, missing keys and (with `--rtol`) how many are within
tolerance. A signed zero shows as max|Δ| = 0.

### False alarms to expect

- `_signfix` picks the first largest-|entry| of each eigenvector. If two entries tie
  in magnitude with opposite signs and a change moves the tie by one ulp, the whole
  column flips sign: a mismatch of about 2 max|x| that is not a real change.
- Degenerate or near-degenerate modes (modal or buckling) are not unique: any
  rounding change can rotate the basis of the eigenspace or swap their order. Check
  the eigenvalues first; if they agree, a mode-shape mismatch on a repeated
  eigenvalue is not evidence of a defect.
- Cancellation-type results amplify round-off (see "Can it fail?"):
  `DriftParticipation.nonframe`, `axial_force` of near-balanced members.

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

Planted mutations, each compared with `--rtol=1e-12` against the clean snapshot and
then reverted:

| mutation | mismatched leaves | BEYOND 1e-12 |
|---|---|---|
| `G J / L × (1 + eps())` (Bernoulli torsion) | 374 | 42 |
| UDL fixed-end shear `vz × (1 + eps())` | 467 | 107 |
| `G J / L × (1 + 1e-8)` | 1594 | 1453 |

The 1e-8 case shows why both relative measures are needed: an element K changed by
1e-8 in its GJ/L entries has max|Δ|/max|x| ≈ 9.6e-13 (the array is dominated by
EA/L) but max|Δᵢ|/|xᵢ| = 1e-8, so it is BEYOND. Some results amplify a single ulp
past 1e-12 by either measure: `DriftParticipation.nonframe` (δ − Σc, cancellation,
|x| ~ 1e-16), modal results of near-degenerate modes, `axial_force` of members with
near-cancelling end forces, and internal-force samples near a zero crossing (per-entry
ratio up to 4 from one ulp). A within-rtol argument does not apply to those arrays.

## Leaf counts at c914b3f

Per block in `LEAF_COUNTS`; 10224 leaves in all (10070 arrays plus 154 flag leaves).
The mutation and determinism numbers above were measured at c5281aa (10182 leaves),
before the `interior_split_*` records were added.
