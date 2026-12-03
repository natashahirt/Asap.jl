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

No snapshot file is committed: `Serialization` output is not stable across Julia
versions, so the reference is regenerated from `BASE_REF` on every run.

## Run

    SNAP_ENV=<env with Asap, Unitful, ForwardDiff, Meshes> snapshot/run.sh [ref] [--rtol=1e-12]

`run.sh` copies `SNAP_ENV` twice, `Pkg.develop`s Asap from each tree (offline, all
other versions preserved), runs both snapshots at `SNAP_THREADS` (default 4), and
exits with `compare.jl`'s status. `KEEP=1` keeps the temporary directory. "Head" is
the working tree, uncommitted edits included.

By hand:

    julia -t 4 --project=<env> snapshot/snapshot.jl out.jls
    julia snapshot/compare.jl ref.jls new.jls [--rtol=1e-12]

## Reading the output

Each difference is one line:

    MISMATCH portal/static/u  size (72,)  entries 3  max|Δ| = 4.3e-19  max|Δ|/max|x| = 2.2e-16  within rtol
    MISSING in new: shell/static/nodes/4/reaction

`entries` counts the differing entries; the ratio is relative to the largest |entry|
of the reference array. With `--rtol`, each numeric mismatch is tagged `within rtol`
or `BEYOND rtol`; it is still a mismatch and the exit status is still 1, because a
within-tolerance change must be explained (which operation was reordered). The last
line counts leaves checked, mismatches, missing keys and (with `--rtol`) how many
mismatches are within tolerance. A signed zero shows as max|Δ| = 0.

## Coverage

Top-level keys (array counts in the table below and in `snapshot.jl`'s output):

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

### Not covered, and why

- Modal with `MASS_CONSISTENT_NO_ROTATION` / `MASS_LUMPED_NO_ROTATION` on a model with
  free rotational DOFs: Asap's dense generalized eigensolve needs M positive definite
  and throws `PosDefException`. These entries hold the string `"skipped: M singular"`;
  their mass matrices are still recorded, and `portal/norot` runs all four types.
- `load_envelopes`: calls `forces`, which Asap does not define (UndefVarError).
- `ShellInternalForces` for `CompositeShellTri3` (and so `geometric_stiffness(::CompositeShellTri3, model)`):
  reads `laminate.A`, `.B`, `.D`, `.h`, `.E_eq`, `.ν_eq`, which `Laminate` does not have.
- `membrane_forces(::ShellTri3, u)`: no such method (only for CompositeShellTri3).
- The unit vocabulary (`Units/units.jl`): A-7 moves it out of Asap; not an analysis.

## Determinism (measured at c914b3f, Julia 1.12.4, Meshes 0.60)

- Two separate processes at `-t 4`: identical (8896 leaves, 0 mismatches).
- `-t 1` against `-t 4`: identical. Asap's threaded loops (element processing and
  stiffness assembly) do not change bits here, so the thread count is not pinned;
  `run.sh` still uses the same count (`SNAP_THREADS`, default 4) on both sides.

## Can it fail?

A 1-ulp change (`× (1 + eps())`) planted in the Bernoulli torsion term `G J / L` and,
separately, in the UDL fixed-end shear `vz` was caught each time (348 and 437
mismatched leaves). Note for `--rtol` judgements: 9 and 4 of those leaves were
already beyond 1e-12 relative from a single ulp, because some results amplify
round-off: `DriftParticipation.nonframe` (δ − Σc, pure cancellation, |x| ~ 1e-16),
modal results of near-degenerate modes, and `axial_force` of a member with
near-cancelling end forces. A within-rtol argument does not apply to those arrays.

## Array counts at c914b3f

| key | arrays | | key | arrays |
|---|---|---|---|---|
| frame | 1569 | | rigidlink | 246 |
| portal | 742 | | diaphragm | 183 |
| springs | 261 | | meshing | 176 |
| truss | 137 | | floor | 61 |
| shell | 1836 | | sensitivity | 6 (tangent/adjoint matrices) |
| composite | 141 | | tributary | 2432 |
| mixed | 730 | | trib | 224 |
| **total** | **8744** (plus 152 flag leaves) | | | |
