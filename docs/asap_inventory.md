> 6 Dec 2026: a read-only inventory at Asap 6901646, copied unchanged below. The deletion piece `del/no-caller` deleted four class C groups (parametric frame landing, stiff-shell `Diaphragm`, `solve!(model, :sym)` dispatch, envelopes) and kept two whose callers it found (truss types: `StructuralVisualization` draws `Asap.TrussElement`; shell `K_G`: `scripts/runners/wall_inplane_pdelta_probe.jl` runs `solve_pdelta!` on a shell model).

> 8 Dec 2026 (register A-50, `lean/truss`): the truss groups are deleted (user decision): `TrussSection`, `TrussNode`, `TrussElement`, truss mass, `TrussModel`, truss `K_G`/buckling, every `::Truss*` method in shared files, and the then one-member `AbstractNode` and `AbstractCrossSection`. The legacy drawing fallback went in the same piece. Pin-jointed bars are frame `Element`s with both ends released.

> 17 Dec 2026 (proposal 0062, branch `review/0062-stability-functions`): frame `K_G` is the exact increment ΔK(N) of the stability-function element (`Nonlinear/stability_functions.jl`, new; the cubic K_G is a test oracle only); exact member-load terms Q(N) and the in-span field (`Nonlinear/member_loads.jl`, new); buckling solves the nonlinear eigenproblem K(λ)φ = 0 by Wittrick–Williams counts with a dense n-root path and a sparse first-root path (`buckling.jl`, rewritten frame part); new `pdelta_demand_tangent`/`_adjoint` (`pdelta_sensitivity.jl`); `buckling_tangent` differentiates the exact roots, member roots included (`eigen_sensitivity.jl`). Lines below predate it.

# Asap inventory: what the engine needs against what the code holds

Read-only inventory, 6 Dec 2026. Asap at `integration/phase0` 6901646 (`src/` 118 files,
28,150 lines by `wc -l`; `ext/` 3 files, 339 lines). menegroth `main` (legacy on `main` is
pinned to an older Asap, so legacy greps show which names legacy calls, not which ones it
calls on the Phase 0 branch). No file in any repository was changed; no test was run.

**How lines are counted.** Every group below gives three numbers: total lines (as `wc -l`,
plus one where a file lacks a final newline), **non-blank non-comment** lines (docstrings
included), and code-only lines (docstrings also removed). `#=…=#` blocks count as
comments. Files are split into groups by line range where one file holds two capabilities;
a coverage check confirmed that every line of `src/` and `ext/` falls in exactly one group
(script and data: `$S/groups.py`, `$S/groups.json`, `$S/counts.tsv`).

**Legacy grep.** StructuralSizer, StructuralSynthesizer, StructuralStudies,
StructuralVisualization, StructuralPlots, `scripts/`, `generate/` (all `*.jl`, comment
lines removed; `external/` skipped). StructuralSizer does `using Asap`
(`StructuralSizer/src/StructuralSizer.jl:27`), so unqualified names count as calls.
Per-export counts: `$S/export_legacy_hits.tsv`. Engine code: `MenegrothRoot` has no Asap
dependency and `analysis/MenegrothAnalysis/src` is an empty module (`using MenegrothRoot;
using Asap`), so **no engine code calls Asap today**; class A below rests on the documents.

---

## 1. What the engine needs from Asap

Status: **definite** = named in framework.md or the implementation plan (or an approved
proposal the framework folds in); **likely** = implied by a planned system;
**speculative** = not implied by anything planned through M3.

| # | Need | When | Status | Source | Asap today |
|---|---|---|---|---|---|
| N1 | One factor, multi-RHS solve `U = K⁻¹F` over a load basis; refactor with symbolic reuse; no hidden state; batchable | X1 (M1), every L2/L3 solve | definite | framework §16.2 (case count, l.1138); 0010 §3 points 1, 4; 0008 D68; plan 1.0, 2.0; register A-8, A-9 | **has** (A-8 1a–1d: `StiffnessFactor`, `factor_stiffness`, `refactor!`, `load_matrix`, `solve(f,F)`, `full_displacements`, `linear_solve.jl`). Concurrency test (A-8 piece 5) not yet |
| N2 | Recovery as `D = R·U + C`: member forces incl. torsion and member-load terms, member-end forces on eccentric members, deflections, reactions, spring forces, shell centroid resultants, in caller row order; tangents `dD = R·dU + dR·U + dC` | X1, M2 demands | definite | 0010 §3 points 2–3 and amendment (user, 4 Dec); `docs/solve_plan.md` §2.4, §2.6; plan 1.0 ("recovery only where needed") | **lacks** (A-8 pieces 2–4 not started: no `recovery_map`/`RecoveryMap` in `src/`). Kernels exist in four, four and three copies (§4). dR/dC: no row |
| N3 | Per-cell unit loads for influence patterns | X1, M2 | definite | 0002 D27 (l.39); 0012 D84/D87, l.5; register A-17 | **lacks** (A-17 open) |
| N4 | L2 floor model: one shell model per floor; shell element correct (no spurious mode, shear recovery consistent) | M2 (BT1) | definite | 0002 §1.3 (P1, l.95–121); framework §16.2 l.1123; plan 2.5; register A-44, A-45 | **partial**: `ShellTri3` (`shell.jl`) has the A-41(c) seventh zero-energy mode; shear recovery off equilibrium (`shell_forces/recovery.jl:100-104, 148-153`, A-45) |
| N5 | Shared floor mesh per column layout: union of candidate beam lines, column nodes, opening boundaries; **mesh quality report, hard failures past thresholds, collapse that reports and refuses on constrained lines, check that constrained lines/column nodes are in the mesh** | M2 | definite | 0002 D17, D25 (§1.3a l.129–169); framework §16.3 l.1212; plan 2.0, 2.5 | **partial**: constrained Delaunay mesher with `ShellPatch`, constrained lines, holes (`mesh_constraints.jl`, `mesh_refinement.jl`, `shell_builders.jl`); `collapse_degenerate_shells!` silent (`degenerate_shells.jl:96`); **no quality report, no thresholds** |
| N6 | Rigid links: rigid column footprints in the floor mesh; rigid stubs at beam seats | M2; M3 | definite | 0002 D34 item 3 (l.579-581); plan 2.0; 0004 §7 (l.268) | **has** (`RigidLink`, G inside the factor, `rigidlink.jl:1-226`; A-40 reactions fixed) |
| N7 | Grounded rotational springs at column-head nodes (4EI/L), stiffness change reusing the symbolic factor | M2 (2.5a) | definite | plan §1 (l.47-55), 2.0, 2.5a; framework §16.2 l.1133 | **has** (`spring.jl`, spring record checked by the factor, `linear_solve.jl` `_spring_record_mismatch`) |
| N8 | Soil springs: closed-form footing springs; Winkler springs under mats; mats condensed with bending DOFs | M2 footings (gravity, BT2) / M4 mats | footing springs likely (M2–M4); mats speculative before M4 | 0006 D59 (l.34), D63 (l.70-77); plan BT2, BT7 | point springs **has**; area (Winkler) springs and bending-DOF mat condensation **lacks** |
| N9 | Floor (diaphragm) condensation `S(1)`, exact scaling `αS(1)`, fingerprint cache, refusal of `B ≠ 0`; `condense_floor_load`; `recover_floor_displacements`; tangent | M2 gate, M3 | definite | 0002 D26 §1.4b; framework §16.2 l.1123, l.1128; plan 2.0 ("`condense_floor` and its tangent at B0 and nova e6c6"); 0007 l.184; 0002 D35 | **has** (`floor_condensation.jl`, `condense_floor_tangent` in `sensitivity.jl`); size budgets per plan 2.0 not yet measured |
| N10 | Planar condensation of wall panels (vertical planes, any retained set), membrane only, `S(t) = (t/t₀)S(t₀)` | M3 | definite | 0004 D42 §2.1 (l.89-106); plan §6 M3 gate | **partial / unclear**: `_floor_plane` fits any plane by PCA and `condense_floor` takes any retained node list (`floor_condensation.jl:253-297, 463`); tilted floors are tested, a vertical panel is not |
| N11 | Membrane forces per shell element `N = A·B_m·u` | M3 | definite | 0002 D35 (l.611-618); 0004 §2.1, §7 | **lacks for `ShellTri3`**: `membrane_forces` exists only for `CompositeShellTri3` (`composite.jl:275`); A-20 |
| N12 | Region-sized L3 model from small matrices: floors `αS(1)`, panels, braced bays `Σ(Aᵢ/A₀)Sᵢ`, footing springs; rigid diaphragm 3 DOF per storey/region | M3 | definite | framework §5.1, §16.2 l.1128; 0004 D43 (l.110-116); 0008 D69 | **partial**: rigid-link master/slave condensation (`RigidLinkCondensation`, `build_condensation`, `solve_condensed`, `rigidlink.jl:227-418`, register L-7, "re-check at M3"); no braced-bay matrix builder; no superelement assembly of condensed blocks |
| N13 | P-Δ on the assembled/condensed model with `K_G` (frames), converged tangent | M3 | definite | framework §5.1 ("Nonlinearity between rounds"), §16.2 l.1128; 0004 D43; 0007 §1 item 7 | **has on Asap model types** (`pdelta.jl:86`, `pdelta_tangent`); `K_G` in condensed space only through the legacy L-7 path |
| N14 | Modal analysis with mass; floor mass matrix "from day one"; storey-sized modes with mass condensed onto retained nodes (Guyan) | M2 hook, M3 | definite | 0002 §1.4 vibration hook (l.187); 0007 §1 item 1 (l.47-51); framework §16.2 l.1128 | **has on model types** (`modal.jl`, `mass.jl`; A-16, A-21 done); **lacks** mass condensation onto retained nodes |
| N15 | Buckling eigen + tangent (frames) | M3 | definite | plan §6 M3 gate ("derivatives (modes, P-Δ, buckling)") | **has** (`buckling.jl:1-226`, `buckling_tangent`) |
| N16 | Implicit derivatives: displacement tangent and adjoint; floor-condensation tangent; tangents of modes/P-Δ/buckling; loads that depend on geometry (A-3); recovery tangents dR, dC | M2 (floor), M3 | definite | 0009 D72–D75; framework §16.2 l.1113; plan 2.0 ("derivatives of every load M2 uses (A-3)"), 2.5a test (5); 0010 §3 point 3 + amendment | **partial**: tangent/adjoint, `condense_floor_tangent`, A-14 tangents **has**; A-3 (geometry-dependent loads throw) **lacks**; dR/dC **lacks** (recovery kernels Float64-only, `force_analysis/types.jl:33-39`) |
| N17 | Equilibrium check available at run time | before M1 | definite | register A-11 | **has** (`check_equilibrium`, `equilibrium.jl:350`, merged d6a7ff2) |
| N18 | Mechanism detection naming DOFs; one error convention; thread determinism | before M1 | definite | register A-10, A-13, A-12 | **lacks** (open) |
| N19 | Load types: nodal force/moment; uniform pressure on shells; self-weight as a design-dependent linear term; line/point loads on frames | M2; M2b | definite | framework §5 (`Fₖ = Fₖ⁰ + Bₖ w(x)`); 0002 D19; 0017 D116 (density ⇒ ρg); 0001 §3 | **has** (`loads.jl`, `fixed_end_forces.jl`). Which Asap type carries self-weight is **unclear** (`SelfWeight` freezes ρ·t·g at construction, `loads.jl:412-438`; A-22, A-41(a)) |
| N20 | Frame elements with releases and eccentricity (web-only beams on shell nodes; frame-only grillage) | M2b, M3 | definite | 0002 §1.3 bullet 2; 0001 §3 step 4; plan 2b.0 | **has** (`K.jl`, `R.jl`, A-41(d) and A-46 fixed) |
| N21 | Tributary strip loads onto beams (straight skeleton / one-way), beam-distributed area loads in a basis | M2b | likely | 0001 §3 steps 1, 3 (l.123, 147); `solve_plan.md` Q12 / piece 3b | **has** (`Tributary/`, `Loads/shell_loads/`); a basis takes `strip_split` loads (A-47 3b-2) |
| N22 | Orthotropic/laminated shells (A, B, D, transverse shear, angle) | hook only; no M1–M3 system | likely | 0002 D14 §1.4 (l.185); framework §16.2 l.1133 | **partial**: `CompositeShellTri3`, `layup.jl`; result paths broken (A-20) |
| N23 | Line releases along shell nodes (line joints) | later (D14) | likely | 0002 §1.4 (l.186); register Q-e | **unclear** (`RigidLink` carries a release tuple; whether it serves as the tie of 0002 l.186 is register Q-e) |
| N24 | Active sets (tension-only braces, lift-off): refactor with members dropped | M3 exit (X2) | likely | 0005 D52, §8 (l.183: "no new element types"); 0006 D65 | **has** (refactor/new factor; nothing new) |
| N25 | Truss elements, shell buckling/shell `K_G`, stiff-shell diaphragms, parametric frame landing, symbolic analysis dispatch | — | speculative | 0005 l.183 (trusses are frames with releases); 0002 §1.4b (rigid diaphragm = in-plane constraint); A-14 note (shells stay out of buckling/P-Δ derivatives) | present but unneeded (§2, class C) |

---

## 2. What Asap contains, grouped by capability, and 3. classification

Classes: **A** engine needs it (need id); **A?** needed only by a *likely* need; **B** only
legacy or the viewer calls it (evidence); **C** no caller outside Asap's own
tests/snapshot/benchmark; **D** unclear (what settles it).

Lines: total / non-blank non-comment / code only.

### Top level and threading

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| Module, exports, SI guard; per-thread pools | `Asap.jl`, `threading.jl` | 383 / 290 / 266 | A | infrastructure. Note: the `threadid()` scratch pools (`K.jl:53`, `shell.jl:908`, `shell_forces/types.jl:55`, `dof_indexing.jl:3`) are what A-9 S3 says the pure path must not use |

### Materials, Sections, Nodes

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| Isotropic material | `Materials/material.jl` | 74 / 61 / 17 | A | N19, N20 |
| Ply/laminate ABD | `Materials/layup.jl` | 267 / 195 / 112 | A? | N22 (hook). 0 legacy hits for `Ply`, `Laminate`, `laminate_*` |
| Frame `Section`, `ShellMaterial` | `section.jl:1-85` | 85 / 79 / 20 | A | N20 |
| `TrussSection` | `section.jl:86-94` | 9 / 7 / 7 | C | N25; 0 legacy hits |
| AsapSections polygon section analysis (`CompoundSection`, `depth_from_area`, Sutherland–Hodgman) | `Sections/AsapSections/*` (5 files) | 977 / 699 / 564 | B | legacy PixelFrame only: `StructuralSizer/src/members/sections/concrete/pixelframe_geometry.jl` (17 hits), `members/codes/pixelframe/flexure.jl` (10), `deflection.jl` (12), `test/pixelframe/test_pixelframe_checker.jl:17`. No engine document names it; section capacity is clause-library work, not FE |
| `Node` + helpers | `nodes.jl:1-75`, `Nodes/utilities.jl` (Node parts) | 127 / 114 / 37 | A | N1 |
| `TrussNode` + helpers | `nodes.jl:76-117`, `Nodes/utilities.jl:10-16, 41-47, 67-69` | 59 / 52 / 46 | C | N25; legacy only as a type in `vis_building_structure.jl:33` (viewer dispatch on `TrussElement`) |

### Elements

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| `Element`, releases (`FixedFixed`…`Joist`), `RigidLink` type | `elements.jl:1-123, 190-204` | 138 / 115 / 66 | A | N20, N6. (`Joist` = pin-pin with torsion, `K.jl:361, 394`; legacy `load_routing.jl:363`) |
| `TrussElement` | `elements.jl:124-189` | 66 / 60 / 31 | C | N25 |
| `ParametricFrameElement` | `parametricelements.jl` | 73 / 48 / 33 | C | legacy has one mention, a docstring (`StructuralSynthesizer/src/analyze/framing/materialize.jl:243`: "no `ParametricFrameElement` bridge is created here"); only `test/integration_and_api/test_parametric_processing.jl`, `snapshot/snapshot.jl` |
| Frame K, eccentricity, releases, rotation | `K.jl`, `R.jl` | 604 / 452 / 217 | A | N20. One kernel (`_frame_local_K!` + `_frame_K_to_global!`) behind `global_K!`, `global_K`, `_frame_K_global` (`K.jl:435-506`); the 1e-4 `R(…)` path was removed (`R.jl:1-9`), so **A-4 is done in code** |
| Rigid-link reduction G | `rigidlink.jl:1-226` | 226 / 141 / 85 | A | N6 |
| Rigid-link condensation (`RigidLinkCondensation`, `build_condensation`, `solve_condensed`) | `rigidlink.jl:227-418` | 192 / 170 / 121 | D | B today: `ordinary_wall_stage.jl:1018-1021`, `interactive_checks.jl`, `dual_frame_checks.jl`, `story_pdelta.jl` (register L-7). Settles at the M3 gate: 0004 D43 asks for a 3-DOF-per-storey rigid-diaphragm model with `K_G` in condensed space and names this path |
| Grounded springs | `spring.jl` | 112 / 81 / 27 | A | N7, N8 |
| Frame geometry utilities (`length!`, `lcs!`, `_lcs_unit`, `endpoints`, `axial_force`…) | `Elements/utilities.jl:1-144, 182-224` | 187 / 162 / 87 | A | N20 |
| `orient_up_eccentricity` | `Elements/utilities.jl:145-181` | 37 / 35 / 11 | B | `model_sync.jl`, `model_builder.jl`, `load_routing.jl`, `story_shell.jl`, `test/members/test_up_eccentricity.jl:47` |
| `ShellTri3` element | `shell.jl:1-853` | 853 / 676 / 438 | A | N4 (to be replaced by MITC3+, A-44) |
| `ShellTri3` `bending_moments`/`bending_moments!` kernels | `shell.jl:854-962` | 109 / 77 / 65 | A (duplicate) | 2 of the 3 shell-resultant copies (`solve_plan.md` §1); legacy `fea/load_cases.jl:82`, `mat_winkler/design.jl:29` |
| `CompositeShellTri3` | `composite.jl` | 407 / 291 / 198 | A? | N22 (hook). 0 legacy hits; result paths broken (A-20) |
| Floor condensation | `floor_condensation.jl` | 774 / 626 / 429 | A | N9, N10. 0 legacy hits (engine-only capability) |
| Shell meshing core | `meshing.jl`, `meshing/{delaunay_mesh, structured_mesh, mesh_types, mesh_constraints, shell_builders, mesh_adapters, mesh_refinement}.jl` | 2156 / 1695 / 1260 | A | N5. Legacy flat-plate FEA `fea/model.jl` (12 `ShellPatch` hits), `flat_plate_shells.jl`, mat Winkler |
| Degenerate-shell collapse | `meshing/degenerate_shells.jl` | 126 / 116 / 90 | A | N5 (D25 asks that it report and refuse on constrained lines; today silent). Legacy `story_shell.jl` |
| Stiff-shell `Diaphragm`, `DiaphragmSection`, `RigidDiaphragm` | `meshing/diaphragm.jl` | 213 / 175 / 80 | C | 0 legacy calls (hits are prose); only `test/elements/shell/test_diaphragm.jl`. The engine's rigid diaphragm is the in-plane constraint (0002 §1.4b) |
| `VaultShell`, `get_vault_mesh_data` | `meshing/vault_mesh.jl` | 439 / 344 / 268 | B | viewer only: `StructuralSynthesizer/src/api/visualization/slabs.jl:102`, `analyze/asap/asap/visualization_model.jl:354` |

### Dynamics

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| Frame and shell mass (consistent, lumped, no-rotation for frames) | `mass.jl:1-330, 389-640` | 582 / 448 / 294 | A | N14. 0 legacy hits |
| Truss mass | `mass.jl:331-388` | 58 / 43 / 35 | C | N25 |
| Modal analysis | `modal.jl` | 430 / 322 / 195 | A | N14. 0 legacy hits (legacy `approximate_natural_frequency` is its own). Eight entry routes for one job (§4) |

### Loads

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| Load types | `loads.jl`, `Loads/utilities.jl` | 446 / 373 / 205 | A | N19 (node, line, point, gravity, area-to-nodes). `SelfWeight` (`loads.jl:412-438`) is D within it (N19); `TributaryLoad` and beam `AreaLoad` serve N21 |
| Fixed-end forces | `fixed_end_forces.jl` | 497 / 346 / 240 | A | N2 (C term), N19 |
| `AreaLoad` → beam tributary split | `Loads/shell_loads/*` (7 files) | 895 / 736 / 588 | A? | N21 (M2b). B today: `load_routing.jl` (49 `TributaryLoad` hits), `demands.jl`, `flat_plate_shells.jl` (11 `AreaLoad`) |

### Tributary

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| Edge tributaries (straight skeleton incl. holes, equal weights only since A-47; one-way, DCEL, polygon utils) | `_tributary.jl`, `utils.jl`, `polygon_utils.jl`, `dcel.jl`, `isotropic.jl`, `isotropic/*` (6), `one_way.jl` | 3912 / 3119 / 2527 | A? | N21 (0001 §3 strip method). B today: `StructuralSizer/src/slabs/utils/strips.jl`, `flat_plate/analysis/fea/strips.jl`, `members/codes/aci/beams/t_flexure.jl` (66 hits, 25 files) |
| Span classification (`SpanInfo`, `governing_spans`, …) | `spans.jl` | 430 / 366 / 246 | B | `StructuralSizer.jl:741` (`using Asap: … SpanInfo`), `analyze/slabs/slabs/initialize.jl`, `building_types/cells.jl` (109 hits, 60 files). The engine computes spans from its own geometry (0017 `cell_span`) |
| Geodesic Voronoi vertex tributaries | `voronoi.jl` | 1196 / 1113 / 743 | B (effectively C) | only a re-export (`StructuralSizer.jl:743, 750`) and one viewer call that fails (`vis_tributaries.jl:480`, register A-6, closed "not pursued"). No engine document names Voronoi |

### Model

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| `AbstractModel`, `StiffnessFactor` struct, mixed `Model` | `model.jl`, `model_common.jl`, `mixed_model.jl` | 368 / 292 / 215 | A | N1 (L2 = shells + frames + springs + links) |
| `FrameModel`, `ShellModel` | `frame_model.jl`, `shell_model.jl` | 143 / 127 / 112 | D | special cases of `Model`; legacy builds them (`FrameModel` 14 hits). Settle: whether MenegrothAnalysis uses anything but `Model` (frame-only grillage, 0001 §3 step 4, can be a `Model` without shells) |
| `TrussModel` | `truss_model.jl` | 62 / 54 / 49 | C | N25; 0 legacy hits |
| Preprocessing (DOFs, element processing, S assembly, scatter map, springs, load assembly) | `preprocessing.jl`, `preprocessing/{dof_indexing, element_processing, load_assembly, scatter_map, spring_assembly, stiffness_assembly}.jl` | 1018 / 862 / 593 | A | N1, N19 |
| `create_F` | `load_vector_creation.jl` | 59 / 46 / 31 | B | `foundations/demands.jl:80`, `test_foundation_service_reactions.jl:40`; scheduled for deletion in A-8 piece 3 |
| Reaction kernel `_restrained_rows!`; element end forces (read by `K_G`) | `postprocessing.jl:1-54, 162-225` | 118 / 98 / 47 | A | N2, N13 |
| Writer `reactions!`, `reactions` (L-8), `post_process_nodes!`, `post_process!` | `postprocessing.jl:55-161, 226-242` | 124 / 106 / 82 | B | legacy reads results off nodes (L-3/L-4/L-8; `reactions!` 5 qualified hits, `post_process!` 6) |
| Parametric topology (`normalize_parametric_topology!`) | `parametricprocessing.jl` | 353 / 315 / 291 | C | only `ParametricFrameElement` feeds it; called from `processing_pipeline.jl:14, 59`. Keep `_frame_elements` (`:28-29`), used throughout |
| `with_releases` | `release_copy.jl` | 89 / 80 / 53 | B | `pinned_joists.jl:63` |
| Model utilities (`planarize!`, `connectivity`, `node_positions`, `volume`, `copy`) | `Model/utilities.jl` | 165 / 135 / 107 | D | names are generic, so legacy greps are noisy (`connectivity` 9 hits, `volume` 197); settle by a qualified-call check after legacy moves to the Phase 0 pin |
| Equilibrium check | `equilibrium.jl` | 378 / 328 / 227 | A | N17 |
| `StiffnessFactor` and pure solve | `analysis.jl`, `analysis/linear_solve.jl` | 705 / 637 / 454 | A | N1 |
| Writer `solve!`, legacy adapters | `analysis/legacy_writer.jl` | 372 / 314 / 178 | B | L-3/L-4: `solve!(` 188 lines/95 files, `Asap.solve(` 53/29 (`solve_plan.md` §5.3) |
| Drift participation, `linear_response` | `analysis/drift_participation.jl` | 235 / 165 / 78 | B | `optimize/drift_governor.jl:202, 242`, `size_struts.jl:328`, `selfweight_coupling.jl:263`. Not named by the engine (storey drift is the engine's, A-15) |
| `solve!(model, :sym)`, `available_analyses`, `supports_analysis`, `_solve_*` wrappers | `analysis/dispatch.jl`, `analysis/capabilities.jl`, `model_updates.jl:1-14` | 186 / 147 / 71 | C | a second way to start each analysis; no legacy call of `solve!(…, :modal/:buckling/:pdelta)` |
| `update!` (values/loads/geometry), `process!` pipeline, S value scatter | `model_updates.jl:15-180`, `processing_pipeline.jl`, `stiffness_scatter.jl` | 348 / 293 / 214 | A | N1, N7 (a resize is `update!` then `refactor!`) |
| `stale_frame_elements` | `model_updates.jl:181-200` | 20 / 18 / 12 | B | `member_iteration.jl:312, 1272`, `rib_variation.jl:72` |
| Analysis log | `analysis/analysis_log.jl` | 80 / 59 / 28 | D | B today (`sizing_probe.jl:21-30`, 7 runners count `:factor` events). Settle: whether the A-18 harness / MenegrothAnalysis counts factorizations through it |
| Implicit sensitivities (`ParameterSeed`, `displacement_tangent`, `displacement_adjoint`, `condense_floor_tangent`) | `analysis/sensitivity.jl` | 913 / 787 / 558 | A | N16. 0 legacy hits |
| Mode/buckling/P-Δ tangents (A-14) | `eigen_sensitivity.jl`, `pdelta_sensitivity.jl` | 597 / 501 / 336 | A | N16, N13–N15 |

### Nonlinear

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| Frame `K_G`, P-Δ, frame/mixed buckling, result types | `_nonlinear.jl`, `types.jl`, `pdelta.jl`, `geometric_stiffness.jl:1-297`, `buckling.jl:1-226, 374-387` | 904 / 607 / 333 | A | N13, N15. Legacy: `test_walls.jl:590` (frame buckling), `scripts/runners/wall_inplane_pdelta_probe.jl:69` |
| Shell `K_G`, shell buckling | `geometric_stiffness.jl:298-530`, `buckling.jl:280-373` | 327 / 256 / 124 | C | N25; legacy buckling call builds frames only (`test_walls.jl:578-590`); composite path broken (A-20) |
| Truss `K_G`, truss buckling | `geometric_stiffness.jl:531-574`, `buckling.jl:227-279` | 97 / 84 / 50 | C | N25 |

### Analysis (recovery)

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| Member-load closed forms, load contributions, `ElementProps`, `etype2DOF`, `release_end_rotations!` | `force_functions.jl`, `force_analysis.jl`, `force_analysis/{load_contributions, types}.jl`, `translations.jl` | 948 / 761 / 458 | A | N2 (C term). (`groupbyid`, `planarDOFs` in `translations.jl` have no caller: C, a few lines) |
| `ElementInternalForces` per element | `force_analysis/recovery.jl` | 132 / 102 / 76 | A (duplicate) | N2: the force-row source kernel (`solve_plan.md` §2.4); copies 1–2 of 4 |
| `get_elemental_loads` | `force_analysis/elemental_load_index.jl` | 106 / 98 / 63 | A | N2 until 3b; legacy 37 hits/29 files |
| Grouped / whole-model `ElementInternalForces` | `force_analysis/grouped_results.jl` | 172 / 137 / 111 | B | viewer: `vis_building_structure.jl:157` (`InternalForces(model, increment)`), and broken (A-33). Copy 3 of 4 |
| `load_envelopes`, `ForceEnvelopes`, `moments!`, `shears!` | `force_analysis/envelopes.jl` | 127 / 105 / 89 | C | `load_envelopes` calls an undefined `forces` (A-19); `moments!`/`shears!` have no caller anywhere |
| Member deflection kernels (`unodal`, `accumulatedisp!`, `ulocal`, `uglobal`) | `displacements.jl:1-300` | 300 / 222 / 163 | A | N2 (deflection rows) |
| `ElementDisplacements`, `displacements(model, inc)` | `displacements.jl:301-500` | 200 / 151 / 117 | B | viewer `vis_building_structure.jl:141`, `vis_design.jl:303`, `api/visualization/frame.jl:260`, `scene/build.jl:1397`. `ElementDisplacements(el, loads)` at `:325-345` is the deflection-row source kernel piece 2 keeps (replaced by `ElementDisplacements(el, model, loads)`, and `element_deflection_profile` takes the model, register A-718) |
| Deflection profiles, `frame_loads_by_element`, `element_max_deflections` | `displacements.jl:501-685` | 185 / 175 / 121 | B | `rib_deflection.jl`, `demands.jl`, `story_shell_service.jl:312`, `test_framing_levels.jl:205` |
| `ElementForceAndDisplacement` | `force_displacement.jl` | 139 / 105 / 86 | B | `demands.jl` (3), `solid_head_check.jl` (2), `test_member_group_demands.jl:103`; copy 4 of 4 (forces) and of 4 (deflections) |
| Shell resultants (`ShellInternalForces`, workspace) | `shell_forces.jl`, `shell_forces/{types, recovery}.jl` | 317 / 232 / 141 | A | N2 shell rows (A-8 piece 4, A-45) |
| Stress invariants, `show`, `InternalForces`/`Displacements` dispatch, `ShellDisplacements` | `shell_forces/{stress_invariants, display, result_dispatch, displacements}.jl` | 274 / 226 / 119 | B | viewer `api/visualization/stress.jl:6-10`, `scene/build.jl`; `ShellDisplacements`, `max_deflection` have 0 legacy hits (C inside B) |
| Shell point/region queries, integrated moments | `shell_queries.jl` | 465 / 374 / 213 | D | B today (`fea/precompute.jl`, `fea/load_cases.jl`, mat Winkler). The A-8 Q6 decision makes point values "caller-side weighted sums of centroid rows"; settle whether MenegrothAnalysis or Asap owns the point/region → triangle-weight query that the flat-plate strip and punching demands need (plan 2.5/2.7) |

### Extensions

| Group | Files | Lines | Class | Why |
|---|---|---|---|---|
| ForwardDiff | `ext/AsapForwardDiffExt.jl` | 20 / 15 / 9 | A | N16 |
| Meshes input adapters | `ext/AsapMeshesExt.jl` | 140 / 110 / 51 | B | legacy passes Meshes types (40 legacy files use Meshes); the engine passes plain coordinates |
| Unitful constructors | `ext/AsapUnitfulExt.jl` | 179 / 122 / 105 | B | register L-1 |

**Truss code in all.** The C groups above hold 351 truss-only lines; another ~250–300 lines
of `TrussModel`/`TrussElement` methods sit inside A files (`process!`, `create_S!`,
`populate_DOF_indices!`, `update!`, `reactions!`, `post_process_*`, `make_ids!`,
`Base.copy`, …; 15 `::TrussModel` methods in 11 files). Method-span estimate for all truss
code: about 600 lines.

---

## 4. Duplicates (several implementations of one job)

| Job | Copies | Where | Status |
|---|---|---|---|
| Sampled member forces | 4 | `force_analysis/recovery.jl:40`, `:89`; `grouped_results.jl:6` (inline `:46-70`); `force_displacement.jl:32` (`:45-103`) | A-8 piece 2 (open) |
| Member deflections | 4 | `displacements.jl:325` `ElementDisplacements`; `:253` `ulocal`; `:538-575` `element_deflection_profile`; `force_displacement.jl` | A-8 piece 2 |
| Shell resultants | 3 | `shell_forces/recovery.jl:67`; `shell.jl:859` `bending_moments`; `shell.jl:931` `bending_moments!` | A-8 piece 4 |
| Model types | 4 (`Model`, `FrameModel`, `ShellModel`, `TrussModel`) | 91 per-type `function` methods: 34 `::Model`, 21 `::FrameModel`, 21 `::ShellModel`, 15 `::TrussModel`, across `processing_pipeline`, `dof_indexing`, `element_processing`, `stiffness_assembly`, `load_assembly`, `postprocessing`, `model_updates`, `modal`, `buckling`, `geometric_stiffness`, … | no register row |
| Start a modal analysis | 8 routes | `modal_analysis` ×3 (`modal.jl:273, 281, 289`), `modal!` ×3 (`:384, 391, 398`), `modal` (`:427`), `solve!(model, :modal)` (`dispatch.jl:53` → `model_updates.jl:2`) | no row |
| Start buckling / P-Δ | `solve_buckling!` ×5 (`buckling.jl:167, 200, 227, 280, 341`) + `solve!(model, :buckling/:pdelta/:stability/:all)` | — | no row |
| Mass / `K_G` assembly | `assemble_mass_matrix` 9 methods (`modal.jl:59-135`); `assemble_geometric_stiffness` 5 (`geometric_stiffness.jl:226, 276, 460, 498, 557`) | — | no row |
| Point in polygon | 4 | `shell_queries.jl:88, 108`; `Tributary/utils.jl:524`; `mesh_refinement.jl:358` | no row |
| Polygon area | 3 | `AsapSections/GeneralFunctions.jl:26, 48` (`poly_area`); `Tributary/utils.jl:816` | no row |
| Plane fit | 2 | `shell_loads/boundary.jl:39` `_slab_plane`; `floor_condensation.jl:253` `_floor_plane` | A-29 (closed, not pursued) |
| 3-vector helpers | 2 pairs | `floor_condensation.jl:241-243` (`_cross3`, `_dot3`, `_unit3`) vs `shell.jl:266` `_ddot3`, `Elements/utilities.jl:55` `_normalize3` | A-8 1a note ("merge at the next named-result change") |
| Member-load map | 2 | `frame_loads_by_element` (`displacements.jl:612`) vs `get_elemental_loads` (`elemental_load_index.jl:52-94`) | A-29 (closed), A-8 3b |
| Rigid diaphragm | 3 ways | stiff shells (`meshing/diaphragm.jl`), rigid links (`rigidlink.jl:1-226`), master-DOF condensation (`rigidlink.jl:227-418`) | — |
| Static condensation | 2 | `RigidLinkCondensation` (`rigidlink.jl:227`) and `condense_floor` (`floor_condensation.jl:463`) | L-7 (re-check at M3) |
| Solve entry | pure `solve(f, F)` + writer `solve!` ×3 + adapters `solve` ×2 (`legacy_writer.jl:63-200`) | — | L-3 (by design until legacy goes) |
| Reactions | kernel `_restrained_rows!` + writer `reactions!` ×3 + `reactions` (L-8) (`postprocessing.jl:30-107`) | — | L-3, L-8 |
| Thread scratch | 4 `threadid()` pools | `K.jl:53`, `shell.jl:908`, `shell_forces/types.jl:55`, `dof_indexing.jl:3` | A-9 S3 (explicit scratch on the pure path) |

---

## 5. Gaps: needed and missing or partial

| Gap | Need | Milestone | In the register? |
|---|---|---|---|
| Recovery map `R`, `C` (rows, torsion, eccentric member ends, shell rows) | N2 | X1 | A-8 pieces 2–4 (open) |
| Recovery tangents dR, dC (kernels generic in `T`) | N2, N16 | M2 | **no row** (`solve_plan.md` §2.6 and piece 6 promise one) |
| Per-cell unit loads | N3 | X1 | A-17 (open) |
| X1 harness | N1–N3 | X1 | A-18 (open) |
| Shell element without the zero-energy mode; consistent shear recovery | N4 | before M2 | A-44, A-45 (open) |
| Mesh quality report, thresholds, reporting collapse, constrained-line/column-node check | N5 | M2 (before 2.5) | **no row** (0002 D25; framework §16.3 l.1212) |
| Load derivatives for geometry-dependent loads | N16 | M2 (plan 2.0) | A-3 (open) |
| Self-weight route for the L2 model (which load type carries `ρ g t`, and its derivative over mixed thickness) | N19 | M2 | A-22, A-41(a) (open); route itself unclear |
| Membrane forces per `ShellTri3` element | N11 | M3 | only as a breakage in A-20; **no need row** |
| Vertical-panel condensation verified (code looks general) | N10 | M3 | **no row** |
| Mass condensed onto retained nodes; modal/P-Δ on the region-sized condensed system | N12–N14 | M3 | **no row** (L-7 covers only the legacy rigid-link condensation) |
| Braced-bay matrices `Σ(Aᵢ/A₀)Sᵢ`; superelement assembly of condensed blocks | N12 | M3 | **no row** |
| Mechanism detection; error convention; thread determinism | N18 | before M1 | A-10, A-13, A-12 (open) |
| Line releases along shell nodes | N23 | later | Q-e |
| Winkler area springs; mat condensation with bending DOFs | N8 | M4 | no row (later milestone; not Phase 0) |

---

## 6. Summary

### 6.1 Lines per class and area

Total lines (non-blank non-comment in brackets). A = definite engine need; A? = likely
need only (M2b strip loads, orthotropic hook).

| Area | A | A? | B | C | D | Total |
|---|---|---|---|---|---|---|
| Top | 383 (290) | – | – | – | – | 383 (290) |
| Materials | 74 (61) | 267 (195) | – | – | – | 341 (256) |
| Sections | 85 (79) | – | 977 (699) | 9 (7) | – | 1071 (785) |
| Nodes | 127 (114) | – | – | 59 (52) | – | 186 (166) |
| Elements | 5285 (4141) | 407 (291) | 476 (379) | 352 (283) | 192 (170) | 6712 (5264) |
| Dynamics | 1012 (770) | – | – | 58 (43) | – | 1070 (813) |
| Loads | 943 (719) | 895 (736) | – | – | – | 1838 (1455) |
| Tributary | – | 3912 (3119) | 1626 (1479) | – | – | 5538 (4598) |
| Model | 4445 (3798) | – | 899 (729) | 601 (516) | 388 (321) | 6333 (5364) |
| Nonlinear | 904 (607) | – | – | 424 (340) | – | 1328 (947) |
| Analysis | 1803 (1415) | – | 970 (794) | 127 (105) | 465 (374) | 3365 (2688) |
| ext | 20 (15) | – | 319 (232) | – | – | 339 (247) |
| **All** | **15081 (12009)** | **5481 (4341)** | **5267 (4312)** | **1630 (1346)** | **1045 (865)** | **28504 (22873)** |

Shares of total lines: A 52.9%, A? 19.2%, B 18.5%, C 5.7%, D 3.7%.

### 6.2 Deletable now (class C): 1,630 lines (1,346 non-blank non-comment)

| Group | Lines |
|---|---|
| Parametric frame landing (`parametricelements.jl`, `parametricprocessing.jl` less `_frame_elements`; remove the two `normalize_parametric_topology!` calls in `processing_pipeline.jl:14, 59`) | 426 |
| Shell `K_G` + shell buckling | 327 |
| Stiff-shell `Diaphragm` builder | 213 |
| Symbolic dispatch `solve!(model, :sym)` + capabilities + `_solve_*` | 186 |
| Envelopes (`load_envelopes`, `ForceEnvelopes`, `moments!`, `shears!`; A-19) | 127 |
| Truss groups (`TrussSection`, `TrussNode`, `TrussElement`, truss mass, `TrussModel`, truss `K_G`/buckling) | 351 (≈600 with truss methods inside A files) |

### 6.3 Goes when legacy is deleted (class B): 5,267 lines (4,312)

Largest: Voronoi 1,196 (its one caller is already broken, A-6); AsapSections 977;
VaultShell 439; `spans.jl` 430; `legacy_writer.jl` 372 (L-3); Unitful + Meshes extensions
319 (L-1); deflection profiles + `ElementDisplacements`/`displacements` 385; shell stress
invariants/dispatch/display 274; drift participation 235; grouped `ElementInternalForces`
172; `ElementForceAndDisplacement` 139; writer reactions/post-process 124; `with_releases`
89; `create_F` 59; `orient_up_eccentricity` 37; `stale_frame_elements` 20.
If M2b does not take the strip method from Asap, the A? tributary and shell-load groups
(4,807 lines) join this list.

### 6.4 Duplication that could be merged

- Recovery kernels 4 + 4 + 3 → 1 + 1 + 1 (A-8 pieces 2 and 4): of the files involved,
  `grouped_results.jl` (172), `force_displacement.jl` (139), `shell.jl:854-962` (109) and
  the duplicate deflection paths in `displacements.jl:301-685` (385) are the removable
  copies, ≈805 lines, most of it class B.
- Four model types → one (`Model`), 91 per-type methods; plus modal 8 routes → 1,
  `solve_buckling!` 5 → 1, `assemble_mass_matrix` 9 and `assemble_geometric_stiffness` 5
  methods. Not measured in lines; no register row.
- Small geometry helpers: point-in-polygon ×4, polygon area ×4, plane fit ×2, 3-vector
  helpers ×2.
- Rigid diaphragm ×3 and static condensation ×2 (decide at the M3 gate with L-7).

### 6.5 Core things Asap must still get right for the engine (ranked)

1. **Recovery `D = R·U + C`** with every member-load term, torsion, eccentric member-end
   forces and shell centroid rows; exact against the full kernels. Register A-8 pieces
   2–4 (open). X1 and every M2 demand depend on it.
2. **Shell element**: MITC3+ without the seventh zero-energy mode, single-node-attached
   triangle refused, transverse-shear recovery consistent with the stiffness and in
   equilibrium. Register A-44, A-45 (open; before M2). A-41(c) background.
3. **One factor, many right-hand sides**: correct records (geometry, springs, sections,
   links), symbolic reuse, determinism across threads and BLAS settings. A-8 1a–1d done;
   A-12 (open), A-9 concurrency test (A-8 piece 5, open).
4. **Fail loudly**: mechanisms named by DOF, one error convention, finiteness in the
   factor ladder. Register A-10, A-13 (open); A-43(b)(c) cases. (12 Dec 2026: the ladder
   is gone, every factor is checked Cholesky, A-80b; non-finite K and loads throw.)
5. **Per-cell unit loads** solved together and summing exactly to the full load.
   Register A-17 (open); A-18 harness (open).
6. **Shared floor mesh with quality reporting** (constrained lines, column nodes, no
   silent repair). **Gap: no register row** (0002 D25).
7. **Derivatives through everything M2 uses**: loads (A-3, open), recovery dR/dC
   (**gap, no row**), floor condensation tangent (has; budget at B0/e6c6 per plan 2.0),
   self-weight over mixed thickness (A-22, open).
8. **Equilibrium at run time.** Has (`equilibrium.jl:350`); register A-11 not updated.
9. **Floor condensation `S(1)`** exact scaling and `B ≠ 0` refusal; has; sizes per plan
   2.0 unmeasured. Register: none open.
10. **M3 lateral model**: membrane forces per `ShellTri3` (gap; A-20 mentions only the
    breakage), vertical panel condensation (gap), condensed mass and modes/P-Δ on the
    region model (gap), braced-bay matrices (gap), L-7 decision (L-7).

---

## 7. Register rows affected

### 7.1 Phase 0 rows the inventory shows are not needed for the engine (or already done)

| Row | Finding |
|---|---|
| A-4 | **Done in code**: one frame kernel behind three entry points (`K.jl:435-506`); the 1e-4 `R(…)` path removed (`R.jl:1-9`). Row still "tidy, lean pass". |
| A-11 | **Done in code**: `check_equilibrium` merged (d6a7ff2; `equilibrium.jl:350`). Row still "Before M1". |
| A-9 | Mostly delivered by A-8 1a–1c (`StiffnessFactor`, pure `solve`, explicit factor for tangents); what remains is A-8 piece 5 (T4 concurrency) and the S3 scratch pools. |
| A-38 | Engine path covered by the factor's geometry record (`linear_solve.jl` `_check_geometry`, A-8 1a/1b); the remainder (direct field reads; the split cache) is writer/legacy or A-8 3b. |
| A-32 | Engine path covered by `_check_basis_load` (`linear_solve.jl:211-251`); the remaining exposure is the writer (legacy) path. |
| A-41(b), (h) | Writer path only (legacy). (g) is covered by the factor's spring record (`_spring_stiffness_mismatch`, `linear_solve.jl:~643`). |
| A-19, A-33 | Deletion only; the paths are class C/B (`envelopes.jl`, `grouped_results.jl:101-172`). |
| A-20 | The `CompositeShellTri3` half has no engine user before an orthotropic floor plug-in (hook only). The `membrane_forces(::ShellTri3)` half **is** needed (M3, N11). |
| A-23 | `interior_beams` partition order: only legacy calls that path until M2b strip loads. |
| A-34 | The `TrussSection`/`TrussNode` parts are class C; `Section`/`Material`/`Node` validation stays needed. |
| A-43(a) | Vault test fixture: `VaultShell` is viewer-only (B). |
| A-39 | Legacy count ratchet; not engine work. |
| A-8 piece 3b (`TributarySplit`) | Serves N21 (likely, M2b), not X1/M1/M2; can leave Phase 0. |
| A-21, A-15, A-16, A-46, A-14, A-7 | Done (register says so). |

### 7.2 Rows needed and missing

1. **Mesh quality** (0002 D25 / framework §16.3 l.1212): report, thresholds, reporting
   collapse, constrained-line and column-node check. Before plan 2.5.
2. **Recovery tangents dR, dC** (0010 §3 amendment 1; `solve_plan.md` §2.6, piece 6).
3. **Membrane forces per `ShellTri3` element** (0002 D35, 0004 D42/§7). M3 gate.
4. **Vertical-panel condensation** test of `condense_floor` (0004 D42). M3 gate.
5. **Condensed mass and modes/P-Δ on the region-sized model** (0007 §1 item 1, 0004 D43,
   framework §16.2 l.1128). M3 gate; also where it lives (Asap or MenegrothAnalysis).
6. **Braced-bay matrices and superelement assembly** (framework §16.2 l.1128; 0004 §7).
   M3 gate.
7. **Model-type and analysis-entry duplication** (four model types, eight modal routes,
   five buckling methods): no row exists for the lean pass to act on.

### 7.3 Unclear (what would settle each)

- `RigidLinkCondensation` (L-7, 192 lines): whether the M3 rigid-diaphragm storey model
  (0004 D43) uses it. Settled at the M3 gate.
- `FrameModel`/`ShellModel` (143 lines + per-type methods): whether MenegrothAnalysis
  uses anything but `Model`.
- `shell_queries.jl` (465): whether the point/region → triangle-weight query for strip and
  punching demands lives in Asap or MenegrothAnalysis (A-8 Q6 says the caller sums).
- `analysis_log.jl` (80): whether the A-18 harness counts factorizations through it.
- `Model/utilities.jl` (165): qualified-call check once legacy is on the Phase 0 pin.
- `SelfWeight` (inside `loads.jl`): whether the L2 model applies self-weight through it
  or as per-cell pressures from the engine's `weight_density`.
- Tributary + shell-load groups (4,807 lines, A?): whether the M2b grillage takes its strip
  loads from Asap (0001 §3) or from the engine's floor graph.
