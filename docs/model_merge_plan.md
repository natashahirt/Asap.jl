# Plan: one `Model` type in Asap (register A-50; user decisions 8 Dec 2026)

## What is being built, and where it sits
Asap's model layer (the core service under every slot that assembles and solves: framework §5.1).
Today three model types — `Model` (mixed), `FrameModel`, `ShellModel` — each with its own copy of
every pipeline step: 35 `::Model` methods plus ~40 `::FrameModel`/`::ShellModel` methods in 25 src
files (most in modal, linear_solve, geometric_stiffness, buckling, load_assembly, utilities,
postprocessing, element_processing, stiffness_assembly, dof_indexing, processing_pipeline). The
truss type is already gone (69e48f1). After this piece: one `Model`, one method per step.

## User decisions (8 Dec 2026)
1. One `Model` holding a frame-element list and a shell-element list (either may be empty).
2. No shims: `FrameModel`, `ShellModel`, `ElementModel` (and `AbstractModel` if it ends with one
   member) are deleted; no aliases, no `getproperty` forwarding of `.elements`; legacy callers are
   updated in the same piece.
3. Speed gate: no frame-only or shell-only benchmark slower than base beyond the gate tolerance.
4. Results: frame-only and shell-only bitwise identical to base, or a named rounding-level change
   with the cause stated (e.g. assembly order).

## Design
- `mutable struct Model{F<:FrameElement, S<:ShellElement}` with concrete `const frame_elements::Vector{F}`
  and `const shell_elements::Vector{S}`; `loads::Vector{<:AbstractLoad}` stays abstract, as in base, so
  `model.loads = v` stores the caller's vector (a load type parameter copied on assignment and silently
  dropped later pushes; critic finding, fixed in f79f77a). Concrete element fields make the element loops
  type-stable, matching what `FrameModel{E,L}`/`ShellModel{E,L}` buy now. Empty lists carry a concrete element type
  (`ShellTri3[]`, `Element{FixedFixed}[]`, as the current convenience constructors do).
  Mixed frame types (released + fixed members) stay a small Union element type — check its
  inference cost against the current `FrameModel` benchmarks.
- Fields: the union of today's three (incl. `Pf`, `_elemental_loads`, `_load_record`,
  `_load_generation`, `_u_generation`, `springs`, `_spring_k`), `nFrameElements`, `nShellElements`.
  `nElements` and `.elements` disappear; callers use `frame_elements`/`shell_elements`.
- Constructors: `Model(nodes, frame, shells, loads)`, `Model(nodes, frame, loads)`,
  `Model(nodes, shells, loads)` — all return `Model`. (Current docstring claims the two-list forms
  return `FrameModel`/`ShellModel`; they don't — fix it.)
- Each step becomes one `::Model` method. Where frame and shell work differ, loop over each list;
  an empty list costs nothing. No `isa`/`isempty` mode switches unless a benchmark shows a cost.
- Snapshot keys and benchmark names that name a model type keep their names where possible so the
  gate compares like with like; if a key must change, the snapshot comparison maps old → new and the
  report lists them.

## Pieces (one commit each, on branch lean/model; base = integration head after lean/folds)
0. Copy this plan to Asap `docs/model_merge_plan.md`.
1. Parametric `Model{F,S}` + constructors; FrameModel/ShellModel untouched. Check: suite, snapshot
   bitwise, JET on `create_S!(::Model)`/`solve!` no worse, `@allocated` of `create_S!(::Model)`.
   Measured: the ~32–38 MB `create_S!` allocates on shell and mixed models is the COO triplets and the
   sparse matrix themselves; field abstraction was only ~100 KB of it (mixed 32.43 → 32.33 MB). The
   clear gain is frame `solve!`, 611 KB → 123 KB.
2. One pipeline file at a time (dof_indexing, element_processing, stiffness_assembly, load_assembly,
   spring_assembly, processing_pipeline, model_updates, stiffness_scatter, linear_solve,
   postprocessing, equilibrium, utilities, drift_participation, sensitivity, legacy_writer,
   geometric_stiffness, buckling, modal, shell_forces dispatch, force_analysis index,
   displacements): fold the per-type methods into the `::Model` one, still accepting the old types
   until step 3 (internal only, never merged). Snapshot after each file: bitwise.
3. Delete `FrameModel`, `ShellModel`, `ElementModel`, `frame_model.jl`, `shell_model.jl`; tests,
   benchmarks and snapshot build `Model` (177 test/bench/snapshot lines); `_populate_DOFs_flat!`
   loses `n_dof_per_node`.
4. Legacy: menegroth `FrameModel` in 12 files (18 lines), `ShellModel` in 1 — on the legacy line that
   runs against new Asap (see the A-50 pin note: main's legacy does not load against current Asap;
   if there is no such line yet, edit main's files and say they are untested until the pin).
Each step: full suite, snapshot vs base, JET file; speed gate once at the end (and after step 1).

## Pass conditions
Suite 0 fail (only tests of deleted types removed or rewritten to `Model`; no expectation changed);
snapshot 0 value changes or each change named with cause and size; JET no worse than base (5 known
overruns); gate branch ≤ base + tolerance on every frame-only, shell-only and mixed key; src lines
down (inventory estimate ~−450); critic APPROVE after triage.

## Stop and ask
Any result change that is not rounding-level; any benchmark regression that the parameters don't
fix; any legacy caller that needs `.elements` semantics `frame_elements` can't give.
