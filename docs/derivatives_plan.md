# Derivatives through Asap: findings and implicit-differentiation plan

menegroth Phase 0, piece 0.2 (decides framework §8 at the analysis boundary).
Evidence: `test/derivatives/test_forwarddiff.jl` (17 pass, 6 broken, at Asap 01299a5).

## 1. Findings

ForwardDiff duals do not propagate through Asap in any of the three tested paths.
Inputs are accepted at the unit boundary (`Node.position::Vector{Length}` and the
`Section` fields are `Quantity{T<:Real}`, so `Quantity{Dual}` is stored), and then
stripped to `Float64` at the first numeric step.

| Path | Input | First blocking location | Error |
|---|---|---|---|
| (a) frame, `solve!(::Model)` | node coordinate | `src/Units/units.jl:241` `to_meters(x::Length) = Float64(ustrip(u"m", x))`, via `local_x` (`src/Elements/utilities.jl:40`) in `lcs!` | `MethodError: no method matching Float64(::Dual)` |
| (a) frame | `Section.E` | `src/Units/units.jl:259` `to_pascals(x::Pressure) = Float64(...)`, via `global_K!` (`src/Elements/K.jl:499`) | same |
| (a) element kernel `k_fixedfixed` | E (plain number) | `src/Elements/K.jl:108` write into `DN::Matrix{Float64}` (`zeros` at K.jl:296-298) | same (via `convert`) |
| (b) shell, `ShellTri3` + `ShellModel` | thickness, E | `src/Elements/shell/shell.jl:143` `new(...)` into `thickness::Float64`, `E::Float64` (fields shell.jl:104-118) | same |
| (c) `condense_floor` | `factor` | `src/Elements/shell/floor_condensation.jl:464` `α = Float64(factor)` | same |
| (c) `condense_floor` | t, node coordinate | `ShellTri3` constructor (shell.jl:143: `thickness`, `area::Float64`), before condensation runs | same |

Behind the first blocker each path has more `Float64` commitments (not exhaustive):

- Frame: `Element` fields `K, Q, R, LCS, forces::…Float64`, `Ψ::Float64`,
  `eccentricity::NTuple{4,Float64}` (`src/Elements/elements.jl:71-78`); thread-local
  `_KWorkspace` buffers (K.jl:36-48) and `Matrix{Float64}` kernel signatures (K.jl:78-223);
  `lcs(xin::Vector{Float64}, Ψ::Float64)` (utilities.jl:102), `R(xvec::Vector{Float64}, …)`
  (R.jl:93, 142), `_build_R12(::NTuple{9,Float64})` (R.jl:8).
- Global: COO value buffers `Vector{Float64}` in every `create_S!`
  (`src/Model/preprocessing/stiffness_assembly.jl:10, 50, 94, 135, 166`); model fields
  `S::SparseMatrixCSC{Float64}`, `P, Pf, u, reactions::Vector{Float64}`
  (`src/Model/model/{frame,shell,mixed,truss}_model.jl`, `model_common.jl:13`).
- Shell: all `ShellTri3` numeric fields and the kernel helpers (`_compute_J!`,
  `_compute_E_G!`, `_Bmmat!`, `_plane_stress_D(E::Float64, ν::Float64)` …, shell.jl:268-640).
  (A-8 1a deleted `_compute_J!`, `_compute_E_G!`, `_compute_ecoords_e!` and `_get_coords`;
  `_shell_axes` and `_tri_jacobian` replace them.)
- Floor: `coords = Matrix{Float64}` (floor_condensation.jl:233), `_floor_plane(rel::Matrix{Float64}, …)`,
  `_FloorElemWS`, `_floor_element_K!(…, A::Matrix{Float64}, α::Float64, …)`,
  `_assemble_floor_membrane` `V::Vector{Float64}`, cache key `fsig = Float64[…]` (line 495).

The sparse factorisation is a hard blocker independent of Asap's annotations:

- `cholesky` / `ldlt` of a `SparseMatrixCSC{Dual}` throw `TypeError` (CHOLMOD supports
  only Float32/Float64/ComplexF32/ComplexF64). Asap factors with CHOLMOD in
  `_get_factorization` (`src/Model/analysis/factorization_cache.jl:87`) and
  `condense_floor` (floor_condensation.jl:561).
- `lu` of a non-symmetric `SparseMatrixCSC{Dual}` overflows the stack (UMFPACK path,
  `float` conversion recursion, umfpack.jl:389).
- Generic `\` on a *symmetric* `SparseMatrixCSC{Dual}` works, through the dense
  `Hermitian` fallback: correct (rel. error vs FD 3.6e-8 at n = 2000) but 27 s against
  0.4 ms for the Float64 solve at n = 2000 (one run, this machine). Not usable at model size.

Conclusion: making Asap "generic in T end to end" would mean parametrising the element
and model structs and replacing CHOLMOD with a generic sparse factorisation. That is
the wrong trade. Keep the analysis in Float64 and supply derivatives by implicit
differentiation, reusing the Float64 factorisation.

No fix is small and obvious except the unit helpers (`to_meters`, `to_pascals`,
`to_newtons`, … in units.jl that wrap `Float64(ustrip(...))`; dropping the `Float64`
wrapper is a one-line change each). That alone moves the failure to the next
`Float64` buffer; it does not make any path pass.

## 2. Implicit differentiation at the analysis boundary

Linear statics: K(p) u = F(p), K symmetric positive definite on the free DOFs.

Differentiate: K du/dp = dF/dp − (dK/dp) u.

**Tangent (forward) mode**, one solve per parameter, with the factor already held:

    du/dp_j = K⁻¹ ( dF/dp_j − (dK/dp_j) u )

**Adjoint (reverse) mode**, one solve per scalar output J(u, p):

    K λ = ∂J/∂u                    (K symmetric: same factor)
    dJ/dp_j = ∂J/∂p_j + λᵀ ( dF/dp_j − (dK/dp_j) u )

Use tangent mode when parameters are few (a storey height, a bay spacing), adjoint
when outputs are few and parameters many (section sizes for every member). Both cost
back-substitutions only; no new factorisation.

### 2.1 The element-level term

(dK/dp) u = Σ_e L_eᵀ (dK_e/dp) u_e, so only element kernels need derivatives. For
the adjoint, λᵀ (dK/dp) u = Σ_e ∂/∂p [ λ_eᵀ K_e(p) u_e ]: one dual evaluation of each
element kernel touched by p, scalar output, no global dual matrix.

This needs the element kernels (not the global assembly) to be generic in T:
`local_stiffness_natural!` / `natural_stiffness_*!` / `R!` / `lcs` for frames; the
`ShellTri3` kernel helpers and `_plane_stress_D` for shells; `_floor_element_K!` for
floors. Concretely: kernels take `AbstractMatrix` arguments and allocate
`zeros(T, …)` from the input type, with the thread-local Float64 workspace kept for the
Float64 path. Element structs stay Float64; the derivative routine calls the kernel
with dual inputs built from the element's Float64 data plus the seeded parameter.

dF/dp (A-3, done): the load-to-nodal-force kernels are generic in T and the production
assembly calls them, so dF_e/dp is one dual evaluation per touched load, added sparsely
at the load's DOFs (F = P − Pf, so an element load contributes −d(Rᵀq)/dp).

| Load | Parameters with dF/dp | Kernel |
|---|---|---|
| LineLoad | end coordinates; w (N/m, 3-vector) | `_q_local_udl` → `_q_release` → Rᵀ |
| PointLoad | end coordinates; P (N, 3-vector) | `_q_local_point` |
| TributaryLoad | end coordinates; pressure (Pa) | `_q_local_trib` |
| AreaLoad on shell nodes | node coordinates; pressure (Pa) | `_shell_frame`, `_shell_pressure_per_node` |
| NodeForce / NodeMoment | magnitude (N / N·m, 3-vector) | — |

Seeds: `ParameterSeed(loads = [load => value])`, where value is a Quantity 3-tuple for
vector magnitudes and a scalar Quantity for g and pressures. Section A and t enter
through the existing `frames` / `shells` seeds, and coordinates through `nodes`. A load
listed k times in `model.loads` is assembled k times and counts k times.

Staleness checks: the derivative is of the last-solved state, so changes made after
`solve!` throw instead of returning a stale derivative. Two checks run:
- On every call, the current loads are compared with a record that
  `populate_loads!` makes at assembly (`_check_stored_loads`).
  - The record holds a type tag, the `objectid` of each object the load references
    (node, element, each shell and beam), and the raw bits of every Float64 input:
    magnitude, position, widths, breakpoints, direction, and the element's length;
    for AreaLoad, also each shell's area.
  - Entries are compared one by one, so no two different loads can collide.
  - It catches a load changed after it was assembled, a load moved to another
    element, and an AreaLoad's shells replaced.
  - Recording also bumps a load generation. The linear `solve!` paths copy it when
    they write `model.u`, so `u` from an earlier assembly throws: for example after
    `update!(model; loads_only = true)` without `solve!`, or after a non-linear
    solve (a rigid-link solve writes the load generation since 0061 piece 3).
  - The cost is scalar comparisons only, with no allocation: about 0.27 ms for 7,489
    loads, against 8 ms for `solve!`. A budget test guards it. Recording adds about
    0.3 ms to a 17.7 ms `populate_loads!`.
  - A moved node is not in the record; the dual check below catches that.
- Each dual load evaluation is at the current node positions. Its value must match
  the same load assembled from its element's stored geometry (`_check_primal_load`).
  This catches a node moved without re-processing. Only loads a seed touches are
  checked this way.
- A seeded element's stored stiffness is checked the same way (`_check_primal_K`).

Still throws `ArgumentError` naming the load (never a silent zero):
- AreaLoad with `distribute_to` (tributary split to beams) under any seed that moves a
  shell or beam node: the split comes from the straight skeleton / one-way partition in
  `src/Tributary`, which is Float64-only. Supporting it needs a generic (or explicitly
  differentiated) skeleton there. Magnitude seeds on these loads are supported, since
  they are linear in the pressure.
- A magnitude seed on a TributaryLoad with zero pressure (zero segments are skipped).
- An element load on a non-`Element`, and load types without a kernel.
- `condense_floor_tangent` with load seeds (it has no load vector).

Note: Rᵀq of every element load is invariant to the roll angle Ψ (local y and z
fixed-end formulas and releases have the same form), so Ψ has no load derivative.

Tests: `test/derivatives/test_load_kernels.jl` (dual vs BigFloat FD of the kernel;
kernel vs production assembly at p and p(1+1e-3)) and
`test/derivatives/test_load_sensitivities.jl` (tangent vs Richardson FD of the full
solve, closed forms for a simply supported beam, adjoint = tangent, error paths).

### 2.2 `condense_floor`

S = K_bb − K_ibᵀ W, with W = K_ii⁻¹ K_ib already formed (floor_condensation.jl:567).
With K_ii symmetric:

    dS/dp = dK_bb − dK_ibᵀ W − Wᵀ dK_ib + Wᵀ dK_ii W

Exact; reuses the cached CHOLMOD factor `F` and `W`; the dK blocks come from the
dual-evaluated `_floor_element_K!`. For the uniform factor α the derivative is already
exact and free: dS/dα = S(1) (S is homogeneous of degree one in α; tested in the
derivative test file against FD).

### 2.3 Exposing it to slot code (framework §8)

Slots are written for generic T and are tested with duals. At the analysis boundary,
an entry point that receives `Dual` inputs splits them into primal values and partials,
runs the Float64 analysis, and returns `Dual` outputs whose partials come from the
tangent solves above (a ForwardDiff `Dual` method at the boundary, or a ChainRules
`frule`/`rrule` for reverse mode). Slot code is unchanged; the derivative does not
pass through CHOLMOD. Provenance hashes stay Float64-only (§8): the condensation cache
key `fsig` is built from primal values.

Which wrapper (ForwardDiff `Dual` method vs ChainRules rules) is a design choice for the
analysis package and should go through a proposal; it is not decided here.

### 2.4 Pieces, in order (each with its test)

1. Generic element kernels (frame, shell, floor membrane). Test: dual dK_e/dp equals
   central FD of the Float64 kernel; Float64 path unchanged (existing suite) and not slower
   (budget).
2. Tangent solve `du/dp` for `Model` / `ShellModel` reusing `_get_factorization`. Test:
   cases (a)(b) of `test_forwarddiff.jl` against FD; cantilever against the closed form
   d(−PL³/3EI)/dL.
3. Adjoint `dJ/dp` for a scalar output. Test: equals tangent result for every parameter.
4. `condense_floor` derivative (2.2). Test: case (c) against FD for t and coordinates.
5. Boundary wrapper (2.3) behind a proposal. Test: the `@test_broken` lines in
   `test_forwarddiff.jl` become `@test` and pass; the file joins `runtests.jl`.

## 3. A-4: one stiffness and rotation path (record of deletions)

Frame stiffness and rotation have one kernel each: `_frame_local_K!` (all release
types, generic in T through `_KWorkspace{T}`) with `_frame_K_to_global!`, and
`_frame_Λ` with `_fill_R12!`. `global_K!`, `global_K`, `local_K`, `_frame_local_K` and
the dual path `_frame_K_global` all call them. One Y-alignment tolerance,
`FRAME_Y_ALIGNED_TOL = 1e-6`, is the production value since commit 26c8b58; the deleted
`R(...)` methods used 1e-4 and had no callers.

Deleted. None was exported, and none had callers in Asap or menegroth:
- frame stiffness: `k_fixedfixed`, `k_fixedfree`, `k_freefixed`, `k_freefree`,
  `k_joist`, `_k_fixedfixed_full`, `_local_K`, the five old `local_K(element)`
  methods, the old `global_K` body, and the `local_stiffness_natural!` overload without
  the temp buffer;
- rotation: every non-mutating `R` method, which were `R(element::Element; tol = 1e-4)`,
  `R(xvec::Vector{Float64}, Ψ; tol = 1e-4)`, `R(element::TrussElement)`,
  `R(xvec::Vector{Float64})` (truss form) and `R(vec::SubArray)`, plus `_build_R12`.
  The `tol` keyword of `R!(element)` and `_frame_Λ` was removed as well; both use
  the constant;
- local axes: `lcs(element, Ψ)`;
- shells: the copies of `_get_coords`, `lcs!` and `R!` in composite.jl (one set now on
  `ShellElement`).
  (A-8 1a deleted `_get_coords`; `_shell_positions` replaces it.)

Kept with the same signature: `global_K(element)`. menegroth calls it in
`drift_governor.jl` and `moment_influence_proving_slice.jl`. It now equals
`global_K!` bit for bit.

## 4. Coverage: "derivatives complete" (Asap review area F, 13 Dec 2026)

Every public quantity against every design parameter it depends on, at Asap main 00769cc.
Read from the code and the tests, not from earlier reports. A cell is:

- **F** forward (tangent) mode exists; **A** adjoint (reverse) mode exists;
- each followed by the test that checks it against an independent oracle (central finite
  differences of a rebuilt model, a closed form, or the other mode), or by **untested**;
- **—** missing; **n/a** the output does not depend on the parameter, or the parameter does
  not exist in Asap (reason given).

Test files: IT `derivatives/test_implicit_tangent.jl`, IA `test_implicit_adjoint.jl`,
LS `test_load_sensitivities.jl`, FT `test_floor_tangent.jl`, ES
`test_eigen_sensitivities.jl`, PS `test_pdelta_sensitivities.jl`; BT
`sensitivity/test_basis_tangent.jl`, GD `test_geometry_demand_tangent.jl`; TF
`loads/test_timoshenko_fef.jl` (section seeds on a Timoshenko member), SST
`loads/test_strip_split_tangent.jl`. Element and load kernels (dual dK_e/dp, dF/dp against
BigFloat differences) are checked once in `test_element_kernels.jl` and
`test_load_kernels.jl`; every row below rests on them.

Paths: **case** = the loads assembled in the model (`model.loads`, `model.u`);
**basis** = the pure path, `U = solve(f, load_matrix(model, f, basis))`, the path the engine
uses (0010 §3.3).

### 4.1 Existing parameters

Parameter families: **N** node coordinates; **S** frame section (E, G, A, Ix, Iy, J, Ay,
Az, per element); **T** ShellTri3 thickness and E; **L** load magnitudes (every load
type: NodeForce, NodeMoment, LineLoad, PointLoad, TributaryLoad, AreaLoad); **Pr**
TributaryLoad profile (breakpoints, widths, moment profile); **α** floor membrane factor.

| Output | Path | N | S | T | L | Pr | α |
|---|---|---|---|---|---|---|---|
| u, all DOFs | case | F IT, LS; A IA | F IT, LS, TF; A IA | F IT; A IA | F LS; A BT(2) | F GD¹; A GD (item 10) | n/a |
| U, solve DOFs | basis | F GD; A IA² | F BT; A BT | F GD³; A GD³ | F BT; A BT | F GD; A GD (item 10) | n/a |
| `:u` rows | basis | as U (R·dU, no partial) | | | | | n/a |
| `:reaction` rows | basis | F GD; A GD⁷ | F BT; A GD | F GD³; A GD³ | F BT; A GD | F GD; A GD (item 10) | n/a |
| `:spring_force` rows | basis | F BT (R·dU, plus −dk·u for a `springs` seed); A BT (Rᵀ W through the adjoint, plus the same partial) | same | same | same | same | n/a |
| member force rows `:P … :Mz` | basis | F GD; A GD | F BT, GD; A GD | n/a (frame row) | F BT, GD; A GD | F GD; A GD (item 10) | n/a |
| `:deflection` rows | basis | F GD⁸; A GD | F GD (Bernoulli–Euler and Timoshenko, fixed and released); A GD | n/a | F GD; A GD | F GD; A GD (item 10) | n/a |
| shell rows, k = 0 and k = 1 (A-109) | basis | F GD⁹ (in-plane and out-of-plane); A GD | n/a | F GD; A GD | F GD⁴; A GD | n/a | n/a |
| `:cut` rows (G-1) | basis | F GD⁹ (in-plane only; a move along ẑ throws); A GD | n/a | F GD; A GD | F GD (AreaLoad pressure); A GD | n/a | n/a |
| floor stiffness S (`condense_floor`) | — | F FT (horizontal floor, in-plane); A FT | n/a | F FT; A FT | n/a | n/a | F FT (closed form S(1)); A FT |
| floor load, floor recovery (`condense_floor_load`, `recover_floor_displacements`) | — | **—** | n/a | **—** | **—** | **—** | **—** |
| modal λᵢ = ωᵢ² (`modal_tangent`, `modal_cluster_tangent`) | — | F/A⁵ ES | F/A ES | F/A ES | n/a (free vibration) | n/a | n/a |
| mode shapes φᵢ (`mode_shape_tangent`) | — | F ES¹³ | F ES (section, ρ, spring) | F ES (thickness, node) | n/a | n/a | n/a |
| buckling λᵢ (`buckling_tangent`) | case | F/A⁵ ES | F/A ES | n/a (frames only, throws on shells) | F/A ES | F/A ES (item 10) | n/a |
| P-Δ u (`pdelta_tangent`, `pdelta_adjoint`) | case | F PS; A PS | F PS; A PS | n/a (frames only) | F PS; A PS | F PS; A PS (item 10) | n/a |
| strip_split loads (`strip_split_tangent`) | — | F SST (cell geometry); A not needed⁶ | n/a | n/a | n/a | n/a | n/a |
| strip-line end moments (`strip_line_moments_tangent`, 0092 MT1; into `strip_split_tangent`'s `dend_moments`) | — | F `test_strip_line.jl` C2 and the fan (panel geometry, the moving lever-cap kinks, chained ones included); A not needed⁶ | n/a | n/a | n/a | n/a | n/a |

1. Through `demand_tangent`'s `:u` rows (basis), equal to the case path on one column (BT
   "agrees with the single-case method").
2. The single-case adjoint is the basis adjoint on one column (one body since A-44's 0038).
3. Shell seeds on the basis path: dU against central differences of U on the irregular
   plate of GD (thickness and E, in-plane and all-at-once cases), and the reaction rows
   there (area F, item 10).
4. Shell resultants depend on loads only through U (`C = 0` for shell rows): forward and
   adjoint follow from U once the shell rows have their own partial (`dBr/dp`, `dw/dp`).
5. An eigenvalue derivative is already in adjoint form: one mode against every seed at
   the cost of a dot product per touched element (the eigenvector is its own adjoint).
6. Parameters (the cell's vertices) are few and outputs (every edge load) many: forward
   is the cheaper direction.
7. `demand_adjoint` (area F, item 2): Σ W ⊙ dD for every seed in one call, checked against
   the tangent contracted with W (1e-10, each row kind alone) and central differences of
   Σ W ⊙ D; it shares every partial with `demand_tangent` (one function per term).
8. `:deflection` rows (area F, item 3): central differences in GD on every node-seed case,
   the section-seed portal and the profile seeds, at the rows' own scale (m), not the
   forces' (`_gm_close_defl`). Building it found that the tributary sag skipped a
   zero-intensity segment whose derivative is nonzero; fixed with `_nonzero_part`, as the
   fixed-end kernel already did (the existing "segments of zero intensity" case catches it).
9. Shell and `:cut` rows (area F, item 4): `_foreach_shell_partial`, dual `Br` and `K_e` from
   the shell kernel (`_shell_K_global` now also returns `Br`), dual axes for the k = 1
   weights, dual cut-node arms and `AreaLoad` shares. Central differences on an irregular
   indeterminate plate, each row kind at its own scale, step 1e-4 (a cut row cancels
   element forces much larger than itself, so 1e-6 leaves round-off; measured ∝ 1/h).
   The cut frame (ẑ, t, ν, O) is held: in-plane node seeds only, as `condense_floor_tangent`.
10. P-Δ adjoint (area F, item 6): `pdelta_adjoint`, one transposed solve on the LU of the
    exact Jacobian, the seeds' right-hand sides shared with `pdelta_tangent`
    (`_pdelta_rhs!`). PS: against the tangent contracted with ∂J/∂u (1e-10, three portals),
    and Richardson differences for column-area and lateral-load seeds. Found: PS's first
    tangent seed (column Iy) is the out-of-plane inertia of the xz portal, so it checks a
    derivative of ~2e-15 (register row F-6).
11. Floor condensation adjoint (area F, item 7): `condense_floor_adjoint`, ⟨W, dS/dp⟩ =
    r⟨Z W Zᵀ, dK⟩ + dα⟨W, S(1)⟩ with `Z·W` formed once; the setup and each seed's dK block
    are shared with the tangent (`_floor_sens_setup`, `_floor_seed_dK`). FT: against the
    tangent contracted with a non-symmetric W (1e-12; direct and scaled), and central
    differences for the Lx seed.
12. Spring and density seeds (area F, item 8). ET: dλ/dρ = −λ/ρ (frames, three mass types;
    shells, two), spring k and k_rx against Richardson differences of the full modal
    analysis. BT: k_z and k_rx join the portal's FD loop (U and every row kind, including
    `:spring_force`), the basis adjoint and `demand_adjoint`; a ρ seed gives dU = dD = 0.
    Mutants caught: spring-row sign, undual frame ρ, undual shell ρ, undual spring k.
13. Mode-shape derivatives (area F, item 9, first part): `mode_shape_tangent`, Nelson's
    method, one factor of (K − λM) without row/column k per mode, reused for every seed;
    simple modes only (the `modal_tangent` checks). ET: closed forms (all-ρ: dφ = −φ/(2ρ);
    all-E: 0, 1e-9) and Richardson differences of the full analysis, sign-aligned, at a
    relative step of 1e-2 (frame section, ρ-free; node height; shell thickness and node;
    spring), consistent and lumped. Mutants caught: no c term, no dλ·Mφ, no φᵀdMφ in c.
    Participation (item 9b): hand check ρAL/2 (lumped one-element cantilever); Σ all modes =
    direct total (1e-10, both masses); lumped ⇒ the free-DOF definition exactly; a short
    bottom member ⇒ nonzero coupling (total 305 vs free 300 kg); dΓ, dM_eff, d total against
    Richardson differences (section, node, ρ; both masses). Mutants caught: no φᵀdM r, no
    yᵀdM y, r without restrained DOFs.
14. Missing tests (area F, item 10): profile seeds through the basis and single-case
    displacement adjoints, `demand_adjoint` (against the FD-checked tangent, 1e-10) and
    `compliance_gradient` (central differences, with and without a node move); shell seeds'
    dU on the basis path against central differences of U; a TributaryLoad profile seed on
    `buckling_tangent` and on `pdelta_tangent` (Richardson differences of the full analysis)
    and `pdelta_adjoint`. Mutant (profile seeds dropped from `_SeedIndex`) caught by each.

### 4.2 Outputs and parameters the plan adds (all missing)

| Item | Kind | Depends on | Notes |
|---|---|---|---|
| compliance c = Fᵀu | output | N, S, T, L, Pr | done (area F, item 5): `compliance_gradient`, self-adjoint, 2uᵀ dF/dp − uᵀ dK/dp u, no solve; GD against central differences (N, S Bernoulli–Euler and Timoshenko, T, L; Pr untested) |
| inter-storey drift | output | N, S, T, L, Pr | no row kind: a combination of `:u` rows over the storey height, owned by the engine (Q1, decided 13 Dec 2026) |
| effective modal mass, participation factor | output | N, S, T, ρ | not computed by `modal_analysis` today; a new function Γᵢ = φᵢᵀMr, Mᵢ = Γᵢ² (mass-normalised φ), ENGINEERING JUDGMENT (the formula is not in the corpus); done (area F, item 9): `modal_participation` (Γ, M_eff = Γ², and the all-modes total (M_f·r)ᵀM_ff⁻¹(M_f·r) computed directly) and `modal_participation_tangent` (dΓ = dφᵀMr + φᵀdM r, d total); r includes restrained DOFs (user decision 15 Dec 2026, exact physics). Under a consistent mass the total lies above the hand-summed free mass (positive support coupling) |
| shell resultant rows in the recovery map | output | N, T, L | listed above (they feed Wood–Armer and punching) |
| cut rows (G-1) | output, row kind `:cut` (built, area F) | N, T, L | values `test_cut_rows.jl`; derivatives in both modes (item 4, table above) |
| spring and support stiffness | parameter | every static output, modal | done (area F, item 8): `ParameterSeed(springs = [spring => dk])`, dK = Diag(dk) on the spring DOFs (`_dK_element(::Spring)`); `:spring_force` rows get −dk·u. Support (restraint) stiffness stays n/a: a restraint is rigid |
| density ρ (frame, shell) | parameter | modal outputs | done (area F, item 8): key `ρ` on `frames` and `shells` seeds, through the generic mass kernels (`_frame_M_global`, `_shell_M_global` take ρ); static derivatives are exactly 0 (tested) |
| superimposed mass | parameter | modal outputs | no new input: the engine raises the shell density (ρ + SDL/(g·t)), so it is the ρ seed (Q3, decided). Counted once: in Asap ρ enters the mass only and makes no gravity load, so the raised density is the SDL's *mass* and the static SDL stays an `AreaLoad` (applying it as a load does not count it twice); the engine must not add the same SDL mass again by any other route (a second density raise or nodal masses) |
| partial-fixity release stiffness | parameter | — | n/a: Asap releases are on or off (`FixedFixed` … `Joist`); no semi-rigid connection exists; Q4 |
| rigid-link offsets | parameter | lateral path | the model owns its links (0061); every static sensitivity goes through T (0061 §4.1: `Tᵀ` on the right side, `λ = Tλ_r`, the cut link term's partial), seeds that move a link's slave relative to its master add the dT terms (§4.2: `δ = dT u_r`, `−TᵀKδ − dTᵀc`, `R_dep δ`, the adjoint's `−c_λᵀδ − cᵀδ_λ`, compliance `−2δᵀc`), dT formed from the offset's derivative, never T's sparsity; modal (eigenvalue, cluster, shape, participation), buckling and P-Δ (tangent, adjoint, demand rows) through T with their dT terms (0061 §4.2, piece 5: `2δᵀ(K − λM)φ`, the reduced Nelson system, `2δᵀK(λ)φ`, `J_r du_r = Tᵀ(−∂r/∂p) − dTᵀr − TᵀJδ`, reaction rows `(Gᵀr)[d]` with `dGᵀr`) |
| HVPs (forward over adjoint) | second order | compliance, drift, deflection | not built: needs nested duals through every dual entry point; design and cost in §5.4 (decision D-b) |

### 4.3 Gaps in the order they would be filled (step b), each against central differences

1. A-94 first (axial span displacement), since deflection rows build on `_deflections!`.
2. `demand_adjoint`: the vector-Jacobian product of the recovery map,
   Σ W[r, b] dD[r, b]/dp_j for every seed j, as `displacement_adjoint` on dJdU = Rᵀ W plus
   the explicit partial of each row at fixed U. The partial is the one `demand_tangent`
   evaluates (one shared function, read in two directions). Covers reaction, spring-force,
   `:u` and member-force rows.
3. `:deflection` rows, both modes, through `_deflections!` at dual geometry and section
   (the kernel made generic in T, as the force kernel already is).
4. Shell rows, both modes: dual `Br` from the shell kernel at dual thickness, E and node
   positions; the k = 1 weights from the dual element axes (zero under T seeds, A-109).
5. Compliance and its gradient (both modes; self-adjoint).
6. P-Δ adjoint (Jᵀλ = ∂J/∂u on the LU of the exact Jacobian).
7. Floor condensation adjoint (Σ W ⊙ dS/dp_j = Σ_e ⟨Z_eᵀ W Z_e, dK_e⟩). The floor load
   and recovery derivatives wait until the engine calls them (Q6, decided).
8. New parameters: spring stiffness, ρ; superimposed mass after Q3.
9. Effective modal mass and participation, after Q2, with dφ/dp by Nelson's method.
10. Missing tests on existing cells: profile-seed adjoint, shell seeds on the basis path,
    profile seeds on buckling and P-Δ.
11. HVPs (step c): forward over adjoint for compliance, `:u`-row combinations (drift) and
    deflection rows; checked against differences of the adjoint gradient and for symmetry.

## 5. The boundary: what Asap differentiates and what the engine owns (area F, step d; proposal)

Status: proposal, awaiting the user (decisions D-a and D-b below). Sections 2.3 and 2.4
item 5 are superseded by this section once decided.

### 5.1 What Asap differentiates

Analysis outputs with respect to model inputs, at the current design, exactly (implicit
differentiation of the linear, eigen and P-Δ problems; element and load kernels evaluated
once in dual numbers). One input mechanism: a `ParameterSeed` is a direction in input
space (node coordinates, frame section E, G, A, Ix, Iy, J, Ay, Az, ρ, shell thickness, E,
ρ, spring stiffness, load magnitudes and TributaryLoad profiles, the floor factor α), in
SI numbers. A design variable is a seed or a weighted sum of seeds. One set of
element-level terms, read in two directions:

| Output | Forward (few seeds) | Adjoint (few outputs, every seed) |
|---|---|---|
| u, U (case and basis path) | `displacement_tangent` | `displacement_adjoint` |
| recovery rows D = R·U + C (every row kind) | `demand_tangent` | `demand_adjoint` |
| compliance c_b = F_bᵀu_b | (from `demand_tangent`) | `compliance_gradient` (no solve) |
| floor stiffness S | `condense_floor_tangent` | `condense_floor_adjoint` |
| modal λᵢ, φᵢ | `mode_shape_tangent` | `modal_tangent` (λ; already adjoint form) |
| buckling λᵢ | — | `buckling_tangent` (adjoint form) |
| P-Δ u | `pdelta_tangent` | `pdelta_adjoint` |
| strip_split loads | `strip_split_tangent` | not needed (few vertices, many loads) |

Refused, loudly: clustered eigenvalues (only sums,
`modal_cluster_tangent`), tilted-floor coordinate seeds, seeds along a `:cut` side's
normal, topology changes (mesh, profile segments opening or closing, member releases).

### 5.2 What the engine owns

- The map from design variables to seeds: a catalogue section's continuous properties
  (A, I, J as functions of depth or thickness), a layout move as node-coordinate seeds
  (with area D's fixed-connectivity mesh moves), superimposed mass as a ρ seed (Q3).
- Derived outputs: drift as `:u`-row combinations over the storey height (Q1); effective
  modal mass from φ and M (Asap function after the r convention is answered; Q2).
- Everything after the demands: utilization ratios, code checks, quantities and carbon,
  the governing-check maximum (active set or KS aggregation), implicit differentiation
  through the sizing fixed point, and snapping to discrete catalogues.
- Floor load and floor recovery derivatives, if ever needed (Q6).

### 5.3 D-a: how slot code receives derivatives (§2.3)

Recommended: **the explicit seed API above is the boundary; no ForwardDiff `Dual` method
on the analysis entry points and no ChainRules rules.** Slot code builds seeds from its
design variables, calls the tangent (few variables) or adjoint (few outputs) function,
and applies the chain rule itself (∂objective/∂D from the slot, then `demand_adjoint`
with W = ∂objective/∂D). Reasons: a `Model` is a mutable Float64 structure, so a `Dual`
entry point would need a second model type or a copy per call (a second mechanism); the
seed API already picks the cheaper direction per request, which a `Dual` wrapper hides
(forward only) and an `rrule` hides the other way (reverse only); and it keeps
provenance hashes and the factor cache Float64-only with no dispatch at the boundary.
Cost: slot code writes its own chain rule (one line per output kind with the adjoint).
Alternative: a ChainRules `rrule` for `demands!` later, only if an AD-driven optimizer
needs it, built on `demand_adjoint` (no new physics).

### 5.4 D-b: Hessian–vector products (§4.3 item 11)

The plan asks for forward-over-adjoint HVPs for compliance, drift (`:u` combinations) and
deflection rows. For J = wᵀu with K u = F and seeds j and a direction v:

    H_jv = dλ_vᵀ r_j + λᵀ (∂_v r_j − dK_j du_v),   K λ = w,   K dλ_v = −dK_v λ,
    r_j = dF_j − dK_j u,  du_v = K⁻¹ r_v,

so one HVP costs two extra back-substitutions on the held factor plus, per seed, the
second derivative ∂_v r_j of the element terms. That last term is the new part: every
dual entry (31 `_tangent_number(value, part)` call sites in `sensitivity.jl`,
`recovery_map.jl`, `eigen_sensitivity.jl`, `pdelta_sensitivity.jl`) builds a first-order
dual from a Float64 model value, and the scratch types, `::Float64` asserts and
`Matrix{Float64}` conversions assume first order. Nested duals need the seed index to
carry the direction v as an inner tag, every call site to lift its value with v's part,
and the partial extraction to keep the inner dual. The kernels themselves need no change
(they are generic in T). Estimate: about 300 changed lines across the four files, the
Float64 path bitwise unchanged (snapshot), each call site covered by a second-order
kernel test against BigFloat differences, and the HVPs checked against differences of
the adjoint gradient and for symmetry. Recommended: do it as its own piece after the
area F merge, since it touches every derivative entry point and its review is separate
from this one. The alternative is to do it on this branch before hand-back.
