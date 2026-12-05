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
| GravityLoad | end coordinates; section A; factor g (m/s²) | `_gravity_w`, `_q_local_udl` |
| PointLoad | end coordinates; P (N, 3-vector) | `_q_local_point` |
| TributaryLoad | end coordinates; pressure (Pa) | `_q_local_trib` |
| AreaLoad on shell nodes | node coordinates; pressure (Pa) | `_shell_frame`, `_shell_pressure_per_node` |
| SelfWeight | as AreaLoad, plus shell thickness t (p = ρ g t) | as AreaLoad |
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
    magnitude, position, widths, breakpoints, direction, and the element's length
    (with A and ρ for GravityLoad); for AreaLoad, also its SelfWeight g and each
    shell's area.
  - Entries are compared one by one, so no two different loads can collide.
  - It catches a load changed after it was assembled, a load moved to another
    element, and an AreaLoad's shells replaced.
  - Recording also bumps a load generation. The linear `solve!` paths copy it when
    they write `model.u`, so `u` from an earlier assembly throws: for example after
    `update!(model; loads_only = true)` without `solve!`, or after a non-linear or
    rigid-link solve.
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
- SelfWeight under a thickness seed in three cases. `SelfWeight` stores g, and
  dp/dt = ρ·g holds only while the stored pressure equals ρ·t·g of every one of its
  shells at their current t and ρ.
  - The stored pressure no longer equals that. For example, t was changed after the
    load was built (a stale load), or the load was factored in place (pressure ×
    factor). A load-factored SelfWeight cannot be differentiated with respect to t.
    An `AreaLoad` rebuilt through the keyword constructor (as menegroth's load
    patterns do) is a plain pressure: thickness seeds do not reach it.
  - The seed does not move ρ·t of every shell by the same amount (the load has one
    pressure).
  - The load was later set to distribute to beams (its tributary loads carry the
    pressure only).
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
