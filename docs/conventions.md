# Asap conventions: axes, degrees of freedom, signs

Read from the code at `main` 12bdf6a (piece 0 of the production review, 11 Dec 2026).
Every statement cites the line that sets it; paths are under `src/` (file names are unique there except `types.jl` and `recovery.jl`, written with their folder). Where the code disagrees with itself, or a
convention is a trap for a caller, it is listed under **Findings** (§9); nothing is fixed
here. Area sessions check their code against this document; a change to a convention
changes this document in the same commit.

## 1. Units and global axes

- Every number inside Asap is a plain `Float64` in SI: m, N, Pa, kg, s, rad; moments N·m,
  stiffnesses N/m and N·m/rad (`Asap.jl:8-16`). Keyword arguments and seeds take SI numbers
  and refuse Quantities (`_si_number`, `Asap.jl:20-28`).
- Global axes X, Y, Z, right-handed. Gravity acts along −Z; Asap holds no value of g
  (a caller's gravity loads carry it, in N or Pa).
  Nothing in the solver assumes Z is up except the gravity loads and the default load
  directions below.

## 2. Degrees of freedom

- **Node:** six DOFs, in the order `(u_X, u_Y, u_Z, θ_X, θ_Y, θ_Z)`, global axes
  (`nodes.jl:5-19, 28-33`). Node `i` (its position in `model.nodes`) owns global DOFs
  `6(i−1)+1 … 6(i−1)+6` (`dof_indexing.jl:62-65`).
- **Fixity:** `node.dof[k] == true` means DOF `k` is **free**, `false` restrained
  (`fixDict`, `nodes.jl:52-60`: `:fixed` is all `false`, `:free` all `true`, `:pinned`
  translations restrained and rotations free). `:xfixed` restrains only u_X; `:xfree`
  frees only u_X. See finding C-8.
- **Frame element:** 12 DOFs, node `nodeStart` then `nodeEnd`, each in the node order above
  (`element.globalID = [start.globalID; end.globalID]`, `dof_indexing.jl:69`; local order
  "1-6 node i, 7-12 node j, each (u_x, u_y, u_z, θ_x, θ_y, θ_z)", `K.jl:326`).
- **Shell element (`ShellTri3`, `CompositeShellTri3`):** 18 DOFs, corner nodes 1, 2, 3 in
  the element's node order, each `[u, v, w, θx, θy, θz]` (`shell.jl:52`,
  `populate_globalID!`, `shell.jl:1052-1053`). The MITC3+ bubble rotations are local DOFs
  19–20, condensed out before assembly (`shell.jl:521, 672`).
- **Spring:** stiffness `[k_X, k_Y, k_Z, k_θX, k_θY, k_θZ]` on the node's six global DOFs
  (`spring.jl:58`); a 3-vector gives the translations only (`spring.jl:67-68`).
- **Rigid link:** the release tuple is per global DOF of the slave, in node order;
  `true` = released (the slave DOF stays independent), `false` = tied (`elements.jl:141-144`).
- **Floor condensation:** two in-plane DOFs per floor node along `(e1, e2)`; a full-floor
  vector has entries `2j−1` (e1) and `2j` (e2) for `nodes[j]`, nodes in first appearance in
  element order (`floor_condensation.jl:105-107`); the condensed `S` is in the order of the
  retained nodes as the caller gives them (`floor_condensation.jl:95`), row of a
  (node, axis) pair by `floor_dof_index` (`:765-768`).

## 3. Frame elements

### 3.1 Local axes

- Local x runs from `nodeStart` to `nodeEnd` (`_chord`, `utilities.jl:15`;
  `lcs!`, `utilities.jl:101-102`).
- Roll Ψ defaults to π/2 (`elements.jl`). One rule for every frame member (`_lcs_unit`,
  `utilities.jl`; `_frame_Λ`, also in `utilities.jl`, takes its rows from it, so `R`'s rows equal
  `element.LCS` bitwise). Review U-5, signed off by the user 12 Dec 2026. With
  h = ‖x × Z‖ (the sine of the angle from vertical):
  1. **h ≥ `FRAME_VERTICAL_BAND` = 1e-3**: z̄ = unit(Z − (x·Z)x), the upward direction in
     the vertical plane through the member (exactly +Z for a horizontal member).
  2. **h < `FRAME_VERTICAL_TOL` = 1e-6** (vertical): z̄ = unit(X − (x·X)x), global +X
     made normal to x (user, 12 Dec 2026: the same y for a column drawn either way).
  3. **In between**: `ArgumentError` naming the element (a column out of plumb by a
     geometry error, to be snapped, or a raking member, to be made steeper than the band).
  Then ȳ = unit(z̄ × x); y = cos Ψ·ȳ + sin Ψ·z̄, z = −sin Ψ·ȳ + cos Ψ·z̄. At Ψ = π/2:
  **y = z̄**, **z = x × y**.
- Consequences at the default roll (checked by `test/elements/test_frame_axes.jl`):
  - every horizontal member, in any plan direction: **y = +Z** exactly, z = x × Z;
  - every sloped member (rafter, sloped beam, brace), in any plan direction: y up in its
    vertical plane, z horizontal, so its `Iz` plane (bending in x–y) is vertical;
    rafter along +X at 30°: y = (−0.5, 0, 0.866); along +Y at 30°: y = (0, −0.5, 0.866);
  - vertical member: **y = +X** in either direction; z = x × X (+Y for x = +Z, −Y for
    x = −Z). A column within 1e-6 of vertical gets these, to O(h).
  - Rotating a model about Z leaves every local result of a non-vertical member unchanged.
    A column's axes do not turn with the model by themselves (its y stays on global X):
    for a grid at plan angle θ from X, the caller puts the column's y on the grid line with
    Ψ = π/2 + θ for x = +Z and Ψ = π/2 − θ for x = −Z (the roll is about x, so its sense
    flips with x).
  - Geometry derivatives (ForwardDiff duals) at a plumb column stay on rule 2 and are
    smooth; a finite move that tilts a plumb column by more than 1e-6 rad and less than
    1e-3 rad throws (a finite-difference step or an optimizer step included). A study that
    moves column tops in plan should rake them past the band or keep them plumb.
  Before U-5 (to f9ad7ab): z̄ = unit(x × Y) for every member, with a branch for members
  within 1e-6 of ±Y (y = +Z there), and columns had y = −X (x = +Z) or +X (x = −Z). A
horizontal member along −X had y = −Z, the local
  signs flipped across the ±Y branch (C-2), and a member sloping in the Y–Z plane had its
  strong axis horizontal (C-11).
- The 12×12 rotation `R` holds Λ (rows x, y, z in global components) on its four diagonal
  blocks (`_fill_R12!`, `Elements/utilities.jl`), so `u_local = R·u_global`.

### 3.2 Section properties and bending planes

- `Iz` is the inertia about local **z** and `Iy` about local **y** (keyword `Section`,
  B6 17 Dec 2026; the field was named `Ix` and documented as "strong axis" before,
  finding C-1 / audit N-1). The stiffness uses I3 = `Iz` for bending in the local **x–y**
  plane (displacement u_y, rotation θ_z) and I2 = `Iy` for the **x–z** plane (u_z, θ_y)
  (`_frame_local_K!`, natural modes `local_cartesian_to_natural!`,
  `natural_stiffness_*`). Which axis is strong depends on the member's orientation.
- Shear areas: `Ay` with the x–y plane (`Phi3 = 12EI3/(G·Ay·L²)`), `Az` with x–z
  (`K.jl:147-148`). Timoshenko only when both are finite (`section.jl:59`,
  `K.jl:162-168`). `Section` throws when one is finite and the other `Inf` (C-10, fixed
  in review step 3 area B).

### 3.3 End releases

Released local DOFs (condensed out of the fixed-fixed matrix, `K.jl:325-330`):
`:fixedfree` θ_y, θ_z at the end node; `:freefixed` at the start node; `:freefree` and
`:joist` both ends. Torsion is dropped member-wide (G·J = 0) for `:fixedfree`, `:freefixed`
and `:freefree`, kept for `:joist`, `:fixedfree_torsion`, `:freefixed_torsion`
(`elements.jl:24-30`, `K.jl:363-367`). Released members condense the same fixed-fixed
matrix as `:fixedfixed`, Timoshenko when the section has shear areas (step 3 area B; before,
released members were always Bernoulli–Euler): a propped plane is
12EI/((4 + Φ)L³)·[1 L −1; L L² −L; −1 −L 1], Φ = 12EI/(G·As·L²). Member-load fixed-end
forces and the recovered member-load fields of a Timoshenko member include the shear
correction and the carry-over (2 − Φ)/(4 + Φ) (`_q_release`, `fixed_end_forces.jl`), and
its span deflections use the Timoshenko shape functions, the released-end rotation of the
condensed stiffness and the shear sag (`_shape_sum`, `release_end_rotations!`,
`_add_shear_sag!`); step 3 area B; before, all of these were Bernoulli–Euler.

### 3.4 Eccentricity

`eccentricity = (e_start_f1, e_end_f1, e_f2, e_f3)` in m, local axes: axial offsets at the
start and end along **+x** at both ends, and one transverse offset along local y (`e_f2`)
and z (`e_f3`) for the whole member (`elements.jl:55-58, 93`). The member end moves as a
rigid arm, `u_member = u_node + θ × e` (`eccentricity_transformation!`, `K.jl:216-243`).
The axial offsets must be zero: `Element` throws at construction, and every path that uses
the offsets (stiffness, geometric stiffness, mass, recovery) throws through `_offset_Te!`
if the field is set afterwards (C-9, fixed in review step 3 area B). The element keeps its
node-to-node length, so a member with axial offsets is not defined until rigid end zones are.
Since U-5 local y is up (in the member's vertical plane) for every non-vertical member at
the default roll (§3.1), so `e_f2 > 0` is an upward offset in any plan direction; before
U-5 its sign depended on the direction.

### 3.5 End forces (`element.forces`)

`forces = R·(K·u_e + Q)` (`post_process_elements!`, `postprocessing.jl:89-102`): the
12 forces the nodes apply **to the element**, in local axes, in DOF order. `Q` is the
fixed-end force vector in global axes (`elements.jl:87`); the assembled `Pf` enters the
system as `S·u = P − Pf` (`reactions!`, `postprocessing.jl:39, 56`). `axial_force =
forces[7]`, the end-node axial force: positive in tension (`utilities.jl:201-203`).

On a second-order state (`solve_pdelta!`; register A-469, user decision 16 Dec 2026) the
end forces are those of the matrix solved, `forces = R·((K + K_G,e)·u_e + Q)`, with
`K_G,e = geometric_stiffness(element)` from the axial force `N(u) = −forces[1]` of the
state (the K_G of the state; `K_G,e` has no axial row, so `forces[1]` is the same). They
stay in the undeformed member axes: the shears carry the P·Δ/L share, and the end forces
meeting at a node balance its load (and reaction) to the P-Δ residual.

### 3.6 Internal forces (`P, Vy, Vz, T, Mz, My` at a station x from the start node)

Set by the one kernel `_internal_forces_Ku!` (`force_analysis/recovery.jl:116-147`). With f̃ the start-end
forces on the element (local; on the offset line for an eccentric member, `force_analysis/recovery.jl:85-88`):

    P = −f̃₁,  Vy = f̃₂,  Vz = f̃₃,  T = −f̃₄,  Mz = Vy·x − f̃₆,  My = Vz·x + f̃₅

(`force_analysis/recovery.jl:90, 128-141`), plus each member load's field (`accumulate_force!`,
`load_contributions.jl:174-200`). From the free body of `[0, x]`:

- `P` > 0 is tension.
- `T` is the right-hand torque about +x acting on the +x face.
- `Mz` is the moment in the **x–y plane** (vector along local z) and `My` in the **x–z
  plane** (vector along local y). Both are **positive with tension on the negative face**:
  `Mz` > 0 puts the −y fibres in tension, `My` > 0 the −z fibres. With local y = +Z (a beam
  along +X or ±Y at Ψ = π/2) `Mz` is sagging-positive. See C-1, C-3.
- `dMz/dx = Vy`, `dMy/dx = Vz` (`Mz = Vy·x − f̃₆`, and `VLine` = −∫w with `MLine` its
  integral, `force_functions.jl`). So `Vy` > 0 is the shear acting along −y on the +x face.
- Recovery rows `:P … :My` use the same kernel (`recovery_map.jl:22`). End forces are the
  rows at ξ = 0 and 1.
- Second order (A-469): with `K_G,e` in f̃ as above, the moments add the P-δ moment of the
  free body about its deformed section, `Mz += N·(Dy(x) − Dy(0))`, `My += N·(Dz(x) − Dz(0))`
  (`Dy`, `Dz` the member deflection, `_deflections!`), so both ends equal the end forces
  and `dMz/dx = Vy + N·Dy′`. `ElementInternalForces(element, model)` does this on a
  `solve_pdelta!` state, recovery rows on a factor whose K_G is
  `assemble_geometric_stiffness(model)`. `ElementInternalForces(element, model, loads)`
  (a load subset, node fields) is second-order there too and accepts only the solved loads
  (A-707); on a linear state any subset.

## 4. Shell elements

### 4.1 Element frame and normal

`_shell_axes` (`shell.jl:285-310`, function at `:291`): x̂ along edge 1→2; ẑ = x̂ × (p₃ − p₁), normalised (the
normal); ŷ = ẑ × x̂. So the normal follows the node winding: counter-clockwise seen from
+Z gives ẑ = +Z (`shell.jl:58`). Each element has its own x̂, so neighbouring elements have
different in-plane axes. The 18×18 `R` rotates each node's six DOFs by the same 3×3
(`_build_transformation!`, `shell.jl:851-875`).

Winding from the built-in meshers: every triangle of `Shell` (structured and
Ruppert paths) and `remesh_region` is counter-clockwise seen from +Z, so a horizontal floor
has ẑ = +Z. The outline and the chain may be given in either orientation. Each mesher's
output passes `_check_counterclockwise` (`mesh_refinement.jl`), which throws naming the
first triangle that is not (C-6, closed in area D).

Minimum angle (area D, user decision 13 Dec 2026, Q3; register A-65(b) closed): the
structured mesh of a feature-free rectangle has 45° (right isosceles triangles on square
cells); every other `Shell` mesh is Ruppert refinement (`DT.refine!`, `min_angle = 30°`),
uniform at `target_edge_length` or graded to `refinement_edge_length`, so 30° holds away
from input angles under 60°. Near a smaller input angle with a Node close to its apex, or
in a gap narrower than the mesh can resolve, it throws naming the Node or the gap.
`remesh_region` throws under the caller's `min_angle`.

Regions and patches (area D, user decisions 12 Dec 2026): a `ShellRegion` (polygon, holes,
`id`, `family`) and a `ShellPatch` outline are mesh edges. `region_triangles` gives each
family's region per triangle, read by vertices (centroid only when all three are on the
outline), after checking 0037 D220's four assertions; vertices are matched by coordinate
(the snap), not by id. Nested patches: the smallest containing patch sets the section;
a partial overlap throws.

### 4.2 Resultants

Centroid resultants `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` in N/m, N·m/m, N/m, in the
element's **material frame** (A-497, user decision 16 Dec 2026; `_material_frame`,
`_resultant_rotation` in `shell.jl`, `recovery_map.jl`, `shell_forces/types.jl`). The
frame: z on the side of `reference_normal` (default +Z), x the projection of
`material_axis` (default global X) onto the element plane, y = z × x; `material_axes(el)`
returns it. On a floor with the defaults it is global X, Y, Z for every element,
whatever the node order. A wall passes its own `reference_normal` (horizontal) and,
where X is normal to it, `material_axis`; a read where the frame is undefined refuses,
naming the keyword. Prescribed membrane forces (`solve_buckling!`,
`geometric_stiffness`) are read in the same frame. Below, x, y, z are this frame's:

- curvatures κxx = ∂θy/∂x, κyy = −∂θx/∂y, κxy = ∂θy/∂y − ∂θx/∂x (`_Bbmat!`,
  `shell.jl:376-389`), i.e. u = z·θy, v = −z·θx, so ε = ε₀ + z·κ;
- **Mxx > 0 puts the +z face in tension** (`ShellInternalForces` docstring; pinned by
  `test_shell_resultant_signs.jl`; surface stress
  σ_top = N/t + 6M/t² at z = +t/2). With ẑ = +Z
  (a floor with the default reference_normal) shell moments are **hogging-positive**. See C-3.
- Qxz > 0 acts along +z on the +x face (`shell_forces/types.jl`, `ShellInternalForces` docstring, `Qxz` field).
- **One frame for rows (G-3, A-497).** Recovery rows take `k = 0`, the material frame;
  the plan-axis rows `k = 1` of step 4 area C were deleted with it (they took z from
  the node order and switched X to Y silently on steep planes). Point reads sum rows of
  neighbouring elements directly. N and M rotate as tensors, Q as a vector, M and Q
  flip with the side (`_resultant_rotation`); the element axes (x̂ along edge 1→2) and
  `Br` stay internal.

## 5. Loads

- `NodeForce` [F_X, F_Y, F_Z] (N) and `NodeMoment` [M_X, M_Y, M_Z] (N·m), global
  (`loads.jl:15, 35`).
- `LineLoad` [w_X, w_Y, w_Z] (N/m), global, along the whole member (`loads.jl:52`).
- `PointLoad` [P_X, P_Y, P_Z] (N), global, at `position` ∈ (0, 1) × length from the start
  node (`loads.jl:89-102`).
- `TributaryLoad`: intensity `widths[i]·pressure` at normalised `positions[i]`, along unit
  `direction` (default (0, 0, −1)) (`loads.jl:107-154`); distributed moments are global,
  per length per Pa (`loads.jl:154`).
- `AreaLoad` on shells: `pressure` (Pa) per true (sloped) area along `direction`, default
  −Z (`loads.jl:237-254`).
- `strip_split`: `pressure` in Pa acting along −z; cell outline in either winding; edge `i`
  runs from vertex `i` to `i + 1` (`strip_split.jl:198-222`).

## 6. Results

- `model.u`: global DOFs (m, rad); `node.displacement` its six entries
  (`postprocessing.jl:68-79`).
- Reactions: **the force the support applies to the structure**, at restrained DOFs only,
  `(Gᵀ((S + K_G)u − (P − Pf)))[d]` (`postprocessing.jl:34-45`, recovery row `:reaction`,
  `recovery_map.jl:20`).
- Spring force row: the force the spring exerts on the structure, −k·u
  (`recovery_map.jl:21`).
- Deflection rows: k = 1–3 global X, Y, Z; 4–6 local x, y, z (`recovery_map.jl:23`).

## 7. Rigid links and condensation

- Rigid link, slave B tied to master A: u_B = u_A + θ_A × r_AB, θ_B = θ_A, with
  r_AB = position_B − position_A (`rigidlink.jl:16, 56`).
- Floor condensation axes: a horizontal floor uses e1 = X, e2 = Y, normal Z exactly; a
  tilted planar floor takes the best-fit normal n, e1 = X projected on the plane (Y if X is
  nearly normal), e2 = n × e1 (`floor_condensation.jl:26-34`).

## 8. Where a caller converts

The engine's core convention (framework §16.2, member forces: z = +Z for a horizontal
member, y = z × x, My sagging-positive, Mz tension at −y) differs from Asap's frame
convention; MenegrothAnalysis converts once at the boundary (`core_forces`,
`analysis/MenegrothAnalysis/src/floor_response.jl:55-71`). Proposal 0037 converts shell
moments (hogging-positive) for Wood–Armer (sagging-positive) once, at the boundary.

## 9. Findings

None of these is fixed in piece 0. "Silent" means it can change a reported number without
an error.

| Id | Finding | Where | Silent? |
|---|---|---|---|
| C-1 | **Frame moment names disagree with the kernel.** `ElementInternalForces` documents `My` as "Bending moment about local Y" and `Mz` as "about local Z", but the kernel builds `My` from `Vy` and f̃₆ (the x–y plane, vector along local z) and `Mz` from `Vz` and f̃₅ (vector along local y). The section names follow strength, not axes: `Ix` (strong) is the inertia about local z, used for u_y, and is the one `My` deflects with (`displacements.jl:78`). **Fixed (step 3 area B): the field docs name the plane and the moment vector, sign and dM/dx. Since A-710 the names follow the moment vector: `Mz` is the x–y-plane moment (vector along z, with `Vy`, `Iz`), `My` the x–z-plane one; the names in this row are those before A-710.** | `force_analysis/recovery.jl:15-18` vs `force_analysis/recovery.jl:90, 139-140`; `section.jl:12-13` vs `K.jl:346, 358-360` | no, if a caller reads the kernel; yes for a caller who trusts the docstring |
| C-2 | **Local axes jump at the Y-aligned branch.** Off the branch, a horizontal member has y = sign(x_X)·Z; on it (within 1e-6 of ±Y), y = +Z. A member 1e-5 rad off +Y towards −X has y = −Z, the same member 1e-7 rad off has y = +Z. Global results are unchanged; every local-frame output (signs of `Vy`, `My`, `Vz`, `Mz`, the meaning of `e_f2`, `e_f3`) flips. Production bar 3 (invariance under rotation) fails for local outputs. **Fixed (step 3 area B, U-5): one rule, no ±Y branch; horizontal members have y = +Z in every direction.** | `utilities.jl:68-84`, `R.jl:15, 30-46` | yes, for a caller reading local results of a member near ±Y |
| C-3 | **Frames and shells use opposite moment signs.** Frame `My`/`Mz` > 0 puts the negative local face in tension; shell `Mxx` > 0 the +z face. With y = +Z for a beam and ẑ = +Z for a slab, a beam's sagging moment is positive and a slab's sagging moment is negative. | `force_analysis/recovery.jl:139-140`; `shell_forces/types.jl:80-81`, `shell.jl:376-389` | no, each is documented; a trap for any read that combines a beam and a slab (0037 strip / T-beam reads) |
| C-4 | Shell docstrings name moment axes without sign: `Mxx` "about local Y axis" (true: its vector on the +x face is +y), `Myy` "about local X axis" (its vector on the +y face is −x). **Fixed (step 4 area C): each field's docstring gives its integral (∫z·σ dz), the face in tension and the moment vector; `test_shell_resultant_signs.jl` pins Mxx, Myy, Mxy against Kirchhoff fields, the cantilever-strip test pins Q.** | `shell_forces/types.jl:71-72` | no |
| C-5 | Shell resultants are in each element's own frame (x̂ along edge 1→2). A point read that averages or weights centroid rows across elements adds components in different axes unless it rotates them first. | `shell.jl:285-310`, `recovery_map.jl:24` | yes, for a caller that sums `Mxx` rows of neighbouring elements (interface gap G-3). **Fixed (step 4 area C) with plan-axis rows `k = 1`; replaced (A-497): every resultant output is in the material frame, one frame per plane and keywords, `k = 1` deleted; `test_recovery_map_shell_plan.jl` (relisting corners, reversing them, turning the model, mirror symmetry), `test_material_orientation.jl` (rigid rotation into a wall).** |
| C-6 | **Closed (area D, 12 Dec 2026).** The shell normal is the winding. Every mesher's output is checked counter-clockwise from +Z and a reversed triangle throws, naming it; `Shell` accepts an outline in either orientation. `Shell(points, triangles)` was deleted with mesh_adapters (D13); a caller building `ShellTri3`s directly sets each normal by its node order. | `mesh_refinement.jl` `_check_counterclockwise` | no |
| C-7 | The closed-form member-load fields take the transverse load as positive along **−y / −z**, while the axial field takes +x: `_to_local_flip_yz` negates the y and z components only. The results are consistent; the sign flip was hidden in a helper named "rotate to local". **Fixed (step 3 area B): renamed `_to_local_flip_yz`, docstring states the flip and why.** | `force_analysis/types.jl:13-20`; `load_contributions.jl:193-199`; `displacements.jl:74, 103, 221` | no |
| C-8 | `Node` docstring calls `dofs` "DOF fixities", but `true` means free (and `:xfree` frees only x while `:xfixed` restrains only x). **Fixed (step 3 area B): docstring says `true` = free and spells out the symbols.** | `nodes.jl:10` vs `nodes.jl:52-60` | no (a caller passing a Bool vector by the docstring gets the supports inverted, which is loud only if it leaves a mechanism) |
| C-9 | Axial eccentricities are accepted by the stiffness (`Te` uses `e_f1_1`, `e_f1_2`) but refused by force and deflection recovery. **Fixed (step 3 area B): refused everywhere, one check (`_offset_Te!`) and the constructor.** | `K.jl:216-243` vs `force_analysis/recovery.jl:65-73` | no (recovery throws) |
| C-10 | Timoshenko needs both shear areas finite; with one finite the stiffness silently uses Bernoulli–Euler in both planes. **Fixed (step 3 area B): `Section` throws on one finite shear area.** | `K.jl:162-168`, `section.jl:59` | was yes |
| C-11 | **The strong axis of a member near the Y–Z plane lies flat.** The rule takes its reference from global Y (z̄ = x × Y), so for any member sloping in the Y–Z plane x × Y is horizontal and local y = ∓X: `Ix` (strong) then bends in the horizontal plane. A rafter along Y at any slope, or a beam along Y with a slope of 1e-5, gets its strong and weak axes swapped relative to the same member along X. The stiffness is wrong, not only the signs. MenegrothAnalysis is protected (it accepts only exactly horizontal members and checks local y = ±Z, `floor_model.jl:117-119, 131-136`). **Fixed (step 3 area B, U-5): the reference is the vertical plane through the member; a member within θ_band = 1e-3 of vertical (and not within 1e-6) throws.** | `utilities.jl:68-84`, `R.jl:25-47` | **yes** |
