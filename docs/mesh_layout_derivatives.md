# Layout derivatives for meshed slabs (design note, no code)

Area D of the Asap production review, 12 Dec 2026, written for area F's "derivatives
complete" deliverable (`engine/docs/asap_review_plan.md`, step 5, "With area D, a design
note first"). Status: **proposal for review**. Nothing here is built.

## 1. The question

A layout parameter `p` moves geometry that the slab mesh must follow: a column's size
(c1, c2, so its face and stiff patch), a column's position, a bay width, the slab edge,
a design-region seam (0037 D220). The engine wants `dJ/dp` for outputs `J` (deflection,
drift, a cut force, compliance) to size layouts on continuous domains (framework design
rule 6), forward or adjoint, by the same element-level terms as every other derivative.

The mesh is a map from geometry to (topology, node positions). **The topology is
piecewise constant in `p` and has no derivative.** Node positions can be made smooth.
So the derivative is defined on a fixed topology. Node coordinates carry it, and the
mesh is rebuilt only when a fixed topology stops being acceptable.

## 2. What already exists

- **Coordinate seeds.** `ParameterSeed(nodes = [node => (dx, dy, dz)])` gives
  d(position)/dp per node (`sensitivity.jl`). `displacement_tangent` and
  `displacement_adjoint` differentiate `ShellTri3` stiffness through node coordinates
  (`_dK_element(::ShellTri3, …)` dual-evaluates the kernel at seeded positions).
  Geometry-dependent loads (`AreaLoad` on shells) move with node seeds without being
  listed. `condense_floor_tangent` takes coordinate seeds on horizontal floors.
- **Moving a mesh.** `update!(model; geometry = true)` recomputes element geometry from
  moved nodes and keeps the symbolic factor (A-61 A0, `test_shell_geometry_update.jl`).
- **The quality test.** `shell_shape_ok(elem, min_angle)` is false for an inverted
  triangle or an angle under `min_angle` (A-61 A1).
- **Remeshing one region.** `remesh_region(chain, …)` re-triangulates inside a fixed
  chain of Nodes (A-61 A3). The approved A-61 mechanism (deci-d99d1805; 0037 D223)
  moves zone and band nodes on a resize and remeshes one zone when a triangle fails the
  shape check (inverted, or under 20°: user, 10 Dec 2026, A-61 answer 2).
- **Determinism.** A mesh depends only on its inputs, not their order (area D,
  `test_mesh_claims.jl`). A rebuilt zone is reproducible, so a derivative taken after
  a remesh is reproducible too.

So the only missing piece is **dX/dp for every node**: how interior nodes move when
the boundary moves.

## 3. The node map: linear in the boundary, weights frozen at mesh time

Split the nodes of a region (a zone, the edge band, or a whole slab) into
**boundary nodes** `b`, which the geometry places (column face and patch corners,
outline, seams, constrained lines), and **interior nodes** `i`, which the mesher made.
The proposal is one rule:

    X_i(p) = W X_b(p),        W fixed when the region is meshed

`W` is a sparse matrix of weights. Each row is a partition of unity (rows sum to 1),
so a rigid translation of the boundary translates the interior. Then:

- **The primal move and the derivative are one operation.** A resize moves `X_b`, and
  `X_i = W X_b` places the interior. The derivative is `dX_i/dp = W dX_b/dp`. No
  separate derivative code is needed, and the tangent is exact for what the primal
  does.
- **Second derivatives come free:** `d²X_i/dp² = W d²X_b/dp²`. The Hessian-vector
  products of area F (drift, deflection, compliance) need only the boundary's second
  derivative, which is zero for the usual straight edges and corners moving linearly
  with c1, c2 or a bay width.
- **Frozen weights make the map exactly linear.** Recomputing weights at each `p`
  (smoothing, a Laplacian on moved positions) makes `W` depend on `p`. The derivative
  then needs `dW/dp`, and FD and tangent drift apart.

Which `W`:

1. **Zones (column zones, the edge band): the exact straight-line ring map the user
   approved** (A-61 answer 3, 10 Dec 2026: "exact straight-line map of the ring
   between column face and the zone's fixed outline; no smoothing"). Each ring node
   lies on a segment from a point on the moving inner loop (the column face or patch
   outline, at a fixed parameter along its edge) to a point on the fixed outer loop. It
   keeps its fraction `t` along that segment. Each row of `W` then has at most four
   non-zeros: the two ends of the inner edge and the two ends of the outer edge. This
   is a special case of the rule, written in closed form.
2. **Any other region that must move:** mean-value coordinates of each interior node
   with respect to the region's boundary loops (Floater 2003; Hormann and Floater 2006
   for nested loops), computed once at mesh time and frozen. They are linear,
   reproduce affine motions exactly, and need no solve. Harmonic weights (a graph
   Laplacian on the fixed connectivity, `W = −L_ii⁻¹ L_ib`) are the alternative. They
   cost one factor per region and give a smoother interior, but `W` is dense in each
   row.
3. **The interior mesh does not move** (0037 D223: fixed seams; the interior is never
   remeshed after the first build). Its rows of `W` are empty. A parameter that moves
   the interior mesh (a bay width) needs a whole-slab region under option 2.

Which loops a node maps to is fixed at mesh time with `W`. A node on a seam between two
regions is a boundary node of both, placed by the geometry, never by either region's
`W`, so regions stay conforming as they move.

## 4. The chain

For a layout parameter `p`:

1. The engine's geometry rule gives `dX_b/dp` (for a column zone, how the face and
   patch corners move with c1, c2). This is engine-side and analytic.
2. Asap forms `dX_i/dp = W dX_b/dp` and builds `ParameterSeed(nodes = …)` for every
   node with a non-zero row. This is a sparse product.
3. Forward mode: `displacement_tangent` with that seed, one back-substitution per
   layout parameter. Adjoint mode: one adjoint solve per output gives
   `λᵀ (dF − dK u)` for each seed. With many layout parameters and few outputs, form
   the **node-coordinate gradient** `g = ∂J/∂X` once (3 seeds per moving node, all from
   the same λ) and contract: `dJ/dp_k = g_bᵀ dX_b/dp_k + g_iᵀ W dX_b/dp_k`. The adjoint
   cost does not grow with the number of layout parameters.
4. Region reads (0037 D220) need no extra term. Region membership is topology (fixed),
   and region areas and cut lengths are functions of node positions that move with the
   seed.
5. Floor condensation: `condense_floor_tangent` with the same coordinate seed.

Each output then has an exact derivative of the discrete model at the current
topology, from the existing element terms read in either direction (area F's rule: no
copy of the physics per mode).

## 5. When the topology must change

Re-mesh only past a quality limit, as A-61 already does. Each move is checked with
`shell_shape_ok(·, deg2rad(20))` over the moved triangles. A failure rebuilds that zone
with `remesh_region` inside its fixed chain, and its `W` is recomputed for the new
connectivity.

Consequences the engine must handle:

- **`J(p)` is piecewise smooth.** At a remesh it jumps by the change in discretization
  error (of the order of the D209 convergence tolerance). Its derivative is valid on
  each side. An optimizer must treat a remesh as a restart point, not take a gradient
  across it.
- **The distance to the next remesh can be predicted.** The smallest angle of each
  moved triangle is a smooth function of `X`, so `d(angle)/dp` follows from the same
  `dX/dp`. The step at which the first triangle reaches 20° (or inverts) is a move
  limit: a step bound, not a penalty, in the continuous sizing loop.
- **Hysteresis.** The mesh depends on the resize history (accepted in 0037 D223). A
  derivative is of the current mesh. Two designs at the same `p` reached by different
  paths may have different meshes and slightly different `J` and `dJ/dp`, each exact
  for its mesh.
- **Exactness, stated plainly.** The derivative is exact for the discrete model at
  fixed topology (it matches central FD of `move + update!(geometry = true) + solve` to
  round-off, within one topology cell). It is not the derivative of the continuum
  response. The difference is the derivative of the discretization error, which shrinks
  with h as the error does (D209's mesh-convergence check bounds the error, not its
  derivative).

## 6. Mesh quality and conditioning near the limit

Dual evaluation of a triangle near inversion is exact but large, since `dK_e/dX` grows
like 1/area. The 20° limit keeps it bounded. How element accuracy and the derivative's
round-off behave between 30° (Ruppert's bound) and 20° has not been measured. Area F's
FD checks should include a zone moved close to the limit. If they lose digits there,
the limit is the place to tighten (a value item for the register, not a code change
here).

## 7. Pieces, when built (none now)

1. **`W` for zones**: the ring map as one Asap routine returning `W` (sparse) for a
   region, and `move_region!(nodes, W, X_b)`, which places the interior. It replaces the
   unbuilt A-61 A2 ("smoothing", replaced by the exact map in answer 3). Tests: a rigid
   boundary motion moves the interior rigidly (to round-off); an affine boundary motion
   moves it affinely; the primal `move_region!` equals `X_b + W ΔX_b` bitwise; the
   connectivity is unchanged.
2. **Layout seed**: `layout_seed(W, nodes_b, dX_b) -> ParameterSeed`. Test: tangent
   `dJ/dp` for a column-size parameter against central FD of the full primal path
   (move, `update!(geometry = true)`, solve), with the topology checked unchanged at
   both FD points. Adjoint equals tangent. A mutation (drop `W`, so the interior is
   held) must fail the FD test.
3. **Node-coordinate gradient**: one adjoint, every coordinate of every moving node.
   Test: against the tangent per coordinate; cost of one solve plus element dual
   evaluations, budgeted at the U-8 floor (about 32,000 ShellTri3).
4. **Move limit**: `d(min angle)/dp` from the same seed. Test: predicted against
   measured step to 20° on a growing column.
5. **Mean-value `W`** only when a parameter moves a region that is not a zone (bay
   width, slab edge). It waits for such a parameter.

Engine-side, not Asap: `dX_b/dp` from the geometry rules, the remesh-as-restart logic in
the sizing loop, and the move limit's use.

## 8. Open for the user

- Whether a parameter that moves the **interior mesh** (bay width, column position) is
  needed in M1–M3. If yes, option 2 is needed and the interior mesh can no longer be
  frozen after the first build (0037 D223). If no, layout derivatives cover column
  sizes and the slab edge band only.
- Whether the remesh-as-restart behaviour (a jump of the order of the D209 tolerance) is
  acceptable to the sizing loop, or whether a remesh should also re-run the step that
  caused it.
