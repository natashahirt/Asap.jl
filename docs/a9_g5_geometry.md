# A-9 G5: geometry derivatives through the basis tangents (for menegroth 1.9h step (c))

Approved 8 Dec 2026 (user: base `integration/phase0`; G5c is the derivative of Asap's own profile). The user chose this ("Build it in Asap first") after the 1.9h(c)
critic found that menegroth's floor service returned ∂(force)/∂(span) = 0. It kept
the nodes at their values, so a span derivative silently lost its main part. On the
crossed beams, ∂My/∂Lx was 0 against a central difference of about 0.019.

**Where it sits.** This is an Asap routine at the analysis boundary (framework §16.2). It
covers only the functions 1.9h calls (A-8 rule 1):
- `displacement_tangent` and `demand_tangent` (basis methods);
- `strip_split`'s loads.

It extends the existing `ParameterSeed` mechanism (its `nodes` seeds) and adds no new
one.

**Base.** Branch `a9/g5-geometry` from `integration/phase0` (ddd7064). `strip_split`
and the sensitivity code there differ from Asap main (046ed6c) by A-47 3b-5 to 3b-8:
- `TributarySplit.node_loads`;
- `pressure_seed`;
- `TributaryLoad` moments;
- the lever rule.

## What holds today

| Function | Node seeds |
|---|---|
| `displacement_tangent` (basis) | Supported. dK_e and dF_e come from dual end positions (`_frame_dual_ends`). A Y-aligned member refuses a transverse move of one end only. |
| `demand_tangent` | Refused: "geometry seeds move the member axes and lengths". |
| `TributaryLoad` under a node seed | Its `positions` (normalised) and `widths` (m) are held fixed while L moves. Correct for the load as given, but the split's widths also depend on the geometry. |
| `strip_split` | Float64 only. No derivative of its profile with respect to the outline. |

## G5a. `demand_tangent` with node seeds (frame `Model`)

dD = R·dU + ∂/∂p [R(p)·U + C(p)] at fixed U. A member-force row at station x = ξ·L of
element e has the value `row(K_e(p), Λ_e(p), L_e(p), loads_e(p); u_e)`. It is linear in
u_e and in the load magnitudes.

**Build:** evaluate that row once in dual numbers carrying the seed:
- dual end positions give the dual K_e, Λ_e and L_e;
- dual loads at dual geometry;
- the same kernels as `_member_row` (`_internal_forces_Ku!`, `accumulate_force!` for each
  load type, `ElementProps`), made generic in the number type. Today they are typed
  `Float64`.

This replaces, for any seed that touches the element, the current split into the
dK_e·u_e kernel plus `_load_field_partial`. It equals that split when no node moves
(test). Reaction rows are already exact through `_basis_tangent_rhs`, which takes node
seeds.

## G5b. `TributaryLoad` profile seeds

`ParameterSeed(; loads = [trib => (; pressure = dp, positions = dpos, widths = dw,
moment_positions = dmpos, moments = dm)])`: a `TributaryLoad` seed may be a NamedTuple
carrying any subset of these, the derivative of its profile (`positions` and
`moment_positions` normalised, `widths` in m, `moments` m², each of the load's own
length) beside its pressure (Pa). A missing key is zero.
- `_dF_load` and the G5a row read them in dual numbers.
- A pressure-only seed (a scalar) stays valid and means `(; pressure = dp)`.

## G5c. `strip_split` differentiated with respect to its outline

`strip_split_tangent(outline, doutline, beams, axes, edge_types, pressure; holes, dholes)
-> Vector{Pair}` returns the `loads` seed entries for one outline direction:
- every beam load `trib => (; positions, widths, moment_positions, moments)` (G5b's
  NamedTuple, no pressure key);
- every zone node load `l => dvalue`.

It is the derivative of the profile `strip_split` returns, whose value it equals bit
for bit. It runs the same code in dual numbers with the bisection's decisions taken on
the values, so its nodes are the same nodes, moving with the geometry.
- Where the profile is exact (a rectangle along the axes, one or two axes), this is the
  exact derivative of the true load.
- Elsewhere it is the exact derivative of the profile Asap uses. That profile is within
  1e-4 of its peak of the true load, as for the value. State this in the docstring.

The edge types and the pieces' topology are held. A seed that changes which edges a
strip reaches (a degenerate cell) is outside the derivative. `strip_split`'s own
tolerance checks are what guard against it.

## Tests (each able to fail)

1. **G5a:**
   - against central differences of D, from re-processed models at ±h, for node
     moves: a span along a member, a transverse shift on a grid, and a skewed member;
   - members along ±X and ±Y;
   - every load type: UDL, point, gravity, tributary with moment;
   - closed forms:
     - a simple span under a UDL, dM_mid/dL = wL/4;
     - a point load at mid, dM/dL = P/4;
   - equality to the existing split with no node seed;
   - mutations: drop dΛ, drop dL in the station x = ξL, hold the load at the old
     geometry.
2. **G5b:**
   - a beam under a hand-made `TributaryLoad`, with profile seeds against central
     differences;
   - a scalar seed unchanged.
3. **G5c:**
   - against central differences of a re-run `strip_split` (with re-processed beams) on
     rectangles, one and two axes, every edge-type mix;
   - an L-shaped cell and a trapezoid, at the profile's own tolerance;
   - closed form for a square with all edges `:discontinuous`, two axes (each edge
     a/4 × a … triangle), d/da;
   - the value part bit for bit;
   - mutations: the bisection's decisions taken on duals, a dropped zone-load seed.
4. The speed gate unchanged for Float64 calls. The new kernels stay allocation-free
   per row where today's are.

## Out of scope

- Shells.
- `:deflection` rows (unchanged).
- `condense_floor`.
- A seed that changes the split's topology.
