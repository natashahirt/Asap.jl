# A-44: ShellTri3 and CompositeShellTri3 → MITC3+ (design note)

Status: **revision 2, signed off by the user 4 Dec 2026 (Q1–Q17); code starts after A-7.** Register item
A-44 (menegroth `engine/docs/open_items_register.md`), fixing the seventh zero-energy
mode of A-41(c). Revision 2 answers the critic's review of revision 1 (e941638):
findings B1, B2, S1–S5 and N1–N10 (where each is handled: §12). Written against Asap
`integration/phase0` at 85f4931; every `file:line` below is at that commit. A-7 is not
merged there, so the lines will move; the piece that lands rebases them.

**Decided by the user (4 Dec 2026), written in as decided:**
- MITC3+, not MITC3.
- **Q16, option (a):** keep the paper's d = 1/10,000 and accept the twist
  near-mechanism (§1.1). Single-node-attached triangles are rejected, and **that
  detection lands no later than MITC3+**: it is part of A-44 (a check that throws and
  names the triangle, §9.2), unless A-10's detection lands first. Regression test on
  the critic's fixture. The §9.2 expectations are rewritten so the A-41(c)
  moment-transfer regressions cannot pass with meaningless answers.
- The shear-recovery defect is its own register item, **A-45**, fixed by piece 4.

Q1–Q15 and the new Q17 carry the recommended answer, **signed off by the user 4 Dec 2026**
(§11). The user signs off the whole note.

**Where this sits in the frame.** This is Asap finite-element work (build-practices:
"Finite-element work lives in Asap"); it is not an engine slot. It replaces the
bending interpolation and the transverse-shear field of the two triangular shell
elements, the element-level static condensation that goes with them, and the shell
resultant kernel that A-8 piece 4 turns into recovery rows. No new engine mechanism:
one element formulation is replaced by another, and DSG3 averaging and (if Q3 says so)
the Lyly–Stenberg–Vihinen scaling are deleted, not kept beside it. **Asap-internal
novelty, stated explicitly (N8):** element-internal DOFs (the bubble rotations) that
are condensed at assembly and recovered afterwards from the corner DOFs are new to
Asap. They live inside the element kernels; nothing outside the element sees them.

**Sources.**
- **[2014]** Lee, Y., Lee, P.S., Bathe, K.J. (2014), "The MITC3+ shell element and its
  performance", *Computers and Structures* 138, 12–23. Corpus `source_id`
  `lee-lee-bathe-2014-mitc3plus`. Printed page = PDF page + 11.
- **[2004]** Lee, P.S., Bathe, K.J. (2004), "Development of MITC isotropic triangular
  shell finite elements", *Computers and Structures* 82, 945–962 (ref. [1] of [2014]).
  Corpus `source_id` `lee-bathe-2004-mitc3`. Printed page = PDF page + 944.
- Both are on menegroth branch `a44/corpus-mitc3plus` (09926c79, 8cc167f6). Pages
  below are **PDF page indices**. The text layers garble every display equation, so
  all equations here were read from page renders ([2014] pp. 2–5, 10, 12; [2004]
  pp. 2–3, 5–6, 8, 11–12).
- Everything marked *derived* is algebra on the papers' equations, not a statement in
  them, and each such point has a test in §9. Everything marked **ENGINEERING
  JUDGMENT** is a choice of ours that no source makes.

---

## 1. The defect and why MITC3+ removes it

A-41(c): a single `ShellTri3` has rank 11 of 12 outside its six rigid modes; the
bending + DSG3 shear part has rank 5 of 6. The extra null vector is

    θ = k·(x − xc, y − yc),  w = 0,  (θx, θy in the local frame)

Asap's bending is constant curvature (`_Bbmat!`, `shell.jl:376-386`: κxx = ∂θy/∂x,
κyy = −∂θx/∂y, κxy = ∂θy/∂y − ∂θx/∂x), which gives κ = (0, 0, k − k) = 0 for this
field. Its shear strain γ = (w,x + θy, w,y − θx) is linear and zero at the centroid,
and DSG3 averaged over three orderings (`_Bsmat!`, `shell.jl:394-404`) gives a constant
shear that does not see it.

This is exactly the **in-plane twisting mode** of [2014] (Fig. 4, PDF p. 3: twisting
"about the axis normal to the mid-surface at the barycenter … with zero transverse
shear strains at that point"). [2014] prescribes it on PDF p. 5 as
θx¹ = θx³ = θy¹ = θy² = 1/√12 and θx² = θy³ = −2/√12 for the triangle of Fig. 4(a)
(nodes (0,0), (L,0), (0,L), L = 1). With xc = yc = 1/3 that is θ = k·(x − xc, y − yc)
with k = −3/√12 at all three nodes (checked node by node). MITC3+ gives it stiffness
through the linear part of the assumed shear field, Eq. (16), with tying points (D),
(E), (F) offset from the barycentre by d in the natural coordinates (Table 1, PDF p. 3;
their Euclidean distances in (r, s) are d√5, d√5 and d√2). With d ≠ 0 "only the six
zero eigenvalues corresponding to the six rigid body modes are obtained", and with
d = 0 the twisting eigenvalue "is zero" (PDF p. 5). [2014] fixes d = 1/10,000 (PDF
p. 5).

### 1.1 What d = 1/10,000 leaves: a near-mechanism (critic B1; decided, Q16 (a))

MITC3+ removes the zero, but the twisting stiffness is O(d²) by design ([2014] Table 3,
PDF p. 5: 3.6928E+01 at d = 1/6 down to 1.3599E−05 at d = 1/10,000, for t/L =
1/10,000). [2014]'s reason for d (PDF p. 5) is that the twisting eigenvalue stays
"larger than the smallest eigenvalue of a bending mode". That was shown at t/L =
1/10,000 only. At building-slab thicknesses it does not hold:

- The twist stiffness scales like the membrane (∝ t), the bending modes like t³, so
  the ratio moves with (t/h)². Measured on one triangle (critic `crit_a44/twist.jl`,
  re-run for this note: vertices (0,0), (0.5,0), (0.2,0.45) m, E = 3×10¹⁰ Pa, ν = 0.2,
  κ = 5/6, condensed element without drilling): the twist eigenvalue is
  **1.05×10⁻⁹·λmax** at t = 0.2 m and at t = 0.02 m, against 2.9×10⁻³·λmax at
  d = 1/6. The smallest bending eigenvalue is 2.06×10⁻³·λmax (t = 0.2) and
  2.06×10⁻⁵·λmax (t = 0.02), so the twist is 4–6 orders of magnitude softer than
  every bending mode at slab thicknesses. The element condition number (λmax over the
  smallest non-rigid eigenvalue) goes from 489 (d = 1/6) to 9.55×10⁸ (d = 1/10,000) at
  t = 0.2.
- **Single-node fixture** (critic `crit_a44/single.jl`, re-run): that triangle,
  t = 0.2 m, node 1 fully fixed, nodes 2 and 3 free, a 100 N·m moment about local x
  at node 2: **θx₂ = 13.59 rad, w₂ = −2.038 m** at d = 1/10,000, against
  θx₂ = 1.156×10⁻⁵ rad at d = 1/6. A uniform pressure (10 kPa) does not excite the
  mode (w₂ = −3.464×10⁻⁶ m for every d).
- So in a mesh where the twist mode is restrained by neighbours (every conforming mesh
  tested in A-41(c)), nothing changes; where a triangle hangs from one node and a
  frame passes moment into it (the three A-41(c) fixtures in `test_mixed_model.jl:462,
  511, 614`), the answers are meaningless although the matrix is non-singular and the
  residual is at machine precision.

**Decision (user, 4 Dec 2026, Q16 option (a)):** keep d = 1/10,000 as the paper
"chooses and always uses" (PDF p. 5); reject single-node-attached triangles with a
check that throws and names the triangle, landing in A-44 (piece 2, §9.2) unless A-10's
detection lands first; regression test on the critic's fixture. d is not tuned.

---

## 2. The papers' formulation

### 2.1 MITC3 ([2004] §§2–4, restated in [2014] §2.1), for contrast

- Geometry, [2004] Eq. (1), PDF p. 3 (= [2014] Eq. (1), PDF p. 2):
  x(r,s,t) = Σᵢ hᵢ xᵢ + (t/2) Σᵢ aᵢ hᵢ Vₙⁱ, with h₁ = 1 − r − s, h₂ = r, h₃ = s;
  aᵢ thickness, Vₙⁱ director at node i.
- Displacement, [2004] Eq. (2), PDF p. 3: u = Σ hᵢ uᵢ + (t/2) Σ aᵢ hᵢ (−V₂ⁱ αᵢ + V₁ⁱ βᵢ);
  αᵢ, βᵢ are the director rotations about V₁ⁱ, V₂ⁱ.
- Covariant strains, [2004] Eqs. (3)–(4), PDF p. 3: e_ij = ½(gᵢ·u,ⱼ + gⱼ·u,ᵢ),
  gᵢ = ∂x/∂rᵢ, (r₁, r₂, r₃) = (r, s, t).
- Tying, [2004] Eqs. (5)–(8), PDF p. 3: assumed strains interpolate displacement-based
  strains sampled at tying points; "using the proper stress–strain matrix, the element
  stiffness matrix is constructed in the same manner as for the displacement-based
  element". [2004] gives no constitutive matrix either (Q4).
- MITC3 itself, [2004] §4, PDF p. 8: "Since the geometry of the 3-node triangular shell
  element is always flat, we only use … the mixed interpolation for the transverse
  shear strains"; shear constant along each edge; tying per Fig. 4 and Eq. (25).
- Tying points, [2004] PDF p. 5: "The tying points are chosen at the center of the
  edges"; Fig. 4 (PDF p. 6): e_rt⁽¹⁾ on the edge s = 0, e_st⁽²⁾ on the edge r = 0,
  e_qt⁽³⁾ on the hypotenuse, with e_qt = (e_st − e_rt)/√2 ([2004] Eq. (19), PDF p. 5).
  So (1) = (½, 0), (2) = (0, ½), (3) = (½, ½). Revision 1 said the coordinates were
  not given; [2004] gives them.
- Field, [2004] Eq. (25), PDF p. 6: ẽ_rt = e_rt⁽¹⁾ + c·s, ẽ_st = e_st⁽²⁾ − c·r,
  c = e_st⁽²⁾ − e_rt⁽¹⁾ − e_st⁽³⁾ + e_rt⁽³⁾. This is the same c as [2014] Eq. (5)
  (PDF p. 2), c = (e_rt⁽³⁾ − e_rt⁽¹⁾) − (e_st⁽³⁾ − e_st⁽²⁾); checked term by term.

### 2.2 MITC3+ kinematics ([2014] §2.2, PDF p. 2)

- Geometry, Eq. (6): x(r,s,t) = Σᵢ₌₁³ hᵢ xᵢ + (t/2) Σᵢ₌₁⁴ aᵢ fᵢ(r,s) Vₙⁱ, with
  a₄Vₙ⁴ = ⅓(a₁Vₙ¹ + a₂Vₙ² + a₃Vₙ³).
- Interpolation with the cubic bubble, Eq. (7):
  f₁ = h₁ − f₄/3, f₂ = h₂ − f₄/3, f₃ = h₃ − f₄/3, **f₄ = 27·r·s·(1 − r − s)**.
- Displacement, Eq. (8): u = Σᵢ₌₁³ hᵢ uᵢ + (t/2) Σᵢ₌₁⁴ aᵢ fᵢ (−V₂ⁱ αᵢ + V₁ⁱ βᵢ);
  α₄, β₄ are the rotations of the bubble node.
- Translations are not enriched: "the bubble function does not affect the mid-surface
  displacement" (PDF p. 1). "Only the bending and transverse shear strain fields are
  enriched by the bubble function … static condensation can be carried out on the
  element level for the rotations α₄ and β₄" (PDF p. 2). The bubble node lies on the
  flat surface of the three corners (PDF p. 2).

### 2.3 MITC3+ assumed transverse shear ([2014] PDF pp. 3–4)

- Decomposition, Eq. (9): ẽ = ẽ^const + ẽ^linear. For MITC3 the constant part is the
  barycentre value, Eq. (10), and the linear part Eq. (11):
  ẽ_rt^linear = ⅓c(3s − 1), ẽ_st^linear = ⅓c(1 − 3r).
- Strains along the barycentre-to-corner lines, Eq. (12a):
  e₁t = (2e_st − e_rt)/√5, e₂t = (2e_rt − e_st)/√5, e₃t = −(e_rt + e_st)/√2;
  inverse, Eq. (12b): e_rt = (√5/3)e₂t − (√2/3)e₃t, e_st = (√5/3)e₁t − (√2/3)e₃t,
  e_qt = (e_st − e_rt)/√2 = (√10/6)(e₁t − e₂t).
- Sampled at internal tying points, Eq. (13): e₁t⁽ᴬ⁾, e₂t⁽ᴮ⁾, e₃t⁽ᶜ⁾ from Eq. (12a).
- Constant covariant strains along the edge directions, Eq. (14):
  ê_rt = (√5/3)e₂t⁽ᴮ⁾ − (√2/3)e₃t⁽ᶜ⁾, ê_st = (√5/3)e₁t⁽ᴬ⁾ − (√2/3)e₃t⁽ᶜ⁾,
  ê_qt = (√10/6)(e₁t⁽ᴬ⁾ − e₂t⁽ᴮ⁾).
- New constant field, Eq. (15):
  ê_rt^const = ⅔(e_rt⁽ᴮ⁾ − ½e_st⁽ᴮ⁾) + ⅓(e_rt⁽ᶜ⁾ + e_st⁽ᶜ⁾),
  ê_st^const = ⅔(e_st⁽ᴬ⁾ − ½e_rt⁽ᴬ⁾) + ⅓(e_rt⁽ᶜ⁾ + e_st⁽ᶜ⁾).
- New linear part, Eq. (16): ê_rt^linear = ⅓ĉ(3s − 1), ê_st^linear = ⅓ĉ(1 − 3r),
  **ĉ = (e_rt⁽ᶠ⁾ − e_rt⁽ᴰ⁾) − (e_st⁽ᶠ⁾ − e_st⁽ᴱ⁾)**.
- **The field, Eq. (17):**
  ê_rt = ⅔(e_rt⁽ᴮ⁾ − ½e_st⁽ᴮ⁾) + ⅓(e_rt⁽ᶜ⁾ + e_st⁽ᶜ⁾) + ⅓ĉ(3s − 1),
  ê_st = ⅔(e_st⁽ᴬ⁾ − ½e_rt⁽ᴬ⁾) + ⅓(e_rt⁽ᶜ⁾ + e_st⁽ᶜ⁾) + ⅓ĉ(1 − 3r).
- Tying points, Table 1 (PDF p. 3), (r, s):
  (A) (1/6, 2/3), (B) (2/3, 1/6), (C) (1/6, 1/6),
  (D) (1/3 + d, 1/3 − 2d), (E) (1/3 − 2d, 1/3 + d), (F) (1/3 + d, 1/3 + d).
- **d = 1/10,000**, "we choose and always use" (PDF p. 5). Decided (Q16).
- The tying points "have been selected to obtain a spatially isotropic element"
  (PDF p. 3): no averaging over node orderings.
- MITC3i (PDF p. 4): Eqs. (1)–(2) (no bubble) with Eq. (17). Also removes the
  twisting null mode (Table 2). Not proposed (the user chose MITC3+).

### 2.4 Integration and constants

- [2014]: "the standard 7-point Gauss integration is employed to calculate the
  stiffness matrix of the MITC3+ shell element [2]. If the standard 3-point Gauss
  integration is used … all the basic numerical tests are also passed and similar
  convergence behaviors are observed" (PDF pp. 10, 12). The rule's points and weights
  are not printed ([2] is Bathe, *Finite Element Procedures*, 1996, not in the corpus).
  This note does not use them: the element is integrated in closed form (§3.5, Q6).
- Neither paper gives a constitutive law: no plane-stress matrix, no shear correction
  factor ([2014] passim; [2004] PDF p. 3, "the proper stress–strain matrix"). **Q4.**

### 2.5 Reproduction check (prototype, not Asap code)

A scratch prototype in Julia (flat facet, local DOFs [u v w θx θy] per corner plus
[θx₄ θy₄], CST membrane, Eqs. (7), (8), (17), Table 1, a 7-point rule, plane-stress
bending t³/12·D, shear k·G·t·I) was run on [2014]'s single-element case (Fig. 4(a),
t/L = 1/10,000, E = 1.7472×10⁷, ν = 0.3, PDF p. 5). With **k = 1** it reproduces every
eigenvalue of Table 3 (MITC3+) and Table 2 (MITC3i) for d = 1/6, 1/10, 1/100, 1/10,000
to all five printed digits (the critic re-ran it independently), including the
twisting eigenvalue (3.6928E+01, 1.3302E+01, 1.3306E−01, 1.3599E−05 for MITC3+) and
the six zero eigenvalues (|λ| ≤ 5×10⁻¹³). With k = 5/6 the shearing (S) modes come out
389.23 and 980.0 instead of the printed 4.6707E+02 and 1.1760E+03. With d = 0 it has
seven zero eigenvalues, as the paper says. The condensed 15×15 matrix has exactly six
zero eigenvalues.

The prototype's 7-point constants were typed from memory to 10 digits. They match the
closed-form degree-5 rule (critic `crit_a44/g7.jl`), but truncated they integrate
degree ≤ 5 only to about 2×10⁻¹⁰, which is why the prototype's ∫∇f₄ dA comes out
3.5×10⁻¹⁰ instead of 0 (F2, §3.3). The production element uses no such constants
(§3.5). The prototype stays in the scratchpad (`a44/mitc3plus_proto.jl`) and becomes
the reference for the Table 3 test of piece 1, with its quadrature replaced by the
closed forms.

So: (a) the flat-facet reading of the paper in §3 is right; (b) the paper's tables
use no shear correction factor (k = 1). (b) is an inference from reproduction; neither
paper states it.

---

## 3. Mapping onto Asap's flat facet

### 3.1 What Asap has today

`ShellTri3` (`shell.jl:105-236`), a port of FinEtools' T3FF:

| Part | Code | Formulation |
|---|---|---|
| Membrane | `_Bmmat!`, `shell.jl:358-368` | CST, `t·A·Bmᵀ Dps Bm` (`:604-606`) |
| Bending | `_Bbmat!`, `shell.jl:376-386` | linear Reissner–Mindlin rotations, constant curvature, `(t³/12)·A·Bbᵀ Dps Bb` (`:615-616`). The file header (`:10`) and docstring (`:374`) call it "DKT-style": wrong, fixed in piece 2. |
| Shear | `_Bsmat!` / `_add_Bsmat_ordering!`, `shell.jl:394-444` | DSG3, averaged over the three cyclic orderings |
| Shear scaling | `shell.jl:618-623` | Lyly–Stenberg–Vihinen: `κG · t³/(t² + shear_stab·2A) · A`, `shear_stab = 5/18` |
| Drilling | `_add_equilibrated_drilling!`, `shell.jl:516-546` | penalty `kpen Σᵢ (θzᵢ − ω)²`, ω = ½(v,x − u,y), `kpen = drilling_scale · mean(K[4,4], K[5,5], K[10,10], K[11,11], K[16,16], K[17,17])` |
| Frame | `_shell_frame`, `shell.jl:663-674`; `_build_transformation!`, `:685-711` | x̂ along edge 1→2, ẑ the facet normal; same 3×3 rotation on all six DOF triples (6 DOF per node, global rotations) |

`CompositeShellTri3.local_K` (`composite.jl:129-197`) uses the same `_Bmmat!`,
`_Bbmat!`, `_Bsmat!` (`:157-159`) with A, B, D and H, its own LSV factor
`t²/(t² + (5/12/1.5)·2A)` on H (`:176-182`), and the drilling penalty at scale 1
(`:194`).

Legacy search (build-practices rule 1): no MITC code exists in legacy (StructuralSizer,
StructuralSynthesizer) or in Asap (critic N5). The port-log row is listed in §12 for
the user, who edits the shared docs.

### 3.2 Directors equal to the facet normal

In Asap every element is a flat facet with one normal ẑₑ and one thickness t. Put
aᵢVₙⁱ = t·ẑₑ (i = 1, 2, 3); Eq. (6) then gives a₄Vₙ⁴ = t·ẑₑ. Take V₁ⁱ = x̂ₑ, V₂ⁱ = ŷₑ.
*Derived:*

1. Σᵢ₌₁⁴ fᵢ = Σhᵢ − f₄ + f₄ = 1, so Σ ∂fᵢ/∂r = Σ ∂fᵢ/∂s = 0 and gᵣ = x,ᵣ, gₛ = x,ₛ
   (no t term); g_t = (t_shell/2)·ẑₑ.
2. Eq. (8) with αᵢ = θxᵢ, βᵢ = θyᵢ (local) gives, at height z = (t/2)·t_shell,
   uₓ = u + z·θy, u_y = v − z·θx, u_z = w, with θ = Σᵢ₌₁⁴ fᵢθᵢ. This is Asap's sign
   convention: `_Bbmat!` (κxx = ∂θy/∂x, κyy = −∂θx/∂y, κxy = ∂θy/∂y − ∂θx/∂x,
   `shell.jl:380-383`) and `_add_Bsmat_ordering!` (γxz = w,x + θy, γyz = w,y − θx,
   `shell.jl:420-423`).
3. Eq. (3) then gives in-plane strains ε = ε₀ + z·κ (membrane CST + Reissner–Mindlin
   bending, with the bubble in κ only) and covariant transverse shear
   e_rt = (t_shell/4)·(γ · x,ᵣ), e_st = (t_shell/4)·(γ · x,ₛ), independent of t. The
   factor t_shell/4 is common to all tying values and cancels in the conversion to
   Cartesian shear: γ = J⁻ᵀ [γᵣ; γₛ] with J = [x,ᵣ x,ₛ] = [x₂ − x₁, x₃ − x₁] in the
   element frame, constant on a flat triangle.
4. r, s are Asap's node order: node 1 at (0,0), node 2 at r = 1, node 3 at s = 1
   (Eq. (1)). `ecoords_e` already puts node 1 at the origin (`shell.jl:313-324`).

So for a flat facet the element is: CST membrane (unchanged), Reissner–Mindlin bending
with rotations interpolated by Eq. (7), and shear from Eq. (17) on γᵣ, γₛ. The
prototype in §2.5 is exactly this and reproduces the paper's tables.

**What this is called.** On a flat plate this *is* MITC3+. Asap uses the facet normal
at every node, 6 global DOF per node and a drilling penalty, so on curved or folded
meshes the result is a **flat-facet specialisation of MITC3+**, not the paper's
element (Q1, Q2; the differences are logged in §12, N7).

### 3.3 Element assembly

Local DOF order: today's 18 (`[u v w θx θy θz]` × 3) plus the bubble `[θx₄ θy₄]`
= 20. Build K₂₀ = K_m + K_b + K_s, condense, then add drilling (§4.2):

    K = K_cc − K_cb · K_bb⁻¹ · K_bc,      (K_bb is 2×2, explicit inverse)

The load on the bubble DOFs is zero: Asap shell loads are nodal translations only
(`_accumulate_shell_pressure!`, `load_assembly.jl:143-157`, pA/3 per node, which is
the consistent load of Eq. (8) because w uses hᵢ), nodal moments act on corner DOFs
only, and Asap has no distributed moments. So the condensed load term is zero and the
recovery term C of A-8 stays zero (§6). Piece 1 asserts this.

**Basis (S5).** The element is written in the hierarchical basis
θ = Σᵢ₌₁³ hᵢθᵢ + f₄·b, b = θ₄ − θ̄, θ̄ = mean of the corner θ. *Derived:* this is
Eq. (7) exactly (Σ(hᵢ − f₄/3)θᵢ + f₄θ₄ = Σhᵢθᵢ + f₄(θ₄ − θ̄)), a change of the two
internal variables only; the condensed 18×18 K is identical (critic `iso.jl`: relative
difference 5×10⁻¹⁷). The paper's θ₄ is recovered as b + θ̄ where needed (§6). Two facts
follow from Eq. (7); both get tests:

- **(F1)** ∇f₄ = 27·(s(1 − 2r − s), r(1 − r − 2s)) (in r, s) vanishes at the
  barycentre.
- **(F2)** ∫∇f₄ dA = 0 over the element (f₄ = 0 on the boundary).

Consequences: in the hierarchical basis the corner–corner bending block is exactly
today's constant-curvature K_b, the corner–bubble bending block is zero (F2), and the
bubble adds a 2×2 bending block plus its shear coupling.

### 3.4 Shear

`_Bsmat!` and `_add_Bsmat_ordering!` are deleted. The new operator gives Cartesian
γ(r,s) = B_s(r,s)·d₂₀ from Eq. (17): evaluate γᵣ, γₛ rows (from Eq. (8): ∇w with hᵢ,
β with the rotation interpolation including the bubble) at the six tying points,
combine per Eqs. (15)–(17), map with J⁻ᵀ.

Numerics (corrected, N2): ĉ is a difference of strains sampled 3d apart in (r, s), but
the measured effect is negligible: Float64 K against BigFloat K agrees to 1.6×10⁻¹⁶
relative (critic `iso.jl`). The 6×10⁻⁹ relative error the critic saw on the twist
eigenvalue is ordinary eigenvalue conditioning (§1.1), not loss in ĉ.

### 3.5 Integration: closed form, no quadrature constants (S5; Q6)

Every integrand is a polynomial of degree ≤ 4 on a flat triangle, so the whole
stiffness is written in closed form. *Derived*, with area coordinates λ₁ = h₁, λ₂ = h₂,
λ₃ = h₃ and the triangle-monomial identity ∫λ₁ᵃλ₂ᵇλ₃ᶜ dA = 2A·a!b!c!/(a+b+c+2)!
(Dirichlet's integral; the test proves each use of it, below):

- **Corner bending:** today's K_b = (t³/12)·A·Bbᵀ Dps Bb (constant curvature).
- **Corner–bubble bending:** 0, by F2.
- **Bubble–bubble bending:** with f₄ = 27λ₁λ₂λ₃, ∇f₄ = 27(λ₂λ₃∇λ₁ + λ₁λ₃∇λ₂ + λ₁λ₂∇λ₃).
  Using ∫(λ₂λ₃)² dA = A/90, ∫λ₁λ₂λ₃² dA = A/180 and Σₐ∇λₐ = 0:
  **∫∇f₄∇f₄ᵀ dA = (81/20)·A·Σₐ₌₁³ ∇λₐ∇λₐᵀ.** Each entry of the 2×2 block
  (t³/12)∫B_b(f₄)ᵀ Dps B_b(f₄) dA is a linear combination of the entries of this
  matrix, so it is closed form.
- **Shear:** γ = γ_c + (ĉ/3)·J⁻ᵀ·v(r,s), v = (3s − 1, 1 − 3r) (Eq. (17)), γ_c and ĉ
  linear in d₂₀ and constant on the element. ∫v dA = 0, so the cross term vanishes,
  and ∫(3s−1)² dA = ∫(1−3r)² dA = A/2, ∫(3s−1)(1−3r) dA = A/4. With B_c the 2×20
  operator of the Cartesian γ_c and B_ĉ the 1×20 row of ĉ (both scaled to Cartesian
  shear, the t/4 of §3.2 cancelled), hence
  K_s = A·B_cᵀ H B_c + (1/9)·tr(J⁻¹ H J⁻ᵀ V)·B_ĉᵀ B_ĉ, V = [A/2 A/4; A/4 A/2], with
  H = κGt·I (isotropic) or the laminate's H.
- **Membrane:** CST, unchanged.

Checked for this note on a general triangle against a 12×12 Duffy-mapped
Gauss–Legendre rule (`a44/s5_closedform.jl`): the ∇f₄ formula to 9×10⁻¹⁵ relative,
the three shear integrals to 5×10⁻¹⁵. Piece 1 repeats the checks in exact rational
arithmetic (iterated integrals of monomials), so the identity is proven by the test,
not taken on trust.

This replaces revision 1's "7-point rule, constants from a cited source": no uncited
constant, exact (not 2×10⁻¹⁰), and cheaper (the ≤ 1.5× budget, §7). It is the same
element as [2014]'s 7-point stiffness wherever that rule is exact (degree ≤ 5, which
covers every integrand here), so the Table 3 reproduction is unaffected.

### 3.6 Lyly–Stenberg–Vihinen scaling

MITC3+ is Eqs. (6)–(8) and (17) with standard integration; [2014] applies no
stabilisation factor to the shear, and the Table 3 reproduction (§2.5) has none.
Keeping `t³/(t² + 5/18·2A)` (`shell.jl:620`, `composite.jl:178-179`) would make the
element something other than MITC3+, and the factor is one reason today's shear
recovery is inconsistent with the stiffness (A-45). **Proposal: delete it from both
elements**, with the `shear_stab` field and keyword (`shell.jl:61, 79-81, 113, 134,
140, 152, 174, 178, 190, 223`). Legacy hashes `sh.shear_stab`
(`StructuralSynthesizer/src/analyze/asap/asap/model_sync.jl:50`), edited in the same
piece. **Q3.**

### 3.7 Shear correction factor

Asap's `κ` (default 5/6, `shell.jl:59, 111, 132`) multiplies G in
`_transverse_shear_D` (`shell.jl:465-470`). Neither paper states a constitutive law;
[2014]'s tables correspond to k = 1 (§2.5, an inference). Proposal: keep `κ` as a
material input with default 5/6 (the Reissner–Mindlin plate that `test/navier_plate.jl`
references are written for), and run the Table 3 test with κ = 1. **Q4.**

---

## 4. Membrane, drilling, coupling

### 4.1 Membrane

Unchanged. [2014] computes in-plane strains displacement-based from Eqs. (1)–(3)
(PDF p. 2), as MITC3 does ([2004] PDF p. 8), and does not enrich translations (PDF
p. 1); for a flat facet with linear hᵢ that is the CST. `membrane_only` elements
(`shell.jl:608-612`) return before bending and drilling, so they, `condense_floor`
(membrane only, `_floor_element_K!`, `floor_condensation.jl:336`) and their snapshot
leaves are unchanged.

For a homogeneous isotropic element there is no membrane–bending coupling (as today).

### 4.2 Drilling (critic B2; Q5)

Not in either paper (MITC3+ has 5 DOF per node). The Hughes–Brezzi penalty
(`shell.jl:516-546`) is kept in form; it touches only u, v, θz and is zero on rigid
modes, so it does not interact with the bubble. Its weight is the mean of the six
bending-rotation diagonals of K (`:518`), and with MITC3+ those diagonals are
dominated by full (un-LSV-scaled) shear. Which matrix the mean is taken from is **not
a minor choice** (critic `crit_a44/drill.jl`, triangle (0,0), (2,0.3), (0.7,1.6) m,
h ≈ 1.7 m, E = 3×10¹⁰ Pa, ν = 0.2, κ = 5/6; ratio of the mean θ diagonal to today's
DSG3 + LSV value):

| t | Uncondensed K₂₀ (paper basis) | Condensed K₁₈ |
|---|---|---|
| 0.2 m | ×6.9 | ×2.1 |
| 0.05 m | ×96 | ×2.25 |
| 0.005 m | ×9,530 | ×2.26 |

The uncondensed weight locks as t → 0 (it carries the full κGt shear on the
rotations), and it depends on the internal basis (paper and hierarchical bases differ
by 3–7×). The condensed weight keeps today's t³ scaling and is basis-invariant.

**Decided (user sign-off, 4 Dec 2026): condensed.** Build K₂₀ (membrane, bending,
shear), condense to K₁₈, take kpen = drilling_scale · mean of the six θx, θy diagonals
of the condensed K₁₈, then add the penalty. Even so the drilling stiffness rises by
**×2.1 to ×2.26** against today, so every result that runs through θz changes, and the
windows are written now, before any run:

| Result | Expected relation (written before the run) |
|---|---|
| Cook's membrane (`test_benchmarks.jl:379`) | Flat, in-plane load: out-of-plane DOFs are decoupled and unloaded, so the in-plane response changes only through kpen. Piece 2 first asserts kpen_new ≥ kpen_old for every element of this mesh (the ×2.1–2.26 above was measured on other triangles). *Derived:* if it holds, the in-plane K_new − K_old is PSD, so the compliance Fᵀu cannot increase. Window: tip within today's 80–110 % of 23.97 (`:520-521`), and change against the base ≤ 15 % (ENGINEERING JUDGMENT; more is a finding, not a window edit). |
| `test_benchmarks.jl` membrane patch (`:278`) | Computes CST strains from a prescribed displacement field, no solve and no drilling: unchanged. |
| Snapshot `diaphragm/static` (full `ShellTri3` via `Diaphragm`, `diaphragm.jl:148-158`, lateral and vertical loads) | All leaves move. Horizontal translations of the four column-top nodes: decrease or stay, change ≤ 15 % (ENGINEERING JUDGMENT). Vertical leaves have no window beyond the snapshot's recorded change (bending changes too). `diaphragm/rigid_K_el1` (rigid diaphragm) unchanged. |
| Snapshot `shell/buckling_stress`, `shell/buckling_static`, `shell/Kg_stress`, `shell/Kg_el1_model` (stress-based plate buckling: membrane stresses from an in-plane solve) | Move through kpen. Buckling factors: change ≤ 15 % (ENGINEERING JUDGMENT). |
| Snapshot `shell/Kg_uniform`, `shell/local_Kg_el1`, `shell/buckling_uniform` (prescribed membrane stress) | Unchanged in K_G; `buckling_uniform` eigenvalues move with K (bending changes), no window beyond the recorded change. |
| Snapshot `floor/*` | Unchanged (membrane-only, no drilling term). |

---

### 4.3 Composite laminate (A, B, D, H)

The kinematics of §3 do not depend on the material, so `CompositeShellTri3` takes the
same B operators: N = Aε₀ + Bκ, M = Bε₀ + Dκ, shear with H in place of κGt.
*Derived:* the B coupling with the bubble vanishes exactly: ε₀ is constant (CST), so
∫ε₀ᵀ B κ_bubble dA = ε₀ᵀ B ∫κ_bubble dA = 0 by F2. The bubble therefore couples
through D and H only; B still couples corners as today. The LSV factor on H
(`composite.jl:176-182`) goes with Q3.

**ENGINEERING JUDGMENT (Q7):** neither paper covers laminates; both test isotropic
homogeneous shells only. MITC3+ with a laminate ABD + H is an extension whose basis is
that the assumed-strain field is material independent; its evidence is our own tests
(§9.1 patch, rank, isotropy and B-coupling tests on an unsymmetric laminate). The
composite recovery path is broken today (A-20, and A-45 for its shear) and stays out
of A-8 rows until A-20 is fixed.

---

## 5. Mass and geometric stiffness

Both papers are linear static only. [2014] says the element "can directly be extended
for large deformation analyses" (PDF p. 12) and that its geometry "would remain flat …
if a large deformation analysis were pursued" (PDF p. 2).

- **Geometric stiffness** (`local_geometric_stiffness`, `geometric_stiffness.jl:315-353`
  and `:396-422`) uses only ∂w/∂x, ∂w/∂y with linear hᵢ and membrane forces. Eq. (8)
  does not enrich w, so K_G is unchanged. *Derived:* since K_G has no bubble entries,
  the buckling eigenproblem's bubble rows read K_bc u + K_bb b = 0, so condensing K
  first is exact for `solve_buckling!`.
- **Mass** (`process!`, `shell.jl:790-807`; `local_mass`, `mass.jl:405-487`,
  `:516-586`): rotary inertia at the corners from linear interpolation. Proposal: keep
  it, with the bubble massless. *Derived:* condensing K is then exact for modal
  analysis of that model (same argument). A "consistent" rotary inertia with Eq. (7)
  would put mass on the bubble, which static condensation cannot carry exactly. The
  existing consistent rotary terms are consistent with hᵢ, not with Eq. (7). **Q8.**

---

## 6. Recovery (centroid resultants and displacements) and A-8 piece 4

Today: `ShellInternalForces(::ShellTri3, u, ws)` (`shell_forces/recovery.jl:67-107`),
`bending_moments` (`shell.jl:859-886`), `bending_moments!` (`shell.jl:931-957`), all at
the centroid. With the bubble condensed, the bubble variable is recovered from the
corner DOFs, b = −K_bb⁻¹K_bc·d₁₈ (no bubble load, §3.3).

- **N**: unchanged (CST, constant).
- **M**: *derived* from F1, κ at the barycentre is Σᵢ₌₁³ ∇hᵢθᵢ (the bubble drops out).
  So the moment kernel is today's formula, M = (t³/12)·Dps·Bb·d₁₈, needing no bubble
  DOFs, and by F2 it is also the element mean of M. Values change only because u
  changes. `bending_moments!`, `ShellMomentWorkspace`, `ply_stresses`
  (`composite.jl:351-405`) and the point queries in `shell_queries.jl` keep their form.
- **Q**: at the barycentre the linear part of Eq. (17) vanishes (3s − 1 = 1 − 3r = 0),
  so γ(centroid) is Eq. (15), which depends on the bubble through tying points A, B, C
  (f₄ = ½ there). The shear kernel becomes γ_c = S·d₁₈ with
  S = B_s,c(centroid) − B_s,b(centroid)·K_bb⁻¹K_bc, a 2×18 operator per element
  (**Q9**). Since ∫(3s − 1) dA = ∫(1 − 3r) dA = 0, it is also the element mean of γ.
  Q = H·γ_c with the stiffness's own H (κGt from the element's κ, or the laminate's H):
  this fixes **A-45** (recovery today hard-codes κ = 5/6, omits LSV, and the composite
  path ignores H, `recovery.jl:100-104`, `:148-153`).
- **Displacements (S1).** `ShellDisplacements` (`shell_forces/displacements.jl:7-21`)
  reports the corner mean of all six DOFs as "displacement at element centroid". For
  u, v, w that stays exact (translations use hᵢ, Eq. (8)). For θx, θy it is no longer
  the element's centroid rotation: with Eq. (7), fᵢ(⅓, ⅓) = 0 and f₄(⅓, ⅓) = 1, so the
  element's rotation at the centroid is θ₄ = θ̄ + b, not θ̄. θz is the drilling DOF,
  outside the papers; its corner mean is unchanged. A-8 routes `ShellDisplacements(model)`
  through its solved-model check (`solve_plan.md:249`); no legacy code calls it.
  **Q17** (decided, user sign-off 4 Dec 2026): keep the corner mean and document the
  rotation fields as "mean of the corner rotations (not the MITC3+ centroid rotation
  θ₄)"; add no bubble rows. Alternative: report θ₄ through a 2×18 operator like S.
- **A-8 piece 4 (shell R).** Rows stay linear in u_e with C = 0, 18 coefficients per
  row, built as the A-8 note says (`docs/solve_plan.md`, §2.4: kernel on unit vectors
  of the element DOFs). The `_shell_resultants!(out, el, u_e, ws)` kernel of A-8
  piece 2 must include S for Qxz, Qyz; the rows for N and M are unchanged in form. The
  shell R depends on t, E, ν, κ and geometry through K_bb⁻¹K_bc, the same set K_e
  depends on, so the A-8 rebuild rule does not grow. This is why A-44 must land before
  piece 4.
- **Equilibrium test for Q (S4).** Piece 4 does not stop at "recovery Q equals the
  stiffness's element-mean shear". Fixture (critic `crit_a44/qcheck.jl`): cantilever
  strip, t = 0.05 m, tip line load of total P, b the strip width. Today the mean
  mid-span Q·b/P is 1.090 (κ 5/6, LSV on), 1.135 (κ 0.8) and 0.853 with the stiffness's
  own shear modulus. Expectations written now:
  - *Derived, exact for any element:* the resultant of the recovered moments across two
    cuts satisfies ΔM_cut = P·Δx (statics of the free end), to 1e-8 relative.
  - Q: the width-averaged centroid Q·b/P over the mid-span elements within 5 % of 1
    (ENGINEERING JUDGMENT), and moving towards 1 under one uniform refinement. A miss is
    a finding reported to the user, not a window edit.
  - §9.6 reports the change in one-way-shear demand explicitly for the legacy consumers
    of Q (`StructuralSizer/.../fea/forces.jl:186-188`, `wood_armer.jl:226`,
    `area_design.jl:153`).

---

## 7. Sensitivities, types, speed

- `_shell_K_global` (`shell.jl:644-652`) and `_shell_local_K` (`:584-633`) stay generic
  in the number type; the 2×2 inverse is written out so dual numbers pass.
  `_dK_u_element(::ShellTri3, …)` (`sensitivity.jl:320-326`),
  `test/derivatives/test_element_kernels.jl:193-220` and
  `test/test_type_stability.jl:146` call `_shell_K_global(el, X, t, E)`, so their
  signatures do **not** change if Q3 removes `shear_stab` (corrected, N1). Only
  `local_K` and `_shell_K_global` call `_shell_local_K`, and only those two change.
- Extra work per element: 2 more DOFs (20×20 local); the closed forms of §3.5 (no
  quadrature loop); tying strains at 6 points (cheap closed forms); the condensation
  (a 2×2 solve and a rank-2 update of 18×18, about 1.3 kflop) replaces three DSG3
  orderings. Measured, not assumed.
- Budget (proposal, ENGINEERING JUDGMENT, **Q10**): `kernels/global_K!(ShellTri3)` and
  `kernels/process!(ShellTri3)` ≤ 1.5× the base, `shell/process!` (7200 triangles,
  `benchmark/benchmarks.jl:115-121`) ≤ 1.2× the base, no new allocations in recovery.
- JET clean on the new kernels (added to `test_type_stability.jl`).

---

## 8. Files touched

Asap:
- `src/Elements/shell/shell.jl`: header and docstrings (`:1-21`, `:40-104`, `:370-375`,
  `:559-583`); `_Bsmat!`/`_add_Bsmat_ordering!` deleted (`:388-444`); new kernels
  (hierarchical rotation basis, tying strains, Eq. (17) operator, closed-form bubble
  bending and shear blocks, condensation); `_shell_local_K` (`:584-633`); drilling
  weight from the condensed K (Q5); `shear_stab` field and constructors if Q3.
- `src/Elements/shell/composite.jl`: `local_K` (`:129-197`).
- `src/Model/analysis/processing_pipeline.jl`: the single-node-attached triangle check
  in `process!(::ShellModel)` (`:37`) and `process!(::Model)` (`:57`) (§9.2), unless
  A-10 lands first.
- `src/Analysis/shell_forces/recovery.jl` (`:67-107`, `:116-165`) and
  `types.jl` (`ShellForcesWorkspace`, `:30-42`): shear with S and the stiffness's own
  H (A-45).
- `src/Analysis/shell_forces/displacements.jl` (`:1-21`): docstring per Q17.
- Unchanged: `geometric_stiffness.jl`, `mass.jl` (if Q8 as proposed),
  `floor_condensation.jl`, `load_assembly.jl`, `sensitivity.jl`.
- Tests (§9), `benchmark/benchmarks.jl` (no new entries needed), this note.

menegroth legacy: `model_sync.jl:44-51` (if Q3); legacy test windows only where §9.6
finds a change.

---

## 9. Tests

Tolerances are stated per test (S2); every numerical tolerance in §9 is ENGINEERING
JUDGMENT unless it is marked *derived* or exact. "Zero eigenvalue" means
|λ| ≤ 1e-12·λmax: rigid modes sit at about 1e-16·λmax and the twist at about
1.05e-9·λmax (§1.1), so the threshold separates them by three orders either side.

### 9.1 The papers' basic tests ([2004] PDF pp. 11–12; [2014] PDF pp. 4–5)

- **Isotropy** ([2004] §5.1, PDF p. 11, Fig. 10 on PDF p. 12): "analyzing the three
  same triangular elements with different nodal numbering sequences … The r-axis and
  s-axis always run from nodes 1 to 2 and nodes 1 to 3, respectively. To pass the
  test, exactly the same response should be obtained for all possible
  (three-dimensional) tip forces and moments." Fig. 10 shows the 6-node element on a
  warped geometry with one edge clamped and forces P = {fx, fy, fz, mα, mβ} at a free
  corner and a free mid-side node. For the 3-node element (ENGINEERING JUDGMENT
  adaptation, since [2004] draws only the 6-node case): clamp the two nodes of one edge
  (all 6 DOF), apply each of the six unit loads (three forces, three moments; θz
  because Asap has drilling) at the free node, and compare the 6×6 tip compliance over
  the three cyclic numberings, for each of the three edges clamped, on a general
  triangle. Pass: relative difference ≤ 1e-11 (the d-sampling limits agreement; the
  critic measured 1.2e-12 for the condensed K under cyclic permutation, `iso.jl`). Also
  the global 18×18 K invariant under the cyclic permutations to the same tolerance.
- **Zero energy mode test** ([2004] PDF p. 11: "exactly six, and the corresponding
  eigenvectors should of course be physical rigid body modes … various possible
  geometries be taken"; [2014] PDF pp. 4–5). Test: exactly 6 zero eigenvalues
  (threshold above) for the condensed 18×18 (with drilling) and the uncondensed 20×20,
  on a general triangle, the Fig. 4(a) triangle and an obtuse triangle; their
  eigenvectors span the six rigid modes (projection residual ≤ 1e-10; **amended at
  build, piece 1:** at d = 1/10,000 the twist eigenvalue is ~1e-9·λmax, so the null-space
  eigenvectors are too ill-conditioned for a 1e-10 projection. The projection is tested
  at d = 1/6, and at production d the test asserts ‖K·R‖ for the six rigid modes R and
  the eigenvalue count; critic agreed). With d = 0 in a
  test-only call, 7 (so the test can fail). A needle triangle is run as well and its
  λ7/λmax is reported; if it falls within 10³ of the threshold the needle case is a
  finding (A-43(a) territory), not a pass.
- **Membrane and bending patch tests** ([2004] §5.1, PDF pp. 11–12): mesh of Fig. 11
  (PDF p. 12), the 10 × 10 square with interior nodes (2,2), (8,3), (8,7), (4,7) (taken
  there from Bathe 1996); "the minimum number of degrees of freedom is constrained to
  prevent rigid body motion and the nodal point forces which should result in constant
  stress conditions are applied. The patch test is passed if indeed constant stress
  fields are calculated." Test: constant N (membrane) and constant M (bending) loads as
  consistent nodal forces/moments on the boundary, minimum supports; pass if every
  element recovers the constant field to 1e-10 relative, for `ShellTri3` and for an
  unsymmetric laminate `CompositeShellTri3`. [2004] Table 1 (PDF p. 12) lists exactly
  these two patch tests (membrane, bending) and notes the patch test's "limitations for
  mixed formulations" (PDF p. 11).
- **Constant-shear kernel check (S3), in place of a shearing patch test.** [2004]
  Table 1 (PDF p. 12) has membrane and bending patch tests only, and a constant-Q
  patch is not an equilibrium state without a distributed moment, so no shearing patch
  test is run. *Derived* check of the Eq. (17) operator instead: on a general
  triangle, set the corner values from a linear w and a constant θ (bubble variable
  b = 0, i.e. θ₄ = θ̄, which represents a constant θ exactly). The displacement-based
  shear γ = (w,x + θy, w,y − θx) is then the same constant at every tying point, so
  Eqs. (15)–(17) must return that γ everywhere in the element, with ĉ = 0. Pass:
  agreement to 1e-12 relative at the centroid and at the six tying points; ĉ ≤ 1e-12
  relative to |γ|.
- **Table 3 reproduction** ([2014] PDF p. 5): uncondensed element without θz and
  drilling (the paper's 17 DOF), Fig. 4(a) triangle, t = 1e-4, E = 1.7472e7, ν = 0.3,
  κ = 1, eigenvalues 7–17 against the printed values at their printed five digits, for
  d = 1/6, 1/10, 1/100, 1/10,000 (d as a positional argument of the internal kernel,
  production passing the constant, Q12).
- *Derived facts*: F1 and F2; the §3.5 closed forms against exact rational iterated
  integration; condensed K identical in the paper's and the hierarchical basis
  (≤ 1e-14 relative); composite B-coupling with the bubble zero (§4.3); centroid M
  equals today's formula on the same u (§6).

### 9.2 A-41(c) regressions and the single-node check (B1; Q16 decided)

**The check (lands in A-44 piece 2 unless A-10's detection lands first).** At model
`process!`, every `ShellTri3` and `CompositeShellTri3` is tested; a failing triangle
throws an error that names it (element id and its three node ids) and says why. A
triangle passes if (i) it shares an edge (two nodes) with another shell element that
is not `membrane_only` (a membrane-only neighbour carries no rotational stiffness and
gives no restraint), or
(ii) at least two of its nodes receive rotational stiffness from outside it: an
unreleased frame-element end, another shell element that is not `membrane_only`, a
rotational support, spring or
rigid link.
- *Derived* (sufficiency): the twist mode plus any rigid motion has θ = k(x − xc) + ω
  in the element plane; if the rotations at two distinct nodes a, b are held,
  k(xa − xb) = 0 gives k = 0 and then ω = 0, so only rigid translations remain (A-10's
  business). This proves sufficiency only for rigid holds (rotations fixed); restraint
  by finite stiffness alone is covered by the eigen tests on the fixtures below. Under (i), matching two triangles' twist + rigid motions at both shared
  nodes forces k₁ = k₂ and a rigid-rotation difference parallel to the shared edge,
  which is impossible for a coplanar pair because the two centroids lie on opposite
  sides of that edge (folded pairs are covered by the eigen tests below).
- **ENGINEERING JUDGMENT:** what counts as "rotational stiffness from outside" (the list
  in (ii)) is our rule, not a source's; translational-only attachments (pins, truss
  ends) do not count, since the twist mode has no translation. Cases the rule cannot
  see (for example chains held only at vertices) remain A-10's global detection.
- Tests of the check itself: eigen-analysis of small assemblies confirms the rule on
  each fixture (single node: near-null mode present, throws; two nodes with frame ends:
  no near-null mode, passes; edge shared with another triangle: passes; triangle on
  three pins: throws).

**Regression on the critic's fixture** (`crit_a44/single.jl`, written as an Asap test):
vertices (0,0), (0.5,0), (0.2,0.45) m, t = 0.2 m, E = 3×10¹⁰ Pa, ν = 0.2; node 1
fixed, nodes 2 and 3 free, 100 N·m about local x at node 2. Expected: `process!`
throws, naming the triangle. Second form, nodes 1 and 3 fixed (edge-attached): solves,
and |θx₂| is the order of the bending solution, bounded by a hand check written in the
test (cantilevered-plate estimate, ENGINEERING JUDGMENT window 2×), far from 13.6 rad.

**`test/integration_and_api/test_mixed_model.jl`.** All three A-41(c) fixtures attach
a single triangle by one node to a cantilever beam ("Shell load transfers to
cantilever beam", `:462`, triangle `:shell`; "Slab on beam", `:511`, `:slab`; "Beam
displacements along length", `:614`, `:slab`). Today they pass on sign checks with
|u| ~ 1e13 m or arbitrary amounts of the null mode. New expectations, written before
the run:
1. Each original fixture: `process!` throws, and the message names the triangle id.
2. Each is rebuilt edge-attached (the triangle's beam-side edge on two beam nodes, the
   beam split there), keeping its load and its intent (moment and force transfer from
   shell to beam). Expectations:
   - *Exact for any element (statics):* the support reactions equal the applied load
     and its moment about the root, to 1e-9 relative.
   - Beam-tip displacement and rotation against the closed-form cantilever under the
     resultant transferred at the tip, with the shell stiff relative to the beam
     (shell E and t chosen so its compliance is ≤ 1e-3 of the beam's, estimate in the
     test), window 1 % (ENGINEERING JUDGMENT).
   - Every shell-node rotation within 1.1× of the beam-tip rotation (ENGINEERING
     JUDGMENT). This is the check that fails on a near-mechanism: the twist mode gives
     rotations orders of magnitude larger.
   - "Beam displacements along length" keeps its interpolation checks on the beam
     (`:685-700`), now on a determinate answer.
- `test/elements/shell/test_shell_tri3.jl:53-54`: today `rbm_count >= 6` with a
  1e-3·λmax threshold, which already counts 12 eigenvalues (critic `rbm.jl`). It becomes
  `== 6` with the 1e-12·λmax threshold above (for MITC3+ on an equilateral triangle,
  t = 0.1, the twist is at 3.4e-9·λmax and the bending modes at 4.3e-4, 4.3e-4 and
  8.3e-4·λmax).

### 9.3 The paper's benchmarks

[2014] prints problem data but **no numerical results**: all convergence results are
plots of the s-norm error Eh (Eqs. (18)–(21)) against h (Figs. 8, 10, 12, 13, 15, 16,
18–21), with MITC9 reference solutions we do not have. No number is taken from the
plots. What can be used:

- Clamped square plate (Fig. 7, PDF p. 6): 2L × 2L, L = 1, E = 1.7472×10⁷, q = 1,
  ν = 0.3, quarter model with u_x = θy = 0 on BC, u_y = θx = 0 on DC, all fixed on AB
  and AD (PDF p. 7), N = 4…64, t/L = 1/100, 1/1000, 1/10,000. (The same problem and
  boundary conditions are [2004] Eq. (49), PDF p. 12.)
- Simply supported 60° skew plate (Fig. 9, PDF pp. 6, 8): edges 2L, u_z = 0 on all
  edges, N = 8…128.
- Cylinder (Fig. 11, Eq. (22), PDF pp. 7–9) and hyperboloid (Fig. 17, Eqs. (23)–(24),
  PDF pp. 9–10): curved, so faceted in Asap (Q1).

Proposal (Q13): the two flat plates as convergence tests, preferring independent
published series where they exist; an Asap fine-mesh reference (N = 128) is a flagged
fallback. Check [2014]'s claim of near-uniform behaviour: error ratio between
successive meshes about 4 (k = 2 in Eq. (21)) and similar across the three
thicknesses. Windows are ENGINEERING JUDGMENT, written before the runs.

### 9.4 Asap's existing benchmarks: what changes

| Test | Reference | Expected |
|---|---|---|
| `test_plate_analytical.jl` (Navier SS square, point load, 2:1 rectangle, convergence, thickness) | Mindlin series, `test/navier_plate.jl` | References stay. The error model in the header (`:20-29`) includes e_stab from LSV; if Q3 deletes LSV that term goes and the windows are rewritten before the run. |
| `test_benchmarks.jl` Navier (`:30`), cantilever plate (`:179`), pure bending (`:336`), composite plate (`:526`) | loose windows (80–130 %, 0.5–2×, 20 %) | values change; windows tightened to a stated error model before the run |
| `test_benchmarks.jl` membrane patch (`:278`), Cook's membrane (`:379`) | membrane | per §4.2 (drilling weight) |
| `test_scordelis_lo.jl` | analytical −0.3024 (`:186`) and FinEtools DSG3 percentages (`:28-35`) | the FinEtools numbers are DSG3 results, not references; the "within 20 points of FinEtools" check (`:221-226`) is re-based on the analytical value only (**Q14**; its citation is logged, §12 N6) |
| `test_finetools_validation.jl` twisted beam (`:319-340`) | checks constants only | unchanged |
| `test/sensitivity/test_exact_properties.jl`: pure bending 1/t³ (`:263`), Navier convergence C ≈ 0.6 (`:376`) | exactness / judgment | re-checked: with shear ∝ t and bending ∝ t³ the 1/t³ scaling is exact only where shear energy is zero |
| derivative kernels, type stability | FD / inference | must pass unchanged |

### 9.5 Snapshot rebaseline

Run `snapshot/run.sh` with `--rtol` against the A-7-merged base. Leaves expected to
change (critic N4 folded in):
- `shell`: `static`, internal forces, displacements, invariants, `stress_el5`,
  bending-moment queries, modal frequencies and shapes, `buckling_stress`,
  `buckling_static`, `Kg_stress`, `Kg_el1_model`, `buckling_uniform` eigenvalues.
  Unchanged inside `shell`: `modal/*/local_mass_el1`, `modal/*/global_mass_el1`,
  `Kg_uniform`, `local_Kg_el1` (prescribed stress, K_G unchanged), and the
  `membrane_only` sub-block and `membrane_only_forces`.
- `composite` (153), `mixed` (775), `trib` (232), `diaphragm/static` (§4.2;
  `rigid_K_el1` unchanged), `meshing` (only `graded_static`), `step4` (shell-bearing
  leaves only: `patched_static`, `parametric_*` with one shell, `areaload_*`,
  `us_shell_static`; its frame-only leaves unchanged), `sensitivity` (shell leaves only;
  frame-model leaves unchanged).
- Expected unchanged: `floor` (membrane only via `_floor_element_K!`, no drilling),
  `frame`, `portal`, `springs`, `truss`, `rigidlink`, `tributary`, `degenerate`, and
  geometry leaves of every shell (area, LCS, R, ecoords_e, centroid).
- **Amended at build, piece 6:** the snapshot has no `diaphragm` block (rigid
  diaphragms are in `rigidlink`, frame-only, unchanged) and no step4 `parametric_*`
  leaves; both names above are stale. The run is listed in
  `snapshot/named_changes_75cfbee_to_a44.txt`.
- `LEAF_COUNTS` does not change. The merge commit lists every changed leaf path and
  every expected-unchanged leaf that changed (each of the latter is a finding).

### 9.6 Legacy comparison

Run the legacy suites that build `ShellTri3` before and after and list each changed
number: StructuralSizer `test_fea_flat_plate.jl`, `slabs/test_story_shell.jl`,
`slabs/test_panel_shell_beams.jl`, `slabs/test_opening_punching.jl`,
`slabs/test_wall_supports.jl`, `slabs/test_slab_edge.jl`, `walls/test_walls.jl`;
StructuralSynthesizer `analyze/test_story_shell_*.jl`, `test_wall_*.jl`,
`test_foundation_*.jl`, `test_diaphragm_master.jl`, `test_mesh_refinement.jl`,
`core/test_core_shaft.jl`. Report separately the change in one-way-shear demand (A-45,
§6) and every legacy model the single-node check now rejects (each one is a finding).
No legacy expectation is edited without a cited source (rule 17).

### 9.7 System report (build-practices 12b)

Sweeps with relations written first: d (fixed in production, test-only), t/L from
1/10 to 1/10,000, mesh distortion ([2014]'s 1:2:…:N edge grading, Fig. 14), κ,
drilling scale. Weird configurations: needle and near-collinear triangles (A-43(a)),
single-node-attached triangles (must throw), folded plates, warped meshes, composite
unsymmetric laminates.

---

## 10. Pieces

Lands after A-7 merges and before A-8 piece 4. Shell files only, so it can run beside
A-8 pieces 1–3. Each piece: own branch, critic, memory record before the commit.

| Piece | Content | Pass |
|---|---|---|
| 0 | This note | user sign-off of the note (Q1–Q15, Q17) |
| 1 | MITC3+ kernels (hierarchical basis, tying strains, Eq. (17) operator, closed-form blocks, condensation) as internal functions; no caller changes | §9.1 all, including the constant-shear kernel check and Table 3 to printed digits and the derived facts; JET clean |
| 2 | `ShellTri3` on the new kernel; `_Bsmat!` family, DSG3 averaging and (Q3) LSV deleted; docstrings fixed; drilling weight per Q5; **single-node-attached check** (unless A-10 is already in) | §9.2 in full; §4.2 windows; all shell tests with windows written before the run; derivative and type-stability tests; benchmark within the Q10 budget |
| 3 | `CompositeShellTri3` on the same kernel | composite tests; unsymmetric-laminate patch tests; B-coupling test |
| 4 | Shell recovery (A-45): Q from S with the stiffness's own H; N, M unchanged in form; `ShellDisplacements` per Q17 | constant-M and constant-N patches recovered exactly; §6 equilibrium test; recovery Q equals the element-mean shear of the stiffness; snapshot internal-force leaves explained |
| 5 | [2014]'s flat-plate convergence studies; Navier/Scordelis–Lo re-based; system report | §9.3, §9.4, §9.7 |
| 6 | Snapshot rebaseline; legacy comparison; register (A-44, A-45, A-41(c) closed) | §9.5, §9.6; critic |

---

## 11. Questions

Q16 is decided (above). For Q1–Q15 and Q17 the answer shown is the critic's
recommendation as revised here, **decided (user sign-off, 4 Dec 2026)**.

1. **Flat facet vs nodal directors.** Accept the flat-facet specialisation (facet
   normal at every node, 6 DOF with drilling), which is exactly MITC3+ on flat plates
   and differs on curved and folded meshes? Or nodal directors, a much larger change?
   *Decided (user sign-off, 4 Dec 2026):* flat facet; the nodal-director change is
   large and the gain is curved-shell only (differences logged, §12 N7).
2. **Name.** *Decided (user sign-off, 4 Dec 2026):* "MITC3+ (flat-facet)" in
   docstrings, citing [2014], stating that curved shells are faceted, that the element
   has 6 DOF per node with a drilling penalty, and that fold lines are facet-assembled.
3. **LSV scaling.** *Decided (user sign-off, 4 Dec 2026):* delete the
   t³/(t² + α·2A) factor and the `shear_stab` field and keyword from both elements (the
   paper has none; keeping it gives a hybrid that is neither element); edit
   `model_sync.jl:50` in the same piece.
4. **Shear correction factor.** *Decided (user sign-off, 4 Dec 2026):* keep `κ` as a
   material input, default 5/6 (Mindlin references, legacy); Table 3 test with κ = 1;
   k = 1 documented as an inference from reproduction, not a statement of either paper.
5. **Drilling weight.** *Decided (user sign-off, 4 Dec 2026):* from the **condensed**
   K₁₈, with the drilling term added after condensation (§4.2). The uncondensed weight
   locks (×6.9 to ×9,530 at t = 0.2 to 0.005 m) and is basis-dependent; the condensed
   one is ×2.1 to ×2.26 of today's. Results through θz change materially even so; the
   leaves expected to move and their windows are in §4.2, written before any run.
6. **Integration.** *Decided (user sign-off, 4 Dec 2026):* closed form via the
   hierarchical basis (§3.5): corner bending = today's K_b, corner–bubble bending 0
   (F2), bubble–bubble ∫∇f₄∇f₄ᵀ = (81/20)·A·Σ∇λₐ∇λₐᵀ, shear closed form. No quadrature
   constants; exact; proven by tests in exact rational arithmetic.
7. **Composite.** *Decided (user sign-off, 4 Dec 2026):* yes, as ENGINEERING JUDGMENT
   (outside both papers), with unsymmetric-laminate patch, rank, isotropy and
   B-coupling tests. A-20 stays separate.
8. **Mass.** *Decided (user sign-off, 4 Dec 2026):* keep today's mass with a massless
   bubble; condensation is then exact for that model.
9. **Shear recovery operator.** *Decided (user sign-off, 4 Dec 2026):* recompute S at
   recovery (no new element state, simpler rebuild rule, A-8 builds rows once); store
   it only if a benchmark shows recovery is hot.
10. **Speed budget.** *Decided (user sign-off, 4 Dec 2026):* ≤ 1.5× on the element
    kernels and ≤ 1.2× on `shell/process!` (7200 triangles), measured.
11. **Isotropy and patch procedures.** [2004] is now ingested (`lee-bathe-2004-mitc3`).
    It settles the isotropy procedure (§9.1, PDF pp. 11–12), the zero-energy-mode
    procedure and the membrane and bending patch tests (Fig. 11 mesh). It has no
    shearing patch test. *Decided (user sign-off, 4 Dec 2026):* adopt §9.1 as written,
    with the derived constant-shear kernel check in place of a shearing patch test.
12. **d in tests.** *Decided (user sign-off, 4 Dec 2026):* d as a positional argument
    of the internal kernel, production passing the constant (not a public keyword); all
    four Table 3 columns tested, since d = 1/6 and 1/100 catch tying-point errors that
    d = 1/10,000 alone does not.
13. **Paper benchmarks.** *Decided (user sign-off, 4 Dec 2026):* yes; prefer
    independent published series (clamped-plate and skew-plate references); an Asap
    fine mesh is a flagged fallback; windows written before the runs.
14. **Scordelis–Lo.** *Decided (user sign-off, 4 Dec 2026):* drop the FinEtools DSG3
    percentages as references; keep the analytical value, cited to a primary source
    (logged, §12 N6).
15. **Recovery κ defect.** Registered as A-45 (user, 4 Dec 2026). *Decided
    (user sign-off, 4 Dec 2026):* its scope as in §6 (composite H omission and the legacy
    shear-design consumers included), fixed by piece 4 with the equilibrium test.
16. **d and the twist near-mechanism.** **Decided (user, 4 Dec 2026): option (a)**
    (§1.1, §9.2).
17. **`ShellDisplacements` rotations (new, S1).** *Decided (user
    sign-off, 4 Dec 2026):* keep the corner mean and document θx, θy as the mean of the corner
    rotations, not the MITC3+ centroid rotation θ₄; no bubble rows. Alternative: a 2×18
    operator that reports θ₄.

---

## 12. Critic findings: where each is handled, and what is logged only

| Finding | Where |
|---|---|
| B1 twist near-mechanism | §1.1 (numbers), §9.2 (check, fixture regression, A-41(c) expectations), Q16 decided |
| B2 drilling weight | §4.2 (table, condensed recommendation, windows), Q5 |
| S1 `ShellDisplacements` | §6, §8, Q17 |
| S2 tolerances | §9 preamble, §9.1, §9.2 (`test_shell_tri3.jl:53-54`) |
| S3 shearing patch test | §9.1 (constant-shear kernel check, derived; no shearing patch test), Q11 |
| S4 recovery defect | §6 (A-45, equilibrium test), §9.6, Q15 |
| S5 closed form | §3.3, §3.5, Q6 |
| N1 signatures | §7 (corrected) |
| N2 ĉ cancellation | §3.4 (corrected) |
| N3 tying-point distances | §1 (corrected) |
| N4 snapshot list | §9.5 (corrected) |
| N8 element-internal DOFs | preamble (stated) |
| N9 truncated 7-point weights | §2.5 |

**Logged, not pursued** (they do not change the element's results or their
verification; one line each, no analysis):
- **N5** Legacy has no MITC code (critic's search); port-log row "A-44 MITC3+: no legacy
  source" to be added to menegroth `engine/docs/port_log.md` by the user (shared doc).
- **N6** Scordelis–Lo "analytical −0.3024" is from FinEtools, uncited; cite a primary
  source (MacNeal & Harder 1985) and note the 0.3024 / 0.3086 spread in the literature
  when piece 5 re-bases the test.
- **N7** On curved and folded meshes the flat-facet element differs from [2014]'s:
  per-node directors change fold-line assembly, and the director-variation (t) terms in
  g_r are lost; "won't match the paper's curves" is unmeasured. The engine builds flat
  slabs and walls; curved shells are outside its scope today.
- **N10** k = 1 is an inference; [2014] says it builds on the "basic mathematical shell
  model" (refs [3, 35], PDF p. 12), not checked; [2004] gives no constitutive matrix
  (PDF p. 3).
