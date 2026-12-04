# A-44: ShellTri3 and CompositeShellTri3 → MITC3+ (design note)

Status: **draft for the user; no code until approved.** Register item A-44 (menegroth
`engine/docs/open_items_register.md`), decided by the user on 4 Dec 2026, fixing the
seventh zero-energy mode of A-41(c). Written against Asap `integration/phase0` at
85f4931; every `file:line` below is at that commit. A-7 is not merged there, so the
lines will move; the piece that lands rebases them.

**Where this sits in the frame.** This is Asap finite-element work (build-practices:
"Finite-element work lives in Asap"); it is not an engine slot. It replaces the
bending interpolation and the transverse-shear field of the two triangular shell
elements, the element-level static condensation that goes with them, and the shell
resultant kernel that A-8 piece 4 turns into recovery rows. No new mechanism: one
element formulation is replaced by another; DSG3 averaging and (if Q3 says so) the
Lyly–Stenberg–Vihinen scaling are deleted, not kept beside it.

**Source.** Lee, Y., Lee, P.S., Bathe, K.J. (2014), "The MITC3+ shell element and its
performance", *Computers and Structures* 138, 12–23. Corpus `source_id`
`lee-lee-bathe-2014-mitc3plus` (menegroth branch `a44/corpus-mitc3plus`). Pages below
are **PDF page indices** (printed page = PDF page + 11). The text layer garbles every
display equation, so all equations here were read from page renders (PDF pp. 2–5).
Everything marked *derived* is algebra on the paper's equations, not a statement in
the paper, and each such point has a test in §9.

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

This is exactly the paper's **in-plane twisting mode** (Fig. 4, PDF p. 3: "twisting of
the element about the axis normal to the mid-surface at the barycenter … with zero
transverse shear strains at that point"). The paper prescribes it on p. 5 as
θx¹ = θx³ = θy¹ = θy² = 1/√12 and θx² = θy³ = −2/√12 for the triangle of Fig. 4(a)
(nodes (0,0), (L,0), (0,L), L = 1). With xc = yc = 1/3 that is θ = k·(x − xc, y − yc)
with k = −3/√12 at all three nodes (checked node by node). MITC3+ gives it stiffness
through the linear part of the assumed shear field, Eq. (16), with tying points (D),
(E), (F) at distance d from the barycenter; with d ≠ 0 "only the six zero eigenvalues
corresponding to the six rigid body modes are obtained", and with d = 0 the twisting
eigenvalue "is zero" (p. 5). The paper fixes d = 1/10,000 (p. 5).

---

## 2. The paper's formulation

### 2.1 MITC3 (§2.1, PDF p. 2), for contrast

- Geometry, Eq. (1): x(r,s,t) = Σᵢ₌₁³ hᵢ xᵢ + (t/2) Σᵢ₌₁³ aᵢ hᵢ Vₙⁱ, with
  h₁ = 1 − r − s, h₂ = r, h₃ = s; aᵢ thickness, Vₙⁱ director at node i.
- Displacement, Eq. (2): u = Σ hᵢ uᵢ + (t/2) Σ aᵢ hᵢ (−V₂ⁱ αᵢ + V₁ⁱ βᵢ); αᵢ, βᵢ are the
  director rotations about V₁ⁱ, V₂ⁱ.
- Covariant strains, Eq. (3): e_ij = ½(gᵢ·u,ⱼ + gⱼ·u,ᵢ), with gᵢ = ∂x/∂rᵢ,
  u,ᵢ = ∂u/∂rᵢ, (r₁, r₂, r₃) = (r, s, t), Eq. (4).
- "Since the 3-node triangular shell finite element is flat, the covariant in-plane
  strain components are calculated using Eqs. (1)–(3)" (p. 2): in-plane strains are
  displacement-based; only transverse shear is assumed.
- Assumed shear, Eq. (5): ẽ_rt = e_rt⁽¹⁾ + c·s, ẽ_st = e_st⁽²⁾ − c·r, with
  c = (e_rt⁽³⁾ − e_rt⁽¹⁾) − (e_st⁽³⁾ − e_st⁽²⁾); tying points (1)–(3) on the edges, Fig. 2
  (drawn at the edge midpoints; the paper gives no coordinates for them).

### 2.2 MITC3+ kinematics (§2.2, PDF p. 2)

- Geometry, Eq. (6): x(r,s,t) = Σᵢ₌₁³ hᵢ xᵢ + (t/2) Σᵢ₌₁⁴ aᵢ fᵢ(r,s) Vₙⁱ, with
  a₄Vₙ⁴ = ⅓(a₁Vₙ¹ + a₂Vₙ² + a₃Vₙ³).
- Interpolation with the cubic bubble, Eq. (7):
  f₁ = h₁ − f₄/3, f₂ = h₂ − f₄/3, f₃ = h₃ − f₄/3, **f₄ = 27·r·s·(1 − r − s)**.
- Displacement, Eq. (8): u = Σᵢ₌₁³ hᵢ uᵢ + (t/2) Σᵢ₌₁⁴ aᵢ fᵢ (−V₂ⁱ αᵢ + V₁ⁱ βᵢ);
  α₄, β₄ are the rotations of the bubble node.
- Translations are not enriched: "the bubble function does not affect the mid-surface
  displacement" (p. 1). "Only the bending and transverse shear strain fields are
  enriched by the bubble function … static condensation can be carried out on the
  element level for the rotations α₄ and β₄" (p. 2). The bubble node lies on the flat
  surface of the three corners (p. 2).

### 2.3 MITC3+ assumed transverse shear (PDF pp. 3–4)

- Decomposition, Eq. (9): ẽ = ẽ^const + ẽ^linear. For MITC3 the constant part is the
  barycentre value, Eq. (10), and the linear part Eq. (11):
  ẽ_rt^linear = ⅓c(3s − 1), ẽ_st^linear = ⅓c(1 − 3r).
- Strains along the barycentre-to-corner lines, Eq. (12a), for 0 ≤ r, s ≤ 1:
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
- **d = 1/10,000**, "we choose and always use" (PDF p. 5).
- The tying points "have been selected to obtain a spatially isotropic element"
  (p. 3): no averaging over node orderings.
- MITC3i (p. 4): Eqs. (1)–(2) (no bubble) with Eq. (17). The paper studies it beside
  MITC3+; it also removes the twisting null mode (Table 2). Not proposed here (the
  user chose MITC3+); it is the fallback if Q1–Q2 go badly.

### 2.4 Integration and constants

- "the standard 7-point Gauss integration is employed to calculate the stiffness
  matrix of the MITC3+ shell element [2]. If the standard 3-point Gauss integration is
  used … all the basic numerical tests are also passed and similar convergence
  behaviors are observed" (PDF pp. 10–12). The paper does **not** print the 7-point
  points and weights (it cites Bathe, *Finite Element Procedures*, 1996). **Q6.**
- The paper gives **no constitutive law**: no plane-stress matrix, no shear correction
  factor. **Q4.**

### 2.5 Reproduction check (prototype, not Asap code)

To check the mapping in §3 before writing it down, a short scratch prototype in Julia
(flat facet, local DOFs [u v w θx θy] per corner plus [θx₄ θy₄], CST membrane,
Eqs. (7), (8), (17), Table 1, 7-point rule, plane-stress bending t³/12·D, shear
k·G·t·I) was run on the paper's single-element case (Fig. 4(a), t/L = 1/10,000,
E = 1.7472×10⁷, ν = 0.3, p. 5). With **k = 1** it reproduces every eigenvalue of
Table 3 (MITC3+) and Table 2 (MITC3i) for d = 1/6, 1/10, 1/100, 1/10,000 to all five
printed digits, including the twisting eigenvalue (3.6928E+01, 1.3302E+01, 1.3306E−01,
1.3599E−05 for MITC3+) and the six zero eigenvalues (|λ| ≤ 5×10⁻¹³). With k = 5/6
the shearing (S) modes come out 389.23 and 980.0 instead of the printed 4.6707E+02
and 1.1760E+03. With d = 0 it has seven zero eigenvalues, as the paper says. The
condensed 15×15 matrix has exactly six zero eigenvalues. The 7-point constants in the
prototype were typed from memory (10 digits), which is one reason for Q6; the
prototype stays in the scratchpad (`a44/mitc3plus_proto.jl`) and becomes the Table 3
test of piece 1.

So: (a) the flat-facet reading of the paper in §3 is right; (b) the paper's tables
use no shear correction factor (k = 1). (b) is an inference from reproduction; the
paper does not state it.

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

**What this is called.** On a flat plate (and on each facet of a folded plate) this
*is* MITC3+. On a curved shell the paper's element uses nodal directors Vₙⁱ (one per
node, from the true surface), 5 DOF per node and no drilling. Asap uses the facet
normal at every node, 6 global DOF per node and a drilling penalty, so on curved
shells the result is a **flat-facet specialisation of MITC3+**, not the paper's
element: faceting error is added, and the Scordelis–Lo, cylinder and hyperboloid
results will not match the paper's curves even at convergence rate level. **Q1.**

### 3.3 Element assembly

Local DOF order: today's 18 (`[u v w θx θy θz]` × 3) plus the bubble `[θx₄ θy₄]`
= 20. Build K₂₀ = K_m + K_b + K_s (+ drilling, §4.2), then condense:

    K = K_cc − K_cb · K_bb⁻¹ · K_bc,      (K_bb is 2×2, explicit inverse)

The load on the bubble DOFs is zero: Asap shell loads are nodal translations only
(`_accumulate_shell_pressure!`, `load_assembly.jl:143-157`, pA/3 per node, which is
the consistent load of Eq. (8) because w uses hᵢ), and Asap has no distributed
moments. So the condensed load term is zero and the recovery term C of A-8 stays
zero (§6). Piece 1 asserts this.

Implementation follows the paper's basis (Eq. (7), θ₄ the rotation at the
barycentre, since f₄(⅓,⅓) = 1 and fᵢ(⅓,⅓) = 0). *Derived:* the same element written
hierarchically, θ = Σhᵢθᵢ + f₄·(θ₄ − θ̄), θ̄ = mean of corner θ, is a change of
variables inside the element; the condensed 18×18 K is identical. Two facts follow
from Eq. (7) and are used below; both get tests:

- **(F1)** ∇f₄ = 27·(s(1 − 2r − s), r(1 − r − 2s)) vanishes at the barycentre.
- **(F2)** ∫∇f₄ dA = 0 over the element (f₄ = 0 on the boundary).

Consequences: in the hierarchical basis the corner bending block is exactly today's
constant-curvature K_b (cross terms with the bubble integrate to zero by F2), and the
bubble adds a 2×2 bending block plus its shear coupling.

### 3.4 Shear

`_Bsmat!` and `_add_Bsmat_ordering!` are deleted. The new operator gives Cartesian
γ(r,s) = B_s(r,s)·d₂₀ from Eq. (17): evaluate γᵣ, γₛ rows (from Eq. (8): ∇w with hᵢ,
β with fᵢ including the bubble) at the six tying points, combine per Eqs. (15)–(17),
map with J⁻ᵀ. The integrand is quadratic (linear field squared), so the 3-point and
7-point rules are both exact for it.

Numerics: ĉ is a difference of strains sampled 3d = 3×10⁻⁴ apart (in r, s), so it
loses about 3.5 of Float64's ~16 digits. The twisting stiffness is O(d²) by design
(Table 3: 1.3599E−05 at d = 1/10,000). The dual-number derivative test
(`test/derivatives/test_element_kernels.jl:193-220`) checks that this stays within its
tolerance.

### 3.5 Bending integration

The bubble curvature is quadratic, so the bubble–bubble bending integrand is degree 4.
The paper's 7-point rule (degree 5) integrates it exactly; the 3-point rule does not
(the paper says the 3-point element also passes the basic tests, p. 12). Plan: the
paper's 7-point rule for the whole stiffness, constants from a cited source, or exact
closed-form integration of the same polynomials (a cited triangle-monomial formula),
which gives identical numbers. **Q6.**

### 3.6 Lyly–Stenberg–Vihinen scaling

MITC3+ is Eqs. (6)–(8) and (17) with standard integration; the paper applies no
stabilisation factor to the shear, and the Table 3 reproduction (§2.5) has none.
Keeping `t³/(t² + 5/18·2A)` (`shell.jl:620`, `composite.jl:178-179`) would make the
element something other than MITC3+, and the factor is the reason today's shear
recovery is inconsistent with the stiffness (§6). **Proposal: delete it from both
elements**, with the `shear_stab` field and keyword (`shell.jl:61, 79-81, 113, 134,
140, 152, 174, 178, 190, 223`). Legacy hashes `sh.shear_stab`
(`StructuralSynthesizer/src/analyze/asap/asap/model_sync.jl:50`) and would be edited in
the same piece. **Q3.**

### 3.7 Shear correction factor

Asap's `κ` (default 5/6, `shell.jl:59, 111, 132`) multiplies G in
`_transverse_shear_D` (`shell.jl:465-470`). The paper states no constitutive law; its
tables correspond to k = 1 (§2.5). Proposal: keep `κ` as a material input with
default 5/6 (the Reissner–Mindlin plate that `test/navier_plate.jl` references are
written for), and run the Table 3 test with κ = 1. **Q4.**

---

## 4. Membrane, drilling, coupling

### 4.1 Membrane

Unchanged. The paper computes in-plane strains displacement-based from Eqs. (1)–(3)
(p. 2) and does not enrich translations (p. 1); for a flat facet with linear hᵢ that
is the CST. `membrane_only` elements (`shell.jl:608-612`) return before bending, so
they, `condense_floor` (membrane only, `_floor_element_K!`,
`floor_condensation.jl:336`) and their snapshot leaves are unchanged.

For a homogeneous isotropic element there is no membrane–bending coupling (as today).

### 4.2 Drilling

Not in the paper (MITC3+ has 5 DOF per node). The Hughes–Brezzi penalty
(`shell.jl:516-546`) is kept unchanged in form; it touches only u, v, θz and is zero
on rigid modes, so it does not interact with the bubble. One open point: its weight is
the mean of the six bending-rotation diagonals of K (`:518`). Those diagonals change
with the new shear field either way, so the drilling stiffness, and through ω every
in-plane result that involves θz (Cook's membrane, the diaphragm block of the
snapshot), changes somewhat whatever is chosen. The choice is which matrix the mean is
taken from: the uncondensed corner block, or the condensed K (a Schur complement, so
its diagonals are lower or equal). **Q5.**

### 4.3 Composite laminate (A, B, D, H)

The kinematics of §3 do not depend on the material, so `CompositeShellTri3` takes the
same B operators: N = Aε₀ + Bκ, M = Bε₀ + Dκ, shear with H in place of κGt.
*Derived:* the B coupling with the bubble vanishes exactly: ε₀ is constant (CST), so
∫ε₀ᵀ B κ_bubble dA = ε₀ᵀ B ∫κ_bubble dA = 0 by F2. The bubble therefore couples
through D and H only; B still couples corners as today. The LSV factor on H
(`composite.jl:176-182`) goes with Q3.

Not covered by the paper: the paper's element and all its tests are isotropic and
homogeneous (E, ν only). MITC3+ with a laminate ABD + H is an extension; its basis is
that the assumed-strain field is material independent, and its evidence would be our
own tests (§9.1 patch tests with an unsymmetric laminate, rank, the F2 coupling test).
The composite recovery path is broken today (A-20) and stays out of A-8 rows until
A-20 is fixed. **Q7.**

---

## 5. Mass and geometric stiffness

The paper is linear static only; it says nothing about mass or geometric stiffness.
It says the element "can directly be extended for large deformation analyses"
(p. 12) and that its geometry "would remain flat … if a large deformation analysis
were pursued" (p. 2).

- **Geometric stiffness** (`local_geometric_stiffness`, `geometric_stiffness.jl:315-353`
  and `:396-422`) uses only ∂w/∂x, ∂w/∂y with linear hᵢ and membrane forces. Eq. (8)
  does not enrich w, so K_G is unchanged. *Derived:* since K_G has no bubble entries,
  the buckling eigenproblem's bubble rows read K_bc u + K_bb b = 0, so condensing K
  first is exact for `solve_buckling!`. The membrane forces it uses are unchanged in
  formula (§6).
- **Mass** (`process!`, `shell.jl:790-807`; `local_mass`, `mass.jl:405-487`,
  `:516-586`): rotary inertia at the corners from linear interpolation. Proposal: keep
  it, with the bubble massless. Then condensing K is exact for modal analysis too
  (same argument). A "consistent" rotary inertia with Eq. (7) would put mass on the
  bubble, which static condensation cannot carry exactly (it would need dynamic
  condensation or two global DOFs per element). Note that the existing consistent
  rotary terms are then consistent with hᵢ, not with Eq. (7). **Q8.**

---

## 6. Recovery (centroid resultants) and A-8 piece 4

Today: `ShellInternalForces(::ShellTri3, u, ws)` (`shell_forces/recovery.jl:67-107`),
`bending_moments` (`shell.jl:859-886`), `bending_moments!` (`shell.jl:931-957`), all at
the centroid. With the bubble condensed, the bubble rotations are recovered from the
corner DOFs, b = −K_bb⁻¹K_bc·d₁₈ (no bubble load, §3.3).

- **N**: unchanged (CST, constant).
- **M**: *derived* from F1, κ at the barycentre is Σᵢ₌₁³ ∇hᵢθᵢ (the bubble and the
  −f₄/3 terms drop out). So the moment kernel is today's formula,
  M = (t³/12)·Dps·Bb·d₁₈, needing no bubble DOFs, and by F2 it is also the element
  mean of M. Values change only because u changes. `bending_moments!` and
  `ShellMomentWorkspace` keep their form; so do `ply_stresses` (`composite.jl:351-405`)
  and the point queries in `shell_queries.jl`.
- **Q**: at the barycentre the linear part of Eq. (17) vanishes (3s − 1 = 1 − 3r = 0),
  so γ(centroid) is Eq. (15), which depends on the bubble through tying points A, B, C.
  The shear kernel becomes γ_c = S·d₁₈ with S = B_s,c(centroid) − B_s,b(centroid)·K_bb⁻¹K_bc,
  a 2×18 operator per element (stored at `process!`, 288 bytes, or recomputed at
  recovery; **Q9**). By the same argument as F2 (∫(3s − 1) dA = ∫(1 − 3r) dA = 0) it is
  also the element mean of γ.
- **Constitutive consistency.** Today Q uses `κ_shear = 5.0/6.0` hard-coded and no LSV
  factor (`recovery.jl:100-104`, composite `:148-153`), while K uses `elem.κ` and the
  LSV factor. A shell built with κ = 0.8 (the snapshot's `shell_model`,
  `snapshot.jl:383`) recovers Q with 5/6. Pre-existing defect, recorded here for the
  register; piece 4 below uses the stiffness's own shear modulus.
- **A-8 piece 4 (shell R).** Rows stay linear in u_e with C = 0, 18 coefficients per
  row, built as the A-8 note says (`docs/solve_plan.md`, §2.4: kernel on unit vectors
  of the element DOFs). The `_shell_resultants!(out, el, u_e, ws)` kernel of A-8
  piece 2 must include S for Qxz, Qyz; the rows for N and M are unchanged in form. The
  shell R depends on t, E, ν, κ and geometry through K_bb⁻¹K_bc, which is the same set
  K_e depends on, so the A-8 rebuild rule does not grow. This is why A-44 must land
  before piece 4.

---

## 7. Sensitivities, types, speed

- `_shell_K_global` (`shell.jl:644-652`) and `_shell_local_K` (`:584-633`) stay generic
  in the number type; the 2×2 inverse is written out so dual numbers pass. Callers:
  `_dK_u_element(::ShellTri3, …)` (`sensitivity.jl:320-326`),
  `test/derivatives/test_element_kernels.jl:193-220`,
  `test/test_type_stability.jl:119, 146`. If Q3 removes `shear_stab`, the
  `_shell_local_K` signature loses an argument at all three.
- Extra work per element: 2 more DOFs (20×20 local); bending at 7 points; tying
  strains at 6 points (cheap closed forms); the condensation (a 2×2 solve and a rank-2
  update of 18×18, about 1.3 kflop) replaces three DSG3 orderings. Expected well under
  2× today's kernel; measured, not assumed.
- Budget (proposal, ENGINEERING JUDGMENT, **Q10**): `kernels/global_K!(ShellTri3)` and
  `kernels/process!(ShellTri3)` ≤ 1.5× the base, `shell/process!` (7200 triangles,
  `benchmark/benchmarks.jl:115-121`) ≤ 1.2× the base, no new allocations in recovery.
- JET clean on the new kernels (added to `test_type_stability.jl`).

---

## 8. Files touched

Asap:
- `src/Elements/shell/shell.jl`: header and docstrings (`:1-21`, `:40-104`, `:370-375`,
  `:559-583`); `_Bsmat!`/`_add_Bsmat_ordering!` deleted (`:388-444`); new kernels (shape
  functions Eq. (7), tying strains, Eq. (17) operator, bubble bending block,
  condensation); `_shell_local_K` (`:584-633`); `shear_stab` field and constructors if
  Q3.
- `src/Elements/shell/composite.jl`: `local_K` (`:129-197`).
- `src/Analysis/shell_forces/recovery.jl` (`:67-107`, `:116-165`) and
  `types.jl` (`ShellForcesWorkspace`, `:30-42`): shear with S and the stiffness's own
  shear modulus.
- Unchanged: `geometric_stiffness.jl`, `mass.jl` (if Q8 as proposed),
  `floor_condensation.jl`, `load_assembly.jl`, `sensitivity.jl` (beyond the signature).
- Tests (§9), `benchmark/benchmarks.jl` (no new entries needed), this note.

menegroth legacy: `model_sync.jl:44-51` (if Q3); legacy test windows only where §9.5
finds a change.

---

## 9. Tests

### 9.1 The paper's basic tests (PDF pp. 4–5)

- **Isotropy**: "The element behavior should not depend on the sequence of node
  numbering"; the procedure is in the paper's refs [1, 10], not in this paper. Test:
  the global 18×18 K is invariant (to roundoff) under the three cyclic node orderings
  and under reflection, on a general triangle. (Ingesting ref [1], Lee & Bathe 2004,
  would give the exact procedure; **Q11**.)
- **Patch tests**: membrane, bending, shearing ("The constant stress fields should be
  calculated to pass the patch tests", p. 4; definitions in refs [1, 2]). Test each on
  a distorted patch with an interior node: constant N, constant M, constant Q
  recovered in every element to 1e-10 relative, for `ShellTri3` and for an unsymmetric
  laminate `CompositeShellTri3`.
- **Zero energy mode test**: "the number of zero eigenvalues of the stiffness matrix of
  a single unsupported element" (p. 4–5). Test: exactly 6 zero eigenvalues for the
  condensed 18×18 (with drilling) and the uncondensed 20×20, on a general triangle, a
  needle triangle and the Fig. 4(a) triangle; with d = 0 in a test-only call, 7 (so
  the test can fail).
- **Table 3 reproduction** (PDF p. 5): uncondensed element without θz and drilling (the
  paper's 17 DOF), Fig. 4(a) triangle, t = 1e-4, E = 1.7472e7, ν = 0.3, κ = 1,
  eigenvalues 7–17 against the printed values at their printed five digits, for d = 1/6,
  1/10, 1/100, 1/10,000. The production element has d fixed at 1/10,000; the other d
  values need a kernel argument used only by this test (or only d = 1/10,000 is tested;
  **Q12**).
- *Derived facts*: F1 and F2 numerically; condensed K identical in the paper's and the
  hierarchical basis; composite B-coupling with the bubble is zero (§4.3); centroid M
  equals today's formula on the same u (§6).

### 9.2 A-41(c) regressions

- Single triangle attached at one node of a frame: non-singular, residual at machine
  precision, against a hand check.
- `test/integration_and_api/test_mixed_model.jl`: "Shell load transfers to cantilever
  beam" (`:462`), "Slab on beam" (`:511`), "Beam displacements along length" (`:614`):
  today they pass on sign checks with |u| ~ 1e13 m or arbitrary amounts of the null
  mode; they get closed-form or hand-check expectations written before the run.
- `test/elements/shell/test_shell_tri3.jl:53-54`: `rbm_count >= 6` becomes `== 6`.

### 9.3 The paper's benchmarks

The paper prints problem data but **no numerical results**: all convergence results
are plots of the s-norm error Eh (Eqs. (18)–(21)) against h (Figs. 8, 10, 12, 13,
15, 16, 18–21), with MITC9 reference solutions we do not have. No number is taken
from the plots. What can be used:

- Clamped square plate (Fig. 7, PDF p. 6): 2L × 2L, L = 1, E = 1.7472×10⁷, q = 1,
  ν = 0.3, quarter model with u_x = θy = 0 on BC, u_y = θx = 0 on DC, all fixed on AB
  and AD (PDF p. 7), N = 4…64, t/L = 1/100, 1/1000, 1/10,000.
- Simply supported 60° skew plate (Fig. 9, PDF pp. 6, 8): edges 2L, u_z = 0 on all
  edges, N = 8…128.
- Cylinder (Fig. 11, Eq. (22), PDF pp. 7–9) and hyperboloid (Fig. 17, Eqs. (23)–(24),
  PDF pp. 9–10): curved, so faceted in Asap (Q1).

Proposal: the two flat plates as convergence tests against our own fine-mesh
reference (Asap MITC3+ at N = 128 or a Kirchhoff/Mindlin series where one exists),
checking the paper's claim of near-uniform behaviour: the error ratio between
successive meshes about 4 (k = 2 in Eq. (21)) and similar across the three
thicknesses. Windows are ENGINEERING JUDGMENT, written before the runs. **Q13.**

### 9.4 Asap's existing benchmarks: what changes

| Test | Reference | Expected |
|---|---|---|
| `test_plate_analytical.jl` (Navier SS square, point load, 2:1 rectangle, convergence, thickness) | Mindlin series, `test/navier_plate.jl` | References stay. The error model in the header (`:20-29`) includes e_stab from LSV; if Q3 deletes LSV that term goes and the windows are rewritten before the run. |
| `test_benchmarks.jl` Navier (`:30`), cantilever plate (`:179`), pure bending (`:336`), composite plate (`:526`) | loose windows (80–130 %, 0.5–2×, 20 %) | values change; windows tightened to a stated error model |
| `test_benchmarks.jl` membrane patch (`:278`), Cook's membrane (`:379`) | membrane | unchanged unless Q5 changes the drilling weight |
| `test_scordelis_lo.jl` | analytical −0.3024 (`:186`) and FinEtools DSG3 percentages (`:28-35`) | the FinEtools numbers are results of the DSG3 element, not reference values; the "within 20 points of FinEtools" check (`:221-226`) is re-based on the analytical value only. **Q14.** |
| `test_finetools_validation.jl` twisted beam (`:319-340`) | checks constants only | unchanged |
| `test/sensitivity/test_exact_properties.jl`: pure bending 1/t³ (`:263`), Navier convergence C ≈ 0.6 (`:376`) | exactness / judgment | re-checked: with shear ∝ t and bending ∝ t³ the 1/t³ scaling is exact only where shear energy is zero |
| derivative kernels, type stability | FD / inference | must pass unchanged |

### 9.5 Snapshot rebaseline

Run `snapshot/run.sh` with `--rtol` against the A-7-merged base. Blocks with full
(bending) shells, whose S, u, reactions, element K, internal forces, buckling and
sensitivities change: `shell` (1916 leaves; its `membrane_only` model should not),
`composite` (153), `mixed` (775), `trib` (232), `diaphragm` (187; full `ShellTri3`
via `Diaphragm`, `diaphragm.jl:148-158`), `meshing` (182; the solved plate), `step4`
(1243; `patched_static`, `parametric_*` with one shell, `areaload_*`,
`us_shell_static`), `sensitivity` (6). Expected unchanged: `floor` (61, membrane
only), `frame`, `portal`, `springs`, `truss`, `rigidlink`, `tributary`, `degenerate`,
and geometry leaves of every shell (area, LCS, R, ecoords_e, centroid, M).
`LEAF_COUNTS` does not change. The merge commit lists every changed leaf path and every
expected-unchanged leaf that changed (each of the latter is a finding).

### 9.6 Legacy comparison

Run the legacy suites that build `ShellTri3` before and after and list each changed
number: StructuralSizer `test_fea_flat_plate.jl`, `slabs/test_story_shell.jl`,
`slabs/test_panel_shell_beams.jl`, `slabs/test_opening_punching.jl`,
`slabs/test_wall_supports.jl`, `slabs/test_slab_edge.jl`, `walls/test_walls.jl`;
StructuralSynthesizer `analyze/test_story_shell_*.jl`, `test_wall_*.jl`,
`test_foundation_*.jl`, `test_diaphragm_master.jl`, `test_mesh_refinement.jl`,
`core/test_core_shaft.jl`. Producers: flat-plate FEA
(`StructuralSizer/src/slabs/codes/concrete/flat_plate/analysis/fea/*`), story shell,
walls, mat foundations, semirigid mesh. No legacy expectation is edited without a
cited source (rule 17).

### 9.7 System report (build-practices 12b)

Sweeps with relations written first: d (fixed in production, test-only), t/L from
1/10 to 1/10,000, mesh distortion (the paper's 1:2:…:N edge grading, Fig. 14), κ,
drilling scale. Weird configurations: needle and near-collinear triangles (A-43(a)),
single-node-attached triangles, folded plates, warped meshes, composite unsymmetric
laminates.

---

## 10. Pieces

Lands after A-7 merges and before A-8 piece 4. Shell files only, so it can run beside
A-8 pieces 1–3. Each piece: own branch, critic, memory record before the commit.

| Piece | Content | Pass |
|---|---|---|
| 0 | This note | user approval of Q1–Q14 |
| 1 | MITC3+ kernels (Eq. (7) shape functions, tying strains, Eq. (17) operator, 7-point bending, condensation) as internal functions; no caller changes | §9.1 all, including Table 3 to printed digits and the derived facts; JET clean |
| 2 | `ShellTri3` on the new kernel; `_Bsmat!` family, DSG3 averaging and (Q3) LSV deleted; docstrings fixed; drilling weight per Q5 | §9.2; all shell tests with windows written before the run; derivative and type-stability tests; benchmark within the Q10 budget |
| 3 | `CompositeShellTri3` on the same kernel | composite tests; unsymmetric-laminate patch tests; B-coupling test |
| 4 | Shell recovery: Q from S with the stiffness's shear modulus; N, M unchanged in form | constant-Q patch recovered exactly; recovery Q equals the element-mean shear of the stiffness; snapshot internal-force leaves explained |
| 5 | Paper's flat-plate convergence studies; Navier/Scordelis–Lo re-based; system report | §9.3, §9.4, §9.7 |
| 6 | Snapshot rebaseline; legacy comparison; register (A-44 closed, the recovery κ defect, A-41(c) closed) | §9.5, §9.6; critic |

---

## 11. Open questions for the user

1. **Flat facet vs nodal directors.** Accept the flat-facet specialisation (facet
   normal at every node, 6 DOF with drilling), which is exactly MITC3+ on flat plates
   and differs on curved shells? Or bring in nodal directors (smoothed normals,
   5-DOF-per-node handling at shell nodes), a much larger change? Recommendation: flat
   facet.
2. **Name.** Call the element "MITC3+ (flat-facet)" in docstrings, with the paper
   cited, and state that curved shells are faceted?
3. **LSV scaling.** Delete `shear_stab` and the t³/(t² + α·2A) factor from both
   elements (the paper's element has none)? This changes the public `ShellTri3`
   keyword and the legacy hash in `model_sync.jl`.
4. **Shear correction factor.** Keep `κ` (default 5/6) as a material input? The paper
   states none; its Table 3 corresponds to κ = 1.
5. **Drilling weight.** Compute the drilling penalty's weight from the condensed or the
   uncondensed bending diagonals (changes in-plane results slightly if condensed)?
6. **7-point rule.** The paper uses the "standard 7-point Gauss integration" without
   printing it. Source for its points and weights (ingest Bathe 1996 or another
   reference), or exact closed-form integrals with a cited monomial formula? 3-point
   is not proposed (inexact for the bubble block).
7. **Composite.** Apply MITC3+ to `CompositeShellTri3` (ABD + H) although the paper
   covers isotropic homogeneous plates only, with our own tests as the evidence?
8. **Mass.** Keep today's corner rotary inertia and a massless bubble (static
   condensation exact for modal)? Or a consistent rotary inertia with the bubble
   (needs dynamic condensation)?
9. **Shear recovery operator.** Store the 2×18 S per element at `process!` or recompute
   it at recovery?
10. **Speed budget.** ≤ 1.5× on the element kernels and ≤ 1.2× on `shell/process!`
    (7200 triangles)?
11. **Isotropy procedure.** Ingest Lee & Bathe 2004 (the paper's ref [1]) for the exact
    isotropy and patch test procedures, or accept the tests of §9.1?
12. **d in tests.** Allow a test-only argument to vary d for the Table 3 columns, or
    test only d = 1/10,000?
13. **Paper benchmarks.** Clamped and skew plates against our own fine-mesh reference,
    checking convergence order and thickness uniformity (no numbers from the plots)?
14. **Scordelis–Lo.** Drop the FinEtools DSG3 percentages as references and keep only
    the analytical −0.3024?
15. **Recovery κ defect.** Register the hard-coded κ = 5/6 and missing LSV factor in
    shear recovery (`recovery.jl:100-104`, `:148-153`) as its own item now, fixed by
    piece 4?
