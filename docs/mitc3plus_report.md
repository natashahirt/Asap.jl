# A-44 piece 5: MITC3+ (flat-facet) convergence studies and system report

Design note: `docs/mitc3plus_plan.md` §9.3, §9.4, §9.7, §11 Q13–Q14, §12 N6–N7.
Build-practices 12b: relations are written first (§1, committed before any run), then
results (§2), failed runs kept (§3), self-review (§4).

Sources (PDF page indices): **[2014]** `lee-lee-bathe-2014-mitc3plus` (printed = PDF +
11); **[2004]** `lee-bathe-2004-mitc3` (printed = PDF + 944).

**Reference values.** The corpus was searched (all families and roles) for independent
clamped-square-plate, 60° skew-plate and Scordelis–Lo values (Timoshenko &
Woinowsky-Krieger, Morley, Razzaque, MacNeal & Harder, Belytschko et al.): none is in
the corpus (only citations of Timoshenko & Woinowsky-Krieger by title, in ACI 336.2R
and Bowles, with no plate coefficients). [2014] prints no numbers for its benchmarks
(plots only, MITC9 references not given). So every plate reference below is an
**Asap fine-mesh fallback, not an independent reference** (Q13), and Scordelis–Lo keeps
−0.3024 "as used in FinEtools; primary source (MacNeal & Harder 1985) not in the
corpus".

---

## 1. Relations written before the runs (2026-12-08 18:20 EST; committed before any run)

Notation: e(N) = |w_N − w_ref| / |w_ref| (centre deflection), ρ(N) = e(N)/e(2N),
h = element size, C₂ = e(N)/(h/L)², C₁ = e(N)/(h/L). Every window is ENGINEERING
JUDGMENT unless marked *derived*. A miss is reported as a finding; no window is edited
after a run.

### 1.1 Problems (read from the renders)

- **Clamped square plate** ([2014] Fig. 7, PDF pp. 6–7; [2004] Eq. (49), PDF p. 12):
  2L × 2L, L = 1, E = 1.7472e7, ν = 0.3, q = 1, quarter ABCD with A = (0,0) on the
  clamped corner and C = (L, L) the plate centre. BCs as printed: u_x = θ_y = 0 on BC
  (x = L), u_y = θ_x = 0 on DC (y = L), all five fixed on AB and AD. h = L/N. Mesh
  patterns (a) and (b) of Fig. 7 (zoomed render: (a) diagonals A→C direction, "/";
  (b) the other diagonal, "\").
- **60° skew plate** ([2014] Fig. 9, PDF pp. 6, 8): rhombus with edges 2L, corners
  (0,0), (2L,0), (3L, √3L), (L, √3L); u_z = 0 on all edges, rotations free ("soft"
  simple support, as printed); uniform pressure (magnitude not printed; q = 1 used, the
  errors are relative). Mesh as Fig. 9(b): N × N parallelogram cells split along the
  long diagonal (30° lines). h = 2L/N. Centre (1.5L, √3L/2) is a node for even N.
- **Rotation mapping.** [2014] Eq. (8) writes the rotation of the director as
  −V₂α + V₁β, so α is the rotation about V₁ (x) and β about V₂ (y), right-handed;
  the printed BCs already use θ_x, θ_y. Asap's θx, θy are right-handed global
  rotations (note §3.2 item 2: u_x = z·θy, u_y = −z·θx), so paper θ_x ≡ Asap θx and
  paper θ_y ≡ Asap θy, no sign change. Check: on BC (x = L, symmetry) the slope
  ∂w/∂x = 0, i.e. no rotation about y: θy = 0. ✓
- **In-plane DOFs.** [2014]'s element has 5 DOF/node (no θz). For a flat isotropic
  plate the membrane and drilling DOFs (u, v, θz) are decoupled from (w, θx, θy) and
  unloaded (*derived*: no B coupling, drilling touches u, v, θz only), so they are
  fixed at every node in the convergence studies. §1.4 (drilling) tests this decoupling
  instead of assuming it.

### 1.2 Clamped plate convergence (t/L = 1/100, 1/1000, 1/10,000; N = 4…64)

Reference: Asap, pattern (a), N = 256 (finer than the note's N = 128 so that the
reference error, ≈ e(64)/16 at order 2, does not distort the N = 32→64 ratio).
[2014]'s claim (PDF p. 7, Eq. (21)): E_h ≈ C·h^k, k = 2, C independent of t. Windows:

| id | relation | window |
|---|---|---|
| W1 | order 2 in deflection, both patterns, every t | ρ(8), ρ(16), ρ(32) ∈ [3.0, 5.0]; ρ(4) reported, ∈ [2.0, 6.0] |
| W2 | C independent of thickness | max_t C₂ / min_t C₂ ≤ 2.0 at N = 16, 32, 64, each pattern |
| W3 | size of the constant (same error model as `test_plate_analytical.jl`) | C₂ ≤ 2 for N ≥ 8 |
| W4 | no locking at the reference (*derived*: the Mindlin shear term is O((t/L)²) ≈ 1e-6 and e(256) ≲ 2/256² ≈ 3e-5) | normalised w_ref·D/(qL⁴) at t/L = 1/1000 and 1/10,000 agree to 1e-3 |
| W5 | (*derived*, exact for the discrete problem) with the energy written as bending (∝ D) + shear (∝ κGt) and the load scaled by 1/D, the minimum potential energy is non-decreasing in the shear weight κGt/D ∝ 1/t², so the normalised compliance c = Fᵀu·D/(q²L⁶) is non-increasing as t decreases, on any fixed mesh | c(1/100) ≥ c(1/1000) ≥ c(1/10,000) at every N (to 1e-12 relative) |
| W6 | patterns (a) and (b) reach the same reference | |w_ref(a) − w_ref(b)|/w_ref ≤ 1e-3 at N = 256 |

[2014]'s s-norm (Eqs. (18)–(20)) is **not computed**: it needs the reference strain
field on a nested mesh with the bubble and the assumed shear recovered and a degree-4
quadrature; that is not cheap. In its place, the compliance error
e_c(N) = |Fᵀu_ref − Fᵀu_N| / Fᵀu_ref (external work, a global measure) is reported with
the same order-2 window as W1. It is a proxy, not [2014]'s E_h: MITC is not a nested
Galerkin method, so e_c is not the energy-norm error.

### 1.3 Skew plate convergence (same thicknesses; N = 8…128)

Reference: Asap N = 256. **Expected order before the run:** the 120° obtuse corners
(at (2L,0) and (L,√3L)) are singular. *Derived* in the Kirchhoff limit: w = r^μ sin(μφ)
with μ = π/α is harmonic, hence biharmonic, and gives w = 0 and Δw = 0, so M_n = 0, on
both straight edges; for α = 2π/3, μ = 3/2, so curvatures ~ r^(−1/2). The energy-norm
error of linear-rotation elements on uniform meshes is then O(h^(μ−1)) = O(h^½), and
the error of the centre deflection (a functional far from the corner, duality /
pollution argument) O(h^(2(μ−1))) = O(h). ENGINEERING JUDGMENT that the soft-support
Mindlin plate keeps this exponent. So **order 1 is expected, ratio ≈ 2, not 4**; the
same for e_c.

| id | relation | window |
|---|---|---|
| S1 | order ≈ 1 | ρ(16), ρ(32), ρ(64) ∈ [1.6, 3.0] |
| S2 | constant independent of t | max_t C₁ / min_t C₁ ≤ 2.0 at N = 32, 64, 128 |
| S3 | as W5 (*derived*) | c(1/100) ≥ c(1/1000) ≥ c(1/10,000) |

### 1.4 Sweeps (§9.7)

| sweep | setup | relation (written first) |
|---|---|---|
| **d** (test-only kernel, d ∈ 1/6, 1/10, 1/100, 1/10,000) | single element: [2014] Fig. 4(a) triangle, t = 1e-4, κ = 1, no drilling (Table 3 setting); plate: clamped (a), N = 16, t/L = 1/1000 | twist eigenvalue ∝ d² (note §1.1: O(d²)): λ(d)/λ(1/10,000) within 5 % of (10⁴d)² for d ≤ 1/100; at 1/6, 1/10 the deviation is reported. Plate: |w(1/100) − w(1/10,000)|/w ≤ 1e-3 (the ĉ term is O(d²) in K); w(1/6), w(1/10) reported. Also: the test-only kernel at d = MITC3PLUS_D equals production `local_K` to 1e-14 relative. |
| **t/L** 1/10 … 1/10,000 (locking) | clamped (a), N = 16, own N = 256 reference each | e(16) at 1/10,000 ≤ 2 × e(16) at 1/100 (no locking); W5 ordering over all four (*derived*) |
| **distortion** ([2014] Fig. 14, PDF p. 8: each edge in ratio L₁:L₂:…:L_N = 1:2:…:N, PDF p. 9) | clamped quarter, N = 4…64, smallest cells at A (edges AB, AD) and at C (edges DC, BC), interior nodes at the intersections of the lines joining opposite edge points, cells split "/"; reference: uniform N = 256 | ρ(16), ρ(32) ∈ [3.0, 5.0]; e_graded(N)/e_uniform(N) ≤ 5 for N ≥ 16; max_t C₂/min_t C₂ ≤ 3 at N = 32, 64 |
| **κ** 5/6 vs 1 | clamped (a), N = 16, t/L = 1/10 … 1/10,000 | *derived* (W5 argument with κ): c(5/6) ≥ c(1) on every t. Judgment: 0 ≤ (c(5/6) − c(1))/c(1) ≤ 5 (t/L)² for t/L = 1/10, 1/100; ≤ 1e-6 for 1/1000, 1/10,000 |
| **drilling scale** 0.1, 1, 10 | in-plane: Cook's membrane, 16 × 16 (as `test_benchmarks.jl`); plate: clamped (a), N = 16, t/L = 1/1000, with u, v, θz **free** inside (only the printed BCs) | *derived*: Cook tip displacement non-increasing in the scale (the penalty adds a PSD term); judgment: |u(10) − u(0.1)|/u(1) ≤ 20 %. Plate, *derived*: w equals the fixed-(u, v, θz) value to 1e-9 relative for all three scales (decoupling) |

### 1.5 Weird configurations

| case | setup | relation (written first) |
|---|---|---|
| **needle / near-collinear** (A-43(a)) | single element, t = 0.01, E = 3e10, ν = 0.2; needle: (0,0), (1,0), (1, a) with a = 1, 1e-1 … 1e-4; near-collinear: (0,0), (1,0), (0.5, a) | count of |λ| ≤ 1e-12·λmax is 6 for a ≥ 1e-2; λ₇/λmax reported for all; *expected finding*: somewhere at a ≤ 1e-3 the twist (O(d²)) or the stiffest-to-softest spread pushes λ₇ under the threshold (a 7th "zero"), reported, not a pass |
| sliver in a plate | clamped (a), N = 16, t/L = 1/100; node (i, j) = (8, 8) moved to the point at relative height ε above the diagonal of cell (7, 8) (ε = 1e-1 … 1e-4), making a near-collinear triangle | model solves without throwing; w converges as ε → 0: |w(1e-4) − w(1e-3)| ≤ |w(1e-3) − w(1e-2)|; all within 2 % of w(ε = 1e-1) |
| **single-node-attached** | 4 × 4 plate, one extra triangle hanging from the corner node only, a moment at its free node | `process!` throws an ArgumentError naming the triangle (piece 2 check; already tested on the critic fixtures in `test_shelltri3_mitc3plus.jl:231`) |
| **folded plate** (fold angle φ between the legs = 30°, 90°) | cantilever of length ℓ = 20b, two legs of width b, thin (t = b/50), clamped root; mesh 4 and 8 elements across each leg | (i) *derived*, exact: axial tip load with a sliding root (u_axial = 0 only, minimal restraints) gives the uniform stress state, so u_tip = Pℓ/(EA) to 1e-10 relative; (ii) symmetric bending load at the fold-line tip node along the bisector (the shear centre, symmetric section, no twist), against Euler–Bernoulli δ = Pℓ³/(3EI), I = 2tb³cos²(φ/2)/12: δ_FE/δ_beam ∈ [0.75, 1.02], and δ(8 across) ≥ δ(4 across) (conforming CST in-plane bending converges from the stiff side) |
| **warped mesh** | clamped (a), N = 16, t/L = 1/100; interior nodes moved in z by δ·h·U(−1, 1), seeded (seed 44), δ = 1e-3, 1e-2, 1e-1; load in global −z on the projected area | *derived*: the first-order change of w vanishes (the warp couples membrane and bending only off-diagonally at first order, and the membrane is unloaded), so |Δw(1e-3)| / |Δw(1e-2)| ≤ 0.02 (quadratic gives 0.01); for δh/t ≤ 0.1, |Δw|/w ≤ 2 %; δ = 1e-1 (δh/t ≈ 0.6) reported: shallow-shell stiffening is physics, not error |
| **unsymmetric laminate** | clamped (a), N = 16, `CompositeShellTri3`, [0/45/−30] (as `test_composite_mitc3plus.jl`), u, v, θz free inside | (i) *derived*, exact: reversing the ply order (z → −z) flips B, so w is unchanged and u, v change sign (1e-10 relative); (ii) the in-plane displacement is non-zero (B coupling acts); the symmetric [0/90/90/0] gives max|u, v| ≤ 1e-10·max|w| (*derived*); (iii) ρ(8) of w ∈ [3.0, 5.0] against an N = 64 laminate reference (judgment) |

### 1.6 Scordelis–Lo (Q14, N6, N7)

Reference −0.3024 ft, "value as used in FinEtools; primary source (MacNeal & Harder
1985) not in the corpus". A 0.3024 / 0.3086 spread is reported in the literature but is
**not verified here** (no corpus source states it). The FinEtools DSG3 percentages are
dropped: they are another element's results, not references. Curved shell, faceted
(N7). Windows on e(n) = |w_n/w_ref − 1|, n = 4, 8, 12, 16, 24: e(n) ≤ e(4) for every
n; e(24) ≤ 5 %; |w(24) − w(16)| ≤ |w(16) − w(8)| (contraction); the kept relation
"percent increases with n" (`issorted`) stays.

---

## 2. Results

(filled after the runs)

## 3. Failed runs and misses (kept)

## 4. Self-review

## 5. Proven vs only tested
