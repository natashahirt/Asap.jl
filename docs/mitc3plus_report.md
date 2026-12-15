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
−0.3024 as used in FinEtools, commonly attributed to MacNeal & Harder (1985); not in
the corpus, not verified here.

---

## 1. Relations written before the runs (2026-12-08 18:20 EST; committed before any run)

Notation: e(N) = |w_N − w_ref| / |w_ref| (centre deflection), ρ(N) = e(N)/e(2N),
h = element size, C₂ = e(N)/(h/L)² = e·N² (clamped, h = L/N), C₁ = e·N (skew, h = 2L/N,
so C₁ = 2·e/(h/L)). Every window is ENGINEERING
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
| **warped mesh** | clamped (a), N = 16, t/L = 1/100; interior nodes moved in z by δ·h·U(−1, 1) from a deterministic sin-hash of the node index, δ = 1e-3, 1e-2, 1e-1; load in global −z on the projected area | *derived*: the first-order change of w vanishes (the warp couples membrane and bending only off-diagonally at first order, and the membrane is unloaded), so |Δw(1e-3)| / |Δw(1e-2)| ≤ 0.02 (quadratic gives 0.01); for δh/t ≤ 0.1, |Δw|/w ≤ 2 %; δ = 1e-1 (δh/t ≈ 0.6) reported: shallow-shell stiffening is physics, not error |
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

## 2. Results (run 2026-12-08, after §1 was committed in 7477fb4)

Reproduction: `test/elements/shell/mitc3plus_report_study.jl` (full grids, ~1 min,
deterministic: two runs gave identical tables); `test_mitc3plus_benchmarks.jl` (in
`runtests.jl`, ~25 s) asserts the convergence windows and the derived relations, with
every miss kept as `@test_broken`. Builders: `mitc3plus_problems.jl`. Plates are
assembled directly (sparse, each element's 18×18 global K), so d can be varied in a
test-only kernel; that kernel equals production `local_K` to 0 (bitwise) at
d = `MITC3PLUS_D`.

### 2.1 Clamped plate (reference: Asap pattern (a), N = 256; w·D/(qL⁴))

| t/L | pattern | e(4) | e(8) | e(16) | e(32) | e(64) | ρ(4) | ρ(8) | ρ(16) | ρ(32) | C₂ at 8…64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1/100 | a | 3.76e-2 | 7.52e-3 | 1.59e-3 | 3.57e-4 | 8.32e-5 | 5.00 | 4.74 | 4.44 | 4.29 | 0.48–0.34 |
| 1/1000 | a | 3.81e-2 | 7.74e-3 | 1.68e-3 | 3.83e-4 | 8.68e-5 | 4.92 | 4.61 | 4.39 | 4.41 | 0.50–0.36 |
| 1/10,000 | a | 4.46e-2 | 8.16e-3 | 1.69e-3 | 3.71e-4 | 7.10e-5 | 5.46 | 4.82 | 4.56 | **5.23** | 0.52–0.29 |
| 1/100 | b | 1.12e-1 | 2.79e-2 | 6.84e-3 | 1.69e-3 | 4.18e-4 | 4.01 | 4.08 | 4.05 | 4.04 | 1.78–1.71 |
| 1/1000 | b | 1.12e-1 | 2.81e-2 | 6.91e-3 | 1.71e-3 | 4.20e-4 | 3.99 | 4.06 | 4.05 | 4.07 | 1.80–1.72 |
| 1/10,000 | b | 1.19e-1 | 2.86e-2 | 6.93e-3 | 1.70e-3 | 4.08e-4 | 4.17 | 4.12 | 4.09 | 4.16 | 1.83–1.67 |

References: w_ref = −0.0202552, −0.0202451, −0.0202447 (t/L = 1/100, 1/1000,
1/10,000); pattern (b) at N = 256 differs by 2.1e-5, 2.2e-5, 6.7e-5 (W6 ≤ 1e-3 ✓).
Compliance error e_c: ρ_c(8…32) = 4.28–4.87 (a), 4.02–4.11 (b) ✓.

| window | measured | |
|---|---|---|
| W1 ρ(8), ρ(16), ρ(32) ∈ [3, 5] | 4.04–4.82, except (a) 1/10,000 ρ(32) = 5.23 | **miss M1** |
| W1 ρ(4) ∈ [2, 6] | 3.99–5.46 | ✓ |
| W2 max/min C₂ ≤ 2.0 (N = 16, 32, 64) | (a) 1.07, 1.07, 1.22; (b) 1.01, 1.01, 1.03 | ✓ |
| W3 C₂ ≤ 2 (N ≥ 8) | max 1.83 (b, N = 8) | ✓ |
| W4 thin references agree to 1e-3 | 1.8e-5 | ✓ |
| W5 c ordered in t, every N, both patterns (*derived*) | holds | ✓ |
| W6 (a) vs (b) reference | ≤ 6.7e-5 | ✓ |

[2014]'s Eq. (21) (PDF p. 7) is a statement about E_h, the squared s-norm, which is not
computed here. Centre deflection is the closer of our two proxies: it converges at order
2 with C within 1.22× across a 100× thickness range, consistent with the claim but not a
test of it. Pattern (b) has a 4–5× larger
constant than (a) (the paper's Fig. 8 also distinguishes the two patterns; no number is
read from it).

### 2.2 Skew plate (reference: Asap N = 256)

| t/L | e(8) | e(16) | e(32) | e(64) | e(128) | ρ(16) | ρ(32) | ρ(64) | C₁ (32, 64, 128) |
|---|---|---|---|---|---|---|---|---|---|
| 1/100 | 1.07e-1 | 4.07e-2 | 1.78e-2 | 8.32e-3 | 3.40e-3 | 2.28 | 2.14 | 2.45 | 0.57, 0.53, 0.44 |
| 1/1000 | 1.02e-1 | 3.62e-2 | 1.39e-2 | 5.38e-3 | 1.72e-3 | 2.61 | 2.58 | **3.12** | 0.44, 0.34, 0.22 |
| 1/10,000 | 1.16e-1 | 3.74e-2 | 1.38e-2 | 5.21e-3 | 1.62e-3 | 2.71 | 2.65 | **3.23** | 0.44, 0.33, 0.21 |

w_ref·D/(qL⁴) = −0.0411675, −0.0409089, −0.0408995. S1: 7 of 9 ratios in [1.6, 3.0];
the two at N = 64 miss (**M2**). S2 max/min C₁: 1.29, 1.60 ✓, **2.11** at N = 128 (M2).
S3 (*derived*) ✓. The order is about 1, as expected before the run, not 2 (§3, M2).

### 2.3 Sweeps

| sweep | measured | window |
|---|---|---|
| d: twist eigenvalue λ(d)/λ(10⁻⁴) | 2.767e6, 9.960e5, 9.960e3 vs (10⁴d)² = 2.778e6, 1e6, 1e4: −0.40 % at every d (twist/λmax: 1.24e-2, 4.48e-3, 4.48e-5, 4.5e-9) | ✓ (≤ 5 %) |
| d: plate (a), N = 16, t/L = 1/1000, w(d)/w(10⁻⁴) − 1 | d = 1/6: −0.416; 1/10: −0.208; 1/100: **−2.73e-3** | **miss M3** (≤ 1e-3) |
| t/L 1/10 … 1/10,000, e(16) | 1.20e-3, 1.59e-3, 1.68e-3, 1.69e-3; c ordered | ✓ (no locking) |
| distortion (Fig. 14 grading), ρ(16), ρ(32) | 4.07–4.74 | ✓ |
| distortion, e_graded/e_uniform (N ≥ 16) | 3.90–4.56, and **5.01** at N = 64, 1/10,000 | **miss M4** (≤ 5) |
| distortion, max/min C₂ (N = 32, 64) | 1.17, 1.07 | ✓ (≤ 3) |
| κ: c(5/6) ≥ c(1) (*derived*) | holds at all four t | ✓ |
| κ: (c(5/6) − c(1))/c(1) | 1.14e-2 (1/10), 1.43e-4 (1/100) ≤ 5(t/L)²; **1.63e-6** (1/1000), **5.88e-6** (1/10,000) > 1e-6 | ✓ / **miss M5** |
| drilling: Cook u_tip at 0.1, 1, 10 | 21.561, 21.294, 19.188 (non-increasing *derived* ✓); spread 11.1 % | ✓ (≤ 20 %) |
| drilling: plate w with u, v, θz free / fixed − 1 | 5.9e-12 at all three scales | ✓ (*derived*, ≤ 1e-9) |

### 2.4 Weird configurations

| case | measured | window |
|---|---|---|
| needle (0,0), (1,0), (1,a): # |λ| ≤ 1e-12λmax; λ₇/λmax | a = 1: 6, 3.3e-9; 0.1: 6, 5.0e-11; 0.01: **7**, 2.4e-14; 1e-3: 8; 1e-4: 11 | **miss M6** at a = 0.01 |
| near-collinear (0,0), (1,0), (0.5,a) | a = 1: 6, 4.6e-9; 0.1: 6, 6.7e-11; 0.01: **7**, 5.7e-14; 1e-3: 8; 1e-4: 11 | **miss M6** |
| sliver in a plate, w/w(ε = 0.1) − 1 | ε = 1e-2: −2.18e-5; 1e-3: −2.69e-5; 1e-4: −2.75e-5 (contracting; Cholesky succeeds) | ✓ |
| single-node-attached triangle (model) | `process!` throws: "shell element 33 (id :shell; nodes 25, 26, 27) hangs from node 25 only …" | ✓ |
| folded plate, axial, sliding root | max |u/(Pℓ/EA) − 1| = 5.4e-12, 4.2e-11 (30°); 9.8e-12, 1.2e-11 (90°) | ✓ (*derived*, ≤ 1e-10) |
| folded plate, bending δ/δ_beam | 30°: 0.822 (4 across), 0.948 (8); 90°: 0.821, 0.948 | ✓ ([0.75, 1.02], refines upward) |
| warped mesh Δw/w | δ = 1e-3: −4.4e-5; 1e-2: −4.3e-3; 1e-1 (δh/t = 0.6): −0.258 (shallow-shell stiffening) | ✓ |
| warped, |Δw(1e-3)|/|Δw(1e-2)| | 0.0101 (quadratic) | ✓ (*derived*, ≤ 0.02) |
| laminate [0/45/−30] vs reversed | w equal to 5.2e-14, u, v opposite to 6.9e-14 | ✓ (*derived*) |
| laminate in-plane / w | unsymmetric 7.6e-3; symmetric [0/90/90/0] 1.7e-19 | ✓ |
| laminate ρ(8), ρ(16) vs N = 64 | **2.18**, 2.85 | **miss M7** ([3, 5]) |

### 2.5 Scordelis–Lo (reference −0.3024, see §1.6)

| n | 4 | 8 | 12 | 16 | 24 |
|---|---|---|---|---|---|
| w | −0.22003 | −0.26331 | −0.28134 | −0.28905 | −0.29520 |
| % of −0.3024 | 72.76 | 87.07 | 93.03 | 95.58 | 97.62 |

Before (HEAD of `a44/mitc3plus`): the same Asap values, checked against the FinEtools DSG3
percentages 66.55, 85.55, 92.51, 95.40, 97.65 ("within 20 points"). After: those are
dropped; windows of §1.6 all pass (e(24) = 2.38 % ≤ 5 %; |w24 − w16| = 6.2e-3 ≤
|w16 − w8| = 2.57e-2; e monotone; percent increasing).

## 3. Failed runs and misses (kept; no window edited)

Diagnostics D1–D3 (end of the study script) were added **after** the misses, to explain
them; they change no window.

- **M1** clamped (a), t/L = 1/10,000, ρ(32) = 5.23 > 5. First suspicion, reference
  error, is ruled out: a Richardson value from N = 128, 256 gives ρ(32) = 5.40 (D1).
  C₂ falls from 0.43 (N = 16) to 0.29 (N = 64) at 1/10,000 but only to 0.34–0.36 at
  the thicker plates: the thinnest series converges slightly faster than h² in this
  range, i.e. it is not yet asymptotic (h/t = 156 at N = 64). Not a defect; the window
  was tighter than the pre-asymptotic behaviour.
- **M2** skew plate: ρ(64) = 3.12, 3.23 > 3.0 and C₁ spread 2.11 at N = 128. **My
  window ignored the reference's own error**: at order 1 the N = 256 reference carries
  e ≈ e(128)/2, and e_meas(N) = C(1/N − 1/256) gives ρ(16, 32, 64) = 2.14, 2.33, 3.00
  even for an exact order-1 sequence. A self-review fallacy (§4), not an element
  finding. The observed order from N = 64, 128, 256 is p = 1.08 (1/1000), 1.15
  (1/10,000) and 0.53 (1/100) (D2): the thin plates show the expected order 1; at
  t/L = 1/100 the soft-support boundary layer (width ~t = 0.01, h = 0.016 at N = 128)
  is still being resolved.
- **M3** d sweep: the plate moves 2.7e-3 between d = 1/100 and 1/10,000, against my
  ≤ 1e-3. My argument counted only d². D3 (extended after the critic's probe, which
  varied N; the first D3 varied only t and d at N = 16 and fitted a wrong law) measures
  the residue r = w(d)/w(10⁻⁶) − 1 over t/L = 1/1000, 1/10,000, d = 10⁻², 10⁻³, 10⁻⁴,
  N = 8, 16, 32, 64 (clamped (a)):

      r ≈ −k·d²·(h/t)²·(h/L)²,  k = 1.71–1.81,  L = 1 the half-span (quarter side),

  for every run with |r| ≤ 5e-2 (d²(h/t)²(h/L)² from 9.5e-9 to 2.4e-2; one run at
  r = −1.2e-9 gives k = 1.93, round-off). It saturates when |r| ≳ 0.2 (k = 1.36 at
  r = −0.21, 0.33 at r = −0.79). r falls 16× per halving of h at fixed t and d. The law
  was measured on this one problem (clamped square plate, uniform load) only.
  **Finding, at production d = 1/10,000:** |r| ≈ 1.8e-8·(h/t)²(h/L)². So |r| ≤ 1e-6
  needs (h/t)(h/L) ≤ 7.5, and |r| ≤ 1 % needs (h/t)(h/L) ≤ 750:

  | h/L | h/t for |r| ≤ 1e-6 | h/t for |r| ≤ 1 % | |r| at h/t = 50 |
  |---|---|---|---|
  | 1/4 | ≤ 30 | ≤ 3,000 | 2.8e-6 |
  | 1/8 | ≤ 60 | ≤ 6,000 | 7.0e-7 |
  | 1/16 | ≤ 120 | ≤ 12,000 | 1.8e-7 |

  Slabs and walls (h/t ≲ 50, h/L ≤ 1/4) carry ≤ 3e-6: negligible. [2014]'s stated
  reason for its d is different: with d = 1/10,000 the twisting eigenvalue stays
  "larger than the smallest eigenvalue of a bending mode" ([2014] PDF p. 5, shown
  there at t/L = 1/10,000); the residue above is a separate, measured consequence of d.
- **M4** distortion e_graded/e_uniform = 5.01 at N = 64, t/L = 1/10,000 (window 5): the
  denominator is the M1 series, which converges unusually fast there. Marginal.
- **M5** κ effect at thin plates: 1.63e-6 (1/1000) and 5.88e-6 (1/10,000) > 1e-6. The
  1/1000 value is ordinary Mindlin shear compliance (≈ 1.6 (t/L)², consistent with
  1.43 (t/L)² at 1/100: my absolute 1e-6 was simply too tight; the relative bound
  5(t/L)² used for the thicker plates would hold). The 1/10,000 value does not fall
  like (t/L)²: it is the M3 ĉ residue (at d = 10⁻⁶ it drops to −1.1e-7, round-off
  level; D3), so a 5.9e-6 κ sensitivity at h/t = 625, h/L = 1/16 is spurious shear
  energy, the same size as the M3 residue there (2.7e-5 in w).
- **M6** needle and near-collinear triangles: a 7th eigenvalue under 1e-12·λmax already
  at aspect 1:100 (λ₇/λmax = 2.4e-14, 5.7e-14), 8 and 11 at 1:1000, 1:10,000. The 7th
  is the O(d²) twist sinking under the fixed threshold as λmax grows ∝ 1/a (A-43(a)
  territory); beyond 1:1000 more modes drop below 1e-12·λmax (conditioning, not
  mechanisms: in a mesh the sliver case solves and converges, §2.4). **Finding:** the
  note's "exactly 6 zero eigenvalues" test (§9.1) holds only for triangles of aspect
  better than about 1:10; a single-element zero-mode count is not a usable check on
  needles.
- **M7** laminate ρ(8) = 2.18 < 3 (ρ(16) = 2.85). Thick (t/L = 0.1), strongly
  orthotropic (E1/G23 = 60) clamped plate: shear deformation and boundary layers at the
  clamped edges; reference error would push ρ up, not down, so this is genuine
  pre-asymptotic convergence on a mesh with only 16 cells per quarter side. The
  composite element is ENGINEERING JUDGMENT (Q7) and has no paper benchmark.

**Area C of the production review (12 Dec 2026).** M1 and M2 came from
taking e(N) against the N = 256 mesh: at t/L = 1/10,000 the element converges
non-monotonically there, so the N = 256 solution's error has the opposite sign and about
11 % of e(64) (w₁₂₈ − w₂₅₆ = −1.69e-7 against w₆₄ − w₁₂₈ = 1.61e-6; iterative refinement moves
w₂₅₆ by 3.6e-7 relative, so not round-off), which contaminated e(N)/e(2N). The test now measures the order without a
reference, ρ3(N) = (w_N − w_2N)/(w_2N − w_4N) = 2^p, windows unchanged: every clamped
window passes (ρ3(32) = 3.79 for (a), 1/10,000), and the thin skew plates pass. The thick
skew plate (1/100) does not: ρ3 = 1.45 (N = 64) and 1.53 (N = 128, from an N = 512 run),
order ≈ 0.6, and its C₁ spread is 2.10; kept broken (register A-104). M3 is replaced by the
d² law ([2014] Table 3, PDF p. 5: twist ∝ d²; measured r(1e-2)/r(1e-3) = 99.6,
r(1e-3)/r(1e-4) = 100.0) and |r| ≤ 1e-3 at production d (2.7e-7). W5 holds at N ≤ 64 only:
at N = 128 (a), c(1/10,000) > c(1/1000) by 3.1e-6 (register A-105). Mutations: kĉ × 2 fails 2,
tying point (D) at 1/3 + d fails 9, d = 1/100 fails 44.

**A-104 study (15 Dec 2026; `mitc3plus_report_study.jl` "A-104"; predictions written before the
run).** The slow thick skew plate is the boundary layer of the soft support ([2014] PDF
p. 8: u_z = 0 only, rotations free), not the obtuse corner and not the element:
- Soft skew, t/L (edge 2L) = 1/50 … 1/1000: ρ3(w) falls from about 2.9 and bottoms out at
  1.35–1.6 where h/t ≈ 1.5–3 for every t, then recovers below h ≈ t (1/50: 2.35, 3.21 at
  h/t = 0.78, 0.39; 1/100: 2.34 at 0.78). The thin plates pass the window only because their
  dip lies beyond N = 256 (1/1000: 1.92 at h/t = 15.6, still falling).
- Same skew plate clamped, t/L = 1/100 and 1/1000: ρ3 = 3.7–4.4 (order 2) from N = 8.
- Square quarter, hard support: ρ3 = 4.0–4.2 at both t; soft support: erratic 0.8–3.7 at
  t/L = 1/100 with no corner at all.
- Error size through the dip (1/100, Richardson from N = 256, 512, 1024, ρ3 = 2.34): w is low
  by 1.2 % at N = 64, 0.72 % at 128, 0.39 % at 256, monotone; the dip slows convergence, it
  does not make the error large.
New test "t/L = 1/100 converges at order 2 without a soft support": square hard (N = 8, 16)
and skew clamped (N = 16, 32), window [3, 5] from [2014] Eq. (21) (PDF p. 7, k = 2), as W1.
Mutations: bubble term of the shear tying dropped fails 2 of 4, tying point (C) at
(1/3, 1/3) fails 4 of 4. **Skew window restated (user, 15 Dec 2026, register A-104):** ρ3 ∈ [1.6, 3] and the C₁
spread ≤ 2 hold where h/t ≥ 5; for h/t < 5 the test asserts only ρ3 > 1 (still converging).
(First stated as "outside 1 < h/t < 5"; corrected the same day: once the layer is resolved,
h/t ≤ 1, the rate rises above the window, ρ3 = 3.21 at 1/50, h/t = 0.39; no test point had
h/t ≤ 1, so no result changed.) No test is broken now. The bound 5 is ENGINEERING JUDGMENT
from the study. Mutations: shear bubble dropped and tying point (C) at (1/3, 1/3) each fail
9 of 18 skew checks.

**Slab proportions (A-104, 15 Dec 2026).** Span/t = 30 (t = 2L/30), N = 4…128: clamped square
ρ3 = 4.17, 3.91, 3.97, 4.01 (N = 8…64), hard square 4.09, 4.03, 4.01, 4.01, clamped skew
4.02, 3.87, 3.89, 3.95: order 2 from N = 8. Soft support: square 1.93, 1.57, 2.34, 3.30, 3.78
(N = 4…64), skew 2.75, 2.25, 1.73, 2.18, 3.02: the dip at h/t ≈ 2 lies at real slab meshes
and recovers below h ≈ t. Span/t = 60: the same pattern. Test "slab proportions, span/t = 30".

No run crashed. The full study ran twice (second run added D1–D3); tables identical.

## 4. Self-review

- **Selection of good cases.** All configurations planned in §1 were run and are
  reported, including the seven misses; none was dropped or re-run with other
  parameters. Pattern (b), the worse mesh, is reported beside (a).
- **Post-hoc windows.** None edited; misses are `@test_broken` in the test with the
  measured value. D1–D3 were added after the misses and are labelled as diagnostics.
- **Errors in my own windows (stated, not hidden).** M2 (reference error at order 1
  ignored), M3 (the (h/t)²(h/L)² factor missed; and my first D3 fitted d²(h/t)²
  from runs at one N, corrected after the critic varied N), M5 (absolute bound for thin plates). These
  are window mistakes; M1, M4, M7 are pre-asymptotic behaviour; M6 is a real limit of
  the single-element zero-mode test.
- **Self-referencing.** Every plate reference is an Asap fine mesh (no independent
  value in the corpus): the studies show convergence and its rate, **not** that the
  limit is the right plate solution. The thin clamped limit −0.02024·qL⁴/D and the
  skew limit −0.04090·qL⁴/D are not checked against any published value here.
- **Deviation from §1.5.** The sliver case was solved with the direct assembler, not
  through `Model`, so "solves without throwing" means the Cholesky factorisation
  succeeded; the model-level attachment check was not exercised on it (the sliver
  shares all its edges, so it would pass that check).
- **Proxy measures.** The compliance error e_c is not [2014]'s s-norm (§1.2); deflection
  and compliance both agree with order 2 (clamped), order ~1 (skew).
- **Scordelis–Lo windows were not set blind.** The earlier test printed the Asap
  percentages (72.76 … 97.62 %) with the same element, so the §1.6 windows were
  written with those values visible in the old test's output, not before any Asap run.
- **§1 edits after 7477fb4.** Two §1 lines were corrected after the runs, at the
  critic's request: the C₁ notation (now e·N with h = 2L/N) and the warped-mesh row
  (now "deterministic sin-hash"). No window or relation changed; `git diff 7477fb4 -- docs/mitc3plus_report.md` shows both.
- **Faceting (N7).** Scordelis–Lo passes its convergence windows, but the converged
  value of the faceted element against the curved shell solution is not separated
  from the 0.3024 / 0.3086 reference spread.

## 5. Proven vs only tested

| claim | status |
|---|---|
| Normalised compliance non-increasing as t (and as κ) decreases, any fixed mesh | **proven** (minimum-energy argument, §1.2 W5); t ordering tested in the test, κ ordering in the study script |
| Flat isotropic plate: bending independent of drilling scale and of in-plane restraint | **proven** (decoupling) and tested to 6e-12 |
| Uniform axial stress across a fold is reproduced exactly | **proven** (CST constant-strain state, consistent loads) and tested in the study script to 4e-11 (not in runtests) |
| Warped mesh: first-order change of w vanishes | **proven** (off-diagonal coupling, unloaded membrane) and tested (ratio 0.0101) |
| Laminate z → −z: w unchanged, u, v reversed; symmetric laminate uncoupled | **proven** (B → −B; B = 0) and tested to 1e-13 |
| Test-only d kernel equals production at d = MITC3PLUS_D | tested (bitwise, two triangles) |
| Order 2, thickness-uniform deflection convergence on the clamped plate | **only tested** (t/L ≥ 1/10,000, N ≤ 64, Asap reference) |
| Order ≈ 1 on the skew plate (corner singularity) | exponent derived (Kirchhoff limit); rate **only tested** |
| No shear locking down to t/L = 1/10,000 | **only tested**; the M3 residue −1.8e-8·(h/t)²(h/L)² at production d is measured (k = 1.71–1.81, clamped plate, N = 8…64), not derived |
| Twist eigenvalue ∝ d² | **only tested** in the study script (−0.40 % from d² at all d); [2014] Table 3 itself is pinned in `test_mitc3plus_kernels.jl` |
| Robustness to [2014] Fig. 14 grading | **only tested** (constant ≤ 5× uniform) |
| Folded-plate bending, laminate convergence, Scordelis–Lo | **only tested**, against beam theory / Asap / a reference without a primary source |
| Converged values equal the true plate solutions | **neither**: no independent reference in the corpus |

## 6. Status of the §9.4 benchmark rows after piece 5

What each existing benchmark now checks (no new tests here). "Gap" rows are proposed
register lines for the coordinator (Asap shared docs are not edited by this piece).

| test | what it checks now | gap |
|---|---|---|
| `test_plate_analytical.jl` (Navier SS square UDL, point load, 2:1, convergence, thickness) | Mindlin Navier series references; convergence ratio [3.5, 4.5] and e(32) ≤ 0.3 %, windows re-based after the MITC3+ run (user, 8 Dec) | windows set after the run (stated in the file) |
| `test_benchmarks.jl` Navier (`:30`) | w/w_Kirchhoff ∈ [101, 112] % from a written error model | — |
| `test_benchmarks.jl` cantilever plate (`:186`) | |w|/w_beam ∈ [0.80, 1.125] from a written error model | — |
| `test_benchmarks.jl` membrane patch (`:291`) | σ agreement between two elements at rtol 0.1, τxy ≈ 0 at atol 1e6 Pa | **gap:** loose; not the [2004] Fig. 11 patch (that one is in the kernel tests) |
| `test_benchmarks.jl` pure bending (`:349`) | M to 1e-12 (exact) | — |
| `test_benchmarks.jl` Cook's membrane (`:398`) | 80–110 % of 23.97, ≤ 15 % change from pre-A-44 | — |
| `test_benchmarks.jl` composite [0/90/90/0] (`:573`, asserts at `:686–687`) | B ≈ 0, then **sign only** (w < 0, w ≠ 0) | **gap:** no reference or convergence window for the composite plate |
| `test_finetools_validation.jl` "FinEtools Comparison – Qualitative" (`:295`) | prints FinEtools DSG3 Scordelis–Lo percentages, `@test true` | **gap:** asserts nothing; still carries the DSG3 values dropped from `test_scordelis_lo.jl` |
| `test_finetools_validation.jl` twisted beam (`:319`) | monotonicity of FinEtools' own constants, no Asap run | **gap:** no Asap twisted-beam run |
| `test_scordelis_lo.jl` | convergence windows towards −0.3024 (§1.6, §2.5) | primary source not in the corpus |
| `test/sensitivity/test_exact_properties.jl` pure bending 1/t³ (`:269`) | exact 1/t³ scaling, with a derivation that the MITC3+ shear of the quadratic-w field is zero | — |
| `test/sensitivity/test_exact_properties.jl` Navier convergence (`:389`) | monotone, ratio > 3, e(32) < 1 % against the series | reference coefficient check "ENGINEERING JUDGMENT" (book page not confirmed) |
| `test_mitc3plus_benchmarks.jl` (new) | [2014] clamped and skew plates against Asap N = 256; derived relations | Asap fine-mesh fallback references (no independent value in the corpus) |
