# A-14: derivatives of modes, buckling and P-Δ (design)

Register A-14, `docs/plan_phase0_finish.md` §5. Builds on the implicit-differentiation
machinery of `src/Model/analysis/sensitivity.jl` (`ParameterSeed`, the dual element
kernels, `_foreach_rhs`, `displacement_tangent`). New code goes in
`src/Model/analysis/eigen_sensitivity.jl` (modes, buckling) and
`src/Model/analysis/pdelta_sensitivity.jl` (P-Δ). Every result is per unit of the
seed's p, as for `displacement_tangent`. Errors are `ArgumentError` (or
`DimensionMismatch` for lengths), each naming the element, load or modes; no new
exception type (A-13 renames later).

> **17 Dec 2026, proposal 0062 (the exact stability-function element).** The frame K_G below
> is now the exact increment ΔK_e(N) = K_e(N) − K_e(0) (`stability_functions.jl`), nonlinear in
> N, with N the most compressive end force (0062 Q2) and member loads at Q_e(N) (P − Pf(N)).
> What changes here:
> - **P-Δ:** r(u, p) = (S + ΔK(N(u, p), p))u − (F − Pf(N)); J = S + ΔK + Σₑ Lₑᵀ((∂ΔKₑ/∂N)uₑ +
>   ∂Qₑ/∂N)(∂Nₑ/∂uₑ)ᵀLₑ (`_pdelta_jacobian`). On a member with no axial member load both ends
>   carry the same N, so the min of Q2 has a kink there; a seed that brings an axial load
>   component onto such a member (a node seed that tilts it) has a one-sided derivative, and
>   the tangent returns one side (register line).
> - **Second-order demands (A-468):** `pdelta_demand_tangent(model, rows, seeds)` and
>   `pdelta_demand_adjoint(model, rows, W, seeds)` on `solve_pdelta!`'s state (`model.u`):
>   `:u`, `:reaction`, `:spring_force`, member force rows and `:deflection`, by the
>   second-order kernels of `_internal_forces!` and `_deflections_exact!` with N dual through
>   u. The adjoint solves Jᵀλ = D_uᵀW once. A factor with a caller's K_G still refuses `:cut`
>   and member force rows (0062 Q5).
> - **Buckling:** the roots of K(λ) = S + Σₑ ΔKₑ(λN⁰ₑ) (Wittrick–Williams counts, Newton), and
>   dλ/dp = −φᵀ(dS + Σₑ dΔKₑ(λN⁰ₑ))φ / φᵀK′(λ)φ, K′ = Σₑ N⁰ₑ ∂ΔKₑ/∂N (0062 §5.3), in place of
>   the pencil formula below. The response through N⁰ is one `displacement_adjoint` per mode
>   (g = Σₑ wₑ(∂N⁰ₑ/∂uₑ)ᵀ). A member root (a single member's own mode, `members[i] ≠ 0`) has
>   dλ = (dN_c − λ dN⁰ₑ)/N⁰ₑ, dN_c from the member's scalar condition h(N) = 0; a member root
>   that is not one simple condition (two within 1e-8, or a pole) throws.

## API

```julia
modal_tangent(model, r::ModalResult, modes::AbstractVector{<:Integer},
              seeds::AbstractVector{ParameterSeed}) -> Matrix{Float64}   # length(modes) × length(seeds)
modal_cluster_tangent(model, r::ModalResult, modes::UnitRange{Int},
                      seeds::AbstractVector{ParameterSeed}) -> Vector{Float64}
buckling_tangent(model, f::StiffnessFactor, r::BucklingResult,
                 modes::AbstractVector{<:Integer}, seeds) -> Matrix{Float64}   # at model.u (0067 U-j)
pdelta_tangent(model, u::Vector{Float64}, seeds) -> Matrix{Float64}      # nDOFs × length(seeds)
```

- **Modes** (`Model`, `ShellModel`; `r = modal_analysis(model; mass_type)`, the mass
  type read from `r`). λᵢ = ωᵢ² (rad²/s²). Simple: dλᵢ/dp = φᵢᵀ(dK − λᵢ dM)φᵢ.
  Cluster: d(Σᵢ λᵢ)/dp = Σᵢ φᵢᵀ(dK − λᵢ dM)φᵢ = tr(ΦᵀdKΦ − Λ ΦᵀdMΦ) over the range,
  each mode with its own λᵢ (**user decision, 6 Dec 2026**, replacing the λ̄ form of plan
  §5, trace(Φᵀ(dK − λ̄·dM)Φ); the two agree for an exact repeat, and the λᵢ form is exact
  for a near-repeated cluster, where λ̄ is off by Σ(λᵢ − λ̄)φᵢᵀdMφᵢ). The range must be a
  union of whole clusters; inside it the modes may be repeated or distinct. φᵀ dK φ is Σₑ φₑᵀ(dKₑ φₑ) from the existing `_dK_u_element`;
  φᵀ dM φ from a new `_dM_u_element`.
- **Buckling** (`Model` with frame `Element`s only; `r = solve_buckling!(model)`, then
  `f = factor_stiffness(model)`, `u = model.u`). dλ/dp = −φᵀ(dK + λ dKg)φ / (φᵀKgφ).
  Sign checked against `solve_buckling!`: it solves (K + λKg)φ = 0 as
  eig(K⁻¹(−Kg)) = 1/λ with Kg built from N = −forces[1] (tension positive), so the
  formula applies as written; it is independent of the unit-max normalisation of φ.
  dKg = Σₑ Lₑᵀ dKgₑ Lₑ with Kgₑ = Rᵀ Teᵀ Kg_l(L, N) Te R, and
  Nₑ = −[R(Kₑuₑ + Qₑ)]₁ (what `post_process_elements!` stores), all as one dual
  evaluation per element with dual L, R, Kₑ, Qₑ (load seeds) and uₑ + duₑ·ε, where
  du = `displacement_tangent(model, f, u, seeds)` (the one tangent solve, all its checks).
- **P-Δ** (`Model` with frame `Element`s only; `u = model.u` after `solve_pdelta!`).
  The converged state solves r(u, p) = (S + Kg(N(u, p), p))u − F(p) = 0. Exactly,
  J·du/dp = −∂r/∂p with **J = S + Kg + Σₑ Lₑᵀ (K̂gₑ uₑ)(∂Nₑ/∂uₑ)ᵀ Lₑ** (K̂g = ∂Kg/∂N,
  Kg linear in N; ∂Nₑ/∂uₑ = −(RKₑ)[1,:]). That last term is the plan's ∂Kg/∂N·dN/du.
  It multiplies du/dp, so it belongs to the matrix, not to the right-hand side, and
  makes J non-symmetric (one rank-one 12×12 block per element; same sparsity as S).
  −∂r/∂p = (dF − dS u) from `_foreach_rhs` minus Σₑ Lₑᵀ ∂ₚ(Kgₑ)uₑ, with Nₑ dual in p at
  fixed u.
- **Mass kernels** (dM/dp): `local_mass_consistent!`, `local_mass_consistent_no_rotation!`,
  `local_mass_lumped!` lose their `Matrix{Float64}` restriction (generic in T; the
  Float64 path unchanged bit for bit), `_member_line_global` gets a core taking the
  12×12 rotation so dual R is possible (Te constant: offsets are not parameters), and the
  shell mass gets a generic `_shell_local_mass(t, A, ρ, type)` that `local_mass(::ShellTri3)`
  calls. All three mass types for `Element` and `ShellTri3`; `TrussElement` has no
  dK path (sensitivities do not support `TrussModel`), so no truss dM.
  `local_geometric_stiffness(L, P)` likewise becomes generic.

## Seeds supported

| | nodes | frames E,G,Ay,Az | frames A,Ix,Iy,J | shells t | shells E | loads |
|---|---|---|---|---|---|---|
| modal | K, M | K | K, M | K, M | K | throws (no loads in modes) |
| buckling | K, Kg (L, R, N) | K, N | K, N | throws (shells) | throws | N via du, Q |
| P-Δ | K, Kg, F | K, N | K, N, F (A: gravity) | throws | throws | F, Q |

`factor` throws as today. A `Model` with shell elements throws in buckling and P-Δ:
the shell Kg (membrane resultants through `ShellInternalForces`) has no generic kernel.

## Factor reuse (P-Δ)

`pdelta_tangent` rebuilds and does not take `solve_pdelta!`'s factor: (1) that factor is
of S + Kg(N(u₍ₖ₋₁₎)), one iterate behind the returned u; (2) the exact matrix is J, not
S + Kg. It assembles J on the free DOFs (S's pattern plus the element blocks) and factors
it once with `lu` (UMFPACK, already a dependency), one multi-RHS solve for all
seeds. No new solver dependency. (Alternatives in Q2.)

## Thresholds (ENGINEERING JUDGMENT, constants with their reason in the code)

- **Cluster:** adjacent eigenvalues with |λᵢ₊₁ − λᵢ| ≤ 1e-6·λᵢ₊₁ are one cluster
  (chained). Reason: (a) round-off splits an exactly repeated pair of a symmetric frame
  by ~1e-13..1e-10 relative, far below 1e-6; (b) above 1e-6 the eigenvector mixing angle
  from LAPACK (~ε‖K‖/gap) is below ~1e-9, so a simple derivative is accurate; (c) below
  1e-6 the individual derivative holds only for relative steps in λ under ~1e-6, smaller
  than any design or FD step, so it would mislead; the cluster sum is smooth. A simple
  derivative of a mode in a cluster throws, naming the modes and their gap. The last mode
  of a result cannot be checked against its upper neighbour, so differentiating it (or a
  cluster range ending on it) throws: "request at least one more mode". Same rule for
  buckling (simple only, no buckling aggregate).
- **Stale eigen-results:** normwise backward error ‖(K − λM)φ‖ / ((‖K‖₁ + λ‖M‖₁)‖φ‖)
  (buckling: K + λKg) ≤ 1e-8, and ΦᵀMΦ = I within 1e-8 over the modes used; plus the
  existing per-element stored-vs-recomputed K check, and the same for M, Kg and N
  (stored `forces`). Values to be confirmed by measurement before they are fixed.
- **P-Δ state:** relative residual ‖(S + Kg(N(u)))u − F‖/‖F‖ on the free DOFs ≤ 1e-8
  (Q3). The default `solve_pdelta!(tol = 1e-3)` does not meet it.

## Defect found (fix in this branch)

`solve_pdelta!` writes `model.u` without touching `model._u_generation`, so
`displacement_tangent(model, f, model.u, …)` after a P-Δ run passes its check and
silently differentiates the linear system at the second-order u. Fix: `solve_pdelta!`
sets `_u_generation = -1` when it writes `u` (regression test). `pdelta_tangent` checks
the load record and the residual instead.

## Decisions (6 Dec 2026)

- Q1 (user): cluster aggregate with each mode's own λᵢ (above). Tests: FD of λ₁ + λ₂ at
  an exactly repeated pair and at a split one; "cluster sum = sum of simple derivatives"
  is kept only as a sanity check, labelled as an identity of the implementation.
- Q2: LU of the exact non-symmetric J, assembled on the free DOFs, factored once, one
  multi-RHS solve; J is tested against an FD Jacobian of the P-Δ residual.
- Q3: `pdelta_tangent` throws above the residual threshold (1e-8, ENGINEERING JUDGMENT,
  measured: `solve_pdelta!` tol 1e-3 → 1.5e-7, 1e-5 → 2.3e-10, 1e-7 → 5.0e-13 on the
  test portal frame) and tells the caller to rerun with a smaller tol.
- Q4: tangents only for P-Δ and buckling; no truss dM; shells out of buckling and P-Δ
  (each throws, naming the reason). `solve_pdelta!` and `solve_buckling!` move off the
  writer in this branch (solve_plan §5.2), in their own commit.
- Measured stale-input tolerances: modal backward error ≤ 2.2e-16, buckling ≤ 1.3e-17,
  M-orthonormality ≈ 1e-15 on fresh results; 1e-8 kept.
