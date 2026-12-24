#=
Adjoint sensitivities dJ/dp (implicit differentiation, piece 3)
===============================================================

`displacement_adjoint` solves K λ = ∂J/∂u once on the model's factor and returns
dJ/dp_j = −λᵀ (dK/dp_j) u for every parameter. It must equal the tangent result
(∂J/∂u)ᵀ du/dp_j for every parameter. (The tangent itself is checked against a closed
form and finite differences in test_implicit_tangent.jl.)

Model: a mixed frame + shell `Model` (four columns, a perimeter beam ring with
Timoshenko beams, a 2×2-quad ShellTri3 slab with a raised centre node) with eight
parameters of different kinds: column E and G, one beam's Iz, the beams' Ay, slab
thickness and E, the slab centre's height, and one corner's y (moves a column top,
two beams and the slab). That column rakes 0.01 rad at p0 (corner y 0.53 over a base at
0.5), outside the frame axes' near-vertical band (conventions §3.1, U-5): from a plumb
column, the FD steps would tilt it into the band, which throws, and inside 1e-6 rad the
pair is round-off limited (5e-7 at best, against the 1e-7 criterion; measured 12 Dec 2026).

The tangent on this model is also checked end to end against finite differences of
the full Float64 solve (`_aj_model(p).model.u`) for all eight parameters.

Tolerances (ENGINEERING JUDGMENT, not from a code):
- adjoint vs tangent: rtol = 1e-8. Both are exact; they differ only in the order of
  operations, cᵀ (K⁻¹ r) vs (K⁻¹ c)ᵀ r, i.e. by round-off of order eps·cond(K_ff).
- tangent vs FD: rtol = 1e-6 (2-norm over the whole du column). Reference: central
  differences D(h) at relative step h = 1e-3, Richardson-extrapolated,
  R(h) = (4 D(h/2) − D(h)) / 3, truncation O(h⁴) ≈ 1e-12 relative and round-off
  ≈ eps/h ≈ 1e-13 relative (times conditioning). The reference is accepted only if
  R(h) and R(h/2) agree to rtol = 1e-7.
- Exception, Gcol (parameter 7): step h = 1e-1·p (`_AJ_FD_STEP_G`). The column shear
  modulus barely moves u: ‖du/dG‖ = 4.3e-17 m/Pa against ‖u‖ = 8.1e-4 m, so at the
  shared step (h = 8e7 Pa) the differences u(p ± h) are tiny and the pair is round-off
  limited. Floor: an error δu in each solve gives D(h') an error ≈ δu/h'; R(h/2) uses
  h/2 and h/4 with weights 4/3 and 1/3, so its error ≈ (4/3)·δu/(h/4) + (1/3)·δu/(h/2)
  = 6 δu/h. With δu = ε‖u‖ (a backward-stable solve, best case) the relative floor
  ε‖u‖/(h‖R‖) is 5.2e-11 (3.1e-10 with the weights); with the bound δu = ε·κ·‖u‖,
  κ = cond(K_ff) ≈ 1.3e4, it is 6.7e-7 (4.0e-6 with the weights), above the 1e-7
  criterion. Measured ‖R(h) − R(h/2)‖/‖R‖ for G against the step (× 1e-3·p), 8 Dec 2026:
      step ×   100     30      10      3       1
      base     1.5e-9  1.0e-8  1.2e-8  3.4e-8  7.0e-8   (A-44 base ce4c259)
      branch   3.0e-9  6.8e-9  9.9e-9  6.1e-8  2.7e-7   (MITC3+ ShellTri3)
  The error falls as the step grows all the way to ×100, i.e. round-off dominates there
  and truncation is still below it.
- Exception, Ay of the beams (parameter 6): step h = 1e-2·p (`_AJ_FD_STEP_AY`). At the
  shared step the pair is round-off limited too, close to the criterion on both trees:
  measured ‖R(h) − R(h/2)‖/‖R‖ against the step (× 1e-3·p), 16 Dec 2026:
      step ×   1       3       10      30      100
      958e73b  7.7e-8  2.6e-8  1.0e-8  1.4e-7  1.8e-5
      section  1.1e-7  7.2e-9  7.5e-9  1.4e-7  1.8e-5   (ShellSection: element K moves by
                                                        an ulp, so the round-off floor shifts)
  ×10 is the minimum on both (round-off below, truncation above). The other six columns
  stay at the shared step:
  at ×10, parameter 4 (z_centre) is truncation-limited (pair 3.4e-5 base, 4.6e-5 branch).
=#

using Test
using Asap
using Asap: solve!   # internal (0067: not exported)
using ForwardDiff
using LinearAlgebra
using Random
using Unitful

const _AJ_RTOL = 1e-8
const _AJ_FD_RTOL = 1e-6
const _AJ_FD_CONV_RTOL = 1e-7
const _AJ_FD_STEP = 1e-3
const _AJ_FD_STEP_G = 1e-1   # parameter 7 only (round-off limited at 1e-3; see above)
const _AJ_FD_STEP_AY = 1e-2  # parameter 6 only (round-off limited at 1e-3; see above)
# (Ecol, Ix_beam1, t, z_centre, y_corner2, Ay_beams, Gcol, Eslab)
const _AJ_P0 = (200e9, 8e-5, 0.15, 3.2, 0.53, 0.004, 80e9, 30e9)

function _aj_model(p)
    Ecol, Ixb1, t, zc, yc2, Ayb, Gcol, Es = p
    xs = (0.0, 2.0, 4.0); ys = (0.5, 2.0, 3.5)
    top = Matrix{Node}(undef, 3, 3)
    for i in 1:3, j in 1:3
        y = (i, j) == (3, 1) ? yc2 : ys[j]
        z = (i, j) == (2, 2) ? zc : 3.0
        top[i, j] = Node(ustrip.(u"m", [xs[i] * u"m", y * u"m", z * u"m"]), :free)
    end
    corners = [top[1, 1], top[3, 1], top[3, 3], top[1, 3]]
    base = [Node([c.position[1], ys[k in (1, 2) ? 1 : 3], 0.0], :fixed)
            for (k, c) in enumerate(corners)]
    colsec = Section(; A = 0.02, E = Ecol, G = Gcol, Iz = 1e-4, Iy = 6e-5, J = 2e-5, ρ = 7850.0)
    beamsec(Iz) = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = Iz, Iy = 3e-5, J = 1e-5, ρ = 7850.0,
                          Ay = Ayb, Az = 0.003)
    cols = [Element(base[k], corners[k], colsec; id = :column) for k in 1:4]
    ring = [top[1, 1], top[2, 1], top[3, 1], top[3, 2], top[3, 3], top[2, 3], top[1, 3], top[1, 2], top[1, 1]]
    beams = [Element(ring[k], ring[k + 1], beamsec(k == 1 ? Ixb1 : 8e-5); id = :beam) for k in 1:8]
    shells = ShellTri3[]
    for i in 1:2, j in 1:2
        a, b, c, d = top[i, j], top[i + 1, j], top[i + 1, j + 1], top[i, j + 1]
        push!(shells, ShellTri3((a, b, c), ShellSection(; t = t, E = Es, ν = 0.2, ρ = 0.0)))
        push!(shells, ShellTri3((a, c, d), ShellSection(; t = t, E = Es, ν = 0.2, ρ = 0.0)))
    end
    loads = Asap.AbstractLoad[
        NodeForce(top[2, 2], ustrip.(u"N", [0.0u"N", 0.0u"N", -2e4u"N"])),
        NodeForce(top[3, 3], ustrip.(u"N", [5e3u"N", 2e3u"N", 0.0u"N"])),
        NodeMoment(top[1, 3], ustrip.(u"N*m", [0.0u"N*m", 1e3u"N*m", 0.0u"N*m"])),
    ]
    model = Model(vcat(vec(top), base), vcat(cols, beams), shells, loads)
    solve!(model)
    assert_equilibrium(model)
    return (; model, top, cols, beams, shells)
end

function _aj_seeds(h)
    return [ParameterSeed(frames = [c => (; E = 1.0) for c in h.cols]),
            ParameterSeed(frames = [h.beams[1] => (; Iz = 1.0)]),
            ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in h.shells]),
            ParameterSeed(nodes = [h.top[2, 2] => (0.0, 0.0, 1.0)]),
            ParameterSeed(nodes = [h.top[3, 1] => (0.0, 1.0, 0.0)]),
            ParameterSeed(frames = [b => (; Ay = 1.0) for b in h.beams]),
            ParameterSeed(frames = [c => (; G = 1.0) for c in h.cols]),
            ParameterSeed(shells = [s => iso_seed(s.section; dE = 1.0, E = _AJ_P0[8]) for s in h.shells])]
end

@testset "Adjoint sensitivities dJ/dp" begin
    h = _aj_model(_AJ_P0)
    m = h.model
    seeds = _aj_seeds(h)
    du = displacement_tangent(m, factor_stiffness(m), m.u, seeds)

    # J1 = cᵀ u with a fixed random c (all DOFs; fixed-DOF entries must not matter).
    c = randn(Xoshiro(20261203), m.nDOFs)
    g1 = displacement_adjoint(m, factor_stiffness(m), m.u, c, seeds)
    for j in eachindex(seeds)
        @test isapprox(g1[j], dot(c, du[:, j]); rtol = _AJ_RTOL)
    end

    # J2 = u_k² for the slab-centre vertical DOF: ∂J/∂u = 2 u_k e_k.
    k = h.top[2, 2].globalID[3]
    e = zeros(m.nDOFs); e[k] = 2 * m.u[k]
    g2 = displacement_adjoint(m, factor_stiffness(m), m.u, e, seeds)
    for j in eachindex(seeds)
        @test isapprox(g2[j], 2 * m.u[k] * du[k, j]; rtol = _AJ_RTOL)
    end

    @test_throws DimensionMismatch displacement_adjoint(m, factor_stiffness(m), m.u, c[1:end-1], seeds)

    @testset "tangent vs Richardson FD, all eight parameters" begin
        u_at(j, v) = _aj_model(ntuple(i -> i == j ? v : _AJ_P0[i], 8)).model.u
        D(j, h) = (u_at(j, _AJ_P0[j] + h) .- u_at(j, _AJ_P0[j] - h)) ./ (2h)
        R(j, h) = (4 .* D(j, h / 2) .- D(j, h)) ./ 3
        for j in 1:8
            h = (j == 7 ? _AJ_FD_STEP_G : j == 6 ? _AJ_FD_STEP_AY : _AJ_FD_STEP) * abs(_AJ_P0[j])
            r1 = R(j, h); r2 = R(j, h / 2)
            @test isapprox(r1, r2; rtol = _AJ_FD_CONV_RTOL)          # converged reference
            @test isapprox(du[:, j], r2; rtol = _AJ_FD_RTOL)
        end
    end
end
