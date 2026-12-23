#=
condense_floor derivative dS/dp (implicit differentiation, piece 4)
==================================================================

`condense_floor_tangent` returns dS/dp = dK_bb − dK_ibᵀW − WᵀdK_ib + WᵀdK_iiW with
W = K_ii⁻¹K_ib from the factor `condense_floor` held. Case (c) of
test_forwarddiff.jl: a 3×2 grid of membrane ShellTri3 on [0, Lx] × [0, 2] m, corners
retained. Checked against:
- closed forms: S is linear in t and homogeneous of degree one in α, so
  dS/dt = S/t and dS/dα = S(α)/α = S(1) (S(1) from a separate condensation at α = 1);
- central finite differences (FD) of `condense_floor(...).S` for t, α, the span Lx (all
  node x-coordinates) and an interior node's y;
- a condensation from `scaled_floor_stiffness` (held at factor 1, scaled to α = 0.35):
  the same closed forms and FD checks, and equality with the derivative of
  `condense_floor(...; factor = 0.35)` (rtol 1e-10, both exact);
- the error paths.

Tolerances (ENGINEERING JUDGMENT, not from a code):
- vs FD: rtol = 1e-6 on the whole matrix (Frobenius norm) and on S[3, 3], FD relative
  step 1e-6 (as in test_forwarddiff.jl); the FD reference is checked by step halving
  at rtol = 1e-6.
- vs the closed forms: rtol = 1e-10. Both sides are exact; they differ by round-off
  of the back-substitutions and products (eps·cond(K_ii) is ~1e-14 here).
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using Unitful

const _FT_FD_RTOL = 1e-6
const _FT_FD_STEP = 1e-6
const _FT_CF_RTOL = 1e-10

function _ft_floor(; Lx = 3.0, t = 0.2, α = 1.0, y22 = 1.0, z = 0.0, scaled = false)
    nx, ny = 3, 2
    grid = [Node(ustrip.(u"m", [(i - 1) * Lx / nx * u"m", ((i, j) == (2, 2) ? y22 : (j - 1) * 2.0 / ny) * u"m",
                  (z * (i - 1) / nx) * u"m"]), :free)
            for i in 1:(nx + 1), j in 1:(ny + 1)]
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, ShellTri3((a, b, c), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only = true))
        push!(shells, ShellTri3((a, c, d), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only = true))
    end
    retained = [grid[1, 1], grid[nx + 1, 1], grid[nx + 1, ny + 1], grid[1, ny + 1]]
    fc = scaled ? scaled_floor_stiffness(floor_model(shells), retained, α) : condense_floor(floor_model(shells), retained; factor = α)
    return fc, shells, grid
end

_ft_fd(f, p; rel = _FT_FD_STEP) = (h = rel * abs(p); (f(p + h) .- f(p - h)) ./ (2h))

@testset "condense_floor derivative dS/dp" begin
    α0, t0 = 2.0, 0.2
    fc, shells, grid = _ft_floor(α = α0)
    seeds = [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in shells]),       # t
             ParameterSeed(factor = 1.0),                                              # α
             ParameterSeed(nodes = [grid[i, j] => ((i - 1) / 3, 0.0, 0.0)
                                    for i in 1:4, j in 1:3]),                          # Lx
             ParameterSeed(nodes = [grid[2, 2] => (0.0, 1.0, 0.0)])]                   # interior y
    dS = condense_floor_tangent(fc, shells, seeds)

    @testset "closed forms" begin
        @test isapprox(dS[1], fc.S ./ t0; rtol = _FT_CF_RTOL)
        @test isapprox(dS[2], _ft_floor(α = 1.0)[1].S; rtol = _FT_CF_RTOL)            # dS/dα = S(1)
    end

    @testset "finite differences" begin
        refs = ((p -> _ft_floor(α = α0, t = p)[1].S, t0),
                (p -> _ft_floor(α = p)[1].S, α0),
                (p -> _ft_floor(α = α0, Lx = p)[1].S, 3.0),
                (p -> _ft_floor(α = α0, y22 = p)[1].S, 1.0))
        for (j, (f, p0)) in enumerate(refs)
            fd = _ft_fd(f, p0)
            @test isapprox(fd, _ft_fd(f, p0; rel = _FT_FD_STEP / 2); rtol = _FT_FD_RTOL)  # converged reference
            @test isapprox(dS[j], fd; rtol = _FT_FD_RTOL)
            @test isapprox(dS[j][3, 3], fd[3, 3]; rtol = _FT_FD_RTOL)
            @test issymmetric(dS[j])
        end
    end

    @testset "scaled_floor_stiffness" begin
        αs = 0.35
        fcs, shs, gs = _ft_floor(α = αs, scaled = true)
        @test fcs.factor == αs && fcs.F_factor == 1.0                                  # really a scaled fc
        sds = [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in shs]),
               ParameterSeed(factor = 1.0),
               ParameterSeed(nodes = [gs[i, j] => ((i - 1) / 3, 0.0, 0.0) for i in 1:4, j in 1:3]),
               ParameterSeed(nodes = [gs[2, 2] => (0.0, 1.0, 0.0)])]
        dSs = condense_floor_tangent(fcs, shs, sds)
        @test isapprox(dSs[1], fcs.S ./ t0; rtol = _FT_CF_RTOL)
        @test isapprox(dSs[2], _ft_floor(α = 1.0)[1].S; rtol = _FT_CF_RTOL)
        fcd, shd, gd = _ft_floor(α = αs)                                               # direct condensation at α
        sdd = [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in shd]),
               ParameterSeed(factor = 1.0),
               ParameterSeed(nodes = [gd[i, j] => ((i - 1) / 3, 0.0, 0.0) for i in 1:4, j in 1:3]),
               ParameterSeed(nodes = [gd[2, 2] => (0.0, 1.0, 0.0)])]
        dSd = condense_floor_tangent(fcd, shd, sdd)
        for j in 1:4
            @test isapprox(dSs[j], dSd[j]; rtol = _FT_CF_RTOL)
        end
        for (j, (f, p0)) in ((2, (p -> _ft_floor(α = p, scaled = true)[1].S, αs)),
                             (3, (p -> _ft_floor(α = αs, Lx = p, scaled = true)[1].S, 3.0)),
                             (4, (p -> _ft_floor(α = αs, y22 = p, scaled = true)[1].S, 1.0)))
            fd = _ft_fd(f, p0)
            @test isapprox(fd, _ft_fd(f, p0; rel = _FT_FD_STEP / 2); rtol = _FT_FD_RTOL)
            @test isapprox(dSs[j], fd; rtol = _FT_FD_RTOL)
        end
    end

    @testset "errors" begin
        # Out-of-plane move of a horizontal floor.
        @test_throws ArgumentError condense_floor_tangent(fc, shells, [ParameterSeed(nodes = [grid[2, 2] => (0.0, 0.0, 1.0)])])
        # Coordinate seed on a tilted floor (in-plane axes move with the nodes).
        fct, sht, gt = _ft_floor(z = 0.5)
        @test_throws ArgumentError condense_floor_tangent(fct, sht, [ParameterSeed(nodes = [gt[2, 2] => (0.0, 1.0, 0.0)])])
        @test condense_floor_tangent(fct, sht, [ParameterSeed(factor = 1.0)])[1] isa Matrix{Float64}
        # A seed on an element outside the floor; a frame seed.
        other = _ft_floor()[2]
        @test_throws ArgumentError condense_floor_tangent(fc, shells, [ParameterSeed(shells = [other[1] => iso_seed(other[1].section; dE = 1.0, E = 30e9)])])
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free); n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :free)
        el = Element(n1, n2, Section(; A = 0.01, E = 2e11, G = 8e10, Iz = 1e-5, Iy = 1e-5, J = 1e-5, ρ = 7850.0))
        @test_throws ArgumentError condense_floor_tangent(fc, shells, [ParameterSeed(frames = [el => (; E = 1.0)])])
        # `fc` no longer matches the elements (geometry changed after condensing).
        grid[2, 2].position = (grid[2, 2].position[1], 1.1, grid[2, 2].position[3])  # m
        @test_throws ArgumentError condense_floor_tangent(fc, shells, seeds)
        grid[2, 2].position = (grid[2, 2].position[1], 1.0, grid[2, 2].position[3])
        # Elements of another floor.
        @test_throws ArgumentError condense_floor_tangent(fc, other, seeds[1:1])
    end
end

# condense_floor_adjoint (area F, derivatives_plan §4.3 item 7): ⟨W, dS/dp⟩ for every seed.
# Oracles: the FD-checked tangent contracted with a non-symmetric W (1e-12 relative), on
# the direct and the scaled condensation, and central differences of ⟨W, S⟩ for the Lx seed.
@testset "condense_floor_adjoint" begin
    for scaled in (false, true)
        fc, shells, grid = _ft_floor(α = 0.35, scaled = scaled)
        seeds = [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0, dE = 1e9, E = 30e9) for s in shells[1:5]]),
                 ParameterSeed(factor = 1.0),
                 ParameterSeed(nodes = [grid[i, j] => ((i - 1) / 3, 0.0, 0.0) for i in 1:4, j in 1:3]),
                 ParameterSeed(nodes = [grid[2, 2] => (0.3, 1.0, 0.0)], factor = 0.5)]
        nb = size(fc.S, 1)
        W = reshape(sin.(1:nb^2), nb, nb)                # not symmetric
        dS = condense_floor_tangent(fc, shells, seeds)
        ref = [dot(W, d) for d in dS]
        g = condense_floor_adjoint(fc, shells, W, seeds)
        @test minimum(abs, ref) > 0
        @test isapprox(g, ref; rtol = 1e-12, atol = 1e-12 * maximum(abs, ref))
    end
    fc, shells, grid = _ft_floor(α = 2.0)
    W = reshape(cos.(1:length(fc.S)), size(fc.S))
    g = condense_floor_adjoint(fc, shells, W, [ParameterSeed(nodes = [grid[i, j] => ((i - 1) / 3, 0.0, 0.0)
                                                                     for i in 1:4, j in 1:3])])
    f(p) = [dot(W, _ft_floor(α = 2.0, Lx = p)[1].S)]
    fd = _ft_fd(f, 3.0)
    @test isapprox(fd, _ft_fd(f, 3.0; rel = _FT_FD_STEP / 2); rtol = _FT_FD_RTOL)
    @test isapprox(g, fd; rtol = _FT_FD_RTOL)
    @test_throws DimensionMismatch condense_floor_adjoint(fc, shells, W[1:end - 1, :], [ParameterSeed(factor = 1.0)])
    @test_throws ArgumentError condense_floor_adjoint(fc, shells, W, [ParameterSeed(nodes = [grid[2, 2] => (0.0, 0.0, 1.0)])])
end
