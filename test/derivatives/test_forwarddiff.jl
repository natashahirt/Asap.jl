#=
ForwardDiff duals and Asap: what is supported and what is pinned unsupported
============================================================================

History: menegroth Phase 0.2 asked whether `ForwardDiff.Dual` numbers propagate through
frame assembly + solve, shell assembly + solve and `condense_floor`; none did. Asap
now differentiates by implicit differentiation instead. The supported route is
`displacement_tangent` / `displacement_adjoint` (frame, mixed and shell-only `Model`) and
`condense_floor_tangent`, checked against closed forms and finite differences in
test_implicit_tangent.jl, test_implicit_adjoint.jl and test_floor_tangent.jl; those
functions evaluate the generic element kernels with duals (test_element_kernels.jl)
and reuse the Float64 factor.

This file pins the rest:
- the element kernel itself is generic: a dual through `k_fixedfixed` gives dK/dE,
  checked entrywise against a BigFloat central difference;
- duals through the model (`Node`, `Section`, `ShellTri3`, `condense_floor`) and the
  sparse Float64 solve stay unsupported and throw (CHOLMOD is Float64/ComplexF64
  only; the structs store Float64). If one of these starts to pass, decide whether it
  is wanted before changing the test: the supported route is the one above.

Tolerances (ENGINEERING JUDGMENT, not from a code):
- δ vs closed form: rtol = 1e-12 (discrete Euler–Bernoulli cantilever is exact).
- dual vs BigFloat FD (256 bits, relative step 1e-20; truncation ~1e-40, round-off
  ~1e-57): entrywise |d − fd| ≤ 1e-10·|d| + 1e-8·max|d|, as in test_element_kernels.jl.
=#

using Test
using Asap
using Asap: FixedFixed   # internal (0067: not exported)
using ForwardDiff
using LinearAlgebra
using SparseArrays
using Unitful

const _FR_P = 1000.0     # N
const _FR_IX = 1e-5      # m⁴ (governs z-bending, see closed-form check below)

function _frame_tip_uz(L, E)
    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2 = Node(ustrip.(u"m", [L * u"m", 0.0u"m", 0.0u"m"]), :free)
    sec = Section(; A = 0.01, E = E, G = 80e9, Iz = _FR_IX, Iy = 2e-5, J = 1e-5, ρ = 7850.0)
    el = Element(n1, n2, sec)
    loads = [NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -_FR_P * u"N"]))]
    model = Model([n1, n2], [el], loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return n2.displacement[3]
end

function _shell_tip_w(t; E = 30e9)
    grid = [Node(ustrip.(u"m", [x * u"m", y * u"m", 0.0u"m"]), x == 0 ? :fixed : :free)
            for x in 0.0:1.0:3.0, y in 0.0:1.0:1.0]
    shells = Asap.ShellTri3[]
    for i in 1:3
        a, b, c, d = grid[i, 1], grid[i + 1, 1], grid[i + 1, 2], grid[i, 2]
        push!(shells, Asap.ShellTri3((a, b, c), ShellSection(; t = t, E = E, ν = 0.2, ρ = 0.0)))
        push!(shells, Asap.ShellTri3((a, c, d), ShellSection(; t = t, E = E, ν = 0.2, ρ = 0.0)))
    end
    loads = Asap.AbstractLoad[NodeForce(grid[4, j], ustrip.(u"N", [0.0u"N", 0.0u"N", -500.0u"N"])) for j in 1:2]
    model = Model(vec(grid), shells, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return grid[4, 1].displacement[3]
end

function _floor_S33(; Lx = 3.0, t = 0.2, α = 1.0)
    nx, ny = 3, 2
    grid = [Node(ustrip.(u"m", [(i - 1) * Lx / nx * u"m", (j - 1) * 2.0 / ny * u"m", 0.0u"m"]), :free)
            for i in 1:(nx + 1), j in 1:(ny + 1)]
    shells = Asap.ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, Asap.ShellTri3((a, b, c), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only = true))
        push!(shells, Asap.ShellTri3((a, c, d), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only = true))
    end
    retained = [grid[1, 1], grid[nx + 1, 1], grid[nx + 1, ny + 1], grid[1, ny + 1]]
    return condense_floor(floor_model(shells), retained; factor = α).S[3, 3]
end

@testset "ForwardDiff duals: generic kernels, model route pinned" begin

    @testset "(a) frame" begin
        L0, E0 = 3.0, 200e9
        # Closed form (Euler–Bernoulli cantilever, end load): δ = −P L³ / (3 E I).
        @test isapprox(_frame_tip_uz(L0, E0), -_FR_P * L0^3 / (3 * E0 * _FR_IX); rtol = 1e-12)

        # The kernel is generic: dual E through `_frame_local_K` vs a BigFloat central FD.
        kE(E) = Asap._frame_local_K(FixedFixed, L0, E, 80e9, 0.01, _FR_IX, 2e-5, 1e-5, Inf, Inf)
        d = ForwardDiff.derivative(kE, E0)
        fd = setprecision(BigFloat, 256) do
            Eb = BigFloat(E0); h = parse(BigFloat, "1e-20") * Eb
            Float64.((kE(Eb + h) .- kE(Eb - h)) ./ (2h))
        end
        @test maximum(abs, d) > 0
        @test all(abs.(d .- fd) .<= 1e-10 .* abs.(d) .+ 1e-8 * maximum(abs, d))

        # Duals through the model stay unsupported (use displacement_tangent/_adjoint):
        # a node coordinate stops in `to_meters(::Length)` (Float64) from `local_x` in
        # `lcs!`; a section property stops in `to_pascals(::Pressure)` in `global_K!`.
        @test_throws MethodError ForwardDiff.derivative(L -> _frame_tip_uz(L, E0), L0)
        @test_throws MethodError ForwardDiff.derivative(E -> _frame_tip_uz(L0, E), E0)
    end

    @testset "sparse factorisation with dual entries (Julia stdlib, not Asap)" begin
        # CHOLMOD (used by Asap `factor_stiffness` and `condense_floor`) is
        # Float64/ComplexF64 only, so a dual stiffness cannot be factored; the supported
        # route reuses the Float64 factor (displacement_tangent/_adjoint).
        lap(n, p) = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n), 1 => fill(-1.0, n - 1)) +
                    spdiagm(0 => [i == 1 ? p : zero(p) for i in 1:n])
        Kd = lap(50, ForwardDiff.Dual(1.0, 1.0))
        @test_throws TypeError cholesky(Symmetric(Kd))
        @test_throws TypeError ldlt(Symmetric(Kd))
    end

    @testset "(b) shell: dual through the model is unsupported" begin
        # `ShellTri3` stores `thickness::Float64`; the constructor's `new(...)` cannot
        # convert a dual. Use displacement_tangent with a `shells` seed instead.
        @test_throws MethodError ForwardDiff.derivative(_shell_tip_w, 0.2)
    end

    @testset "(c) condense_floor: dual inputs are unsupported" begin
        # α: `condense_floor` converts `factor` with `Float64(factor)`. t and Lx stop
        # first in the `ShellTri3` constructor (Float64 thickness and area). Use
        # condense_floor_tangent instead.
        @test_throws MethodError ForwardDiff.derivative(a -> _floor_S33(α = a), 1.0)
        @test_throws MethodError ForwardDiff.derivative(t -> _floor_S33(t = t), 0.2)
        @test_throws MethodError ForwardDiff.derivative(L -> _floor_S33(Lx = L), 3.0)
    end
end
