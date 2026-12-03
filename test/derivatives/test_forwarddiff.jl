#=
ForwardDiff dual propagation through Asap (menegroth Phase 0, piece 0.2)
=======================================================================

Question: do `ForwardDiff.Dual` numbers propagate through
  (a) frame element assembly + the sparse global solve,
  (b) shell (ShellTri3) assembly + the sparse global solve,
  (c) `condense_floor` (floor membrane condensation)?

Each case differentiates one scalar output with respect to one continuous input and
compares the dual derivative with a central finite difference (FD) of the Float64
path. Status at Asap 01299a5: duals do NOT propagate in any of the three. The dual
comparisons are therefore `@test_broken` (they turn into "Unexpected Pass" once Asap
is made generic in the number type, which is the signal to change them to `@test`),
and the current failure is pinned with `@test_throws` plus the blocking location in a
comment. The FD references themselves are checked (against a closed form where one
exists, otherwise by step halving) so they are usable once duals pass.

FD: central difference, relative step h = 1e-6·|p|. Tolerances (ENGINEERING
JUDGMENT, not from a code): FD vs closed form and dual vs FD rtol = 1e-6. Round-off
in the FD quotient is ~eps/1e-6 ≈ 2e-10 relative (times conditioning) and truncation
for the cubic cantilever is h²/(3L²) ≈ 3e-13, both far inside 1e-6. FD step-halving
agreement rtol = 1e-6 for the cases without a closed form.

This file is NOT included in runtests.jl (duals fail; see the Phase 0.2 report).
Run it standalone in an environment with Asap, ForwardDiff, Unitful, Test.
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using SparseArrays
using Unitful

const _FD_RTOL = 1e-6
const _FD_REL_STEP = 1e-6

"""Central finite difference of `f` at `p` with relative step `rel`."""
function _central_fd(f, p; rel = _FD_REL_STEP)
    h = rel * abs(p)
    return (f(p + h) - f(p - h)) / (2h)
end

# -----------------------------------------------------------------------------
# (a) Frame: Euler–Bernoulli cantilever (Ay = Az = Inf), tip load P in −z.
# Output: tip z-displacement. Inputs: span L (node x-coordinate) and E.
# -----------------------------------------------------------------------------
const _FR_P = 1000.0     # N
const _FR_IX = 1e-5      # m⁴ (governs z-bending, see closed-form check below)

function _frame_tip_uz(L, E)
    n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
    n2 = Node([L * u"m", 0.0u"m", 0.0u"m"], :free)
    sec = Section(0.01u"m^2", E * u"Pa", 80e9u"Pa", _FR_IX * u"m^4", 2e-5u"m^4", 1e-5u"m^4")
    el = Element(n1, n2, sec)
    loads = [NodeForce(n2, [0.0u"N", 0.0u"N", -_FR_P * u"N"])]
    model = Model([n1, n2], [el], loads)
    solve!(model)
    return ustrip(u"m", n2.displacement[3])
end

@testset "ForwardDiff through Asap (Phase 0.2)" begin

    @testset "(a) frame assembly + sparse solve" begin
        L0, E0 = 3.0, 200e9
        # Closed form (Euler–Bernoulli cantilever, end load): δ = −P L³ / (3 E I).
        δ = _frame_tip_uz(L0, E0)
        @test isapprox(δ, -_FR_P * L0^3 / (3 * E0 * _FR_IX); rtol = 1e-12)

        dδdL_exact = -_FR_P * L0^2 / (E0 * _FR_IX)        # d/dL of −PL³/(3EI)
        dδdE_exact = _FR_P * L0^3 / (3 * E0^2 * _FR_IX)   # d/dE of −PL³/(3EI)
        fdL = _central_fd(L -> _frame_tip_uz(L, E0), L0)
        fdE = _central_fd(E -> _frame_tip_uz(L0, E), E0)
        @test isapprox(fdL, dδdL_exact; rtol = _FD_RTOL)
        @test isapprox(fdE, dδdE_exact; rtol = _FD_RTOL)

        # Dual through a node coordinate. Blocks first at src/Units/units.jl:241
        # `to_meters(x::Length) = Float64(ustrip(u"m", x))`, reached from
        # `local_x` (src/Elements/utilities.jl:40) in `lcs!`.
        dL = L -> _frame_tip_uz(L, E0)
        @test_throws MethodError ForwardDiff.derivative(dL, L0)
        @test_broken isapprox(ForwardDiff.derivative(dL, L0), fdL; rtol = _FD_RTOL)

        # Dual through a section property. `Section` stores it (fields are abstract
        # `Pressure`), then blocks at src/Units/units.jl:259
        # `to_pascals(x::Pressure) = Float64(ustrip(u"Pa", x))`, called from
        # `global_K!` (src/Elements/K.jl:499).
        dE = E -> _frame_tip_uz(L0, E)
        @test_throws MethodError ForwardDiff.derivative(dE, E0)
        @test_broken isapprox(ForwardDiff.derivative(dE, E0), fdE; rtol = _FD_RTOL)

        # The element kernel alone is not generic either: `k_fixedfixed` writes into
        # `zeros(6, 6)` (Float64) via `natural_stiffness_bernoulli!(DN::Matrix{Float64}, …)`
        # (src/Elements/K.jl:106/108; buffers allocated at K.jl:296-298).
        @test_throws MethodError ForwardDiff.derivative(
            E -> Asap.k_fixedfixed(E, 0.01, L0, 80e9, _FR_IX, 2e-5, 1e-5)[3, 3], E0)
    end

    @testset "sparse factorisation with dual entries (Julia stdlib, not Asap)" begin
        # SPD tridiagonal K(p) with p on K[1,1]; output u[n÷2] of K u = 1.
        lap(n, p) = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n), 1 => fill(-1.0, n - 1)) +
                    spdiagm(0 => [i == 1 ? p : zero(p) for i in 1:n])
        g(p) = (lap(50, p) \ ones(50))[25]
        Kd = lap(50, ForwardDiff.Dual(1.0, 1.0))
        # CHOLMOD (used by Asap `_get_factorization` and `condense_floor`) is Float64/ComplexF64 only.
        @test_throws TypeError cholesky(Symmetric(Kd))
        @test_throws TypeError ldlt(Symmetric(Kd))
        # Generic `\` on a symmetric SparseMatrixCSC{Dual} succeeds via the dense
        # `Hermitian` fallback (SparseArrays linalg.jl `\`), O(n³) — correct but not
        # usable at model size.
        @test isapprox(ForwardDiff.derivative(g, 1.0), _central_fd(g, 1.0); rtol = _FD_RTOL)
    end

    # -------------------------------------------------------------------------
    # (b) Shell: 3×1 m cantilever plate strip of ShellTri3, x = 0 edge fixed,
    # −z load at the free-edge nodes. Output: free-corner w. Input: thickness t
    # (enters as t, t³ — nonlinear).
    # -------------------------------------------------------------------------
    @testset "(b) shell assembly + sparse solve" begin
        function shell_tip_w(t; E = 30e9)
            grid = [Node([x * u"m", y * u"m", 0.0u"m"], x == 0 ? :fixed : :free)
                    for x in 0.0:1.0:3.0, y in 0.0:1.0:1.0]
            shells = Asap.ShellTri3[]
            for i in 1:3
                a, b, c, d = grid[i, 1], grid[i + 1, 1], grid[i + 1, 2], grid[i, 2]
                push!(shells, Asap.ShellTri3((a, b, c), t * u"m", E * u"Pa", 0.2))
                push!(shells, Asap.ShellTri3((a, c, d), t * u"m", E * u"Pa", 0.2))
            end
            loads = Asap.AbstractLoad[NodeForce(grid[4, j], [0.0u"N", 0.0u"N", -500.0u"N"]) for j in 1:2]
            model = Asap.ShellModel(vec(grid), shells, loads)
            solve!(model)
            return ustrip(u"m", grid[4, 1].displacement[3])
        end
        t0 = 0.2
        fd = _central_fd(shell_tip_w, t0)
        @test isapprox(fd, _central_fd(shell_tip_w, t0; rel = _FD_REL_STEP / 2); rtol = _FD_RTOL)

        # Blocks in the constructor: `ShellTri3` stores `thickness::Float64`
        # (src/Elements/shell/shell.jl:104) from `ustrip(u"m", thickness)`
        # (shell.jl:139), conversion fails at `new(...)` (shell.jl:143).
        @test_throws MethodError ForwardDiff.derivative(shell_tip_w, t0)
        @test_broken isapprox(ForwardDiff.derivative(shell_tip_w, t0), fd; rtol = _FD_RTOL)
    end

    # -------------------------------------------------------------------------
    # (c) condense_floor: 3×2 grid of membrane ShellTri3 on [0, Lx] × [0, 2] m,
    # corners retained. Output: S[3,3] (e1 stiffness at retained corner 2).
    # Inputs: Lx (node coordinates), thickness t, factor α.
    # -------------------------------------------------------------------------
    @testset "(c) condense_floor" begin
        function floor_S33(; Lx = 3.0, t = 0.2, α = 1.0)
            nx, ny = 3, 2
            grid = [Node([(i - 1) * Lx / nx * u"m", (j - 1) * 2.0 / ny * u"m", 0.0u"m"], :free)
                    for i in 1:(nx + 1), j in 1:(ny + 1)]
            shells = Asap.ShellTri3[]
            for i in 1:nx, j in 1:ny
                a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
                push!(shells, Asap.ShellTri3((a, b, c), t * u"m", 30e9u"Pa", 0.2; membrane_only = true))
                push!(shells, Asap.ShellTri3((a, c, d), t * u"m", 30e9u"Pa", 0.2; membrane_only = true))
            end
            retained = [grid[1, 1], grid[nx + 1, 1], grid[nx + 1, ny + 1], grid[1, ny + 1]]
            return condense_floor(shells, retained; factor = α).S[3, 3]
        end
        S0 = floor_S33()
        # Closed forms: S is linear in α and in t (A = α·t·D_ps), so dS/dα = S/α, dS/dt = S/t.
        fdα = _central_fd(a -> floor_S33(α = a), 1.0)
        fdt = _central_fd(t -> floor_S33(t = t), 0.2)
        @test isapprox(fdα, S0 / 1.0; rtol = _FD_RTOL)
        @test isapprox(fdt, S0 / 0.2; rtol = _FD_RTOL)
        fdL = _central_fd(L -> floor_S33(Lx = L), 3.0)
        @test isapprox(fdL, _central_fd(L -> floor_S33(Lx = L), 3.0; rel = _FD_REL_STEP / 2); rtol = _FD_RTOL)

        # α: blocks at src/Elements/shell/floor_condensation.jl:464 `α = Float64(factor)`.
        @test_throws MethodError ForwardDiff.derivative(a -> floor_S33(α = a), 1.0)
        @test_broken isapprox(ForwardDiff.derivative(a -> floor_S33(α = a), 1.0), fdα; rtol = _FD_RTOL)
        # t and Lx: block first in the ShellTri3 constructor (shell.jl:143), before
        # condense_floor runs (ShellTri3 precomputes `area::Float64` from coordinates).
        @test_throws MethodError ForwardDiff.derivative(t -> floor_S33(t = t), 0.2)
        @test_broken isapprox(ForwardDiff.derivative(t -> floor_S33(t = t), 0.2), fdt; rtol = _FD_RTOL)
        @test_throws MethodError ForwardDiff.derivative(L -> floor_S33(Lx = L), 3.0)
        @test_broken isapprox(ForwardDiff.derivative(L -> floor_S33(Lx = L), 3.0), fdL; rtol = _FD_RTOL)
    end
end
