# Shell resultant signs (review area C, C-4). Each case prescribes, on one ShellTri3 in
# the global XY plane with element axes x̂ = X, ŷ = Y, ẑ = Z (nodes counter-clockwise from
# +Z), the nodal values of a plate field whose resultants are known in closed form, and
# reads the centroid row of the recovery kernel.
#
# The fibre motion of a right-hand rotation is geometry, not convention: θy about +y
# carries a point at height z along +x by z·θy, θx about +x carries it along −y by z·θx.
# So with the Kirchhoff fields below the +z face is in tension for each moment tested,
# and every expected sign follows from Mαβ = ∫ z σαβ dz, Qαz = ∫ ταz dz (derived).
# Plate rigidity D = E t³ / (12 (1 − ν²)), shear rigidity κ G t.

using Test
using Asap
using LinearAlgebra

@testset "Shell resultant signs (C-4)" begin
    E, ν, t, κs = 3e10, 0.2, 0.2, 5 / 6
    D = E * t^3 / (12 * (1 - ν^2))
    G = E / (2 * (1 + ν))
    X = [0.0 0.0 0.0; 1.0 0.0 0.0; 0.3 0.8 0.0]
    nodes = ntuple(i -> Node(X[i, :], :free), 3)
    for (i, n) in enumerate(nodes)
        n.globalID = collect(6(i - 1) + 1:6i)
    end
    el = ShellTri3(nodes, iso_section(; t = t, E = E, ν = ν, ρ = 0.0, κ = κs))
    process!(el)
    @test el.LCS[3] ≈ [0.0, 0.0, 1.0]     # ẑ = +Z: the fields below are in element axes

    "Centroid resultants [Nxx Nyy Nxy Mxx Myy Mxy Qxz Qyz] for nodal (w, θx, θy) = f(x, y)."
    function rows(f)
        u = zeros(18)
        for i in 1:3
            w, θx, θy = f(X[i, 1], X[i, 2])
            u[6(i - 1) .+ (3:5)] .= (w, θx, θy)
        end
        return Asap._shell_resultants!(zeros(8), el, u)
    end
    k = 1e-3   # curvature (1/m)
    # Kirchhoff: θx = ∂w/∂y, θy = −∂w/∂x (zero transverse shear).
    @testset "Mxx > 0: +z face in tension along x" begin
        r = rows((x, y) -> (-k * x^2 / 2, 0.0, k * x))     # fibre u = z·k·x, εxx(+z) = z·k > 0
        @test r[4] ≈ D * k rtol = 1e-10
        @test r[5] ≈ ν * D * k rtol = 1e-10
        @test abs(r[6]) <= 1e-10 * D * k
    end
    @testset "Myy > 0: +z face in tension along y" begin
        r = rows((x, y) -> (-k * y^2 / 2, -k * y, 0.0))    # fibre v = z·k·y, εyy(+z) = z·k > 0
        @test r[5] ≈ D * k rtol = 1e-10
        @test r[4] ≈ ν * D * k rtol = 1e-10
    end
    @testset "Mxy > 0: positive shear stress on the +z face" begin
        r = rows((x, y) -> (-k * x * y, -k * x, k * y))    # u = z·k·y, v = z·k·x, γxy(+z) = 2z·k
        @test r[6] ≈ D * (1 - ν) * k rtol = 1e-10
        @test abs(r[4]) + abs(r[5]) <= 1e-10 * D * k
    end
    # Qxz > 0 acting along +z on the +x face is pinned by equilibrium in
    # test_shell_recovery_mitc3plus.jl ("§6 equilibrium: cantilever strip"): under a tip
    # load −P every column has Qxz·b = −P to 1e-8 (free body of [x, L]), and there the
    # mesh moment falls by P per metre towards the tip, hogging-positive as here. A single
    # element cannot hold a constant shear without curvature (the bubble relaxes it), so
    # Q is not pinned here.
end
