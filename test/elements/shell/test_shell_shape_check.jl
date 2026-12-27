#=
Shape check for ShellTri3 (A1)
==============================

`shell_shape_ok(elem, min_angle)` is false for an inverted triangle (signed area ≤ 0
against the reference normal) or one with an interior angle under `min_angle` (rad).
The caller's threshold is 20°.
=#

using Test
using Asap
using Asap: shell_shape_ok   # internal (0067: not exported)

@testset "shell_shape_ok" begin
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
    tri(ps...) = ShellTri3(Tuple(Node([p...], :free) for p in ps), sec)
    up = (0.0, 0.0, 1.0)
    θ = deg2rad(20)

    equilateral = tri((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, sqrt(3) / 2, 0.0))
    @test shell_shape_ok(equilateral, θ; normal = up)
    @test shell_shape_ok(equilateral, θ; normal = up .* 1e3)    # the normal need not be unit

    # Smallest angle α at node 1 (the other two are (180° − α)/2).
    sliver(α) = tri((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (cosd(α), sind(α), 0.0))
    @test !shell_shape_ok(sliver(19), θ; normal = up)
    @test shell_shape_ok(sliver(21), θ; normal = up)
    @test !shell_shape_ok(tri((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)), θ; normal = up)

    # Inverted against the plane normal: the same triangle, clockwise.
    @test !shell_shape_ok(tri((0.0, 0.0, 0.0), (0.5, sqrt(3) / 2, 0.0), (1.0, 0.0, 0.0)), θ;
                          normal = up)

    # Inverted against the element's own stored normal: process, then push node 3
    # across edge 1–2. The stored LCS[3] is the pre-move normal.
    el = tri((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, sqrt(3) / 2, 0.0))
    Asap.lcs!(el)
    @test shell_shape_ok(el, θ)
    el.nodes[3].position = (0.5, -sqrt(3) / 2, 0.0)
    @test shell_shape_ok(el, θ; normal = (0.0, 0.0, -1.0))      # well shaped against -z
    @test !shell_shape_ok(el, θ)                                # inverted against its own normal

    # A tilted plane: the check is 3-D.
    c, s = cosd(35), sind(35)
    tilt(x, y) = (x, c * y, s * y)
    @test shell_shape_ok(tri(tilt(0.0, 0.0), tilt(1.0, 0.0), tilt(cosd(21), sind(21))), θ;
                         normal = (0.0, -s, c))
    @test !shell_shape_ok(tri(tilt(0.0, 0.0), tilt(1.0, 0.0), tilt(cosd(19), sind(19))), θ;
                          normal = (0.0, -s, c))

    # Loud failures: degrees for radians, a never-processed element without a normal.
    @test_throws ArgumentError shell_shape_ok(equilateral, 20; normal = up)
    @test_throws ArgumentError shell_shape_ok(equilateral, 0.0; normal = up)
    @test_throws ArgumentError shell_shape_ok(equilateral, θ)
end
