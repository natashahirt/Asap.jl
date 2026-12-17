# =============================================================================
# Section axes (B6 keyword inputs, audit N-1): `Iz` is the inertia about local z and
# pairs with `Ay`; `Iy` is about local y and pairs with `Az`. A swap of either pair gives a
# wrong stiffness with no error, so this test pins both pairings against closed forms.
#
# Cantilever along global +X, fixed at x = 0. At the default roll (U-5) a horizontal
# member has local y = global +Z and local z = x × y = global −Y. A tip force along Z
# bends it in the local x–y plane (Iz, Ay); a tip force along Y bends it in the local x–z
# plane (Iy, Az). Timoshenko tip values under a tip force P (shear-corrected cubic
# element, exact for end loads):
#     δ = P L³ / (3 E I) + P L / (G As),    θ = P L² / (2 E I)
# with every value distinct (Iz ≠ Iy, Ay ≠ Az), so swapping I's (bending term ×4) or
# shear areas (shear term ×2, here ~3 % of δ) moves the answer far beyond the tolerance.
# =============================================================================

@testset "Section axes: Iz with Ay (x–y plane), Iy with Az (x–z plane)" begin
    E, G = 200e9, 77e9
    Iz, Iy = 8e-5, 2e-5
    Ay, Az = 0.006, 0.003
    L, P, n = 2.0, 1e4, 4
    sec = Section(; A = 0.01, E, G, Iz, Iy, J = 1e-5, ρ = 7850.0, Ay, Az)

    δ(I, As) = P * L^3 / (3E * I) + P * L / (G * As)
    θ(I) = P * L^2 / (2E * I)
    # the two shear terms are not round-off: each is above 1 % of its δ
    @test P * L / (G * Ay) > 0.01 * δ(Iz, Ay) && P * L / (G * Az) > 0.01 * δ(Iy, Az)

    function tip(F)
        nodes = [Node([L * i / n, 0.0, 0.0], i == 0 ? :fixed : :free) for i in 0:n]
        els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:n]
        m = Model(nodes, els, AbstractLoad[NodeForce(nodes[end], F)])
        process!(m)
        f = factor_stiffness(m)
        U = full_displacements(f, solve(f, load_matrix(m, f, [m.loads])))
        return U[nodes[end].globalID, 1]   # (ux, uy, uz, θx, θy, θz) at the tip
    end

    # the axes the comment above relies on
    e = Element(Node([0.0, 0.0, 0.0], :fixed), Node([L, 0.0, 0.0], :free), sec)
    m0 = Model([e.nodeStart, e.nodeEnd], [e], AbstractLoad[NodeForce(e.nodeEnd, [0.0, 0.0, -1.0])])
    process!(m0)
    @test e.LCS[2] ≈ [0.0, 0.0, 1.0] atol = 1e-15
    @test e.LCS[3] ≈ [0.0, -1.0, 0.0] atol = 1e-15

    # tip force along global Z (local y): Iz and Ay
    u = tip([0.0, 0.0, P])
    @test u[3] ≈ δ(Iz, Ay) rtol = 1e-10
    @test abs(u[5]) ≈ θ(Iz) rtol = 1e-10            # rotation about global Y (local −z)
    @test abs(u[2]) < 1e-12 * δ(Iz, Ay)             # no coupling into the other plane

    # tip force along global Y (local −z): Iy and Az
    u = tip([0.0, P, 0.0])
    @test u[2] ≈ δ(Iy, Az) rtol = 1e-10
    @test abs(u[6]) ≈ θ(Iy) rtol = 1e-10            # rotation about global Z (local y)
    @test abs(u[3]) < 1e-12 * δ(Iy, Az)
end
