using Asap, Test, LinearAlgebra

# G-3 / C-5 (review area C): shell rows in plan axes (`RecoveryRow` k = 1). Element-axes
# rows (k = 0) have x̂ along each element's edge 1→2, so a sum over elements adds
# components in different axes; plan-axes rows are in (e1, e2) = global X, Y on a floor
# wound counter-clockwise from +Z. Oracles, none built from the rotation formula:
#   (a) the physics does not depend on which corner a triangle lists first; relisting
#       every triangle's corners cyclically (by its index) leaves every plan row equal
#       to rounding, while the element-axes rows change;
#   (b) turning the whole model by α about Z turns the plan resultants as a tensor
#       (N, M) and a vector (Q), with the angle α read from the geometry, not from x̂;
#   (c) a simply supported square plate under downward pressure: plan Mxx = Myy and
#       both < 0 at the centre (hogging-positive, +z face in tension, C-4), and the
#       x ↔ y mirror maps plan Mxx onto Myy element by element.

"""Simply supported L×L plate (w = 0 on the edges, corner fixed in plane), n×n bays, two
triangles per bay, counter-clockwise; every triangle's corners relisted by `shift(e)`;
the model turned by `α` about Z. Returns the solved model and the plan and element rows."""
function _pl_plate(; n = 8, L = 2.0, α = 0.0, shift = e -> 0, q = 5e3)
    R = [cos(α) -sin(α); sin(α) cos(α)]
    pos(i, j) = (p = R * [L * i / n, L * j / n]; [p[1], p[2], 0.0])
    edge(i, j) = i == 0 || j == 0 || i == n || j == n
    grid = [Node(pos(i, j), edge(i, j) ? [true, true, false, true, true, true] : :free) for i in 0:n, j in 0:n]
    fixnode!(nd) = (nd.dof = [false, false, false, true, true, false]; nd)
    fixnode!(grid[1, 1]); grid[end, 1].dof[2] = false            # in-plane rigid motions
    shells = ShellTri3[]
    tris = NTuple{3, Node}[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i+1, j], grid[i+1, j+1], grid[i, j+1]
        push!(tris, (a, b, c), (a, c, d))
    end
    for (e, t) in enumerate(tris)
        k = shift(e)
        push!(shells, ShellTri3(ntuple(i -> t[mod1(i + k, 3)], 3), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    end
    m = Model(vec(grid), shells, AbstractLoad[AreaLoad(shells, q)])
    process!(m)
    f = factor_stiffness(m)
    Q = (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)
    rows(k) = [RecoveryRow(q, e, k, 0.0) for e in eachindex(shells) for q in Q]
    basis = [m.loads]
    U = solve(f, load_matrix(m, f, basis))
    D(k) = (rm = recovery_map(m, f, rows(k), basis); reshape(demands!(zeros(8length(shells), 1), rm, f, U), 8, :))
    return m, D(1), D(0)
end

@testset "Shell rows in plan axes (G-3, C-5)" begin
    m, P, E0 = _pl_plate()
    @testset "(a) independent of which corner a triangle lists first" begin
        _, Ps, E0s = _pl_plate(shift = e -> e % 3)
        sc = maximum(abs, P)
        @test maximum(abs, Ps - P) <= 1e-9 * sc
        @test maximum(abs, E0s - E0) > 1e-2 * sc      # the element-axes rows do change
    end
    @testset "(b) turning the model about Z turns the plan resultants" begin
        α = 0.37
        _, Pα, _ = _pl_plate(α = α)
        c, s = cos(α), sin(α)
        T = [c -s; s c]
        sc = maximum(abs, P)
        for e in axes(P, 2)
            N = T * [P[1, e] P[3, e]; P[3, e] P[2, e]] * T'
            M = T * [P[4, e] P[6, e]; P[6, e] P[5, e]] * T'
            Qv = T * P[7:8, e]
            @test maximum(abs, [N[1, 1], N[2, 2], N[1, 2], M[1, 1], M[2, 2], M[1, 2], Qv...] - Pα[:, e]) <= 1e-9 * sc
        end
    end
    @testset "(c) sagging plate: plan moments hogging-positive, mirror symmetric" begin
        cen = [sum(collect(n.position[1:2]) for n in el.nodes) / 3 for el in m.shell_elements]
        near = findall(c -> norm(c .- 1.0) < 0.2, cen)
        @test !isempty(near)
        @test all(P[4, near] .< 0) && all(P[5, near] .< 0)
        # x ↔ y mirror: the element whose centroid is (y, x) has Myy = this Mxx.
        sc = maximum(abs, P[4:5, :])
        for e in axes(P, 2)
            em = findfirst(c -> norm(c .- reverse(cen[e])) < 1e-9, cen)
            @test abs(P[5, em] - P[4, e]) <= 1e-9 * sc
        end
    end
end
