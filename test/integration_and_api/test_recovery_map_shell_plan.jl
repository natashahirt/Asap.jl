using Asap, Test, LinearAlgebra

# G-3 / C-5 (review area C), now A-497: shell rows (`RecoveryRow` k = 0, the only frame)
# are in each element's material frame, which on a floor with the default keywords is
# global X, Y, Z, whatever the node order. (The element axes, x̂ along each element's
# edge 1→2, are internal: a sum over elements in them adds components in different
# axes; the plan-axis rows k = 1 that patched this were deleted.) Oracles, none built
# from the rotation formula:
#   (a) the physics does not depend on which corner a triangle lists first or on its
#       winding; relisting every triangle's corners cyclically (by its index), or
#       reversing them, leaves every row equal to rounding, while the element-axis
#       kernel values change;
#   (b) turning the whole model by α about Z with the default axis (global X) turns the
#       resultants as a tensor (N, M) and a vector (Q), with α read from the geometry,
#       not from x̂; turning the axis with it leaves them unchanged;
#   (c) a simply supported square plate under downward pressure: Mxx = Myy and
#       both < 0 at the centre (hogging-positive, +z face in tension, C-4), and the
#       x ↔ y mirror maps Mxx onto Myy element by element.

"""Simply supported L×L plate (w = 0 on the edges, corner fixed in plane), n×n bays, two
triangles per bay, counter-clockwise; every triangle's corners relisted by `shift(e)`;
the model turned by `α` about Z (and the material axis by `β`); `flip` reverses every
triangle. Returns the solved model, the rows and the element-axis kernel values."""
function _pl_plate(; n = 8, L = 2.0, α = 0.0, β = 0.0, shift = e -> 0, flip = false, q = 5e3)
    R = [cos(α) -sin(α); sin(α) cos(α)]
    pos(i, j) = (p = R * [L * i / n, L * j / n]; [p[1], p[2], 0.0])
    edge(i, j) = i == 0 || j == 0 || i == n || j == n
    grid = [Node(pos(i, j), edge(i, j) ? [true, true, false, true, true, true] : :free) for i in 0:n, j in 0:n]
    fixnode!(nd) = (nd.dof = [false, false, false, true, true, false]; nd)
    fixnode!(grid[1, 1]); grid[end, 1].dof = _with(grid[end, 1].dof, 2, false)            # in-plane rigid motions
    shells = ShellTri3[]
    tris = NTuple{3, Node}[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i+1, j], grid[i+1, j+1], grid[i, j+1]
        push!(tris, (a, b, c), (a, c, d))
    end
    for (e, t) in enumerate(tris)
        k = shift(e)
        tt = ntuple(i -> t[mod1(i + k, 3)], 3)
        flip && (tt = (tt[1], tt[3], tt[2]))
        push!(shells, ShellTri3(tt, ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0);
                                material_axis = β == 0 ? nothing : (cos(β), sin(β), 0.0)))
    end
    m = Model(vec(grid), shells, AbstractLoad[AreaLoad(shells, q)])
    process!(m)
    f = factor_stiffness(m)
    Q = (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)
    rows = [RecoveryRow(q, e, 0, 0.0) for e in eachindex(shells) for q in Q]
    basis = [m.loads]
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis)
    D = reshape(demands!(zeros(8length(shells), 1), rm, f, U), 8, :)
    X = full_displacements(f, U)[:, 1]
    El = reduce(hcat, [el._Br * X[el.globalID] for el in shells])
    @test_throws "k must be 0" recovery_map(m, f, [RecoveryRow(:Mxx, 1, 1, 0.0)], basis)
    return m, D, El
end

@testset "Shell rows in the material frame (G-3, C-5, A-497)" begin
    m, P, E0 = _pl_plate()
    @testset "(a) independent of which corner a triangle lists first and of its winding" begin
        sc = maximum(abs, P)
        for kw in ((; shift = e -> e % 3), (; flip = true), (; shift = e -> e % 3, flip = true))
            _, Ps, E0s = _pl_plate(; kw...)
            @test maximum(abs, Ps - P) <= 1e-9 * sc
            @test maximum(abs, E0s - E0) > 1e-2 * sc  # the element-axis kernel values do change
        end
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
        _, Pαβ, _ = _pl_plate(α = α, β = α)             # the axis turned with the model
        @test maximum(abs, Pαβ - P) <= 1e-9 * sc
    end
    @testset "(c) sagging plate: moments hogging-positive, mirror symmetric" begin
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
