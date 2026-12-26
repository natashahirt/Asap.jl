#=
Moving a plate's interior nodes and refreshing with update!(geometry = true)
=============================================================================

A column resize moves slab nodes without changing connectivity. The refresh must
give the model a fresh build of the moved geometry would have: the same element
areas, the same stiffness K and the same AreaLoad vector (rtol 1e-12), and it keeps
the symbolic factorization (`refactor!` of a factor held across it is a `:refactor`, not
a `:factor`).
=#

using Test
using Asap
using Asap: bending_moments, get_nodes   # internal (0067: not exported)
using LinearAlgebra

@testset "update!(geometry = true) on a moved plate equals a fresh build" begin
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)            # m, Pa, kg/m³
    q = 5e3                                                     # Pa
    corners = [Node([0.0, 0.0, 0.0], :pinned), Node([4.0, 0.0, 0.0], :pinned),
               Node([4.0, 3.0, 0.0], :pinned), Node([0.0, 3.0, 0.0], :pinned)]
    col = Node([1.7, 1.3, 0.0], :free)
    shells = Shell(corners, sec; edge_support_type = :pinned, target_edge_length = 0.5, interior_nodes = [col])
    nodes = get_nodes(shells)
    model = Model(nodes, shells, Asap.AbstractLoad[AreaLoad(shells, q)])
    Asap._first_order_state!(model, "test")
    factor = factor_stiffness(model)

    # Move every free interior node by a deterministic in-plane offset (≤ 0.08 m,
    # under a sixth of the 0.5 m mesh size, so no triangle inverts).
    interior = [nd for nd in nodes if all(nd.dof) &&
                0 < nd.position[1] < 4.0 && 0 < nd.position[2] < 3.0]
    @test length(interior) > 10
    for (k, nd) in enumerate(interior)
        nd.position = (nd.position[1] + 0.08 * sin(1.3k), nd.position[2] + 0.08 * cos(2.1k),
                       nd.position[3])
    end
    update!(model; geometry = true)

    # A fresh build: new Nodes at the moved positions, the same triangles and order.
    copies = IdDict(nd => Node([nd.position...], nd.dof; id = nd.id) for nd in nodes)
    fresh_shells = [ShellTri3(Tuple(copies[nd] for nd in s.nodes), s.section; id = s.id) for s in shells]
    fresh = Model([copies[nd] for nd in nodes], fresh_shells,
                  Asap.AbstractLoad[AreaLoad(fresh_shells, q)])
    Asap._first_order_state!(fresh, "test")

    @test [s.area for s in shells] ≈ [s.area for s in fresh_shells] rtol = 1e-12
    @test sum(s.area for s in shells) ≈ 12.0 rtol = 1e-12
    @test norm(model.S - fresh.S) <= 1e-12 * norm(fresh.S)
    @test norm(model._P - fresh._P) <= 1e-12 * norm(fresh._P)
    @test sum(model._P[3:6:end]) ≈ -q * 12.0 rtol = 1e-12        # AreaLoad total, N

    # The symbolic factorization is kept: refactor! of the held factor is numeric only.
    F0 = factor._F
    kinds, _ = factor_events(() -> refactor!(factor, model), () -> factor)
    @test kinds == [:refactor]
    @test factor._F === F0
    Asap._first_order_state!(model, "test")
    @test norm(model.u - fresh.u) <= 1e-10 * norm(fresh.u)
end

@testset "a repeat assembly rewrites the shell resultant map Br, never adds to it" begin
    # Regression (found in 0061 merge A): `_shell_local_K` added the bending rows 4:6 of
    # the stored map Br to the previous assembly's for an uncoupled section, so every
    # update! after process! multiplied shell bending moments (2×, 3×, …) while u, S and
    # the reactions stayed right. A coupled section (offset) assigns those rows.
    ply = (; t = 0.2, E1 = 30e9, E2 = 30e9, G12 = 30e9 / 2.4, ν12 = 0.2, θ = 0.0, ρ = 2400.0)
    for (name, sec) in ("uncoupled" => ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0),
                        "coupled (offset)" => ShellSection([ply]; offset = 0.15))
        @testset "$name" begin
            corners = [Node([0.0, 0.0, 0.0], :pinned), Node([4.0, 0.0, 0.0], :pinned),
                       Node([4.0, 3.0, 0.0], :pinned), Node([0.0, 3.0, 0.0], :pinned)]
            shells = Shell(corners, sec; edge_support_type = :pinned, target_edge_length = 0.5)
            model = Model(get_nodes(shells), shells, Asap.AbstractLoad[AreaLoad(shells, 5e3)])
            Asap._first_order_state!(model, "test")
            Br0 = [copy(s._Br) for s in model.shell_elements]
            M0 = [bending_moments(s, model.u) for s in model.shell_elements]
            @test maximum(norm, M0) > 1.0                       # the plate bends
            for cover! in (m -> update!(m; values_only = true), m -> update!(m; geometry = true),
                           m -> update!(m), m -> process!(m))
                cover!(model)
                Asap._first_order_state!(model, "test")
                @test all(s._Br == b for (s, b) in zip(model.shell_elements, Br0))
                @test all(bending_moments(s, model.u) ≈ m0
                          for (s, m0) in zip(model.shell_elements, M0))
            end
        end
    end
end
