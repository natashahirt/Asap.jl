#=
Moving a plate's interior nodes and refreshing with update!(geometry = true)
=============================================================================

A column resize moves slab nodes without changing connectivity. The refresh must
give the model a fresh build of the moved geometry would have: the same element
areas, the same stiffness K and the same AreaLoad vector (rtol 1e-12), and it keeps
the symbolic factorization (the next solve is a `:refactor`, not a `:factor`).
=#

using Test
using Asap
using LinearAlgebra

@testset "update!(geometry = true) on a moved plate equals a fresh build" begin
    sec = ShellSection(0.2, 30e9, 0.2; ρ = 2400.0)            # m, Pa, kg/m³
    q = 5e3                                                     # Pa
    corners = [Node([0.0, 0.0, 0.0], :pinned), Node([4.0, 0.0, 0.0], :pinned),
               Node([4.0, 3.0, 0.0], :pinned), Node([0.0, 3.0, 0.0], :pinned)]
    col = Node([1.7, 1.3, 0.0], :free)
    shells = Shell(corners, sec; target_edge_length = 0.5, interior_nodes = [col])
    nodes = get_nodes(shells)
    model = Model(nodes, shells, Asap.AbstractLoad[AreaLoad(shells, q)])
    solve!(model)
    factor = model._factor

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
    copies = IdDict(nd => Node([nd.position...], Vector{Bool}(nd.dof), nd.id) for nd in nodes)
    fresh_shells = [ShellTri3(Tuple(copies[nd] for nd in s.nodes), s.thickness, s.E, s.ν;
                              ρ = s.ρ, id = s.id) for s in shells]
    fresh = Model([copies[nd] for nd in nodes], fresh_shells,
                  Asap.AbstractLoad[AreaLoad(fresh_shells, q)])
    solve!(fresh)

    @test [s.area for s in shells] ≈ [s.area for s in fresh_shells] rtol = 1e-12
    @test sum(s.area for s in shells) ≈ 12.0 rtol = 1e-12
    @test norm(model.S - fresh.S) <= 1e-12 * norm(fresh.S)
    @test norm(model.P - fresh.P) <= 1e-12 * norm(fresh.P)
    @test sum(model.P[3:6:end]) ≈ -q * 12.0 rtol = 1e-12        # AreaLoad total, N

    # The symbolic factorization is kept: the next solve refactors numerically.
    log = Asap.AnalysisLog()
    Asap.with_analysis_log(() -> solve!(model), log)
    @test [e.kind for e in log.events] == [:refactor]
    @test model._factor === factor
    @test norm(model.u - fresh.u) <= 1e-10 * norm(fresh.u)
end
