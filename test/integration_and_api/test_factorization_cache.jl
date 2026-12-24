using Asap
using Asap: solve!   # internal (0067: not exported)
using Test
using Unitful

# The `_factorization_stale` flag became the stiffness generation in A-8 piece 1a
# (docs/solve_plan.md §2.3): "stale" is now a factor generation behind the model's.
@testset "Factorization cache invalidation" begin
    # A values-only stiffness mutation must leave the factor stale and refactor it
    # before the next solve, without rebuilding the sparsity pattern.
    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :xfree)
    section = Section(;
        A = 1.0e-2, E = ustrip(u"Pa", 100.0u"GPa"), G = ustrip(u"Pa", 40.0u"GPa"),
        Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
    )
    element = Element(n1, n2, section)
    model = Model(
        [n1, n2],
        [element],
        [NodeForce(n2, ustrip.(u"N", [1000.0u"N", 0.0u"N", 0.0u"N"]))],
    )

    solve!(model)
    assert_equilibrium(model)
    initial_displacement = model.u[n2.globalID[1]]
    initial_factor = model._factor
    initial_matrix = model.S

    element.section = Section(;
        A = section.A, E = 2 * section.E, G = section.G,
        Iz = section.Iz, Iy = section.Iy, J = section.J, ρ = section.ρ,
        Ay=section.Ay, Az=section.Az,
    )
    update!(model; values_only=true)

    @test model.S === initial_matrix
    @test model._factor === initial_factor
    @test model._factor._generation != model._stiffness_generation  # stale: S written since

    kinds, _ = factor_events(() -> solve!(model), () -> model._factor)
    @test kinds == [:refactor]   # numeric refactor, symbolic analysis reused
    assert_equilibrium(model)

    @test model._factor._generation == model._stiffness_generation
    @test model._factor === initial_factor
    @test model.u[n2.globalID[1]] ≈ initial_displacement / 2
end

@testset "Springs on stored DOFs keep the symbolic factorization" begin
    # Swapping the spring set (empty!, values-only update, add_springs!) on
    # the same DOFs must refactor in place, not from scratch.
    function cantilever(k; E = 100.0u"GPa")
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
        section = Section(;
            A = 1.0e-2, E = ustrip(u"Pa", E), G = ustrip(u"Pa", 40.0u"GPa"),
            Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
        )
        element = Element(n1, n2, section)
        model = Model([n1, n2], [element],
                           [NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))])
        process!(model)
        add_springs!(model, [Spring(n2; kz = ustrip(u"N/m", k))])
        return model, element, n2
    end

    model, element, n2 = cantilever(1.0e6u"N/m")
    solve!(model)
    assert_equilibrium(model)
    factor = model._factor
    matrix = model.S

    s = element.section
    element.section = Section(; A = s.A, E = 2 * s.E, G = s.G, Iz = s.Iz, Iy = s.Iy, J = s.J, ρ = s.ρ, Ay = s.Ay, Az = s.Az)
    stiffer = Spring(n2; kz = 3.0e6)
    empty!(model.springs)
    update!(model; values_only = true)
    add_springs!(model, [stiffer])

    @test model.S === matrix
    @test model._factor === factor
    @test model._factor._generation != model._stiffness_generation  # stale: S written since
    kinds, _ = factor_events(() -> solve!(model), () -> model._factor)
    @test kinds == [:refactor]   # numeric refactor, symbolic analysis reused
    assert_equilibrium(model)
    @test model._factor === factor

    fresh, _, _ = cantilever(3.0e6u"N/m"; E = 200.0u"GPa")
    solve!(fresh)
    assert_equilibrium(fresh)
    @test model.u ≈ fresh.u rtol = 1e-10
end

@testset "A moved node keeps the symbolic factorization" begin
    # Cantilever along x, tip load downward. Doubling the length scales the
    # tip deflection by 8, and the sparsity pattern does not change.
    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
    section = Section(;
        A = 1.0e-2, E = ustrip(u"Pa", 100.0u"GPa"), G = ustrip(u"Pa", 40.0u"GPa"),
        Iz = 1.0e-4, Iy = 1.0e-4, J = 1.0e-5, ρ = 7850.0,
    )
    element = Element(n1, n2, section)
    model = Model([n1, n2], [element],
                       [NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))])
    solve!(model)
    assert_equilibrium(model)
    short = model.u[n2.globalID[3]]
    factor = model._factor
    matrix = model.S

    n2.position = (4.0, n2.position[2], n2.position[3])  # m
    update!(model; geometry = true)

    @test model.S === matrix
    @test model._factor === factor
    @test model._factor._generation != model._stiffness_generation  # stale: S written since
    kinds, _ = factor_events(() -> solve!(model), () -> model._factor)
    @test kinds == [:refactor]   # numeric refactor, symbolic analysis reused
    assert_equilibrium(model)
    @test model._factor === factor
    @test abs(model.u[n2.globalID[3]]) > abs(short) * 2

    n1b = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2b = Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :free)
    fresh = Model([n1b, n2b], [Element(n1b, n2b, section)],
                       [NodeForce(n2b, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))])
    solve!(fresh)
    assert_equilibrium(fresh)
    @test model.u ≈ fresh.u rtol = 1e-8
end
