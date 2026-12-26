#=
Global equilibrium check (Register A-11)
========================================

`check_equilibrium` sums the applied loads from their definitions and the reactions
(supports and grounded springs), forces and moments about the origin. These tests show
it passes on correct models of every load type, and fails on load-assembly defects
planted by a test-only fixture (the load column is altered on the solve DOFs before the
solve, src untouched), including a defect with zero net force and a nonzero net moment.
Only the explicit form exists (0067 U-a: the model-state form is deleted).
=#

using Test
using Asap
using LinearAlgebra, SparseArrays

_norm(t) = norm(collect(t))

# A load type with no resultant definition (the check must refuse it).
struct _NoResultantLoad <: Asap.AbstractLoad
    id::Symbol
end

@testset "Equilibrium check (A-11)" begin
    # Section in SI: A, E, G, Iz, Iy, J, ρ.
    sec = Section(; A = 1.0e-2, E = 200e9, G = 80e9, Iz = 1.0e-4, Iy = 2.0e-4, J = 1.0e-5, ρ = 7850.0)

    # An inclined, three-dimensional frame placed at `o`. Every element load type, and
    # every release type.
    function frame_model(; loads_of = default_loads, o = (12.0, -7.0, 3.0))
        p(x, y, z) = [o[1] + x, o[2] + y, o[3] + z]
        n1 = Node(p(0.0, 0.0, 0.0), :fixed)
        n2 = Node(p(0.0, 0.0, 4.0), :free)
        n3 = Node(p(5.0, 1.0, 4.5), :free)
        n4 = Node(p(5.0, 1.0, 0.0), :fixed)
        n5 = Node(p(5.0, 6.0, 4.5), :free)
        n6 = Node(p(5.0, 6.0, 0.0), :fixed)
        nodes = [n1, n2, n3, n4, n5, n6]
        els = Element[Element(n1, n2, sec), Element(n2, n3, sec; release = :fixedfree),
                      Element(n3, n4, sec), Element(n3, n5, sec; release = :freefixed),
                      Element(n5, n6, sec), Element(n2, n5, sec; release = :freefree)]
        return Model(nodes, els, loads_of(nodes, els)), nodes, els
    end
    default_loads(n, e) = Asap.AbstractLoad[
        NodeForce(n[2], [3.0e3, -1.0e3, -2.0e3]),
        NodeMoment(n[3], [1.5e3, -2.0e3, 0.5e3]),
        NodeForce(n[1], [7.0e2, 0.0, -9.0e2]),           # on a support node
        LineLoad(e[2], [0.0, 4.0e2, -2.5e3]),
        PointLoad(e[4], 0.3, [1.0e3, 0.0, -4.0e3]),
        LineLoad(e[1], [0.0, 0.0, -e[1].section.ρ * e[1].section.A * 9.81]),
        LineLoad(e[6], [0.0, 0.0, -e[6].section.ρ * e[6].section.A * 9.81]),
        TributaryLoad(e[5], [0.0, 0.25, 0.7, 1.0], [0.0, 1.2, 0.8, 0.3], 2.0e3, (1.0, 0.5, -0.2)),
    ]

    # Process `model` and check its linear solve under its own loads (test_helpers.jl:
    # `equilibrium`); `defect!` alters the load column before the solve.
    chk(model; kw...) = (process!(model); equilibrium(model; kw...))
    # The position of global DOF `g` among the solve DOFs.
    at(dofs, g) = only(findall(==(g), dofs))
    _err(f) = try f(); nothing catch e; e end
    EQ = r"^AsapAnalysisError \(:equilibrium\)"

    @testset "Correct models pass" begin
        model, _, _ = frame_model()
        r = chk(model)
        @test r.rtol == 1e-8
        @test norm(collect(r.force_residual)) <= 1e-8 * r.force_scale
        @test norm(collect(r.moment_residual)) <= 1e-8 * r.moment_scale
        # The sums are not trivially zero: the gross force is of the size of the loads.
        @test r.force_scale > 2.0e4

        # Shell model: pressure on an inclined, offset triangulated plate (AreaLoad to nodes)
        corners = [[2.0, 1.0, 0.5], [6.0, 1.0, 1.5], [6.0, 4.0, 1.5], [2.0, 4.0, 0.5]]
        grid = [Node(corners[1] .+ (i / 4) .* (corners[2] .- corners[1]) .+
                     (j / 3) .* (corners[4] .- corners[1]),
                     (i == 0 || i == 4) ? :fixed : :free) for i in 0:4, j in 0:3]
        shells = ShellTri3[]
        for i in 1:4, j in 1:3
            a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
            push!(shells, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        end
        sm = Model(vec(grid), shells,
            Asap.AbstractLoad[AreaLoad(shells, [1.0e3, -2.0e3, -5.0e3]),
                              NodeForce(grid[3, 2], [0.0, 0.0, -1.0e4])])
        @test (chk(sm); true)
    end

    @testset "Moments about the model, not the global origin" begin
        # Survey coordinates: the same frame 1e6 m from the origin. It passes when correct,
        # and a dropped 1 kN·m NodeMoment still fails (about the origin it would be lost in
        # a moment scale of ~1e6 m × the loads).
        far = (1.0e6, 1.0e6, 0.0)
        model, _, _ = frame_model(o = far)
        r = chk(model)
        @test all(abs.(r.about .- (far[1] + 2.5, far[2] + 3.0, 2.25)) .< 1e-6)
        drop = n -> Asap.AbstractLoad[NodeForce(n[2], [3.0e3, -1.0e3, -2.0e3]),
                                      NodeMoment(n[3], [0.0, 1.0e3, 0.0])]
        model, nodes, _ = frame_model(o = far, loads_of = (n, e) -> drop(n))
        @test (chk(model); true)
        model, nodes, _ = frame_model(o = far, loads_of = (n, e) -> drop(n))
        @test_throws EQ chk(model; defect! = (F, d) -> (F[at(d, nodes[3].globalID[5])] -= 1.0e3))
    end

    @testset "Grounded springs are support reactions" begin
        # A cantilever held at its tip by springs only (translational and rotational).
        n1 = Node([1.0, 2.0, 0.0], :fixed)
        n2 = Node([5.0, 2.0, 0.0], :free)
        model = Model([n1, n2], Element[Element(n1, n2, sec)],
                      Asap.AbstractLoad[NodeForce(n2, [1.0e3, -2.0e3, -3.0e4]),
                                        NodeMoment(n2, [0.0, 0.0, 4.0e3])])
        add_springs!(model, Spring(n2; kx = 1.0e6, ky = 2.0e6, kz = 5.0e5, krx = 1.0e5, kry = 1.0e5, krz = 1.0e5))
        process!(model)
        f = factor_stiffness(model)
        basis = [AbstractLoad[model.loads...]]
        U = solve(f, load_matrix(model, f, basis))
        @test (check_equilibrium(model, f, U, basis); true)
        # The springs carry a real part of the load: without them the sums do not balance.
        # Injected past the edit log (the log would refuse the read first, 0060): this
        # mutant tests the check's arithmetic.
        empty!(parent(model.springs))
        @test_throws EQ check_equilibrium(model, f, U, basis)
    end

    @testset "Planted load-assembly defects fail" begin
        # A doubled nodal force at a free DOF (the 3 kN of the NodeForce at n2, x)
        model, nodes, _ = frame_model()
        @test_throws EQ chk(model; defect! = (F, d) -> (F[at(d, nodes[2].globalID[1])] += 3.0e3))

        # A member load whose fixed-end forces were assembled at half size: F = p − pf,
        # and load_vector of that load alone is −pf
        model, _, els = frame_model()
        @test_throws EQ chk(model; defect! = (F, d) ->
            (F .-= 0.5 .* load_vector(model; loads = model.loads[4:4])[d]))

        # A small defect: one component of one load off by 0.1 % (the −2 kN at n2, z)
        model, nodes, _ = frame_model()
        @test_throws EQ chk(model; defect! = (F, d) -> (F[at(d, nodes[2].globalID[3])] += 0.001 * -2.0e3))

        # The same models pass when no defect is planted
        model, _, _ = frame_model()
        @test (chk(model; defect! = (F, d) -> nothing); true)
    end

    @testset "Planted defects: shell-only Model" begin
        # shell-only Model (Pf zero): one node's lump of an AreaLoad halved.
        grid = [Node([i, j, 0.0], (i == 0 || i == 3) ? :fixed : :free) for i in 0.0:1.0:3.0, j in 0.0:1.0:2.0]
        shells = ShellTri3[]
        for i in 1:3, j in 1:2
            a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)), ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        end
        mk() = Model(vec(grid), shells, Asap.AbstractLoad[AreaLoad(shells, 4.0e3)])
        @test (chk(mk()); true)
        @test_throws EQ chk(mk(); defect! = (F, d) -> (F[at(d, grid[2, 2].globalID[3])] *= 0.5))
    end

    @testset "Moments are checked: zero net force, nonzero net moment" begin
        # A NodeMoment dropped from the assembly: the forces still balance.
        model, nodes, _ = frame_model()
        err = _err(() -> chk(model; defect! = (F, d) ->
            (F[[at(d, g) for g in nodes[3].globalID[4:6]]] .-= [1.5e3, -2.0e3, 0.5e3])))
        @test err isa AsapAnalysisError && err.kind === :equilibrium
        @test norm(collect(err.data.force_residual)) <= 1e-8 * err.data.force_scale
        @test norm(collect(err.data.moment_residual)) > 1e-3 * err.data.moment_scale

        # A force couple: two equal and opposite forces, one assembled at the wrong node.
        # Net force is zero either way; only the moment changes.
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([3.0, 0.0, 0.0], :free)
        n3 = Node([3.0, 2.0, 0.0], :free)
        n4 = Node([0.0, 2.0, 0.0], :fixed)
        els = Element[Element(n1, n2, sec), Element(n2, n3, sec), Element(n3, n4, sec)]
        couple() = Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, 5.0e3]),
                                     NodeForce(n3, [0.0, 0.0, -5.0e3])]
        @test (chk(Model([n1, n2, n3, n4], els, couple())); true)
        bad = Model([n1, n2, n3, n4], els, couple())
        err = _err(() -> chk(bad; defect! = (F, d) -> begin
            F[at(d, n2.globalID[3])] -= 5.0e3        # the +5 kN at n2 ...
            F[at(d, n3.globalID[3])] += 5.0e3        # ... assembled at n3 instead
        end))
        @test err isa AsapAnalysisError && err.kind === :equilibrium
        @test norm(collect(err.data.force_residual)) <= 1e-8 * err.data.force_scale
        # The moment residual is the misplaced couple: 5 kN × 2 m about the global x axis.
        @test isapprox(abs(err.data.moment_residual[1]), 1.0e4; rtol = 1e-6)
    end

    @testset "Refused inputs throw, never skipped" begin
        # A load type without a resultant definition
        model, _, _ = frame_model()
        process!(model)
        f = factor_stiffness(model)
        basis = [AbstractLoad[model.loads...]]
        U = solve(f, load_matrix(model, f, basis))
        @test_throws ArgumentError check_equilibrium(model, f, U,
                                                     [AbstractLoad[model.loads..., _NoResultantLoad(:mystery)]])

        # Axial offsets: refused by the constructor and, since 0060, by the assignment
        # (it used to be accepted on the field and refused here). Transverse offsets are
        # checked on the offset line (A-41(d), proposal 0051):
        # test/loads/test_eccentric_element_loads.jl.
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([4.0, 0.0, 0.0], :fixed)
        el = Element(n1, n2, sec; eccentricity = (0.0, 0.0, 0.0, 0.3))
        model = Model([n1, n2], Element[el], Asap.AbstractLoad[LineLoad(el, [0.0, 0.0, -1.0e3])])
        @test (chk(model); true)
        @test_throws ArgumentError (el.eccentricity = (0.2, 0.0, 0.0, 0.3))
        @test el.eccentricity === (0.0, 0.0, 0.0, 0.3)
    end

    @testset "A load at a support DOF: reaction −(P + Q), an independent statics oracle" begin
        # Replaces the model form's planted "support load with the wrong sign" (0067 U-a: F
        # holds the solve DOFs only, so it cannot be planted there). A cantilever loaded at
        # its tip (P) and at its fixed node (Q): the support's z reaction is −(P + Q), from
        # statics alone, and the recovery map's reaction (the kernel the check shares) must
        # equal it; with the support load's sign wrong it would read −(P − Q).
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([4.0, 0.0, 0.0], :free)
        P, Q = -3.0e3, -7.0e2                                          # N, z
        model = Model([n1, n2], Element[Element(n1, n2, sec)],
                      Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, P]), NodeForce(n1, [0.0, 0.0, Q])])
        process!(model)
        f = factor_stiffness(model)
        basis = [AbstractLoad[model.loads...]]
        U = solve(f, load_matrix(model, f, basis))
        rows = [RecoveryRow(:reaction, 1, 3, 0.0), RecoveryRow(:reaction, 1, 5, 0.0)]
        D = demands!(zeros(2, 1), recovery_map(model, f, rows, basis), f, U)
        @test D[1, 1] ≈ -(P + Q) rtol = 1e-12
        @test D[2, 1] ≈ P * 4.0 rtol = 1e-12                            # My = −(x × F)_y = x·F_z
        @test (check_equilibrium(model, f, U, basis); true)
    end

    @testset "the state solve_buckling! and solve_pdelta! write is in equilibrium" begin
        # A sway portal under heavy gravity and a lateral load, a load on a support node too.
        function portal()
            a = Node([0.0, 0.0, 0.0], :fixed); b = Node([0.0, 0.0, 4.0], :free)
            c = Node([5.0, 0.0, 4.0], :free); d = Node([5.0, 0.0, 0.0], :fixed)
            m = Model([a, b, c, d], Element[Element(a, b, sec), Element(b, c, sec), Element(c, d, sec)],
                      Asap.AbstractLoad[NodeForce(b, [2.0e4, 0.0, -8.0e5]), NodeForce(c, [0.0, 0.0, -8.0e5]),
                                        NodeForce(a, [1.0e3, 0.0, -2.0e3])])
            process!(m)
            return m
        end
        # Σ forces and Σ moments of reactions and loads (all NodeForces), about the node
        # positions (+ u when `deformed`), and the gross force scale.
        function balance(m; deformed)
            F = zeros(3); M = zeros(3); W = 0.0
            for n in m.nodes
                g = n.globalID
                x = collect(n.position) .+ (deformed ? m.u[g[1:3]] : zeros(3))
                fn = m.reactions[g[1:3]]; W += norm(fn)
                for l in m.loads
                    l.node === n && (fn = fn .+ l.value; W += norm(l.value))
                end
                F .+= fn; M .+= cross(x, fn) .+ m.reactions[g[4:6]]
            end
            return F, M, W
        end
        # solve_buckling!: the first-order state, equal to the explicit solve, in equilibrium
        m = portal()
        solve_buckling!(m)
        f = factor_stiffness(m); basis = [AbstractLoad[m.loads...]]
        U = solve(f, load_matrix(m, f, basis))
        @test m.u[solve_dofs(f)] ≈ U[:, 1] rtol = 1e-12
        F, M, W = balance(m; deformed = false)
        @test norm(F) <= 1e-12 * W && norm(M) <= 1e-12 * W * 5.0
        @test (check_equilibrium(m, f, U, basis); true)
        # solve_pdelta!: forces balance exactly; moments balance about the deformed positions
        # to second order in the sway (the linearised P-Δ), not about the undeformed ones,
        # where the residual is the P·Δ moment (≈ 7 kN·m here)
        m = portal()
        solve_pdelta!(m)
        F, M0, W = balance(m; deformed = false)
        _, Md, _ = balance(m; deformed = true)
        @test norm(F) <= 1e-12 * W
        @test norm(M0) > 1e3                                             # the P·Δ moment is real
        @test norm(Md) <= 1e-2 * norm(M0)
    end

    @testset "Rigid links: internal, self-equilibrated" begin
        # Master free (it sits on a column): the link forces are internal and balance.
        a = Node([0.0, 0.0, 0.0], :free)
        b = Node([0.0, 0.0, 0.5], :free)
        c = Node([4.0, 0.0, 0.5], :fixed)
        base = Node([0.0, 0.0, -3.0], :fixed)
        els = Element[Element(b, c, sec), Element(base, a, sec)]
        model = Model([a, b, c, base], els,
            Asap.AbstractLoad[NodeForce(b, [1.0e3, 2.0e3, -5.0e3]), LineLoad(els[1], [0.0, 0.0, -1.0e3])])
        push!(model.links, RigidLink(a, b))
        @test (chk(model); true)

        # Master a support: the reactions include the force the link carries into the
        # supported master, (Gᵀ(S·x − F)) at the fixed DOFs. Found by this check
        # (Register A-11, broken until then); fixed by A-40.
        a = Node([0.0, 0.0, 0.0], :fixed)
        b = Node([0.0, 0.0, 0.5], :free)
        c = Node([4.0, 0.0, 0.5], :fixed)
        els = Element[Element(b, c, sec)]
        model = Model([a, b, c], els,
            Asap.AbstractLoad[NodeForce(b, [1.0e3, 2.0e3, -5.0e3]), LineLoad(els[1], [0.0, 0.0, -1.0e3])])
        push!(model.links, RigidLink(a, b))
        @test (chk(model); true)
    end

    @testset "the :equilibrium AsapAnalysisError message names the residuals" begin
        model, nodes, _ = frame_model()
        e = _err(() -> chk(model; defect! = (F, d) -> (F[at(d, nodes[2].globalID[1])] += 3.0e3)))
        msg = e === nothing ? "" : sprint(showerror, e)
        @test occursin("AsapAnalysisError (:equilibrium)", msg)
        @test occursin("Force residual", msg) && occursin("moment residual", msg)
    end
end

# Several basis columns (A-11 for the A-8 solve the engine calls): one balance per
# column, nothing read from model.reactions/u/loads.
@testset "Equilibrium check on the pure path (A-11)" begin
    sec = Section(; A = 1.0e-2, E = 200e9, G = 80e9, Iz = 1.0e-4, Iy = 2.0e-4, J = 1.0e-5, ρ = 7850.0)
    """A 3-D portal: every element load type, a load on a support node, a spring."""
    function portal()
        n1 = Node([0.0, 0.0, 0.0], :fixed)
        n2 = Node([0.0, 0.0, 4.0], :free)
        n3 = Node([5.0, 1.0, 4.5], :free)
        n4 = Node([5.0, 1.0, 0.0], :fixed)
        els = Element[Element(n1, n2, sec), Element(n2, n3, sec; release = :fixedfree),
                      Element(n4, n3, sec)]
        loads = Asap.AbstractLoad[NodeForce(n2, [3.0e3, -1.0e3, -2.0e3]),
                                  NodeMoment(n3, [1.5e3, -2.0e3, 0.5e3]),
                                  NodeForce(n1, [7.0e2, 0.0, -9.0e2]),   # on a support
                                  LineLoad(els[2], [0.0, 4.0e2, -2.5e3]),
                                  PointLoad(els[3], 0.3, [1.0e3, 0.0, -4.0e3]),
                                  LineLoad(els[1], [0.0, 0.0, -els[1].section.ρ * els[1].section.A * 9.81]),
                                  TributaryLoad(els[2], [0.0, 0.4, 1.0], [0.0, 1.2, 0.3],
                                                2.0e3, (1.0, 0.5, -0.2))]
        m = Model([n1, n2, n3, n4], els, loads)
        add_springs!(m, [Spring(n3; kx = 4e6, ky = 3e6, kz = 5e6, krx = 1e5, kry = 2e5, krz = 3e5)])
        process!(m)
        return m
    end
    _err(f) = try f(); nothing catch e; e end

    m = portal()
    basis = [m.loads, m.loads[1:3], m.loads[4:end]]    # node loads; member loads apart
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    res = check_equilibrium(m, f, U, basis)
    @test length(res) == 3
    @test all(_norm(r.force_residual) <= 1e-8 * r.force_scale for r in res)

    # Wrong displacements (one column 0.1 % off): that column fails, named.
    Ub = copy(U); Ub[:, 2] .*= 1.001
    e = _err(() -> check_equilibrium(m, f, Ub, basis))
    @test e isa AsapAnalysisError && e.kind === :equilibrium && e.data.column == 2
    @test occursin("basis column 2", sprint(showerror, e))

    # Displacements of another basis (a member load missing from column 3's solve).
    Uc = solve(f, load_matrix(m, f, [m.loads, m.loads[1:3], m.loads[4:end-1]]))
    e = _err(() -> check_equilibrium(m, f, Uc, basis))
    @test e isa AsapAnalysisError && e.data.column == 3

    # A load at a support only: no displacement, so only F at the support balances it.
    Ud = solve(f, load_matrix(m, f, [m.loads[3:3]]))
    @test maximum(abs, Ud) <= 1e-12 * maximum(abs, U)
    @test only(check_equilibrium(m, f, Ud, [m.loads[3:3]])).rtol == 1e-8

    @testset "rigid links: reactions through Gᵀ (supported master)" begin
        base = Node([0.0, 0.0, 0.0], :fixed)
        W = Node([0.5, 0.0, 0.0], :free)
        T = Node([0.5, 0.0, 3.0], :free)
        lm = Model([base, W, T], [Element(W, T, sec)],
                        Asap.AbstractLoad[NodeForce(T, [1000.0, 0.0, -1000.0])])
        push!(lm.links, RigidLink(base, W))
        process!(lm)
        lf = factor_stiffness(lm)
        @test lf._G !== nothing
        b = [lm.loads]
        @test only(check_equilibrium(lm, lf, solve(lf, load_matrix(lm, lf, b)), b)).rtol == 1e-8
    end

    @testset "refusals" begin
        @test_throws DimensionMismatch check_equilibrium(m, f, U[:, 1:2], basis)
        fg = factor_stiffness(m; geometric_stiffness = spzeros(m.nDOFs, m.nDOFs))
        @test_throws ArgumentError check_equilibrium(m, fg, U, basis)
        other = portal()
        @test_throws ArgumentError check_equilibrium(other, f, U, basis)   # another model
    end
end
