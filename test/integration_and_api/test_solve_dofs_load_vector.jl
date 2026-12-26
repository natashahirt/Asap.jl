# 0067 P10: the factor's DOF order (solve_dofs) and the full load vector (load_vector),
# the public shapes behind load_matrix and solve. Oracle: load_matrix's columns.
using Asap, Test, LinearAlgebra

@testset "solve_dofs and load_vector (0067 P10)" begin
    sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0)   # SI
    function frame(; link = false)
        n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, 3.0], :free),
             Node([5.0, 0.0, 3.0], :free), Node([5.0, 0.0, 0.0], :fixed)]                # m
        els = Element[Element(n[1], n[2], sec), Element(n[2], n[3], sec), Element(n[3], n[4], sec)]
        loads = AbstractLoad[NodeForce(n[2], [4e3, 0.0, -1e3]),                            # N
                             LineLoad(els[2], [0.0, 0.0, -2e3]),                           # N/m: pf ≠ 0
                             NodeForce(n[1], [0.0, 0.0, -5e2])]                            # on a support
        fm = Model(n, els, loads)
        if link
            t = Node([5.0, 0.0, 3.5], :free); push!(fm.nodes, t)
            push!(fm.links, RigidLink(n[3], t))
            push!(fm.loads, NodeForce(t, [1e3, 0.0, 0.0]))
        end
        process!(fm)
        return fm
    end
    for link in (false, true)
        m = frame(; link)
        f = factor_stiffness(m)
        d = solve_dofs(f)
        F = load_matrix(m, f, [m.loads, m.loads[2:2]])
        @test length(d) == size(F, 1) == size(solve(f, F), 1)
        @test issubset(d, m._freeDOFs) && allunique(d)
        p = load_vector(m)
        @test length(p) == m.nDOFs
        @test p == m._P .- m._Pf                       # the production assembly, independent of the kernels
        # a UDL w on a member of length L: −pf holds wL/2 at each end (N), its own oracle
        ll = load_vector(m; loads = m.loads[2:2])
        n2, n3 = m.nodes[2], m.nodes[3]
        @test ll[n2.globalID[3]] ≈ -2e3 * 5.0 / 2 rtol = 1e-14
        @test ll[n3.globalID[3]] ≈ -2e3 * 5.0 / 2 rtol = 1e-14
        @test ll[n2.globalID[1]] == 0.0 && ll[n2.globalID[2]] == 0.0
        if !link                                       # F = (p − pf)[dofs]
            @test F[:, 1] == p[d]
            @test F[:, 2] == load_vector(m; loads = m.loads[2:2])[d]
            @test count(!iszero, load_vector(m; loads = m.loads[2:2])) > 0   # member load: −pf
            @test p[m.nodes[1].globalID[3]] == -5e2  # a support DOF keeps its load
        else                                           # Gᵀ(p − pf), through the link
            @test F[:, 1] ≈ (f._G' * p)[d] rtol = 1e-14
        end
        d[1] = -1                                      # a copy
        @test solve_dofs(f)[1] != -1
    end
    # refusals
    m = frame()
    @test_throws r"never processed" load_vector(Model(frame().nodes[1:2], Element[], AbstractLoad[]))
    other = frame()
    @test_throws ArgumentError load_vector(m; loads = other.loads)                 # a load not of m
    f = factor_stiffness(m)
    m.loads[1].value = [5e3, 0.0, -1e3]                                              # pending edit
    @test_throws r"edited after its last update!" load_vector(m)
    update!(m; loads_only = true)
    @test load_vector(m)[m.nodes[2].globalID[1]] == 5e3
    m.frame_elements[2].section = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 2e-4, Iy = 2e-4, J = 1e-5, ρ = 7850.0)
    update!(m; values_only = true)
    @test_throws ArgumentError solve_dofs(f)                                         # stale factor
end
