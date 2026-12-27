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
                             NodeForce(n[1], [0.0, 0.0, -5e2]),                            # on a support
                             LineLoad(els[2], [0.0, 1.5e3, 0.0])]                          # N/m, lateral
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
        @test p == m._P .- m._Pf                       # consistency with the stored assembly (not an oracle)
        # a UDL w on a member of length L, the independent oracle: −pf holds wL/2 at each end (N)
        # and the fixed-end moments ±wL²/12 (N·m) at the rotations about y. Sign by virtual work:
        # a rotation +θy at the left end moves the member by −θ·x(1 − x/L)² in z, which the load
        # w_z = −2e3 N/m does work +2e3·L²/12 on, so θy gets +wL²/12 at node 2 and −wL²/12 at node 3.
        ll = load_vector(m; loads = m.loads[2:2])
        n2, n3 = m.nodes[2], m.nodes[3]
        @test ll[n2.globalID[3]] ≈ -2e3 * 5.0 / 2 rtol = 1e-14
        @test ll[n3.globalID[3]] ≈ -2e3 * 5.0 / 2 rtol = 1e-14
        @test ll[n2.globalID[1]] == 0.0 && ll[n2.globalID[2]] == 0.0
        @test ll[n2.globalID[5]] ≈ 2e3 * 5.0^2 / 12 rtol = 1e-14
        @test ll[n3.globalID[5]] ≈ -2e3 * 5.0^2 / 12 rtol = 1e-14
        @test maximum(abs, ll[[n2.globalID[4], n2.globalID[6], n3.globalID[4], n3.globalID[6]]]) <= 1e-14 * 2e3 * 5.0^2 / 12
        # the lateral UDL w_y = 1.5e3 N/m reaches the kernel's other bending plane: a rotation +θz
        # at the left end moves the member by +θ·x(1 − x/L)² in y, so θz gets +w_y L²/12 at node 2
        # and −w_y L²/12 at node 3, and each end +w_y L/2 in y
        ly = load_vector(m; loads = m.loads[4:4])
        @test ly[n2.globalID[6]] ≈ 1.5e3 * 5.0^2 / 12 rtol = 1e-14
        @test ly[n3.globalID[6]] ≈ -1.5e3 * 5.0^2 / 12 rtol = 1e-14
        @test ly[[n2.globalID[2], n3.globalID[2]]] ≈ fill(1.5e3 * 5.0 / 2, 2) rtol = 1e-14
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
