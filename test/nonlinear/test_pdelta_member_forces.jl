#=
A-469: second-order member forces use the matrix solved
=======================================================

On a state solved with a geometric stiffness, member end forces are `R·((K + K_G,e)·u_e + Q)`,
and the moments between the ends add the P-δ moment of the free body `[0, x]` about its
deformed section, `N·(v(x) − v(0))` (user decisions 16 Dec 2026: `K_G,e` from the axial
force of the state, `N(u)`; the P-δ term along the member). Before A-469 the forces were
`R·(K·u_e + Q)`: they did not balance the nodal loads and understated the moments.

1. Nodal equilibrium (3D, two storeys, a released beam, an eccentric column, a member
   load): after `solve_pdelta!` the end forces of the members meeting at each free node
   sum to its applied load, and at each support to load + reaction, to the P-Δ residual
   (load P − Pf(N), the member load's fixed-end forces at the state's N, 0062 §3).
   The first-order end forces miss by the P-Δ shears.
2. Closed form. A fixed-base cantilever of height L, axial compression P and lateral tip
   load H (AISC 360-22 Commentary C2, Fig. C-C2.3, benchmark Case 2, `aisc-360-22`
   PDF p. 405: W14×48, L = 28 ft, H = 1 kip, E = 29,000 ksi). Bernoulli–Euler, no
   axial shortening; z from the base, v the sway, k² = P/EI. The internal moment is
   M(z) = H(L − z) + P(Δ − v(z)) = EI·v″ (the tip forces about the deformed section),
   so v″ + k²v = (H(L − z) + PΔ)/EI with v(0) = v′(0) = 0 and v(L) = Δ, giving
   (Timoshenko & Gere, Theory of Elastic Stability, §1.11, the same derivation)
       M(z) = H·sin(k(L − z)) / (k·cos kL),   M(0) = H·tan(kL)/k,
       Δ = H·(tan kL − kL)/(P·k).
   The element's base end moment equals M(0) at every number of elements per member,
   one included (the exact element, proposal 0062 §2.1; before 0062 the cubic K_G
   converged to it as h⁴). The station moments equal M(z) at every number of elements,
   one included (the exact in-span field, 0062 §2.7, piece 3). With the real area A = 14.1 in² (W14×48) they are
   within the Commentary's 3 % of its bracketed (no-shear-deformation) M_base.
3. Recovery: `ElementInternalForces` equals the stored end forces at both ends, to
   round-off. Member force rows are refused on every factor with a geometric stiffness
   (0062 Q5); displacement rows take any.
4. Linear states and factors are unchanged (the first-order kernel, bitwise).
=#

using Test
using Asap
using Asap: ElementInternalForces, geometric_stiffness   # internal (0067: not exported)
using LinearAlgebra
using SparseArrays: sparse, spzeros, nnz, nonzeros, rowvals

"""Σ over frame elements of their global end forces `Rᵀ·forces` scattered to the DOFs."""
function _a469_gather(model)
    g = zeros(model.nDOFs)
    for el in model.frame_elements
        g[el.globalID] .+= transpose(el.R) * el.forces
    end
    return g
end

"""Two-storey 3D frame: a released beam (`:freefixed`), an eccentric column, a member load
and loads in X, Y and Z."""
function _a469_frame()
    sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 6e-5, J = 1e-5, ρ = 7850.0)        # SI: m², Pa, Pa, m⁴, m⁴, m⁴
    n = [Node([0.0, 0.0, 0.0], :fixed), Node([6.0, 0.0, 0.0], :fixed),
         Node([0.0, 0.0, 3.5], :free), Node([6.0, 0.0, 3.5], :free),
         Node([0.0, 0.0, 7.0], :free), Node([6.0, 0.0, 7.0], :free),
         Node([6.0, 5.0, 0.0], :fixed), Node([6.0, 5.0, 3.5], :free)]   # m
    els = Element[Element(n[1], n[3], sec), Element(n[2], n[4], sec), Element(n[3], n[4], sec),
                  Element(n[3], n[5], sec), Element(n[4], n[6], sec; eccentricity = (0.0, 0.0, 0.15, -0.1)),
                  Element(n[5], n[6], sec), Element(n[7], n[8], sec),
                  Element(n[4], n[8], sec; release = :freefixed)]
    loads = Asap.AbstractLoad[NodeForce(n[3], [10e3, 1e3, -300e3]), NodeForce(n[4], [0.0, 2e3, -300e3]),
                              NodeForce(n[5], [5e3, -2e3, -200e3]), NodeForce(n[6], [5e3, 0.0, -200e3]),
                              NodeForce(n[8], [0.0, 3e3, -250e3]),
                              LineLoad(els[3], [0.0, 0.0, -10e3])]                        # N, N/m
    return Model(n, els, loads), els
end

"""End forces of `el` (local, at the nodes) read from its station kernel at x = 0 and
x = L: the sign map of `_internal_forces_Ku!` (P = −f₁, Vy = f₂, Vz = f₃, T = −f₄,
Mz = −f₆, My = f₅ at the start; P = f₇, Vy = −f₈, Vz = −f₉, T = f₁₀, Mz = f₁₂, My = −f₁₁
at the end)."""
function _a469_ends_from_stations(F)
    return [-F.P[1], F.Vy[1], F.Vz[1], -F.T[1], F.My[1], -F.Mz[1],
             F.P[end], -F.Vy[end], -F.Vz[end], F.T[end], -F.My[end], F.Mz[end]]
end

@testset "A-469: second-order member forces" begin
    @testset "1. nodal equilibrium after solve_pdelta! (3D frame)" begin
        m, els = _a469_frame()
        res = solve_pdelta!(m; max_iter = 50, tol = 1e-13)
        g = _a469_gather(m)
        free = m._freeDOFs
        fixed = setdiff(1:m.nDOFs, free)
        scale = maximum(abs, m._P)
        # The P-Δ residual of the state, the accuracy equilibrium can have (P − Pf(N): the
        # member load's fixed-end forces at the state's N are in Q, 0062 §3; dPf the change
        # from the first-order Pf, `_pdelta_load_shift!` without touching the end forces).
        Kg = assemble_geometric_stiffness(m)
        dPf = Asap._pdelta_load_shift!(m, false)
        resid = norm(((m.S + Kg) * m.u)[free] - (load_vector(m) - dPf)[free])
        @test resid <= 1e-12 * norm(m._P)
        # Free nodes: Σ member end forces = applied nodal load.
        @test norm(g[free] - m._P[free]) <= 1e-10 * scale
        # Supports: Σ member end forces = load + reaction (the force the support applies).
        @test norm(g[fixed] - m._P[fixed] - m.reactions[fixed]) <= 1e-10 * scale
        # The first-order end forces miss by the P-Δ shears (the pre-A-469 forces): the kernel
        # `_post_process_elements!` (post_process_elements! on this state now writes the P-Δ
        # forces, critic S1 of A-778).
        Asap._post_process_elements!(m)
        g1 = _a469_gather(m)
        @test norm(g1[free] - m._P[free]) >= 1e-3 * scale
        @test Asap._assemble_geometric_stiffness(m, true) == Kg     # the same K_G it adds from
        @test Asap._pdelta_load_shift!(m, true) == dPf              # and the same Q(N) shift
        @test _a469_gather(m) == g
    end

    @testset "1b. the axial forces, and so the iteration, are unchanged" begin
        m, els = _a469_frame()
        solve_pdelta!(m; max_iter = 50, tol = 1e-13)
        f2 = [copy(el.forces) for el in els]
        Asap.post_process_elements!(m)
        @test all(i -> els[i].forces[1] == f2[i][1] && els[i].forces[7] == f2[i][7], eachindex(els))
    end

    @testset "2. cantilever, AISC 360-22 Fig. C-C2.3 Case 2: closed form and convergence" begin
        inch = 0.0254; kip = 4448.2216152605                     # m, N (exact definitions)
        L = 28 * 12 * inch                                        # 28 ft
        E = 29000 * kip / inch^2                                  # 29,000 ksi
        I = 484 * inch^4                                          # W14×48, Iz (Fig.: P = 0 gives Δ = HL³/3EI = 0.901 in.)
        H = 1.0 * kip
        Mz_exact(P, z) = (k = sqrt(P / (E * I)); H * sin(k * (L - z)) / (k * cos(k * L)))
        Δ_exact(P) = (k = sqrt(P / (E * I)); H * (tan(k * L) - k * L) / (P * k))
        function cantilever(n, P, A)
            sec = Section(; A = A, E = E, G = E / 2.6, Iz = I, Iy = I, J = I, ρ = 7850.0)        # Bernoulli (Ay = Az = Inf)
            nd = [Node([0.0, 0.0, L * i / n], i == 0 ? :fixed : :free) for i in 0:n]
            es = Element[Element(nd[i], nd[i + 1], sec) for i in 1:n]
            m = Model(nd, es, Asap.AbstractLoad[NodeForce(nd[end], [H, 0.0, -P])])
            solve_pdelta!(m; max_iter = 200, tol = 1e-13)
            return m, es, nd
        end
        base_moment(es) = (transpose(es[1].R) * es[1].forces)[5]   # global My on the element at the base
        Arigid = 1e6 * 14.1 * inch^2                              # no axial shortening (closed form)
        for Pk in (100.0, 150.0, 200.0)
            P = Pk * kip
            errs = Float64[]
            for n in (1, 2, 4, 8, 16)
                m, es, nd = cantilever(n, P, Arigid)
                # The element's base end moment equals the reaction at the support (no
                # load there; the reaction is (S + K_G)u − F, A-40), −M(0) in Asap's signs.
                push!(errs, abs(-base_moment(es) - Mz_exact(P, 0.0)) / Mz_exact(P, 0.0))
                @test isapprox(base_moment(es), m.reactions[nd[1].globalID[5]]; rtol = 1e-10)
            end
            @info "A-469 Case 2, P = $Pk kips: relative error of the base end moment, n = 1, 2, 4, 8, 16" errs
            # Exact at every n (0062 §2.1); measured ≤ 5.5e-13 (A = 1e6·A_W14 conditions
            # the solve). Bound ENGINEERING JUDGMENT (the cubic K_G is not exact at n = 1).
            @test all(errs .< 1e-11)
            # Stations: the P-δ moment along the member is M(z) at every n, one element
            # included (the exact in-span field, 0062 §2.7; before 0062 it converged from
            # the cubic field). Bound ENGINEERING JUDGMENT, measured below.
            serr = Float64[]
            for n in (1, 2, 4, 8)
                m, es, nd = cantilever(n, P, Arigid)
                e = 0.0
                for el in es
                    F = ElementInternalForces(el, m; resolution = 9)
                    z0 = el.nodeStart.position[3]
                    # The column's local y is global X (Element axis rule), so the sway
                    # bends the local x–y plane: Mz, with the sign of M(z) (−y fibres,
                    # the windward face, in tension); My is zero.
                    @test maximum(abs, F.My) <= 1e-10 * Mz_exact(P, 0.0)
                    e = max(e, maximum(abs.(F.Mz .- Mz_exact.(P, z0 .+ F.x))) / Mz_exact(P, 0.0))
                end
                push!(serr, e)
            end
            @info "A-469 Case 2, P = $Pk kips: largest station-moment error / M(0), n = 1, 2, 4, 8" serr
            @test all(serr .< 1e-10)
            # The tip sway converges to Δ (the displacement solve, unchanged by A-469).
            m, es, nd = cantilever(16, P, Arigid)
            @test isapprox(m.u[nd[end].globalID[1]], Δ_exact(P); rtol = 1e-6)
        end
        # The Commentary's own check (3 % on moments), real W14×48 area, 8 elements.
        for (Pk, Mb) in ((0.0, 336.0), (100.0, 469.0), (150.0, 598.0), (200.0, 848.0))
            m, es, nd = cantilever(8, Pk * kip, 14.1 * inch^2)
            @test isapprox(-base_moment(es) / (kip * inch), Mb; rtol = 0.03)
        end
    end

    @testset "3. recovery: stations and recovery rows meet the stored end forces" begin
        m, els = _a469_frame()
        solve_pdelta!(m; max_iter = 50, tol = 1e-13)
        for (i, el) in enumerate(els)
            Asap.has_eccentricity(el) && continue                # stations are on the offset line
            F = ElementInternalForces(el, m; resolution = 7)
            s = maximum(abs, el.forces)
            @test norm(_a469_ends_from_stations(F) - el.forces) <= 1e-11 * s
        end
        # Member force rows on any factor with a geometric stiffness are refused (0062 Q5:
        # the one second-order state is solve_pdelta!'s), the model's own assembly included;
        # displacement rows take any.
        Kg = assemble_geometric_stiffness(m)
        basis = [m.loads]
        plain = [i for i in eachindex(els) if !Asap.has_eccentricity(els[i])]
        for G in (Kg, 0.5 * Kg)
            f = factor_stiffness(m; geometric_stiffness = G)
            for q in (:P, :Mz)
                err = try recovery_map(m, f, [RecoveryRow(q, plain[1], 0, 0.5)], basis); nothing catch e; e end
                @test err isa ArgumentError && occursin("Q5", err.msg)
            end
            # :deflection rows too: no member N, so no exact P-Δ in-span field (critic S2).
            for k in (2, 5)
                err = try recovery_map(m, f, [RecoveryRow(:deflection, plain[1], k, 0.5)], basis); nothing catch e; e end
                @test err isa ArgumentError && occursin("Q5", err.msg) && occursin("row 1 (:deflection)", err.msg)
            end
            @test recovery_map(m, f, [RecoveryRow(:u, 3, 1, 0.0)], basis) isa Asap.RecoveryMap
        end
    end

    @testset "3b. a load subset (A-707): second-order with the solved loads, refused otherwise" begin
        m, els = _a469_frame()
        solve_pdelta!(m; tol = 1e-13, max_iter = 100)
        el = els[3]                                       # carries the line load
        solved = Asap.get_elemental_loads(m)[el.elementID]
        @test !isempty(solved)
        F = ElementInternalForces(el, m; resolution = 7)
        G = ElementInternalForces(el, m, reverse(solved); resolution = 7)
        @test G.Mz == F.Mz && G.My == F.My && G.Vy == F.Vy && G.Vz == F.Vz && G.P == F.P
        @test maximum(abs, _a469_ends_from_stations(G) .- el.forces) <= 1e-11 * maximum(abs, el.forces)
        # The first-order kernel misses the stored (second-order) end forces.
        o = Asap._internal_forces!(Asap._forces_out(7), el, m.u[el.globalID], solved,
                                   range(0, el.length, 7), Asap._frame_scratch())
        @test maximum(abs, G.Mz .- o.Mz) > 1e-6 * maximum(abs, o.Mz)
        FD = Asap.ElementForceAndDisplacement(el, m, solved; resolution = 7)
        @test FD.forces.Mz == F.Mz
        # Any other subset is refused, naming the element; so is a load the element lacks.
        err = try ElementInternalForces(el, m, Asap.AbstractLoad[]); nothing catch e; e end
        @test err isa ArgumentError && occursin("element $(el.elementID)", err.msg) &&
              occursin("do not superpose", err.msg)
        @test_throws ArgumentError ElementInternalForces(el, m, vcat(solved, solved))
        @test_throws ArgumentError ElementInternalForces(el, m,
            Asap.AbstractLoad[LineLoad(el, [0.0, 0.0, -10e3])])
        @test_throws ArgumentError Asap.ElementForceAndDisplacement(el, m, Asap.AbstractLoad[])
        # Linear state: a subset is accepted and is the first-order kernel on it.
        m2, els2 = _a469_frame()
        Asap._first_order_state!(m2, "test")
        e2 = els2[3]
        H = ElementInternalForces(e2, m2, Asap.AbstractLoad[]; resolution = 7)
        o2 = Asap._internal_forces!(Asap._forces_out(7), e2, m2.u[e2.globalID], Asap.AbstractLoad[],
                                    range(0, e2.length, 7), Asap._frame_scratch())
        @test H.Mz == o2.Mz && H.My == o2.My && H.Vy == o2.Vy
        @test H.Mz != ElementInternalForces(e2, m2; resolution = 7).Mz   # the line load is left out
    end

    @testset "3d. member displacements and deflection profiles on a P-Δ state are the exact field (A-718)" begin
        # A pinned-pinned column of length L under axial compression P and a uniform lateral
        # load w, one element. Bernoulli–Euler, k² = P/EI: EI·v″ = −(w·x(L − x)/2 + P·v),
        # v(0) = v(L) = 0, so (Timoshenko & Gere, Theory of Elastic Stability, ch. 1,
        # beam-column under a uniform load; the derivation above)
        #     v(L/2) = w(sec(kL/2) − 1)/(P k²) − wL²/(8P).
        L, E, I, w = 6.0, 200e9, 1e-5, 1.0e3                              # m, Pa, m⁴, N/m
        sec = Section(; A = 1.0, E, G = 77e9, Iz = I, Iy = I, J = 1e-5, ρ = 7850.0)
        P = 0.5 * π^2 * E * I / L^2                                       # N: half the Euler load
        k = sqrt(P / (E * I))
        vmid = w * (1 / cos(k * L / 2) - 1) / (P * k^2) - w * L^2 / (8P)
        n = [Node([0.0, 0, 0], [false, false, false, true, true, false]),
             Node([0.0, 0, L], [false, false, true, true, true, true])]
        el = Element(n[1], n[2], sec)
        ll = LineLoad(el, [w, 0.0, 0.0])
        m = Model(n, Element[el], Asap.AbstractLoad[ll, NodeForce(n[2], [0.0, 0.0, -P])])
        solve_pdelta!(m; max_iter = 100, tol = 1e-13)
        D = Asap.ElementDisplacements(el, m; resolution = 3)
        mid(D) = max(abs(D.ulocal[2, 2]), abs(D.ulocal[3, 2]))
        @test mid(D) ≈ vmid rtol = 1e-8
        # The first-order in-span shape on the same (exact) end rotations misses part of the
        # P-δ amplification: 0.89 of v(L/2) here, the value ElementDisplacements gave before A-718.
        o = Asap._deflections!(Asap._deflections_out(3), el, m.u[el.globalID], [ll],
                               range(0, L, 3), Asap._frame_scratch())
        @test max(abs(o.Dy[2]), abs(o.Dz[2])) < 0.95 * vmid
        # (element, model, loads): the solved loads give the same field; ElementForceAndDisplacement too.
        @test Asap.ElementDisplacements(el, m, Asap.AbstractLoad[ll]; resolution = 3).ulocal == D.ulocal
        @test Asap.ElementForceAndDisplacement(el, m, Asap.AbstractLoad[ll]; resolution = 3).displacements.ulocal == D.ulocal
        err = try Asap.ElementDisplacements(el, m, Asap.AbstractLoad[]); nothing catch e; e end
        @test err isa ArgumentError && occursin("do not superpose", err.msg)
        # The deflection profiles too (a vertical member: the transverse magnitude), and only
        # for the state's u and solved loads.
        p = Asap.element_deflection_profiles(m, m.u, m.loads; resolution = 3)[1]
        @test p[2] ≈ vmid rtol = 1e-8
        @test Asap.element_deflection_profile(el, m, copy(m.u), Asap.AbstractLoad[ll]; resolution = 3) == p
        @test Asap.element_max_deflections(m, m.u, m.loads; resolution = 3)[el.elementID] == maximum(abs, p)
        err = try Asap.element_deflection_profiles(m, 0.5 .* m.u, m.loads); nothing catch e; e end
        @test err isa ArgumentError && occursin("A-718", err.msg)
        @test_throws ArgumentError Asap.element_deflection_profile(el, m, m.u, Asap.AbstractLoad[])
        # A linear state: any subset, the first-order kernel, bitwise.
        Asap._first_order_state!(m, "test")
        for loads in (Asap.AbstractLoad[], Asap.AbstractLoad[ll])
            o1 = Asap._deflections!(Asap._deflections_out(3), el, m.u[el.globalID], loads,
                                    range(0, L, 3), Asap._frame_scratch())
            D1 = Asap.ElementDisplacements(el, m, loads; resolution = 3)
            @test D1.ulocal == permutedims(hcat(o1.Dx, o1.Dy, o1.Dz))
        end
        @test Asap.ElementDisplacements(el, m; resolution = 3).ulocal ==
              Asap.ElementDisplacements(el, m, Asap.AbstractLoad[ll]; resolution = 3).ulocal
        o2 = Asap._deflections!(Asap._deflections_out(3), el, 0.5 .* m.u[el.globalID], Asap.AbstractLoad[],
                                range(0, L, 3), Asap._frame_scratch())
        @test Asap.element_deflection_profiles(m, 0.5 .* m.u, Asap.AbstractLoad[]; resolution = 3)[1] ==
              hypot.(o2.Dy, o2.Dz)
    end

    @testset "3e. post-processing a P-Δ u writes the P-Δ results (A-778, critic S1)" begin
        # post_process! (every target), reactions! and post_process_elements! on a
        # solve_pdelta! state post-process it again with its own K_G (_post_process_pdelta!),
        # not first-order: the results solve_pdelta! wrote, bitwise. Before: post_process!
        # threw (A-778), and reactions! / post_process_elements! wrote first-order results
        # under the :pdelta mark (critic S1, 31 Dec 2026).
        m, els = _a469_frame()
        solve_pdelta!(m; tol = 1e-13, max_iter = 100)
        f0 = [copy(el.forces) for el in els]; r0 = copy(m.reactions)
        same() = m._reactions_from === :pdelta && m.reactions == r0 &&
                 all(els[i].forces == f0[i] for i in eachindex(els))
        for t in (:all, :nodes, :elements, :none)
            Asap.post_process!(m; targets = t)
            @test same()
        end
        Asap.reactions!(m)
        @test same()
        Asap.post_process_elements!(m)
        @test same()
        @test_throws ArgumentError assemble_geometric_stiffness(m; state = :first_order)
        # A linear state is post-processed as before (first-order, :linear).
        Asap._first_order_state!(m, "test")
        f1 = [copy(el.forces) for el in els]; r1 = copy(m.reactions)
        Asap.reactions!(m); Asap.post_process_elements!(m); Asap.post_process!(m)
        @test m._reactions_from === :linear && m.reactions == r1 && all(els[i].forces == f1[i] for i in eachindex(els))
        @test r1 != r0
    end

    @testset "3c. one-pass K_G assembly = the entry-by-entry insertion (A-708)" begin
        # The insertion assembly the code used before A-708: the oracle.
        function insertion(n, contributions)
            K = spzeros(n, n)
            for (gid, Ke) in contributions, i in eachindex(gid), j in eachindex(gid)
                K[gid[i], gid[j]] += Ke[i, j]
            end
            return K
        end
        same(A, B) = A == B && A.colptr == B.colptr && rowvals(A) == rowvals(B) &&
                     all(k -> isequal(nonzeros(A)[k], nonzeros(B)[k]), eachindex(nonzeros(A)))
        # Synthetic: all-zero entries (dropped), signed zeros, exact cancellation (kept), repeats.
        gidA, gidB, gidC = [1, 2, 3], [2, 3, 4], [3, 4, 5]
        KA = [0.0 -0.0 1.5; 0.0 2.0 -1.0; 1.5 -1.0 0.0]
        KB = [-2.0 1.0 0.0; 1.0 0.0 -0.0; 0.0 -0.0 0.0]
        KC = [-0.0 0.0 0.0; 0.0 3.0 1e-300; 0.0 1e-300 -0.0]
        contrib = [(gidA, KA), (gidB, KB), (gidC, KC), (gidA, -KA)]
        I, J, V = Asap._kg_contributions(0)
        for (gid, Ke) in contrib; Asap._push_element_Kg!(I, J, V, gid, Ke); end
        @test same(sparse(I, J, V, 5, 5), insertion(5, contrib))
        @test nnz(insertion(5, contrib)) > count(!iszero, nonzeros(insertion(5, contrib)))  # cancellations kept
        # Models: a P-Δ state (released, eccentric, member load), and an unsolved one, whose
        # K_G is refused: it has no solved forces (0060 §2.7a, critic fix 2; this replaces the
        # N = 0 equality and nnz == 0 checks, which assembled K_G from never-solved forces).
        m, els = _a469_frame()
        solve_pdelta!(m; tol = 1e-13, max_iter = 100)
        @test same(assemble_geometric_stiffness(m),
                   insertion(m.nDOFs, [(el.globalID, geometric_stiffness(el)) for el in els]))
        m0, _ = _a469_frame()
        process!(m0)
        @test_throws "solved state" assemble_geometric_stiffness(m0)
    end

    @testset "4. linear states and factors: the first-order kernel" begin
        m, els = _a469_frame()
        Asap._first_order_state!(m, "test")
        for el in els
            ue = m.u[el.globalID]
            @test el.forces == el.R * (el.K * ue .+ el.Q)
            F = ElementInternalForces(el, m; resolution = 5)
            o = Asap._internal_forces!(Asap._forces_out(5), el, ue, Asap.get_elemental_loads(m)[el.elementID],
                                       range(0, el.length, 5), Asap._frame_scratch())
            @test F.Mz == o.Mz && F.My == o.My && F.Vy == o.Vy
        end
        f = factor_stiffness(m)
        rows = [RecoveryRow(:Mz, 3, 0, 0.5)]
        rm = recovery_map(m, f, rows, [m.loads])
        U = solve(f, load_matrix(m, f, [m.loads]))
        D = zeros(1, 1); demands!(D, rm, f, U)
        @test isapprox(D[1, 1], ElementInternalForces(els[3], m; resolution = 3).Mz[2]; rtol = 1e-12)
    end
end
