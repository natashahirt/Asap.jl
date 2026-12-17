using Asap, Test, LinearAlgebra

# A-8 piece 2: the one sampled-force kernel (`_internal_forces!`, with torsion), the one
# member-deflection kernel (`_deflections!`) and the one shell-resultant kernel
# (`_shell_resultants!`). Oracles (docs/solve_plan.md §2.4, §6 T2):
#   - T2-ends: the samples at ξ = 0 and 1 against the end-force kernel
#     `element.forces = R·(K·u_e + Q)` under the sign map
#       start: P = −f₁, Vy = f₂, Vz = f₃, T = −f₄, My = −f₆, Mz = f₅
#       end:   P = f₇,  Vy = −f₈, Vz = −f₉, T = f₁₀, My = f₁₂, Mz = −f₁₁
#     for every release type and every member-load type;
#   - eccentric released members (Q16): the samples are member-end forces
#     f_m = K_l·Te·R·u_e (+ q), with `element.forces = Teᵀ·f_m`, the released member-end
#     moments exactly 0 and the axial end force unchanged; deflection ends are Te·R·u_e;
#     axial offsets throw;
#   - torsion, closed form: a cantilever along +x with a tip torque M₀ about +x has
#     T = +M₀ along the member (f₄ = −M₀ at the support); zero for FreeFixed and FreeFree
#     (local K with G = J = 0, f₄ masked) and zero to rounding for FixedFree;
#   - the kernels read only `u_e`: a `u_e` that is not the model's gives the
#     independent formulas `R·K·u_e` (forces) and `R·u_e` (deflection ends);
#   - a member with one released end, no load: the deflection is the cubic with zero
#     curvature at the released end through the end values (hand solution below);
#   - shells: `bending_moments!` and `ShellInternalForces` are the same kernel.

const _RK_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)   # SI: m², Pa, Pa, m⁴, m⁴, m⁴, kg/m³
const _RK_RELEASES = (:fixedfixed, :freefixed, :fixedfree, :freefree, :joist)
const _RK_LOADS = (:none, :line, :point, :tributary)

"""Two fixed-base columns and an inclined, rolled beam between their tops (release
`rel`, eccentricity `ecc`), with nodal forces and moments at both tops so every end DOF
moves, and one member load of kind `kind` on the beam."""
function _rk_frame(rel, kind; ecc = nothing)
    a = Node([0.0, 0.0, 0.0], :fixed)
    b = Node([0.0, 0.0, 3.0], :free)
    c = Node([4.0, 1.0, 3.5], :free)
    d = Node([4.0, 1.0, 0.0], :fixed)
    beam = Element(b, c, _RK_SEC; release = rel, eccentricity = ecc)
    beam.Ψ = 0.4
    els = Asap.FrameElement[Element(a, b, _RK_SEC), Element(d, c, _RK_SEC), beam]
    loads = Asap.AbstractLoad[NodeForce(b, [2e3, -1e3, -3e3]), NodeForce(c, [-1e3, 2.5e3, 1e3]),
                              NodeMoment(b, [800.0, -500.0, 300.0]), NodeMoment(c, [-400.0, 600.0, 200.0])]
    kind === :line && push!(loads, LineLoad(beam, [300.0, -1200.0, -2000.0]))
    kind === :point && push!(loads, PointLoad(beam, 0.37, [500.0, 1500.0, -2500.0]))
    kind === :tributary && push!(loads, TributaryLoad(beam, [0.0, 0.3, 1.0], [0.5, 1.2, 0.8],
                                                      2000.0, (0.2, 0.3, -1.0)))
    m = Model([a, b, c, d], els, loads)
    solve!(m)
    return m, beam
end

"""The 12 end entries implied by samples at ξ = 0 (index 1) and ξ = 1 (index n), by the
inverse of the sign map above."""
function _rk_ends(F)
    n = length(F.P)
    return [-F.P[1], F.Vy[1], F.Vz[1], -F.T[1], F.Mz[1], -F.My[1],
            F.P[n], -F.Vy[n], -F.Vz[n], F.T[n], -F.Mz[n], F.My[n]]
end

_rk_rel(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))

@testset "Recovery kernels (A-8 piece 2)" begin

    @testset "T2-ends: samples at ξ = 0, 1 equal the end forces ($rel, $kind)" for rel in _RK_RELEASES,
            kind in _RK_LOADS
        m, beam = _rk_frame(rel, kind)
        F = ElementInternalForces(beam, m; resolution = 7)
        @test _rk_rel(_rk_ends(F), beam.forces) < 1e-12
        @test all(==(F.T[1]), F.T)                                  # constant torsion
        if rel in (:freefixed, :freefree)
            @test all(iszero, F.T)                                  # G = J = 0, f₄ masked
        elseif rel === :fixedfree
            # G = J = 0, but f₄ (start, not masked) is R·(Rᵀ K_l R)·u_e, whose torsion row
            # is zero only to rounding; element.forces[4] carries the same residue.
            @test abs(F.T[1]) <= 1e-15 * maximum(abs, beam.forces)
            @test F.T[1] ≈ -beam.forces[4] atol = 1e-15 * maximum(abs, beam.forces)
        else
            @test abs(F.T[1]) > 1.0                                 # the fixture twists the beam
        end
    end

    @testset "Torsion closed form: cantilever with a tip torque" begin
        M0 = 1234.5   # N·m about +x
        a = Node([0.0, 0.0, 0.0], :fixed)
        b = Node([2.5, 0.0, 0.0], :free)
        el = Element(a, b, _RK_SEC)
        m = Model([a, b], Asap.FrameElement[el], Asap.AbstractLoad[NodeMoment(b, [M0, 0.0, 0.0])])
        solve!(m)
        F = ElementInternalForces(el, m; resolution = 5)
        @test F.T ≈ fill(M0, 5) rtol = 1e-12
        @test el.forces[4] ≈ -M0 rtol = 1e-12
        @test F.T[end] ≈ el.forces[10] rtol = 1e-12
        @test m.reactions[4] ≈ -M0 rtol = 1e-12
    end

    @testset "Eccentric released member: member-end forces ($rel, $kind)" for rel in (:freefixed, :fixedfree, :fixedfixed),
            kind in (:none, :line, :point)
        m, beam = _rk_frame(rel, kind; ecc = (0.0, 0.0, 0.2, -0.1))
        F = ElementInternalForces(beam, m; resolution = 7)
        fm = _rk_ends(F)
        Te = Asap.eccentricity_transformation!(zeros(12, 12), beam.eccentricity...)
        @test _rk_rel(transpose(Te) * fm, beam.forces) < 1e-12      # forces = Teᵀ f_m
        @test fm[1] ≈ beam.forces[1] rtol = 1e-13                    # axial unchanged
        # Released member-end moments: at a released start exactly 0 (masked entries); at
        # a released end 0 to rounding (the field evaluated from the start values).
        rel === :freefixed && @test fm[5] == 0.0 && fm[6] == 0.0
        rel === :fixedfree && @test maximum(abs, fm[11:12]) <= 1e-13 * maximum(abs, fm)
        # Elastic part against the plan's primary formula K_l·Te·R·u_e (masked).
        u_e = m.u[beam.globalID]
        ws = Asap._KWorkspace()
        Kl = copy(Asap._frame_local_K!(ws, typeof(beam).parameters[1], beam.length,
                                       Asap._frame_section_props(beam)...))
        f_el = (Kl * Te * beam.R * u_e) .* Asap.etype2DOF[typeof(beam)]
        F0 = ElementInternalForces(beam, m, Asap.AbstractLoad[]; resolution = 7)
        @test _rk_rel(_rk_ends(F0), f_el) < 1e-11
        # Deflection ends are the member ends on the offset line.
        D = ElementDisplacements(beam, m; resolution = 5)
        ul = Te * beam.R * u_e
        @test D.ulocal[:, 1] ≈ ul[1:3] rtol = 1e-12
        @test D.ulocal[:, end] ≈ ul[7:9] rtol = 1e-12
        @test maximum(abs.(ul[1:3] .- (beam.R * u_e)[1:3])) > 1e-6   # the offset matters here
    end

    @testset "Axial offsets throw" begin
        a = Node([0.0, 0.0, 0.0], :fixed)
        b = Node([3.0, 0.0, 0.0], :free)
        @test_throws ArgumentError Element(a, b, _RK_SEC; eccentricity = (0.1, 0.0, 0.0, 0.0))
        el = Element(a, b, _RK_SEC)                    # set on the field after the solve
        m = Model([a, b], Asap.FrameElement[el], Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -1e3])])
        solve!(m)
        el.eccentricity = (0.1, 0.0, 0.0, 0.0)
        @test_throws ArgumentError ElementInternalForces(el, m)
        @test_throws ArgumentError ElementDisplacements(el, m)
        @test_throws ArgumentError Asap.element_deflection_profile(el, m.u, Asap.AbstractLoad[])
    end

    @testset "Kernels read only u_e ($rel)" for rel in _RK_RELEASES
        m, beam = _rk_frame(rel, :line)
        u_e = collect(range(-1e-3, 2e-3, 12)) .* (1:12)   # not the model's displacement
        xs = range(0.0, beam.length, 4)
        ws = Asap._frame_scratch()
        F = Asap._internal_forces!(Asap._forces_out(4), beam, u_e, Asap.AbstractLoad[], xs, ws)
        f = (beam.R * beam.K * u_e) .* Asap.etype2DOF[typeof(beam)]
        @test [-F.P[1], F.Vy[1], F.Vz[1], -F.T[1], F.Mz[1], -F.My[1]] ≈ f[1:6] rtol = 1e-12
        D = Asap._deflections!(Asap._deflections_out(4), beam, u_e, Asap.AbstractLoad[], xs, ws)
        ul = beam.R * u_e
        @test [D.Dx[1], D.Dy[1], D.Dz[1], D.Dx[end], D.Dy[end], D.Dz[end]] ≈ ul[[1, 2, 3, 7, 8, 9]] rtol = 1e-12
    end

    @testset "One released end: zero curvature there ($rel)" for rel in (:freefixed, :fixedfree)
        m, beam = _rk_frame(rel, :none)
        n = 9
        D = ElementDisplacements(beam, m; resolution = n)
        ul = beam.R * m.u[beam.globalID]
        L = beam.length
        # Hand solution for a start release (the end release mirrors it, x → L − x): the
        # cubic v = v₁ + a x + c x³ (v''(0) = 0) with v(L) = v₂, v'(L) = θ₂ gives
        # c = (v₁ + θ₂ L − v₂)/(2L³), a = θ₂ − 3cL².
        function cubic(v1, v2, θ2, x)
            c = (v1 + θ2 * L - v2) / (2L^3)
            return v1 + (θ2 - 3c * L^2) * x + c * x^3
        end
        for (row, iv1, iv2, iθ1, iθ2, sgn) in ((2, 2, 8, 6, 12, 1.0), (3, 3, 9, 5, 11, -1.0))
            xs = range(0.0, L, n)
            expected = rel === :freefixed ?
                [cubic(ul[iv1], ul[iv2], sgn * ul[iθ2], x) for x in xs] :
                [cubic(ul[iv2], ul[iv1], -sgn * ul[iθ1], L - x) for x in xs]
            @test D.ulocal[row, :] ≈ expected rtol = 1e-10
        end
    end

    @testset "Shells: bending_moments! and ShellInternalForces are one kernel" begin
        n = 4
        grid = [Node([i * 0.5, j * 0.5, 0.0], (i == 0 || i == n) ? :fixed : :free) for i in 0:n, j in 0:n]
        shells = ShellTri3[]
        for i in 1:n, j in 1:n
            a, b, c, d = grid[i, j], grid[i+1, j], grid[i+1, j+1], grid[i, j+1]
            push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)))
            push!(shells, ShellTri3((a, c, d), ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)))
        end
        loads = [NodeForce(nd, [200.0, -100.0, -5e3]) for nd in grid if nd.position[1] == 1.0]
        m = Model(vec(grid), shells, loads)
        solve!(m)
        ws = ShellForcesWorkspace()
        M = zeros(3)
        for el in shells
            s = ShellInternalForces(el, m.u, ws)
            bending_moments!(M, el, m.u, ws)
            @test M == [s.Mxx, s.Myy, s.Mxy]
            @test bending_moments(el, m.u) == M
            r = Asap._shell_resultants!(zeros(8), el, 2 .* m.u[el.globalID])   # linear in u_e
            @test r ≈ 2 .* [s.Nxx, s.Nyy, s.Nxy, s.Mxx, s.Myy, s.Mxy, s.Qxz, s.Qyz] rtol = 1e-12
        end
        # The kernel and bending_moments! allocate nothing after warm-up (A-44 piece 4
        # added the MITC3+ bubble recovery to the shear; its buffers live in `ws`).
        alloc_r(out, el, u, ws) = @allocated Asap._shell_resultants!(out, el, u)
        alloc_m(M, el, u, ws) = @allocated bending_moments!(M, el, u, ws)
        out, ue = zeros(8), m.u[shells[3].globalID]
        alloc_r(out, shells[3], ue, ws); alloc_m(M, shells[3], m.u, ws)
        @test alloc_r(out, shells[3], ue, ws) == 0
        @test alloc_m(M, shells[3], m.u, ws) == 0
    end

    @testset "Shells: pure bending of a cantilever strip, |Mxx| = M₀/b" begin
        # Statics: a strip of width b clamped at x = 0 with a total end moment M₀ about
        # global y at x = L carries the bending moment M₀/b per unit width everywhere
        # (free long edges, so Myy = 0). The support restrains ux, uz and θy along x = 0
        # (and every DOF at one corner), so the anticlastic curvature is free and the
        # state is uniform. Each triangle reports moments in its own local axes, so the
        # check is on the principal moments: magnitudes M₀/b and 0 (the sign follows the
        # local axes). The end moment is lumped to the tip nodes by tributary width.
        L, b, nx, ny, M0 = 2.0, 0.5, 8, 2, 300.0
        edge = [false, true, false, true, false, true]   # ux, uz, θy held
        grid = [Node([i * L / nx, j * b / ny, 0.0],
                     i > 0 ? fill(true, 6) : (j == 0 ? fill(false, 6) : copy(edge))) for i in 0:nx, j in 0:ny]
        shells = ShellTri3[]
        for i in 1:nx, j in 1:ny
            a, bb, c, d = grid[i, j], grid[i+1, j], grid[i+1, j+1], grid[i, j+1]
            push!(shells, ShellTri3((a, bb, c), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 0.0)))
            push!(shells, ShellTri3((a, c, d), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 0.0)))
        end
        loads = [NodeMoment(grid[nx+1, j+1], [0.0, M0 / b * (b / ny) * ((j == 0 || j == ny) ? 0.5 : 1.0), 0.0])
                 for j in 0:ny]
        m = Model(vec(grid), shells, loads)
        solve!(m)
        # The ShellTri3 centroid values scatter a few per cent about the uniform state
        # (measured: 0.5-4 %), so the check is on the area-weighted mean of the larger
        # principal magnitude, to 1 % (ENGINEERING JUDGMENT: discretisation, not rounding).
        # A wrong thickness power in the kernel moves it by 1/t = 10×.
        num = 0.0; den = 0.0
        for el in shells
            Mxx, Myy, Mxy = bending_moments(el, m.u)
            R = sqrt(((Mxx - Myy) / 2)^2 + Mxy^2)
            num += el.area * max(abs((Mxx + Myy) / 2 + R), abs((Mxx + Myy) / 2 - R))
            den += el.area
        end
        @test num / den ≈ M0 / b rtol = 0.01
    end

    # Audit analysis P-2: the line and point accumulators read the release kernels
    # through `load.element` (an abstract field); bound to its concrete type they do not
    # allocate. Before: 5–9 kB per call at 21 stations.
    @testset "Member-load accumulators do not allocate ($rel, $kind)" for rel in _RK_RELEASES,
                                                                         kind in (:line, :point)
        m, beam = _rk_frame(rel, kind)
        ld = m.loads[end]
        ep = Asap.ElementProps(beam); xs = collect(range(0, beam.length, 21))
        o = Asap._forces_out(21); d = Asap._deflections_out(21)
        fa(ld, xs, o, ep) = Asap.accumulate_force!(ld, xs, o.P, o.My, o.Vy, o.Mz, o.Vz, o.T, ep)
        da(ld, xs, d, ep) = Asap.accumulatedisp!(ld, xs, d.Dx, d.Dy, d.Dz, ep)
        allocs(g, args...) = (g(args...); @allocated g(args...))
        @test allocs(fa, ld, xs, o, ep) == 0
        @test allocs(da, ld, xs, d, ep) == 0
    end
end
