#=
Derivatives through the model's rigid links (proposal 0061 §4, §5.4; approved 16 Dec 2026)
==========================================================================================

With links that tie DOFs the solve is on `K_r = TᵀKT`, `u = T u_r`. For a seed that leaves T
unchanged (dT = 0: sections, springs, loads, and node seeds that move a link's two ends
together) every tangent is the unlinked formula projected by `Tᵀ` and expanded by `T`
(0061 §4.1), and a `:cut` row's link term `s·w(x_b)·f_b` adds its own partial (§5.4). A node
seed that moves a slave relative to its master changes T: `δ = dT u_r`, `−TᵀKδ − dTᵀc` on the
reduced right side, `du = T du_r + δ`, and the adjoint's `−c_λᵀδ − cᵀδ_λ` (§4.2).

Fixture: the audit's p2 layout, a 6 × 6 m plate on a 0.3 m grid with a column at the centre
and a 0.6 m footprint of 8 rigid links (master: the column node), pinned on the edges x = 0
and x = 6. Two columns:
- `:spring`: the master is pinned (translations and θz fixed) with a 4EI/L rotational spring
  (a supported master: its reaction rows read `Gᵀ`);
- `:members`: frame columns below and above the master to fixed ends, and an edge beam along
  the free edge y = 0, each with its self-weight as a `LineLoad`.
Loads: the slab's self-weight `AreaLoad` (p = −ρ g t), the members' self-weight and a live
`AreaLoad` on one quarter (so the column rotates and the spring works); two basis columns (dead, live).

Oracle: central finite differences of the whole pipeline (rebuild the model at p ± h with
its self-weight loads rebuilt, re-link, factor, solve, recover), relative steps 1e-4, 1e-5,
1e-6 of the parameter (0061 §4.4) and 1e-3; pass when the best step agrees to 1e-6 of the
column's largest entry (0061 §4.4). The step 1e-3 is added for the row-by-row check, which
judges a row against its own largest entry, stricter than §4.4: a row whose derivative is
small against its value has a round-off floor `≈ ε·|D_r|/(h·|dD_r|)` above 1e-6 at the §4.4
steps. Measured (gate 20261221-101649, `:members`, footprint moved in x, the cut's x-force
rows: |D_r| = 1.1e5 N, |dD_r| = 25 N/m, step scale 0.3 m): the miss falls as h² (2.2e-5 at
h = 3e-3 m, 2.0e-6 at 9e-4, 1.0e-7 at 3e-4) and then rises as 1/h (1.5e-7 at 9e-5, 6.3e-7 at
3e-5, 2.6e-6 at 9e-6): round-off, not a missing term, and 1.04e-6 at the best §4.4 step on
the gate's EPYC. At 1e-3 (h = 3e-4 m) it is 1.0e-7. A missing term misses at every step
(no h² descent), so the larger step does not hide one; the D3 negative check still fails by
more than 1e-3. Adjoint against tangent (same solves): 1e-10 relative. Tolerances ENGINEERING
JUDGMENT (0061 §4.4).

- D1 static tangent, dT = 0 (thickness with self-weight, spring, live pressure, a rigid
  in-plane move of the whole footprint), single and basis methods;
- D2 adjoint = tangent: a slab-side `:cut` row, a `:u` row on a slave, single and basis;
- D3 self-weight feedback, slab and frames: thickness, column and beam size, each with its
  load partial; dropping the load partial breaks the match;
- D4 dT ≠ 0: the slaves scaled about the master (`sfp`, master fixed) and the master moved in
  plane alone (`dcol`), every output above;
- D5 the zero-offset trap: the master moved vertically. On the level floor every offset has
  `r_z = 0`, which G does not store, and `dr_z ≠ 0`: a dT formed from T's sparsity misses it.
  Evaluated without `:cut` rows (a node seed along a cut side's normal is refused). By the
  plate's mirror symmetry in z the bending outputs (w, θx, θy, Mxx, the vertical reactions,
  the compliance) are even in the move: their derivative is zero, checked as zero (analytic
  and FD) rather than relatively; the in-plane slave translations (δ itself), θz and the
  column moments (`:members`) are odd and checked against FD;
- D8 demand tangent on `:cut` rows of both sides and `:reaction` rows at the supported master
  (the reaction gains `(dTᵀc)[d]` when the seed moves a link: isolated on a fully fixed master,
  where `δ = 0` and the term lives only in the reactions θx, θy), and `compliance_gradient`
  (`−2δᵀc`), for every parameter.
Plain SI: m, N, Pa, kg.
=#

using Asap: compliance_gradient, demand_adjoint   # internal (0067: not exported)
@isdefined(_ls_model) || include(joinpath(@__DIR__, "link_fixtures.jl"))   # shared: included once per run

@testset "0061 §4: derivatives through the links" begin
    @testset "linked u is marked solved" begin
        h = _ls_model(:spring)
        @test h.m._T !== nothing
        @test h.m._u_generation == h.m._load_generation
    end

    for column in (:spring, :members)
        @testset "$column" begin
            h = _ls_model(column)
            m = h.m
            ev = _ls_eval(h)
            f, U, rm = ev.f, ev.U, ev.rm
            sec = h.shells[1].section
            # parameters: (name, seed, rebuild keyword, value, scale)
            P = Tuple{String, ParameterSeed, Symbol, Float64, Float64}[]
            push!(P, ("t + self-weight",
                      ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in h.shells],
                                    loads = [h.sw => -_LS_RHO * _LS_G]), :t, 0.25, 0.25))
            push!(P, ("live pressure", ParameterSeed(loads = [h.live => 1.0]), :q, -4.0e3, 4.0e3))
            push!(P, ("footprint moved in x (dT = 0)",
                      ParameterSeed(nodes = [nd => (1.0, 0.0, 0.0) for nd in vcat(h.fp, h.ends)]), :dfpx, 0.0, 0.3))
            push!(P, ("slaves scaled about the master (dT ≠ 0)",
                      ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                             for l in h.links]), :sfp, 0.0, 1.0))
            push!(P, ("master moved in plane (dT ≠ 0)",
                      ParameterSeed(nodes = [nd => (0.6, -0.8, 0.0) for nd in vcat([h.col], h.ends)]), :dcolxy, 0.0, 0.3))
            if column === :spring
                kθ = h.spring.stiffness[4]
                push!(P, ("spring k", ParameterSeed(springs = [h.spring => (0.0, 0.0, 0.0, 1.0, 1.0, 0.0)]), :k, kθ, kθ))
            else
                d = _ls_dsq(0.45)
                push!(P, ("column size + self-weight",
                          ParameterSeed(frames = [e => (; A = d.A, Iz = d.Iz, Iy = d.Iy, J = d.J) for e in h.cols],
                                        loads = [l => (0.0, 0.0, -_LS_RHO * _LS_G * 2 * 0.45) for l in h.mloads[1:2]]),
                          :bc, 0.45, 0.45))
                d = _ls_dsq(0.35)
                push!(P, ("beam size + self-weight",
                          ParameterSeed(frames = [e => (; A = d.A, Iz = d.Iz, Iy = d.Iy, J = d.J) for e in h.beams],
                                        loads = [l => (0.0, 0.0, -_LS_RHO * _LS_G * 2 * 0.35) for l in h.mloads[3:end]]),
                          :bb, 0.35, 0.35))
            end
            seeds = [p[2] for p in P]
            du = displacement_tangent(m, f, m.u, seeds)
            dU = displacement_tangent(m, f, U, h.basis, seeds)
            dD = demand_tangent(m, f, rm, U, dU, h.basis, seeds)
            _ls_check_fd(column, h, f, U, rm, P, dU, du, dD, "D1/D3/D4/D8")

            @testset "A-758 basis dU with δ: the full expansion" begin
                # `delta` returns δ = dT u_b beside dU (register A-758): full_displacements(f, dU)
                # + δ is the full derivative of each basis column. Oracle: two-level Richardson
                # R₂ of full_displacements of the rebuilt model (as the D6 cluster test, h = 1e-2·
                # scale), every DOF, relative to the column's largest entry.
                δ = fill(NaN, m.nDOFs, length(h.basis), length(seeds))      # overwritten
                @test displacement_tangent(m, f, U, h.basis, seeds; delta = δ) == dU  # dU unchanged
                moves = [occursin("dT ≠ 0", p[1]) for p in P]
                for j in eachindex(P)
                    moves[j] || (@test all(iszero, δ[:, :, j]); continue)  # dT = 0: δ is zero
                    _, _, sym, v, sc = P[j]
                    function Xfull(x)
                        hx = _ls_rebuild(column, sym, x; relz = h.relz)
                        fx = factor_stiffness(hx.m)
                        return full_displacements(fx, solve(fx, load_matrix(hx.m, fx, hx.basis)))
                    end
                    Ds = [(Xfull(v + hk) .- Xfull(v - hk)) ./ (2hk) for hk in 1e-2 * sc ./ (1, 2, 4, 8)]
                    Rs = [(4 .* Ds[k + 1] .- Ds[k]) ./ 3 for k in 1:3]
                    ref2, ref = [(16 .* Rs[k + 1] .- Rs[k]) ./ 15 for k in 1:2]
                    s = maximum(abs, ref)
                    @test maximum(abs, ref .- ref2) < _LF_FD_RTOL * s          # converged
                    full = full_displacements(f, dU[:, :, j]) .+ δ[:, :, j]
                    @test maximum(abs, full .- ref) < _LF_FD_RTOL * s
                    # δ matters: without it the expansion misses at the slaves
                    @test maximum(abs, full_displacements(f, dU[:, :, j]) .- ref) > 1e3 * _LF_FD_RTOL * s
                end
                @test_throws DimensionMismatch displacement_tangent(m, f, U, h.basis, seeds;
                                                                     delta = zeros(m.nDOFs, 1, 1))
            end

            @testset "D2 adjoint = tangent" begin
                # single method, J = u at a slave DOF (a tied DOF: λ = T λ_r carries it)
                gs = h.links[3].nodeB.globalID[3]
                g = zeros(m.nDOFs); g[gs] = 1.0
                @test isapprox(displacement_adjoint(m, f, m.u, g, seeds), du[gs, :]; rtol = _LS_ADJ_RTOL)
                # basis method
                W = [sin(1.3i + 0.7j) for i in axes(U, 1), j in axes(U, 2)]
                ref = [sum(W .* dU[:, :, j]) for j in eachindex(seeds)]
                @test isapprox(displacement_adjoint(m, f, U, h.basis, W, seeds), ref; rtol = _LS_ADJ_RTOL)
                # demands: a slab-side cut row alone, then every row
                for Wd in (begin w = zeros(size(rm.C)); w[5, :] .= (1.0, -0.4); w end,
                           [cos(0.9i - 0.3j) for i in axes(rm.C, 1), j in axes(rm.C, 2)])
                    ref = [sum(Wd .* dD[:, :, j]) for j in eachindex(seeds)]
                    @test isapprox(demand_adjoint(m, f, rm, U, Wd, h.basis, seeds), ref; rtol = _LS_ADJ_RTOL)
                end
            end

            @testset "D5 the master moved vertically: the zero offset's derivative" begin
                ev0 = _ls_eval(h; cuts = false)
                Pz = [("master moved vertically (r_z = 0, dr_z ≠ 0)", ParameterSeed(nodes = [h.col => (0.0, 0.0, 1.0)]),
                       :dcolz, 0.0, 0.3)]
                sz = [Pz[1][2]]
                dUz = displacement_tangent(m, ev0.f, ev0.U, h.basis, sz)
                duz = displacement_tangent(m, ev0.f, m.u, sz)
                dDz = demand_tangent(m, ev0.f, ev0.rm, ev0.U, dUz, h.basis, sz)
                # the slaves' tied translations move: δ ≠ 0 at a slave in x, y
                @test maximum(abs, duz[[l.nodeB.globalID[1] for l in h.links], 1]) > 0
                pts = _ls_fd_points(x -> _ls_eval(_ls_rebuild(column, :dcolz, x); cuts = false), 0.0, 0.3)
                @test _ls_pts_miss(pts, e -> e.u, duz[:, 1]) < _LF_FD_RTOL
                @test _ls_pts_miss(pts, e -> e.U, dUz[:, :, 1]) < _LF_FD_RTOL
                # rows: odd ones against FD, even ones (zero by symmetry) zero both ways
                Dsc = maximum(abs, ev0.D) / 0.3
                nodd = 0
                for r in axes(dDz, 1)
                    if maximum(abs, dDz[r, :, 1]) > 1e-12 * Dsc
                        nodd += 1
                        @test _ls_pts_miss(pts, e -> e.D[r, :], dDz[r, :, 1]) < _LF_FD_RTOL
                    else
                        @test all(((hs, Fp, Fm),) -> maximum(abs, (Fp.D[r, :] .- Fm.D[r, :]) ./ 2hs) <= 1e-9 * Dsc, pts)
                    end
                end
                @test nodd == (column === :members ? 2 : 0)          # Mz, My of the columns
                dcz = compliance_gradient(m, ev0.f, ev0.U, h.basis, sz)
                @test maximum(abs, dcz) <= 1e-12 * maximum(ev0.c) / 0.3
                @test all(((hs, Fp, Fm),) -> maximum(abs, (Fp.c .- Fm.c) ./ 2hs) <= 1e-9 * maximum(ev0.c) / 0.3, pts)
                Wd = [cos(0.9i - 0.3j) for i in axes(ev0.rm.C, 1), j in axes(ev0.rm.C, 2)]
                @test isapprox(only(demand_adjoint(m, ev0.f, ev0.rm, ev0.U, Wd, h.basis, sz)), sum(Wd .* dDz[:, :, 1]);
                               rtol = _LS_ADJ_RTOL, atol = 1e-12 * Dsc * sum(abs, Wd))
                g = zeros(m.nDOFs); gs = h.links[2].nodeB.globalID[1]; g[gs] = 1.0
                @test isapprox(only(displacement_adjoint(m, ev0.f, m.u, g, sz)), duz[gs, 1]; rtol = _LS_ADJ_RTOL)
                @test abs(duz[gs, 1]) > 0
            end

            @testset "D3 the load partial matters" begin
                bare = [ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in h.shells])]
                d = _ls_dsq(0.45)
                column === :members && push!(bare, ParameterSeed(frames = [e => (; A = d.A, Iz = d.Iz, Iy = d.Iy, J = d.J) for e in h.cols]))
                db = displacement_tangent(m, f, U, h.basis, bare)
                @test _ls_fd_miss(x -> _ls_eval(_ls_rebuild(column, :t, x)).U, 0.25, db[:, :, 1]; scale = 0.25) > 1e-3
                column === :members &&
                    @test _ls_fd_miss(x -> _ls_eval(_ls_rebuild(column, :bc, x)).U, 0.45, db[:, :, 2]; scale = 0.45) > 1e-3
            end
        end
    end
    @testset "fixed master: the reaction's dTᵀc" begin
        h = _ls_model(:fixed)
        m = h.m
        ev = _ls_eval(h)
        P = [("slaves scaled about the master (dT ≠ 0)",
              ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                     for l in h.links]), :sfp, 0.0, 1.0),
             ("master moved in plane (dT ≠ 0)", ParameterSeed(nodes = [h.col => (0.6, -0.8, 0.0)]), :dcolxy, 0.0, 0.3)]
        seeds = [p[2] for p in P]
        du = displacement_tangent(m, ev.f, m.u, seeds)
        dU = displacement_tangent(m, ev.f, ev.U, h.basis, seeds)
        dD = demand_tangent(m, ev.f, ev.rm, ev.U, dU, h.basis, seeds)
        nr = length(ev.rm.rows)
        @test all(j -> maximum(abs, dD[(nr - 1):nr, :, j]) > 0, eachindex(seeds))   # θx, θy reactions move
        _ls_check_fd(:fixed, h, ev.f, ev.U, ev.rm, P, dU, du, dD, "D8 fixed master")
        Wd = [cos(0.9i - 0.3j) for i in axes(ev.rm.C, 1), j in axes(ev.rm.C, 2)]
        @test isapprox(demand_adjoint(m, ev.f, ev.rm, ev.U, Wd, h.basis, seeds),
                       [sum(Wd .* dD[:, :, j]) for j in eachindex(seeds)]; rtol = _LS_ADJ_RTOL)
    end

    @testset "a link that releases a translation (u_z) under dT ≠ 0" begin
        h = _ls_model(:spring; relz = true)
        m = h.m
        ev = _ls_eval(h)
        P = [("slaves scaled about the master (dT ≠ 0)",
              ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                     for l in h.links]), :sfp, 0.0, 1.0),
             ("master moved in plane (dT ≠ 0)", ParameterSeed(nodes = [h.col => (0.6, -0.8, 0.0)]), :dcolxy, 0.0, 0.3)]
        seeds = [p[2] for p in P]
        du = displacement_tangent(m, ev.f, m.u, seeds)
        dU = displacement_tangent(m, ev.f, ev.U, h.basis, seeds)
        dD = demand_tangent(m, ev.f, ev.rm, ev.U, dU, h.basis, seeds)
        _ls_check_fd(:spring, h, ev.f, ev.U, ev.rm, P, dU, du, dD, "released u_z")
        gz = h.links[1].nodeB.globalID[3]                 # the released u_z: a retained DOF
        g = zeros(m.nDOFs); g[gz] = 1.0
        @test isapprox(displacement_adjoint(m, ev.f, m.u, g, seeds), du[gz, :]; rtol = _LS_ADJ_RTOL)
        Wd = [cos(0.9i - 0.3j) for i in axes(ev.rm.C, 1), j in axes(ev.rm.C, 2)]
        @test isapprox(demand_adjoint(m, ev.f, ev.rm, ev.U, Wd, h.basis, seeds),
                       [sum(Wd .* dD[:, :, j]) for j in eachindex(seeds)]; rtol = _LS_ADJ_RTOL)
    end

    @testset "a moved link whose master rotation is tied (zero-offset chain): refused" begin
        # A's rotations are a slave of P (translations released); S coincides with A and is
        # tied to A in translation only. At r = 0 the reduction stores no θ_A entry, so the
        # chain is accepted (0061 §2.3), but a seed moving S makes dT read θ_A, a tied DOF.
        n1 = Node([0.0, 0.0, 0.0], :fixed); P = Node([1.0, 0.0, 0.0], :free)
        A = Node([2.0, 0.0, 0.0], :free); S = Node([2.0, 0.0, 0.0], :free)
        n2 = Node([3.0, 0.0, 0.0], :fixed); n3 = Node([2.0, 1.0, 0.0], :fixed)
        sec = _ls_section(0.3)
        m = Model([n1, P, A, S, n2, n3], Element[Element(n1, P, sec), Element(A, n2, sec), Element(S, n3, sec)],
                  AbstractLoad[NodeForce(P, [0.0, 0.0, -1.0e3])])
        process!(m)
        link!(m, [RigidLink(P, A; release = (true, true, true, false, false, false)),
                  RigidLink(A, S; release = (false, false, false, true, true, true))])
        Asap._first_order_state!(m, "test")
        f = factor_stiffness(m)
        @test_throws "chained link at a zero offset" displacement_tangent(m, f, m.u,
                                                                           [ParameterSeed(nodes = [S => (0.0, 1.0, 0.0)])])
        # moving S and A together leaves T unchanged: accepted
        @test size(displacement_tangent(m, f, m.u, [ParameterSeed(nodes = [S => (0.0, 1.0, 0.0), A => (0.0, 1.0, 0.0)])])) == (m.nDOFs, 1)
    end
end
