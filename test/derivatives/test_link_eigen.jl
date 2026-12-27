#=
Modal analysis through the model's rigid links (proposal 0061 §3.1, §3.2, §4.2; piece 5)
======================================================================================

`modal_analysis` solves the reduced pencil `(TᵀST, TᵀMT)` and returns `φ = Tφ_r`.

L1 (eigen rows): against a Lagrange oracle independent of G's code. The constraint
matrix C is written from the link equations directly (`u_B − u_A − θ_A × r = 0` on tied
translations, `θ_B − θ_A = 0` on tied rotations), restricted to the free DOFs, and
`Z = nullspace(C)` (orthonormal); the oracle pencil is `(ZᵀKZ, ZᵀMZ)`. Eigenvalues,
mode shapes (as directions), the participation factors and the all-modes total are
basis-independent and must agree to 1e-9 relative (0061 §3.2, ENGINEERING JUDGMENT: two
exact formulations in Float64). The p2 plate with a spring (`:spring`) and with frame
columns (`:members`; the frame sections carry no mass).

D6 (§4.4): modal tangents against central differences of the whole pipeline (rebuild,
re-link, `modal_analysis`), steps 1e-3 to 1e-6 of the scale (`_LS_STEPS`: §4.4's three and 1e-3), best within 1e-6 of the
column's largest entry: λ₁, λ₃ (`modal_tangent`), their shapes (`mode_shape_tangent`,
signs aligned to the base), the participation factors and totals
(`modal_participation_tangent`), for slab thickness, slab density, and the D4 node seeds
(slaves scaled about the master; the master moved in plane: dT ≠ 0). A square layout
pinned on all edges with a union-jack mesh has the square's symmetry, so its modes 1 and 2
are an exactly repeated pair: `modal_cluster_tangent` of the pair against FD of λ₁ + λ₂.

Two FD details (ENGINEERING JUDGMENT, measured on this fixture): the dense eigensolver
leaves ~1e-11 relative noise on λ, so a node seed's scale is the span (6 m: steps 6e-3 to
6e-6 m; the slave scaling likewise, its largest move 0.3·√2 m per unit, scale 10; its steps 1e-2 to 1e-5), where
the best step's truncation is below the 1e-6 rule (dλ₁ of the master move: FD −3014.75699
at 1e-3 m against −3014.75703 analytic). And on the spring layout, modes 1 and 3 are
antisymmetric under the plate's 180° symmetry, so their Γ (and λ under the master move)
are zero by symmetry: entries below 1e-9 of the output's scale per unit p are checked as
zero (analytic below 1e-9 of the scale per unit p, the output unchanged to 1e-9 across the
step; `_le_miss`), the rest by the 1e-6 rule.
Plain SI.
=#

using Asap: assemble_mass_matrix   # internal (0067: not exported)
@isdefined(_ls_model) || include(joinpath(@__DIR__, "link_fixtures.jl"))   # shared: included once per run

"""The oracle: frequencies² and M-normalised shapes (full DOFs) of `(ZᵀKZ, ZᵀMZ)`, `Z`, the
free DOFs, and the all-modes participation total."""
function _le_oracle(m; type = MASS_CONSISTENT)
    fr = m._freeDOFs
    Z = nullspace(Matrix(_le_constraints(m)[:, fr]))
    K = Matrix(m.S)[fr, fr]
    M = Matrix(assemble_mass_matrix(m; type))
    Kz = Symmetric(Z' * K * Z); Mz = Symmetric(Z' * M[fr, fr] * Z)
    λ, W = eigen(Kz, Mz)
    Φ = zeros(m.nDOFs, length(λ)); Φ[fr, :] = Z * W
    for i in axes(Φ, 2)
        Φ[:, i] ./= sqrt(dot(Φ[:, i], M, Φ[:, i]))
    end
    B = M * Asap._ground_influence(m)
    Bz = Z' * B[fr, :]
    return (λ = λ, Φ = Φ, M = M, total = vec(sum(Bz .* (Mz \ Bz); dims = 1)), B = B)
end

_le_align(φ, ref) = dot(φ, ref) < 0 ? -φ : φ

"""Values a D6 FD reads: λ, aligned shapes and participation of `modes` (aligned to `Φ0`)."""
function _le_eval(h, modes, Φ0; n = maximum(modes) + 1)
    r = modal_analysis(h.m; n_modes = n)
    s = [dot(r.mode_shapes[:, i], Φ0[:, a]) < 0 ? -1.0 : 1.0 for (a, i) in enumerate(modes)]
    p = modal_participation(h.m, r)
    return (λ = r.omegas[modes] .^ 2, Φ = r.mode_shapes[:, modes] .* s', Γ = p.gamma[modes, :] .* s,
            mass = p.mass[modes, :], total = p.total, λall = r.omegas .^ 2)
end

_le_rebuild(column, sym, v; kw...) =
    sym === :rho ? _ls_model(column; rho = v, kw...) : _ls_rebuild_kw(column, sym, v; kw...)
function _ls_rebuild_kw(column, sym, v; kw...)
    sym === :sfp && return _ls_model(column; sfp = v, kw...)
    sym === :dcolxy && return _ls_model(column; dcol = (0.6v, -0.8v, 0.0), kw...)
    return _ls_model(column; (sym => v,)..., kw...)
end

@testset "0061 piece 5: modal analysis through the links" begin
    @testset "L1 eigen rows: Lagrange oracle ($column)" for column in (:spring, :members)
        h = _ls_model(column)
        m = h.m
        nm = 6
        r = modal_analysis(m; n_modes = nm)
        o = _le_oracle(m)
        @test isapprox(r.omegas .^ 2, o.λ[1:nm]; rtol = 1e-9)
        # each shape satisfies the constraints and is the oracle's direction
        C = _le_constraints(m)
        @test maximum(abs, C * r.mode_shapes) <= 1e-9 * maximum(abs, r.mode_shapes)
        for i in 1:nm
            @test abs(abs(dot(r.mode_shapes[:, i], o.M, o.Φ[:, i])) - 1) <= 1e-9
        end
        # participation: Γ (sign of r's φ) and the all-modes total
        p = modal_participation(m, r)
        Γo = [dot(_le_align(o.Φ[:, i], r.mode_shapes[:, i]), o.B[:, c]) for i in 1:nm, c in 1:3]
        @test isapprox(p.gamma, Γo; rtol = 1e-9, atol = 1e-9 * maximum(abs, Γo))
        @test isapprox(p.total, o.total; rtol = 1e-9)
        # the links matter: the unlinked plate's first frequency differs
        mu = _ls_model(column); empty!(mu.m.links); update!(mu.m; values_only = true)
        @test abs(modal_analysis(mu.m; n_modes = 1).omegas[1]^2 / o.λ[1] - 1) > 1e-3
    end

    @testset "D6 modal tangents vs FD ($column)" for column in (:spring, :members)
        h = _ls_model(column)
        m = h.m
        sec = h.shells[1].section
        t = sec.t
        modes = [1, 3]
        r = modal_analysis(m; n_modes = 4)
        P = [("thickness", ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in h.shells]), :t, 0.25, 0.25),
             ("slab density", ParameterSeed(shells = [s => (; A = zeros(3, 3), D = zeros(3, 3), As = zeros(2, 2),
                                                             m = t, I = t^3 / 12) for s in h.shells]),
              :rho, _LS_RHO, _LS_RHO),
             ("slaves scaled about the master (dT ≠ 0)",
              ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                     for l in h.links]), :sfp, 0.0, 10.0),
             ("master moved in plane (dT ≠ 0)",
              ParameterSeed(nodes = [nd => (0.6, -0.8, 0.0) for nd in vcat([h.col], h.ends)]), :dcolxy, 0.0, 6.0)]
        seeds = [p[2] for p in P]
        dλ = modal_tangent(m, r, modes, seeds)
        dΦ = mode_shape_tangent(m, r, modes, seeds)
        dp = modal_participation_tangent(m, r, modes, seeds)
        Φ0 = r.mode_shapes[:, modes]
        p0 = modal_participation(m, r)
        vλ, vΦ, vm = maximum(r.omegas[modes] .^ 2), maximum(abs, Φ0), maximum(p0.total)
        @testset "$(P[j][1])" for j in eachindex(P)
            _, _, sym, v, sc = P[j]
            pts = _ls_fd_points(x -> _le_eval(_le_rebuild(column, sym, x), modes, Φ0), v, sc)
            @test _le_miss(pts, e -> e.λ, dλ[:, j], vλ, sc) < _LF_FD_RTOL
            @test _le_miss(pts, e -> e.Φ, dΦ[:, :, j], vΦ, sc) < _LF_FD_RTOL
            @test _le_miss(pts, e -> e.Γ, dp.gamma[:, :, j], sqrt(vm), sc) < _LF_FD_RTOL
            @test _le_miss(pts, e -> e.mass, dp.mass[:, :, j], vm, sc) < _LF_FD_RTOL
            @test _le_miss(pts, e -> e.total, dp.total[:, j], vm, sc) < _LF_FD_RTOL
            # a dT ≠ 0 seed moves something by more than noise (the test can see its terms)
            j >= 3 && @test maximum(abs, dλ[:, j]) + maximum(abs, dp.gamma[:, :, j]) > 1e-3
        end
    end

    # The participation's link term 2δ_yᵀ(B − My) (0061 §4.2) is zero on both layouts above:
    # with a free master (`:members`) the ground translation lies in T's range, so B = My;
    # on the symmetric spring plate y has no master rotation, so δ_y = θ_A × dr = 0. With
    # the master placed off centre (the slaves stay) y rotates the master under the
    # vertical excitation: the term is checked here.
    @testset "D6 participation with an off-centre master" begin
        base = 0.4
        h = _ls_model(:spring; dcol = (0.6base, -0.8base, 0.0))
        m = h.m
        r = modal_analysis(m; n_modes = 4)
        modes = [1, 2]
        s = ParameterSeed(nodes = [nd => (0.6, -0.8, 0.0) for nd in vcat([h.col], h.ends)])
        dp = modal_participation_tangent(m, r, modes, [s])
        Φ0 = r.mode_shapes[:, modes]
        vm = maximum(modal_participation(m, r).total)
        pts = _ls_fd_points(x -> _le_eval(_le_rebuild(:spring, :dcolxy, x), modes, Φ0), base, 6.0)
        @test _le_miss(pts, e -> e.Γ, dp.gamma[:, :, 1], sqrt(vm), 6.0) < _LF_FD_RTOL
        @test _le_miss(pts, e -> e.total, dp.total[:, 1], vm, 6.0) < _LF_FD_RTOL
        @test _le_miss(pts, e -> e.mass, dp.mass[:, :, 1], vm, 6.0) < _LF_FD_RTOL
    end

    # All modes of a linked model: the last mode has no gap above it to check, which the
    # reduced count (not the free count) must recognise (critic, merge C). Two masses on
    # columns, the second column's top tied to the first's: 6 reduced DOFs.
    @testset "every mode of a linked model" begin
        function tiny(E)
            sec = Section(; A = 0.01, E = E, G = 80e9, Iz = 8e-5, Iy = 6e-5, J = 1e-5, ρ = 7850.0)
            b1 = Node([0.0, 0.0, 0.0], :fixed); b2 = Node([1.0, 0.0, 0.0], :fixed)
            t1 = Node([0.0, 0.0, 3.0], :free); t2 = Node([1.0, 0.0, 3.0], :free)
            e = [Element(b1, t1, sec), Element(b2, t2, sec)]
            m = Model([b1, b2, t1, t2], e, AbstractLoad[NodeForce(t1, [1.0, 0.0, 0.0])])
            process!(m)
            push!(m.links, RigidLink(t1, t2)); update!(m; values_only = true)
            return m, e
        end
        m, e = tiny(200e9)
        n = length(Asap._eigen_reduction(m).dofs)
        @test n == 6
        r = modal_analysis(m; n_modes = n)
        s = ParameterSeed(frames = [el => (; E = 1.0) for el in e])
        d = modal_tangent(m, r, [n], [s])                     # refused before as incomplete
        @test d[1] * 200e9 > 1e-3 * r.omegas[n]^2                # E moves the last mode
        hs = 200e9 .* (1e-3, 1e-4, 1e-5)
        fd = [(modal_analysis(tiny(200e9 + h)[1]; n_modes = n).omegas[n]^2 -
               modal_analysis(tiny(200e9 - h)[1]; n_modes = n).omegas[n]^2) / (2h) for h in hs]
        @test minimum(abs.(fd .- d[1])) <= _LF_FD_RTOL * abs(d[1])
    end

    @testset "D6 cluster: a repeated pair on the square layout" begin
        h = _ls_model(:spring; edges = :all, jack = true)
        m = h.m
        r = modal_analysis(m; n_modes = 5)
        λ = r.omegas .^ 2
        @test abs(λ[2] / λ[1] - 1) < 1e-9                       # an exact pair
        @test abs(λ[3] / λ[2] - 1) > 1e-3
        @test_throws "cluster" modal_tangent(m, r, [2], [ParameterSeed(nodes = [h.col => (1.0, 0.0, 0.0)])])
        sec = h.shells[1].section
        P = [("thickness", ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in h.shells]), :t, 0.25, 0.25),
             ("slaves scaled about the master (dT ≠ 0)",
              ParameterSeed(nodes = [l.nodeB => (l.nodeB.position[1] - _LS_C[1], l.nodeB.position[2] - _LS_C[2], 0.0)
                                     for l in h.links]), :sfp, 0.0, 10.0)]
        d = modal_cluster_tangent(m, r, 1:2, [p[2] for p in P])
        # Reference: two-level Richardson R₂(h) = (16R(h/2) − R(h))/15, R(h) = (4D(h/2) − D(h))/3,
        # of central differences D of λ₁ + λ₂, at h = 1e-2·scale (truncation O(h⁶)). The plain
        # central differences at the _LS_STEPS sat on a ~1e-7 round-off floor of the rebuilt
        # model for the slave scaling (its O(h²) term is 1.6e2·r², so no step clears both by
        # 10×) and missed by 1.9e-6 on the Linux cluster (gate 20261221-150150). Measured
        # locally at this step: miss 2.4e-9 (slaves), 2.6e-11 (thickness); R₂(h) and R₂(h/2)
        # agree to 1e-8 (21 Dec 2026). The analytic tangent is unchanged.
        for (j, (_, _, sym, v, sc)) in enumerate(P)
            F(x) = (ev = modal_analysis(_le_rebuild(:spring, sym, x; edges = :all, jack = true).m;
                                        n_modes = 4).omegas .^ 2; ev[1] + ev[2])
            Ds = [(F(v + hk) - F(v - hk)) / (2hk) for hk in 1e-2 * sc ./ (1, 2, 4, 8)]   # D(h/2ᵏ)
            Rs = [(4Ds[k + 1] - Ds[k]) / 3 for k in 1:3]
            ref2, ref = [(16Rs[k + 1] - Rs[k]) / 15 for k in 1:2]                  # R₂(h), R₂(h/2)
            @test abs(ref - ref2) < _LF_FD_RTOL * abs(ref)           # the reference has converged
            @test abs(d[j] - ref) < _LF_FD_RTOL * abs(ref)
        end
    end
end
