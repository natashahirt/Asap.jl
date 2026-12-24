#=
Buckling and P-Δ through the model's rigid links (proposal 0061 §3.1, §3.2, §4.2; piece 5)
======================================================================================

The fixture (0061 §3.2): a two-storey 3-D frame, columns at x = 0 and x = 6 m fixed at their
bases, beams framing into slave nodes 0.3 m inside the column lines (eccentric links:
master the column node, slave the beam end; the link at the right end of the first beam
releases θ_y, θ_z, a hinge), and a brace from a slave 0.3 m off the fixed right base (a
link whose master is a support) to the left column at the first floor. Loads: gravity
on the beam ends (the links carry it), lateral at the left column, a line load on the
brace (its fixed-end forces move with N: Pf(N), 0062 §2.6). Plain SI (m, N, Pa).

L1 (§3.2), against a Lagrange oracle that is independent of G's code: C written from the
link equations directly (`_le_constraints`, link_fixtures.jl), `Z = nullspace(C[:, free])`.
- Buckling: the first root of `ZᵀK(λ)Z`, K(λ) the exact stability-function stiffness on
  the free DOFs before any reduction (`_buckling_K_free`), by bisection on its smallest
  eigenvalue (with no member count below it, J₀ = 0), equals `solve_buckling!`'s λ₁ and
  `critical_load_factor` to 1e-9 relative; each nodal mode satisfies `Cφ = 0` and
  `ZᵀK(λ)φ = 0` to 1e-9 of ‖K‖‖φ‖. The shell form: `solve_buckling!(m, σ)` on the linked p2
  plate equals the pencil `(ZᵀSZ, ZᵀK_GZ)`.
- P-Δ: the converged state satisfies the constrained equations, `Cu = 0` and
  `Zᵀr(u) = 0` (r the full residual `(S + K_G(N(u)))u − (P − Pf(N(u)))`), to 1e-9 relative,
  which by Lagrange's condition (`r = Cᵀμ`) is the constrained solution; the full residual
  at the tied slaves is not small (the link forces), so the reduction is what makes it zero.
- The drop-one-link mutant (the oracle built without one link) is run in the mutation
  table of the build report.

Q2 (register A-765, user decisions 21 Dec 2026): the links' own second-order term, kept as
the part of the axial link force, H = −(f·r)(I − r̂r̂ᵀ) at each master's rotations (`_link_kg`),
f the link force at the slave. Oracle: the same offsets modelled as very stiff frame members
(`stubE`), whose K_G is Asap's N-only ΔK_e(N). Over E = 2e11, 2e12 the stub frame converges
to the link frame as 1/E (λ₁ 4.5e-5 and 4.6e-6 relative; roundoff takes over near 2e13),
and the Richardson limit (10 x(2e12) − x(2e11))/9 must match the links closer than the
stiffest stub does (a quarter of its error), for λ₁ and for the P-Δ displacements. The full
Hessian ½(f rᵀ + r fᵀ) − (f·r)I is not the oracle (the earlier q2 probe's 2.19067 is
dropped): its part of f across r has no matching member term, Asap's frame K_G being N-only,
and it buckles 11.6 % above the stiff-member frame (the mutant that restores it is red here).
Also: H against a central-difference Hessian of f_a·(R(θ) − I)r, f_a = (f·r̂)r̂ (R the Rodrigues
rotation, written here); the P-Δ term's u-Jacobian (`_link_kg_state`) and seed term
(`_link_kg_rhs!`) against central differences of H(c)u; `assemble_geometric_stiffness(model;
state)` on a linked model (required keyword: `:pdelta` is the K_G of `solve_pdelta!`'s fixed
point, `:first_order` the buckling path's). The tangents below carry H (D7 FD).

D7 (§4.4): `buckling_tangent`, `pdelta_tangent`, `pdelta_adjoint`, `pdelta_demand_tangent`
and `pdelta_demand_adjoint` against central differences of the whole pipeline (rebuild,
re-link, solve), steps 1e-3 to 1e-6 of the scale (`_LS_STEPS`: §4.4's three and 1e-3), best within 1e-6 of the largest
entry (rows that are zero, or at noise, on this state, such as a beam's moment at its
hinge: `_le_miss`, the rows grouped by unit for their scale); adjoint against tangent to
1e-10. Seeds: the columns' Iz and Iy together (dT = 0); the beam-end slaves
moved along x (dT ≠ 0, masters free); the left beam-end slaves
moved along y, across their links (dT ≠ 0, the offsets turn: H's ∂/∂r); the brace slave moved along x (dT ≠ 0 at a fixed
master: δ = 0, the reaction rows' `dGᵀr` alone).
=#

@isdefined(_ls_model) || include(joinpath(@__DIR__, "link_fixtures.jl"))   # shared: included once per run

const _LT_SEC_C = (A = 1.2e-2, Iz = 9.0e-5, Iy = 1.1e-4, J = 2.0e-6)
const _LT_SEC_B = (A = 8.0e-3, Iz = 6.0e-5, Iy = 1.4e-4, J = 1.5e-6)
const _LT_SEC_D = (A = 2.5e-3, Iz = 2.0e-6, Iy = 2.0e-6, J = 4.0e-7)
_lt_section(p; dI = 0.0) = Section(; A = p.A, E = 200e9, G = 77e9, Iz = p.Iz + dI, Iy = p.Iy + dI, J = p.J, ρ = 0.0)

"""The linked two-storey frame. `dI`: added to the columns' Iz and Iy; `dxb`, `dxs`: the beam-end slaves'
and the brace slave's x offsets; `dyb`: the left beam-end slaves' y offset; `links = false` builds the same members with no links
(for the "links matter" check), or with `stubE` on very stiff stubs of that modulus (the
links' own-term oracle); `hinge = false` makes the B1 link fully rigid; `drop` omits that link. With
`links = false` and `stubE`, `hinge = true` makes the B1 stub release its bending rotations at the slave
end (`:fixedfree_torsion`), the E → ∞ limit of the hinged link."""
function _lt_model(; dI = 0.0, dxb = 0.0, dyb = 0.0, dxs = 0.0, P = 4.0e5, H = 2.0e4, w = -3.0e3,
                   links = true, drop = 0, hinge = true, stubE = nothing)
    e = 0.3
    A0 = Node([0.0, 0.0, 0.0], :fixed); A1 = Node([0.0, 0.0, 3.5], :free); A2 = Node([0.0, 0.0, 7.0], :free)
    B0 = Node([6.0, 0.0, 0.0], :fixed); B1 = Node([6.0, 0.0, 3.5], :free); B2 = Node([6.0, 0.0, 7.0], :free)
    a1 = Node([e - dxb, dyb, 3.5], :free); b1 = Node([6.0 - e + dxb, 0.0, 3.5], :free)
    a2 = Node([e - dxb, dyb, 7.0], :free); b2 = Node([6.0 - e + dxb, 0.0, 7.0], :free)
    s = Node([6.0 - e + dxs, 0.0, e], :free)
    nodes = [A0, A1, A2, B0, B1, B2, a1, b1, a2, b2, s]
    sc = _lt_section(_LT_SEC_C; dI = dI)
    els = Element[Element(A0, A1, sc), Element(A1, A2, sc), Element(B0, B1, sc), Element(B1, B2, sc),
                  Element(a1, b1, _lt_section(_LT_SEC_B)), Element(a2, b2, _lt_section(_LT_SEC_B)),
                  Element(s, A1, _lt_section(_LT_SEC_D))]
    loads = AbstractLoad[NodeForce(a1, [0.0, 0.0, -P]), NodeForce(b1, [0.0, 0.0, -P]),
                         NodeForce(a2, [0.0, 0.0, -P]), NodeForce(b2, [0.0, 0.0, -P]),
                         NodeForce(A1, [H, 0.0, 0.0]), NodeForce(A2, [0.5H, 0.3H, 0.0]),
                         LineLoad(els[7], [0.0, 0.0, w])]
    m = Model(nodes, els, loads)
    rel = hinge ? (false, false, false, false, true, true) : ntuple(_ -> false, 6)
    spec = [(A1, a1, ntuple(_ -> false, 6)), (B1, b1, rel), (A2, a2, ntuple(_ -> false, 6)),
            (B2, b2, ntuple(_ -> false, 6)), (B0, s, ntuple(_ -> false, 6))]
    if links
        for (k, (ma, sl, rel)) in enumerate(spec)
            k == drop || push!(m.links, RigidLink(ma, sl; release = rel))
        end
    else                                         # no links: the beam ends and the brace slave
        st = stubE === nothing ? sc :            # on stub members instead (a different structure),
            Section(; A = 0.1, E = stubE, G = 0.4stubE, Iz = 1e-2, Iy = 1e-2, J = 1e-2, ρ = 0.0)
        for (ma, sl, rl) in spec                 # or, with `stubE`, very stiff ones (the Q2 oracle)
            push!(m.frame_elements, Element(ma, sl, st; release = stubE !== nothing && any(rl) ? :fixedfree_torsion : :fixedfixed))
        end
    end
    process!(m)
    return (m = m, els = els, nodes = nodes, loads = loads)
end

"""The oracle's first root of `ZᵀK(λ)Z` near `λ0` (bisection on its smallest eigenvalue
over [0.98λ0, 1.02λ0]), K(λ) on the free DOFs before any link reduction."""
function _lt_oracle_root(m, λ0, Z)
    prob = Asap._BucklingProblem(m)
    μ(λ) = eigmin(Symmetric(Matrix(Z' * Matrix(Asap._buckling_K_free(prob, λ)) * Z)))
    a, b = 0.98λ0, 1.02λ0
    @assert Asap._buckling_J0(prob, b) == 0 && μ(a) > 0 && μ(b) < 0
    for _ in 1:60
        c = (a + b) / 2
        μ(c) > 0 ? (a = c) : (b = c)
    end
    return (a + b) / 2, prob
end

"""What a D7 FD reads from a rebuilt frame: λ₁, λ₂ and the P-Δ state's u and demands."""
function _lt_eval(h, rows)
    m = h.m
    λ = solve_buckling!(m; n = 3).load_factors[1:2]
    solve_pdelta!(m; tol = 1e-13, max_iter = 200)
    return (λ = λ, u = copy(m.u), D = _lt_rows(m, rows))
end

"""Production values of `rows` on the model's P-Δ state: `u`, the reactions, and the
second-order member kernels (as `_sd_rows` of test_stability_function_derivatives.jl)."""
function _lt_rows(m, rows)
    eloads = get_elemental_loads(m)
    out = zeros(length(rows))
    for (r, row) in enumerate(rows)
        q = row.quantity
        if q === :u || q === :reaction
            d = m.nodes[row.target].globalID[row.k]
            out[r] = q === :u ? m.u[d] : m.reactions[d]
            continue
        end
        el = m.frame_elements[row.target]
        ue, ld = m.u[el.globalID], eloads[el.elementID]
        N = Asap._element_axial_force(el.forces)
        xs, ws, dout = [row.ξ * el.length], Asap._frame_scratch(), Asap._deflections_out(1)
        out[r] = Asap._force_entry(Asap._internal_forces!(Asap._forces_out(1), el, ue, ld, xs, ws, N, dout), q)
    end
    return out
end

const _LT_ROWS = [RecoveryRow(:u, 8, 1, 0.0), RecoveryRow(:u, 9, 3, 0.0), RecoveryRow(:u, 11, 1, 0.0),
                  RecoveryRow(:reaction, 4, 1, 0.0), RecoveryRow(:reaction, 4, 5, 0.0),
                  RecoveryRow(:reaction, 4, 6, 0.0), RecoveryRow(:reaction, 1, 3, 0.0),
                  RecoveryRow(:Mz, 5, 0, 0.0), RecoveryRow(:My, 5, 0, 1.0), RecoveryRow(:My, 2, 0, 0.0),
                  RecoveryRow(:Mz, 7, 0, 0.5)]

@testset "0061 piece 5: buckling and P-Δ through the links" begin
    @testset "L1: frame buckling against the Lagrange oracle" begin
        h = _lt_model()
        m = h.m
        r = solve_buckling!(m; n = 3)
        fr = m.freeDOFs
        C = _le_constraints(m)
        Z = nullspace(Matrix(C[:, fr]))
        λo, prob = _lt_oracle_root(m, r.load_factors[1], Z)
        @test abs(r.load_factors[1] / λo - 1) < 1e-9
        @test abs(critical_load_factor(m) / λo - 1) < 1e-9
        for i in 1:length(r.load_factors)
            r.members[i] == 0 || continue
            φ = r.mode_shapes[:, i]
            K = Matrix(Asap._buckling_K_free(prob, r.load_factors[i]))
            @test maximum(abs, C * φ) <= 1e-9 * maximum(abs, φ)
            @test norm(Z' * (K * φ[fr])) <= 1e-9 * opnorm(K, 1) * norm(φ)
        end
        # the links matter: the frame with stub members instead buckles elsewhere
        @test abs(solve_buckling!(_lt_model(; links = false).m; n = 1).load_factors[1] / λo - 1) > 1e-3
    end

    @testset "L1: shell buckling (σ form) against the oracle pencil" begin
        h = _ls_model(:spring; edges = :all)
        m = h.m
        σ = [-1.0e5, -0.3e5, 0.2e5]
        r = solve_buckling!(m, σ; n = 3)
        fr = m.freeDOFs
        Z = nullspace(Matrix(_le_constraints(m)[:, fr]))
        Kg = Matrix(assemble_geometric_stiffness(m, σ))[fr, fr]
        μ = eigen(Symmetric(-Z' * Kg * Z), Symmetric(Z' * Matrix(m.S)[fr, fr] * Z)).values
        λo = sort(1 ./ μ[μ .> 1e-10 * maximum(μ)])[1:3]
        @test isapprox(r.load_factors, λo; rtol = 1e-9)
        @test maximum(abs, _le_constraints(m) * r.mode_shapes) <= 1e-9 * maximum(abs, r.mode_shapes)
    end

    @testset "L1: P-Δ against the constrained equations" begin
        h = _lt_model()
        m = h.m
        res = solve_pdelta!(m; tol = 1e-13, max_iter = 200)
        C = _le_constraints(m)
        Z = nullspace(Matrix(C[:, m.freeDOFs]))
        _, _, _, _, rn, Fn = Asap._pdelta_jacobian(m, m.u)
        fr = m.freeDOFs
        @test maximum(abs, C * m.u) <= 1e-12 * maximum(abs, m.u)
        @test norm(Z' * rn[fr]) <= 1e-9 * norm(Z' * Fn[fr])
        @test norm(rn[m._T.dependent]) > 1e-3 * norm(Fn[fr])       # the link forces: not small
        # the reactions are the residual through Gᵀ at the supports
        @test isapprox(m.reactions[m.fixedDOFs], (transpose(m._T.G) * rn)[m.fixedDOFs];
                       rtol = 1e-10, atol = 1e-10 * maximum(abs, Fn))
        # amplification above 1: the second-order state differs from the first-order one
        u2 = copy(m.u); solve!(m)
        @test norm(u2 .- m.u) > 1e-3 * norm(m.u)
    end

    @testset "D7: buckling and P-Δ tangents vs FD" begin
        h = _lt_model()
        m = h.m
        r = solve_buckling!(m; n = 3)
        @test all(==(0), r.members[1:2])                              # nodal roots
        f = factor_stiffness(m)
        P = [("column Iz and Iy (dT = 0)", ParameterSeed(frames = [h.els[k] => (; Iz = 1.0, Iy = 1.0) for k in 1:4]),
              :dI, 0.0, _LT_SEC_C.Iz),
             ("beam-end slaves moved (dT ≠ 0)",
              ParameterSeed(nodes = [h.nodes[7] => (-1.0, 0.0, 0.0), h.nodes[8] => (1.0, 0.0, 0.0),
                                     h.nodes[9] => (-1.0, 0.0, 0.0), h.nodes[10] => (1.0, 0.0, 0.0)]),
              :dxb, 0.0, 6.0),
             ("left beam-end slaves moved across their links (dT ≠ 0, the offset turns: H's ∂/∂r)",
              ParameterSeed(nodes = [h.nodes[7] => (0.0, 1.0, 0.0), h.nodes[9] => (0.0, 1.0, 0.0)]),
              :dyb, 0.0, 6.0),
             ("brace slave moved, master a support (dT ≠ 0, δ = 0)",
              ParameterSeed(nodes = [h.nodes[11] => (1.0, 0.0, 0.0)]), :dxs, 0.0, 6.0)]
        seeds = [p[2] for p in P]
        dλ = buckling_tangent(m, f, m.u, r, [1, 2], seeds)
        # A-779: K(λ) comes from model.u's state and the link forces of `_link_kg_modes` from
        # u; a u that moves only DOF 2 of the moved slaves passed every check and changed the
        # tangent by ~790 % (24 Dec 2026). It throws; model.u gives the same tangent.
        w = copy(m.u)
        for nd in (h.nodes[7], h.nodes[9])
            w[nd.globalID[2]] += 1e-4
        end
        @test_throws r"u is not model.u" buckling_tangent(m, f, w, r, [1, 2], seeds[3:3])
        @test isapprox(buckling_tangent(m, f, copy(m.u), r, [1, 2], seeds[3:3]), dλ[:, 3:3]; rtol = 1e-12)
        solve_pdelta!(m; tol = 1e-13, max_iter = 200)
        du = pdelta_tangent(m, m.u, seeds)
        dD = pdelta_demand_tangent(m, _LT_ROWS, seeds)
        D0 = _lt_rows(m, _LT_ROWS)
        unit(row) = row.quantity === :u ? 1 : (row.quantity === :reaction && row.k <= 3) ? 2 : 3
        vs = [maximum(abs(D0[i]) for i in eachindex(_LT_ROWS) if unit(_LT_ROWS[i]) == unit(row)) for row in _LT_ROWS]
        @test maximum(abs, dD) > 0 && all(j -> maximum(abs, du[:, j]) > 0, eachindex(P))   # every seed moves the state
        # adjoint against tangent (0061 §4.4: 1e-10)
        g = [sin(0.7k) for k in 1:m.nDOFs]; g[m.fixedDOFs] .= 0
        @test isapprox(pdelta_adjoint(m, m.u, g, seeds), transpose(du) * g; rtol = 1e-10)
        W = [cos(0.9k) for k in eachindex(_LT_ROWS)]
        @test isapprox(pdelta_demand_adjoint(m, _LT_ROWS, W, seeds), transpose(dD) * W; rtol = 1e-10)
        @testset "$(P[j][1])" for j in eachindex(P)
            _, _, sym, v, sc = P[j]
            pts = _ls_fd_points(x -> _lt_eval(_lt_model(; (sym => x,)...), _LT_ROWS), v, sc)
            @test _ls_pts_miss(pts, e -> e.λ, dλ[:, j]) < _LF_FD_RTOL
            @test _ls_pts_miss(pts, e -> e.u, du[:, j]) < _LF_FD_RTOL
            for k in eachindex(_LT_ROWS)                              # row by row
                @test _le_miss(pts, e -> e.D[k:k], dD[k:k, j], vs[k], sc) < _LF_FD_RTOL
            end
        end
    end

    @testset "Q2: the links' own second-order term (A-765)" begin
        # the stiff-stub oracle: the links are the E → ∞ limit of very stiff members
        λl = solve_buckling!(_lt_model(; hinge = false).m; n = 2).load_factors[1]
        λs = [solve_buckling!(_lt_model(; links = false, stubE = E, hinge = false).m; n = 2).load_factors[1] for E in (2e11, 2e12)]
        @test 8 < (λs[1] - λl) / (λs[2] - λl) < 12                   # converging as 1/E
        λ∞ = (10λs[2] - λs[1]) / 9
        @test abs(λ∞ - λl) < abs(λs[2] - λl) / 4
        ml = _lt_model(; hinge = false).m
        solve_pdelta!(ml; tol = 1e-13, max_iter = 200)
        k = [d for n in ml.nodes[1:6] for d in n.globalID]           # the nodes both frames share
        us = map((2e11, 2e12)) do E
            ms = _lt_model(; links = false, stubE = E, hinge = false).m
            solve_pdelta!(ms; tol = 1e-13, max_iter = 200)
            ms.u[k]
        end
        @test 8 < norm(us[1] - ml.u[k]) / norm(us[2] - ml.u[k]) < 12
        @test norm((10us[2] - us[1]) / 9 - ml.u[k]) < norm(us[2] - ml.u[k]) / 4
        # H matters: without it the links miss the stub limit by far more than the sweep.
        # The pencil (S, K_G) on the link reduction, with and without H, solved densely here
        # (A-776: no @eval patch of Asap's own method)
        mh = _lt_model(; hinge = false).m
        solve!(mh)
        red = Asap._eigen_reduction(mh)
        Kg = Asap._assemble_geometric_stiffness(mh, false; first_order = true)
        λmin(B) = minimum(filter(x -> isfinite(x) && x > 0, real.(eigvals(
            Matrix(Asap._reduce_pencil(red, mh.S)), -Matrix(Asap._reduce_pencil(red, B))))))
        λH, λ0 = λmin(Kg + Asap._first_order_link_kg(mh)), λmin(Kg)
        @test abs(λH / λl - 1) < 1e-2        # the cubic-K_G pencil solve_buckling! refines (measured 1.7e-3)
        @test abs(λ0 / λH - 1) > 100 * abs(λs[2] / λ∞ - 1)

        # H against the Hessian of the axial link force's work at θ = 0
        rod(θ) = (t = norm(θ); t == 0 ? Matrix(1.0I, 3, 3) :
                  (k = θ / t; K = [0 -k[3] k[2]; k[3] 0 -k[1]; -k[2] k[1] 0]; I + sin(t) * K + (1 - cos(t)) * K^2))
        h = _lt_model()
        m = h.m
        solve!(m)
        c = m.S * m.u .- (m._P .- m._Pf)
        H = Asap._link_kg(m, c)
        ε = 1e-4
        E3 = Matrix(1.0I, 3, 3)
        for l in m.links
            f = [l.release[i] ? 0.0 : c[l.nodeB.globalID[i]] for i in 1:3]
            r = collect(l.nodeB.position .- l.nodeA.position)
            fa = dot(f, r) / dot(r, r) .* r
            e(θ) = dot(fa, (rod(θ) - I) * r)
            Hfd = [(e(ε * (E3[:, a] + E3[:, b])) - e(ε * (E3[:, a] - E3[:, b])) - e(ε * (E3[:, b] - E3[:, a])) +
                    e(-ε * (E3[:, a] + E3[:, b]))) / (4ε^2) for a in 1:3, b in 1:3]
            g = l.nodeA.globalID[4:6]
            @test norm(fa) > 0 && isapprox(Matrix(H[g, g]), Hfd;   # one link per master here
                                           rtol = 1e-6, atol = 1e-6 * norm(fa) * norm(r))
        end
        # the P-Δ term's Jacobian in u and its seed term, against central differences
        u0 = m.u .+ 1e-3 .* [sin(0.3k) for k in 1:m.nDOFs]
        F = m._P .- m._Pf
        Hu(u) = Asap._link_kg_state(m, u, m.S * u .- F, m.S)[1]
        _, Jn = Asap._link_kg_state(m, u0, m.S * u0 .- F, m.S)
        δ = 1e-6 * maximum(abs, u0)
        Jfd = reduce(hcat, [(Hu(u0 .+ δ .* (1:m.nDOFs .== k)) .- Hu(u0 .- δ .* (1:m.nDOFs .== k))) ./ 2δ
                            for k in 1:m.nDOFs])
        @test norm(Jfd) > 0 && isapprox(Matrix(Jn - m.S), Jfd; rtol = 1e-7)
        l = m.links[5]                                   # the brace link: r with a vertical part
        s = ParameterSeed(nodes = [l.nodeB => (0.3, -0.2, 0.5)])
        v = [cos(1.1k) for k in 1:m.nDOFs] .* maximum(abs, F)     # −∂_p c at the slaves (rhs on entry)
        v[[d for ll in m.links for d in ll.nodeA.globalID[4:6]]] .= 0
        rhs = Asap._link_kg_rhs!(copy(v), m, m.S * u0 .- F, u0, Asap._SeedIndex(s)) .- v
        p0 = l.nodeB.position
        Hp(t) = (l.nodeB.position = p0 .+ t .* (0.3, -0.2, 0.5);
                 Asap._link_kg_state(m, u0, m.S * u0 .- F .- t .* v, m.S)[1])
        dfd = (Hp(1e-6) .- Hp(-1e-6)) ./ 2e-6
        l.nodeB.position = p0
        @test norm(dfd) > 0 && isapprox(rhs, -dfd; rtol = 1e-7)
        # buckling_tangent's mode terms: φᵀHφ's derivative in c (ew) and in each offset (v),
        # with a generic φ (a buckling mode of this frame turns its masters nearly ⊥ r)
        Φ = reshape([sin(0.7k) + 0.3 for k in 1:m.nDOFs], :, 1)
        lk = Asap._link_kg_modes(m, m.u, Φ, [1])
        qH(cc) = (Hc = Asap._link_kg(m, cc); dot(Φ[:, 1], Hc * Φ[:, 1]))
        w = [cos(0.4k) for k in 1:m.nDOFs]
        @test isapprox(dot(lk.ew[:, 1], w), (qH(c .+ 1e2 .* w) - qH(c .- 1e2 .* w)) / 2e2; rtol = 1e-8)   # linear in c: a large step is exact
        for (k, l) in enumerate(m.links)
            p0 = l.nodeB.position
            dr = (0.2, -0.7, 0.4)
            qr(t) = (l.nodeB.position = p0 .+ t .* dr; x = qH(c); l.nodeB.position = p0; x)
            @test isapprox(sum(lk.v[1][k] .* dr), (qr(1e-6) - qr(-1e-6)) / 2e-6;
                           rtol = 1e-6, atol = 1e-9 * abs(qH(c)))
        end
    end

    @testset "Q2: a hinged link (rotations released) against the stiff-stub oracle (A-777)" begin
        # the B1 link releases θy, θz; its stubs release the bending rotations at the slave end
        λl = solve_buckling!(_lt_model().m; n = 2).load_factors[1]
        λr = solve_buckling!(_lt_model(; hinge = false).m; n = 2).load_factors[1]
        λs = [solve_buckling!(_lt_model(; links = false, stubE = E).m; n = 2).load_factors[1] for E in (2e11, 2e12)]
        @test 8 < (λs[1] - λl) / (λs[2] - λl) < 12                   # converging as 1/E
        λ∞ = (10λs[2] - λs[1]) / 9
        @test abs(λ∞ - λl) < abs(λs[2] - λl) / 4
        @test abs(λl / λr - 1) > 100 * abs(λs[2] / λ∞ - 1)           # the hinge matters beyond the oracle's own error
        # the P-Δ state's displacements, on the nodes both frames share
        ml = _lt_model().m
        solve_pdelta!(ml; tol = 1e-13, max_iter = 200)
        k = [d for n in ml.nodes[1:6] for d in n.globalID]
        us = map((2e11, 2e12)) do E
            ms = _lt_model(; links = false, stubE = E).m
            solve_pdelta!(ms; tol = 1e-13, max_iter = 200)
            ms.u[k]
        end
        @test 8 < norm(us[1] - ml.u[k]) / norm(us[2] - ml.u[k]) < 12
        @test norm((10us[2] - us[1]) / 9 - ml.u[k]) < norm(us[2] - ml.u[k]) / 4
    end

    @testset "Q2: assemble_geometric_stiffness(model; state) on a linked model (A-765)" begin
        m = _lt_model().m
        solve!(m)
        @test_throws "pass `state = :first_order`" assemble_geometric_stiffness(m)
        @test_throws "must be :first_order or :pdelta" assemble_geometric_stiffness(m; state = :linear)
        K0 = Asap._assemble_geometric_stiffness(m, false)
        H1 = Asap._first_order_link_kg(m)                                  # the buckling path's term
        @test nnz(dropzeros(H1)) > 0 && assemble_geometric_stiffness(m; state = :first_order) == K0 + H1
        # :pdelta at the converged state: one solve with this K_G reproduces u (its fixed point)
        solve_pdelta!(m; tol = 1e-13, max_iter = 200)
        Kg = assemble_geometric_stiffness(m; state = :pdelta)
        G, d = m._T.G, setdiff(m.freeDOFs, m._T.dependent)
        Fp = m._P .- m._Pf .- Asap._pdelta_load_shift!(m, false)
        rr = (transpose(G) * ((m.S + Kg) * m.u .- Fp))[d]
        @test norm(rr) <= 1e-10 * norm((transpose(G) * Fp)[d])
        Kn = Asap._assemble_geometric_stiffness(m, false)                    # H is what closes it
        @test norm((transpose(G) * ((m.S + Kn) * m.u .- Fp))[d]) > 1e3 * norm(rr)
        # the state must be the one the model holds (critic, 21 Dec 2026)
        @test_throws "holds a solve_pdelta! state" assemble_geometric_stiffness(m; state = :first_order)
        solve!(m)
        @test_throws "holds a linear solve's state" assemble_geometric_stiffness(m; state = :pdelta)
        # A-778: after an elements-only post-process a linear solve exists; the message must not say there is none
        Asap.post_process!(m; targets = :elements)
        @test_throws "reactions were not written" assemble_geometric_stiffness(m; state = :first_order)
        @test_throws "reactions were not written" assemble_geometric_stiffness(m; state = :pdelta)
        # unlinked: unchanged, state ignored
        mu = _lt_model(; links = false).m
        solve!(mu)
        @test assemble_geometric_stiffness(mu) == assemble_geometric_stiffness(mu; state = :pdelta)
    end

    @testset "Q2: a zero-length link (A-765, A-771)" begin
        # Two columns and a beam; the beam's left end S is tied to the column top C it
        # coincides with (r = 0: H = 0, critic 21 Dec 2026: it was NaN). Oracle: the same frame
        # with the beam framing into C directly.
        sec = Section(; A = 1e-2, E = 200e9, G = 77e9, Iz = 8e-5, Iy = 8e-5, J = 1e-6, ρ = 0.0)
        function frame(linked)
            a0 = Node([0.0, 0.0, 0.0], :fixed); b0 = Node([0.5, 0.0, 0.0], :fixed)
            C = Node([0.0, 0.0, 3.0], :free); T = Node([0.5, 0.0, 3.0], :free)
            S = linked ? Node([0.0, 0.0, 3.0], :free) : C
            els = Element[Element(a0, C, sec), Element(b0, T, sec), Element(S, T, sec)]
            loads = AbstractLoad[NodeForce(S, [1e3, 0.0, -2e5]), NodeForce(T, [0.0, 0.0, -2e5])]
            m = Model(linked ? [a0, b0, C, S, T] : [a0, b0, C, T], els, loads)
            linked && push!(m.links, RigidLink(C, S))
            process!(m)
            return m, els, S
        end
        (ml, elsl, S), (mm, _, _) = frame(true), frame(false)
        solve!(ml)
        @test all(isfinite, nonzeros(assemble_geometric_stiffness(ml; state = :first_order)))
        rl, rm = solve_buckling!(ml; n = 2), solve_buckling!(mm; n = 2)
        @test isapprox(rl.load_factors, rm.load_factors; rtol = 1e-10)
        solve_pdelta!(ml; tol = 1e-13, max_iter = 200); solve_pdelta!(mm; tol = 1e-13, max_iter = 200)
        @test isapprox(ml.u[ml.nodes[3].globalID], mm.u[mm.nodes[3].globalID]; rtol = 1e-9)
        # the tangents: a section seed runs; a seed moving S off C is refused (H has no
        # derivative at r = 0)
        sec_seed = ParameterSeed(frames = [elsl[1] => (; Iz = 1.0)])
        @test all(isfinite, pdelta_tangent(ml, ml.u, [sec_seed]))
        @test_throws "A-771" pdelta_tangent(ml, ml.u, [ParameterSeed(nodes = [S => (1.0, 0.0, 0.0)])])
        r = solve_buckling!(ml; n = 2)
        @test_throws "A-771" buckling_tangent(ml, factor_stiffness(ml), ml.u, r, [1],
                                              [ParameterSeed(nodes = [S => (1.0, 0.0, 0.0)])])
    end
end
