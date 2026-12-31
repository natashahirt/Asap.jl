#=
Buckling and P-Δ: known answers and exact properties
====================================================

What Asap provides (src/Nonlinear)
- local_geometric_stiffness: for the Bernoulli–Euler sections used here (Φ = 0) the
  consistent (cubic-Hermite) beam geometric stiffness (P/L)·[6/5, L/10, 2L²/15, −L²/30]
  in both bending planes (Timoshenko sections: test_timoshenko_geometric_stiffness.jl), with the
  axial force P = −forces[1] from the last linear post-process.
- solve_buckling!: linear static solve for N, then the eigenproblem
  (K + λ Kg) φ = 0 (solved as eig(K⁻¹(−Kg)), λ = 1/μ).
- solve_pdelta!: iterates (K + Kg(N_k)) u_{k+1} = F, re-reading N from the
  post-processed element forces, until ‖Δu‖/‖u‖ < tol. It is a linearised
  (small-displacement) second-order analysis: N is computed from the linear
  local stiffness, so for a member whose axial force does not depend on the
  lateral load (the cantilever below) the second iteration repeats the first and
  the method converges in exactly 2 iterations to (K + Kg(−P)) u = F. Since proposal
  0062 the frame Kg is the exact stiffness change ΔK(N) of the beam-column, so this is
  the exact beam-column solution at any mesh, one element included (before 0062 the
  cubic Kg converged to it as O(h⁴): error 3.5e-3 at P/Pe = 0.5, 5.6e-2 at 0.9 with one
  element).

Models. A column along global Z, restrained to one plane. With Asap's default
roll angle Ψ = π/2 a member along Z has local y = −X and local z = −Y, so
plane :x (ux, uz, θy free) bends about Iz and plane :y (uy, uz, θx free) bends
about Iy; Iz ≠ Iy so a plane mix-up shows. Plane :y exercises the w/θy block
of Kg, plane :x the v/θz block.

Closed forms (ENGINEERING JUDGMENT: classical results re-derived here)
- Euler loads: P_cr = π² E I / (K L)², K = 1 (pinned–pinned), 2 (fixed–free),
  0.5 (fixed–fixed), and for fixed–pinned K = π / z₁ with z₁ the first positive
  root of tan z = z (from EI w'''' + P w'' = 0 with w(0)=w'(0)=0,
  w(L)=w''(L)=0), computed in the test (z₁ = 4.4934, K = 0.6992).
- Cantilever beam-column, axial compression P and tip lateral load H,
  k = √(P/EI), deflection y(x), tip deflection δ = y(L):
    EI y'' = H (L − x) + P (δ − y)          (moment at x from the free end)
    y'' + k² y = [H (L − x) + P δ] / EI
    y = A cos kx + B sin kx + δ + H (L − x) / P
    y(0) = 0  → A = −δ − H L / P
    y'(0) = 0 → B k − H / P = 0 → B = H / (P k)
    y(L) = δ  → A cos kL + B sin kL = 0 → A = −B tan kL
    ⇒ δ = (H / (P k)) (tan kL − kL).
  First order: δ₀ = H L³ / (3 E I). With r = P/P_e, P_e = π²EI/(4L²),
  (kL)² = (π²/4) r and tan z − z = z³/3 + 2z⁵/15 + …, so
    δ/δ₀ = 1 + (π²/10) r + O(r²),
  whereas the amplifier 1/(1 − r) = 1 + r + O(r²): the two agree to a relative
  difference (1 − π²/10) r + O(r²) = 0.0130 r.

Tolerances (stated before the runs)
- Buckling: the consistent Kg with Hermite cubics is a Rayleigh–Ritz
  approximation, so λ_FE ≥ λ_exact and falls with nested refinement; error
  O(h⁴): observed order between n = 8 and 16 in [3.7, 4.3]; at n = 32,
  relative error < 1e-5.
- P-Δ: for P < P_cr the total potential is convex, so a conforming Ritz
  solution under one point load has F·u_FE ≤ F·u_exact: δ_FE ≤ δ_exact and
  rises with refinement; O(h⁴), same order window; at n = 16 relative error
  < 1e-5 for r ≤ 0.9.
- Exact relations (linearity in H, P = 0 limit, scaling, mirror symmetry):
  RTOL = 1e-9 (dense/sparse solves of small well-conditioned systems; forward
  error ~cond·eps ≲ 1e-11 measured). P-Δ runs use tol = 1e-12 on the
  iteration so it does not limit these.
=#

using Test
using Asap
using LinearAlgebra
using Unitful

const _NX_E = 200e9
const _NX_G = 77e9
const _NX_A = 1.0e-2
const _NX_IX = 1.0e-4
const _NX_IY = 4.0e-5
const _NX_J = 1.0e-4
const _NX_RTOL = 1e-9

_nx_section(; E = _NX_E, Iz = _NX_IX, Iy = _NX_IY) =
    Section(; A = _NX_A, E = E, G = _NX_G, Iz = Iz, Iy = Iy, J = _NX_J, ρ = 7850.0)

"""Column along Z, `n` elements, length L, in plane :x or :y. `bc` ∈ (:pp, :free,
:pinned, :fixed) is the top condition; the base is clamped except for :pp (pinned).
Tip load (H lateral, −P axial). Returns (model, tip node)."""
function _nx_column(n, L, bc; plane = :x, sec = _nx_section(), P = 1.0e5, H = 0.0)
    lat = plane == :x ? 1 : 2          # lateral translation DOF
    rot = plane == :x ? 5 : 4          # in-plane rotation DOF
    inpl = fill(false, 6); inpl[lat] = true; inpl[3] = true; inpl[rot] = true
    nodes = Node[]
    for i in 0:n
        dofs = copy(inpl)
        if i == 0
            dofs = fill(false, 6)
            bc == :pp && (dofs[rot] = true)
        elseif i == n
            bc in (:pp, :pinned, :fixed) && (dofs[lat] = false)
            bc == :fixed && (dofs[rot] = false)
        end
        push!(nodes, Node(ustrip.(u"m", [0.0u"m", 0.0u"m", i * L / n * u"m"]), dofs))
    end
    els = [Element(nodes[i], nodes[i+1], sec) for i in 1:n]
    f = zeros(3); f[lat] = H; f[3] = -P
    model = Model(nodes, els, [NodeForce(nodes[end], ustrip.(u"N", f .* u"N"))])
    return model, nodes[end]
end

"""First positive root of tan z = z, i.e. of sin z − z cos z on (π, 3π/2), by bisection."""
function _nx_tan_root()
    f(z) = sin(z) - z * cos(z)
    a, b = π, 1.5π
    @assert f(a) > 0 && f(b) < 0
    for _ in 1:200
        c = (a + b) / 2
        f(c) > 0 ? (a = c) : (b = c)
    end
    return (a + b) / 2
end

"""Tip lateral deflection from solve_pdelta! (tol 1e-12)."""
function _nx_pdelta_tip(n, L, P, H; plane = :x, sec = _nx_section())
    model, tip = _nx_column(n, L, :free; plane, sec, P, H)
    res = solve_pdelta!(model; max_iter = 50, tol = 1e-12)
    return model.u[tip.globalID[plane == :x ? 1 : 2]], res, model
end

@testset "Buckling: Euler loads and exact properties" begin
    L = 4.0
    z1 = _nx_tan_root()
    @test abs(z1 - 4.4934) < 1e-4
    @test abs(tan(z1) - z1) / z1 < 1e-9
    cases = ((:pp, 1.0), (:free, 2.0), (:pinned, π / z1), (:fixed, 0.5))
    meshes = (2, 4, 8, 16, 32)
    P_ref = 1.0e5
    for (bc, K) in cases, plane in (:x, :y)
        @testset "$bc, plane $plane (K = $(round(K, digits = 4)))" begin
            I_b = plane == :x ? _NX_IX : _NX_IY
            P_cr = π^2 * _NX_E * I_b / (K * L)^2
            e = Float64[]
            for n in meshes
                model, _ = _nx_column(n, L, bc; plane, P = P_ref)
                res = solve_buckling!(model; n = 2)
                push!(e, res.load_factors[1] * P_ref / P_cr - 1)
            end
            println("Buckling $bc plane $plane, P_FE/P_cr − 1 for n = $meshes: ",
                    join(map(x -> string(round(x, sigdigits = 4)), e), "  "))
            # Exact at every n (0062 §4, §9 T3): measured |e| ≤ 1.3e-10 (n = 32, where ‖K‖ is
            # dominated by EA/h and the roots are polished at the rounding of K(λ)); bound
            # ENGINEERING JUDGMENT. Before 0062 the cubic pencil converged from above as h⁴.
            @test all(abs.(e) .< 1e-9)
        end
    end

    @testset "Scaling P_cr ∝ E I / L²" begin
        λ(; n = 8, L = L, sec = _nx_section()) =
            solve_buckling!(_nx_column(n, L, :free; sec, P = P_ref)[1]; n = 1).load_factors[1]
        λ0 = λ()
        @test abs(λ(sec = _nx_section(E = 3_NX_E)) / (3λ0) - 1) < _NX_RTOL
        @test abs(λ(sec = _nx_section(Iz = 2_NX_IX)) / (2λ0) - 1) < _NX_RTOL
        @test abs(λ(L = 2L) / (λ0 / 4) - 1) < _NX_RTOL
    end

    # A square column (Iz = Iy) buckles in two planes at the same load: each λ is a double
    # eigenvalue. The non-symmetric eigen(K⁻¹(−Kg)) returned the second pair as a complex
    # conjugate pair whose real parts are the same vector, so modes 3 and 4 came out
    # identical and one mode was lost (snapshot `degenerate`, base 7d8b573). Every mode
    # must be an eigenvector, and the modes must be independent.
    @testset "double eigenvalues give independent modes" begin
        sq = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1.2e-5, Iy = 1.2e-5, J = 2e-5, ρ = 7850.0)
        nodes = [Node([0.0, 0.0, 0.0], :fixed); [Node([0.0, 0.0, z], :free) for z in (1.5, 3.0, 4.5)]]
        els = [Element(nodes[i], nodes[i + 1], sq) for i in 1:3]
        m = Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[4], [0.0, 0.0, -1.0e5])])
        Asap._first_order_state!(m, "test")
        res = solve_buckling!(m; n = 4)
        λ, Φ = res.load_factors, res.mode_shapes[m._freeDOFs, :]
        @test abs(λ[2] / λ[1] - 1) < 1e-12 && abs(λ[4] / λ[3] - 1) < 1e-12   # two double pairs
        # solve_buckling!'s problem: K(λ)φ = 0 of the exact element (0062 §4)
        prob = Asap._BucklingProblem(m)
        for i in 1:4
            Kλ = Asap._buckling_K(prob, λ[i])
            @test norm(Kλ * Φ[:, i]) <= 1e-10 * norm(prob.model.S[prob.free, prob.free] * Φ[:, i])
        end
        @test rank(Φ; rtol = 1e-8) == 4
    end
end

@testset "P-Δ: cantilever beam-column" begin
    L = 4.0
    H = 1.0e3
    EI = _NX_E * _NX_IX
    P_e = π^2 * EI / (4L^2)
    δ0 = H * L^3 / (3EI)
    δ_exact(P) = (k = sqrt(P / EI); H / (P * k) * (tan(k * L) - k * L))

    @testset "convergence to (H/(Pk))(tan kL − kL)" begin
        meshes = (1, 2, 4, 8, 16, 32)
        for r in (0.1, 0.5, 0.9)
            P = r * P_e
            e = Float64[]
            for n in meshes
                δ, res, _ = _nx_pdelta_tip(n, L, P, H)
                @test res.iterations == 2     # N does not depend on H here
                push!(e, δ / δ_exact(P) - 1)
            end
            println("P-Δ r = P/Pe = $r (δ_exact/δ0 = $(round(δ_exact(P) / δ0, sigdigits = 6))), ",
                    "δ_FE/δ_exact − 1 for n = $meshes: ", join(map(x -> string(round(x, sigdigits = 4)), e), "  "))
            # Exact at every n (0062 §2.1): measured |e| ≤ 2.3e-10 (r = 0.9, n = 32, where the
            # amplification is 9.9); bound ENGINEERING JUDGMENT. Before 0062 the cubic K_G
            # converged from below as h⁴ (3.5e-3 at r = 0.5, one element).
            @test all(abs.(e) .< 1e-9)
        end
    end

    @testset "plane :y (Iy, w/θy block of Kg) gives the same closed form" begin
        EIy = _NX_E * _NX_IY
        P = 0.5 * π^2 * EIy / (4L^2)
        k = sqrt(P / EIy)
        δy, _, _ = _nx_pdelta_tip(16, L, P, H; plane = :y)
        @test abs(δy / (H / (P * k) * (tan(k * L) - k * L)) - 1) < 1e-5
    end


    @testset "P → 0 limit is first order" begin
        δ, _, _ = _nx_pdelta_tip(4, L, 0.0, H)
        @test abs(δ / δ0 - 1) < _NX_RTOL                  # cubic elements are exact for P = 0
        r = 1e-6
        δ, _, _ = _nx_pdelta_tip(4, L, r * P_e, H)
        @test 0 < δ / δ0 - 1 < 2r
    end

    @testset "small P/Pe: slope π²/10 and the 1/(1 − P/Pe) amplifier" begin
        r = 1e-3
        δ, _, _ = _nx_pdelta_tip(16, L, r * P_e, H)
        slope = (δ / δ0 - 1) / r
        @test abs(slope - π^2 / 10) < 2r                 # O(r) remainder: 0.986 r
        for r in (0.01, 0.1)
            δ, _, _ = _nx_pdelta_tip(16, L, r * P_e, H)
            amp = 1 / (1 - r)
            rel = (amp - δ / δ0) / amp
            println("P-Δ r = $r: δ/δ0 = $(round(δ / δ0, sigdigits = 8)), 1/(1−r) = $(round(amp, sigdigits = 8)), rel. diff = $(round(rel, sigdigits = 4))")
            @test 0.010r < rel < 0.015r                  # (1 − π²/10) r = 0.0130 r
        end
    end

    @testset "linear in H at fixed P; no superposition across P and H" begin
        P = 0.5P_e
        _, _, m0 = _nx_pdelta_tip(8, L, P, 0.0)
        _, _, m1 = _nx_pdelta_tip(8, L, P, H)
        _, _, m3 = _nx_pdelta_tip(8, L, P, -3H)
        _, _, mH = _nx_pdelta_tip(8, L, 0.0, H)
        d1 = m1.u - m0.u
        d3 = m3.u - m0.u
        @test norm(d3 + 3d1) / norm(3d1) < _NX_RTOL       # linear (and odd) in H
        # Superposition of the P-only and H-only solutions fails by the
        # amplification: the H part at P is δ_exact/δ0 times the H-only part.
        tipdof = m1.nodes[end].globalID[1]
        ratio = d1[tipdof] / mH.u[tipdof]
        @test abs(ratio / (δ_exact(P) / δ0) - 1) < 1e-5
        @test norm(m1.u - (m0.u + mH.u)) / norm(mH.u) > 0.9
    end

    @testset "reported amplification is the tip-drift ratio" begin
        # Regression: amplification used max|u| over ALL DOFs. Here the axial
        # shortening (3.1 mm) exceeds the tip drift (1.1 mm) and does not
        # amplify, so it reported 1.0 while the drift is amplified 1.986×. It is
        # now the largest lateral (X, Y) translation, second / first order. The
        # cubic first-order tip drift is exact, and the n = 8 second-order error
        # is 1.0e-6 (table above), so 1e-5 holds with margin.
        P = 0.5P_e
        δ, res, _ = _nx_pdelta_tip(8, L, P, H)
        @test abs(δ / δ0 - δ_exact(P) / δ0) < 1e-4
        @test abs(res.amplification - δ / δ0) < 1e-5
        @test abs(res.amplification / (δ_exact(P) / δ0) - 1) < 1e-5
    end

    @testset "amplification is NaN when the first-order run has no sway" begin
        # Axial load only: no lateral translation at first order, so the ratio
        # is undefined. NaN, not 1.0, so it cannot be read as "no P-Δ effect".
        _, res, _ = _nx_pdelta_tip(8, L, 0.5P_e, 0.0)
        @test isnan(res.amplification)
    end

    @testset "a model with no free DOFs throws (A-955)" begin
        # Was PDeltaResult(0, NaN); aligned with modal_analysis and solve_buckling!,
        # which throw ArgumentError (register A-955, 0067 R-2 (i)).
        a = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        b = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 3.0u"m"]), :fixed)
        m = Model([a, b], [Element(a, b, _nx_section())], [NodeForce(b, ustrip.(u"N", [1.0e3, 0.0, -1.0e5] .* u"N"))])
        err = try solve_pdelta!(m); nothing catch e; e end
        @test err isa ArgumentError && occursin("solve_pdelta!: the model has no free DOFs", err.msg)
    end

    @testset "no-sway guard holds on a tall symmetric frame (round-off sway)" begin
        # Regression (critic, 3 Dec 2026): a 30-storey 2×2-bay frame, columns in
        # 10 elements, A = 1 m², gravity only. Round-off sway reaches 1.4e-12 of
        # the vertical translation, which passed the old 1e-12 guard and gave
        # amplification = 0.54 (noise over noise). Must be NaN.
        E = 200e9u"Pa"; G = 77e9u"Pa"
        col = Section(; A = 1.0, E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = 3e-4, Iy = 1e-4, J = 5e-6, ρ = 7850.0)
        bm = Section(; A = 0.02, E = ustrip(u"Pa", E), G = ustrip(u"Pa", G), Iz = 5e-4, Iy = 2e-4, J = 8e-6, ρ = 7850.0)
        ns, nb, nsub, P = 30, 2, 10, 200e3
        nodes = Node[]; els = Element[]; loads = NodeForce[]
        top = Dict{NTuple{3, Int}, Node}()
        for i in 0:nb, j in 0:nb
            n = Node(ustrip.(u"m", [6.0i * u"m", 6.0j * u"m", 0.0u"m"]), :fixed)
            push!(nodes, n); top[(i, j, 0)] = n
        end
        for s in 1:ns, i in 0:nb, j in 0:nb
            prev = top[(i, j, s - 1)]
            for k in 1:nsub
                n = Node(ustrip.(u"m", [6.0i * u"m", 6.0j * u"m", (3.5(s - 1) + 3.5k / nsub) * u"m"]), :free)
                push!(nodes, n); push!(els, Element(prev, n, col)); prev = n
            end
            top[(i, j, s)] = prev
            push!(loads, NodeForce(prev, ustrip.(u"N", [0.0u"N", 0.0u"N", -P * u"N"])))
        end
        for s in 1:ns, i in 0:nb, j in 0:nb
            i < nb && push!(els, Element(top[(i, j, s)], top[(i + 1, j, s)], bm))
            j < nb && push!(els, Element(top[(i, j, s)], top[(i, j + 1, s)], bm))
        end
        res = solve_pdelta!(Model(nodes, els, loads); max_iter = 50, tol = 1e-10)
        @test isnan(res.amplification)
    end
end

# -----------------------------------------------------------------------------
# Symmetric portal: sway buckling and P-Δ mirror symmetry
# -----------------------------------------------------------------------------

"""Portal in XZ (columns along Z at x = 0, W; beam at z = h), `n` elements per
member, free DOFs ux, uz, θy, bases clamped. Columns bend about Iz (local y = −X)
and the beam about Iz (local y = Z)."""
function _nx_portal(n, loads; W = 6.0, h = 4.0)
    inpl = [true, false, true, false, true, false]
    pt(x, z) = [x * u"m", 0.0u"m", z * u"m"]
    left = [Node(ustrip.(u"m", pt(0.0, i * h / n)), i == 0 ? fill(false, 6) : copy(inpl)) for i in 0:n]
    right = [Node(ustrip.(u"m", pt(W, i * h / n)), i == 0 ? fill(false, 6) : copy(inpl)) for i in 0:n]
    beam_int = [Node(ustrip.(u"m", pt(i * W / n, h)), copy(inpl)) for i in 1:n-1]
    nodes = vcat(left, right, beam_int)
    beam = vcat(left[end], beam_int, right[end])
    sc = _nx_section(); sb = _nx_section(Iz = 2.0e-4, Iy = 5.0e-5)
    els = vcat([Element(left[i], left[i+1], sc) for i in 1:n],
               [Element(right[i], right[i+1], sc) for i in 1:n],
               [Element(beam[i], beam[i+1], sb) for i in 1:n])
    model = Model(nodes, els, loads(left[end], right[end]))
    return model, nodes, left[end], right[end]
end

"""Mirror about x = W/2 on the full DOF vector (see test_dynamics_exact.jl)."""
function _nx_mirror(model, nodes; W = 6.0)
    S = zeros(model.nDOFs, model.nDOFs)
    pos(nd) = collect(nd.position)  # m
    sgn = [-1.0, 1.0, 1.0, 1.0, -1.0, -1.0]
    for nd in nodes
        p = pos(nd)
        partner = only(filter(q -> norm(pos(q) - [W - p[1], p[2], p[3]]) < 1e-9, nodes))
        for d in 1:6
            S[nd.globalID[d], partner.globalID[d]] = sgn[d]
        end
    end
    return S
end

@testset "Symmetric portal: sway buckling and P-Δ symmetry" begin
    P = 1.0e6
    gravity(l, r) = [NodeForce(l, ustrip.(u"N", [0.0, 0.0, -P] .* u"N")), NodeForce(r, ustrip.(u"N", [0.0, 0.0, -P] .* u"N"))]

    @testset "buckling modes are symmetric or antisymmetric; mode 1 sways" begin
        model, nodes, l, r = _nx_portal(4, gravity)
        res = solve_buckling!(model; n = 4)
        S = _nx_mirror(model, nodes)
        @test minimum(diff(res.load_factors)) / res.load_factors[1] > 1e-3
        for i in 1:length(res.load_factors)
            φ = res.mode_shapes[:, i]
            s = sign(dot(S * φ, φ))
            @test norm(S * φ - s * φ) / norm(φ) < 1e-8   # eigenvectors of a non-symmetric eig; ~cond·eps
            i == 1 && @test s == -1
        end
        φ1 = res.mode_shapes[:, 1]
        @test abs(φ1[l.globalID[1]] - φ1[r.globalID[1]]) / abs(φ1[l.globalID[1]]) < 1e-8
        println("Portal buckling factors: ", round.(res.load_factors, sigdigits = 6))
    end

    @testset "P-Δ: H at the left corner mirrors −H at the right corner" begin
        H = 2.0e4
        la(l, r) = vcat(gravity(l, r), NodeForce(l, ustrip.(u"N", [H, 0.0, 0.0] .* u"N")))
        lb(l, r) = vcat(gravity(l, r), NodeForce(r, ustrip.(u"N", [-H, 0.0, 0.0] .* u"N")))
        ma, nodes, _, _ = _nx_portal(4, la)
        mb, _, _, _ = _nx_portal(4, lb)
        ra = solve_pdelta!(ma; max_iter = 50, tol = 1e-12)
        rb = solve_pdelta!(mb; max_iter = 50, tol = 1e-12)
        S = _nx_mirror(ma, nodes)
        @test norm(mb.u - S * ma.u) / norm(ma.u) < _NX_RTOL
        # Linearity in H is NOT exact for the portal: the overturning moment
        # changes the column axial forces (±) and so Kg. Report its size only.
        m2, _, _, _ = _nx_portal(4, (l, r) -> vcat(gravity(l, r), NodeForce(l, ustrip.(u"N", [2H, 0.0, 0.0] .* u"N"))))
        m0, _, _, _ = _nx_portal(4, gravity)
        solve_pdelta!(m2; max_iter = 50, tol = 1e-12)
        solve_pdelta!(m0; max_iter = 50, tol = 1e-12)
        dev = norm((m2.u - m0.u) - 2(ma.u - m0.u)) / norm(2(ma.u - m0.u))
        println("Portal P-Δ: deviation from linearity in H (H → 2H) = ", round(dev, sigdigits = 3))
    end
end
