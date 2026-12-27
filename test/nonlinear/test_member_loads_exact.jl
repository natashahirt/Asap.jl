#=
Member loads on the exact element (proposal 0062 piece 3: T10, T4 with member loads, Q2)
======================================================================================

T10. The fixed-end forces Q(N) (§2.6, A.9) and the in-span field D(x) (§2.7, A.10) of
`src/Nonlinear/member_loads.jl` against the BigFloat ODE oracle (`stability_oracle.jl`:
the first-order system y = (v, ψ, V, M) integrated by matrix exponential over the cuts of
the load, constants by a linear solve; independent of A.2 and of the Stumpff forms):
- one plane: point, uniform, partial linear and couple loads, a segment 1e-3 of the span,
  Bernoulli–Euler and Φ = 0.3, 2, N from −0.9 of the first clamped load to +50 P_E with
  points on both sides of the series switches (|z| = 1 for the constants, |w| = 4 for the
  Stumpff series of a segment);
- the element: every release, both planes, the three load types of Asap (`PointLoad`,
  `LineLoad`, `TributaryLoad` with a moment profile), released ends condensed in BigFloat;
- the field: the same elements with arbitrary end displacements, stations on and between
  the load breakpoints.
Pass: 1e-12 of the load's scale (forces, moments/L). The uniform-load closed form of A.9,
Q = (−qL/2, −qαL²h/4, −qL/2, +qαL²h/4) with h from the kernel of piece 1, and N → 0 against
the first-order kernels (`q(load)`, `_deflections!`; Timoshenko shear correction included).

T4 (member-load part). AISC 360-16 Commentary Figs. C-C2.2 (Case 1, simply supported,
uniform load) and C-C2.3 (Case 2, cantilever, lateral tip load), PDF p. 347, read from the
page render; W14×48 from the AISC Steel Construction Manual 14th ed. Table 1-1 (PDF
pp. 35–36: A = 14.1 in², d = 13.8 in, t_w = 0.340 in, I_x = 484 in⁴); E = 29,000 ksi (the
figures), G = 11,200 ksi (AISC 360-16 §E4). One element per member. Pass: the Commentary's
own tolerances (moments 3 %, deflections 5 %, p. 347) against the bracketed values (no shear,
Bernoulli–Euler) and the plain values (with shear, shear area d·t_w: ENGINEERING JUDGMENT,
the Commentary does not state its shear form); and, tighter, the BigFloat ODE solution of
the same member to 1e-8.

Q2. The axial force of a member with an axial member load is the most compressive end
value, independent of the node order (0062 Q2, user decision 17 Dec 2026): a column with
its self-weight as a `LineLoad`, drawn both ways, gives the same P-Δ state; its base
reactions balance the nodal and member loads (statics).
=#

using Test
using Asap
using Asap: ElementInternalForces   # internal (0067: not exported)
using LinearAlgebra
using Unitful

setprecision(BigFloat, 256) do
@isdefined(oracle_plane) || include(joinpath(@__DIR__, "stability_oracle.jl"))
end

_ml_release(::Asap.ElementLoad{R}) where {R} = R
_ml_rel(R) = (R <: Union{Asap._FreeFixedBending, Asap.FreeFree, Asap.Joist},
              R <: Union{Asap._FixedFreeBending, Asap.FreeFree, Asap.Joist})

"""The pieces of `load` in plane `p` (1: x–y, 2: x–z), as `oracle_plane_loads` takes them."""
function _ml_pieces(load, p)
    el = load.element
    out = Any[]
    Asap._foreach_load_piece(load, el.length, view(el.R, 1:3, 1:3)) do k, xa, xb, ya, yb, za, zb
        push!(out, p == 1 ? (k, xa, xb, ya, yb) : (k, xa, xb, za, zb))
    end
    return out
end

"""Plane data of a processed element: (EI, S) per plane (S = Inf for Bernoulli–Euler)."""
function _ml_plane(el, p)
    s = el.section
    EI = p == 1 ? s.E * s.Iz : s.E * s.Iy
    S = isfinite(s.Ay) ? (p == 1 ? s.G * s.Ay : s.G * s.Az) : Inf
    return EI, S
end

"""The oracle's local fixed-end forces of `loads` (12, slots of `q`) at N, released rotations
condensed in BigFloat; axial and torsion slots from the first-order kernel (they do not
depend on N)."""
function _ml_oracle_q(loads, el::Asap.Element{R}, N) where {R}
    L = el.length
    q = zeros(12)
    for ld in loads
        q1 = Asap._released_fef(R, Tuple(Asap.q_local(ld)), L, Asap._shear_params(el)...)
        for i in (1, 4, 7, 10); q[i] += q1[i]; end
    end
    for p in 1:2
        EI, S = _ml_plane(el, p)
        K, _ = oracle_plane(EI, S, N, L)
        Q, _ = oracle_plane_loads(EI, S, N, L, reduce(vcat, [_ml_pieces(ld, p) for ld in loads]))
        for (c, on) in zip((2, 4), _ml_rel(R))
            on || continue
            Q = Q - K[:, c] * Q[c] / K[c, c]
            K = condense4(K, c); Q[c] = 0
        end
        sl, sg = p == 1 ? ((2, 6, 8, 12), (1, 1, 1, 1)) : ((3, 5, 9, 11), (1, -1, 1, -1))
        for i in 1:4; q[sl[i]] += sg[i] * Float64(Q[i]); end
    end
    return q
end

"""The oracle's local deflections (Dy, Dz) at `xs` of `el` with member-line end displacements
`ul` (12, local) under `loads` at N: released rotations from K(N)d + Q = 0 in BigFloat."""
function _ml_oracle_field(loads, el::Asap.Element{R}, N, ul, xs) where {R}
    L = el.length
    out = Vector{Float64}[]
    for p in 1:2
        EI, S = _ml_plane(el, p)
        pcs = reduce(vcat, [_ml_pieces(ld, p) for ld in loads])
        K, _ = oracle_plane(EI, S, N, L)
        Q, _ = oracle_plane_loads(EI, S, N, L, pcs)
        d = big.(p == 1 ? [ul[2], ul[6], ul[8], ul[12]] : [ul[3], -ul[5], ul[9], -ul[11]])
        rel = [c for (c, on) in zip((2, 4), _ml_rel(R)) if on]
        if !isempty(rel)
            fr = setdiff(1:4, rel)
            d[rel] = -K[rel, rel] \ (K[rel, fr] * d[fr] + Q[rel])
        end
        push!(out, Float64.(oracle_plane_loads(EI, S, N, L, pcs; d = d, stations = xs)[2]))
    end
    return out
end

const _ML_BE = Section(; A = 8e-3, E = 200e9, G = 77e9, Iz = 6e-5, Iy = 2.5e-5, J = 3e-6, ρ = 7850.0)
const _ML_TI = Section(; A = 8e-3, E = 200e9, G = 77e9, Iz = 6e-5, Iy = 2.5e-5, J = 3e-6, ρ = 7850.0,
                       Ay = 2.5e-4, Az = 4e-4)                       # Φ ≈ 0.5, 0.14 at L = 3.9 m
const _ML_AX = [3.0, 1.5, 2.0] / norm([3.0, 1.5, 2.0])
_ml_perp(m) = Tuple(collect(m) - dot(collect(m), _ML_AX) * _ML_AX)  # no torque (FreeFree)

"""A skew member with one load of each type (a moment profile on the TributaryLoad)."""
function _ml_member(rel, sec)
    nodes = [Node([0.0, 0, 0], :fixed), Node([3.0, 1.5, 2.0], :fixed)]
    el = Element(nodes..., sec; release = rel)
    loads = [PointLoad(el, 0.37, [1e4, -2e4, 3e4]), LineLoad(el, [2e3, -5e3, 1e3]),
             TributaryLoad(el, [0.0, 0.3, 0.8, 1.0], [1.0, 2.0, 0.5, 1.5], 1e4, (0.6, -0.48, 0.64);
                           moment_positions = [0.1, 0.6, 0.9],
                           moments = _ml_perp.([(0.2, -0.1, 0.3), (0.5, 0.2, -0.4), (-0.1, 0.3, 0.2)]))]
    m = Model(nodes, Element[el], Asap.AbstractLoad[loads...])
    process!(m)
    return el, loads
end

const _ML_RELEASES = (:fixedfixed, :freefixed, :fixedfree, :freefree, :joist, :freefixed_torsion,
                      :fixedfree_torsion)
_ml_scale(q, L) = maximum(abs, q[[2, 3, 8, 9]]) + maximum(abs, q[[5, 6, 11, 12]]) / L
_ml_err(a, b, L) = maximum(abs, (a - b) .* [1, 1, 1, 1, 1 / L, 1 / L, 1, 1, 1, 1, 1 / L, 1 / L])

@testset "0062 piece 3: member loads on the exact element" begin
    @testset "T10 plane: Q(N) vs the BigFloat ODE oracle" begin
        EI, L = 2.1e11 * 8.0e-6, 4.0
        PE = π^2 * EI / L^2
        loads = ([(1, 0.0, L, -1e4, -1e4)], [(0, 1.3, 1.3, 2.5e4, 0.0)], [(1, 0.7, 3.1, -3e3, 8e3)],
                 [(2, 0.0, L, 5e3, 5e3)], [(2, 0.4, 2.9, -2e3, 7e3)], [(1, 0.0, 1e-3, 1e4, 2e4)],
                 [(0, 0.0, 0.0, 1e4, 0.0), (0, L, L, -1e4, 0.0), (1, 2.0, 2.0 + 1e-9, 1.0, 3.0)])
        # z = −NL²/(4EI) (BE): |z| = 1 at N/PE = ∓4/π² ≈ ∓0.405; a segment's Stumpff argument
        # z·h² reaches 4 on the whole span at |z| = 4 (N/PE ≈ ∓1.62)
        ratios = (-3.5, -1.62, -1.6, -0.41, -0.40, -1e-3, -1e-9, 0.0, 1e-9, 1e-3, 0.40, 0.41,
                  1.6, 1.62, 3.0, 50.0)
        worst = 0.0
        for Φ in (0.0, 0.3, 2.0), pcs in loads, r in ratios
            S = Φ == 0 ? Inf : 12EI / (Φ * L^2)
            N = r * PE
            p = Asap._load_plane(EI, L, Φ, N)
            r < 0 && -N >= 0.9 * 4PE / (1 + 4PE / S) && continue        # stay below the clamped pole
            Q = (0.0, 0.0, 0.0, 0.0)
            for (k, xa, xb, wa, wb) in pcs
                Q = k == 0 ? Q .- wa .* Asap._plane_Hv(p, 2xa / L - 1) :
                             Q .+ Asap._plane_segment_Q(p, (xa + xb) / L - 1, (xb - xa) / L, wa, wb, k == 2)
            end
            Qo = Float64.(oracle_plane_loads(EI, S, N, L, pcs)[1])
            sc = sum(pc -> pc[1] == 0 ? abs(pc[4]) : (pc[3] - pc[2]) * max(abs(pc[4]), abs(pc[5])) *
                                                       (pc[1] == 2 ? 1 / L : 1), pcs)
            e = max(maximum(abs, collect(Q)[[1, 3]] - Qo[[1, 3]]), maximum(abs, collect(Q)[[2, 4]] - Qo[[2, 4]]) / L) / sc
            worst = max(worst, e)
            @test e <= 1e-12
        end
        @info "T10 plane: largest error / load scale" worst
    end

    @testset "T10 plane: the uniform-load closed form of A.9 (h from piece 1)" begin
        EI, L, q = 2.1e11 * 8.0e-6, 4.0, -1e4
        PE = π^2 * EI / L^2
        for Φ in (0.0, 0.3), r in (-2.0, -0.3, -1e-6, 0.0, 0.5, 20.0)
            N = r * PE
            p = Asap._load_plane(EI, L, Φ, N)
            Q = Asap._plane_segment_Q(p, 0.0, 1.0, q, q, false)
            _, h, _ = Asap._stability_fhg(p.z)
            α = 1 / Asap._engesser_ratio(EI, L, Φ, N)
            @test collect(Q) ≈ [-q * L / 2, -q * α * L^2 * h / 4, -q * L / 2, q * α * L^2 * h / 4] rtol = 1e-13
        end
    end

    @testset "T10 element: $rel, $(isfinite(sec.Ay) ? "Timoshenko" : "Bernoulli–Euler")" for rel in _ML_RELEASES, sec in (_ML_BE, _ML_TI)
        el, loads = _ml_member(rel, sec)
        L = el.length
        PE = π^2 * sec.E * sec.Iy / L^2
        for ld in loads
            q1 = Asap.q(ld)
            sc = _ml_scale(q1, L)
            # N → 0: the first-order kernels (Timoshenko shear correction, carry-over)
            @test _ml_err(Asap._exact_q(ld, 0.0), q1, L) <= 1e-13 * sc
            for r in (-0.9, -0.3, 0.4, 20.0)
                @test _ml_err(Asap._exact_q(ld, r * PE), _ml_oracle_q((ld,), el, r * PE), L) <= 1e-12 * sc
            end
        end
    end

    @testset "T10 field: $rel, $(isfinite(sec.Ay) ? "Timoshenko" : "Bernoulli–Euler")" for rel in _ML_RELEASES[1:5], sec in (_ML_BE, _ML_TI)
        el, loads = _ml_member(rel, sec)
        L = el.length
        PE = π^2 * sec.E * sec.Iy / L^2
        ue = 1e-3 .* sin.(1:12)                                       # arbitrary end displacements
        xs = sort(vcat(collect(range(0, L, 11)), 0.37L))              # a station on the point load
        ul = el.R * ue
        for r in (-0.9, -0.3, 0.0, 0.4, 20.0)
            out = Asap._deflections_out(length(xs))
            Asap._deflections_exact!(out, el, ue, loads, xs, Asap._frame_scratch(), r * PE)
            o = _ml_oracle_field(loads, el, r * PE, ul, xs)
            sc = maximum(abs, vcat(o...))
            @test max(maximum(abs, out.Dy - o[1]), maximum(abs, out.Dz - o[2])) <= 1e-12 * sc
            if r == 0
                o1 = Asap._deflections_out(length(xs))
                Asap._deflections!(o1, el, ue, loads, xs, Asap._frame_scratch())
                @test max(maximum(abs, o1.Dy - o[1]), maximum(abs, o1.Dz - o[2])) <= 1e-12 * sc
            end
        end
    end

    @testset "T4: AISC 360-16 Figs. C-C2.2 and C-C2.3 at one element" begin
        inch, kip = 0.0254, 4448.2216152605                           # m, N (exact definitions)
        ksi = kip / inch^2
        L = 28 * 12 * inch                                            # 28 ft
        I, A, Aw = 484 * inch^4, 14.1 * inch^2, 13.8 * 0.340 * inch^2  # W14×48
        E, G = 29000ksi, 11200ksi
        w = 0.200 * kip / (12inch)                                    # 0.200 kip/ft
        H = 1.0kip
        sections = (Section(; A, E, G, Iz = I, Iy = I, J = 1.45inch^4, ρ = 7850.0),
                    Section(; A, E, G, Iz = I, Iy = I, J = 1.45inch^4, ρ = 7850.0, Ay = Aw, Az = Aw))
        # (P kips, M kip-in., Δ in.): bracketed (no shear), then with shear; p. 347
        case1 = (((0, 235, 0.197), (150, 269, 0.224), (300, 313, 0.261), (450, 375, 0.311)),
                 ((0, 235, 0.202), (150, 270, 0.230), (300, 316, 0.269), (450, 380, 0.322)))
        case2 = (((0, 336, 0.901), (100, 469, 1.33), (150, 598, 1.75), (200, 848, 2.56)),
                 ((0, 336, 0.907), (100, 470, 1.34), (150, 601, 1.77), (200, 856, 2.60)))
        # One ledger row per printed value (0023 D164b); the with-shear values are ENGINEERING
        # JUDGMENT (the Commentary's shear form is not stated, see the header).
        aisc(fig, case, s, Pk, what, expected, value, unit, rtol) =
            reference_check(; source = "aisc-360-16", reference = "Fig. $fig, PDF p. 347",
                            label = "$case, P = $Pk kips, $(s == 1 ? "no shear (bracketed)" : "with shear"): $what",
                            kind = :value, expected = expected, value = value, unit = unit, rtol = rtol,
                            judgment = s == 2)
        for (s, sec) in enumerate(sections)
            S = s == 1 ? Inf : G * Aw
            for (Pk, Mt, Δt) in case1[s]
                P = Pk * kip
                n = [Node([0.0, 0, 0], [false, false, false, true, true, false]),
                     Node([0.0, 0, L], [false, false, true, true, true, true])]
                el = Element(n[1], n[2], sec)
                ll = LineLoad(el, [w, 0.0, 0.0])
                m = Model(n, Element[el], Asap.AbstractLoad[ll, NodeForce(n[2], [0.0, 0.0, -P])])
                Pk == 0 ? Asap._first_order_state!(m, "test") : solve_pdelta!(m; max_iter = 100, tol = 1e-13)
                f = ElementInternalForces(el, m; resolution = 3)
                Mmid = max(abs(f.My[2]), abs(f.Mz[2]))
                out = Asap._deflections_out(3)
                Asap._deflections_exact!(out, el, m.u[el.globalID], [ll], [0.0, L / 2, L],
                                         Asap._frame_scratch(), Asap._element_axial_force(el.forces))
                Δ = max(abs(out.Dy[2]), abs(out.Dz[2]))
                @test aisc("C-C2.2", "Case 1", s, Pk, "M_mid", Mt, ustrip(u"lbf*inch", Mmid * u"N*m") / 1000, "kip*inch", 0.03)
                @test aisc("C-C2.2", "Case 1", s, Pk, "Δ_mid", Δt, ustrip(u"inch", Δ * u"m"), "inch", 0.05)
                # The ODE: simply supported (both end moments zero), mid-span v; M = wL²/8 + PΔ
                K, _ = oracle_plane(E * I, S, -P, L)
                pcs = [(1, 0.0, L, w, w)]
                Q, _ = oracle_plane_loads(E * I, S, -P, L, pcs)
                d = zeros(BigFloat, 4)
                d[[2, 4]] = -K[[2, 4], [2, 4]] \ Q[[2, 4]]
                vmid = abs(Float64(oracle_plane_loads(E * I, S, -P, L, pcs; d = d, stations = [L / 2])[2][1]))
                @test Δ ≈ vmid rtol = 1e-8
                @test Mmid ≈ w * L^2 / 8 + P * vmid rtol = 1e-8
            end
            for (Pk, Mt, Δt) in case2[s]
                P = Pk * kip
                n = [Node([0.0, 0, 0], :fixed), Node([0.0, 0, L], :free)]
                el = Element(n[1], n[2], sec)
                m = Model(n, Element[el], Asap.AbstractLoad[NodeForce(n[2], [H, 0.0, -P])])
                Pk == 0 ? Asap._first_order_state!(m, "test") : solve_pdelta!(m; max_iter = 100, tol = 1e-13)
                Mb = maximum(abs, el.forces[[5, 6]])
                Δ = abs(m.u[n[2].globalID[1]])
                @test aisc("C-C2.3", "Case 2", s, Pk, "M_base", Mt, ustrip(u"lbf*inch", Mb * u"N*m") / 1000, "kip*inch", 0.03)
                @test aisc("C-C2.3", "Case 2", s, Pk, "Δ_tip", Δt, ustrip(u"inch", Δ * u"m"), "inch", 0.05)
                # The ODE: base clamped, tip free under H (the plane's 2×2 tip block)
                K, _ = oracle_plane(E * I, S, -P, L)
                tip = K[3:4, 3:4] \ [big(H), big(0)]
                # the axial shortening (EA finite) is not in the plane oracle: P·L/(EA) is
                # 1e-4 of L here and changes nothing transverse
                @test Δ ≈ Float64(tip[1]) rtol = 1e-8
                @test Mb ≈ H * L + P * Float64(tip[1]) rtol = 1e-8
            end
        end
    end

    @testset "Q2: an axial member load, the column drawn both ways" begin
        sec = Section(; A = 8e-3, E = 200e9, G = 77e9, Iz = 6e-5, Iy = 2.5e-5, J = 3e-6, ρ = 7850.0)
        L, Pt, wz = 4.0, 2e5, -5e4                                    # m, N (top), N/m (axial); 0.5 of π²EIy/(4L²)
        function column(up::Bool)
            n = [Node([0.0, 0, 0], :fixed), Node([0.0, 0, L], :free)]
            el = up ? Element(n[1], n[2], sec) : Element(n[2], n[1], sec)
            loads = Asap.AbstractLoad[NodeForce(n[2], [2e3, -1e3, -Pt]), LineLoad(el, [3e3, 0.0, wz])]
            m = Model(n, Element[el], loads)
            solve_pdelta!(m; max_iter = 100, tol = 1e-13)
            return m, el, n
        end
        m1, e1, n1 = column(true)
        m2, e2, n2 = column(false)
        # the two ends differ by the self-weight wz·L; both read the base (most compressive)
        @test Asap._element_axial_force(e1.forces) ≈ -(Pt - wz * L) rtol = 1e-12
        @test Asap._element_axial_force(e2.forces) ≈ -(Pt - wz * L) rtol = 1e-12
        @test m1.u[n1[2].globalID] ≈ m2.u[n2[2].globalID] rtol = 1e-12
        @test m1.reactions[n1[1].globalID] ≈ m2.reactions[n2[1].globalID] rtol = 1e-12
        # Force balance of the base reactions with the applied loads, nodal and member: the
        # member load's shear at the support moves with N (Q(N), 0062 §3), so the reactions
        # must carry dPf at the fixed DOFs.
        for (m, n) in ((m1, n1), (m2, n2))
            r = m.reactions[n[1].globalID]
            @test r[1:3] ≈ -[2e3 + 3e3 * L, -1e3, -Pt + wz * L] rtol = 1e-10
        end
        # The base reactions (forces and moments) equal the element's global end forces at
        # the base, which carry R·(Q(N) − Q) (no nodal load there): a symmetric member load
        # changes only the end moments with N, which the force balance above cannot see.
        for (m, el, n, s) in ((m1, e1, n1, 1:6), (m2, e2, n2, 7:12))
            @test m.reactions[n[1].globalID] ≈ (transpose(el.R) * el.forces)[s] rtol = 1e-10
        end
    end
end
