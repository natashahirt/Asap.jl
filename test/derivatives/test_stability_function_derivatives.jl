#=
T11: derivatives of the exact beam-column element (proposal 0062 §5, register A-468)
====================================================================================

Checked here:
- kernel duals: ∂ΔK/∂(EI, S, L, N) of `_local_ΔK!` (fixed-fixed and one end released) and
  ∂Q/∂(EI, S, L, N) of the plane load kernel (`_load_plane`, `_plane_segment_Q`, `_plane_Hv`) vs
  central differences of the BigFloat ODE oracle (`stability_oracle.jl`, 256 bits, h = 1e-25);
- `pdelta_demand_tangent` on end-force, station, deflection, reaction and displacement rows
  of a loaded 3D portal (member loads, an axial column load, shear areas, an out-of-plane
  force, a pitched beam) vs central differences of `solve_pdelta!` (tol = 1e-12, then three
  Newton steps on the exact Jacobian, so the state is exact to rounding: at tol = 1e-12 alone
  the error 1e-12·|u| times EA/L is as large as the change of a beam's axial force over a
  step), for seeds E, Iz, Iy, Ay, A, a node coordinate and load magnitudes;
  `pdelta_demand_adjoint` vs the tangent; the rows' values (no seed) equal the production
  second-order kernels. The beam is pitched (rise 0.3 m) because on a level beam with no
  axial member load the two ends' N are equal, and the most compressive end (0062 Q2) has a
  kink there: a seed that tilts the beam gives N an axial load term of opposite sign at the
  two ends, so N is differentiable only one-sidedly (FD gives the mean of the two sides);
- `buckling_tangent` on a member root (a slender pinned brace whose N⁰ depends on u, so the
  adjoint term carries the response) vs central differences of `solve_buckling!`.

Tolerances (0062 §5.4; ENGINEERING JUDGMENT):
- FD: relative steps 1e-4, 1e-5, 1e-6; pass when the best step agrees to 1e-6 of the largest
  entry of the column, taken per unit group (forces N; moments N·m; displacements m), so a
  small-unit row is not measured against a large-unit one. A group is checked only where the
  seed moves it: |p·dD/dp| ≥ 1e-3 of the group's largest |D| (the strong-oracle bar of
  test_pdelta_sensitivities.jl); below that a central difference at these steps measures the
  solver's rounding: column A moves the beam's axial force by 0.06 N per 100 %, under the
  rounding of P (≈ 1e-16·EA/L·|u|) divided by the step, and the base moments by 2e-4 of their
  scale, where Richardson values at steps 4e-3…1e-3 scatter by 4e-7 about the tangent.
  Every seed has at least one checked group.
- tangent vs adjoint: 1e-10 of Σ|W||dD|.
- kernel duals vs the BigFloat difference: 1e-11 of the largest entry (the duals are exact to
  Float64 rounding of the kernel, about 1e-13 here).
- row values vs production kernels: 1e-13 of the largest (the same arithmetic in another order).
=#

using Test
using Asap
using Asap: FixedFixed, get_elemental_loads   # internal (0067: not exported)
using ForwardDiff
using LinearAlgebra
using Random

setprecision(BigFloat, 256) do
@isdefined(oracle_plane) || include(joinpath(@__DIR__, "..", "nonlinear", "stability_oracle.jl"))
end

const _SD_STEPS = (1e-4, 1e-5, 1e-6)
const _SD_FD_RTOL = 1e-6
const _SD_ADJ_RTOL = 1e-10
const _SD_TOL = 1e-12

const _SD_STRONG = 1e-3

"""Best of the central differences of `f` about `p0` at the relative steps `_SD_STEPS`: the
largest per-group error of `ad` against each, over the groups (`groups`, index sets) the seed
moves (|p0|·max|ad| ≥ `_SD_STRONG`·max|f(p0)| in the group), and the number of such groups."""
function _sd_fd_err(f, p0, ad, groups)
    D0 = f(p0)
    strong = [g for g in groups if !isempty(g) &&
              abs(p0) * maximum(abs, ad[g]) >= _SD_STRONG * maximum(abs, D0[g])]
    best = Inf
    for s in _SD_STEPS
        h = s * abs(p0)
        fd = (f(p0 + h) .- f(p0 - h)) ./ (2h)
        e = maximum(g -> maximum(abs, ad[g] .- fd[g]) / maximum(abs, fd[g]), strong; init = 0.0)
        best = min(best, e)
    end
    return best, length(strong)
end

# 3D portal in the xz plane: fixed bases, columns and beam of two elements each, shear areas
# on every member, gravity P at the knees, lateral Hx and out-of-plane Hy at the left knee, a
# beam LineLoad w and an axial LineLoad wc on the columns (its fixed-end forces have an axial
# part, so a seed on it reaches N through Q as well as through u).
function _sd_portal(; dE = 0.0, dIz = 0.0, dIy = 0.0, dAy = 0.0, dA = 0.0, rise = 0.3, w = -1e4,
                    wc = -5e4, Hx = 2e4, Hy = 5e3, P = 8e5, k = nothing, solve = true)
    H, W = 4.0, 6.0
    n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, H / 2], :free), Node([0.0, 0.0, H], :free),
         Node([W / 2, 0.0, H + rise], :free), Node([W, 0.0, H], :free), Node([W, 0.0, H / 2], :free),
         Node([W, 0.0, 0.0], :fixed)]
    secc = Section(; A = 0.01 + dA, E = 200e9 + dE, G = 80e9, Iz = 3e-5 + dIz, Iy = 8e-5 + dIy,
                   J = 1e-5, Ay = 4e-3 + dAy, Az = 5e-3, ρ = 7850.0)
    secb = Section(; A = 0.012, E = 200e9 + dE, G = 80e9, Iz = 3e-5, Iy = 2e-4, J = 1e-5,
                   Ay = 5e-3, Az = 6e-3, ρ = 7850.0)
    els = [Element(n[1], n[2], secc), Element(n[2], n[3], secc), Element(n[3], n[4], secb),
           Element(n[4], n[5], secb), Element(n[6], n[5], secc), Element(n[7], n[6], secc)]
    loads = Asap.AbstractLoad[NodeForce(n[3], [Hx, Hy, -P]), NodeForce(n[5], [0.0, 0.0, -P]),
                              LineLoad(els[3], [0.0, 0.0, w]), LineLoad(els[4], [0.0, 0.0, w]),
                              (LineLoad(els[k], [0.0, 0.0, wc]) for k in (1, 2, 5, 6))...]
    model = Model(n, els, loads)
    k === nothing || add_springs!(model, [Spring(n[5]; kx = k)])   # lateral spring at the right knee
    process!(model)
    solve || return model, els, n, loads
    solve_pdelta!(model; tol = _SD_TOL, max_iter = 100)
    for _ in 1:3                                     # Newton on the exact Jacobian
        J, r = Asap._pdelta_jacobian(model, model.u)
        model.u[model._freeDOFs] .-= J \ r
    end
    Asap._post_process_pdelta!(model)
    return model, els, n, loads
end

"""Production values of `rows` on a converged P-Δ state: `model.u`, `model.reactions` and the
second-order member kernels (`_internal_forces!` with N, `_deflections_exact!`)."""
function _sd_rows(model, rows)
    eloads = get_elemental_loads(model)
    out = zeros(length(rows))
    for (r, row) in enumerate(rows)
        q = row.quantity
        if q === :u || q === :reaction
            d = model.nodes[row.target].globalID[row.k]
            out[r] = q === :u ? model.u[d] : model.reactions[d]
            continue
        elseif q === :spring_force
            sp = model.springs[row.target]
            out[r] = -sp.stiffness[row.k] * model.u[sp.globalID[row.k]]
            continue
        end
        el = model.frame_elements[row.target]
        ue, ld = model.u[el.globalID], eloads[el.elementID]
        N = Asap._element_axial_force(el.forces)
        xs, ws, dout = [row.ξ * el.length], Asap._frame_scratch(), Asap._deflections_out(1)
        if q === :deflection
            out[r] = Asap._deflection_entry(Asap._deflections_exact!(dout, el, ue, ld, xs, ws, N), row.k, el.R)
        else
            out[r] = Asap._force_entry(Asap._internal_forces!(Asap._forces_out(1), el, ue, ld, xs, ws, N, dout), q)
        end
    end
    return out
end

"""Index sets of `rows` by unit: forces (N), moments (N·m), displacements (m, rad)."""
function _sd_groups(rows)
    F = findall(r -> r.quantity in (:P, :Vy, :Vz) || (r.quantity === :reaction && r.k <= 3), rows)
    M = findall(r -> r.quantity in (:T, :Mz, :My) || (r.quantity === :reaction && r.k > 3), rows)
    F = vcat(F, findall(r -> r.quantity === :spring_force && r.k <= 3, rows))
    D = findall(r -> r.quantity in (:u, :deflection), rows)
    return (F, M, D)
end

@testset "T11: derivatives of the exact element (0062 piece 5)" begin

    setprecision(BigFloat, 256) do
    @testset "kernel duals: ∂ΔK and ∂Q in EI, S, L, N vs the BigFloat oracle" begin
        L0, EI0 = 3.0, 2.0
        big_h = big(1e-25)
        for S0 in (Inf, 40.0), N0 in (-1.5, -0.2, 0.7), R in (FixedFixed, Asap.FixedFree)
            Φof(EI, S, L) = isinf(S) ? zero(EI) : 12 * EI / (S * L^2)
            # ΔK block of plane 1 (v₁, ψ₁, v₂, ψ₂), released ψ₂ condensed for FixedFree
            kern(EI, S, L, N) = plane_block(Asap._local_ΔK!(zeros(promote_type(typeof.((EI, S, L, N))...), 12, 12),
                R, L, N, (EI, 9.0), (Φof(EI, S, L), 0.0), :t11), 1)
            function orac(EI, S, L, N)
                Kn = oracle_plane(EI, S, N, L)[1]; K0 = oracle_plane(EI, S, 0, L)[1]
                R === FixedFixed && return Kn - K0
                return condense4(Kn, 4) - condense4(K0, 4)
            end
            for (name, x0) in ((:EI, EI0), (:S, S0), (:L, L0), (:N, N0))
                name === :S && isinf(S0) && continue
                arg(x) = (name === :EI ? x : EI0, name === :S ? x : S0, name === :L ? x : L0, name === :N ? x : N0)
                d = ForwardDiff.derivative(x -> kern(arg(x)...), x0)
                bx = big(x0)
                fd = (orac(arg(bx + big_h)...) - orac(arg(bx - big_h)...)) / (2big_h)
                @test Float64(maximum(abs, big.(d) - fd)) <= 1e-11 * Float64(maximum(abs, fd))
            end
        end
        # Q of a uniform transverse load and a point force, fixed-fixed, plane kernel
        q, F, a = -1e4, 2.5e4, 1.3
        for S0 in (Inf, 40.0), N0 in (-1.5, -0.2, 0.7)
            Φof(EI, S, L) = isinf(S) ? zero(EI) : 12 * EI / (S * L^2)
            function qk(EI, S, L, N)
                p = Asap._load_plane(EI, L, Φof(EI, S, L), N)
                Qd = Asap._plane_segment_Q(p, zero(L), one(L), q, q, false) .- F .* Asap._plane_Hv(p, 2a / L - 1)
                return collect(Qd)
            end
            orq(EI, S, L, N) = oracle_plane_loads(EI, S, N, L, [(1, 0, L, q, q), (0, a, a, F, 0)])[1]
            for (name, x0) in ((:EI, EI0), (:S, S0), (:L, L0), (:N, N0))
                name === :S && isinf(S0) && continue
                arg(x) = (name === :EI ? x : EI0, name === :S ? x : S0, name === :L ? x : L0, name === :N ? x : N0)
                d = ForwardDiff.derivative(x -> qk(arg(x)...), x0)
                bx = big(x0)
                fd = (orq(arg(bx + big_h)...) - orq(arg(bx - big_h)...)) / (2big_h)
                @test Float64(maximum(abs, big.(d) - fd)) <= 1e-11 * Float64(maximum(abs, fd))
            end
        end
    end
    end # setprecision

    rows = RecoveryRow[]
    for e in 1:6, q in (:P, :Vy, :Vz, :T, :Mz, :My), ξ in (0.0, 0.37, 1.0)
        push!(rows, RecoveryRow(q, e, 0, ξ))
    end
    for e in (1, 3), k in (1, 2, 3, 5, 6), ξ in (0.25, 0.5)
        push!(rows, RecoveryRow(:deflection, e, k, ξ))
    end
    for nd in (1, 7), k in 1:6
        push!(rows, RecoveryRow(:reaction, nd, k, 0.0))
    end
    append!(rows, [RecoveryRow(:u, 3, 1, 0.0), RecoveryRow(:u, 3, 2, 0.0), RecoveryRow(:u, 4, 3, 0.0)])
    groups = _sd_groups(rows)
    model, els, n, loads = _sd_portal()
    cols = (1, 2, 5, 6)

    @testset "row values on the state = the production second-order kernels" begin
        idx0 = Asap._SeedIndex(ParameterSeed())
        Td = typeof(Asap._tangent_number(0.0, 0.0))
        buf, sc = Asap._FrameKBuffers(Td), Asap._dual_row_scratch(Td)
        eloads = get_elemental_loads(model)
        vp = _sd_rows(model, rows)
        for (r, row) in enumerate(rows)
            row.quantity in (:u, :reaction) && continue
            el = model.frame_elements[row.target]
            g = Asap._pdelta_row_element(el, idx0, buf)
            v = Asap._tangent_value(Asap._pdelta_member_row(row, el, g, model.u[el.globalID],
                                                            eloads[el.elementID], idx0, nothing, buf, sc))
            gi = findfirst(gr -> r in gr, groups)
            @test abs(v - vp[r]) <= 1e-13 * maximum(abs, vp[groups[gi]])
        end
    end

    seeds = [ParameterSeed(frames = [e => (; E = 1.0) for e in els]),
             ParameterSeed(frames = [els[k] => (; Iz = 1.0) for k in cols]),
             ParameterSeed(frames = [els[k] => (; Iy = 1.0) for k in cols]),
             ParameterSeed(frames = [els[k] => (; Ay = 1.0) for k in cols]),
             ParameterSeed(frames = [els[k] => (; A = 1.0) for k in cols]),
             ParameterSeed(nodes = [n[4] => (0.0, 0.0, 1.0)]),
             ParameterSeed(loads = [loads[3] => (0.0, 0.0, 1.0), loads[4] => (0.0, 0.0, 1.0)]),
             ParameterSeed(loads = [loads[k] => (0.0, 0.0, 1.0) for k in 5:8]),
             ParameterSeed(loads = [loads[1] => (1.0, 0.0, 0.0)]),
             ParameterSeed(loads = [loads[1] => (0.0, 1.0, 0.0)])]
    refs = ((p -> _sd_rows(_sd_portal(dE = p - 200e9)[1], rows), 200e9),
            (p -> _sd_rows(_sd_portal(dIz = p - 3e-5)[1], rows), 3e-5),
            (p -> _sd_rows(_sd_portal(dIy = p - 8e-5)[1], rows), 8e-5),
            (p -> _sd_rows(_sd_portal(dAy = p - 4e-3)[1], rows), 4e-3),
            (p -> _sd_rows(_sd_portal(dA = p - 0.01)[1], rows), 0.01),
            (p -> _sd_rows(_sd_portal(rise = p)[1], rows), 0.3),
            (p -> _sd_rows(_sd_portal(w = p)[1], rows), -1e4),
            (p -> _sd_rows(_sd_portal(wc = p)[1], rows), -5e4),
            (p -> _sd_rows(_sd_portal(Hx = p)[1], rows), 2e4),
            (p -> _sd_rows(_sd_portal(Hy = p)[1], rows), 5e3))
    dD = pdelta_demand_tangent(model, rows, seeds)

    @testset "pdelta_demand_tangent vs FD of solve_pdelta!: $(("E", "Iz", "Iy", "Ay", "A", "node z", "beam w", "column wc (axial)", "Hx", "Hy")[j])" for j in eachindex(seeds)
        f, p0 = refs[j]
        e, ng = _sd_fd_err(f, p0, view(dD, :, j), groups)
        @test ng >= 1
        @test e <= _SD_FD_RTOL
    end

    @testset "pdelta_demand_adjoint = the tangent" begin
        W = randn(MersenneTwister(62), length(rows))
        ga = pdelta_demand_adjoint(model, rows, W, seeds)
        scale = transpose(abs.(dD)) * abs.(W)
        @test all(abs.(ga .- transpose(dD) * W) .<= _SD_ADJ_RTOL .* scale)
        # a weight on one row picks that row's derivative
        for r in (1, 40, length(rows) - 4, length(rows))
            e = zeros(length(rows)); e[r] = 1
            @test pdelta_demand_adjoint(model, rows, e, seeds) ≈ dD[r, :] rtol = 1e-10 atol = 1e-10 * maximum(abs, dD[r, :])
        end
    end

    @testset "a spring: :spring_force rows and a spring seed" begin
        ms, es, ns, = _sd_portal(k = 3e6)
        srows = [RecoveryRow(:spring_force, 1, 1, 0.0), RecoveryRow(:Mz, 5, 0, 1.0), RecoveryRow(:My, 5, 0, 1.0),
                 RecoveryRow(:reaction, 7, 1, 0.0), RecoveryRow(:u, 5, 1, 0.0)]
        sg = _sd_groups(srows)
        ss = [ParameterSeed(springs = [ms.springs[1] => (1.0, 0.0, 0.0)]),
              ParameterSeed(frames = [es[k] => (; Iz = 1.0) for k in cols])]
        dS = pdelta_demand_tangent(ms, srows, ss)
        for (j, (f, p0)) in enumerate(((p -> _sd_rows(_sd_portal(k = p)[1], srows), 3e6),
                                       (p -> _sd_rows(_sd_portal(k = 3e6, dIz = p - 3e-5)[1], srows), 3e-5)))
            e, ng = _sd_fd_err(f, p0, view(dS, :, j), sg)
            @test ng >= 1
            @test e <= _SD_FD_RTOL
        end
        W = [1.0, 1e-3, -2e-3, 0.5, 1e5]
        @test pdelta_demand_adjoint(ms, srows, W, ss) ≈ transpose(dS) * W rtol = _SD_ADJ_RTOL
    end

    @testset "refusals" begin
        @test_throws ArgumentError pdelta_demand_tangent(model, [RecoveryRow(:Nxx, 1, 0, 0.0)], seeds[1:1])
        @test_throws ArgumentError pdelta_demand_tangent(model, [RecoveryRow(:reaction, 3, 1, 0.0)], seeds[1:1])
        @test_throws DimensionMismatch pdelta_demand_adjoint(model, rows, zeros(3), seeds[1:1])
        loose, = _sd_portal(solve = false)
        solve_pdelta!(loose)                              # default tol: not converged enough
        @test_throws ArgumentError pdelta_demand_tangent(loose, rows[1:2], seeds[1:1])
    end

    # A member root whose N⁰ moves with u: a portal (pinned bases) with a slender pinned
    # diagonal brace in compression under the lateral load; its Euler root is the lowest.
    function brace_frame(; dI = 0.0, dIc = 0.0, dAb = 0.0, dx = 0.0, H = 3e4)
        nd = [Node([0.0, 0.0, 0.0], [false, false, false, false, true, false]), Node([0.0, 0.0, 4.0], :free),
              Node([6.0 + dx, 0.0, 4.0], :free), Node([6.0 + dx, 0.0, 0.0], [false, false, false, false, true, false])]
        sc = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 3e-5 + dIc, Iy = 8e-5, J = 1e-5, ρ = 7850.0)
        sb = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 3e-5, Iy = 2e-4, J = 1e-5, ρ = 7850.0)
        sd = Section(; A = 4e-4 + dAb, E = 200e9, G = 80e9, Iz = 2e-8 + dI, Iy = 5e-8 + dI, J = 1e-8, ρ = 7850.0)
        es = [Element(nd[1], nd[2], sc), Element(nd[2], nd[3], sb), Element(nd[4], nd[3], sc),
              Element(nd[3], nd[1], sd; release = :freefree)]
        m = Model(nd, es, Asap.AbstractLoad[NodeForce(nd[2], [-H, 0.0, -2e5]), NodeForce(nd[3], [0.0, 0.0, -2e5])])
        process!(m)
        return m, es, nd
    end

    @testset "buckling_tangent on a member root (adjoint response term)" begin
        m, es, nd = brace_frame()
        r = solve_buckling!(m; n = 3)
        @test r.members[1] == 4 && Asap._element_axial_force(es[4].forces) < 0
        s = [ParameterSeed(frames = [es[4] => (; Iz = 1.0, Iy = 1.0)]),
             ParameterSeed(frames = [es[k] => (; Iz = 1.0) for k in (1, 3)]),
             ParameterSeed(frames = [es[4] => (; A = 1.0)]),
             ParameterSeed(nodes = [nd[3] => (1.0, 0.0, 0.0), nd[4] => (1.0, 0.0, 0.0)]),
             ParameterSeed(loads = [m.loads[1] => (-1.0, 0.0, 0.0)])]
        d = buckling_tangent(m, factor_stiffness(m), m.u, r, [1], s)
        λ1(; kw...) = (b = brace_frame(; kw...)[1]; [solve_buckling!(b; n = 3).load_factors[1]])
        fds = ((p -> λ1(dI = p - 2e-8), 2e-8), (p -> λ1(dIc = p - 3e-5), 3e-5), (p -> λ1(dAb = p - 4e-4), 4e-4),
               (p -> λ1(dx = p - 1.0), 1.0), (p -> λ1(H = p), 3e4))
        for (j, (f, p0)) in enumerate(fds)
            e, ng = _sd_fd_err(f, p0, d[1:1, j], (1:1,))
            @test ng == 1
            @test e <= _SD_FD_RTOL
        end
        # the response term is not zero here: column Iz moves λ only through N⁰ of the brace
        @test abs(d[1, 2]) > 0
    end
end
