#=
Eigenvalue sensitivities: modes and linear buckling (register A-14)
====================================================================

`modal_tangent`, `modal_cluster_tangent` and `buckling_tangent` (src/Model/analysis/
eigen_sensitivity.jl) and the generic mass and geometric-stiffness kernels under them.
Checked against:
- the production kernels, bit for bit at Float64 (`global_mass`, `geometric_stiffness`);
- BigFloat central differences of the generic kernels (dual partial vs FD);
- closed forms: dω/dE = ω/(2E) for bending modes, dP_cr/dI = P_cr/I for an Euler column,
  dλ/ds = −λ for a load scale s (λ ∝ 1/load);
- Richardson-extrapolated central differences of the full analyses (frames, shells,
  each mass type), the cluster sum λ₁ + λ₂ at an exactly repeated pair and at a split one;
- the error paths (clusters, last mode, stale results, unsupported models and seeds).

Tolerances (ENGINEERING JUDGMENT, not from a code):
- kernels, generic vs production at Float64: exact (`==`), the same operations in the
  same order.
- kernels, dual partial vs BigFloat FD (step 1e-30 relative, 256-bit): truncation ~1e-60
  and round-off ~1e-47 relative, so the reference is exact to Float64; rtol = 1e-12 (max
  norm over the matrix, relative to its largest entry) bounds Float64 round-off of the
  dual evaluation.
- closed forms: rtol = 1e-9. The discrete models scale exactly (bending stiffness ∝ E·I,
  N independent of I on a determinate column, λ ∝ 1/load), so only round-off
  (eps·cond) separates them (measured ≤ 4e-12).
- full analyses vs FD: Richardson R(h) = (4D(h/2) − D(h))/3 of central differences D at
  relative step h = 1e-3: truncation O(h⁴) ≈ 1e-12, round-off of the eigenvalues
  ≈ eps·κ/h with κ = λ_max/λ (≤ 1e7 here) ≈ 1e-6 at worst; accepted only if R(h) and
  R(h/2) agree to 1e-6 (`_ES_FD_CONV_RTOL`), then tangent vs R(h/2) at rtol = 1e-5.
=#

using Test
using Asap
using Asap: MASS_CONSISTENT_NO_ROTATION, assemble_mass_matrix, geometric_stiffness,
    global_mass   # internal (0067: not exported)
using ForwardDiff
using LinearAlgebra
using Unitful

const _ES_CF_RTOL = 1e-9
const _ES_FD_RTOL = 1e-5
const _ES_FD_CONV_RTOL = 1e-6
const _ES_FD_STEP = 1e-3
const _ES_KERNEL_RTOL = 1e-12

"""Richardson-extrapolated central FD of `f` at `p0` (relative step `_ES_FD_STEP`), and
whether it converged (R(h) ≈ R(h/2))."""
function _es_fd(f, p0; step = _ES_FD_STEP)
    D(h) = (f(p0 + h) .- f(p0 - h)) ./ (2h)
    R(h) = (4 .* D(h / 2) .- D(h)) ./ 3
    h = step * abs(p0)
    r1 = R(h); r2 = R(h / 2)
    return r2, isapprox(r1, r2; rtol = _ES_FD_CONV_RTOL)
end

# Cantilever column along z, `n` elements, tip load −P z. Iz ≠ Iy separates the bending
# pairs; Iz = Iy repeats them exactly.
function _es_column(; Iz = 2e-5, Iy = 1e-5, n = 4, H = 4.0, P = 1e5, E = 200e9, A = 0.01)
    nodes = [Node(ustrip.(u"m", [0.0u"m", 0.0u"m", (H * i / n) * u"m"]), i == 0 ? :fixed : :free) for i in 0:n]
    sec = Section(; A = A, E = E, G = 80e9, Iz = Iz, Iy = Iy, J = 1e-5, ρ = 7850.0)
    els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:n]
    model = Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[end], ustrip.(u"N", [0.0u"N", 0.0u"N", -P * u"N"]))])
    process!(model)
    return model, els, nodes
end

# Portal frame in the xz plane: columns of two elements, a beam of two elements under a
# LineLoad, gravity point loads and a lateral load (an indeterminate frame whose axial
# forces depend on the stiffnesses).
const _ES_TRIB_POS = [0.0, 0.3, 0.7, 1.0]
const _ES_TRIB_W = [0.5, 1.5, 1.2, 0.4]
const _ES_TRIB_DPOS = [0.0, 0.08, -0.05, 0.0]
const _ES_TRIB_DW = [0.2, -0.3, 0.4, 0.1]

function _es_portal(; Ic = 8e-5, Ab = 0.012, Ib = 2e-4, Jc = 1e-5, ρb = 7850.0, H = 4.0, W = 6.0, P = 8e5,
                    Hx = 2e4, w = -1e4, wc = nothing, rise = 0.0, trib = nothing)
    n = [Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed), Node(ustrip.(u"m", [0.0u"m", 0.0u"m", (H / 2)u"m"]), :free),
         Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H * u"m"]), :free), Node(ustrip.(u"m", [(W / 2)u"m", 0.0u"m", (H + rise) * u"m"]), :free),
         Node(ustrip.(u"m", [W * u"m", 0.0u"m", H * u"m"]), :free), Node(ustrip.(u"m", [W * u"m", 0.0u"m", (H / 2)u"m"]), :free),
         Node(ustrip.(u"m", [W * u"m", 0.0u"m", 0.0u"m"]), :fixed)]
    secc = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 3e-5, Iy = Ic, J = Jc, ρ = 7850.0)
    secb = Section(; A = Ab, E = 200e9, G = 80e9, Iz = 3e-5, Iy = Ib, J = 1e-5, ρ = ustrip(u"kg/m^3", ρb * u"kg/m^3"))
    els = [Element(n[1], n[2], secc), Element(n[2], n[3], secc), Element(n[3], n[4], secb),
           Element(n[4], n[5], secb), Element(n[6], n[5], secc), Element(n[7], n[6], secc)]
    loads = Asap.AbstractLoad[NodeForce(n[3], ustrip.(u"N", [Hx * u"N", 0.0u"N", -P * u"N"])),
                              NodeForce(n[5], ustrip.(u"N", [0.0u"N", 0.0u"N", -P * u"N"])),
                              LineLoad(els[3], ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", w * u"N/m"])),
                              LineLoad(els[4], ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", w * u"N/m"]))]
    # Optional column LineLoad along the member axis (global z): its fixed-end forces
    # carry an axial part, so the seed reaches N through Q, not only through u.
    wc === nothing || append!(loads, [LineLoad(els[k], ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", wc * u"N/m"])) for k in (1, 2, 5, 6)])
    # Optional TributaryLoad on the first beam element, profile _ES_TRIB_* + (trib − 1)·d
    # (area F item 10: profile seeds; FD about trib = 1).
    trib === nothing || push!(loads, TributaryLoad(els[3], _ES_TRIB_POS .+ (trib - 1) .* _ES_TRIB_DPOS,
                                                   _ES_TRIB_W .+ (trib - 1) .* _ES_TRIB_DW, 6e3, (0.0, 0.0, -1.0)))
    model = Model(n, els, loads)
    process!(model)
    return model, els, n, loads
end
const _ES_COLS = [1, 2, 5, 6]
const _ES_BEAMS = [3, 4]

# Clamped 3×1 m ShellTri3 strip (as test_implicit_tangent.jl), no loads.
function _es_strip(; t = 0.2, Lx = 3.0, y2 = 1.0)
    grid = [Node(ustrip.(u"m", [x * Lx / 3 * u"m", (x == 1.0 && y == 1.0 ? y2 : y) * u"m", 0.0u"m"]), x == 0 ? :fixed : :free)
            for x in 0.0:1.0:3.0, y in 0.0:1.0:1.0]
    shells = ShellTri3[]
    for i in 1:3
        a, b, c, d = grid[i, 1], grid[i + 1, 1], grid[i + 1, 2], grid[i, 2]
        push!(shells, ShellTri3((a, b, c), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 2400.0)))
        push!(shells, ShellTri3((a, c, d), ShellSection(; t = t, E = 30e9, ν = 0.2, ρ = 2400.0)))
    end
    model = Model(vec(grid), shells, Asap.AbstractLoad[])
    process!(model)
    return model, grid, shells
end

_es_λ(model, nm, type) = modal_analysis(model; n_modes = nm, mass_type = type).omegas .^ 2

# The first two (bending) modes of `_es_column`, as (λ of the x-sway mode, λ of the y-sway
# mode), and their positions among modes 1:2 in that order. The sway direction is the
# larger of the summed |u_x| and |u_y| over the nodes.
function _es_xy_pair(model)
    r = modal_analysis(model; n_modes = 6, mass_type = MASS_CONSISTENT)
    λ = r.omegas .^ 2; φ = r.mode_shapes
    isx = [sum(abs, φ[1:6:end, i]) > sum(abs, φ[2:6:end, i]) for i in 1:2]
    isx[1] != isx[2] || error("_es_xy_pair: modes 1 and 2 sway in the same direction")
    order = isx[1] ? [1, 2] : [2, 1]
    return λ[order], order
end

@testset "Eigenvalue sensitivities (A-14)" begin
    @testset "kernels: generic = production at Float64; dual = BigFloat FD" begin
        model, els, n, _ = _es_portal()
        # One inclined member with a transverse offset (eccentric congruence path).
        a = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed); b = Node(ustrip.(u"m", [3.0u"m", 1.0u"m", 2.0u"m"]), :free)
        ecc = Element(a, b, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 3e-5, Iy = 8e-5, J = 1e-5, ρ = 7850.0);
                      eccentricity = (0.0, 0.0, 0.05, -0.03))
        Model([a, b], [ecc], [NodeForce(b, ustrip.(u"N", [0.0u"N", 0.0u"N", -1.0u"N"]))]) |> process!
        for el in (els[1], els[3], ecc)
            xs = Asap._node_position_m(el.nodeStart); xe = Asap._node_position_m(el.nodeEnd)
            pr = Asap._frame_section_props(el)
            for type in (MASS_CONSISTENT, MASS_CONSISTENT_NO_ROTATION, MASS_LUMPED)
                @test Asap._frame_M_global(el, xs, xe, pr[3], pr[4], pr[5], pr[6], type) == global_mass(el; type = type)
            end
            @test Asap._frame_Kg_global(el, xs, xe, -1234.5, pr...) == geometric_stiffness(el, -1234.5)
            # Dual partial vs BigFloat FD, for a direction moving the end and every input.
            dx = (0.3, -0.2, 0.5); dA = 1e-3; dI = 2e-6; dN = 10.0
            setprecision(BigFloat, 256) do
                hb = big"1e-30"
                big3(v) = BigFloat.(collect(v))
                FM(s) = Asap._frame_M_global(el, big3(xs), big3(xe) .+ s .* big3(dx), big(pr[3]) + s * dA,
                                             big(pr[4]) + s * dI, big(pr[5]) + s * dI, big(pr[6]) + s * dI, MASS_CONSISTENT)
                FK(s) = Asap._frame_Kg_global(el, big3(xs), big3(xe) .+ s .* big3(dx), big(-1234.5) + s * dN, big.(pr)...)
                for (Fb, Fd) in ((FM, () -> Asap._frame_M_global(el, Asap._tangent_number.(collect(xs), 0.0),
                                        Asap._tangent_number.(collect(xe), collect(dx)), Asap._tangent_number(pr[3], dA),
                                        Asap._tangent_number(pr[4], dI), Asap._tangent_number(pr[5], dI),
                                        Asap._tangent_number(pr[6], dI), MASS_CONSISTENT)),
                                 (FK, () -> Asap._frame_Kg_global(el, Asap._tangent_number.(collect(xs), 0.0),
                                        Asap._tangent_number.(collect(xe), collect(dx)), Asap._tangent_number(-1234.5, dN), pr...)))
                    ref = Float64.((Fb(hb) .- Fb(-hb)) ./ (2hb))
                    d = Asap._tangent_part.(Fd())
                    @test maximum(abs, d .- ref) <= _ES_KERNEL_RTOL * maximum(abs, ref)
                end
            end
        end
        smodel, grid, shells = _es_strip()
        for sh in shells[1:2], type in (MASS_CONSISTENT, MASS_LUMPED)
            X = [Float64(sh.nodes[a].position[c]) for a in 1:3, c in 1:3]
            @test Asap._shell_M_global(sh, X, type) == global_mass(sh; type = type)
            ρ, t = sh.section.m / sh.section.t, sh.section.t   # m = ρt, I = ρt³/12: d/dt through both
            dX = [0.1 -0.2 0.05; 0.0 0.3 -0.1; 0.2 0.1 0.0]
            setprecision(BigFloat, 256) do
                hb = big"1e-30"
                Fb(s) = (tb = big(t) + s * 0.01; Asap._shell_M_global(sh, BigFloat.(X) .+ s .* dX, type, ρ * tb, ρ * tb^3 / 12))
                ref = Float64.((Fb(hb) .- Fb(-hb)) ./ (2hb))
                td = Asap._tangent_number(t, 0.01)
                d = Asap._tangent_part.(Asap._shell_M_global(sh, Asap._tangent_number.(X, dX), type,
                                                              ρ * td, ρ * td^3 / 12))
                @test maximum(abs, d .- ref) <= _ES_KERNEL_RTOL * maximum(abs, ref)
            end
        end
    end

    @testset "modes: closed form dω/dE = ω/(2E)" begin
        model, els, _ = _es_column()
        r = modal_analysis(model; n_modes = 7)
        # Bending modes 1-6 (three bending pairs, Iz ≠ Iy); stiffness of a bending mode ∝ E
        # (no torsion, G not seeded), so dλ/dE = λ/E, i.e. dω/dE = ω/(2E).
        d = modal_tangent(model, r, 1:4, [ParameterSeed(frames = [e => (; E = 1.0) for e in els])])
        ω = r.omegas[1:4]
        @test isapprox(d[:, 1] ./ (2 .* ω), ω ./ (2 * 200e9); rtol = _ES_CF_RTOL)
    end

    @testset "modes: FD of the full analysis, frames, each mass type" begin
        model, els, n, _ = _es_portal()
        H = 4.0
        seeds = [ParameterSeed(frames = [els[k] => (; Iy = 1.0) for k in _ES_COLS]),
                 ParameterSeed(frames = [els[k] => (; A = 1.0) for k in _ES_BEAMS]),
                 ParameterSeed(frames = [els[k] => (; J = 1.0) for k in _ES_COLS]),
                 ParameterSeed(nodes = [n[2] => (0.0, 0.0, 0.5), n[3] => (0.0, 0.0, 1.0), n[4] => (0.0, 0.0, 1.0),
                                        n[5] => (0.0, 0.0, 1.0), n[6] => (0.0, 0.0, 0.5)])]
        refs = (p -> _es_portal(Ic = p)[1], 8e-5), (p -> _es_portal(Ab = p)[1], 0.012),
               (p -> _es_portal(Jc = p)[1], 1e-5), (p -> _es_portal(H = p)[1], H)
        modes = 1:4
        for type in (MASS_CONSISTENT, MASS_CONSISTENT_NO_ROTATION, MASS_LUMPED)
            r = modal_analysis(model; n_modes = 6, mass_type = type)
            d = modal_tangent(model, r, modes, seeds)
            for (j, (mk, p0)) in enumerate(refs)
                ref, conv = _es_fd(p -> _es_λ(mk(p), 6, type)[modes], p0)
                @test conv
                @test isapprox(d[:, j], ref; rtol = _ES_FD_RTOL)
            end
        end
    end

    @testset "modes: FD of the full analysis, shells, each mass type" begin
        model, grid, shells = _es_strip()
        seeds = [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in shells]),
                 ParameterSeed(shells = [s => iso_seed(s.section; dE = 1.0, E = 30e9) for s in shells]),
                 ParameterSeed(nodes = [grid[i, j] => ((i - 1) / 3, 0.0, 0.0) for i in 2:4, j in 1:2]),
                 ParameterSeed(nodes = [grid[2, 2] => (0.0, 1.0, 0.0)])]
        refs = Dict(1 => (p -> _es_strip(t = p)[1], 0.2), 3 => (p -> _es_strip(Lx = p)[1], 3.0),
                    4 => (p -> _es_strip(y2 = p)[1], 1.0))
        for type in (MASS_CONSISTENT, MASS_LUMPED)
            r = modal_analysis(model; n_modes = 5, mass_type = type)
            d = modal_tangent(model, r, 1:4, seeds)
            for j in (1, 3, 4)
                mk, p0 = refs[j]
                ref, conv = _es_fd(p -> _es_λ(mk(p), 5, type)[1:4], p0)
                @test conv
                @test isapprox(d[:, j], ref; rtol = _ES_FD_RTOL)
            end
            # E: K ∝ E and M independent of E, so dλ/dE = λ/E.
            @test isapprox(d[:, 2], (r.omegas[1:4] .^ 2) ./ 30e9; rtol = _ES_CF_RTOL)
        end
    end

    @testset "modes: clusters (user decision 6 Dec 2026: each mode's own λᵢ)" begin
        # Exactly repeated pair: square section, Iz = Iy. Seed Iz on every element: it splits
        # the pair (one branch moves, the other does not), so λ₁ and λ₂ are not
        # differentiable, but λ₁ + λ₂ is.
        I0 = 2e-5
        model, els, _ = _es_column(Iz = I0, Iy = I0)
        r = modal_analysis(model; n_modes = 6)
        λ = r.omegas .^ 2
        @test abs(λ[2] - λ[1]) <= 1e-9 * λ[2]                      # the pair is repeated
        sIx = [ParameterSeed(frames = [e => (; Iz = 1.0) for e in els]),
               ParameterSeed(frames = [e => (; A = 1.0) for e in els])]
        @test_throws ArgumentError modal_tangent(model, r, [1], sIx)   # a mode in a cluster
        @test_throws ArgumentError modal_tangent(model, r, [2], sIx)
        @test_throws ArgumentError modal_cluster_tangent(model, r, 1:1, sIx)   # splits the cluster
        @test_throws ArgumentError modal_cluster_tangent(model, r, 2:3, sIx)
        # Ending on the last mode (0066 §5.1, §9b N4): the certificate shows the 5–6 double
        # whole (count == 6), so the cluster sum is accepted, checked against FD.
        @test r.count == 6
        ref56, conv56 = _es_fd(p -> sum(_es_λ(_es_column(Iz = p, Iy = I0)[1], 6, MASS_CONSISTENT)[5:6]), I0)
        @test conv56
        @test isapprox(modal_cluster_tangent(model, r, 5:6, sIx)[1], ref56; rtol = _ES_FD_RTOL)
        dsum = modal_cluster_tangent(model, r, 1:2, sIx)
        ref, conv = _es_fd(p -> sum(_es_λ(_es_column(Iz = p, Iy = I0)[1], 6, MASS_CONSISTENT)[1:2]), I0)
        @test conv
        @test isapprox(dsum[1], ref; rtol = _ES_FD_RTOL)
        ref, conv = _es_fd(p -> sum(_es_λ(_es_column(Iz = I0, Iy = I0, A = p)[1], 6, MASS_CONSISTENT)[1:2]), 0.01)
        @test conv
        @test isapprox(dsum[2], ref; rtol = _ES_FD_RTOL)
        # The sum over a repeated pair splits as: dλ_moving = dsum, dλ_fixed = 0 for Iz
        # (Iz is the bending inertia of one of the two planes only).
        # Split pair (Iz = 1.05 Iy): the modes are simple; the cluster sum over 1:2 is the
        # derivative of λ₁ + λ₂ again.
        model, els, _ = _es_column(Iz = 1.05I0, Iy = I0)
        r = modal_analysis(model; n_modes = 6)
        sIx = [ParameterSeed(frames = [e => (; Iz = 1.0) for e in els]),
               ParameterSeed(frames = [e => (; A = 1.0) for e in els])]
        dsum = modal_cluster_tangent(model, r, 1:2, sIx)
        ref, conv = _es_fd(p -> sum(_es_λ(_es_column(Iz = p, Iy = I0)[1], 6, MASS_CONSISTENT)[1:2]), 1.05I0)
        @test conv
        @test isapprox(dsum[1], ref; rtol = _ES_FD_RTOL)
        ref, conv = _es_fd(p -> sum(_es_λ(_es_column(Iz = 1.05I0, Iy = I0, A = p)[1], 6, MASS_CONSISTENT)[1:2]), 0.01)
        @test conv
        @test isapprox(dsum[2], ref; rtol = _ES_FD_RTOL)
        # Sanity check, an identity of the implementation (each mode with its own λᵢ): the
        # cluster sum equals the sum of the simple derivatives.
        @test isapprox(dsum, vec(sum(modal_tangent(model, r, 1:2, sIx); dims = 1)); rtol = 1e-12)
        # Close but distinct (Iz = (1 + 1e-4) Iy): a relative gap between the cluster
        # threshold (1e-6) and 1e-3, so each mode is simple and its own derivative is
        # returned. The two bending planes of this column are exactly decoupled, so each
        # mode is followed by its sway direction (`_es_xy_pair`) through the FD steps, where
        # the two may swap order; same Richardson reference and tolerances as above.
        model, els, _ = _es_column(Iz = (1 + 1e-4) * I0, Iy = I0)
        r = modal_analysis(model; n_modes = 6)
        λc, xc = _es_xy_pair(model)
        @test 1e-6 < abs(λc[2] - λc[1]) / maximum(λc) < 1e-3
        sc = [ParameterSeed(frames = [e => (; Iz = 1.0) for e in els]),
              ParameterSeed(frames = [e => (; A = 1.0) for e in els])]
        dc = modal_tangent(model, r, [1, 2], sc)[xc, :]       # rows in (x-sway, y-sway) order
        for (j, mk, p0) in ((1, p -> _es_column(Iz = p, Iy = I0)[1], (1 + 1e-4) * I0),
                            (2, p -> _es_column(Iz = (1 + 1e-4) * I0, Iy = I0, A = p)[1], 0.01))
            ref, conv = _es_fd(p -> _es_xy_pair(mk(p))[1], p0)
            @test conv
            @test isapprox(dc[:, j], ref; rtol = _ES_FD_RTOL)
        end
        # A range of distinct modes with different mass distributions (portal frame, modes
        # 1-3, seed A of the beams): each λᵢ matters (a λ̄ form is off by
        # Σ(λᵢ − λ̄)φᵢᵀdMφᵢ here).
        pm, pels, _, _ = _es_portal()
        pr = modal_analysis(pm; n_modes = 6)
        sA = [ParameterSeed(frames = [pels[k] => (; A = 1.0) for k in _ES_BEAMS])]
        ref, conv = _es_fd(p -> sum(_es_λ(_es_portal(Ab = p)[1], 6, MASS_CONSISTENT)[1:3]), 0.012)
        @test conv
        @test isapprox(modal_cluster_tangent(pm, pr, 1:3, sA)[1], ref; rtol = _ES_FD_RTOL)
    end

    @testset "modes: errors" begin
        model, els, nodes = _es_column()
        r = modal_analysis(model; n_modes = 6)
        s = [ParameterSeed(frames = [els[1] => (; E = 1.0)])]
        @test modal_tangent(model, r, [1, 2, 5], s) isa Matrix{Float64}
        # The last mode (0066 §5.1, §9b N4, user 24 Dec 2026): accepted when the certificate
        # shows it simple (count == modes returned), checked against FD; refused when the
        # certificate counts more below its bound (a cut cluster).
        @test r.count == 6
        ref6, conv6 = _es_fd(p -> _es_λ(_es_column(; E = p)[1], 6, MASS_CONSISTENT)[6], 200e9)
        @test conv6
        sE = [ParameterSeed(frames = [e => (; E = 1.0) for e in els])]   # E of every element, as the FD
        @test isapprox(modal_tangent(model, r, [6], sE)[1], ref6; rtol = _ES_FD_RTOL)
        mdbl, eldbl, _ = _es_column(; Iz = 1.5e-5, Iy = 1.5e-5)
        rdbl = modal_analysis(mdbl; n_modes = 1)                         # modes 1–2 a double
        @test rdbl.count == 2
        @test_throws ArgumentError modal_tangent(mdbl, rdbl, [1], [ParameterSeed(frames = [eldbl[1] => (; E = 1.0)])])
        @test_throws ArgumentError modal_cluster_tangent(mdbl, rdbl, 1:1, [ParameterSeed(frames = [eldbl[1] => (; E = 1.0)])])
        @test_throws ArgumentError modal_tangent(model, r, [7], s)          # not in the result
        @test_throws ArgumentError modal_tangent(model, r, [1, 1], s)
        @test_throws ArgumentError modal_tangent(model, r, [1],             # load seeds
                                                  [ParameterSeed(loads = [model.loads[1] => (0.0, 0.0, 1.0)])])
        @test_throws ArgumentError modal_tangent(model, r, [1], [ParameterSeed(factor = 1.0)])
        # Normalisation: the formula needs φᵀMφ = 1; a rescaled result is refused.
        r2 = ModalResult(r.omegas, 2 .* r.mode_shapes, r.mass_type, r.bound, r.count)
        @test_throws ArgumentError modal_tangent(model, r2, [1], s)
        # Stale result: the model changed after the analysis (a different section, re-processed).
        sec2 = Section(; A = 0.01, E = 210e9, G = 80e9, Iz = 2e-5, Iy = 1e-5, J = 1e-5, ρ = 7850.0)
        els[2].section = sec2
        process!(model)
        @test_throws ArgumentError modal_tangent(model, r, [1], s)
        # A result of another mass type than the one it is checked with (r2: lumped
        # shapes relabelled consistent) is not an eigenpair.
        model, els, _ = _es_column()
        rl = modal_analysis(model; n_modes = 6, mass_type = MASS_LUMPED)
        r3 = ModalResult(rl.omegas, rl.mode_shapes, MASS_CONSISTENT, rl.bound, rl.count)
        @test_throws ArgumentError modal_tangent(model, r3, [1], s)
    end

    @testset "buckling: closed forms dP_cr/dI = P_cr/I and dλ/ds = −λ" begin
        Iy = 1e-5
        model, els, nodes = _es_column(Iy = Iy)
        r = solve_buckling!(model; n = 3)
        f = factor_stiffness(model)
        # Weak axis (Iy) governs mode 1. N = −P in every element whatever I (determinate),
        # and the mode is pure bending, so λ ∝ Iy: dλ/dIy = λ/Iy, i.e. dP_cr/dI = P_cr/I.
        d = buckling_tangent(model, f, r, [1], [ParameterSeed(frames = [e => (; Iy = 1.0) for e in els])])
        @test isapprox(d[1, 1], r.load_factors[1] / Iy; rtol = _ES_CF_RTOL)
        # Load scale s (the tip load P → s·P, seed dP/ds = P): λ ∝ 1/s, dλ/ds = −λ at s = 1.
        # This term reaches λ only through dKg (N through du/dp).
        d = buckling_tangent(model, f, r, [1, 2],
                             [ParameterSeed(loads = [model.loads[1] => (0.0, 0.0, -1e5)])])
        @test isapprox(d[:, 1], -r.load_factors[1:2]; rtol = _ES_CF_RTOL)
    end

    @testset "buckling: FD of the full analysis (indeterminate frame)" begin
        model, els, n, loads = _es_portal()
        r = solve_buckling!(model; n = 4)
        f = factor_stiffness(model)
        # (The beam's A barely moves λ here, |dλ/dA·A/λ| ≈ 2e-7, below FD resolution; the
        # beam's in-plane I is used instead.)
        seeds = [ParameterSeed(frames = [els[k] => (; Iy = 1.0) for k in _ES_COLS]),
                 ParameterSeed(frames = [els[k] => (; Iy = 1.0) for k in _ES_BEAMS]),
                 ParameterSeed(nodes = [n[2] => (0.0, 0.0, 0.5), n[3] => (0.0, 0.0, 1.0), n[4] => (0.0, 0.0, 1.0),
                                        n[5] => (0.0, 0.0, 1.0), n[6] => (0.0, 0.0, 0.5)]),
                 ParameterSeed(loads = [loads[3] => (0.0, 0.0, 1.0), loads[4] => (0.0, 0.0, 1.0)]),
                 ParameterSeed(loads = [loads[1] => (1.0, 0.0, 0.0)])]
        refs = ((p -> _es_portal(Ic = p)[1], 8e-5), (p -> _es_portal(Ib = p)[1], 2e-4),
                (p -> _es_portal(H = p)[1], 4.0), (p -> _es_portal(w = p)[1], -1e4),
                (p -> _es_portal(Hx = p)[1], 2e4))
        modes = 1:3
        d = buckling_tangent(model, f, r, modes, seeds)
        # The beam's I moves λ by ~1e-6 to 1e-4 per relative unit: at the default step the
        # change is ~1e-8 of λ, against the exact root solve's rounding floor of ~1e-13 of λ
        # (0062 §4.3, `_polish`; the linear pencil's eigensolver reached ~1e-15), so it takes
        # a 10× step (the Richardson remainder, O(h⁴), stays ≪ the FD tolerance).
        steps = (_ES_FD_STEP, 10 * _ES_FD_STEP, _ES_FD_STEP, _ES_FD_STEP, _ES_FD_STEP)
        for (j, (mk, p0)) in enumerate(refs)
            ref, conv = _es_fd(p -> solve_buckling!(mk(p); n = 4).load_factors[modes], p0; step = steps[j])
            @test conv
            @test isapprox(d[:, j], ref; rtol = _ES_FD_RTOL)
        end
        # Independent of the normalisation of φ.
        r2 = BucklingResult(r.load_factors, -3.0 .* r.mode_shapes, r.members, r.bound, r.count)
        @test isapprox(buckling_tangent(model, f, r2, modes, seeds), d; rtol = 1e-12)
        # A column LineLoad along the member axis: the seed moves N through the fixed-end
        # forces Q as well as through u (the vertical beam load w has no axial Q).
        mc, _, _, lc = _es_portal(wc = -5e4)
        rc = solve_buckling!(mc; n = 4)
        dc = buckling_tangent(mc, factor_stiffness(mc), rc, modes,
                              [ParameterSeed(loads = [lc[k] => (0.0, 0.0, 1.0) for k in 5:8])])
        ref, conv = _es_fd(p -> solve_buckling!(_es_portal(wc = p)[1]; n = 4).load_factors[modes], -5e4)
        @test conv
        @test isapprox(dc[:, 1], ref; rtol = _ES_FD_RTOL)
        # Gable rise (node 4 up): tilts both beam elements, which carry shear and moment, so
        # the seed moves N through dR·(K u + Q) as well as through K and u (the H and W
        # seeds move nodes along the members' axes only).
        mg, _, ng, _ = _es_portal(rise = 0.3)
        rg = solve_buckling!(mg; n = 4)
        dg = buckling_tangent(mg, factor_stiffness(mg), rg, modes,
                              [ParameterSeed(nodes = [ng[4] => (0.0, 0.0, 1.0)])])
        ref, conv = _es_fd(p -> solve_buckling!(_es_portal(rise = p)[1]; n = 4).load_factors[modes], 0.3)
        @test conv
        @test isapprox(dg[:, 1], ref; rtol = _ES_FD_RTOL)
    end

    @testset "buckling: errors" begin
        model, els, nodes = _es_column(Iz = 2e-5, Iy = 2e-5)       # repeated pairs
        r = solve_buckling!(model; n = 4)
        f = factor_stiffness(model)
        s = [ParameterSeed(frames = [els[1] => (; Iy = 1.0)])]
        @test_throws ArgumentError buckling_tangent(model, f, r, [1], s)
        model, els, nodes = _es_column()
        r = solve_buckling!(model; n = 3)
        f = factor_stiffness(model)
        s = [ParameterSeed(frames = [els[1] => (; Iy = 1.0)])]
        @test buckling_tangent(model, f, r, [1, 2], s) isa Matrix{Float64}
        @test_throws ArgumentError buckling_tangent(model, f, r, [3], s)   # last mode
        # The state must be the first-order one solve_buckling! wrote, on the current edit log
        # (0067 U-j, critic 25 Dec 2026): a later solve_pdelta! is refused by name; an edit since
        # the solve by displacement_adjoint's check, which every mode reaches.
        mp, elp, _ = _es_column()
        rp = solve_buckling!(mp; n = 3)
        sp = [ParameterSeed(frames = [elp[1] => (; Iy = 1.0)])]
        @test buckling_tangent(mp, factor_stiffness(mp), rp, [1], sp) isa Matrix{Float64}
        solve_pdelta!(mp)
        @test_throws r"holds a solve_pdelta! state" buckling_tangent(mp, factor_stiffness(mp), rp, [1], sp)
        # a post_process! that wrote no reactions (targets = :elements) leaves _reactions_from = :none
        mq, elq, _ = _es_column()
        rq = solve_buckling!(mq; n = 3)
        Asap.post_process!(mq; targets = :elements)
        sq = [ParameterSeed(frames = [elq[1] => (; Iy = 1.0)])]
        @test_throws r"its reactions were not written for model.u" buckling_tangent(mq, factor_stiffness(mq), rq, [1], sq)
        mp, elp, _ = _es_column()
        rp = solve_buckling!(mp; n = 3)
        mp.loads[1].value = 1.1 .* mp.loads[1].value; update!(mp; loads_only = true)
        @test_throws r"from before the last update!" buckling_tangent(mp, factor_stiffness(mp), rp, [1], sp)
        # Stale result: a section changed and the model re-processed and re-solved.
        els[2].section = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 2e-5, Iy = 1.2e-5, J = 1e-5, ρ = 7850.0)
        (process!(model); Asap._first_order_state!(model, "test"))
        @test_throws ArgumentError buckling_tangent(model, factor_stiffness(model), r, [1], s)
        # Shell elements: the shell geometric stiffness has no generic kernel.
        sm, grid, shells = _es_strip()
        a = grid[1, 1]; b = grid[4, 1]
        beam = Element(a, b, Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 3e-5, Iy = 8e-5, J = 1e-5, ρ = 7850.0))
        mixed = Model(collect(vec(grid)), [beam], shells, Asap.AbstractLoad[NodeForce(b, ustrip.(u"N", [-1e3u"N", 0.0u"N", 0.0u"N"]))])
        rb = solve_buckling!(mixed; n = 3)
        @test_throws ArgumentError buckling_tangent(mixed, factor_stiffness(mixed), rb, [1],
                                                    [ParameterSeed(frames = [beam => (; Iy = 1.0)])])
    end
end

# Area F item 8: density and spring-stiffness seeds. Oracles: M ∝ ρ with K independent of
# ρ, so dλ/dρ = −λ/ρ (closed form, frames and shells, each mass type); a spring's
# stiffness through Richardson central differences of the full analysis.
function _es_spring_column(; k = 2e5, kr = 3e5)
    model, els, nodes = _es_column()
    add_springs!(model, [Spring(nodes[3]; kx = k, ky = 0.5k, krx = kr)])
    process!(model)
    return model, els, nodes
end

@testset "Eigenvalue sensitivities: density and spring seeds (area F)" begin
    for type in (MASS_CONSISTENT, MASS_CONSISTENT_NO_ROTATION, MASS_LUMPED)
        model, els, _ = _es_column()
        r = modal_analysis(model; n_modes = 6, mass_type = type)
        d = modal_tangent(model, r, 1:4, [ParameterSeed(frames = [e => (; ρ = 1.0) for e in els])])
        @test isapprox(d[:, 1], -(r.omegas[1:4] .^ 2) ./ 7850.0; rtol = _ES_CF_RTOL)
    end
    for type in (MASS_CONSISTENT, MASS_LUMPED)
        model, _, shells = _es_strip()
        r = modal_analysis(model; n_modes = 5, mass_type = type)
        d = modal_tangent(model, r, 1:4, [ParameterSeed(shells = [s => (; m = s.section.t, I = s.section.t^3 / 12) for s in shells])])   # dρ = 1
        @test isapprox(d[:, 1], -(r.omegas[1:4] .^ 2) ./ 2400.0; rtol = _ES_CF_RTOL)
    end
    model, _, _ = _es_spring_column()
    sp = model.springs[1]
    seeds = [ParameterSeed(springs = [sp => (1.0, 0.5, 0.0)]),
             ParameterSeed(springs = [sp => (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)])]
    refs = ((p -> _es_spring_column(k = p)[1], 2e5), (p -> _es_spring_column(kr = p)[1], 3e5))
    for type in (MASS_CONSISTENT, MASS_LUMPED)
        r = modal_analysis(model; n_modes = 6, mass_type = type)
        d = modal_tangent(model, r, 1:4, seeds)
        for (j, (mk, p0)) in enumerate(refs)
            ref, conv = _es_fd(p -> _es_λ(mk(p), 6, type)[1:4], p0)
            @test conv
            @test maximum(abs, ref) > 0
            @test isapprox(d[:, j], ref; rtol = _ES_FD_RTOL)
        end
    end
    @test_throws ArgumentError ParameterSeed(springs = [sp => (1.0, 0.0)])         # 2 components
    @test_throws ArgumentError ParameterSeed(springs = [els_ => (1.0, 0.0, 0.0) for els_ in model.frame_elements[1:1]])
    other = Spring(model.nodes[2]; kx = 1.0, ky = 1.0, kz = 1.0)
    r = modal_analysis(model; n_modes = 6)
    @test_throws ArgumentError modal_tangent(model, r, [1], [ParameterSeed(springs = [other => (1.0, 0.0, 0.0)])])
end

# Area F item 9: mode-shape derivatives by Nelson's method. Oracles: closed forms (all-ρ
# scaling: φ ∝ ρ^(-1/2), so dφ = −φ/(2ρ); all-E scaling: φ unchanged, dφ = 0), and
# Richardson central differences of the full analysis with each mode's sign aligned to φ,
# at a relative step of 1e-2: plain central differences of the shapes reach their
# round-off floor near 1e-3 (spring k: 1.6e-7 at 1e-3, 3.7e-6 at 1e-4; portal Ic, modes
# 8 % apart: 1.6e-7 at 1e-3), so R(1e-3) vs R(5e-4) does not converge, while truncation
# at 1e-2 is ≤ 1.1e-4 before extrapolation (measured 15 Dec 2026).
_es_φ(model, nm, type, modes, φ0) = begin
    Φ = modal_analysis(model; n_modes = nm, mass_type = type).mode_shapes[:, modes]
    for (a, _) in enumerate(modes)
        dot(Φ[:, a], φ0[:, a]) < 0 && (Φ[:, a] .*= -1)
    end
    vec(Φ)
end

@testset "Mode-shape derivatives (Nelson; area F)" begin
    @testset "closed forms: all-ρ and all-E scaling" begin
        model, els, _ = _es_column()
        for type in (MASS_CONSISTENT, MASS_LUMPED)
            r = modal_analysis(model; n_modes = 6, mass_type = type)
            d = mode_shape_tangent(model, r, 1:4, [ParameterSeed(frames = [e => (; ρ = 1.0) for e in els]),
                                                   ParameterSeed(frames = [e => (; E = 1.0) for e in els])])
            Φ = r.mode_shapes[:, 1:4]
            @test isapprox(d[:, :, 1], -Φ ./ (2 * 7850.0); rtol = _ES_CF_RTOL)
            @test maximum(abs, d[:, :, 2]) <= _ES_CF_RTOL * maximum(abs, Φ) / 200e9
        end
    end
    @testset "finite differences: frames, shells, springs" begin
        model, els, n, _ = _es_portal()
        H = 4.0
        cases = [(model, [ParameterSeed(frames = [els[k] => (; Iy = 1.0) for k in _ES_COLS]),
                          ParameterSeed(frames = [els[k] => (; A = 1.0) for k in _ES_BEAMS]),
                          ParameterSeed(nodes = [n[2] => (0.0, 0.0, 0.5), n[3] => (0.0, 0.0, 1.0), n[4] => (0.0, 0.0, 1.0),
                                                 n[5] => (0.0, 0.0, 1.0), n[6] => (0.0, 0.0, 0.5)])],
                  [(p -> _es_portal(Ic = p)[1], 8e-5), (p -> _es_portal(Ab = p)[1], 0.012), (p -> _es_portal(H = p)[1], H)],
                  6)]
        ms, grid, shells = _es_strip()
        push!(cases, (ms, [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in shells]),
                           ParameterSeed(nodes = [grid[2, 2] => (0.0, 1.0, 0.0)])],
                      [(p -> _es_strip(t = p)[1], 0.2), (p -> _es_strip(y2 = p)[1], 1.0)], 5))
        mk, _, _ = _es_spring_column()
        push!(cases, (mk, [ParameterSeed(springs = [mk.springs[1] => (1.0, 0.5, 0.0)])],
                      [(p -> _es_spring_column(k = p)[1], 2e5)], 6))
        for (m, seeds, refs, nm) in cases, type in (MASS_CONSISTENT, MASS_LUMPED)
            r = modal_analysis(m; n_modes = nm, mass_type = type)
            modes = 1:4
            d = mode_shape_tangent(m, r, modes, seeds)
            for (j, (mf, p0)) in enumerate(refs)
                ref, conv = _es_fd(p -> _es_φ(mf(p), nm, type, modes, r.mode_shapes[:, modes]), p0; step = 1e-2)
                @test conv
                dj = vec(d[:, :, j])
                @test maximum(abs, ref) > 0
                @test isapprox(dj, ref; rtol = _ES_FD_RTOL, atol = _ES_FD_RTOL * maximum(abs, ref))
            end
        end
    end
    @testset "errors" begin
        model, els, _ = _es_column(Iz = 1e-5, Iy = 1e-5)                   # repeated bending pairs
        r = modal_analysis(model; n_modes = 6)
        s = [ParameterSeed(frames = [els[1] => (; Iz = 1.0)])]
        @test_throws ArgumentError mode_shape_tangent(model, r, [1], s)
        model, els, _ = _es_column()
        r = modal_analysis(model; n_modes = 6)
        @test_throws ArgumentError mode_shape_tangent(model, r, [6], s)     # last mode
        @test_throws ArgumentError mode_shape_tangent(model, r, [1], [ParameterSeed(factor = 1.0)])
    end
end

# Area F item 10: a TributaryLoad profile seed on buckling (the profile moves N through u
# and the beam's fixed-end forces). Oracle: Richardson differences of solve_buckling!.
@testset "buckling: TributaryLoad profile seed (area F)" begin
    model, els, n, loads = _es_portal(trib = 1.0)
    r = solve_buckling!(model; n = 4)
    f = factor_stiffness(model)
    seeds = [ParameterSeed(loads = [loads[end] => (; positions = _ES_TRIB_DPOS, widths = _ES_TRIB_DW)])]
    d = buckling_tangent(model, f, r, 1:3, seeds)
    ref, conv = _es_fd(p -> solve_buckling!(_es_portal(trib = p)[1]; n = 4).load_factors[1:3], 1.0)
    @test conv
    @test maximum(abs, ref) > 0
    @test isapprox(d[:, 1], ref; rtol = _ES_FD_RTOL)
end

# Area F item 9b: participation factors and effective modal masses (user decision 15 Dec
# 2026: r includes the restrained DOFs; ENGINEERING JUDGMENT). Oracles: the hand check
# ρAL/2 (one-element lumped cantilever), Σ over all modes = the direct total, lumped mass
# ⇒ the free-DOF-only definition and the hand-summed free mass agree exactly, a short
# bottom member ⇒ the support coupling is nonzero under a consistent mass (total above the
# free mass, measured 305 vs 300 kg; below the 314 kg structure); derivatives
# against Richardson differences of the full analysis (sign-aligned Γ).
_es_free_part(model, r) = begin
    M = assemble_mass_matrix(model; type = r.mass_type); fr = model._freeDOFs
    Rg = zeros(model.nDOFs, 3)
    for n in model.nodes, c in 1:3; Rg[n.globalID[c], c] = 1.0; end
    Mf = Matrix(M[fr, fr]); Rf = Rg[fr, :]
    (transpose(r.mode_shapes[fr, :]) * (Mf * Rf), vec(sum(Rf .* (Mf * Rf); dims = 1)))
end
function _es_bottom_column(; hb = 0.3, H = 4.0, A = 0.01, ρ = 7850.0, I = 2e-5)
    zs = [0.0, hb, hb + (H - hb) / 2, H]
    nodes = [Node([0.0, 0.0, z], k == 1 ? :fixed : :free) for (k, z) in enumerate(zs)]
    sec = Section(; A = A, E = 200e9, G = 80e9, Iz = I, Iy = 0.6I, J = 1e-5, ρ = ρ)
    model = Model(nodes, [Element(nodes[k], nodes[k + 1], sec) for k in 1:3], Asap.AbstractLoad[])
    process!(model)
    return model
end

@testset "Modal participation and its derivatives (area F)" begin
    @testset "hand check: one-element lumped cantilever, total = ρAL/2" begin
        A, ρ, L = 0.01, 7850.0, 3.0
        nodes = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, L], :free)]
        model = Model(nodes, [Element(nodes[1], nodes[2], Section(; A = A, E = 200e9, G = 80e9, Iz = 2e-5, Iy = 1e-5, J = 1e-5, ρ = ρ))],
                      Asap.AbstractLoad[])
        process!(model)
        r = modal_analysis(model; n_modes = 6, mass_type = MASS_LUMPED)
        p = modal_participation(model, r)
        @test p.total ≈ fill(ρ * A * L / 2, 3) rtol = 1e-12
        @test vec(sum(p.mass; dims = 1)) ≈ p.total rtol = 1e-10            # all 6 modes
    end
    @testset "lumped: equals the free-DOF definition; all modes = direct total" begin
        model = _es_bottom_column()
        nf = length(model._freeDOFs)
        r = modal_analysis(model; n_modes = nf, mass_type = MASS_LUMPED)
        p = modal_participation(model, r)
        Γb, freemass = _es_free_part(model, r)
        @test maximum(abs, p.gamma .- Γb) <= 1e-12 * maximum(abs, Γb)
        @test p.total ≈ freemass rtol = 1e-12
        @test vec(sum(p.mass; dims = 1)) ≈ p.total rtol = 1e-10
    end
    @testset "consistent: all modes = direct total; the support coupling is nonzero" begin
        model = _es_bottom_column()
        nf = length(model._freeDOFs)
        r = modal_analysis(model; n_modes = nf, mass_type = MASS_CONSISTENT)
        p = modal_participation(model, r)
        Γb, freemass = _es_free_part(model, r)
        @test vec(sum(p.mass; dims = 1)) ≈ p.total rtol = 1e-10
        # total − free mass = 2 r_fᵀ M_fr r_r + ‖M_fr r_r‖² (M_ff⁻¹): positive for a consistent
        # frame mass (positive translational coupling); below the structure's mass here.
        @test all(p.total .> freemass .* (1 + 1e-3))
        @test all(p.total .< 7850.0 * 0.01 * 4.0)
        @test maximum(abs, p.gamma .- Γb) > 1e-3 * maximum(abs, Γb)
    end
    @testset "derivatives: Richardson differences" begin
        model, els, n, _ = _es_portal()
        H = 4.0
        seeds = [ParameterSeed(frames = [els[k] => (; Iy = 1.0) for k in _ES_COLS]),
                 ParameterSeed(nodes = [n[2] => (0.0, 0.0, 0.5), n[3] => (0.0, 0.0, 1.0), n[4] => (0.0, 0.0, 1.0),
                                        n[5] => (0.0, 0.0, 1.0), n[6] => (0.0, 0.0, 0.5)]),
                 ParameterSeed(frames = [els[k] => (; ρ = 1.0) for k in _ES_BEAMS])]
        refs = [(p -> _es_portal(Ic = p)[1], 8e-5), (p -> _es_portal(H = p)[1], H),
                (p -> _es_portal(ρb = p)[1], 7850.0)]
        modes = 1:4
        for type in (MASS_CONSISTENT, MASS_LUMPED)
            r = modal_analysis(model; n_modes = 6, mass_type = type)
            d = modal_participation_tangent(model, r, modes, seeds)
            φ0 = r.mode_shapes[:, modes]
            for (j, (mk, p0)) in enumerate(refs)
                f = p -> begin
                    m = mk(p); rp = modal_analysis(m; n_modes = 6, mass_type = type)
                    pp = modal_participation(m, rp)
                    sg = [sign(dot(rp.mode_shapes[:, i], φ0[:, a])) for (a, i) in enumerate(modes)]
                    vcat(vec(pp.gamma[modes, :] .* sg), vec(pp.mass[modes, :]), pp.total)
                end
                ref, conv = _es_fd(f, p0; step = 1e-2)
                @test conv
                got = vcat(vec(d.gamma[:, :, j]), vec(d.mass[:, :, j]), d.total[:, j])
                @test maximum(abs, ref) > 0
                @test isapprox(got, ref; rtol = _ES_FD_RTOL, atol = _ES_FD_RTOL * maximum(abs, ref))
            end
        end
    end
end
