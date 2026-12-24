# Shell resultant recovery on the MITC3+ element (register A-44 piece 4, fixes A-45 and
# the composite recovery path of A-20; design note docs/mitc3plus_plan.md §6, §9.1 last
# bullet, Q9, Q15, Q17).
#
# Source: [2014] Lee, Lee & Bathe, "The MITC3+ shell element and its performance",
# Computers and Structures 138 (2014) 12–23 (corpus `lee-lee-bathe-2014-mitc3plus`),
# Eqs. (7), (15)–(17), PDF pp. 2–4. Every window below was written before the run;
# windows are ENGINEERING JUDGMENT unless marked derived or exact.

using Test
using Asap
using Asap: solve!   # internal (0067: not exported)
using Asap: ShellForcesWorkspace, ShellInternalForces, bending_moments, bending_moments!,
    membrane_forces   # internal (0067: not exported)
using LinearAlgebra
using Random

# Unsymmetric laminate [0 / 45 / −30] of test_composite_mitc3plus.jl: A, B, D, H full.
_rc_ply(t, θ) = (; t, E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, θ, ρ = 0.0, G13 = 7.17e9, G23 = 3.0e9)
const _RC_UNSYM = _angle_ply_section([_rc_ply(0.03, 0.0), _rc_ply(0.05, π / 4), _rc_ply(0.02, -π / 6)])

# A general triangle, tilted out of the global xy plane so that R is not the identity (m).
const _RC_X = [0.1 -0.2 0.3; 2.1 0.2 0.5; 0.9 1.5 -0.4]

"""Three free nodes at the rows of `X` with globalIDs 1:18."""
function _rc_nodes(X)
    nodes = ntuple(i -> Node(X[i, :], :free), 3)
    for (i, n) in enumerate(nodes)
        n.globalID = collect(6(i - 1) + 1:6i)
    end
    return nodes
end

# Both element builders put the section and output frame on the element's own axes
# (`own_axes`), so the resultants these kernel tests read are in element axes (A-497: the
# material frame; the rotation to it is tested in test_material_orientation.jl).
function _rc_shell(X; t = 0.1, E = 3e10, ν = 0.2, κ = 5 / 6)
    nodes = _rc_nodes(X)
    el = ShellTri3(nodes, iso_section(; t = t, E = E, ν = ν, ρ = 0.0, κ = κ); own_axes(nodes)...)
    process!(el)
    return el
end

function _rc_composite(X, lam)
    nodes = _rc_nodes(X)
    el = ShellTri3(nodes, lam; own_axes(nodes)...)
    process!(el)
    el.globalID = collect(1:18)
    return el
end

"""The test's own oracle of the element-mean shear (note §6): the uncondensed 20×20 of
the MITC3+ kernel on the rigidities `Db`, `H` the stiffness uses, the bubble
b = −K_bb⁻¹K_bc·d (a dense solve on the completed matrix), and the mean of
H·γ(r, s) of [2014] Eq. (17) over the element by the edge-midpoint rule, exact for the
linear field. Also returns b."""
function _rc_mean_Q(el, d, Db, H)
    ec = el._ecoords_e
    gradN = zeros(3, 2)
    Asap._compute_gradN_Ae!(gradN, ec)
    K = zeros(20, 20)
    Asap._add_mitc3plus_bending_shear!(K, zeros(3, 18), zeros(3, 18), zeros(2, 20), zeros(2, 20),
        zeros(1, 20), gradN, ec, el.area, Db, H, Asap.MITC3PLUS_D)
    Asap._complete_lt!(K)
    b = -(K[19:20, 19:20] \ (K[19:20, 1:18] * d))
    Bc, Bĉ = zeros(2, 20), zeros(1, 20)
    Asap._mitc3plus_shear_B!(Bc, Bĉ, ec, Asap.MITC3PLUS_D)
    u20 = [d; b]
    xr, yr, xs, ys, J = Asap._tri_jacobian(ec)
    JinvT = [ys -yr; -xs xr] / J
    γ(r, s) = Bc * u20 .+ ((Bĉ * u20)[1] / 3) .* (JinvT * [3s - 1, 1 - 3r])
    γmean = (γ(0.5, 0.0) + γ(0.5, 0.5) + γ(0.0, 0.5)) / 3
    return H * γmean, b, H * (Bc[:, 1:18] * d)
end

"""Centroid resultants of `el` for the local DOFs `d` (u_e = Rᵀd, so R·u_e = d)."""
_rc_recover(el::ShellTri3, d) = Asap._shell_resultants!(zeros(8), el, el.R' * d)

@testset "Shell recovery on MITC3+ (A-44 piece 4)" begin

    # -------------------------------------------------------------------------
    # Q is the stiffness's element-mean shear (note §6): recovered Q = (1/A)∫H·γ dA of
    # the Eq. (17) field with the condensed bubble, to 1e-12 relative. κ = 0.8 for
    # the isotropic section (a recovery that used κ = 5/6 misses by 4 %); the unsymmetric
    # laminate (its H is full: a recovery with an isotropic shear modulus misses). The bubble must matter for the test to fail without it: checked.
    # -------------------------------------------------------------------------
    @testset "Q = element-mean shear of the stiffness: $name" for name in ("ShellTri3 κ = 0.8", "laminate")
        rng = Xoshiro(44)
        if name == "laminate"
            el = _rc_composite(_RC_X, _RC_UNSYM)
            Db, H = Matrix(_RC_UNSYM.D), Matrix(_RC_UNSYM.As)
            @test abs(H[1, 2]) > 1e-2 * H[1, 1]          # full H: the test can see a wrong one
        else
            el = _rc_shell(_RC_X; κ = 0.8)
            t, E, ν = 0.1, 3e10, 0.2                     # _rc_shell's defaults
            Db = iso_matrices(t, E, ν).D
            H = 0.8 * E / (2 * (1 + ν)) * t * Matrix(1.0I, 2, 2)
        end
        for _ in 1:5
            d = randn(rng, 18)
            Qmean, b, Qnobubble = _rc_mean_Q(el, d, Db, H)
            Q = _rc_recover(el, d)[7:8]
            @test norm(Q - Qmean) <= 1e-12 * norm(Qmean)
            @test norm(Qnobubble - Qmean) > 1e-3 * norm(Qmean)   # b ≠ 0 changes Q
        end
    end

    # -------------------------------------------------------------------------
    # One-element virtual-work identity (critic, piece 4): ties recovery to the stiffness
    # itself for both element types. Derived: δ with w = x (or w = y) at the corners in
    # the element frame, all other DOFs and the bubble 0, is a linear w with θ = 0, so its
    # curvature is zero, its membrane and drilling strains are zero, and its MITC3+ shear
    # is the constant (1, 0) (or (0, 1)) everywhere (constant-shear check, note §9.1);
    # the condensed equations hold for any bubble virtual value, so
    # δᵀ·local_K·d = ∫ e·H·γ(d) dA = A·Q_x (or A·Q_y) with Q the element mean = the
    # recovered centroid Q, for any d. Window 1e-12 relative.
    # -------------------------------------------------------------------------
    @testset "δᵀ·local_K·d = A·Q: $name" for name in ("ShellTri3 κ = 0.8", "laminate")
        rng = Xoshiro(47)
        el = name == "laminate" ? _rc_composite(_RC_X, _RC_UNSYM) : _rc_shell(_RC_X; κ = 0.8)
        K = Asap.local_K(el)
        δx, δy = zeros(18), zeros(18)
        for i in 1:3
            δx[6(i - 1) + 3] = el._ecoords_e[i, 1]
            δy[6(i - 1) + 3] = el._ecoords_e[i, 2]
        end
        for _ in 1:5
            d = randn(rng, 18)
            AQ = el.area .* _rc_recover(el, d)[7:8]
            @test norm([δx' * K * d, δy' * K * d] - AQ) <= 1e-12 * norm(AQ)
        end
    end

    # -------------------------------------------------------------------------
    # Centroid M (note §6, §9.1 last bullet). Derived: ∇f₄ = 0 at the barycentre (F1), so
    # the MITC3+ curvature there is Bb·d (`_Bbmat!`) and M = Db·Bb·d, today's formula; and
    # ∫∇f₄ dA = 0 (F2), so it is also the element mean of the curvature field including
    # the bubble, κ(r, s) = Bb·d + κ(f₄·b). The mean is taken by the edge-midpoint rule
    # (exact for the quadratic ∇f₄; f₄ = 27λ₁λ₂λ₃), where ∇f₄ ≠ 0, with the condensed b.
    # Exact up to rounding: 1e-12 relative.
    # -------------------------------------------------------------------------
    @testset "Centroid M = formula = element mean incl. bubble: $name" for name in ("ShellTri3", "laminate")
        rng = Xoshiro(45)
        el = name == "laminate" ? _rc_composite(_RC_X, _RC_UNSYM) : _rc_shell(_RC_X; κ = 0.8)
        if name == "laminate"
            B, Db, H = Matrix(_RC_UNSYM.B), Matrix(_RC_UNSYM.D), Matrix(_RC_UNSYM.As)
        else
            t, E, ν = 0.1, 3e10, 0.2                     # _rc_shell's defaults
            B = zeros(3, 3)
            Db = iso_matrices(t, E, ν).D
            H = 0.8 * E / (2 * (1 + ν)) * t * Matrix(1.0I, 2, 2)
        end
        gradN = zeros(3, 2)
        Asap._compute_gradN_Ae!(gradN, el._ecoords_e)
        Bm, Bb = zeros(3, 18), zeros(3, 18)
        Asap._Bmmat!(Bm, gradN)
        Asap._Bbmat!(Bb, gradN)
        for _ in 1:5
            d = randn(rng, 18)
            _, b, _ = _rc_mean_Q(el, d, Db, H)
            κmean = zeros(3)
            for (λ1, λ2, λ3) in ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5))
                g = 27 .* (λ2 * λ3 .* gradN[1, :] .+ λ1 * λ3 .* gradN[2, :] .+ λ1 * λ2 .* gradN[3, :])
                # κ of (θx, θy) = f₄·(bx, by), `_Bbmat!` signs: (θy,x, −θx,y, θy,y − θx,x)
                κb = [g[1] * b[2], -g[2] * b[1], g[2] * b[2] - g[1] * b[1]]
                @test norm(κb) > 1e-3 * norm(Bb * d)       # the bubble is there at the points
                κmean .+= (Bb * d .+ κb) ./ 3
            end
            Mformula = B * (Bm * d) + Db * (Bb * d)
            M = _rc_recover(el, d)[4:6]
            @test norm(M - Mformula) <= 1e-12 * norm(Mformula)
            @test norm(M - (B * (Bm * d) + Db * κmean)) <= 1e-12 * norm(Mformula)
        end
    end

    # -------------------------------------------------------------------------
    # One isotropic ply ≡ the isotropic section with the same E, ν, t (derived in
    # test_composite_mitc3plus.jl: A = t·Dps, B = 0, D = (t³/12)·Dps, H = (5/6)Gt·I), so
    # recovery must agree to rounding: 1e-12 relative per group (N, M, Q).
    # -------------------------------------------------------------------------
    @testset "Isotropic laminate ≡ ShellTri3" begin
        E, ν, t = 3e10, 0.2, 0.1
        sh = _rc_shell(_RC_X; t = t, E = E, ν = ν, κ = 5 / 6)
        G = E / (2 * (1 + ν))
        co = _rc_composite(_RC_X, ShellSection([(; t, E1 = E, E2 = E, G12 = G, ν12 = ν, θ = 0.0, ρ = 0.0)]))
        @test co.R == sh.R && co._ecoords_e == sh._ecoords_e
        rng = Xoshiro(46)
        for _ in 1:5
            u = randn(rng, 18) .* [1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2]
            s = ShellInternalForces(sh, u)
            c = ShellInternalForces(co, u)
            for f in ((:Nxx, :Nyy, :Nxy), (:Mxx, :Myy, :Mxy), (:Qxz, :Qyz))
                a = [getfield(s, k) for k in f]
                @test norm([getfield(c, k) for k in f] - a) <= 1e-12 * norm(a)
            end
        end
    end

    # -------------------------------------------------------------------------
    # Composite constant-field patches on the [2004] Fig. 11 mesh (PDF p. 12), the
    # unsymmetric laminate: the exact Kirchhoff field of test_composite_mitc3plus.jl
    # (shown there to satisfy K·d* = F) recovered in every element: N = Aε₀ + Bκ,
    # M = Bε₀ + Dκ to 1e-10 relative (note §9.1), and Q = 0: the field's displacement
    # shear is zero, so the condensed bubble is zero and Eq. (15) gives zero.
    # Q window 1e-10·(‖N‖ + ‖M‖/L), L = 10 m the patch size. The element frame is the
    # coordinates as given (R = I), as in the stiffness patch test.
    # -------------------------------------------------------------------------
    @testset "Composite patch (Fig. 11 mesh): $name" for (name, ε0s, κs) in (
            ("membrane", [1e-4, -0.5e-4, 0.8e-4], zeros(3)),
            ("bending", zeros(3), [1e-3, -0.6e-3, 0.4e-3]),
            ("both", [1e-4, -0.5e-4, 0.8e-4], [1e-3, -0.6e-3, 0.4e-3]))
        X = [0.0 0.0; 10.0 0.0; 10.0 10.0; 0.0 10.0; 2.0 2.0; 8.0 3.0; 8.0 7.0; 4.0 7.0]
        tris = ((1, 2, 5), (2, 6, 5), (2, 3, 6), (3, 7, 6), (3, 8, 7),
                (3, 4, 8), (4, 5, 8), (4, 1, 5), (5, 6, 8), (6, 7, 8))
        A, B, D = _RC_UNSYM.A, _RC_UNSYM.B, _RC_UNSYM.D
        N, M = A * ε0s + B * κs, B * ε0s + D * κs
        d = zeros(48)
        for n in 1:8
            x, y = X[n, 1], X[n, 2]
            o = 6(n - 1)
            d[o + 1] = ε0s[1] * x + ε0s[3] * y / 2
            d[o + 2] = ε0s[2] * y + ε0s[3] * x / 2
            d[o + 3] = -(κs[1] * x^2 + κs[2] * y^2 + κs[3] * x * y) / 2
            d[o + 4] = -(κs[2] * y + κs[3] * x / 2)
            d[o + 5] = κs[1] * x + κs[3] * y / 2
        end
        nodes = [Node([X[i, 1], X[i, 2], 0.0], :free) for i in 1:8]
        for (i, n) in enumerate(nodes)
            n.globalID = collect(6(i - 1) + 1:6i)
        end
        for tri in tris
            el = ShellTri3((nodes[tri[1]], nodes[tri[2]], nodes[tri[3]]), _RC_UNSYM)
            el._ecoords_e .= X[collect(tri), :]
            el.area = Asap._tri_jacobian(el._ecoords_e)[5] / 2
            el.R .= Matrix(1.0I, 18, 18)
            el.LCS .= [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]   # output frame = global = given
            # Br for the coordinates as given (process! would take the edge-1→2 frame).
            Asap._shell_local_K(el._ecoords_e, el.area, el.section, el.drilling_scale, false, el._Br)
            el.globalID = vcat((nodes[k].globalID for k in tri)...)
            s = ShellInternalForces(el, d)
            nN, nM = norm(N), norm(M)
            nN > 0 && @test norm([s.Nxx, s.Nyy, s.Nxy] - N) <= 1e-10 * nN
            nM > 0 && @test norm([s.Mxx, s.Myy, s.Mxy] - M) <= 1e-10 * nM
            @test norm([s.Qxz, s.Qyz]) <= 1e-10 * (nN + nM / 10)
        end
    end

    # -------------------------------------------------------------------------
    # §6 equilibrium (A-45; critic fixture crit_a44/qcheck.jl): cantilever strip L = 1 m,
    # width b = 0.2 m, t = 0.05 m, E = 200 GPa, ν = 0.3, clamped at x = 0, tip line load
    # of total P = 1 kN in −z (consistent: half at the two corner nodes); square cells
    # of two triangles (n1, n2, n4) and (n1, n4, n3), nx × ny = 20 × 4 and refined 40 × 8.
    # Every element reports in its material frame, global X, Y here (A-497), whatever its
    # edge 1→2 (the diagonal for the second triangle), so Q and M average as they are.
    # Sign (statics of the free end, Q on the +x face in +z): Q·b = −P, dM/dx = Q.
    #
    # (a) ENGINEERING JUDGMENT (note §6 statics; not derived for centroid M): the width resultant of the recovered moments of two
    #     neighbouring mid-span cell columns differs by −P·Δx, 1e-8 relative.
    # (b) Note §6, ENGINEERING JUDGMENT: −Q̄·b/P within 5 % of 1, Q̄ the mean over the
    #     elements with centroid in 0.3 < x < 0.7 m, and moving towards 1 under the
    #     refinement.
    # (c) Derived here (virtual work), exact: take the virtual field w* = 0 left of a cell
    #     column, 1 right of it, linear across it, every other DOF and the bubble 0 (b* is
    #     free: the condensed equations hold for any b*). It is a rigid translation outside
    #     the column, so only the column's elements work; its bending curvature is zero
    #     and its MITC3+ shear is the constant ∇w* = (1/h, 0) (linear w, θ = 0: the
    #     constant-shear kernel check, note §9.1), so δᵀK u = (1/h)∫_column Q_x dA =
    #     (1/h)·Σ A_e Q_x,c (the linear part of Eq. (17) has zero mean) = δᵀF = −P. So
    #     every column's area-mean Q_x times b is −P, to rounding: 1e-8 relative. (b) at
    #     the mid-span elements, whole columns, is then exact too, and (b)'s "towards 1"
    #     becomes "both at rounding": checked as |r_fine − 1| ≤ |r_coarse − 1| + 1e-10.
    # -------------------------------------------------------------------------
    @testset "§6 equilibrium: cantilever strip, κ = $κ" for κ in (5 / 6, 0.8)
        L, b, t, E, ν, P = 1.0, 0.2, 0.05, 200e9, 0.3, 1000.0
        function strip(nx, ny)
            grid = [Node([i / nx * L, j / ny * b, 0.0], i == 0 ? :fixed : :free) for i in 0:nx, j in 0:ny]
            els = ShellTri3[]
            for j in 1:ny, i in 1:nx
                n1, n2, n3, n4 = grid[i, j], grid[i+1, j], grid[i, j+1], grid[i+1, j+1]
                push!(els, ShellTri3((n1, n2, n4), iso_section(; t = t, E = E, ν = ν, ρ = 0.0, κ = κ)))
                push!(els, ShellTri3((n1, n4, n3), iso_section(; t = t, E = E, ν = ν, ρ = 0.0, κ = κ)))
            end
            loads = [NodeForce(grid[nx+1, j+1], [0.0, 0.0, -P / ny * ((j == 0 || j == ny) ? 0.5 : 1.0)]) for j in 0:ny]
            m = Model(vec(grid), els, loads)
            solve!(m)
            return m, els
        end
        ratio = Float64[]
        for (nx, ny) in ((20, 4), (40, 8))
            m, els = strip(nx, ny)
            h = L / nx
            Mcol, Qcol, Acol = zeros(nx), zeros(nx), zeros(nx)
            Qmid = Float64[]
            ws = ShellForcesWorkspace()
            for el in els
                s = ShellInternalForces(el, m.u, ws)
                Qg = [s.Qxz, s.Qyz]
                Mg = [s.Mxx s.Mxy; s.Mxy s.Myy]
                xc = sum(n.position[1] for n in el.nodes) / 3
                i = floor(Int, xc / h) + 1
                Mcol[i] += el.area * Mg[1, 1]; Qcol[i] += el.area * Qg[1]; Acol[i] += el.area
                0.3 < xc < 0.7 && push!(Qmid, Qg[1])
            end
            Mres, Qres = Mcol ./ Acol .* b, Qcol ./ Acol .* b
            mid = [i for i in 1:nx if 0.3 < (i - 0.5) * h < 0.7]
            for k in 1:length(mid)-1                                            # (a)
                @test abs((Mres[mid[k+1]] - Mres[mid[k]]) + P * h) <= 1e-8 * P * h
            end
            for i in 1:nx                                                       # (c)
                @test abs(Qres[i] + P) <= 1e-8 * P
            end
            r = -sum(Qmid) / length(Qmid) * b / P
            push!(ratio, r)
            println("§6 strip κ = $κ, $nx×$ny: −Q̄·b/P = $r, max|ΔM + PΔx|/(PΔx) = ",
                    maximum(abs((Mres[mid[k+1]] - Mres[mid[k]]) + P * h) for k in 1:length(mid)-1) / (P * h))
            @test abs(r - 1) <= 0.05                                            # (b)
        end
        @test abs(ratio[2] - 1) <= abs(ratio[1] - 1) + 1e-10                     # (b)
    end

    # -------------------------------------------------------------------------
    # A-705: recovery refuses an element whose nodes have no DOF numbers inside the
    # displacement vector (not in the processed model that gave it), naming the element,
    # instead of an unchecked read; the check allocates nothing.
    # -------------------------------------------------------------------------
    @testset "recovery refuses an element outside the model (A-705)" begin
        loose = ShellTri3(ntuple(i -> Node(_RC_X[i, :], :free), 3),
                          iso_section(; t = 0.1, E = 3e10, ν = 0.2, ρ = 0.0); own_axes(ntuple(i -> Node(_RC_X[i, :], :free), 3))...)
        process!(loose)
        @test_throws "its nodes have no DOF numbers" ShellInternalForces(loose, zeros(18))
        @test_throws "id :shell" bending_moments(loose, zeros(18))
        el = _rc_shell(_RC_X)                                  # globalIDs 1:18
        @test_throws "length 12" membrane_forces(el, zeros(12))
        u = randn(Xoshiro(9), 18); ws = ShellForcesWorkspace(); M = zeros(3)
        bending_moments!(M, el, u, ws)
        @test (@allocated bending_moments!(M, el, u, ws)) == 0
    end

end
