#=
Frame local axes: the one rule (review U-5, signed off 12 Dec 2026; conventions §3.1)
====================================================================================

With h = ‖x × Z‖ for the unit local x:
1. h ≥ 1e-3 (FRAME_VERTICAL_BAND): reference z̄ = unit(Z − (x·Z)x), up in the vertical
   plane through the member;
2. h < 1e-6 (FRAME_VERTICAL_TOL): z̄ = unit(X − (x·X)x), so a column has y = +X in either
   direction (user, 12 Dec 2026);
3. in between: refused, naming the element.
Then ȳ = z̄ × x and the roll Ψ: y = cos Ψ ȳ + sin Ψ z̄, z = −sin Ψ ȳ + cos Ψ z̄ (default
Ψ = π/2: y = z̄).

Oracles (none read `_lcs_unit`): the rule written out by hand below (`_fa_rule`); exact
values for horizontal members and columns; and invariance. Rotating a model about Z by θ
(columns rolled by ±θ, which is what rotating a column's own axes means: a +Z column's
y(Ψ) rotated by θ is y(Ψ + θ), a −Z column's is y(Ψ − θ)) rotates every global result and
leaves every local result unchanged, for members in every direction rule 1 covers: along
±X, ±Y, skew, sloped in the X–Z and Y–Z planes, just beyond the band, eccentric, released,
under every member load type. Rotating by an arbitrary 3D rotation with roll-symmetric
sections (Iz = Iy, no offsets) rotates the global results. Translation changes nothing.
Before U-5 the ±X, Y–Z and band-side checks fail: a member along −X had y = −Z, a rafter
along Y had its strong axis flat, a member 1e-7 rad off Y took another branch, and a
column's y flipped with its direction (−X along +Z, +X along −Z).
=#

using Test
using Asap
using Asap: ElementInternalForces   # internal (0067: not exported)
using LinearAlgebra

"""The rule, by hand: local axes (x, y, z) of unit `x` at roll `Ψ`."""
function _fa_rule(x, Ψ)
    x = x ./ norm(x)
    h = norm(cross(x, [0.0, 0.0, 1.0]))
    # Z − (x·Z)x, its Z entry 1 − x_Z² written x_X² + x_Y² (equal for a unit x; the
    # subtraction loses ~1e-13 near the band edge)
    zb = h >= 1e-3 ? [-x[3] * x[1], -x[3] * x[2], x[1]^2 + x[2]^2] ./ h :
         h < 1e-6 ? normalize([1.0, 0.0, 0.0] .- x[1] .* x) : error("band")
    yb = normalize(cross(zb, x))
    return x, cos(Ψ) .* yb .+ sin(Ψ) .* zb, -sin(Ψ) .* yb .+ cos(Ψ) .* zb
end

_fa_Rz(θ) = [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]

const _FA_SEC = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)      # Iz ≠ Iy
const _FA_SYM = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 5e-5, Iy = 5e-5, J = 2e-6, ρ = 7850.0)      # Iz = Iy

"""A 3D frame with members in every direction rule 1 covers, built at positions `P(p)`
with global vectors `V(v)` (a rotation and/or a translation of the reference frame), and
column rolls shifted by `dΨ` (+Z columns +dΨ, −Z columns −dΨ). Returns the solved model
and its elements in a fixed order."""
function _fa_frame(P, V; dΨ = 0.0, sec = _FA_SEC, ecc = true)
    c = [(0.0, 0.0), (6.0, 0.0), (6.0, 5.0), (0.0, 5.0)]
    base = [Node(P([x, y, 0.0]), :fixed) for (x, y) in c]
    top = [Node(P([x, y, 3.5]), :free) for (x, y) in c]
    ridge = Node(P([3.0, 2.5, 5.2]), :free)                     # apex: rafters in all directions
    tip = Node(P([6.0, 5.0 + 4.0, 3.5 + 4.0 * 3.2e-3]), :free)  # a Y beam sloped 3.2e-3 (Y–Z plane)
    hang = Node(P([3.0, 2.5, 1.5]), :free)                      # below the apex, a −Z hanger
    E = Element[]
    for i in 1:4                                               # columns: +Z, rolled
        col = Element(base[i], top[i], sec); col.Ψ = π / 2 + 0.3i + dΨ; push!(E, col)
    end
    push!(E, Element(top[1], top[2], sec))                     # +X
    push!(E, Element(top[3], top[4], sec; release = :fixedfree))   # −X, released
    push!(E, Element(top[2], top[3], sec; eccentricity = ecc ? (0.0, 0.0, 0.15, -0.05) : nothing))  # +Y, offset
    push!(E, Element(top[1], top[4], sec; release = :freefixed))   # +Y, released (reversed: −Y below)
    push!(E, Element(top[4], top[1], sec))                     # −Y (parallel duplicate, other way)
    for i in 1:4                                               # rafters: skew, sloped
        r = Element(top[i], ridge, sec); r.Ψ = π / 2 + 0.1 * (i - 2); push!(E, r)
    end
    push!(E, Element(top[3], tip, sec))                        # Y–Z plane, slope 3.2e-3
    hg = Element(ridge, hang, sec); hg.Ψ = π / 2 - dΨ; push!(E, hg)   # −Z hanger (vertical)
    loads = Asap.AbstractLoad[
        LineLoad(E[5], V([0.0, 0.0, -9.0e3])), LineLoad(E[6], V([1.0e3, 0.0, -7.0e3])),
        PointLoad(E[7], 0.37, V([0.0, 2.0e3, -11.0e3])), LineLoad(E[10], V([0.0, 0.0, -4.0e3])),
        TributaryLoad(E[11], [0.0, 0.4, 1.0], [1.2, 2.0, 0.8], 3.0e3, Tuple(V([0.0, 0.0, -1.0]))),
        PointLoad(E[13], 0.6, V([500.0, -800.0, -6.0e3])), LineLoad(E[14], V([0.0, 300.0, -2.0e3])),
        NodeForce(top[1], V([12.0e3, 4.0e3, 0.0])), NodeForce(tip, V([0.0, 0.0, -5.0e3])),
        NodeMoment(ridge, V([1.0e3, -2.0e3, 0.5e3])), NodeForce(hang, V([300.0, 0.0, -2.0e3]))]
    nodes = [base; top; ridge; tip; hang]
    m = Model(nodes, E, loads)
    Asap._first_order_state!(m, "test")
    return m, E
end

_fa_close(a, b; rtol = 1e-9) = norm(a .- b) <= rtol * max(norm(a), norm(b))

@testset "Frame local axes: one rule (U-5)" begin
    @testset "the rule, by hand" begin
        dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0.6, -0.8, 0], [-0.3, 0.2, 0],
                [cosd(30), 0, sind(30)], [-cosd(30), 0, sind(30)], [0, cosd(30), sind(30)],
                [0, -cosd(30), -sind(30)], [0.3, -0.5, 0.7], [0, 2e-3, 1], [1.5e-3, 0, -1],
                [0, 0, 1], [0, 0, -1], [5e-7, 0, 1], [0, -3e-7, -1], [1, 1e-7, 0], [-1e-5, 1, 0]]
        for x in dirs, Ψ in (π / 2, 0.0, 0.4, -1.3)
            ax = Asap.lcs(float.(x), Ψ)
            hx, hy, hz = _fa_rule(float.(x), Ψ)
            @test isapprox(ax[1], hx; atol = 1e-15)
            @test isapprox(ax[2], hy; atol = 1e-14)
            @test isapprox(ax[3], hz; atol = 1e-14)
            @test isapprox(cross(ax[1], ax[2]), ax[3]; atol = 1e-14)     # right-handed
        end
    end

    @testset "exact values: horizontal y = +Z in any plan direction; columns y = +X" begin
        for θ in range(0, 2π; length = 73)
            ax = Asap.lcs([cos(θ), sin(θ), 0.0], π / 2)
            @test ax[2][3] == 1.0                                # exactly (engine core_forces check)
            @test isapprox(ax[3], [sin(θ), -cos(θ), 0.0]; atol = 1e-15)   # z = x × Z
        end
        @test Asap.lcs([0.0, 0.0, 1.0], π / 2)[2:3] ≈ [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] atol = 1e-15
        @test Asap.lcs([0.0, 0.0, -1.0], π / 2)[2:3] ≈ [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]] atol = 1e-15
        # rafters along ±Y: strong axis (local y) in the vertical plane, up
        for s in (1.0, -1.0)
            y = Asap.lcs([0.0, s * cosd(30), sind(30)], π / 2)[2]
            @test isapprox(y, [0.0, -s * sind(30), cosd(30)]; atol = 1e-15)
        end
    end

    @testset "near-vertical band: both sides, in X and in Y, naming the element" begin
        sec = _FA_SEC
        for (h, ok) in ((5e-7, true), (0.99e-6, true), (1.01e-6, false), (5e-4, false),
                        (0.999e-3, false), (1.001e-3, true), (5e-3, true)),
            dir in ((1.0, 0.0), (0.0, -1.0))
            L = 3.0
            a = Node([0.0, 0.0, 0.0], :fixed)
            b = Node([L * h * dir[1], L * h * dir[2], L * sqrt(1 - h^2)], :free)
            el = Element(a, b, sec; id = :near_vertical)
            m = Model([a, b], [el], Asap.AbstractLoad[NodeForce(b, [1.0e3, 1.0e3, -1.0e3])])
            if ok
                process!(m)
                hx, hy, hz = _fa_rule(collect(b.position), π / 2)
                @test isapprox(el.LCS[2], hy; atol = 1e-12)
            else
                err = try process!(m); nothing catch e; e end
                @test err isa ArgumentError
                @test occursin("near_vertical", sprint(showerror, err))
            end
        end
    end

    @testset "rotation about Z (θ = $(θd) degrees): global results rotate, local results unchanged" for θd in (90.0, 180.0, 37.0, -121.0)
        θ = deg2rad(θd); Q = _fa_Rz(θ)
        m0, E0 = _fa_frame(identity, identity)
        m1, E1 = _fa_frame(p -> Q * p, v -> Q * v; dΨ = θ)
        for (n0, n1) in zip(m0.nodes, m1.nodes)
            @test _fa_close(Q * n0.displacement[1:3], n1.displacement[1:3])
            @test _fa_close(Q * n0.displacement[4:6], n1.displacement[4:6])
            if !all(n0.dof)
                @test _fa_close(Q * n0.reaction[1:3], n1.reaction[1:3])
                @test _fa_close(Q * n0.reaction[4:6], n1.reaction[4:6])
            end
        end
        for (k, (e0, e1)) in enumerate(zip(E0, E1))
            @test _fa_close(e0.forces, e1.forces)                       # local end forces
            f0 = ElementInternalForces(e0, m0; resolution = 9)
            f1 = ElementInternalForces(e1, m1; resolution = 9)
            for q in (:P, :Vy, :Vz, :T, :Mz, :My)
                @test _fa_close(getfield(f0, q), getfield(f1, q); rtol = 1e-8) ||
                      maximum(abs, getfield(f0, q)) < 1e-6 * maximum(abs, e0.forces)
            end
        end
    end

    @testset "arbitrary 3D rotation, roll-symmetric sections: global results rotate" begin
        # Rotations chosen so that no member lands in the near-vertical band.
        for (axis, θ) in (([1.0, 2.0, 3.0], 0.7), ([-0.4, 0.9, 0.1], 2.3))
            k = normalize(axis); K = [0 -k[3] k[2]; k[3] 0 -k[1]; -k[2] k[1] 0]
            Q = I + sin(θ) * K + (1 - cos(θ)) * K^2                       # Rodrigues
            m0, _ = _fa_frame(identity, identity; sec = _FA_SYM, ecc = false)
            m1, _ = _fa_frame(p -> Q * p, v -> Q * v; sec = _FA_SYM, ecc = false)
            for (n0, n1) in zip(m0.nodes, m1.nodes)
                @test _fa_close(Q * n0.displacement[1:3], n1.displacement[1:3])
                @test _fa_close(Q * n0.displacement[4:6], n1.displacement[4:6])
            end
        end
    end

    @testset "translation: results unchanged" begin
        t = [1.0e3, -2.0e3, 50.0]
        m0, E0 = _fa_frame(identity, identity)
        m1, E1 = _fa_frame(p -> p .+ t, identity)
        @test _fa_close(m0.u, m1.u; rtol = 1e-8)
        @test all(e -> _fa_close(e[1].forces, e[2].forces; rtol = 1e-8), zip(E0, E1))
    end
end
