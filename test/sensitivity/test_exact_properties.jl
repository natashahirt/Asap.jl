#=
Exact-property and sensitivity tests
====================================

Asap's static analyses are linear elastic, so the relations below hold exactly
(to round-off), not approximately. Each test compares two Asap solves, or an
Asap solve against a closed form that the element reproduces exactly; the one
convergence check (Navier plate) compares against a series solution.

Round-off tolerance. The models here are small (≤ ~2000 DOFs) and well
conditioned; a direct sparse solve has a relative forward error of order
cond(K)·eps. RTOL_EXACT = 1e-9 allows cond(K) up to ~1e6-1e7 and is still
orders of magnitude below any planted defect (see the mutation table in the
commit message that added this file).
=#

using Test
using Asap
using LinearAlgebra
using Unitful

const _SX_RTOL_EXACT = 1e-9

_sx_rel(a, b) = norm(a - b) / norm(b)

# -----------------------------------------------------------------------------
# Frames
# -----------------------------------------------------------------------------

const _SX_E = 200e9     # Pa
const _SX_G = 77e9      # Pa
const _SX_A = 1.0e-2    # m²
const _SX_I = 1.0e-4    # m⁴ (Iz = Iy, so the bending axis does not matter)
const _SX_J = 2.0e-4    # m⁴

_sx_section(; E = _SX_E, G = _SX_G) =
    Section(; A = _SX_A, E = E, G = G, Iz = _SX_I, Iy = _SX_I, J = _SX_J, ρ = 7850.0)

_sx_node(x, y, z, fix) = Node(ustrip.(u"m", [x * u"m", y * u"m", z * u"m"]), fix)

"""Irregular one-storey space frame: 4 fixed bases, 4 top nodes (one out of level),
4 columns, 4 beams, one wall brace and one roof diagonal. `load_sets` is a list of
(c, f) with f(nodes, elements, c) -> loads; all sets act together. Returns u."""
function _sx_space_frame(load_sets; E = _SX_E, G = _SX_G)
    nodes = [_sx_node(0.0, 0.0, 0.0, :fixed), _sx_node(4.0, 0.0, 0.0, :fixed),
             _sx_node(4.0, 3.0, 0.0, :fixed), _sx_node(0.0, 3.0, 0.0, :fixed),
             _sx_node(0.0, 0.0, 3.5, :free),  _sx_node(4.0, 0.0, 3.5, :free),
             _sx_node(4.5, 3.0, 3.2, :free),  _sx_node(0.0, 3.0, 3.5, :free)]
    sec = _sx_section(; E, G)
    pairs = [(1, 5), (2, 6), (3, 7), (4, 8), (5, 6), (6, 7), (7, 8), (8, 5), (1, 6), (5, 7)]
    els = [Element(nodes[i], nodes[j], sec) for (i, j) in pairs]
    loads = AbstractLoad[]
    for (c, f) in load_sets
        append!(loads, f(nodes, els, c))
    end
    model = Model(nodes, els, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return copy(model.u)
end

# Two load sets that share node 5, so an assembly that overwrites instead of
# accumulating nodal loads breaks superposition.
_sx_F1(nodes, els, c) = AbstractLoad[
    NodeForce(nodes[5], ustrip.(u"N", c .* [10e3, -5e3, -20e3] .* u"N")),
    LineLoad(els[5], ustrip.(u"N/m", c .* [0.0, 0.0, -4e3] .* u"N/m"))]
_sx_F2(nodes, els, c) = AbstractLoad[
    NodeForce(nodes[5], ustrip.(u"N", c .* [-3e3, 8e3, -6e3] .* u"N")),
    NodeMoment(nodes[7], ustrip.(u"N*m", c .* [2e3, 0.0, 1e3] .* u"N*m")),
    NodeForce(nodes[8], ustrip.(u"N", c .* [0.0, 7e3, -9e3] .* u"N"))]

"""Cantilever along x, fixed at x = 0, `n` equal elements, tip force `P` (N, 3-vector)."""
function _sx_cantilever(L, n, P; E = _SX_E, G = _SX_G)
    nodes = [_sx_node(L * (i - 1) / n, 0.0, 0.0, i == 1 ? :fixed : :free) for i in 1:(n + 1)]
    sec = _sx_section(; E, G)
    els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:n]
    model = Model(nodes, els, AbstractLoad[NodeForce(nodes[end], ustrip.(u"N", P .* u"N"))])
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return copy(model.u), nodes[end].globalID
end

"""Symmetric two-bay portal in the x-z plane, x ∈ [-6, 6]: three fixed columns,
beam split at x = ±3 and ±1.5. Beam elements all run left to right, so mirror-image
elements have opposite orientation. Symmetric vertical loads; returns (u, nodes)."""
function _sx_portal()
    xs = [-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0]
    top = [_sx_node(x, 0.0, 4.0, :free) for x in xs]
    base = [_sx_node(x, 0.0, 0.0, :fixed) for x in (-6.0, 0.0, 6.0)]
    sec = _sx_section()
    els = vcat([Element(top[i], top[i + 1], sec) for i in 1:(length(xs) - 1)],
               [Element(base[1], top[1], sec), Element(base[2], top[4], sec), Element(base[3], top[7], sec)])
    loads = AbstractLoad[NodeForce(top[2], ustrip.(u"N", [0.0, 0.0, -30e3] .* u"N")),
                         NodeForce(top[6], ustrip.(u"N", [0.0, 0.0, -30e3] .* u"N")),
                         NodeForce(top[3], ustrip.(u"N", [0.0, 0.0, -12e3] .* u"N")),
                         NodeForce(top[5], ustrip.(u"N", [0.0, 0.0, -12e3] .* u"N")),
                         LineLoad(els[1], ustrip.(u"N/m", [0.0, 0.0, -5e3] .* u"N/m")),
                         LineLoad(els[6], ustrip.(u"N/m", [0.0, 0.0, -5e3] .* u"N/m"))]
    model = Model(vcat(top, base), els, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return copy(model.u), top
end

"""Propped cantilever: fixed at x = 0, `n` elements over L, midspan z-force. The
tip z-DOF is fixed (`k === nothing`) or carried by a grounded spring k (N/m)."""
function _sx_propped(k; L = 6.0, n = 4, P = -50e3)
    tipdof = k === nothing ? [true, true, false, true, true, true] : fill(true, 6)
    nodes = [i == 1 ? _sx_node(0.0, 0.0, 0.0, :fixed) :
             Node(ustrip.(u"m", [L * (i - 1) / n * u"m", 0.0u"m", 0.0u"m"]), i == n + 1 ? tipdof : fill(true, 6))
             for i in 1:(n + 1)]
    sec = _sx_section()
    els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:n]
    model = Model(nodes, els, AbstractLoad[NodeForce(nodes[n ÷ 2 + 1], ustrip.(u"N", [0.0, 0.0, P] .* u"N"))])
    k === nothing || add_springs!(model, Spring(nodes[end]; kz = k))
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return copy(model.u)
end

# -----------------------------------------------------------------------------
# Shells
# -----------------------------------------------------------------------------

"""Union-jack mesh: each grid cell is split into four triangles about a centre node,
so the mesh is symmetric under x- and y-mirrors (and the diagonal mirror on a square
grid). `cshift(i, j)` moves cell (i, j)'s centre node, for distorted meshes
(the mirrors then no longer hold). `zf(x, y)` gives the surface, `dofs(x, y)` the free-DOF vector. Returns
(nodes, shells, corner grid, centre nodes)."""
function _sx_unionjack(xs, ys; t, E, ν, zf = (x, y) -> 0.0, dofs = (x, y) -> fill(true, 6),
                       cshift = (i, j) -> (0.0, 0.0))
    mk(x, y) = Node(ustrip.(u"m", [x * u"m", y * u"m", zf(x, y) * u"m"]), dofs(x, y))
    nx, ny = length(xs) - 1, length(ys) - 1
    grid = [mk(xs[i], ys[j]) for i in 1:(nx + 1), j in 1:(ny + 1)]
    cen = [mk((xs[i] + xs[i + 1]) / 2 + cshift(i, j)[1], (ys[j] + ys[j + 1]) / 2 + cshift(i, j)[2])
           for i in 1:nx, j in 1:ny]
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        for (p, q) in ((a, b), (b, c), (c, d), (d, a))
            push!(shells, ShellTri3((p, q, cen[i, j]), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0)))
        end
    end
    return vcat(vec(grid), vec(cen)), shells, grid, cen
end

_sx_xy(n) = (n.position[1], n.position[2])
"""Rounded coordinate key; `+ 0.0` maps -0.0 to 0.0."""
_sx_key(x, y) = (round(x; digits = 9) + 0.0, round(y; digits = 9) + 0.0)

"""Consistent nodal forces of a uniform pressure q (Pa, acting in -z) on flat
linear triangles: q·A/3 per vertex."""
function _sx_pressure_loads(shells, q)
    acc = IdDict{Node, Float64}()
    for s in shells, n in s.nodes
        acc[n] = get(acc, n, 0.0) + q * s.area / 3
    end
    return AbstractLoad[NodeForce(n, ustrip.(u"N", [0.0, 0.0, -f] .* u"N")) for (n, f) in acc]
end

function _sx_shell_solve(nodes, shells, loads)
    model = Model(nodes, shells, loads)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return model
end

"""Flat square plate [-a/2, a/2]², union-jack n × n, hard simple support on all
edges (w = 0 and the rotation about the edge's own direction = 0, i.e. θx on x = ±a/2
edges, θy on y = ±a/2 edges). u, v and θz are fixed at every node: a flat plate under
transverse load has zero membrane response, and the drilling penalty then holds
θz = ω = 0, so these restraints remove only zero-valued DOFs."""
function _sx_ss_plate(n, a; t, E, ν)
    xs = collect(range(-a / 2, a / 2; length = n + 1))
    tol = a / n / 100
    function dofs(x, y)
        onx = abs(abs(x) - a / 2) < tol
        ony = abs(abs(y) - a / 2) < tol
        return [false, false, !(onx || ony), !onx, !ony, false]
    end
    return _sx_unionjack(xs, xs; t, E, ν, dofs)
end

# Navier series (Kirchhoff and Mindlin): one shared definition with
# test/elements/shell/test_plate_analytical.jl.
@isdefined(navier_ss_udl_center) || include(joinpath(@__DIR__, "..", "navier_plate.jl"))

# =============================================================================

@testset "Exact properties and sensitivities" begin

    @testset "Superposition and homogeneity (frame)" begin
        u1 = _sx_space_frame([(1.0, _sx_F1)])
        u2 = _sx_space_frame([(1.0, _sx_F2)])
        u12 = _sx_space_frame([(1.0, _sx_F1), (1.0, _sx_F2)])
        @test norm(u1) > 0 && norm(u2) > 0
        @test _sx_rel(u12, u1 + u2) < _SX_RTOL_EXACT
        α = -2.75
        uα = _sx_space_frame([(α, _sx_F1), (α, _sx_F2)])
        @test _sx_rel(uα, α * u12) < _SX_RTOL_EXACT
    end

    @testset "Superposition and homogeneity (shell)" begin
        # Folded plate (fold along x = 1, rise 0.3 m per m), fixed along y = 0:
        # membrane, bending, shear and drilling all take part.
        build() = _sx_unionjack([0.0, 0.5, 1.0, 1.5, 2.0], [0.0, 0.5, 1.0, 1.5];
                                t = 0.05, E = 30e9, ν = 0.2, zf = (x, y) -> 0.3 * abs(x - 1.0),
                                dofs = (x, y) -> y == 0.0 ? fill(false, 6) : fill(true, 6))
        function solve_with(c1, c2)
            nodes, shells, grid, _ = build()
            loads = AbstractLoad[]
            c1 == 0 || append!(loads, AbstractLoad[NodeForce(grid[3, 4], ustrip.(u"N", c1 .* [1e3, 0.0, -8e3] .* u"N")),
                                                   NodeForce(grid[5, 4], ustrip.(u"N", c1 .* [0.0, 2e3, -3e3] .* u"N"))])
            c2 == 0 || append!(loads, AbstractLoad[NodeForce(grid[3, 4], ustrip.(u"N", c2 .* [0.0, -4e3, 5e3] .* u"N")),
                                                   NodeMoment(grid[1, 3], ustrip.(u"N*m", c2 .* [500.0, -200.0, 0.0] .* u"N*m"))])
            return copy(_sx_shell_solve(nodes, shells, loads).u)
        end
        u1, u2, u12 = solve_with(1.0, 0), solve_with(0, 1.0), solve_with(1.0, 1.0)
        @test norm(u1) > 0 && norm(u2) > 0
        @test _sx_rel(u12, u1 + u2) < _SX_RTOL_EXACT
        @test _sx_rel(solve_with(3.5, 3.5), 3.5 * u12) < _SX_RTOL_EXACT
    end

    @testset "Frame: u ∝ 1/E and cantilever tip = PL³/(3EI)" begin
        # Every frame stiffness term is E·(A, I)/Lᵏ or G·J/L, so scaling E and G
        # together by α scales K by α and u by 1/α exactly.
        α = 3.7
        u = _sx_space_frame([(1.0, _sx_F1), (1.0, _sx_F2)])
        uα = _sx_space_frame([(1.0, _sx_F1), (1.0, _sx_F2)]; E = α * _SX_E, G = α * _SX_G)
        @test _sx_rel(α * uα, u) < _SX_RTOL_EXACT

        # Euler-Bernoulli elements (no shear areas given) with cubic Hermite
        # interpolation contain the exact solution of a tip-loaded cantilever
        # (a cubic), so δ = PL³/(3EI) holds for any element count, in both
        # bending planes, and δ(2L)/δ(L) = 8 exactly.
        P = 12e3
        for (n, L) in ((1, 3.0), (3, 3.0), (5, 6.0))
            uy, gid = _sx_cantilever(L, n, [0.0, -P, 0.0])
            uz, gidz = _sx_cantilever(L, n, [0.0, 0.0, -P])
            δ = P * L^3 / (3 * _SX_E * _SX_I)
            @test uy[gid[2]] ≈ -δ rtol = _SX_RTOL_EXACT
            @test uz[gidz[3]] ≈ -δ rtol = _SX_RTOL_EXACT
            uα, gidα = _sx_cantilever(L, n, [0.0, -P, 0.0]; E = α * _SX_E, G = α * _SX_G)
            @test uα[gidα[2]] * α ≈ uy[gid[2]] rtol = _SX_RTOL_EXACT
        end
        u1, g1 = _sx_cantilever(2.0, 4, [0.0, 0.0, -P])
        u2, g2 = _sx_cantilever(4.0, 4, [0.0, 0.0, -P])
        @test u2[g2[3]] / u1[g1[3]] ≈ 8.0 rtol = _SX_RTOL_EXACT
    end

    @testset "Shell: u ∝ 1/E (folded plate, all terms active)" begin
        # At fixed ν every ShellTri3 term is proportional to E: membrane and
        # bending use E/(1-ν²), MITC3+ shear uses G = E/(2(1+ν)), the bubble
        # condensation K_cc − K_cb K_bb⁻¹ K_bc is homogeneous of degree 1 in K, and
        # the drilling penalty is a multiple of the mean bending-rotation diagonal
        # of the condensed K. So u(αE) = u(E)/α exactly.
        function solve_E(E)
            nodes, shells, grid, _ = _sx_unionjack([0.0, 0.5, 1.0, 1.5, 2.0], [0.0, 0.5, 1.0, 1.5];
                t = 0.05, E = E, ν = 0.2, zf = (x, y) -> 0.3 * abs(x - 1.0),
                dofs = (x, y) -> y == 0.0 ? fill(false, 6) : fill(true, 6))
            loads = AbstractLoad[NodeForce(grid[2, 4], ustrip.(u"N", [2e3, 1e3, -8e3] .* u"N")),
                                 NodeMoment(grid[4, 3], ustrip.(u"N*m", [300.0, 0.0, 150.0] .* u"N*m"))]
            return copy(_sx_shell_solve(nodes, shells, loads).u)
        end
        α = 0.42
        @test _sx_rel(α * solve_E(α * 30e9), solve_E(30e9)) < _SX_RTOL_EXACT
    end

    @testset "Shell: pure bending is exact and scales as 1/t³" begin
        # Plate strip [0, Lx] × [-B/2, B/2] under a uniform edge moment m (per unit
        # width) at x = Lx, free long edges. Kirchhoff solution (My = 0):
        #   κx = 12 m /(E t³), κy = -ν κx, w = (κx x² + κy y²)/2,
        # so w(Lx, 0) = 6 m Lx² /(E t³). The field is quadratic in w with linear
        # rotations θ = (w,y, −w,x) (γ = 0), and the MITC3+ assumed shear of this
        # field is exactly zero (A-44, derived): with the constant Hessian Hs of w,
        # a = x,rᵀHs x,r, b = x,sᵀHs x,s, c = x,rᵀHs x,s, the covariant strains of the
        # linearly interpolated w and the bubble b = 0 are
        #   e_rt(r, s) = −[(r − ½) a + s c],  e_st(r, s) = −[r c + (s − ½) b]
        # (w₂ − w₁ is ∇w at the edge midpoint times x,r). Lee, Lee & Bathe (2014)
        # Eq. (15) at (B) = (2/3, 1/6), (C) = (1/6, 1/6) gives
        #   ê_rt = −(a − c + b)/9 + (a − c + b)/9 = 0, and ê_st = 0 likewise;
        # Eq. (16) gives ĉ = −3d c + 3d c = 0. So the shear stores no energy and
        # K_bc u = 0 (bending by ∫∇f₄ = 0, shear by γ = 0): the condensed bubble is
        # 0. u, v and θz are fixed everywhere, so membrane and drilling terms take
        # no part either. Only the bending term (∝ t³) is loaded, so the FE
        # solution equals the Kirchhoff field and u(αt) = u(t)/α³ exactly.
        # Supports: θy = 0 on x = 0 (∂w/∂x = 0 there); w = θx = 0 at (0, 0).
        # The centre nodes are moved off-centre so the triangles are irregular
        # (a patch test on a regular mesh can pass by cancellation).
        Lx, B, m = 2.0, 1.0, 1.5e3
        E, ν = 30e9, 0.3
        function solve_t(t)
            dofs(x, y) = [false, false, !(x == 0.0 && y == 0.0), !(x == 0.0 && y == 0.0), x != 0.0, false]
            xs = collect(range(0.0, Lx; length = 5)); ys = collect(range(-B / 2, B / 2; length = 3))
            shift(i, j) = (0.12 * sin(1.3i + 2.1j), 0.09 * cos(0.7i - 1.9j))
            nodes, shells, grid, _ = _sx_unionjack(xs, ys; t, E, ν, dofs, cshift = shift)
            # Consistent nodal moments of a uniform edge moment: m·h/2 per segment end.
            h = ys[2] - ys[1]
            loads = AbstractLoad[NodeMoment(grid[end, j], ustrip.(u"N*m", [0.0, m * h * ((j in (1, length(ys))) ? 0.5 : 1.0), 0.0] .* u"N*m"))
                                 for j in eachindex(ys)]
            model = _sx_shell_solve(nodes, shells, loads)
            return copy(model.u), grid[end, 2].globalID[3]
        end
        t = 0.1
        u, iw = solve_t(t)
        @test abs(u[iw]) ≈ 6 * m * Lx^2 / (E * t^3) rtol = _SX_RTOL_EXACT
        α = 1.8
        uα, _ = solve_t(α * t)
        @test _sx_rel(α^3 * uα, u) < _SX_RTOL_EXACT
    end

    @testset "Symmetry" begin
        @testset "Frame portal (mirror x → -x)" begin
            u, top = _sx_portal()
            xs = [n.position[1] for n in top]
            tscale = maximum(abs, u[n.globalID[k]] for n in top for k in (1, 3))
            rscale = maximum(abs, u[n.globalID[5]] for n in top)
            @test tscale > 0 && rscale > 0
            for (i, n) in enumerate(top)
                j = findfirst(k -> abs(xs[k] + xs[i]) < 1e-12, eachindex(xs))
                d, dm = u[n.globalID], u[top[j].globalID]
                # Under x → -x (loads in the x-z plane): u_z is even; u_x and
                # θ_y (rotation in the x-z plane) are odd.
                @test abs(d[3] - dm[3]) < _SX_RTOL_EXACT * tscale
                @test abs(d[1] + dm[1]) < _SX_RTOL_EXACT * tscale
                @test abs(d[5] + dm[5]) < _SX_RTOL_EXACT * rscale
            end
        end

        @testset "Square plate (x-, y- and diagonal mirrors)" begin
            a, t, E, ν = 4.0, 0.05, 30e9, 0.3
            nodes, shells, grid, cen = _sx_ss_plate(6, a; t, E, ν)
            loads = _sx_pressure_loads(shells, 5e3)
            c = grid[4, 4]   # centre node
            push!(loads, NodeForce(c, ustrip.(u"N", [0.0, 0.0, -20e3] .* u"N")))
            model = _sx_shell_solve(nodes, shells, loads)
            u = model.u
            pos = Dict(_sx_key(_sx_xy(n)...) => n for n in nodes)
            wscale = maximum(abs, u[n.globalID[3]] for n in nodes)
            rscale = maximum(abs, vcat([u[n.globalID[4]] for n in nodes], [u[n.globalID[5]] for n in nodes]))
            nchk = 0
            for n in nodes
                x, y = _sx_xy(n)
                d = u[n.globalID]
                mx = u[pos[_sx_key(-x, y)].globalID]   # mirror x → -x
                my = u[pos[_sx_key(x, -y)].globalID]   # mirror y → -y
                md = u[pos[_sx_key(y, x)].globalID]    # mirror x ↔ y
                # w is even under every mirror. With θx = ∂w/∂y and θy = -∂w/∂x
                # (up to Asap's sign convention, which the ratios below do not need):
                # x → -x keeps θx and flips θy; y → -y flips θx and keeps θy;
                # x ↔ y swaps them with a sign flip.
                @test abs(d[3] - mx[3]) < _SX_RTOL_EXACT * wscale
                @test abs(d[3] - my[3]) < _SX_RTOL_EXACT * wscale
                @test abs(d[3] - md[3]) < _SX_RTOL_EXACT * wscale
                @test abs(d[4] - mx[4]) < _SX_RTOL_EXACT * rscale && abs(d[5] + mx[5]) < _SX_RTOL_EXACT * rscale
                @test abs(d[4] + my[4]) < _SX_RTOL_EXACT * rscale && abs(d[5] - my[5]) < _SX_RTOL_EXACT * rscale
                @test abs(d[4] + md[5]) < _SX_RTOL_EXACT * rscale && abs(d[5] + md[4]) < _SX_RTOL_EXACT * rscale
                nchk += 1
            end
            @test nchk == length(nodes)
            @test wscale > 0 && rscale > 0
        end
    end

    @testset "Spring support tends to a fixed support" begin
        # Condensing onto the tip z-DOF d: with the spring, δ = f*/(k_s + k), and
        # u(k) - u_fixed = δ·φ (φ: the response to a unit displacement of d). So
        #   e(k) = ‖u(k) - u_fixed‖ / ‖u_fixed‖ = C / (k_s + k),
        # strictly decreasing in k, with k_s = 3EI/L³ (the cantilever's own tip
        # stiffness). e(k)·(k_s + k) = C is checked as an exact relation.
        L, n = 6.0, 4
        k_el = 12 * _SX_E * _SX_I / (L / n)^3     # transverse stiffness of one element
        k_s = 3 * _SX_E * _SX_I / L^3
        u_fix = _sx_propped(nothing; L, n)
        ps = -2:2:12
        errs = [_sx_rel(_sx_propped(k_el * 10.0^p; L, n), u_fix) for p in ps]
        @test all(diff(errs) .< 0)
        Cs = [e * (k_s + k_el * 10.0^p) for (e, p) in zip(errs, ps)]
        # C is exact; at very large k, e(k) itself is near round-off, so compare C
        # where e(k) ≥ 1e-6 (p ≤ 6) to the exact tolerance.
        sel = [e >= 1e-6 for e in errs]
        @test maximum(abs.(Cs[sel] ./ Cs[1] .- 1)) < _SX_RTOL_EXACT
        # Stated tolerance at k = 1e12·k_el: e = C/(k_s + k) ≈ 3.6e-14 in exact
        # arithmetic for this model; allow 1e-11 for the penalty's round-off.
        @test errs[end] < 1e-11
        println("Spring sweep  k/k_el  e(k)  e(k)·(k_s+k)/C₀"); for (p, e, C) in zip(ps, errs, Cs); println("  1e", p, "  ", e, "  ", C / Cs[1]); end
    end

    @testset "Navier plate: mesh convergence (ENGINEERING JUDGMENT reference)" begin
        # Reference: Navier series (T&W §30), evaluated here, not read from the book.
        # The tabulated coefficient quoted for ν = 0.3 is α = 0.00406; the series
        # must reproduce it to the 3 significant figures quoted. ENGINEERING
        # JUDGMENT: the book page was not available to confirm 0.00406; the series
        # itself is the standard Navier solution and is what the FE result is
        # compared with.
        α_ref = navier_ss_udl_center(1.0, 1.0, 1.0, 1.0)   # Kirchhoff α = w D / (q a⁴)
        @test abs(α_ref - 0.00406) < 5e-6
        # Thin plate (t/a = 1/200) so the Mindlin-vs-Kirchhoff difference
        # (relative O((t/a)²) ≈ 1e-4 for hard simple support) is far below the 1 %
        # tolerance. Hard simple support matches the Kirchhoff boundary condition.
        a, t, E, ν, q = 2.0, 0.01, 30e9, 0.3, 1e3
        D = E * t^3 / (12 * (1 - ν^2))
        w_ref = α_ref * q * a^4 / D
        ns = [2, 4, 8, 16, 32]
        errs = Float64[]
        for n in ns
            nodes, shells, grid, _ = _sx_ss_plate(n, a; t, E, ν)
            model = _sx_shell_solve(nodes, shells, _sx_pressure_loads(shells, q))
            c = grid[n ÷ 2 + 1, n ÷ 2 + 1]
            @assert all(abs.(_sx_xy(c)) .< 1e-12)
            push!(errs, abs(-model.u[c.globalID[3]] - w_ref) / w_ref)
        end
        @test all(diff(errs) .< 0)
        # Second-order convergence: each halving of h cuts the error by more than
        # 3 (O(h²) gives 4). A wrong stiffness factor makes the error plateau.
        @test all(errs[1:end-1] ./ errs[2:end] .> 3)
        @test errs[end] < 0.01
        println("Navier sweep  α_ref = ", α_ref, "  n  rel.err"); for (n, e) in zip(ns, errs); println("  ", n, "  ", e); end
    end

    @testset "Floor condensation: S(αt) = α·S(t)" begin
        # Already tested elsewhere (test_floor_condensation.jl): S(αE) = α·S(E),
        # scaled_floor_stiffness, factor = α, recovery. Not tested: thickness.
        # The membrane stiffness of an isotropic ShellTri3 is t·Ae·Bmᵀ Dps Bm,
        # linear in t, so the condensed S is too.
        function S_of(t)
            xs = collect(range(0.0, 3.0; length = 4)); ys = collect(range(0.0, 2.0; length = 3))
            nodes, shells, grid, _ = _sx_unionjack(xs, ys; t, E = 30e9, ν = 0.2)
            retained = unique(vcat(grid[1, :], grid[end, :], grid[:, 1], grid[:, end]))
            return condense_floor(floor_model(shells), retained).S
        end
        α = 1.35
        S1 = S_of(0.2)
        Sα = S_of(α * 0.2)
        @test norm(Sα - α * S1) <= 1e-12 * norm(α * S1)
    end
end
