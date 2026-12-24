#=
Generic load kernels (implicit differentiation, dF/dp)
=====================================================

The load-to-nodal-force kernels are generic in the number type, and the production
load assembly calls them: `_element_load_global` (end positions and load magnitude
→ Rᵀ q, what `populate_load!` adds to Pf) for LineLoad, PointLoad and TributaryLoad on every release type, and `_shell_pressure_node_force`
(node coordinates and pressure → the force `populate_load!` adds at each shell node)
for AreaLoad. For each load type and parameter:

- dual derivative vs a central finite difference (FD) of the same kernel in BigFloat
  (256 bits, relative step 1e-20: truncation ~1e-40, round-off ~1e-57, so the reference
  is exact at Float64 resolution);
- the kernel in Float64 vs the production assembly (`model._Pf` / `model._P` after
  `solve!`) at the design point and at the parameter changed to p·(1 + 1e-3), which
  ties the kernel's dependence on each parameter to the production path (the BigFloat
  reference runs the kernel itself, so it cannot see a parameter the kernel mishandles).

Tolerances (ENGINEERING JUDGMENT, not from a code), as test_element_kernels.jl:
- dual vs FD, entrywise: |d − fd| ≤ 1e-10·|d| + max(1e-8·max|d|, 1e-12·max|F|/L). The
  last term is a round-off floor for derivatives that are exactly zero: the global end
  forces of a point load on a member released at both ends are P(1 − a/L) and P·a/L
  whatever the end coordinates, so their coordinate derivatives are 0 and both the dual
  and the FD return round-off (~1e-13 against |F| ~ 2e3 N). Where the FD reference is
  below that floor, the test asserts the dual is too, instead of requiring max|fd| > 0;
- kernel vs production: ‖F_gen − F_prod‖ ≤ 1e-12·‖F_prod‖ (same kernels; the only
  difference is the chord, d = x_e − x_s in metres vs the Unitful subtraction of
  `local_x`, exact here since all positions are given in metres).
=#

using Test
using Asap
using Asap: solve!   # internal (0067: not exported)
using ForwardDiff
using LinearAlgebra
using Unitful

const _LK_RTOL = 1e-10
const _LK_ATOL_REL = 1e-8
const _LK_PRIMAL_RTOL = 1e-12
const _LK_BUMP = 1e-3

function _lk_fd(f, p)
    return setprecision(BigFloat, 256) do
        pb = BigFloat(p)
        h = parse(BigFloat, "1e-20") * abs(pb)
        Float64.((f(pb + h) .- f(pb - h)) ./ (2h))
    end
end
const _LK_FLOOR = 1e-12
_lk_close(d, fd, floor = 0.0) = all(abs.(d .- fd) .<= _LK_RTOL .* abs.(d) .+ max(_LK_ATOL_REL * maximum(abs, d), floor))
_lk_vec(t) = [t...]

const _LK_XS = (0.3, -0.2, 0.1)
const _LK_XE = (2.1, 1.4, 3.0)
const _LK_A = 0.012

"""A one-element model carrying one load of `kind`; returns (model, element, load)."""
function _lk_model(xs, xe, mag; kind, release = :fixedfixed, Ψ = 0.4)
    n1 = Node(ustrip.(u"m", collect(xs) .* u"m"), :fixed)
    n2 = Node(ustrip.(u"m", collect(xe) .* u"m"), :fixed)
    sec = Section(; A = _LK_A, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
    el = Element(n1, n2, sec; release = release)
    el.Ψ = Ψ
    load = kind === :line ? LineLoad(el, ustrip.(u"N/m", collect(mag) .* u"N/m")) :
           kind === :point ? PointLoad(el, 0.3, ustrip.(u"N", collect(mag) .* u"N")) :
           TributaryLoad(el, [0.0, 0.25, 0.7, 1.0], ustrip.(u"m", [0.5, 1.5, 0.9, 0.2]u"m"), ustrip(u"Pa", mag * u"Pa"), (0.2, -0.1, -1.0))
    m = Model([n1, n2], [el], Asap.AbstractLoad[load])
    process!(m)
    return m, el, load
end

"""Production nodal-force vector of the load: what the assembly put in Pf."""
_lk_prod(xs, xe, mag; kw...) = (r = _lk_model(xs, xe, mag; kw...); r[1]._Pf[r[2].globalID])

function _lk_check_element_load(mag0; kind, kw...)
    m, el, load = _lk_model(_LK_XS, _LK_XE, mag0; kind, kw...)
    # Kernel as a function of (xs, xe, magnitude), with the load's own data.
    # A tributary load's data is its profile and pressure (`_load_magnitude`); `mag` is the pressure.
    F(xs, xe, mag) = Asap._element_load_global(load, _lk_vec(xs), _lk_vec(xe),
                                                  mag isa Tuple ? _lk_vec(mag) :
                                                  kind === :tributary ? merge(Asap._load_magnitude(load), (; pressure = mag)) : mag,
                                                  Asap._frame_section_props(el))
    @test isapprox(F(_LK_XS, _LK_XE, mag0), _lk_prod(_LK_XS, _LK_XE, mag0; kind, kw...);
                   rtol = _LK_PRIMAL_RTOL)
    # Parameters: 6 end coordinates, magnitude components.
    params = Any[]
    for (which, x0) in ((:start, _LK_XS), (:end, _LK_XE)), c in 1:3
        bump(p) = ntuple(i -> i == c ? p : x0[i], 3)
        g(p) = which === :start ? (bump(p), _LK_XE, mag0) : (_LK_XS, bump(p), mag0)
        push!(params, (x0[c], g))
    end
    if mag0 isa Tuple
        for c in 1:3
            mag0[c] == 0 && continue
            push!(params, (mag0[c], p -> (_LK_XS, _LK_XE, ntuple(i -> i == c ? p : mag0[i], 3))))
        end
    else
        push!(params, (mag0, p -> (_LK_XS, _LK_XE, p)))
    end
    L0 = norm(collect(_LK_XE) .- collect(_LK_XS))
    floor = _LK_FLOOR * maximum(abs, F(_LK_XS, _LK_XE, mag0)) / L0
    nzero = 0
    for (p0, g) in params
        d = ForwardDiff.derivative(p -> F(g(p)...), p0)
        fd = _lk_fd(p -> F(g(p)...), p0)
        if maximum(abs, fd) > floor
            @test _lk_close(d, fd, floor)
        else
            nzero += 1
            @test maximum(abs, d) <= floor
        end
        p1 = p0 * (1 + _LK_BUMP)
        @test isapprox(F(g(p1)...), _lk_prod(g(p1)...; kind, kw...); rtol = _LK_PRIMAL_RTOL)
    end
    # Only the coordinate derivatives of a point load on a member released at both ends
    # are exactly zero; anywhere else a zero would mean a parameter the kernel ignores.
    rel = get(kw, :release, :fixedfixed)
    @test nzero == (kind === :point && rel in (:freefree, :joist) ? 6 : 0)
end

@testset "Generic load kernels (dual dF/dp vs BigFloat FD; primal vs assembly)" begin
    for rel in (:fixedfixed, :fixedfree, :freefixed, :freefree, :joist)
        @testset "LineLoad, $rel" begin
            _lk_check_element_load((150.0, -400.0, -1200.0); kind = :line, release = rel)
        end
        @testset "PointLoad, $rel" begin
            _lk_check_element_load((300.0, 250.0, -2000.0); kind = :point, release = rel)
        end
        @testset "TributaryLoad, $rel" begin
            _lk_check_element_load(2400.0; kind = :tributary, release = rel)
        end
    end

    @testset "closed forms, bending about local y (load along local z)" begin
        # The dual and FD checks above share the kernels with production, so a defect in
        # a kernel's primal formula passes them. Closed forms pin the formulas. Simply
        # supported Euler–Bernoulli beam along X, two elements, load along global −Y.
        # For a member along X (Ψ = 0) that is local −z, so it bends about local y
        # (Iy = I2). Exact nodal values under consistent fixed-end forces:
        # - UDL w: midspan u_y = −5wL⁴/(384 E Iy), support |θz| = wL³/(24 E Iy);
        # - point load P at a from the left support (b = L − a): midspan
        #   u_y = −P c (3L² − 4c²)/(48 E Iy) with c = min(a, b), left support
        #   |θz| = P a b (L + b)/(6 L E Iy) (simply supported beam, concentrated load,
        #   standard Euler–Bernoulli results). The load goes on each element in turn: the
        #   end of the loaded element at a support sends its shear into a reaction, so
        #   only the case with that end at midspan sees it.
        L, E, Iy = 6.0, 200e9, 2e-4
        function ss(load)
            n1 = Node(ustrip.(u"m", [0.0, 0.0, 0.0]u"m"), [false, false, false, false, true, true])
            n2 = Node(ustrip.(u"m", [L / 2, 0.0, 0.0]u"m"), :free)
            n3 = Node(ustrip.(u"m", [L, 0.0, 0.0]u"m"), [true, false, false, true, true, true])
            sec = Section(; A = 0.01, E = E, G = 80e9, Iz = 8e-5, Iy = Iy, J = 1e-5, ρ = 7850.0)
            e1 = Element(n1, n2, sec); e2 = Element(n2, n3, sec)
            m = Model([n1, n2, n3], [e1, e2], load(e1, e2))
            solve!(m)
            assert_equilibrium(m)
            return m.u[n2.globalID[2]], abs(m.u[n1.globalID[6]])
        end
        w = 2000.0
        uy, θ = ss((e1, e2) -> Asap.AbstractLoad[LineLoad(e1, ustrip.(u"N/m", [0.0, -w, 0.0]u"N/m")), LineLoad(e2, ustrip.(u"N/m", [0.0, -w, 0.0]u"N/m"))])
        @test isapprox(uy, -5 * w * L^4 / (384 * E * Iy); rtol = 1e-12)
        @test isapprox(θ, w * L^3 / (24 * E * Iy); rtol = 1e-12)
        P, ξ = 5000.0, 0.4
        for (onfirst, a) in ((true, ξ * L / 2), (false, L / 2 + ξ * L / 2))
            b = L - a; c = min(a, b)
            uy, θ = ss((e1, e2) -> Asap.AbstractLoad[PointLoad(onfirst ? e1 : e2, ξ, ustrip.(u"N", [0.0, -P, 0.0]u"N"))])
            @test isapprox(uy, -P * c * (3L^2 - 4c^2) / (48 * E * Iy); rtol = 1e-12)
            @test isapprox(θ, P * a * b * (L + b) / (6 * L * E * Iy); rtol = 1e-12)
        end
    end

    @testset "AreaLoad on a shell node" begin
        X0 = [0.1 0.2 0.3; 1.3 0.1 0.5; 0.4 1.2 0.9]          # tilted triangle, rows = nodes
        p0 = 5000.0
        dir = (0.0, 0.6, -0.8)
        F(X, p) = Asap._shell_pressure_node_force(X, p, dir)
        function prod(X, p)
            nodes = [Node(ustrip.(u"m", collect(X[a, :]) .* u"m"), :fixed) for a in 1:3]
            sh = ShellTri3((nodes...,), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0))
            m = Model(nodes, [sh], Asap.AbstractLoad[AreaLoad([sh], ustrip(u"Pa", p * u"Pa"); direction = dir)])
            process!(m)
            return m._P[nodes[2].globalID[1:3]]
        end
        @test isapprox(F(X0, p0), prod(X0, p0); rtol = _LK_PRIMAL_RTOL)
        for a in 1:3, c in 1:3
            Xp(v) = (X = Matrix{typeof(v)}(X0); X[a, c] = v; X)
            d = ForwardDiff.derivative(v -> F(Xp(v), p0), X0[a, c])
            fd = _lk_fd(v -> F(Xp(v), p0), X0[a, c])
            @test maximum(abs, fd) > 0
            @test _lk_close(d, fd)
            v1 = X0[a, c] * (1 + _LK_BUMP)
            @test isapprox(F(Xp(v1), p0), prod(Xp(v1), p0); rtol = _LK_PRIMAL_RTOL)
        end
        d = ForwardDiff.derivative(p -> F(X0, p), p0)
        @test _lk_close(d, _lk_fd(p -> F(X0, p), p0))
        @test isapprox(F(X0, p0 * (1 + _LK_BUMP)), prod(X0, p0 * (1 + _LK_BUMP)); rtol = _LK_PRIMAL_RTOL)
    end
end
