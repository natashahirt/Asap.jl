#=
Generic element kernels (implicit differentiation, piece 1)
==========================================================

The element stiffness kernels are generic in the number type, so a ForwardDiff dual
input gives the exact derivative of the element stiffness. Each check compares
dK_e/dp from one dual evaluation of the generic kernel with a central finite
difference (FD) of the production Float64 path (`lcs!` → `R!` → `length!` →
`global_K!` for frames, `process!` for shells, `_floor_element_K!` with a Float64
workspace for the floor membrane). Using the production path as the FD reference also
checks that the generic kernel computes the same stiffness as the assembly path; the
primal values are compared directly too.

FD: central difference, relative step h = 1e-6·|p|. Tolerances (ENGINEERING
JUDGMENT, not from a code):
- dual vs FD, entrywise: |d − fd| ≤ 1e-6·|d| + 1e-8·max|d|. FD truncation is
  ~h²·K'''/6 ≈ 1e-12 relative; FD round-off is ~eps·max|K|/h, i.e. ~1e-10 of the
  largest derivative entry (K mixes large and small entries through the rotation, so
  round-off in a small entry scales with the largest one). The absolute floor
  1e-8·max|d| sits 100× above that round-off and 1e-6 relative sits far above the
  truncation error.
- generic vs production primal stiffness: ‖K_gen − K_prod‖ ≤ 1e-12·‖K_prod‖ (the two
  differ only in operation order: workspace `mul!` vs dense products, and the
  `0.5(K + Kᵀ)` symmetrisation of the release kernels).
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using Unitful

const _EK_RTOL = 1e-6
const _EK_ATOL_REL = 1e-8
const _EK_STEP = 1e-6
const _EK_PRIMAL_RTOL = 1e-12

_ek_fd(f, p) = (h = _EK_STEP * abs(p); (f(p + h) .- f(p - h)) ./ (2h))
_ek_close(d, fd) = all(abs.(d .- fd) .<= _EK_RTOL .* abs.(d) .+ _EK_ATOL_REL * maximum(abs, d))

# -----------------------------------------------------------------------------
# Frame
# -----------------------------------------------------------------------------
# Section props in the order of `_frame_K_global`: (E, G, A, Ix, Iy, J, Ay, Az).
const _EK_PROPS = (200e9, 80e9, 0.012, 8e-5, 3e-5, 2e-6, 0.006, 0.004)

function _ek_frame_element(xs, xe, props; release = :fixedfixed, ecc = nothing, Ψ = pi / 2)
    E, G, A, Ix, Iy, J, Ay, Az = props
    sec = Section(A * u"m^2", E * u"Pa", G * u"Pa", Ix * u"m^4", Iy * u"m^4", J * u"m^4";
                  Ay = Ay * u"m^2", Az = Az * u"m^2")
    n1 = Node(collect(xs) .* u"m", :free)
    n2 = Node(collect(xe) .* u"m", :free)
    el = Element(n1, n2, sec; release = release, eccentricity = ecc)
    el.Ψ = Ψ
    return el
end

"""Production Float64 global stiffness of a frame element."""
function _ek_frame_K_prod(xs, xe, props; kw...)
    el = _ek_frame_element(xs, xe, props; kw...)
    Asap.lcs!(el, el.Ψ); Asap.R!(el); Asap.length!(el); Asap.global_K!(el)
    return copy(el.K)
end

"""Check dK/dp of a frame element for every parameter: the 8 section properties and
the 6 end-node coordinates."""
function _ek_check_frame(xs0, xe0, props0; kw...)
    el = _ek_frame_element(xs0, xe0, props0; kw...)
    @test isapprox(Asap._frame_K_global(el, collect(xs0), collect(xe0), props0...),
                   _ek_frame_K_prod(xs0, xe0, props0; kw...); rtol = _EK_PRIMAL_RTOL)
    for k in 1:8
        isfinite(props0[k]) || continue
        bump(p) = ntuple(i -> i == k ? p : props0[i], 8)
        d = ForwardDiff.derivative(p -> Asap._frame_K_global(el, collect(xs0), collect(xe0), bump(p)...),
                                   props0[k])
        fd = _ek_fd(p -> _ek_frame_K_prod(xs0, xe0, bump(p); kw...), props0[k])
        # Some releases ignore G, J, Ay, Az entirely: derivative and FD are both zero.
        if maximum(abs, fd) == 0
            @test maximum(abs, d) == 0
        else
            @test _ek_close(d, fd)
        end
    end
    for (which, x0) in ((:start, xs0), (:end, xe0)), c in 1:3
        x0[c] == 0 && continue   # relative step needs a nonzero coordinate
        bump(p) = ntuple(i -> i == c ? p : x0[i], 3)
        xs(p) = which == :start ? collect(bump(p)) : collect(xs0)
        xe(p) = which == :end ? collect(bump(p)) : collect(xe0)
        d = ForwardDiff.derivative(p -> Asap._frame_K_global(el, xs(p), xe(p), props0...), x0[c])
        fd = _ek_fd(p -> _ek_frame_K_prod(Tuple(xs(p)), Tuple(xe(p)), props0; kw...), x0[c])
        @test _ek_close(d, fd)
    end
end

@testset "Generic element kernels (dual dK_e/dp vs FD)" begin
    xs = (0.3, -0.2, 0.1); xe = (2.1, 1.4, 3.0)     # inclined: every direction cosine nonzero

    @testset "frame, fixed-fixed Timoshenko, inclined" begin
        _ek_check_frame(xs, xe, _EK_PROPS)
    end
    @testset "frame, fixed-fixed Bernoulli, roll Ψ = 0.4" begin
        _ek_check_frame(xs, xe, (_EK_PROPS[1:6]..., Inf, Inf); Ψ = 0.4)
    end
    @testset "frame, releases" begin
        for rel in (:fixedfree, :freefixed, :freefree, :joist)
            _ek_check_frame(xs, xe, (_EK_PROPS[1:6]..., Inf, Inf); release = rel)
        end
    end
    @testset "frame, eccentric" begin
        _ek_check_frame(xs, xe, _EK_PROPS; ecc = (0.05u"m", -0.03u"m", 0.2u"m", -0.1u"m"))
    end
    @testset "frame, member along global Y (special branch), axial move" begin
        # Along Y the local axes are fixed by sign(x_y) alone, so only a move along the
        # member is differentiable; the transverse case is rejected by the tangent driver.
        el = _ek_frame_element((0.0, 0.5, 0.0), (0.0, 3.5, 0.0), _EK_PROPS)
        f(p) = Asap._frame_K_global(el, [0.0, 0.5, 0.0], [0.0, p, 0.0], _EK_PROPS...)
        @test isapprox(f(3.5), _ek_frame_K_prod((0.0, 0.5, 0.0), (0.0, 3.5, 0.0), _EK_PROPS);
                       rtol = _EK_PRIMAL_RTOL)
        @test _ek_close(ForwardDiff.derivative(f, 3.5),
                        _ek_fd(p -> _ek_frame_K_prod((0.0, 0.5, 0.0), (0.0, p, 0.0), _EK_PROPS), 3.5))
    end

    # -------------------------------------------------------------------------
    # Shell
    # -------------------------------------------------------------------------
    X0 = [0.1 0.2 0.3; 1.3 0.1 0.5; 0.4 1.2 0.9]      # tilted triangle, rows = nodes
    t0, E0 = 0.15, 30e9
    function shell_prod(X, t, E; membrane_only = false)
        nodes = Tuple(Node(collect(X[i, :]) .* u"m", :free) for i in 1:3)
        el = ShellTri3(nodes, t * u"m", E * u"Pa", 0.2; membrane_only = membrane_only)
        Asap.process!(el)
        return copy(el.K)
    end
    for mo in (false, true)
        @testset "shell ShellTri3, membrane_only = $mo" begin
            nodes = Tuple(Node(collect(X0[i, :]) .* u"m", :free) for i in 1:3)
            el = ShellTri3(nodes, t0 * u"m", E0 * u"Pa", 0.2; membrane_only = mo)
            @test isapprox(Asap._shell_K_global(el, X0, t0, E0), shell_prod(X0, t0, E0; membrane_only = mo);
                           rtol = _EK_PRIMAL_RTOL)
            @test _ek_close(ForwardDiff.derivative(t -> Asap._shell_K_global(el, X0, t, E0), t0),
                            _ek_fd(t -> shell_prod(X0, t, E0; membrane_only = mo), t0))
            @test _ek_close(ForwardDiff.derivative(E -> Asap._shell_K_global(el, X0, t0, E), E0),
                            _ek_fd(E -> shell_prod(X0, t0, E; membrane_only = mo), E0))
            for i in 1:3, c in 1:3
                Xp(p) = (X = Matrix{typeof(p)}(X0); X[i, c] = p; X)
                @test _ek_close(ForwardDiff.derivative(p -> Asap._shell_K_global(el, Xp(p), t0, E0), X0[i, c]),
                                _ek_fd(p -> shell_prod(Xp(p), t0, E0; membrane_only = mo), X0[i, c]))
            end
        end
    end
    @testset "shell, right-angle triangle (zero-valued gradN entry with nonzero derivative)" begin
        # Node 2 → node 3 is parallel to local y, so x3 − x2 = 0 and gradN[1, 2] = 0
        # while its derivative with respect to x3 is not: the drilling penalty must
        # keep that derivative (it skips only entries that are zero with zero partials).
        Xr = [0.0 0.0 0.0; 1.0 0.0 0.0; 1.0 1.0 0.0]
        nodes = Tuple(Node(collect(Xr[i, :]) .* u"m", :free) for i in 1:3)
        el = ShellTri3(nodes, t0 * u"m", E0 * u"Pa", 0.2)
        Xp(p) = (X = Matrix{typeof(p)}(Xr); X[3, 1] = p; X)
        @test _ek_close(ForwardDiff.derivative(p -> Asap._shell_K_global(el, Xp(p), t0, E0), 1.0),
                        _ek_fd(p -> shell_prod(Xp(p), t0, E0), 1.0))
    end

    # -------------------------------------------------------------------------
    # Floor membrane kernel
    # -------------------------------------------------------------------------
    @testset "floor membrane _floor_element_K!" begin
        rel0 = [0.0 1.7 0.4; 0.0 0.3 1.1; 0.0 0.0 0.0]   # columns = nodes, horizontal
        e1 = (1.0, 0.0, 0.0); e2 = (0.0, 1.0, 0.0)
        α0 = 1.3
        function kf(rel, t, α)
            T = promote_type(eltype(rel), typeof(t), typeof(α))
            A = Asap._shell_membrane_A(t, E0, 0.2)
            return copy(Asap._floor_element_K!(Asap._FloorElemWS(T), rel, (1, 2, 3), A, α, e1, e2))
        end
        @test _ek_close(ForwardDiff.derivative(t -> kf(rel0, t, α0), t0), _ek_fd(t -> kf(rel0, t, α0), t0))
        @test _ek_close(ForwardDiff.derivative(a -> kf(rel0, t0, a), α0), _ek_fd(a -> kf(rel0, t0, a), α0))
        for j in 2:3, c in 1:2
            relp(p) = (r = Matrix{typeof(p)}(rel0); r[c, j] = p; r)
            @test _ek_close(ForwardDiff.derivative(p -> kf(relp(p), t0, α0), rel0[c, j]),
                            _ek_fd(p -> kf(relp(p), t0, α0), rel0[c, j]))
        end
    end
end
