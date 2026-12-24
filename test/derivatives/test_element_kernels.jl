#=
Generic element kernels (implicit differentiation, piece 1)
==========================================================

The element stiffness kernels are generic in the number type, so a ForwardDiff dual
input gives the exact derivative of the element stiffness. Each check compares
dK_e/dp from one dual evaluation of the generic kernel (`_frame_K_global`,
`_shell_K_global`, `_floor_element_K!`) with a central finite difference (FD) of the
same generic kernel evaluated in BigFloat. Every FD check in this file (all frame
properties and coordinates, all shell checks, the floor membrane kernel) uses that
BigFloat reference.

The generic kernels are checked against the production Float64 assembly path
separately, on the primal stiffness: `lcs!` → `R!` → `length!` → `global_K!` for
frames and `process!` for shells. The BigFloat reference runs the same generic kernel
as the dual, so it cannot see a parameter the generic kernel drops or mishandles; the
primal check is therefore made both at the design point and at every perturbed
parameter value p·(1 + 1e-3), which ties the generic kernel's dependence on each
parameter to the production path. (`_floor_element_K!` is itself the production floor
kernel, called with a Float64 workspace by `_assemble_floor_membrane`.)

FD reference: BigFloat with 256-bit precision, central difference, relative step
h = 1e-20·|p|. Truncation is ~h²·K'''/6 ≈ 1e-40 relative and round-off is ~2⁻²⁵⁶/1e-20
≈ 1e-57, so the reference is exact at Float64 resolution; it is rounded to Float64
for the comparison. Tolerances (ENGINEERING JUDGMENT, not from a code):
- dual vs FD, entrywise: |d − fd| ≤ 1e-10·|d| + 1e-8·max|d|.
- generic vs production primal stiffness: ‖K_gen − K_prod‖ ≤ 1e-12·‖K_prod‖ (the two
  differ only in operation order: workspace `mul!` vs dense products, and the
  `0.5(K + Kᵀ)` symmetrisation of the release kernels).
=#

using Test
using Asap
using ForwardDiff
using LinearAlgebra
using Unitful

const _EK_RTOL = 1e-10
const _EK_ATOL_REL = 1e-8
const _EK_BIG_PREC = 256
const _EK_BIG_STEP = "1e-20"
const _EK_PRIMAL_RTOL = 1e-12
const _EK_PRIMAL_BUMP = 1e-3   # relative parameter change for the perturbed primal check

"""Central FD of `f` at `p` in BigFloat (256 bits, relative step 1e-20), rounded to
Float64. `f` must accept a BigFloat and stay in BigFloat."""
function _ek_fd(f, p)
    return setprecision(BigFloat, _EK_BIG_PREC) do
        pb = BigFloat(p)
        h = parse(BigFloat, _EK_BIG_STEP) * abs(pb)
        Float64.((f(pb + h) .- f(pb - h)) ./ (2h))
    end
end
_ek_close(d, fd) = all(abs.(d .- fd) .<= _EK_RTOL .* abs.(d) .+ _EK_ATOL_REL * maximum(abs, d))
_ek_vec(t) = [t...]    # promoting vector (Float64 / Dual / BigFloat)

# -----------------------------------------------------------------------------
# Frame
# -----------------------------------------------------------------------------
# Section props in the order of `_frame_K_global`: (E, G, A, Iz, Iy, J, Ay, Az).
const _EK_PROPS = (200e9, 80e9, 0.012, 8e-5, 3e-5, 2e-6, 0.006, 0.004)

function _ek_frame_element(xs, xe, props; release = :fixedfixed, ecc = nothing, Ψ = pi / 2)
    E, G, A, Iz, Iy, J, Ay, Az = props
    sec = Section(; A = A, E = E, G = G, Iz = Iz, Iy = Iy, J = J, ρ = 7850.0,
                  Ay = Ay, Az = Az)
    n1 = Node(ustrip.(u"m", collect(xs) .* u"m"), :free)
    n2 = Node(ustrip.(u"m", collect(xe) .* u"m"), :free)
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
the 6 end-node coordinates. Reference: the same generic kernel in BigFloat."""
function _ek_check_frame(xs0, xe0, props0; kw...)
    el = _ek_frame_element(xs0, xe0, props0; kw...)
    Kgen(xs, xe, props) = Asap._frame_K_global(el, _ek_vec(xs), _ek_vec(xe), props...)
    @test isapprox(Kgen(xs0, xe0, props0), _ek_frame_K_prod(xs0, xe0, props0; kw...);
                   rtol = _EK_PRIMAL_RTOL)
    for k in 1:8
        isfinite(props0[k]) || continue
        bump(p) = ntuple(i -> i == k ? p : props0[i], 8)
        d = ForwardDiff.derivative(p -> Kgen(xs0, xe0, bump(p)), props0[k])
        fd = _ek_fd(p -> Kgen(xs0, xe0, bump(p)), props0[k])
        p1 = props0[k] * (1 + _EK_PRIMAL_BUMP)
        @test isapprox(Kgen(xs0, xe0, bump(p1)), _ek_frame_K_prod(xs0, xe0, bump(p1); kw...);
                       rtol = _EK_PRIMAL_RTOL)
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
        xs(p) = which == :start ? bump(p) : xs0
        xe(p) = which == :end ? bump(p) : xe0
        d = ForwardDiff.derivative(p -> Kgen(xs(p), xe(p), props0), x0[c])
        fd = _ek_fd(p -> Kgen(xs(p), xe(p), props0), x0[c])
        p1 = x0[c] * (1 + _EK_PRIMAL_BUMP)
        @test isapprox(Kgen(xs(p1), xe(p1), props0), _ek_frame_K_prod(xs(p1), xe(p1), props0; kw...);
                       rtol = _EK_PRIMAL_RTOL)
        @test _ek_close(d, fd)
    end
end

@testset "Generic element kernels (dual dK_e/dp vs BigFloat FD)" begin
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
            _ek_check_frame(xs, xe, _EK_PROPS; release = rel)    # Timoshenko, condensed
        end
    end
    @testset "frame, eccentric" begin
        _ek_check_frame(xs, xe, _EK_PROPS; ecc = (0.0, 0.0, 0.2, -0.1)) # m
    end
    @testset "frame, horizontal member along global Y: axial and transverse moves" begin
        # The axis rule has no Y branch (U-5): a horizontal member along Y has y = +Z like
        # any other, and its axes are smooth in a transverse (horizontal or vertical) move
        # of an end, which the removed branch made non-differentiable.
        el = _ek_frame_element((0.0, 0.5, 0.0), (0.0, 3.5, 0.0), _EK_PROPS)
        for dir in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            # p is a coordinate offset by 1 (the FD step is relative to p)
            f(p) = Asap._frame_K_global(el, [0.0, 0.5, 0.0], _ek_vec((0.0, 3.5, 0.0) .+ (p - 1) .* dir), _EK_PROPS...)
            @test isapprox(f(1.0), _ek_frame_K_prod((0.0, 0.5, 0.0), (0.0, 3.5, 0.0), _EK_PROPS);
                           rtol = _EK_PRIMAL_RTOL)
            @test _ek_close(ForwardDiff.derivative(f, 1.0), _ek_fd(f, 1.0))
        end
    end
    @testset "frame, one reused buffer set equals a fresh kernel call (bitwise)" begin
        # The sensitivities reuse one `_FrameKBuffers` for every element. Cycle elements whose
        # kernels write different parts of the buffers (eccentric Te, released condensation,
        # Y-aligned rotation, Timoshenko) and check that none leaves state behind.
        BF = (_EK_PROPS[1:6]..., Inf, Inf)    # Bernoulli–Euler
        cases = [
            (xs, xe, _EK_PROPS, (; ecc = (0.0, 0.0, 0.2, -0.1))), # m
            (xs, xe, BF, (; release = :fixedfree)),
            ((0.0, 0.5, 0.0), (0.0, 3.5, 0.0), _EK_PROPS, (;)),
            (xs, xe, BF, (; release = :joist, Ψ = 0.4)),
            (xs, xe, _EK_PROPS, (;)),
            (xs, xe, BF, (; release = :freefree)),
        ]
        # Float64, and duals seeded on every input (`==` on duals compares values only, so
        # the partials are compared separately).
        lift = (identity, x -> Asap._tangent_number(Float64(x), 0.5 + 0.1x))
        val = (identity, y -> Asap._tangent_value.(y))
        part = (zero, y -> Asap._tangent_part.(y))
        for (T, f) in ((Float64, 1), (typeof(Asap._tangent_number(0.0, 0.0)), 2))
            buf = Asap._FrameKBuffers(T)
            for (a, b, p, kw) in [cases; reverse(cases)]
                el = _ek_frame_element(a, b, p; kw...)
                X1 = lift[f].(_ek_vec(a)); X2 = lift[f].(_ek_vec(b))
                # finite properties only carry a seed (Inf shear areas stay plain Inf)
                P = map(x -> isfinite(x) ? lift[f](x) : T(x), p)
                Kr = copy(Asap._frame_K_global!(buf, el, X1, X2, P...))
                Kf = Asap._frame_K_global(el, X1, X2, P...)
                @test val[f](Kr) == val[f](Kf)
                @test part[f](Kr) == part[f](Kf)
            end
        end
    end

    # -------------------------------------------------------------------------
    # Shell
    # -------------------------------------------------------------------------
    X0 = [0.1 0.2 0.3; 1.3 0.1 0.5; 0.4 1.2 0.9]      # tilted triangle, rows = nodes
    t0, E0 = 0.15, 30e9
    function shell_prod(X, t, E; membrane_only = false)
        nodes = Tuple(Node(ustrip.(u"m", collect(X[i, :]) .* u"m"), :free) for i in 1:3)
        el = ShellTri3(nodes, ShellSection(; t = t, E = E, ν = 0.2, ρ = 0.0); membrane_only = membrane_only)
        Asap.process!(el)
        return copy(el.K)
    end
    for mo in (false, true)
        @testset "shell ShellTri3, membrane_only = $mo" begin
            nodes = Tuple(Node(ustrip.(u"m", collect(X0[i, :]) .* u"m"), :free) for i in 1:3)
            el = ShellTri3(nodes, ShellSection(; t = t0, E = E0, ν = 0.2, ρ = 0.0); membrane_only = mo)
            @test isapprox(Asap._shell_K_global(el, X0, iso_matrices(t0, E0, 0.2)), shell_prod(X0, t0, E0; membrane_only = mo);
                           rtol = _EK_PRIMAL_RTOL)
            ft(t) = Asap._shell_K_global(el, X0, iso_matrices(t, E0, 0.2))
            fE(E) = Asap._shell_K_global(el, X0, iso_matrices(t0, E, 0.2))
            @test _ek_close(ForwardDiff.derivative(ft, t0), _ek_fd(ft, t0))
            @test _ek_close(ForwardDiff.derivative(fE, E0), _ek_fd(fE, E0))
            b = 1 + _EK_PRIMAL_BUMP
            @test isapprox(ft(t0 * b), shell_prod(X0, t0 * b, E0; membrane_only = mo); rtol = _EK_PRIMAL_RTOL)
            @test isapprox(fE(E0 * b), shell_prod(X0, t0, E0 * b; membrane_only = mo); rtol = _EK_PRIMAL_RTOL)
            for i in 1:3, c in 1:3
                Xp(p) = (X = Matrix{typeof(p)}(X0); X[i, c] = p; X)
                fX(p) = Asap._shell_K_global(el, Xp(p), iso_matrices(t0, E0, 0.2))
                @test _ek_close(ForwardDiff.derivative(fX, X0[i, c]), _ek_fd(fX, X0[i, c]))
                p1 = X0[i, c] * (1 + _EK_PRIMAL_BUMP)
                @test isapprox(fX(p1), shell_prod(Xp(p1), t0, E0; membrane_only = mo); rtol = _EK_PRIMAL_RTOL)
            end
        end
    end
    @testset "shell, right-angle triangle (zero-valued gradN entry with nonzero derivative)" begin
        # Node 2 → node 3 is parallel to local y, so x3 − x2 = 0 and gradN[1, 2] = 0
        # while its derivative with respect to x3 is not: the drilling penalty must
        # keep that derivative (it skips only entries that are zero with zero partials).
        Xr = [0.0 0.0 0.0; 1.0 0.0 0.0; 1.0 1.0 0.0]
        nodes = Tuple(Node(ustrip.(u"m", collect(Xr[i, :]) .* u"m"), :free) for i in 1:3)
        el = ShellTri3(nodes, ShellSection(; t = t0, E = E0, ν = 0.2, ρ = 0.0))
        @test isapprox(Asap._shell_K_global(el, Xr, iso_matrices(t0, E0, 0.2)), shell_prod(Xr, t0, E0); rtol = _EK_PRIMAL_RTOL)
        Xp(p) = (X = Matrix{typeof(p)}(Xr); X[3, 1] = p; X)
        fX(p) = Asap._shell_K_global(el, Xp(p), iso_matrices(t0, E0, 0.2))
        @test _ek_close(ForwardDiff.derivative(fX, 1.0), _ek_fd(fX, 1.0))
        @test isapprox(fX(1.0 + _EK_PRIMAL_BUMP), shell_prod(Xp(1.0 + _EK_PRIMAL_BUMP), t0, E0); rtol = _EK_PRIMAL_RTOL)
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
            A = iso_matrices(t, E0, 0.2).A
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
