# strip_split with one axis (A-47 3b-1): bitwise the one-way partition and the
# AreaLoad conversion, exact force and first moment, and loud refusals.

using Test
using Asap
using ForwardDiff
using Random
using Unitful

const _SS_SEC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)

"""Nodes at the outline vertices (elevation `z`, m) and one beam per edge; beams in
`flip` run from the edge's end to its start."""
function _ss_cell(xy; z = 3.0, flip = Int[])
    ns = [Node(ustrip.(u"m", [x * u"m", y * u"m", z * u"m"]), :free) for (x, y) in xy]
    m = length(xy)
    beams = [i in flip ? Element(ns[mod1(i + 1, m)], ns[i], _SS_SEC; id = Symbol(:e, i)) :
                         Element(ns[i], ns[mod1(i + 1, m)], _SS_SEC; id = Symbol(:e, i)) for i in 1:m]
    return ns, beams
end

"""Total force (N) and its first moments about the y and x axes (N·m) of the loads,
by exact integration of each linear piece."""
function _ss_moments(loads)
    F = Mx = My = 0.0
    for l in loads
        A, B = l.element.nodeStart.position, l.element.nodeEnd.position
        L = hypot(B[1] - A[1], B[2] - A[2])
        p, w = l.positions, l.widths .* l.pressure
        for k in 1:(length(p) - 1)
            a, b, wa, wb = p[k], p[k + 1], w[k], w[k + 1]
            f = (wa + wb) / 2 * (b - a) * L
            f == 0 && continue
            s = (a * (2wa + wb) + b * (wa + 2wb)) / (3 * (wa + wb))
            F += f
            Mx += f * (A[1] + s * (B[1] - A[1]))
            My += f * (A[2] + s * (B[2] - A[2]))
        end
    end
    return F, Mx, My
end

"""Area (m²) and first moments ∫x dA, ∫y dA (m³) of a simple polygon."""
function _ss_area_moments(xy)
    A = Sx = Sy = 0.0
    n = length(xy)
    for i in 1:n
        (x1, y1), (x2, y2) = xy[i], xy[mod1(i + 1, n)]
        c = x1 * y2 - x2 * y1
        A += c / 2
        Sx += (x1 + x2) * c / 6
        Sy += (y1 + y2) * c / 6
    end
    return abs(A), sign(A) * Sx, sign(A) * Sy
end

"""True when `f()` throws an `ArgumentError` whose message contains `pat`."""
_sps_throws(f, pat) = try
    f()
    false
catch e
    e isa ArgumentError && occursin(pat, sprint(showerror, e))
end

# The one-way cases of snapshot.jl (`snap_tributary!` polygons, the step-4 six-vertex
# bay, the step-4 L in feet), and a 6 × 8 m bay, an L, a trapezoid and a concave 10-gon.
const _SS_CASES = [
    "rect" => [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)],
    "trapezoid" => [(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 3.0)],
    "pentagon" => [(2.0, 0.0), (4.0, 0.0), (5.0, 2.5), (3.0, 4.0), (1.0, 2.5)],
    "irregular" => [(0.0, 0.0), (5.0, 0.5), (4.5, 3.5), (0.5, 2.5)],
    "lshape" => [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)],
    "chevron" => [(0.0, 0.0), (2.0, 2.0), (4.0, 0.0), (4.0, 1.0), (2.0, 3.0), (0.0, 1.0)],
    "triangle" => [(0.0, 0.0), (8.0, 0.0), (4.0, 2.0)],
    "six_vertex_bay" => [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (6.0, 4.0), (3.0, 4.0), (0.0, 4.0)],
    "lshape_ft" => [(0.3048x, 0.3048y) for (x, y) in
                    ((0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (8.0, 12.0), (8.0, 20.0), (0.0, 20.0))],
    "bay_6x8" => [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)],
    "bay_offset" => [(12.0, 16.0), (18.0, 16.0), (18.0, 24.0), (12.0, 24.0)],
    "lshape_big" => [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
    "trapezoid_skew" => [(0.0, 0.0), (9.0, 0.0), (7.5, 5.0), (2.0, 6.0)],
    "concave_10gon" => [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (4.0, 2.5), (6.5, 5.0), (3.0, 7.0),
                        (2.5, 4.0), (1.0, 6.0), (-1.0, 3.0), (1.5, 2.0)],
]
const _SS_AXES = [(1.0, 0.0), (0.0, 1.0), (1.0, 0.6), (-0.3, 1.0)]

@testset "strip_split, one axis (A-47 3b-1)" begin
    p = 4.0e3
    @testset "$name, axis $ax, $(cw ? "cw" : "ccw")" for (name, xy0) in _SS_CASES, ax in _SS_AXES,
                                                         cw in (false, true)
        xy = cw ? reverse(xy0) : xy0
        m = length(xy)
        flip = [i for i in 1:m if iseven(i)]
        ns, beams = _ss_cell(xy; flip = flip)
        types = [isodd(i) ? :continuous : :discontinuous for i in 1:m]
        split = strip_split(xy, beams, [ax], types, p)
        loads = split.loads
        @test length(loads) == m
        @test all(loads[i].element === beams[i] for i in 1:m)
        @test all(l -> l.pressure === p && l.direction === (0.0, 0.0, -1.0), loads)

        # Σ load = p × area, and the first moments of the load about both axes equal
        # p × the area's first moments: each strip goes half to each end, and the edge
        # takes it where the strip meets it. Round-off only.
        A, Sx, Sy = _ss_area_moments(xy)
        F, Mx, My = _ss_moments(loads)
        D = maximum(hypot(q[1], q[2]) for q in xy)
        @test isapprox(F, p * A; rtol = 1e-13)
        @test isapprox(Mx, p * Sx; atol = 1e-13 * p * A * D)
        @test isapprox(My, p * Sy; atol = 1e-13 * p * A * D)
    end

    @testset "refusals" begin
        rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        _, beams = _ss_cell(rect)
        cont = fill(:continuous, 4)
        ss(xy, bs, ax, ty, pr) = () -> strip_split(xy, bs, ax, ty, pr)
        @test _sps_throws(ss(rect, beams, [(1.0, 0.0)], [:continuous, :free, :continuous, :continuous], p),
                         "edge 2 is :free but has beam :e2")
        @test _sps_throws(ss(rect, beams, [(1.0, 0.0)], [:continuous, :fixed, :continuous, :continuous], p),
                         "edge 2 has edge type :fixed")
        @test _sps_throws(ss(rect, beams[1:3], [(1.0, 0.0)], cont, p), "4 edges but 3 beams")
        @test _sps_throws(ss(rect, beams, [(1.0, 0.0)], cont[1:3], p), "3 edge types")
        @test _sps_throws(ss(rect[1:2], beams[1:2], [(1.0, 0.0)], cont[1:2], p), "has 2 vertices")
        @test _sps_throws(ss(rect, beams, [(0.0, 0.0)], cont, p), "not a finite nonzero direction")
        @test _sps_throws(ss(rect, beams, [(NaN, 1.0)], cont, p), "not a finite nonzero direction")
        @test _sps_throws(ss(rect, beams, [(1.0, 0.0)], cont, Inf), "pressure Inf Pa is not finite")
        # degenerate outlines
        bow = [(0.0, 0.0), (6.0, 8.0), (6.0, 0.0), (0.0, 4.0)]
        @test _sps_throws(ss(bow, _ss_cell(bow)[2], [(1.0, 0.0)], cont, p), "self-intersecting")
        flat = [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (2.0, 0.0)]
        @test _sps_throws(ss(flat, _ss_cell(flat)[2], [(1.0, 0.0)], cont, p), "zero area")
        rep = [(0.0, 0.0), (6.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        @test _sps_throws(ss(rep, _ss_cell(rep)[2], [(1.0, 0.0)], fill(:continuous, 5), p),
                         "edge 2 ((6.0, 0.0) → (6.0, 0.0)) is no longer than the tolerance")
        @test _sps_throws(ss([(0.0, 0.0), (Inf, 0.0), (6.0, 8.0)], beams[1:3], [(1.0, 0.0)], cont[1:3], p),
                         "non-finite")
        # beams off their edges
        @test _sps_throws(ss(rect, beams[[2, 1, 3, 4]], [(1.0, 0.0)], cont, p),
                         "beam :e2 (elementID 0) runs (6.0, 0.0) → (6.0, 8.0), which is not edge 1")
        moved = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.001, 8.0)]
        @test _sps_throws(ss(moved, beams, [(1.0, 0.0)], cont, p), "beam :e3")
        short = [Element(beams[1].nodeStart, Node(ustrip.(u"m", [3.0, 0.0, 3.0] .* u"m"), :free), _SS_SEC; id = :half);
                 beams[2:4]]
        @test _sps_throws(ss(rect, short, [(1.0, 0.0)], cont, p), "beam :half")
        # not horizontal
        tilted = copy(beams)
        tilted[3] = Element(beams[3].nodeStart, Node(ustrip.(u"m", [0.0, 8.0, 3.1] .* u"m"), :free), _SS_SEC; id = :up)
        @test _sps_throws(ss(rect, tilted, [(1.0, 0.0)], cont, p), "the cell is not horizontal: beam :up")
    end
end

# ---- Two axes (A-47 3b-3) ------------------------------------------------------------
# An independent pointwise reference: ray casts along both axes at each point (strip
# length, end edges and types, landing edge), integrated by its own adaptive Simpson
# rule. It shares no code with `strip_split`. Holes (3b-4) are more loops of the same
# ray cast: their edges are numbered after the outline's, and are free.

"""Crossings `(λ, edge)` of the line `X + λd` with the outline and the holes, sorted by
λ; outline edges are 1:m, hole edges follow in order. Consecutive pairs bound the
stretches inside the floor (the holes lie inside the outline). An edge counts when its
ends lie on opposite sides of the line (one strictly left, the other not), so a line
through a vertex counts it once where the boundary crosses and 0 or 2 times at an apex."""
function _ss_crossings(xy, X, d; holes = Vector{NTuple{2, Float64}}[])
    out = Tuple{Float64, Int}[]
    side(R) = d[1] * (R[2] - X[2]) - d[2] * (R[1] - X[1]) > 0
    i = 0
    for loop in [[xy]; holes], j in eachindex(loop)
        i += 1
        P, Q = loop[j], loop[mod1(j + 1, length(loop))]
        side(P) == side(Q) && continue
        e = (Q[1] - P[1], Q[2] - P[2])
        den = d[1] * e[2] - d[2] * e[1]
        w = (P[1] - X[1], P[2] - X[2])
        push!(out, ((w[1] * e[2] - w[2] * e[1]) / den, i))
    end
    return sort!(out)
end

"""Edge types of the outline then the holes (every hole edge :free)."""
_ss_types(types, holes) = [types; fill(:free, sum(length, holes; init = 0))]

"""Deflection coefficient of a strip by its end types (fixed = :continuous): mid-span
for two supported ends, the cantilever tip 1/8 for one free end, and no support (∞) for
two free ends."""
_ss_c(a, b) = a === :free && b === :free ? Inf : a === :free || b === :free ? 1 / 8 :
              a === :discontinuous && b === :discontinuous ? 5 / 384 :
              a === :continuous && b === :continuous ? 1 / 384 : 1 / 192

"""Length and coefficient of the strip along `d` through the interior point `X`
(`types` from `_ss_types`)."""
function _ss_strip(xy, types, X, d; holes = Vector{NTuple{2, Float64}}[])
    c = _ss_crossings(xy, X, d; holes = holes)
    for a in 1:2:(length(c) - 1)
        (λa, ea), (λb, eb) = c[a], c[a + 1]
        λa <= 0 <= λb && return λb - λa, _ss_c(types[ea], types[eb])
    end
    error("reference: point $X is outside the outline")
end

"""Adaptive Simpson with a fixed local tolerance (so it also settles across jumps)."""
function _ss_simpson(f, a, b, tol)
    fa, fm, fb = f(a), f((a + b) / 2), f(b)
    return _ss_simpson(f, a, b, fa, fm, fb, (b - a) / 6 * (fa + 4fm + fb), tol, 0)
end
function _ss_simpson(f, a, b, fa, fm, fb, S, tol, depth)
    m = (a + b) / 2
    fl, fr = f((a + m) / 2), f((m + b) / 2)
    Sl, Sr = (m - a) / 6 * (fa + 4fl + fm), (b - m) / 6 * (fm + 4fr + fb)
    (abs(Sl + Sr - S) <= 15tol || depth >= 50) && return Sl + Sr + (Sl + Sr - S) / 15
    return _ss_simpson(f, a, m, fa, fl, fm, Sl, tol, depth + 1) +
           _ss_simpson(f, m, b, fm, fr, fb, Sr, tol, depth + 1)
end

"""`∫ f` from `a` to `b` (either order) along the line `X + λd`, by `_ss_simpson` between
the λ where the line crosses a line along one of the directions `os` through a vertex of
the outline or a hole: there the integrand can jump, and a Simpson node on a jump, or
nodes that step over a short piece, would miss it. Each piece is taken from 1e-9 inside
its ends."""
function _ss_pieces(f, a, b, X, d, os, xy, holes, tol)
    lo, hi = minmax(a, b)
    br = [lo; hi]
    for o in os, V in [xy; reduce(vcat, holes; init = NTuple{2, Float64}[])]
        den = d[1] * o[2] - d[2] * o[1]
        abs(den) < 1e-14 && continue
        λ = ((V[1] - X[1]) * o[2] - (V[2] - X[2]) * o[1]) / den
        lo < λ < hi && push!(br, λ)
    end
    sort!(unique!(br))
    S = sum((_ss_simpson(f, br[i] + 1e-9, br[i + 1] - 1e-9, tol) for i in 1:(length(br) - 1)
             if br[i + 1] - br[i] > 4e-9); init = 0.0)
    return b >= a ? S : -S
end

"""Reference width (m) at the point `α` of the caller's edge `e`: for each axis, the
reaction at the edge of the strip ending there, × |sin θ|: the axis share s(λ) along the
strip (λ from the edge, its other end at λ_end) times the lever arm (λ_end − λ)/λ_end
(simple span), or times 1 if the other end is free (a cantilever: all of it), integrated
over the strip. With one axis the share is 1 and the width is exact (half the strip, or
all of it). With two, the integral is taken by `_ss_pieces` between the jumps of the
crossing strip, 1e-9 m inside each piece's ends (integrand ≤ 1, so this omits 2e-9 m of
width per piece)."""
function _ss_ref_width(xy, types, axes, e, α; tol = 1e-13, holes = Vector{NTuple{2, Float64}}[])
    m = length(xy)
    ty = _ss_types(types, holes)
    P, Q = xy[e], xy[mod1(e + 1, m)]
    X = (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
    le = hypot(Q[1] - P[1], Q[2] - P[2])
    W = 0.0
    for k in eachindex(axes)
        d = axes[k]
        sinθ = abs(d[1] * (Q[2] - P[2]) - d[2] * (Q[1] - P[1])) / le
        sinθ < 1e-12 && continue
        c = _ss_crossings(xy, X, d; holes = holes)
        on_e = findall(x -> x[2] == e, c)
        q = on_e[argmin([abs(c[j][1]) for j in on_e])]
        λend, eend = c[isodd(q) ? q + 1 : q - 1]                 # the strip's other end
        abs(λend) < 1e-6 && continue      # a chord at a vertex: < 1e-6 m of width, ignored
        free = ty[eend] === :free                                # a cantilever: all of it
        if length(axes) == 1
            W += sinθ * abs(free ? λend : λend / 2)
            continue
        end
        o = axes[3 - k]
        function reaction(λ)
            Y = (X[1] + λ * d[1], X[2] + λ * d[2])
            Lk, ck = _ss_strip(xy, ty, Y, d; holes = holes)
            Lo, co = _ss_strip(xy, ty, Y, o; holes = holes)
            return (isinf(co) ? 1.0 : co * Lo^4 / (ck * Lk^4 + co * Lo^4)) * (free ? 1.0 : (λend - λ) / λend)
        end
        W += sinθ * abs(_ss_pieces(reaction, 0.0, λend, X, d, [o], xy, holes, tol * abs(λend)))
    end
    return W
end

"""Width of a load's profile at the plan point `X` on its beam."""
function _ss_profile_at(l, X)
    A, B = l.element.nodeStart.position, l.element.nodeEnd.position
    σ = ((X[1] - A[1]) * (B[1] - A[1]) + (X[2] - A[2]) * (B[2] - A[2])) / ((B[1] - A[1])^2 + (B[2] - A[2])^2)
    p, w = l.positions, l.widths
    k = clamp(searchsortedlast(p, σ), 1, length(p) - 1)
    return w[k] + (σ - p[k]) / (p[k + 1] - p[k]) * (w[k + 1] - w[k])
end

const _SS_X, _SS_Y = [(1.0, 0.0), (0.0, 1.0)], [(0.0, 1.0), (1.0, 0.0)]

@testset "strip_split, two axes (A-47 3b-3)" begin
    p = 4.0e3
    rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]

    @testset "rectangle: constant Grashof shares × the one-way loads" begin
        # On a rectangle aligned with the axes every strip has the same L and end types,
        # so each axis share is constant and each beam takes share × its one-way load.
        # Positions are bitwise the one-way ones ([0, 1]). Widths agree to 4 ulps: the
        # half-stretch depth is the same Float64 in both paths, and the two-axis width
        # is depth × share with the share rounded through a few more operations.
        for (xy, θ) in ((rect, 0.0), ([(12.0, 16.0), (18.0, 16.0), (18.0, 24.0), (12.0, 24.0)], 0.0),
                        ([(cosd(30) * x - sind(30) * y, sind(30) * x + cosd(30) * y) for (x, y) in rect], 30.0))
            _, beams = _ss_cell(xy; flip = [2, 3])
            ax = [(cosd(θ), sind(θ)), (-sind(θ), cosd(θ))]
            for types in (fill(:discontinuous, 4), [:continuous, :discontinuous, :discontinuous, :discontinuous],
                          [:continuous, :continuous, :discontinuous, :continuous])
                two = strip_split(xy, beams, ax, types, p).loads
                one = [strip_split(xy, beams, [a], types, p).loads for a in ax]
                c1 = _ss_c(types[2], types[4])                    # axis-1 strips: edges 2 and 4
                c2 = _ss_c(types[1], types[3])
                L1, L2 = 6.0, 8.0
                sh = (c2 * L2^4 / (c1 * L1^4 + c2 * L2^4), c1 * L1^4 / (c1 * L1^4 + c2 * L2^4))
                for i in 1:4
                    k = iseven(i) ? 1 : 2                         # the axis whose strips reach beam i
                    @test isequal(two[i].positions, one[k][i].positions)
                    if θ == 0
                        @test all(abs.(two[i].widths .- sh[k] .* one[k][i].widths) .<= 4eps.(two[i].widths))
                    else      # rotated: L is constant only to rounding
                        @test isapprox(two[i].widths, sh[k] .* one[k][i].widths; rtol = 1e-12)
                    end
                end
            end
        end
    end

    @testset "6 × 8 m bay by hand" begin
        # Hand values, w = share × p × (half the strip length) on the beams the strips reach:
        # (a) all pinned: x-strips (6 m) take 8⁴/(6⁴ + 8⁴) = 4096/5392 = 256/337 (76 %),
        #     y-strips (8 m) 81/337 (24 %). Beams 2, 4 (x = 6, 0): 3p·256/337; beams 1, 3: 4p·81/337.
        # (b) edge 2 continuous: x-strips fixed–pinned (1/192), y-strips pinned–pinned (5/384):
        #     share_x = (5/384)·4096 / ((2/384)·1296 + (5/384)·4096) = 20480/23072 = 640/721.
        # (c) edges 1, 2, 4 continuous: x-strips fixed–fixed (1/384), y-strips fixed–pinned
        #     (1/192): share_x = (2·4096)/(1296 + 2·4096) = 8192/9488 = 512/593.
        # Each width is uniform, so each beam's resultant sits at its mid-length.
        _, beams = _ss_cell(rect)
        for (types, sx, sy) in ((fill(:discontinuous, 4), 256 / 337, 81 / 337),
                                ([:discontinuous, :continuous, :discontinuous, :discontinuous], 640 / 721, 81 / 721),
                                ([:continuous, :continuous, :discontinuous, :continuous], 512 / 593, 81 / 593))
            for ax in (_SS_X, _SS_Y)
                loads = strip_split(rect, beams, ax, types, p).loads
                w = (4sy, 3sx, 4sy, 3sx)
                for i in 1:4
                    @test loads[i].positions == [0.0, 1.0]
                    @test all(isapprox.(loads[i].widths, w[i]; rtol = 4eps()))
                    F, Mx, My = _ss_moments([loads[i]])
                    A, B = beams[i].nodeStart.position, beams[i].nodeEnd.position
                    @test isapprox(Mx / F, (A[1] + B[1]) / 2; atol = 1e-12)
                    @test isapprox(My / F, (A[2] + B[2]) / 2; atol = 1e-12)
                end
                F, Mx, My = _ss_moments(loads)
                @test isapprox(F, p * 48; rtol = 1e-14)
                @test isapprox(Mx, p * 48 * 3; rtol = 1e-14)   # Σ force × position = p × first moment
                @test isapprox(My, p * 48 * 4; rtol = 1e-14)
            end
        end
    end

    @testset "clockwise outline: edge types follow their edges" begin
        # The same cell walked clockwise: caller edge i is edge `phys(i)` of the
        # counterclockwise walk. Same beams, same types per physical edge: bitwise the
        # same loads. Without mapping the types through the reversal, the strips would
        # take the wrong coefficients.
        xy = [(0.0, 0.0), (9.0, 0.5), (7.5, 5.0), (2.0, 6.0)]
        _, beams = _ss_cell(xy; flip = [2])
        types = [:continuous, :discontinuous, :discontinuous, :continuous]
        ccw = strip_split(xy, beams, _SS_X, types, p).loads
        phys(i) = i < 4 ? 4 - i : 4
        cw = strip_split(reverse(xy), beams[phys.(1:4)], _SS_X, types[phys.(1:4)], p).loads
        for i in 1:4
            @test cw[i].element === ccw[phys(i)].element
            @test isequal(cw[i].positions, ccw[phys(i)].positions)
            @test isequal(cw[i].widths, ccw[phys(i)].widths)
        end
    end

    _ss_ax(θ) = [(cosd(θ), sind(θ)), (-sind(θ), cosd(θ))]
    _ss_L = [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)]
    @testset "convergence against the pointwise reference: $name" for (name, xy, ax) in (
            ("skewed quadrilateral", [(0.0, 0.0), (9.0, 0.5), (7.5, 5.0), (2.0, 6.0)], _ss_ax(20.0)),
            ("L-shape", _ss_L, _ss_ax(0.0)),
            ("L-shape, axes at 25°", _ss_L, _ss_ax(25.0)),
            # cos(π/2) = 6.1e-17: two vertex band lines ~1e-16 apart (critic, 3b-3; it threw
            # "no strip reaches edge 1" before band lines within 1e-9 m were merged).
            ("L-shape, axes from cos(π/2)", _ss_L, [(cos(π / 2), sin(π / 2)), (-sin(π / 2), cos(π / 2))]))
        # (With axes along the L's edges the shares are constant on every piece, so its
        # profiles are piecewise constant with jumps at the reentrant corner's lines; at 25°
        # they are curved.)
        # The profile is checked against the reference at 400 points per beam (offset so no
        # point falls on a break), and its force and first moments against the reference
        # integrated over each beam (from 1e-9 to 1 − 1e-9 of the edge, off its vertices).
        # The reference's quadrature error (local tolerance 1e-13 × strip length inner,
        # 1e-11 × peak outer, both summed over the accepted intervals) is many orders below 1e-4.
        m = length(xy)
        types = [isodd(i) ? :continuous : :discontinuous for i in 1:m]
        _, beams = _ss_cell(xy; flip = [i for i in 1:m if iseven(i)])
        loads = strip_split(xy, beams, ax, types, p).loads
        Ftot = 0.0
        bound = 0.0
        for e in 1:m
            P, Q = xy[e], xy[mod1(e + 1, m)]
            le = hypot(Q[1] - P[1], Q[2] - P[2])
            at(α) = (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
            peak = maximum(loads[e].widths)
            err = maximum(abs(_ss_profile_at(loads[e], at(α)) - _ss_ref_width(xy, types, ax, e, α))
                          for α in ((j + 0.3819660112501051) / 400 for j in 0:399))
            @test err <= 1e-4 * peak
            # force and first moments (geometric: per unit pressure)
            F, Mx, My = _ss_moments([loads[e]]) ./ p
            Fr = _ss_simpson(α -> le * _ss_ref_width(xy, types, ax, e, α), 1e-9, 1 - 1e-9, 1e-11 * peak)
            Mxr = _ss_simpson(α -> le * at(α)[1] * _ss_ref_width(xy, types, ax, e, α), 1e-9, 1 - 1e-9, 1e-10 * peak)
            Myr = _ss_simpson(α -> le * at(α)[2] * _ss_ref_width(xy, types, ax, e, α), 1e-9, 1 - 1e-9, 1e-10 * peak)
            D = maximum(hypot(q[1], q[2]) for q in xy)
            @test abs(F - Fr) <= 1e-4 * peak * le
            @test abs(Mx - Mxr) <= 1e-4 * peak * le * D
            @test abs(My - Myr) <= 1e-4 * peak * le * D
            Ftot += F
            bound += 1e-4 * peak * le
        end
        A, _, _ = _ss_area_moments(xy)
        @test abs(Ftot - A) <= bound                              # Σ = p·area within the profile tolerance
    end

    @testset "Σ load = p·area: $name" for (name, xy0) in _SS_CASES, cw in (false, true)
        # Every point's two shares sum to 1, so the cell's load is p·area exactly; the
        # profiles carry it to within their interpolation tolerance (1e-4 × peak per beam,
        # integrated), and exactly for rectangles. Concave cells, skewed edges, both windings.
        xy = cw ? reverse(xy0) : xy0
        m = length(xy)
        _, beams = _ss_cell(xy; flip = [i for i in 1:m if iseven(i)])
        types = [i % 3 == 0 ? :continuous : :discontinuous for i in 1:m]
        loads = strip_split(xy, beams, [(1.0, 0.6), (-0.6, 1.0)], types, p).loads
        A, _, _ = _ss_area_moments(xy)
        F, _, _ = _ss_moments(loads)
        Lb = [hypot(xy[mod1(i + 1, m)][1] - xy[i][1], xy[mod1(i + 1, m)][2] - xy[i][2]) for i in 1:m]
        @test abs(F - p * A) <= p * sum(1e-4 * maximum(loads[i].widths) * Lb[i] for i in 1:m)
        @test all(l -> all(>=(0.0), l.widths) && issorted(l.positions), loads)
    end

    @testset "refusals" begin
        _, beams = _ss_cell(rect)
        cont = fill(:continuous, 4)
        ss(ax, ty) = () -> strip_split(rect, beams, ax, ty, p)
        @test _sps_throws(ss([(1.0, 0.0), (0.1, 1.0)], cont), "are not perpendicular")
        @test _sps_throws(ss([(1.0, 0.0), (1e-9, 1.0)], cont), "are not perpendicular")
        @test _sps_throws(ss([(1.0, 0.0), (1.0, 0.0)], cont), "are not perpendicular")
        @test _sps_throws(ss(NTuple{2, Float64}[], cont), "0 axes given")
        @test _sps_throws(ss([(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)], cont), "3 axes given")
        @test _sps_throws(ss([(1.0, 0.0), (0.0, NaN)], cont), "not a finite nonzero direction")
        @test _sps_throws(ss([(1.0, 0.0), (0.0, 1.0)], [:continuous, :free, :continuous, :continuous]),
                         "edge 2 is :free but has beam :e2")
    end
end

# ---- Free edges and holes (A-47 3b-4) ------------------------------------------------

"""Beams on the outline's edges (`flip` as `_ss_cell`), `nothing` on the `:free` ones."""
function _ss_free_cell(xy, types; flip = Int[])
    _, beams = _ss_cell(xy; flip = flip)
    return Union{Nothing, Asap.FrameElement}[t === :free ? nothing : b for (b, t) in zip(beams, types)]
end

"""Area and first moments of the outline minus the holes."""
function _ss_net_moments(xy, holes)
    A, Sx, Sy = _ss_area_moments(xy)
    for h in holes
        a, sx, sy = _ss_area_moments(h)
        A, Sx, Sy = A - a, Sx - sx, Sy - sy
    end
    return A, Sx, Sy
end

"""`∫ f dα` over [0, 1] of edge `e` by `_ss_pieces`, split where the edge crosses a
vertex line of an axis (where the reference width jumps)."""
function _ss_ref_integral(f, xy, holes, axes, e, tol)
    P, Q = xy[e], xy[mod1(e + 1, length(xy))]
    return _ss_pieces(f, 0.0, 1.0, P, (Q[1] - P[1], Q[2] - P[2]), axes, xy, holes, tol)
end

@testset "strip_split, free edges and holes (A-47 3b-4)" begin
    p = 4.0e3
    rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
    # Width of a load at the plan point (x, y) on its beam.
    at(l, x, y) = _ss_profile_at(l, (x, y))

    @testset "hand: one axis, one free edge" begin
        # 6 × 8 m, edge 4 (x = 0) free, strips along x: every strip is a cantilever from
        # beam 2 (x = 6), which takes it all: w = p·6 uniform, F = p·6·8 = p·48. Beams 1, 3
        # lie along the strips and take nothing. Strips along y run between beams 1 and 3,
        # half each: w = p·4. Root type does not matter with one axis.
        types = [:discontinuous, :continuous, :discontinuous, :free]
        beams = _ss_free_cell(rect, types; flip = [3])
        loads = strip_split(rect, beams, [(1.0, 0.0)], types, p).loads
        @test length(loads) == 3 && all(loads[i].element === beams[i] for i in 1:3)
        @test loads[2].positions == [0.0, 1.0] && loads[2].widths == [6.0, 6.0]
        @test all(iszero, loads[1].widths) && all(iszero, loads[3].widths)
        F, Mx, My = _ss_moments(loads)
        @test isapprox(F, p * 48; rtol = 1e-14)
        @test isapprox(Mx, p * 48 * 6; rtol = 1e-14)      # all of it at x = 6
        @test isapprox(My, p * 48 * 4; rtol = 1e-14)      # y unchanged: mid-height
        loads = strip_split(rect, beams, [(0.0, 1.0)], types, p).loads
        @test loads[1].widths == [4.0, 4.0] && loads[3].widths == [4.0, 4.0] && all(iszero, loads[2].widths)
    end

    @testset "hand: two axes, one free edge (cantilever c = 1/8), root $root" for root in (:discontinuous, :continuous)
        # 6 × 8 m, edge 4 (x = 0) free. x-strips: cantilevers of L = 6 m from edge 2, c = 1/8
        # (whatever edge 2's type); y-strips: 8 m between the pinned edges 1 and 3, c = 5/384.
        # In units of 1/384: c_x·L_x⁴ = 48·1296 = 62208, c_y·L_y⁴ = 5·4096 = 20480, so
        # share_x = 20480/82688 = 80/323 and share_y = 62208/82688 = 243/323, constant.
        # Beam 2 takes the whole x-strip: w = 6·80/323 = 480/323 (× p); beams 1, 3 take
        # half the y-strip: w = 4·243/323 = 972/323. Σ = 8·480/323 + 2·6·972/323 = 48.
        types = [:discontinuous, root, :discontinuous, :free]
        beams = _ss_free_cell(rect, types)
        for ax in (_SS_X, _SS_Y)
            loads = strip_split(rect, beams, ax, types, p).loads
            @test length(loads) == 3
            for (i, w) in ((1, 972 / 323), (2, 480 / 323), (3, 972 / 323))
                @test loads[i].positions == [0.0, 1.0]
                @test all(isapprox.(loads[i].widths, w; rtol = 4eps()))
            end
            F, Mx, My = _ss_moments(loads)
            @test isapprox(F, p * 48; rtol = 1e-14)
            # x: beams 1, 3 at mid-length x = 3, beam 2 at x = 6; y: by symmetry 4.
            @test isapprox(Mx, p * (2 * 6 * 972 / 323 * 3 + 8 * 480 / 323 * 6); rtol = 1e-14)
            @test isapprox(My, p * 48 * 4; rtol = 1e-14)
        end
    end

    @testset "hand: two axes, strips free at both ends take nothing" begin
        # Edges 2 and 4 free: every x-strip has no support (c = ∞, share 0), the y-strips
        # take all: beams 1, 3 get w = 4 (half of 8 m). One axis along x throws, naming
        # the strip and the cell; along y it is the same w = 4.
        types = [:continuous, :free, :discontinuous, :free]
        beams = _ss_free_cell(rect, types)
        for ax in (_SS_X, _SS_Y, [(0.0, 1.0)])
            loads = strip_split(rect, beams, ax, types, p).loads
            @test length(loads) == 2
            @test all(l -> l.positions == [0.0, 1.0] && l.widths == [4.0, 4.0], loads)
        end
        @test _sps_throws(() -> strip_split(rect, beams, [(1.0, 0.0)], types, p),
                         "(its middle line from (0.0, 4.0) to (6.0, 4.0) m) runs between two edges that are not supports")
        @test _sps_throws(() -> strip_split(rect, beams, [(1.0, 0.0)], types, p),
                         "cell outline (counterclockwise): [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]")
    end

    @testset "hand: a hole, one axis and two axes" begin
        # 6 × 8 m, all edges pinned (:discontinuous), hole x ∈ [2, 4], y ∈ [3, 5].
        # One axis (x): for y ∈ (3, 5) the strip is two cantilevers, [0, 2] wholly to beam 4
        # and [4, 6] wholly to beam 2 (w = 2); elsewhere half of 6 m each (w = 3). Each of
        # beams 2, 4: 6·3 + 2·2 = 22; Σ = 44 = 48 − 4.
        # Two axes: the shares are constant on three kinds of region (units of 1/384):
        #  A: x ∉ (2, 4), y ∉ (3, 5): x 5·6⁴ = 6480, y 5·8⁴ = 20480, share_x = 256/337;
        #  B: x ∈ (2, 4), y ∉ (3, 5): y is a cantilever of 3 m from beam 1 or 3, 48·3⁴ =
        #     3888, share_x = 3888/10368 = 3/8, share_y = 5/8;
        #  C: x ∉ (2, 4), y ∈ (3, 5): x is a cantilever of 2 m, 48·2⁴ = 768, share_x =
        #     20480/21248 = 80/83, share_y = 3/83.
        # Beam 4 (x = 0) for y ∉ (3, 5): half of the x-strip, x ∈ [0, 3]: 2·256/337 + 1·3/8;
        # for y ∈ (3, 5): the whole cantilever [0, 2]: 2·80/83. Beam 1 (y = 0) for x ∉ (2, 4):
        # half of the y-strip, y ∈ [0, 4]: 3·81/337 + 1·3/83; for x ∈ (2, 4): the whole
        # cantilever [0, 3]: 3·5/8. Beams 2, 3 mirror 4, 1.
        hole = [(2.0, 3.0), (4.0, 3.0), (4.0, 5.0), (2.0, 5.0)]
        types = fill(:discontinuous, 4)
        beams = _ss_free_cell(rect, types; flip = [2])
        one = strip_split(rect, beams, [(1.0, 0.0)], types, p; holes = [hole]).loads
        for (i, x) in ((2, 6.0), (4, 0.0)), (y, w) in ((1.0, 3.0), (2.9, 3.0), (3.1, 2.0), (4.9, 2.0), (6.0, 3.0))
            @test at(one[i], x, y) == w
        end
        @test all(iszero, one[1].widths) && all(iszero, one[3].widths)
        F, Mx, My = _ss_moments(one)
        @test isapprox(F, p * 44; rtol = 1e-14)
        @test isapprox(My, p * 44 * 4; rtol = 1e-14)      # y unchanged, symmetric about 4
        w4 = (2 * 256 / 337 + 3 / 8, 2 * 80 / 83)
        w1 = (3 * 81 / 337 + 3 / 83, 3 * 5 / 8)
        for ax in (_SS_X, _SS_Y), rev in (false, true)
            two = strip_split(rect, beams, ax, types, p; holes = [rev ? reverse(hole) : hole]).loads
            for (i, x) in ((2, 6.0), (4, 0.0)), (y, w) in ((1.0, w4[1]), (2.9, w4[1]), (3.1, w4[2]),
                                                          (4.9, w4[2]), (6.0, w4[1]))
                @test isapprox(at(two[i], x, y), w; rtol = 1e-14)
            end
            for (i, y) in ((1, 0.0), (3, 8.0)), (x, w) in ((1.0, w1[1]), (1.9, w1[1]), (2.1, w1[2]),
                                                          (3.9, w1[2]), (5.0, w1[1]))
                @test isapprox(at(two[i], x, y), w; rtol = 1e-14)
            end
            F, Mx, My = _ss_moments(two)
            @test isapprox(F, p * 44; rtol = 1e-13)       # 2·(6·w4₁ + 2·w4₂ + 4·w1₁ + 2·w1₂) = 44
            @test isapprox(Mx, p * 44 * 3; rtol = 1e-13)   # symmetric about x = 3, y = 4
            @test isapprox(My, p * 44 * 4; rtol = 1e-13)
        end
        @test isapprox(2 * (6 * w4[1] + 2 * w4[2] + 4 * w1[1] + 2 * w1[2]), 44; rtol = 1e-14)   # the hand sum
    end

    @testset "no support along either axis: the zone goes to a node (3b-3 throw, 3b-7)" begin
        # Edges 1 (y = 0) and 2 (x = 6) free and an L-shaped hole around the corner region
        # x ∈ (5, 5.5), y ∈ (0.5, 1): there the x-strip runs from the hole to edge 2 and the
        # y-strip from edge 1 to the hole, both free at both ends (for x ∈ (5.5, 6) the
        # y-strip reaches beam 3). Until 3b-7 this threw; now (A-47 3b-7) the zone, A = 0.25,
        # centroid (5.25, 0.75), goes to the nearest beam-end node, (0, 0) (5.30 m; (6, 8)
        # is 7.29 m): force −0.25p ẑ, moment 0.25p·(r × −ẑ) = 0.25p·(−0.75, 5.25, 0).
        types = [:free, :free, :continuous, :discontinuous]
        beams = _ss_free_cell(rect, types)
        hole = [(4.0, 0.5), (5.0, 0.5), (5.0, 1.0), (5.5, 1.0), (5.5, 2.0), (4.0, 2.0)]
        for ax in (_SS_X, _SS_Y)
            nl = strip_split(rect, beams, ax, types, p; holes = [hole]).node_loads
            @test length(nl) == 2 && nl[1] isa NodeForce && nl[2] isa NodeMoment
            @test nl[1].node === nl[2].node === beams[4].nodeEnd       # (0, 0)
            @test isapprox(collect(nl[1].value), [0.0, 0.0, -0.25p]; rtol = 1e-14)
            @test isapprox(collect(nl[2].value), 0.25p .* [-0.75, 5.25, 0.0]; rtol = 1e-14)
        end
        # Without the hole every point has a cantilever along one axis or the other.
        sp = strip_split(rect, beams, _SS_X, types, p)
        @test length(sp.loads) == 2 && isempty(sp.node_loads)
    end

    @testset "refusals" begin
        types = [:discontinuous, :continuous, :discontinuous, :free]
        beams = _ss_free_cell(rect, types)
        _, full = _ss_cell(rect)
        ss(bs, ty; holes = Vector{NTuple{2, Float64}}[]) = () -> strip_split(rect, bs, _SS_X, ty, p; holes = holes)
        @test _sps_throws(ss(full, types), "edge 4 is :free but has beam :e4 (elementID 0)")
        @test _sps_throws(ss(beams, fill(:continuous, 4)), "edge 4 is :continuous but has no beam (nothing)")
        @test _sps_throws(ss(fill(nothing, 4), fill(:free, 4)), "every edge is :free; the cell has no beam")
        sq(x0, y0, a) = [(x0, y0), (x0 + a, y0), (x0 + a, y0 + a), (x0, y0 + a)]
        @test _sps_throws(ss(beams, types; holes = [sq(7.0, 1.0, 1.0)]), "hole 1 is not inside the cell outline")
        @test _sps_throws(ss(beams, types; holes = [sq(5.5, 1.0, 1.0)]), "hole 1 crosses or comes within")
        @test _sps_throws(ss(beams, types; holes = [sq(6.0, 1.0, 1.0)]), "hole 1 crosses or comes within")   # touches
        @test _sps_throws(ss(beams, types; holes = [sq(5.0, 1.0, 1.0 - 1e-7)]), "hole 1 crosses or comes within")
        @test _sps_throws(ss(beams, types; holes = [sq(1.0, 1.0, 1.0), sq(1.5, 1.5, 1.0)]),
                         "holes 1 and 2 cross or come within")
        @test _sps_throws(ss(beams, types; holes = [sq(1.0, 1.0, 3.0), sq(2.0, 2.0, 1.0)]),
                         "holes 1 and 2 overlap (one lies inside the other)")
        @test _sps_throws(ss(beams, types; holes = [sq(2.0, 2.0, 1.0), sq(1.0, 1.0, 3.0)]),
                         "holes 1 and 2 overlap (one lies inside the other)")
        @test _sps_throws(ss(beams, types; holes = [[(1.0, 1.0), (2.0, 2.0), (2.0, 1.0), (1.0, 1.5)]]),
                         "strip_split: hole 1 is self-intersecting")
        @test _sps_throws(ss(beams, types; holes = [[(1.0, 1.0), (2.0, 1.0), (2.0, 1.0), (1.0, 2.0)]]),
                         "edge 2 of hole 1 is no longer than the tolerance")
        # A hole 1e-5 m from the outline is more than the tolerance (1e-5 m) away: taken.
        @test length(strip_split(rect, beams, _SS_X, types, p; holes = [sq(5.0, 1.0, 1.0 - 2e-5)]).loads) == 3
    end
    @testset "two aligned holes after a rigid motion: taken, no false crossing (A-47 3b-6)" begin
        # Side by side, gap d: the top edges are collinear and disjoint, as are the bottom
        # ones. A rotation leaves rounding in r × s; read against an absolute 1e-15 they
        # crossed, and the cell was refused, in 30–60 of 1000 motions. Parallel is now a
        # length: each edge's extent across the other within the cell's tolerance.
        sq(x0, y0, a) = [(x0, y0), (x0 + a, y0), (x0 + a, y0 + a), (x0, y0 + a)]
        bay = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
        rng = Xoshiro(20261208)
        @testset "gap $d m" for d in (0.1, 0.01, 1e-4)
            refused = 0
            for _ in 1:1000
                θ, tx, ty = 360 * rand(rng), 20 * rand(rng) - 10, 20 * rand(rng) - 10
                g(q) = (cosd(θ) * q[1] - sind(θ) * q[2] + tx, sind(θ) * q[1] + cosd(θ) * q[2] + ty)
                holes = [g.(sq(3.0, 3.0, 2.0)), g.(sq(5.0 + d, 3.0, 2.0))]
                xy = g.(bay)
                refused += _sps_throws(() -> strip_split(xy, _ss_cell(xy)[2], [g((1.0, 0.0)) .- (tx, ty)],
                                                        fill(:discontinuous, 4), p; holes = holes),
                                      "holes 1 and 2 cross")
            end
            @test refused == 0
        end
    end
end

# The wild-geometry set: (name, outline (ccw), holes, edge types, axis sets). Free edges and
# holes are placed so that no one-axis strip is free at both ends and no point lacks
# support along both axes.
_ss_ax2(θ) = [(cosd(θ), sind(θ)), (-sind(θ), cosd(θ))]
const _SS_NOHOLE = Vector{NTuple{2, Float64}}[]
const _SS_WILD = [
    # a chevron with its right end free (a slanted free edge for axes off its direction)
    ("chevron", [(0.0, 0.0), (2.0, 2.0), (4.0, 0.0), (4.0, 1.0), (2.0, 3.0), (0.0, 1.0)], _SS_NOHOLE,
     [:continuous, :discontinuous, :free, :continuous, :discontinuous, :continuous],
     [[(1.0, 0.0)], [(cosd(15), sind(15))], _ss_ax2(0.0), _ss_ax2(15.0)]),
    # a comb with three teeth, their tips free (cantilevers along y)
    ("comb", [(0.0, 0.0), (9.0, 0.0), (9.0, 4.0), (8.0, 4.0), (8.0, 1.5), (5.0, 1.5), (5.0, 4.0),
              (4.0, 4.0), (4.0, 1.5), (1.0, 1.5), (1.0, 4.0), (0.0, 4.0)], _SS_NOHOLE,
     [:discontinuous, :continuous, :free, :discontinuous, :continuous, :discontinuous, :free,
      :continuous, :discontinuous, :continuous, :free, :discontinuous],
     [[(0.0, 1.0)], [(1.0, 0.0)], [(cosd(80), sind(80))], _ss_ax2(0.0), _ss_ax2(10.0)]),
    # a dumbbell, the bar's lower edge free
    ("dumbbell", [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (5.0, 1.0), (5.0, 0.0), (8.0, 0.0), (8.0, 3.0),
                  (5.0, 3.0), (5.0, 2.0), (3.0, 2.0), (3.0, 3.0), (0.0, 3.0)], _SS_NOHOLE,
     [:discontinuous, :continuous, :free, :continuous, :discontinuous, :discontinuous, :continuous,
      :discontinuous, :continuous, :discontinuous, :continuous, :discontinuous],
     [[(1.0, 0.0)], [(0.0, 1.0)], _ss_ax2(0.0), _ss_ax2(30.0)]),
    # a square spiral corridor, its entrance free
    ("spiral", [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (1.0, 5.0), (1.0, 2.0), (3.0, 2.0), (3.0, 3.0),
                (2.0, 3.0), (2.0, 4.0), (4.0, 4.0), (4.0, 1.0), (0.0, 1.0)], _SS_NOHOLE,
     [:continuous, :discontinuous, :continuous, :discontinuous, :continuous, :discontinuous,
      :continuous, :discontinuous, :continuous, :discontinuous, :continuous, :free],
     [[(1.0, 0.0)], [(0.0, 1.0)], _ss_ax2(0.0), _ss_ax2(20.0)]),
    # a sliver (10 m by 5–30 cm), its short end free
    ("sliver", [(0.0, 0.0), (10.0, 0.0), (10.0, 0.3), (0.0, 0.05)], _SS_NOHOLE,
     [:discontinuous, :continuous, :discontinuous, :free],
     [[(1.0, 0.0)], [(0.0, 1.0)], _ss_ax2(0.0), _ss_ax2(5.0)]),
    # one hole in a 10 × 8 m bay
    ("one hole", [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)], [[(3.0, 3.0), (6.0, 3.0), (6.0, 5.0), (3.0, 5.0)]],
     [:continuous, :discontinuous, :continuous, :discontinuous],
     [[(1.0, 0.0)], [(cosd(20), sind(20))], _ss_ax2(0.0), _ss_ax2(20.0)]),
    # two holes (a square and a triangle) in an L, its arm's top free
    ("two holes", [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
     [[(1.0, 1.0), (2.5, 1.0), (2.5, 2.0), (1.0, 2.0)], [(1.0, 6.0), (3.0, 5.5), (2.0, 8.0)]],
     [:discontinuous, :continuous, :discontinuous, :continuous, :free, :continuous],
     [[(1.0, 0.0)], [(cosd(25), sind(25))], _ss_ax2(0.0), _ss_ax2(25.0)]),
    # a hole 0.3 m from a free edge: the x-strips between them are free at both ends and
    # take nothing (with the axes turned, the sliver between them has no support along
    # either axis and goes to a node (3b-7), and one tilted axis has strips from the free
    # edge to the hole, which throw: the hand fixtures above cover both)
    ("hole near a free edge", [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)], [[(0.3, 3.0), (1.5, 3.0), (1.5, 4.5), (0.3, 4.0)]],
     [:discontinuous, :continuous, :discontinuous, :free],
     [[(0.0, 1.0)], _ss_ax2(0.0)]),
    # a hexagonal hole in a skewed quadrilateral, with a free edge
    ("skew with hole", [(0.0, 0.0), (9.0, 0.5), (7.5, 5.0), (2.0, 6.0)],
     [[(3.0, 2.0), (4.5, 1.8), (5.5, 2.8), (5.0, 4.0), (3.5, 4.2), (2.6, 3.1)]],
     [:continuous, :free, :discontinuous, :continuous],
     [[(0.0, 1.0)], _ss_ax2(0.0), _ss_ax2(40.0)]),
]
const _SS_WILD_ERR = Tuple{String, Int, Float64}[]     # (case, axes, worst error / peak)

@testset "strip_split wild geometry (A-47 3b-4): $name, axes $ax" for (name, xy, holes, types, axsets) in _SS_WILD,
                                                                        ax in axsets
    p = 4.0e3
    m = length(xy)
    flip = [i for i in 1:m if iseven(i)]
    beams = _ss_free_cell(xy, types; flip = flip)
    loads = strip_split(xy, beams, ax, types, p; holes = holes).loads
    on = findall(t -> t !== :free, types)
    @test length(loads) == length(on) && all(loads[k].element === beams[on[k]] for k in eachindex(on))
    # A-42 guard: every profile lies on its beam, [0, 1], with no load past an end and
    # nothing folded back (a fold would add load beside a beam end and break the moment
    # and reference checks below).
    @test all(l -> l.positions[1] == 0.0 && l.positions[end] == 1.0 && issorted(l.positions) &&
                   all(w -> isfinite(w) && w >= 0.0, l.widths), loads)
    A, Sx, Sy = _ss_net_moments(xy, holes)
    F, Mx, My = _ss_moments(loads)
    D = maximum(hypot(q[1], q[2]) for q in xy)
    Lb = [hypot(xy[mod1(i + 1, m)][1] - xy[i][1], xy[mod1(i + 1, m)][2] - xy[i][2]) for i in on]
    if length(ax) == 1
        # Σ = p·net area to rounding. Moment balance across the axis: every strip's load
        # moves only along the axis (to its nearer end, or wholly to its root), so the first
        # moment about the axis direction, Σ F·(X·n) with n ⟂ axis, equals p·∫(X·n) dA over
        # the net floor exactly. This is not implied by Σ F: load landing at the wrong place
        # along an edge (a fold past a beam end, a cantilever sent to the wrong side's
        # beam, a hole edge carrying load) changes it.
        @test isapprox(F, p * A; rtol = 1e-12)
        d = ax[1] ./ hypot(ax[1]...)
        n = (-d[2], d[1])
        @test isapprox(Mx * n[1] + My * n[2], p * (Sx * n[1] + Sy * n[2]); atol = 1e-12 * p * A * D)
    else
        # Σ = p·net area to the profile tolerance (each point's two shares sum to 1).
        @test abs(F - p * A) <= p * sum(1e-4 * maximum(loads[k].widths) * Lb[k] for k in eachindex(on))
    end
    # The independent pointwise reference: profile at 200 points per beam (offset so none
    # falls on a break) within 1e-4 × peak (one axis: exact, within 1e-9 × peak); per-beam
    # force and first moments against the reference integrated over the beam (between its
    # jumps, `_ss_ref_integral`), to the same tolerance × length (× extent for the
    # moments); one axis: within 1e-8 (the pieces skip 2e-9 of the edge at each jump).
    tolr = length(ax) == 1 ? 1e-9 : 1e-4
    worst = 0.0
    for (k, e) in enumerate(on)
        P, Q = xy[e], xy[mod1(e + 1, m)]
        le = Lb[k]
        pt(α) = (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
        ref(α) = _ss_ref_width(xy, types, ax, e, α; holes = holes)
        peak = maximum(loads[k].widths)
        peak == 0 && (@test all(α -> ref(α) <= 1e-12, ((j + 0.3819660112501051) / 50 for j in 0:49)); continue)
        err = maximum(abs(_ss_profile_at(loads[k], pt(α)) - ref(α)) for α in ((j + 0.3819660112501051) / 200 for j in 0:199))
        worst = max(worst, err / peak)
        @test err <= tolr * peak
        Fk, Mxk, Myk = _ss_moments([loads[k]]) ./ p
        Fr = _ss_ref_integral(α -> le * ref(α), xy, holes, ax, e, 1e-10 * peak)
        Mxr = _ss_ref_integral(α -> le * pt(α)[1] * ref(α), xy, holes, ax, e, 1e-10 * peak)
        Myr = _ss_ref_integral(α -> le * pt(α)[2] * ref(α), xy, holes, ax, e, 1e-10 * peak)
        @test abs(Fk - Fr) <= max(tolr, 1e-8) * peak * le
        @test abs(Mxk - Mxr) <= max(tolr, 1e-8) * peak * le * D
        @test abs(Myk - Myr) <= max(tolr, 1e-8) * peak * le * D
    end
    push!(_SS_WILD_ERR, (name, length(ax), worst))
    # Both windings: the same cell walked clockwise (outline and holes), same beams and
    # types per physical edge, gives the same loads (to rounding: reversed holes enter
    # the band lines in another order).
    phys(i) = i < m ? m - i : m
    cw = strip_split(reverse(xy), beams[phys.(1:m)], ax, types[phys.(1:m)], p; holes = reverse.(holes)).loads
    oncw = findall(t -> t !== :free, types[phys.(1:m)])
    for (k, i) in enumerate(oncw)
        l = loads[findfirst(==(phys(i)), on)]
        @test cw[k].element === l.element
        P, Q = xy[phys(i)], xy[mod1(phys(i) + 1, m)]
        @test maximum(abs(_ss_profile_at(cw[k], X) - _ss_profile_at(l, X))
                      for X in ((P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
                                for α in ((j + 0.3819660112501051) / 100 for j in 0:99))) <=
              1e-12 * max(maximum(l.widths), 1.0)
    end
end
println("strip_split wild set, worst profile error / peak (case, axes, error):")
foreach(r -> println("  ", r), _SS_WILD_ERR)

# ---- Root moments of cantilever strips (A-47 3b-5) -----------------------------------
# A cantilever strip (one end free) rooted on a :discontinuous beam gives the beam its
# root moment, p·|sin θ|·∫₀^a ξ s(ξ) dξ along n × (0, 0, −1) per unit beam length (n the
# strip's direction from its root, s the axis share); on a :continuous root the next
# panel holds it and the beam gets none.

"""Moment profile (global vector per unit pressure, m²) of a load at the plan point `X`
on its beam; zero where it has none."""
function _ss_moment_at(l, X)
    isempty(l.moment_positions) && return (0.0, 0.0, 0.0)
    A, B = l.element.nodeStart.position, l.element.nodeEnd.position
    σ = ((X[1] - A[1]) * (B[1] - A[1]) + (X[2] - A[2]) * (B[2] - A[2])) / ((B[1] - A[1])^2 + (B[2] - A[2])^2)
    p, M = l.moment_positions, l.moments
    (σ < p[1] || σ > p[end]) && return (0.0, 0.0, 0.0)
    k = clamp(searchsortedlast(p, σ), 1, length(p) - 1)
    return M[k] .+ (σ - p[k]) / (p[k + 1] - p[k]) .* (M[k + 1] .- M[k])
end

"""∫ moments × pressure over the beams (N·m), exact for piecewise linear."""
function _ss_moment_total(loads)
    C = (0.0, 0.0, 0.0)
    for l in loads, k in 1:(length(l.moment_positions) - 1)
        A, B = l.element.nodeStart.position, l.element.nodeEnd.position
        L = hypot(B[1] - A[1], B[2] - A[2])
        C = C .+ (l.moment_positions[k + 1] - l.moment_positions[k]) * L * l.pressure / 2 .*
                 (l.moments[k] .+ l.moments[k + 1])
    end
    return C
end

"""Reference root moment (per unit pressure) at `α` along the caller's edge `e`, from the
ray casts of `_ss_ref_width`: for each axis whose strip through the point ends free (a
cantilever rooted on `e`, a :discontinuous edge), |sin θ| ∫ ξ s dξ along n × (0, 0, −1)."""
function _ss_ref_moment(xy, types, axes, e, α; tol = 1e-13, holes = Vector{NTuple{2, Float64}}[])
    types[e] === :discontinuous || return (0.0, 0.0, 0.0)
    m = length(xy)
    ty = _ss_types(types, holes)
    P, Q = xy[e], xy[mod1(e + 1, m)]
    X = (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
    le = hypot(Q[1] - P[1], Q[2] - P[2])
    M = (0.0, 0.0, 0.0)
    for k in eachindex(axes)
        d = axes[k]
        sinθ = abs(d[1] * (Q[2] - P[2]) - d[2] * (Q[1] - P[1])) / le
        sinθ < 1e-12 && continue
        c = _ss_crossings(xy, X, d; holes = holes)
        on_e = findall(x -> x[2] == e, c)
        q = on_e[argmin([abs(c[j][1]) for j in on_e])]
        λend, eend = c[isodd(q) ? q + 1 : q - 1]
        (abs(λend) < 1e-6 || ty[eend] !== :free) && continue
        o = length(axes) == 2 ? axes[3 - k] : nothing
        function f(λ)
            o === nothing && return abs(λ)
            Y = (X[1] + λ * d[1], X[2] + λ * d[2])
            Lk, ck = _ss_strip(xy, ty, Y, d; holes = holes)
            Lo, co = _ss_strip(xy, ty, Y, o; holes = holes)
            return abs(λ) * (isinf(co) ? 1.0 : co * Lo^4 / (ck * Lk^4 + co * Lo^4))
        end
        I = o === nothing ? λend^2 / 2 :
            abs(_ss_pieces(f, 0.0, λend, X, d, [o], xy, holes, tol * λend^2))
        n = sign(λend) .* d
        M = M .+ (sinθ * I) .* (-n[2], n[1], 0.0)
    end
    return M
end

_ss_norm(v) = sqrt(sum(abs2, v))

"""Σ force z (N) and Σ moment about the origin (N·m, x and y) of the node loads."""
function _ss_node_totals(nl)
    F, Mx, My = 0.0, 0.0, 0.0
    for l in nl
        X = l.node.position
        if l isa NodeForce
            F += l.value[3]
            Mx += X[2] * l.value[3] - X[3] * l.value[2]
            My += X[3] * l.value[1] - X[1] * l.value[3]
        else
            Mx += l.value[1]
            My += l.value[2]
        end
    end
    return F, Mx, My
end

"""Moment balance of a cell's split `sp` (`nax` axes) about the plan point `o`: the residual
(N·m, about x and y) of the beams' force moments, their root moments and the zone node
loads against the slab load's moment over the net floor, and its bound: per beam 1e-4 ×
its peak root moment × its length (the root-moment profiles' tolerance) and, with two
axes, 1e-4 × its peak width × p × its length × its farthest point from `o` (the width
profiles'; with one axis they are exact), plus 1e-12 × p·A·D for rounding."""
function _ss_closure(sp, xy, holes, p, nax; o = (1.7, -2.3))
    A, Sx, Sy = _ss_net_moments(xy, holes)
    F, Mx, My = _ss_moments(sp.loads)
    Fn, Mxn, Myn = _ss_node_totals(sp.node_loads)
    C = _ss_moment_total(sp.loads)
    # A downward force f at (x, y) has moment (−(y − o₂) f, (x − o₁) f, 0) about o; the
    # node forces carry their own sign (Fn < 0).
    res = (-(My - o[2] * F) + C[1] + (Mxn - o[2] * Fn) + p * (Sy - o[2] * A),
           (Mx - o[1] * F) + C[2] + (Myn + o[1] * Fn) - p * (Sx - o[1] * A))
    ends(l) = (l.element.nodeStart.position, l.element.nodeEnd.position)
    blen(l) = _ss_norm(ends(l)[2] .- ends(l)[1])
    far(l) = maximum(X -> hypot(X[1] - o[1], X[2] - o[2]), ends(l))
    D = maximum(q -> hypot(q[1] - o[1], q[2] - o[2]), xy)
    bound = sum(l -> p * 1e-4 * maximum(_ss_norm, l.moments; init = 0.0) * blen(l) +
                     (nax == 2 ? p * 1e-4 * maximum(l.widths) * blen(l) * far(l) : 0.0), sp.loads) +
            1e-12 * p * A * D
    return _ss_norm(res), bound
end

# Overhangs past the beam line (the slab's only support a :discontinuous beam on edge 1,
# every other edge free): a curved (13-edge) free edge, a sawtooth one between a pinned
# and a continuous side beam.
const _SS_ARC = [(4.0 + 4.0 * cospi(j / 12), 2.5 * sinpi(j / 12)) for j in 0:12]
const _SS_OVERHANG = [
    ("curved overhang", [(0.0, 0.0); _SS_ARC[1:12]], _SS_NOHOLE, [:discontinuous; fill(:free, 12)],
     [[(0.0, 1.0)], _ss_ax2(0.0)]),
    ("sawtooth overhang", [(0.0, 0.0), (9.0, 0.0), (9.0, 2.0), (7.5, 3.0), (6.0, 2.0), (4.5, 3.0), (3.0, 2.0),
                           (1.5, 3.0), (0.0, 2.0)], _SS_NOHOLE,
     [:discontinuous, :discontinuous, :free, :free, :free, :free, :free, :free, :continuous],
     [[(0.0, 1.0)], [(cosd(80), sind(80))], _ss_ax2(0.0), _ss_ax2(10.0)]),
]

@testset "strip_split root moments (A-47 3b-5)" begin
    p = 4.0e3
    rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]

    @testset "hand: one axis, a free edge opposite the root (beam laid $(flip ? "backward" : "forward"))" for flip in (false, true)
        # 6 × 8 m, edge 4 (x = 0) free, strips along x: cantilevers of a = 6 m from beam 2
        # (x = 6) toward −x. Root moment n × d with n = −x̂, d = −ẑ: −ŷ, a²/2 = 18 per unit
        # pressure. Beam 2 runs along +y (or −y if laid backward): torque t = −p a²/2 about
        # +y. Beams 1, 3 lie along the strips (sin θ = 0): no moment.
        types = [:discontinuous, :discontinuous, :discontinuous, :free]
        beams = _ss_free_cell(rect, types; flip = flip ? [2] : Int[])
        loads = strip_split(rect, beams, [(1.0, 0.0)], types, p).loads
        @test loads[2].moment_positions == [0.0, 1.0] && loads[2].moments == [(0.0, -18.0, 0.0), (0.0, -18.0, 0.0)]
        @test isempty(loads[1].moments) && isempty(loads[3].moments)
        A, B = beams[2].nodeStart.position, beams[2].nodeEnd.position
        x = (B .- A) ./ 8.0                                   # the beam's own axis
        @test p * sum(loads[2].moments[1] .* x) == (flip ? 18.0 * p : -18.0 * p)
        # The same cell with root :continuous: no moment, the same force bitwise.
        types_c = [:discontinuous, :continuous, :discontinuous, :free]
        loads_c = strip_split(rect, beams, [(1.0, 0.0)], types_c, p).loads
        @test all(isempty(l.moments) && isempty(l.moment_positions) for l in loads_c)
        @test all(loads_c[i].positions == loads[i].positions && loads_c[i].widths == loads[i].widths for i in 1:3)
    end

    @testset "hand: two axes, constant share s₁ = 80/323, root $root" for root in (:discontinuous, :continuous)
        # As the 3b-4 hand case: x-strips are cantilevers (6 m) from beam 2 with share
        # 80/323, constant: root moment s₁·a²/2 = 80/323·18 along −ŷ. Cell balance is
        # exact here (constant shares): Σ beam force moments + ∫ moments = the load's.
        types = [:discontinuous, root, :discontinuous, :free]
        beams = _ss_free_cell(rect, types)
        for ax in (_SS_X, _SS_Y)
            loads = strip_split(rect, beams, ax, types, p).loads
            if root === :continuous
                @test all(l -> isempty(l.moments), loads)
                continue
            end
            @test loads[2].moment_positions == [0.0, 1.0]
            @test all(isapprox.(getindex.(loads[2].moments, 2), -80 / 323 * 18; rtol = 4eps()))
            @test all(m -> m[1] == 0.0 && m[3] == 0.0, loads[2].moments)
            @test isempty(loads[1].moments) && isempty(loads[3].moments)
            F, Mx, My = _ss_moments(loads)
            C = _ss_moment_total(loads)
            # About the origin: a downward force f at (x, y) has moment (−y f, x f, 0).
            @test isapprox(-My + C[1], -p * 48 * 4; rtol = 1e-13)
            @test isapprox(Mx + C[2], p * 48 * 3; rtol = 1e-13)
        end
    end

    @testset "hand: parallelogram cantilever on a pinned beam, statics" begin
        # Beam 1 along x, L = 5; the slab a parallelogram over it, sides along (c, h) =
        # (1.5, 2), its top and sides free; strips along the sides. sin θ = h/a, the force
        # width h, the root moment per unit length (h/a)·(a²/2)·(−h, c, 0)/a = (−h²/2, hc/2, 0)
        # per unit pressure: a torque −h²/2 about the beam and a couple hc/2 about y.
        L, c, h = 5.0, 1.5, 2.0
        xy = [(0.0, 0.0), (L, 0.0), (L + c, h), (c, h)]
        types = [:discontinuous, :free, :free, :free]
        ns = [Node([0.0, 0.0, 0.0], [false, false, false, false, true, true]),
              Node([L, 0.0, 0.0], [false, false, false, false, true, true])]
        beam = Element(ns[1], ns[2], _SS_SEC; id = :pinned)
        ax = [(c, h) ./ hypot(c, h)]
        loads = strip_split(xy, Union{Nothing, Asap.FrameElement}[beam, nothing, nothing, nothing], ax, types, p).loads
        @test length(loads) == 1
        @test all(isapprox.(loads[1].widths, h; rtol = 1e-14))
        @test all(m -> isapprox(collect(m), [-h^2 / 2, h * c / 2, 0.0]; rtol = 1e-14), loads[1].moments)
        model = Model(ns, [beam], loads); Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        # Statics (hand): ΣFz: R1 + R2 = pLh. ΣM_y about node 1: the load's moment
        # pLh(L + c)/2 (centroid x = (L + c)/2) − L·R2 = 0. ΣM_x: −pLh²/2 + T1 + T2 = 0, the
        # torsion split equally (uniform torque, both ends held).
        R = model.reactions
        @test R[ns[2].globalID[3]] ≈ p * h * (L + c) / 2 rtol = 1e-12
        @test R[ns[1].globalID[3]] ≈ p * h * (L - c) / 2 rtol = 1e-12
        @test R[ns[1].globalID[4]] ≈ p * L * h^2 / 4 rtol = 1e-12
        @test R[ns[2].globalID[4]] ≈ p * L * h^2 / 4 rtol = 1e-12
        @test abs(R[ns[1].globalID[1]]) + abs(R[ns[1].globalID[2]]) + abs(R[ns[2].globalID[2]]) <= 1e-9 * p * L * h
    end

    @testset "a :freefree beam rooting a cantilever throws, naming it" begin
        types = [:discontinuous, :discontinuous, :discontinuous, :free]
        ns, full = _ss_cell(rect)
        beams = Union{Nothing, Asap.FrameElement}[full[1], Element(ns[2], ns[3], _SS_SEC; id = :ff, release = :freefree), full[3], nothing]
        @test _sps_throws(() -> strip_split(rect, beams, [(1.0, 0.0)], types, p),
                         "beam :ff (elementID 0) on edge 2 of the cell")
        @test _sps_throws(() -> strip_split(rect, beams, [(1.0, 0.0)], types, p), "is :freefree")
        # On a :continuous root it gets no moment: allowed.
        @test length(strip_split(rect, beams, [(1.0, 0.0)], [:discontinuous, :continuous, :discontinuous, :free], p).loads) == 3
    end

    @testset "one axis: overhangs that cannot be carried throw, naming the strip" begin
        # Past both ends of the only beam: beyond them the strips end on free edges at both
        # ends; nothing supports that slab in the strip method. With two axes these go to
        # a node (3b-7, the zone tests below); one axis still refuses them.
        xy = [(-1.5, 0.0), (0.0, 0.0), (6.0, 0.0), (7.5, 0.0), (7.5, 2.0), (-1.5, 2.0)]
        types = [:free, :discontinuous, :free, :free, :free, :free]
        beams = _ss_free_cell(xy, types)
        @test _sps_throws(() -> strip_split(xy, beams, [(0.0, 1.0)], types, p), "runs between two edges that are not supports")
        # The curved overhang along a tilted axis: strips near the beam's left end run
        # from the arc back to the arc.
        arc = [(0.0, 0.0); _SS_ARC[1:12]]
        arc_types = [:discontinuous; fill(:free, 12)]
        @test _sps_throws(() -> strip_split(arc, _ss_free_cell(arc, arc_types), [(cosd(20), sind(20))], arc_types, p),
                         "runs between two edges that are not supports")
        # A hole in an overhang: the slab between the hole and the free edge has no support.
        sk = [(0.0, 0.0), (8.0, 0.0), (9.5, 3.0), (1.5, 3.0)]
        sk_types = [:discontinuous, :free, :free, :free]
        hole = [(3.0, 0.4), (4.5, 0.4), (4.5, 1.2), (3.0, 1.2)]
        @test _sps_throws(() -> strip_split(sk, _ss_free_cell(sk, sk_types), [(0.0, 1.0)], sk_types, p; holes = [hole]),
                         "runs between two edges that are not supports")
    end

    @testset "_grashof_first_moment against adaptive quadrature" begin
        # ∫ ξ·share over a stretch, share = co·Lo⁴/(ck·Lk⁴ + co·Lo⁴), Lo and ξ linear.
        for (Δa, ξ0, ξ1, Lk, ck, Lo0, Lo1, co) in (
                (2.0, 0.0, 2.0, 6.0, 1 / 8, 3.0, 5.0, 5 / 384), (1.5, 4.0, 2.5, 4.0, 1 / 8, 8.0, 0.5, 1 / 384),
                (3.0, 1.0, 4.0, 5.0, 1 / 8, 2.0, 2.0 + 1e-6, 1 / 192), (0.7, 0.2, 0.9, 1.0, 1 / 8, 0.0, 3.0, 5 / 384),
                (2.0, 0.0, 2.0, 2.0, 1 / 8, 4.0, 4.0, 5 / 384), (1e-3, 3.0, 3.001, 3.0, 1 / 8, 1e-4, 2e-4, 1 / 384),
                (2.0, 2.0, 0.0, 30.0, 1 / 8, 0.5, 40.0, 1 / 384))
            share(τ) = (Lo = Lo0 + τ * (Lo1 - Lo0); co * Lo^4 / (ck * Lk^4 + co * Lo^4))
            ref = Δa * _ss_simpson(τ -> (ξ0 + τ * (ξ1 - ξ0)) * share(τ), 0.0, 1.0, 1e-17)
            @test isapprox(Asap._grashof_first_moment(Δa, ξ0, ξ1, Lk, ck, Lo0, Lo1, co), ref; rtol = 1e-12, atol = 1e-15 * Δa * max(ξ0, ξ1))
        end
    end
end

const _SS_MOM_ERR = Tuple{String, Int, Float64}[]     # (case, axes, worst moment error / peak)
const _SS_CLOSE_ERR = Tuple{String, Int, Float64}[]   # (case, axes, moment balance residual / bound)

@testset "strip_split root moments, wild geometry (A-47 3b-5): $name, axes $ax" for (name, xy, holes, types, axsets) in [_SS_WILD; _SS_OVERHANG],
                                                                                    ax in axsets
    p = 4.0e3
    m = length(xy)
    flip = [i for i in 1:m if iseven(i)]
    beams = _ss_free_cell(xy, types; flip = flip)
    loads = strip_split(xy, beams, ax, types, p; holes = holes).loads
    on = findall(t -> t !== :free, types)
    # Moments only on :discontinuous beams; profiles sorted in [0, 1], finite.
    for (k, e) in enumerate(on)
        l = loads[k]
        types[e] === :discontinuous || @test isempty(l.moments)
        isempty(l.moments) && continue
        @test issorted(l.moment_positions) && 0.0 <= l.moment_positions[1] && l.moment_positions[end] <= 1.0
        @test all(v -> all(isfinite, v) && v[3] == 0.0, l.moments)
    end
    # One axis: the root type does not change the force (bitwise), only the moment.
    if length(ax) == 1
        types_c = [t === :discontinuous ? :continuous : t for t in types]
        loads_c = strip_split(xy, beams, ax, types_c, p; holes = holes).loads
        @test all(loads_c[k].positions == loads[k].positions && loads_c[k].widths == loads[k].widths &&
                  isempty(loads_c[k].moments) for k in eachindex(on))
    end
    # Profile against the independent reference at 200 points per beam (offset off the
    # breaks), within 1e-4 × the beam's peak |moment|.
    D = maximum(hypot(q[1], q[2]) for q in xy)
    worst = 0.0
    for (k, e) in enumerate(on)
        P, Q = xy[e], xy[mod1(e + 1, m)]
        pt(α) = (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
        ref(α) = _ss_ref_moment(xy, types, ax, e, α; holes = holes)
        l = loads[k]
        if isempty(l.moments)
            @test all(α -> _ss_norm(ref(α)) <= 1e-12, ((j + 0.3819660112501051) / 50 for j in 0:49))
            continue
        end
        peak = maximum(_ss_norm, l.moments)
        err = maximum(_ss_norm(_ss_moment_at(l, pt(α)) .- ref(α)) for α in ((j + 0.3819660112501051) / 200 for j in 0:199))
        worst = max(worst, err / peak)
        @test err <= 1e-4 * peak
    end
    push!(_SS_MOM_ERR, (name, length(ax), worst))
    # The cell's load moment about any point is the beams' force moments plus the root
    # moments (each strip's load moves along its axis to its ends: to two supports by the
    # lever rule (statics, 3b-8), which keeps its moment, or all to a root, whose moment
    # the root moment restores), to the profiles' tolerance. Every :continuous beam is
    # made :discontinuous for this, so that every root carries its moment (on a
    # :continuous root the next panel holds it); one axis: the force does not change.
    types_d = [t === :continuous ? :discontinuous : t for t in types]
    sp_d = strip_split(xy, beams, ax, types_d, p; holes = holes)
    length(ax) == 1 && @test isapprox(_ss_moments(sp_d.loads)[1], p * _ss_net_moments(xy, holes)[1]; rtol = 1e-12)
    res, bound = _ss_closure(sp_d, xy, holes, p, length(ax))
    @test res <= bound
    push!(_SS_CLOSE_ERR, (name, length(ax), res / bound))
    # Both windings give the same moments.
    phys(i) = i < m ? m - i : m
    cw = strip_split(reverse(xy), beams[phys.(1:m)], ax, types[phys.(1:m)], p; holes = reverse.(holes)).loads
    oncw = findall(t -> t !== :free, types[phys.(1:m)])
    for (k, i) in enumerate(oncw)
        l = loads[findfirst(==(phys(i)), on)]
        P, Q = xy[phys(i)], xy[mod1(phys(i) + 1, m)]
        sc = max(maximum(_ss_norm, l.moments; init = 0.0), 1.0)
        @test maximum(_ss_norm(_ss_moment_at(cw[k], X) .- _ss_moment_at(l, X))
                      for X in ((P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
                                for α in ((j + 0.3819660112501051) / 100 for j in 0:99))) <= 1e-12 * sc
    end
end
println("strip_split root moments, wild set, worst profile error / peak (case, axes, error):")
foreach(r -> println("  ", r), _SS_MOM_ERR)

@testset "strip_split, two axes, L by hand: a share that varies along a strip, lever-rule reactions (A-47 3b-8)" begin
    p = 4.0e3
    # L (0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6), all edges :discontinuous (c = 5/384
    # both ways, so a share is a ratio of L⁴), axes x and y. Edges: 1 y = 0, 2 x = 6
    # (y ∈ [0, 2]), 3 y = 2 (x ∈ [2, 6]), 4 x = 2 (y ∈ [2, 6]), 5 y = 6 (x ∈ [0, 2]),
    # 6 x = 0. Strip lengths: x-strips 6 m for y < 2 (edge 6 to 2), 2 m above (6 to 4);
    # y-strips 6 m for x < 2 (edge 1 to 5), 2 m right of it (1 to 3). Shares s_x:
    #   corner square [0, 2]²:  L_x = L_y = 6:          s_x = s_y = 1/2;
    #   arm [2, 6] × [0, 2]:    L_x = 6, L_y = 2:       s_x = 2⁴/(6⁴ + 2⁴) = 16/1312 = 1/82, s_y = 81/82;
    #   arm [0, 2] × [2, 6]:    L_x = 2, L_y = 6:       s_x = 81/82, s_y = 1/82.
    # The x-strip at y < 2 carries p·s(ξ), ξ from x = 0: 1/2 on [0, 2], 1/82 on [2, 6]. Simple
    # span, lever rule: R(x = 0) = (1/6)∫ s (6 − ξ) dξ = (1/6)(10·1/2 + 8·1/82) = 209/246,
    # R(x = 6) = (1/6)∫ s ξ dξ = (1/6)(2·1/2 + 16·1/82) = 49/246 (sum 43/41 = ∫ s dξ = 1 + 4/82).
    # (The midline split gave 1 + 1/82 = 83/82 and 3/82 instead.) The x-strip at y > 2 has
    # the constant share 81/82: half to each end, 81/82. By the x ↔ y symmetry of the L the
    # y-strips give the same numbers. Widths (× p, |sin θ| = 1 on every receiving edge):
    #   edge 1 (y = 0): 209/246 for x < 2, 81/82 for x > 2;   edge 2: 49/246;
    #   edge 3: 81/82;   edge 4: 81/82;   edge 5: 49/246;
    #   edge 6 (x = 0, run from y = 6 down): 81/82 for y > 2, 209/246 for y < 2.
    # Σ: 2·(2·209/246 + 4·81/82) + 2·(2·49/246) + 2·(4·81/82) = 20 = the area (36 − 16).
    # Every share is constant on each piece, so each profile is piecewise constant and exact.
    xy = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (2.0, 2.0), (2.0, 6.0), (0.0, 6.0)]
    _, beams = _ss_cell(xy)
    types = fill(:discontinuous, 6)
    a, b, c = 209 / 246, 49 / 246, 81 / 82
    # (α ranges along each edge from its start, width)
    hand = ([((0.0, 1 / 3), a), ((1 / 3, 1.0), c)], [((0.0, 1.0), b)], [((0.0, 1.0), c)],
            [((0.0, 1.0), c)], [((0.0, 1.0), b)], [((0.0, 2 / 3), c), ((2 / 3, 1.0), a)])
    for ax in (_SS_X, _SS_Y)
        sp = strip_split(xy, beams, ax, types, p)
        @test isempty(sp.node_loads) && all(l -> isempty(l.moments), sp.loads)
        for e in 1:6
            P, Q = xy[e], xy[mod1(e + 1, 6)]
            for ((α0, α1), w) in hand[e], r in (0.02, 0.3, 0.5, 0.7, 0.98)
                α = α0 + r * (α1 - α0)
                @test isapprox(_ss_profile_at(sp.loads[e], (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))), w;
                               rtol = 1e-14)
            end
            @test all(w -> any(h -> isapprox(w, h[2]; rtol = 1e-14), hand[e]), sp.loads[e].widths)
        end
        F, _, _ = _ss_moments(sp.loads)
        @test isapprox(F, 20p; rtol = 1e-14)
        res, _ = _ss_closure(sp, xy, _SS_NOHOLE, p, 2)
        @test res <= 1e-13 * p * 20 * 6                        # statics: exact to rounding
    end
end

@testset "strip_split moment balance, two axes, no free edge (A-47 3b-8): $name" for (name, xy0) in _SS_CASES,
                                                                                     a in _SS_AXES, cw in (false, true)
    # Supported strips only (no free edge, no hole: no root moments), mixed end types (so
    # mixed coefficients and, on concave and skewed cells, shares varying along a strip):
    # the beam loads keep the slab load's moment to the width profiles' tolerance.
    p = 4.0e3
    xy = cw ? reverse(xy0) : xy0
    m = length(xy)
    _, beams = _ss_cell(xy; flip = [i for i in 1:m if iseven(i)])
    types = [isodd(i) ? :continuous : :discontinuous for i in 1:m]
    sp = strip_split(xy, beams, [a, (-a[2], a[1])], types, p)
    res, bound = _ss_closure(sp, xy, _SS_NOHOLE, p, 2)
    @test res <= bound
    push!(_SS_CLOSE_ERR, (name, 2, res / bound))
end
println("strip_split moment balance, worst residual / bound per case (case, axes, ratio):")
foreach(r -> println("  ", r), sort(_SS_CLOSE_ERR; by = r -> -r[3])[1:10])

@testset "strip_split, two axes β off the edges of a long thin cell (A-47 3b-6)" begin
    # 20 × 0.5 m, all edges pinned, both axes turned β from the edges, in place and after a
    # rigid motion. Each corner has a sliver L·β wide; there one ulp of t moved a strip's far
    # end by ulp/sin β, the profile was a staircase, and refining threw after 40 bisections
    # for β from 1e-10 to 1e-8. Band lines within the length tolerance are now one line. H6 (by hand, the 3b-6 report §2):
    # each beam's total moves from β = 0 by at most p·(Lx² + Ly²)·tan β plus both profiles'
    # tolerances.
    p = 4.0e3
    Lx, Ly = 20.0, 0.5
    bay = [(0.0, 0.0), (Lx, 0.0), (Lx, Ly), (0.0, Ly)]
    rot(q) = (cosd(37.0) * q[1] - sind(37.0) * q[2], sind(37.0) * q[1] + cosd(37.0) * q[2])
    tolF(l) = p * 1e-4 * maximum(l.widths) * hypot(l.element.nodeEnd.position[1] - l.element.nodeStart.position[1],
                                                   l.element.nodeEnd.position[2] - l.element.nodeStart.position[2])
    @testset "β = $β, $(moved ? "moved" : "in place")" for β in (1e-10, 3e-10, 1e-9, 3e-9, 1e-8), moved in (false, true)
        g(q) = moved ? rot(q) .+ (5.3, -2.1) : q
        dirs(b) = (moved ? rot : identity).([(cos(b), sin(b)), (-sin(b), cos(b))])
        xy = g.(bay)
        _, beams = _ss_cell(xy)
        sp = strip_split(xy, beams, dirs(β), fill(:discontinuous, 4), p)
        sp0 = strip_split(xy, beams, dirs(0.0), fill(:discontinuous, 4), p)
        @test abs(_ss_moments(sp.loads)[1] - p * Lx * Ly) <= sum(tolF, sp.loads) + 1e-12 * p * Lx * Ly
        res, bound = _ss_closure(sp, xy, _SS_NOHOLE, p, 2)
        @test res <= bound
        for (l, l0) in zip(sp.loads, sp0.loads)
            @test abs(_ss_moments([l])[1] - _ss_moments([l0])[1]) <= p * (Lx^2 + Ly^2) * tan(β) + tolF(l) + tolF(l0)
        end
    end
end

@testset "strip_split, profile segments no longer than ltol are accepted: thin cells after a motion (A-47 3b-6)" begin
    # 20 × 0.1 and 20 × 0.05 m, all edges pinned, both axes turned β from the edges, moved
    # (37° and a translation), L·β from 1 to 10 × ltol. Above ltol the band lines no longer
    # merge, the corner sliver's spike is a staircase in t, and refining threw after 40
    # bisections (fd7a091). A segment no longer than ltol along its beam is now accepted: a
    # width w ≥ 0 and its interpolant between the exact end values both lie in [0, W] (W the
    # largest width on the segment), so the segment misplaces at most W·ℓ of load (ℓ ≤ ltol
    # its length) and W·ℓ·r of moment about o (r the farthest beam end from o).
    # W, by hand: a width is Σₖ |sin θₖ|·Dₖ ≤ D₁ + D₂, Dₖ the lever-rule reaction of the
    # axis-k strip (length ℓₖ), ≤ ∫ sₖ dξ. Every strip is pinned at both ends (one c), so
    # sₖ = Lₒ⁴/(ℓₖ⁴ + Lₒ⁴) ≤ aₒ⁴/(ℓₖ⁴ + aₒ⁴), aₒ the longest axis-o strip, and
    # Dₖ ≤ ℓₖ·aₒ⁴/(ℓₖ⁴ + aₒ⁴) ≤ min(aₖ, (3^¾/4)·aₒ) (the maximum over ℓ is at ℓ = aₒ/3^¼).
    # A strip turned β from the Lx edge is a chord no longer than Lx/cos β (Ly/cos β across).
    p = 4.0e3
    rot(q) = (cosd(37.0) * q[1] - sind(37.0) * q[2], sind(37.0) * q[1] + cosd(37.0) * q[2])
    blen(l) = hypot(l.element.nodeEnd.position[1] - l.element.nodeStart.position[1],
                    l.element.nodeEnd.position[2] - l.element.nodeStart.position[2])
    tolF(l) = p * 1e-4 * maximum(l.widths) * blen(l)
    # Total length (m) of the segments no longer than ltol: the ones the rule can accept.
    short(l, ltol) = sum(k -> (d = (l.positions[k + 1] - l.positions[k]) * blen(l); d <= ltol * (1 + 1e-9) ? d : 0.0),
                         1:(length(l.positions) - 1))
    @testset "$Lx × $Ly, L·β = $k ltol" for (Lx, Ly) in ((20.0, 0.1), (20.0, 0.05)), k in (1.1, 2.0, 5.0)
        xy = [rot(q) .+ (5.3, -2.1) for q in [(0.0, 0.0), (Lx, 0.0), (Lx, Ly), (0.0, Ly)]]
        ltol = Asap._partition_length_tol(xy, 1e-6)
        β = k * ltol / Lx
        _, beams = _ss_cell(xy)
        sp = strip_split(xy, beams, rot.([(cos(β), sin(β)), (-sin(β), cos(β))]), fill(:discontinuous, 4), p)
        ax, ay, c = Lx / cos(β), Ly / cos(β), 3^0.75 / 4
        W = min(ax, c * ay) + min(ay, c * ax)
        @test any(l -> short(l, ltol) > 0, sp.loads)
        @test abs(_ss_moments(sp.loads)[1] - p * Lx * Ly) <=
              sum(l -> tolF(l) + p * W * short(l, ltol), sp.loads) + 1e-12 * p * Lx * Ly
        for o in ((1.7, -2.3), (-11.0, 5.0))
            res, bound = _ss_closure(sp, xy, _SS_NOHOLE, p, 2; o = o)
            far(l) = maximum(X -> hypot(X[1] - o[1], X[2] - o[2]), (l.element.nodeStart.position, l.element.nodeEnd.position))
            @test res <= bound + sum(l -> p * W * short(l, ltol) * far(l), sp.loads)
        end
    end
end

# ---- Unsupported zones (A-47 3b-7) -----------------------------------------------------
# Two axes: a connected zone where both strips through every point are free at both ends
# goes whole to the beam-end node nearest its centroid, as a force p·A·(−ẑ) and a moment
# p·A·(c − x_node) × (−ẑ) (statics of a rigid zone; the node is ENGINEERING JUDGMENT).

"""Independent reference: area and first moments ∫x dA, ∫y dA (m², m³) of the points of
the floor where both strips (ray casts, `_ss_strip`) are free at both ends, by the
midpoint rule on an `h` grid from `o` (exact for zones whose vertices lie on the grid)."""
function _ss_zone_ref(xy, types, axes, h; o = (0.0, 0.0), holes = Vector{NTuple{2, Float64}}[])
    ty = _ss_types(types, holes)
    lo = (minimum(first, xy), minimum(last, xy))
    hi = (maximum(first, xy), maximum(last, xy))
    i0, j0 = floor(Int, (lo[1] - o[1]) / h), floor(Int, (lo[2] - o[2]) / h)
    A = Sx = Sy = 0.0
    for i in i0:ceil(Int, (hi[1] - o[1]) / h), j in j0:ceil(Int, (hi[2] - o[2]) / h)
        Y = (o[1] + (i + 0.5) * h, o[2] + (j + 0.5) * h)
        (Asap._point_in_polygon(Y, xy) && !any(H -> Asap._point_in_polygon(Y, H), holes)) || continue
        all(d -> isinf(_ss_strip(xy, ty, Y, d; holes = holes)[2]), axes) || continue
        A += h^2; Sx += h^2 * Y[1]; Sy += h^2 * Y[2]
    end
    return A, Sx, Sy
end

const _SS_CORNER = [(6.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0), (0.0, 6.0), (6.0, 6.0)]
const _SS_CORNER_TYPES = [:free, :free, :free, :free, :discontinuous, :discontinuous]
const _SS_RING = [(4.0, 0.0), (5.5, 0.0), (5.5, 7.0), (0.0, 7.0), (0.0, 6.0), (4.0, 6.0)]
const _SS_U = [(6.0, 0.0), (7.0, 0.0), (7.0, 5.0), (-1.0, 5.0), (-1.0, 0.0), (0.0, 0.0), (0.0, 4.0), (6.0, 4.0)]
const _SS_U_TYPES = [:free, :free, :free, :free, :free, :discontinuous, :discontinuous, :discontinuous]

# (name, outline, holes, edge types, axis sets, grid h for the reference, whether the
# reference grid is exact (zone vertices on it)).
const _SS_ZONES = [
    ("corner L", _SS_CORNER, _SS_NOHOLE, _SS_CORNER_TYPES, [_SS_X, _SS_Y], 0.05, true),
    ("corner L, 20°", _SS_CORNER, _SS_NOHOLE, _SS_CORNER_TYPES, [_ss_ax2(20.0)], 0.01, false),
    ("L ring", _SS_RING, _SS_NOHOLE, _SS_CORNER_TYPES, [_SS_X, _SS_Y], 0.05, true),
    ("U ring, two corners", _SS_U, _SS_NOHOLE, _SS_U_TYPES, [_SS_X], 0.05, true),
    ("past both ends", [(-1.5, 0.0), (0.0, 0.0), (6.0, 0.0), (7.5, 0.0), (7.5, 2.0), (-1.5, 2.0)], _SS_NOHOLE,
     [:free, :discontinuous, :free, :free, :free, :free], [_SS_X], 0.05, true),
    ("past both ends, 20°", [(-1.5, 0.0), (0.0, 0.0), (6.0, 0.0), (7.5, 0.0), (7.5, 2.0), (-1.5, 2.0)], _SS_NOHOLE,
     [:free, :discontinuous, :free, :free, :free, :free], [_ss_ax2(20.0)], 0.01, false),
    ("hole in an overhang", [(0.0, 0.0), (8.0, 0.0), (9.5, 3.0), (1.5, 3.0)], [[(3.0, 0.4), (4.5, 0.4), (4.5, 1.2), (3.0, 1.2)]],
     [:discontinuous, :free, :free, :free], [_SS_X], 0.01, false),
    ("hole notch at a free corner", [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)],
     [[(4.0, 0.5), (5.0, 0.5), (5.0, 1.0), (5.5, 1.0), (5.5, 2.0), (4.0, 2.0)]],
     [:free, :free, :continuous, :discontinuous], [_SS_X, _SS_Y], 0.05, true),
]

@testset "strip_split unsupported zones (A-47 3b-7)" begin
    p = 4.0e3

    @testset "hand: square corner past both beam ends" begin
        # Building corner column at (6, 6); beams 5 ((0, 6) → (6, 6)) and 6 ((6, 6) → (6, 0)),
        # :discontinuous; the slab overhangs 2 m beyond both (edges 1–4 free). Zone: the
        # corner square [6, 8]², free at both ends along x (x = 0 to 8) and y (y = 0 to 8).
        # A = 4, c = (7, 7), nearest beam-end node (6, 6) (√2 m; (0, 6) and (6, 0) are
        # √50 m): force −4p ẑ, moment 4p·((1, 1, 0) × (0, 0, −1)) = 4p·(−1, 1, 0).
        # Elsewhere one strip is a 2 m cantilever and the other free at both ends (share 1):
        # beam 6 takes w = 2 and the root moment (a²/2)·(x̂ × −ẑ) = (0, 2, 0) per unit
        # pressure, beam 5 w = 2 and (ŷ × −ẑ)·2 = (−2, 0, 0) — as the two arms alone.
        beams = _ss_free_cell(_SS_CORNER, _SS_CORNER_TYPES)
        corner = beams[6].nodeStart
        @test corner.position[1] == 6.0 && corner.position[2] == 6.0
        for ax in (_SS_X, _SS_Y)
            sp = strip_split(_SS_CORNER, beams, ax, _SS_CORNER_TYPES, p)
            @test length(sp.node_loads) == 2
            f, m = sp.node_loads
            @test f isa NodeForce && m isa NodeMoment && f.node === corner && m.node === corner
            @test isapprox(collect(f.value), [0.0, 0.0, -4p]; rtol = 1e-14)
            @test isapprox(collect(m.value), [-4p, 4p, 0.0]; rtol = 1e-14, atol = 1e-12 * p)
            for l in sp.loads
                @test all(isapprox.(l.widths, 2.0; rtol = 1e-14))
            end
            @test all(isapprox.(collect.(sp.loads[1].moments), Ref([-2.0, 0.0, 0.0]); atol = 1e-13))
            @test all(isapprox.(collect.(sp.loads[2].moments), Ref([0.0, 2.0, 0.0]); atol = 1e-13))
            # The rest unchanged against the same cell without the corner: the two arms as
            # cells of their own, on the same beams.
            armx = [(6.0, 0.0), (8.0, 0.0), (8.0, 6.0), (6.0, 6.0)]        # beam 6 on edge 4
            army = [(0.0, 6.0), (6.0, 6.0), (6.0, 8.0), (0.0, 8.0)]        # beam 5 on edge 1
            lx = strip_split(armx, [nothing, nothing, nothing, beams[6]], ax, [:free, :free, :free, :discontinuous], p)
            ly = strip_split(army, [beams[5], nothing, nothing, nothing], ax, [:discontinuous, :free, :free, :free], p)
            @test isempty(lx.node_loads) && isempty(ly.node_loads)
            for (a, b) in ((sp.loads[1], ly.loads[1]), (sp.loads[2], lx.loads[1]))
                @test a.element === b.element
                @test a.positions == b.positions && a.widths == b.widths
                @test a.moment_positions == b.moment_positions && a.moments == b.moments
            end
        end
    end

    @testset "hand: L ring and U ring around building corners" begin
        # L ring: arms 1.5 m (x) and 1 m (y) deep around the corner (4, 6). Zone [4, 5.5] ×
        # [6, 7]: A = 1.5, c = (4.75, 6.5), node (4, 6): force −1.5p ẑ, moment
        # 1.5p·(−0.5, 0.75, 0).
        beams = _ss_free_cell(_SS_RING, _SS_CORNER_TYPES)
        for ax in (_SS_X, _SS_Y)
            f, m = strip_split(_SS_RING, beams, ax, _SS_CORNER_TYPES, p).node_loads
            @test f.node === m.node === beams[6].nodeStart
            @test f.node.position[1] == 4.0 && f.node.position[2] == 6.0
            @test isapprox(collect(f.value), [0.0, 0.0, -1.5p]; rtol = 1e-14)
            @test isapprox(collect(m.value), 1.5p .* [-0.5, 0.75, 0.0]; rtol = 1e-14)
        end
        # One axis: the arm along the other axis is a strip free at both ends: still refused.
        for ax in ([(1.0, 0.0)], [(0.0, 1.0)])
            @test _sps_throws(() -> strip_split(_SS_RING, beams, ax, _SS_CORNER_TYPES, p),
                             "runs between two edges that are not supports")
        end
        # U ring around the two top corners of a 6 × 4 building, 1 m deep: zones [6, 7] ×
        # [4, 5] to (6, 4) and [−1, 0] × [4, 5] to (0, 4), A = 1 each: moments
        # p·((0.5, 0.5, 0) × −ẑ) = p·(−0.5, 0.5, 0) and p·(−0.5, −0.5, 0).
        ub = _ss_free_cell(_SS_U, _SS_U_TYPES)
        nl = strip_split(_SS_U, ub, _SS_X, _SS_U_TYPES, p).node_loads
        @test length(nl) == 4
        got = sort([(l.node.position[1], l isa NodeForce, collect(l.value)) for l in nl]; by = x -> (x[1], x[2]))
        @test got[1][1] == 0.0 && got[3][1] == 6.0
        @test all(isapprox.(getindex.(got, 3), [p .* [-0.5, -0.5, 0.0], [0.0, 0.0, -p],
                                                p .* [-0.5, 0.5, 0.0], [0.0, 0.0, -p]]; rtol = 1e-14))
    end

    @testset "zone set: $name, axes $ax" for (name, xy, holes, types, axsets, h, exact) in _SS_ZONES,
                                              ax in axsets
        m = length(xy)
        beams = _ss_free_cell(xy, types; flip = [i for i in 1:m if iseven(i)])
        sp = strip_split(xy, beams, ax, types, p; holes = holes)
        nl = sp.node_loads
        @test !isempty(nl) && iseven(length(nl))
        on = findall(t -> t !== :free, types)
        Lb = [hypot(xy[mod1(i + 1, m)][1] - xy[i][1], xy[mod1(i + 1, m)][2] - xy[i][2]) for i in on]
        A, Sx, Sy = _ss_net_moments(xy, holes)
        D = maximum(hypot(q[1], q[2]) for q in xy)
        F, Mx, My = _ss_moments(sp.loads)
        Fn, Mxn, Myn = _ss_node_totals(nl)
        # Σ force = p·net area: beams to their profile tolerance, the nodes to rounding.
        @test abs(F - Fn - p * A) <= p * sum(1e-4 * maximum(sp.loads[k].widths) * Lb[k] for k in eachindex(on)) + 1e-12 * p * A
        # The node loads against the independent grid reference of the zones: their force
        # and their moment about the origin (any point: Σ force is checked) are the zones'
        # load p·A_z and its moment p·(−S_y, S_x, 0) — exactly where the zone vertices lie
        # on the grid, within h × the cell's perimeter (× extent) otherwise.
        Az, Szx, Szy = _ss_zone_ref(xy, types, ax, h; holes = holes)
        per = sum(Lb; init = 0.0) + sum(hypot(xy[mod1(i + 1, m)][1] - xy[i][1], xy[mod1(i + 1, m)][2] - xy[i][2]) for i in 1:m if types[i] === :free)
        tolA = exact ? 1e-9 * Az : h * per
        @test abs(-Fn - p * Az) <= p * tolA
        @test abs(Mxn + p * Szy) <= p * tolA * D
        @test abs(Myn - p * Szx) <= p * tolA * D
        # Each zone at its nearest beam-end node: c = x_node + r, r from the moment.
        ends = unique([n for b in beams if b !== nothing for n in (b.nodeStart, b.nodeEnd)])
        for k in 1:2:length(nl)
            f, mo = nl[k], nl[k + 1]
            @test f isa NodeForce && mo isa NodeMoment && f.node === mo.node
            Az_k = -f.value[3] / p
            c = (f.node.position[1] + mo.value[2] / (p * Az_k), f.node.position[2] - mo.value[1] / (p * Az_k))
            d = [hypot(n.position[1] - c[1], n.position[2] - c[2]) for n in ends]
            @test f.node === ends[argmin(d)] && count(<=(minimum(d) * (1 + 1e-6)), d) == 1
            @test mo.value[3] == 0.0 && f.value[1] == f.value[2] == 0.0
        end
        # Beams (lever rule, 3b-8) + root moments + nodes reproduce the slab load's moment
        # about any point, to the profiles' tolerance; every :continuous beam made
        # :discontinuous so that every root carries its moment (the zones are unchanged).
        sp_d = strip_split(xy, beams, ax, [t === :continuous ? :discontinuous : t for t in types], p; holes = holes)
        res, bound = _ss_closure(sp_d, xy, holes, p, length(ax))
        @test res <= bound
        # Both windings give the same node loads (to rounding).
        phys(i) = i < m ? m - i : m
        nlcw = strip_split(reverse(xy), beams[phys.(1:m)], ax, types[phys.(1:m)], p; holes = reverse.(holes)).node_loads
        @test length(nlcw) == length(nl)
        key(l) = (l.node.position[1], l.node.position[2], l isa NodeForce)
        for (a, b) in zip(sort(nl; by = key), sort(nlcw; by = key))
            @test a.node === b.node && isapprox(collect(a.value), collect(b.value); rtol = 1e-12, atol = 1e-12 * p * A * D)
        end
    end

    @testset "a tie between two beam-end nodes throws, naming both" begin
        # One beam (0, 0) → (2, 0) on a 4 × 4 slab x ∈ [−1, 3], everything else free, a hole
        # x ∈ [0.5, 1.5], y ∈ [1, 2]. Above the hole both strips are free at both ends: the
        # zone [0.5, 1.5] × [2, 4] has its centroid (1, 3) equally far from both beam ends.
        xy = [(-1.0, 0.0), (0.0, 0.0), (2.0, 0.0), (3.0, 0.0), (3.0, 4.0), (-1.0, 4.0)]
        types = [:free, :discontinuous, :free, :free, :free, :free]
        hole = [(0.5, 1.0), (1.5, 1.0), (1.5, 2.0), (0.5, 2.0)]
        beams = _ss_free_cell(xy, types)
        msg = try
            strip_split(xy, beams, _SS_X, types, p; holes = [hole]); ""
        catch e
            e isa ArgumentError ? sprint(showerror, e) : ""
        end
        @test occursin("is equally near the beam-end nodes at (0.0, 0.0) and (2.0, 0.0) m", msg) ||
              occursin("is equally near the beam-end nodes at (2.0, 0.0) and (0.0, 0.0) m", msg)
        @test occursin("strip_split: the unsupported zone of the cell $xy", msg)
        # The hole moved off the beam's middle: no tie.
        hole2 = [(0.4, 1.0), (1.4, 1.0), (1.4, 2.0), (0.4, 2.0)]
        @test !isempty(strip_split(xy, beams, _SS_X, types, p; holes = [hole2]).node_loads)
    end

    @testset "cells without an unsupported zone have no node loads" begin
        for (name, xy, holes, types, axsets) in [_SS_WILD; _SS_OVERHANG], ax in axsets
            m = length(xy)
            beams = _ss_free_cell(xy, types; flip = [i for i in 1:m if iseven(i)])
            @test isempty(strip_split(xy, beams, ax, types, p; holes = holes).node_loads)
        end
        # Turned axes on the L ring and the curved overhang: every point has a strip
        # reaching a beam (the grid reference finds no unsupported point either).
        for (xy, types, ax) in ((_SS_RING, _SS_CORNER_TYPES, _ss_ax2(20.0)), (_SS_RING, _SS_CORNER_TYPES, _ss_ax2(-35.0)),
                                ([(0.0, 0.0); _SS_ARC[1:12]], [:discontinuous; fill(:free, 12)], _ss_ax2(20.0)))
            @test isempty(strip_split(xy, _ss_free_cell(xy, types), ax, types, p).node_loads)
            @test _ss_zone_ref(xy, types, ax, 0.01)[1] == 0.0
        end
        for (name, xy) in _SS_CASES, ax in _SS_AXES
            _, beams = _ss_cell(xy)
            types = fill(:discontinuous, length(xy))
            @test isempty(strip_split(xy, beams, [ax], types, p).node_loads)
            @test isempty(strip_split(xy, beams, [ax, (-ax[2], ax[1])], types, p).node_loads)
        end
    end

    @testset "model path: corner L on columns, solve! and the basis column" begin
        # The corner L on three columns (fixed bases at z = 0) under (0, 6), (6, 6) and
        # (6, 0); beams 5, 6 rigidly framed. Loads: the beam loads and the corner zone's
        # node loads. Global equilibrium (A-11), and the base reactions carry the slab
        # load's total p·28 and its moment about the origin (share 1 everywhere: exact
        # to rounding here, the profiles being constant).
        tops = [Node([x, y, 3.0], :free) for (x, y) in ((0.0, 6.0), (6.0, 6.0), (6.0, 0.0))]
        bases = [Node([n.position[1], n.position[2], 0.0], :fixed) for n in tops]
        b5, b6 = Element(tops[1], tops[2], _SS_SEC; id = :b5), Element(tops[2], tops[3], _SS_SEC; id = :b6)
        beams = Union{Nothing, Asap.FrameElement}[nothing, nothing, nothing, nothing, b5, b6]
        sp = strip_split(_SS_CORNER, beams, _SS_X, _SS_CORNER_TYPES, p)
        col = AbstractLoad[sp.loads; sp.node_loads]
        els = Asap.FrameElement[b5; b6; [Element(bases[i], tops[i], _SS_SEC) for i in 1:3]]
        model = Model([tops; bases], els, col)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        A, Sx, Sy = _ss_area_moments(_SS_CORNER)
        R = [model.reactions[n.globalID] for n in bases]
        @test isapprox(sum(r[3] for r in R), p * A; rtol = 1e-12)
        # Σ (x × R_F + R_M) about the origin balances the load's (−p·S_y, p·S_x).
        Mx = sum(n.position[2] * r[3] - n.position[3] * r[2] + r[4] for (n, r) in zip(bases, R))
        My = sum(n.position[3] * r[1] - n.position[1] * r[3] + r[5] for (n, r) in zip(bases, R))
        @test isapprox(Mx, p * Sy; rtol = 1e-12)
        @test isapprox(My, -p * Sx; rtol = 1e-12)
        # The same cell as one basis column: recovery-map reactions equal the model path's.
        f = factor_stiffness(model)
        U = solve(f, load_matrix(model, f, [col]))
        rows = [RecoveryRow(:reaction, 3 + i, k, 0.0) for i in 1:3 for k in 1:6]
        rm = recovery_map(model, f, rows, [col])
        Dm = demands!(zeros(length(rows), 1), rm, f, U)[:, 1]
        @test maximum(abs.(Dm .- reduce(vcat, R))) <= 1e-10 * p * A
        @test isapprox(sum(Dm[3:6:end]), p * A; rtol = 1e-12)
    end
end

@testset "strip_split zones under a pressure seed (A-47 3b-7)" begin
    # The corner L of the model-path test. Every load of a split is linear in p, so the
    # exact pressure derivative of the response is u/p (locals in `corner_model` are
    # declared `local`: it is a closure over this testset's `model`, `sp`, `col`); `pressure_seed` must give it, and
    # seeding the beam loads alone must throw (the zone's node loads scale with p too).
    p = 5.0e3
    function corner_model(p; parts = :all)
        tops = [Node([x, y, 3.0], :free) for (x, y) in ((0.0, 6.0), (6.0, 6.0), (6.0, 0.0))]
        bases = [Node([n.position[1], n.position[2], 0.0], :fixed) for n in tops]
        b5, b6 = Element(tops[1], tops[2], _SS_SEC; id = :b5), Element(tops[2], tops[3], _SS_SEC; id = :b6)
        beams = Union{Nothing, Asap.FrameElement}[nothing, nothing, nothing, nothing, b5, b6]
        local spl = strip_split(_SS_CORNER, beams, _SS_X, _SS_CORNER_TYPES, p)
        local cl = parts === :all ? AbstractLoad[spl.loads; spl.node_loads] : AbstractLoad[spl.node_loads...]
        els = Asap.FrameElement[b5; b6; [Element(bases[i], tops[i], _SS_SEC) for i in 1:3]]
        local mdl = Model([tops; bases], els, cl)
        Asap._first_order_state!(mdl, "test")
        return mdl, spl, cl
    end
    model, sp, col = corner_model(p)
    @test length(sp.node_loads) == 2 && all(l -> l.id === :tributary_zone, sp.node_loads)
    f = factor_stiffness(model)
    seed = ParameterSeed(loads = pressure_seed(sp, 1.0))
    du = displacement_tangent(model, f, model.u, [seed])[:, 1]
    @test maximum(abs.(du .- model.u ./ p)) <= 1e-10 * maximum(abs.(model.u ./ p))
    # Finite difference: a new split at p + h.
    h = 1.0
    du_fd = (corner_model(p + h)[1].u .- model.u) ./ h
    @test maximum(abs.(du .- du_fd)) <= 1e-8 * maximum(abs.(du))
    # The basis path gives the same.
    U = solve(f, load_matrix(model, f, [col]))
    dU = displacement_tangent(model, f, U, [col], [seed])[:, 1, 1]
    @test maximum(abs.(dU .- U[:, 1] ./ p)) <= 1e-10 * maximum(abs.(U ./ p))
    # The beam loads alone: throws on both paths, naming the zone load.
    part = ParameterSeed(loads = [l => 1.0 for l in sp.loads])
    @test_throws ArgumentError displacement_tangent(model, f, model.u, [part])
    @test_throws ArgumentError displacement_tangent(model, f, U, [col], [part])
    err = try displacement_tangent(model, f, model.u, [part]); nothing catch e; e end
    @test err isa ArgumentError && occursin("tributary_zone", err.msg)
    # The node loads listed with a zero seed are held fixed: the difference from the full
    # seed is exactly the node loads' own response per pascal.
    held = ParameterSeed(loads = [[l => 1.0 for l in sp.loads]; [l => (0.0, 0.0, 0.0) for l in sp.node_loads]])
    du_held = displacement_tangent(model, f, model.u, [held])[:, 1]
    u_nodes = corner_model(p; parts = :nodes)[1].u
    @test maximum(abs.((du .- du_held) .- u_nodes ./ p)) <= 1e-10 * maximum(abs.(u_nodes ./ p))
    @test maximum(abs.(u_nodes)) > 0
    # A cell without a zone: the seed is dp on each beam load only.
    rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
    nz = strip_split(rect, _ss_cell(rect)[2], _SS_X, fill(:continuous, 4), p)
    @test isempty(nz.node_loads) && length(pressure_seed(nz, 2.0)) == 4 &&
          all(pr -> pr.second == 2.0, pressure_seed(nz, 2.0))
end

# A-42 (user decision 14 Dec 2026, option 2: a beam's load past its end goes to that end's
# node and on to the corner column). strip_split ends every strip on an edge, and every
# strip delivers to the beam on that edge at the crossing point, so no tributary load lies
# past a beam's end; the fold A-42 described (`_edge_slice_profile`) left with the
# straight-skeleton tributaries (review step 2b, D10/D11). These L-shaped bays check that
# on framed models: each beam's load lies on its own span, the slab load reaches the base
# reactions (force and moment), and the re-entrant corner column carries exactly the
# lever-rule end reactions of the two beams framing into it, computed from their load
# profiles by hand, independently of the solve.
const _SS_LBAYS = [
    # (name, outline (counterclockwise from the outer corner), re-entrant vertex)
    ("office L 9 × 7.5 m, notch 4.5 × 3 m",
     [(0.0, 0.0), (9.0, 0.0), (9.0, 4.5), (4.5, 4.5), (4.5, 7.5), (0.0, 7.5)], 4),
    ("square L 10 m, notch 6 × 6 m", [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)], 4),
    ("L in feet 20 × 20 ft, notch 12 × 8 ft",
     [(0.3048x, 0.3048y) for (x, y) in ((0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (8.0, 12.0), (8.0, 20.0), (0.0, 20.0))], 4),
    ("L turned 30° about (2, 1), long arm 12 m",
     [(2.0 + cosd(30) * x - sind(30) * y, 1.0 + sind(30) * x + cosd(30) * y) for (x, y) in
      ((0.0, 0.0), (12.0, 0.0), (12.0, 3.0), (3.0, 3.0), (3.0, 8.0), (0.0, 8.0))], 4),
]

"""Simply supported end reactions (N) of a beam under its TributaryLoad `l` alone, from
its piecewise-linear width profile: ∫q(s)(1 − s)L ds at the start, ∫q(s)s L ds at the end
(lever rule, exact for linear pieces)."""
function _ss_lever_ends(l)
    A, B = l.element.nodeStart.position, l.element.nodeEnd.position
    L = sqrt(sum(abs2, B .- A))
    p, w = l.positions, l.widths .* l.pressure
    Rs = Re = 0.0
    for k in 1:(length(p) - 1)
        a, b, wa, wb = p[k], p[k + 1], w[k], w[k + 1]
        # ∫_a^b q(s) s ds with q linear from wa to wb
        h = b - a
        m1 = h * (wa * (2a + b) + wb * (a + 2b)) / 6
        m0 = h * (wa + wb) / 2
        Re += L * m1
        Rs += L * (m0 - m1)
    end
    return Rs, Re
end

@testset "A-42: re-entrant corner of L-shaped bays on columns ($name, $axname)" for (name, xy, ire) in _SS_LBAYS,
        (axname, ax) in (("one axis x", :x), ("one axis y", :y), ("two axes", :two), ("two axes at 25°", :two25))
    p = 5.0e3
    m = length(xy)
    θ = atan(xy[2][2] - xy[1][2], xy[2][1] - xy[1][1])        # the bay's own x axis
    d(φ) = (cos(θ + φ), sin(θ + φ))
    axes = ax === :x ? [d(0.0)] : ax === :y ? [d(π / 2)] :
           ax === :two ? [d(0.0), d(π / 2)] : [d(deg2rad(25)), d(deg2rad(25) + π / 2)]
    # Outer edges pinned at the slab edge, the two re-entrant edges continuous.
    types = [i in (ire - 1, ire) ? :continuous : :discontinuous for i in 1:m]
    tops = [Node([x, y, 3.0], :free) for (x, y) in xy]
    bases = [Node([x, y, 0.0], :fixed) for (x, y) in xy]
    # Beams pinned at both ends in bending (torsion kept): each is a simple span, so its
    # end reactions are the lever rule of its own load.
    beams = [Element(tops[i], tops[mod1(i + 1, m)], _SS_SEC; id = Symbol(:b, i), release = :joist) for i in 1:m]
    sp = strip_split(xy, beams, axes, types, p)
    @test isempty(sp.node_loads)                       # no free edge: no unsupported zone
    @test length(sp.loads) == m
    for (i, l) in enumerate(sp.loads)
        @test l.element === beams[i]
        @test first(l.positions) == 0.0 && last(l.positions) == 1.0
        @test all(0.0 .<= l.positions .<= 1.0) && issorted(l.positions)   # on its own span
    end
    cols = [Element(bases[i], tops[i], _SS_SEC; id = Symbol(:c, i)) for i in 1:m]
    model = Model([tops; bases], Asap.FrameElement[beams; cols], AbstractLoad[sp.loads; sp.node_loads])
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    A, Sx, Sy = _ss_area_moments(xy)
    R = [model.reactions[n.globalID] for n in bases]
    F, Mxl, Myl = _ss_moments(sp.loads)                # the applied beam loads
    # Base reactions carry the applied load exactly (statics of the solve) ...
    @test isapprox(sum(r[3] for r in R), F; rtol = 1e-12)
    Mx = sum(n.position[2] * r[3] - n.position[3] * r[2] + r[4] for (n, r) in zip(bases, R))
    My = sum(n.position[3] * r[1] - n.position[1] * r[3] + r[5] for (n, r) in zip(bases, R))
    @test isapprox(Mx, Myl; rtol = 1e-10)
    @test isapprox(My, -Mxl; rtol = 1e-10)
    # ... and the applied load is the slab load, force and moment, to the profiles'
    # tolerance (exact for one axis and two axes along the edges).
    res, bound = _ss_closure(sp, xy, _SS_NOHOLE, p, length(axes))
    @test res <= bound
    @test isapprox(F, p * A; rtol = 1e-4)
    # The re-entrant corner column: its base reaction is the lever-rule end reactions of
    # the two beams meeting there (edge ire − 1 ends at it, edge ire starts at it).
    _, Rin = _ss_lever_ends(sp.loads[ire - 1])
    Rout, _ = _ss_lever_ends(sp.loads[ire])
    @test Rin + Rout > 0
    @test isapprox(R[ire][3], Rin + Rout; rtol = 1e-9)
    # Every column likewise, so the load of each beam end reaches its column.
    for i in 1:m
        _, Ri = _ss_lever_ends(sp.loads[mod1(i - 1, m)])
        Ro, _ = _ss_lever_ends(sp.loads[i])
        @test isapprox(R[i][3], Ri + Ro; rtol = 1e-9)
    end
end

@testset "one-way split: each edge takes its own weight share (A-774)" begin
    # 4 m × 2 m cell, strips along x between the right edge (2, weight 5) and the left
    # edge (4, weight 3): the right edge carries 5/8 of the 4 m span, the left 3/8. Before
    # the fix each edge received the other's share (right 1.5 m, left 2.5 m).
    pts = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]
    profs = Asap._one_way_profiles(pts, Vector{NTuple{2, Float64}}[], [1.0, 0.0], [0.0, 5.0, 0.0, 3.0])
    @test profs[2][2] ≈ [2.5, 2.5] rtol = 1e-14
    @test profs[4][2] ≈ [1.5, 1.5] rtol = 1e-14
    @test all(iszero, profs[1][2]) && all(iszero, profs[3][2])
    # equal weights stay half each; reversed weights reverse the shares
    eq = Asap._one_way_profiles(pts, Vector{NTuple{2, Float64}}[], [1.0, 0.0], [0.0, 1.0, 0.0, 1.0])
    @test eq[2][2] ≈ [2.0, 2.0] rtol = 1e-14
    @test eq[4][2] ≈ [2.0, 2.0] rtol = 1e-14
    rv = Asap._one_way_profiles(pts, Vector{NTuple{2, Float64}}[], [1.0, 0.0], [0.0, 3.0, 0.0, 5.0])
    @test rv[2][2] ≈ [1.5, 1.5] rtol = 1e-14
    @test rv[4][2] ≈ [2.5, 2.5] rtol = 1e-14
end

