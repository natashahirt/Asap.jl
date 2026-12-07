# strip_split with one axis (A-47 3b-1): bitwise the one-way partition and the
# AreaLoad conversion, exact force and first moment, and loud refusals.

using Test
using Asap
using Unitful

const _SS_SEC = Section(0.01u"m^2", 200e9u"Pa", 80e9u"Pa", 1e-4u"m^4", 5e-5u"m^4", 2e-5u"m^4")

"""Nodes at the outline vertices (elevation `z`, m) and one beam per edge; beams in
`flip` run from the edge's end to its start."""
function _ss_cell(xy; z = 3.0, flip = Int[])
    ns = [Node([x * u"m", y * u"m", z * u"m"], :free) for (x, y) in xy]
    m = length(xy)
    beams = [i in flip ? Element(ns[mod1(i + 1, m)], ns[i], _SS_SEC, Symbol(:e, i)) :
                         Element(ns[i], ns[mod1(i + 1, m)], _SS_SEC, Symbol(:e, i)) for i in 1:m]
    return ns, beams
end

"""Shells on the outline vertices only (constrained Delaunay, no added points)."""
function _ss_shells(ns)
    m = length(ns)
    xy = [(n.position[1], n.position[2]) for n in ns]
    loop = Asap._polygon_area(xy) > 0 ? [collect(1:m); 1] : [collect(m:-1:1); m]
    tri = Asap.DT.triangulate(xy; boundary_nodes = loop, rng = Asap._mesh_rng())
    return [ShellTri3((ns[a], ns[b], ns[c]), 0.2u"m", 30e9u"Pa", 0.2)
            for (a, b, c) in Asap.DT.each_solid_triangle(tri)]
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
_ss_throws(f, pat) = try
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

        # Bitwise the one-way partition's profiles on the counterclockwise loop (whose
        # edge k is the caller's edge `ccw_edge(k)`), in each beam's own direction (A-26).
        ccw_edge(k) = cw ? (k < m ? m - k : m) : k
        tribs = get_tributary_polygons_one_way(cw ? xy0 : xy; axis = [ax[1], ax[2]])
        for t in tribs
            i = ccw_edge(t.local_edge_idx)
            s, w = t.profile_s, max.(t.profile_w, 0.0)
            if (i in flip) != cw
                s, w = reverse([1.0 - σ for σ in s]), reverse(w)
            end
            @test isequal(loads[i].positions, s)
            @test isequal(loads[i].widths, w)
        end

        # Bitwise the AreaLoad conversion of the same bay (shells on the outline, no
        # interior beams), whatever vertex its boundary walk starts from.
        ref = Asap._shell_to_tributary_loads(_ss_shells(ns), beams, p; axis = [ax[1], ax[2]])
        @test length(ref) == m
        for r in ref
            l = loads[findfirst(b -> b === r.element, beams)]
            @test isequal(l.positions, r.positions)
            @test isequal(l.widths, r.widths)
            @test l.pressure === r.pressure
        end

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
        @test _ss_throws(ss(rect, beams, [(1.0, 0.0)], [:continuous, :free, :continuous, :continuous], p),
                         "edge 2 is :free; free edges: piece 3b-4")
        @test _ss_throws(ss(rect, beams, [(1.0, 0.0)], [:continuous, :fixed, :continuous, :continuous], p),
                         "edge 2 has edge type :fixed")
        @test _ss_throws(ss(rect, beams[1:3], [(1.0, 0.0)], cont, p), "4 edges but 3 beams")
        @test _ss_throws(ss(rect, beams, [(1.0, 0.0)], cont[1:3], p), "3 edge types")
        @test _ss_throws(ss(rect[1:2], beams[1:2], [(1.0, 0.0)], cont[1:2], p), "has 2 vertices")
        @test _ss_throws(ss(rect, beams, [(0.0, 0.0)], cont, p), "not a finite nonzero direction")
        @test _ss_throws(ss(rect, beams, [(NaN, 1.0)], cont, p), "not a finite nonzero direction")
        @test _ss_throws(ss(rect, beams, [(1.0, 0.0)], cont, Inf), "pressure Inf Pa is not finite")
        # degenerate outlines
        bow = [(0.0, 0.0), (6.0, 8.0), (6.0, 0.0), (0.0, 4.0)]
        @test _ss_throws(ss(bow, _ss_cell(bow)[2], [(1.0, 0.0)], cont, p), "self-intersecting")
        flat = [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (2.0, 0.0)]
        @test _ss_throws(ss(flat, _ss_cell(flat)[2], [(1.0, 0.0)], cont, p), "zero area")
        rep = [(0.0, 0.0), (6.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        @test _ss_throws(ss(rep, _ss_cell(rep)[2], [(1.0, 0.0)], fill(:continuous, 5), p),
                         "edge 2 ((6.0, 0.0) → (6.0, 0.0)) is no longer than the tolerance")
        @test _ss_throws(ss([(0.0, 0.0), (Inf, 0.0), (6.0, 8.0)], beams[1:3], [(1.0, 0.0)], cont[1:3], p),
                         "non-finite")
        # beams off their edges
        @test _ss_throws(ss(rect, beams[[2, 1, 3, 4]], [(1.0, 0.0)], cont, p),
                         "beam :e2 (elementID 0) runs (6.0, 0.0) → (6.0, 8.0), which is not edge 1")
        moved = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.001, 8.0)]
        @test _ss_throws(ss(moved, beams, [(1.0, 0.0)], cont, p), "beam :e3")
        short = [Element(beams[1].nodeStart, Node([3.0, 0.0, 3.0] .* u"m", :free), _SS_SEC, :half);
                 beams[2:4]]
        @test _ss_throws(ss(rect, short, [(1.0, 0.0)], cont, p), "beam :half")
        # not horizontal
        tilted = copy(beams)
        tilted[3] = Element(beams[3].nodeStart, Node([0.0, 8.0, 3.1] .* u"m", :free), _SS_SEC, :up)
        @test _ss_throws(ss(rect, tilted, [(1.0, 0.0)], cont, p), "the cell is not horizontal: beam :up")
    end
end

# ---- Two axes (A-47 3b-3) ------------------------------------------------------------
# An independent pointwise reference: ray casts along both axes at each point (strip
# length, end edges and types, landing edge), integrated by its own adaptive Simpson
# rule. It shares no code with `strip_split`.

"""Crossings `(λ, edge)` of the line `X + λd` with the outline, sorted by λ."""
function _ss_crossings(xy, X, d)
    m = length(xy)
    out = Tuple{Float64, Int}[]
    for i in 1:m
        P, Q = xy[i], xy[mod1(i + 1, m)]
        e = (Q[1] - P[1], Q[2] - P[2])
        den = d[1] * e[2] - d[2] * e[1]
        abs(den) < 1e-14 && continue
        w = (P[1] - X[1], P[2] - X[2])
        μ = (w[1] * d[2] - w[2] * d[1]) / den
        0 <= μ < 1 && push!(out, ((w[1] * e[2] - w[2] * e[1]) / den, i))
    end
    return sort!(out)
end

"""Mid-span deflection coefficient of a strip by its end types (fixed = :continuous)."""
_ss_c(a, b) = a === :discontinuous && b === :discontinuous ? 5 / 384 :
              a === :continuous && b === :continuous ? 1 / 384 : 1 / 192

"""Length and coefficient of the strip along `d` through the interior point `X`."""
function _ss_strip(xy, types, X, d)
    c = _ss_crossings(xy, X, d)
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

"""Reference width (m) at the point `α` of the caller's edge `e`: for each axis, the
axis share integrated from the edge to the middle of the strip ending there, × |sin θ|.
The integral starts 1e-9 m off the edge, where the crossing strip is defined (share ≤ 1,
so this omits at most 1e-9 m of width)."""
function _ss_ref_width(xy, types, axes, e, α; tol = 1e-13)
    m = length(xy)
    P, Q = xy[e], xy[mod1(e + 1, m)]
    X = (P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2]))
    le = hypot(Q[1] - P[1], Q[2] - P[2])
    W = 0.0
    for k in 1:2
        d, o = axes[k], axes[3 - k]
        sinθ = abs(d[1] * (Q[2] - P[2]) - d[2] * (Q[1] - P[1])) / le
        sinθ < 1e-12 && continue
        c = _ss_crossings(xy, X, d)
        on_e = findall(x -> x[2] == e, c)
        q = on_e[argmin([abs(c[j][1]) for j in on_e])]
        λend = c[isodd(q) ? q + 1 : q - 1][1]                   # the strip's other end
        abs(λend) < 1e-6 && continue      # a chord at a vertex: < 1e-6 m of width, ignored
        function share(λ)
            Y = (X[1] + λ * d[1], X[2] + λ * d[2])
            Lk, ck = _ss_strip(xy, types, Y, d)
            Lo, co = _ss_strip(xy, types, Y, o)
            return co * Lo^4 / (ck * Lk^4 + co * Lo^4)
        end
        W += sinθ * abs(_ss_simpson(share, copysign(1e-9, λend), λend / 2, tol * abs(λend)))   # off the boundary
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
        @test _ss_throws(ss([(1.0, 0.0), (0.1, 1.0)], cont), "are not perpendicular")
        @test _ss_throws(ss([(1.0, 0.0), (1e-9, 1.0)], cont), "are not perpendicular")
        @test _ss_throws(ss([(1.0, 0.0), (1.0, 0.0)], cont), "are not perpendicular")
        @test _ss_throws(ss(NTuple{2, Float64}[], cont), "0 axes given")
        @test _ss_throws(ss([(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)], cont), "3 axes given")
        @test _ss_throws(ss([(1.0, 0.0), (0.0, NaN)], cont), "not a finite nonzero direction")
        @test _ss_throws(ss([(1.0, 0.0), (0.0, 1.0)], [:continuous, :free, :continuous, :continuous]),
                         "edge 2 is :free; free edges: piece 3b-4")
    end
end
