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
        split = strip_split(xy, beams, ax, types, p)
        loads = split.loads
        @test length(loads) == m
        @test all(loads[i].element === beams[i] for i in 1:m)
        @test all(l -> l.pressure === p && l.direction === (0.0, 0.0, -1.0), loads)

        # Bitwise the one-way partition's profiles, in each beam's own direction (A-26).
        tribs = get_tributary_polygons_one_way(xy; axis = [ax[1], ax[2]])
        for t in tribs
            i = t.local_edge_idx
            s, w = t.profile_s, max.(t.profile_w, 0.0)
            if i in flip
                s, w = reverse([1.0 - σ for σ in s]), reverse(w)
            end
            @test isequal(loads[i].positions, s)
            @test isequal(loads[i].widths, w)
        end

        # The AreaLoad conversion of the same bay (shells on the outline, no interior
        # beams), whatever vertex its boundary walk starts from: bitwise for a
        # counterclockwise outline. The AreaLoad boundary is always counterclockwise, so
        # for a clockwise outline the one-way core's reversal (s → 1 - s,
        # `_reverse_edge`) leaves positions a few ulps apart; widths stay bitwise.
        ref = Asap._shell_to_tributary_loads(_ss_shells(ns), beams, p; axis = [ax[1], ax[2]])
        @test length(ref) == m
        for r in ref
            l = loads[findfirst(b -> b === r.element, beams)]
            @test cw ? isapprox(l.positions, r.positions; rtol = 0, atol = 4eps()) :
                       isequal(l.positions, r.positions)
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

    @test !ismutabletype(TributarySplit)

    @testset "refusals" begin
        rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        _, beams = _ss_cell(rect)
        cont = fill(:continuous, 4)
        ss(xy, bs, ax, ty, pr) = () -> strip_split(xy, bs, ax, ty, pr)
        @test _ss_throws(ss(rect, beams, (1.0, 0.0), [:continuous, :free, :continuous, :continuous], p),
                         "edge 2 is :free; free edges: piece 3b-4")
        @test _ss_throws(ss(rect, beams, (1.0, 0.0), [:continuous, :fixed, :continuous, :continuous], p),
                         "edge 2 has edge type :fixed")
        @test _ss_throws(ss(rect, beams[1:3], (1.0, 0.0), cont, p), "4 edges but 3 beams")
        @test _ss_throws(ss(rect, beams, (1.0, 0.0), cont[1:3], p), "3 edge types")
        @test _ss_throws(ss(rect[1:2], beams[1:2], (1.0, 0.0), cont[1:2], p), "has 2 vertices")
        @test _ss_throws(ss(rect, beams, (0.0, 0.0), cont, p), "not a finite nonzero direction")
        @test _ss_throws(ss(rect, beams, (NaN, 1.0), cont, p), "not a finite nonzero direction")
        @test _ss_throws(ss(rect, beams, (1.0, 0.0), cont, Inf), "pressure Inf Pa is not finite")
        # degenerate outlines
        bow = [(0.0, 0.0), (6.0, 8.0), (6.0, 0.0), (0.0, 4.0)]
        @test _ss_throws(ss(bow, _ss_cell(bow)[2], (1.0, 0.0), cont, p), "self-intersecting")
        flat = [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (2.0, 0.0)]
        @test _ss_throws(ss(flat, _ss_cell(flat)[2], (1.0, 0.0), cont, p), "zero area")
        rep = [(0.0, 0.0), (6.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)]
        @test _ss_throws(ss(rep, _ss_cell(rep)[2], (1.0, 0.0), fill(:continuous, 5), p),
                         "edge 2 ((6.0, 0.0) → (6.0, 0.0)) is no longer than the tolerance")
        @test _ss_throws(ss([(0.0, 0.0), (Inf, 0.0), (6.0, 8.0)], beams[1:3], (1.0, 0.0), cont[1:3], p),
                         "non-finite")
        # beams off their edges
        @test _ss_throws(ss(rect, beams[[2, 1, 3, 4]], (1.0, 0.0), cont, p),
                         "beam :e2 (elementID 0) runs (6.0, 0.0) → (6.0, 8.0), which is not edge 1")
        moved = [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.001, 8.0)]
        @test _ss_throws(ss(moved, beams, (1.0, 0.0), cont, p), "beam :e3")
        short = [Element(beams[1].nodeStart, Node([3.0, 0.0, 3.0] .* u"m", :free), _SS_SEC, :half);
                 beams[2:4]]
        @test _ss_throws(ss(rect, short, (1.0, 0.0), cont, p), "beam :half")
        # not horizontal
        tilted = copy(beams)
        tilted[3] = Element(beams[3].nodeStart, Node([0.0, 8.0, 3.1] .* u"m", :free), _SS_SEC, :up)
        @test _ss_throws(ss(rect, tilted, (1.0, 0.0), cont, p), "the cell is not horizontal: beam :up")
    end
end
