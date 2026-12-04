# A joist across a trapezoid has to cut two simple pieces. The old walk
# joined the second piece in the wrong order, so it crossed itself and the
# one-way partition counted that area twice.

using Test
using Asap
using Unitful

function _split_beam(x1, y1, x2, y2, id)
    n1 = Asap.Node([x1, y1, 0.0]u"m", :free)
    n2 = Asap.Node([x2, y2, 0.0]u"m", :free)
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    return Asap.Element(n1, n2, sec, id)
end

function _shoelace(poly)
    a = 0.0
    n = length(poly)
    for i in 1:n
        x1, y1 = poly[i]
        x2, y2 = poly[mod1(i + 1, n)]
        a += x1 * y2 - x2 * y1
    end
    return abs(a) / 2
end

function _load_area(ld)
    p1 = ld.element.nodeStart.position
    p2 = ld.element.nodeEnd.position
    L = hypot(ustrip(u"m", p2[1] - p1[1]), ustrip(u"m", p2[2] - p1[2]))
    integ = 0.0
    p = ld.positions
    w = ld._widths_m
    for i in 1:(length(p) - 1)
        integ += 0.5 * (w[i] + w[i + 1]) * (p[i + 1] - p[i])
    end
    return L * integ
end

function _joist_share(corners, joist_ends)
    joist = _split_beam(joist_ends... , :joist)
    subs = Asap._split_polygon_by_beams(corners, [joist]; tol = 1e-6)
    # Every piece edge needs a beam under it, or its load would be lost (A-25).
    n = length(corners)
    edges = [_split_beam(corners[i]..., corners[mod1(i + 1, n)]..., Symbol(:e, i)) for i in 1:n]
    tls = Asap._shell_to_tributary_loads_with_interior(
        corners, [edges; joist], [joist], 1.0u"Pa";
        axis = [0.0, 1.0], direction = (0.0, 0.0, -1.0), tol = 1e-4)
    joist_area = sum(_load_area, filter(t -> t.element === joist, tls); init = 0.0)
    return (subs = subs, joist_area = joist_area, total = sum(_load_area, tls))
end

@testset "a joist cuts a trapezoid into two simple pieces" begin
    narrow = NTuple{2, Float64}[(0.0, 0.0), (8.0, 0.0), (6.0, 4.0), (2.0, 4.0)]
    wide = NTuple{2, Float64}[(0.0, 0.0), (12.0, 0.0), (6.0, 4.0), (2.0, 4.0)]
    cut = _joist_share(narrow, (1.0, 2.0, 7.0, 2.0))
    @test length(cut.subs) == 2
    @test sum(_shoelace, cut.subs) ≈ _shoelace(narrow) atol = 1e-6
    @test all(s -> _shoelace(s) > 1.0, cut.subs)
    @test cut.joist_area > 0.2 * _shoelace(narrow)
    @test cut.total ≈ _shoelace(narrow) atol = 1e-9

    grown = _joist_share(wide, (1.0, 2.0, 9.0, 2.0))
    @test grown.joist_area > cut.joist_area
    @test sum(_shoelace, grown.subs) ≈ _shoelace(wide) atol = 1e-6
end

# Register A-24. A joist whose ends are outline vertices (always so in a meshed
# slab) used to leave the outline unsplit: each vertex was met by both edges there,
# so the joist met the boundary four times instead of twice, and the joist got no
# load. A point at a vertex now counts once.

const _HEX = NTuple{2, Float64}[(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (6.0, 4.0), (3.0, 4.0), (0.0, 4.0)]
const _RECT = NTuple{2, Float64}[(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]

_B(a, b, id = :b) = _split_beam(a..., b..., id)
_pieces(poly, beams...) = Asap._split_polygon_by_beams(poly, collect(beams))

"""Six edge beams of `_HEX` (node to node, in its winding) and the mid joist (3,0)→(3,4)."""
function _hex_frame()
    n = [Asap.Node([x, y, 0.0]u"m", :free) for (x, y) in _HEX]
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    edges = [Asap.Element(n[i], n[mod1(i + 1, 6)], sec, Symbol(:e, i)) for i in 1:6]
    mid = Asap.Element(n[2], n[5], sec, :mid)
    return n, edges, mid
end

_tribs(poly, beams, interior; kw...) =
    Asap._shell_to_tributary_loads_with_interior(poly, beams, interior, 1.0u"Pa"; kw...)
_of(tls, el) = only(filter(t -> t.element === el, tls))
_total(tls) = sum(_load_area, tls; init = 0.0)
"""Left and right width at `s` on `t`'s beam."""
_w(t, s) = (Asap._profile_limit(t.positions, t._widths_m, s, true),
            Asap._profile_limit(t.positions, t._widths_m, s, false))

@testset "A-24: joist ends on outline vertices split the panel" begin
    _, edges, mid = _hex_frame()
    @test length(_pieces(_HEX, mid)) == 2
    @test sort(_shoelace.(_pieces(_HEX, mid))) ≈ [12.0, 12.0] atol = 1e-12

    for kw in ((;), (; axis = [1.0, 0.0]))
        hex = _tribs(_HEX, [edges; mid], [mid]; kw...)
        rect = _tribs(_RECT, [edges; mid], [mid]; kw...)
        @test any(t -> t.element === mid, hex)
        # The 6-vertex outline gives the plain rectangle's loads, beam by beam.
        for el in [edges; mid]
            h, r = _of(hex, el), _of(rect, el)
            @test h.positions ≈ r.positions atol = 1e-12
            @test h._widths_m ≈ r._widths_m atol = 1e-12
        end
        # Σ over beams of ∫ width ds = panel area (pressure 1 Pa).
        @test _total(hex) ≈ 24.0 atol = 1e-9
    end

    # Through the shells, as AreaLoad builds it: the outline comes from a mesh
    # whose nodes include the joist ends.
    n, edges, mid = _hex_frame()
    m = [Asap.Node([1.5, 2.0, 0.0]u"m", :free), Asap.Node([4.5, 2.0, 0.0]u"m", :free)]
    tri(a, b, c) = Asap.ShellTri3((a, b, c), 0.2u"m", 30e9u"Pa", 0.2)
    shells = [tri(n[1], n[2], m[1]), tri(n[2], n[5], m[1]), tri(n[5], n[6], m[1]), tri(n[6], n[1], m[1]),
              tri(n[2], n[3], m[2]), tri(n[3], n[4], m[2]), tri(n[4], n[5], m[2]), tri(n[5], n[2], m[2])]
    tls = Asap._shell_to_tributary_loads(shells, [edges; mid], 1.0u"Pa"; interior_beams = [mid])
    @test _load_area(_of(tls, mid)) ≈ 7.5 atol = 1e-9
    @test _total(tls) ≈ 24.0 atol = 1e-9
end

# Closed form, 6 m × 4 m panel, mid joist at x = 3 m: two 3 × 4 m bays.
#  Two-way: equal-weight straight skeleton (get_tributary_polygons_isotropic).
#   In a 3 × 4 bay the bisectors leave the corners at 45°, so a 3 m edge takes a
#   triangle of depth 1.5 m (area 2.25 m²) and a 4 m edge a trapezoid of depth
#   1.5 m with a 1 m ridge (area (4 + 1)/2 · 1.5 = 3.75 m²). The joist takes a
#   trapezoid from each side: width 0 → 3 m over s ∈ [0, 0.375], 3 m to
#   s = 0.625, back to 0 at s = 1; ∫ = 7.5 m².
#  One-way along x (get_tributary_polygons_one_way): each 3 m strip runs between
#   two edges across x and goes half to each (equal weights), so every edge across
#   x takes a uniform 1.5 m per bay and edges along x take none. The joist takes
#   1.5 m from each side, uniform 3 m; ∫ = 12 m².
@testset "A-24: 6 × 4 m panel split by a mid joist, closed form" begin
    _, edges, mid = _hex_frame()
    w(t, s) = Asap._interpolate_depth(s, t.positions, t._widths_m)

    two = _tribs(_HEX, [edges; mid], [mid])
    j = _of(two, mid)
    for (s, ws) in ((0.0, 0.0), (0.1875, 1.5), (0.375, 3.0), (0.5, 3.0), (0.625, 3.0), (0.8125, 1.5), (1.0, 0.0))
        @test w(j, s) ≈ ws atol = 1e-12
    end
    @test _load_area(j) ≈ 7.5 atol = 1e-12
    for e in edges[[1, 2, 4, 5]]          # 3 m edges: triangle, peak 1.5 m at mid-length
        @test w(_of(two, e), 0.5) ≈ 1.5 atol = 1e-12
        @test _load_area(_of(two, e)) ≈ 2.25 atol = 1e-12
    end
    for e in edges[[3, 6]]                 # 4 m edges: trapezoid
        @test w(_of(two, e), 0.5) ≈ 1.5 atol = 1e-12
        @test _load_area(_of(two, e)) ≈ 3.75 atol = 1e-12
    end
    @test _total(two) ≈ 24.0 atol = 1e-12

    one = _tribs(_HEX, [edges; mid], [mid]; axis = [1.0, 0.0])
    @test _of(one, mid)._widths_m ≈ [3.0, 3.0] atol = 1e-12
    @test _load_area(_of(one, mid)) ≈ 12.0 atol = 1e-12
    for e in edges[[3, 6]]
        @test _of(one, e)._widths_m ≈ [1.5, 1.5] atol = 1e-12
    end
    for e in edges[[1, 2, 4, 5]]
        @test _load_area(_of(one, e)) ≈ 0.0 atol = 1e-12
    end
    @test _total(one) ≈ 24.0 atol = 1e-12
end

@testset "A-24: split edge cases" begin
    # One end on a vertex, the other mid-edge.
    p = _pieces(_HEX, _B((3.0, 0.0), (4.0, 4.0)))
    @test length(p) == 2
    @test sort(_shoelace.(p)) ≈ [10.0, 14.0] atol = 1e-12
    # The cut ends mid-way along edge beam e4; e4 carries both piece edges along
    # it (A-25).
    let (_, edges, _) = _hex_frame(), j = _B((3.0, 0.0), (4.0, 4.0), :vm)
        tls = _tribs(_HEX, [edges; j], [j])
        @test _total(tls) ≈ 24.0 atol = 1e-9
        @test _load_area(_of(tls, edges[4])) > 0
    end

    # A beam along the boundary does not split: one edge, two collinear edges, a
    # whole rectangle side (that one used to come back as a zero-area sliver).
    @test _pieces(_HEX, _B((0.0, 0.0), (3.0, 0.0))) == [_HEX]
    @test _pieces(_HEX, _B((0.0, 0.0), (6.0, 0.0))) == [_HEX]
    @test _pieces(_RECT, _B((0.0, 0.0), (6.0, 0.0))) == [_RECT]
    @test _pieces(_RECT, _B((6.0, 4.0), (6.0, 0.0))) == [_RECT]

    # A chord outside a concave outline does not split it; as an interior beam
    # it would carry nothing, so the split refuses it (A-27).
    ell = NTuple{2, Float64}[(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (3.0, 2.0), (3.0, 4.0), (0.0, 4.0)]
    @test Asap._split_polygon_by_line(ell, (6.0, 2.0), (3.0, 4.0)) == [ell]
    @test_throws ArgumentError _pieces(ell, _B((6.0, 2.0), (3.0, 4.0)))
    @test length(_pieces(ell, _B((3.0, 2.0), (3.0, 0.0)))) == 2

    # Two joists, vertex to vertex on a meshed outline (collinear vertices every 1 m).
    meshed = NTuple{2, Float64}[[(x, 0.0) for x in 0.0:1.0:5.0];
                                [(6.0, y) for y in 0.0:1.0:3.0];
                                [(x, 4.0) for x in 6.0:-1.0:1.0];
                                [(0.0, y) for y in 4.0:-1.0:1.0]]
    p = _pieces(meshed, _B((2.0, 0.0), (2.0, 4.0)), _B((4.0, 4.0), (4.0, 0.0)))
    @test length(p) == 3
    @test sort(_shoelace.(p)) ≈ [8.0, 8.0, 8.0] atol = 1e-12

    # Ends within the vertex tolerance (parametric `tol` on the edge) still land on
    # the vertex, at any scale.
    @test length(_pieces(_HEX, _B((3.0 + 1e-9, 0.0), (3.0, 4.0 - 1e-9)))) == 2
    for k in (1e-2, 1e3)
        hk = [(k * x, k * y) for (x, y) in _HEX]
        pk = _pieces(hk, _B((3k, 0.0), (3k, 4k)))
        @test length(pk) == 2
        @test sort(_shoelace.(pk)) ≈ [12k^2, 12k^2] rtol = 1e-12
    end

    # Load is conserved for each of these, with the edge beams of the outline.
    n, edges, mid = _hex_frame()
    for (beams, interior) in (([edges; mid], [mid]), (edges, Asap.FrameElement[]))
        @test _total(_tribs(_HEX, beams, interior)) ≈ 24.0 atol = 1e-9
    end
end

# Register A-27: joists that end inside the panel. Collinear elements meeting
# end to end form one joist line; a line ending on another interior beam (a
# T-junction) cuts the piece that beam bounds; a free end throws.

"""Rectangle 6 × 4 edge beams and interior beams from `(a, b, id)` sharing nodes by position."""
function _rect_frame(segs)
    pool = Dict{NTuple{2, Float64}, Asap.Node}()
    node(p) = get!(() -> Asap.Node([p[1], p[2], 0.0]u"m", :free), pool, p)
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    edges = [Asap.Element(node(_RECT[i]), node(_RECT[mod1(i + 1, 4)]), sec, Symbol(:e, i)) for i in 1:4]
    inner = [Asap.Element(node(a), node(b), sec, id) for (a, b, id) in segs]
    return edges, inner
end

@testset "A-27: grillage of joists split at their crossing node" begin
    # Each joist is two elements meeting at (3, 2). Four 3 × 2 bays; by the
    # straight-skeleton rule a 2 m side takes a triangle of depth 1 (1 m²), a
    # 3 m side a trapezoid of depth 1 with a 1 m ridge (2 m²). Each vertical
    # element is a 2 m side of two bays: 2 m², width 0 → 2 m at its mid-length
    # → 0. Each horizontal element is a 3 m side of two bays: 4 m², width 0 →
    # 2 m over s ∈ [1/3, 2/3] → 0.
    edges, inner = _rect_frame([((3.0, 0.0), (3.0, 2.0), :v1), ((3.0, 2.0), (3.0, 4.0), :v2),
                                ((0.0, 2.0), (3.0, 2.0), :h1), ((3.0, 2.0), (6.0, 2.0), :h2)])
    @test length(_pieces(_RECT, inner...)) == 4
    tls = _tribs(_RECT, [edges; inner], inner)
    @test [_load_area(_of(tls, b)) for b in inner] ≈ [2, 2, 4, 4] atol = 1e-12
    @test [_load_area(_of(tls, e)) for e in edges] ≈ [4, 2, 4, 2] atol = 1e-12
    @test all(isapprox.(_w(_of(tls, inner[1]), 0.5), 2.0; atol = 1e-12))
    for s in (1 / 3, 0.5, 2 / 3)
        @test all(isapprox.(_w(_of(tls, inner[3]), s), 2.0; atol = 1e-12))
    end
    @test _total(tls) ≈ 24.0 atol = 1e-9
    @test _total(_tribs(_RECT, [edges; inner], inner; axis = [1.0, 0.0])) ≈ 24.0 atol = 1e-9
end

@testset "A-27: a T-junction cuts up to the beam it ends on, in either order" begin
    # Main joist x = 3 full depth; a joist from the left edge ends on it at (3, 2).
    # The T joist is a 3 m side of two 3 × 2 bays: 2 + 2 = 4 m². The main joist
    # takes the 4 m long side of the right 3 × 4 bay (3.75 m²) and the 2 m short
    # sides of the two left bays (1 + 1).
    edges, (jv, jt) = _rect_frame([((3.0, 0.0), (3.0, 4.0), :jv), ((0.0, 2.0), (3.0, 2.0), :jt)])
    for kw in ((;), (; axis = [1.0, 0.0]))
        a = _tribs(_RECT, [edges; jv; jt], [jv, jt]; kw...)
        b = _tribs(_RECT, [edges; jv; jt], [jt, jv]; kw...)
        @test length(_pieces(_RECT, jv, jt)) == 3 && length(_pieces(_RECT, jt, jv)) == 3
        for el in [edges; jv; jt]
            @test _load_area(_of(a, el)) ≈ _load_area(_of(b, el)) atol = 1e-12
            for s in 0.0:0.125:1.0
                @test all(isapprox.(_w(_of(a, el), s), _w(_of(b, el), s); atol = 1e-12))
            end
        end
        @test _total(a) ≈ 24.0 atol = 1e-9
    end
    two = _tribs(_RECT, [edges; jv; jt], [jt, jv])
    @test _load_area(_of(two, jt)) ≈ 4.0 atol = 1e-12
    @test _load_area(_of(two, jv)) ≈ 5.75 atol = 1e-12
end

@testset "A-27: a joist with a free end throws" begin
    # Ends at (2, 2), touching neither the outline nor another beam.
    edges, (jf,) = _rect_frame([((0.0, 2.0), (2.0, 2.0), :free)])
    @test_throws ArgumentError _tribs(_RECT, [edges; jf], [jf])
    # One element of a joist alone: its end (3, 2) is free.
    edges, (lo,) = _rect_frame([((3.0, 0.0), (3.0, 2.0), :lo)])
    @test_throws ArgumentError _pieces(_RECT, lo)
    # Both ends free.
    edges, (mid,) = _rect_frame([((1.0, 1.0), (5.0, 1.0), :mid)])
    @test_throws ArgumentError _pieces(_RECT, mid)
    # Two joists meeting at a corner inside the panel (an L): neither end is free,
    # but neither line cuts the panel, so the joists would carry nothing.
    edges, inner = _rect_frame([((3.0, 0.0), (3.0, 2.0), :l1), ((3.0, 2.0), (6.0, 2.0), :l2)])
    @test_throws ArgumentError _pieces(_RECT, inner...)
end

@testset "A-24: splits that work conserve the load" begin
    # Mid-edge to mid-edge on the plain rectangle, vertex to vertex on the 6-vertex
    # outline (the closed form above), two- and one-way.
    _, edges, mid = _hex_frame()
    for kw in ((;), (; axis = [1.0, 0.0]))
        @test _total(_tribs(_RECT, [edges; mid], [mid]; kw...)) ≈ 24.0 atol = 1e-9
        @test _total(_tribs(_HEX, [edges; mid], [mid]; kw...)) ≈ 24.0 atol = 1e-9
    end
    # Meshed outline, collinear vertices every 1 m, one edge beam per mesh edge,
    # two joists from vertex to vertex.
    meshed = NTuple{2, Float64}[[(x, 0.0) for x in 0.0:1.0:5.0]; [(6.0, y) for y in 0.0:1.0:3.0];
                                [(x, 4.0) for x in 6.0:-1.0:1.0]; [(0.0, y) for y in 4.0:-1.0:1.0]]
    n = [Asap.Node([x, y, 0.0]u"m", :free) for (x, y) in meshed]
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    m = length(meshed)
    medges = [Asap.Element(n[i], n[mod1(i + 1, m)], sec, Symbol(:e, i)) for i in 1:m]
    at(x, y) = n[findfirst(==((x, y)), meshed)]
    j1 = Asap.Element(at(2.0, 0.0), at(2.0, 4.0), sec, :j1)
    j2 = Asap.Element(at(4.0, 4.0), at(4.0, 0.0), sec, :j2)
    for kw in ((;), (; axis = [1.0, 0.0]))
        tls = _tribs(meshed, [medges; j1; j2], [j1, j2]; kw...)
        @test _total(tls) ≈ 24.0 atol = 1e-9
        @test _load_area(_of(tls, j1)) > 0 && _load_area(_of(tls, j2)) > 0
    end
end

# A point near a vertex is that vertex whichever edge finds it. The tolerance used
# to be a fraction of each edge's length, so the 5 m and 1 m edges at (5,0) snapped
# at different distances and a joist 2–4 µm off the vertex met the boundary three
# times and did not split the panel.
@testset "A-24: near-vertex hits snap by distance" begin
    poly = NTuple{2, Float64}[(0.0, 0.0), (5.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
    for d in (0.0, 1e-7, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6, 1e-5, 1e-3)
        p = _pieces(poly, _B((5.0 + d, 0.0), (5.0 + d, 4.0)))
        @test length(p) == 2
        @test sum(_shoelace, p) ≈ 24.0 atol = 1e-9
    end
end

# Register A-25: each piece edge's load goes to the beams that lie along it, a
# beam may cover several collinear piece edges, and an edge may be shared by
# several beams end to end. A-26: each beam takes its part in its own direction.

"""Load centroid along `t`'s beam, mapped by `f(s)` (exact for linear w and f)."""
function _centroid(t, f)
    s, w = t.positions, t._widths_m
    num, den = 0.0, 0.0
    for i in 1:(length(s) - 1)
        h = s[i + 1] - s[i]
        h == 0 && continue
        x1, x2 = f(s[i]), f(s[i + 1])
        den += h * (w[i] + w[i + 1]) / 2
        num += h * (w[i] * (2x1 + x2) + w[i + 1] * (x1 + 2x2)) / 6
    end
    return num / den
end

@testset "A-25: cuts that end along a beam carry their load" begin
    _, edges, _ = _hex_frame()
    # A joist element longer than the panel, (3,-2)→(3,6), 8 m. The cut is
    # (3,0)→(3,4), y = 8s - 2. Each 3 × 4 bay gives it the straight-skeleton
    # trapezoid of depth 1.5 m (get_tributary_polygons_isotropic): width 0 at
    # y = 0, 3 m from y = 1.5 to 2.5, 0 at y = 4; nothing past the panel.
    long = _B((3.0, -2.0), (3.0, 6.0), :long)
    tls = _tribs(_HEX, [edges; long], [long])
    j = _of(tls, long)
    for (s, ws) in ((0.0, 0.0), (0.125, 0.0), (0.25, 0.0), (0.4375, 3.0), (0.5, 3.0),
                    (0.5625, 3.0), (0.75, 0.0), (0.9, 0.0), (1.0, 0.0))
        @test all(isapprox.(_w(j, s), ws; atol = 1e-12))
    end
    @test _load_area(j) ≈ 7.5 atol = 1e-12
    @test _total(tls) ≈ 24.0 atol = 1e-9

    # Two single-element joists crossing between nodes: four 3 × 2 bays. In a
    # 3 × 2 bay a 2 m side takes a triangle of depth 1 (1 m²) and a 3 m side a
    # trapezoid of depth 1 with a 1 m ridge (2 m²). The 4 m joist is two 2 m
    # sides from each side: 4 × 1 = 4 m², peaks of 2 m at y = 1 and 3. The 6 m
    # joist is two 3 m sides from each side: 4 × 2 = 8 m².
    oct = NTuple{2, Float64}[(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (6.0, 2.0),
                             (6.0, 4.0), (3.0, 4.0), (0.0, 4.0), (0.0, 2.0)]
    n = [Asap.Node([x, y, 0.0]u"m", :free) for (x, y) in oct]
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    oedges = [Asap.Element(n[i], n[mod1(i + 1, 8)], sec, Symbol(:e, i)) for i in 1:8]
    jv, jh = Asap.Element(n[2], n[6], sec, :jv), Asap.Element(n[8], n[4], sec, :jh)
    tls = _tribs(oct, [oedges; jv; jh], [jv, jh])
    @test _load_area(_of(tls, jv)) ≈ 4.0 atol = 1e-12
    @test _load_area(_of(tls, jh)) ≈ 8.0 atol = 1e-12
    for (s, ws) in ((0.0, 0.0), (0.25, 2.0), (0.75, 2.0), (1.0, 0.0))
        @test all(isapprox.(_w(_of(tls, jv), s), ws; atol = 1e-12))
    end
    @test all(isapprox.(_w(_of(tls, jv), 0.5), 0.0; atol = 1e-12))
    @test [_load_area(_of(tls, e)) for e in oedges] ≈ [2, 2, 1, 1, 2, 2, 1, 1] atol = 1e-12
    @test _total(tls) ≈ 24.0 atol = 1e-9

    # Vertex to mid-edge: edge beam e4 (6,4)→(3,4) is cut at (4,4) and carries both parts.
    vm = _B((3.0, 0.0), (4.0, 4.0), :vm)
    tls = _tribs(_HEX, [edges; vm], [vm])
    @test _total(tls) ≈ 24.0 atol = 1e-9
end

@testset "A-25: edge beams in several elements share the edge" begin
    # Rectangle 6 × 4, bottom side in two elements split at x = 3, no joist. The
    # bottom trapezoid (depth 2, ridge 2: 8 m²) is width 0 at x = 0, 2 m from
    # x = 2 to 4, 0 at x = 6; each element takes half, 4 m².
    n = [Asap.Node([x, y, 0.0]u"m", :free) for (x, y) in _RECT]
    m3 = Asap.Node([3.0, 0.0, 0.0]u"m", :free)
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    b1, b2 = Asap.Element(n[1], m3, sec, :b1), Asap.Element(m3, n[2], sec, :b2)
    rest = [Asap.Element(n[i], n[mod1(i + 1, 4)], sec, Symbol(:e, i)) for i in 2:4]
    tls = _tribs(_RECT, [b1; b2; rest], Asap.FrameElement[])
    @test _load_area(_of(tls, b1)) ≈ 4.0 atol = 1e-12
    @test _load_area(_of(tls, b2)) ≈ 4.0 atol = 1e-12
    @test all(isapprox.(_w(_of(tls, b1), 2 / 3), 2.0; atol = 1e-12))
    @test _total(tls) ≈ 24.0 atol = 1e-9

    # Meshed outline (collinear vertices every 1 m), each side one element, two
    # joists from vertex to vertex.
    meshed = NTuple{2, Float64}[[(x, 0.0) for x in 0.0:1.0:5.0]; [(6.0, y) for y in 0.0:1.0:3.0];
                                [(x, 4.0) for x in 6.0:-1.0:1.0]; [(0.0, y) for y in 4.0:-1.0:1.0]]
    j1, j2 = _B((2.0, 0.0), (2.0, 4.0), :j1), _B((4.0, 4.0), (4.0, 0.0), :j2)
    sides = [_B((0.0, 0.0), (6.0, 0.0), :s1), _B((6.0, 0.0), (6.0, 4.0), :s2),
             _B((6.0, 4.0), (0.0, 4.0), :s3), _B((0.0, 4.0), (0.0, 0.0), :s4)]
    for kw in ((;), (; axis = [1.0, 0.0]))
        tls = _tribs(meshed, [sides; j1; j2], [j1, j2]; kw...)
        @test _total(tls) ≈ 24.0 atol = 1e-9
    end
    # One-way along x: three 2 m strips, each half to its ends: 4 m² per side
    # strip edge, 8 m² per joist.
    tls = _tribs(meshed, [sides; j1; j2], [j1, j2]; axis = [1.0, 0.0])
    @test [_load_area(_of(tls, b)) for b in [sides; j1; j2]] ≈ [0, 4, 0, 4, 8, 8] atol = 1e-9
end

@testset "A-25: legacy-shaped 8 × 6 bay with a subdivided outline" begin
    # As the synthesizer builds it: the diaphragm mesh puts vertices every 1 m on
    # the outline; girders are 2 m elements between joist landings on the long
    # sides and one element on each short side; joists at x = 2, 4, 6.
    outline = NTuple{2, Float64}[[(x, 0.0) for x in 0.0:1.0:7.0]; [(8.0, y) for y in 0.0:1.0:5.0];
                                 [(x, 6.0) for x in 8.0:-1.0:1.0]; [(0.0, y) for y in 6.0:-1.0:1.0]]
    girders = [[_B((x, 0.0), (x + 2, 0.0), Symbol(:gb, x)) for x in 0.0:2.0:6.0];
               [_B((x + 2, 6.0), (x, 6.0), Symbol(:gt, x)) for x in 0.0:2.0:6.0];
               _B((8.0, 0.0), (8.0, 6.0), :gr); _B((0.0, 6.0), (0.0, 0.0), :gl)]
    joists = [_B((x, 0.0), (x, 6.0), Symbol(:j, x)) for x in (6.0, 4.0, 2.0)]
    # One-way along x: 2 m strips, half to each end: 6 m² on each short girder,
    # 12 m² on each joist, nothing on the girders along x.
    tls = _tribs(outline, [girders; joists], joists; axis = [1.0, 0.0])
    @test _load_area(_of(tls, girders[end - 1])) ≈ 6.0 atol = 1e-9
    @test _load_area(_of(tls, girders[end])) ≈ 6.0 atol = 1e-9
    @test all(j -> isapprox(_load_area(_of(tls, j)), 12.0; atol = 1e-9), joists)
    @test all(g -> isapprox(_load_area(_of(tls, g)), 0.0; atol = 1e-9), girders[1:8])
    @test _total(tls) ≈ 48.0 atol = 1e-9
    @test _total(_tribs(outline, [girders; joists], joists)) ≈ 48.0 atol = 1e-9
end

@testset "A-26: a reversed beam takes its profile in its own direction" begin
    # Trapezoid: the bottom profile is not symmetric. Forward and reversed beams
    # put the load centroid at the same place.
    trap = NTuple{2, Float64}[(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 6.0)]
    others = [_B(trap[i], trap[mod1(i + 1, 4)], Symbol(:e, i)) for i in 2:4]
    fwd, rev = _B((0.0, 0.0), (6.0, 0.0), :f), _B((6.0, 0.0), (0.0, 0.0), :r)
    cf = _centroid(_of(_tribs(trap, [fwd; others], Asap.FrameElement[]), fwd), s -> 6s)
    cr = _centroid(_of(_tribs(trap, [rev; others], Asap.FrameElement[]), rev), s -> 6 - 6s)
    @test cf ≈ cr atol = 1e-12
    @test !isapprox(cf, 3.0; atol = 1e-3)              # the profile is asymmetric

    # Joist panel: the joist's load centroid in y, forward and reversed, against
    # the two pieces' own tributaries taken in each piece edge's direction.
    pan = NTuple{2, Float64}[(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (6.0, 3.0), (3.0, 4.5), (0.0, 6.0)]
    num, den = 0.0, 0.0
    for piece in (pan[[1, 2, 5, 6]], pan[[2, 3, 4, 5]])
        for t in Asap.get_tributary_polygons([Asap.Point(p[1] * u"m", p[2] * u"m") for p in piece])
            P, Q = piece[t.local_edge_idx], piece[mod1(t.local_edge_idx + 1, 4)]
            (P[1] == 3.0 && Q[1] == 3.0) || continue
            s, w = t.profile_s, t.profile_w
            for k in 1:(length(s) - 1)
                h = s[k + 1] - s[k]
                y1, y2 = P[2] + s[k] * (Q[2] - P[2]), P[2] + s[k + 1] * (Q[2] - P[2])
                den += h * (w[k] + w[k + 1]) / 2
                num += h * (w[k] * (2y1 + y2) + w[k + 1] * (y1 + 2y2)) / 6
            end
        end
    end
    ref = num / den
    es = [_B(pan[i], pan[mod1(i + 1, 6)], Symbol(:e, i)) for i in 1:6]
    for (j, f) in ((_B((3.0, 0.0), (3.0, 4.5), :jf), s -> 4.5s), (_B((3.0, 4.5), (3.0, 0.0), :jr), s -> 4.5 - 4.5s))
        tls = _tribs(pan, [es; j], [j])
        @test _centroid(_of(tls, j), f) ≈ ref atol = 1e-12
        @test _total(tls) ≈ 27.0 atol = 1e-9
    end
    @test ref ≈ 2.2460 atol = 1e-4
end

@testset "A-25: an edge with no beam under part of it throws" begin
    # Bottom side covered only from x = 0 to 3.
    part = [_B((0.0, 0.0), (3.0, 0.0), :half); [_B(_RECT[i], _RECT[mod1(i + 1, 4)], Symbol(:e, i)) for i in 2:4]]
    @test_throws ArgumentError _tribs(_RECT, part, Asap.FrameElement[])
    # Two beams over the same edge would count its load twice.
    both = [_B(_RECT[i], _RECT[mod1(i + 1, 4)], Symbol(:e, i)) for i in 1:4]
    @test_throws ArgumentError _tribs(_RECT, [both; _B((6.0, 0.0), (0.0, 0.0), :dup)], Asap.FrameElement[])
end
