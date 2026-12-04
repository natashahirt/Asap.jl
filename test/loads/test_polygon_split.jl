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
    tls = Asap._shell_to_tributary_loads_with_interior(
        corners, [joist], [joist], 1.0u"Pa";
        axis = [0.0, 1.0], direction = (0.0, 0.0, -1.0), tol = 1e-4)
    joist_area = sum(_load_area, tls; init = 0.0)
    return (subs = subs, joist_area = joist_area)
end

@testset "a joist cuts a trapezoid into two simple pieces" begin
    narrow = NTuple{2, Float64}[(0.0, 0.0), (8.0, 0.0), (6.0, 4.0), (2.0, 4.0)]
    wide = NTuple{2, Float64}[(0.0, 0.0), (12.0, 0.0), (6.0, 4.0), (2.0, 4.0)]
    cut = _joist_share(narrow, (1.0, 2.0, 7.0, 2.0))
    @test length(cut.subs) == 2
    @test sum(_shoelace, cut.subs) ≈ _shoelace(narrow) atol = 1e-6
    @test all(s -> _shoelace(s) > 1.0, cut.subs)
    @test cut.joist_area > 0.2 * _shoelace(narrow)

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
    # The cut ends mid-way along edge beam e4, which then matches no piece edge:
    # its load would be lost, so the conversion refuses (A-25 open).
    let (_, edges, _) = _hex_frame(), j = _B((3.0, 0.0), (4.0, 4.0), :vm)
        @test_throws ArgumentError _tribs(_HEX, [edges; j], [j])
    end

    # A beam along the boundary does not split: one edge, two collinear edges, a
    # whole rectangle side (that one used to come back as a zero-area sliver).
    @test _pieces(_HEX, _B((0.0, 0.0), (3.0, 0.0))) == [_HEX]
    @test _pieces(_HEX, _B((0.0, 0.0), (6.0, 0.0))) == [_HEX]
    @test _pieces(_RECT, _B((0.0, 0.0), (6.0, 0.0))) == [_RECT]
    @test _pieces(_RECT, _B((6.0, 4.0), (6.0, 0.0))) == [_RECT]

    # A chord outside a concave outline does not split it.
    ell = NTuple{2, Float64}[(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (3.0, 2.0), (3.0, 4.0), (0.0, 4.0)]
    @test _pieces(ell, _B((6.0, 2.0), (3.0, 4.0))) == [ell]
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

# Joists that stop inside the panel do not split it: two joist elements meeting at
# an interior node, or a joist that ends short of the far edge. What such a joist
# should carry is open (A-24 report); the whole load stays on the edge beams.
@testset "A-24: joists ending inside the panel leave it whole" begin
    n = [Asap.Node([x, y, 0.0]u"m", :free) for (x, y) in _RECT]
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    edges = [Asap.Element(n[i], n[mod1(i + 1, 4)], sec, Symbol(:e, i)) for i in 1:4]
    c = Asap.Node([3.0, 2.0, 0.0]u"m", :free)
    b = Asap.Node([3.0, 0.0, 0.0]u"m", :free)
    t = Asap.Node([3.0, 4.0, 0.0]u"m", :free)
    lo, hi = Asap.Element(b, c, sec, :lo), Asap.Element(c, t, sec, :hi)
    for joists in ([lo, hi], [lo])
        @test _pieces(_RECT, joists...) == [_RECT]
        @test _total(_tribs(_RECT, [edges; joists], joists)) ≈ 24.0 atol = 1e-9
    end
end

# Splits whose pieces have an edge no beam matches end to end would lose that
# edge's load. Until register A-25 carries such edges, the conversion throws.
@testset "A-24: splits that would lose load throw" begin
    _, edges, _ = _hex_frame()
    # A joist element longer than the panel: the cut (3,0)→(3,4) matches no beam.
    long = _B((3.0, -2.0), (3.0, 6.0), :long)
    @test length(_pieces(_HEX, long)) == 2
    @test_throws ArgumentError _tribs(_HEX, [edges; long], [long])

    # Two single-element joists crossing between nodes on an 8-vertex outline.
    oct = NTuple{2, Float64}[(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (6.0, 2.0),
                             (6.0, 4.0), (3.0, 4.0), (0.0, 4.0), (0.0, 2.0)]
    n = [Asap.Node([x, y, 0.0]u"m", :free) for (x, y) in oct]
    sec = Asap.Section(0.005u"m^2", 200e9u"Pa", 77e9u"Pa",
                       1e-4u"m^4", 5e-5u"m^4", 1e-5u"m^4", 7850.0u"kg/m^3")
    oedges = [Asap.Element(n[i], n[mod1(i + 1, 8)], sec, Symbol(:e, i)) for i in 1:8]
    jv, jh = Asap.Element(n[2], n[6], sec, :jv), Asap.Element(n[8], n[4], sec, :jh)
    @test length(_pieces(oct, jv, jh)) == 4
    @test_throws ArgumentError _tribs(oct, [oedges; jv; jh], [jv, jh])
    # Each joist alone splits cleanly and conserves the load.
    for j in (jv, jh)
        @test _total(_tribs(oct, [oedges; j], [j])) ≈ 24.0 atol = 1e-9
    end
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
