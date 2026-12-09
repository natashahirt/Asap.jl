# Two-way straight skeleton with 180° vertices (a vertex in the middle of a
# straight side, e.g. where a joist lands on a beam; register A-53(iv)).
# The vertex moves along the side's inward normal, so each sub-edge's face is
# its side's face cut by the perpendicular through the vertex. One face per
# edge. Hand values below come from that cut of the plain skeleton.

using Test
using Asap
using Random

_len2(a, b) = hypot(b[1] - a[1], b[2] - a[2])

"""Absolute face polygon of result `t`: outer edge `i ≤ m`, else ring edge `i - m`."""
function _face(t, outer, ring_edges)
    m = length(outer)
    i = t.local_edge_idx
    a, b = i <= m ? (outer[i], outer[mod1(i + 1, m)]) : ring_edges[i - m]
    return Asap.vertices(t, a, b)
end

_loop_edges(loop) = [(loop[j], loop[mod1(j + 1, length(loop))]) for j in eachindex(loop)]

"""
Check one partition: face count = edge count, every face a simple closed
polygon whose area is the reported one, areas summing to the floor, and the
hand values `want` (edge index => m²).
"""
function _check_partition(outer, want; ring = nothing)
    holes = ring === nothing ? nothing : [ring]
    tribs = ring === nothing ? get_tributary_polygons_isotropic(outer) :
        get_tributary_polygons_isotropic(outer; holes = holes, hole_supports = [true])
    ring_edges = ring === nothing ? NTuple{2, NTuple{2, Float64}}[] : _loop_edges(ring)
    n_edges = length(outer) + length(ring_edges)
    @test length(tribs) == n_edges
    @test sort([t.local_edge_idx for t in tribs]) == collect(1:n_edges)
    floor = abs(Asap._polygon_area(outer)) - (ring === nothing ? 0.0 : abs(Asap._polygon_area(ring)))
    @test isapprox(sum(t.area for t in tribs), floor; rtol = 1e-12)
    for t in tribs
        f = _face(t, outer, ring_edges)
        # Closed and simple: `_check_polygon` throws on a crossing or a fold.
        @test Asap._check_polygon(f, "face $(t.local_edge_idx)") isa Vector
        @test abs(Asap._polygon_area(f)) ≈ t.area atol = 1e-9
    end
    a = Dict(t.local_edge_idx => t.area for t in tribs)
    for (i, w) in want
        @test a[i] ≈ w atol = 1e-9
    end
    return a
end

"""
Face areas from the wavefront with every vertex kept (no collinear merge):
a 180° vertex moves along the side's inward normal (its bisector). Outer
edges `1:m`, then ring edges. Used to check that the merged face cut on the
perpendicular is exact.
"""
function _kept_vertex_areas(outer; ring = nothing)
    dcel = Asap.DCEL()
    reg = Asap.VertexRegistry(dcel; tol = 1e-9)
    m = length(outer)
    vs = [Asap.get_or_create_vertex!(reg, p) for p in outer]
    for i in 1:m
        Asap.create_halfedge_pair!(dcel, vs[i], vs[mod1(i + 1, m)], i, 0)
    end
    if ring === nothing
        Asap._propagate_isotropic!(dcel, reg, copy(outer), collect(1:m))
    else
        hp, he = Asap._cw_hole_front(ring, m)
        Asap._add_hole_boundary!(dcel, reg, hp, he)
        Asap._propagate_with_holes!(dcel, reg, copy(outer), collect(1:m), [(hp, he)])
    end
    Asap._check_face_chains(dcel)
    n = m + (ring === nothing ? 0 : length(ring))
    return [abs(Asap._polygon_area(Asap.extract_face_polygon_by_edges(dcel, i))) for i in 1:n]
end

@testset "Two-way skeleton: 180° vertices (A-53(iv))" begin
    # 8 × 6 m rectangle. Its skeleton is the hip roof: hips at 45° from the
    # corners to the ridge y = 3, x ∈ [3, 5]. Long-side faces are trapezoids
    # (0,0),(8,0),(5,3),(3,3), area (8 + 2)/2 · 3 = 15; short-side faces are
    # triangles (8,0),(8,6),(5,3), area 6 · 3/2 = 9. Bottom face height at x
    # is min(x, 3, 8 - x).
    @testset "one vertex on the long side, perpendicular meets a hip" begin
        # x = 2 < 3: left piece under the hip y = x, ∫₀² x dx = 2; right 15 - 2 = 13.
        xy = [(0.0, 0.0), (2.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)]
        a = _check_partition(xy, Dict(1 => 2.0, 2 => 13.0, 3 => 9.0, 4 => 15.0, 5 => 9.0))
        # Exactness: the wavefront with the vertex kept gives the same faces.
        kept = _kept_vertex_areas(xy)
        for i in eachindex(kept)
            @test kept[i] ≈ a[i] atol = 1e-9
        end
    end

    @testset "one vertex on the long side, perpendicular meets the ridge" begin
        # x = 3.5 ∈ (3, 5): left = ∫₀³ x dx + 0.5 · 3 = 4.5 + 1.5 = 6; right 15 - 6 = 9.
        xy = [(0.0, 0.0), (3.5, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)]
        _check_partition(xy, Dict(1 => 6.0, 2 => 9.0, 3 => 9.0, 4 => 15.0, 5 => 9.0))
    end

    @testset "one vertex at s = 3 m, where hip meets ridge" begin
        # Left = ∫₀³ x dx = 4.5; right 15 - 4.5 = 10.5.
        xy = [(0.0, 0.0), (3.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)]
        _check_partition(xy, Dict(1 => 4.5, 2 => 10.5, 3 => 9.0, 4 => 15.0, 5 => 9.0))
    end

    @testset "two consecutive vertices on one side" begin
        # x = 2 and 5: [0, 2] ∫ x dx = 2; [2, 5] ∫₂³ x dx + 2 · 3 = 2.5 + 6 = 8.5;
        # [5, 8] ∫ (8 - x) dx = 4.5. Sum 15.
        xy = [(0.0, 0.0), (2.0, 0.0), (5.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)]
        _check_partition(xy, Dict(1 => 2.0, 2 => 8.5, 3 => 4.5, 4 => 9.0, 5 => 15.0, 6 => 9.0))
    end

    @testset "one vertex on each of two adjacent sides, chain wraps past vertex 1" begin
        # Loop starts at (2, 0), so the bottom chain is edge 6 (0,0)→(2,0) then
        # edge 1. Bottom: [0, 2] = 2 (hip), [2, 8] = 13. Right side x = 8,
        # vertex at y = 4: the perpendicular y = 4 meets the hip from (8, 6)
        # to (5, 3), x = y + 2, at (6, 4). Upper piece triangle
        # (8,4),(8,6),(6,4) = 2 · 2/2 = 2; lower 9 - 2 = 7.
        xy = [(2.0, 0.0), (8.0, 0.0), (8.0, 4.0), (8.0, 6.0), (0.0, 6.0), (0.0, 0.0)]
        _check_partition(xy, Dict(6 => 2.0, 1 => 13.0, 2 => 7.0, 3 => 2.0, 4 => 15.0, 5 => 9.0))
    end

    @testset "L floor: chain ending at a re-entrant corner keeps the fold-back" begin
        # Edge (4,2)→(2,2) ends at the re-entrant corner (2,2); its face is the
        # parallelogram (4,2),(2,2),(1,1),(3,1), area 2, reaching past x = 2.
        # Vertex at (3,2): right piece triangle (4,2),(3,2),(3,1) = 0.5; left
        # piece, fold-back included, 2 - 0.5 = 1.5. On 0ff2110 the end cut
        # dropped the part past x = 2 and the balance check threw.
        xy = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (3.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)]
        _check_partition(xy, Dict(3 => 0.5, 4 => 1.5))
    end

    # Beam ring: 10 × 10 m bay, 4 m ring at its centre (3..7). Gap 3 m, so all
    # fronts meet on the midline square 1.5..8.5. Outer faces (10 + 7)/2 · 1.5
    # = 12.75; ring faces are trapezoids between the ring side (4 m) and the
    # midline (7 m): (4 + 7)/2 · 1.5 = 8.25. The ring's right face is
    # (7,3),(7,7),(8.5,8.5),(8.5,1.5): at x ∈ [7, 8.5] it spans
    # y ∈ [10 - x, x]. The perpendicular from a ring vertex runs to the midline.
    sq = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    outer4 = Dict(i => 12.75 for i in 1:4)

    @testset "ring: one vertex on a side" begin
        # Right side, vertex (7, 4). Lower piece (7,3),(7,4),(8.5,4),(8.5,1.5):
        # heights 1 at x = 7 and 2.5 at x = 8.5, (1 + 2.5)/2 · 1.5 = 2.625;
        # upper (3 + 4.5)/2 · 1.5 = 5.625. Ring edges are 5..9.
        ring = [(3.0, 3.0), (7.0, 3.0), (7.0, 4.0), (7.0, 7.0), (3.0, 7.0)]
        _check_partition(sq, merge(outer4, Dict(5 => 8.25, 6 => 2.625, 7 => 5.625,
                                                 8 => 8.25, 9 => 8.25)); ring = ring)
        # The same ring given clockwise: results follow the given edges.
        cw = reverse(ring)   # edges (3,7)→(7,7), (7,7)→(7,4), (7,4)→(7,3), ...
        _check_partition(sq, merge(outer4, Dict(5 => 8.25, 6 => 5.625, 7 => 2.625,
                                                 8 => 8.25, 9 => 8.25)); ring = cw)
    end

    @testset "ring: two consecutive vertices on a side" begin
        # Right side, vertices (7, 4) and (7, 6): 2.625, the 2 × 1.5 rectangle
        # y ∈ [4, 6] = 3, and 2.625 by symmetry. Sum 8.25.
        ring = [(3.0, 3.0), (7.0, 3.0), (7.0, 4.0), (7.0, 6.0), (7.0, 7.0), (3.0, 7.0)]
        _check_partition(sq, merge(outer4, Dict(5 => 8.25, 6 => 2.625, 7 => 3.0, 8 => 2.625,
                                                 9 => 8.25, 10 => 8.25)); ring = ring)
    end

    @testset "ring: one vertex on each of two adjacent sides" begin
        # Bottom side, vertex (5, 3): halves of 8.25 by symmetry, 4.125 each.
        # Right side, vertex (7, 4): 2.625 and 5.625 as above.
        ring = [(3.0, 3.0), (5.0, 3.0), (7.0, 3.0), (7.0, 4.0), (7.0, 7.0), (3.0, 7.0)]
        _check_partition(sq, merge(outer4, Dict(5 => 4.125, 6 => 4.125, 7 => 2.625,
                                                 8 => 5.625, 9 => 8.25, 10 => 8.25)); ring = ring)
    end

    @testset "ring and bay both split by 1 m joists" begin
        # Joists at y = 1..9 land on both bay sides and at y = 4, 5, 6 on both
        # ring sides (the A-53(iv) layout). Bay right side, x = 10: at y the
        # face reaches depth min(y, 1.5, 10 - y), so [0, 1] → ∫ y dy = 0.5,
        # [1, 2] → ∫₁^1.5 y dy + 0.5 · 1.5 = 0.625 + 0.75 = 1.375, [k, k + 1]
        # for k = 2..7 → 1.5, then 1.375 and 0.5. Ring right side: 2.625,
        # 1.5, 1.5, 2.625 (heights at x ∈ [7, 8.5] as above).
        bay = vcat([(0.0, 0.0), (10.0, 0.0)], [(10.0, y) for y in 1.0:9.0],
                   [(10.0, 10.0), (0.0, 10.0)], [(0.0, y) for y in 9.0:-1.0:1.0])
        ring = vcat([(3.0, 3.0), (7.0, 3.0)], [(7.0, y) for y in 4.0:6.0],
                    [(7.0, 7.0), (3.0, 7.0)], [(3.0, y) for y in 6.0:-1.0:4.0])
        side = [0.5, 1.375, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.375, 0.5]
        rside = [2.625, 1.5, 1.5, 2.625]
        m = length(bay)   # 22: edge 1 bottom, 2..11 right, 12 top, 13..22 left
        want = Dict(1 => 12.75, 12 => 12.75)
        for k in 1:10
            want[1 + k] = side[k]
            want[12 + k] = side[k]
        end
        # Ring edges m + 1 bottom, m + 2..m + 5 right, m + 6 top, m + 7..m + 10 left.
        want[m + 1] = 8.25
        want[m + 6] = 8.25
        for k in 1:4
            want[m + 1 + k] = rside[k]
            want[m + 6 + k] = rside[k]
        end
        _check_partition(bay, want; ring = ring)
    end

    @testset "ring: perpendicular cut meets a hip (L-shaped ring)" begin
        # Bay 10 × 10, ring L (3,3),(7,3),(7,5),(5,5),(5,7),(3,7), area 12; floor 88.
        # At the ring's inner corner (5,5) the slab angle is 90°, so the hip
        # from (5,5) runs along (1,1). Ring corner (7,5) (slab angle 270°)
        # also moves along (1,1). Edge (7,5)→(5,5) moves +y: its face is the
        # strip between those two diagonals. At t = 1.5 the corner (7,5)
        # reaches (8.5, 6.5) on the bay's right front x = 10 - t; after that
        # the face's right side is the arc y - 5 = 10 - x (x + y = 15). The
        # hip from (5,5) reaches (7.5, 7.5) on that arc at t = 2.5, where the
        # face closes. Face (5,5),(7,5),(8.5,6.5),(7.5,7.5), shoelace area 4.
        # Vertex (6,5): the perpendicular x = 6 meets the hip y = x at (6,6).
        # Piece (6,5)→(5,5) is the triangle (5,5),(6,5),(6,6) = 0.5; piece
        # (7,5)→(6,5) is 4 - 0.5 = 3.5. Edge (5,5)→(5,7) is the mirror face
        # about y = x, 4.
        ring = [(3.0, 3.0), (7.0, 3.0), (7.0, 5.0), (6.0, 5.0), (5.0, 5.0), (5.0, 7.0), (3.0, 7.0)]
        # Other faces: ring bottom and left (4 + 7)/2 · 1.5 = 8.25; ring top
        # (2 + 5)/2 · 1.5 = 5.25; ring edge (7,3)→(7,5) is (7,3),(7,5),
        # (8.5,6.5),(8.5,1.5) = (2 + 5)/2 · 1.5 = 5.25. Bay bottom and left
        # (10 + 7)/2 · 1.5 = 12.75; bay right (10,0),(10,10),(7.5,7.5),
        # (8.5,6.5),(8.5,1.5), shoelace 13.75, and bay top by the mirror.
        # Sum 53 + 35 = 88 = 100 - 12. On 0ff2110 and d9c8208, 1 m² of the bay
        # right face went to ring edge (7,3)→(7,5) (A-53(v)).
        a = _check_partition(sq, Dict(1 => 12.75, 2 => 13.75, 3 => 13.75, 4 => 12.75,
                                      5 => 8.25, 6 => 5.25, 7 => 3.5, 8 => 0.5, 9 => 4.0,
                                      10 => 5.25, 11 => 8.25); ring = ring)
        # Exactness: here the ring contact never involves the split edge, so
        # the wavefront also runs with the vertex kept; it gives the same faces.
        kept = _kept_vertex_areas(sq; ring = ring)
        for i in eachindex(kept)
            @test kept[i] ≈ a[i] atol = 1e-9
        end
    end

    @testset "U-shaped ring: notch and several simultaneous contacts (A-53(v))" begin
        # Bay 10 × 10, ring U (2,2),(8,2),(8,8),(6,8),(6,4),(4,4),(4,8),(2,8),
        # area 36 - 8 = 28; floor 72. Every gap is 2 m, so everything meets at
        # t = 1. Ring outer sides reach the midline square 1..9: bottom, right
        # and left are trapezoids (6 + 8)/2 · 1 = 7. The notch walls x = 6 and
        # x = 4 meet on x = 5. The notch's inner corners (6,4),(4,4) send hips
        # at 45° that meet at (5,5): notch bottom triangle (4,4),(6,4),(5,5) = 1.
        # Wall (6,8)→(6,4): (6,4),(6,8),(5,9),(5,5), widths 1 and heights 4,
        # area 4; wall (4,4)→(4,8) likewise 4. The top corners (8,8),(6,8)
        # move to (9,9),(5,9): top-right (8,8)→(6,8) is (2 + 4)/2 · 1 = 3,
        # top-left 3. Ring 7·3 + 3·2 + 4·2 + 1 = 36. Bay faces
        # (10 + 8)/2 · 1 = 9 each, 36. Ring edges are 5..12.
        U = [(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (6.0, 8.0), (6.0, 4.0), (4.0, 4.0),
             (4.0, 8.0), (2.0, 8.0)]
        want = Dict(1 => 9.0, 2 => 9.0, 3 => 9.0, 4 => 9.0, 5 => 7.0, 6 => 7.0, 7 => 3.0,
                    8 => 4.0, 9 => 1.0, 10 => 4.0, 11 => 3.0, 12 => 7.0)
        _check_partition(sq, want; ring = U)
        # Clockwise input: edge j of reverse(U) is edge 8 - j (mod 8) of U, reversed.
        cw = Dict(i => want[i] for i in 1:4)
        for j in 1:8
            cw[4 + j] = want[4 + mod1(8 - j, 8)]
        end
        _check_partition(sq, cw; ring = reverse(U))
    end

    @testset "square ring off centre: contacts one at a time (A-53(v))" begin
        # Bay 10 × 10, ring (1,4),(3,4),(3,6),(1,6) near the left side. The
        # ring's left side meets the bay's left side at x = 0.5 (t = 0.5). The
        # bay-left stub and ring bottom then meet at a corner moving (1,-1), so
        # the ring bottom's face is the strip between x + y = 4 and x + y = 7
        # until its front y = 4 - t lies on the bay bottom's y = t (t = 2):
        # (1,4),(3,4),(5,2),(2,2),(0.5,3.5), shoelace 5.75; ring top the same.
        # Ring left (2 + 3)/2 · 0.5 = 1.25. Ring right (3,4),(5,2),(6.5,3.5),
        # (6.5,6.5),(5,8),(3,6): 8 + (6 + 3)/2 · 1.5 = 14.75. Bay right
        # (10 + 3)/2 · 3.5 = 22.75; bay left (0,0),(2,2),(0.5,3.5),(0.5,6.5),
        # (2,8),(0,10) = 9.25; bay bottom (0,0),(10,0),(6.5,3.5),(5,2),(2,2)
        # = 18.25, top the same. Sum 68.5 + 27.5 = 96. On 0ff2110 and d9c8208
        # the ring bottom and top got 8 and the bay bottom and top 16.
        ring = [(1.0, 4.0), (3.0, 4.0), (3.0, 6.0), (1.0, 6.0)]
        _check_partition(sq, Dict(1 => 18.25, 2 => 22.75, 3 => 18.25, 4 => 9.25,
                                  5 => 5.75, 6 => 14.75, 7 => 5.75, 8 => 1.25); ring = ring)
    end

    # Rotation invariance (A-53(v)): the partition may not depend on where
    # the vertex list starts or which way it runs. On 0ff2110 a reversal in
    # a front (two of its edges folded onto each other, e.g. after one of two
    # simultaneous split events or ring contacts) gave the leftover to the
    # wrong edge and recorded no arc, so the result depended on event order.
    _rot(l, k) = vcat(l[k:end], l[1:(k - 1)])
    _ekey(a, b) = minmax(round.(a; digits = 7), round.(b; digits = 7))

    """Areas keyed by geometric edge; each face checked simple, the sum checked."""
    function _keyed_areas(outer, ring)
        holes = ring === nothing ? nothing : [ring]
        tribs = ring === nothing ? get_tributary_polygons_isotropic(outer) :
            get_tributary_polygons_isotropic(outer; holes = holes, hole_supports = [true])
        E = vcat(_loop_edges(outer), ring === nothing ? NTuple{2, NTuple{2, Float64}}[] : _loop_edges(ring))
        floor = abs(Asap._polygon_area(outer)) - (ring === nothing ? 0.0 : abs(Asap._polygon_area(ring)))
        simple = all(tribs) do t
            a, b = E[t.local_edge_idx]
            try
                Asap._check_polygon(Asap.vertices(t, a, b), "face")
                true
            catch
                false
            end
        end
        ok = simple && length(tribs) == length(E) &&
             isapprox(sum(t.area for t in tribs), floor; rtol = 1e-12)
        return Dict(_ekey(E[t.local_edge_idx]...) => t.area for t in tribs), ok
    end

    """True when every start vertex and both orientations, of the outer loop and of the ring, agree to 1e-9."""
    function _rotation_invariant(outer; ring = nothing)
        ref, ok = _keyed_areas(outer, ring)
        variants = [(o, ring) for k in eachindex(outer) for o in (_rot(outer, k), reverse(_rot(outer, k)))]
        ring === nothing || append!(variants,
            [(outer, r) for k in eachindex(ring) for r in (_rot(ring, k), reverse(_rot(ring, k)))])
        for (o, r) in variants
            d, okv = _keyed_areas(o, r)
            ok &= okv && keys(d) == keys(ref) && all(abs(d[e] - ref[e]) <= 1e-9 for e in keys(ref))
        end
        return ok
    end

    @testset "rotation invariance: named cases, with hand values" begin
        # U floor (0,0),(10,0),(10,6),(7,6),(7,2),(3,2),(3,6),(0,6). The notch
        # floor (7,2)→(3,2) faces the bottom edge 2 m away; its reflex ends move
        # (1,-1) and (-1,-1), and it meets the bottom's front at y = 1 (t = 1):
        # (3,2),(7,2),(8,1),(2,1) = (4 + 6)/2 · 1 = 5. 0ff2110 gave 5 or 5.25
        # by start vertex.
        U = [(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (7.0, 6.0), (7.0, 2.0), (3.0, 2.0),
             (3.0, 6.0), (0.0, 6.0)]
        _check_partition(U, Dict(5 => 5.0))
        @test _rotation_invariant(U)
        # Ring (1,1),(8,1),(8,4),(1,4): bottom and left gaps 1 m, so the ring
        # bottom meets the bay bottom at y = 0.5 (t = 0.5), its ends moving
        # (∓1,-1): (1,1),(8,1),(8.5,0.5),(0.5,0.5) = (7 + 8)/2 · 0.5 = 3.75.
        rect = [(1.0, 1.0), (8.0, 1.0), (8.0, 4.0), (1.0, 4.0)]
        _check_partition(sq, Dict(5 => 3.75); ring = rect)
        @test _rotation_invariant(sq; ring = rect)
        # Ring (2,3),(6,3),(6,7),(2,7): the left side meets the bay at x = 1
        # (t = 1); the ring bottom's left end then moves (1,-1) along x + y = 3,
        # its right end along x - y = 3, and its front y = 3 - t meets the bay
        # bottom's y = t at t = 1.5: (2,3),(6,3),(7.5,1.5),(1.5,1.5),(1,2),
        # shoelace 8.
        off = [(2.0, 3.0), (6.0, 3.0), (6.0, 7.0), (2.0, 7.0)]
        _check_partition(sq, Dict(5 => 8.0); ring = off)
        @test _rotation_invariant(sq; ring = off)
        @test _rotation_invariant(sq; ring = [(3.0, 3.0), (7.0, 3.0), (7.0, 5.0), (5.0, 5.0),
                                              (5.0, 7.0), (3.0, 7.0)])
        @test _rotation_invariant(sq; ring = [(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (6.0, 8.0),
                                              (6.0, 4.0), (4.0, 4.0), (4.0, 8.0), (2.0, 8.0)])
        @test _rotation_invariant(sq; ring = [(1.0, 4.0), (3.0, 4.0), (3.0, 6.0), (1.0, 6.0)])
        # A staircase whose notch floor has a vertex 1e-4 m below its line, so
        # slightly reflex. On 0ff2110 3.25 m² moved onto an edge receding
        # from that region and its face crossed itself.
        y0 = 4.276292255776156
        near = [(0.0, 0.0), (12.0, 0.0), (12.0, 8.0), (4.1199238650973165, 8.0),
                (4.1199238650973165, y0), (2.537328572575097, y0 - 1e-4),
                (2.147991682330619, y0), (2.147991682330619, 4.739290564973139),
                (0.0, 4.739290564973139)]
        @test _rotation_invariant(near)
    end

    @testset "rotation invariance: seeded random staircases" begin
        # 12 × 8 m floor with 2–4 random steps down to the left: reflex corners
        # whose short edges face parallel edges, the case that depended on the
        # start vertex on 0ff2110.
        rng = Random.MersenneTwister(1)
        for _ in 1:20
            nst = rand(rng, 2:4)
            xs = sort(rand(rng, nst) .* 10 .+ 1)
            ys = sort(rand(rng, nst) .* 6 .+ 1; rev = true)
            P = [(0.0, 0.0), (12.0, 0.0), (12.0, 8.0)]
            y = 8.0
            for i in nst:-1:1
                push!(P, (xs[i], y))
                y = ys[i]
                push!(P, (xs[i], y))
            end
            push!(P, (0.0, y))
            @test _rotation_invariant(P)
        end
    end

    @testset "T and H floors: a front folding to three collinear vertices" begin
        # Every arm is 2 m wide, so all fronts meet at t = 1. A front can then
        # fold to three collinear vertices, which _drop_reversals must still
        # reduce to the two-edge ridge (it stopped at four; 1789ab2 threw
        # "no further event" on half the start vertices).
        # T: bar 10 × 2 (y 4..6), stem 2 × 4 (x 4..6). Ridges y = 5 and x = 5.
        # Bar ends and stem bottom: triangles of base 2, height 1, area 1. The
        # reflex corners (4,4),(6,4) move (±1,1) to (5,5). Stem walls
        # (4,4)→(4,0) and (6,0)→(6,4): (4,4),(4,0),(5,1),(5,5) = 1 · 4 = 4.
        # Bar undersides (0,4)→(4,4), (6,4)→(10,4): (0,4),(4,4),(5,5),(1,5)
        # = 4 · 1 = 4. Top (10,6)→(0,6): (10 + 8)/2 · 1 = 9. Sum 28.
        T = [(0.0, 6.0), (0.0, 4.0), (4.0, 4.0), (4.0, 0.0), (6.0, 0.0), (6.0, 4.0),
             (10.0, 4.0), (10.0, 6.0)]
        _check_partition(T, Dict(1 => 1.0, 2 => 4.0, 3 => 4.0, 4 => 1.0, 5 => 4.0,
                                 6 => 4.0, 7 => 1.0, 8 => 9.0))
        @test _rotation_invariant(T)
        # H: legs 2 × 10 (x 0..2, 6..8), crossbar 4 × 2 (y 4..6). Leg ends:
        # triangles of area 1. Reflex corners (2,4),(6,4),(6,6),(2,6) move to
        # (1,5),(7,5),(7,5),(1,5). Inner leg walls, e.g. (2,0)→(2,4):
        # (2,0),(2,4),(1,5),(1,1) = 1 · 4 = 4. Crossbar sides, e.g.
        # (2,4)→(6,4): (2,4),(6,4),(7,5),(1,5) = (4 + 6)/2 · 1 = 5. Outer leg
        # sides: (10 + 8)/2 · 1 = 9. Sum 4 + 16 + 10 + 18 = 48.
        H = [(0.0, 0.0), (2.0, 0.0), (2.0, 4.0), (6.0, 4.0), (6.0, 0.0), (8.0, 0.0),
             (8.0, 10.0), (6.0, 10.0), (6.0, 6.0), (2.0, 6.0), (2.0, 10.0), (0.0, 10.0)]
        _check_partition(H, Dict(1 => 1.0, 2 => 4.0, 3 => 5.0, 4 => 4.0, 5 => 1.0,
                                 6 => 9.0, 7 => 1.0, 8 => 4.0, 9 => 5.0, 10 => 4.0,
                                 11 => 1.0, 12 => 9.0))
        @test _rotation_invariant(H)
    end
end
