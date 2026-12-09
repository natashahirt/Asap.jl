# Two-way straight skeleton with 180° vertices (a vertex in the middle of a
# straight side, e.g. where a joist lands on a beam; register A-53(iv)).
# The vertex moves along the side's inward normal, so each sub-edge's face is
# its side's face cut by the perpendicular through the vertex. One face per
# edge. Hand values below come from that cut of the plain skeleton.

using Test
using Asap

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
    Asap.insert_artificial_bisectors!(dcel, reg)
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
        tribs = get_tributary_polygons_isotropic(sq; holes = [ring], hole_supports = [true])
        @test sort([t.local_edge_idx for t in tribs]) == collect(1:11)
        a = Dict(t.local_edge_idx => t.area for t in tribs)
        # Hand values: cut pieces 3.5 and 0.5, mirror face 4; ring bottom and
        # left (4 + 7)/2 · 1.5 = 8.25; ring top (2 + 5)/2 · 1.5 = 5.25.
        # The faces the cut touches hold to 1e-9; faces 5, 10, 11 are 2e-7 to
        # 4e-7 m² off on 0ff2110 too (ring-contact tolerances, see below).
        for (i, w) in (7 => 3.5, 8 => 0.5, 9 => 4.0)
            @test a[i] ≈ w atol = 1e-9
        end
        @test a[10] ≈ 5.25 atol = 1e-6
        @test a[5] ≈ 8.25 atol = 1e-6
        @test a[11] ≈ 8.25 atol = 1e-6
        for i in 7:9
            f = _face(tribs[findfirst(t -> t.local_edge_idx == i, tribs)], sq, _loop_edges(ring))
            @test Asap._check_polygon(f, "face $i") isa Vector
        end
        # Pre-existing ring-contact defect, also on 0ff2110 and on the ring
        # without the vertex (not part of A-53(iv)): 1 m² of the bay's right
        # face lands on ring edge (7,3)→(7,5), whose face polygon then crosses
        # itself, and the sum is 1e-6 m² short. Hand values: bay right face
        # (10,0),(10,10),(7.5,7.5),(8.5,6.5),(8.5,1.5) = 13.75; ring edge
        # (7,3),(7,5),(8.5,6.5),(8.5,1.5) = (2 + 5)/2 · 1.5 = 5.25.
        @test_broken a[2] ≈ 13.75 atol = 1e-6
        @test_broken a[6] ≈ 5.25 atol = 1e-6
        # Exactness: here the ring contact never involves the split edge, so
        # the wavefront also runs with the vertex kept; it gives the same faces.
        kept = _kept_vertex_areas(sq; ring = ring)
        for i in eachindex(kept)
            @test kept[i] ≈ a[i] atol = 1e-9
        end
    end
end
