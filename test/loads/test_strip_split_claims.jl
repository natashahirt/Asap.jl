# strip_split claims of the Asap review, area E (12 Dec 2026). Uses the fixtures and
# helpers of test_strip_split.jl (included before this file).
#
# 1. Hand values on a non-convex cell with a hole, one axis and two axes: every width
#    and root moment against a hand calculation (ENGINEERING JUDGMENT: the split rule
#    is the strip method of strip_split's docstring; the numbers below are statics and
#    arithmetic on that rule, written out in full).
# 2. P6 (load moved between supports with the total conserved): the split of a cell
#    does not depend on which vertex its outline starts at, nor on where the cell sits
#    or how it is turned or mirrored. Statics closure (total and moment) is already
#    proven per cell in test_strip_split.jl (`_ss_closure`, wild, overhang and zone
#    sets); a start-vertex or frame dependence can move load between beams while both
#    still close, which is what this catches.

@testset "strip_split hand values: an L with a hole (area E)" begin
    p = 4.0e3
    # The L of the 3b-8 fixture, (0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6), every
    # edge :discontinuous, with the hole H = [0.5, 1.5]² in its corner square. Edges:
    # 1 y = 0; 2 x = 6 (y ∈ [0, 2]); 3 y = 2 (x ∈ [2, 6]); 4 x = 2 (y ∈ [2, 6]);
    # 5 y = 6 (x ∈ [0, 2]); 6 x = 0. Net area 36 − 16 − 1 = 19. The cell and the hole
    # are symmetric about the diagonal x = y, which maps edge 1 ↔ 6, 2 ↔ 5, 3 ↔ 4.
    xy = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (2.0, 2.0), (2.0, 6.0), (0.0, 6.0)]
    hole = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    types = fill(:discontinuous, 6)
    _, beams = _ss_cell(xy; flip = [2, 5])
    at(l, X) = _ss_profile_at(l, X)
    pt(e, α) = (xy[e][1] + α * (xy[mod1(e + 1, 6)][1] - xy[e][1]), xy[e][2] + α * (xy[mod1(e + 1, 6)][2] - xy[e][2]))

    @testset "one axis (x)" begin
        # Strips along x, by y (widths in m, × p):
        #   y ∈ (0, 0.5) ∪ (1.5, 2): x ∈ [0, 6], edge 6 to edge 2, half each: 3 and 3.
        #   y ∈ (0.5, 1.5): [0, 0.5] edge 6 to the hole, a cantilever, wholly to edge 6: 0.5;
        #                   [1.5, 6] the hole to edge 2, wholly to edge 2: 4.5.
        #   y ∈ (2, 6): x ∈ [0, 2], edge 6 to edge 4, half each: 1 and 1.
        # Edges 1, 3, 5 run along x and take nothing. Totals: edge 2 0.5·3 + 1·4.5 + 0.5·3
        # = 7.5; edge 6 0.5·3 + 1·0.5 + 0.5·3 + 4·1 = 7.5; edge 4 4·1 = 4; Σ = 19.
        # Root moments (every root :discontinuous), ∫ ξ dξ over the cantilever, along
        # n × (0, 0, −1), n its direction from the root: edge 2, n = −x, (0, −1, 0)·4.5²/2
        # = (0, −10.125, 0); edge 6, n = +x, (0, 1, 0)·0.5²/2 = (0, 0.125, 0); y ∈ (0.5, 1.5).
        sp = strip_split(xy, beams, [(1.0, 0.0)], types, p; holes = [hole])
        L = sp.loads
        @test isempty(sp.node_loads)
        for (y, w2, w6) in ((0.25, 3.0, 3.0), (1.0, 4.5, 0.5), (1.75, 3.0, 3.0))
            @test at(L[2], (6.0, y)) == w2
            @test at(L[6], (0.0, y)) == w6
        end
        for y in (2.5, 4.0, 5.9)
            @test at(L[6], (0.0, y)) == 1.0
            @test at(L[4], (2.0, y)) == 1.0
        end
        @test all(iszero, L[1].widths) && all(iszero, L[3].widths) && all(iszero, L[5].widths)
        F = [_ss_moments([l])[1] / p for l in L]
        @test isapprox(F, [0.0, 7.5, 0.0, 4.0, 0.0, 7.5]; atol = 1e-13)
        for (y, M2, M6) in ((0.25, 0.0, 0.0), (1.0, -10.125, 0.125), (1.75, 0.0, 0.0))
            @test isapprox(collect(_ss_moment_at(L[2], (6.0, y))), [0.0, M2, 0.0]; atol = 1e-12)
            @test isapprox(collect(_ss_moment_at(L[6], (0.0, y))), [0.0, M6, 0.0]; atol = 1e-12)
        end
        @test isempty(L[4].moments)               # no cantilever reaches edge 4
        # Along y the cell is the mirror image: edge 1 takes edge 6's profile, edge 5 edge
        # 2's, edge 3 edge 4's.
        Ly = strip_split(xy, beams, [(0.0, 1.0)], types, p; holes = [hole]).loads
        for (a, b) in ((1, 6), (5, 2), (3, 4)), s in (0.1, 0.2, 0.4, 0.55, 0.85, 0.95)   # off the breaks
            X = pt(b, s)
            @test at(Ly[a], (X[2], X[1])) == at(L[b], X)
        end
    end

    @testset "two axes (x and y)" begin
        # Strip through (x, y) along x: y ∈ (0, 0.5) ∪ (1.5, 2): 6 m, edge 6 to edge 2,
        # c = 5/384; y ∈ (0.5, 1.5): a cantilever, from edge 6 for x < 0.5 (0.5 m) and from
        # edge 2 for x > 1.5 (4.5 m), c = 1/8; y ∈ (2, 6): 2 m, edge 6 to edge 4, c = 5/384.
        # Along y the same with x and y swapped. In units of 1/384, c·L⁴ is 5·6⁴ = 6480
        # (6 m supported), 5·2⁴ = 80 (2 m), 48·0.5⁴ = 3 (0.5 m cantilever), 48·4.5⁴ = 19683
        # (4.5 m cantilever). The x share s_x = c_y·L_y⁴ / (c_x·L_x⁴ + c_y·L_y⁴), constant
        # on each region:
        #   R1 x, y ∈ (0, ½) ∪ (3/2, 2)             6480 / 6480         s_x = 1/2
        #   R2 x ∈ (2, 6), y ∈ (0, ½) ∪ (3/2, 2)    x 6480, y 80        s_x = 80/6560 = 1/82
        #   R3 x ∈ (0, ½) ∪ (3/2, 2), y ∈ (2, 6)    x 80, y 6480        s_x = 81/82
        #   R4 x ∈ (2, 6), y ∈ (½, 3/2)             x 19683, y 80       s_x = 80/19763
        #   R5 x ∈ (0, ½), y ∈ (½, 3/2)             x 3, y 6480         s_x = 2160/2161
        #   R6 x ∈ (3/2, 2), y ∈ (½, 3/2)           x 19683, y 6480     s_x = 80/323
        #   R7 x ∈ (½, 3/2), y ∈ (0, ½)             x 6480, y 3         s_x = 1/2161
        #   R8 x ∈ (½, 3/2), y ∈ (3/2, 2)           x 6480, y 19683     s_x = 243/323
        #   R9 x ∈ (½, 3/2), y ∈ (2, 6)             x 80, y 19683       s_x = 19683/19763
        # A supported strip of length L sends its load to its ends by the lever rule,
        # R(far end) = (1/L)∫ s ξ dξ, R(near end) = (1/L)∫ s (L − ξ) dξ, ξ from the near
        # end; a cantilever sends ∫ s dξ wholly to its root. Edge 2 (x = 6), ξ from x = 0:
        #   y ∈ (0, ½): shares ½, 1/2161, ½, 1/82 on [0, ½], [½, 3/2], [3/2, 2], [2, 6]:
        #     ∫ s ξ = ½·⅛ + (1/2161)·1 + ½·⅞ + (1/82)·16 = ½ + 1/2161 + 8/41; w = that/6;
        #   y ∈ (3/2, 2): the same with 243/323 for 1/2161;
        #   y ∈ (½, 3/2): the cantilever [3/2, 6]: ½·80/323 + 4·80/19763.
        # Edge 6 (x = 0): y ∈ (0, ½): ∫ s (6 − ξ) = ½·(23/8) + (1/2161)·5 + ½·(17/8) + (1/82)·8
        #   = 5/2 + 5/2161 + 4/41, w = that/6; y ∈ (3/2, 2): 243/323 for 1/2161;
        #   y ∈ (½, 3/2): the cantilever [0, ½]: ½·2160/2161 = 1080/2161;
        #   y ∈ (2, 6): the 2 m strip, shares 81/82, 19683/19763, 81/82 on [0, ½], [½, 3/2],
        #     [3/2, 2], symmetric about x = 1, so half to each end: (81/82 + 19683/19763)/2.
        # Edge 4 (x = 2): the same 2 m strips, (81/82 + 19683/19763)/2.
        # Edges 1, 5, 3 take edge 6's, 2's and 4's values (the diagonal symmetry), from the
        # y strips; each edge lies along one axis and takes only the other. The hand sum
        # 2·(edge 2 + edge 6 + edge 4) = 19 is checked below.
        # Root moments, ∫ ξ s dξ from the root, n × (0, 0, −1) as in one axis, y ∈ (½, 3/2):
        #   edge 2: 80/19763·(4²/2) + 80/323·(4.5² − 4²)/2 = 640/19763 + 170/323, along (0, −1, 0);
        #   edge 6: 2160/2161·(½)²/2 = 270/2161, along (0, 1, 0).
        e2 = ((1 / 2 + 1 / 2161 + 8 / 41) / 6, 40 / 323 + 320 / 19763, (1 / 2 + 243 / 323 + 8 / 41) / 6)
        e6 = ((5 / 2 + 5 / 2161 + 4 / 41) / 6, 1080 / 2161, (5 / 2 + 5 * 243 / 323 + 4 / 41) / 6)
        e4 = (81 / 82 + 19683 / 19763) / 2
        @test isapprox(2 * ((e2[1] + e2[3]) / 2 + e2[2] + (e6[1] + e6[3]) / 2 + e6[2] + 4 * e4 + 4 * e4), 19; rtol = 1e-14)
        M2, M6 = 640 / 19763 + 170 / 323, 270 / 2161
        for ax in (_SS_X, _SS_Y)
            sp = strip_split(xy, beams, ax, types, p; holes = [hole])
            L = sp.loads
            @test isempty(sp.node_loads)
            for (k, y) in ((1, 0.1), (1, 0.4), (2, 0.6), (2, 1.0), (2, 1.4), (3, 1.6), (3, 1.9))
                # edge 2 at (6, y) and its mirror edge 5 at (y, 6); edge 6 at (0, y), edge 1 at (y, 0)
                @test isapprox(at(L[2], (6.0, y)), e2[k]; rtol = 1e-13)
                @test isapprox(at(L[5], (y, 6.0)), e2[k]; rtol = 1e-13)
                @test isapprox(at(L[6], (0.0, y)), e6[k]; rtol = 1e-13)
                @test isapprox(at(L[1], (y, 0.0)), e6[k]; rtol = 1e-13)
            end
            for s in (2.1, 3.0, 4.5, 5.9)
                @test isapprox(at(L[6], (0.0, s)), e4; rtol = 1e-13)
                @test isapprox(at(L[1], (s, 0.0)), e4; rtol = 1e-13)
                @test isapprox(at(L[4], (2.0, s)), e4; rtol = 1e-13)
                @test isapprox(at(L[3], (s, 2.0)), e4; rtol = 1e-13)
            end
            for y in (0.6, 1.0, 1.4)
                @test isapprox(collect(_ss_moment_at(L[2], (6.0, y))), [0.0, -M2, 0.0]; rtol = 1e-13)
                @test isapprox(collect(_ss_moment_at(L[6], (0.0, y))), [0.0, M6, 0.0]; rtol = 1e-13)
                # mirror: n = −y on edge 5, +y on edge 1: n × (0, 0, −1) = (1, 0, 0), (−1, 0, 0)
                @test isapprox(collect(_ss_moment_at(L[5], (y, 6.0))), [M2, 0.0, 0.0]; rtol = 1e-13)
                @test isapprox(collect(_ss_moment_at(L[1], (y, 0.0))), [-M6, 0.0, 0.0]; rtol = 1e-13)
            end
            for y in (0.25, 1.75)                 # edge 2 spans y ∈ [0, 2]
                @test _ss_norm(_ss_moment_at(L[2], (6.0, y))) <= 1e-15
            end
            for y in (0.25, 1.75, 3.0)
                @test _ss_norm(_ss_moment_at(L[6], (0.0, y))) <= 1e-15
            end
            # Statics: Σ = p·19, and the beams and root moments reproduce the slab load's
            # moment (every profile here is piecewise constant, so exact to rounding).
            @test isapprox(_ss_moments(L)[1], 19p; rtol = 1e-13)
            res, _ = _ss_closure(sp, xy, [hole], p, 2)
            @test res <= 1e-12 * p * 19 * 6
        end
    end
end

# ---- P6: no start-vertex or frame dependence -------------------------------------------

"""The cell `xy` (holes, types, beams) started at vertex `k + 1`: edge i of the result is
edge `mod1(i + k, m)` of the input."""
_ssc_roll(v, k) = v[mod1.((1:length(v)) .+ k, length(v))]

"""Rigid motion (rotation θ in degrees, then a translation `d`) of a plan point, and its
mirror across the x axis when `mirror`."""
_ssc_move(X, θ, d, mirror) = (Y = mirror ? (X[1], -X[2]) : (X[1], X[2]);
                              (cosd(θ) * Y[1] - sind(θ) * Y[2] + d[1], sind(θ) * Y[1] + cosd(θ) * Y[2] + d[2]))
_ssc_dir(a, θ, mirror) = (b = mirror ? (a[1], -a[2]) : a; (cosd(θ) * b[1] - sind(θ) * b[2], sind(θ) * b[1] + cosd(θ) * b[2]))

"""Width and moment profiles of the load on edge `e` (beam `l`, edge from `P` to `Q`) at
`n` points (offset off the breaks), and its force and moment totals per unit pressure."""
function _ssc_profile(l, P, Q; n = 101)
    pts = ((P[1] + α * (Q[1] - P[1]), P[2] + α * (Q[2] - P[2])) for α in ((j + 0.3819660112501051) / n for j in 0:(n - 1)))
    return [_ss_profile_at(l, X) for X in pts], [_ss_moment_at(l, X) for X in pts]
end

# Cells: every one-axis and wild case with each axis set, and the zone cases.
const _SSC_CELLS = vcat(
    [(name, xy, _SS_NOHOLE, [isodd(i) ? :continuous : :discontinuous for i in eachindex(xy)], [[a] for a in _SS_AXES])
     for (name, xy) in _SS_CASES],
    [(name, xy, holes, types, axsets) for (name, xy, holes, types, axsets) in _SS_WILD],
    [(name, xy, holes, types, axsets) for (name, xy, holes, types, axsets, _, _) in _SS_ZONES])

@testset "strip_split P6, start vertex and rigid motion: $name, axes $ax" for (name, xy, holes, types, axsets) in _SSC_CELLS,
                                                                               ax in axsets
    p = 4.0e3
    m = length(xy)
    beams = _ss_free_cell(xy, types; flip = [i for i in 1:m if iseven(i)])
    sp = strip_split(xy, beams, ax, types, p; holes = holes)
    on = findall(t -> t !== :free, types)
    ref = Dict(e => _ssc_profile(sp.loads[k], xy[e], xy[mod1(e + 1, m)]) for (k, e) in enumerate(on))
    peakw = Dict(e => max(maximum(ref[e][1]), 1e-300) for e in on)
    peakm = Dict(e => maximum(_ss_norm, ref[e][2]) for e in on)
    # Start vertex: the same cell, beams and edge types, the outline started at each
    # vertex in turn. The same strips and the same arithmetic up to the order of the
    # segments, so to rounding: 1e-12 of each beam's peak.
    for k in 1:(m - 1)
        xk, tk, bk = _ssc_roll(xy, k), _ssc_roll(types, k), _ssc_roll(beams, k)
        sk = strip_split(xk, bk, ax, tk, p; holes = holes)
        onk = findall(t -> t !== :free, tk)
        for (j, i) in enumerate(onk)
            e = mod1(i + k, m)
            @test sk.loads[j].element === beams[e]
            w, M = _ssc_profile(sk.loads[j], xy[e], xy[mod1(e + 1, m)])
            @test maximum(abs.(w .- ref[e][1])) <= 1e-12 * peakw[e]
            @test maximum(map((a, b) -> _ss_norm(a .- b), M, ref[e][2])) <= 1e-12 * max(peakm[e], peakw[e])
        end
        @test length(sk.node_loads) == length(sp.node_loads)
        key(l) = (l.node.position[1], l.node.position[2], l isa NodeForce)
        for (a, b) in zip(sort(sp.node_loads; by = key), sort(sk.node_loads; by = key))
            @test a.node === b.node && isapprox(collect(a.value), collect(b.value); rtol = 1e-12, atol = 1e-9 * p)
        end
    end
    # Rigid motions and a mirror: the cell turned 23° and moved by (37.1, −12.4) m, with
    # and without a mirror across x first, its axes turned with it. Widths are lengths
    # and the same at corresponding points; moments are vectors and turn with the cell
    # (and as axial vectors under the mirror).
    # Tolerance: one axis, the profile is exact (1e-9 of the peak covers the rounding of
    # the moved coordinates); two axes, each profile is within 1e-4 × peak of the exact
    # one at its check points, so two of them within 2e-4 × peak.
    tol = length(ax) == 1 ? 1e-9 : 2e-4
    for mirror in (false, true)
        θ, d = 23.0, (37.1, -12.4)
        xm = [_ssc_move(X, θ, d, mirror) for X in xy]
        hm = [[_ssc_move(X, θ, d, mirror) for X in h] for h in holes]
        am = [_ssc_dir(a, θ, mirror) for a in ax]
        bm = _ss_free_cell(xm, types; flip = [i for i in 1:m if iseven(i)])
        smv = strip_split(xm, bm, am, types, p; holes = hm)
        for (k, e) in enumerate(on)
            w, M = _ssc_profile(smv.loads[k], xm[e], xm[mod1(e + 1, m)])
            @test maximum(abs.(w .- ref[e][1])) <= tol * peakw[e]
            # Back to the original frame: turn by −θ, then undo the mirror. A moment is an
            # axial vector, so the mirror S: y ↦ −y maps it by −S: (Mx, My, Mz) ↦ (−Mx, My, −Mz).
            Mb = [(r = (cosd(θ) * v[1] + sind(θ) * v[2], -sind(θ) * v[1] + cosd(θ) * v[2], v[3]);
                   mirror ? (-r[1], r[2], -r[3]) : r) for v in M]
            @test maximum(map((a, b) -> _ss_norm(a .- b), Mb, ref[e][2])) <= tol * max(peakm[e], 1e-300) + 1e-12 * peakw[e]
        end
        # Zone node loads: the same total force at each corresponding node (the zones may
        # come in another order).
        @test length(smv.node_loads) == length(sp.node_loads)
        for a in sp.node_loads
            a isa NodeForce || continue
            X = _ssc_move((a.node.position[1], a.node.position[2]), θ, d, mirror)
            at_X(nl) = sum((l.value[3] for l in nl if l isa NodeForce &&
                            hypot(l.node.position[1] - X[1], l.node.position[2] - X[2]) <= 1e-9); init = 0.0)
            at_a = sum((l.value[3] for l in sp.node_loads if l isa NodeForce && l.node === a.node); init = 0.0)
            @test isapprox(at_X(smv.node_loads), at_a; rtol = tol)
        end
    end
end
