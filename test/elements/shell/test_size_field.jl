#=
The size field (0033 D206, B2 Gate A1): refinement targets that are lines as well as
points, far sizes by region, and line spacing that follows the field. The law checked
is the one `Shell` documents: at every triangle's centroid,
A ≤ min(A_far, A_near + clamp(d/r, 0, 1)(A_far − A_near)), A_x = 0.433 h_x²,
d the distance to the nearest target and A_far the far size of the region there.
=#

using Test
using Asap

const _SF_SEC = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
_sf_corners(L, W) = [Node([0.0, 0.0, 0.0], :pinned), Node([L, 0.0, 0.0], :pinned),
                     Node([L, W, 0.0], :pinned), Node([0.0, W, 0.0], :pinned)]
_sf_centroid(s) = (sum(n.position[1] for n in s.nodes) / 3, sum(n.position[2] for n in s.nodes) / 3)
_sf_sig(sh) = [Tuple(Tuple(nd.position) for nd in s.nodes) for s in sh]
_sf_dist(p, line) = length(line) == 1 ? hypot(p[1] - line[1][1], p[2] - line[1][2]) :
    minimum(k -> Asap._point_segment_distance(p, line[k], line[k + 1]), 1:(length(line) - 1))

"""Largest ratio of a triangle's area to the documented limit at its centroid (≤ 1 passes)."""
function _sf_worst(shells, targets, h_near, r, far)
    worst = 0.0
    for s in shells
        c = _sf_centroid(s)
        A_f = 0.433 * far(c)^2
        d = isempty(targets) ? Inf : minimum(l -> _sf_dist(c, l), targets)
        α = clamp(d / r, 0.0, 1.0)
        A_n = 0.433 * h_near^2
        worst = max(worst, s.area / min(A_f, A_n + α * (A_f - A_n)))
    end
    return worst
end

@testset "Size field (0033 D206)" begin
    L, W = 8.0, 6.0

    @testset "a Node target and the same point as a polyline give one mesh" begin
        nd = Node([3.0, 2.0, 0.0], :free)
        a = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = 0.15,
                  refinement_targets = [nd])
        b = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = 0.15,
                  refinement_targets = [[(3.0, 2.0)]])
        @test _sf_sig(a) == _sf_sig(b)
        @test _sf_worst(a, [[(3.0, 2.0)]], 0.15, 0.75, _ -> 1.0) <= 1.0
    end

    @testset "a target on a cell corner of the target index is kept" begin
        # r = 5 · 0.12 = 0.6 m: (1.2, 1.2) is a corner of the 0.6 m index cells. Rounding
        # once dropped it from every cell: no refinement there, worst ratio 1.36 (critic,
        # B2 Gate A1).
        for (h, p) in ((0.12, (1.2, 1.2)), (0.08, (0.4, 0.4)), (0.12, (1.8, 2.4)))
            sh = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = h,
                       refinement_targets = [[p]])
            @test _sf_worst(sh, [[p]], h, 5h, _ -> 1.0) <= 1.0
        end
    end

    @testset "a line target refines along its whole length" begin
        strip = [(1.0, 3.0), (7.0, 3.0)]
        h_near, r = 0.15, 1.0
        sh = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = h_near,
                   refinement_radius = r, refinement_targets = [strip])
        @test _sf_worst(sh, [strip], h_near, r, _ -> 1.0) <= 1.0
        # The field is graded, not uniform: far from the line the mesh is coarse.
        @test maximum(s.area for s in sh) > 10 * 0.433 * h_near^2
        # Mutant: the same line given only by its end points leaves the middle coarse.
        ends = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = h_near,
                     refinement_radius = r, refinement_targets = [[strip[1]], [strip[2]]])
        @test _sf_worst(ends, [strip], h_near, r, _ -> 1.0) > 2
    end

    @testset "a constrained line is not refined unless listed: fine at its ends, coarse at mid-span" begin
        # A beam line between two column nodes (D206): the column nodes are :auto
        # targets, the line is not.
        c1, c2 = Node([1.0, 3.0, 0.0], :free), Node([7.0, 3.0, 0.0], :free)
        sh = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = 0.1,
                   refinement_radius = 0.8, interior_nodes = [c1, c2],
                   interior_constrained_lines = [[(1.0, 3.0), (7.0, 3.0)]])
        xs = sort(unique(nd.position[1] for s in sh for nd in s.nodes if abs(nd.position[2] - 3.0) < 1e-9 &&
                         1.0 <= nd.position[1] <= 7.0))
        gaps = diff(xs)
        @test xs[1] == 1.0 && xs[end] == 7.0
        @test maximum(gaps) >= 2 * max(gaps[1], gaps[end])              # finer at the columns than mid-span
        # Listing the line refines it end to end.
        lined = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = 0.1,
                      refinement_radius = 0.8, interior_nodes = [c1, c2],
                      interior_constrained_lines = [[(1.0, 3.0), (7.0, 3.0)]],
                      refinement_targets = [c1, c2, [(1.0, 3.0), (7.0, 3.0)]])
        xs2 = sort(unique(nd.position[1] for s in lined for nd in s.nodes if abs(nd.position[2] - 3.0) < 1e-9 &&
                          1.0 <= nd.position[1] <= 7.0))
        @test maximum(diff(xs2)) <= maximum(gaps) / 2                   # finer everywhere along it
        @test _sf_worst(lined, [[(1.0, 3.0), (7.0, 3.0)]], 0.1, 0.8, _ -> 1.0) <= 1.0
    end

    @testset "far size by region; the seam takes the finer side" begin
        left = ShellRegion([(0.0, 0.0), (4.0, 0.0), (4.0, W), (0.0, W)]; id = :left, family = :size)
        right = ShellRegion([(4.0, 0.0), (L, 0.0), (L, W), (4.0, W)]; id = :right, family = :size)
        far(c) = c[1] < 4.0 ? 0.3 : 1.2
        sh = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.2, regions = [left, right],
                   region_edge_length = [:left => 0.3])
        @test _sf_worst(sh, [], 0.3, 1.0, far) <= 1.0
        @test maximum(s.area for s in sh if _sf_centroid(s)[1] > 4.0) > 4 * 0.433 * 0.3^2   # right stays coarse
        seam = sort(unique(nd.position[2] for s in sh for nd in s.nodes if abs(nd.position[1] - 4.0) < 1e-9))
        @test maximum(diff(seam)) <= 0.3 + 1e-9                         # split at the finer size
        # A constrained line in a region coarser than target_edge_length is cut at the
        # region's size, not the global one (mutant: cut at target_edge_length gives
        # 0.3 m pieces).
        beam = [(2.0, 3.0), (6.0, 3.0)]
        slab = ShellRegion([(0.0, 0.0), (L, 0.0), (L, W), (0.0, W)]; id = :slab, family = :size)
        coarse = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 0.3, regions = [slab],
                       region_edge_length = [:slab => 1.25], interior_constrained_lines = [beam])
        bx = sort(unique(nd.position[1] for s in coarse for nd in s.nodes if abs(nd.position[2] - 3.0) < 1e-9 &&
                         2.0 <= nd.position[1] <= 6.0))
        @test maximum(diff(bx)) > 0.6
        @test _sf_worst(coarse, [], 0.3, 1.0, _ -> 1.25) <= 1.0
        @test maximum(s.area for s in coarse) > 4 * 0.433 * 0.3^2      # the region's size, not the global one
        # Overlapping sized regions (two families): the smallest wins.
        spot = ShellRegion([(5.0, 2.0), (6.0, 2.0), (6.0, 3.0), (5.0, 3.0)]; id = :spot, family = :zones)
        rest = ShellRegion([(0.0, 0.0), (L, 0.0), (L, W), (0.0, W)]; id = :rest, family = :zones,
                           holes = [[(5.0, 2.0), (6.0, 2.0), (6.0, 3.0), (5.0, 3.0)]])
        both = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.2, regions = [left, right, spot, rest],
                     region_edge_length = [:right => 0.6, :spot => 0.2])
        far2(c) = (5.0 <= c[1] <= 6.0 && 2.0 <= c[2] <= 3.0) ? 0.2 : c[1] > 4.0 ? 0.6 : 1.2
        @test _sf_worst(both, [], 0.2, 1.0, far2) <= 1.0
        @test maximum(s.area for s in both if _sf_centroid(s)[1] < 4.0) > 0.433 * 0.6^2   # left at 1.2, not 0.6
        # Region sizes and targets together.
        nd = Node([2.0, 3.0, 0.0], :free)
        mix = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.2, regions = [left, right],
                    region_edge_length = [:right => 0.5], interior_nodes = [nd], refinement_edge_length = 0.1,
                    refinement_radius = 1.0)
        @test _sf_worst(mix, [[(2.0, 3.0)]], 0.1, 1.0, c -> c[1] < 4.0 ? 1.2 : 0.5) <= 1.0
    end

    @testset "the band estimate equals its integral" begin
        A_n, A_f, r, len = 0.433 * 0.1^2, 0.433 * 1.0^2, 0.8, 5.0
        band = Asap._refine_point_estimate(0.0, 0, 0, len, A_f, A_n, r) * 2
        A(d) = A_n + clamp(d / r, 0, 1) * (A_f - A_n)
        n = 200_000
        quad = sum(k -> 2 * len * (1 / A((k - 0.5) * r / n) - 1 / A_f) * r / n, 1:n)
        @test band ≈ quad rtol = 1e-6
        @test Asap._refine_point_estimate(0.0, 0, 0, len, A_f, A_f, r) == 0.0     # no grading, no band
    end

    @testset "refusals name what is wrong" begin
        left = ShellRegion([(0.0, 0.0), (4.0, 0.0), (4.0, W), (0.0, W)]; id = :left, family = :size)
        right = ShellRegion([(4.0, 0.0), (L, 0.0), (L, W), (4.0, W)]; id = :right, family = :size)
        twin = ShellRegion([(4.0, 0.0), (L, 0.0), (L, W), (4.0, W)]; id = :left, family = :other)
        msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
        sh(; kw...) = Shell(_sf_corners(L, W), _SF_SEC; edge_support_type = :pinned, target_edge_length = 1.0, kw...)
        @test occursin("names region :mid, which is not in `regions`",
                       msg(() -> sh(regions = [left, right], region_edge_length = [:mid => 0.5])))
        @test occursin("is the id of 2 regions",
                       msg(() -> sh(regions = [left, right, twin], region_edge_length = [:left => 0.5])))
        @test occursin("gives region :left twice",
                       msg(() -> sh(regions = [left, right], region_edge_length = [:left => 0.5, :left => 0.4])))
        for bad in (0.0, -1.0, NaN, Inf)
            @test occursin("finite length > 0",
                           msg(() -> sh(regions = [left, right], region_edge_length = [:left => bad])))
        end
        @test occursin("is not a region id", msg(() -> sh(regions = [left, right], region_edge_length = ["left" => 0.5])))
        @test occursin("without refinement_edge_length",
                       msg(() -> sh(refinement_targets = [[(1.0, 1.0), (2.0, 2.0)]])))
        @test occursin("has no targets", msg(() -> sh(refinement_edge_length = 0.2)))
        @test occursin("empty polyline",
                       msg(() -> sh(refinement_edge_length = 0.2, refinement_targets = [NTuple{2, Float64}[]])))
        @test occursin("non-finite point",
                       msg(() -> sh(refinement_edge_length = 0.2, refinement_targets = [[(NaN, 1.0)]])))
        @test occursin("refinement target 1 is a",
                       msg(() -> sh(refinement_edge_length = 0.2, refinement_targets = [(1.0, 2.0)])))
        @test occursin("refinement_targets = :all", msg(() -> sh(refinement_targets = :all)))
    end
end
