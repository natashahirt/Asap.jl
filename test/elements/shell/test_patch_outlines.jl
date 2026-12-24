#=
Shell patch outlines are mesh edges (register A-59)
====================================================

`_apply_patches!` tags a triangle by its centroid. That is exact only when no
triangle straddles a patch outline, so the outline (clipped to the slab) is meshed
as constrained edges. Before this, the tagged area on a column-head mesh was
0.0–1.33 × the patch and moved with the mesh. Checked here: the tagged area equals
the patch's area inside the slab, on every mesh size, on both Delaunay paths
(dense grid and Ruppert), for an interior, an edge, a corner and a rotated patch,
a patch cut by a hole, and a constrained line through a patch.
=#

using Test
using Asap
using Unitful

_tri_area(s) = (p = [nd.position for nd in s.nodes];
                abs((p[2][1] - p[1][1]) * (p[3][2] - p[1][2]) -
                    (p[3][1] - p[1][1]) * (p[2][2] - p[1][2])) / 2)

_tagged_area(shells, id) = sum((_tri_area(s) for s in shells if s.id == id); init = 0.0)

@testset "Shell patch outlines are mesh edges" begin
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
    stiff = ShellSection(; t = 0.2, E = 3000e9, ν = 0.2, ρ = 0.0)
    corners() = (Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
                 Node(ustrip.(u"m", [6.1u"m", 0.0u"m", 0.0u"m"]), :pinned),
                 Node(ustrip.(u"m", [6.1u"m", 4.9u"m", 0.0u"m"]), :pinned),
                 Node(ustrip.(u"m", [0.0u"m", 4.9u"m", 0.0u"m"]), :pinned))
    θ = 0.3
    rot = [(2.0 + cos(θ) * x - sin(θ) * y, 3.4 + sin(θ) * x + cos(θ) * y)
           for (x, y) in ((-0.22, -0.31), (0.22, -0.31), (0.22, 0.31), (-0.22, 0.31))]
    patches() = [
        ShellPatch(2.37, 2.13, 0.41, 0.53, stiff; id = :interior),    # whole patch inside
        ShellPatch(4.43, 0.0, 0.46, 0.38, stiff; id = :edge),         # half past the y = 0 edge
        ShellPatch(6.1, 4.9, 0.36, 0.44, stiff; id = :corner),        # a quarter inside
        ShellPatch(rot, stiff; id = :rotated),
    ]
    expected = Dict(:interior => 0.41 * 0.53, :edge => 0.46 * 0.38 / 2,
                    :corner => 0.36 * 0.44 / 4, :rotated => 0.44 * 0.62)

    for h in (0.4, 0.3, 0.25, 0.2, 0.15, 0.1), refine in (nothing, 0.08)
        shells = Shell(corners(), sec; edge_support_type = :pinned, interior_patches = patches(),
                       target_edge_length = h, refinement_edge_length = refine)
        @testset "h = $h, refinement = $refine" begin
            for (id, A) in expected
                @test _tagged_area(shells, id) ≈ A rtol = 1e-9
            end
            # The slab is still all there.
            @test sum(_tri_area, shells) ≈ 6.1 * 4.9 rtol = 1e-9
        end
    end

    @testset "patch cut by a hole" begin
        hole = [(3.0, 2.0), (4.0, 2.0), (4.0, 3.0), (3.0, 3.0)]
        p = ShellPatch(3.0, 2.5, 0.6, 0.4, stiff; id = :cut)      # left half in the hole
        for h in (0.3, 0.17)
            shells = Shell(corners(), sec; edge_support_type = :pinned, interior_patches = [p], holes = [hole],
                           target_edge_length = h)
            @test _tagged_area(shells, :cut) ≈ 0.3 * 0.4 rtol = 1e-9
        end
    end

    @testset "a constrained line through a patch" begin
        # A beam line across a column: both are split at the crossings.
        p = ShellPatch(3.0, 2.5, 0.6, 0.4, stiff; id = :col)
        line = [(1.0, 2.43), (5.0, 2.61)]
        for h in (0.3, 0.17), refine in (nothing, 0.08)
            shells = Shell(corners(), sec; edge_support_type = :pinned, interior_patches = [p],
                           interior_constrained_lines = [line],
                           target_edge_length = h, refinement_edge_length = refine)
            @test _tagged_area(shells, :col) ≈ 0.6 * 0.4 rtol = 1e-9
            # A line through a patch corner, running on into the patch.
            shells = Shell(corners(), sec; edge_support_type = :pinned, interior_patches = [p],
                           interior_constrained_lines = [[(1.4, 1.2), (4.0, 3.4)]],
                           target_edge_length = h, refinement_edge_length = refine)
            @test _tagged_area(shells, :col) ≈ 0.6 * 0.4 rtol = 1e-9
        end
    end

    @testset "nested patches: the smallest wins, in either order; a partial overlap throws" begin
        # User decision, 12 Dec 2026 (area D, A-65(a)). Before, the first listed won:
        # a column listed after its drop panel got the drop panel's section (0 area).
        col = ShellPatch(3.0, 2.5, 0.6, 0.4, stiff; id = :col)
        drop = ShellPatch(3.05, 2.45, 2.0, 1.6, stiff; id = :drop)
        for h in (0.3, 0.17), refine in (nothing, 0.08), ps in ([col, drop], [drop, col])
            shells = Shell(corners(), sec; edge_support_type = :pinned, interior_patches = ps,
                           target_edge_length = h, refinement_edge_length = refine)
            @test _tagged_area(shells, :col) ≈ 0.6 * 0.4 rtol = 1e-9
            @test _tagged_area(shells, :drop) ≈ 2.0 * 1.6 - 0.6 * 0.4 rtol = 1e-9
        end
        a = ShellPatch(3.0, 2.5, 0.6, 0.4, stiff; id = :a)
        b = ShellPatch(3.25, 2.65, 0.5, 0.5, stiff; id = :b)
        for ps in ([a, b], [b, a])
            @test_throws r"patches (a and b|b and a) overlap without one containing the other" Shell(
                corners(), sec; edge_support_type = :pinned, interior_patches = ps, target_edge_length = 0.3)
        end
        @test_throws "are the same polygon" Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 0.3,
            interior_patches = [a, ShellPatch(3.0, 2.5, 0.6, 0.4, stiff; id = :a2)])
        # Touching patches (a shared edge) are disjoint: each keeps its area.
        c = ShellPatch(3.6, 2.5, 0.6, 0.4, stiff; id = :c)
        shells = Shell(corners(), sec; edge_support_type = :pinned, interior_patches = [a, c], target_edge_length = 0.3)
        @test _tagged_area(shells, :a) ≈ 0.24 rtol = 1e-9
        @test _tagged_area(shells, :c) ≈ 0.24 rtol = 1e-9
    end
end
