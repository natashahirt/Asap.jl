#=
Graded/Structured Mesh Tests
============================

Tests for target_edge_length, refinement_edge_length, and auto-detected
refinement targets.
=#

using Test
using Asap
using Asap: get_nodes   # internal (0067: not exported)
using Unitful
using Random

# ============================================================================
# Unit tests
# ============================================================================

@testset "Structured Mesh Generation" begin
    
    @testset "_t3blockx uniform" begin
        pts, conn = Asap._t3blockx(collect(range(0.0, 4.0, length = 5)), collect(range(0.0, 3.0, length = 4)))
        @test length(pts) == 5 * 4  # (4+1)*(3+1)
        @test length(conn) == 2 * 4 * 3  # 2 tri per cell
        
        # Check bounds
        @test minimum(p[1] for p in pts) ≈ 0.0
        @test maximum(p[1] for p in pts) ≈ 4.0
        @test minimum(p[2] for p in pts) ≈ 0.0
        @test maximum(p[2] for p in pts) ≈ 3.0
    end
    
    @testset "_t3blockx graded" begin
        xs = [0.0, 0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 4.0]
        ys = [0.0, 0.5, 1.0, 2.0, 3.0]
        pts, conn = Asap._t3blockx(xs, ys)
        @test length(pts) == length(xs) * length(ys)
        @test length(conn) == 2 * (length(xs)-1) * (length(ys)-1)
    end
    
    @testset "_uniform_spacing" begin
        sp = Asap._uniform_spacing(0.0, 6.0, 1.5)
        @test sp[1] ≈ 0.0
        @test sp[end] ≈ 6.0
        @test length(sp) == 5  # ceil(6/1.5) + 1
    end
    
    @testset "_is_rectangular" begin
        rect = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
        @test Asap._is_rectangular(rect) == true
        
        tri = [(0.0, 0.0), (4.0, 0.0), (2.0, 3.0)]
        @test Asap._is_rectangular(tri) == false
        
        non_rect = [(0.0, 0.0), (4.0, 0.0), (5.0, 3.0), (0.0, 3.0)]
        @test Asap._is_rectangular(non_rect) == false
    end
end

@testset "Shell with target_edge_length" begin
    sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
    
    @testset "Uniform structured mesh" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [6.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        
        shells = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned, target_edge_length=1.0)
        @test length(shells) > 0
        
        # Structured mesh on 6×4 with h=1.0 → 6*4 cells * 2 tri = 48
        @test length(shells) == 48
        
        # Corner nodes preserved
        nodes = get_nodes(shells)
        @test n1 in nodes
        @test n2 in nodes
    end
    
    @testset "Structured finer" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [4.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        
        shells_coarse = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned, target_edge_length=2.0)
        
        n1b = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2b = Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3b = Node(ustrip.(u"m", [4.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        n4b = Node(ustrip.(u"m", [0.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        
        shells_fine = Shell((n1b, n2b, n3b, n4b), sec; edge_support_type = :pinned, target_edge_length=0.5)
        
        @test length(shells_fine) > length(shells_coarse)
    end
    
    @testset "Non-rectangular falls back to Delaunay" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [3.0u"m", 3.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [1.0u"m", 4.0u"m", 0.0u"m"]), :pinned)
        
        shells = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned, target_edge_length=0.5)
        @test length(shells) > 0
        
        nodes = get_nodes(shells)
        @test n1 in nodes
    end
end

@testset "Shell with graded refinement" begin
    sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
    
    @testset "Rectangular + interior column" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [6.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        col = Node(ustrip.(u"m", [3.0u"m", 3.0u"m", 0.0u"m"]), :pinned)
        
        shells = Shell((n1, n2, n3, n4), sec;
            target_edge_length = 1.0,
            interior_nodes = [col],
            refinement_edge_length = 0.2,
            edge_support_type = :pinned
        )
        
        @test length(shells) > 48  # more than uniform 6×6 because of grading
        nodes = get_nodes(shells)
        @test col in nodes  # column node is structurally connected
    end
    
    @testset "Explicit refinement_targets" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [6.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        
        target_pt = Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :free)
        
        shells = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned,
            target_edge_length = 1.0,
            refinement_edge_length = 0.2,
            refinement_targets = [target_pt]
        )
        @test length(shells) > 0
    end
    
    @testset "Delaunay + refinement rings" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [4.0u"m", 5.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [1.0u"m", 5.0u"m", 0.0u"m"]), :pinned)
        col = Node(ustrip.(u"m", [3.0u"m", 2.5u"m", 0.0u"m"]), :pinned)
        
        shells_base = Shell((n1, n2, n3, n4), sec; target_edge_length=1.0,
            interior_nodes=[col], edge_support_type=:free)
        shells_refined = Shell(
            (Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
             Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
             Node(ustrip.(u"m", [4.0u"m", 5.0u"m", 0.0u"m"]), :pinned),
             Node(ustrip.(u"m", [1.0u"m", 5.0u"m", 0.0u"m"]), :pinned)),
            sec;
            target_edge_length = 1.0,
            interior_nodes = [Node(ustrip.(u"m", [3.0u"m", 2.5u"m", 0.0u"m"]), :pinned)],
            refinement_edge_length = 0.2,
            edge_support_type = :free
        )
        
        @test length(shells_refined) > length(shells_base)
    end
end

@testset "Auto-detect refinement targets" begin
    sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
    
    @testset "Supports are not targets; refinement with no target throws" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned)
        n3 = Node(ustrip.(u"m", [6.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        n4 = Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :pinned)
        
        # :auto takes interior nodes and patch centroids only (supports are not
        # targets, as the docstring says; this testset was named "Pinned corners
        # become targets" and passed only because a uniform mesh has > 48
        # triangles too). With nothing to refine around, the requested refinement
        # would do nothing, so it throws (B2 Gate A1, 15 Dec 2026); :none is the
        # uniform mesh.
        build(targets) = Shell((n1, n2, n3, n4), sec;
            target_edge_length = 1.0,
            refinement_edge_length = 0.2,
            refinement_targets = targets,
            edge_support_type = :pinned)
        @test_throws ArgumentError build(:auto)
        @test_throws ArgumentError build(Node[])
        # :none: the refinement size is unused, so any value gives the same mesh.
        sig(sh) = [Tuple(Tuple(nd.position) for nd in s.nodes) for s in sh]
        @test sig(build(:none)) == sig(Shell((n1, n2, n3, n4), sec; target_edge_length = 1.0,
            refinement_edge_length = 0.5, refinement_targets = :none, edge_support_type = :pinned))
    end
    
    @testset "Free edges — no corner refinement" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        n2 = Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :free)
        n3 = Node(ustrip.(u"m", [6.0u"m", 6.0u"m", 0.0u"m"]), :free)
        n4 = Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :free)
        col = Node(ustrip.(u"m", [3.0u"m", 3.0u"m", 0.0u"m"]), :pinned)
        
        # Free edges + interior column → only refine around column
        shells = Shell((n1, n2, n3, n4), sec;
            target_edge_length = 1.0,
            interior_nodes = [col],
            refinement_edge_length = 0.2,
            edge_support_type = :free
        )
        @test length(shells) > 0
        @test col in get_nodes(shells)
    end
end

@testset "Graded mesh: refinement and random polygons" begin
    sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)

    @testset "Refinement near a column adds elements" begin
        corners() = (Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
                     Node(ustrip.(u"m", [6.0u"m", 0.0u"m", 0.0u"m"]), :pinned),
                     Node(ustrip.(u"m", [6.0u"m", 6.0u"m", 0.0u"m"]), :pinned),
                     Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :pinned))
        col1 = Node(ustrip.(u"m", [3.0u"m", 3.0u"m", 0.0u"m"]), :pinned)
        shells_no_ref = Shell(corners(), sec;
            target_edge_length = 0.5,
            interior_nodes = [col1],
            edge_support_type = :pinned)
        col2 = Node(ustrip.(u"m", [3.0u"m", 3.0u"m", 0.0u"m"]), :pinned)
        shells_ref = Shell(corners(), sec;
            target_edge_length = 0.5,
            interior_nodes = [col2],
            refinement_edge_length = 0.1,
            edge_support_type = :pinned)
        # More triangles near the column. (The totals are no measure since both
        # meshes are Ruppert, the unrefined one at a uniform size: user, 13 Dec 2026, area D Q3; here
        # they happen to be equal.)
        near(s) = count(e -> hypot(sum(n.position[1] for n in e.nodes) / 3 - 3.0,
                                   sum(n.position[2] for n in e.nodes) / 3 - 3.0) < 0.5, s)
        @test near(shells_ref) > 1.5 * near(shells_no_ref)
    end

    @testset "Random convex polygon with random interior columns (seed 42)" begin
        rng = MersenneTwister(42)
        n_corners = rand(rng, 5:8)
        angles = sort!(rand(rng, n_corners) .* 2π)
        scale = 5.0 + rand(rng) * 10.0  # 5–15 m
        cx, cy = 7.0, 7.0
        corner_xs = cx .+ scale .* cos.(angles)
        corner_ys = cy .+ scale .* sin.(angles)
        corners = tuple([Node(ustrip.(u"m", [corner_xs[i]*u"m", corner_ys[i]*u"m", 0.0u"m"]), :pinned)
                         for i in 1:n_corners]...)
        # Random convex combinations of the corners are interior points.
        n_cols = rand(rng, 2:5)
        col_nodes = Node[]
        for _ in 1:n_cols
            w = rand(rng, n_corners); w ./= sum(w)
            push!(col_nodes, Node(ustrip.(u"m", [sum(w .* corner_xs)*u"m", sum(w .* corner_ys)*u"m", 0.0u"m"]), :pinned))
        end
        shells = Shell(corners, sec;
            target_edge_length = 1.0,
            interior_nodes = col_nodes,
            refinement_edge_length = 0.2,
            edge_support_type = :free)
        @test length(shells) > 0
        mesh_nodes = get_nodes(shells)
        for c in col_nodes
            @test c in mesh_nodes
        end
    end
end
