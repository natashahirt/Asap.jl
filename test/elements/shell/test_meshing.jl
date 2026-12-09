#=
Shell Creation Tests
====================

Tests for ShellSection, Shell(), mesh(), and get_nodes().
=#

using Test
using Asap
using Asap: DT  # Access DelaunayTriangulation through Asap
using Unitful
using LinearAlgebra

@testset "Shell Creation" begin
    
    @testset "ShellSection" begin
        @testset "Direct construction" begin
            sec = ShellSection(0.15u"m", 30u"GPa", 0.2; ρ=2400u"kg/m^3", name=:concrete)
            @test sec.thickness ≈ 0.15
            @test sec.E ≈ 30e9
            @test sec.ν ≈ 0.2
            @test sec.ρ ≈ 2400.0
            @test sec.name == :concrete
        end
        
        @testset "From ShellMaterial" begin
            mat = Asap.ShellMaterial(30u"GPa", 0.2; ρ=2400u"kg/m^3", name=:concrete)
            sec = ShellSection(0.2u"m", mat)
            @test sec.thickness ≈ 0.2
            @test sec.E ≈ 30e9
        end
        
        @testset "Inline Section Creation" begin
            # Presets removed - create sections inline
            sec_150 = ShellSection(0.15u"m", 30u"GPa", 0.2; ρ=2400u"kg/m^3", name=:concrete_150mm)
            sec_200 = ShellSection(0.20u"m", 30u"GPa", 0.2; ρ=2400u"kg/m^3", name=:concrete_200mm)
            @test sec_150.thickness ≈ 0.15
            @test sec_200.thickness ≈ 0.20
        end
    end
    
    @testset "mesh() - triangulation only" begin
        n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n2 = Node([2.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n3 = Node([2.0u"m", 2.0u"m", 0.0u"m"], :fixed)
        n4 = Node([0.0u"m", 2.0u"m", 0.0u"m"], :fixed)
        
        # Default n=4
        tri = mesh((n1, n2, n3, n4))
        @test tri isa DT.Triangulation
        
        # Custom n
        tri2 = mesh((n1, n2, n3, n4), 6)
        @test tri2 isa DT.Triangulation
    end
    
    @testset "Shell from corners" begin
        @testset "Default n=4" begin
            n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n2 = Node([2.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n3 = Node([1.0u"m", 2.0u"m", 0.0u"m"], :fixed)
            
            sec = ShellSection(0.15u"m", 30u"GPa", 0.2)
            shells = Shell((n1, n2, n3), sec)  # Default n=4
            
            @test length(shells) >= 1
            @test all(s.E ≈ 30e9 for s in shells)
        end
        
        @testset "Quad (auto-triangulated)" begin
            n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n2 = Node([4.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n3 = Node([4.0u"m", 3.0u"m", 0.0u"m"], :fixed)
            n4 = Node([0.0u"m", 3.0u"m", 0.0u"m"], :fixed)
            
            sec = ShellSection(0.15u"m", 30u"GPa", 0.2; ρ=2400u"kg/m^3")
            shells = Shell((n1, n2, n3, n4), sec)
            
            @test length(shells) >= 2
            @test all(s.ρ ≈ 2400.0 for s in shells)
        end
        
        @testset "Custom refinement" begin
            n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n2 = Node([1.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n3 = Node([1.0u"m", 1.0u"m", 0.0u"m"], :fixed)
            n4 = Node([0.0u"m", 1.0u"m", 0.0u"m"], :fixed)
            
            sec = ShellSection(0.15u"m", 30u"GPa", 0.2)
            
            shells_coarse = Shell((n1, n2, n3, n4), 2, sec)
            
            n1b = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n2b = Node([1.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n3b = Node([1.0u"m", 1.0u"m", 0.0u"m"], :fixed)
            n4b = Node([0.0u"m", 1.0u"m", 0.0u"m"], :fixed)
            
            shells_fine = Shell((n1b, n2b, n3b, n4b), 6, sec)
            
            @test length(shells_fine) > length(shells_coarse)
        end
        
        @testset "Custom element id" begin
            n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n2 = Node([1.0u"m", 0.0u"m", 0.0u"m"], :fixed)
            n3 = Node([1.0u"m", 1.0u"m", 0.0u"m"], :fixed)
            
            sec = ShellSection(0.1u"m", 30u"GPa", 0.2)
            shells = Shell((n1, n2, n3), sec; id=:floor_slab)
            
            @test all(s.id == :floor_slab for s in shells)
        end
    end
    
    @testset "Shell from external triangulation" begin
        points = [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]
        tri = DT.triangulate(points)
        
        sec = ShellSection(0.15u"m", 30u"GPa", 0.2)
        shells = Shell(tri, sec; z=3.0)
        
        @test length(shells) >= 1
        
        # Check z-coordinate of nodes
        nodes = get_nodes(shells)
        for node in nodes
            @test node.position[3] ≈ 3.0
        end
    end
    
    @testset "get_nodes" begin
        n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n2 = Node([2.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n3 = Node([2.0u"m", 2.0u"m", 0.0u"m"], :fixed)
        n4 = Node([0.0u"m", 2.0u"m", 0.0u"m"], :fixed)
        
        sec = ShellSection(0.15u"m", 30u"GPa", 0.2)
        shells = Shell((n1, n2, n3, n4), 3, sec)
        
        nodes = get_nodes(shells)
        
        # Should include corner nodes
        @test n1 in nodes
        @test n2 in nodes
        @test n3 in nodes
        @test n4 in nodes
        
        # Should have interior nodes too (for n=3)
        @test length(nodes) > 4
        
        # No duplicates
        @test length(nodes) == length(unique(nodes))
    end
    
    @testset "Integration with ShellModel" begin
        n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n2 = Node([2.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n3 = Node([2.0u"m", 2.0u"m", 0.0u"m"], :fixed)
        n4 = Node([0.0u"m", 2.0u"m", 0.0u"m"], :free)
        
        sec = ShellSection(0.15u"m", 30u"GPa", 0.2; ρ=2400u"kg/m^3")
        shells = Shell((n1, n2, n3, n4), sec)
        
        all_nodes = get_nodes(shells)
        loads = [AreaLoad(shells, 5.0u"kPa")]
        
        model = ShellModel(all_nodes, shells, loads)
        solve!(model)
        assert_equilibrium(model)
        
        # The free corner should deflect
        @test abs(n4.displacement[3]) > 0
    end
    
    @testset "Two-step workflow: mesh then Shell" begin
        n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n2 = Node([1.0u"m", 0.0u"m", 0.0u"m"], :fixed)
        n3 = Node([1.0u"m", 1.0u"m", 0.0u"m"], :fixed)
        n4 = Node([0.0u"m", 1.0u"m", 0.0u"m"], :fixed)
        
        # Step 1: Create triangulation
        tri = mesh((n1, n2, n3, n4), 3)
        
        # Step 2: Create shells from triangulation
        sec = ShellSection(0.15u"m", 30u"GPa", 0.2)
        shells = Shell(tri, sec; z=0.0)
        
        @test length(shells) >= 2
    end

    @testset "A hole is left out of the mesh" begin
        n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :free)
        n2 = Node([10.0u"m", 0.0u"m", 0.0u"m"], :free)
        n3 = Node([10.0u"m", 6.0u"m", 0.0u"m"], :free)
        n4 = Node([0.0u"m", 6.0u"m", 0.0u"m"], :free)
        sec = ShellSection(0.2u"m", 30u"GPa", 0.2)
        hole = [(4.0, 2.0), (6.0, 2.0), (6.0, 4.0), (4.0, 4.0)]
        shells = Shell((n1, n2, n3, n4), sec; target_edge_length = 1.0,
                       holes = [hole], edge_support_type = :free)
        @test sum(s.area for s in shells) ≈ 10 * 6 - 4 atol = 0.5
        for s in shells
            xs = [n.position[1] for n in s.nodes]
            ys = [n.position[2] for n in s.nodes]
            cx, cy = sum(xs) / 3, sum(ys) / 3
            @test !(4.0 < cx < 6.0 && 2.0 < cy < 4.0)
        end

        # A node already on the hole edge is the mesh node, not a second point.
        edge = Node([5.0u"m", 2.0u"m", 0.0u"m"], :free)
        shared = Shell((n1, n2, n3, n4), sec; target_edge_length = 1.0,
                       holes = [hole], interior_nodes = [edge], edge_support_type = :free)
        @test any(s -> edge in s.nodes, shared)
    end

    @testset "Corners must be level (S-2)" begin
        # Generated nodes take the corners' z; a sloped outline used to come out
        # as a kinked surface at the mean z. Every path refuses it now.
        sec = ShellSection(0.2, 30e9, 0.2)
        sloped() = [Node([0.0, 0, 0], :pinned), Node([8.0, 0, 0], :pinned),
                    Node([8.0, 6, 3], :pinned), Node([0.0, 6, 3], :pinned)]
        @test_throws ArgumentError Shell(sloped(), sec; target_edge_length = 0.5)          # structured
        @test_throws ArgumentError Shell(sloped(), 4, sec)                                   # grid (B)
        @test_throws ArgumentError Shell(sloped(), sec; target_edge_length = 0.5,
                                         refinement_edge_length = 0.25,
                                         refinement_targets = [Node([4.0, 3, 0], :free)])   # Ruppert (A)
        @test_throws ArgumentError VaultShell(sloped(), sec, (1.0, 0.0), 0.5)
        # within 1 mm is level; generated nodes sit at the mean
        near = [Node([0.0, 0, 3.0], :pinned), Node([8.0, 0, 3.0005], :pinned),
                Node([8.0, 6, 3.0], :pinned), Node([0.0, 6, 3.0005], :pinned)]
        @test all(nd -> nd.position[3] ≈ 3.00025 || any(nd === c for c in near),
                  get_nodes(Shell(near, sec; target_edge_length = 1.0)))
    end

    @testset "Outline must be a simple polygon (L-5)" begin
        # A vertex touching an edge and a collinear fold-back used to mesh; the
        # outline check now refuses them, as it does a crossing.
        sec = ShellSection(0.2, 30e9, 0.2)
        P(x, y) = Node([x, y, 0.0], :pinned)
        touching = [P(0, 0), P(4, 0), P(4, 4), P(2, 0), P(0, 4)]
        overlap = [P(0, 0), P(4, 0), P(2, 0), P(2, 3), P(0, 3)]
        bowtie = [P(0, 0), P(4, 4), P(4, 0), P(0, 4)]
        for c in (touching, overlap, bowtie)
            @test_throws ArgumentError Shell(c, sec; target_edge_length = 0.5)
        end
    end
end
