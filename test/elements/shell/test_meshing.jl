#=
Shell Creation Tests
====================

Tests for ShellSection, Shell(), and get_nodes().
=#

using Test
using Asap
using Asap: get_nodes   # internal (0067: not exported)
using Unitful
using LinearAlgebra

@testset "Shell Creation" begin
    
    @testset "ShellSection" begin
        sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400)
        @test sec.t == 0.15
        @test sec.m == 2400 * 0.15
        @test sec.A[1, 1] == 0.15 * 30e9 / (1 - 0.2^2)
        @test iszero(sec.B)
    end
    
    @testset "edge_support_type is required (A-268)" begin
        sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        c = [Node([x, y, 0.0], :free) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
        @test_throws ArgumentError Shell(c, sec; target_edge_length = 1.0)
        @test_throws "edge_support_type is required" Shell(c, sec; target_edge_length = 1.0)
        @test_throws "edge_support_type is required" Shell(c, 4, sec)
        # Given, the outline nodes take it.
        sh = Shell(c, sec; target_edge_length = 1.0, edge_support_type = :zfixed)
        @test all(nd -> nd.dof == (true, true, false, true, true, true),
                  (nd for s in sh for nd in s.nodes if nd.position[2] == 0.0 && 0.0 < nd.position[1] < 4.0))
    end

    @testset "edge_support_type mask: true = free, on exactly the outline nodes (A-789)" begin
        sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        mask = [false, true, true, true, false, false]    # symmetry normal to x: no Symbol says this
        on_edge(p) = min(abs(p[1]), abs(p[1] - 4.0), abs(p[2]), abs(p[2] - 3.0)) < 1e-9
        # no interior node: the structured path; with one: the Delaunay path
        for interior in (Node[], [Node([2.0, 1.5, 0.0], :free; id = :col)])
            c = [Node([x, y, 0.0], :fixed; id = :corner) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
            sh = Shell(c, sec; target_edge_length = 0.5, edge_support_type = mask, interior_nodes = interior)
            gen = [nd for nd in get_nodes(sh) if !any(k -> k === nd, c) && !any(k -> k === nd, interior)]
            edge = filter(nd -> on_edge(nd.position), gen)
            @test length(edge) >= 10
            @test all(nd -> nd.dof == (false, true, true, true, false, false), edge)
            @test all(nd -> all(nd.dof), filter(nd -> !on_edge(nd.position), gen))
            @test all(nd -> nd.dof == ntuple(_ -> false, 6), c)      # corners keep their own fixity
        end
        c = [Node([x, y, 0.0], :free) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
        @test_throws DimensionMismatch Shell(c, sec; target_edge_length = 1.0,
                                             edge_support_type = [false, true, true, true, false])
    end

    @testset "Shell from corners" begin
        @testset "Default n=4" begin
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3 = Node(ustrip.(u"m", [1.0u"m", 2.0u"m", 0.0u"m"]), :fixed)
            
            sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
            shells = Shell((n1, n2, n3), sec; edge_support_type = :pinned)  # Default n=4
            
            @test length(shells) >= 1
            @test all(s.section == sec for s in shells)
        end
        
        @testset "Quad (auto-triangulated)" begin
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3 = Node(ustrip.(u"m", [4.0u"m", 3.0u"m", 0.0u"m"]), :fixed)
            n4 = Node(ustrip.(u"m", [0.0u"m", 3.0u"m", 0.0u"m"]), :fixed)
            
            sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400)
            shells = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned)
            
            @test length(shells) >= 2
            @test all(s.section.m == 2400.0 * 0.15 for s in shells)
        end
        
        @testset "Custom refinement" begin
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3 = Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :fixed)
            n4 = Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :fixed)
            
            sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
            
            shells_coarse = Shell((n1, n2, n3, n4), 2, sec; edge_support_type = :pinned)
            
            n1b = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2b = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3b = Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :fixed)
            n4b = Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :fixed)
            
            shells_fine = Shell((n1b, n2b, n3b, n4b), 6, sec; edge_support_type = :pinned)
            
            @test length(shells_fine) > length(shells_coarse)
        end
        
        @testset "Custom element id" begin
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3 = Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :fixed)
            
            sec = ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 0.0)
            shells = Shell((n1, n2, n3), sec; edge_support_type = :pinned, id=:floor_slab)
            
            @test all(s.id == :floor_slab for s in shells)
        end
    end
    
    @testset "get_nodes" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :fixed)
        n4 = Node(ustrip.(u"m", [0.0u"m", 2.0u"m", 0.0u"m"]), :fixed)
        
        sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 0.0)
        shells = Shell((n1, n2, n3, n4), 3, sec; edge_support_type = :pinned)
        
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
    
    @testset "Integration with a shell-only Model" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :fixed)
        n4 = Node(ustrip.(u"m", [0.0u"m", 2.0u"m", 0.0u"m"]), :free)
        
        sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400)
        shells = Shell((n1, n2, n3, n4), sec; edge_support_type = :pinned)
        
        all_nodes = get_nodes(shells)
        loads = [AreaLoad(shells, ustrip(u"Pa", 5.0u"kPa"))]
        
        model = Model(all_nodes, shells, loads)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # The free corner should deflect
        @test abs(n4.displacement[3]) > 0
    end
    
    @testset "A hole is left out of the mesh" begin
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        n2 = Node(ustrip.(u"m", [10.0u"m", 0.0u"m", 0.0u"m"]), :free)
        n3 = Node(ustrip.(u"m", [10.0u"m", 6.0u"m", 0.0u"m"]), :free)
        n4 = Node(ustrip.(u"m", [0.0u"m", 6.0u"m", 0.0u"m"]), :free)
        sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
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
        edge = Node(ustrip.(u"m", [5.0u"m", 2.0u"m", 0.0u"m"]), :free)
        shared = Shell((n1, n2, n3, n4), sec; target_edge_length = 1.0,
                       holes = [hole], interior_nodes = [edge], edge_support_type = :free)
        @test any(s -> edge in s.nodes, shared)
    end

    @testset "Corners must be level (S-2)" begin
        # Generated nodes take the corners' z; a sloped outline used to come out
        # as a kinked surface at the mean z. Every path refuses it now.
        sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        sloped() = [Node([0.0, 0, 0], :pinned), Node([8.0, 0, 0], :pinned),
                    Node([8.0, 6, 3], :pinned), Node([0.0, 6, 3], :pinned)]
        @test_throws ArgumentError Shell(sloped(), sec; edge_support_type = :pinned, target_edge_length = 0.5)          # structured
        @test_throws ArgumentError Shell(sloped(), 4, sec; edge_support_type = :pinned)                                   # grid (B)
        @test_throws ArgumentError Shell(sloped(), sec; edge_support_type = :pinned, target_edge_length = 0.5,
                                         refinement_edge_length = 0.25,
                                         refinement_targets = [Node([4.0, 3, 0], :free)])   # Ruppert (A)
        # an interior Node off the corners' plane would kink the surface the same way
        flat() = [Node([0.0, 0, 0], :pinned), Node([8.0, 0, 0], :pinned),
                  Node([8.0, 6, 0], :pinned), Node([0.0, 6, 0], :pinned)]
        @test_throws ArgumentError Shell(flat(), 4, sec; edge_support_type = :pinned, interior_nodes = [Node([4.0, 3, 0.5], :free)])
        @test_throws ArgumentError Shell(flat(), sec; edge_support_type = :pinned, target_edge_length = 0.5,
                                         interior_nodes = [Node([4.0, 3, 0.5], :free)])
        # within 1 mm is level; generated nodes sit at the mean
        near = [Node([0.0, 0, 3.0], :pinned), Node([8.0, 0, 3.0005], :pinned),
                Node([8.0, 6, 3.0], :pinned), Node([0.0, 6, 3.0005], :pinned)]
        for shells in (Shell(near, sec; edge_support_type = :pinned, target_edge_length = 1.0),   # structured
                       Shell(near, 4, sec; edge_support_type = :pinned))                           # grid (B)
            @test all(nd -> nd.position[3] ≈ 3.00025 || any(nd === c for c in near), get_nodes(shells))
        end
    end

    @testset "Outline must be a simple polygon (L-5)" begin
        # A vertex touching an edge and a collinear fold-back used to mesh; the
        # outline check now refuses them, as it does a crossing.
        sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        P(x, y) = Node([x, y, 0.0], :pinned)
        touching = [P(0, 0), P(4, 0), P(4, 4), P(2, 0), P(0, 4)]
        overlap = [P(0, 0), P(4, 0), P(2, 0), P(2, 3), P(0, 3)]
        bowtie = [P(0, 0), P(4, 4), P(4, 0), P(0, 4)]
        for c in (touching, overlap, bowtie)
            @test_throws ArgumentError Shell(c, sec; edge_support_type = :pinned, target_edge_length = 0.5)
        end
    end
    # The keyword form takes `n` or `target_edge_length`, not both (0067 critic, 22 Dec 2026:
    # `n` was silently ignored under a 0.25 m default). Neither keeps the 0.25 m mesh.
    @testset "keyword n or target_edge_length" begin
        sec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400)
        rect() = (Node([0.0, 0.0, 0.0], :free), Node([4.0, 0.0, 0.0], :free),
                  Node([4.0, 3.0, 0.0], :free), Node([0.0, 3.0, 0.0], :free))
        pts(sh) = sort!(unique([nd.position for s in sh for nd in s.nodes]))
        sub8 = Shell(rect(), 8, sec; edge_support_type = :pinned)              # positional n = 8
        kw8 = Shell(rect(), sec; edge_support_type = :pinned, n = 8)
        @test length(kw8) == length(sub8) && pts(kw8) == pts(sub8)              # n is used
        h25 = Shell(rect(), nothing, sec; edge_support_type = :pinned, target_edge_length = 0.25)
        @test length(kw8) != length(h25)                                        # not the 0.25 m mesh
        none = Shell(rect(), sec; edge_support_type = :pinned)                  # neither: 0.25 m
        @test length(none) == length(h25) && pts(none) == pts(h25)
        h3 = Shell(rect(), sec; edge_support_type = :pinned, target_edge_length = 0.3)
        @test pts(h3) == pts(Shell(rect(), nothing, sec; edge_support_type = :pinned, target_edge_length = 0.3))
        @test_throws "both given" Shell(rect(), sec; edge_support_type = :pinned, n = 8, target_edge_length = 0.3)
        # the positional form too (0067: n was ignored under a given size); neither throws there
        @test_throws "both given" Shell(rect(), 8, sec; edge_support_type = :pinned, target_edge_length = 0.3)
        @test_throws "to size the mesh" Shell(rect(), nothing, sec; edge_support_type = :pinned)
        @test_throws "at least 1" Shell(rect(), 0, sec; edge_support_type = :pinned)
    end
end
