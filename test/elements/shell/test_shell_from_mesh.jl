#=
Test Shell() creation from meshes
=================================

Tests the new Shell(mesh, section, supports) API for both:
1. raw points + triangles
2. Meshes.SimpleMesh (3D meshes)

Includes barrel vault benchmark to verify structural analysis works correctly.
=#

using Test
using Asap
using Unitful
using LinearAlgebra
import Meshes

# ============================================================================
# Helper: Create barrel vault mesh data
# ============================================================================

"""
Create barrel vault mesh as (points, triangles) arrays.

Geometry (Scordelis-Lo benchmark):
- R: Radius
- L: Length (uses L/2 with symmetry)
- θ_max: Arc angle in radians
- n: Mesh density
"""
function barrel_vault_mesh_data(; R=25.0, L=50.0, θ_max=40/360*2π, n=4)
    # Create grid of points on cylindrical surface
    points = NTuple{3, Float64}[]
    node_grid = Matrix{Int}(undef, n+1, n+1)
    
    idx = 0
    for j in 0:n
        for i in 0:n
            idx += 1
            θ = i/n * θ_max
            y = j/n * (L/2)
            x = R * sin(θ)
            z = R * (cos(θ) - 1)  # z=0 at apex
            push!(points, (x, y, z))
            node_grid[i+1, j+1] = idx
        end
    end
    
    # Create triangles (2 per grid cell)
    triangles = NTuple{3, Int}[]
    for j in 1:n
        for i in 1:n
            n1 = node_grid[i, j]
            n2 = node_grid[i+1, j]
            n3 = node_grid[i, j+1]
            n4 = node_grid[i+1, j+1]
            push!(triangles, (n1, n2, n4))
            push!(triangles, (n1, n4, n3))
        end
    end
    
    # Identify boundary nodes for BCs
    diaphragm_nodes = Int[]  # y ≈ 0
    symmetry_y_nodes = Int[]  # y ≈ L/2
    apex_nodes = Int[]  # x ≈ 0
    
    tol = R / n / 100
    for (i, pt) in enumerate(points)
        x, y, z = pt
        if abs(y) < tol
            push!(diaphragm_nodes, i)
        end
        if abs(y - L/2) < tol
            push!(symmetry_y_nodes, i)
        end
        if abs(x) < tol
            push!(apex_nodes, i)
        end
    end
    
    return (
        points = points,
        triangles = triangles,
        n = n,
        R = R,
        L = L,
        θ_max = θ_max,
        diaphragm_nodes = diaphragm_nodes,
        symmetry_y_nodes = symmetry_y_nodes,
        apex_nodes = apex_nodes,
        node_grid = node_grid
    )
end

# ============================================================================
# Test: Shell from raw points + triangles
# ============================================================================

@testset "Shell from raw points + triangles" begin
    
    @testset "Basic creation from tuples" begin
        # Simple flat mesh
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1.0, 0.0), (1.5, 1.0, 0.0)]
        triangles = [(1, 2, 3), (2, 4, 3)]
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        # Default: :xy_plane pins all nodes at z≈0
        shells = Shell(points, triangles, section)
        @test length(shells) == 2
        
        nodes = get_nodes(shells)
        @test length(nodes) == 4
        
        # All nodes should be pinned (z=0)
        @test all(n -> n.dof == [false, false, false, true, true, true], nodes)
    end
    
    @testset "Explicit support indices" begin
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1.0, 0.0)]
        triangles = [(1, 2, 3)]
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        # Only pin node 1
        shells = Shell(points, triangles, section, [1])
        nodes = get_nodes(shells)
        
        @test nodes[1].dof == [false, false, false, true, true, true]  # pinned
        @test nodes[2].dof == [true, true, true, true, true, true]     # free
        @test nodes[3].dof == [true, true, true, true, true, true]     # free
    end
    
    @testset "Support type :none" begin
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1.0, 0.0)]
        triangles = [(1, 2, 3)]
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        shells = Shell(points, triangles, section, :none)
        nodes = get_nodes(shells)
        
        # All nodes should be free
        @test all(n -> all(n.dof), nodes)
    end
    
    @testset "From matrix" begin
        # Points as 4×3 matrix
        points = [0.0 0.0 0.0; 1.0 0.0 0.0; 0.5 1.0 0.0; 1.5 1.0 0.0]
        triangles = [(1, 2, 3), (2, 4, 3)]
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        shells = Shell(points, triangles, section, [1, 2])
        @test length(shells) == 2
        
        nodes = get_nodes(shells)
        @test nodes[1].dof == [false, false, false, true, true, true]  # pinned
        @test nodes[2].dof == [false, false, false, true, true, true]  # pinned
        @test nodes[3].dof == [true, true, true, true, true, true]     # free
    end
    
    @testset "From vectors of vectors" begin
        points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]]
        triangles = [[1, 2, 3]]
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        shells = Shell(points, triangles, section)
        @test length(shells) == 1
        @test length(get_nodes(shells)) == 3
    end
    
    @testset "With unitful coordinates" begin
        points = [(0.0u"m", 0.0u"m", 0.0u"m"), (1.0u"m", 0.0u"m", 0.0u"m"), (0.5u"m", 1.0u"m", 0.0u"m")]
        triangles = [(1, 2, 3)]
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        shells = Shell(points, triangles, section)
        @test length(shells) == 1
        
        # Verify coordinates were converted correctly
        nodes = get_nodes(shells)
        @test nodes[1].position[1] ≈ 0.0
        @test nodes[2].position[1] ≈ 1.0
    end
    
    @testset "Plane support types" begin
        # Mesh with nodes at different z values
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.0, 1.0)]
        triangles = [(1, 2, 3)]
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        # :xy_plane should only pin z≈0
        shells = Shell(points, triangles, section, :xy_plane)
        nodes = get_nodes(shells)
        
        @test nodes[1].dof == [false, false, false, true, true, true]  # pinned (z=0)
        @test nodes[2].dof == [false, false, false, true, true, true]  # pinned (z=0)
        @test nodes[3].dof == [true, true, true, true, true, true]     # free (z=1)
        
        # :xz_plane should pin y≈0 (all nodes in this case)
        shells2 = Shell(points, triangles, section, :xz_plane)
        nodes2 = get_nodes(shells2)
        @test all(n -> n.dof == [false, false, false, true, true, true], nodes2)
    end
end

# ============================================================================
# Test: Shell from Meshes.SimpleMesh
# ============================================================================

@testset "Shell from Meshes.SimpleMesh" begin
    
    @testset "Basic creation" begin
        # Simple flat triangular mesh
        pts = [Meshes.Point(0.0, 0.0, 0.0),
               Meshes.Point(1.0, 0.0, 0.0),
               Meshes.Point(0.5, 1.0, 0.0),
               Meshes.Point(1.5, 1.0, 0.0)]
        
        conn = [Meshes.connect((1, 2, 3)), Meshes.connect((2, 4, 3))]
        mesh = Meshes.SimpleMesh(pts, conn)
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        # Default: :xy_plane pins all nodes at z≈0
        shells = Shell(mesh, section)
        @test length(shells) == 2
        
        nodes = get_nodes(shells)
        @test length(nodes) == 4
        
        # All nodes should be pinned (z=0)
        @test all(n -> n.dof == [false, false, false, true, true, true], nodes)
    end
    
    @testset "Explicit support indices" begin
        pts = [Meshes.Point(0.0, 0.0, 0.0),
               Meshes.Point(1.0, 0.0, 0.0),
               Meshes.Point(0.5, 1.0, 0.0)]
        
        conn = [Meshes.connect((1, 2, 3))]
        mesh = Meshes.SimpleMesh(pts, conn)
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        # Only pin node 1
        shells = Shell(mesh, section, [1])
        nodes = get_nodes(shells)
        
        @test nodes[1].dof == [false, false, false, true, true, true]  # pinned
        @test nodes[2].dof == [true, true, true, true, true, true]     # free
        @test nodes[3].dof == [true, true, true, true, true, true]     # free
    end
    
    @testset "Support type :none" begin
        pts = [Meshes.Point(0.0, 0.0, 0.0),
               Meshes.Point(1.0, 0.0, 0.0),
               Meshes.Point(0.5, 1.0, 0.0)]
        
        conn = [Meshes.connect((1, 2, 3))]
        mesh = Meshes.SimpleMesh(pts, conn)
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        shells = Shell(mesh, section, :none)
        nodes = get_nodes(shells)
        
        # All nodes should be free
        @test all(n -> all(n.dof), nodes)
    end
    
    @testset "Plane support types" begin
        # Mesh with nodes at different z values
        pts = [Meshes.Point(0.0, 0.0, 0.0),   # z=0
               Meshes.Point(1.0, 0.0, 0.0),   # z=0
               Meshes.Point(0.5, 0.0, 1.0)]   # z=1
        
        conn = [Meshes.connect((1, 2, 3))]
        mesh = Meshes.SimpleMesh(pts, conn)
        
        section = ShellSection(0.1u"m", 30e9u"Pa", 0.2; ρ = 0.0u"kg/m^3")
        
        # :xy_plane should only pin z≈0
        shells = Shell(mesh, section, :xy_plane)
        nodes = get_nodes(shells)
        
        @test nodes[1].dof == [false, false, false, true, true, true]  # pinned (z=0)
        @test nodes[2].dof == [false, false, false, true, true, true]  # pinned (z=0)
        @test nodes[3].dof == [true, true, true, true, true, true]     # free (z=1)
    end
end

# ============================================================================
