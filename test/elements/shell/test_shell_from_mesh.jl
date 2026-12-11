#=
Barrel vault (Scordelis-Lo geometry) from mesh data
===================================================

Builds ShellTri3 elements directly on nodes from a points/triangles grid on the
cylinder, solves under uniform pressure and checks equilibrium and the sign of the
free-edge deflection.
=#

using Test
using Asap
using Unitful
using LinearAlgebra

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
# Test: Barrel Vault with manual node creation (traditional workflow)
# ============================================================================

@testset "Barrel Vault - Manual node workflow (comparison)" begin
    data = barrel_vault_mesh_data(n=4)
    
    # Traditional approach: create nodes manually with fixity
    nodes = Node[]
    tol = data.R / data.n / 100
    
    for (i, pt) in enumerate(data.points)
        x, y, z = pt
        pos = [x, y, z] .* u"m"
        
        # Determine fixity based on location
        dof = [true, true, true, true, true, true]  # start free
        
        # Rigid diaphragm at y=0
        if abs(y) < tol
            dof[[1, 3, 5]] .= false  # fix x, z, θy
        end
        # Symmetry at y=L/2
        if abs(y - data.L/2) < tol
            dof[[2, 4, 6]] .= false  # fix y, θx, θz
        end
        # Apex symmetry at x=0
        if abs(x) < tol
            dof[[1, 5, 6]] .= false  # fix x, θy, θz
        end
        
        node = Node(pos, :free)
        node.dof .= dof
        push!(nodes, node)
    end
    
    # Create shells directly
    section = ShellSection(0.25u"m", 4.32e8u"Pa", 0.001; ρ = 0.0u"kg/m^3")
    shells = ShellTri3[]
    
    for (i, j, k) in data.triangles
        push!(shells, ShellTri3(
            (nodes[i], nodes[j], nodes[k]),
            section.thickness * u"m",
            section.E * u"Pa",
            section.ν;
            ρ = section.ρ
        ))
    end
    
    # Load and solve (AreaLoad takes scalar pressure + direction)
    loads = [AreaLoad(shells, 90.0u"Pa"; direction=(0.0, 0.0, -1.0))]
    model = Model(nodes, shells, loads)
    solve!(model)
    assert_equilibrium(model)
    
    # Get result - find free edge node by position
    x_max = data.R * sin(data.θ_max)
    free_edge_node = nothing
    for node in nodes
        x = node.position[1]
        y = node.position[2]
        if abs(x - x_max) < tol && abs(y - data.L/2) < tol
            free_edge_node = node
            break
        end
    end
    @test free_edge_node !== nothing
    
    w_z_manual = free_edge_node.displacement[3]
    
    @info "Barrel vault (manual): w_z = $w_z_manual m at free edge"
    
    @test w_z_manual < 0
end
