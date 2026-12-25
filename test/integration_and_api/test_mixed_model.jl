#=
Mixed Model Tests
=================

Tests for the unified Model architecture:
1. Type hierarchy verification
2. Constructor dispatch (frame-only, shell-only, mixed)
3. Processing and solving mixed models
4. Modal analysis with combined frame + shell mass
=#

using Test
using Asap
using Asap: all_elements, assemble_mass_matrix, has_frame_elements, has_shell_elements,
    intensities, is_mixed, n_elements   # internal (0067: not exported)
using LinearAlgebra
using SparseArrays
using Unitful

@testset "Model Constructor Dispatch" begin
    
    @testset "Frame-only Model" begin
        # Create simple frame structure
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [3.0u"m", 0.0u"m", 0.0u"m"]), :free)
        
        sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 0.001, Iy = 0.001, J = 0.002, ρ = 7850
        )
        
        beam = Asap.Element(n1, n2, sec)
        load = Asap.NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))
        
        # Create Model with frame elements only
        model = Model([n1, n2], [beam], [load])
        
        @test model isa Model
        @test has_frame_elements(model)
        @test !has_shell_elements(model)
        @test !is_mixed(model)
        @test model.nFrameElements == 1
        @test model.nShellElements == 0
        
        # Should be able to process and solve
        process!(model)
        @test model._processed == true
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        @test model.u[n2.globalID[3]] < 0  # Negative z displacement (downward)
    end
    
    @testset "Shell-only Model" begin
        # Create simple shell structure
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Asap.Node(ustrip.(u"m", [0.5u"m", 1.0u"m", 0.0u"m"]), :free)
        
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :test)
        load = Asap.NodeForce(n3, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))
        
        # Create Model with shell elements only
        model = Model([n1, n2, n3], [shell], [load])
        
        @test model isa Model
        @test !has_frame_elements(model)
        @test has_shell_elements(model)
        @test !is_mixed(model)
        @test model.nFrameElements == 0
        @test model.nShellElements == 1
        
        # Should be able to process and solve
        process!(model)
        @test model._processed == true
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        @test model.u[n3.globalID[3]] < 0  # Negative z displacement
    end
    
    @testset "Mixed Frame+Shell Model" begin
        # Create a simple 2D structure: beam + shell triangle sharing a node
        # All in the XZ plane for simplicity
        #
        #        n2 ---- n3
        #       / \
        #  n1 -/   \- shell (n1, n2, n3) in XZ plane
        #
        #  Plus a beam from n4 (pinned) to n2
        
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)  # Shared node
        n3 = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 1.0u"m"]), :free)  # Shell tip
        n4 = Asap.Node(ustrip.(u"m", [-1.0u"m", 0.0u"m", 0.0u"m"]), :fixed) # Beam start
        
        # Beam from n4 to n2
        beam_sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 0.001, Iy = 0.001, J = 0.002, ρ = 7850
        )
        beam = Asap.Element(n4, n2, beam_sec)
        
        # Shell triangle (n1, n2, n3) - in XZ plane with normal along +Y
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :shell)
        
        load = Asap.NodeForce(n3, ustrip.(u"N", [0.0u"N", 0.0u"N", -10000.0u"N"]))
        
        # Create mixed model
        model = Model([n1, n2, n3, n4], [beam], [shell], [load])
        
        @test model isa Model
        @test has_frame_elements(model)
        @test has_shell_elements(model)
        @test is_mixed(model)
        @test model.nFrameElements == 1
        @test model.nShellElements == 1
        
        # All elements accessor
        all_elems = all_elements(model)
        @test length(all_elems) == 2
        @test n_elements(model) == 2
        
        # Process and solve
        process!(model)
        @test model._processed == true
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # n3 should deflect down (negative z) due to load
        @test model.u[n3.globalID[3]] < 0
    end
    
end

@testset "Modal Analysis on Mixed Model" begin
    
    @testset "Simple mixed model mass assembly" begin
        # Simple structure to test mass assembly: beam + shell sharing nodes
        # Horizontal beam in X direction, horizontal shell in XY plane
        
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Fixed
        n2 = Asap.Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)   # Shared: beam end + shell corner
        n3 = Asap.Node(ustrip.(u"m", [2.0u"m", 1.0u"m", 0.0u"m"]), :free)   # Shell corner
        n4 = Asap.Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :fixed)  # Fixed shell corner
        
        # Steel beam
        ρ_steel = 7850.0  # kg/m³
        A_beam = 0.01  # m²
        L_beam = 2.0  # m
        
        beam_sec = Asap.Section(;
            A = A_beam, E = 200e9, G = 80e9,
            Iz = 1e-4, Iy = 1e-4, J = 2e-4, ρ = ustrip(u"kg/m^3", ρ_steel*u"kg/m^3")
        )
        beam = Asap.Element(n1, n2, beam_sec)
        
        # Shell (horizontal)
        ρ_shell = 7850.0  # kg/m³
        t_shell = 0.01  # m
        shell_area = 2.0 * 1.0  # m² (2x1 rectangle as two triangles)
        
        # Only use one shell triangle: (n1, n2, n3) or (n1, n3, n4)
        # Use just (n2, n3, n4) to avoid overlapping with fixed nodes
        shell = Asap.ShellTri3((n2, n3, n4), ShellSection(; t = t_shell, E = 200e9, ν = 0.3, ρ = ρ_shell); id = :shell)
        
        # Actual shell area = 0.5 * 2 * 1 = 1 m²
        actual_shell_area = 0.5 * 2.0 * 1.0
        
        # Expected masses
        beam_mass = ρ_steel * A_beam * L_beam  # 7850 * 0.01 * 2 = 157 kg
        shell_mass = ρ_shell * actual_shell_area * t_shell  # 7850 * 1 * 0.01 = 78.5 kg
        total_mass = beam_mass + shell_mass
        
        # Create and process model
        loads = Asap.AbstractLoad[]
        model = Model([n1, n2, n3, n4], [beam], [shell], loads)
        process!(model)
        
        # Assemble mass matrix
        M = zeros(model.nDOFs, model.nDOFs)
        Asap.assemble_mass_matrix!(M, model; type=Asap.MASS_LUMPED)
        
        # Sum diagonal masses for first DOF of each node (u direction)
        u_dofs = [6*(i-1)+1 for i in 1:length(model.nodes)]
        computed_mass = sum(M[i, i] for i in u_dofs)
        
        @info "Mixed model mass" beam_mass shell_mass total_mass computed_mass
        
        # Mass should be approximately correct (beam uses consistent/lumped distribution)
        @test computed_mass > 0.5 * total_mass  # At least half of total mass
        @test computed_mass < 1.5 * total_mass  # No more than 1.5x total mass
        
        # Modal analysis should work
        result = modal_analysis(model; n_modes=4, mass_type=Asap.MASS_LUMPED)
        
        @test result isa Asap.ModalResult
        @test length(result.omegas) >= 1
        @test all((result.omegas ./ (2π)) .> 0)
        
        @info "Mixed model modal" f1=(result.omegas ./ (2π))[1]
        
        # MASS_CONSISTENT_NO_ROTATION is for frames only: the shell throws
        # at mass assembly, before any eigensolve (A-21).
        @test_throws ArgumentError assemble_mass_matrix(model; type=Asap.MASS_CONSISTENT_NO_ROTATION)
        @test_throws ArgumentError modal_analysis(model; n_modes=4, mass_type=Asap.MASS_CONSISTENT_NO_ROTATION)
    end
    
end

@testset "Model copies the caller's load vector; element vectors are fixed (A-50 critic; 0060 decision 4)" begin
    # Assigning `model.loads` copies the caller's vector into the model's container
    # (proposal 0060, decision 4: copy on entry; it used to store the vector itself), so a
    # load pushed into the caller's vector afterwards is not in the model, and one pushed
    # into `model.loads` is. Cantilever tip under 1000 N end loads: uz = n P L^3 / (3 E I)
    # (Euler-Bernoulli, exact at the node).
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([3.0, 0.0, 0.0], :free)
    sec = Section(; A = 1e-2, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0)
    e = Element(n1, n2, sec)
    m = Model([n1, n2], [e], [NodeForce(n2, [0.0, 0.0, -1000.0])])
    Asap._first_order_state!(m, "test")
    v = Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1000.0])]
    m.loads = v
    @test m.loads !== v && m.loads == v
    push!(v, NodeForce(n2, [0.0, 0.0, -1000.0]))
    update!(m; loads_only = true)
    Asap._first_order_state!(m, "test")
    @test m.u[n2.globalID[3]] ≈ -1 * 1000.0 * 3.0^3 / (3 * 200e9 * 1e-4)
    push!(m.loads, NodeForce(n2, [0.0, 0.0, -1000.0]))
    update!(m; loads_only = true)
    Asap._first_order_state!(m, "test")
    @test m.u[n2.globalID[3]] ≈ -2 * 1000.0 * 3.0^3 / (3 * 200e9 * 1e-4)

    # The element vectors are `const` fields: assigning one fails loudly (`push!` works).
    @test_throws ErrorException m.frame_elements = Element[e]
    @test_throws ErrorException m.shell_elements = ShellTri3[]
end

@testset "make_ids!" begin
    
    @testset "make_ids! numbers frame-only and shell-only models" begin
        # frame-only
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [3.0u"m", 0.0u"m", 0.0u"m"]), :free)
        sec = Asap.Section(; A = 0.01, E = 200e9, G = 80e9,
                          Iz = 0.001, Iy = 0.001, J = 0.002, ρ = 7850)
        beam = Asap.Element(n1, n2, sec)
        
        frame_model = Model([n1, n2], [beam], Asap.AbstractLoad[])
        Asap.make_ids!(frame_model)
        @test n1.nodeID == 1
        @test n2.nodeID == 2
        @test beam.elementID == 1
        
        # shell-only
        s1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        s2 = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        s3 = Asap.Node(ustrip.(u"m", [0.5u"m", 1.0u"m", 0.0u"m"]), :free)
        shell = Asap.ShellTri3((s1, s2, s3), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 0.0); id = :test)
        
        shell_model = Model([s1, s2, s3], [shell], Asap.AbstractLoad[])
        Asap.make_ids!(shell_model)
        @test s1.nodeID == 1
        @test s2.nodeID == 2
        @test s3.nodeID == 3
        @test shell.elementID == 1
    end
    
end

@testset "AreaLoad Integration" begin
    
    @testset "AreaLoad in Model pipeline" begin
        # Test that AreaLoad properly populates model._P
        # Shell lies in XY plane with two edges fixed for stability
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Pinned
        n2 = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Pinned (stable edge)
        n3 = Asap.Node(ustrip.(u"m", [0.5u"m", 1.0u"m", 0.0u"m"]), :free)   # Tip - free to deflect
        
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :plate)
        
        # Apply 1000 Pa downward pressure
        pressure = 1000.0u"Pa"
        load = Asap.AreaLoad(shell, ustrip(u"Pa", pressure); direction=(0.0, 0.0, -1.0))
        
        # Create shell-only Model
        model = Model([n1, n2, n3], [shell], [load])
        
        # Process (should populate P)
        process!(model)
        
        # Expected: total force = pressure × area, distributed to 3 nodes
        expected_total_force = -1000.0 * shell.area
        
        # Check that P vector contains the loads at correct DOFs
        # Z-direction is DOF 3 for each node (indices 3, 9, 15 for 6-DOF nodes)
        z_dofs = [n.globalID[3] for n in model.nodes]
        actual_total_force = sum(model._P[z_dofs])
        
        @test actual_total_force ≈ expected_total_force rtol=1e-10
        
        # Each node should have 1/3 of total load
        for node in model.nodes
            z_dof = node.globalID[3]
            expected_per_node = expected_total_force / 3
            @test model._P[z_dof] ≈ expected_per_node rtol=1e-10
        end
        
        # Solve should work
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Free node should deflect down
        @test model.u[n3.globalID[3]] < 0
    end
    
    @testset "AreaLoad in mixed Model" begin
        # Test AreaLoad works when there are also frame elements
        # Simple supported shell with a cantilever beam attached
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Shell corner - fixed
        n2 = Asap.Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Shell corner - fixed
        n3 = Asap.Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :free)   # Shell tip
        n4 = Asap.Node(ustrip.(u"m", [2.0u"m", -1.0u"m", 0.0u"m"]), :free)  # Cantilever beam tip
        
        # Beam from fixed n2 to free n4 (cantilever)
        sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 0.001, Iy = 0.001, J = 0.002, ρ = 7850
        )
        beam = Asap.Element(n2, n4, sec)
        
        # Shell triangle with base fixed
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :plate)
        
        # Surface load on shell
        surface_load = Asap.AreaLoad(shell, ustrip(u"Pa", 1000.0u"Pa"); direction=(0.0, 0.0, -1.0))
        
        # Point load at cantilever tip
        point_load = Asap.NodeForce(n4, ustrip.(u"N", [0.0u"N", 0.0u"N", -5000.0u"N"]))
        
        model = Model([n1, n2, n3, n4], [beam], [shell], [surface_load, point_load])
        process!(model)
        
        # Check surface load contribution (should be in P for shell nodes)
        expected_surface_force = -1000.0 * shell.area
        
        # Sum Z-forces on shell nodes
        shell_z_dofs = [n.globalID[3] for n in shell.nodes]
        surface_force = sum(model._P[shell_z_dofs])
        @test surface_force ≈ expected_surface_force rtol=1e-10
        
        # Point load should also be in P
        @test model._P[n4.globalID[3]] ≈ -5000.0 rtol=1e-10
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Free nodes should deflect down
        @test model.u[n3.globalID[3]] < 0  # Shell tip
        @test model.u[n4.globalID[3]] < 0  # Cantilever tip
    end
    
    @testset "Multiple AreaLoads" begin
        # Test multiple surface loads on different shells
        # Simple supported square slab made of two triangles
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Corner - fixed
        n2 = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Corner - fixed
        n3 = Asap.Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :fixed)  # Corner - fixed
        n4 = Asap.Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :free)   # Corner - free to deflect
        
        # Two adjacent triangular shells forming a square
        shell1 = Asap.ShellTri3((n1, n2, n4), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :shell1)
        shell2 = Asap.ShellTri3((n1, n4, n3), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :shell2)
        
        # Different pressures on each
        load1 = Asap.AreaLoad(shell1, ustrip(u"Pa", 1000.0u"Pa"); direction=(0.0, 0.0, -1.0))
        load2 = Asap.AreaLoad(shell2, ustrip(u"Pa", 2000.0u"Pa"); direction=(0.0, 0.0, -1.0))
        
        model = Model([n1, n2, n3, n4], Asap.FrameElement[], [shell1, shell2], [load1, load2])
        process!(model)
        
        # Total force should be sum of both shell loads
        expected_total = -1000.0 * shell1.area - 2000.0 * shell2.area
        
        z_dofs = [n.globalID[3] for n in model.nodes]
        actual_total = sum(model._P[z_dofs])
        
        @test actual_total ≈ expected_total rtol=1e-10
        
        # n1 and n4 are shared by both shells
        # n1: 1/3 of shell1 + 1/3 of shell2
        expected_n1 = (-1000.0 * shell1.area + -2000.0 * shell2.area) / 3
        @test model._P[n1.globalID[3]] ≈ expected_n1 rtol=1e-10
        
        # n4 is also shared by both shells
        expected_n4 = (-1000.0 * shell1.area + -2000.0 * shell2.area) / 3
        @test model._P[n4.globalID[3]] ≈ expected_n4 rtol=1e-10
        
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        @test model.u[n4.globalID[3]] < 0  # Free corner deflects down
    end
    
end

"""
Statics at the only support `root` (exact for any element): its reaction balances the
applied nodal forces `forces` (pairs (node, F), N) and their moment about `root`, to
1e-9 relative (register A-44, design note docs/mitc3plus_plan.md §9.2).
"""
function _root_statics(root, forces)
    F = sum(f for (_, f) in forces)
    M = sum(cross(collect(nd.position) .- collect(root.position), f) for (nd, f) in forces)
    @test norm(root.reaction[1:3] .+ F) <= 1e-9 * norm(F)
    @test norm(root.reaction[4:6] .+ M) <= 1e-9 * norm(M)
end

"""
Edge-attached shell on a cantilever (register A-44, note §9.2 item 2): beam n1 (root,
fixed) → nA (x = Lf) → nB (x = Lf + a), triangle (nA, nB, nC) on the beam's last
segment, nC = (Lf + a/2, c, 0); `kind` :point (10 kN down at nC), :area (the same
total as a pressure on the triangle, pA/3 per node) or :panel (the point load on a
two-triangle panel nA, nB, nD, nC with nD = (Lf + a, c, 0)). Returns the model, nodes
and the closed-form values.

Closed form (Euler–Bernoulli, exact for the frame element): the shell is stiff, so it
and the segment nA–nB move as one rigid body; the flexible cantilever 0–Lf carries the
resultant P at (xR, yR): end shear P, end moment M = P (xR − Lf) about y, torque
T = P yR about x. w_A = P Lf³/(3EI) + M Lf²/(2EI), θ_A = P Lf²/(2EI) + M Lf/(EI),
φ_A = T Lf/(GJ); at the tip nB: w_B = w_A + θ_A a, θy_B = θ_A.

Torsion. The whole torque T reaches the root through segment 0–A whatever path it takes
from the load to the beam (statics: segment A–B ends free at nB), so θx_A = −φ_A exactly
for the Euler–Bernoulli frame element. Not so at nB: θx_B = θx_A − T_B a/(GJ), where
T_B is the part of T that the shell passes into the beam at nB rather than at nA. That
split is set by how stiffly the shell ties θx at nA to θx at nB. One MITC3+ triangle
ties them only through its in-plane twisting mode, whose stiffness is O(d²) in the
tying distance d = `MITC3PLUS_D` ([2014] Fig. 4, note §1.1; λ₇/λmax = 3.8e-9 here), so
T_B has no hand closed form: measured θx_B = −1.953e-3 against θx_A = −1.875e-3 for the
point load, i.e. T_B = GJ·Δθ/a ≈ 1.25e3 N·m ≈ 12.5 % of T (8 Dec 2026). For one
triangle only θx_A is asserted. A two-triangle panel holds the twist (each triangle
shares an edge with the other), the panel rotates rigidly and θx_B = θx_A = −φ_A: that
is the :panel fixture, window 1 % (written before the run).
Shell stiffness (estimate, ENGINEERING JUDGMENT): a plate strip cantilevered from
nA–nB to nC, length c = 1 m, mean width a/2 = 0.5 m, t = 0.5 m, E = 2e13 Pa, ν = 0.3:
D = E t³/(12(1−ν²)) = 2.3e11 N·m, compliance c³/(3 D a/2) + c/(κ G t a/2) ≈ 3.5e-12 m/N,
against the beam's (Lf + a)³/(3EI) = 1.1e-6 m/N: ratio 3e-6 ≤ 1e-3. Window 1 % (note
§9.2, ENGINEERING JUDGMENT).
"""
function _edge_attached_cantilever(kind::Symbol)
    Lf, a, c = 3.0, 1.0, 1.0
    E, G, I, J = 200e9, 80e9, 1e-4, 2e-4
    P = 1e4
    n1 = Asap.Node([0.0, 0.0, 0.0], :fixed)
    nA = Asap.Node([Lf, 0.0, 0.0], :free)
    nB = Asap.Node([Lf + a, 0.0, 0.0], :free)
    nC = Asap.Node([Lf + a / 2, c, 0.0], :free)
    sec = Asap.Section(; A = 0.01, E = E, G = G, Iz = I, Iy = I, J = J, ρ = 7850.0)
    beams = [Asap.Element(n1, nA, sec), Asap.Element(nA, nB, sec)]
    shell = Asap.ShellTri3((nA, nB, nC), ShellSection(; t = 0.5, E = 2e13, ν = 0.3, ρ = 0.0); id = :slab)
    nodes, shells = [n1, nA, nB, nC], [shell]
    if kind === :panel
        nD = Asap.Node([Lf + a, c, 0.0], :free)
        push!(nodes, nD)
        push!(shells, Asap.ShellTri3((nB, nD, nC), ShellSection(; t = 0.5, E = 2e13, ν = 0.3, ρ = 0.0); id = :slab))
    end
    if kind === :point || kind === :panel
        loads = AbstractLoad[Asap.NodeForce(nC, [0.0, 0.0, -P])]
        forces = [(nC, [0.0, 0.0, -P])]
        xR, yR = Lf + a / 2, c
    elseif kind === :area
        A = a * c / 2
        p = P / A
        loads = AbstractLoad[Asap.AreaLoad([shell], p; direction = (0.0, 0.0, -1.0))]
        forces = [(nd, [0.0, 0.0, -p * A / 3]) for nd in (nA, nB, nC)]
        xR, yR = (Lf + Lf + a + Lf + a / 2) / 3, c / 3
    else
        throw(ArgumentError("kind must be :point, :area or :panel, got :$kind"))
    end
    model = Model(nodes, beams, shells, loads)
    Asap._first_order_state!(model, "test")
    M = P * (xR - Lf)
    wA = P * Lf^3 / (3E * I) + M * Lf^2 / (2E * I)
    θA = P * Lf^2 / (2E * I) + M * Lf / (E * I)
    φA = P * yR * Lf / (G * J)
    return (; model, n1, nA, nB, nC, forces, wB = wA + θA * a, θA, φA)
end

@testset "Shell-Beam Load Transfer" begin
    
    @testset "Shell load transfers to cantilever beam" begin
        # Cantilever beam with shell attached at free end
        # Beam: n1 (fixed) → n2 (free)  
        # Shell: triangle at beam tip, one edge along beam
        #
        #            n3 (free)
        #           /|
        #    shell / |
        #         /  |
        #   n1 ══n2──n4   
        #  fixed  └─ beam end, shared by shell
        
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Cantilever root
        n2 = Asap.Node(ustrip.(u"m", [3.0u"m", 0.0u"m", 0.0u"m"]), :free)   # Beam tip / shell corner
        n3 = Asap.Node(ustrip.(u"m", [3.0u"m", 0.0u"m", 1.0u"m"]), :free)   # Shell tip (above)
        n4 = Asap.Node(ustrip.(u"m", [3.0u"m", 1.0u"m", 0.0u"m"]), :free)   # Shell corner
        n5 = Asap.Node(ustrip.(u"m", [3.0u"m", 0.5u"m", 0.5u"m"]), :free)   # midpoint of n4–n3
        
        # Cantilever beam
        beam_sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 1e-4, Iy = 1e-4, J = 2e-4, ρ = 7850
        )
        beam = Asap.Element(n1, n2, beam_sec)
        
        # Shell attached to beam end (shares n2)
        # Shell in YZ plane at x=3
        # Two triangles (split at n5): a lone ShellTri3 has a spurious zero-energy mode
        # (Register A-41(c)) that strict mechanism detection refuses (A-10).
        shells = [Asap.ShellTri3((n2, n4, n5), ShellSection(; t = 0.05, E = 200e9, ν = 0.3, ρ = 7850.0); id = :shell),
                  Asap.ShellTri3((n2, n5, n3), ShellSection(; t = 0.05, E = 200e9, ν = 0.3, ρ = 7850.0); id = :shell)]
        
        # Apply load at shell tip (n3) - should transfer through n2 to beam
        P_applied = 10000.0  # N
        load = Asap.NodeForce(n3, ustrip.(u"N", [0.0u"N", 0.0u"N", -P_applied*u"N"]))
        
        model = Model([n1, n2, n3, n4, n5], [beam], shells, [load])
        process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        Asap.post_process!(model)
        
        beam_forces = beam.forces
        
        # Beam should have non-zero forces (load transfers through shell to beam)
        @test !all(beam_forces .≈ 0.0)
        @test norm(beam_forces) > 1.0  # Meaningful forces
        
        # n2 (beam tip) should deflect
        @test model.u[n2.globalID[3]] != 0.0

        # Statics (exact): the root reaction balances the load and its moment.
        _root_statics(n1, [(n3, [0.0, 0.0, -P_applied])])
        
        @info "Shell-beam transfer (cantilever)" beam_forces_norm=norm(beam_forces) u_n2_z=model.u[n2.globalID[3]] u_n3_z=model.u[n3.globalID[3]]
    end
    
    @testset "Slab on beam - beam develops forces from deflection" begin
        # Key insight: when beam nodes are pinned, beam has zero displacement
        # → zero internal forces from K*u. Need beam to deflect!
        #
        # Setup: Cantilever beam supporting a triangular shell slab
        #   n1 (fixed) ═══ n2 (free) ─── n3 (free)
        #                    \          /
        #                     \ shell  /
        #                      \      /
        #                       \    /
        #                        \  /
        #                         n4 (tip, free)
        
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Cantilever root
        n2 = Asap.Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :free)   # Beam tip / shell edge
        n3 = Asap.Node(ustrip.(u"m", [4.0u"m", 2.0u"m", 0.0u"m"]), :free)   # Shell edge
        n4 = Asap.Node(ustrip.(u"m", [6.0u"m", 1.0u"m", 0.0u"m"]), :free)   # Shell tip (loaded)
        n5 = Asap.Node(ustrip.(u"m", [5.0u"m", 1.5u"m", 0.0u"m"]), :free)   # midpoint of n3–n4
        
        # Strong beam
        beam_sec = Asap.Section(;
            A = 0.02, E = 200e9, G = 80e9,
            Iz = 5e-4, Iy = 5e-4, J = 1e-3, ρ = 7850
        )
        beam = Asap.Element(n1, n2, beam_sec)
        
        # Shell slab (triangular, shares n2 with beam)
        # Two triangles (split at n5): a lone ShellTri3 has a spurious zero-energy mode
        # (Register A-41(c)) that strict mechanism detection refuses (A-10).
        shells = [Asap.ShellTri3((n2, n3, n5), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 2400.0); id = :slab),
                  Asap.ShellTri3((n2, n5, n4), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 2400.0); id = :slab)]
        
        # Surface load on shell
        pressure = 5000.0  # Pa
        load = Asap.AreaLoad(shells, ustrip(u"Pa", pressure*u"Pa"); direction=(0.0, 0.0, -1.0))
        
        model = Model([n1, n2, n3, n4, n5], [beam], shells, [load])
        process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        Asap.post_process!(model)
        
        beam_forces = beam.forces
        total_load = pressure * sum(s.area for s in shells)
        
        # Beam tip (n2) should deflect down from shell load
        @test model.u[n2.globalID[3]] < 0  # Negative Z (downward)
        
        # Beam should develop internal forces
        @test !all(beam_forces .≈ 0.0)
        @test norm(beam_forces) > 1.0

        # Statics (exact): pA/3 at each shell node (consistent load, design note
        # docs/mitc3plus_plan.md §3.3); the root reaction balances it and its moment.
        _root_statics(n1, [(nd, [0.0, 0.0, -pressure * s.area / 3]) for s in shells for nd in s.nodes])
        
        @info "Slab on cantilever beam" total_load u_n2_z=model.u[n2.globalID[3]] beam_forces_norm=norm(beam_forces)
    end
    
    @testset "Compare: with vs without shell stiffness" begin
        # Test that shell stiffness actually affects the beam behavior
        # If shell has high stiffness, it will act more like a rigid slab
        # If shell has low stiffness, more load transfers directly to beam nodes
        
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
        n3 = Asap.Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :free)
        
        beam_sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 1e-4, Iy = 1e-4, J = 2e-4, ρ = 7850
        )
        beam = Asap.Element(n1, n2, beam_sec)
        
        # Apply load at n3 (shell tip)
        load = Asap.NodeForce(n3, ustrip.(u"N", [0.0u"N", 0.0u"N", -10000.0u"N"]))
        
        # Case 1: Thin (flexible) shell
        shell_thin = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = 0.001, E = 200e9, ν = 0.3, ρ = 7850.0); id = :thin)
        model_thin = Model([n1, n2, n3], [beam], [shell_thin], [load])
        process!(model_thin)
        Asap._first_order_state!(model_thin, "test")
        assert_equilibrium(model_thin)
        Asap.post_process!(model_thin)
        u_thin = model_thin.u[n3.globalID[3]]
        forces_thin = copy(beam.forces)
        
        # Need to create new nodes for second model (they store state)
        n1b = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2b = Asap.Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
        n3b = Asap.Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :free)
        beam_thick = Asap.Element(n1b, n2b, beam_sec)
        load_thick = Asap.NodeForce(n3b, ustrip.(u"N", [0.0u"N", 0.0u"N", -10000.0u"N"]))
        
        # Case 2: Thick (stiff) shell
        shell_thick = Asap.ShellTri3((n1b, n2b, n3b), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :thick)
        model_thick = Model([n1b, n2b, n3b], [beam_thick], [shell_thick], [load_thick])
        process!(model_thick)
        Asap._first_order_state!(model_thick, "test")
        assert_equilibrium(model_thick)
        Asap.post_process!(model_thick)
        u_thick = model_thick.u[n3b.globalID[3]]
        forces_thick = beam_thick.forces
        
        # Thicker shell should result in less deflection at n3 (stiffer system)
        @test abs(u_thick) < abs(u_thin)
        
        # Both should have non-zero beam forces
        @test !all(forces_thin .≈ 0.0)
        @test !all(forces_thick .≈ 0.0)
        
        @info "Shell stiffness comparison" u_thin u_thick ratio=u_thin/u_thick
    end
    
    @testset "Beam displacements along length" begin
        # Test that we can get displacements at intermediate points along the beam
        # when shell is attached
        
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)  # Cantilever root
        n2 = Asap.Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :free)   # Beam tip / shell corner
        n3 = Asap.Node(ustrip.(u"m", [4.0u"m", 2.0u"m", 0.0u"m"]), :free)   # Shell corner
        n4 = Asap.Node(ustrip.(u"m", [6.0u"m", 1.0u"m", 0.0u"m"]), :free)   # Shell tip
        n5 = Asap.Node(ustrip.(u"m", [5.0u"m", 1.5u"m", 0.0u"m"]), :free)   # midpoint of n3–n4
        
        beam_sec = Asap.Section(;
            A = 0.02, E = 200e9, G = 80e9,
            Iz = 5e-4, Iy = 5e-4, J = 1e-3, ρ = 7850
        )
        beam = Asap.Element(n1, n2, beam_sec)
        
        # Two triangles (split at n5): a lone ShellTri3 has a spurious zero-energy mode
        # (Register A-41(c)); with one triangle S_ff was singular and the solve broke
        # equilibrium. Strict mechanism detection (A-10) now refuses that model.
        shells = [Asap.ShellTri3((n2, n3, n5), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 2400.0); id = :slab),
                  Asap.ShellTri3((n2, n5, n4), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 2400.0); id = :slab)]
        
        # Point load at shell tip
        load = Asap.NodeForce(n4, ustrip.(u"N", [0.0u"N", 0.0u"N", -10000.0u"N"]))
        
        model = Model([n1, n2, n3, n4, n5], [beam], shells, [load])
        process!(model)
        Asap._first_order_state!(model, "test")
        check_equilibrium(model)
        Asap.post_process!(model)
        
        # Statics (exact): the root reaction balances the load and its moment.
        _root_statics(n1, [(n4, [0.0, 0.0, -10000.0])])

        # First verify nodal displacements are non-zero
        u_n2_z = model.u[n2.globalID[3]]
        @test u_n2_z < 0  # Tip should deflect down
        @test abs(u_n2_z) > 1e-6  # Meaningful displacement
        
        # Check node displacement field was populated
        @test n2.displacement[3] isa Float64  # SI: m
        @test n2.displacement[3] ≈ u_n2_z rtol=1e-10
        
        # Get displacements along beam
        disp_results = Asap.displacements(model, 0.5)
        
        @test length(disp_results) >= 1  # At least one element's worth
        
        # For the first element group
        elem_disp = disp_results[1]
        
        @test elem_disp isa Asap.ElementDisplacements
        @test length(elem_disp.x) >= 2  # At least start and end
        
        # ulocal is in LOCAL coords, uglobal is in GLOBAL coords
        # IMPORTANT: For horizontal beams in ASAP:
        #   local Y = global Z (vertical/weak axis)
        #   local Z = -global Y (horizontal/strong axis)
        y_local = elem_disp.ulocal[2, :]  # This is the vertical deflection!
        z_local = elem_disp.ulocal[3, :]  # This is horizontal transverse
        z_global = elem_disp.uglobal[3, :]  # Global vertical
        
        # Debug: trace through unodal calculation manually
        ustart_vec = n1.displacement  # SI: m, rad
        uend_vec = n2.displacement
        full_u = [ustart_vec; uend_vec]
        R_transformed = beam.R * full_u
        ulocal_manual = R_transformed .* Asap.etype2DOF[typeof(beam)]
        
        # The issue: indices 3,5,9,11 for local Z + rotation
        uZ_manual = ulocal_manual[[3, 5, 9, 11]] .* [1, -1, 1, -1]
        
        @info "Beam displacement debug (fixed)" u_n2_z node_disp=n2.displacement[3] y_local_tip=y_local[end] z_global_tip=z_global[end]
        
        # Global displacements should match nodal values at ends
        @test size(elem_disp.uglobal, 1) == 3
        @test size(elem_disp.uglobal, 2) == length(elem_disp.x)
        
        # GLOBAL Z displacement at tip should match nodal Z displacement
        # (this is what you'd use for visualization)
        @test isapprox(z_global[end], u_n2_z, rtol=0.01)
        
        # Global Z at root should be ~0 (fixed)
        @test abs(z_global[1]) < 1e-10
        
        # Displacement should increase from root to tip (cantilever behavior)
        @test abs(z_global[end]) > abs(z_global[1])
        
        # Intermediate points should show smooth cantilever curve
        # (all points should be between root and tip values)
        for i in 2:length(z_global)-1
            @test abs(z_global[i]) >= abs(z_global[1])  # More than root
            @test abs(z_global[i]) <= abs(z_global[end])  # Less than tip
        end
        
        @info "Beam deflection verified" z_root=z_global[1] z_mid=z_global[div(end,2)] z_tip=z_global[end]
    end
    
    @testset "A-41(c) fixtures with a lone triangle are refused at process!" begin
        # The three fixtures above as first written: one triangle hung from the beam tip
        # by one node. Its twist is held only by the O(d²) MITC3+ stiffness, so the
        # single-node check refuses it, naming the triangle (register A-44, design note
        # docs/mitc3plus_plan.md §9.2 item 1).
        sec(I) = Asap.Section(; A = 0.01, E = 200e9, G = 80e9, Iz = I, Iy = I, J = 2 * I, ρ = 7850.0)
        function refused(nodes, tri, load, I)
            beam = Asap.Element(nodes[1], nodes[2], sec(I))
            model = Model(nodes, [beam], [tri], AbstractLoad[load])
            err = try process!(model); nothing catch e; e end
            @test err isa ArgumentError
            @test err !== nothing && occursin("shell element 1 (id :$(tri.id); nodes", err.msg)
        end
        # "Shell load transfers to cantilever beam": triangle (n2, n4, n3) in x = 3.
        n = [Asap.Node([0.0, 0.0, 0.0], :fixed), Asap.Node([3.0, 0.0, 0.0], :free),
             Asap.Node([3.0, 0.0, 1.0], :free), Asap.Node([3.0, 1.0, 0.0], :free)]
        refused(n, Asap.ShellTri3((n[2], n[4], n[3]), ShellSection(; t = 0.05, E = 200e9, ν = 0.3, ρ = 0.0); id = :shell),
                Asap.NodeForce(n[3], [0.0, 0.0, -1e4]), 1e-4)
        # "Slab on beam" (area load) and "Beam displacements along length" (point load):
        # triangle (n2, n3, n4).
        for kind in (:area, :point)
            n = [Asap.Node([0.0, 0.0, 0.0], :fixed), Asap.Node([4.0, 0.0, 0.0], :free),
                 Asap.Node([4.0, 2.0, 0.0], :free), Asap.Node([6.0, 1.0, 0.0], :free)]
            tri = Asap.ShellTri3((n[2], n[3], n[4]), ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 0.0); id = :slab)
            load = kind === :area ? Asap.AreaLoad([tri], 5000.0; direction = (0.0, 0.0, -1.0)) :
                                    Asap.NodeForce(n[4], [0.0, 0.0, -1e4])
            refused(n, tri, load, 5e-4)
        end
    end

    @testset "Edge-attached shell on a cantilever: $kind (A-44 §9.2 item 2)" for kind in (:point, :area, :panel)
        r = _edge_attached_cantilever(kind)
        _root_statics(r.n1, r.forces)
        uB = r.nB.displacement
        @test uB[3] ≈ -r.wB rtol = 0.01
        @test uB[5] ≈ r.θA rtol = 0.01
        # Statically determinate: all of the torque passes segment 0–A (see the helper).
        @test r.nA.displacement[4] ≈ -r.φA rtol = 1e-9
        # θx_B only where the shell holds its twist (two triangles; see the helper).
        kind === :panel && @test uB[4] ≈ -r.φA rtol = 0.01
        # Every shell-node rotation within 1.1× the beam-tip rotation (a near-mechanism
        # gives rotations orders of magnitude larger).
        for nd in r.model.nodes[2:end]
            @test norm(nd.displacement[4:6]) <= 1.1 * norm(uB[4:6])
        end
        @info "Edge-attached cantilever ($kind)" uz_B = uB[3] wB = r.wB θy_B = uB[5] θA = r.θA θx_B = uB[4] φA = r.φA
    end

    @testset "InternalForces and displacement from distributed loads" begin
        # Test ElementInternalForces computation for a beam with shell load
        # The shell doesn't have a LineLoad, but we can verify ElementInternalForces works
        # and displacement field captures both nodal + load effects
        
        # Simple cantilever with a LineLoad for testing
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :free)
        
        beam_sec = Asap.Section(;
            A = 0.02, E = 200e9, G = 80e9,
            Iz = 5e-4, Iy = 5e-4, J = 1e-3, ρ = 7850
        )
        beam = Asap.Element(n1, n2, beam_sec)
        
        # Uniform downward load
        w = -10000.0u"N/m"  # 10 kN/m downward
        line_load = Asap.LineLoad(beam, ustrip.(u"N/m", [0.0u"N/m", 0.0u"N/m", w]))
        
        model = Model([n1, n2], [beam], [line_load])
        process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        Asap.post_process!(model)
        
        # Get ElementInternalForces
        IF = Asap.ElementInternalForces(beam, model; resolution=20)
        
        @test IF isa Asap.ElementInternalForces
        @test length(IF.x) == 20
        
        # For a cantilever with uniform load w, at x:
        # V(x) = w(L-x) → V(0) = wL, V(L) = 0
        # M(x) = -w(L-x)²/2 → M(0) = -wL²/2, M(L) = 0
        L = 4.0  # m
        w_val = -10000.0  # N/m (already includes sign)
        
        # Using ASAP convention: local Y = global Z for horizontal beam
        # So Mz corresponds to vertical bending
        
        # At start (x≈0): shear should be ~wL
        @test abs(IF.Vy[1]) > 1000  # Significant shear
        
        # Moment at start should be ~wL²/2 = 10000 * 16 / 2 = 80000 Nm
        @test abs(IF.Mz[1]) > 10000  # Significant moment
        
        # At end (x=L): shear and moment should be ~0
        @test abs(IF.Vy[end]) < abs(IF.Vy[1]) * 0.1
        @test abs(IF.Mz[end]) < abs(IF.Mz[1]) * 0.1
        
        @info "ElementInternalForces test" Vy_start=IF.Vy[1] Vy_end=IF.Vy[end] Mz_start=IF.Mz[1] Mz_end=IF.Mz[end]
        
        # Now compare displacements:
        # unodal only uses nodal values (interpolated)
        # displacements includes load effects
        
        # Analytical tip deflection for cantilever with uniform load:
        # δ_tip = wL⁴/(8EI)
        E = 200e9  # Pa
        I = 5e-4   # m^4 (Iz = Iy in this section)
        δ_analytical = abs(w_val) * L^4 / (8 * E * I)
        
        # Get full displacement field
        disp_result = Asap.displacements(model, 0.5)
        elem_disp = disp_result[1]
        
        # Full displacement vectors along beam length:
        x_coords = elem_disp.x              # Position along beam [m]
        y_local = elem_disp.ulocal[2, :]    # Vertical deflection in local Y (= global Z)
        z_global = elem_disp.uglobal[3, :]  # Vertical deflection in global Z
        
        # These should match for horizontal beam
        @test isapprox(y_local, z_global, rtol=1e-10)
        
        # Verify analytical cantilever deflection curve: δ(x) = w/(24EI) * (x⁴ - 4Lx³ + 6L²x²)
        # Simplified: at x=L, δ = wL⁴/(8EI)
        for (i, x) in enumerate(x_coords)
            δ_analytical_at_x = abs(w_val)/(24*E*I) * (x^4 - 4*L*x^3 + 6*L^2*x^2)
            @test isapprox(abs(z_global[i]), δ_analytical_at_x, rtol=0.01) || abs(z_global[i]) < 1e-12
        end
        
        println("\n=== FULL DISPLACEMENT CURVE ===")
        println("x [m]     | δ_local_Y [m]      | δ_global_Z [m]")
        println("-" ^ 60)
        for (i, x) in enumerate(x_coords)
            println("$(round(x, digits=3))       | $(round(y_local[i], sigdigits=6))   | $(round(z_global[i], sigdigits=6))")
        end
        println("=" ^ 60)
        
        @info "Displacement field summary" n_points=length(x_coords) δ_max=minimum(z_global) δ_analytical=δ_analytical
    end
    
    @testset "3D Slab on Columns: Shell FEM vs Tributary Load" begin
        # Compare two modeling approaches for a slab supported by 4 columns:
        # 1. Full shell FEM: explicit shell elements with AreaLoad
        # 2. Tributary load: LineLoads on beams approximating the same loading
        #
        # Geometry:
        #   - 4m x 3m rectangular slab
        #   - 4 columns at corners, 3m tall
        #   - 4 beams on edges
        #   - Uniform pressure load of 5 kPa (typical floor load)
        
        # === COMMON PARAMETERS ===
        Lx, Ly = 4.0, 3.0  # Slab dimensions [m]
        H = 3.0             # Column height [m]
        pressure = 5000.0   # Pa (5 kPa)
        
        # Material properties
        E_steel = 200e9u"Pa"
        G_steel = 80e9u"Pa"
        E_concrete = 30e9u"Pa"
        ν_concrete = 0.2
        ρ_steel = 7850u"kg/m^3"
        ρ_concrete = 2400.0  # kg/m³
        
        # Column section (W10x49 equivalent)
        col_sec = Asap.Section(;
            A = 6.25e-3,   # A
            E = ustrip(u"Pa", E_steel), G = ustrip(u"Pa", G_steel),
            Iz = 2.0e-4,
            Iy = 7.0e-5,
            J = 3.0e-7,
            ρ = ustrip(u"kg/m^3", ρ_steel)
        )
        
        # Beam section (W12x26 equivalent)
        beam_sec = Asap.Section(;
            A = 4.94e-3,   # A
            E = ustrip(u"Pa", E_steel), G = ustrip(u"Pa", G_steel),
            Iz = 1.5e-4,
            Iy = 5.0e-5,
            J = 2.0e-7,
            ρ = ustrip(u"kg/m^3", ρ_steel)
        )
        
        slab_thickness = 0.15  # 150mm slab
        
        # =========================================
        # MODEL 1: FULL SHELL FEM
        # =========================================
        
        # Nodes - column bases (fixed)
        n1_base = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2_base = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3_base = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", 0.0u"m"]), :fixed)
        n4_base = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", 0.0u"m"]), :fixed)
        
        # Nodes - column tops / beam corners (free)
        n1_top = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H*u"m"]), :free)
        n2_top = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", H*u"m"]), :free)
        n3_top = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", H*u"m"]), :free)
        n4_top = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", H*u"m"]), :free)
        
        # Center node for shell mesh (better triangulation)
        n_center = Asap.Node(ustrip.(u"m", [Lx/2*u"m", Ly/2*u"m", H*u"m"]), :free)
        
        # Columns (id is positional, 4th argument)
        col1 = Asap.Element(n1_base, n1_top, col_sec; id = :col)
        col2 = Asap.Element(n2_base, n2_top, col_sec; id = :col)
        col3 = Asap.Element(n3_base, n3_top, col_sec; id = :col)
        col4 = Asap.Element(n4_base, n4_top, col_sec; id = :col)
        
        # Beams (perimeter)
        beam1 = Asap.Element(n1_top, n2_top, beam_sec; id = :beam)  # Bottom edge
        beam2 = Asap.Element(n2_top, n3_top, beam_sec; id = :beam)  # Right edge
        beam3 = Asap.Element(n3_top, n4_top, beam_sec; id = :beam)  # Top edge
        beam4 = Asap.Element(n4_top, n1_top, beam_sec; id = :beam)  # Left edge
        
        # Shell elements (4 triangles meeting at center)
        shell1 = Asap.ShellTri3((n1_top, n2_top, n_center), ShellSection(; t = slab_thickness, E = ustrip(u"Pa", E_concrete), ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell2 = Asap.ShellTri3((n2_top, n3_top, n_center), ShellSection(; t = slab_thickness, E = ustrip(u"Pa", E_concrete), ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell3 = Asap.ShellTri3((n3_top, n4_top, n_center), ShellSection(; t = slab_thickness, E = ustrip(u"Pa", E_concrete), ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell4 = Asap.ShellTri3((n4_top, n1_top, n_center), ShellSection(; t = slab_thickness, E = ustrip(u"Pa", E_concrete), ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        
        # Surface loads on each shell (downward)
        load1 = Asap.AreaLoad(shell1, ustrip(u"Pa", pressure*u"Pa"); direction=(0.0, 0.0, -1.0))
        load2 = Asap.AreaLoad(shell2, ustrip(u"Pa", pressure*u"Pa"); direction=(0.0, 0.0, -1.0))
        load3 = Asap.AreaLoad(shell3, ustrip(u"Pa", pressure*u"Pa"); direction=(0.0, 0.0, -1.0))
        load4 = Asap.AreaLoad(shell4, ustrip(u"Pa", pressure*u"Pa"); direction=(0.0, 0.0, -1.0))
        
        nodes_shell = [n1_base, n2_base, n3_base, n4_base, n1_top, n2_top, n3_top, n4_top, n_center]
        frame_elements = [col1, col2, col3, col4, beam1, beam2, beam3, beam4]
        shell_elements = [shell1, shell2, shell3, shell4]
        loads_shell = [load1, load2, load3, load4]
        
        model_shell = Model(nodes_shell, frame_elements, shell_elements, loads_shell)
        process!(model_shell)
        Asap._first_order_state!(model_shell, "test")
        assert_equilibrium(model_shell)
        Asap.post_process!(model_shell)
        Asap.reactions!(model_shell)
        
        # =========================================
        # MODEL 2: FULL TRIBUTARY WORKFLOW
        # =========================================
        
        # Same nodes (without center node)
        n1_base_t = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2_base_t = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3_base_t = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", 0.0u"m"]), :fixed)
        n4_base_t = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", 0.0u"m"]), :fixed)
        
        n1_top_t = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H*u"m"]), :free)
        n2_top_t = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", H*u"m"]), :free)
        n3_top_t = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", H*u"m"]), :free)
        n4_top_t = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", H*u"m"]), :free)
        
        # Same columns
        col1_t = Asap.Element(n1_base_t, n1_top_t, col_sec; id = :col)
        col2_t = Asap.Element(n2_base_t, n2_top_t, col_sec; id = :col)
        col3_t = Asap.Element(n3_base_t, n3_top_t, col_sec; id = :col)
        col4_t = Asap.Element(n4_base_t, n4_top_t, col_sec; id = :col)
        
        # Same beams (order: edge 1 = n1→n2, edge 2 = n2→n3, edge 3 = n3→n4, edge 4 = n4→n1)
        beam1_t = Asap.Element(n1_top_t, n2_top_t, beam_sec; id = :beam)  # Edge 1
        beam2_t = Asap.Element(n2_top_t, n3_top_t, beam_sec; id = :beam)  # Edge 2
        beam3_t = Asap.Element(n3_top_t, n4_top_t, beam_sec; id = :beam)  # Edge 3
        beam4_t = Asap.Element(n4_top_t, n1_top_t, beam_sec; id = :beam)  # Edge 4
        
        beams_t = [beam1_t, beam2_t, beam3_t, beam4_t]
        
        # ---- FULL TRIBUTARY WORKFLOW ----
        # Steps 1-2: the two-way (45°) tributaries of the Lx × Ly rectangle (Ly ≤ Lx), in
        # closed form: each edge takes the region nearer it than any other edge, so the
        # long edges (1, 3) take trapezoids and the short edges (2, 4) triangles, all of
        # height Ly/2. `s` is the position along the edge (0..1), `d` the width (m).
        h = Ly / 2
        long = (s = [0.0, h / Lx, 1 - h / Lx, 1.0], d = [0.0, h, h, 0.0], area = (Lx + Lx - 2h) / 2 * h)
        short = (s = [0.0, 0.5, 1.0], d = [0.0, h, 0.0], area = Ly * h / 2)
        trib_polys = [(; local_edge_idx = i, (isodd(i) ? long : short)...) for i in 1:4]
        
        @info "Tributary polygons computed" n_edges=length(trib_polys) areas=[tp.area for tp in trib_polys]
        
        # Debug: print tributary polygon details for beam1 (4m edge)
        tp1 = trib_polys[1]
        @info "Beam1 (4m edge) tributary polygon" edge_idx=tp1.local_edge_idx s=tp1.s d=tp1.d area=tp1.area
        
        # Expected for 4×3 rectangle with isotropic skeleton:
        # - The skeleton ridge is 1.5m from the 4m edges
        # - At ends (s=0, s=1): width = 0
        # - At s=0.375 (1.5m from start): width = 1.5m
        # - At s=0.625 (1.5m from end): width = 1.5m  
        # - At midspan (s=0.5): width = 1.5m
        expected_max_width = min(Lx, Ly) / 2  # 1.5m
        actual_max_width = maximum(tp1.d)
        @info "Expected vs actual max tributary width" expected_max_width actual_max_width
        
        # Step 3: Create TributaryLoad for each beam from its tributary polygon
        # The tributary polygon's s values are positions [0,1] along the edge
        # The d values are the perpendicular tributary widths (depths) in meters
        loads_trib = Asap.AbstractLoad[]
        
        for (i, tp) in enumerate(trib_polys)
            beam = beams_t[tp.local_edge_idx]
            
            # TributaryLoad expects sorted positions - sort (s, d) pairs together
            perm = sortperm(tp.s)
            positions = tp.s[perm]
            depths = tp.d[perm]
            widths = [w * u"m" for w in depths]  # Convert to Unitful lengths
            
            trib_load = Asap.TributaryLoad(
                beam,
                positions,
                ustrip.(u"m", widths),
                ustrip(u"Pa", pressure * u"Pa"),
                (0.0, 0.0, -1.0)  # Downward direction
            )
            push!(loads_trib, trib_load)
        end
        
        # Debug: check line load intensities for beam1
        tl1 = loads_trib[1]
        intensities1 = Asap.intensities(tl1)
        @info "Beam1 TributaryLoad intensities (N/m)" positions=tl1.positions intensities=intensities1
        max_intensity = maximum(intensities1)
        expected_max_intensity = pressure * expected_max_width  # 5000 × 1.5 = 7500 N/m
        @info "Expected vs actual max line load" expected_max_intensity max_intensity
        
        @info "TributaryLoads created" n_loads=length(loads_trib)
        
        nodes_trib = [n1_base_t, n2_base_t, n3_base_t, n4_base_t, n1_top_t, n2_top_t, n3_top_t, n4_top_t]
        frame_elements_t = [col1_t, col2_t, col3_t, col4_t, beam1_t, beam2_t, beam3_t, beam4_t]
        
        model_trib = Model(nodes_trib, frame_elements_t, loads_trib)
        process!(model_trib)
        Asap._first_order_state!(model_trib, "test")
        assert_equilibrium(model_trib)
        Asap.post_process!(model_trib)
        Asap.reactions!(model_trib)
        
        # =========================================
        # COMPARISON
        # =========================================
        
        # Total applied load should be the same
        total_load = pressure * Lx * Ly  # 5000 * 4 * 3 = 60000 N
        
        # Check shell model total reaction (strip units for comparison)
        R_z_shell = sum(n.reaction[3] for n in [n1_base, n2_base, n3_base, n4_base])
        @test isapprox(R_z_shell, total_load, rtol=0.01)
        
        # Check trib model total reaction (should be the same total)
        R_z_trib = sum(n.reaction[3] for n in [n1_base_t, n2_base_t, n3_base_t, n4_base_t])
        @test isapprox(R_z_trib, total_load, rtol=0.01)
        
        # Column axial forces should be similar (load distributed to 4 columns)
        # Each column should carry approximately total_load/4 = 15000 N
        expected_axial = total_load / 4
        
        # Get column axial forces (first element in forces vector is axial)
        P_col1_shell = abs(col1.forces[1])
        P_col1_trib = abs(col1_t.forces[1])
        
        @info "3D Slab Test Results" total_load R_z_shell R_z_trib P_col1_shell P_col1_trib expected_axial
        
        # Column axial forces should be within 20% (different load paths)
        @test isapprox(P_col1_shell, expected_axial, rtol=0.3)
        @test isapprox(P_col1_trib, expected_axial, rtol=0.3)
        
        # The two models should give similar column forces
        @test isapprox(P_col1_shell, P_col1_trib, rtol=0.4)
        
        # Beam deflections at corners should be similar
        u_corner_shell = model_shell.u[n2_top.globalID[3]]  # Z displacement
        u_corner_trib = model_trib.u[n2_top_t.globalID[3]]
        
        @info "Corner deflections" u_corner_shell u_corner_trib
        
        # Both should deflect downward
        @test u_corner_shell < 0
        @test u_corner_trib < 0
        
        # Center node only exists in shell model - check it deflects more than corners
        u_center = model_shell.u[n_center.globalID[3]]
        @test u_center < u_corner_shell  # Center should deflect more (more negative)
        
        @info "Center deflection (shell only)" u_center
        
        # Beam internal forces should be comparable
        IF_beam1_shell = Asap.ElementInternalForces(beam1, model_shell; resolution=5)
        IF_beam1_trib = Asap.ElementInternalForces(beam1_t, model_trib; resolution=5)
        
        # Midspan moments should be similar
        Mz_mid_shell = IF_beam1_shell.Mz[3]  # Middle point
        Mz_mid_trib = IF_beam1_trib.Mz[3]
        
        @info "Beam midspan moments" Mz_mid_shell Mz_mid_trib ratio=Mz_mid_trib/Mz_mid_shell
        
        # Both should have sagging moment (positive or negative depending on convention)
        @test abs(Mz_mid_shell) > 0
        @test abs(Mz_mid_trib) > 0
        
        # ===== VERIFY THIS IS A REAL PHYSICAL EFFECT =====
        # The slab in the shell FEM model has significant flexural stiffness:
        #   D = E*t³/[12*(1-ν²)] = 30e9 * 0.15³ / (12 * 0.96) ≈ 8.8e6 N·m
        # This allows it to carry load via plate bending directly to corners,
        # reducing the load transferred through the beams.
        #
        # Calculate what fraction of load goes to beam vs direct to corners:
        # In tributary model: ALL load goes through beams
        # In shell model: SOME load bypasses beams via slab plate action
        
        # Check beam end forces - if slab is carrying some load directly,
        # beam end reactions should be lower in shell model
        # Local forces: [P, Vy, Vz, T, My, Mz] for start node, same for end (indices 7-12)
        # For horizontal beam along X: local Y = global Z (vertical), local Z = -global Y
        beam1_shell_forces = beam1.forces
        beam1_trib_forces = beam1_t.forces
        @info "Beam1 forces (shell)" P=beam1_shell_forces[1] Vy=beam1_shell_forces[2] Vz=beam1_shell_forces[3] My=beam1_shell_forces[5] Mz=beam1_shell_forces[6]
        @info "Beam1 forces (trib)" P=beam1_trib_forces[1] Vy=beam1_trib_forces[2] Vz=beam1_trib_forces[3] My=beam1_trib_forces[5] Mz=beam1_trib_forces[6]
        
        # Vy is vertical shear for horizontal beam - trib model should have higher shear
        # (since all load goes through beams, not some directly to corners via slab plate action)
        Vy_shell = abs(beam1_shell_forces[2])
        Vy_trib = abs(beam1_trib_forces[2])
        @info "Vertical shear comparison" Vy_shell Vy_trib ratio=Vy_trib/Vy_shell
        
        # KEY INSIGHT: The beams in the shell model have near-zero shear because
        # the shell shares nodes ONLY at corners (with columns). The load path is:
        #   Shell → Corner nodes → Columns (directly!)
        # The beams are essentially "edge members" not carrying vertical load.
        # 
        # In the tributary model, beams ARE the load path:
        #   TributaryLoad → Beams → Columns
        #
        # This is NOT an error - it's correct FEM behavior for this geometry.
        # To make beams carry shell load, we'd need:
        #   1. Intermediate nodes along beam edges (shell connects at midspan)
        #   2. Or model beam eccentricity (beam centroid below shell)
        
        # Tributary model will have much higher beam shear (it's carrying all the load)
        @test Vy_trib > 1000.0  # Should have significant shear
        @test Vy_shell < 10.0   # Near-zero in shell model (load bypasses beams)
        
        # The shell-model beams carry almost no load, so their moment is not a
        # reference. The tributary beam on flexible columns lies between the
        # fixed-fixed and simply supported midspan moments of its trapezoid
        # (peak w over the middle, ramps of length a at each end):
        #   M_ss = w (3L² - 4a²) / 24,  M_end = w L² (1 - 2(a/L)² + (a/L)³) / 12.
        w_pk = expected_max_intensity
        a_r = expected_max_width
        M_ss = w_pk * (3Lx^2 - 4a_r^2) / 24
        M_end = w_pk * Lx^2 * (1 - 2(a_r / Lx)^2 + (a_r / Lx)^3) / 12
        @test M_ss - M_end < abs(Mz_mid_trib) < M_ss
    end
    
    @testset "Equilibrium check: reactions balance applied load" begin
        # Verify global equilibrium: sum of reactions = sum of applied loads
        
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Asap.Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :free)
        
        beam_sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 1e-4, Iy = 1e-4, J = 2e-4, ρ = 7850
        )
        beam = Asap.Element(n1, n2, beam_sec)
        
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = 0.05, E = 200e9, ν = 0.3, ρ = 7850.0); id = :test)
        
        # Surface load
        pressure = 2000.0  # Pa
        load = Asap.AreaLoad(shell, ustrip(u"Pa", pressure*u"Pa"); direction=(0.0, 0.0, -1.0))
        
        model = Model([n1, n2, n3], [beam], [shell], [load])
        process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        Asap.post_process!(model)
        
        # Total applied load (negative Z)
        applied_z = -pressure * shell.area
        
        # Get reactions at fixed nodes
        # Reactions are stored in model after post_process
        reaction_z = 0.0
        for node in model.nodes
            if node.dof[3] == false  # Fixed in Z
                # Reaction = S*u - P at fixed DOFs
                z_dof = node.globalID[3]
                reaction_z += sum(model.S[z_dof, :] .* model.u) - model._P[z_dof]
            end
        end
        
        @info "Equilibrium check" applied_z reaction_z difference=abs(applied_z + reaction_z)
        
        # Reactions should balance applied load (within numerical tolerance)
        @test isapprox(reaction_z, -applied_z, rtol=0.01)
    end
    
end

@testset "Edge Cases" begin
    
    @testset "Empty frame elements in Model" begin
        # Model with only shells (no frames)
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Asap.Node(ustrip.(u"m", [0.5u"m", 1.0u"m", 0.0u"m"]), :free)
        
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 7850.0); id = :test)
        load = Asap.NodeForce(n3, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))
        
        # Use the shell-only Model constructor
        model = Model([n1, n2, n3], [shell], [load])
        
        @test isempty(model.frame_elements)
        @test !isempty(model.shell_elements)
        
        process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Modal analysis should still work
        result = modal_analysis(model; n_modes=3)
        @test length(result.omegas) >= 1
        @test_throws ArgumentError modal_analysis(model; n_modes=3, mass_type=Asap.MASS_CONSISTENT_NO_ROTATION)
    end
    
    @testset "Empty shell elements in Model" begin
        # Model with only frames (no shells)
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [3.0u"m", 0.0u"m", 0.0u"m"]), :free)
        
        sec = Asap.Section(;
            A = 0.01, E = 200e9, G = 80e9,
            Iz = 0.001, Iy = 0.001, J = 0.002, ρ = 7850
        )
        beam = Asap.Element(n1, n2, sec)
        load = Asap.NodeForce(n2, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))
        
        # Use the frame-only Model constructor
        model = Model([n1, n2], [beam], [load])
        
        @test !isempty(model.frame_elements)
        @test isempty(model.shell_elements)
        
        process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Modal analysis should still work
        result = modal_analysis(model; n_modes=3)
        @test length(result.omegas) >= 1
    end
    
end
