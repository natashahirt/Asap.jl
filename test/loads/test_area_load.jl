#=
Test: AreaLoad API
==================
Tests the unified AreaLoad interface for shell pressure loads.
=#

using Test
using Asap
using Unitful
using LinearAlgebra

@testset "AreaLoad API" begin
    
    # Common setup
    E_concrete = 30e9  # Pa
    ν_concrete = 0.2
    ρ_concrete = 2400.0  # kg/m³
    t_slab = 0.2  # m
    
    E_steel = 200e9  # Pa
    G_steel = 77e9   # Pa
    ρ_steel = 7850.0 # kg/m³
    
    # Beam section (W12x26 equivalent)
    A_beam = 0.005    # m²
    Iz = 0.0001       # m⁴
    Iy = 0.00005      # m⁴
    J = 0.00001       # m⁴
    beam_sec = Asap.Section(; A = A_beam, E = E_steel, G = G_steel, 
                             Iz = Iz, Iy = Iy, J = J, ρ = ustrip(u"kg/m^3", ρ_steel*u"kg/m^3"))
    
    # Column section
    col_sec = beam_sec
    
    Lx, Ly, H = 4.0, 3.0, 3.0  # m
    pressure = 5000.0  # Pa
    total_expected_load = pressure * Lx * Ly  # 60000 N
    
    @testset "AreaLoad on the shell nodes (FEM)" begin
        # Slab on a platform of columns - each slab node has a column below
        # Column bases are fixed, slab-column connections are pinned (released)
        
        # Column base nodes (fixed)
        nb1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        nb2 = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", 0.0u"m"]), :fixed)
        nb3 = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", 0.0u"m"]), :fixed)
        nb4 = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", 0.0u"m"]), :fixed)
        nbc = Asap.Node(ustrip.(u"m", [Lx/2*u"m", Ly/2*u"m", 0.0u"m"]), :fixed)
        
        # Slab nodes (free, supported by columns)
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H*u"m"]), :free)
        n2 = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", H*u"m"]), :free)
        n3 = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", H*u"m"]), :free)
        n4 = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", H*u"m"]), :free)
        nc = Asap.Node(ustrip.(u"m", [Lx/2*u"m", Ly/2*u"m", H*u"m"]), :free)
        
        # Columns (moments released at both ends for pinned behavior)
        col1 = Asap.Element(nb1, n1, col_sec; id = :col, release=:freefree)
        col2 = Asap.Element(nb2, n2, col_sec; id = :col, release=:freefree)
        col3 = Asap.Element(nb3, n3, col_sec; id = :col, release=:freefree)
        col4 = Asap.Element(nb4, n4, col_sec; id = :col, release=:freefree)
        colc = Asap.Element(nbc, nc, col_sec; id = :col, release=:freefree)
        
        # Shell panels
        shell1 = Asap.ShellTri3((n1, n2, nc), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell2 = Asap.ShellTri3((n2, n3, nc), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell3 = Asap.ShellTri3((n3, n4, nc), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell4 = Asap.ShellTri3((n4, n1, nc), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shells = [shell1, shell2, shell3, shell4]
        
        load = Asap.AreaLoad(shells, ustrip(u"Pa", pressure*u"Pa"))
        
        # Create mixed model (shells + columns)
        nodes = [nb1, nb2, nb3, nb4, nbc, n1, n2, n3, n4, nc]
        columns = [col1, col2, col3, col4, colc]
        model = Asap.Model(nodes, columns, shells, [load])
        
        # The pinned columns give the slab no stiffness in its own plane (a mechanism,
        # A-10): hold it there at nc (ux, uy) and n4 (uy). The load is vertical, so these
        # holds carry nothing.
        nc.dof = _with(nc.dof, 1:2, false)
        n4.dof = _with(n4.dof, 2, false)
        Asap.process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Check total reaction at column bases equals total load
        R_z = sum(model.reactions[n.globalID[3]] for n in [nb1, nb2, nb3, nb4, nbc])
        @test isapprox(abs(R_z), total_expected_load, rtol=0.01)
        
        @info "AreaLoad FEM test passed" total_reaction=R_z expected=total_expected_load
    end
    
    @testset "AreaLoad single shell (backward compat)" begin
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", 0.0u"m"]), :fixed)
        
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        
        # Single shell (not vector)
        load = Asap.AreaLoad(shell, ustrip(u"Pa", pressure*u"Pa"))
        
        @test length(load.shells) == 1
        @test load.shells[1] === shell
        
        @info "AreaLoad single-shell test passed"
    end
    
    @testset "AreaLoad backward compatibility" begin
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", 0.0u"m"]), :fixed)
        
        shell = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        
        # Old AreaLoad API should still work
        load = Asap.AreaLoad(shell, ustrip(u"Pa", pressure*u"Pa"))
        
        @test load isa Asap.AreaLoad
        
        @info "AreaLoad backward compat test passed"
    end
    
    @testset "Mixed Model with AreaLoad (FEM mode)" begin
        # Full mixed model: shells for stiffness + beams
        n1_base = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2_base = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3_base = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", 0.0u"m"]), :fixed)
        n4_base = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", 0.0u"m"]), :fixed)
        
        n1_top = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", H*u"m"]), :free)
        n2_top = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", H*u"m"]), :free)
        n3_top = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", H*u"m"]), :free)
        n4_top = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", H*u"m"]), :free)
        nc_top = Asap.Node(ustrip.(u"m", [Lx/2*u"m", Ly/2*u"m", H*u"m"]), :free)
        
        col1 = Asap.Element(n1_base, n1_top, col_sec; id = :col)
        col2 = Asap.Element(n2_base, n2_top, col_sec; id = :col)
        col3 = Asap.Element(n3_base, n3_top, col_sec; id = :col)
        col4 = Asap.Element(n4_base, n4_top, col_sec; id = :col)
        
        beam1 = Asap.Element(n1_top, n2_top, beam_sec; id = :beam)
        beam2 = Asap.Element(n2_top, n3_top, beam_sec; id = :beam)
        beam3 = Asap.Element(n3_top, n4_top, beam_sec; id = :beam)
        beam4 = Asap.Element(n4_top, n1_top, beam_sec; id = :beam)
        
        shell1 = Asap.ShellTri3((n1_top, n2_top, nc_top), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell2 = Asap.ShellTri3((n2_top, n3_top, nc_top), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell3 = Asap.ShellTri3((n3_top, n4_top, nc_top), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shell4 = Asap.ShellTri3((n4_top, n1_top, nc_top), ShellSection(; t = t_slab, E = E_concrete, ν = ν_concrete, ρ = ρ_concrete); id = :slab)
        shells = [shell1, shell2, shell3, shell4]
        
        # AreaLoad in FEM mode on mixed model
        load = Asap.AreaLoad(shells, ustrip(u"Pa", pressure*u"Pa"))
        
        nodes = [n1_base, n2_base, n3_base, n4_base, n1_top, n2_top, n3_top, n4_top, nc_top]
        frame_elements = [col1, col2, col3, col4, beam1, beam2, beam3, beam4]
        
        # Mixed model with both shells and frames
        model = Asap.Model(nodes, frame_elements, shells, [load])
        
        @test Asap.has_frame_elements(model)
        @test Asap.has_shell_elements(model)
        @test Asap.is_mixed(model)
        
        Asap.process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Check equilibrium
        R_z = sum(model.reactions[n.globalID[3]] for n in [n1_base, n2_base, n3_base, n4_base])
        @test isapprox(abs(R_z), total_expected_load, rtol=0.01)
        
        @info "Mixed Model with AreaLoad test passed" total_reaction=R_z
    end
end

@testset "load direction: zero or non-finite refused (audit S-4)" begin
    # A collapsed normal or a NaN used to be stored as (0, 0, −1): full gravity, no error.
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
    corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))]
    shells = Shell(corners, sec; target_edge_length = 1.0, edge_support_type = :pinned)
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :fixed)
    el = Element(n1, n2, Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 7850.0))
    for d in ((0.0, 0.0, 0.0), (NaN, 0.0, 0.0), (1e-13, 0.0, 0.0), (Inf, 0.0, 0.0))
        @test_throws "AreaLoad: direction" AreaLoad(shells, 5.0e3; direction = d)
        @test_throws "TributaryLoad: direction" TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 1.0e3, d)
    end
    # A nonzero direction is normalised, as before.
    @test AreaLoad(shells, 5.0e3; direction = (0.0, 3.0, -4.0)).direction == (0.0, 0.6, -0.8)
    @test TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 1.0e3, (0.0, 0.0, -2.0)).direction == (0.0, 0.0, -1.0)
end

println("\n✓ All AreaLoad API tests passed!")
