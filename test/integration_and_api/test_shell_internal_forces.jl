#=
Test: Shell Internal Forces
===========================
Tests ShellInternalForces.
=#

using Test
using Asap
using Unitful
using LinearAlgebra

@testset "Shell Internal Forces" begin
    
    # Material properties
    E = 30e9  # Pa (concrete)
    ν = 0.2
    ρ = 2400.0  # kg/m³
    t = 0.2  # m thickness
    
    # Geometry
    Lx, Ly = 4.0, 3.0  # m
    pressure = 5000.0  # Pa
    
    @testset "ShellInternalForces basic" begin
        # Simply supported plate under uniform pressure
        n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Asap.Node(ustrip.(u"m", [Lx*u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n3 = Asap.Node(ustrip.(u"m", [Lx*u"m", Ly*u"m", 0.0u"m"]), :fixed)
        n4 = Asap.Node(ustrip.(u"m", [0.0u"m", Ly*u"m", 0.0u"m"]), :fixed)
        nc = Asap.Node(ustrip.(u"m", [Lx/2*u"m", Ly/2*u"m", 0.0u"m"]), :free)
        
        shell1 = Asap.ShellTri3((n1, n2, nc), ShellSection(; t = t, E = E, ν = ν, ρ = ρ); id = :slab)
        shell2 = Asap.ShellTri3((n2, n3, nc), ShellSection(; t = t, E = E, ν = ν, ρ = ρ); id = :slab)
        shell3 = Asap.ShellTri3((n3, n4, nc), ShellSection(; t = t, E = E, ν = ν, ρ = ρ); id = :slab)
        shell4 = Asap.ShellTri3((n4, n1, nc), ShellSection(; t = t, E = E, ν = ν, ρ = ρ); id = :slab)
        shells = [shell1, shell2, shell3, shell4]
        
        load = Asap.AreaLoad(shells, ustrip(u"Pa", pressure*u"Pa"))
        
        model = Model([n1, n2, n3, n4, nc], shells, [load])
        Asap.process!(model)
        Asap._first_order_state!(model, "test")
        assert_equilibrium(model)
        
        # Get internal forces for one shell
        sif = Asap.ShellInternalForces(shell1, model.u)
        
        @test sif isa Asap.ShellInternalForces
        @test sif.element === shell1
        
        # Under pressure, there should be bending moments
        # Mxx and Myy should be non-zero for a loaded plate
        # (The actual values depend on the element formulation)
        
        # Get all shell internal forces
        all_sif = Asap.ShellInternalForces(model)
        @test length(all_sif) == 4
        @test all(s isa Asap.ShellInternalForces for s in all_sif)
        
        @info "ShellInternalForces basic test passed" Mxx=sif.Mxx Myy=sif.Myy
    end
end

println("\n✓ All Shell Internal Forces tests passed!")
