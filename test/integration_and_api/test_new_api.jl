#=
Tests for New API Features
===========================

Tests for shell sections, modal_analysis, and other API additions.
These tests verify both new and old approaches work correctly.
=#

using Test
using Asap
using Unitful
using LinearAlgebra

@testset "New API Features" begin
    
    @testset "Iteration over shell sections" begin
        sections = [:concrete => ShellSection(; t = 0.1, E = 30e9, ν = 0.2, ρ = 0.0),
                    :steel => ShellSection(; t = 0.1, E = 200e9, ν = 0.3, ρ = 0.0)]
        results = Dict{Symbol, Float64}()
        for (name, sec) in sections
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3 = Node(ustrip.(u"m", [0.5u"m", 0.5u"m", 0.0u"m"]), :free)
            model = Model([n1, n2, n3], [ShellTri3((n1, n2, n3), sec)], [NodeForce(n3, ustrip.(u"N", [0.0u"N", 0.0u"N", -1000.0u"N"]))])
            solve!(model)
            assert_equilibrium(model)
            results[name] = abs(n3.displacement[3])
        end
        @test results[:steel] < results[:concrete]   # stiffer
    end
    
    @testset "Modal API: modal_analysis" begin
        # Create a simple cantilever beam for modal testing
        L = 2.0u"m"
        E = 200u"GPa"
        ρ = 7850u"kg/m^3"
        A = 0.01u"m^2"
        I = 8.33e-6u"m^4"
        
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [L/2, 0.0u"m", 0.0u"m"]), :free)
        n3 = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
        
        sec = Section(; A = ustrip(u"m^2", A), E = ustrip(u"Pa", E), G = ustrip(u"Pa", 77u"GPa"), Iz = ustrip(u"m^4", I), Iy = ustrip(u"m^4", I/2), J = 1e-6, ρ = ustrip(u"kg/m^3", ρ))
        
        e1 = Element(n1, n2, sec)
        e2 = Element(n2, n3, sec)
        e1.Ψ = 0.0
        e2.Ψ = 0.0
        
        @testset "modal_analysis requires processed model" begin
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [L/2, 0.0u"m", 0.0u"m"]), :free)
            n3 = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
            
            e1 = Element(n1, n2, sec)
            e2 = Element(n2, n3, sec)
            e1.Ψ = 0.0
            e2.Ψ = 0.0
            
            model = Model([n1, n2, n3], [e1, e2], AbstractLoad[])
            planarize_xy!(model)
            
            @test_throws ErrorException modal_analysis(model; n_modes=3)
            
            # After processing, it works
            process!(model)
            result = modal_analysis(model; n_modes=3)
            @test length(result.frequencies) == 3
        end
        
        @testset "modal_analysis with different mass types" begin
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [L/2, 0.0u"m", 0.0u"m"]), :free)
            n3 = Node(ustrip.(u"m", [L, 0.0u"m", 0.0u"m"]), :free)
            
            e1 = Element(n1, n2, sec)
            e2 = Element(n2, n3, sec)
            e1.Ψ = 0.0
            e2.Ψ = 0.0
            
            model = Model([n1, n2, n3], [e1, e2], AbstractLoad[])
            planarize_xy!(model)
            
            process!(model)
            result_consistent = modal_analysis(model; n_modes=3, mass_type=MASS_CONSISTENT)
            result_lumped = modal_analysis(model; n_modes=3, mass_type=MASS_LUMPED)
            
            # Both should give positive frequencies
            @test all(result_consistent.frequencies .> 0)
            @test all(result_lumped.frequencies .> 0)
            
            # Results should be similar but not identical
            @test !isapprox(result_consistent.frequencies, result_lumped.frequencies)
        end
        
        @testset "modal_analysis with a shell-only Model" begin
            # Simple shell structure
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3 = Node(ustrip.(u"m", [1.0u"m", 1.0u"m", 0.0u"m"]), :fixed)
            n4 = Node(ustrip.(u"m", [0.0u"m", 1.0u"m", 0.0u"m"]), :fixed)
            n5 = Node(ustrip.(u"m", [0.5u"m", 0.5u"m", 0.0u"m"]), :free)  # Interior node
            
            ssec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)
            
            shells = [
                ShellTri3((n1, n2, n5), ssec),
                ShellTri3((n2, n3, n5), ssec),
                ShellTri3((n3, n4, n5), ssec),
                ShellTri3((n4, n1, n5), ssec),
            ]
            
            model = Model([n1, n2, n3, n4, n5], shells, AbstractLoad[])
            
            process!(model)
            result = modal_analysis(model; n_modes=3)
            
            @test length(result.frequencies) == 3
            @test all(result.frequencies .> 0)
        end
        
        @testset "modal_analysis with unified Model" begin
            # Mixed frame + shell model
            n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n2 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
            n3 = Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 2.0u"m"]), :free)
            n4 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 2.0u"m"]), :free)
            
            # Frame columns
            sec = Section(; A = 0.01, E = ustrip(u"Pa", 200u"GPa"), G = ustrip(u"Pa", 77u"GPa"), Iz = 1e-5, Iy = 1e-5, J = 1e-6, ρ = 7850)
            col1 = Element(n1, n4, sec)
            col2 = Element(n2, n3, sec)
            
            # Shell floor
            ssec = ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0)
            shell1 = ShellTri3((n1, n2, n3), ssec)
            shell2 = ShellTri3((n1, n3, n4), ssec)
            
            model = Model([n1, n2, n3, n4], [col1, col2], [shell1, shell2], AbstractLoad[])
            
            process!(model)
            result = modal_analysis(model; n_modes=4)
            
            @test length(result.frequencies) == 4
            @test all(result.frequencies .> 0)
        end
    end
    
    @testset "ModalResult accessors" begin
        # Create simple model
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :free)
        
        sec = Section(; A = 0.01, E = ustrip(u"Pa", 200u"GPa"), G = ustrip(u"Pa", 77u"GPa"), Iz = 1e-5, Iy = 1e-5, J = 1e-6, ρ = 7850)
        elem = Element(n1, n2, sec)
        elem.Ψ = 0.0
        
        model = Model([n1, n2], [elem], AbstractLoad[])
        planarize_xy!(model)
        
        process!(model)
        result = modal_analysis(model; n_modes=3)
        
        @test length(result.frequencies) == 3
        @test length(result.periods) == 3
        @test length(result.omegas) == 3
        @test size(result.mode_shapes, 2) == 3
        @test result.n_modes == 3
        
        # Relationship between quantities
        @test result.omegas ≈ 2π .* result.frequencies
        @test result.periods ≈ 1.0 ./ result.frequencies
    end
end
