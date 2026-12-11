using Asap
using Test
using LinearAlgebra
using Unitful   # Quantity inputs: loads AsapUnitfulExt
import Meshes   # Meshes inputs: loads AsapMeshesExt (the core is tested without it in test/core_only)

include("test_helpers.jl")

@testset "Asap Tests" begin
    # =========================================================================
    # Units boundary: the Unitful extension and the bare-ustrip guard
    # =========================================================================
    include("units/test_unitful_ext.jl")
    include("meshes/test_meshes_ext.jl")
    include("test_no_bare_ustrip.jl")
    # Core functionality
    include("core.jl")
    
    # =========================================================================
    # Elements
    # =========================================================================
    @testset "Elements" begin
        include("elements/test_beam_features.jl")
        include("elements/test_spring.jl")
        include("elements/test_with_releases.jl")
        include("element_stiffness/test_released_stiffness.jl")
        include("element_stiffness/test_torsion_releases.jl")   # A-52(g)
        include("rigidlink/test_rigidlink.jl")
        include("rigidlink/test_rigidlink_reactions.jl")
        
        # Shell elements
        include("elements/shell/test_shell_tri3.jl")
        include("elements/shell/test_mitc3plus_kernels.jl")
        include("elements/shell/test_shelltri3_mitc3plus.jl")
        include("elements/shell/test_composite_shell.jl")
        include("elements/shell/test_composite_mitc3plus.jl")
        include("elements/shell/test_shell_recovery_mitc3plus.jl")
        include("elements/shell/test_benchmarks.jl")
        include("elements/shell/test_plate_analytical.jl")
        include("elements/shell/test_finetools_validation.jl")
        include("elements/shell/test_scordelis_lo.jl")
        include("elements/shell/test_mitc3plus_benchmarks.jl")
        include("elements/shell/test_vault_shell.jl")
        include("elements/shell/test_meshing.jl")
        include("elements/shell/test_graded_mesh.jl")
        include("elements/shell/test_interior_nodes.jl")
        include("elements/shell/test_shell_from_mesh.jl")
        include("elements/shell/test_constrained_lines.jl")
        include("elements/shell/test_patch_outlines.jl")
        include("elements/shell/test_boundary_snap.jl")
        include("elements/shell/test_shell_geometry_update.jl")   # A-61 A0
        include("elements/shell/test_shell_shape_check.jl")       # A-61 A1
        include("elements/shell/test_remesh_region.jl")          # A-61 A3
        include("elements/shell/test_mesh_near_coincident.jl")
        include("elements/shell/test_degenerate_shells.jl")
        include("elements/shell/test_floor_condensation.jl")
    end
    
    # =========================================================================
    # Loads
    # =========================================================================
    @testset "Loads" begin
        include("loads/test_tributary_load.jl")
        include("loads/test_tributary_release_fields.jl")
        include("loads/test_tributary_moment.jl")
        include("loads/test_linear_fem.jl")
        include("loads/test_area_load.jl")
        include("loads/test_selfweight.jl")
        include("loads/test_areaload_member_forces.jl")
        include("loads/test_polygon_split.jl")
        include("loads/test_inclined_area_load.jl")
        include("loads/test_strip_split.jl")
        include("loads/test_strip_split_tangent.jl")
        include("loads/test_axial_element_loads.jl")
        include("loads/test_eccentric_element_loads.jl")
        include("loads/test_vertical_deflection.jl")
    end
    
    # =========================================================================
    # Tributary Geometry
    # =========================================================================
    @testset "Tributary Geometry" begin
        include("tributary/test_spans.jl")
        include("tributary/test_voronoi_tributaries.jl")
        include("tributary/test_tributary_balance.jl")
        include("tributary/test_ring_supports.jl")
        include("tributary/test_skeleton_flat_vertices.jl")
        include("tributary/test_skeleton_tolerance.jl")
        include("tributary/test_skeleton_rings.jl")
        # Note: test_tributaries.jl and test_cell_depths.jl are debug/visualization scripts
        # that require GLMakie and should be run manually
    end
    
    # =========================================================================
    # Integration & API
    # =========================================================================
    @testset "Integration & API" begin
        include("integration_and_api/test_mixed_model.jl")
        include("integration_and_api/test_shell_beam_interactions.jl")
        include("integration_and_api/test_shell_internal_forces.jl")
        include("integration_and_api/test_new_api.jl")
        include("integration_and_api/test_load_approaches.jl")
        include("integration_and_api/test_reaction_contract.jl")
        include("integration_and_api/test_equilibrium.jl")
        include("integration_and_api/test_mechanism.jl")             # A-10, A-13
        include("integration_and_api/test_thread_determinism.jl")    # A-12
        include("integration_and_api/test_factorization_cache.jl")
        include("integration_and_api/test_stiffness_factor.jl")
        include("integration_and_api/test_solve_path.jl")
        include("integration_and_api/test_writer_allow_list.jl")
        include("integration_and_api/test_drift_participation.jl")
        include("integration_and_api/test_factor_consumers.jl")
        include("integration_and_api/test_shell_queries.jl")
        include("integration_and_api/test_recovery_kernels.jl")
        include("integration_and_api/test_recovery_map.jl")
        include("integration_and_api/test_recovery_map_shells.jl")   # A-8 piece 4
        include("integration_and_api/test_cell_unit_basis.jl")        # A-17
    end
    
    # =========================================================================
    # Sensitivities (implicit differentiation; needs ForwardDiff)
    # =========================================================================
    @testset "Derivatives" begin
        include("derivatives/test_element_kernels.jl")
        include("derivatives/test_implicit_tangent.jl")
        include("derivatives/test_implicit_adjoint.jl")
        include("derivatives/test_load_kernels.jl")
        include("derivatives/test_load_sensitivities.jl")
        include("derivatives/test_floor_tangent.jl")
        include("derivatives/test_forwarddiff.jl")
        include("derivatives/test_eigen_sensitivities.jl")
        include("derivatives/test_pdelta_sensitivities.jl")
    end

    # =========================================================================
    # Nonlinear Analysis
    # =========================================================================
    @testset "Nonlinear Analysis" begin
        include("nonlinear/test_buckling.jl")
        include("nonlinear/test_pdelta.jl")
        include("nonlinear/test_eccentric_geometric_stiffness.jl")
        include("nonlinear/test_released_geometric_stiffness.jl")
        include("nonlinear/test_shell_buckling.jl")
    end
    
    # =========================================================================
    # Exact properties and sensitivities
    # =========================================================================
    @testset "Sensitivity" begin
        include("sensitivity/test_exact_properties.jl")
        include("sensitivity/test_dynamics_exact.jl")
        include("sensitivity/test_eccentric_mass.jl")
        include("sensitivity/test_nonlinear_exact.jl")
        include("sensitivity/test_basis_tangent.jl")
        include("sensitivity/test_geometry_demand_tangent.jl")   # A-9 G5a, G5b
    end
end
