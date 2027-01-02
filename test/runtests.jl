# 0066 §9b N1: SPRAL SSIDS (the inertia count) needs both OpenMP variables TRUE before Asap,
# and with it SPRAL_jll's OpenMP runtime, loads; set here when unset (a value set otherwise is
# kept, and the counts then fail loudly).
get!(ENV, "OMP_CANCELLATION", "TRUE")
get!(ENV, "OMP_PROC_BIND", "TRUE")
using Asap
using Test
using LinearAlgebra
using Unitful   # call-site conversions with a named unit; Asap takes SI numbers only

# Tiers (roadmap B6.suite-split-ci), chosen by ASAP_TEST_TIER: fast (under 3 min at one thread,
# the everyday loop), guard (the CI checks too slow for fast: the frozen defaults, the
# zero-allocation tests, thread determinism), slow (sweeps, convergence ladders, large models)
# or all (the default: the whole suite, as Pkg.test and the cluster gate run it). Each file is
# in one tier, so fast + guard + slow = all. Within a testset the files run tier by tier, each
# tier in the order it had before the split (test_strip_split_claims.jl and
# test_recovery_free_body.jl / test_recovery_map_shells.jl use fixtures of an earlier file of
# their tier).
const TIER = Symbol(get(ENV, "ASAP_TEST_TIER", "all"))
TIER in (:all, :fast, :guard, :slow) || error("ASAP_TEST_TIER must be fast, guard, slow or all, not $TIER")
tier(t::Symbol) = TIER === :all || TIER === t

include("test_helpers.jl")
empty!(REFERENCE_ROWS)   # 0023 D164b: the published-reference rows of this run

@testset "Asap Tests ($TIER)" begin
    # =========================================================================
    # Units boundary: SI inputs only (0067 D17), and the bare-ustrip guard
    # =========================================================================
    if tier(:fast)
        include("units/test_si_inputs.jl")
        include("test_no_bare_ustrip.jl")
        include("test_tiers.jl")                 # every test file in exactly one tier
        include("../snapshot/test_compare.jl")   # the snapshot gate's listed-additions rule
        include("test_reference_check.jl")       # 0023 D164b: the published-reference rows
        include("test_frozen_surface.jl")        # 0067 P5: the frozen public surface (snapshot/surface.jl)
        include("test_engine_surface.jl")        # 0067 P7: the engine check (snapshot/check_engine_surface.jl)
        # Core functionality
        include("core.jl")
        include("edit_log/test_edit_log.jl")      # proposal 0060: edit tracking
        include("edit_log/test_threads.jl")       # proposal 0060: T7, writes from many tasks
    end
    if tier(:guard)
        include("test_frozen_defaults.jl")       # 0067 P6: every keyword and positional default (snapshot/defaults.jl)
        include("speed/test_exact_assembly.jl")  # B6.speed-pass: exact faster assembly
        include("speed/test_unflagged_cost.jl")  # 0107: no cost on an unflagged model (1.5.0 bench)
    end
    if tier(:slow)
        include("edit_log/test_readers.jl")       # proposal 0060: readers and derived objects
    end
    
    # =========================================================================
    # Elements
    # =========================================================================
    @testset "Elements" begin
        if tier(:fast)
            include("elements/test_beam_features.jl")
            include("elements/test_section_axes.jl")          # B6: Iz with Ay, Iy with Az
            include("rigidlink/test_rigidlink.jl")
            include("rigidlink/test_rigidlink_reactions.jl")
            # Shell elements
            include("elements/shell/test_shell_tri3.jl")
            include("elements/shell/test_shelltri3_mitc3plus.jl")
            include("elements/shell/test_composite_mitc3plus.jl")
            include("elements/shell/test_shell_resultant_signs.jl")      # C-4
            include("elements/shell/test_benchmarks.jl")
            include("elements/shell/test_finetools_validation.jl")
            include("elements/shell/test_shell_from_mesh.jl")
            include("elements/shell/test_constrained_lines.jl")
            include("elements/shell/test_shell_geometry_update.jl")   # A-61 A0
            include("elements/shell/test_shell_shape_check.jl")       # A-61 A1
            include("elements/shell/test_mesh_near_coincident.jl")
            include("elements/shell/test_wall_panel.jl")              # M3 G-1: vertical wall panels
        end
        if tier(:guard)
            include("element_stiffness/test_released_stiffness.jl")
            include("elements/shell/test_coverage.jl")                # exact triangle ∩ polygon / disc areas
            include("elements/shell/test_shell_recovery_mitc3plus.jl")
        end
        if tier(:slow)
            include("elements/test_spring.jl")
            include("elements/test_frame_axes.jl")                  # U-5: the one axis rule
            include("element_stiffness/test_torsion_releases.jl")   # A-52(g)
            include("rigidlink/test_model_links.jl")         # 0061 piece 1: model.links, model._T
            include("rigidlink/test_floor_links.jl")         # 0061 piece 6 (L6): condense_floor(model, …)
            include("rigidlink/test_diaphragm_pdelta.jl")    # 0096 piece 0: diaphragm_links, chord K_G
            include("elements/shell/test_mitc3plus_kernels.jl")
            include("elements/shell/test_shell_section.jl")           # stiffness-form section (16 Dec 2026)
            include("elements/shell/test_shell_section_nettles.jl")   # A-494: ply stack vs Nettles RP-1351; A-750 layered shear
            include("elements/shell/test_material_orientation.jl")    # material_axis / reference_normal (16 Dec 2026)
            include("elements/shell/test_plate_analytical.jl")
            include("elements/shell/test_scordelis_lo.jl")
            include("elements/shell/test_mitc3plus_benchmarks.jl")
            include("elements/shell/test_meshing.jl")
            include("elements/shell/test_graded_mesh.jl")
            include("elements/shell/test_size_field.jl")              # 0033 D206 (B2 Gate A1)
            include("elements/shell/test_footprint_springs.jl")       # 0002 D34, plan 2.5a (B2 Gate A1)
            include("elements/shell/test_interior_nodes.jl")
            include("elements/shell/test_patch_outlines.jl")
            include("elements/shell/test_boundary_snap.jl")
            include("elements/shell/test_remesh_region.jl")          # A-61 A3
            include("elements/shell/test_degenerate_shells.jl")
            include("elements/shell/test_mesh_claims.jl")             # area D claims
            include("elements/shell/test_floor_condensation.jl")
            include("elements/shell/test_zone_move.jl")               # A-191: column-zone move (ring map)
            include("elements/shell/test_zone_band.jl")               # A-1076: edge band zone move (parallel rays, moving free edge)
        end
    end
    
    # =========================================================================
    # Loads
    # =========================================================================
    @testset "Loads" begin
        if tier(:fast)
            include("loads/test_tributary_load.jl")
            include("loads/test_linear_fem.jl")
            include("loads/test_area_load.jl")
            include("loads/test_foreign_loads.jl")          # A-32: loads on another model's objects
            include("loads/test_axial_element_loads.jl")
            include("loads/test_vertical_deflection.jl")
            include("loads/test_strip_support_moments.jl")  # L5 S6a: uncapped strip support moments per load column
        end
        if tier(:guard)
            include("loads/test_timoshenko_fef.jl")
        end
        if tier(:slow)
            include("loads/test_tributary_release_fields.jl")
            include("loads/test_tributary_moment.jl")
            include("loads/test_strip_split.jl")
            include("loads/test_strip_split_tangent.jl")
            include("loads/test_strip_split_claims.jl")      # area E: hand L with a hole, P6 invariance
            include("loads/test_strip_line.jl")              # 0092 MT1: strip lines, moment-corrected shares
            include("loads/test_eccentric_element_loads.jl")
        end
    end
    
    # =========================================================================
    # Integration & API
    # =========================================================================
    @testset "Integration & API" begin
        if tier(:fast)
            include("integration_and_api/test_mixed_model.jl")
            include("integration_and_api/test_shell_internal_forces.jl")
            include("integration_and_api/test_new_api.jl")
            include("integration_and_api/test_reaction_contract.jl")
            include("integration_and_api/test_equilibrium.jl")
            include("integration_and_api/test_mechanism.jl")             # A-10, A-13
            include("integration_and_api/test_pivot_threshold.jl")       # A-963: PIVOT_RTOL from both sides
            include("integration_and_api/test_error_contract.jl")       # 0067 §6.3 (P2)
            include("integration_and_api/test_factorization_cache.jl")
            include("integration_and_api/test_solve_dofs_load_vector.jl")
            include("integration_and_api/test_writer_deleted.jl")
            include("integration_and_api/test_drift_participation.jl")
            include("integration_and_api/test_cut_rows.jl")               # G-1, G-5 (area F)
        end
        if tier(:guard)
            include("integration_and_api/test_thread_determinism.jl")    # A-12
            include("integration_and_api/test_stiffness_factor.jl")
            include("integration_and_api/test_recovery_kernels.jl")
        end
        if tier(:slow)
            include("integration_and_api/test_stiff_recovery.jl")        # 0107: near-rigid members (A-1083)
            include("integration_and_api/test_model_solve_claims.jl")    # review step 3 A
            include("integration_and_api/test_solve_path.jl")
            include("integration_and_api/test_factor_consumers.jl")
            include("integration_and_api/test_recovery_map.jl")
            include("integration_and_api/test_recovery_free_body.jl")   # area F: rows = free-body cut (uses test_recovery_map fixtures)
            include("integration_and_api/test_recovery_map_shells.jl")   # A-8 piece 4
            include("integration_and_api/test_recovery_map_shell_plan.jl")   # G-3, C-5
            include("integration_and_api/test_cell_unit_basis.jl")        # A-17
            include("integration_and_api/test_region_cut.jl")             # M2 A1: region_cut, closure on Shell meshes
            include("integration_and_api/test_cut_links.jl")              # 0061 §5: cuts next to rigid links (S-3)
            include("integration_and_api/test_low_rank.jl")              # proposal 0039
        end
    end
    
    # =========================================================================
    # Sensitivities (implicit differentiation; needs ForwardDiff)
    # =========================================================================
    @testset "Derivatives" begin
        if tier(:fast)
            include("dynamics/test_modal_participation.jl")   # B6.low-rank-public: closed form and hand values
        end
        if tier(:guard)
            include("derivatives/test_load_sensitivities.jl")
        end
        if tier(:slow)
            include("derivatives/test_element_kernels.jl")
            include("derivatives/test_implicit_tangent.jl")
            include("derivatives/test_implicit_adjoint.jl")
            include("derivatives/test_load_kernels.jl")
            include("derivatives/test_floor_tangent.jl")
            include("derivatives/test_shell_section_seed_fd.jl")    # t / E seeds + self-weight load seed vs FD
            include("derivatives/test_forwarddiff.jl")
            include("derivatives/test_eigen_sensitivities.jl")
            include("derivatives/test_link_sensitivities.jl")      # 0061 §4: derivatives through the links
            include("derivatives/test_link_eigen.jl")              # 0061 piece 5: modal through T (L1, D6)
            include("derivatives/test_link_stability.jl")          # 0061 piece 5: buckling and P-Δ through T (L1, D7)
            include("dynamics/test_eigen_certificate.jl")     # 0066 §2.7: bound and count
            include("dynamics/test_sparse_eigen.jl")          # 0066 piece 1: certified sparse solve, SSIDS count
            include("derivatives/test_pdelta_sensitivities.jl")
            include("derivatives/test_stability_function_derivatives.jl")
        end
    end

    # =========================================================================
    # Nonlinear Analysis
    # =========================================================================
    @testset "Nonlinear Analysis" begin
        if tier(:fast)
            include("nonlinear/test_pdelta.jl")
            include("nonlinear/test_eccentric_geometric_stiffness.jl")
            include("nonlinear/test_pdelta_member_forces.jl")    # A-469
            include("nonlinear/test_shell_buckling.jl")
        end
        if tier(:slow)
            include("nonlinear/test_buckling.jl")
            include("nonlinear/test_buckling_exact.jl")
            include("nonlinear/test_buckling_border.jl")       # 0066 piece 2b: roots on the poles of K(λ)
            include("nonlinear/test_released_geometric_stiffness.jl")
            include("nonlinear/test_timoshenko_geometric_stiffness.jl")   # A-95
            include("nonlinear/test_stability_functions.jl")   # 0062 piece 1: exact element kernel
            include("nonlinear/test_pdelta_exact.jl")          # 0062 pieces 2–3: exact element in P-Δ
            include("nonlinear/test_member_loads_exact.jl")    # 0062 piece 3: Q(N), in-span field
        end
    end
    
    # =========================================================================
    # Exact properties and sensitivities
    # =========================================================================
    @testset "Sensitivity" begin
        if tier(:slow)
            include("sensitivity/test_exact_properties.jl")
            include("sensitivity/test_dynamics_exact.jl")
            include("sensitivity/test_eccentric_mass.jl")
            include("sensitivity/test_nonlinear_exact.jl")
            include("sensitivity/test_basis_tangent.jl")
            include("sensitivity/test_geometry_demand_tangent.jl")   # A-9 G5a, G5b
        end
    end
end
