module Asap

using LinearAlgebra, SparseArrays
using Random: MersenneTwister
using ArnoldiMethod: partialschur      # Krylov–Schur, the sparse eigen solve (0066)
import SPRAL_jll, OpenBLAS32_jll       # the inertia count (SSIDS) and its LP64 BLAS (0066 §1.3)

# =============================================================================
# SI NUMBERS
# =============================================================================
# Every value in Asap is a plain Float64 in SI units (m, N, Pa, kg, s, rad), and every
# geometric input is plain coordinates: points as `NTuple{2,Float64}`/`NTuple{3,Float64}`
# in m, triangles as index triples. Asap takes no `Unitful` quantities: a
# caller holding them converts each one at the call site with a named unit
# (`ustrip(u"m", x)`); the Quantity extension was deleted (0067 D17).

"""
    _si_number(x, what, unit) -> Float64

A keyword or seed value, which must be a plain number in SI (`unit` names it). Keywords
and seeds take SI numbers only: a `Unitful` quantity is refused, never stripped here
(convert it at the call site, naming the unit).
"""
_si_number(x::Real, what, unit) = Float64(x)
_si_number(x, what, unit) = throw(ArgumentError(
    "$what takes a plain number in $unit (SI); got $(repr(x)). Convert at the call site, naming the unit."))

include("tolerances.jl")
include("threading.jl")
include("Model/edit_log.jl")             # EditLog, _Frozen (proposal 0060)

include("Sections/section.jl")
include("Sections/shell_section.jl")
export Section
export ShellSection
# Section helpers
export is_timoshenko
export is_bernoulli_euler

include("Nodes/nodes.jl")
include("Nodes/utilities.jl")
export Node
export fixnode!

include("Elements/elements.jl")
include("Elements/K.jl")
include("Elements/shell/shell.jl")       # Full shell elements (membrane + bending)
include("Elements/shell/coverage.jl")     # Exact area of triangle ∩ polygon / disc
include("Elements/shell/floor_condensation.jl")  # Floor in-plane superelement (static condensation)
# Shell meshing utilities
include("Elements/shell/meshing/delaunay_mesh.jl")
include("Elements/shell/meshing/structured_mesh.jl")
include("Elements/shell/meshing/mesh_constraints.jl")
include("Elements/shell/meshing/shell_builders.jl")
include("Elements/shell/meshing/mesh_refinement.jl")
include("Elements/shell/meshing/degenerate_shells.jl")
include("Elements/shell/meshing/zone_move.jl")              # A-191: frozen ring map, column-zone move
include("Elements/spring.jl")            # Grounded spring elements
include("Elements/utilities.jl")
export Element
export Release
export element_release
export FixedFixed
export FixedFree
export FreeFixed
export FreeFree
export has_eccentricity
export ShellElement
export ShellTri3
# Floor diaphragm superelement (in-plane static condensation)
export FloorCondensation
export FloorCondensationCache
export condense_floor
export scaled_floor_stiffness
export floor_dof_index
export floor_load_index
export condense_floor_load
export recover_floor_displacements
export Spring
export spring_stiffness
export translational_stiffness
export rotational_stiffness
# Shell creation
export ShellPatch
export ShellRegion
export region_triangles
export footprint_links
export Shell
export remesh_region
export collapse_degenerate_shells!
export shell_shape_ok
export ZoneMap, zone_map, move_zones!
export get_nodes
export stress
export bending_moments, bending_moments!
export material_axes
export membrane_forces

# DYNAMICS - Mass matrices for modal/dynamic analysis
include("Dynamics/mass.jl")
export MassMatrixType
export MASS_CONSISTENT
export MASS_CONSISTENT_NO_ROTATION
export MASS_LUMPED
export local_mass
export global_mass
export global_mass!

# LOADS - Basic load types
include("Loads/loads.jl")
include("Loads/fixed_end_forces.jl")
include("Model/tracking.jl")             # the input-field table and setproperty! (0060)
export AbstractLoad
export NodeForce
export NodeMoment
export LineLoad
export PointLoad
export TributaryLoad
export AreaLoad
export intensities
export nodal_forces

# Tributary geometry: polygon utilities and the one-way strip sweep behind `strip_split`
include("Tributary/utils.jl")
include("Tributary/polygon_utils.jl")
include("Tributary/one_way.jl")

include("Loads/strip_split.jl")          # A-47 3b: cell pressure onto edge beams
include("Tributary/strip_line.jl")       # 0092 MT1: strip-line support moments
export TributarySplit, strip_split, strip_split_tangent, pressure_seed, strip_line_moments,
       strip_line_moments_tangent

include("Model/model/model_common.jl")
include("Model/model/mixed_model.jl")
# Model type (frames + shells)
export Model
# Model helpers
export has_frame_elements
export has_shell_elements
export is_mixed
export all_elements
export n_elements


include("Model/preprocessing/dof_indexing.jl")
include("Model/preprocessing/element_processing.jl")
include("Model/preprocessing/load_assembly.jl")
include("Model/preprocessing/scatter_map.jl")
include("Model/preprocessing/stiffness_assembly.jl")
include("Model/preprocessing/spring_assembly.jl")
include("Model/postprocessing.jl")
include("Model/analysis_error.jl")  # AsapAnalysisError (Register A-13)
include("Model/analysis/processing_pipeline.jl")
include("Model/analysis/linear_solve.jl")
include("Model/analysis/legacy_writer.jl")
include("Model/analysis/drift_participation.jl")
include("Model/analysis/model_updates.jl")
include("Model/analysis/stiffness_scatter.jl")
include("Model/analysis/sensitivity.jl")
include("Model/analysis/low_rank.jl")
# RigidLink defines methods on Model and calls process!/post_process!,
# so it must be included after the Model + analysis includes above.
include("Elements/rigidlink.jl")         # Rigid kinematic-offset links (master/slave reduction)
include("Model/equilibrium.jl")      # Global equilibrium check (Register A-11)
export check_equilibrium
export AsapAnalysisError
export RigidLink
export RigidLinkCondensation
export build_condensation
export solve_condensed
export rigid_link_transformation
export process!
export update!
export solve!
export solve
export StiffnessFactor, factor_stiffness, refactor!
export load_matrix, cell_unit_basis, full_displacements
export ElementChange, changed_solve, change_ranking
export drift_participation, DriftParticipation, BatchedDriftParticipation
export linear_response
export assemble_stiffness
export populate_globalID!
export add_springs!
# Sensitivities by implicit differentiation (need `using ForwardDiff`)
export ParameterSeed
export displacement_tangent
export displacement_adjoint, compliance_gradient
export condense_floor_tangent, condense_floor_adjoint

# DYNAMICS - Modal analysis (requires Model to be defined)
include("Dynamics/sparse_eigen.jl")   # the certified sparse eigen solve (0066)
include("Dynamics/modal.jl")
export ModalResult
export modal_analysis
export modal_participation
export natural_frequencies
export mode_shapes
export assemble_mass_matrix
export assemble_mass_matrix!

# SECOND-ORDER ANALYSIS - P-delta, buckling
include("Nonlinear/_nonlinear.jl")
# Result types
export BucklingResult
export PDeltaResult
# Geometric stiffness (advanced use)
export local_geometric_stiffness
export geometric_stiffness
export assemble_geometric_stiffness
export solve_buckling!
export solve_pdelta!
# Convenience functions
export critical_load_factor
export is_stable
# Sensitivities of modes, buckling and P-Δ (register A-14; need `using ForwardDiff`).
# After Dynamics and Nonlinear: they take ModalResult / BucklingResult and the mass and
# geometric stiffness kernels.
include("Model/analysis/eigen_sensitivity.jl")
export modal_tangent
export modal_cluster_tangent
export mode_shape_tangent, modal_participation_tangent
export buckling_tangent
export pdelta_tangent, pdelta_adjoint, pdelta_demand_tangent, pdelta_demand_adjoint

# ANALYSIS - Internal forces and displacements
include("Analysis/translations.jl")
include("Analysis/force_functions.jl")
include("Analysis/force_analysis/types.jl")
include("Analysis/force_analysis/load_contributions.jl")
include("Analysis/force_analysis/recovery.jl")
include("Analysis/force_analysis/elemental_load_index.jl")
include("Analysis/displacements.jl")
include("Analysis/force_displacement.jl")
include("Analysis/shell_forces/types.jl")
include("Analysis/shell_forces/recovery.jl")
include("Analysis/recovery_map.jl")      # D = R·U + C (A-8 piece 3)
include("Model/analysis/pdelta_sensitivity.jl")   # after recovery_map: its demand rows (0062 §5.2)
export RecoveryRow, RecoveryMap, ShellCut, region_cut, recovery_map, demands!, demand_tangent, demand_adjoint
export etype2DOF
export ElementInternalForces, ElementForceAndDisplacement, ElementProps
export get_elemental_loads
export ElementDisplacements
export displacements
export element_max_deflections
# Shell internal forces
export ShellInternalForces, ShellForcesWorkspace
# Shell plan centroid
export shell_centroid

if ccall(:jl_generating_output, Cint, ()) == 1
    include("precompile_workload.jl")
end

function __init__()
    # Per-thread scratch is sized here, not at precompile. See threading.jl.
    _init_thread_pools!()
    _ssids_init!()   # OpenMP variables and the LP64 BLAS of the inertia count (0066 §1.3)
end

end
