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

include("Nodes/nodes.jl")
include("Nodes/utilities.jl")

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
include("Elements/spring.jl")            # Grounded spring elements
include("Elements/utilities.jl")

# DYNAMICS - Mass matrices for modal/dynamic analysis
include("Dynamics/mass.jl")

# LOADS - Basic load types
include("Loads/loads.jl")
include("Loads/fixed_end_forces.jl")
include("Model/tracking.jl")             # the input-field table and setproperty! (0060)

# Tributary geometry: polygon utilities and the one-way strip sweep behind `strip_split`
include("Tributary/utils.jl")
include("Tributary/polygon_utils.jl")
include("Tributary/one_way.jl")

include("Loads/strip_split.jl")          # A-47 3b: cell pressure onto edge beams
include("Tributary/strip_line.jl")       # 0092 MT1: strip-line support moments

include("Model/model/model_common.jl")
include("Model/model/mixed_model.jl")

include("Model/preprocessing/dof_indexing.jl")
include("Model/preprocessing/element_processing.jl")
include("Model/preprocessing/load_assembly.jl")
include("Model/preprocessing/scatter_map.jl")
include("Model/preprocessing/stiffness_assembly.jl")
include("Model/preprocessing/spring_assembly.jl")
include("Model/postprocessing.jl")
include("Model/cluster_recovery.jl")   # near-rigid members: flag and 256-bit cluster recovery (0107)
include("Model/analysis_error.jl")  # AsapAnalysisError (Register A-13)
include("Model/analysis/processing_pipeline.jl")
include("Model/analysis/linear_solve.jl")
include("Model/analysis/drift_participation.jl")
include("Model/analysis/model_updates.jl")
include("Model/analysis/stiffness_scatter.jl")
include("Model/analysis/sensitivity.jl")
include("Model/analysis/low_rank.jl")
include("Elements/shell/meshing/zone_move.jl")   # A-191: frozen ring map, column-zone move (after Model: move_zones!(model::Model, …))
# RigidLink defines methods on Model and calls process!/post_process!,
# so it must be included after the Model + analysis includes above.
include("Elements/rigidlink.jl")         # Rigid kinematic-offset links (master/slave reduction)
include("Model/equilibrium.jl")      # Global equilibrium check (Register A-11)

# DYNAMICS - Modal analysis (requires Model to be defined)
include("Dynamics/sparse_eigen.jl")   # the certified sparse eigen solve (0066)
include("Dynamics/modal.jl")

# SECOND-ORDER ANALYSIS - P-delta, buckling
include("Nonlinear/_nonlinear.jl")
# Sensitivities of modes, buckling and P-Δ (register A-14; need `using ForwardDiff`).
# After Dynamics and Nonlinear: they take ModalResult / BucklingResult and the mass and
# geometric stiffness kernels.
include("Model/analysis/eigen_sensitivity.jl")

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

# =============================================================================
# The public surface (proposal 0067 §2): every exported name, by group. A name not
# listed here is internal (reachable as `Asap.x`, free to change); the engine must not
# use it (test/test_frozen_surface.jl, snapshot/surface.jl).
# =============================================================================
# Inputs: sections, nodes, elements
export Section, ShellSection, Node, fixnode!, FrameElement, Element, element_release, Spring, add_springs!
export RigidLink, diaphragm_links, footprint_links, ShellElement, ShellTri3
# Meshing
export Shell, ShellPatch, ShellRegion, region_triangles, remesh_region, wall_panel   # wall_panel: M3 spec G-1
# Column-zone move (0037 D219, A-191; 0067 U-c, user 25 Dec 2026)
export ZoneMap, zone_map, move_zones!
# Loads and tributary
export AbstractLoad, ElementLoad, NodeForce, NodeMoment, LineLoad, PointLoad, TributaryLoad, AreaLoad
export TributarySplit, strip_split, strip_split_tangent, pressure_seed, strip_line_moments,
       strip_line_moments_tangent, strip_line_support_moments
# Model
export Model, process!, update!, check_equilibrium, AsapAnalysisError, ANALYSIS_ERROR_KINDS
# Solve
export StiffnessFactor, factor_stiffness, refactor!, load_matrix, solve, cell_unit_basis
export solve_dofs, load_vector   # 0067 P10: the factor's DOF order and the full load vector
export full_displacements, changed_solve, change_ranking, ElementChange
# Recovery
export RecoveryRow, RecoveryMap, recovery_map, demands!, ShellCut, region_cut, shell_centroid
export material_axes
# Floor condensation
export FloorCondensation, condense_floor, scaled_floor_stiffness, floor_dof_index
export floor_load_index, condense_floor_load, recover_floor_displacements
# Derivatives
export ParameterSeed, displacement_tangent, displacement_adjoint, demand_tangent
export condense_floor_tangent, pdelta_demand_tangent, pdelta_demand_adjoint
# Dynamics, second order
export MassMatrixType, MASS_CONSISTENT, MASS_LUMPED, ModalResult, modal_analysis, assemble_mass_matrix
export natural_frequencies, critical_load_factor   # 0067 U-d (D-3: the Hz accessor; 0066: Inf iff count == 0)
export modal_participation, modal_tangent, modal_cluster_tangent, mode_shape_tangent
export modal_participation_tangent, BucklingResult, PDeltaResult
export assemble_geometric_stiffness, chord_geometric_stiffness, unreduced_chord_geometric_stiffness,
       solve_buckling!, solve_pdelta!, buckling_tangent
export pdelta_tangent, pdelta_adjoint

if ccall(:jl_generating_output, Cint, ()) == 1
    include("precompile_workload.jl")
end

function __init__()
    # Per-thread scratch is sized here, not at precompile. See threading.jl.
    _init_thread_pools!()
    _ssids_init!()   # OpenMP variables and the LP64 BLAS of the inertia count (0066 §1.3)
end

end
