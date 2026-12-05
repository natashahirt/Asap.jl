module Asap

using LinearAlgebra, SparseArrays

# =============================================================================
# SI NUMBERS
# =============================================================================
# Every value in Asap is a plain Float64 in SI units (m, N, Pa, kg, s, rad), and every
# geometric input is plain coordinates: points as `NTuple{2,Float64}`/`NTuple{3,Float64}`
# in m, triangles as index triples. Neither Unitful nor Meshes is a dependency of the
# core; both are weak dependencies, used only at the input boundary:
# - `AsapUnitfulExt` (loads with Unitful) converts Quantity inputs to SI once;
# - `AsapMeshesExt` (loads with Meshes, which brings Unitful) converts Meshes inputs
#   (`Point`, `Ring`, `Polygon`/`Ngon`, `SimpleMesh`) to plain coordinates in m and
#   calls the plain-coordinate core methods.

"""Standard gravity in m/s² (SI), a plain `Float64`: the one value of g in Asap."""
const _STANDARD_GRAVITY = 9.80665

"""
    _si_number(x, what, unit) -> Float64

A keyword or seed value, which must be a plain number in SI (`unit` names it). Keywords
and seeds take SI numbers only: a `Unitful` quantity is refused, never stripped here
(convert it at the call site, naming the unit).
"""
_si_number(x::Real, what, unit) = Float64(x)
_si_number(x, what, unit) = throw(ArgumentError(
    "$what takes a plain number in $unit (SI); got $(repr(x)). Convert at the call site, naming the unit."))

include("threading.jl")

# =============================================================================
# GLOBAL AXES
# =============================================================================

# global axes
const globalX::Vector{Float64} = [1., 0., 0.]
const globalY::Vector{Float64} = [0., 1., 0.]
const globalZ::Vector{Float64} = [0., 0., 1.]

include("Materials/material.jl")
include("Sections/section.jl")
include("Materials/layup.jl")
# ShellMaterial is exported as a convenience type for shell elements.
export AbstractCrossSection
export Section
export TrussSection
export ShellMaterial
# Section helpers
export is_timoshenko
export is_bernoulli_euler
# Composite materials (core infrastructure only - define presets in your project)
export Ply
export Laminate
export thickness
export isotropic_ply
export laminate_stiffnesses
export laminate_transverse_shear_stiffness
export laminate_inertias
export symmetric_laminate

# =============================================================================
# POLYGONAL SECTIONS (AsapSections)
# =============================================================================
# Arbitrary polygonal cross-section geometry: area, inertia, centroid, plastic
# moduli, and Sutherland-Hodgman depth/compression-zone analysis.
include("Sections/AsapSections/AsapSections.jl")
using .AsapSections
# Types
export AbstractPolygonalSection, PolygonalSection
export SolidSection, VoidSection, CompoundSection, OffsetSection
export SectionProperties
# Geometry utilities
export poly_area
export center_at_centroid!
export rotate_section!
export translate_section!
# Depth / compression-zone analysis
export sutherland_hodgman, sutherland_hodgman_abs
export intersection
export depth_map, depth_map_abs
export area_from_depth, area_from_depth_abs
export depth_from_area

include("Nodes/nodes.jl")
include("Nodes/utilities.jl")
export Node
export TrussNode
export planarize!
export fixnode!

include("Elements/elements.jl")
include("Elements/parametricelements.jl")
include("Elements/K.jl")
include("Elements/R.jl")
include("Elements/shell/shell.jl")       # Full shell elements (membrane + bending)
include("Elements/shell/composite.jl")   # Composite laminate shells
include("Elements/shell/floor_condensation.jl")  # Floor in-plane superelement (static condensation)
include("Elements/shell/meshing.jl")     # Shell meshing utilities
include("Elements/spring.jl")            # Grounded spring elements
include("Elements/utilities.jl")
export Element
export ParametricFrameElement
export TrussElement
export Release
export FixedFixed
export FixedFree
export FreeFixed
export FreeFree
export has_eccentricity
export orient_up_eccentricity
export ShellElement
export ShellTri3
export CompositeShellTri3
# Floor diaphragm superelement (in-plane static condensation)
export FloorCondensation
export FloorCondensationCache
export condense_floor
export scaled_floor_stiffness
export floor_dof_index
export floor_node_dof
export condense_floor_load
export recover_floor_displacements
export Spring
export spring_stiffness
export translational_stiffness
export rotational_stiffness
# Shell creation
export ShellSection
export ShellPatch
export Shell
export collapse_degenerate_shells!
export VaultShell
export get_vault_mesh_data
export mesh
export get_nodes
# Diaphragm (rigid in-plane, massless)
export DiaphragmSection
export RigidDiaphragm
export Diaphragm
export stress
export bending_moments, bending_moments!, ShellMomentWorkspace
export membrane_forces
export ply_stresses
export release!
export endpoints
export midpoint
export axial_force

# DYNAMICS - Mass matrices for modal/dynamic analysis
include("Dynamics/mass.jl")
export MassMatrixType
export MASS_CONSISTENT
export MASS_CONSISTENT_NO_ROTATION
export MASS_LUMPED
export MASS_LUMPED_NO_ROTATION
export local_mass
export global_mass
export global_mass!

# LOADS - Basic load types (loads.jl defines TributaryLoad used by shell_loads)
include("Loads/loads.jl")
include("Loads/utilities.jl")
include("Loads/fixed_end_forces.jl")
export AbstractLoad
export NodeForce
export NodeMoment
export LineLoad
export GravityLoad
export PointLoad
export TributaryLoad
export AreaLoad
export SelfWeight
export intensities
export nodal_forces
export fem_quadratic_segment

# TRIBUTARY AREA COMPUTATION
# Must be included before shell_loads.jl (which uses get_tributary_polygons)
include("Tributary/_tributary.jl")
# Types
export TributaryPolygon
export TributaryBuffers
export VertexTributary
export SpanInfo
# Edge tributaries (straight skeleton / one-way)
export get_tributary_polygons
export get_tributary_polygons_isotropic
export get_tributary_polygons_one_way
export vertices  # for converting parametric → absolute coords
# Vertex tributaries (Voronoi)
export compute_voronoi_tributaries
# Span calculations
export get_polygon_span
export governing_spans
export short_span, long_span, two_way_span, longer_axis_span
# Polygon utilities
export is_convex_polygon

# Shell-to-beam load distribution (requires Tributary)
include("Loads/shell_loads.jl")

include("Model/model.jl")
include("Model/utilities.jl")
# Model types
export AbstractModel
export ElementModel    # Base for single-element-type models
export Model           # Unified model (frames + shells)
export FrameModel      # Frame elements only (FrameModel <: ElementModel)
export ShellModel      # Shell elements only (ShellModel <: ElementModel)
export TrussModel      # Truss elements only (TrussModel <: ElementModel)
# Model helpers
export has_frame_elements
export has_shell_elements
export is_mixed
export all_elements
export n_elements
export update_DOF!
export connectivity
export node_positions
export volume


include("Model/preprocessing.jl")
include("Model/parametricprocessing.jl")
include("Model/postprocessing.jl")
include("Model/analysis.jl")
# RigidLink defines methods on AbstractModel and calls process!/post_process!,
# so it must be included after the Model + analysis includes above.
include("Elements/rigidlink.jl")         # Rigid kinematic-offset links (master/slave reduction)
include("Model/release_copy.jl")
include("Model/equilibrium.jl")      # Global equilibrium check (Register A-11)
export check_equilibrium
export EquilibriumError
export with_releases
export RigidLink
export RigidLinkFactorCache
export RigidLinkCondensation
export RigidLinkCondensationCache
export build_condensation
export solve_condensed
export rigid_link_transformation
export process!
export update!
export stale_frame_elements
export solve!
export solve
export factorize!, clear_factorization!
export StiffnessFactor, factor_stiffness, refactor!
export drift_participation, DriftParticipation, BatchedDriftParticipation
export linear_response
export ANALYSIS_TYPES
export available_analyses
export supports_analysis
export assemble_stiffness
export assemble_stiffness!
export populate_globalID!
export add_springs!
# Sensitivities by implicit differentiation (need `using ForwardDiff`)
export ParameterSeed
export displacement_tangent
export displacement_adjoint
export condense_floor_tangent

# DYNAMICS - Modal analysis (requires Model to be defined)
# Primary API: solve!(model, :modal)
include("Dynamics/modal.jl")
export ModalResult
export modal_analysis
export modal!                 # or solve!(model, :modal)
export modal
export natural_frequencies
export mode_shapes
export assemble_mass_matrix
export assemble_mass_matrix!
export print_modal_summary

# SECOND-ORDER ANALYSIS - P-delta, buckling
# Primary API: solve!(model, :buckling), solve!(model, :pdelta), etc.
include("Nonlinear/_nonlinear.jl")
# Result types
export BucklingResult
export PDeltaResult
# Geometric stiffness (advanced use)
export local_geometric_stiffness
export geometric_stiffness
export assemble_geometric_stiffness
# Direct solver access (also available via solve!(model, :symbol))
export solve_buckling!        # or solve!(model, :buckling)
export solve_pdelta!          # or solve!(model, :pdelta)
# Convenience functions
export critical_load_factor
export is_stable
# Summary printing
export print_buckling_summary
export print_pdelta_summary

# ANALYSIS - Internal forces and displacements
include("Analysis/translations.jl")
include("Analysis/force_functions.jl")
include("Analysis/force_analysis.jl")
include("Analysis/displacements.jl")
include("Analysis/force_displacement.jl")
include("Analysis/shell_forces.jl")
include("Analysis/shell_queries.jl")
export etype2DOF
export planarDOFs
export groupbyid
export ElementInternalForces, ElementForceAndDisplacement, ElementProps
export ForceEnvelopes
export moments!, shears!
export load_envelopes
export get_elemental_loads, clear_elemental_loads!
export ElementDisplacements
export displacements
export element_max_deflections
# Shell internal forces
export ShellInternalForces, ShellForcesWorkspace
export principal_moments
export principal_forces
export von_mises_stress
export max_surface_stresses
# Shell displacements
export ShellDisplacements
export max_deflection
# Unified interface (dispatches to ElementInternalForces or ShellInternalForces)
export InternalForces
export Displacements
# Shell spatial queries and region integration
export shell_centroid
export shell_centroid_3d
export shell_tris_at_point
export shell_tris_in_region

function __init__()
    # Per-thread scratch is sized here, not at precompile. See threading.jl.
    _init_thread_pools!()
end

end
