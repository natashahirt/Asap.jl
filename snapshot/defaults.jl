# The default of every keyword of an exported method (proposal 0067 §5.2), written by hand
# from the source and checked against it once (24 Dec 2026, Asap 0.14.0 + 0067 P1–P3).
# Julia does not expose a keyword's default by reflection, so snapshot/surface.jl cannot
# see a changed default; test/test_frozen_defaults.jl makes this table true: for each row
# it calls the method once omitting the keyword and once passing the value below, and
# requires equal results. A changed default is a breaking change (§5.6).
#
# `form` is the method as `name(positional argument names)`, as in snapshot/surface.jl.
# `kind`:
#   :keyword     a keyword's declared default;
#   :positional  a positional argument's default (the method with the argument omitted);
#   :effective   the value the body substitutes for a sentinel default (`nothing`): the
#                call that omits the keyword is compared with one that passes this value.
#                A fifth element gives the call's context: `omit`, keywords left out of
#                the fixture, and `with`, keywords passed in both calls (the substitution
#                is conditional on them; a function value is called for a fresh input).
# Sentinels with no constant substitute are not rows of this kind (each depends on the
# geometry or means "absent"): ShellTri3's and Shell's `material_axis` (`nothing`: no
# material axis, stored as (0, 0, 0)), Shell's `refinement_targets = :auto` (the interior
# nodes and patches), `mesh_density_warn_shortest_side_m` (the outline's shortest side),
# region_cut's `origin`/`axis` (the cut's straight edge), and the `nothing` of
# ShellSection's fields, `geometric_stiffness`, `delta`, `loads` and `state` (not given).
# `required` lists the keywords that have no default (omitting one throws). Every keyword
# of every exported method is in exactly one of the two lists (checked by the test).
# Values are literal, not the named constants they come from (FLOOR_PLANAR_RTOL,
# PIVOT_RTOL), so a changed constant is a changed default.
(
    defaults = [
        # Loads
        ("AreaLoad(shells, pressure)", :direction, (0.0, 0.0, -1.0), :keyword),
        ("AreaLoad(shells, pressure)", :id, :areaload, :keyword),
        ("AreaLoad(shell, pressure)", :direction, (0.0, 0.0, -1.0), :keyword),
        ("AreaLoad(shell, pressure)", :id, :areaload, :keyword),
        ("AreaLoad(shell, load_vector)", :id, :areaload, :keyword),
        ("AreaLoad(shells, load_vector)", :id, :areaload, :keyword),
        ("LineLoad(element, value)", :id, :lineload, :keyword),
        ("NodeForce(node, value)", :id, :force, :keyword),
        ("NodeForce(nodes, index, value)", :id, :force, :keyword),
        ("NodeMoment(node, value)", :id, :moment, :keyword),
        ("PointLoad(element, position, value)", :id, :pointload, :keyword),
        ("TributaryLoad(element, positions, widths, pressure)", :direction, (0.0, 0.0, -1.0), :positional),
        ("TributaryLoad(element, positions, widths, pressure)", :id, :tributaryload, :keyword),
        ("TributaryLoad(element, positions, widths, pressure)", :moment_positions, Float64[], :keyword),
        ("TributaryLoad(element, positions, widths, pressure)", :moments, NTuple{3, Float64}[], :keyword),
        ("TributaryLoad(element, positions, widths, pressure, direction)", :id, :tributaryload, :keyword),
        ("TributaryLoad(element, positions, widths, pressure, direction)", :moment_positions, Float64[], :keyword),
        ("TributaryLoad(element, positions, widths, pressure, direction)", :moments, NTuple{3, Float64}[], :keyword),
        # Inputs
        ("Node(position, dofs)", :id, :node, :keyword),
        ("Node(position, fixity)", :id, :node, :keyword),
        ("Element(nodeStart, nodeEnd, section)", :id, :element, :keyword),
        ("Element(nodeStart, nodeEnd, section)", :release, :fixedfixed, :keyword),
        ("Element(nodeStart, nodeEnd, section)", :eccentricity, nothing, :keyword),
        ("Element(nodeStart, nodeEnd, section)", :eccentricity, (0.0, 0.0, 0.0, 0.0), :effective,
         (omit = (), with = (;))),
        ("RigidLink(nodeA, nodeB)", :release, (false, false, false, false, false, false), :keyword),
        ("RigidLink(nodeA, nodeB)", :id, :rigidlink, :keyword),
        ("Section()", :Ay, Inf, :keyword),
        ("Section()", :Az, Inf, :keyword),
        ("ShellSection()", :t, nothing, :keyword),
        ("ShellSection()", :E, nothing, :keyword),
        ("ShellSection()", :ν, nothing, :keyword),
        ("ShellSection()", :ρ, nothing, :keyword),
        ("ShellSection()", :A, nothing, :keyword),
        ("ShellSection()", :B, nothing, :keyword),
        ("ShellSection()", :D, nothing, :keyword),
        ("ShellSection()", :As, nothing, :keyword),
        ("ShellSection()", :m, nothing, :keyword),
        ("ShellSection()", :S, nothing, :keyword),
        ("ShellSection()", :I, nothing, :keyword),
        ("ShellSection(plies)", :offset, 0.0, :keyword),
        ("ShellTri3(nodes, section)", :id, :shell, :keyword),
        ("ShellTri3(nodes, section)", :drilling_scale, 1.0, :keyword),
        ("ShellTri3(nodes, section)", :membrane_only, false, :keyword),
        ("ShellTri3(nodes, section)", :material_axis, nothing, :keyword),
        ("ShellTri3(nodes, section)", :reference_normal, (0.0, 0.0, 1.0), :keyword),
        ("Spring(node)", :kx, 0.0, :keyword),
        ("Spring(node)", :ky, 0.0, :keyword),
        ("Spring(node)", :kz, 0.0, :keyword),
        ("Spring(node)", :krx, 0.0, :keyword),
        ("Spring(node)", :kry, 0.0, :keyword),
        ("Spring(node)", :krz, 0.0, :keyword),
        ("Spring(node)", :id, :spring, :keyword),
        ("ParameterSeed()", :nodes, (), :keyword),
        ("ParameterSeed()", :frames, (), :keyword),
        ("ParameterSeed()", :shells, (), :keyword),
        ("ParameterSeed()", :springs, (), :keyword),
        ("ParameterSeed()", :loads, (), :keyword),
        ("ParameterSeed()", :factor, 0.0, :keyword),
        # Meshing
        ("ShellPatch(vertices, center, section)", :id, :patch, :keyword),
        ("ShellPatch(vertices, section)", :id, :patch, :keyword),
        ("ShellPatch(cx, cy, c1, c2, section)", :id, :patch, :keyword),
        ("ShellRegion(vertices)", :holes, Vector{NTuple{2, Float64}}[], :keyword),
        ("Shell(corners, n, section)", :id, :shell, :keyword),
        ("Shell(corners, n, section)", :interior_nodes, Asap.Node[], :keyword),
        ("Shell(corners, n, section)", :interior_patches, Asap.ShellPatch[], :keyword),
        ("Shell(corners, n, section)", :regions, Asap.ShellRegion[], :keyword),
        ("Shell(corners, n, section)", :interior_constrained_lines, Vector{NTuple{2, Float64}}[], :keyword),
        ("Shell(corners, n, section)", :holes, [], :keyword),
        ("Shell(corners, n, section)", :edge_support_type, nothing, :keyword),
        ("Shell(corners, n, section)", :target_edge_length, nothing, :keyword),
        ("Shell(corners, n, section)", :refinement_edge_length, nothing, :keyword),
        ("Shell(corners, n, section)", :refinement_radius, nothing, :keyword),
        ("Shell(corners, n, section)", :refinement_targets, :auto, :keyword),
        ("Shell(corners, n, section)", :region_edge_length, Pair{Symbol, Float64}[], :keyword),
        ("Shell(corners, n, section)", :mesh_density_warn_shortest_side_m, nothing, :keyword),
        ("Shell(corners, n, section)", :material_axis, nothing, :keyword),
        ("Shell(corners, n, section)", :reference_normal, (0.0, 0.0, 1.0), :keyword),
        ("Shell(corners, section)", :n, nothing, :keyword),
        ("Shell(corners, section)", :id, :shell, :keyword),
        ("Shell(corners, section)", :interior_nodes, Asap.Node[], :keyword),
        ("Shell(corners, section)", :interior_patches, Asap.ShellPatch[], :keyword),
        ("Shell(corners, section)", :regions, Asap.ShellRegion[], :keyword),
        ("Shell(corners, section)", :interior_constrained_lines, Vector{NTuple{2, Float64}}[], :keyword),
        ("Shell(corners, section)", :holes, [], :keyword),
        ("Shell(corners, section)", :edge_support_type, nothing, :keyword),
        ("Shell(corners, section)", :target_edge_length, nothing, :keyword),
        ("Shell(corners, section)", :target_edge_length, 0.25, :effective,     # m, with `n` omitted too
         (omit = (:n,), with = (;))),
        ("Shell(corners, section)", :refinement_edge_length, nothing, :keyword),
        ("Shell(corners, section)", :refinement_radius, nothing, :keyword),
        ("Shell(corners, section)", :refinement_radius, 0.5, :effective,       # 5 × refinement_edge_length
         (omit = (:n,), with = (target_edge_length = 0.25, refinement_edge_length = 0.1,
                                interior_nodes = () -> [Asap.Node([0.5, 0.5, 0.0], :free)]))),
        ("Shell(corners, section)", :refinement_targets, :auto, :keyword),
        ("Shell(corners, section)", :region_edge_length, Pair{Symbol, Float64}[], :keyword),
        ("Shell(corners, section)", :mesh_density_warn_shortest_side_m, nothing, :keyword),
        ("Shell(corners, section)", :material_axis, nothing, :keyword),
        ("Shell(corners, section)", :reference_normal, (0.0, 0.0, 1.0), :keyword),
        ("strip_split(outline, beams, axes, edge_types, pressure)", :holes, Vector{NTuple{2, Float64}}[], :keyword),
        ("strip_split(outline, beams, axes, edge_types, pressure)", :end_moments, nothing, :keyword),
        ("strip_split(outline, beams, axes, edge_types, pressure)", :envelope, false, :keyword),
        ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :holes, Vector{NTuple{2, Float64}}[], :keyword),
        ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :dholes, Vector{NTuple{2, Float64}}[], :keyword),
        ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :nodes, (), :keyword),
        ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :end_moments, nothing, :keyword),
        ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :dend_moments, nothing, :keyword),
        ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :envelope, false, :keyword),
        # One empty hole list per panel, a default computed from `outlines`: its value on the
        # fixture's two panels (0092 piece 1, Asap 0.16.0).
        ("strip_line_moments(outlines, axes, edge_types)", :holes,
         [Vector{NTuple{2, Float64}}[], Vector{NTuple{2, Float64}}[]], :keyword),
        ("strip_line_moments_tangent(end_moments, outlines, doutlines, axes, edge_types)", :holes,
         [Vector{NTuple{2, Float64}}[], Vector{NTuple{2, Float64}}[]], :keyword),
        ("strip_line_moments_tangent(end_moments, outlines, doutlines, axes, edge_types)", :dholes,
         [Vector{NTuple{2, Float64}}[], Vector{NTuple{2, Float64}}[]], :keyword),
        # Model, solve, recovery
        ("update!(model)", :values_only, false, :keyword),
        ("update!(model)", :loads_only, false, :keyword),
        ("update!(model)", :geometry, false, :keyword),
        ("check_equilibrium(model, f, U, basis)", :rtol, 1e-8, :keyword),
        ("factor_stiffness(model)", :geometric_stiffness, nothing, :keyword),
        ("factor_stiffness(model)", :exclude_shells, false, :keyword),
        ("refactor!(f, model)", :geometric_stiffness, nothing, :keyword),
        ("recovery_map(model, f, rows, basis)", :cuts, Asap.ShellCut[], :keyword),
        ("recovery_map(model, f, rows, basis)", :geometric_stiffness, nothing, :keyword),
        ("footprint_links(shells, column, outline)", :id, :footprint, :keyword),
        ("wall_panel(p1, p2, levels, section)", :lines, Float64[], :keyword),
        ("wall_panel(p1, p2, levels, section)", :nodes, Node[], :keyword),
        ("region_cut(model, shells, regions, tri, id, edges)", :loop, 1, :keyword),
        ("region_cut(model, shells, regions, tri, id, edges)", :origin, nothing, :keyword),
        ("region_cut(model, shells, regions, tri, id, edges)", :axis, nothing, :keyword),
        # Floor condensation
        ("condense_floor(model, retained)", :factor, 1.0, :keyword),
        ("condense_floor(model, retained)", :planar_rtol, 1e-6, :keyword),
        ("condense_floor(model, retained)", :pivot_rtol, 1e-10, :keyword),
        ("recover_floor_displacements(fc, u_b)", :loads, nothing, :keyword),
        ("load_vector(model)", :loads, nothing, :keyword),
        # Derivatives
        ("displacement_tangent(model, f, U, basis, seeds)", :delta, nothing, :keyword),
        # Dynamics, second order
        ("modal_analysis(model)", :n_modes, 6, :keyword),
        ("modal_analysis(model)", :mass_type, Asap.MASS_CONSISTENT, :keyword),
        ("assemble_mass_matrix(model)", :type, Asap.MASS_CONSISTENT, :keyword),
        ("natural_frequencies(model)", :n_modes, 6, :keyword),
        ("natural_frequencies(model)", :mass_type, Asap.MASS_CONSISTENT, :keyword),
        ("move_zones!(model, shells, regions, moves)", :min_angle, deg2rad(20), :keyword),
        ("zone_map(shells, centre, loops)", :direction, nothing, :keyword),
        ("zone_map(shells, centre, loops)", :free, Int[], :keyword),
        ("zone_map(shells, centre, loops)", :seams, Int[], :keyword),
        ("assemble_geometric_stiffness(model)", :state, nothing, :keyword),
        ("solve_buckling!(model)", :n, 6, :keyword),
        ("solve_buckling!(model, σ_uniform)", :n, 6, :keyword),
        ("solve_pdelta!(model)", :max_iter, 10, :keyword),
        ("solve_pdelta!(model)", :tol, 1e-3, :keyword),
        ("solve_pdelta!(model)", :verbose, false, :keyword),
    ],
    required = [
        ("Section()", :A), ("Section()", :E), ("Section()", :G), ("Section()", :Iz),
        ("Section()", :Iy), ("Section()", :J), ("Section()", :ρ),
        ("ShellRegion(vertices)", :id), ("ShellRegion(vertices)", :family),
        ("zone_map(shells, centre, loops)", :id),
        ("wall_panel(p1, p2, levels, section)", :divisions), ("wall_panel(p1, p2, levels, section)", :rows),
    ],
)
