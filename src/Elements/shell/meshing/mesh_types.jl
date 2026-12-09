# ============================================================================
# SupportLine - internal representation of a support line (forward declaration)
# ============================================================================
# Defined here because _collect_refinement_targets (below) references the type.
# Helper constructors and converters follow later in the file.

"""
Internal struct representing a support line for meshing.
"""
struct _SupportLine
    start_pt::Tuple{Float64, Float64}  # (x, y) in meters
    end_pt::Tuple{Float64, Float64}
end

"""
    _collect_refinement_targets(interior_nodes, support_lines, patches)
        -> Vector{Tuple{Float64,Float64}}

Auto-detect mesh refinement targets from interior features only.
Returns point locations (in meters) where the mesh should be refined.

Targets are:
1. Interior nodes (column connection points)
2. Support-line endpoints (beam connections)
3. Patch centroids (column footprints — stress concentrations)

Boundary conditions (`edge_support_type`) are **not** considered here.
Mesh refinement and DOF fixity are orthogonal concerns.
"""
function _collect_refinement_targets(
    interior_nodes::Vector{Node},
    support_lines::Vector{_SupportLine},
    patches::Vector  # Vector{ShellPatch} — untyped to avoid forward-declaration order
)
    targets = Tuple{Float64, Float64}[]
    
    # 1. Interior nodes (column connection points)
    for node in interior_nodes
        push!(targets, (node.position[1], 
                        node.position[2]))
    end
    
    # 2. Support line endpoints (beam connections)
    for line in support_lines
        push!(targets, line.start_pt)
        push!(targets, line.end_pt)
    end
    
    # 3. Patch centroids (column footprints — stress concentrations)
    for patch in patches
        push!(targets, patch.center)
    end
    
    # Deduplicate
    return unique(targets)
end

# ============================================================================
# ShellSection - combines thickness and material properties
# ============================================================================

"""
    ShellSection(thickness, E, ν; ρ, name=:section)
    ShellSection(thickness, material::ShellMaterial)

A shell section combining thickness with material properties. Every value is a
plain number in SI units (m, Pa, kg/m³); the `Unitful` methods (`AsapUnitfulExt`)
convert quantities to these once. The density `ρ` is required (no default).

# Examples
```julia
section = ShellSection(0.15, 30e9, 0.2; ρ=2400.0)
section = ShellSection(0.15u"m", 30u"GPa", 0.2; ρ=2400u"kg/m^3")   # with Unitful loaded
section = ShellSection(0.15u"m", concrete_material)
```
"""
struct ShellSection
    thickness::Float64  # meters
    E::Float64          # Pa
    ν::Float64
    ρ::Float64          # kg/m³
    name::Symbol

    function ShellSection(thickness::Real, E::Real, ν::Real; ρ::Real, name::Symbol = :section)
        @assert 0.0 < ν < 0.5 "Poisson's ratio must be in (0, 0.5)"
        return new(thickness, E, ν, ρ, name)
    end

    ShellSection(thickness::Real, material::ShellMaterial) =
        new(thickness, material.E, material.ν, material.ρ, material.name)
end

# Note: ShellSection presets removed. Create sections inline:
# ShellSection(0.15u"m", 30u"GPa", 0.2; ρ=2400u"kg/m^3", name=:concrete)

# ============================================================================
# SupportLine - helper constructors and converters
# ============================================================================
# The struct itself is forward-declared above _collect_refinement_targets.

"""
Extract support line geometry from an Element.
"""
function _support_line_from_element(elem::Element)
    p1 = elem.nodeStart.position
    p2 = elem.nodeEnd.position
    start_pt = (p1[1], p1[2])  # m
    end_pt = (p2[1], p2[2])
    return _SupportLine(start_pt, end_pt)
end

"""
Extract support line geometry from a node pair.
"""
function _support_line_from_nodes(n1::Node, n2::Node)
    p1, p2 = n1.position, n2.position
    start_pt = (p1[1], p1[2])  # m
    end_pt = (p2[1], p2[2])
    return _SupportLine(start_pt, end_pt)
end

"""
Convert various input types to _SupportLine.
"""
function _to_support_line(input)
    if input isa Element
        return _support_line_from_element(input)
    elseif input isa Tuple{Node, Node}
        return _support_line_from_nodes(input[1], input[2])
    elseif input isa _SupportLine
        return input
    else
        error("interior_supports must contain Elements or (Node, Node) tuples")
    end
end
