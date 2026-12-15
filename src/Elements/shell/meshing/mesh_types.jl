"""
    _collect_refinement_targets(interior_nodes, patches) -> Vector{Vector{NTuple{2,Float64}}}

`refinement_targets = :auto`: the interior nodes (column connection points) and the
patch centroids (column footprints), as one-point polylines (m), duplicates dropped.
Constrained lines are not targets (user, 15 Dec 2026, B2 Gate A1: a line is refined only
when listed, so a beam line is fine at its ends and coarse at mid-span, 0033 D206), and
boundary conditions are not considered: refinement and fixity are orthogonal.
"""
function _collect_refinement_targets(interior_nodes::Vector{Node}, patches::Vector)
    pts = Tuple{Float64, Float64}[]
    for node in interior_nodes
        push!(pts, (node.position[1], node.position[2]))
    end
    for patch in patches
        push!(pts, patch.center)
    end
    return [[p] for p in unique(pts)]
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
