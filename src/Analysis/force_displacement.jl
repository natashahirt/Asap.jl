# =============================================================================
# ElementForceAndDisplacement — internal forces and displacements together
# =============================================================================
# Included after force_analysis.jl and displacements.jl: the struct holds one result
# of each.

"""
    ElementForceAndDisplacement

Internal forces and displacements of a frame element at the same stations.

# Fields
- `forces::ElementInternalForces`
- `displacements::ElementDisplacements`
"""
struct ElementForceAndDisplacement
    forces::ElementInternalForces
    displacements::ElementDisplacements
end

"""
    ElementForceAndDisplacement(element, loads; resolution=20)

`ElementInternalForces(element, loads)` and `ElementDisplacements(element, loads)` at the
same `resolution` stations, from the element's nodes' `displacement` fields and the
member loads `loads` (the kernels [`_internal_forces!`](@ref) and
[`_deflections!`](@ref)).
"""
function ElementForceAndDisplacement(element::AbstractElement, loads::AbstractVector{<:AbstractLoad}; resolution::Int = 20)
    return ElementForceAndDisplacement(
        ElementInternalForces(element, loads; resolution = resolution),
        ElementDisplacements(element, loads; resolution = resolution))
end
