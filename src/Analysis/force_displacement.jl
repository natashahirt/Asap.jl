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
    ElementForceAndDisplacement(element, model, loads; resolution=20)

`ElementInternalForces(element, model, loads)` and `ElementDisplacements(element, model,
loads)` at the same `resolution` stations, from the element's nodes' `displacement` fields
and the member loads `loads` (the kernels [`_internal_forces!`](@ref) and
[`_deflections!`](@ref)). On a `solve_pdelta!` state both are second-order (the
displacements the exact field, [`_deflections_exact!`](@ref)) and `loads` must be the
element's solved loads (register A-707, A-718).
"""
function ElementForceAndDisplacement(element::AbstractElement, model::Model,
                                     loads::AbstractVector{<:AbstractLoad}; resolution::Int = 20)
    return ElementForceAndDisplacement(
        ElementInternalForces(element, model, loads; resolution = resolution),
        ElementDisplacements(element, model, loads; resolution = resolution))
end
