# =============================================================================
# TrussModel - unchanged
# =============================================================================

"""
    TrussModel(nodes::Vector{TrussNode}, elements::Vector{TrussElement}, loads::Vector{NodeForce})

Create a complete structural model ready for analysis.
"""
mutable struct TrussModel <: ElementModel
    nodes::Vector{TrussNode}
    elements::Vector{TrussElement}
    loads::Vector{NodeForce}
    nNodes::Int64
    nElements::Int64
    DOFs::Vector{Bool}
    nDOFs::Int64
    freeDOFs::Vector{Int64}
    fixedDOFs::Vector{Int64}
    S::SparseMatrixCSC{Float64,Int64}
    P::Vector{Float64}
    u::Vector{Float64}
    reactions::Vector{Float64}
    compliance::Float64
    tol::Float64
    processed::Bool
    _factor::Union{Nothing, StiffnessFactor}  # L-4 writer slot (legacy_writer.jl): the factor the model-path solves use
    _scatter::Union{Nothing, _ScatterMap}  # Cached nzval positions for in-place S updates
    _stiffness_generation::Int  # Bumped by every write of S or of the DOF set (StiffnessFactor validity)
    _reactions_from::Symbol       # What wrote `reactions`: :linear, :pdelta or :none (`check_equilibrium`)
    
    function TrussModel(nodes::Vector{TrussNode}, elements::Vector{TrussElement}, loads::Vector{NodeForce})
        nnodes = length(nodes)
        nelements = length(elements)

        structure = new(
            nodes,
            elements,
            loads,
            nnodes,
            nelements,
            Bool[],
            0,
            Int64[],
            Int64[],
            spzeros(Float64, 3nnodes, 3nnodes),
            zeros(3nnodes),
            zeros(3nnodes),
            zeros(3nnodes),
            0.0,
            1e-6,
            false,
            nothing,
            nothing,
            0,
            :none
        )

        return structure
    end
end

