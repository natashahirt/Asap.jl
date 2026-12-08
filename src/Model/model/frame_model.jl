# =============================================================================
# FrameModel - For frame elements only (beams, columns)
# =============================================================================

"""
    FrameModel(nodes, elements, loads)

Create a structural model with only frame elements (beams/columns).
This is the original ASAP Model, renamed for clarity.

For mixed frame+shell models, use `Model` instead.
"""
mutable struct FrameModel{E,L} <: ElementModel
    nodes::Vector{Node}
    elements::Vector{<:FrameElement}
    loads::Vector{<:AbstractLoad}
    nNodes::Int64
    nElements::Int64
    DOFs::Vector{Bool}
    nDOFs::Int64
    freeDOFs::Vector{Int64}
    fixedDOFs::Vector{Int64}
    S::SparseMatrixCSC{Float64,Int64}
    P::Vector{Float64}
    Pf::Vector{Float64}
    u::Vector{Float64}
    reactions::Vector{Float64}
    compliance::Float64
    tol::Float64
    processed::Bool
    _factor::Union{Nothing, StiffnessFactor}  # L-4 writer slot (legacy_writer.jl): the factor the model-path solves use
    _elemental_loads::Union{Nothing, Vector{Vector{AbstractLoad}}}  # L-4 writer state: lazy per-element load index
    _scatter::Union{Nothing, _ScatterMap}  # Cached nzval positions for in-place S updates
    _stiffness_generation::Int  # Bumped by every write of S or of the DOF set (StiffnessFactor validity)
    springs::Vector{Spring}      # Model-owned grounded springs, reassembled after every process!
    _spring_k::Vector{Float64}    # Every spring's `stiffness` when S was last assembled (`_spring_record!`); a check only, assembly reads `stiffness`
    _reactions_from::Symbol       # What wrote `reactions`: :linear, :pdelta or :none (`check_equilibrium`)
    
    function FrameModel(nodes::Vector{Node}, elements::Vector{E}, loads::Vector{L}) where {E<:FrameElement, L<:AbstractLoad}
        nnodes = length(nodes)
        nelements = length(elements)

        structure = new{E,L}(
            nodes,
            elements,
            loads,
            nnodes,
            nelements,
            Bool[],
            0,
            Int64[],
            Int64[],
            spzeros(Float64, 6nnodes, 6nnodes),
            zeros(6nnodes),
            zeros(6nnodes),
            zeros(6nnodes),
            zeros(6nnodes),
            0.0,
            1e-6,
            false,
            nothing,
            nothing,
            nothing,
            0,
            Spring[],
            Float64[],
            :none
        )

        return structure
    end
end

