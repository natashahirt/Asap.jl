# =============================================================================
# ShellModel - For shell elements only (slabs, walls)
# =============================================================================

"""
    ShellModel(nodes, elements, loads)

Create a structural model with only shell elements (slabs/walls).

For mixed frame+shell models, use `Model` instead.
"""
mutable struct ShellModel{E<:ShellElement,L<:AbstractLoad} <: ElementModel
    nodes::Vector{Node}
    elements::Vector{E}
    loads::Vector{L}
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
    _load_record::Vector{UInt64}  # Every load's inputs at the last assembly (`_record_loads!`)
    _load_generation::Int         # Bumped at each load assembly
    _u_generation::Int            # The load generation `u` was solved with
    _reactions_from::Symbol       # What wrote `reactions`: :linear, :pdelta or :none (`check_equilibrium`)

    function ShellModel(nodes::Vector{Node}, elements::Vector{E}, loads::Vector{L}) where {E<:ShellElement, L<:AbstractLoad}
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
            0.0,
            1e-6,
            false,
            nothing,
            nothing,
            0,
            UInt64[],
            0,
            -1,
            :none
        )

        return structure
    end
end

