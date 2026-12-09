# =============================================================================
# Model - Unified model for mixed frame + shell elements
# =============================================================================

"""
    Model(nodes, frame_elements, shell_elements, loads)
    Model(nodes, frame_elements, loads)  # frame-only: no shell elements
    Model(nodes, shell_elements, loads)  # shell-only: no frame elements

A structural model of frame elements (beams, columns) and shell elements (slabs,
walls); either list may be empty. Every form returns a `Model`.

The element and load vectors are stored as given (not copied), with their element
types as the type parameters `F`, `S` and `L`, so the loops over them are concretely
typed when the vectors are. A frame-only model carries an empty `ShellTri3[]`, a
shell-only model an empty `Element{FixedFixed}[]`.

# Examples
```julia
model = Model(nodes, beams, slabs, loads)   # frames and shells
model = Model(nodes, beams, loads)          # frames only
model = Model(nodes, slabs, loads)          # shells only
```
"""
mutable struct Model{F<:FrameElement, S<:ShellElement, L<:AbstractLoad} <: AbstractModel
    nodes::Vector{Node}
    frame_elements::Vector{F}
    shell_elements::Vector{S}
    loads::Vector{L}
    nNodes::Int64
    nFrameElements::Int64
    nShellElements::Int64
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
    _load_record::Vector{UInt64}  # Every load's inputs at the last assembly (`_record_loads!`)
    _load_generation::Int         # Bumped at each load assembly
    _u_generation::Int            # The load generation `u` was solved with
    _reactions_from::Symbol       # What wrote `reactions`: :linear, :pdelta or :none (`check_equilibrium`)

    function Model(
        nodes::Vector{Node},
        frame_elements::Vector{F},
        shell_elements::Vector{S},
        loads::Vector{L}
    ) where {F<:FrameElement, S<:ShellElement, L<:AbstractLoad}

        # Merge shell nodes into nodes list (shells may have interior mesh nodes)
        all_nodes = _merge_shell_nodes(nodes, shell_elements)

        nnodes = length(all_nodes)

        new{F, S, L}(
            all_nodes,
            frame_elements,
            shell_elements,
            loads,
            nnodes,
            length(frame_elements),
            length(shell_elements),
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
            UInt64[],
            0,
            -1,
            :none
        )
    end
end

"""
    _merge_shell_nodes(nodes, shell_elements)

Merge shell element nodes into the nodes list, adding any interior mesh nodes
that aren't already present. Uses object identity to avoid duplicates.
"""
function _merge_shell_nodes(nodes::Vector{Node}, shell_elements::Vector{<:ShellElement})
    isempty(shell_elements) && return nodes
    
    # Track existing nodes by identity
    seen = Set{UInt64}(objectid(n) for n in nodes)
    merged = copy(nodes)
    
    # Add unique shell nodes not already in the list
    for elem in shell_elements
        for node in elem.nodes
            id = objectid(node)
            if !(id in seen)
                push!(seen, id)
                push!(merged, node)
            end
        end
    end
    
    return merged
end

Model(nodes::Vector{Node}, frame_elements::Vector{<:FrameElement},
      loads::Vector{<:AbstractLoad}) = Model(nodes, frame_elements, ShellTri3[], loads)

Model(nodes::Vector{Node}, shell_elements::Vector{<:ShellElement},
      loads::Vector{<:AbstractLoad}) = Model(nodes, Element{FixedFixed}[], shell_elements, loads)

# =============================================================================
# Helper functions for Model
# =============================================================================

"""Check if model has frame elements."""
has_frame_elements(model::Model) = !isempty(model.frame_elements)

"""Check if model has shell elements."""
has_shell_elements(model::Model) = !isempty(model.shell_elements)

"""Check if model is mixed (has both frame and shell elements)."""
is_mixed(model::Model) = has_frame_elements(model) && has_shell_elements(model)

"""Get all elements (frame + shell) as a vector."""
function all_elements(model::Model)
    # Return vector of AbstractElement
    vcat(model.frame_elements, model.shell_elements)
end

"""Total number of elements."""
n_elements(model::Model) = model.nFrameElements + model.nShellElements

# For FrameModel/ShellModel compatibility
has_frame_elements(model::FrameModel) = true
has_shell_elements(model::FrameModel) = false
has_frame_elements(model::ShellModel) = false
has_shell_elements(model::ShellModel) = true

_frame_elements(model::FrameModel) = model.elements
_frame_elements(model::Model) = model.frame_elements

# =============================================================================
# make_ids! for unified Model
# =============================================================================

function make_ids!(model::Model)
    make_ids!(model.nodes)
    
    # ID frame elements
    for (i, elem) in enumerate(model.frame_elements)
        elem.elementID = i
    end
    
    # ID shell elements (continue from frame element count)
    offset = model.nFrameElements
    for (i, elem) in enumerate(model.shell_elements)
        elem.elementID = offset + i
    end
    
    make_ids!(model.loads)
end

# Generic make_ids! for all ElementModel types (FrameModel, ShellModel)
function make_ids!(model::ElementModel)
    make_ids!(model.nodes)
    make_ids!(model.elements)
    make_ids!(model.loads)
end

