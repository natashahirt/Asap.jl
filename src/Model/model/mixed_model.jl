# =============================================================================
# Model - Unified model for mixed frame + shell elements
# =============================================================================

"""
    Model(nodes, frame_elements, shell_elements, loads)
    Model(nodes, frame_elements, loads)  # frame-only: no shell elements
    Model(nodes, shell_elements, loads)  # shell-only: no frame elements

A structural model of frame elements (beams, columns) and shell elements (slabs,
walls); either list may be empty. Every form returns a `Model`.

The model copies the vectors it is given into its own containers, `ModelVector`s
(proposal 0060, decision 4): later edits of the caller's vectors do not reach the model.
Edit the model through its containers (`push!(model.loads, l)`, `model.loads = v`),
which the model's edit log (`model._log`) records along with every input-field write of
the objects it owns. The element containers' element types are the type parameters `F`
and `S`, so the loops over them are concretely typed when the vectors are; both fields
are `const` (`push!` works, assignment throws). `loads` keeps the element type of the
vector given; assigning `model.loads = v` copies `v`, of any load type. A frame-only
model carries an empty `ShellTri3[]`, a shell-only model an empty
`Element{FixedFixed}[]`.

Rigid links (proposal 0061 §2.1) go in `model.links`, empty at construction, by its
container methods only (`push!`, `append!`, `deleteat!`, `empty!`; the field is `const`):
`append!(model.links, footprint_links(…))`, then `update!(model; values_only = true)` (or
any stronger mode) or `process!`, which build the model's link reduction `model._T`.
Every analysis reads it (statics, reactions, recovery, modal, buckling and P-Δ, and their
derivatives); `condense_floor(model, …)` refuses a floor a link touches (0061 §3.3).

# Examples
```julia
model = Model(nodes, beams, slabs, loads)   # frames and shells
model = Model(nodes, beams, loads)          # frames only
model = Model(nodes, slabs, loads)          # shells only
```
"""
mutable struct Model{F<:FrameElement, S<:ShellElement}
    nodes::ModelVector{Node}
    const frame_elements::ModelVector{F}
    const shell_elements::ModelVector{S}
    loads::ModelVector{<:AbstractLoad}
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
    springs::ModelVector{Spring}  # Model-owned grounded springs, reassembled after every process!
    _load_generation::Int         # Bumped at each load assembly (populate_loads!)
    _u_generation::Int            # The load generation `u` was solved with: +g linear, −g other (_mark_u_unsolved!)
    _reactions_from::Symbol       # What wrote the results: :linear, :pdelta (second-order: reactions, end and station forces with K_G; A-469) or :none
    const _log::EditLog           # The edit log of every input of the model (proposal 0060)
    const links::ModelVector{RigidLink}  # Model-owned rigid links (proposal 0061 §2.1); edits are level 2
    _T::Union{Nothing, _LinkReduction}   # Derived from `links` by process!/update! (not loads_only); nothing when nothing is tied

    function Model(
        nodes::AbstractVector{Node},
        frame_elements::AbstractVector{F},
        shell_elements::AbstractVector{S},
        loads::AbstractVector{<:AbstractLoad}
    ) where {F<:FrameElement, S<:ShellElement}

        # Merge shell nodes into nodes list (shells may have interior mesh nodes)
        all_nodes = _merge_shell_nodes(nodes, shell_elements)

        nnodes = length(all_nodes)
        log = EditLog()

        new{F, S}(
            ModelVector(all_nodes, log, _TOPOLOGY, :nodes),
            ModelVector(frame_elements, log, _TOPOLOGY, :frame_elements),
            ModelVector(shell_elements, log, _TOPOLOGY, :shell_elements),
            ModelVector(loads, log, _LOADS, :loads),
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
            ModelVector(Spring[], log, _VALUES, :springs),
            0,
            typemin(Int),
            :none,
            log,
            ModelVector(RigidLink[], log, _VALUES, :links),
            nothing
        )
    end
end

"""
    _merge_shell_nodes(nodes, shell_elements)

Merge shell element nodes into the nodes list, adding any interior mesh nodes
that aren't already present. Uses object identity to avoid duplicates.
"""
function _merge_shell_nodes(nodes::AbstractVector{Node}, shell_elements::AbstractVector{<:ShellElement})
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

Model(nodes::AbstractVector{Node}, frame_elements::AbstractVector{<:FrameElement},
      loads::AbstractVector{<:AbstractLoad}) = Model(nodes, frame_elements, ShellTri3[], loads)

Model(nodes::AbstractVector{Node}, shell_elements::AbstractVector{<:ShellElement},
      loads::AbstractVector{<:AbstractLoad}) = Model(nodes, Element{FixedFixed}[], shell_elements, loads)

# The container fields (0060 §2.2): an assignment copies the new vector into a new
# `ModelVector` and records an edit at the container's level. Every other field is the
# plain `setfield!` (`f` is a literal at each call site, so the branch folds).
@inline function Base.setproperty!(m::Model, f::Symbol, v)
    f === :nodes && return _assign_container!(m, f, v, _TOPOLOGY)
    f === :loads && return _assign_container!(m, f, v, _LOADS)
    f === :springs && return _assign_container!(m, f, v, _VALUES)
    (f === :frame_elements || f === :shell_elements || f === :links) &&
        return setfield!(m, f, v)                                                 # const: throws
    return setfield!(m, f, convert(fieldtype(typeof(m), f), v))
end

function _assign_container!(m::Model, f::Symbol, v::AbstractVector, level::Int)
    log = getfield(m, :_log)
    setfield!(m, f, ModelVector(v, log, level, f))
    _mark!(log, level, m, f)
    return v
end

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

# =============================================================================
# make_ids!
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
