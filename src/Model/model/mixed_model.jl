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
derivatives, and the floor condensation `condense_floor(model, …)`, 0061 §3.3).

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
    _DOFs::Vector{Bool}
    nDOFs::Int64
    _freeDOFs::Vector{Int64}
    _fixedDOFs::Vector{Int64}
    S::SparseMatrixCSC{Float64,Int64}
    _P::Vector{Float64}
    _Pf::Vector{Float64}
    u::Vector{Float64}
    reactions::Vector{Float64}
    _compliance::Float64
    _processed::Bool
    _elemental_loads::Union{Nothing, Vector{Vector{AbstractLoad}}}  # Lazy per-element load index (get_elemental_loads); reset by process! and update!
    _scatter::Union{Nothing, _ScatterMap}  # Cached nzval positions for in-place S updates
    _stiffness_generation::Int  # Bumped by every write of S or of the DOF set (StiffnessFactor validity)
    springs::ModelVector{Spring}  # Model-owned grounded springs, reassembled after every process!
    _load_generation::Int         # Bumped at each load assembly (populate_loads!)
    _u_generation::Int            # The load generation `u` was solved with: +g linear, −g other (_mark_u_unsolved!)
    _reactions_from::Symbol       # What wrote the results: :linear, :pdelta (second-order: reactions, end and station forces with K_G; A-469) or :none
    const _log::EditLog           # The edit log of every input of the model (proposal 0060)
    const links::ModelVector{RigidLink}  # Model-owned rigid links (proposal 0061 §2.1); edits are level 2
    _T::Union{Nothing, _LinkReduction}   # Derived from `links` by process!/update! (not loads_only); nothing when nothing is tied
    _recovery::Union{Nothing, _ClusterRecovery}  # Near-rigid members of the post-processed `u` (0107); cleared by _mark_u_solved!/_mark_u_unsolved!
    _unflagged::Tuple{Int, NTuple{5, Int}}       # (u generation, edit counts) at which post_process! flagged nothing (0107; `_known_unflagged`)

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
            false,
            nothing,
            nothing,
            0,
            ModelVector(Spring[], log, _VALUES, :springs),
            0,
            typemin(Int),
            :none,
            log,
            ModelVector(RigidLink[], log, _VALUES, :links),
            nothing,
            nothing,
            _UNKNOWN_FLAGS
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

# The factor of a model's stiffness: after `Model`, whose type its `_model` field names.
"""
    StiffnessFactor

A factor of a model's stiffness on its solve DOFs, with the model's edit counts at
factoring (proposal 0060 §2.8; docs/solve_plan.md §2.1, §2.3). Built by [`factor_stiffness`](@ref)
and refreshed by [`refactor!`](@ref) (src/Model/analysis/linear_solve.jl).

The factored matrix is `K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]`, with `G` the
rigid-link master/slave map, or `S[dofs, dofs]` when nothing is tied.

**Batch rule (A-9).** One model and one factor per stiffness state in use at the same
time. A factor reads its model's `S`, and a size change writes the model (`update!`), so
on one model `update!` → `refactor!` → solve run in sequence; load cases at the same
stiffness are more columns of one solve. Solves on one factor may run on many tasks
(they only read `factor`); `refactor!` may not run while any task solves on `f`.

Fields (underscored ones are internal and may change without notice, 0067 §5.5):

- `_F`: the Cholesky factor (CHOLMOD), the only factorisation, with or without a
  geometric stiffness (A-10, A-82).
- `_model`: the `Model` it was factored from (compared with `===`; a strong reference).
- `_edits`: the model's edit-log counts at factoring (levels 1–5). Its users refuse it
  after an edit at levels 2–5 (anything that changes S, the DOF set or a link; load
  edits never change S).
- `_generation`: the model's `_stiffness_generation` at factoring; `-1` on a `deepcopy`
  (below), which no model generation ever equals.
- `_dofs`: the solve DOFs (free minus tied slaves minus held shell-only DOFs),
  ascending.
- `_G`: the model's link reduction at factoring (`model._T.G`, the master/slave map of
  `model.links`; proposal 0061), `nothing` when nothing is tied. A link edit is a
  value-level edit, so a factor is never used with links other than the ones it factored.
- `_hold`: DOFs held out of the solve DOFs besides the tied slaves and the held shell-only
  DOFs: the condensation masters of a [`build_condensation`](@ref) internal factor
  (`_factor_stiffness(…; hold)`, docs/solve_plan.md §2.1, S8); empty for every factor
  `factor_stiffness` builds. The demand path (`load_matrix`, `full_displacements`) and the
  factor's other consumers refuse a factor with a non-empty `hold`.
- `_exclude_shells`, `has_geometric`: the variant factored (shell stiffness removed;
  a caller's geometric stiffness added); `_Kg` a copy of that geometric stiffness
  (`nothing` without one), so the reaction and cut rows of `recovery_map` use the matrix
  that was solved, whatever the caller does to theirs afterwards.
- `_colptr`, `_rowval`: the sparsity pattern of `K` (symbolic reuse only when it matches).
"""
mutable struct StiffnessFactor
    _F::SparseArrays.CHOLMOD.Factor{Float64, Int}
    _model::Model
    _edits::NTuple{5, Int}
    _generation::Int
    _dofs::Vector{Int}
    _G::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    _hold::Vector{Int}
    _exclude_shells::Bool
    has_geometric::Bool
    _Kg::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    _colptr::Vector{Int}
    _rowval::Vector{Int}
end

# A deepcopy must not share the CHOLMOD C memory: `deepcopy` of a CHOLMOD
# `Factor` copies its raw pointer and registers no finalizer on the copy. The copy keeps
# a reference to the original's factor object (never deep-copied, never used) and has
# generation -1, so it can never be used numerically: `solve(f, F)`, `load_matrix`,
# `full_displacements`, the drift-participation and linear-response core methods, the
# sensitivities and `solve_condensed` refuse it, and `refactor!` factors afresh instead of
# refactoring the shared factor in place. The model is deep-copied with it.
function Base.deepcopy_internal(f::StiffnessFactor, d::IdDict)
    haskey(d, f) && return d[f]::StiffnessFactor
    c = StiffnessFactor(f._F, f._model, f._edits, -1, f._dofs, f._G, f._hold,
                        f._exclude_shells, f.has_geometric, f._Kg, f._colptr, f._rowval)
    d[f] = c
    for name in (:_model, :_dofs, :_G, :_hold, :_Kg, :_colptr, :_rowval)
        setfield!(c, name, Base.deepcopy_internal(getfield(f, name), d))
    end
    return c
end
