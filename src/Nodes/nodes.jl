"""
    Node(position::AbstractVector{<:Real}, dofs; id::Symbol = :node)
    Node(position::AbstractVector{<:Real}, fixity::Symbol; id::Symbol = :node)

Instantiate a 6 DOF node with given position (m, plain SI numbers) and fixities. A
caller holding `Unitful` lengths converts them at the call site:
`Node(ustrip.(u"m", xs), :free)`.

# Arguments
- `position`: Vector of 3 coordinates [x, y, z] in m
- `dofs`: 6 booleans (a vector or a tuple), one per DOF `(u_X, u_Y, u_Z, θ_X, θ_Y, θ_Z)`:
  **`true` = free, `false` = restrained**, or a `fixity` symbol
- `id`: Optional symbol identifier (keyword)

Available boundary conditions:
- `:fixed` restrains all six, `:free` none, `:pinned` the three translations
- `:xfixed` restrains only u_X (the rest free); `:xfree` frees only u_X (the rest
  restrained); likewise for y and z

Fields hold `Float64` SI values: `position` in m (an `NTuple{3, Float64}`), `dof` an
`NTuple{6, Bool}`; after an analysis, `displacement`
(m for DOFs 1-3, rad for 4-6) and `reaction` (N for DOFs 1-3, N·m for 4-6). Before an
analysis `displacement` and `reaction` are empty.

# Example
```julia
Node([4.3, 2.2, 10.4], [true, true, false, true, false, false])
Node([4.3, 2.2, 10.4], :zfixed)
```

`position` and `dof` are inputs: assign a whole new value (`node.dof = …`, or
[`fixnode!`](@ref)); the assignment applies the constructor's rules and, for a node of a
model, is recorded in the model's edit log (proposal 0060), so the model's readers refuse
until `update!(model; geometry = true)` (a position) or `process!(model)` (a fixity).
`node.dof[3] = false` throws: a tuple has no `setindex!`.
"""
mutable struct Node
    position::NTuple{3, Float64}  # m
    dof::NTuple{6, Bool}           # true = free
    nodeID::Int64
    globalID::Vector{Int64}
    reaction::Vector{Float64}  # N for DOFs 1-3, N·m for DOFs 4-6
    displacement::Vector{Float64}  # m for DOFs 1-3, rad for DOFs 4-6
    id::Symbol
    _log::Union{Nothing, EditLog}  # the edit log of the model that owns the node (0060)

    function Node(position::Base.AbstractVector{<:Real}, dofs::Union{AbstractVector, Tuple};
                  id::Symbol = :node)
        return new(_node_position(position, id), _node_dof(dofs, id), 0,
                   Vector{Int64}(undef, 6), Float64[], Float64[], id, nothing)
    end

    Node(position::Base.AbstractVector{<:Real}, fixity::Symbol; id::Symbol = :node) =
        Node(position, _fixity(fixity, id); id)
end

"""The position of node `id` (a vector or tuple of 3 plain numbers, m) as a finite 3-tuple;
throws naming the node otherwise."""
function _node_position(position::Union{Base.AbstractVector{<:Real}, Tuple{Vararg{Real}}}, id)
    length(position) == 3 || throw(DimensionMismatch(
        "Node :$id: position has $(length(position)) coordinates; a node has 3 (x, y, z in m)."))
    all(isfinite, position) || throw(ArgumentError(
        "Node :$id: position $(Tuple(position)) is not finite."))
    return NTuple{3, Float64}(position)
end

"""The DOFs of node `id` as an `NTuple{6, Bool}`; throws naming the node unless `dofs` has
6 `Bool` entries."""
function _node_dof(dofs, id)
    length(dofs) == 6 || throw(DimensionMismatch(
        "Node :$id: dofs has $(length(dofs)) entries; a node has 6 (ux, uy, uz, rx, ry, rz)."))
    all(d -> d isa Bool, dofs) || throw(ArgumentError(
        "Node :$id: dofs $(repr(dofs)) are not all Bool (true = free, false = restrained)."))
    return NTuple{6, Bool}(dofs)
end

"""A fresh copy of the DOF vector of the fixity symbol `fixity` (`fixDict`); throws
naming node `id` and the known symbols for an unknown one."""
function _fixity(fixity::Symbol, id)
    haskey(fixDict, fixity) || throw(ArgumentError(
        "Node :$id: unknown fixity :$fixity; choose from $(join(sort!(collect(keys(fixDict))), ", "))."))
    return copy(fixDict[fixity])
end

"""
Common fixity types
"""
const fixDict = Dict(:fixed => [false, false, false, false, false, false],
    :free => [true, true, true, true, true, true],
    :xfixed => [false, true, true, true, true, true],
    :yfixed => [true, false, true, true, true, true],
    :zfixed => [true, true, false, true, true, true],
    :xfree => [true, false, false, false, false, false],
    :yfree => [false, true, false, false, false, false],
    :zfree => [false, false, true, false, false, false],
    :pinned => [false, false, false, true, true, true])
