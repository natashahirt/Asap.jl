"""
    Node(position::AbstractVector{<:Real}, dofs::Vector{Bool}; id::Symbol = :node)
    Node(position::AbstractVector{<:Real}, fixity::Symbol; id::Symbol = :node)

Instantiate a 6 DOF node with given position (m) and fixities. `Unitful` length
quantities are accepted through `AsapUnitfulExt`, which converts them to m once.

# Arguments
- `position`: Vector of 3 coordinates [x, y, z] in m
- `dofs`: Vector of 6 booleans, one per DOF `(u_X, u_Y, u_Z, θ_X, θ_Y, θ_Z)`:
  **`true` = free, `false` = restrained**, or a `fixity` symbol
- `id`: Optional symbol identifier (keyword)

Available boundary conditions:
- `:fixed` restrains all six, `:free` none, `:pinned` the three translations
- `:xfixed` restrains only u_X (the rest free); `:xfree` frees only u_X (the rest
  restrained); likewise for y and z

Fields hold `Float64` SI values: `position` in m; after an analysis, `displacement`
(m for DOFs 1-3, rad for 4-6) and `reaction` (N for DOFs 1-3, N·m for 4-6). Before an
analysis `displacement` and `reaction` are empty.

# Example
```julia
Node([4.3, 2.2, 10.4], [true, true, false, true, false, false])
Node([4.3, 2.2, 10.4], :zfixed)
```
"""
mutable struct Node
    position::NTuple{3, Float64}  # m
    dof::Vector{Bool}
    nodeID::Int64
    globalID::Vector{Int64}
    reaction::Vector{Float64}  # N for DOFs 1-3, N·m for DOFs 4-6
    displacement::Vector{Float64}  # m for DOFs 1-3, rad for DOFs 4-6
    id::Symbol

    function Node(position::Base.AbstractVector{<:Real}, dofs::Vector{Bool}; id::Symbol = :node)
        length(dofs) == 6 || throw(DimensionMismatch(
            "Node :$id: dofs has $(length(dofs)) entries; a node has 6 (ux, uy, uz, rx, ry, rz)."))
        return new(_node_position(position, id), dofs, 0, Vector{Int64}(undef, 6),
                   Float64[], Float64[], id)
    end

    Node(position::Base.AbstractVector{<:Real}, fixity::Symbol; id::Symbol = :node) =
        Node(position, _fixity(fixity, id); id)
end

"""The position of node `id` as a finite 3-tuple (m); throws naming the node otherwise."""
function _node_position(position::Base.AbstractVector{<:Real}, id)
    length(position) == 3 || throw(DimensionMismatch(
        "Node :$id: position has $(length(position)) coordinates; a node has 3 (x, y, z in m)."))
    all(isfinite, position) || throw(ArgumentError(
        "Node :$id: position $(Tuple(position)) is not finite."))
    return NTuple{3, Float64}(position)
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
