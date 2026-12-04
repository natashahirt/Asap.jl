abstract type AbstractNode end

"""
    Node(position::AbstractVector{<:Real}, dofs::Vector{Bool}, id::Symbol = :node)
    Node(position::AbstractVector{<:Real}, fixity::Symbol, id::Symbol = :node)

Instantiate a 6 DOF node with given position (m) and fixities. `Unitful` length
quantities are accepted through `AsapUnitfulExt`, which converts them to m once.

# Arguments
- `position`: Vector of 3 coordinates [x, y, z] in m
- `dofs`: Vector of 6 booleans for DOF fixities, or a `fixity` symbol
- `id`: Optional symbol identifier

Available boundary conditions:
- :free, :fixed, :pinned
- :(x/y/z)free, :(x/y/z)fixed

Fields hold `Float64` SI values: `position` in m; after an analysis, `displacement`
(m for DOFs 1-3, rad for 4-6) and `reaction` (N for DOFs 1-3, N·m for 4-6). Before an
analysis `displacement` and `reaction` are empty.

# Example
```julia
Node([4.3, 2.2, 10.4], [true, true, false, true, false, false])
Node([4.3, 2.2, 10.4], :zfixed)
```
"""
mutable struct Node <: AbstractNode
    position::NTuple{3, Float64}  # m
    dof::Vector{Bool}
    nodeID::Int64
    globalID::Vector{Int64}
    reaction::Vector{Float64}  # N for DOFs 1-3, N·m for DOFs 4-6
    displacement::Vector{Float64}  # m for DOFs 1-3, rad for DOFs 4-6
    id::Symbol

    function Node(position::Base.AbstractVector{<:Real}, dofs::Vector{Bool}, id = :node)
        @assert length(position) == 3 && length(dofs) == 6 "Position vector must be in R³, DOFs must be length 6"
        return new(NTuple{3, Float64}(position), dofs, 0, Vector{Int64}(undef, 6),
                   Float64[], Float64[], id)
    end

    function Node(position::Base.AbstractVector{<:Real}, fixity::Symbol, id = :node)
        @assert length(position) == 3 "Position vector must be in R³"
        return new(NTuple{3, Float64}(position), copy(fixDict[fixity]), 0,
                   Vector{Int64}(undef, 6), Float64[], Float64[], id)
    end
end

"""
    TrussNode(position::AbstractVector{<:Real}, dofs::Vector{Bool}, id::Symbol = :node)
    TrussNode(position::AbstractVector{<:Real}, fixity::Symbol, id::Symbol = :node)

Instantiate a 3 DOF node with given position (m) and fixities. `Unitful` length
quantities are accepted through `AsapUnitfulExt`, which converts them to m once.

# Arguments
- `position`: Vector of 3 coordinates [x, y, z] in m
- `dofs`: Vector of 3 booleans for DOF fixities, or a `fixity` symbol
- `id`: Optional symbol identifier

Available boundary conditions:
- :free, :pinned
- :(x/y/z)free, :(x/y/z)fixed

Fields hold `Float64` SI values: `position` in m; after an analysis, `displacement`
(m) and `reaction` (N). Before an analysis they are empty.

# Example
```julia
TrussNode([1.0, 1.0, 56.0], [false, true, true])
TrussNode([1.0, 1.0, 56.0], :pinned)
```
"""
mutable struct TrussNode <: AbstractNode
    position::NTuple{3, Float64}  # m
    dof::Vector{Bool}
    nodeID::Int64
    globalID::Vector{Int64}
    reaction::Vector{Float64}  # N
    displacement::Vector{Float64}  # m
    id::Symbol

    function TrussNode(position::Base.AbstractVector{<:Real}, dofs::Vector{Bool}, id = :node)
        @assert length(position) == length(dofs) == 3  "Position and dof vector must be in R³"
        return new(NTuple{3, Float64}(position), dofs, 0, Vector{Int64}(undef, 3),
                   Float64[], Float64[], id)
    end

    function TrussNode(position::Base.AbstractVector{<:Real}, fixity::Symbol, id = :node)
        @assert length(position) == 3 "Position vector must be in R³"
        return new(NTuple{3, Float64}(position), copy(fixDict[fixity][1:3]), 0,
                   Vector{Int64}(undef, 3), Float64[], Float64[], id)
    end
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

"""
Inactive DOF w/r/t plane
"""
const planeDict = Dict(:XY => [3, 4, 5],
    :YZ => [1, 5, 6],
    :ZX => [2, 4, 6])

