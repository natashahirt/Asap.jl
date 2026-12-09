
function Base.getindex(nodes::Vector{Node}, i::Symbol)
    return [node for node in nodes if node.id == i]
end

function Base.findall(nodes::Vector{Node}, i::Symbol)
    return findall([node.id == i for node in nodes])
end

import Base: -
-(node1::Node, node2::Node) = collect(node1.position .- node2.position)  # m

"""
    planarize!(nodes, plane = :XY)

Restrict the DOFs of a set of nodes to a given global plane. E.g., when analyzing a 2D structure.

# Arguments
- `nodes::Vector{Node}` vector of nodes to restrict
- `plane::Symbol = :XY` plane to restrict DOFs. Defaults to the XY plane, can be:
    - :XY
    - :XZ
    - :YZ
"""
function planarize!(nodes::Vector{Node}, plane = :XY)
    idx = planeDict[plane]

    for node in nodes
        node.dof[idx] .= false
    end
end

"""
    fixnode!(node::Node, fixity::Symbol)

Fix the DOFs of a node to a common boundary condition.

# Arguments
- `node::Node` node to modify
- `fixity::Symbol` boundary condition to apply. Available boundary conditions:
    - :free
    - :fixed
    - :pinned
    - :(x/y/z)free
    - :(x/y/z)fixed
"""
function fixnode!(node::Node, fixity::Symbol)
    node.dof = copy(fixDict[fixity])
end