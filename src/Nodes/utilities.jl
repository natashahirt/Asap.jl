
function Base.getindex(nodes::AbstractVector{Node}, i::Symbol)
    return [node for node in nodes if node.id == i]
end

function Base.findall(nodes::AbstractVector{Node}, i::Symbol)
    return findall([node.id == i for node in nodes])
end

import Base: -
-(node1::Node, node2::Node) = collect(node1.position .- node2.position)  # m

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
    node.dof = _fixity(fixity, node.id)
end