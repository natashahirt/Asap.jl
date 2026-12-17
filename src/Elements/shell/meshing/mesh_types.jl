"""
    _collect_refinement_targets(interior_nodes, patches) -> Vector{Vector{NTuple{2,Float64}}}

`refinement_targets = :auto`: the interior nodes (column connection points) and the
patch centroids (column footprints), as one-point polylines (m), duplicates dropped.
Constrained lines are not targets (user, 15 Dec 2026, B2 Gate A1: a line is refined only
when listed, so a beam line is fine at its ends and coarse at mid-span, 0033 D206), and
boundary conditions are not considered: refinement and fixity are orthogonal.
"""
function _collect_refinement_targets(interior_nodes::Vector{Node}, patches::Vector)
    pts = Tuple{Float64, Float64}[]
    for node in interior_nodes
        push!(pts, (node.position[1], node.position[2]))
    end
    for patch in patches
        push!(pts, patch.center)
    end
    return [[p] for p in unique(pts)]
end
