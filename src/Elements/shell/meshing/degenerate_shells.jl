# A triangle with no area makes the shell stiffness undefined. Two corners
# within `tol` are one node. Corners spread along a straight edge stay put,
# and that triangle is removed.

"""Distance between two nodes, in metres."""
function _node_separation(a::Node, b::Node)
    dx = a.position[1] - b.position[1]
    dy = a.position[2] - b.position[2]
    dz = a.position[3] - b.position[3]
    return hypot(dx, dy, dz)
end

"""True when a triangle with corners `nodes` and area `area` has no area or fewer than three distinct corners."""
_is_flat(nodes, area::Float64, min_area::Float64) =
    nodes[1] === nodes[2] || nodes[2] === nodes[3] || nodes[3] === nodes[1] || area < min_area

_shell_is_flat(el, min_area::Float64) = el isa ShellTri3 && _is_flat(el.nodes, el.area, min_area)

function _degenerate_find!(parent::Dict{UInt64, UInt64}, id::UInt64)
    parent[id] == id && return id
    parent[id] = _degenerate_find!(parent, parent[id])
    return parent[id]
end

"""
Union of corners that sit on each other, taken only from flat triangles.

The representative of a pair is the node that appears first. Nodes that are
further apart than `tol` are not joined, even on the same flat triangle.
"""
function _degenerate_parents(shells, tol::Float64, min_area::Float64)
    parent = Dict{UInt64, UInt64}()
    canon = Dict{UInt64, Node}()
    order = Dict{UInt64, Int}()
    nseen = Ref(0)
    function touch!(node::Node)
        id = objectid(node)
        haskey(parent, id) && return id
        nseen[] += 1
        order[id] = nseen[]
        parent[id] = id
        canon[id] = node
        return id
    end
    for el in shells
        _shell_is_flat(el, min_area) || continue
        ns = el.nodes
        for i in 1:3
            touch!(ns[i])
        end
        for i in 1:2, j in (i + 1):3
            _node_separation(ns[i], ns[j]) <= tol &&
                _degenerate_unite!(parent, order, ns[i], ns[j])
        end
    end
    return parent, canon
end

function _degenerate_unite!(parent, order, a::Node, b::Node)
    ra = _degenerate_find!(parent, objectid(a))
    rb = _degenerate_find!(parent, objectid(b))
    ra == rb && return parent
    if order[ra] > order[rb]
        ra, rb = rb, ra
    end
    parent[rb] = ra
    return parent
end

"""The node `node` was welded to, or `node` when it was not on a flat triangle."""
function _degenerate_rep(node::Node, parent, canon)
    id = objectid(node)
    haskey(parent, id) || return node
    return canon[_degenerate_find!(parent, id)]
end

"""
    collapse_degenerate_shells!(shells; tol=1e-4, min_area=1e-8, alongside=nothing,
                                protected=(), loops=nothing)

Weld nodes that sit on each other, and drop a shell triangle with no area.

Two corners of a flat triangle within `tol` metres are the same point. Every
shell is rewired onto the one that appears first, and a triangle that no
longer has three corners is removed. A triangle that is flat because its
corners lie along a straight edge, metres apart, is removed and those nodes
stay. Welding them would collapse the edge.

The welds and drops are decided first. If a support (a node with any fixed
dof) or a node in `protected` (the caller's Nodes and the mesh outline's
vertices) would be welded away or left in no triangle, this throws before
changing anything, naming the node and, with `loops = (outer, holes)` plan
vertex loops, the nearest outline loop and the gap there.

`alongside` is a vector parallel to `shells`, such as a panel index. Entries
for removed shells are removed with them.

Call this before the model is assembled. Assembly recomputes element geometry
from the nodes that remain.
"""
function collapse_degenerate_shells!(shells::AbstractVector;
                                     tol::Float64 = 1e-4,
                                     min_area::Float64 = 1e-8,
                                     alongside = nothing,
                                     protected = (),
                                     loops = nothing)
    alongside === nothing || length(alongside) == length(shells) ||
        throw(ArgumentError("alongside must name every shell"))
    parent, canon = _degenerate_parents(shells, tol, min_area)
    isempty(parent) && return shells
    # Plan: each shell's corners after welding, and whether it stays.
    rewired = map(shells) do el
        el isa ShellTri3 || return nothing
        nodes = ntuple(k -> _degenerate_rep(el.nodes[k], parent, canon), 3)
        all(k -> nodes[k] === el.nodes[k], 1:3) ? nothing : nodes
    end
    keep = [i for (i, el) in pairs(shells) if !(rewired[i] === nothing ?
            _shell_is_flat(el, min_area) :
            _is_flat(rewired[i], _compute_triangle_area(rewired[i]), min_area))]
    kept = Base.IdSet{Node}(nd for i in keep
                            for nd in (rewired[i] === nothing ? shells[i].nodes : rewired[i]))
    guard = Base.IdSet{Node}(protected)
    for el in shells, nd in el.nodes
        (nd in kept || !(nd in guard || !all(nd.dof))) && continue
        rep = _degenerate_rep(nd, parent, canon)
        why = rep === nd ? "every triangle on it has no area" :
              "welded to the node $(_node_separation(nd, rep)) m away at $(rep.position)"
        throw(ArgumentError(
            "node at $(nd.position) is in no mesh triangle ($why)" *
            _gap_context((nd.position[1], nd.position[2]), loops) *
            "; the shell would not be connected to it"))
    end
    for (i, nodes) in pairs(rewired)
        nodes === nothing && continue
        shells[i].nodes = nodes
        shells[i].area = _compute_triangle_area(nodes)
    end
    if length(keep) != length(shells)
        drop = setdiff(eachindex(shells), keep)
        deleteat!(shells, drop)
        alongside === nothing || deleteat!(alongside, drop)
    end
    return shells
end

"""
    shell_shape_ok(elem::ShellTri3, min_angle; normal = elem.LCS[3]) -> Bool

False when the triangle is inverted or has an interior angle under `min_angle`
(rad, `0 < min_angle ≤ π/3`; pass `deg2rad(20)` for 20°), true otherwise.

Inverted: the signed area `((p₂ − p₁) × (p₃ − p₁)) · n̂ / 2` is not positive, with
`n̂` the unit `normal`. The default is the element's stored normal, the `LCS[3]` of
its last [`lcs!`](@ref): checked after its nodes move and before
`update!(model; geometry = true)` recomputes it, a flipped triangle shows against
the normal it had. Pass the shell plane's normal to check against that instead. A
collinear triangle has zero signed area and fails.

Throws `ArgumentError` for a `min_angle` outside `(0, π/3]` (a value in degrees
lands there) and for a zero `normal` (the element was never processed; pass one).
"""
function shell_shape_ok(elem::ShellTri3, min_angle::Real; normal = elem.LCS[3])
    0 < min_angle <= π / 3 || throw(ArgumentError(
        "shell_shape_ok: min_angle = $min_angle rad is outside (0, π/3]; pass radians, e.g. deg2rad(20)"))
    nn = hypot(normal[1], normal[2], normal[3])
    nn > 0 || throw(ArgumentError(
        "shell_shape_ok: element $(elem.elementID) with nodes at " *
        "$([nd.position for nd in elem.nodes]) has a zero reference normal " *
        "(never processed by lcs!); pass normal"))
    p = _shell_positions(elem)
    edge(i, j) = (p[j][1] - p[i][1], p[j][2] - p[i][2], p[j][3] - p[i][3])
    cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
    c = cross(edge(1, 2), edge(1, 3))
    (c[1] * normal[1] + c[2] * normal[2] + c[3] * normal[3]) > 0 || return false
    return _shell_min_angle(elem) >= min_angle
end

"""Smallest interior angle of a shell triangle (rad), from its node positions."""
function _shell_min_angle(elem::ShellTri3)
    p = _shell_positions(elem)
    edge(i, j) = (p[j][1] - p[i][1], p[j][2] - p[i][2], p[j][3] - p[i][3])
    smallest = Inf
    for (i, j, k) in ((1, 2, 3), (2, 3, 1), (3, 1, 2))
        a, b = edge(i, j), edge(i, k)
        ab = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
        smallest = min(smallest, atan(hypot(ab[1], ab[2], ab[3]), a[1] * b[1] + a[2] * b[2] + a[3] * b[3]))
    end
    return smallest
end
