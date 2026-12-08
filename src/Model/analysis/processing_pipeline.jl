# =============================================================================
# Model Processing
# =============================================================================

"""
    process!(model::FrameModel)

Process a structural model: add linkages between nodes and elements, 
determine DOF orders, generate the load vectors P, Pf, and assemble 
the global stiffness matrix, S.
"""
function process!(model::FrameModel)
    model.processed = false
    model.nNodes = length(model.nodes)
    model.nElements = length(model.elements)
    make_ids!(model)
    process_elements!(model)

    populate_DOF_indices!(model)
    populate_loads!(model)
    create_S!(model)

    model._factor = nothing
    model._elemental_loads = nothing
    model.processed = true
end

"""
    process!(model::ShellModel)

Process a shell model: add linkages between nodes and elements,
determine DOF orders, generate the load vector P, and assemble
the global stiffness matrix, S.
"""
function process!(model::ShellModel)
    make_ids!(model)
    _check_shell_attachment(model.nodes, model.elements, FrameElement[], Spring[])
    process_elements!(model)
    populate_DOF_indices!(model)
    populate_loads!(model)
    create_S!(model)

    model._factor = nothing
    model.processed = true
end

"""
    process!(model::Model)

Process a unified model: add linkages between nodes and elements,
determine DOF orders, generate the load vectors P, Pf, and assemble
the global stiffness matrix, S.

Works with mixed frame+shell models or single-type models.
"""
function process!(model::Model)
    model.processed = false
    model.nNodes = length(model.nodes)
    model.nFrameElements = length(model.frame_elements)
    model.nShellElements = length(model.shell_elements)
    make_ids!(model)
    _check_shell_attachment(model.nodes, model.shell_elements, model.frame_elements,
                            model.springs)
    process_elements!(model)
    populate_DOF_indices!(model)
    populate_loads!(model)
    create_S!(model)

    model._factor = nothing
    model._elemental_loads = nothing
    model.processed = true
end

"""
    process!(model::TrussModel)

Process a structural truss model.
"""
function process!(model::TrussModel)
    make_ids!(model)
    process_elements!(model)
    populate_DOF_indices!(model)
    populate_loads!(model)
    create_S!(model)

    model._factor = nothing
    model.processed = true
end


# =============================================================================
# Single-node-attached triangles (register A-44; design note docs/mitc3plus_plan.md §9.2)
# =============================================================================

"""Whether a shell element carries rotational (bending) stiffness."""
_bends(el::ShellTri3) = !el.membrane_only
_bends(::CompositeShellTri3) = true

"""Mark node `nd` in `held` if it is in `nodes` (a node outside the model holds nothing)."""
@inline function _mark_held!(held::BitVector, nodes::Vector{Node}, nd::Node)
    i = nd.nodeID
    (1 <= i <= length(nodes) && nodes[i] === nd) && (held[i] = true)
    return held
end

"""Mark the ends of `el` that pass rotational stiffness to their node (unreleased ends)."""
_mark_rotation_ends!(held, nodes, el::Element{FixedFixed}) =
    (_mark_held!(held, nodes, el.nodeStart); _mark_held!(held, nodes, el.nodeEnd))
_mark_rotation_ends!(held, nodes, el::Element{FixedFree}) = _mark_held!(held, nodes, el.nodeStart)
_mark_rotation_ends!(held, nodes, el::Element{FreeFixed}) = _mark_held!(held, nodes, el.nodeEnd)
_mark_rotation_ends!(held, nodes, ::Element{<:Union{FreeFree, Joist}}) = held

"""
    _check_shell_attachment(nodes, shells, frames, springs)

Refuse a shell triangle that hangs from a single node (register A-44, design note
docs/mitc3plus_plan.md §1.1 and §9.2, user decision Q16 (a), 4 Dec 2026). MITC3+ holds
the in-plane twisting mode of [2014] Fig. 4 only by a stiffness O(d²) with
d = `MITC3PLUS_D`; at slab thicknesses that is 4–6 orders below every bending mode, and a
triangle whose twist no neighbour restrains gives meaningless rotations at a
non-singular K (A-10's pivot test does not see it).

Every `ShellTri3` that is not `membrane_only` and every `CompositeShellTri3` must have at
least two nodes that receive rotational stiffness from outside it: another shell element
that is not `membrane_only`, an unreleased frame-element end (`:fixedfixed` ends, the
start of `:fixedfree`, the end of `:freefixed`; `:freefree` and `:joist` ends do not
count), a fixed rotation DOF, or a grounded spring with a rotational stiffness.
Translational attachments (pins, truss ends) do not count: the twist mode has no
translation. Sharing an edge with another such shell (§9.2 rule (i)) puts that shell at
two of the triangle's nodes, so rule (i) is a case of this rule. Rigid links are not part
of the model at `process!` (they are given to `solve!`), so they are not counted.

Topological only, ENGINEERING JUDGMENT (§9.2); one pass over the elements. Throws an
`ArgumentError` naming the first failing element (index, id, its three node indices and
ids) and the nodes that hold it.
"""
function _check_shell_attachment(nodes::Vector{Node}, shells::AbstractVector{<:ShellElement},
                                 frames::AbstractVector{<:FrameElement},
                                 springs::Vector{Spring})
    any(_bends, shells) || return nothing
    n = length(nodes)
    nshell = zeros(Int, n)           # shell elements with bending stiffness at each node
    held = falses(n)                 # rotational stiffness from a support, frame or spring
    for el in shells
        _bends(el) || continue
        for nd in el.nodes
            i = nd.nodeID
            (1 <= i <= n && nodes[i] === nd) || throw(ArgumentError(
                "shell element $(el.elementID) (id :$(el.id)): its node at $(nd.position) m " *
                "is not in the model's node list."))
            nshell[i] += 1
        end
    end
    for (i, nd) in enumerate(nodes)
        (nd.dof[4] && nd.dof[5] && nd.dof[6]) || (held[i] = true)
    end
    for el in frames
        _mark_rotation_ends!(held, nodes, el)
    end
    for s in springs
        k = s.stiffness
        (k[4] > 0 || k[5] > 0 || k[6] > 0) && _mark_held!(held, nodes, s.node)
    end
    for (e, el) in enumerate(shells)
        _bends(el) || continue
        a, b, c = el.nodes[1].nodeID, el.nodes[2].nodeID, el.nodes[3].nodeID
        nheld = (held[a] || nshell[a] >= 2) + (held[b] || nshell[b] >= 2) +
                (held[c] || nshell[c] >= 2)
        nheld >= 2 || _throw_single_node(el, e, nodes, held, nshell)
    end
    return nothing
end

@noinline function _throw_single_node(el::ShellElement, e::Int, nodes::Vector{Node},
                                      held::BitVector, nshell::Vector{Int})
    ids = map(nd -> nd.nodeID, el.nodes)
    holding = [i for i in ids if held[i] || nshell[i] >= 2]
    why = isempty(holding) ? "none of its nodes receives rotational stiffness from outside it" :
          "only node $(holding[1]) (id :$(nodes[holding[1]].id)) receives rotational stiffness " *
          "from outside it"
    throw(ArgumentError(
        "shell element $e (id :$(el.id), elementID $(el.elementID); nodes " *
        join(("$i (id :$(nodes[i].id))" for i in ids), ", ") * ") hangs from a single " *
        "node: $why. Its in-plane twisting mode is then held only by the O(d²) MITC3+ " *
        "stiffness and its rotations are meaningless (register A-44; design note " *
        "docs/mitc3plus_plan.md §9.2). Attach it along an edge to another shell element " *
        "with bending stiffness, or give two of its nodes rotational stiffness (an " *
        "unreleased frame end, a rotational support or a rotational spring)."))
end
