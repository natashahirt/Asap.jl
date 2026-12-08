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
count), or a support or grounded spring that restrains both of the element's in-plane
rotation directions (below). Translational attachments (pins, truss ends) do not count:
the twist mode has no translation. Sharing an edge with another such shell (§9.2 rule
(i)) puts that shell at two of the triangle's nodes, so rule (i) is a case of this rule.
Rigid links are not part of the model at `process!` (they are given to `solve!`), so
they are not counted.

Supports and springs act on global rotation axes. The twist plus a rigid motion is a
field of in-plane rotations θ = k(x − x_c) + ω (local θx, θy, §9.2), so a node's
fixed rotation DOFs and its springs' rotational components with k > 0 (the restrained
axis set S) hold it only if the element's in-plane unit vectors x̂, ŷ both lie in
span(S): each has |component on the unrestrained axes| ≤ `_SPAN_TOL` (rz alone on a
horizontal slab does not count; rx + ry does). Unreleased frame ends and bending-shell
neighbours couple all three rotations.

Topological (plus that axis test), ENGINEERING JUDGMENT (§9.2); one pass over the
elements. Throws an `ArgumentError` naming the first failing element (index, id, its
three node indices and ids) and the nodes that hold it.
"""
function _check_shell_attachment(nodes::Vector{Node}, shells::AbstractVector{<:ShellElement},
                                 frames::AbstractVector{<:FrameElement},
                                 springs::Vector{Spring})
    any(_bends, shells) || return nothing
    n = length(nodes)
    nshell = zeros(Int, n)           # shell elements with bending stiffness at each node
    held = falses(n)                 # all rotations coupled: a frame end
    raxes = zeros(UInt8, n)          # restrained global rotation axes (bits 1, 2, 4 = rx, ry, rz)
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
        for k in 1:3
            nd.dof[3 + k] || (raxes[i] |= UInt8(1) << (k - 1))
        end
    end
    for el in frames
        _mark_rotation_ends!(held, nodes, el)
    end
    for s in springs
        i = s.node.nodeID
        (1 <= i <= n && nodes[i] === s.node) || continue
        for k in 1:3
            s.stiffness[3 + k] > 0 && (raxes[i] |= UInt8(1) << (k - 1))
        end
    end
    for (e, el) in enumerate(shells)
        _bends(el) || continue
        h = _holds_twist(el, held, nshell, raxes)
        h[1] + h[2] + h[3] >= 2 || _throw_single_node(el, e, nodes, h)
    end
    return nothing
end

"""Tolerance of the span test of `_check_shell_attachment` on a unit vector's component
along an unrestrained axis (ENGINEERING JUDGMENT: round-off of the element frame, far
below any intended slope)."""
const _SPAN_TOL = 1e-9

"""Whether `e` (a unit 3-tuple) lies in the span of the axes in `mask`."""
@inline function _in_span(e, mask::UInt8)
    r = 0.0
    for k in 1:3
        (mask >> (k - 1)) & 0x01 == 0x01 || (r += e[k]^2)
    end
    return r <= _SPAN_TOL^2
end

"""Per node of `el`: whether it holds the element's twist (see `_check_shell_attachment`)."""
function _holds_twist(el::ShellElement, held::BitVector, nshell::Vector{Int}, raxes::Vector{UInt8})
    ids = (el.nodes[1].nodeID, el.nodes[2].nodeID, el.nodes[3].nodeID)
    if any(i -> !(held[i] || nshell[i] >= 2) && raxes[i] != 0x00, ids)
        (x, y, _), _, _ = _shell_axes(_shell_positions(el)...)
        return map(i -> held[i] || nshell[i] >= 2 || (_in_span(x, raxes[i]) && _in_span(y, raxes[i])), ids)
    end
    return map(i -> held[i] || nshell[i] >= 2, ids)
end

@noinline function _throw_single_node(el::ShellElement, e::Int, nodes::Vector{Node},
                                      h::NTuple{3, Bool})
    ids = map(nd -> nd.nodeID, el.nodes)
    holding = [ids[k] for k in 1:3 if h[k]]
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
        "unreleased frame end, or supports or rotational springs on both in-plane rotation " *
        "directions)."))
end
