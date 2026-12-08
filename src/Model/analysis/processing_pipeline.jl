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

"""Whether each end of a frame element passes rotational stiffness to its node (an
unreleased end): `(start, end)`."""
_rotation_ends(::Element{FixedFixed}) = (true, true)
_rotation_ends(::Element{FixedFree}) = (true, false)
_rotation_ends(::Element{FreeFixed}) = (false, true)
_rotation_ends(::Element{<:Union{FreeFree, Joist}}) = (false, false)

"""Index of `nd` in `nodes`, or 0 if it is not in the model."""
@inline _model_index(nodes::Vector{Node}, nd::Node) =
    (i = nd.nodeID; (1 <= i <= length(nodes) && nodes[i] === nd) ? i : 0)

"""
    _check_shell_attachment(nodes, shells, frames, springs)

Refuse a shell triangle that hangs from a single node (register A-44, design note
docs/mitc3plus_plan.md §1.1 and §9.2, user decision Q16 (a), 4 Dec 2026). MITC3+ holds
the in-plane twisting mode of [2014] Fig. 4 only by a stiffness O(d²) with
d = `MITC3PLUS_D`; at slab thicknesses that is 4–6 orders below every bending mode, and a
triangle whose twist no neighbour restrains gives meaningless rotations at a
non-singular K (A-10's pivot test does not see it).

Every `ShellTri3` that is not `membrane_only` and every `CompositeShellTri3` must have at
least two nodes that receive rotational stiffness from outside it:

- (i) another shell element that is not `membrane_only` (sharing an edge with one, §9.2
  rule (i), puts it at two of the triangle's nodes);
- a support or grounded spring that restrains both of the element's in-plane rotation
  directions. Supports and springs act on global rotation axes; the twist plus a rigid
  motion is a field of in-plane rotations θ = k(x − x_c) + ω (local θx, θy, §9.2), so a
  node's fixed rotation DOFs and its springs' rotational components with k > 0 (the axis
  set S) hold it only if no in-plane rotation a x̂ + b ŷ ≠ 0 is free, i.e. the
  projections P x̂, P ŷ of x̂, ŷ on span(S) have rank 2: their 2×2 Gram determinant
  exceeds `_GRAM_TOL` (rz alone on a horizontal slab does not count, nor does any single
  axis; rx + ry does, on a flat or an inclined slab, but not on a wall whose plane
  contains z);
- an unreleased frame-element end (`:fixedfixed` ends, the start of `:fixedfree`, the end
  of `:freefixed`; `:freefree` and `:joist` ends do not count) whose frame leads
  somewhere: walking the frame graph from the node, first along a frame with an
  unreleased end there and then along any frame, reaches another node with a fixed DOF,
  a restraint that holds the path (below), or a bending shell element other than the one
  checked. A dangling stub gives no stiffness. A node anchors the walk if it has a fixed
  rotation DOF or a rotational spring component with k > 0, or translational restraint
  (fixed translation DOFs and translational spring components with k > 0) on at least
  two distinct global axes: two distinct axes cannot both lie along the last frame, so
  one restrains it transversely. One translational axis does not count (a spring along
  a stub holds nothing). The walk runs only for triangles that rule (i) and the supports do not
  already hold, so the common path is one pass.

Translational attachments (pins, truss ends) do not count at the triangle's own nodes:
the twist mode has no translation. Rigid links are not part of the model at `process!`
(they are given to `solve!`), so they are not counted.

What the rule cannot see (left to A-10's pivot test or to the user): whether a frame path
that does reach an anchor restrains every rotation axis (torsion about a path's own axis:
a beam collinear with the triangle's edge ending at a pin holds no torsion about that
edge), and mechanisms of the frame graph itself.

Topological (plus that axis test), ENGINEERING JUDGMENT (§9.2). Throws an `ArgumentError`
naming the first failing element (index, id, its three node indices and ids).
"""
function _check_shell_attachment(nodes::Vector{Node}, shells::AbstractVector{<:ShellElement},
                                 frames::AbstractVector{<:FrameElement},
                                 springs::Vector{Spring})
    any(_bends, shells) || return nothing
    n = length(nodes)
    nshell = zeros(Int, n)           # shell elements with bending stiffness at each node
    fend = falses(n)                 # an unreleased frame end (walked before it counts)
    raxes = zeros(UInt8, n)          # restrained global rotation axes (bits 1, 2, 4 = rx, ry, rz)
    for el in shells
        _bends(el) || continue
        for nd in el.nodes
            i = _model_index(nodes, nd)
            i == 0 && throw(ArgumentError(
                "process!: shell element :$(el.id) (elementID $(el.elementID)) has node at " *
                "$(nd.position) m, which is not in model.nodes."))
            nshell[i] += 1
        end
    end
    for (i, nd) in enumerate(nodes)
        for k in 1:3
            nd.dof[3 + k] || (raxes[i] |= UInt8(1) << (k - 1))
        end
    end
    for el in frames
        rs, re = _rotation_ends(el)
        rs && (i = _model_index(nodes, el.nodeStart); i > 0 && (fend[i] = true))
        re && (i = _model_index(nodes, el.nodeEnd); i > 0 && (fend[i] = true))
    end
    for s in springs
        i = _model_index(nodes, s.node)
        i == 0 && continue
        for k in 1:3
            s.stiffness[3 + k] > 0 && (raxes[i] |= UInt8(1) << (k - 1))
        end
    end
    held = nshell .>= 2
    walk = nothing                   # frame graph, built on the first triangle that needs it
    for (e, el) in enumerate(shells)
        _bends(el) || continue
        h = _holds_twist(el, held, raxes)
        h[1] + h[2] + h[3] >= 2 && continue
        t = (el.nodes[1].nodeID, el.nodes[2].nodeID, el.nodes[3].nodeID)
        ((!h[1] && fend[t[1]]) || (!h[2] && fend[t[2]]) || (!h[3] && fend[t[3]])) ||
            _throw_single_node(el, e, nodes, h)
        walk === nothing && (walk = _FrameWalk(nodes, frames, springs))
        hw = (h[1] || (fend[t[1]] && _frame_reaches_anchor(walk, t[1], t, nshell)),
              h[2] || (fend[t[2]] && _frame_reaches_anchor(walk, t[2], t, nshell)),
              h[3] || (fend[t[3]] && _frame_reaches_anchor(walk, t[3], t, nshell)))
        hw[1] + hw[2] + hw[3] >= 2 || _throw_single_node(el, e, nodes, hw)
    end
    return nothing
end

"""Rank tolerance of the support test of `_check_shell_attachment` on the Gram
determinant det[P x̂ · P x̂, P x̂ · P ŷ; P ŷ · P x̂, P ŷ · P ŷ] of the element's in-plane unit
vectors projected on the restrained axes. The determinant is 1 when the plane lies in
span(S) and exactly 0 when the rank is short (one axis, or a plane containing the free
axis), up to round-off of the element frame (~1e-16). ENGINEERING JUDGMENT: 1e-9,
relative to that 1, is far above round-off and far below any intended geometry (with two
axes restrained the determinant is cos² of the plane's tilt from the free axis, so 1e-9
is a tilt of 3e-5 rad); measured, rx + ry on a plane tilted toward z keeps λmin/λmax at
1.8e-4 down to a determinant of 9e-9 (8 Dec 2026)."""
const _GRAM_TOL = 1e-9

"""Whether the projections of the unit vectors `x`, `y` on the axes in `mask` have rank 2."""
@inline function _rank2_on(x, y, mask::UInt8)
    xx = 0.0; yy = 0.0; xy = 0.0
    for k in 1:3
        (mask >> (k - 1)) & 0x01 == 0x01 || continue
        xx += x[k]^2; yy += y[k]^2; xy += x[k] * y[k]
    end
    return xx * yy - xy^2 > _GRAM_TOL
end

"""Per node of `el`: whether a bending-shell neighbour or its supports and springs hold
the element's twist (see `_check_shell_attachment`); frame ends are walked separately."""
function _holds_twist(el::ShellElement, held::BitVector, raxes::Vector{UInt8})
    ids = (el.nodes[1].nodeID, el.nodes[2].nodeID, el.nodes[3].nodeID)
    if any(i -> !held[i] && raxes[i] != 0x00, ids)
        (x, y, _), _, _ = _shell_axes(_shell_positions(el)...)
        return map(i -> held[i] || _rank2_on(x, y, raxes[i]), ids)
    end
    return map(i -> held[i], ids)
end

"""Frame graph of a model in compressed adjacency form, for the walk of
`_check_shell_attachment`: neighbours of node i are `nbr[ptr[i]:ptr[i+1]-1]`, with
`rot[k]` whether the frame end at node i is unreleased. `anchor[i]`: node i is restrained
in rotation (fixed DOF or spring component, k > 0) or in translation on at least two
distinct global axes (see `_check_shell_attachment`)."""
struct _FrameWalk
    ptr::Vector{Int}
    nbr::Vector{Int}
    rot::BitVector
    anchor::BitVector
    seen::BitVector
    stack::Vector{Int}
end

function _FrameWalk(nodes::Vector{Node}, frames::AbstractVector{<:FrameElement},
                    springs::Vector{Spring})
    n = length(nodes)
    deg = zeros(Int, n + 1)
    for el in frames
        a, b = _model_index(nodes, el.nodeStart), _model_index(nodes, el.nodeEnd)
        (a > 0 && b > 0) || continue
        deg[a + 1] += 1; deg[b + 1] += 1
    end
    ptr = cumsum(deg) .+ 1
    nbr = zeros(Int, ptr[end] - 1); rot = falses(ptr[end] - 1); fill = copy(ptr)
    for el in frames
        a, b = _model_index(nodes, el.nodeStart), _model_index(nodes, el.nodeEnd)
        (a > 0 && b > 0) || continue
        rs, re = _rotation_ends(el)
        nbr[fill[a]] = b; rot[fill[a]] = rs; fill[a] += 1
        nbr[fill[b]] = a; rot[fill[b]] = re; fill[b] += 1
    end
    mask = zeros(UInt8, n)           # restrained global DOFs: bits 1–3 translations, 4–6 rotations
    for (i, nd) in enumerate(nodes), k in 1:6
        nd.dof[k] || (mask[i] |= UInt8(1) << (k - 1))
    end
    for s in springs
        i = _model_index(nodes, s.node)
        i == 0 && continue
        for k in 1:6
            s.stiffness[k] > 0 && (mask[i] |= UInt8(1) << (k - 1))
        end
    end
    anchor = BitVector(m & 0x38 != 0x00 || count_ones(m & 0x07) >= 2 for m in mask)
    return _FrameWalk(ptr, nbr, rot, anchor, falses(n), Int[])
end

"""Whether a walk from node `s` (leaving along an unreleased end at `s`, then along any
frame) reaches a node other than `s` that is an anchor (`_FrameWalk`) or carries a bending
shell element other than the triangle with node indices `tri`."""
function _frame_reaches_anchor(w::_FrameWalk, s::Int, tri::NTuple{3, Int}, nshell::Vector{Int})
    fill!(w.seen, false); empty!(w.stack)
    w.seen[s] = true
    for k in w.ptr[s]:(w.ptr[s + 1] - 1)
        w.rot[k] && !w.seen[w.nbr[k]] && (w.seen[w.nbr[k]] = true; push!(w.stack, w.nbr[k]))
    end
    while !isempty(w.stack)
        j = pop!(w.stack)
        (w.anchor[j] || nshell[j] - (j in tri) >= 1) && return true
        for k in w.ptr[j]:(w.ptr[j + 1] - 1)
            w.seen[w.nbr[k]] || (w.seen[w.nbr[k]] = true; push!(w.stack, w.nbr[k]))
        end
    end
    return false
end

@noinline function _throw_single_node(el::ShellElement, e::Int, nodes::Vector{Node},
                                      h::NTuple{3, Bool})
    ids = map(nd -> nd.nodeID, el.nodes)
    holding = [ids[k] for k in 1:3 if h[k]]
    throw(ArgumentError(
        "shell element $e (id :$(el.id); nodes " *
        join(("$i (:$(nodes[i].id))" for i in ids), ", ") * ") hangs from " *
        (isempty(holding) ? "no node" : "node $(holding[1]) only") *
        ": its in-plane twist is held only by the O(d²) MITC3+ stiffness (A-44, " *
        "docs/mitc3plus_plan.md §9.2). Attach it along an edge to a bending shell, or give " *
        "two of its nodes rotational stiffness (a frame end that leads to a support, or " *
        "supports/rotational springs on both in-plane rotations)."))
end
