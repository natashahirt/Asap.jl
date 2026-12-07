# =============================================================================
# Strip split of a cell's slab pressure onto its edge beams (A-47 3b)
# =============================================================================

"""
    TributarySplit

The [`TributaryLoad`](@ref)s of one cell, one per edge beam in the order the beams
were given, built by [`strip_split`](@ref) at its pressure. A new pressure or new
geometry is a new split; do not mutate its loads (`TributaryLoad` is mutable).
"""
struct TributarySplit
    loads::Vector{TributaryLoad}
end

"""
    strip_split(outline, beams, axis, edge_types, pressure) -> TributarySplit

The slab pressure on one cell, split onto the beams along its edges by strips
parallel to `axis`.

- `outline::Vector{NTuple{2,Float64}}`: the cell as an ordered loop of `(x, y)` in m
  (either winding, no closing copy of the first vertex); edge `i` runs from vertex
  `i` to vertex `i + 1`.
- `beams::Vector{<:FrameElement}`: `beams[i]` lies on edge `i`, either way round;
  both its ends within the tolerance of the edge's ends. All beam ends at one
  elevation (the cell is horizontal).
- `axis::NTuple{2,Float64}`: the strip direction in plan (any nonzero length).
- `edge_types::AbstractVector{Symbol}`: `:continuous` or `:discontinuous` per edge.
  With one axis every strip takes share 1 and the type does not change the split.
  `:free` (an opening, no beam) throws until piece 3b-4.
- `pressure::Float64`: Pa, acting in −z.

Each strip runs between two edges and goes half to each (its nearer end): the
one-way partition [`get_tributary_polygons_one_way`](@ref) with equal weights, turned
into loads by the AreaLoad conversion `_pieces_to_tributary_loads`, on the outline
turned counterclockwise (as the AreaLoad boundary is), so the result is bitwise that
of an `AreaLoad` with the same `axis` and no interior beams. A beam laid
from the edge's end to its start gets the profile in its own direction (A-26).
Interior beams are not taken: the caller splits cells at beams.

Throws an `ArgumentError` naming the edge or beam for: lengths that do not match,
an unknown or `:free` edge type, a non-finite or zero axis or pressure that is not
finite, an outline that is not a simple polygon of nonzero area, an edge shorter than
the tolerance, a beam off its edge, or beam ends at different elevations. The length
tolerance is `1e-6` × the outline's bounding-box diagonal (at least 1 m), as for
`AreaLoad`.
"""
function strip_split(outline::Vector{NTuple{2, Float64}}, beams::Vector{<:FrameElement},
                     axis::NTuple{2, Float64}, edge_types::AbstractVector{Symbol},
                     pressure::Float64)
    m = length(outline)
    m >= 3 || throw(ArgumentError("strip_split: the cell outline has $m vertices; a cell needs at least 3."))
    (length(beams) == m && length(edge_types) == m) || throw(ArgumentError(
        "strip_split: the cell has $m edges but $(length(beams)) beams and " *
        "$(length(edge_types)) edge types; give one of each per edge."))
    for (i, e) in enumerate(edge_types)
        e === :free && throw(ArgumentError("strip_split: edge $i is :free; free edges: piece 3b-4."))
        (e === :continuous || e === :discontinuous) || throw(ArgumentError(
            "strip_split: edge $i has edge type :$e; expected :continuous, :discontinuous or :free."))
    end
    (all(isfinite, axis) && hypot(axis[1], axis[2]) >= 1e-12) || throw(ArgumentError(
        "strip_split: the axis $axis is not a finite nonzero direction."))
    isfinite(pressure) || throw(ArgumentError("strip_split: the pressure $pressure Pa is not finite."))
    lo = (minimum(first, outline), minimum(last, outline))
    # Validation only: the loop `_check_polygon` returns is discarded on purpose; repeated
    # vertices are refused below by the edge-length check.
    _check_polygon([(p[1] - lo[1], p[2] - lo[2]) for p in outline], "strip_split: the cell outline")
    ltol = _partition_length_tol(outline, 1e-6)
    z0 = beams[1].nodeStart.position[3]
    near(X, Y) = hypot(X[1] - Y[1], X[2] - Y[2]) <= ltol
    for (i, b) in enumerate(beams)
        P, Q = outline[i], outline[mod1(i + 1, m)]
        near(P, Q) && throw(ArgumentError(
            "strip_split: edge $i ($P → $Q) is no longer than the tolerance $ltol m."))
        for z in (b.nodeStart.position[3], b.nodeEnd.position[3])
            abs(z - z0) <= ltol || throw(ArgumentError(
                "strip_split: the cell is not horizontal: beam :$(b.id) (elementID " *
                "$(b.elementID)) on edge $i has an end at z = $z m, beam 1 starts at z = $z0 m."))
        end
        A, B = _beam_ends_xy(b)
        ((near(A, P) && near(B, Q)) || (near(A, Q) && near(B, P))) || throw(ArgumentError(
            "strip_split: beam :$(b.id) (elementID $(b.elementID)) runs $A → $B, which is " *
            "not edge $i ($P → $Q) within $ltol m."))
    end
    # The loop is turned counterclockwise, as the AreaLoad boundary is, so the result is
    # bitwise the AreaLoad result. The core matches edges to beams by geometry and returns
    # the loads in `beams` order.
    loop = _polygon_area(outline) > 0 ? outline : reverse(outline)
    loads, touched = _pieces_to_tributary_loads([loop], beams, pressure;
                                                axis = [axis[1], axis[2]], ltol = ltol)
    for (i, t) in enumerate(touched)
        t || throw(ArgumentError("strip_split: beam :$(beams[i].id) (elementID " *
                                 "$(beams[i].elementID)) on edge $i got no load from the split."))
    end
    return TributarySplit(loads)
end
