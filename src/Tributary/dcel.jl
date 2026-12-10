# =============================================================================
# DCEL (Doubly Connected Edge List) for Straight Skeleton
# =============================================================================

"""
DCEL vertex with its position.
"""
mutable struct DCELVertex
    p::NTuple{2,Float64}
end

"""
DCEL halfedge with its twin and face label.
"""
mutable struct HalfEdge
    origin::Int       # Vertex index
    twin::Int         # Halfedge index of twin
    face::Int         # Face ID (0 = outside, 1..n = tributary faces)
end

"""
Complete DCEL structure for straight skeleton.
"""
mutable struct DCEL
    V::Vector{DCELVertex}
    E::Vector{HalfEdge}
end

DCEL() = DCEL(DCELVertex[], HalfEdge[])

# =============================================================================
# Vertex Registry (position-based deduplication)
# =============================================================================

"""
    VertexRegistry(dcel; tol)

The skeleton's vertices, one per point: a point within `tol` (m) of a recorded
vertex is that vertex. `tol` is the skeleton's identity length, and every other
tolerance of the wavefront is derived from it ([`_isotropic_ccw`](@ref)). Any two
vertices are more than `tol` apart.

Points are binned on a grid of cell `tol`; a point within `tol` of a vertex lies in
the vertex's cell or one of the eight around it, so those nine are searched.
"""
struct VertexRegistry
    tol::Float64
    map::Dict{Tuple{Int,Int}, Vector{Int}}
    dcel::DCEL
end

VertexRegistry(dcel::DCEL; tol::Float64) = VertexRegistry(tol, Dict{Tuple{Int,Int}, Vector{Int}}(), dcel)

"""Grid cell of `p` on cells of side `tol`."""
_vertex_key(p::NTuple{2,Float64}, tol::Float64) = (floor(Int, p[1] / tol), floor(Int, p[2] / tol))

"""
Index of the vertex within `reg.tol` of `p` (the first recorded, if several), or
of a new vertex at `p`.
"""
function get_or_create_vertex!(reg::VertexRegistry, p::NTuple{2,Float64})
    kx, ky = _vertex_key(p, reg.tol)
    for dx in -1:1, dy in -1:1
        for v in get(reg.map, (kx + dx, ky + dy), Int[])
            q = reg.dcel.V[v].p
            hypot(q[1] - p[1], q[2] - p[2]) <= reg.tol && return v
        end
    end
    push!(reg.dcel.V, DCELVertex(p))
    idx = length(reg.dcel.V)
    push!(get!(Vector{Int}, reg.map, (kx, ky)), idx)
    return idx
end


# =============================================================================
# Halfedge Construction
# =============================================================================

"""
Create a pair of twin halfedges between vertices v1 and v2.
h1: v1 → v2 with face = face1
h2: v2 → v1 with face = face2
Returns (h1_idx, h2_idx).
"""
function create_halfedge_pair!(dcel::DCEL, v1::Int, v2::Int, face1::Int, face2::Int)
    h1 = HalfEdge(v1, 0, face1)
    h2 = HalfEdge(v2, 0, face2)
    
    push!(dcel.E, h1)
    h1_idx = length(dcel.E)
    push!(dcel.E, h2)
    h2_idx = length(dcel.E)
    
    # Set twin pointers
    dcel.E[h1_idx].twin = h2_idx
    dcel.E[h2_idx].twin = h1_idx
    
    return h1_idx, h2_idx
end

"""Get destination vertex of halfedge h."""
dest(dcel::DCEL, h::Int) = dcel.E[dcel.E[h].twin].origin

"""Get position of vertex v."""
pos(dcel::DCEL, v::Int) = dcel.V[v].p

# =============================================================================
# Face Construction and Extraction
# =============================================================================

"""
Extract polygon for face by collecting all halfedges with that face ID
and connecting them geometrically (each halfedge to one that starts where
it ends).

If the edges form more than one chain, the longest chain is kept.
"""
function extract_face_polygon_by_edges(dcel::DCEL, face_id::Int)
    # Collect all halfedges belonging to this face (excluding zero-length self-loops)
    face_edges = Int[]
    for (i, he) in enumerate(dcel.E)
        if he.face == face_id
            # Skip zero-length self-loops
            v_start = he.origin
            v_end = dest(dcel, i)
            if v_start != v_end  # Only include real edges
                push!(face_edges, i)
            end
        end
    end
    
    isempty(face_edges) && return NTuple{2,Float64}[]
    
    # Build adjacency: for each vertex, which edges start/end there?
    vertex_out = Dict{Int, Vector{Int}}()
    
    for h in face_edges
        v_start = dcel.E[h].origin
        push!(get!(vertex_out, v_start, Int[]), h)
    end
    
    # Try to find a connected chain starting from each edge
    best_vertices = NTuple{2,Float64}[]
    
    for start_edge in face_edges
        vertices = NTuple{2,Float64}[]
        visited = Set{Int}()
        h = start_edge
        
        for _ in 1:length(face_edges) + 1
            h in visited && break
            push!(visited, h)
            
            v_origin = dcel.E[h].origin
            push!(vertices, pos(dcel, v_origin))
            
            # Find next edge: one that starts where this one ends
            v_end = dest(dcel, h)
            candidates = get(vertex_out, v_end, Int[])
            
            # Pick the first unvisited candidate
            h_next = 0
            for c in candidates
                if !(c in visited)
                    h_next = c
                    break
                end
            end
            
            h_next == 0 && break
            h = h_next
        end
        
        # Keep the longest chain found
        if length(vertices) > length(best_vertices)
            best_vertices = vertices
        end
        
        # If we've found all edges, we're done
        if length(visited) == length(face_edges)
            break
        end
    end
    
    # Consecutive vertices are distinct registry vertices, so more than the
    # identity length apart: no duplicates to remove.
    return best_vertices
end

# =============================================================================
# Face chain check
# =============================================================================

"""
    _check_face_chains(dcel)

Throw if a face's halfedges do not join end to end: at some vertex the face
has an incoming halfedge and no outgoing one, so the wavefront failed to
record a skeleton arc there (register A-53(v)). Names the face and vertex.
"""
function _check_face_chains(dcel::DCEL)
    starts = Set{Tuple{Int,Int}}()
    for he in dcel.E
        he.face != 0 && push!(starts, (he.origin, he.face))
    end
    for h in eachindex(dcel.E)
        f = dcel.E[h].face
        f == 0 && continue
        v = dest(dcel, h)
        (v, f) in starts || error(
            "straight skeleton: face $f has an arc into $(pos(dcel, v)) and none out of it; " *
            "the wavefront did not record the arc that continues it")
    end
    return nothing
end

"""
    _face_on_edge(dcel, face, a, b, ε)

Whether every arc recorded for `face` has both ends within `ε` (the identity
length) of its edge `a`–`b`, of length `L`. Each registry vertex stands for the
skeleton points within `ε` of it, so the face's true vertices lie within 2ε of
the edge, and the face in that convex stadium: its area is at most
4ε L + 4π ε². Such a face is narrower than the identity length resolves.
"""
function _face_on_edge(dcel::DCEL, face::Int, a, b, ε::Float64)
    for (h, he) in enumerate(dcel.E)
        he.face == face || continue
        for v in (he.origin, dest(dcel, h))
            _point_segment_distance(pos(dcel, v), a, b) <= ε || return false
        end
    end
    return true
end
