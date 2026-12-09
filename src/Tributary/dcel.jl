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
Registry for deduplicating vertices by position within tolerance.
"""
struct VertexRegistry
    tol::Float64
    map::Dict{Tuple{Int,Int}, Int}
    dcel::DCEL
end

VertexRegistry(dcel::DCEL; tol::Float64=1e-9) = VertexRegistry(tol, Dict{Tuple{Int,Int}, Int}(), dcel)

"""Compute hash key for position (quantized to tolerance grid)."""
_vertex_key(p::NTuple{2,Float64}, tol::Float64) = (round(Int, p[1] / tol), round(Int, p[2] / tol))

"""
Get existing vertex index or create new vertex at position p.
Returns vertex index in DCEL.
"""
function get_or_create_vertex!(reg::VertexRegistry, p::NTuple{2,Float64})
    key = _vertex_key(p, reg.tol)
    idx = get(reg.map, key, 0)
    if idx == 0
        # Create new vertex
        push!(reg.dcel.V, DCELVertex(p))
        idx = length(reg.dcel.V)
        reg.map[key] = idx
    end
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
Remove consecutive duplicate vertices (several halfedges at the same
coordinate, within `atol`). Also removes closing duplicate if last ≈ first.
"""
function _dedup_consecutive(verts::Vector{NTuple{2,Float64}}; atol=1e-6)
    isempty(verts) && return verts
    out = NTuple{2,Float64}[verts[1]]
    for i in 2:length(verts)
        if hypot(verts[i][1] - out[end][1], verts[i][2] - out[end][2]) > atol
            push!(out, verts[i])
        end
    end
    # Drop if last equals first (cycle closure duplicate)
    if length(out) >= 2 && hypot(out[end][1] - out[1][1], out[end][2] - out[1][2]) <= atol
        pop!(out)
    end
    return out
end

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
    
    # Remove consecutive duplicates
    return _dedup_consecutive(best_vertices)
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
