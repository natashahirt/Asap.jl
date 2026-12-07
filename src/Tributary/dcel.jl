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
# Angular Ordering
# =============================================================================

"""Compute angle of direction from origin to dest (in radians, [-π, π])."""
function _edge_angle(dcel::DCEL, h::Int)
    v_orig = dcel.E[h].origin
    v_dest = dest(dcel, h)
    p1 = pos(dcel, v_orig)
    p2 = pos(dcel, v_dest)
    return atan(p2[2] - p1[2], p2[1] - p1[1])
end

"""
Collect all outgoing halfedges from vertex v.
Returns vector of halfedge indices.
"""
function outgoing_halfedges(dcel::DCEL, v::Int)
    out = Int[]
    for (i, he) in enumerate(dcel.E)
        if he.origin == v
            push!(out, i)
        end
    end
    return out
end

"""
Collect all incoming halfedges to vertex v.
Returns vector of halfedge indices.
"""
function incoming_halfedges(dcel::DCEL, v::Int)
    inc = Int[]
    for i in 1:length(dcel.E)
        if dest(dcel, i) == v
            push!(inc, i)
        end
    end
    return inc
end

# =============================================================================
# Face Construction and Extraction
# =============================================================================

"""
Remove consecutive duplicate vertices (from micro-spokes or multiple halfedges
at same coordinate). Also removes closing duplicate if last ≈ first.

Note: atol must be larger than micro-spoke eps (which is ~1e-8 * bbox_diag).
Using 1e-6 to safely catch micro-spoke artifacts without merging real vertices.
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

Handles disconnected chains by finding all vertices touched by face edges.
"""
function extract_face_polygon_by_edges(dcel::DCEL, face_id::Int)
    # Collect all halfedges belonging to this face (excluding zero-length self-loops)
    face_edges = Int[]
    for (i, he) in enumerate(dcel.E)
        if he.face == face_id
            # Skip zero-length self-loops (artificial bisectors)
            v_start = he.origin
            v_end = dest(dcel, i)
            if v_start != v_end  # Only include real edges
                push!(face_edges, i)
            end
        end
    end
    
    isempty(face_edges) && return NTuple{2,Float64}[]
    
    # Collect all unique vertices touched by this face's edges
    all_vertices = Set{Int}()
    for h in face_edges
        push!(all_vertices, dcel.E[h].origin)
        push!(all_vertices, dest(dcel, h))
    end
    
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
# Artificial Bisector Insertion (for multi-degree vertices)
# =============================================================================

"""Compute bounding box diagonal of all vertices (for epsilon scaling)."""
function _bbox_diag(dcel::DCEL)
    isempty(dcel.V) && return 1.0
    xs = [v.p[1] for v in dcel.V]
    ys = [v.p[2] for v in dcel.V]
    return hypot(maximum(xs)-minimum(xs), maximum(ys)-minimum(ys))
end

"""Unit vector from angle."""
_angle_unit(a::Float64) = (cos(a), sin(a))

"""Create auxiliary vertex at tiny offset from p in direction dir."""
function create_aux_vertex!(reg::VertexRegistry, p::NTuple{2,Float64}, dir::NTuple{2,Float64}, eps::Float64)
    dlen = hypot(dir...)
    dlen < 1e-14 && return get_or_create_vertex!(reg, p)
    pe = (p[1] + eps*dir[1]/dlen, p[2] + eps*dir[2]/dlen)
    return get_or_create_vertex!(reg, pe)
end

"""
Insert artificial bisectors as MICRO-SPOKES (not self-loops!) at vertices 
where faces have incoming but no outgoing edges.

Each spoke v→v_aux (v_aux at a micro-offset) gives that face an outgoing
edge at v, so [`extract_face_polygon_by_edges`](@ref) can chain past v.
"""
function insert_artificial_bisectors!(dcel::DCEL, reg::VertexRegistry; eps_scale=1e-8)
    diag = _bbox_diag(dcel)
    eps = eps_scale * max(diag, 1.0)
    
    inserted = 0
    
    for v in 1:length(dcel.V)
        out = outgoing_halfedges(dcel, v)
        inc = incoming_halfedges(dcel, v)
        
        isempty(out) && continue
        isempty(inc) && continue
        
        # Outgoing edges sorted CCW by angle
        sort!(out, by = h -> _edge_angle(dcel, h))
        
        # Faces present
        out_faces = Set(dcel.E[h].face for h in out if dcel.E[h].face != 0)
        inc_faces = Set(dcel.E[h].face for h in inc if dcel.E[h].face != 0)
        
        missing = collect(setdiff(inc_faces, out_faces))
        isempty(missing) && continue
        
        # For each missing face, insert a spoke roughly continuing its incoming direction
        for f in missing
            h_in_idx = findfirst(h -> dcel.E[h].face == f, inc)
            h_in_idx === nothing && continue
            h_in = inc[h_in_idx]
            
            # Incoming direction into v is angle of h_in (origin -> v)
            a_in = _edge_angle(dcel, h_in)
            # Continuation direction out of v is +π
            a_spoke = a_in + π
            dir = _angle_unit(a_spoke)
            
            # Choose an adjacent face to pair with (best aligned outgoing)
            best_out = 0
            best_diff = Inf
            for h_out in out
                a_out = _edge_angle(dcel, h_out)
                diff = abs(mod(a_out - a_spoke + π, 2π) - π)
                if diff < best_diff
                    best_diff = diff
                    best_out = h_out
                end
            end
            
            best_out == 0 && continue
            
            f_out = dcel.E[best_out].face
            p = dcel.V[v].p
            v_aux = create_aux_vertex!(reg, p, dir, eps)
            
            # Skeleton separator between faces f and f_out
            create_halfedge_pair!(dcel, v, v_aux, f, f_out)
            inserted += 1
        end
    end
    
    return inserted
end
