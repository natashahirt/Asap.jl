
"""
    Shell(triangulation, section; id=:shell, node_map=nothing, z=0.0)

Create shell elements from an external triangulation (legacy API - all nodes free).
"""
function Shell(
    tri::DT.Triangulation,
    section::ShellSection;
    id::Symbol = :shell,
    node_map::Union{Nothing, Dict{Int, Node}} = nothing,
    z::Real = 0.0
)
    points = DT.get_points(tri)
    
    # Create node map if not provided
    if isnothing(node_map)
        node_map = Dict{Int, Node}()
        for (i, pt) in enumerate(points)
            pos = [pt[1], pt[2], z]  # m
            node_map[i] = Node(pos, :free, id)
        end
    end
    
    return _create_shells_from_tri(tri, node_map, section, id)
end

# ============================================================================
# Shell from DT.Triangulation with support specification
# ============================================================================

"""
    Shell(tri, section, supports; z=0.0, tol=0.01, support_type=:pinned, id=:shell)

Create shell elements from a DelaunayTriangulation with specified supports.

# Arguments
- `tri::DT.Triangulation`: Triangulation from `mesh()` or DelaunayTriangulation.jl
- `section::ShellSection`: Thickness and material properties
- `supports`: Which vertices to fix:
  - `Vector{Int}`: Specific vertex indices (1-based)
  - `:xy_plane`: Vertices where z ≈ 0 (default for flat meshes)
  - `:none`: All nodes free

# Keywords
- `z::Real=0.0`: Z-coordinate for all nodes (2D triangulations are in XY plane)
- `tol::Real=0.01`: Tolerance for plane detection (meters)
- `support_type::Symbol=:pinned`: Fixity type for supported nodes
- `id::Symbol=:shell`: Element identifier

# Example
```julia
# Create mesh and pin boundary vertices
tri = mesh((n1, n2, n3, n4), 6)
shells = Shell(tri, section, [1, 2, 3, 4])  # pin corners

# Or auto-detect (all nodes at z≈0 for flat mesh)
shells = Shell(tri, section, :xy_plane)
```
"""
function Shell(
    tri::DT.Triangulation,
    section::ShellSection,
    supports::Union{Symbol, Vector{Int}};
    z::Real = 0.0,
    tol::Real = 0.01,
    support_type::Symbol = :pinned,
    id::Symbol = :shell
)
    points = DT.get_points(tri)
    n_pts = length(points)
    
    # Resolve support indices from Symbol or Vector
    support_set = _resolve_supports_2d(supports, n_pts, z, tol)
    
    # Create nodes with appropriate fixity
    node_map = Dict{Int, Node}()
    for (i, pt) in enumerate(points)
        pos = [pt[1], pt[2], z]  # m
        fixity = i ∈ support_set ? support_type : :free
        node_map[i] = Node(pos, fixity, id)
    end
    
    return _create_shells_from_tri(tri, node_map, section, id)
end

"""Resolve support specification to a Set of indices for 2D triangulations."""
function _resolve_supports_2d(supports::Vector{Int}, n_pts::Int, z::Real, tol::Real)
    return Set(supports)
end

function _resolve_supports_2d(supports::Symbol, n_pts::Int, z::Real, tol::Real)
    if supports == :xy_plane
        # For 2D triangulation at z=z, pin all if z≈0
        abs(z) < tol ? Set(1:n_pts) : Set{Int}()
    elseif supports == :none
        Set{Int}()
    else
        error("Unknown support type: $supports. Use :xy_plane, :none, or Vector{Int}")
    end
end

# ============================================================================
# Shell from raw points + triangles (most flexible interface)
# ============================================================================

"""
    Shell(points, triangles, section, supports=:xy_plane; tol=0.01, support_type=:pinned, id=:shell)

Create shell elements from raw point coordinates and triangle connectivity.

This is the most flexible interface - no mesh library required. Points can be any
collection of 3D coordinates (tuples, vectors, or matrix rows). Triangle connectivity
specifies which points form each triangle (1-based indices). A Meshes.jl `SimpleMesh`
is accepted by `Shell(mesh, section, supports)` from the `AsapMeshesExt` extension
(loaded with Meshes), which converts it to these points (m) and triangles and calls
this method.

# Arguments
- `points`: Vertex coordinates in one of these formats:
  - `Vector{NTuple{3,T}}` with `T <: Real`
  - `Vector{Vector{T}}` with 3-element inner vectors
  - `Matrix{T}` with size (n_points, 3)
  - Coordinates are plain numbers in m (`Unitful` lengths dispatch to `AsapUnitfulExt`)
- `triangles`: Triangle connectivity in one of these formats:
  - `Vector{NTuple{3,Int}}` - e.g., `[(1,2,3), (2,4,3)]`
  - `Vector{Vector{Int}}` with 3-element inner vectors
- `section::ShellSection`: Thickness and material properties
- `supports`: Which vertices to fix (default: `:xy_plane`):
  - `Vector{Int}`: Specific vertex indices (1-based)
  - `:xy_plane`: Vertices where z ≈ 0
  - `:xz_plane`: Vertices where y ≈ 0
  - `:yz_plane`: Vertices where x ≈ 0
  - `:none`: All nodes free

# Keywords
- `tol::Real=0.01`: Tolerance for plane detection (meters)
- `support_type::Symbol=:pinned`: Fixity type for supported nodes
- `id::Symbol=:shell`: Element identifier

# Examples
```julia
# From tuples (most common)
points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1.0, 0.2), (1.5, 1.0, 0.2)]
triangles = [(1, 2, 3), (2, 4, 3)]
shells = Shell(points, triangles, section, [1, 2])  # pin nodes 1 and 2

# From matrix (e.g., loaded from file)
pts = [0.0 0.0 0.0; 1.0 0.0 0.0; 0.5 1.0 0.2; 1.5 1.0 0.2]  # 4×3
tris = [(1, 2, 3), (2, 4, 3)]
shells = Shell(pts, tris, section)  # auto-pin at z≈0

# With Unitful coordinates (Unitful loaded)
points = [(0.0u"m", 0.0u"m", 0.0u"m"), (1.0u"m", 0.0u"m", 0.0u"m"), ...]
shells = Shell(points, triangles, section, :none)

model = ShellModel(get_nodes(shells), shells, loads)
solve!(model)
```
"""
function Shell(
    points::Union{Vector{<:NTuple{3, Real}}, Vector{<:AbstractVector{<:Real}}, AbstractMatrix{<:Real}},
    triangles::Union{Vector{<:NTuple{3,Int}}, Vector{<:AbstractVector{Int}}},
    section::ShellSection,
    supports::Union{Symbol, Vector{Int}} = :xy_plane;
    tol::Real = 0.01,
    support_type::Symbol = :pinned,
    id::Symbol = :shell
)
    # Normalize points to Vector of 3-tuples (Float64, in meters)
    pts = _normalize_points(points)
    n_pts = length(pts)
    
    # Normalize triangles to Vector of 3-tuples
    tris = _normalize_triangles(triangles)
    
    # Resolve support indices
    support_set = _resolve_supports_raw(supports, pts, tol)
    
    # Create nodes
    nodes = Node[]
    for (i, pt) in enumerate(pts)
        pos = [pt[1], pt[2], pt[3]]  # m
        fixity = i ∈ support_set ? support_type : :free
        push!(nodes, Node(pos, fixity, id))
    end
    
    # Create shell elements
    shells = ShellTri3[]
    
    for tri in tris
        i, j, k = tri
        @assert 1 <= i <= n_pts && 1 <= j <= n_pts && 1 <= k <= n_pts "Triangle index out of bounds"
        push!(shells, ShellTri3(
            (nodes[i], nodes[j], nodes[k]),
            section.thickness,
            section.E,
            section.ν;
            ρ = section.ρ,
            id = id
        ))
    end
    
    return shells
end

# --- Point normalization helpers ---

"""Normalize various point formats to Vector{NTuple{3,Float64}} in meters."""
function _normalize_points(pts::Vector{<:NTuple{3, Real}})
    return [(Float64(p[1]), Float64(p[2]), Float64(p[3])) for p in pts]
end

function _normalize_points(pts::Vector{<:AbstractVector{<:Real}})
    return [(Float64(p[1]), Float64(p[2]), Float64(p[3])) for p in pts]
end

function _normalize_points(pts::AbstractMatrix{<:Real})
    size(pts, 2) == 3 || error("Point matrix must have 3 columns (x, y, z)")
    return [(Float64(pts[i,1]), Float64(pts[i,2]), Float64(pts[i,3])) for i in 1:size(pts,1)]
end

# --- Triangle normalization helpers ---

"""Normalize triangle connectivity to Vector{NTuple{3,Int}}."""
function _normalize_triangles(tris::Vector{<:NTuple{3,Int}})
    return collect(tris)
end

function _normalize_triangles(tris::Vector{<:AbstractVector{Int}})
    return [(t[1], t[2], t[3]) for t in tris]
end

# --- Support resolution for raw points ---

"""Resolve support specification to a Set of indices for raw point arrays."""
function _resolve_supports_raw(supports::Vector{Int}, pts::Vector{NTuple{3,Float64}}, tol::Real)
    return Set(supports)
end

function _resolve_supports_raw(supports::Symbol, pts::Vector{NTuple{3,Float64}}, tol::Real)
    if supports == :xy_plane
        Set(i for (i, p) in enumerate(pts) if abs(p[3]) < tol)
    elseif supports == :xz_plane
        Set(i for (i, p) in enumerate(pts) if abs(p[2]) < tol)
    elseif supports == :yz_plane
        Set(i for (i, p) in enumerate(pts) if abs(p[1]) < tol)
    elseif supports == :none
        Set{Int}()
    else
        error("Unknown support type: $supports. Use :xy_plane, :xz_plane, :yz_plane, :none, or Vector{Int}")
    end
end

# ============================================================================
# get_nodes - Extract unique nodes from shells
# ============================================================================

"""
    get_nodes(shells)

Extract all unique nodes from shell elements.

```julia
shells = Shell(corners, section)
model = ShellModel(get_nodes(shells), shells, loads)
```
"""
function get_nodes(shells::Vector{ShellTri3})
    seen = Set{UInt64}()
    nodes = Node[]
    
    for shell in shells
        for node in shell.nodes
            id = objectid(node)
            if !(id in seen)
                push!(seen, id)
                push!(nodes, node)
            end
        end
    end
    
    return nodes
end

function get_nodes(elements::Vector{<:AbstractElement})
    seen = Set{UInt64}()
    nodes = Node[]
    
    for elem in elements
        if hasproperty(elem, :nodes)
            for node in elem.nodes
                id = objectid(node)
                if !(id in seen)
                    push!(seen, id)
                    push!(nodes, node)
                end
            end
        elseif hasproperty(elem, :node_i) && hasproperty(elem, :node_j)
            for node in (elem.node_i, elem.node_j)
                id = objectid(node)
                if !(id in seen)
                    push!(seen, id)
                    push!(nodes, node)
                end
            end
        end
    end
    
    return nodes
end
