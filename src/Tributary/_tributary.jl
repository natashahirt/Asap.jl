# Tributary Area Computation
#
# Edge Tributaries: Straight Skeleton (DCEL) and One-Way Directed
# Vertex Tributaries: Voronoi Tessellation (for column sizing)
# Span Calculations: Polygon span analysis
# Polygon Utilities: Convexity checking, etc.

include("utils.jl")
include("polygon_utils.jl")
include("dcel.jl")
include("isotropic.jl")
include("one_way.jl")
include("voronoi.jl")
include("spans.jl")

# =============================================================================
# Main Dispatch Function
# =============================================================================

"""
    get_tributary_polygons(vertices; weights=nothing, axis=nothing, buffers=nothing)

Compute tributary polygons for each edge of the polygon.

## Arguments
- `vertices::Vector{NTuple{2, Float64}}`: Polygon vertices as (x, y) in m. With Meshes
  loaded, `AsapMeshesExt` also accepts a `Vector` of `Meshes.Point`s, converted to m.
- `weights::Union{Nothing, AbstractVector{<:Real}}`: Optional edge weights (one per edge),
  for the one-way partition only. Without `axis` the straight skeleton has equal weights,
  and passing `weights` throws an `ArgumentError`.
- `axis::Union{Nothing, AbstractVector{<:Real}}`: Optional direction vector [vx, vy].
  If `nothing`, uses isotropic straight skeleton. If provided, partitions along that direction.
- `buffers::Union{Nothing, TributaryBuffers}`: Optional pre-allocated buffers to reduce GC.
  Only used for one-way (directed) computation; isotropic skeleton doesn't yet support buffers.

## Examples
```julia
# Isotropic (default)
results = get_tributary_polygons(vertices)

# Partition along x-axis
results = get_tributary_polygons(vertices; axis=[1.0, 0.0])

# Directed with weights
results = get_tributary_polygons(vertices; weights=[1.0, 2.0, 1.0, 2.0], axis=[1.0, 0.0])

# Batch processing with buffers (reduced GC)
buffers = TributaryBuffers()
for cell in cells
    results = get_tributary_polygons(verts; axis=[1.0, 0.0], buffers=buffers)
end
```
"""
function get_tributary_polygons(
    vertices::Vector{NTuple{2, Float64}};
    weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
    axis::Union{Nothing, AbstractVector{<:Real}} = nothing,
    buffers::Union{Nothing, TributaryBuffers} = nothing,
    holes = nothing,
    hole_supports::Union{Nothing, AbstractVector{Bool}} = nothing
)
    if isnothing(axis) || hypot(axis[1], axis[2]) < 1e-12
        isnothing(weights) || throw(ArgumentError(
            "edge weights apply only to the one-way partition (give `axis`); the two-way " *
            "straight skeleton has equal weights"))
        return get_tributary_polygons_isotropic(vertices; holes=holes,
                                                hole_supports=hole_supports)
    else
        return get_tributary_polygons_one_way(vertices; weights=weights, axis=axis,
                                              holes=holes, hole_supports=hole_supports)
    end
end
