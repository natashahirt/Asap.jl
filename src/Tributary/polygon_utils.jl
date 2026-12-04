# =============================================================================
# Polygon Utility Functions
# =============================================================================
#
# General-purpose polygon geometry utilities.
#
# =============================================================================

import Meshes

"""
    is_convex_polygon(vertices) -> Bool

Check if a polygon (given as ordered vertices) is convex.

Uses the cross-product test: all cross products of consecutive edge pairs
must have the same sign for a convex polygon. A turn with |sin θ| ≤ 1e-10 is
collinear; the test is relative, so it does not depend on the length unit.
Coordinates are plain numbers (m) or `Meshes.Point`s, read in m.

# Arguments
- `vertices`: Vector of coordinates. Accepts multiple formats:
  - Tuples: `[(0.0, 0.0), (1.0, 0.0), ...]`
  - Vectors: `[[0.0, 0.0], [1.0, 0.0], ...]`
  - Meshes.Point: `[Point(0.0, 0.0), ...]`
  - Any type with `.x` and `.y` fields or `[1]`/`[2]` indexing

# Returns
- `true` if polygon is convex, `false` if concave

# Examples
```julia
# Square (convex)
is_convex_polygon([(0, 0), (1, 0), (1, 1), (0, 1)])  # true

# L-shape (concave)
is_convex_polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])  # false
```
"""
function is_convex_polygon(vertices::Vector)
    n = length(vertices)
    n < 3 && return true  # Degenerate cases are "convex"
    
    sign_pos = 0
    sign_neg = 0
    
    for i in 1:n
        p1 = vertices[i]
        p2 = vertices[mod1(i + 1, n)]
        p3 = vertices[mod1(i + 2, n)]
        
        # Edge vectors
        dx1 = _poly_get_x(p2) - _poly_get_x(p1)
        dy1 = _poly_get_y(p2) - _poly_get_y(p1)
        dx2 = _poly_get_x(p3) - _poly_get_x(p2)
        dy2 = _poly_get_y(p3) - _poly_get_y(p2)
        
        # Cross product (z-component), compared with the edge lengths so the test is
        # scale-free: a turn counts when |sin θ| > 1e-10 (A-23).
        cross = dx1 * dy2 - dy1 * dx2
        tol = 1e-10 * hypot(dx1, dy1) * hypot(dx2, dy2)
        
        if cross > tol
            sign_pos += 1
        elseif cross < -tol
            sign_neg += 1
        end
        # Collinear points (|sin θ| ≤ 1e-10) and repeated vertices don't affect convexity
    end
    
    # Convex if all cross products have same sign (or are zero)
    return sign_pos == 0 || sign_neg == 0
end

# =============================================================================
# Coordinate Accessors (support multiple input formats)
# Prefixed with _poly_ to avoid name collisions with other Asap modules
# =============================================================================

# Plain coordinates are SI numbers (m); a `Unitful` quantity is refused (ArgumentError).
# Tuples and AbstractVectors (includes StaticArrays.SVector)
_poly_get_x(p::Union{Tuple, AbstractVector}) = _si_number(p[1], "is_convex_polygon vertex x", "m")
_poly_get_y(p::Union{Tuple, AbstractVector}) = _si_number(p[2], "is_convex_polygon vertex y", "m")

# Named tuple or struct with .x, .y (fallback)
_poly_get_x(p) = _si_number(p.x, "is_convex_polygon vertex x", "m")
_poly_get_y(p) = _si_number(p.y, "is_convex_polygon vertex y", "m")

# Meshes.Point - extract via coords, in m
_poly_get_x(p::Meshes.Point) = _coord_to_meters(Meshes.coords(p).x)
_poly_get_y(p::Meshes.Point) = _coord_to_meters(Meshes.coords(p).y)
