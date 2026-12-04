"""
Meshes boundary for Asap's geometric entry points (A-7b, D-A7c). Asap's core takes
plain coordinates only: points as `NTuple{2,Float64}`/`NTuple{3,Float64}` in m and
triangles as index triples. Meshes is an input format here, never an algorithm: these
methods read Meshes points, rings, polygons and simple meshes into that plain form,
once, and call the core method. Results are those of the plain call.

Meshes coordinates are `Unitful` lengths in any unit; `_meters` converts each one to m
with the target unit named (a non-length throws `Unitful.DimensionError`). The
extension loads when Meshes and Unitful are both loaded; Meshes depends on Unitful,
so loading Meshes loads both.

Carried over unchanged from the core methods these replace:
- a 2D point used as a 3D shell vertex has z = 0;
- a tributary, span or convexity input is read in plan: x and y, any z dropped.
"""
module AsapMeshesExt

using Asap
import Meshes
using Unitful: @u_str, ustrip

const _Points = Vector{<:Meshes.Point}

"""A Meshes coordinate (a `Unitful` length) in m."""
_meters(x) = Float64(ustrip(u"m", x))

"""A Meshes point as `(x, y)` in m (any z is dropped: plan coordinates)."""
function _xy(p::Meshes.Point)
    c = Meshes.coords(p)
    return (_meters(c.x), _meters(c.y))
end

"""A Meshes point as `(x, y, z)` in m; a 2D point has z = 0."""
function _xyz(p::Meshes.Point)
    c = Meshes.coords(p)
    d = Meshes.embeddim(p)
    z = d == 3 ? _meters(c.z) : d == 2 ? 0.0 :
        throw(ArgumentError("a shell vertex must be a 2D or 3D Meshes point; got $(d)D: $p"))
    return (_meters(c.x), _meters(c.y), z)
end

# -----------------------------------------------------------------------------
# Loops: the Meshes methods of the core loop reader (keywords `holes`,
# `floor_boundary`, and every 2D entry point below)
# -----------------------------------------------------------------------------

Asap._plain_xy(p::Meshes.Point, what) = _xy(p)

Asap._plain_loop(ring::Meshes.Ring, what) = Asap._plain_loop(Meshes.vertices(ring), what)

function Asap._plain_loop(poly::Meshes.Polygon, what)
    rs = Meshes.rings(poly)
    length(rs) == 1 || throw(ArgumentError(
        "$what $(nameof(typeof(poly))) has $(length(rs) - 1) inner ring(s) (holes); " *
        "only a single-ring polygon is supported"))
    return Asap._plain_loop(only(rs), what)
end

# -----------------------------------------------------------------------------
# Tributary entry points: a vector of Meshes points → (x, y) in m
# -----------------------------------------------------------------------------

"""
    get_tributary_polygons(vertices::Vector{<:Meshes.Point}; kwargs...)

`AsapMeshesExt`: the vertices read in plan as `(x, y)` in m, then the core method.
"""
Asap.get_tributary_polygons(vertices::_Points; kwargs...) =
    Asap.get_tributary_polygons(Asap._plain_loop(vertices, "polygon"); kwargs...)

"""
    get_tributary_polygons_isotropic(vertices::Vector{<:Meshes.Point}; kwargs...)

`AsapMeshesExt`: the vertices read in plan as `(x, y)` in m, then the core method.
"""
Asap.get_tributary_polygons_isotropic(vertices::_Points; kwargs...) =
    Asap.get_tributary_polygons_isotropic(Asap._plain_loop(vertices, "polygon"); kwargs...)

"""
    get_tributary_polygons_one_way(vertices::Vector{<:Meshes.Point}; kwargs...)

`AsapMeshesExt`: the vertices read in plan as `(x, y)` in m, then the core method.
"""
Asap.get_tributary_polygons_one_way(vertices::_Points; kwargs...) =
    Asap.get_tributary_polygons_one_way(Asap._plain_loop(vertices, "polygon"); kwargs...)

"""
    SpanInfo(verts::Vector{<:Meshes.Point}; kwargs...)

`AsapMeshesExt`: the vertices read in plan as `(x, y)` in m, then the core method.
"""
Asap.SpanInfo(verts::_Points; kwargs...) =
    Asap.SpanInfo(Asap._plain_loop(verts, "polygon"); kwargs...)

"""
    get_polygon_span(vertices::Vector{<:Meshes.Point}; kwargs...)

`AsapMeshesExt`: the vertices read in plan as `(x, y)` in m, then the core method.
"""
Asap.get_polygon_span(vertices::_Points; kwargs...) =
    Asap.get_polygon_span(Asap._plain_loop(vertices, "polygon"); kwargs...)

"""
    is_convex_polygon(vertices::Vector{<:Meshes.Point})

`AsapMeshesExt`: the vertices read in plan as `(x, y)` in m, then the core method.
"""
Asap.is_convex_polygon(vertices::_Points) =
    Asap.is_convex_polygon(Asap._plain_loop(vertices, "polygon"))

# -----------------------------------------------------------------------------
# Shell meshing
# -----------------------------------------------------------------------------

"""
    ShellPatch(polygon::Meshes.Ngon, section; id=:patch)

`AsapMeshesExt`: the polygon's vertices read in plan as `(x, y)` in m, then
`ShellPatch(vertices, section; id)`, whose center is the polygon's area centroid.
"""
Asap.ShellPatch(polygon::Meshes.Ngon, section::Asap.ShellSection; id::Symbol = :patch) =
    Asap.ShellPatch(Asap._plain_loop(polygon, "ShellPatch polygon"), section; id = id)

"""A triangle of a `SimpleMesh` topology as an index triple; any other element throws."""
function _triangle(conn, k::Int)
    idx = Meshes.indices(conn)
    length(idx) == 3 || throw(ArgumentError(
        "Shell(::SimpleMesh) takes a triangle mesh; element $k has $(length(idx)) vertices"))
    return (Int(idx[1]), Int(idx[2]), Int(idx[3]))
end

"""
    Shell(mesh::Meshes.SimpleMesh, section, supports=:xy_plane; tol=0.01, support_type=:pinned, id=:shell)

`AsapMeshesExt`: the mesh's vertices as `(x, y, z)` in m (a 2D mesh has z = 0) and
its triangles as index triples, then `Shell(points, triangles, section, supports; ...)`.
`supports` and the keywords are those of that method (`tol` in m). A mesh element
that is not a triangle throws an `ArgumentError`.
"""
function Asap.Shell(mesh::Meshes.SimpleMesh, section::Asap.ShellSection,
                    supports::Union{Symbol, Vector{Int}} = :xy_plane; kwargs...)
    points = NTuple{3, Float64}[_xyz(v) for v in Meshes.vertices(mesh)]
    triangles = NTuple{3, Int}[_triangle(c, k) for (k, c) in enumerate(Meshes.topology(mesh))]
    return Asap.Shell(points, triangles, section, supports; kwargs...)
end

end
