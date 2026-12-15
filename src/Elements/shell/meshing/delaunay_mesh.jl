#=
Shell Creation Utilities
========================

Convenient functions to create shell elements from corner nodes.
Uses DelaunayTriangulation.jl for automatic polygon triangulation.
Includes structured mesh generation (T3block) adapted from FinEtools.jl (Petr Krysl, MIT License).
=#

import DelaunayTriangulation as DT
import Random: MersenneTwister

# DelaunayTriangulation draws from an RNG during constrained insertion and
# Ruppert refinement. A fresh generator with this seed is passed on every
# call, so a mesh is a function of its points and does not depend on
# `Random.default_rng()` or on meshes built earlier in the process.
const _ASAP_MESH_SEED = 0x41534150
const _MESH_RNG_CALLS = Ref(0)
function _mesh_rng()
    _MESH_RNG_CALLS[] += 1
    return MersenneTwister(_ASAP_MESH_SEED)
end

"""
    _triangulate(points, curves, segments) -> (tri, inv)

Constrained Delaunay triangulation (`DT.triangulate`) of `points` with boundary
`curves` (closed index chains, nested as `DT` reads them) and constrained `segments`
(index pairs), that does not depend on the order of the points. A point set with four or more points on one circle (any grid) has more
than one Delaunay triangulation, and which one `DT` returns depends on the insertion
order, so the points are triangulated in lexicographic order (where a curve starts
then makes no difference; checked by test_mesh_claims.jl). Point `i` of the input is
point `inv[i]` of `tri`.
"""
function _triangulate(points::Vector{Tuple{Float64, Float64}}, curves, segments)
    perm = sortperm(points)
    inv = invperm(perm)
    tri = isempty(segments) ?
        DT.triangulate(points[perm]; boundary_nodes = _renumber_curve(curves, inv), rng = _mesh_rng()) :
        DT.triangulate(points[perm]; boundary_nodes = _renumber_curve(curves, inv),
                       segments = Set(minmax(inv[a], inv[b]) for (a, b) in segments), rng = _mesh_rng())
    return tri, inv
end

"""A boundary curve (nested as `DT` reads it) renumbered by `inv`."""
_renumber_curve(c::Vector{Int}, inv::Vector{Int}) = inv[c]
_renumber_curve(c::AbstractVector, inv::Vector{Int}) = [_renumber_curve(x, inv) for x in c]

"""
Points in square buckets of side `cell`.

`_min_dist` gives the exact nearest-neighbor distance. Matches

    minimum(hypot(x - p[1], y - p[2]) for p in pts)

The grid only decides which points to measure. Search starts at the first
ring that can hold a point, then grows until every unsearched cell is at
least as far as the best distance already found. A tight cluster keeps a
cell of 1 so a far query does not walk empty rings.

The mesher's point index (`_merge_grid`, `_within`, `_push!`) is the same grid
with a cell of 2·tol, filled one point at a time.
"""
mutable struct _PointGrid
    originx::Float64
    originy::Float64
    cell::Float64
    buckets::Dict{NTuple{2, Int}, Vector{Int}}
    pts::Vector{Tuple{Float64, Float64}}
    imin::Int
    imax::Int
    jmin::Int
    jmax::Int
end

"""
Grid over `pts` (the same vector, not a copy: `_push!` appends to it). Without
`cell`, the cell is the span over √n.
"""
function _PointGrid(pts::Vector{Tuple{Float64, Float64}}; cell::Float64 = NaN)
    n = length(pts)
    xmin = ymin = Inf
    xmax = ymax = -Inf
    for (x, y) in pts
        xmin = min(xmin, x); xmax = max(xmax, x)
        ymin = min(ymin, y); ymax = max(ymax, y)
    end
    n == 0 && (xmin = ymin = xmax = ymax = 0.0)
    span = max(xmax - xmin, ymax - ymin)
    # A coincident cluster (one column, or targets closer than 0.1 mm) uses a
    # 1 m cell. A cell built from a near-zero span makes the ring index enormous
    # and the search never reaches the point.
    if isnan(cell)
        cell = span > 1e-4 ? span / max(sqrt(float(n)), 1.0) : 1.0
    end
    g = _PointGrid(xmin, ymin, cell, Dict{NTuple{2, Int}, Vector{Int}}(), pts, 0, 0, 0, 0)
    for i in 1:n
        _bucket!(g, i)
    end
    return g
end

_cell_of(g::_PointGrid, x::Float64, y::Float64) =
    (floor(Int, (x - g.originx) / g.cell), floor(Int, (y - g.originy) / g.cell))

function _bucket!(g::_PointGrid, i::Int)
    key = _cell_of(g, g.pts[i][1], g.pts[i][2])
    push!(get!(() -> Int[], g.buckets, key), i)
    if i == 1
        g.imin = g.imax = key[1]
        g.jmin = g.jmax = key[2]
    else
        g.imin = min(g.imin, key[1]); g.imax = max(g.imax, key[1])
        g.jmin = min(g.jmin, key[2]); g.jmax = max(g.jmax, key[2])
    end
    return i
end

"""
Point index for the mesher: a grid over `pts` with a cell of 2·`tol`, so a point
closer than `tol` to a query lies in the 3×3 block of cells around it and a cell
boundary cannot separate them.
"""
_merge_grid(pts::Vector{Tuple{Float64, Float64}}, tol::Float64) = _PointGrid(pts; cell = 2tol)

"""Append `pt` to the grid's points; returns its index."""
function _push!(g::_PointGrid, pt::Tuple{Float64, Float64})
    push!(g.pts, pt)
    return _bucket!(g, length(g.pts))
end

"""
Index of the first-added point closer than `tol` to `pt`, or 0. Points are added
in priority order, so the first one wins. Needs a grid from `_merge_grid(pts, tol)`.
"""
function _within(g::_PointGrid, pt::Tuple{Float64, Float64}, tol::Float64)
    g.cell >= 2tol || throw(ArgumentError("_within: grid cell $(g.cell) m < 2·tol = $(2tol) m"))
    ix, iy = _cell_of(g, pt[1], pt[2])
    found = 0
    for dx in -1:1, dy in -1:1
        bucket = get(g.buckets, (ix + dx, iy + dy), nothing)
        bucket === nothing && continue
        for i in bucket
            q = g.pts[i]
            hypot(pt[1] - q[1], pt[2] - q[2]) < tol && (found == 0 || i < found) && (found = i)
        end
    end
    return found
end

function _consider_bucket!(g::_PointGrid, ix::Int, iy::Int, x::Float64, y::Float64, best::Float64)
    bucket = get(g.buckets, (ix, iy), nothing)
    bucket === nothing && return best
    for i in bucket
        px, py = g.pts[i]
        d = hypot(x - px, y - py)
        d < best && (best = d)
    end
    return best
end

function _min_dist(g::_PointGrid, x::Float64, y::Float64)
    isempty(g.pts) && return Inf
    ix = floor(Int, (x - g.originx) / g.cell)
    iy = floor(Int, (y - g.originy) / g.cell)
    dx0 = ix < g.imin ? g.imin - ix : ix > g.imax ? ix - g.imax : 0
    dy0 = iy < g.jmin ? g.jmin - iy : iy > g.jmax ? iy - g.jmax : 0
    ring = max(dx0, dy0)
    far = max(
        max(abs(ix - g.imin), abs(iy - g.jmin)),
        max(abs(ix - g.imin), abs(iy - g.jmax)),
        max(abs(ix - g.imax), abs(iy - g.jmin)),
        max(abs(ix - g.imax), abs(iy - g.jmax)),
    )
    best = Inf
    while ring <= far
        if ring == 0
            best = _consider_bucket!(g, ix, iy, x, y, best)
        else
            y0 = iy - ring
            y1 = iy + ring
            for dx in -ring:ring
                best = _consider_bucket!(g, ix + dx, y0, x, y, best)
                best = _consider_bucket!(g, ix + dx, y1, x, y, best)
            end
            for dy in (-ring + 1):(ring - 1)
                best = _consider_bucket!(g, ix - ring, iy + dy, x, y, best)
                best = _consider_bucket!(g, ix + ring, iy + dy, x, y, best)
            end
        end
        best <= ring * g.cell && return best
        ring += 1
    end
    return best
end

