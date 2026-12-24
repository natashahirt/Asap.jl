#=
Near-coincident mesh points (register A-52(c))
==============================================

Mesh points used to be deduplicated by rounding each coordinate to a 1e-6 m cell, so
two points 1.7e-7 m apart on either side of a cell boundary both survived. A grid or
edge point next to a constrained-line vertex then gave a sliver triangle (area ~1e-8
m², membrane stiffness ~1e27): a mechanism, or a near-rigid link where it still
factored. Each fixture here puts a generated point (or an interior Node, or a second
line's vertex) at distance d < 1e-6 m from a constrained-line vertex, on the other
side of a rounding-cell boundary, and checks the mesh through the public `Shell`.
=#

using Test
using Asap
using Asap: get_nodes   # internal (0067: not exported)
using Unitful

const _NC_TOL = 1e-6

_nc_cell(x) = round(Int64, x / _NC_TOL)
_nc_xy(nd) = (nd.position[1], nd.position[2])

"""Smallest distance between two distinct mesh nodes."""
function _nc_min_node_gap(shells)
    pts = [_nc_xy(nd) for nd in get_nodes(shells)]
    best = Inf
    for i in eachindex(pts), j in (i + 1):lastindex(pts)
        best = min(best, hypot(pts[i][1] - pts[j][1], pts[i][2] - pts[j][2]))
    end
    return best
end

"""Smallest (altitude onto the longest edge) / (longest edge) = 2A / L_max² over all triangles."""
function _nc_min_shape(shells)
    best = Inf
    for s in shells
        p, q, r = (_nc_xy(nd) for nd in s.nodes)
        A2 = abs((q[1] - p[1]) * (r[2] - p[2]) - (r[1] - p[1]) * (q[2] - p[2]))
        L = max(hypot(q[1] - p[1], q[2] - p[2]), hypot(r[1] - q[1], r[2] - q[2]),
                hypot(p[1] - r[1], p[2] - r[2]))
        best = min(best, A2 / L^2)
    end
    return best
end

"""Mesh nodes whose (x, y) equal `v` exactly."""
_nc_exact(shells, v) = [nd for nd in get_nodes(shells) if _nc_xy(nd) == v]

"""
True if `a–b` is a chain of mesh edges: the mesh nodes within tol of the segment,
ordered along it, start at `a`, end at `b`, and each consecutive pair shares a triangle.
"""
function _nc_segment_meshed(shells, a, b)
    on = [_nc_xy(nd) for nd in get_nodes(shells) if Asap._point_on_segment(_nc_xy(nd), a, b, _NC_TOL)]
    sort!(on; by = p -> (p[1] - a[1]) * (b[1] - a[1]) + (p[2] - a[2]) * (b[2] - a[2]))
    length(on) >= 2 || return false
    hypot(on[1][1] - a[1], on[1][2] - a[2]) < _NC_TOL || return false
    hypot(on[end][1] - b[1], on[end][2] - b[2]) < _NC_TOL || return false
    has_edge(p, q) = any(s -> count(nd -> hypot(nd.position[1] - p[1], nd.position[2] - p[2]) < _NC_TOL ||
                                          hypot(nd.position[1] - q[1], nd.position[2] - q[2]) < _NC_TOL,
                                    s.nodes) == 2, shells)
    return all(has_edge(on[i], on[i + 1]) for i in 1:(length(on) - 1))
end

"""The assertions every fixture shares."""
function _nc_check(shells, lines)
    @test _nc_min_node_gap(shells) >= _NC_TOL
    @test _nc_min_shape(shells) >= 1e-3
    for line in lines, i in 1:(length(line) - 1)
        @test _nc_segment_meshed(shells, line[i], line[i + 1])
    end
end

@testset "Near-coincident mesh points (A-52(c))" begin
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
    pin(x, y) = Node([x, y, 0.0], :pinned)

    # 3 m × 4 m rectangle shifted 4e-7 m in x, so generated x coordinates sit 0.4 of
    # a rounding cell past a cell centre. target_edge_length = 1 gives n = 4.
    x0 = 4e-7
    corners() = [pin(x0, 0.0), pin(x0 + 3.0, 0.0), pin(x0 + 3.0, 4.0), pin(x0, 4.0)]
    n = 4
    dx = ((x0 + 3.0) - x0) / n
    g = (x0 + 1 * dx, 0.0 + 2 * 1.0)                         # interior grid point, as the mesher computes it
    e = (x0 * (1 - 1 / n) + (x0 + 3.0) * (1 / n), 0.0)       # bottom-edge subdivision point, likewise

    for d in (1.7e-7, 6e-7)
        @testset "grid point $d m from a constrained vertex (no refinement)" begin
            v = (g[1] + d, g[2])
            @test _nc_cell(v[1]) != _nc_cell(g[1])           # the fixture straddles a cell boundary
            line = [v, (v[1] + 0.6, v[2] + 0.35)]
            shells = Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.0,
                           interior_constrained_lines = [line])
            _nc_check(shells, [line])
            @test length(_nc_exact(shells, v)) == 1          # the vertex keeps its input coordinates
        end

        @testset "edge point $d m from a constrained vertex (no refinement)" begin
            v = (e[1] + d, e[2])
            @test _nc_cell(v[1]) != _nc_cell(e[1])
            line = [v, (v[1] + 0.4, v[2] + 0.55)]
            shells = Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.0,
                           interior_constrained_lines = [line])
            _nc_check(shells, [line])
            @test length(_nc_exact(shells, v)) == 1
        end

        @testset "interior Node $d m from a constrained vertex (Ruppert)" begin
            nd = Node([g[1], g[2], 0.0], :free)
            v = (g[1] + d, g[2])
            @test _nc_cell(v[1]) != _nc_cell(g[1])
            line = [v, (v[1] + 0.6, v[2] + 0.35)]
            shells = Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.0, refinement_edge_length = 0.25,
                           interior_nodes = [nd], interior_constrained_lines = [line])
            _nc_check(shells, [[g, line[2]]])
            @test isempty(_nc_exact(shells, v))              # an interior Node outranks the vertex
            @test any(m -> m === nd, get_nodes(shells))
        end
    end

    # Two polylines whose shared end vertices are 3e-7 m apart across a cell boundary.
    p = (1.2000004, 2.6)
    q = (p[1] + 3e-7, p[2])
    lines = [[(0.5, 3.3), p], [q, (2.1, 3.4)]]
    for (label, kw) in (("no refinement", (;)), ("Ruppert", (; refinement_edge_length = 0.25, refinement_targets = lines)))   # lines are refined only when listed as targets (B2 Gate A1, user 15 Dec 2026)
        @testset "two constrained vertices 3e-7 m apart ($label)" begin
            @test _nc_cell(p[1]) != _nc_cell(q[1])
            shells = Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.0,
                           interior_constrained_lines = lines, kw...)
            _nc_check(shells, [lines[1], [p, lines[2][2]]])
            @test length(_nc_exact(shells, p)) == 1          # the first vertex keeps its coordinates
            @test isempty(_nc_exact(shells, q))              # the second maps to it
        end
    end
end
