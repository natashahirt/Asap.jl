# ============================================================================
# Structured Mesh Generation (adapted from FinEtools.jl MeshTriangleModule)
# ============================================================================

"""
    _t3blockx(xs, ys) -> (points, connectivity)

Generate a structured triangular mesh from explicit coordinate arrays.
Supports non-uniform (graded) spacing.

**Alternating diagonals** (checkerboard pattern): each quad cell `(i,j)` is
split along the `/` diagonal when `(i+j)` is even and along the `\\` diagonal
when `(i+j)` is odd. This eliminates the directional stiffness bias that a
uniform diagonal orientation would introduce in FE analysis.

Returns `(points, conn)` where:
- `points::Vector{Tuple{Float64,Float64}}` — node coordinates
- `conn::Vector{NTuple{3,Int}}` — triangle connectivity (1-indexed)

Adapted from FinEtools.jl `T3blockx` by Petr Krysl (MIT License), with
alternating-diagonal enhancement for structural analysis.
"""
function _t3blockx(xs::Vector{Float64}, ys::Vector{Float64})
    nL = length(xs) - 1
    nW = length(ys) - 1
    nnodes = (nL + 1) * (nW + 1)
    ncells = 2 * nL * nW

    points = Vector{Tuple{Float64, Float64}}(undef, nnodes)
    conn = Vector{NTuple{3, Int}}(undef, ncells)

    # Generate node coordinates
    f = 1
    for j in 1:(nW+1)
        for i in 1:(nL+1)
            points[f] = (xs[i], ys[j])
            f += 1
        end
    end

    # Generate triangle connectivity with alternating diagonals
    # Node numbering for cell (i, j):
    #   nw = f+(nL+1)   ne = f+(nL+1)+1
    #   sw = f           se = f+1
    gc = 1
    for i in 1:nL
        for j in 1:nW
            sw = (j - 1) * (nL + 1) + i
            se = sw + 1
            nw = sw + (nL + 1)
            ne = nw + 1
            
            if iseven(i + j)
                # "/" diagonal: sw → ne
                conn[gc]     = (sw, se, ne)
                conn[gc + 1] = (sw, ne, nw)
            else
                # "\" diagonal: se → nw
                conn[gc]     = (sw, se, nw)
                conn[gc + 1] = (se, ne, nw)
            end
            gc += 2
        end
    end

    return points, conn
end

"""
    _warn_mesh_density(h, Lx, Ly; reference_shortest_side=nothing)

Warn if the effective mesh density seems unreasonably coarse or fine.
Thresholds are expressed in terms of effective `n` (divisions along a reference shortest side).

When `reference_shortest_side` is set (meters), it is used instead of `min(Lx, Ly)` from the
panel bounding box. Callers meshing a **multi-cell** slab as one polygon should pass the
typical cell shortest span so `n` reflects per-cell density (matching how `target_edge_length`
is often chosen), not divisions across the full outline.
"""
function _warn_mesh_density(h::Float64, Lx::Float64, Ly::Float64;
                          reference_shortest_side::Union{Float64, Nothing} = nothing)
    L_min = something(reference_shortest_side, min(Lx, Ly))
    effective_n = L_min / h
    if effective_n < 4
        @warn "Shell mesh is very coarse (effective n ≈ $(round(effective_n, digits=1)) " *
              "per reference shortest side). Consider reducing target_edge_length."
    elseif effective_n > 100
        @warn "Shell mesh is very fine (effective n ≈ $(round(effective_n, digits=1)) " *
              "per reference shortest side). Consider increasing target_edge_length for faster analysis."
    end
end

"""
    _uniform_spacing(x0, x1, h) -> Vector{Float64}

Build a uniform coordinate array with target spacing `h`.
"""
function _uniform_spacing(x0::Float64, x1::Float64, h::Float64)
    n = max(1, ceil(Int, (x1 - x0) / h))
    return collect(range(x0, x1, length=n+1))
end

"""
    _is_rectangular(boundary_pts; tol=1e-6) -> Bool

Check if a polygon is a (possibly rotated) axis-aligned rectangle.
"""
function _is_rectangular(boundary_pts::Vector{Tuple{Float64, Float64}}; tol::Float64=1e-6)
    length(boundary_pts) != 4 && return false
    
    # Check that opposite edges are parallel and equal length
    p1, p2, p3, p4 = boundary_pts
    
    # Edge vectors
    e1 = (p2[1] - p1[1], p2[2] - p1[2])
    e2 = (p3[1] - p2[1], p3[2] - p2[2])
    e3 = (p4[1] - p3[1], p4[2] - p3[2])
    e4 = (p1[1] - p4[1], p1[2] - p4[2])
    
    # Check axis-aligned: each edge should be horizontal or vertical
    h1 = abs(e1[2]) < tol  # horizontal
    v1 = abs(e1[1]) < tol  # vertical
    h2 = abs(e2[2]) < tol
    v2 = abs(e2[1]) < tol
    h3 = abs(e3[2]) < tol
    v3 = abs(e3[1]) < tol
    h4 = abs(e4[2]) < tol
    v4 = abs(e4[1]) < tol
    
    return (h1 || v1) && (h2 || v2) && (h3 || v3) && (h4 || v4)
end


# ============================================================================
# Vertical wall panels (M3 spec G-1; port of legacy wall_mesh.jl `_mesh_wall_shells`)
# ============================================================================

"""
    wall_panel(p1, p2, levels, section; divisions, rows, lines = Float64[], nodes = Node[])
        -> (; shells, grid, s, z, base, floors)

Mesh one rectangular wall panel in a vertical plane as membrane-only [`ShellTri3`](@ref)
elements on a structured grid: from plan point `p1` to `p2` (m), between the elevations
`levels[1]` (the bottom line) and `levels[end]`, with a node line at every elevation in
`levels` (the floor lines).

**Frame** (the same for every element of the panel): `e₁ = (p2 − p1)/|p2 − p1|`
(horizontal), `e₂ = +Z`, `n = e₁ × e₂`. Each element is
`ShellTri3(…; membrane_only = true, reference_normal = n, material_axis = e₁, id = :wall)`,
so its resultants (`:Nxx`, `:Nyy`, `:Nxy` rows) are in `(e₁, Z)`: N_xx horizontal, N_yy
vertical, tension positive.

**Grid.** Along the panel: `divisions` equal divisions of its length, plus a station at each
length in `lines` (m from `p1`, strictly inside the panel: junctions with other walls, stub
lines); an equal-division station closer than half a division to a prescribed station
(an end or a `lines` entry) is dropped. Up the panel: each storey `levels[k] … levels[k+1]`
in `rows` equal rows. Each grid cell is two triangles, with alternating diagonals
(`_t3blockx`). `divisions` and `rows` have no default: the production density is set by the
CST convergence gate (spec T-1c) against a tolerance the user has not yet fixed (decision
S5).

**Shared nodes, by identity.** `nodes` are existing nodes the panel must use (the junction
line of a panel meshed before, core nodes): each must lie on the panel's plane at a grid
station, within `_GEOM_RTOL` times the panel diagonal, or the call throws naming it; it is
then used at that station as it is (its DOFs are not changed). A node is never merged by
proximity: two panels share a junction only through `nodes`. An end or `lines` station that
receives any caller node must receive one at every elevation `z`, or the call throws naming
the station (a partial junction would leave coincident, unconnected nodes). Frames, springs
and links other than diaphragm ties attach only to nodes passed in `nodes`: a created node
holds θ_x and θ_y, which would ground a frame's end rotations.

**DOFs of the nodes it creates.** A membrane gives no stiffness to rotations or to the
out-of-plane translation (spec §1.1 rule 4):
- θ_x and θ_y are held at every created node;
- θ_z is free on the level lines (the floor lines, where it is a diaphragm slave, and the
  bottom line) and held elsewhere;
- the translation along `n` is free on the level lines, on the two end lines and on the
  `lines` stations (where another panel can engage it), and held elsewhere.
A panel not parallel to global X or Y is refused: holds act along global axes only (spec §1.1
rule 5).
The panel adds no supports: the caller holds the bottom line (or ties it) and ties each
floor line. A free panel end, or a `lines` station that nothing engages, is left free and
is a mechanism, so the solve refuses it.

**Material.** `section` is used as given; stiffness factors are the caller's (proposal 0110, decision P2).

Returns
- `shells`: the elements, `:wall`;
- `grid::Matrix{Node}`: `grid[i, j]` at station `s[i]` and elevation `z[j]`; `grid[i, :]` is
  a vertical node line, `grid[end, :]` the line at `p2`;
- `s` (m from `p1`) and `z` (m), the stations;
- `base`: the bottom line, `grid[:, 1]`;
- `floors`: one line per `levels[2:end]`, `grid[:, j]` at that elevation.
"""
function wall_panel(p1::Tuple{Real, Real}, p2::Tuple{Real, Real}, levels::AbstractVector{<:Real},
                    section::ShellSection; divisions::Integer, rows::Integer,
                    lines::AbstractVector{<:Real} = Float64[], nodes::AbstractVector{Node} = Node[])
    x1, y1, x2, y2 = Float64(p1[1]), Float64(p1[2]), Float64(p2[1]), Float64(p2[2])
    all(isfinite, (x1, y1, x2, y2)) || throw(ArgumentError("wall_panel: p1 $p1 or p2 $p2 is not finite."))
    divisions >= 1 || throw(ArgumentError("wall_panel: divisions = $divisions; at least 1."))
    rows >= 1 || throw(ArgumentError("wall_panel: rows = $rows; at least 1."))
    length(levels) >= 2 || throw(ArgumentError(
        "wall_panel: levels has $(length(levels)) elevation(s); a panel needs a bottom and a top."))
    lv = Float64.(levels)
    all(isfinite, lv) || throw(ArgumentError("wall_panel: levels $lv are not finite."))
    all(>(0), diff(lv)) || throw(ArgumentError("wall_panel: levels $lv are not strictly increasing."))
    L = hypot(x2 - x1, y2 - y1)
    tol = _GEOM_RTOL * hypot(L, lv[end] - lv[1])
    L > tol || throw(ArgumentError("wall_panel: p1 $p1 and p2 $p2 are the same point; the panel has no length."))

    # Stations along the panel: the prescribed ones (ends, `lines`), then the equal divisions
    # not within half a division of one.
    prescribed = [0.0; Float64.(lines); L]
    for a in lines
        tol < a < L - tol || throw(ArgumentError(
            "wall_panel: line at $a m is not strictly inside the panel (length $L m)."))
    end
    sort!(prescribed)
    for k in 2:length(prescribed)
        prescribed[k] - prescribed[k - 1] > tol || throw(ArgumentError(
            "wall_panel: lines $(Float64.(lines)) repeat a station (or an end) within $tol m."))
    end
    h = L / divisions
    s = copy(prescribed)
    for k in 1:(divisions - 1)
        u = k * h
        all(p -> abs(u - p) >= h / 2, prescribed) && push!(s, u)
    end
    sort!(s)
    z = [lv[1]]
    for k in 1:(length(lv) - 1), r in 1:rows
        push!(z, r == rows ? lv[k + 1] : lv[k] + (lv[k + 1] - lv[k]) * r / rows)
    end

    e1 = ((x2 - x1) / L, (y2 - y1) / L, 0.0)
    nrm = (e1[2], -e1[1], 0.0)                   # e₁ × Z
    free_n = abs(nrm[1]) >= abs(nrm[2]) ? 1 : 2  # n is ±X (a wall along Y) or ±Y (along X)
    abs(nrm[3 - free_n]) <= tol / L || throw(ArgumentError(
        "wall_panel: the panel $(p1)–$(p2) m is not parallel to global X or Y; its out-of-plane " *
        "translation cannot be held on global axes (spec §1.1 rule 5)."))
    ns, nz = length(s), length(z)
    grid = Matrix{Union{Nothing, Node}}(nothing, ns, nz)

    # The caller's nodes, each at its station
    for nd in nodes
        dx, dy, zz = nd.position[1] - x1, nd.position[2] - y1, nd.position[3]
        sl, off = dx * e1[1] + dy * e1[2], dx * nrm[1] + dy * nrm[2]
        i = findfirst(a -> abs(a - sl) <= tol, s)
        j = findfirst(a -> abs(a - zz) <= tol, z)
        (abs(off) <= tol && i !== nothing && j !== nothing) || throw(ArgumentError(
            "wall_panel: node :$(nd.id) at $(nd.position) m is not at a station of the panel " *
            "$(p1)–$(p2) m (to $tol m: $(abs(off)) m off its plane, $sl m along it, at z = $zz m). " *
            "Stations along it: $s; elevations: $z."))
        grid[i, j] === nothing || throw(ArgumentError(
            "wall_panel: nodes :$(grid[i, j].id) and :$(nd.id) are both at station ($(s[i]) m, $(z[j]) m)."))
        grid[i, j] = nd
    end

    # The rest, with the DOF rule of the docstring
    onlevel = [any(==(zz), lv) for zz in z]
    online = [i == 1 || i == ns || any(a -> abs(a - s[i]) <= tol, lines) for i in 1:ns]
    for i in 1:ns
        online[i] || continue
        given = count(!isnothing, view(grid, i, :))
        (given == 0 || given == nz) || throw(ArgumentError(
            "wall_panel: the station $(s[i]) m along the panel $(p1)–$(p2) m (an end or a `lines` " *
            "station) receives caller nodes at $given of its $nz elevations; a junction passes " *
            "one node at every elevation $z."))
    end
    for j in 1:nz, i in 1:ns
        grid[i, j] === nothing || continue
        x = s[i] == L ? x2 : x1 + (x2 - x1) * (s[i] / L)
        y = s[i] == L ? y2 : y1 + (y2 - y1) * (s[i] / L)
        dof = (true, true, true, false, false, onlevel[j])
        if !(onlevel[j] || online[i])
            dof = free_n == 1 ? (false, true, true, false, false, false) : (true, false, true, false, false, false)
        end
        grid[i, j] = Node([x, y, z[j]], dof; id = :wall)
    end
    g = Matrix{Node}(grid)

    _, conn = _t3blockx(s, z)
    flat = vec(g)                                  # column-major: index (j − 1)·ns + i, as _t3blockx
    shells = [ShellTri3((flat[c[1]], flat[c[2]], flat[c[3]]), section; id = :wall, membrane_only = true,
                        reference_normal = nrm, material_axis = e1) for c in conn]
    floors = [g[:, findfirst(==(zl), z)] for zl in lv[2:end]]
    return (; shells, grid = g, s, z, base = g[:, 1], floors)
end
