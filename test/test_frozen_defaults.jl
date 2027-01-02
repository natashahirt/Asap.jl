# The pinned keyword defaults (proposal 0067 §5.2, piece P6).
#
# snapshot/defaults.jl lists every default of every exported method. For each row this
# test calls the method twice on a small fixture, once omitting the argument and once
# passing the table's value, and requires equal results (`isequal` on a structural
# fingerprint: bitwise for numbers). A changed default in the source makes the two calls
# differ, provided the fixture is sensitive to that argument: each fixture is chosen so
# the argument changes what is observed (a count, a tolerance in the result, a field).
# A sentinel default (`nothing`) that the body replaces by a constant has an :effective row,
# tested the same way against that constant in the row's context, so a changed substitute
# fails too. Completeness: every keyword of every method recorded in snapshot/surface.jl is
# in the table, as a default or as required, and every positional default has a row.

using Test
using Asap
using LinearAlgebra
using SparseArrays
using ForwardDiff   # strip_split_tangent needs the extension

const _FD = include(joinpath(pkgdir(Asap), "snapshot", "defaults.jl"))

# ---------------------------------------------------------------------------------------
# The fingerprint: a nested tuple of everything public a result holds
# ---------------------------------------------------------------------------------------
# Buffers allocated uninitialised by a constructor and filled by `process!`, and the
# numbering `process!` writes: not inputs, and garbage before processing.
const _FD_SKIP = (:globalID, :K, :M, :R, :LCS, :Q, :forces, :reaction, :displacement,
                  :nodeID, :elementID, :loadID, :length, :area, :Ψ)

function _fd_obs(x)
    x isa Exception && return (:throws, typeof(x), x isa AsapAnalysisError ? x.kind : nothing)
    x isa Union{Number, Symbol, AbstractString, Nothing, Bool, Function, Type, Enum} && return x
    x isa Tuple && return map(_fd_obs, x)
    x isa NamedTuple && return map(_fd_obs, x)
    x isa Pair && return _fd_obs(x.first) => _fd_obs(x.second)
    x isa AbstractArray && return (size(x), eltype(x) <: Number ? Array(x) : map(_fd_obs, vec(collect(x))))
    T = typeof(x)
    parentmodule(T) === Asap || return x
    return (T, Tuple(_fd_obs(getfield(x, f)) for f in fieldnames(T)
                     if f ∉ _FD_SKIP && !startswith(string(f), "_") && isdefined(x, f)))
end

_fd_try(f) = try f() catch e; e isa Exception ? e : rethrow() end

"""Everything `f` prints to stdout, with its result (for `verbose`)."""
function _fd_printed(f)
    path, io = mktemp()
    r = try redirect_stdout(f, io) finally close(io) end
    return (r, read(path, String))
end

# ---------------------------------------------------------------------------------------
# Fixtures: form => (base keywords, call(kws) -> observed). `call` builds every input
# afresh (several methods write to their model).
# ---------------------------------------------------------------------------------------
const _FD_SEC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 2e-5, Iy = 1e-5, J = 3e-5, ρ = 7850.0)
const _FD_SHSEC = ShellSection(; t = 0.01, E = 200e9, ν = 0.3, ρ = 7850.0)

const _FD_EL = Element(Node([0.0, 0.0, 0.0], :fixed), Node([4.0, 0.0, 0.0], :free), _FD_SEC)
_fd_el() = Element(Node([0.0, 0.0, 0.0], :fixed), Node([4.0, 0.0, 0.0], :free), _FD_SEC)
_fd_tri() = ShellTri3((Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed),
                       Node([0.0, 1.0, 0.0], :fixed)), _FD_SHSEC)

"""A portal frame (two 3 m columns in four elements each, a 4 m beam), fixed bases, a
sway load and gravity (critical load factor 5.48 at `p = 1e5` N); processed. `link`: the
beam's end nodes tied by a rigid link."""
function _fd_portal(; p = 1.0e5, link = false, hy = 0.0)
    ns = [Node([0.0, 0.0, 0.0], :fixed)]
    for z in 0.75:0.75:3.0; push!(ns, Node([0.0, 0.0, z], :free)); end
    for z in 3.0:-0.75:0.75; push!(ns, Node([4.0, 0.0, z], :free)); end
    push!(ns, Node([4.0, 0.0, 0.0], :fixed))
    els = Element[Element(ns[i], ns[i + 1], _FD_SEC) for i in 1:(length(ns) - 1)]
    loads = AbstractLoad[NodeForce(ns[5], [2.0e3, hy, -p]), NodeForce(ns[6], [0.0, 0.0, -p])]
    m = Model(ns, els, loads)
    link && push!(m.links, RigidLink(ns[5], ns[6]))                 # the beam made rigid
    process!(m)
    return m
end

"""A 1 m square plate on a 4 × 4 grid, held out of plane on its edges and in plane at two
corners; `load` adds a uniform pressure. Processed."""
function _fd_plate(; load = false)
    g = [Node([x, y, 0.0], :free) for x in 0.0:0.25:1.0, y in 0.0:0.25:1.0]
    shells = ShellTri3[]
    for i in 1:4, j in 1:4
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b, c), _FD_SHSEC), ShellTri3((a, c, d), _FD_SHSEC))
    end
    for i in 1:5, j in 1:5
        (i in (1, 5) || j in (1, 5)) && (g[i, j].dof = [true, true, false, true, true, true])
    end
    g[1, 1].dof = [false, false, false, true, true, true]
    g[5, 1].dof = [true, false, false, true, true, true]
    m = Model(vec(g), shells, load ? AbstractLoad[AreaLoad(shells, 1.0e3)] : AbstractLoad[])
    process!(m)
    return m
end

"""The 2 × 2 floor and its retained corners and mid-edges, for `condense_floor`; `h` lifts
the middle node out of plane: condense_floor accepts it for planar_rtol ≥ 0.70711·h/m (the
governing tilt or offset, bisected on 24 Dec 2026). At h = 1.1 µm that is 7.8e-7, at
1.8 µm 1.27e-6: one each side of the default 1e-6."""
function _fd_floor(; h = 0.0)
    g = [Node([x, y, x == y == 2.0 ? h : 0.0], :free) for x in 0.0:2.0:4.0, y in 0.0:2.0:4.0]
    shells = ShellTri3[]
    for i in 1:2, j in 1:2
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b, c), _FD_SHSEC), ShellTri3((a, c, d), _FD_SHSEC))
    end
    m = Model(unique(n for s in shells for n in s.nodes), shells, AbstractLoad[])
    return m, [g[1, 1], g[3, 1], g[3, 3], g[1, 3], g[2, 1]]
end

"""A 3 × 3 floor of 1 m squares held at its corners, the middle square `E` times stiffer
than the rest (1 GPa): its rigid-body motion is a near-mechanism of K_ii whose worst
Cholesky pivot ratio is 2.2557e9/E (bisected on 24 Dec 2026). At E = 1.7e19 that is
1.33e-10, at 3.0e19 7.5e-11: one each side of the default pivot_rtol 1e-10."""
function _fd_floor_core(E)
    g = [Node([x, y, 0.0], :free) for x in 0.0:1.0:3.0, y in 0.0:1.0:3.0]
    soft = ShellSection(; t = 0.01, E = 1.0e9, ν = 0.3, ρ = 7850.0)
    stiff = ShellSection(; t = 0.01, E, ν = 0.3, ρ = 7850.0)
    shells = ShellTri3[]
    for i in 1:3, j in 1:3
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        sec = (i, j) == (2, 2) ? stiff : soft
        push!(shells, ShellTri3((a, b, c), sec), ShellTri3((a, c, d), sec))
    end
    m = Model(unique(n for s in shells for n in s.nodes), shells, AbstractLoad[])
    return m, [g[1, 1], g[4, 1], g[4, 4], g[1, 4]]
end

# 1.3 m × 1.0 m: the mesher rounds the edge length, and on this plate the effective
# target_edge_length 0.25 gives another mesh than 0.2, 0.27 or 0.3 (a unit square gives
# the same mesh at 0.25 and 0.3).
_fd_corners() = [Node([0.0, 0.0, 0.0], :pinned), Node([1.3, 0.0, 0.0], :pinned),
                 Node([1.3, 1.0, 0.0], :pinned), Node([0.0, 1.0, 0.0], :pinned)]

"""A rectangle on two beams (edges 1 and 3) and the strip split of it."""
function _fd_strip()
    xy = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
    ns = [Node([x, y, 3.0], :free) for (x, y) in xy]
    beams = Union{Nothing, Asap.FrameElement}[Element(ns[1], ns[2], _FD_SEC), nothing,
                                              Element(ns[3], ns[4], _FD_SEC), nothing]
    types = [:continuous, :free, :continuous, :free]
    return xy, beams, [(0.0, 1.0)], types, ns
end

"""Two panels along x sharing a continuous edge, for `strip_line_moments`: outlines, axes,
edge types (the end moments are 2.625 m² per Pa at the shared edge)."""
_fd_panels() = ([[(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)], [(4.0, 0.0), (9.0, 0.0), (9.0, 3.0), (4.0, 3.0)]],
                [[(1.0, 0.0)], [(1.0, 0.0)]],
                [[:discontinuous, :continuous, :discontinuous, :discontinuous],
                 [:discontinuous, :discontinuous, :discontinuous, :continuous]])

# A column zone on a 6 m plate (test_zone_move's fixture, compact): loops around (3, 3)
_fd_zone_rect(a) = [(3.0 - a / 2, 3.0 - a / 2), (3.0 + a / 2, 3.0 - a / 2), (3.0 + a / 2, 3.0 + a / 2), (3.0 - a / 2, 3.0 + a / 2)]
_fd_zone_loops(a) = [_fd_zone_rect(a), _fd_zone_rect(a + 0.3), _fd_zone_rect(1.6)]
function _fd_zone_regions(a)
    l = _fd_zone_loops(a)
    return [ShellRegion(l[1]; id = :col, family = :heads), ShellRegion(l[2]; id = :crit, family = :heads, holes = [l[1]]),
            ShellRegion(l[3]; id = :zone, family = :heads, holes = [l[2]]),
            ShellRegion([(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]; id = :rest, family = :heads, holes = [l[3]])]
end
function _fd_zone()
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
    corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0))]
    col = Node([3.0, 3.0, 0.0], :fixed)
    shells = Shell(corners, sec; edge_support_type = :pinned, target_edge_length = 0.5, refinement_edge_length = 0.1,
                   interior_nodes = [col], regions = _fd_zone_regions(0.4))
    m = Model(Node[], shells, AbstractLoad[])
    process!(m)
    return m, shells, zone_map(shells, (3.0, 3.0), _fd_zone_loops(0.4); id = :c)
end

"""The portal's first-order state, its factor, a one-column basis and its solve."""
function _fd_solved()
    m = _fd_portal()
    f = factor_stiffness(m)
    basis = [AbstractLoad[m.loads...]]
    U = solve(f, load_matrix(m, f, basis))
    return m, f, basis, U
end

const _FD_FIX = Dict{String, Tuple{NamedTuple, Function}}(
    # Loads: the constructed load
    "AreaLoad(shells, pressure)" => ((;), kw -> _fd_obs(AreaLoad([_fd_tri()], 5.0e3; kw...))),
    "AreaLoad(shell, pressure)" => ((;), kw -> _fd_obs(AreaLoad(_fd_tri(), 5.0e3; kw...))),
    "AreaLoad(shell, load_vector)" => ((;), kw -> _fd_obs(AreaLoad(_fd_tri(), [0.0, 1.0e3, -5.0e3]; kw...))),
    "AreaLoad(shells, load_vector)" => ((;), kw -> _fd_obs(AreaLoad([_fd_tri()], [0.0, 1.0e3, -5.0e3]; kw...))),
    "LineLoad(element, value)" => ((;), kw -> _fd_obs(LineLoad(_fd_el(), [0.0, 0.0, -1.0e3]; kw...))),
    "NodeForce(node, value)" => ((;), kw -> _fd_obs(NodeForce(Node([0.0, 0.0, 0.0], :free), [1.0, 2.0, 3.0]; kw...))),
    "NodeForce(nodes, index, value)" => ((;), kw -> _fd_obs(NodeForce([Node([0.0, 0.0, 0.0], :free),
        Node([1.0, 0.0, 0.0], :free)], 2, [1.0, 2.0, 3.0]; kw...))),
    "NodeMoment(node, value)" => ((;), kw -> _fd_obs(NodeMoment(Node([0.0, 0.0, 0.0], :free), [1.0, 2.0, 3.0]; kw...))),
    "PointLoad(element, position, value)" => ((;), kw -> _fd_obs(PointLoad(_fd_el(), 0.3, [0.0, 0.0, -1.0e3]; kw...))),
    "TributaryLoad(element, positions, widths, pressure)" => ((;),
        kw -> _fd_obs(_fd_try(() -> TributaryLoad(_fd_el(), [0.0, 0.5, 1.0], [1.0, 2.0, 1.0], 100.0; kw...)))),
    "TributaryLoad(element, positions, widths, pressure, direction)" => ((;),
        kw -> _fd_obs(_fd_try(() -> TributaryLoad(_fd_el(), [0.0, 0.5, 1.0], [1.0, 2.0, 1.0], 100.0, (0.0, 0.6, -0.8); kw...)))),
    # Inputs: the constructed object (Element's release is its type parameter)
    "Node(position, dofs)" => ((;), kw -> _fd_obs(Node([1.0, 2.0, 3.0], [true, false, true, true, true, false]; kw...))),
    "Node(position, fixity)" => ((;), kw -> _fd_obs(Node([1.0, 2.0, 3.0], :pinned; kw...))),
    "Element(nodeStart, nodeEnd, section)" => ((;), kw -> _fd_obs(Element(Node([0.0, 0.0, 0.0], :fixed),
        Node([4.0, 0.0, 0.0], :free), _FD_SEC; kw...))),
    "RigidLink(nodeA, nodeB)" => ((;), kw -> _fd_obs(RigidLink(Node([0.0, 0.0, 0.0], :free), Node([0.5, 0.0, 0.0], :free); kw...))),
    "Section()" => ((A = 0.01, E = 200e9, G = 80e9, Iz = 2e-5, Iy = 1e-5, J = 3e-5, ρ = 7850.0),
        kw -> _fd_obs(_fd_try(() -> Section(; kw...)))),
    "ShellSection()" => ((t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0), kw -> _fd_obs(_fd_try(() -> ShellSection(; kw...)))),
    "ShellSection(plies)" => ((;), kw -> _fd_obs(ShellSection([
        (; t = 0.02, θ = 0.0, ρ = 500.0, E1 = 11e9, E2 = 0.4e9, G12 = 0.7e9, ν12 = 0.3, G13 = 0.7e9, G23 = 0.07e9),
        (; t = 0.01, θ = π / 2, ρ = 500.0, E1 = 11e9, E2 = 0.4e9, G12 = 0.7e9, ν12 = 0.3, G13 = 0.7e9, G23 = 0.07e9)]; kw...))),
    "ShellTri3(nodes, section)" => ((;), kw -> _fd_obs(ShellTri3((Node([0.0, 0.0, 0.0], :free),
        Node([1.0, 0.2, 0.0], :free), Node([0.1, 1.0, 0.3], :free)), _FD_SHSEC; kw...))),
    "Spring(node)" => ((kx = 1.0e6, ky = 2.0e6, kz = 3.0e6, krx = 4.0e5, kry = 5.0e5, krz = 6.0e5),
        kw -> _fd_obs(_fd_try(() -> Spring(Node([0.0, 0.0, 0.0], :free); kw...)))),
    "ParameterSeed()" => ((factor = 0.5, frames = [_FD_EL => (; E = 1.0)]),
        # the shell and profile seeds are internal fields (`_shells`, `_profiles`), which
        # `_fd_obs` skips: observe them by name
        kw -> (s = _fd_try(() -> ParameterSeed(; kw...));
               s isa Exception ? _fd_obs(s) : (_fd_obs(s), _fd_obs(s._shells), _fd_obs(s._profiles)))),
    # Meshing: the patch or region, or the mesh
    "ShellPatch(vertices, center, section)" => ((;), kw -> _fd_obs(ShellPatch([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        (0.5, 0.5), _FD_SHSEC; kw...))),
    "ShellPatch(vertices, section)" => ((;), kw -> _fd_obs(ShellPatch([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], _FD_SHSEC; kw...))),
    "ShellPatch(cx, cy, c1, c2, section)" => ((;), kw -> _fd_obs(ShellPatch(0.5, 0.5, 0.3, 0.2, _FD_SHSEC; kw...))),
    "ShellRegion(vertices)" => ((id = :r, family = :f), kw -> _fd_obs(ShellRegion([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]; kw...))),
    "Shell(corners, n, section)" => ((edge_support_type = :pinned,),
        kw -> _fd_obs(_fd_try(() -> Shell(_fd_corners(), 2, _FD_SHSEC; kw...)))),
    "Shell(corners, section)" => ((edge_support_type = :pinned, n = 2),
        kw -> _fd_obs(_fd_try(() -> Shell(_fd_corners(), _FD_SHSEC; kw...)))),
    "remesh_region(chain, section)" => ((target_edge_length = 0.25, min_angle = deg2rad(20)), kw -> begin
        ps = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]   # unit square, 0.25 m chain segments
        chain = [Node([a[1] + k / 4 * (b[1] - a[1]), a[2] + k / 4 * (b[2] - a[2]), 0.0], :free)
                 for (a, b) in zip(ps, circshift(ps, -1)) for k in 0:3]
        _fd_obs(_fd_try(() -> remesh_region(push!(chain, chain[1]), _FD_SHSEC; kw...)))
    end),
    "strip_split(outline, beams, axes, edge_types, pressure)" => ((;), kw -> begin
        xy, beams, ax, types, _ = _fd_strip()
        _fd_obs(_fd_try(() -> strip_split(xy, beams, ax, types, 4.0e3; kw...)))
    end),
    # Every vertex is a beam end, so a moving outline needs its node seeds: `nodes = :seeded`
    # stands for them (the nodes are built in the call); without them the call throws.
    "strip_split_tangent(split, outline, doutline, beams, axes, edge_types)" => ((nodes = :seeded,), kw -> begin
        xy, beams, ax, types, ns = _fd_strip()
        dxy = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.2), (0.0, 0.2)]
        get(kw, :nodes, ()) === :seeded && (kw = merge(kw, (nodes = [n => (d..., 0.0) for (n, d) in zip(ns, dxy)],)))
        split = strip_split(xy, beams, ax, types, 4.0e3)
        _fd_obs(_fd_try(() -> strip_split_tangent(split, xy, dxy, beams, ax, types; kw...)))
    end),
    "strip_line_moments(outlines, axes, edge_types)" => ((;), kw -> _fd_obs(_fd_try(() -> strip_line_moments(_fd_panels()...; kw...)))),
    "strip_line_moments_tangent(end_moments, outlines, doutlines, axes, edge_types)" => ((;), kw -> begin
        outs, ax, types = _fd_panels()
        em = strip_line_moments(outs, ax, types)
        dout = [fill((0.0, 0.0), 4), [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)]]   # the far edge moves
        _fd_obs(_fd_try(() -> strip_line_moments_tangent(em, outs, dout, ax, types; kw...)))
    end),
    # Model, solve, recovery
    "update!(model)" => ((;), kw -> begin
        m = _fd_plate(; load = true)
        m.nodes[7].position = (0.3, 0.25, 0.0)                     # a geometry edit: refused by values/loads_only
        m.shell_elements[1].membrane_only = true                    # a full-level edit: refused by geometry
        r = _fd_try(() -> update!(m; kw...))
        _fd_obs((r isa Exception ? r : nothing,
                 _fd_try(() -> (f = factor_stiffness(m); solve(f, load_matrix(m, f, [AbstractLoad[m.loads...]]))))))
    end),
    "check_equilibrium(model, f, U, basis)" => ((;), kw -> begin
        m, f, basis, U = _fd_solved()
        _fd_obs(_fd_try(() -> check_equilibrium(m, f, U, basis; kw...)))
    end),
    "factor_stiffness(model)" => ((;), kw -> begin
        m = _fd_plate(; load = true)
        f = factor_stiffness(m; kw...)
        _fd_obs((f.has_geometric, f._exclude_shells, _fd_try(() -> solve(f, load_matrix(m, f, [AbstractLoad[m.loads...]])))))
    end),
    "refactor!(f, model)" => ((;), kw -> begin
        m = _fd_portal()
        f = factor_stiffness(m)
        m.frame_elements[1].section = Section(; A = 0.02, E = 200e9, G = 80e9, Iz = 4e-5, Iy = 2e-5, J = 6e-5, ρ = 7850.0)
        update!(m; values_only = true)
        r = _fd_try(() -> refactor!(f, m; kw...))
        _fd_obs(r isa Exception ? r : (f.has_geometric, solve(f, load_matrix(m, f, [AbstractLoad[m.loads...]]))))
    end),
    "RecoveryRow(quantity, target, k, ξ)" => ((;), kw -> _fd_obs(RecoveryRow(:cut, 1, 2, 0.0; kw...))),
    "ShellCut(nodes, elements, origin, axis)" => ((;),
        kw -> _fd_obs(_fd_try(() -> ShellCut([1, 2], [1, 2, 3], (0.0, 0.0, 0.0), (0.0, 1.0, 0.0); kw...)))),
    "recovery_map(model, f, rows, basis)" => ((;), kw -> begin
        m, f, basis, U = _fd_solved()
        rows = [RecoveryRow(:My, 1, 0, 0.5), RecoveryRow(:reaction, 1, 1, 0.0)]
        _fd_obs(_fd_try(() -> (rm = recovery_map(m, f, rows, basis; kw...);
                               (demands!(zeros(length(rows), length(basis)), rm, f, U), rm.C))))
    end),
    "wall_panel(p1, p2, levels, section)" => ((divisions = 2, rows = 2),
        kw -> _fd_obs(wall_panel((0.0, 0.0), (2.0, 0.0), [0.0, 1.0], _FD_SHSEC; kw...))),
    "footprint_links(shells, column, outline)" => ((;), kw -> begin
        corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0))]
        col = Node([1.5, 1.5, 0.0], :free)
        fp = [(1.3, 1.3), (1.7, 1.3), (1.7, 1.7), (1.3, 1.7)]
        shells = Shell(corners, _FD_SHSEC; edge_support_type = :pinned, target_edge_length = 0.5,
                       interior_nodes = [col], interior_patches = [ShellPatch(fp, _FD_SHSEC; id = :col)])
        _fd_obs(_fd_try(() -> map(l -> (l.id, l.nodeB.position, l.release), footprint_links(shells, col, fp; kw...))))
    end),
    "region_cut(model, shells, regions, tri, id, edges)" => ((;), kw -> begin
        sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        regions = [ShellRegion([(0.0, 0.0), (3.3, 0.0), (2.7, 4.0), (0.0, 4.0)]; id = :L, family = :halves),
                   ShellRegion([(3.3, 0.0), (6.0, 0.0), (6.0, 4.0), (2.7, 4.0)]; id = :R, family = :halves)]
        corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0))]
        shells = Shell(corners, sec; edge_support_type = :pinned, target_edge_length = 1.0, regions)
        m = Model(Node[], shells, AbstractLoad[]); process!(m)
        _fd_obs(_fd_try(() -> region_cut(m, shells, regions, region_triangles(shells, regions), :L, [2]; kw...)))
    end),
    # Floor condensation
    "condense_floor(model, retained)" => ((;), kw -> _fd_obs(map(
        mr -> _fd_try(() -> condense_floor(mr...; kw...).S),
        (_fd_floor(), _fd_floor(; h = 1.1e-6), _fd_floor(; h = 1.8e-6),
         _fd_floor_core(1.7e19), _fd_floor_core(3.0e19))))),
    "load_vector(model)" => ((;), kw -> (m = _fd_portal(); _fd_obs(load_vector(m; kw...)))),
    "recover_floor_displacements(fc, u_b)" => ((;), kw -> begin
        m, ret = _fd_floor()
        fc = condense_floor(m, ret)
        _fd_obs(recover_floor_displacements(fc, collect(range(-1e-3, 1e-3; length = length(fc.dofs))); kw...))
    end),
    # Derivatives
    "displacement_tangent(model, f, U, basis, seeds)" => ((;), kw -> begin
        m, f, basis, U = _fd_solved()
        seeds = [ParameterSeed(; frames = [m.frame_elements[1] => (; E = 1.0)])]
        _fd_obs(displacement_tangent(m, f, U, basis, seeds; kw...))
    end),
    # Dynamics, second order
    "modal_analysis(model)" => ((;), kw -> begin
        r = modal_analysis(_fd_portal(); kw...)
        _fd_obs((r.omegas, r.mode_shapes, r.mass_type))
    end),
    "assemble_mass_matrix(model)" => ((;), kw -> _fd_obs(Matrix(assemble_mass_matrix(_fd_portal(); kw...)))),
    "natural_frequencies(model)" => ((;), kw -> _fd_obs(natural_frequencies(_fd_portal(); kw...))),
    "move_zones!(model, shells, regions, moves)" => ((;), kw -> begin
        m, shells, z = _fd_zone()
        a = 0.44                                     # the footprint and d/2 loop grow 10 %
        _fd_obs(_fd_try(() -> move_zones!(m, shells, _fd_zone_regions(a), [z => _fd_zone_loops(a)]; kw...)))
    end),
    # A-1076: the band zone's keywords, on the column zone's fixture (a vertical band through its loops)
    "zone_map(shells, centre, loops)" => ((id = :c,), kw -> begin
        _, shells, _ = _fd_zone()
        _fd_obs(_fd_try(() -> zone_map(shells, (3.0, 3.0), _fd_zone_loops(0.4); kw...)))
    end),
    "assemble_geometric_stiffness(model)" => ((;), kw -> begin
        m = _fd_portal(; link = true); solve_pdelta!(m)              # `state` is read only with links
        _fd_obs(_fd_try(() -> assemble_geometric_stiffness(m; kw...)))
    end),
    "solve_buckling!(model)" => ((;), kw -> _fd_obs(solve_buckling!(_fd_portal(); kw...).load_factors)),
    "solve_buckling!(model, σ_uniform)" => ((;), kw -> _fd_obs(solve_buckling!(_fd_plate(), [-1.0, 0.0, 0.0]; kw...).load_factors)),
    "solve_pdelta!(model)" => ((;), kw -> begin
        m = _fd_portal(; p = 4.5e5, hy = 1.0e3)                     # amplification 4.4: 2 iterations, 3 at tol 1e-6
        _fd_obs(_fd_printed(() -> (r = _fd_try(() -> solve_pdelta!(m; kw...));
                                   r isa Exception ? r : (r.iterations, r.amplification, copy(m.u)))))
    end),
)


# A value other than the default for each row, which the fixture must tell apart from it:
# the test below requires it, so every row can fail when its default changes to this.
# `:no_alt` only where no default could change a result; the reason is on the row's line.
const _FD_SQ = [(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)]

"""A keyword row's alternatives when one is not enough or the keyword is read only in a
context: each of `alts` must be told apart from the default, and `with` is passed in every
call of the row (a function value is called for a fresh input)."""
struct _FDAlts
    alts::Vector{Any}
    with::NamedTuple
end
_fd_alts(alts...; with = (;)) = _FDAlts(collect(Any, alts), with)

const _FD_HALVES = [ShellRegion([(0.0, 0.0), (0.65, 0.0), (0.65, 1.0), (0.0, 1.0)]; id = :L, family = :h),
                    ShellRegion([(0.65, 0.0), (1.3, 0.0), (1.3, 1.0), (0.65, 1.0)]; id = :R, family = :h)]
# End moments on the strip fixture's first edge (m² per Pa per station), and a hole in the
# first of the two panels
const _FD_EM = [[(0.0, 2.0), (1.0, 2.0)], [(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]]
const _FD_HOLE1 = [[[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0)]], Vector{NTuple{2, Float64}}[]]
_fd_refine() = (refinement_edge_length = 0.1, interior_nodes = () -> [Node([0.6, 0.5, 0.0], :free)])
const _FD_TRI = _fd_tri()
const _FD_ALT = Dict{Tuple, Any}(
    ("AreaLoad(shells, pressure)", :direction) => (0.0, 0.0, 1.0),
    ("AreaLoad(shells, pressure)", :id) => :other,
    ("AreaLoad(shell, pressure)", :direction) => (0.0, 0.0, 1.0),
    ("AreaLoad(shell, pressure)", :id) => :other,
    ("AreaLoad(shell, load_vector)", :id) => :other,
    ("AreaLoad(shells, load_vector)", :id) => :other,
    ("LineLoad(element, value)", :id) => :other,
    ("NodeForce(node, value)", :id) => :other,
    ("NodeForce(nodes, index, value)", :id) => :other,
    ("NodeMoment(node, value)", :id) => :other,
    ("PointLoad(element, position, value)", :id) => :other,
    ("TributaryLoad(element, positions, widths, pressure)", :direction) => (0.0, 0.0, 1.0),
    ("TributaryLoad(element, positions, widths, pressure)", :id) => :other,
    ("TributaryLoad(element, positions, widths, pressure)", :moment_positions) => [0.0, 1.0],
    ("TributaryLoad(element, positions, widths, pressure)", :moments) => [(0.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
    ("TributaryLoad(element, positions, widths, pressure, direction)", :id) => :other,
    ("TributaryLoad(element, positions, widths, pressure, direction)", :moment_positions) => [0.0, 1.0],
    ("TributaryLoad(element, positions, widths, pressure, direction)", :moments) => [(0.0, 0.8, 0.6), (0.0, 0.8, 0.6)],
    ("Node(position, dofs)", :id) => :other,
    ("Node(position, fixity)", :id) => :other,
    ("Element(nodeStart, nodeEnd, section)", :id) => :other,
    ("Element(nodeStart, nodeEnd, section)", :release) => :freefree,
    ("Element(nodeStart, nodeEnd, section)", :eccentricity) => (0.0, 0.0, 0.1, 0.0),
    ("RigidLink(nodeA, nodeB)", :release) => (false, false, false, true, false, false),
    ("RigidLink(nodeA, nodeB)", :id) => :other,
    ("Section()", :Ay) => 0.008,
    ("Section()", :Az) => 0.008,
    ("ShellSection()", :t) => 0.3,
    ("ShellSection()", :E) => 20e9,
    ("ShellSection()", :ν) => 0.3,
    ("ShellSection()", :ρ) => 500.0,
    ("ShellSection()", :A) => 1.0,
    ("ShellSection()", :B) => 1.0,
    ("ShellSection()", :D) => 1.0,
    ("ShellSection()", :As) => 1.0,
    ("ShellSection()", :m) => 1.0,
    ("ShellSection()", :S) => 1.0,
    ("ShellSection()", :I) => 1.0,
    ("ShellSection(plies)", :offset) => 0.005,
    ("ShellTri3(nodes, section)", :id) => :other,
    ("ShellTri3(nodes, section)", :drilling_scale) => 0.5,
    ("ShellTri3(nodes, section)", :membrane_only) => true,
    ("ShellTri3(nodes, section)", :material_axis) => (0.0, 1.0, 0.0),
    ("ShellTri3(nodes, section)", :reference_normal) => (0.0, 0.0, -1.0),
    ("Spring(node)", :kx) => 1.0,
    ("Spring(node)", :ky) => 1.0,
    ("Spring(node)", :kz) => 1.0,
    ("Spring(node)", :krx) => 1.0,
    ("Spring(node)", :kry) => 1.0,
    ("Spring(node)", :krz) => 1.0,
    ("Spring(node)", :id) => :other,
    ("ParameterSeed()", :nodes) => [_FD_EL.nodeEnd => (1.0, 0.0, 0.0)],
    ("ParameterSeed()", :frames) => [_FD_EL => (; A = 1.0)],
    ("ParameterSeed()", :shells) => [_FD_TRI => (; m = 1.0)],
    ("ParameterSeed()", :springs) => [Spring(Node([0.0, 0.0, 0.0], :free); kz = 1.0e6) => (0.0, 0.0, 1.0)],
    ("ParameterSeed()", :loads) => [NodeForce(Node([0.0, 0.0, 0.0], :free), [1.0, 2.0, 3.0]) => [1.0, 0.0, 0.0]],
    ("ParameterSeed()", :factor) => 0.25,
    ("ShellPatch(vertices, center, section)", :id) => :other,
    ("ShellPatch(vertices, section)", :id) => :other,
    ("ShellPatch(cx, cy, c1, c2, section)", :id) => :other,
    ("ShellRegion(vertices)", :holes) => [[(0.4, 0.1), (0.6, 0.1), (0.6, 0.3)]],
    ("Shell(corners, n, section)", :id) => :other,
    ("Shell(corners, n, section)", :interior_nodes) => [Node([0.3, 0.3, 0.0], :free)],
    ("Shell(corners, n, section)", :interior_patches) => [ShellPatch(_FD_SQ, _FD_SHSEC)],
    ("Shell(corners, n, section)", :regions) => [ShellRegion(_FD_SQ; id = :r, family = :f)],
    ("Shell(corners, n, section)", :interior_constrained_lines) => [[(0.0, 0.5), (1.0, 0.5)]],
    ("Shell(corners, n, section)", :holes) => [_FD_SQ],
    ("Shell(corners, n, section)", :edge_support_type) => :fixed,
    ("Shell(corners, n, section)", :target_edge_length) => 0.3,                                # with `n`: throws
    ("Shell(corners, n, section)", :refinement_edge_length) => 0.1,                            # no target: throws
    ("Shell(corners, n, section)", :refinement_radius) => _fd_alts(0.2; with = _fd_refine()),
    ("Shell(corners, n, section)", :refinement_targets) => _fd_alts(:none; with = _fd_refine()),
    ("Shell(corners, n, section)", :region_edge_length) => _fd_alts([:L => 0.1]; with = (regions = _FD_HALVES,)),
    ("Shell(corners, n, section)", :mesh_density_warn_shortest_side_m) => :no_alt,   # read only by the mesh-density @warn: no result
    ("Shell(corners, n, section)", :material_axis) => (0.0, 1.0, 0.0),
    ("Shell(corners, n, section)", :reference_normal) => (0.0, 0.0, -1.0),
    ("Shell(corners, section)", :n) => 3,
    ("Shell(corners, section)", :id) => :other,
    ("Shell(corners, section)", :interior_nodes) => [Node([0.3, 0.3, 0.0], :free)],
    ("Shell(corners, section)", :interior_patches) => [ShellPatch(_FD_SQ, _FD_SHSEC)],
    ("Shell(corners, section)", :regions) => [ShellRegion(_FD_SQ; id = :r, family = :f)],
    ("Shell(corners, section)", :interior_constrained_lines) => [[(0.0, 0.5), (1.0, 0.5)]],
    ("Shell(corners, section)", :holes) => [_FD_SQ],
    ("Shell(corners, section)", :edge_support_type) => :fixed,
    ("Shell(corners, section)", :target_edge_length) => 0.3,                                # with `n`: throws
    ("Shell(corners, section)", :refinement_edge_length) => 0.1,                            # no target: throws
    ("Shell(corners, section)", :refinement_radius) => _fd_alts(0.2; with = _fd_refine()),
    ("Shell(corners, section)", :refinement_targets) => _fd_alts(:none; with = _fd_refine()),
    ("Shell(corners, section)", :region_edge_length) => _fd_alts([:L => 0.1]; with = (regions = _FD_HALVES,)),
    ("Shell(corners, section)", :mesh_density_warn_shortest_side_m) => :no_alt,   # read only by the mesh-density @warn: no result
    ("Shell(corners, section)", :material_axis) => (0.0, 1.0, 0.0),
    ("Shell(corners, section)", :reference_normal) => (0.0, 0.0, -1.0),
    ("remesh_region(chain, section)", :patches) => [ShellPatch(_FD_SQ, _FD_SHSEC)],
    ("remesh_region(chain, section)", :regions) => [ShellRegion(_FD_SQ; id = :r, family = :f)],
    ("remesh_region(chain, section)", :constrained_lines) => [[(0.0, 0.25), (1.0, 0.75)]],   # off the grid lines
    ("remesh_region(chain, section)", :interior_nodes) => [Node([0.55, 0.45, 0.0], :free)],
    ("remesh_region(chain, section)", :id) => :other,
    ("remesh_region(chain, section)", :material_axis) => (0.0, 1.0, 0.0),
    ("remesh_region(chain, section)", :reference_normal) => (0.0, 0.0, -1.0),
    ("strip_split(outline, beams, axes, edge_types, pressure)", :holes) => [[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0)]],
    ("strip_split(outline, beams, axes, edge_types, pressure)", :end_moments) => _FD_EM,
    ("strip_split(outline, beams, axes, edge_types, pressure)", :envelope) => true,     # without end_moments: throws
    ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :holes) => [[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0)]],
    ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :dholes) => [[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]],
    ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :nodes) => :seeded,
    ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :end_moments) => _FD_EM,      # not the split's: throws
    ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :dend_moments) => _FD_EM,
    ("strip_split_tangent(split, outline, doutline, beams, axes, edge_types)", :envelope) => true,           # without end_moments: throws
    ("strip_line_moments(outlines, axes, edge_types)", :holes) => _FD_HOLE1,
    ("strip_line_moments_tangent(end_moments, outlines, doutlines, axes, edge_types)", :holes) => _FD_HOLE1,  # no dholes: throws
    ("strip_line_moments_tangent(end_moments, outlines, doutlines, axes, edge_types)", :dholes) =>
        [[[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]], Vector{NTuple{2, Float64}}[]],                          # no holes: throws
    ("update!(model)", :values_only) => true,
    ("update!(model)", :loads_only) => true,
    ("update!(model)", :geometry) => true,
    ("check_equilibrium(model, f, U, basis)", :rtol) => 1e-6,
    ("factor_stiffness(model)", :geometric_stiffness) => spdiagm(fill(1.0e3, 150)),   # the plate: 150 DOFs
    ("factor_stiffness(model)", :exclude_shells) => true,
    ("refactor!(f, model)", :geometric_stiffness) => spdiagm(fill(1.0e3, 60)),         # the portal: 60 DOFs
    ("RecoveryRow(quantity, target, k, ξ)", :part) => 1,
    ("ShellCut(nodes, elements, origin, axis)", :part) => [1, 2, 1],
    ("recovery_map(model, f, rows, basis)", :cuts) => [ShellCut([1, 2], Int[], (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))],
    ("recovery_map(model, f, rows, basis)", :geometric_stiffness) => sparse([1, 7], [7, 1], [1.0e3, 1.0e3], 60, 60),   # the portal: the base u_x to node 2's
    ("footprint_links(shells, column, outline)", :id) => :other,
    ("footprint_links(shells, column, outline)", :release) => :in_plane,
    ("wall_panel(p1, p2, levels, section)", :lines) => [0.5],
    ("wall_panel(p1, p2, levels, section)", :nodes) => [Node([0.0, 0.0, z], :fixed) for z in (0.0, 0.5, 1.0)],
    ("region_cut(model, shells, regions, tri, id, edges)", :loop) => 2,
    ("region_cut(model, shells, regions, tri, id, edges)", :origin) => (0.0, 0.0, 0.0),
    ("region_cut(model, shells, regions, tri, id, edges)", :axis) => (0.0, 1.0, 0.0),
    ("condense_floor(model, retained)", :factor) => 0.5,
    ("condense_floor(model, retained)", :planar_rtol) => _fd_alts(1.5e-6, 0.67e-6),   # the lifted floors
    ("condense_floor(model, retained)", :pivot_rtol) => _fd_alts(1.5e-10, 0.67e-10),  # the stiff-core floors
    ("recover_floor_displacements(fc, u_b)", :loads) => fill(1.0e3, 18),          # 9 nodes × 2
    ("load_vector(model)", :loads) => AbstractLoad[],                              # no loads: zero
    ("displacement_tangent(model, f, U, basis, seeds)", :delta) => :no_alt,   # an output buffer: dU does not read it, and no constant array fits every call
    ("modal_analysis(model)", :n_modes) => 4,
    ("modal_analysis(model)", :mass_type) => Asap.MASS_LUMPED,
    ("assemble_mass_matrix(model)", :type) => Asap.MASS_LUMPED,
    ("natural_frequencies(model)", :n_modes) => 4,
    ("natural_frequencies(model)", :mass_type) => Asap.MASS_LUMPED,
    ("move_zones!(model, shells, regions, moves)", :min_angle) => π / 3,   # refuses the move the default accepts
    ("zone_map(shells, centre, loops)", :direction) => (0.0, 1.0),          # parallel rays: another map
    ("zone_map(shells, centre, loops)", :free) => _fd_alts([3]; with = (direction = (0.0, 1.0),)),    # owns the top edge's nodes
    ("zone_map(shells, centre, loops)", :seams) => _fd_alts([3]; with = (direction = (0.0, 1.0),)),   # owns the top edge's nodes
    ("assemble_geometric_stiffness(model)", :state) => :pdelta,
    ("solve_buckling!(model)", :n) => 3,
    ("solve_buckling!(model, σ_uniform)", :n) => 3,
    ("solve_pdelta!(model)", :max_iter) => 1,
    ("solve_pdelta!(model)", :tol) => 1e-6,
    ("solve_pdelta!(model)", :verbose) => true,
    # :effective rows: a value the substitution must be told apart from
    ("Element(nodeStart, nodeEnd, section)", :eccentricity, :effective) => (0.0, 0.0, 0.1, 0.0),
    ("Shell(corners, section)", :target_edge_length, :effective) => 0.5,
    ("Shell(corners, section)", :refinement_radius, :effective) => 0.2,
)

"""snapshot/surface.jl, read (not regenerated)."""
_fd_surface() = Base.include(Module(), joinpath(pkgdir(Asap), "snapshot", "surface.jl"))

"""`s` split at its top-level commas (not those inside parentheses or braces)."""
function _fd_split(s::AbstractString)
    parts, depth, cur = String[], 0, IOBuffer()
    for c in s
        c in ('(', '{') && (depth += 1); c in (')', '}') && (depth -= 1)
        if c == ',' && depth == 0
            push!(parts, String(take!(cur)))
        else
            print(cur, c)
        end
    end
    r = String(take!(cur)); isempty(strip(r)) || push!(parts, r)
    return parts
end

"""The form `name(argument names)` and the keyword names of a method as surface.jl prints
it: `name(a::A, b::B{X, Y}; k1::K, k2) where {…}`."""
function _fd_form(name::String, m::String)
    i0 = nextind(m, findfirst('(', m))
    depth, i, stop = 0, i0, 0
    while true
        c = m[i]
        c in ('(', '{') && (depth += 1)
        if c in (')', '}')
            depth == 0 && (stop = i; break)
            depth -= 1
        end
        i = nextind(m, i)
    end
    inner = m[i0:prevind(m, stop)]
    pos, kws = occursin("; ", inner) ? split(inner, "; "; limit = 2) : (inner, "")
    argname(p) = strip(first(split(p, "::")))
    return string(name, "(", join(argname.(_fd_split(pos)), ", "), ")"),
           Set(Symbol(argname(k)) for k in _fd_split(kws))
end

_fd_without(base::NamedTuple, k::Symbol) = NamedTuple{Tuple(n for n in keys(base) if n !== k)}(base)

@testset "Frozen defaults (0067 §5.2)" begin
    @testset "every row has a fixture and an alternative" begin
        for r in _FD.defaults
            @test haskey(_FD_FIX, r[1])
        end
        @test Set(keys(_FD_ALT)) == Set(r[4] === :effective ? (r[1], r[2], :effective) : (r[1], r[2])
                                        for r in _FD.defaults)
    end

    @testset "$(r[1]): $(r[2]) ($(r[4]))" for r in _FD.defaults
        form, k, v, kind = r
        base, call = _FD_FIX[form]
        b = _fd_without(base, k)
        if kind === :keyword
            alt = _FD_ALT[(form, k)]
            ctx = alt isa _FDAlts ? alt : _fd_alts(alt)
            kwith() = merge(b, map(x -> x isa Function ? x() : x, ctx.with))   # fresh inputs per call
            kgiven(x) = call(merge(kwith(), NamedTuple{(k,)}((x,))))
            @test isequal(call(kwith()), kgiven(v))
            for a in ctx.alts
                a === :no_alt || @test !isequal(kgiven(v), kgiven(a))
            end
        elseif kind === :effective        # the sentinel's substitute, in the row's context
            ctx = r[5]
            for o in ctx.omit; b = _fd_without(b, o); end
            with() = map(x -> x isa Function ? x() : x, ctx.with)   # fresh inputs per call
            given(x) = merge(b, with(), NamedTuple{(k,)}((x,)))
            omitted = call(merge(b, with()))
            @test !(omitted isa Tuple && first(omitted) === :throws)   # the context is valid
            @test isequal(omitted, call(given(v)))
            @test !isequal(omitted, call(given(_FD_ALT[(form, k, :effective)])))
        elseif form == "RecoveryRow(quantity, target, k, ξ)"   # :positional, `part`
            @test isequal(_fd_obs(RecoveryRow(:cut, 1, 2, 0.0)), _fd_obs(RecoveryRow(:cut, 1, 2, 0.0, v)))
            @test !isequal(_fd_obs(RecoveryRow(:cut, 1, 2, 0.0)),
                           _fd_obs(RecoveryRow(:cut, 1, 2, 0.0, _FD_ALT[(form, k)])))
        else                              # :positional, TributaryLoad's `direction`
            el = _fd_el()
            @test isequal(_fd_obs(TributaryLoad(el, [0.0, 0.5, 1.0], [1.0, 2.0, 1.0], 100.0)),
                          _fd_obs(TributaryLoad(el, [0.0, 0.5, 1.0], [1.0, 2.0, 1.0], 100.0, v)))
            @test !isequal(_fd_obs(TributaryLoad(el, [0.0, 0.5, 1.0], [1.0, 2.0, 1.0], 100.0)),
                           _fd_obs(TributaryLoad(el, [0.0, 0.5, 1.0], [1.0, 2.0, 1.0], 100.0, _FD_ALT[(form, k)])))
        end
    end

    # Completeness against snapshot/surface.jl: every keyword of every recorded method has a
    # default row or is required, and every row names a recorded keyword
    @testset "every keyword in snapshot/surface.jl is in the table" begin
        listed = Dict{String, Set{Symbol}}()
        for r in _FD.defaults
            r[4] === :positional || push!(get!(listed, r[1], Set{Symbol}()), r[2])
        end
        for (form, k) in _FD.required
            push!(get!(listed, form, Set{Symbol}()), k)
        end
        recorded = Dict{String, Set{Symbol}}()
        for (name, ms) in _fd_surface().methods, m in ms
            form, kws = _fd_form(name, m)
            isempty(kws) || union!(get!(recorded, form, Set{Symbol}()), kws)
        end
        for form in sort!(collect(union(keys(recorded), keys(listed))))
            @test (form, get(recorded, form, Set{Symbol}())) == (form, get(listed, form, Set{Symbol}()))
        end
    end

    # A positional argument's default leaves a forwarder method (same file and line, fewer
    # arguments): each omitted argument has a :positional row
    @testset "every positional default is in the table" begin
        rows = Set((r[1], r[2]) for r in _FD.defaults if r[4] === :positional)
        found = Set{Tuple{String, Symbol}}()
        for n in names(Asap)
            obj = getfield(Asap, n)
            (obj isa Function || obj isa Type) || continue
            ms = collect(methods(obj))
            for m in ms, o in ms
                (o !== m && o.file === m.file && o.line == m.line && o.nargs > m.nargs) || continue
                an = Base.method_argnames(m)[2:end]
                form = string(n, "(", join(string.(an), ", "), ")")
                for a in Base.method_argnames(o)[(m.nargs + 1):o.nargs]
                    push!(found, (form, a))
                end
            end
        end
        @test found == rows
    end
end
