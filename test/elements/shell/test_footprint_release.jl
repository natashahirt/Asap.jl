#=
The in-plane release of a column footprint (proposal 0120 D-0120-2; `footprint_links(…;
release = :in_plane)`). A floor in the building model ties every shell node's in-plane block
(u_x, u_y, θ_z) to its diaphragm master (`diaphragm_links`, 0096 D471). The column node is one
of those slaves, so a six-DOF footprint link from it would be a chained link. With the
footprint tying only the out-of-plane block (u_z, θ_x, θ_y) and the diaphragm tying the
in-plane block of the column node and of every footprint node, the constraint set is the same
when every offset has r_z = 0.

Oracles:
  - the same plate solved two ways gives the same displacements at every shell node (rtol
    1e-10): (A) six-DOF footprint links and no diaphragm; (B) `:in_plane` footprint links plus
    diaphragm links from a master at the column's position to the column node and every
    footprint node. The kinematic spaces are equal: in both, the footprint moves with the
    column as a rigid body, and nothing else is tied;
  - in (B), at every footprint node u_B = T_AB u_A in all six components (1e-12 of the largest
    displacement), T_AB = `rigid_link_transformation`;
  - the same with the diaphragm master off the column (at (4.5, 1.0)), the general claim;
  - the tied DOFs of each `:in_plane` link are u_z, θ_x, θ_y;
  - `process!` refuses an `:in_plane` footprint with no diaphragm (the shells would hold it
    in-plane, a silently flexible footprint: critic of 323a09e), and one whose diaphragm misses
    the column node, naming the link;
  - refusals, naming the footprint: an unknown `release`; `:in_plane` with a footprint node
    off the column's plane (r_z ≠ 0), where the blocks couple.
Plain SI: m, N, Pa.
=#

using Test
using Asap
using Asap: get_nodes, rigid_link_transformation   # internal (0067: not exported)

const _FR_SLAB = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
const _FR_COL = (2.0, 2.5)                                          # off centre: the head rotates and sways
const _FR_C = 0.5
const _FR_K = 4 * 30e9 * (_FR_C^4 / 12) / 3.5                       # a column head spring, 4EI/L

_fr_outline(c = _FR_COL, a = _FR_C) = [(c[1] - a / 2, c[2] - a / 2), (c[1] + a / 2, c[2] - a / 2),
                                       (c[1] + a / 2, c[2] + a / 2), (c[1] - a / 2, c[2] + a / 2)]

"""A 6 × 5 m plate, pinned edges, a free column node with a rotational head spring and its
footprint meshed as a patch outline, under a gravity area load, a point load, an in-plane
force and a twisting moment at the column. `mode = :six` (six-DOF footprint), `:diaphragm`
(`:in_plane` footprint plus diaphragm links from a master at `at` to the column node and
every footprint node), `:bare` (`:in_plane`, no diaphragm), `:nocolumn` (the diaphragm
misses the column node) or `:twomasters` (the column node on a second master). The last three
are not processed."""
function _fr_model(mode; at = _FR_COL)
    corners = [Node([0.0, 0.0, 0.0], :pinned), Node([6.0, 0.0, 0.0], :pinned),
               Node([6.0, 5.0, 0.0], :pinned), Node([0.0, 5.0, 0.0], :pinned)]
    col = Node([_FR_COL[1], _FR_COL[2], 0.0], :free)
    shells = Shell(corners, _FR_SLAB; edge_support_type = :pinned, target_edge_length = 0.4, interior_nodes = [col],
                   interior_patches = [ShellPatch(_fr_outline(), _FR_SLAB; id = :col)],
                   refinement_edge_length = 0.1, refinement_radius = 1.0)
    nodes = get_nodes(shells)
    pt = nodes[argmin([hypot(n.position[1] - 4.4, n.position[2] - 3.5) for n in nodes])]
    loads = AbstractLoad[AreaLoad(shells, 8000.0), NodeForce(pt, [0.0, 0.0, -2e4]),
                         NodeForce(col, [3e4, -1e4, 0.0]), NodeMoment(col, [0.0, 0.0, 5e3])]
    master = Node([at[1], at[2], 0.0], [true, true, false, false, false, true])
    second = Node([at[1] + 1.0, at[2], 0.0], [true, true, false, false, false, true])
    extra = mode === :six ? Node[] : mode === :twomasters ? [master, second] : [master]
    m = Model([nodes; extra], shells, loads)
    add_springs!(m, [Spring(col; krx = _FR_K, kry = _FR_K)])
    fl = footprint_links(shells, col, _fr_outline(); release = mode === :six ? :none : :in_plane)
    mode === :six || process!(m)                                    # diaphragm_links reads the masters' places in the model
    append!(m.links, fl)
    slaves = [l.nodeB for l in fl]
    mode === :diaphragm && append!(m.links, diaphragm_links(m, master, [col; slaves]))
    mode === :nocolumn && append!(m.links, diaphragm_links(m, master, slaves))
    mode === :twomasters && append!(m.links, [diaphragm_links(m, master, slaves); diaphragm_links(m, second, [col])])
    mode in (:six, :diaphragm) && process!(m)
    return m, shells, col, fl, loads, master
end

function _fr_solve(m, loads)
    f = factor_stiffness(m)
    basis = [loads]
    U = solve(f, load_matrix(m, f, basis))
    check_equilibrium(m, f, U, basis)
    return vec(full_displacements(f, U))
end

"Displacements of the slab nodes keyed by plan position (not the diaphragm master, which shares the column's)."
_fr_slab(m, X, master) = Dict((round(n.position[1]; digits = 9), round(n.position[2]; digits = 9)) => X[n.globalID]
                              for n in m.nodes if n !== master)

@testset "Footprint links released in-plane (0120 D-0120-2)" begin
    mA, _, colA, flA, loadsA, _ = _fr_model(:six)
    mB, _, colB, flB, loadsB, masterB = _fr_model(:diaphragm)

    @testset "an :in_plane link ties u_z, θ_x, θ_y only" begin
        @test all(l.release == (true, true, false, false, false, true) && l.nodeA === colB for l in flB)
        @test all(l.release == ntuple(_ -> false, 6) for l in flA)
        @test Set(l.nodeB.position for l in flA) == Set(l.nodeB.position for l in flB)
    end

    XA, XB = _fr_solve(mA, loadsA), _fr_solve(mB, loadsB)
    sA, sB = _fr_slab(mA, XA, nothing), _fr_slab(mB, XB, masterB)

    @testset "equals the six-DOF footprint at every slab node" begin
        @test keys(sA) == keys(sB)
        uA = XA[colA.globalID]
        @test abs(uA[1]) + abs(uA[2]) > 0 && abs(uA[6]) > 0 && abs(uA[4]) + abs(uA[5]) > 0   # sway, twist, tilt
        scale = maximum(abs, XA)
        @test maximum(maximum(abs, sA[k] .- sB[k]) for k in keys(sA)) <= 1e-10 * scale
    end

    @testset "the footprint moves as a rigid body with the column node, all six components" begin
        uA = XB[colB.globalID]
        scale = maximum(abs, XB)
        @test maximum(maximum(abs, XB[l.nodeB.globalID] .- rigid_link_transformation(colB, l.nodeB) * uA)
                      for l in flB) <= 1e-12 * scale
    end

    @testset "the same with the diaphragm master off the column" begin
        mC, _, _, _, loadsC, masterC = _fr_model(:diaphragm; at = (4.5, 1.0))
        XC = _fr_solve(mC, loadsC)
        sC = _fr_slab(mC, XC, masterC)
        @test keys(sA) == keys(sC)
        @test maximum(maximum(abs, sA[k] .- sC[k]) for k in keys(sA)) <= 1e-10 * maximum(abs, XA)
    end

    @testset "process! refuses an :in_plane footprint without its diaphragm" begin
        msg(f) = try f(); "" catch err; err isa ArgumentError ? err.msg : "not an ArgumentError: $err" end
        mD = first(_fr_model(:bare))
        m1 = msg(() -> process!(mD))
        @test occursin("in-plane released footprint", m1) && occursin("column at $((_FR_COL[1], _FR_COL[2], 0.0)) m", m1)
        @test occursin("not tied by any link", m1) && occursin("diaphragm_links", m1)
        mE = first(_fr_model(:nocolumn))
        m2 = msg(() -> process!(mE))
        @test occursin("in-plane released footprint", m2) && occursin("column node (master)'s ux", m2) &&
              occursin("not tied by any link", m2)
        mF = first(_fr_model(:twomasters))
        m3 = msg(() -> process!(mF))
        @test occursin("in-plane released footprint", m3) && occursin("slave's ux", m3) &&
              occursin("tied to a different master", m3)
    end

    @testset "refusals name the footprint" begin
        corners = [Node([0.0, 0.0, 0.0], :pinned), Node([6.0, 0.0, 0.0], :pinned),
                   Node([6.0, 5.0, 0.0], :pinned), Node([0.0, 5.0, 0.0], :pinned)]
        col = Node([_FR_COL[1], _FR_COL[2], 0.0], :free)
        shells = Shell(corners, _FR_SLAB; edge_support_type = :pinned, target_edge_length = 0.4, interior_nodes = [col],
                       interior_patches = [ShellPatch(_fr_outline(), _FR_SLAB; id = :col)])
        msg(f) = try f(); "" catch err; err isa ArgumentError ? err.msg : "not an ArgumentError: $err" end
        m1 = msg(() -> footprint_links(shells, col, _fr_outline(); id = :c7, release = :all))
        @test occursin("footprint_links (c7 at", m1) && occursin("release = :all", m1)
        @test length(footprint_links(shells, col, _fr_outline(); release = :in_plane)) >= 8    # level: accepted
        fl = footprint_links(shells, col, _fr_outline())
        off = fl[1].nodeB
        off.position = (off.position[1], off.position[2], off.position[3] + 1e-3)   # one footprint node off the column's plane
        m2 = msg(() -> footprint_links(shells, col, _fr_outline(); id = :c7, release = :in_plane))
        @test occursin("footprint_links (c7 at", m2) && occursin("in the column's plane", m2) &&
              occursin("$(off.position)", m2)
        @test length(footprint_links(shells, col, _fr_outline())) == length(fl)                # :none has no plane rule
    end
end
