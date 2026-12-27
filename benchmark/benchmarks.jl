# Asap speed benchmarks: the hot paths at representative sizes.
#
# Defines `SUITE::BenchmarkGroup` (the BenchmarkTools / PkgBenchmark convention) and
# `run_suite()`, which tunes and runs it and returns one record per benchmark.
# Everything is deterministic: the models are fixed grids and every random choice
# uses `RNG_SEED`. Run through `compare.jl` (see README.md), never in GitHub CI.

using Asap, BenchmarkTools, ForwardDiff, LinearAlgebra, Random, SparseArrays, Unitful

const RNG_SEED = 20261203

# One BLAS/CHOLMOD thread: multithreaded BLAS timings on a shared machine (and on
# Apple's mixed performance/efficiency cores) vary far more than the 1-thread ones.
BLAS.set_num_threads(1)

# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------

"""3D moment frame: (nx+1)(ny+1)(nz+1) nodes, base fixed; 4 m × 5 m bays, 3.5 m storeys.
`frame_grid(12, 12, 8)` has 3848 elements and 8112 free DOFs."""
function frame_grid(nx, ny, nz; ρ = 7850.0u"kg/m^3", lateral = 1e3u"N", gravity = -1e4u"N")
    sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = ustrip(u"kg/m^3", ρ))
    nodes = Node[]
    grid = Array{Node, 3}(undef, nx + 1, ny + 1, nz + 1)
    for k in 0:nz, j in 0:ny, i in 0:nx
        n = Node(ustrip.(u"m", [4.0i * u"m", 5.0j * u"m", 3.5k * u"m"]), k == 0 ? :fixed : :free)
        push!(nodes, n); grid[i + 1, j + 1, k + 1] = n
    end
    els = Element[]
    for k in 1:nz, j in 0:ny, i in 0:nx
        push!(els, Element(grid[i + 1, j + 1, k], grid[i + 1, j + 1, k + 1], sec))
        i < nx && push!(els, Element(grid[i + 1, j + 1, k + 1], grid[i + 2, j + 1, k + 1], sec))
        j < ny && push!(els, Element(grid[i + 1, j + 1, k + 1], grid[i + 1, j + 2, k + 1], sec))
    end
    loads = Asap.AbstractLoad[NodeForce(grid[i, j, k], ustrip.(u"N", [lateral, 0.0u"N", gravity]))
                              for i in 1:(nx + 1), j in 1:(ny + 1), k in 2:(nz + 1)]
    return Model(nodes, els, vec(loads))
end

"""
The U-8 condensation-size floor (asap_review_plan.md §1 U-8: about 32,000 ShellTri3):
a 48 × 32 m slab with a 6.2 × 4.6 m core opening and 8 × 4 bays of columns (each an
interior Node and a 0.6 m stiff patch), meshed by `Shell` at 0.42 m, refined to 0.15 m
at the columns (Ruppert path). Returns the Shell arguments; the mesh is built per sample.
"""
function u8_floor_inputs(; Lx = 48.0, Ly = 32.0, nx = 8, ny = 4)
    sec = ShellSection(; t = 0.25, E = 30e9, ν = 0.2, ρ = 2400.0)
    stiff = ShellSection(; t = 0.25, E = 3e12, ν = 0.2, ρ = 2400.0)
    corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (Lx, 0.0), (Lx, Ly), (0.0, Ly))]
    cols = [Node([i * Lx / nx, j * Ly / ny, 0.0], :free) for i in 1:(nx - 1), j in 1:(ny - 1)][:]
    filter!(n -> !(abs(n.position[1] - Lx / 2) < 4 && abs(n.position[2] - Ly / 2) < 3), cols)
    patches = [ShellPatch(n.position[1], n.position[2], 0.6, 0.6, stiff) for n in cols]
    core = [[(Lx / 2 - 3.1, Ly / 2 - 2.3), (Lx / 2 + 3.1, Ly / 2 - 2.3),
             (Lx / 2 + 3.1, Ly / 2 + 2.3), (Lx / 2 - 3.1, Ly / 2 + 2.3)]]
    return corners, sec, (target_edge_length = 0.42, refinement_edge_length = 0.15,
                          interior_nodes = cols, interior_patches = patches, holes = core)
end

"""Membrane-only floor plate, 0.25 m mesh, 2n² triangles; retained nodes on a 5 × 5 grid.
`floor_mesh(48)` has 4608 triangles and 25 retained nodes."""
function floor_mesh(n)
    grid = [Node(ustrip.(u"m", [(i - 1) * 0.25u"m", (j - 1) * 0.25u"m", 0.0u"m"]), :free) for i in 1:(n + 1), j in 1:(n + 1)]
    shells = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only = true))
        push!(shells, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only = true))
    end
    step = n ÷ 4
    retained = [grid[i, j] for i in 1:step:(n + 1), j in 1:step:(n + 1)]
    return shells, vec(retained)
end

"""Plate (membrane + bending), two opposite edges fixed, line load across the middle.
`shell_plate(60)` has 7200 triangles."""
function shell_plate(n)
    grid = [Node(ustrip.(u"m", [(i - 1) * 0.25u"m", (j - 1) * 0.25u"m", 0.0u"m"]), (i == 1 || i == n + 1) ? :fixed : :free)
            for i in 1:(n + 1), j in 1:(n + 1)]
    shells = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        push!(shells, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    end
    loads = Asap.AbstractLoad[NodeForce(grid[n ÷ 2, j], ustrip.(u"N", [0.0u"N", 0.0u"N", -1e3u"N"])) for j in 1:(n + 1)]
    return Model(vec(grid), shells, loads)
end

"""One processed, inclined element per release type (inclined so `R` is a full rotation)."""
function release_elements()
    sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
    out = Pair{Symbol, Element}[]
    for rel in (:fixedfixed, :fixedfree, :freefixed, :freefree, :joist)
        n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
        n2 = Node(ustrip.(u"m", [3.0u"m", 4.0u"m", 2.0u"m"]), :free)
        el = Element(n1, n2, sec; release = rel)
        m = Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, ustrip.(u"N", [1.0u"N", 0.0u"N", 0.0u"N"]))])
        process!(m)
        push!(out, rel => el)
    end
    return out
end

# -----------------------------------------------------------------------------
# Suite
# -----------------------------------------------------------------------------

const SUITE = BenchmarkGroup()

let
    # ---- frame (3848 elements) ------------------------------------------------
    fm = frame_grid(12, 12, 8)
    Asap._first_order_state!(fm, "bench")
    F = load_vector(fm)[fm._freeDOFs]
    g = SUITE["frame"] = BenchmarkGroup()
    g["process!"] = @benchmarkable process!($fm)
    # since D14 the first-order state; the key is kept for baseline.json
    g["solve!(reprocess)"] = @benchmarkable (process!($fm); Asap._first_order_state!($fm, "bench"))
    # The operation the deleted `factorize!` timed (A-8 piece 1c): refill an existing
    # factor of the free-DOF stiffness afresh, a full Cholesky with no symbolic reuse
    # (`_refactor!(f, model, nothing, false)`, as `factorize!` did on its slot). The key
    # keeps its name for the baseline.
    ff = factor_stiffness(fm)
    g["factorize!"] = @benchmarkable Asap._refactor!($ff, $fm, nothing, false)
    g["backsub"] = @benchmarkable f._F \ $F setup = (f = factor_stiffness($fm))
    # A-8 piece 3: the recovery map on the model's loads, the start forces of every element
    # and every reaction (24102 rows): build R and C, then D = R·U + C. The factor is
    # built in `setup`, since other entries re-process `fm`.
    rows = RecoveryRow[]
    for t in eachindex(fm.frame_elements), q in (:P, :Vy, :Vz, :T, :Mz, :My)
        push!(rows, RecoveryRow(q, t, 0, 0.0))
    end
    for (i, n) in enumerate(fm.nodes), d in 1:6
        n.dof[d] || push!(rows, RecoveryRow(:reaction, i, d, 0.0))
    end
    rmD = zeros(length(rows), 1)
    g["recovery_map"] = @benchmarkable(recovery_map($fm, f, $rows, [$fm.loads]),
                                       setup = (f = factor_stiffness($fm)))
    g["demands!"] = @benchmarkable(demands!($rmD, m, f, U),
                                   setup = (f = factor_stiffness($fm);
                                            m = recovery_map($fm, f, $rows, [$fm.loads]);
                                            U = solve(f, load_matrix($fm, f, [$fm.loads]))))

    # ---- element kernels --------------------------------------------------------
    k = SUITE["kernels"] = BenchmarkGroup()
    for (rel, el) in release_elements()
        k["global_K!($rel)"] = @benchmarkable Asap.global_K!($el)
    end
    k["R!(Element)"] = @benchmarkable Asap.R!($(last(first(release_elements()))))
    sp_small = shell_plate(4); process!(sp_small)
    k["R!(ShellTri3)"] = @benchmarkable Asap.R!($(sp_small.shell_elements[1]))
    k["global_K!(ShellTri3)"] = @benchmarkable Asap.global_K!($(sp_small.shell_elements[1]))
    k["process!(ShellTri3)"] = @benchmarkable process!($(sp_small.shell_elements[1]))

    # ---- shell (7200 triangles) -------------------------------------------------
    sm = shell_plate(60)
    Asap._first_order_state!(sm, "bench")
    Fs = load_vector(sm)[sm._freeDOFs]
    s = SUITE["shell"] = BenchmarkGroup()
    s["process!"] = @benchmarkable process!($sm)
    sf = factor_stiffness(sm)
    s["factorize!"] = @benchmarkable Asap._refactor!($sf, $sm, nothing, false)   # as frame
    s["backsub"] = @benchmarkable f._F \ $Fs setup = (f = factor_stiffness($sm))
    # A-8 pieces 4–5: shell rows of the recovery map on a floor of nova e6c6 size (the
    # e6c6 story-shell floors have 6423–16162 triangles): every resultant of every
    # shell (57,600 rows) over the per-cell unit basis of 36 cells (6 × 6 cells of
    # 10 × 10 bays), the pattern-loading basis. Build R and C, then D = R·U + C.
    cells = [[sm.shell_elements[2 * ((i - 1) * 60 + (j - 1)) + k] for i in (10ci - 9):10ci
              for j in (10cj - 9):10cj for k in 1:2] for ci in 1:6, cj in 1:6]
    cbasis = cell_unit_basis(sm, vec(cells))
    srows = [RecoveryRow(q, t, 0, 0.0) for t in eachindex(sm.shell_elements)
             for q in (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)]
    sD = zeros(length(srows), length(cbasis))
    s["recovery_map(57600 rows, 36 cells)"] = @benchmarkable(recovery_map($sm, f, $srows, $cbasis),
                                                             setup = (f = factor_stiffness($sm)))
    s["demands!(57600 rows, 36 cells)"] = @benchmarkable(demands!($sD, m, f, U),
                                         setup = (f = factor_stiffness($sm);
                                                  m = recovery_map($sm, f, $srows, $cbasis);
                                                  U = solve(f, load_matrix($sm, f, $cbasis))))

    # ---- floor condensation (4608 triangles, 25 retained nodes) -----------------
    shells, retained = floor_mesh(48)
    fmodel = Model(unique(n for s in shells for n in s.nodes), shells, Asap.AbstractLoad[])
    SUITE["floor"] = BenchmarkGroup()
    SUITE["floor"]["condense_floor"] = @benchmarkable condense_floor($fmodel, $retained)

    # ---- mesh (U-8 floor, about 32,000 ShellTri3) -----------------------------
    corners, msec, mkw = u8_floor_inputs()
    SUITE["mesh"] = BenchmarkGroup()
    SUITE["mesh"]["Shell(U-8 floor)"] = @benchmarkable Shell($corners, $msec; edge_support_type = :pinned, $mkw...)
    # The size field's line targets and region far sizes (0033 D206, B2 Gate A1): the same
    # floor with the columns and two column-line strips as targets, and the left quarter
    # (no core) at a coarser far size.
    strips = [[(0.0, 8.0), (48.0, 8.0)], [(0.0, 24.0), (48.0, 24.0)]]
    sized = [ShellRegion([(0.0, 0.0), (12.0, 0.0), (12.0, 32.0), (0.0, 32.0)]; id = :west, family = :size),
             ShellRegion([(12.0, 0.0), (48.0, 0.0), (48.0, 32.0), (12.0, 32.0)]; id = :east, family = :size,
                         holes = mkw.holes)]
    skw = merge(mkw, (refinement_targets = vcat(mkw.interior_nodes, strips), regions = sized,
                      region_edge_length = [:west => 0.8]))
    SUITE["mesh"]["Shell(U-8 floor, strips + region sizes)"] = @benchmarkable Shell($corners, $msec; edge_support_type = :pinned, $skw...)

    # ---- strip_split, one axis (A-47 3b-1): a 6 × 8 m bay and a concave 10-gon ------
    bsec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
    function cell(xy)
        ns = [Node(ustrip.(u"m", [x * u"m", y * u"m", 3.0u"m"]), :free) for (x, y) in xy]
        return [Element(ns[i], ns[mod1(i + 1, length(ns))], bsec) for i in eachindex(ns)]
    end
    SUITE["tributary"] = BenchmarkGroup()
    for (key, xy) in ("strip_split(6x8)" => [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)],
                      "strip_split(10-gon)" => [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (4.0, 2.5), (6.5, 5.0),
                                                (3.0, 7.0), (2.5, 4.0), (1.0, 6.0), (-1.0, 3.0), (1.5, 2.0)])
        SUITE["tributary"][key] = @benchmarkable strip_split($xy, $(cell(xy)), $([(1.0, 0.0)]),
                                                             $(fill(:continuous, length(xy))), 4.0e3)
    end
    # ---- strip_split, two axes (A-47 3b-3): the 6 × 8 m bay (constant shares) and an L
    # with axes at 25° (curved profiles, ~80–210 nodes per beam) -------------------------
    for (key, xy, θ) in (("strip_split(6x8, two axes)", [(0.0, 0.0), (6.0, 0.0), (6.0, 8.0), (0.0, 8.0)], 0.0),
                         ("strip_split(L, two axes)", [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0),
                                                       (4.0, 10.0), (0.0, 10.0)], 25.0))
        SUITE["tributary"][key] = @benchmarkable strip_split($xy, $(cell(xy)),
            $([(cosd(θ), sind(θ)), (-sind(θ), cosd(θ))]),
            $([isodd(i) ? :continuous : :discontinuous for i in eachindex(xy)]), 4.0e3)
    end
    # ---- strip_split with free edges (A-47 3b-4): the L at 25° with its arm's top free
    # and two unbeamed holes (cantilevers, a strip with no support taking nothing) --------
    let xy = [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
        types = [:discontinuous, :continuous, :discontinuous, :continuous, :free, :continuous],
        beams = Union{Nothing, Asap.FrameElement}[t === :free ? nothing : b for (b, t) in zip(cell(xy), types)],
        holes = [[(1.0, 1.0), (2.5, 1.0), (2.5, 2.0), (1.0, 2.0)], [(1.0, 6.0), (3.0, 5.5), (2.0, 8.0)]],
        ax = [(cosd(25.0), sind(25.0)), (-sind(25.0), cosd(25.0))]
        SUITE["tributary"]["strip_split(L, free edge, two holes, two axes)"] =
            @benchmarkable strip_split($xy, $beams, $ax, $types, 4.0e3; holes = $holes)
    end
    # ---- one U-8 floor (20 × 20 bays of 4 m × 5 m, as `frame_grid`): every cell split
    # two ways as the engine does, perimeter edges :discontinuous, the rest :continuous;
    # and its geometry tangent for a seed that stretches the floor along x ---------------
    let nb = 20
        gn = [Node(ustrip.(u"m", [4.0i * u"m", 5.0j * u"m", 3.0u"m"]), :free) for i in 0:nb, j in 0:nb]
        hb = [Element(gn[i, j], gn[i + 1, j], bsec) for i in 1:nb, j in 1:(nb + 1)]
        vb = [Element(gn[i, j], gn[i, j + 1], bsec) for i in 1:(nb + 1), j in 1:nb]
        xy(n) = (n.position[1], n.position[2])
        ax = [(1.0, 0.0), (0.0, 1.0)]
        cells = [([xy(gn[i, j]), xy(gn[i + 1, j]), xy(gn[i + 1, j + 1]), xy(gn[i, j + 1])],
                  [hb[i, j], vb[i + 1, j], hb[i, j + 1], vb[i, j]],
                  [j == 1 ? :discontinuous : :continuous, i == nb ? :discontinuous : :continuous,
                   j == nb ? :discontinuous : :continuous, i == 1 ? :discontinuous : :continuous],
                  [gn[i, j], gn[i + 1, j], gn[i + 1, j + 1], gn[i, j + 1]]) for i in 1:nb, j in 1:nb]
        floor_split(cells) = [strip_split(o, b, ax, t, 4.0e3) for (o, b, t, _) in cells]
        dx(n) = n.position[1] / (4.0nb)                     # d(x)/dp of a node: the stretch
        function floor_tangent(cells, splits)
            for ((o, b, t, ns), sp) in zip(cells, splits)
                strip_split_tangent(sp, o, [(dx(n), 0.0) for n in ns], b, ax, t;
                                    nodes = [n => (dx(n), 0.0, 0.0) for n in ns])
            end
        end
        SUITE["tributary"]["strip_split(20x20 floor, two axes)"] = @benchmarkable $floor_split($cells)
        SUITE["tributary"]["strip_split_tangent(20x20 floor)"] =
            @benchmarkable $floor_tangent($cells, splits) setup = (splits = $floor_split($cells))
    end

    # ---- implicit derivatives on the solved frame --------------------------------
    rng = Xoshiro(RNG_SEED)
    els = fm.frame_elements
    stories = [els[(j - 1) * 481 + 1:j * 481] for j in 1:8]          # 481 elements per storey
    tseeds = ParameterSeed[ParameterSeed(frames = [e => (; E = 1.0) for e in st]) for st in stories]
    roof = [n for n in fm.nodes if n.position[3] ≈ 28.0]
    push!(tseeds, ParameterSeed(nodes = [n => (1.0, 0.0, 0.0) for n in roof]))   # m
    push!(tseeds, ParameterSeed(frames = [e => (; Iz = 1.0, Iy = 1.0) for e in els[1:100]]))
    @assert length(tseeds) == 10
    pick = randperm(rng, length(els))[1:1000]
    aseeds = ParameterSeed[ParameterSeed(frames = [els[i] => (; A = 1.0)]) for i in pick]
    dJdu = randn(rng, fm.nDOFs)
    d = SUITE["derivatives"] = BenchmarkGroup()
    d["displacement_tangent(10)"] =
        @benchmarkable displacement_tangent($fm, f, u, $tseeds) setup = (process!($fm); Asap._first_order_state!($fm, "bench");
                                                                     f = factor_stiffness($fm); u = $fm.u)
    d["displacement_adjoint(1000)"] =
        @benchmarkable displacement_adjoint($fm, f, u, $dJdu, $aseeds) setup = (process!($fm); Asap._first_order_state!($fm, "bench");
                                                                            f = factor_stiffness($fm); u = $fm.u)

    # ---- low-rank member changes on the solved frame (proposal 0039) -------------
    lr = SUITE["lowrank"] = BenchmarkGroup()
    lr["changed_solve(1 removal)"] =
        @benchmarkable changed_solve($fm, f, ch, $fm.loads) setup = (process!($fm); Asap._first_order_state!($fm, "bench");
            f = factor_stiffness($fm); ch = [ElementChange($fm.frame_elements[2], :removed)])
    lr["change_ranking(3848 removals)"] =
        @benchmarkable change_ranking($fm, f, u, $dJdu, ch) setup = (process!($fm); Asap._first_order_state!($fm, "bench");
            f = factor_stiffness($fm); u = $fm.u; ch = [ElementChange(e, :removed) for e in $fm.frame_elements])

    # ---- modal: first 10 modes of a 5×5×4 frame (864 free DOFs) ----------------------
    mm = frame_grid(5, 5, 4); process!(mm)
    SUITE["modal"] = BenchmarkGroup()
    SUITE["modal"]["modal_analysis(10)"] = @benchmarkable modal_analysis($mm; n_modes = 10)

    # ---- P-Δ on a small frame (3×3×4, 64 elements per storey) ---------------------
    SUITE["nonlinear"] = BenchmarkGroup()
    SUITE["nonlinear"]["solve_pdelta!"] = @benchmarkable(solve_pdelta!(pm),
        setup = (pm = frame_grid(3, 3, 4; lateral = 5e3u"N", gravity = -2e5u"N"); process!(pm)),
        evals = 1)

    # ---- A-14: eigenvalue and P-Δ derivatives (5 seeds: column-and-beam Iy per storey,
    # and the roof nodes in x) ----------------------------------------------------------
    function storey_seeds(m, nz)
        els = m.frame_elements; per = length(els) ÷ nz
        s = ParameterSeed[ParameterSeed(frames = [e => (; Iy = 1.0) for e in els[(k - 1) * per + 1:k * per]])
                          for k in 1:nz]
        H = maximum(n.position[3] for n in m.nodes)
        push!(s, ParameterSeed(nodes = [n => (1.0, 0.0, 0.0) for n in m.nodes if n.position[3] ≈ H]))
        return s
    end
    mr = modal_analysis(mm; n_modes = 10)                 # modes 1-3 simple (gaps ≥ 9 %)
    SUITE["modal"]["modal_tangent(1:3, 5)"] = @benchmarkable modal_tangent($mm, $mr, 1:3, $(storey_seeds(mm, 4)))
    bm = frame_grid(3, 3, 4; lateral = 5e3u"N", gravity = -2e5u"N"); process!(bm)
    br = solve_buckling!(bm; n = 6)                       # λ₁ = 7.86, λ₂ = 10.43
    bf = factor_stiffness(bm)
    SUITE["nonlinear"]["buckling_tangent(1, 5)"] = @benchmarkable buckling_tangent($bm, $bf, $br, [1],
                                                                                 $(storey_seeds(bm, 4)))
    qm = frame_grid(3, 3, 4; lateral = 5e3u"N", gravity = -2e5u"N"); process!(qm)
    solve_pdelta!(qm; tol = 1e-10, max_iter = 100)
    SUITE["nonlinear"]["pdelta_tangent(5)"] = @benchmarkable pdelta_tangent($qm, $(qm.u), $(storey_seeds(qm, 4)))

    # ---- 0066 T12: the certified sparse eigen solve at 10k and 50k DOFs ----------------
    # frame_grid(12, 12, 8): 8112 free DOFs; frame_grid(24, 24, 14): 52 500; shell_plate(90):
    # 48 594. The exact frame solve at 52 500 DOFs (about 40 s) is in scaling.jl, not here.
    e = SUITE["eigen"] = BenchmarkGroup()
    em = frame_grid(12, 12, 8); process!(em)
    e["modal_analysis(10, 8k)"] = @benchmarkable modal_analysis($em; n_modes = 10)
    eb = frame_grid(12, 12, 8; lateral = 5e3u"N", gravity = -2e5u"N"); process!(eb)
    e["solve_buckling!(6, 8k)"] = @benchmarkable solve_buckling!($eb; n = 6)
    e["critical_load_factor(8k)"] = @benchmarkable critical_load_factor($eb)
    el = frame_grid(24, 24, 14); process!(el)
    e["modal_analysis(10, 52k)"] = @benchmarkable modal_analysis($el; n_modes = 10)
    ep = shell_plate(90); process!(ep)
    e["solve_buckling!(σ, 6, 49k)"] = @benchmarkable solve_buckling!($ep, [-1e5, -4e4, 0.0]; n = 6)
end

"""Tune and run `SUITE`; return `name => (; median_ns, min_ns, allocs, memory_bytes, samples)`
with `name` the path joined by `/`."""
function run_suite(; seconds = 3.0, verbose = false)
    out = Dict{String, NamedTuple}()
    for (path, b) in BenchmarkTools.leaves(SUITE)
        b.params.seconds = seconds
        tune!(b)
        t = run(b)
        m = median(t)
        name = join(path, "/")
        out[name] = (; median_ns = time(m), min_ns = time(minimum(t)), allocs = allocs(m), memory_bytes = memory(m),
                     samples = length(t.times))
        verbose && println(rpad(name, 42), BenchmarkTools.prettytime(time(m)),
                           "  allocs=", allocs(m), "  mem=", BenchmarkTools.prettymemory(memory(m)))
    end
    return out
end
