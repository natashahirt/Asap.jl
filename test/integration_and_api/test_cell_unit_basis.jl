using Asap, Test

# Register A-17: the per-cell unit live-load basis `cell_unit_basis` through the A-8
# multi-case solve (docs/solve_plan.md §7). Plain SI throughout: m, N, Pa.
#
# Fixture: a ShellTri3 plate meshed to conform to an unequal, asymmetric 2 × 3 cell grid
# (cell widths 2.0, 3.2 m in x; 1.5, 1.0, 2.5 m in y; all six cell areas distinct, so a
# swapped column changes a reaction sum), fixed on the edges x = 0 and y = 0. Cells are
# identified caller-side, as the mesher would: a triangle belongs to the cell holding its
# centroid. Oracles:
#   T1 Σ over cell columns = the full-floor AreaLoad(all shells, 1 Pa) solve;
#   T2 each column = a separate single-column solve, on the same and on a fresh factor;
#   T3 Σ vertical reactions of column c = area of cell c × 1 Pa (equilibrium);
#   T4 refusals.
# Tolerance (T1–T3): the snapshot primary rule, max|Δ| ≤ 1e-12·max|x| (Q1: multi-RHS and
# single-RHS back-substitution agree to rounding, not bitwise).

const _CB_X = [0.0, 2.0, 5.2]           # cell edges (m)
const _CB_Y = [0.0, 1.5, 2.5, 5.0]
const _CB_TOL = 1e-12
const _CB_MEASURED = Pair{String, Float64}[]

"""Node coordinates along one axis: each cell span split in two (cell edges are mesh lines)."""
_cb_axis(e) = sort(unique(vcat(e, [(e[i] + e[i + 1]) / 2 for i in 1:length(e) - 1])))

"""The plate (a shell-only Model, or a Model with frame beams along the free edge x = 5.2 when
`beams`), its shells, and the cells (vector of shell vectors, in cell order (i, j) with
i fastest)."""
function _cb_plate(; beams::Bool = false)
    xs, ys = _cb_axis(_CB_X), _cb_axis(_CB_Y)
    grid = [Node([x, y, 0.0], (x == 0.0 || y == 0.0) ? :fixed : :free) for x in xs, y in ys]
    sh = ShellTri3[]
    for i in 1:length(xs) - 1, j in 1:length(ys) - 1
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        push!(sh, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    end
    nodes = vec(grid)
    if beams
        sec = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)   # m², Pa, Pa, m⁴, m⁴, m⁴
        fr = Element[Element(grid[end, j], grid[end, j + 1], sec) for j in 1:length(ys) - 1]
        m = Model(nodes, fr, sh, AbstractLoad[])
    else
        m = Model(nodes, sh, AbstractLoad[])
    end
    process!(m)
    cells = Vector{ShellTri3}[]
    for j in 1:length(_CB_Y) - 1, i in 1:length(_CB_X) - 1
        inside(s) = (c = sum(collect(n.position) for n in s.nodes) ./ 3;
                     _CB_X[i] < c[1] < _CB_X[i + 1] && _CB_Y[j] < c[2] < _CB_Y[j + 1])
        push!(cells, filter(inside, sh))
    end
    return m, sh, cells
end

_cb_areas() = [(_CB_X[i + 1] - _CB_X[i]) * (_CB_Y[j + 1] - _CB_Y[j])
               for j in 1:length(_CB_Y) - 1 for i in 1:length(_CB_X) - 1]

_cb_rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

"""Vertical reaction rows (k = 3) on every restrained node."""
_cb_zrows(m) = [RecoveryRow(:reaction, i, 3, 0.0) for (i, n) in enumerate(m.nodes) if !n.dof[3]]

function _cb_check(label; beams = false)
    m, sh, cells = _cb_plate(; beams)
    @test length(cells) == 6 && sum(length, cells) == length(sh)     # fixture: a partition
    f = factor_stiffness(m)
    basis = cell_unit_basis(m, cells)
    @test length(basis) == 6
    F = load_matrix(m, f, basis)
    U = solve(f, F)

    @testset "T1 Σ cells = full floor" begin
        Ufull = solve(f, load_matrix(m, f, [[AreaLoad(sh, 1.0)]]))
        e = _cb_rel(vec(sum(U; dims = 2)), vec(Ufull))
        push!(_CB_MEASURED, "$label T1 rel" => e)
        @test e <= _CB_TOL
    end

    @testset "T2 column = single-column solve" begin
        f2 = factor_stiffness(m)                            # a fresh factor
        e2 = 0.0
        for c in eachindex(cells)
            Fc = load_matrix(m, f, [[AreaLoad(cells[c], 1.0)]])
            @test Fc == F[:, c:c]                           # same kernels, same order: bitwise
            e2 = max(e2, _cb_rel(U[:, c], vec(solve(f, Fc))),
                         _cb_rel(U[:, c], vec(solve(f2, load_matrix(m, f2, [[AreaLoad(cells[c], 1.0)]])))))
        end
        push!(_CB_MEASURED, "$label T2 rel" => e2)
        @test e2 <= _CB_TOL
    end

    @testset "T3 Σ vertical reactions = cell area × 1 Pa" begin
        rows = _cb_zrows(m)
        rm = recovery_map(m, f, rows, basis)
        D = demands!(zeros(length(rows), length(basis)), rm, f, U)
        A = _cb_areas()
        e3 = maximum(abs(sum(D[:, c]) - A[c] * 1.0) / A[c] for c in eachindex(A))
        push!(_CB_MEASURED, "$label T3 rel" => e3)
        @test e3 <= _CB_TOL
    end
    return m, sh, cells
end

@testset "A-17 cell_unit_basis" begin
    @testset "shell-only Model" begin
        _cb_check("shell-only Model")
    end
    @testset "Model with frame beams" begin
        _cb_check("Model+beams"; beams = true)
    end

    @testset "T4 refusals" begin
        for beams in (false, true)
            m, sh, cells = _cb_plate(; beams)
            msg(c) = try cell_unit_basis(m, c); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
            # empty cell
            @test occursin("cell 2 has no shells", msg([cells[1], ShellTri3[], cells[3]]))
            # a shell in two cells
            @test occursin("also in cell 1", msg([cells[1], vcat(cells[2], cells[1][1:1])]))
            # a shell twice in one cell
            @test occursin("listed twice in cell 2", msg([cells[1], vcat(cells[2], cells[2][end:end])]))
            # a shell not of the model (an equal plate's shell)
            _, _, cells2 = _cb_plate(; beams)
            @test occursin("not a shell element of this model", msg([cells[1], cells2[2]]))
            @test occursin("basis column 2", msg([cells[1], cells2[2]]))
            # the valid partition passes
            @test msg(cells) == ""
        end
    end

    for (k, v) in _CB_MEASURED
        println("  A-17 measured: ", k, " = ", v)
    end
end
