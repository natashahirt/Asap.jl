using Asap, Test, LinearAlgebra

# G-1 (proposal 0037 D217; user decision 15 Dec 2026): `:cut` rows of the recovery map,
# the force and moment the cut nodes exert on the named side's shell elements,
# Σ_e Σ_{n ∈ cut} (K_e u_e − f_e)_n. Plain SI: m, N, Pa.
#
# Oracles (statics; no FE reference):
#   C1 cantilever strip, clamped at x = 0, uniform pressure q: the right side is
#      statically determinate, so the cut carries exactly the side's load:
#      force along ẑ +qW(L−a), moment about t = ŷ through O −qW(L−a)²/2, about ν = x̂
#      through O = (a, 0, 0) +q(L−a)W²/2 (ẑ = +Z, ν = t × ẑ = x̂). Left + right = 0
#      (Newton's third law at the cut nodes, which carry no node load).
#   C2 free body on an indeterminate plate (fixed on x = 0 and y = 0), both sides, every
#      column of the per-cell unit basis (G-5): row = −(Σ loads on the side's elements +
#      Σ reactions at the side's off-cut nodes), force and moment about O.
#   C3 refusals.
#   C4 parts (A-202, A-265): a cut split into three bands; each part's row against the sum
#      Σ_{e ∈ p} Σ_{n ∈ cut ∩ e} w·(K_e u_e − f_e)_n written out here from `el.K`, u and
#      p·area/3, and Σ_p row_p = the whole row.
#   C5 part refusals (constructor and rows).
# Tolerance: 1e-9 of the largest term (0037 §4: every `:cut` read closes statics to 1e-9).

const _CR_TOL = 1e-9

"""A plate on the grid `xs × ys` (z = 0, wound counter-clockwise from +Z), nodes fixed
where `fixed(x, y)`; returns the processed model, the shells and the grid."""
function _cr_plate(xs, ys, fixed)
    grid = [Node([x, y, 0.0], fixed(x, y) ? :fixed : :free) for x in xs, y in ys]
    sh = ShellTri3[]
    for i in 1:length(xs) - 1, j in 1:length(ys) - 1
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
        push!(sh, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)))
    end
    m = Model(vec(grid), sh, AbstractLoad[])
    process!(m)
    return m, sh
end

_cr_centroid(s) = sum(collect(n.position) for n in s.nodes) ./ 3
_cr_index(m, nd) = findfirst(x -> x === nd, m.nodes)

"""The cut at x = a: cut nodes and the side's elements (`:left` or `:right` by centroid)."""
function _cr_cut(m, sh, a, side)
    nodes = [i for (i, n) in enumerate(m.nodes) if abs(n.position[1] - a) < 1e-12]
    els = [e for (e, s) in enumerate(m.shell_elements)
           if (side === :left) == (_cr_centroid(s)[1] < a)]
    return ShellCut(nodes, els, (a, 0.0, 0.0), (0.0, 1.0, 0.0))
end

_cr_rows(c) = [RecoveryRow(:cut, c, k, 0.0) for k in 1:3]

function _cr_demands(m, rows, basis; cuts)
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, basis))
    rm = recovery_map(m, f, rows, basis; cuts)
    return demands!(zeros(length(rows), length(basis)), rm, f, U), f, U
end

@testset "G-1 :cut rows" begin
    @testset "C1 cantilever strip: closed form, left + right = 0" begin
        L, W, a, q = 8.0, 4.0, 3.0, 5000.0
        m, sh = _cr_plate(0.0:1.0:L, 0.0:1.0:W, (x, y) -> x == 0.0)
        cuts = [_cr_cut(m, sh, a, :right), _cr_cut(m, sh, a, :left)]
        D, _ = _cr_demands(m, vcat(_cr_rows(1), _cr_rows(2)), [[AreaLoad(sh, q)]]; cuts)
        expect = [q * W * (L - a), -q * W * (L - a)^2 / 2, q * (L - a) * W^2 / 2]
        @test maximum(abs, D[1:3, 1] .- expect) <= _CR_TOL * maximum(abs, expect)
        @test maximum(abs, D[1:3, 1] .+ D[4:6, 1]) <= _CR_TOL * maximum(abs, expect)
    end

    @testset "C2 free body on an indeterminate plate, per-cell basis (G-5)" begin
        xs = [0.0, 0.7, 2.0, 3.1, 4.4, 5.2]; ys = [0.0, 0.9, 1.5, 2.6, 3.4, 5.0]
        m, sh = _cr_plate(xs, ys, (x, y) -> x == 0.0 || y == 0.0)
        a = 2.0
        cuts = [_cr_cut(m, sh, a, :right), _cr_cut(m, sh, a, :left)]
        cells = [filter(s -> _cr_centroid(s)[2] < 2.6, sh), filter(s -> _cr_centroid(s)[2] > 2.6, sh)]
        basis = cell_unit_basis(m, cells)
        push!(basis, AbstractLoad[AreaLoad(sh, 3.0e3)])          # a full-floor column too
        restrained = [(i, k) for (i, n) in enumerate(m.nodes) for k in 1:6 if !n.dof[k]]
        rrows = [RecoveryRow(:reaction, i, k, 0.0) for (i, k) in restrained]
        rows = vcat(_cr_rows(1), _cr_rows(2), rrows)
        D, _ = _cr_demands(m, rows, basis; cuts)
        for (c, cut) in enumerate(cuts), j in eachindex(basis)
            # Loads on the side's elements, at their nodes (p·area/3 each, direction −Z).
            iscut = falses(length(m.nodes)); iscut[cut.nodes] .= true
            F = zeros(3); M = zeros(3); O = collect(cut.origin)
            for load in basis[j], s in load.shells
                findfirst(x -> x === s, m.shell_elements) in cut.elements || continue
                for nd in s.nodes
                    f = load.pressure * s.area / 3 .* collect(load.direction)
                    F .+= f; M .+= cross(collect(nd.position) .- O, f)
                end
            end
            # Reactions at the side's off-cut nodes.
            onside = falses(length(m.nodes))
            for e in cut.elements, nd in m.shell_elements[e].nodes
                onside[_cr_index(m, nd)] = true
            end
            for (r, (i, k)) in enumerate(restrained)
                (onside[i] && !iscut[i]) || continue
                v = D[6 + r, j]
                if k <= 3
                    e = zeros(3); e[k] = v
                    F .+= e; M .+= cross(collect(m.nodes[i].position) .- O, e)
                else
                    M[k - 3] += v
                end
            end
            ẑ = [0.0, 0.0, 1.0]; t = [0.0, 1.0, 0.0]; ν = cross(t, ẑ)
            expect = -[dot(F, ẑ), dot(M, t), dot(M, ν)]
            got = D[3(c - 1) .+ (1:3), j]
            scale = max(maximum(abs, expect), maximum(abs, F) * 5.2)
            @test maximum(abs, got .- expect) <= _CR_TOL * scale
            @test abs(got[1]) > 1e-3 * scale                     # not trivially zero
        end
        # Linearity across the basis (G-5): Σ cell columns = the full floor at 1 Pa.
        @test maximum(abs, (D[1:6, 1] .+ D[1:6, 2]) .* 3.0e3 .- D[1:6, 3]) <=
              _CR_TOL * maximum(abs, D[1:6, 3])
    end

    @testset "C3 refusals and exclude_shells" begin
        m, sh = _cr_plate(0.0:1.0:4.0, 0.0:1.0:2.0, (x, y) -> x == 0.0)
        cut = _cr_cut(m, sh, 2.0, :right)
        f = factor_stiffness(m)
        basis = [AbstractLoad[AreaLoad(sh, 1.0)]]
        msg(rows, cuts) = try recovery_map(m, f, rows, basis; cuts); "" catch e
            e isa ArgumentError ? e.msg : rethrow() end
        @test occursin("cut index", msg([RecoveryRow(:cut, 2, 1, 0.0)], [cut]))
        @test occursin("k must be 1", msg([RecoveryRow(:cut, 1, 4, 0.0)], [cut]))
        @test occursin("ξ must be 0.0", msg([RecoveryRow(:cut, 1, 1, 0.5)], [cut]))
        r1 = [RecoveryRow(:cut, 1, 1, 0.0)]
        @test occursin("repeated", msg(r1, [ShellCut(vcat(cut.nodes, cut.nodes[1]), cut.elements, cut.origin, cut.axis)]))
        @test occursin("not in the side's plane", msg(r1, [ShellCut(cut.nodes, cut.elements, cut.origin, (0.0, 1.0, 1.0))]))
        # Drop one side triangle: its off-cut nodes are then shared with a non-side element.
        k = findfirst(e -> !any(nd -> abs(nd.position[1] - 2.0) < 1e-12, m.shell_elements[e].nodes), cut.elements)
        @test occursin("does not separate", msg(r1, [ShellCut(cut.nodes, deleteat!(copy(cut.elements), k), cut.origin, cut.axis)]))
        @test_throws ArgumentError ShellCut(cut.nodes, cut.elements, cut.origin, (0.0, 0.0, 0.0))
        # A factor without the shell stiffness: shells carry nothing, so cut rows are 0.
        fx = factor_stiffness(m; exclude_shells = true)
        rm = recovery_map(m, fx, r1, basis; cuts = [cut])
        @test iszero(rm._R) && iszero(rm.C)
    end
    @testset "C4 parts: each band against its element sum, bands sum to the whole" begin
        xs = [0.0, 0.7, 2.0, 3.1, 4.4, 5.2]; ys = [0.0, 0.9, 1.5, 2.6, 3.4, 5.0]
        m, sh = _cr_plate(xs, ys, (x, y) -> x == 0.0 || y == 0.0)
        a = 2.0
        cells = [filter(s -> _cr_centroid(s)[2] < 2.6, sh), filter(s -> _cr_centroid(s)[2] > 2.6, sh)]
        basis = cell_unit_basis(m, cells)
        push!(basis, AbstractLoad[AreaLoad(sh, 3.0e3)])
        for side in (:right, :left)
            c0 = _cr_cut(m, sh, a, side)
            band(e) = (y = _cr_centroid(m.shell_elements[e])[2]; y < 1.5 ? 1 : y < 3.4 ? 2 : 3)
            cut = ShellCut(c0.nodes, c0.elements, c0.origin, c0.axis; part = band.(c0.elements))
            rows = [RecoveryRow(:cut, 1, k, 0.0, p) for p in 0:3 for k in 1:3]
            D, f, U = _cr_demands(m, rows, basis; cuts = [cut])
            X = full_displacements(f, U)
            # Σ_p row_p = row_0 (round-off), each column at its own scale (unit cells and 3 kPa).
            for j in eachindex(basis)
                @test maximum(abs, D[4:6, j] .+ D[7:9, j] .+ D[10:12, j] .- D[1:3, j]) <= _CR_TOL * maximum(abs, D[:, j])
            end
            # Each part against its element sum, built here.
            iscut = falses(length(m.nodes)); iscut[cut.nodes] .= true
            O = collect(cut.origin); ẑ = [0.0, 0.0, 1.0]; t = [0.0, 1.0, 0.0]; ν = cross(t, ẑ)
            for p in 1:3, j in eachindex(basis)
                scale = maximum(abs, D[:, j])
                F = zeros(3); M = zeros(3)
                for (i, e) in enumerate(cut.elements)
                    cut.part[i] == p || continue
                    s = m.shell_elements[e]
                    Ku = s.K * X[s.globalID, j]
                    for (q, nd) in enumerate(s.nodes)
                        iscut[nd.nodeID] || continue
                        fe = zeros(3)
                        for load in basis[j]
                            load isa AreaLoad && any(x -> x === s, load.shells) &&
                                (fe .+= load.pressure * s.area / 3 .* collect(load.direction))
                        end
                        fn = Ku[6q - 5:6q - 3] .- fe
                        F .+= fn; M .+= cross(collect(nd.position) .- O, fn) .+ Ku[6q - 2:6q]
                    end
                end
                expect = [dot(F, ẑ), dot(M, t), dot(M, ν)]
                @test maximum(abs, D[3p .+ (1:3), j] .- expect) <= _CR_TOL * scale
                @test maximum(abs, D[3p .+ (1:3), j]) > 1e-3 * scale       # every band carries some
            end
            # part = 0 is today's row, bit for bit.
            D0, _ = _cr_demands(m, _cr_rows(1), basis; cuts = [c0])
            @test D[1:3, :] == D0
        end
    end

    @testset "C5 part refusals" begin
        m, sh = _cr_plate(0.0:1.0:4.0, 0.0:1.0:2.0, (x, y) -> x == 0.0)
        c0 = _cr_cut(m, sh, 2.0, :right)
        n = length(c0.elements)
        @test_throws DimensionMismatch ShellCut(c0.nodes, c0.elements, c0.origin, c0.axis; part = ones(Int, n - 1))
        @test_throws ArgumentError ShellCut(c0.nodes, c0.elements, c0.origin, c0.axis; part = fill(2, n))     # gap: no part 1
        @test_throws ArgumentError ShellCut(c0.nodes, c0.elements, c0.origin, c0.axis; part = vcat(0, ones(Int, n - 1)))
        @test_throws "at most 255" ShellCut(collect(1:2), collect(1:256), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0); part = collect(1:256))
        cut = ShellCut(c0.nodes, c0.elements, c0.origin, c0.axis; part = [isodd(i) ? 1 : 2 for i in 1:n])
        f = factor_stiffness(m)
        basis = [AbstractLoad[AreaLoad(sh, 1.0)]]
        msg(rows, cuts) = try recovery_map(m, f, rows, basis; cuts); "" catch e
            e isa ArgumentError ? e.msg : rethrow() end
        @test occursin("part outside 0:2", msg([RecoveryRow(:cut, 1, 1, 0.0, 3)], [cut]))
        @test occursin("part outside 0:2", msg([RecoveryRow(:cut, 1, 1, 0.0, -1)], [cut]))
        @test occursin("not split", msg([RecoveryRow(:cut, 1, 1, 0.0, 1)], [c0]))
        @test occursin("part must be 0", msg([RecoveryRow(:u, 2, 3, 0.0, 1)], [cut]))
        @test !occursin("part", msg([RecoveryRow(:cut, 2, 1, 0.0)], [cut]))            # a whole-cut row's message names no part
        @test msg([RecoveryRow(:cut, 1, k, 0.0, p) for k in 1:3 for p in 0:2], [cut]) == ""
    end
end
