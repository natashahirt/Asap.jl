#=
Proposal 0096 piece 0: the storey P-Δ of D475 on rigid diaphragms (D471)
========================================================================

`diaphragm_links(model, master, nodes)` ties each floor node to its master in u_x, u_y, θ_z;
`chord_geometric_stiffness(model, elements, N)` is the columns' chord K_G at given axial forces,
reduced through the links onto the masters, for `solve_condensed` and the uncondensed solve.

- T1: one storey, a rigid diaphragm on three leaning (pinned-pinned) columns, the master on
  springs kx, ky, kθ (the columns carry axial force only). The master system is written here from statics: a slave at offset
  (x, y) from the master moves (u − θy, v + θx), so a column of axial force N and height h
  adds (N/h)·a aᵀ with a = (1, 0, −y) in x and (0, 1, x) in y (Wilson & Habibullah 1987,
  Eq. 7 and 11 with the exact Σ P r² form). Equal N on a layout symmetric about the master:
  u = u₀/(1 − θ) per direction and φ = φ₀/(1 − θ_t) in torsion; unequal (eccentric) N: the
  3×3 system with its coupling terms. rtol 1e-12 (exact, a 3×3 dense solve in Float64).
- T1b: the chord form whatever the column's own release (fixed-fixed columns give the
  same K_G as pinned-pinned ones), exactly.
- T2: on a two-storey frame, `solve_condensed` with the chord K_G equals the uncondensed
  solve with the same K_G, rtol 1e-10; K_G lies on the master DOFs only.
- T3: `diaphragm_links` equals the Lagrange oracle, the constraints u_B − u_A − θ_A × r = 0
  (x, y components) and θ_B,z − θ_A,z = 0 written here, on the unlinked stiffness; rtol 1e-9
  (two exact formulations in Float64, as test_floor_links.jl).
- Recovery (piece 0 item 3): member rows of a `recovery_map` on the first-order factor,
  applied to `solve_condensed`'s second-order displacements, are the element's first-order
  end forces k_e u_e (written here from `element.K` and `element.R`), rtol 1e-10.

Mutants (0096 §6): M1, the columns' N from the storey total (T1 eccentric); M3, θx and θy
tied too (T3). Plain SI: m, N, Pa.
=#

using Test, Asap, LinearAlgebra, SparseArrays
using Asap: build_condensation, demand_adjoint, demand_tangent, geometric_stiffness, solve_condensed   # internal (0067: not exported)

const _DP_SEC = Section(; A = 1.0e-2, E = 200e9, G = 80e9, Iz = 8.0e-5, Iy = 4.0e-5, J = 1.0e-8, ρ = 0.0)
const _DP_FREE = [true, true, true, false, false, true]    # a leaning column's top: u, θ_z
const _DP_MASTER = [true, true, false, false, false, true] # a diaphragm master: u_x, u_y, θ_z

"""T1's storey: three columns at radius `R` about the master, height `h`, release `rel`;
the master on springs kx, ky, kθ."""
function _dp_storey(; rel = :freefree, h = 3.0, R = 4.0, kx = 1.0e6, ky = 1.5e6, kθ = 1.0e7)
    xy = [(R, 0.0), (-R / 2, R * sqrt(3) / 2), (-R / 2, -R * sqrt(3) / 2)]
    bases = [Node([x, y, 0.0], :fixed) for (x, y) in xy]
    tops = [Node([x, y, h], rel === :freefree ? _DP_FREE : :free) for (x, y) in xy]
    master = Node([0.0, 0.0, h], _DP_MASTER)
    cols = [Element(bases[i], tops[i], _DP_SEC; release = rel) for i in 1:3]
    m = Model(vcat(bases, tops, [master]), cols, AbstractLoad[])
    add_springs!(m, [Spring(master; kx, ky, krz = kθ)])
    process!(m)
    append!(m.links, diaphragm_links(m, master, tops))
    update!(m; values_only = true)
    return (; m, master, tops, cols, xy, h, kx, ky, kθ)
end

"""The master's DOFs (u_x, u_y, θ_z)."""
_dp_mdofs(master) = [master.globalID[1], master.globalID[2], master.globalID[6]]

"""T1's statics: the master stiffness S_M and K_G,M written from the kinematics (header)."""
function _dp_statics(s, N)
    SM = Diagonal([s.kx, s.ky, s.kθ])   # :freefree columns carry axial force only (J = 0 too, K.jl)
    KG = zeros(3, 3)
    for ((x, y), Ni) in zip(s.xy, N)
        ax = [1.0, 0.0, -y]; ay = [0.0, 1.0, x]
        KG .+= (Ni / s.h) .* (ax * ax' .+ ay * ay')
    end
    return Matrix(SM), KG
end

"""The cases: H in x, H in y, a torque T, all on the master."""
_dp_cases(master; H = 1.0e4, T = 2.0e4) =
    [AbstractLoad[NodeForce(master, [H, 0.0, 0.0])], AbstractLoad[NodeForce(master, [0.0, H, 0.0])],
     AbstractLoad[NodeMoment(master, [0.0, 0.0, T])]]

@testset "0096 piece 0: storey P-Δ on rigid diaphragms" begin

    @testset "T1: 1/(1−θ) per direction and in torsion; eccentric gravity" begin
        s = _dp_storey()
        md = _dp_mdofs(s.master)
        cases = _dp_cases(s.master)
        cond = build_condensation(s.m, md)
        F = [[1.0e4, 0.0, 0.0], [0.0, 1.0e4, 0.0], [0.0, 0.0, 2.0e4]]

        # Equal N, layout symmetric about the master: K_G,M is diagonal.
        N = fill(-2.0e5, 3)
        Kg = chord_geometric_stiffness(s.m, s.cols, N)
        SM, KGM = _dp_statics(s, N)
        @test norm(KGM - Diagonal(diag(KGM))) <= 1e-12 * norm(KGM)
        θ = [-KGM[i, i] / SM[i, i] for i in 1:3]
        @test all(0.1 .< θ .< 0.5)                      # the amplification is not small
        for (u, g) in ((solve_condensed(cond, s.m, cases; geometric_stiffness = Kg), :condensed),
                       (case_displacements(s.m, cases; geometric_stiffness = Kg), :uncondensed))
            for i in 1:3
                u0 = F[i][i] / SM[i, i]
                @test isapprox(u[i][md[i]], u0 / (1 - θ[i]); rtol = 1e-12)
            end
        end

        # Eccentric gravity (unequal N): the 3×3 statics with its coupling terms.
        N = [-3.0e5, -2.0e5, -1.0e5]
        Kg = chord_geometric_stiffness(s.m, s.cols, N)
        SM, KGM = _dp_statics(s, N)
        @test abs(KGM[1, 3]) > 1e-3 * abs(KGM[1, 1])     # the coupling the mutant M1 drops
        uc = solve_condensed(cond, s.m, cases; geometric_stiffness = Kg)
        uu = case_displacements(s.m, cases; geometric_stiffness = Kg)
        for i in 1:3
            ue = (SM + KGM) \ F[i]
            @test isapprox(uc[i][md], ue; rtol = 1e-12)
            @test isapprox(uu[i][md], ue; rtol = 1e-12)
        end
        # Equilibrium of the second-order reactions (S + K_G)u − p, case H in x: the spring
        # takes kx·u and each leaning column's base takes its chord shear (N/h)(0 − u_top),
        # u_top = u − θ y; the sum balances H. Without K_G's support rows it would not.
        Kgs = chord_geometric_stiffness(s.m, s.cols, fill(-2.0e5, 3))
        u = case_displacements(s.m, cases[1:1]; geometric_stiffness = Kgs)[1]
        r = (s.m.S + Kgs) * u
        base = [r[c.nodeStart.globalID[1]] for c in s.cols]
        ux, θ = u[md[1]], u[md[3]]
        @test base ≈ [(-2.0e5 / s.h) * (0.0 - (ux - θ * y)) for (_, y) in s.xy]  rtol = 1e-12
        @test isapprox(1.0e4 - s.kx * ux + sum(base), 0.0; atol = 1e-10 * 1.0e4)
        # Linear in N: the chord K_G of a sum of forces is the sum.
        @test chord_geometric_stiffness(s.m, s.cols, N) + chord_geometric_stiffness(s.m, s.cols, 2N) ≈
              chord_geometric_stiffness(s.m, s.cols, 3N)  rtol = 1e-14
    end

    @testset "T1b: the chord form whatever the column's release" begin
        N = [-3.0e5, -2.0e5, -1.0e5]
        a = _dp_storey(; rel = :freefree)
        b = _dp_storey(; rel = :fixedfixed)
        Ka = chord_geometric_stiffness(a.m, a.cols, N)
        Kb = chord_geometric_stiffness(b.m, b.cols, N)
        @test nnz(Ka) > 0 && Ka == Kb
        # Not the element's own ΔK at :fixedfixed, which also has rotation terms at the top.
        @test norm(geometric_stiffness(b.cols[1], N[1])[[4, 5, 10, 11], :]) > 0
    end

    # T2, T3 and recovery: two storeys of four fixed-fixed columns, each floor a rigid
    # diaphragm (its nodes on perimeter beams) with the master at its centre.
    function _dp_frame(; release = (false, false, true, true, true, false), links = true, sec = _DP_SEC)
        h = 3.5
        xy = [(0.0, 0.0), (6.0, 0.0), (6.0, 5.0), (0.0, 5.0)]
        bases = [Node([x, y, 0.0], :fixed) for (x, y) in xy]
        floors = [[Node([x, y, k * h], :free) for (x, y) in xy] for k in 1:2]
        masters = [Node([3.0, 2.5, k * h], _DP_MASTER) for k in 1:2]
        below = vcat([bases], floors[1:1])
        cols = [Element(below[k][i], floors[k][i], sec) for k in 1:2 for i in 1:4]
        beams = [Element(floors[k][i], floors[k][mod1(i + 1, 4)], sec) for k in 1:2 for i in 1:4]
        m = Model(vcat(bases, floors..., masters), vcat(cols, beams), AbstractLoad[])
        process!(m)
        if links
            for k in 1:2
                l = diaphragm_links(m, masters[k], floors[k])
                foreach(x -> (x.release = release), l)
                append!(m.links, l)
            end
            update!(m; values_only = true)
        end
        cases = [AbstractLoad[NodeForce(masters[2], [3.0e4, 0.0, 0.0]), NodeForce(masters[1], [1.5e4, 0.0, 0.0])],
                 AbstractLoad[NodeMoment(masters[2], [0.0, 0.0, 4.0e4]), NodeForce(floors[1][3], [0.0, 2.0e4, -5.0e4])]]
        return (; m, masters, floors, cols, cases)
    end
    _dp_N = [-4.1e5, -3.3e5, -5.2e5, -2.7e5, -2.0e5, -1.6e5, -2.6e5, -1.3e5]

    @testset "T2: the condensed solve equals the uncondensed one with the same K_G" begin
        f = _dp_frame()
        md = reduce(vcat, _dp_mdofs.(f.masters))
        Kg = chord_geometric_stiffness(f.m, f.cols, _dp_N)
        I, J, _ = findnz(Kg)
        isfree = in(f.m._freeDOFs)
        @test all(((i, j),) -> !(isfree(i) && isfree(j)) || (i in md && j in md), zip(I, J))  # free entries: masters only
        @test any(((i, j),) -> !isfree(i), zip(I, J))   # the base shears are kept
        # The master block from the floors' planar kinematics, written here: a column at
        # (x, y) between floors a (or the fixed base) and b has the chord drift
        # (u_b − θ_b r_y) − (u_a − θ_a r_y) in x and (v_b + θ_b r_x) − (v_a + θ_a r_x) in y,
        # r about the masters at (3, 2.5); K = Σ (N/h)(b_x b_xᵀ + b_y b_yᵀ).
        Kh = zeros(6, 6)
        for (c, Nc) in zip(f.cols, _dp_N)
            x, y, z = c.nodeEnd.position
            rx, ry = x - 3.0, y - 2.5
            k = round(Int, z / 3.5)
            bx = zeros(6); by = zeros(6)
            bx[3k-2:3k] .= [1.0, 0.0, -ry]; by[3k-2:3k] .= [0.0, 1.0, rx]
            if k == 2
                bx[1:3] .-= [1.0, 0.0, -ry]; by[1:3] .-= [0.0, 1.0, rx]
            end
            Kh .+= (Nc / 3.5) .* (bx * bx' .+ by * by')
        end
        @test isapprox(Matrix(Kg[md, md]), Kh; rtol = 1e-12)
        cond = build_condensation(f.m, md)
        uc = solve_condensed(cond, f.m, f.cases; geometric_stiffness = Kg)
        uu = case_displacements(f.m, f.cases; geometric_stiffness = Kg)
        u1 = case_displacements(f.m, f.cases)
        for j in eachindex(f.cases)
            @test isapprox(uc[j], uu[j]; rtol = 1e-10)
            @test !isapprox(uu[j], u1[j]; rtol = 1e-3)    # K_G changes the answer
        end
    end

    @testset "T3: diaphragm_links equals the Lagrange oracle" begin
        f = _dp_frame()
        g = _dp_frame(; links = false)                  # the same structure, unlinked
        u = case_displacements(f.m, f.cases)
        K = g.m.S
        free = g.m._freeDOFs
        rows = Vector{Vector{Pair{Int, Float64}}}()
        for (A, slaves) in zip(g.masters, g.floors), B in slaves
            r = B.position .- A.position
            a, b = A.globalID, B.globalID
            # u_B − u_A − θ_A × r = 0 in x and y: (θ × r)_x = θy r_z − θz r_y, (θ × r)_y = θz r_x − θx r_z
            push!(rows, [b[1] => 1.0, a[1] => -1.0, a[5] => -r[3], a[6] => r[2]])
            push!(rows, [b[2] => 1.0, a[2] => -1.0, a[6] => -r[1], a[4] => r[3]])
            push!(rows, [b[6] => 1.0, a[6] => -1.0])
        end
        pos = Dict(d => i for (i, d) in enumerate(free))
        C = zeros(length(rows), length(free))
        for (i, row) in enumerate(rows), (d, c) in row
            haskey(pos, d) && (C[i, pos[d]] += c)
        end
        A = [Matrix(K[free, free]) C'; C zeros(size(C, 1), size(C, 1))]
        for (j, loads) in enumerate(g.cases)
            P = zeros(g.m.nDOFs)
            for l in loads
                gid = l.node.globalID
                l isa NodeForce ? (P[gid[1:3]] .+= l.value) : (P[gid[4:6]] .+= l.value)
            end
            x = A \ [P[free]; zeros(size(C, 1))]
            @test isapprox(u[j][free], x[1:length(free)]; rtol = 1e-9)
        end
    end

    @testset "recovery rows on solve_condensed's displacements" begin
        f = _dp_frame()
        md = reduce(vcat, _dp_mdofs.(f.masters))
        Kg = chord_geometric_stiffness(f.m, f.cols, _dp_N)
        uc = solve_condensed(build_condensation(f.m, md), f.m, f.cases; geometric_stiffness = Kg)
        fac = factor_stiffness(f.m)                       # the first-order factor: no K_G
        @test !fac.has_geometric
        targets = [1, 4, 6]                               # a base column, a corner column, a storey-2 column
        rows = [RecoveryRow(q, e, 0, 0.0) for e in targets for q in (:P, :Vy, :Vz, :T, :Mz, :My)]
        rm = recovery_map(f.m, fac, rows, f.cases)
        U = reduce(hcat, [u[fac._dofs] for u in uc])
        D = zeros(length(rows), length(f.cases))
        demands!(D, rm, fac, U)
        for (j, u) in enumerate(uc), (k, e) in enumerate(targets)
            el = f.m.frame_elements[e]
            fl = el.R * (el.K * u[el.globalID])          # local end forces k_e u_e (no member loads)
            # end 1 at ξ = 0, the rows' map of the local end forces (_internal_forces!):
            # P = −f₁, Vy = f₂, Vz = f₃, T = −f₄, Mz = −f₆, My = f₅
            want = [-fl[1], fl[2], fl[3], -fl[4], -fl[6], fl[5]]
            got = D[(k - 1) * 6 .+ (1:6), j]
            @test isapprox(got, want; rtol = 1e-10, atol = 1e-10 * norm(want))
        end
    end

    @testset "reaction rows with the K_G: recovery_map(…; geometric_stiffness)" begin
        # The second-order reactions of the condensed solve, (S + K_G)u − p at the bases,
        # from a map on the first-order factor given the K_G; equal to the uncondensed
        # solve's, 1e-12. Without the keyword the rows are S u − p, which differ.
        f = _dp_frame()
        md = reduce(vcat, _dp_mdofs.(f.masters))
        Kg = chord_geometric_stiffness(f.m, f.cols, _dp_N)
        uc = solve_condensed(build_condensation(f.m, md), f.m, f.cases; geometric_stiffness = Kg)
        uu = case_displacements(f.m, f.cases; geometric_stiffness = Kg)
        fac = factor_stiffness(f.m)
        rows = [RecoveryRow(:reaction, b, k, 0.0) for b in 1:4 for k in (1, 2, 3, 6)]
        U = reduce(hcat, [u[fac._dofs] for u in uc])
        D = zeros(length(rows), length(f.cases))
        demands!(D, recovery_map(f.m, fac, rows, f.cases; geometric_stiffness = Kg), fac, U)
        D1 = zeros(size(D))
        demands!(D1, recovery_map(f.m, fac, rows, f.cases), fac, U)
        for j in eachindex(f.cases)
            r = (f.m.S + Kg) * uu[j]                      # no load on a base: p = 0 there
            want = [r[f.m.nodes[b].globalID[k]] for b in 1:4 for k in (1, 2, 3, 6)]
            @test isapprox(D[:, j], want; rtol = 1e-12, atol = 1e-12 * norm(want))
            @test !isapprox(D1[:, j], want; rtol = 1e-3)  # the first-order rows miss K_G's base shears
        end
        # Refusals: the keyword on a factor that has a K_G, a :cut row with it, a wrong size;
        # a map built with it in the first-order sensitivities.
        fg = factor_stiffness(f.m; geometric_stiffness = Kg)
        @test_throws ArgumentError recovery_map(f.m, fg, rows, f.cases; geometric_stiffness = Kg)
        @test_throws DimensionMismatch recovery_map(f.m, fac, rows, f.cases; geometric_stiffness = Kg[1:10, 1:10])
        @test_throws ArgumentError recovery_map(f.m, fac, [RecoveryRow(:cut, 1, 1, 0.0)], f.cases;
            geometric_stiffness = Kg, cuts = [ShellCut([1, 2], Int[], (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))])
        rmg = recovery_map(f.m, fac, rows, f.cases; geometric_stiffness = Kg)
        U1 = solve(fac, load_matrix(f.m, fac, f.cases))
        seeds = [ParameterSeed(frames = [f.cols[1] => (; E = 1.0)])]
        @test_throws ArgumentError demand_adjoint(f.m, fac, rmg, U1, zeros(size(rmg.C)), f.cases, seeds)
        @test_throws ArgumentError demand_tangent(f.m, fac, rmg, U1, zeros(length(fac._dofs), length(f.cases), 1), f.cases, seeds)
    end

    @testset "AR1: the unreduced chord K_G (0096 §3.3)" begin
        f = _dp_frame()                                   # fixed-fixed columns: the chord form is not their own
        K = unreduced_chord_geometric_stiffness(f.m, f.cols, _dp_N)
        @test size(K) == (f.m.nDOFs, f.m.nDOFs)
        # The same frame with finite shear areas (Timoshenko, Φ ≈ 0.04–0.08 on the columns).
        # The :freefree kernel writes (N/L)C alone and reads Φ only for its range check
        # (stability_functions.jl, _local_ΔK!: `R <: Union{FreeFree, Joist} && continue`), so
        # K_chord is unchanged, while the columns' own fixed-fixed ΔK does change with Φ.
        ts = _dp_frame(; sec = Section(; A = 1.0e-2, E = 200e9, G = 80e9, Iz = 8.0e-5, Iy = 4.0e-5,
                                         J = 1.0e-8, ρ = 0.0, Ay = 4.0e-3, Az = 5.0e-3))
        @test all(c -> all(>(1e-2), Asap._shear_params(c)), ts.cols)
        Kts = unreduced_chord_geometric_stiffness(ts.m, ts.cols, _dp_N)
        @test Kts.colptr == K.colptr && Kts.rowval == K.rowval && isequal(Kts.nzval, K.nzval)
        @test !isapprox(geometric_stiffness(ts.cols[1], _dp_N[1]), geometric_stiffness(f.cols[1], _dp_N[1]); rtol = 1e-6)
        # (1) K·u from the element chord forces, written here: a column a → b of axial force
        # N (tension positive) and length L, axis ê, takes (N/L)Δu⊥ at b and −(N/L)Δu⊥ at a,
        # Δu⊥ = Δu − (Δu·ê)ê, Δu = u_b − u_a (translations); nothing on the rotations.
        # On a solved (linked) displacement and on an arbitrary one, both sections.
        for (fr, Kf) in ((f, K), (ts, Kts)), u in (case_displacements(fr.m, fr.cases)..., [sin(0.37i) for i in 1:fr.m.nDOFs])
            want = zeros(fr.m.nDOFs)
            for (c, Nc) in zip(fr.cols, _dp_N)
                a, b = c.nodeStart.globalID, c.nodeEnd.globalID
                d = c.nodeEnd.position .- c.nodeStart.position
                L = norm(d); ê = d ./ L
                Δu = u[b[1:3]] .- u[a[1:3]]
                fb = (Nc / L) .* (Δu .- dot(Δu, ê) .* ê)
                want[b[1:3]] .+= fb
                want[a[1:3]] .-= fb
            end
            @test any(!iszero, want[fr.floors[1][1].globalID[1:2]])   # a slave's rows carry ΣPΔ/h
            @test isapprox(Kf * u, want; rtol = 1e-12)
        end
        # (2) the reduction of it is chord_geometric_stiffness, bit for bit
        G = f.m._T.G
        Kr = dropzeros!(transpose(G) * K * G)
        Kc = chord_geometric_stiffness(f.m, f.cols, _dp_N)
        @test Kr.colptr == Kc.colptr && Kr.rowval == Kc.rowval && isequal(Kr.nzval, Kc.nzval)
        # the slave rows the reduced matrix moves to the masters (why AR1 exists)
        s1 = f.floors[1][1].globalID[1]
        @test nnz(K[s1, :]) > 0 && nnz(Kc[s1, :]) == 0
        # without links the two are the same matrix
        g = _dp_frame(; links = false)
        Kg = unreduced_chord_geometric_stiffness(g.m, g.cols, _dp_N)
        Kgc = chord_geometric_stiffness(g.m, g.cols, _dp_N)
        @test Kg.colptr == Kgc.colptr && Kg.rowval == Kgc.rowval && isequal(Kg.nzval, Kgc.nzval)
        # the same refusals
        s = _dp_storey(); other = _dp_storey()
        @test_throws DimensionMismatch unreduced_chord_geometric_stiffness(s.m, s.cols, [-1.0, -1.0])
        @test_throws ArgumentError unreduced_chord_geometric_stiffness(s.m, other.cols, fill(-1.0, 3))
        @test_throws ArgumentError unreduced_chord_geometric_stiffness(s.m, s.cols, [-1.0, NaN, -1.0])
    end

    @testset "AR2: link-force rows (0096 §3.3)" begin
        # Loads at the slaves on their tied components (u_x, u_y, θ_z), on a released one
        # (u_z), at a master, and member loads on a beam and a column (their equivalent nodal
        # loads at slaves), so p − pf at the slaves is nonzero on every tied component.
        f = _dp_frame()
        fl, beam = f.floors, f.m.frame_elements[9]       # beam 9: floor 1, slave 1 → slave 2
        loads = AbstractLoad[NodeForce(fl[1][3], [0.0, 2.0e4, -5.0e4]), NodeForce(fl[2][1], [1.0e4, -3.0e3, 0.0]),
                             NodeMoment(fl[2][2], [0.0, 0.0, 7.0e3]), NodeForce(f.masters[2], [3.0e4, 0.0, 0.0]),
                             LineLoad(beam, [0.0, 2.0e3, -1.0e3]), LineLoad(f.cols[6], [1.5e3, 0.0, 0.0]),
                             NodeForce(fl[1][1], [4.0e3, -2.5e3, 1.0e3]), NodeMoment(fl[1][1], [0.0, 0.0, -5.0e3])]
        append!(f.m.loads, loads)
        process!(f.m)
        Asap._first_order_state!(f.m, "test")
        c = f.m.S * f.m.u .- (f.m._P .- f.m._Pf)          # _link_fr's c, as solve_buckling! builds it
        links = f.m.links
        rows = [RecoveryRow(:link_force, ℓ, k, 0.0) for ℓ in eachindex(links) for k in (1, 2, 6)]
        fac = factor_stiffness(f.m)
        rm = recovery_map(f.m, fac, rows, [f.m.loads])
        U = solve(fac, load_matrix(f.m, fac, [f.m.loads]))
        D = demands!(zeros(length(rows), 1), rm, fac, U)
        want = Float64[]
        for l in links
            fr, _ = Asap._link_fr(l, c)
            append!(want, (fr[1], fr[2], c[l.nodeB.globalID[6]]))
        end
        @test count(!iszero, (f.m._P .- f.m._Pf)[[l.nodeB.globalID[k] for l in links for k in (1, 2, 6)]]) >= 3
        @test isapprox(D[:, 1], want; rtol = 1e-12)
        @test norm(want) > 0
        # Independent: equilibrium of slave fl[1][1] (beam 9's start, under its line load).
        # The link force on the node is Σ (global end forces of its members at the node) − the
        # node loads, the end forces `R'·element.forces` (local, fixed-end forces included).
        n = fl[1][1]
        ℓn = findfirst(l -> l.nodeB === n, links)
        fe = zeros(6)
        for el in f.m.frame_elements
            g = el.R' * el.forces
            el.nodeStart === n && (fe .+= g[1:6])
            el.nodeEnd === n && (fe .+= g[7:12])
        end
        fe[1:3] .-= (4.0e3, -2.5e3, 1.0e3)
        fe[4:6] .-= (0.0, 0.0, -5.0e3)
        @test count(el -> el.nodeStart === n || el.nodeEnd === n, f.m.frame_elements) == 4
        @test norm(Asap._link_fr(links[ℓn], (f.m._Pf))[1]) > 0         # beam 9's fixed-end forces at n
        got = D[3 * (ℓn - 1) .+ (1:3), 1]
        @test isapprox(got, fe[[1, 2, 6]]; rtol = 1e-10)
        # With a K_G (a caller's, or the factor's) the rows are refused: the reduced K_G is
        # zero at the slaves' rows, so (S + K_G)u − p there would miss the chord forces.
        Kg = chord_geometric_stiffness(f.m, f.cols, _dp_N)
        @test nnz(Kg[[l.nodeB.globalID[1] for l in links], :]) == 0
        @test_throws ArgumentError recovery_map(f.m, fac, rows, [f.m.loads]; geometric_stiffness = Kg)
        @test_throws ArgumentError recovery_map(f.m, factor_stiffness(f.m; geometric_stiffness = Kg), rows, [f.m.loads])
        # Refusals: a released component, a link out of range, ξ ≠ 0, and the sensitivities.
        @test_throws ArgumentError recovery_map(f.m, fac, [RecoveryRow(:link_force, 1, 3, 0.0)], [f.m.loads])
        @test_throws ArgumentError recovery_map(f.m, fac, [RecoveryRow(:link_force, length(links) + 1, 1, 0.0)], [f.m.loads])
        @test_throws ArgumentError recovery_map(f.m, fac, [RecoveryRow(:link_force, 1, 1, 0.5)], [f.m.loads])
        seeds = [ParameterSeed(frames = [f.cols[1] => (; E = 1.0)])]
        @test_throws ArgumentError demand_adjoint(f.m, fac, rm, U, zeros(size(rm.C)), [f.m.loads], seeds)
        @test_throws ArgumentError demand_tangent(f.m, fac, rm, U, zeros(length(fac._dofs), 1, 1), [f.m.loads], seeds)
    end

    @testset "refusals" begin
        s = _dp_storey()
        other = _dp_storey()
        @test_throws DimensionMismatch chord_geometric_stiffness(s.m, s.cols, [-1.0, -1.0])
        @test_throws ArgumentError chord_geometric_stiffness(s.m, other.cols, fill(-1.0, 3))
        @test_throws ArgumentError chord_geometric_stiffness(s.m, s.cols, [-1.0, NaN, -1.0])
        @test_throws ArgumentError diaphragm_links(s.m, other.master, s.tops)
        # A master free to tilt (θx, θy): a slave off its elevation would follow the tilt
        # (critic, 27 Dec 2026: a stepped floor solved non-planar, silently).
        tilt = Node([0.0, 0.0, s.h], [true, true, false, true, true, true])
        push!(s.m.nodes, tilt); process!(s.m)
        @test_throws ArgumentError diaphragm_links(s.m, tilt, s.tops)
        # Slaves of another model, the master among the slaves, a slave twice: the model's
        # link validation refuses them when it builds the reduction.
        for slaves in (t -> other.tops, t -> [t.tops; t.master], t -> [t.tops; t.tops[1]])
            t = _dp_storey()
            empty!(t.m.links); append!(t.m.links, diaphragm_links(t.m, t.master, slaves(t)))
            @test_throws ArgumentError update!(t.m; values_only = true)
        end
        l = diaphragm_links(s.m, s.master, s.tops)
        @test all(x -> x.release == (false, false, true, true, true, false) && x.nodeA === s.master, l)
        @test [x.nodeB for x in l] == s.tops
    end
end
