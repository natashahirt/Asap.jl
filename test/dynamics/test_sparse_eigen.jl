#=
The certified sparse eigen solve (proposal 0066, piece 1): modes, the buckling pencil and the
SSIDS inertia count. T-numbers are those of 0066 §3.3.

Oracles, none of them the code under test:
- a dense generalized eigensolve (LAPACK) of the same free-DOF matrices, written here (§3.1:
  |Δλ|/λ ≤ c·ε·κᵢ with c = 10, ENGINEERING JUDGMENT from the probe's ten pairs);
- the exact inertia of the assembled matrix in 512-bit arithmetic (§3.2 item 4), for counts;
- for participation with a singular mass, the dense modes on the massive DOFs summed.
=#

using Test
using Asap
using LinearAlgebra
using SparseArrays
using Random

const _SE_C = 10.0               # 0066 §3.1, c = 10 (user decision, 22 Dec 2026)
const _SE_RTOL = 1e-6            # Asap._EIG_CLUSTER_RTOL
"""The inertia count of `A` with SSIDS unscaled (S = I, 0066 §2.7 D5)."""
_ic(A, who) = Asap._inertia_count(A, who, ones(size(A, 1)))

# ----------------------------------------------------------------------------- fixtures

"""Simply supported square plate, `n × n` cells of two ShellTri3, side 1 m, t = 10 mm."""
function _se_plate(n; ρ = 7850.0)
    nodes = Node[]
    for j in 0:n, i in 0:n
        edge = i == 0 || i == n || j == 0 || j == n
        dof = (!(i == 0 && j == 0), !((i == 0 || i == n) && j == 0), !edge, true, true, true)
        push!(nodes, Node([i / n, j / n, 0.0], collect(dof)))
    end
    sec = ShellSection(; t = 0.01, E = 200e9, ν = 0.3, ρ = ρ)
    id(i, j) = j * (n + 1) + i + 1
    els = ShellTri3[]
    for j in 0:n-1, i in 0:n-1
        push!(els, ShellTri3((nodes[id(i, j)], nodes[id(i + 1, j)], nodes[id(i + 1, j + 1)]), sec))
        push!(els, ShellTri3((nodes[id(i, j)], nodes[id(i + 1, j + 1)], nodes[id(i, j + 1)]), sec))
    end
    m = Model(nodes, els, Asap.AbstractLoad[])
    process!(m)
    return m
end

"""Two identical uncoupled plates, clamped on two edges (0066 §6.4, `twin_plates`): every
eigenvalue is an exact double, one copy symmetric and one antisymmetric between the plates,
so a Krylov space from the start vector of ones holds only the symmetric copies."""
function _se_twin_plates(n)
    nodes = Node[]; els = ShellTri3[]
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
    for off in (0.0, 100.0)
        grid = [Node([(i - 1) * 0.25, off + (j - 1) * 0.25, 0.0], (i == 1 || i == n + 1) ? :fixed : :free)
                for i in 1:(n + 1), j in 1:(n + 1)]
        for i in 1:n, j in 1:n
            a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            push!(els, ShellTri3((a, b, c), sec)); push!(els, ShellTri3((a, c, d), sec))
        end
        append!(nodes, vec(grid))
    end
    m = Model(nodes, els, Asap.AbstractLoad[])
    process!(m)
    return m
end

"""A frame of `nx × ny` bays and `nz` storeys (bay 5 m, storey 3.5 m), each member in `sub`
elements, fixed at the base. Columns and beams of different sections. SI throughout."""
function _se_frame(nx, ny, nz, sub)
    col = Section(; A = 0.02, E = 200e9, G = 80e9, Iz = 2e-4, Iy = 1.2e-4, J = 5e-5, ρ = 7850.0)
    bm = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 3e-4, Iy = 6e-5, J = 2e-5, ρ = 7850.0)
    joints = Dict{NTuple{3, Int}, Node}()
    nodes = Node[]
    for k in 0:nz, j in 0:ny, i in 0:nx
        nd = Node([5.0i, 5.0j, 3.5k], k == 0 ? :fixed : :free)
        joints[(i, j, k)] = nd; push!(nodes, nd)
    end
    els = Element[]
    function member(a, b, s)
        prev = a
        for q in 1:sub
            nxt = q == sub ? b : Node(collect(a.position .+ (b.position .- a.position) .* (q / sub)), :free)
            q < sub && push!(nodes, nxt)
            push!(els, Element(prev, nxt, s)); prev = nxt
        end
    end
    for k in 1:nz, j in 0:ny, i in 0:nx
        member(joints[(i, j, k - 1)], joints[(i, j, k)], col)
        i < nx && member(joints[(i, j, k)], joints[(i + 1, j, k)], bm)
        j < ny && member(joints[(i, j, k)], joints[(i, j + 1, k)], bm)
    end
    m = Model(nodes, els, Asap.AbstractLoad[])
    process!(m)
    return m
end

"""Cantilever column along z, `n` elements, fixed at the base; the elements past `nmass`
have ρ = 0, so the nodes they alone reach carry no mass (a singular mass, 0066 §5.2)."""
function _se_column(; n = 6, Iz = 2e-5, Iy = 1e-5, nmass = n, P = 1e5)
    nodes = [Node([0.0, 0.0, 4.0 * i / n], i == 0 ? :fixed : :free) for i in 0:n]
    sec(ρ) = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = Iz, Iy = Iy, J = 1e-5, ρ = ρ)
    els = [Element(nodes[i], nodes[i + 1], sec(i <= nmass ? 7850.0 : 0.0)) for i in 1:n]
    m = Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[end], [0.0, 0.0, -P])])
    process!(m)
    return m
end

"""The portal of test_buckling_exact.jl (0062), `n` stability-function elements a member."""
function _se_portal(n; H = 2e4)
    s(Iz, Iy) = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = Iz, Iy = Iy, J = 1e-5, ρ = 0.0)
    sc = s(8e-5, 5e-5); sb = s(2e-4, 1e-4)
    pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [6.0, 0.0, 4.0], [6.0, 0.0, 0.0]]
    nodes = [Node(p, k in (1, 4) ? :fixed : :free) for (k, p) in enumerate(pts)]
    els = Element[]
    for (i, j, sec) in ((1, 2, sc), (2, 3, sb), (4, 3, sc))
        prev = nodes[i]
        for k in 1:n
            nxt = k == n ? nodes[j] : Node(pts[i] .+ (pts[j] .- pts[i]) .* (k / n), :free)
            k < n && push!(nodes, nxt)
            push!(els, Element(prev, nxt, sec)); prev = nxt
        end
    end
    return Model(nodes, els, [NodeForce(nodes[2], [H, 0.0, -1e6]), NodeForce(nodes[3], [0.0, 0.0, -1.5e6])])
end

# ----------------------------------------------------------------------------- dense oracle

_se_sym(A) = Symmetric((Matrix(A) .+ transpose(Matrix(A))) ./ 2)

"""Dense free-DOF modes: every ω², ascending, and M-orthonormal vectors (free DOFs)."""
function _se_dense_modes(m, mt)
    f = m._freeDOFs
    K = _se_sym(m.S[f, f]); M = _se_sym(assemble_mass_matrix(m; type = mt)[f, f])
    E = eigen(K, M)
    return E.values, E.vectors, K, M
end

"""Dense buckling pencil: the positive load factors above the 1e-10·max|μ| cutoff, ascending,
their vectors, and K and G = −K_G (free DOFs)."""
function _se_dense_buckling(m, Kg)
    f = m._freeDOFs
    K = _se_sym(m.S[f, f]); G = _se_sym(-Kg[f, f])
    E = eigen(G, K)
    cut = 1e-10 * maximum(abs, E.values)
    keep = findall(>(cut), E.values)
    λ = 1 ./ E.values[keep]; p = sortperm(λ)
    return λ[p], E.vectors[:, keep[p]], K, G
end

"""κᵢ of 0066 §3.1 for the pair (λ, φ) of the pencil (K, B)."""
_se_kappa(K, B, λ, φ) = (opnorm(K, 1) + abs(λ) * opnorm(B, 1)) * dot(φ, φ) / (abs(λ) * abs(dot(φ, B, φ)))

"""§3.1 against the dense pairs (λd, Φd): every eigenvalue, and every simple mode's angle in
the `W` inner product."""
function _se_check_against_dense(λs, Φs, λd, Φd, K, B, W)
    ε = eps(Float64)
    for i in eachindex(λs)
        κ = _se_kappa(K, B, λd[i], Φd[:, i])
        @test abs(λs[i] - λd[i]) / λd[i] <= _SE_C * ε * κ
        gap = minimum(abs(λd[i] - λd[q]) for q in eachindex(λd) if q != i; init = Inf)
        if gap > 1e-6 * λd[i]                                  # simple mode: its angle
            a, b = Φs[:, i], Φd[:, i]
            cosab = abs(dot(a, W, b)) / sqrt(dot(a, W, a) * dot(b, W, b))
            @test cosab >= 1 - _SE_C * ε * κ * λd[i] / gap
        end
    end
end

"""The exact number of negative eigenvalues of the symmetric `A` (512-bit LDLᵀ without
pivoting; throws on an exact zero pivot)."""
function _se_exact_negcount(A::AbstractMatrix{Float64})
    setprecision(BigFloat, 512) do
        X = BigFloat.(Matrix(A)); n = size(X, 1); neg = 0
        for k in 1:n
            d = X[k, k]
            iszero(d) && error("exact zero pivot")
            d < 0 && (neg += 1)
            for j in (k + 1):n
                f = X[j, k] / d
                iszero(f) && continue
                @inbounds for i in j:n
                    X[i, j] -= f * X[i, k]
                end
                X[j, k] = f
            end
        end
        neg
    end
end

"""The exact count J(λ) = J₀(λ) + s{K(λ)} of the exact frame solve (512-bit inertia)."""
_se_exact_J(prob, λ) = Asap._buckling_J0(prob, λ) + _se_exact_negcount(_se_sym(Asap._buckling_K(prob, λ)))

"""The true root of K(λ) next to `λr` (a simple root within 1e-7): bisection on the exact count
to 1e-14."""
function _se_true_root(prob, λr)
    a, b = λr * (1 - 1e-7), λr * (1 + 1e-7)
    ca = _se_exact_J(prob, a)
    _se_exact_J(prob, b) == ca + 1 || error("not one simple root next to $λr")
    while b - a > 1e-14 * b
        c = (a + b) / 2
        _se_exact_J(prob, c) == ca ? (a = c) : (b = c)
    end
    return (a + b) / 2
end

"""A shell plate in uniform biaxial tension (edge rollers, consistent edge loads) and a
separate frame tie in tension: frames and shells, nothing compressed (0066 T6b)."""
function _se_mixed_tension(n; P = 1e4)
    nodes = Node[]
    for j in 0:n, i in 0:n
        edge = i == 0 || i == n || j == 0 || j == n
        push!(nodes, Node([i / n, j / n, 0.0], [i != 0, j != 0, !edge, true, true, true]))
    end
    sec = ShellSection(; t = 0.01, E = 200e9, ν = 0.3, ρ = 0.0)
    id(i, j) = j * (n + 1) + i + 1
    els = ShellTri3[]
    for j in 0:n-1, i in 0:n-1
        push!(els, ShellTri3((nodes[id(i, j)], nodes[id(i + 1, j)], nodes[id(i + 1, j + 1)]), sec))
        push!(els, ShellTri3((nodes[id(i, j)], nodes[id(i + 1, j + 1)], nodes[id(i, j + 1)]), sec))
    end
    loads = Asap.AbstractLoad[]
    for k in 0:n
        w = (k == 0 || k == n) ? 0.5 : 1.0
        push!(loads, NodeForce(nodes[id(n, k)], [w * P / n, 0.0, 0.0]))
        push!(loads, NodeForce(nodes[id(k, n)], [0.0, w * P / n, 0.0]))
    end
    a = Node([2.0, 0.0, 0.0], :fixed); b = Node([2.0, 0.0, 1.0], :free); push!(nodes, a, b)
    tie = Element(a, b, Section(; A = 1e-3, E = 200e9, G = 80e9, Iz = 1e-6, Iy = 1e-6, J = 1e-6, ρ = 0.0))
    push!(loads, NodeForce(b, [0.0, 0.0, 1e4]))
    return Model(nodes, [tie], els, loads)
end

"""Two shear-flexible columns under a beam, both compressed (0066 T7)."""
function _se_twocol(; As = 1e-6)
    s = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 5e-5, J = 1e-5, ρ = 0.0, Ay = As, Az = As)
    bm = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 2e-4, Iy = 1e-4, J = 1e-5, ρ = 0.0)
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([0.0, 0.0, 4.0], :free)
    n3 = Node([6.0, 0.0, 0.0], :fixed); n4 = Node([6.0, 0.0, 4.0], :free)
    return Model([n1, n2, n3, n4], [Element(n1, n2, s), Element(n3, n4, s), Element(n2, n4, bm)],
                 [NodeForce(n2, [0.0, 0.0, -1e5]), NodeForce(n4, [0.0, 0.0, -1e5])])
end

"""Run `code` in a fresh Julia without the OpenMP variables; return its stderr."""
function _se_subprocess_unset(code)
    env = filter(kv -> !(first(kv) in ("OMP_CANCELLATION", "OMP_PROC_BIND")), collect(ENV))
    err = IOBuffer()
    run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e $code`, env));
                 stderr = err, stdout = devnull))
    return String(take!(err))
end

_se_subprocess(code; env...) =
    success(pipeline(addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e $code`,
                            Dict(string(k) => string(v) for (k, v) in env)...); stderr = devnull))

# ----------------------------------------------------------------------------- links (T8)

@isdefined(_ls_model) || include(joinpath(@__DIR__, "..", "derivatives", "link_fixtures.jl"))

"""The 0062 portal (one element a member) with a master node at mid-span tied to both column
tops by rigid links (0061 §3.1): a diaphragm on a frame, for the exact solve through T."""
function _se_linked_portal()
    m = _se_portal(1)
    master = Node([3.0, 0.0, 4.0], :free)
    push!(m.nodes, master)
    append!(m.links, [RigidLink(master, m.nodes[2]), RigidLink(master, m.nodes[3])])
    process!(m)
    return m
end

"""The link oracle's pencil (0061 L1): `Z = nullspace(C)` on the free DOFs, C written from the
link equations (`_le_constraints`), independent of G's code; `(ZᵀAZ, ZᵀBZ)` for the free-DOF
matrices A, B, and Z."""
function _se_link_pencil(m, A, B)
    fr = m._freeDOFs
    Z = nullspace(Matrix(_le_constraints(m)[:, fr]))
    return _se_sym(Z' * Matrix(A)[fr, fr] * Z), _se_sym(Z' * Matrix(B)[fr, fr] * Z), Z
end

# ----------------------------------------------------------------------------- tests

@testset "Sparse certified eigen solve (0066)" begin

    @testset "T1: modes, sparse against dense (plate and frame)" begin
        for (m, k) in ((_se_plate(14), 8), (_se_frame(3, 3, 3, 2), 10))
            for mt in (MASS_CONSISTENT, MASS_LUMPED)
                r = modal_analysis(m; n_modes = k, mass_type = mt)
                λd, Φd, K, M = _se_dense_modes(m, mt)
                @test length(m._freeDOFs) > 1000
                _se_check_against_dense(r.omegas .^ 2, r.mode_shapes[m._freeDOFs, :], λd, Φd, K, M, M)
                @test r.count == count(<(r.bound), λd)            # the certificate, against all of λd
                @test r.count >= k
            end
        end
    end

    @testset "T1: buckling pencil (σ), sparse against dense" begin
        m = _se_plate(14)
        Kg = assemble_geometric_stiffness(m, [-1e5, -4e4, 0.0])
        r = solve_buckling!(m, [-1e5, -4e4, 0.0]; n = 5)
        λd, Φd, K, G = _se_dense_buckling(m, Kg)
        @test length(r.load_factors) == 5
        _se_check_against_dense(r.load_factors, r.mode_shapes[m._freeDOFs, :], λd, Φd, K, G, K)
        @test r.count == count(<(r.bound), λd)
    end

    @testset "T2: the count sees a missing mode" begin
        # With mode 1 left out, pairs 2..k+1 have j = k below σ = λ_{k+1}(1 + 2·rtol); the count
        # there is k + 1 = j + 1, which sends the solve to its restart (§2.2 step 5).
        m = _se_plate(10)
        λd, _, K, M = _se_dense_modes(m, MASS_CONSISTENT)
        k = 5
        σ = λd[k + 1] * (1 + 2 * _SE_RTOL)
        @test λd[k + 2] > σ                                     # σ is past the cluster
        @test _ic(sparse(K .- σ .* M), "T2") == k + 1
    end

    @testset "T3: identical uncoupled plates: the restart finds the missing copies" begin
        m = _se_twin_plates(8)
        r = modal_analysis(m; n_modes = 6)
        λd, _, _, _ = _se_dense_modes(m, MASS_CONSISTENT)
        @test all(i -> abs(λd[2i] - λd[2i - 1]) <= 1e-9 * λd[2i], 1:3)   # the fixture: doubles
        @test isapprox(r.omegas .^ 2, λd[1:6]; rtol = 1e-10)
        @test r.count == count(<(r.bound), λd)
    end

    @testset "T4: a cluster is not cut" begin
        m = _se_column(; n = 20, Iz = 1.5e-5, Iy = 1.5e-5)
        λd, _, _, _ = _se_dense_modes(m, MASS_CONSISTENT)
        k = findfirst(i -> abs(λd[i + 1] - λd[i]) <= 1e-10 * λd[i] && i >= 5, 1:length(λd) - 1)
        @test k !== nothing
        r = modal_analysis(m; n_modes = k)                     # asks for the first of a double
        @test length(r.omegas) == k
        @test r.count >= k + 1
        @test λd[k + 1] < r.bound
        @test r.count == count(<(r.bound), λd)
    end

    @testset "T6a: the pencil in tension returns nothing, certified" begin
        m = _se_plate(6)
        r = @test_logs (:warn, r"No valid buckling modes") solve_buckling!(m, [1e5, 1e5, 0.0]; n = 3)
        @test length(r.load_factors) == 0
        @test r.count == 0
        @test isfinite(r.bound) && r.bound > 1e8                 # λ_max = 1/(1e-10·ρ)
        # shell-only plate, transverse load only: no membrane force, so K_G = 0
        mp = _se_plate(6)
        push!(mp.loads, NodeForce(mp.nodes[25], [0.0, 0.0, -1e3])); mp._processed = false
        @test critical_load_factor(mp) == Inf
        # a column in tension, through the pencil (the frame solve's starting estimates)
        mc = _se_column(; P = -1e5)
        Asap._first_order_state!(mc, "test")
        λc, Φc, bc, cc = Asap._buckling_pencil(mc, Asap._first_order_kg(mc), 2)
        @test isempty(λc) && size(Φc, 2) == 0
        @test cc == 0 && isfinite(bc)
    end

    @testset "T10: determinism" begin
        m1 = _se_twin_plates(6); m2 = _se_twin_plates(6)
        r1 = modal_analysis(m1; n_modes = 6); r2 = modal_analysis(m2; n_modes = 6)
        @test r1.omegas == r2.omegas                             # bitwise, restart included
        @test r1.mode_shapes == r2.mode_shapes
        @test (r1.bound, r1.count) == (r2.bound, r2.count)
        # counts at 1 and 4 OpenMP threads (subprocesses): the same
        code = """
            using Asap, SparseArrays, LinearAlgebra
            A = sparse(SymTridiagonal(fill(2.0, 400), fill(-1.0, 399)))
            c = [Asap._inertia_count(A - s * I, "T10", ones(400)) for s in (0.1, 1.0, 2.0, 3.9)]
            c == [$(join([sum(x -> x < s, eigvals(SymTridiagonal(fill(2.0, 400), fill(-1.0, 399)))) for s in (0.1, 1.0, 2.0, 3.9)], ", "))] || exit(1)
            """
        for t in (1, 4)
            @test _se_subprocess(code; OMP_NUM_THREADS = t, OMP_CANCELLATION = "TRUE", OMP_PROC_BIND = "TRUE")
        end
    end

    @testset "T11: all modes, and a small model (n ≤ 20)" begin
        m = _se_column(; n = 3)                                  # 18 free DOFs
        nf = length(m._freeDOFs)
        @test nf <= 20
        λd, Φd, K, M = _se_dense_modes(m, MASS_CONSISTENT)
        for k in (5, nf)
            r = modal_analysis(m; n_modes = k)
            _se_check_against_dense(r.omegas .^ 2, r.mode_shapes[m._freeDOFs, :], λd, Φd, K, M, M)
        end
        r = modal_analysis(m; n_modes = nf)
        @test (r.bound, r.count) == (Inf, nf)
    end

    @testset "T13: count accuracy near roots, against the exact inertia" begin
        # Offsets from the TRUE root (512-bit bisection on the exact count), not the solver's:
        # user decision 24 Dec 2026 (0066 §9b N3). Measured in piece 1 (portal, 16 elements a
        # member): SSIDS is exact at every offset ≥ 5.6e-12 and misses by one at some offsets
        # ≤ 3.2e-12, in both orderings; no Float64 factorization resolves the inertia closer.
        # The floor is platform-dependent: on an Engaging node (gate 20261226-043237, node1383)
        # the sway ordering missed by one at an offset ≤ 3e-11, so the test starts at 1e-10
        # (user decision 26 Dec 2026). The solver never counts that close to a root: the
        # certificate counts at λ_j(1 + 2·_EIG_CLUSTER_RTOL) = λ_j(1 + 2e-6), behind a gap of
        # 4e-6 to λ_{j+1}, 2·10⁴ times the 1e-10 floor.
        for nel in (4, 16)
            m = _se_portal(nel)
            r = solve_buckling!(m; n = 4)
            prob = Asap._BucklingProblem(m)
            nf = length(prob.dofs)
            sway = vcat(nf, 1:nf-1)                              # an ordering that differs
            Kof(λ) = Asap._buckling_K(prob, λ)
            for λr in r.load_factors[1:3]
                root = _se_true_root(prob, λr)
                # A-781 (piece 2): the exact solve's root is the true root to 1e-11 (the dense
                # count left it 3.7e-12 to 3e-9 off)
                @test abs(λr - root) <= 1e-11 * root
                for t in (1e-10, 1e-9), λ in (root * (1 - t), root * (1 + t))
                    K = Kof(λ); A = _se_sym(K)
                    ex = _se_exact_negcount(A)
                    @test _ic(sparse(K), "T13") == ex
                    @test _ic(sparse(A[sway, sway]), "T13") == ex
                end
            end
        end
    end

    @testset "νtop: the count below a finite λtop; ghosts of a singular mass dropped" begin
        # Buckling: νtop is the count at λtop (an SSIDS count by the caller); Ritz values past
        # the νtop-th are round-off at the cutoff and are dropped.
        K = sparse(Diagonal([1.0, 2.0, 3.0, 4.0, 5.0])); B = sparse(Diagonal(ones(5)))
        F = cholesky(K)
        λ, Φ, bound, cnt = Asap._certified_lowest(F, K, B, 2, 10.0, 2, "νtop")
        @test λ ≈ [1.0, 2.0]
        @test (bound, cnt) == (10.0, 2)
        # Modes: a mass of exact rank 2 with no zero row (νtop = r = 5 counts zero rows only).
        # Dyadic v1, v2 make v1v1ᵀ + v2v2ᵀ exact in Float64 (rank checked in rationals). The
        # whole-space solve's three round-off Ritz values are dropped (critic A1). The bound is
        # finite: νtop = 5 > 2 pairs, and a mass of numerical rank 5 whose other three
        # eigenvalues lie past 1/(16ε)·λ₁ looks the same to the solve (critic A1/B1), so Inf
        # is not certified; the count at the bound is exact. User decision, 26 Dec 2026: this
        # fixture (option a′) replaces the earlier (Inf, 2), which was false for the rounded Bs
        # below (exact rank 5 in Float64: K − σBs has negative inertia 2 at σ = 1e15, 4 at 1e20).
        v1 = [1.0, 0.5, 0.0, 0.25, 0.125]; v2 = [0.0, 1.0, 0.75, 0.0, 0.5]
        Bs = sparse(v1 * v1' .+ v2 * v2')
        R = Rational{BigInt}.(Matrix(Bs))
        @test R == Rational{BigInt}.(v1) * Rational{BigInt}.(v1)' .+ Rational{BigInt}.(v2) * Rational{BigInt}.(v2)'
        @test rank(Float64.(R)) == 2 && iszero(R[3:5, 3:5] .- R[3:5, 1:2] * inv(R[1:2, 1:2]) * R[1:2, 3:5])
        @test isempty(Asap._massless_dofs(Bs))
        λs, _, bs, cs = Asap._certified_lowest(F, K, Bs, 2, Inf, 5, "νtop")
        λd = sort(1 ./ filter(>(1e-12), eigvals(Symmetric(Matrix(Bs)), Symmetric(Matrix(K)))))
        @test length(λd) == 2 && isapprox(λs, λd; rtol = 1e-12)
        @test isfinite(bs) && cs == 2 == _se_exact_negcount(Matrix(K) .- bs .* Matrix(Bs))
        # the same vectors rounded (v1 = [1, .5, 0, .3, .2]): Bs has exact rank 5 in Float64,
        # with three eigenvalues past the resolution; a finite bound, count 2
        w1 = [1.0, 0.5, 0.0, 0.3, 0.2]; w2 = [0.0, 1.0, 0.7, 0.0, 0.4]
        Br = sparse(w1 * w1' .+ w2 * w2')
        _, _, br, cr = Asap._certified_lowest(F, K, Br, 2, Inf, 5, "νtop")
        @test isfinite(br) && cr == 2 == _se_exact_negcount(Matrix(K) .- br .* Matrix(Br))
    end

    @testset "critic A1: a singular mass without a zero row never returns a ghost (p7)" begin
        # 60 DOFs, ten unit masses with two of them tied (a massless direction u_a − u_b, no
        # zero row): 9 finite eigenvalues, νtop = r_mass = 10. On 9aaefa4, k = 10 returned
        # λ₁₀ ≈ 7.9e31 certified (Inf, 10).
        n = 60
        K = sparse(SymTridiagonal(fill(4.0, n), fill(-1.0, n - 1)))
        mv = zeros(n); idx = 3:6:57; mv[idx] .= 1.0
        v = zeros(n); v[idx[1]] = 1; v[idx[2]] = -1
        B = sparse(Diagonal(mv)) - 0.5 * sparse(v * v')
        @test rank(Matrix(B)) == 9 && n - length(Asap._massless_dofs(B)) == 10   # r_mass = 10 > rank
        F = cholesky(K)
        λd = sort(1 ./ filter(>(1e-12), eigvals(Symmetric(Matrix(B)), Symmetric(Matrix(K)))))
        @test length(λd) == 9
        @test_throws AsapAnalysisError Asap._certified_lowest(F, K, B, 10, Inf, 10, "p7")
        λ, Φ, bnd, cnt = Asap._certified_lowest(F, K, B, 8, Inf, 10, "p7")
        @test isapprox(λ, λd[1:8]; rtol = 1e-10) && cnt == 8 && isfinite(bnd)
        # the Rayleigh–Ritz step drops the round-off Ritz values: every λ kept is finite
        op = Asap._ShiftInvert(F, B, zeros(n, 0))
        Q = Asap._krylov_basis(op, 12, ones(n), "p7")
        λr, _, _ = Asap._rayleigh_ritz(op, Q, Inf, K, B)
        @test length(λr) <= 9 && all(x -> 0 < x < 1e3 * λd[end], λr)
    end

    @testset "critic B2: a nearly singular massive block throws in the participation solve" begin
        @test_throws r"nearly singular" Asap._MassSolve(sparse(Diagonal([1.0, 2.0, 1e-20])), zeros(3, 1), "B2")
        @test Asap._MassSolve(sparse(Diagonal([1.0, 2.0, 0.0])), zeros(3, 1), "B2").massless == [3]
        @test Asap._MassSolve(sparse(Diagonal([1.0, 2.0, 1e-6])), zeros(3, 1), "B2") isa Asap._MassSolve
    end

    @testset "T14: the checks on the pairs throw" begin
        m = _se_plate(6)
        f = m._freeDOFs
        K = sparse(_se_sym(m.S[f, f])); B = sparse(_se_sym(assemble_mass_matrix(m)[f, f]))
        E = eigen(Symmetric(Matrix(B)), Symmetric(Matrix(K)))      # μ = 1/λ, φᵀKφ = 1
        p = sortperm(E.values; rev = true)[1:3]
        λd, Φ = 1 ./ E.values[p], E.vectors[:, p]
        Y = cholesky(Symmetric(Matrix(K))).U * Φ                    # y = Lᵀφ: orthonormal
        nK, nB = opnorm(K, 1), opnorm(B, 1)
        @test Asap._check_pairs(K, B, nK, nB, λd, Y, Φ, 3, "T14") === nothing
        # a 1 % error in λ₂ (normwise backward error ≈ 2e-8 here; 0.1 % gives 2e-9 and passes)
        Yr, Φr = copy(Y), copy(Φ); Yr[:, 2] = Y[:, 1]; Φr[:, 2] = Φ[:, 1]
        # the :nonconvergence data of the eigen solve (analysis_error.jl, critic B3)
        for (args, reason) in (((λd .* [1, 1.01, 1], Y, Φ), :backward_error), ((λd[[1, 1, 3]], Yr, Φr), :orthonormality))
            err = try
                Asap._check_pairs(K, B, nK, nB, args..., 3, "T14"); nothing
            catch e
                e
            end
            @test err isa AsapAnalysisError && err.kind === :nonconvergence
            @test err isa AsapAnalysisError && keys(err.data) == (:reason, :found, :counted, :bound)
            @test err isa AsapAnalysisError && err.data.reason === reason
        end
    end

    @testset "critic B2: ArnoldiMethod's QR failure is a :krylov refusal, not a String" begin
        # A NaN in B forces ArnoldiMethod's Hessenberg QR past its iteration limit, the same
        # bare String it throws intermittently on ~200 equal eigenvalues (100 identical
        # unconnected cantilevers, buckling pencil; coordinator, 26 Dec 2026)
        K = sparse(Diagonal(collect(1.0:50))); F = cholesky(K)
        B = sparse(Diagonal(ones(50))); B.nzval[7] = NaN
        err = try
            Asap._krylov_basis(Asap._ShiftInvert(F, B, zeros(50, 0)), 3, ones(50), "B2"); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :nonconvergence
        @test err isa AsapAnalysisError && err.data.reason === :krylov && keys(err.data) == (:reason, :found, :counted, :bound)
        @test err isa AsapAnalysisError && occursin("QR iteration did not converge", err.message)
    end

    @testset "critic B2: identical unconnected bays past the old 32-pair cap" begin
        sec = Section(; A = 0.01, E = 2e11, G = 8e10, Iz = 1e-5, Iy = 1e-5, J = 2e-5, ρ = 7850.0)
        function bays(N)
            nodes, els, loads = Node[], Element[], AbstractLoad[]
            for i in 1:N
                a = Node([5.0i, 0, 0], :fixed); b = Node([5.0i, 0, 1.5], :free); c = Node([5.0i, 0, 3.0], :free)
                push!(nodes, a, b, c); push!(els, Element(a, b, sec), Element(b, c, sec))
                push!(loads, NodeForce(c, [0.0, 0.0, -1.0]))
            end
            m = Model(nodes, els, loads); process!(m); m
        end
        pencil(m) = (Asap._first_order_state!(m, "B2"); Asap._solve_buckling_eigen(m, Asap._first_order_kg(m), 1))
        λ1, ω1 = critical_load_factor(bays(1)), modal_analysis(bays(1); n_modes = 1).omegas[1]
        λp = pencil(bays(1)).load_factors[1]            # the linear pencil's estimate of λ1
        # 20 bays: a cluster of 40 > 33, refused on 90045cd. Larger exact clusters (40–100 bays)
        # are refused intermittently (1–2 in 20 runs) through ArnoldiMethod's unseeded refill of
        # a Krylov breakdown (register); the seed keeps this test deterministic.
        for N in (20,)
            Random.seed!(66)
            @test isapprox(modal_analysis(bays(N); n_modes = 1).omegas[1], ω1; rtol = 1e-10)
            r = pencil(bays(N))
            @test isapprox(r.load_factors[1], λp; rtol = 1e-10) && r.count == 2N
            @test isapprox(solve_buckling!(bays(N); n = 1).load_factors[1], λ1; rtol = 1e-10)
        end
    end

    @testset "critic on df7397a: the cluster growth stops at the resolution; B-1" begin
        # a cantilever chain, mass on the first three elements and 1e-20 on the tip (lumped):
        # 18 eigenvalues well resolved (λ₁₈/λ₁ ≈ 2300), the rest past 1/(16ε)·λ₁. Without the
        # stop rule the basis grew toward n × n (critic's 9000-DOF chain: more than 8 min); with
        # it the cluster closes at 18 (the same on four seeds of ArnoldiMethod's refill)
        function chain(nel; L = 0.5, ρt = 1e-20)
            nodes = [Node([L * i, 0.0, 0.0], i == 0 ? :fixed : :free) for i in 0:nel]
            els = [Element(nodes[i], nodes[i + 1], Section(; A = 0.01, E = 2e11, G = 8e10, Iz = 1e-4,
                       Iy = 1e-4, J = 2e-5, ρ = i <= 3 ? 7850.0 : (i == nel ? ρt : 0.0))) for i in 1:nel]
            m = Model(nodes, els, AbstractLoad[]); process!(m); m
        end
        m = chain(1000)                                        # 6000 free DOFs, Krylov path
        modal_analysis(chain(30); n_modes = 1, mass_type = MASS_LUMPED)   # compiled
        Random.seed!(66)                                       # ArnoldiMethod's refill
        t = @elapsed r = modal_analysis(m; n_modes = 18, mass_type = MASS_LUMPED)
        @test t < 60
        @test length(r.omegas) == 18 && isfinite(r.bound) && r.count == 18
        err = try
            modal_analysis(m; n_modes = 19, mass_type = MASS_LUMPED); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :nonconvergence && err.data.reason === :unresolved
        # the stop rule by construction: a diagonal pencil with 18 eigenvalues 1, …, 18 and the
        # rest 1e40 times larger (mass 1e-40), so every Ritz value past the 18th is ghost-cut
        # whatever ArnoldiMethod's refill does. Without the rule the basis grows to n (36 s at
        # n = 3000; 0.04 s with it)
        nd = 3000
        Kd = sparse(Diagonal(collect(1.0:nd))); Bd = sparse(Diagonal([ones(18); fill(1e-40, nd - 18)]))
        Asap._certified_lowest(cholesky(Kd), Kd, Bd, 18, Inf, nd, "stop")   # compiled
        t = @elapsed (λd, _, bd, cd) = Asap._certified_lowest(cholesky(Kd), Kd, Bd, 18, Inf, nd, "stop")
        @test t < 10
        @test isapprox(λd, 1.0:18.0; rtol = 1e-12) && isfinite(bd) && cd == 18
        # the restarts on the deflated operator are bounded (3 starts, each once): at the
        # resolution edge (1e-12 tip, λ₂₄/λ₁ ≈ 2.8e14) the count can exceed the pairs kept, and
        # a restart rule that took a start as used up only once the basis held it never ended
        # (df7397a: 111 s, a Krylov–Schur basis holds Schur vectors, not its start). Either a
        # certified result or a loud refusal, quickly
        Random.seed!(66)
        me = chain(1000; L = 0.05, ρt = 1e-12)
        t = @elapsed re = try
            modal_analysis(me; n_modes = 23, mass_type = MASS_LUMPED)
        catch e
            e
        end
        @test t < 30                                           # 0.3–0.9 s measured
        @test re isa AsapAnalysisError ? re.kind === :nonconvergence : re.count >= 23
        # B-1: past the ghost cut on the Krylov path (180 DOFs, 28 of 30 massed DOFs asked) is
        # :unresolved, as on the whole-space path, not :not_found
        err = try
            modal_analysis(chain(30; ρt = 1e-9); n_modes = 28, mass_type = MASS_LUMPED); nothing
        catch e
            e
        end
        @test err isa AsapAnalysisError && err.kind === :nonconvergence && err.data.reason === :unresolved
    end

    @testset "A-1062: a cluster closed by the stop rule restarts; the edge cluster's restarts end" begin
        # (1) a double eigenvalue the start vector of ones misses: on a diagonal pencil the two
        # coordinates of λ = 5 stay bitwise equal through every operation, so the basis holds
        # (e₁ + e₂)/√2 only, and the growth from the deflated ones (no component along e₁ − e₂)
        # meets only values above λtop = 9 (cut): the stop rule closes at the 8 pairs found
        # while the count below λ₈(1 + 2·rtol) is 9. The values above λtop are distinct, so
        # the Krylov space never breaks down (no unseeded refill). Before A-1062 this threw
        # :unresolved ("the rest lie at the solve's resolution"); the restart from (1, …, n)/n
        # finds e₁ − e₂. Oracle: the diagonal itself
        nh = 400
        Kh = [1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, collect(10.0:10.0 + nh - 10)..., 5.0, 5.0]
        Kd = sparse(Diagonal(Kh)); Bd = sparse(Diagonal(ones(nh)))
        λh, Φh, bh, ch = Asap._certified_lowest(cholesky(Kd), Kd, Bd, 8, 9.0, 9, "A-1062")
        @test isapprox(λh, [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0]; rtol = 1e-12)
        @test 7.0 < bh < 8.0 && ch == 8 == count(<(bh), Kh)
        # (2) the edge cluster (critic, crit66b): 1, …, 17, then four values near 2e14 and four
        # near 2.9e14 (straddling the ghost cut 1/(16ε) ≈ 2.8e14), mass 1e-40 elsewhere. At
        # k = 18 the count (21) exceeds the pairs kept (18) and no restart keeps them: the
        # three restarts end, each start once (a restart rule that never used a start up ran
        # 111 s on df7397a), and the refusal is :count_above
        ne = 3000
        Ke = [collect(1.0:17.0); 2e14 .* (1 .+ 1e-9 .* (1:4)); 2.9e14 .* (1 .+ 1e-9 .* (1:4)); fill(1.0, ne - 25)]
        Be = [ones(25); fill(1e-40, ne - 25)]
        Kes = sparse(Diagonal(Ke)); Bes = sparse(Diagonal(Be))
        t = @elapsed ee = try Asap._certified_lowest(cholesky(Kes), Kes, Bes, 18, Inf, ne, "edge"); nothing catch e; e end
        @test t < 30                                           # 0.1 s measured
        # found (the pairs the Krylov basis holds when the restarts end) depends on rounding:
        # 18 on Apple M and Intel Xeon 6230, 19 on AMD EPYC 7352 and 7763 (Engaging probes,
        # 27 Dec 2026). The count (21) is exact and the refusal is the same on every CPU, so the
        # test asserts the refusal, the count, and that fewer pairs were found than counted
        # (user decision 27 Dec 2026).
        @test ee isa AsapAnalysisError && ee.kind === :nonconvergence && ee.data.reason === :count_above &&
              ee.data.found < ee.data.counted == 21
    end

    @testset "A-1062 critic: fewer pairs than asked restarts before it refuses (F-2)" begin
        # λ = 2.5 four times among 12 eigenvalues below λtop = 9 (critic, crit-lean019): the start
        # vector of ones keeps the four coordinates bitwise equal, so the first basis holds one
        # direction of the four and finds fewer than 12 pairs. That refused at once ("the rest lie more than
        # 1/(16ε) times λ₁ above it"), although all four lie well inside the window; the restarts
        # from (1, …, n)/n and MersenneTwister(66) find the other three. Oracle: the diagonal
        nf = 400
        Kf = [1.0, 2.0, 2.5, 2.5, 2.5, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, collect(10.0:10.0 + nf - 13)...]
        Kfs = sparse(Diagonal(Kf)); Bfs = sparse(Diagonal(ones(nf)))
        λf, _, bf, cf = Asap._certified_lowest(cholesky(Kfs), Kfs, Bfs, 12, 9.0, 12, "F-2")
        @test isapprox(λf, [1.0, 2.0, 2.5, 2.5, 2.5, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; rtol = 1e-12)
        @test bf == 9.0 && cf == 12 == count(<(bf), Kf)
    end

    @testset "A-1061: the SSIDS and ground-motion refusals are typed" begin
        A2 = sparse(Diagonal([1.0, 2.0]))
        # an entry outside the analysed pattern, and a solve with no factor: misuse, ArgumentError
        F = Asap._ssids_analyse(A2, "A-1061", ones(2))
        @test_throws r"entry \(2, 1\) of the matrix lies outside the analysed pattern" Asap._ssids_factor!(F, sparse([1.0 0.5; 0.5 2.0]))
        @test_throws ArgumentError Asap._ssids_factor!(F, sparse([1.0 0.5; 0.5 2.0]))
        @test_throws ArgumentError F \ [1.0, 1.0]
        @test_throws r"no factor to solve with" F \ [1.0, 1.0]
        # SSIDS's flag (a singular matrix stops the factor: flag −5 under action = false) is
        # :nonconvergence with reason :inertia where it is raised
        As = sparse(Diagonal([1.0, 0.0]))
        e = try Asap._ssids_factor!(Asap._ssids_analyse(As, "A-1061", ones(2)), As); nothing catch x; x end
        @test e isa AsapAnalysisError && e.kind === :nonconvergence && e.data === (reason = :inertia,)
        @test occursin("returned flag -5", e.message)
        # the pencil count rethrows it in its own shape
        e = try Asap._with_inertia_data(() -> Asap._inertia_count(As, "A-1061", ones(2)), Asap._eig_data(:inertia, 3, -1, 2.5)); nothing catch x; x end
        @test e isa AsapAnalysisError && e.kind === :nonconvergence && keys(e.data) == (:reason, :found, :counted, :bound) &&
              e.data.reason === :inertia && e.data.found == 3 && e.data.bound == 2.5 && occursin("returned flag -5", e.message)
        # the frame search's shape (its wraps in _exact_buckling and _border_y; no valid frame
        # model fails SSIDS there, so the wrap itself is tested), and anything else passes unchanged
        sd = (reason = :inertia, bracket = nothing, steps = 0)
        e = try Asap._with_inertia_data(() -> Asap._ssids_factor!(Asap._ssids_analyse(As, "A-1061", ones(2)), As), sd); nothing catch x; x end
        @test e isa AsapAnalysisError && e.kind === :nonconvergence && e.data === sd
        other = AsapAnalysisError(:nonconvergence, "other", (reason = :krylov, bracket = nothing, steps = 4))
        @test (try Asap._with_inertia_data(() -> throw(other), sd); nothing catch x; x end) === other
        @test_throws DomainError Asap._with_inertia_data(() -> sqrt(-1.0), sd)
        @test Asap._with_inertia_data(() -> 7, sd) == 7
        # a ground-motion load on a massless DOF: the mass is not PSD, bad input (ArgumentError,
        # as the reduced mass that is not positive definite beside it)
        @test_throws ArgumentError Asap._MassSolve(sparse(Diagonal([1.0, 0.0])), reshape([1.0, 1.0], 2, 1), "A-1061")
        @test_throws r"nonzero on a massless DOF" Asap._MassSolve(sparse(Diagonal([1.0, 0.0])), reshape([1.0, 1.0], 2, 1), "A-1061")
    end

    @testset "T15: singular lumped mass (massless DOFs)" begin
        for mt in (MASS_LUMPED, MASS_CONSISTENT)
            m = _se_column(; n = 6, nmass = 4)                    # the top two nodes carry no mass
            nf = length(m._freeDOFs); r_mass = nf - 12
            f = m._freeDOFs
            K = _se_sym(m.S[f, f]); M = _se_sym(assemble_mass_matrix(m; type = mt)[f, f])
            E = eigen(M, K)                                      # μ = 1/ω², μ = 0 massless
            μ = E.values; keep = findall(>(1e-12 * maximum(μ)), μ)
            @test length(keep) == r_mass                         # the fixture has rank r
            λd = sort(1 ./ μ[keep])
            r3 = modal_analysis(m; n_modes = 3, mass_type = mt)
            @test isapprox(r3.omegas .^ 2, λd[1:3]; rtol = 1e-9)
            @test r3.count == count(<(r3.bound), λd) && isfinite(r3.bound)
            rr = modal_analysis(m; n_modes = r_mass, mass_type = mt)
            @test (rr.bound, rr.count) == (Inf, r_mass)
            @test isapprox(rr.omegas .^ 2, λd; rtol = 1e-8)
            err = try
                modal_analysis(m; n_modes = r_mass + 1, mass_type = mt); nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin("only $r_mass", err.msg)
            # participation: total = sum over all r dense modes of Γ², Γ = φᵀ M r (φ M-normal)
            p = modal_participation(m, rr)
            Rg = zeros(m.nDOFs, 3)
            for nd in m.nodes, c in 1:3
                Rg[nd.globalID[c], c] = 1.0
            end
            Bf = (assemble_mass_matrix(m; type = mt) * Rg)[f, :]
            Φ = E.vectors[:, keep]
            Φ ./= sqrt.(sum(Φ .* (M * Φ); dims = 1))
            total_dense = vec(sum((transpose(Φ) * Bf) .^ 2; dims = 1))
            @test isapprox(p.total, total_dense; rtol = 1e-9)
        end
    end

    @testset "T16: the SSIDS binding's contract" begin
        @test_throws r"flag -5|rank" _ic(sparse([1.0 1.0; 1.0 1.0]), "T16")   # singular
        A = sparse([4.0 1.0 0.0; 3.0 -2.0 1.0; 0.0 1.0 5.0])
        @test _ic(A, "T16") == _ic(sparse((A + A') / 2), "T16")
        @test _ic(A, "T16") == count(<(0), eigvals(Symmetric(Matrix((A + A') / 2))))
        # triangles that disagree in inertia: (A + Aᵀ)/2 = [1 .75; .75 1] has none negative, the
        # lower triangle alone ([1 1.5; 1.5 1]) one
        Au = sparse([1.0 0.0; 1.5 1.0])
        @test _ic(Au, "T16") == 0
        probe = "using Asap, SparseArrays; Asap._inertia_count(sparse([2.0 0.0; 0.0 -1.0]), \"T16\", ones(2)) == 1 || exit(2)"
        @test _se_subprocess(probe; OMP_CANCELLATION = "TRUE", OMP_PROC_BIND = "TRUE")        # control
        @test !_se_subprocess(probe; OMP_CANCELLATION = "FALSE", OMP_PROC_BIND = "TRUE")
        @test !_se_subprocess(probe; OMP_CANCELLATION = "TRUE", OMP_PROC_BIND = "FALSE")
        # started without them (N1, user 24 Dec 2026): the named refusal, saying how to start Julia
        msg = _se_subprocess_unset("""
            using Asap
            a = Node([0.0, 0, 0], :fixed); b = Node([0.0, 0, 3.0], :free)
            s = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 2e-5, Iy = 1e-5, J = 1e-5, ρ = 7850.0)
            m = Model([a, b], [Element(a, b, s)], Asap.AbstractLoad[]); process!(m)
            modal_analysis(m; n_modes = 2)
            """)
        @test occursin("needs the environment variable OMP_CANCELLATION=TRUE before Julia loads Asap", msg)
        @test occursin("OMP_CANCELLATION=TRUE OMP_PROC_BIND=TRUE julia", msg)
        # LP64 BLAS removed: keep only the ILP64 library in libblastrampoline
        nolp64 = "using Asap, SparseArrays, LinearAlgebra; " *
            "ilp = only(filter(l -> l.interface == :ilp64, BLAS.get_config().loaded_libs)); " *
            "BLAS.lbt_forward(ilp.libname; clear = true); " *
            "Asap._inertia_count(sparse([2.0 0.0; 0.0 -1.0]), \"T16\", ones(2)) == 1 || exit(2)"
        @test !_se_subprocess(nolp64; OMP_CANCELLATION = "TRUE", OMP_PROC_BIND = "TRUE")
    end

    @testset "T8: through rigid links, sparse against the link oracle (0061)" begin
        # modes: footprint links on a plate, with a spring or with frame members (0061 L1's
        # fixtures), both mass types; §3.1 in the oracle's Z coordinates (Z orthonormal, so
        # φ_z = Zᵀφ for φ in the constrained space)
        for column in (:spring, :members), mt in (MASS_CONSISTENT, MASS_LUMPED)
            m = _ls_model(column).m
            r = modal_analysis(m; n_modes = 6, mass_type = mt)
            K, M, Z = _se_link_pencil(m, m.S, assemble_mass_matrix(m; type = mt))
            E = eigen(K, M)
            Φz = Z' * r.mode_shapes[m._freeDOFs, :]
            _se_check_against_dense(r.omegas .^ 2, Φz, E.values, E.vectors, K, M, M)
            @test r.count == count(<(r.bound), E.values)
        end
        # buckling, σ form, all edges pinned
        m = _ls_model(:spring; edges = :all).m
        σ = [-1.0e5, -0.3e5, 0.2e5]
        r = solve_buckling!(m, σ; n = 4)
        K, G, Z = _se_link_pencil(m, m.S, -assemble_geometric_stiffness(m, σ))
        E = eigen(G, K)
        keep = findall(>(1e-10 * maximum(abs, E.values)), E.values)
        λd = 1 ./ E.values[keep]; p = sortperm(λd)
        _se_check_against_dense(r.load_factors, Z' * r.mode_shapes[m._freeDOFs, :], λd[p], E.vectors[:, keep[p]], K, G, K)
        @test r.count == count(<(r.bound), λd)
        # the exact frame solve through T: roots against the true root of the reduced K(λ)
        # (the links' own K_G term against an independent oracle is test_link_stability's L1/Q2)
        # (512-bit bisection on the exact count, as T13), and the certificate against it
        m = _se_linked_portal()
        r = solve_buckling!(m; n = 3)
        prob = Asap._BucklingProblem(m)
        @test prob.T !== nothing
        for i in 1:3
            @test abs(r.load_factors[i] - _se_true_root(prob, r.load_factors[i])) <= 1e-11 * r.load_factors[i]
        end
        @test r.count == _se_exact_J(prob, r.bound)
        @test maximum(abs, _le_constraints(m) * r.mode_shapes) <= 1e-12 * maximum(abs, r.mode_shapes)
    end

    @testset "piece 2, T9: exact frame roots agree across meshes (stability functions are exact)" begin
        λ = [solve_buckling!(_se_portal(nel); n = 3).load_factors for nel in (1, 4, 16)]
        for i in 1:3, a in 1:3, b in (a + 1):3
            @test abs(λ[a][i] - λ[b][i]) <= 1e-11 * λ[a][i]
        end
    end

    @testset "piece 2, T6b: the exact frame solve in tension" begin
        # a frame column in tension: nothing compressed, empty and certified (Inf, 0)
        mc = _se_column(; P = -1e5)
        r = @test_logs (:warn, r"No valid buckling modes") solve_buckling!(mc; n = 3)
        @test isempty(r.load_factors) && (r.bound, r.count) == (Inf, 0)
        @test (@test_logs (:warn, r"No valid buckling modes") critical_load_factor(_se_column(; P = -1e5))) == Inf
        # a frame with one column in tension and one in compression: the first root is the
        # true root (512-bit bisection on the exact count) to 1e-11
        mp = _se_portal(1; H = 1e7)
        r = solve_buckling!(mp; n = 2)
        prob = Asap._BucklingProblem(mp)
        @test any(>(0), prob.N0) && any(<(0), prob.N0)
        root = _se_true_root(prob, r.load_factors[1])
        @test abs(r.load_factors[1] - root) <= 1e-11 * root
        @test abs(critical_load_factor(_se_portal(1; H = 1e7)) - root) <= 1e-11 * root
        # frames and shells, nothing compressed (A-783): no doubling to 2²⁰⁰ and no throw; the
        # count at the pencil's cutoff is 0 (on d30711e critical_load_factor threw)
        mm = _se_mixed_tension(4)
        Asap._first_order_state!(mm, "test"); f = mm._freeDOFs
        μ = eigvals(_se_sym(-Asap._first_order_kg(mm)[f, f]), _se_sym(mm.S[f, f]))
        @test maximum(μ) <= 1e-15 * maximum(abs, μ)              # oracle: nothing compressed (round-off)
        @test (@test_logs (:warn, r"No valid buckling modes") critical_load_factor(_se_mixed_tension(4))) == Inf
        r = @test_logs (:warn, r"No valid buckling modes") solve_buckling!(_se_mixed_tension(4); n = 3)
        @test isempty(r.load_factors) && r.count == 0
        Asap._first_order_state!(mm, "test")
        @test r.bound == Asap._buckling_pencil(mm, Asap._first_order_kg(mm), 1)[5]   # λmax, not 2²⁰⁰
    end

    @testset "piece 2, T7: roots accumulate below the Engesser cap: n found, certified" begin
        # Shear-flexible compressed members have infinitely many roots below their Engesser
        # limit, so the exact solve finds n of them; the certificate's count is the exact count.
        m = _se_twocol()
        r = solve_buckling!(m; n = 6)
        prob = Asap._BucklingProblem(m)
        @test length(r.load_factors) == 6 && r.count == 6
        @test r.load_factors[end] < r.bound <= r.load_factors[end] * (1 + 2 * _SE_RTOL)
        @test r.bound < prob.λmax
        @test _se_exact_J(prob, r.bound) == r.count
    end

    @testset "piece 2, D5 and N6: a root's vectors by Krylov on K(λ)⁻¹, singular or not" begin
        # Singular K (an exact zero eigenvalue, the N6 case): shift-invert on K + σI, σ =
        # τc‖K‖₁; the null vector, and the multiplicity certified. Whole-space (n ≤ 20) and
        # Krylov (n = 60) paths.
        for n in (8, 60)
            T = spdiagm(0 => fill(4.0, n - 2), 1 => fill(-1.0, n - 3), -1 => fill(-1.0, n - 3))
            K = blockdiag(sparse([3.0 3.0; 3.0 3.0]), T)
            F = Asap._ssids_analyse(K, "N6", ones(n))
            @test Asap._ssids_factor!(F, K, true) == -1              # singular: no count
            @test_throws r"rank|flag" Asap._ssids_factor!(F, K)
            V = Asap._root_vectors(F, K, 1, true)
            z = zeros(n); z[1:2] = [1, -1] ./ sqrt(2)
            @test abs(abs(dot(V[:, 1], z)) - 1) <= 1e-12
            # nonsingular double root: two eigenvalues ±1e-9, the next 2 away
            D = spdiagm(0 => vcat([1e-9, -1e-9], fill(2.0, n - 2)))
            Kd = dropzeros(D + spdiagm(1 => vcat(0.0, 0.0, fill(-0.5, n - 3)), -1 => vcat(0.0, 0.0, fill(-0.5, n - 3))))
            Asap._ssids_factor!(F, Kd)
            V2 = Asap._root_vectors(F, Kd, 2, false)
            @test norm(V2[3:end, :]) <= 1e-12
            @test isapprox(abs(det(V2[1:2, :])), 1; rtol = 1e-12)
            # the multiplicity certificate: asking for one vector of the double root throws
            @test_throws Asap.AsapAnalysisError Asap._root_vectors(F, Kd, 1, false)
        end
    end

    @testset "A-1068: a singular root next to a soft direction below the shift σ" begin
        # K = [3 3; 3 3] ⊕ [1 1; 1 1 + δ] ⊕ T: an exact zero (the root) and a real eigenvalue
        # ≈ δ/2 = 1e-11 of K̃ (the soft direction), under σ = τc‖K̃‖₁ ≈ 2e-10. A window floored
        # at σ (0.19.0) held both and refused; floored at K̃'s rounding n·ε·‖K̃‖₁ it holds only
        # the root. A second exact zero (a double root at working precision) is still counted
        # (0 < δ ≤ 2⁻⁴⁶ refuses too, on 95b4663 and on the fix alike).
        for n in (8, 60)
            T = spdiagm(0 => fill(4.0, n - 4), 1 => fill(-1.0, n - 5), -1 => fill(-1.0, n - 5))
            K = blockdiag(sparse([3.0 3.0; 3.0 3.0]), sparse([1.0 1.0; 1.0 1.0 + 2e-11]), T)
            F = Asap._ssids_analyse(K, "A-1068", ones(n))
            @test Asap._ssids_factor!(F, K, true) == -1
            soft = eigmin(Symmetric(Matrix(Diagonal(F.scale[3:4]) * K[3:4, 3:4] * Diagonal(F.scale[3:4]))))
            σ = Asap._BUCKLING_TAU_CHECK * opnorm(Diagonal(F.scale) * K * Diagonal(F.scale), 1)
            @test 0 < soft < σ / 10                                  # the case: soft under σ
            V = Asap._root_vectors(F, K, 1, true)
            z = zeros(n); z[1:2] = [1, -1] ./ sqrt(2)
            @test abs(abs(dot(V[:, 1], z)) - 1) <= 1e-12             # the root's vector, not the soft one
            K2 = blockdiag(sparse([3.0 3.0; 3.0 3.0]), sparse([1.0 1.0; 1.0 1.0]), T)
            F2 = Asap._ssids_analyse(K2, "A-1068", ones(n))
            err = try Asap._root_vectors(F2, K2, 1, true); nothing catch e; e end
            @test err isa Asap.AsapAnalysisError && err.data.reason === :multiplicity
        end
        # A double zero spread over every DOF (K = Q diag(0, 0, 0.5…1.5) Qᵀ, Q random
        # orthogonal): the Krylov value of the second zero can fall far below its error, and a
        # window √(f·μ₂) under f is decided by rounding; without the μ₂ floor 16 of 1487 such
        # pencils were certified simple (critic, 27 Dec 2026). Every one must refuse.
        rng = Xoshiro(27)
        refused = map(1:600) do _
            n = rand(rng, (6, 8, 12))
            Q = Matrix(qr(randn(rng, n, n)).Q)
            K = sparse(Symmetric(Q * Diagonal([0.0; 0.0; rand(rng, n - 2) .+ 0.5]) * Q'))
            F = Asap._ssids_analyse(K, "A-1068", ones(n))
            e = try Asap._root_vectors(F, K, 1, true); nothing catch e; e end
            e isa Asap.AsapAnalysisError && e.data.reason === :multiplicity
        end
        @test all(refused)
    end

    @testset "A-1070: a nonsingular double zero refuses as simple, returns both vectors as double" begin
        # The same dense double zeros where SSIDS does not flag the pivot (the nonsingular
        # path). With no rounding floor there (1.1.0) the window √(μ₁μ₂) fell under K̃'s
        # rounding and 383 of 1480 such pencils were certified simple, returning one vector of
        # the pair. Floored at f on both paths (user, 29 Dec 2026), asked for m = 1 every one
        # refuses; asked for m = 2, each returns a basis of the null space span(Q[:, 1:2])
        # (1480 of 1480 returned, worst distance 5.2e-13, before and after the fix; bar 1e-11).
        rng = Xoshiro(1070)
        simple_refused, double_ok, cases = 0, 0, 0
        for _ in 1:600
            n = rand(rng, (6, 8, 12))
            Q = Matrix(qr(randn(rng, n, n)).Q)
            K = sparse(Symmetric(Q * Diagonal([0.0; 0.0; rand(rng, n - 2) .+ 0.5]) * Q'))
            F = Asap._ssids_analyse(K, "A-1070", ones(n))
            Asap._ssids_factor!(F, K, true) == -1 && continue         # flagged: the singular path
            cases += 1
            e = try Asap._root_vectors(F, K, 1, false); nothing catch e; e end
            simple_refused += e isa Asap.AsapAnalysisError && e.data.reason === :multiplicity
            Asap._ssids_factor!(F, K)
            V = Asap._root_vectors(F, K, 2, false)
            N = Q[:, 1:2]
            double_ok += size(V, 2) == 2 && opnorm(V - N * (N' * V)) <= 1e-11 && opnorm(N - V * (V' * N)) <= 1e-11
        end
        @test cases >= 500
        @test simple_refused == cases
        @test double_ok == cases
    end

    @testset "0104 fixtures: valid models once refused by an absolute threshold (§2.7)" begin
        # Each refused at 2a93f6f or 3091756 (its `refused`): the SSIDS scaling, the relative
        # φᵀMφ check, and the mechanism decided by the stiffness factor, not by ω² ≤ 1e-10.
        # Now each gives the 192-bit shadow's ω² and λ; 1e-11 is the bar.
        include(joinpath(@__DIR__, "fixtures_0104.jl"))
        for fx in FIXTURES_0104
            @testset "seed $(fx.seed)" begin
                @assert isempty(fx.springs)
                nodes = [Node(collect(x), collect(f)) for (x, f) in zip(fx.X, fx.free)]
                els = map(fx.members) do (i, j, A, E, G, Iz, Iy, J, ρ, Ψ)
                    el = Element(nodes[i], nodes[j], Section(; A, E, G, Iz, Iy, J, ρ))
                    el.Ψ = Ψ
                    el
                end
                loads = Asap.AbstractLoad[[NodeForce(nodes[k], collect(f)) for (k, f) in fx.forces];
                                          [NodeMoment(nodes[k], collect(f)) for (k, f) in fx.moments]]
                model = Model(nodes, els, loads)
                process!(model)
                mr = modal_analysis(model; n_modes = length(fx.ω2),
                                    mass_type = fx.consistent ? MASS_CONSISTENT : MASS_LUMPED)
                @test isapprox(mr.omegas .^ 2, fx.ω2; rtol = 1e-11)
                @test mr.count >= length(fx.ω2)
                br = solve_buckling!(model; n = length(fx.λ))
                @test isapprox(br.load_factors, fx.λ; rtol = 1e-11)
                @test br.count >= length(fx.λ)
            end
        end
    end

    @testset "A-1068: the 0104 F4 model, a singular root next to a soft direction" begin
        # The 0104 harness's F4 model (`FIXTURE_A1068`, included above with `FIXTURES_0104`):
        # day-25 seed +440, T1-subdivided; three 0.12 N/m springs give the soft direction.
        # Refused with :multiplicity on 0.19.0. Reference: the harness's 192-bit shadow. κ(K̃) ≈ 3.4e10, so κε ≈ 7.5e-6 bounds the roots' accuracy;
        # 0.19.1 agrees to 3e-8, and 1e-6 is the bar.
        fx = FIXTURE_A1068
        nodes = [Node(collect(x), collect(f)) for (x, f) in zip(fx.X, fx.free)]
        els = map(fx.members) do (i, j, A, E, G, Iz, Iy, J, ρ, Ψ)
            el = Element(nodes[i], nodes[j], Section(; A, E, G, Iz, Iy, J, ρ))
            el.Ψ = Ψ
            el
        end
        loads = Asap.AbstractLoad[[NodeForce(nodes[k], collect(f)) for (k, f) in fx.forces];
                                  [NodeMoment(nodes[k], collect(f)) for (k, f) in fx.moments]]
        model = Model(nodes, els, loads)
        add_springs!(model, [Spring(nodes[k]; kx = c[1], ky = c[2], kz = c[3], krx = c[4], kry = c[5], krz = c[6])
                             for (k, c) in fx.springs])
        process!(model)
        br = solve_buckling!(model; n = length(fx.λ))
        @test isapprox(br.load_factors, fx.λ; rtol = 1e-6)
        @test br.count == length(fx.λ)
    end
end
