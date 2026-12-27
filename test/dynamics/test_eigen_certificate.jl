#=
The eigen certificate: `bound` and `count` on ModalResult and BucklingResult (proposal 0066
§2.7, §8), filled by today's dense solves.

`count` is the number of eigenvalues of the problem below `bound` (ω² in [0, bound) for
modes, load factors in (0, bound) for buckling) and the result holds the lowest of them. The
oracle here is not the code under test: every count is checked against the whole spectrum,
computed here by a separate dense solve of the same matrices (modes and the pencil), or for
the exact frame solve against the roots of a larger solve of the same model.
=#

using Test
using Asap
using LinearAlgebra

const _EC_RTOL = 1e-6            # Asap._EIG_CLUSTER_RTOL, the gap the bound keeps

"""Cantilever column along z, `n` elements, fixed at the base, `P` (N, + = compression) on
top. SI numbers throughout."""
function _ec_column(; Iz = 2e-5, Iy = 1e-5, n = 4, H = 4.0, P = 1e5)
    nodes = [Node([0.0, 0.0, H * i / n], i == 0 ? :fixed : :free) for i in 0:n]
    sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = Iz, Iy = Iy, J = 1e-5, ρ = 7850.0)
    els = [Element(nodes[i], nodes[i + 1], sec) for i in 1:n]
    m = Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[end], [0.0, 0.0, -P])])
    process!(m)
    return m
end

"""Pinned column (one element), lateral DOFs and twist held at the base, lateral DOFs held at
the top, `P` (N, + = compression) on top: Euler roots in both planes."""
function _ec_pinned(; Iz = 2e-5, Iy = 1.2e-5, P = 1e5, L = 3.0)
    F, T = false, true
    a = Node([0.0, 0.0, 0.0], [F, F, F, T, T, F]); b = Node([0.0, 0.0, L], [F, F, T, T, T, F])
    sec = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = Iz, Iy = Iy, J = 1e-5, ρ = 0.0)
    return Model([a, b], [Element(a, b, sec)], Asap.AbstractLoad[NodeForce(b, [0.0, 0.0, -P])])
end

"""Simply supported square plate, `n × n` cells of two ShellTri3, side 1 m, t = 10 mm, with
`loads(nodes)` applied (none by default)."""
function _ec_plate(n; loads = nodes -> Asap.AbstractLoad[])
    nodes = Node[]
    for j in 0:n, i in 0:n
        x, y = i / n, j / n
        edge = i == 0 || i == n || j == 0 || j == n
        dof = (!(i == 0 && j == 0), !((i == 0 || i == n) && j == 0), !edge, true, true, true)
        push!(nodes, Node([x, y, 0.0], collect(dof)))
    end
    sec = ShellSection(; t = 0.01, E = 200e9, ν = 0.3, ρ = 7850.0)
    id(i, j) = j * (n + 1) + i + 1
    els = ShellTri3[]
    for j in 0:n-1, i in 0:n-1
        push!(els, ShellTri3((nodes[id(i, j)], nodes[id(i + 1, j)], nodes[id(i + 1, j + 1)]), sec))
        push!(els, ShellTri3((nodes[id(i, j)], nodes[id(i + 1, j + 1)], nodes[id(i, j + 1)]), sec))
    end
    m = Model(nodes, els, loads(nodes))
    process!(m)
    return m
end

"""Every ω² of the model's free-DOF pencil, ascending (an independent dense solve)."""
function _ec_modal_spectrum(m, mass_type)
    f = m._freeDOFs
    K = Matrix(m.S)[f, f]
    M = zeros(m.nDOFs, m.nDOFs); assemble_mass_matrix!(M, m; type = mass_type); M = M[f, f]
    return sort(eigvals(Symmetric((K + K') / 2), Symmetric((M + M') / 2)))
end

"""Every μ = 1/λ of the free-DOF buckling pencil (−K_G)φ = μKφ, ascending."""
function _ec_pencil_mu(m, Kg)
    f = m._freeDOFs
    K = Matrix(m.S)[f, f]; G = -Matrix(Kg)[f, f]
    return sort(eigvals(Symmetric((G + G') / 2), Symmetric((K + K') / 2)))
end

"""The number of negative eigenvalues of the symmetric `A`, exactly: LDLᵀ without pivoting in
256-bit arithmetic (throws on an exact zero pivot). An oracle that shares no rounding with
the solvers."""
function _ec_exact_neg(A::AbstractMatrix)
    setprecision(BigFloat, 256) do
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
            end
        end
        neg
    end
end

"""The exact count of eigenvalues of the pencil (K, M) below σ: the inertia of K − σM formed
and factored in 256-bit arithmetic from the Float64 entries."""
_ec_exact_count(K, M, σ) = setprecision(() -> _ec_exact_neg(BigFloat.(K) .- BigFloat(σ) .* BigFloat.(M)), BigFloat, 256)

"""Every eigenvalue of the pencil (K, M), M positive definite, by bisection of the exact
count on a log scale (80 halvings of log(1e36): relative width below 1e-20)."""
function _ec_exact_spectrum(K, M)
    map(1:size(K, 1)) do i
        lo, hi = 1e-6, 1e30
        for _ in 1:80
            mid = sqrt(lo * hi)
            _ec_exact_count(K, M, mid) >= i ? (hi = mid) : (lo = mid)
        end
        sqrt(lo * hi)
    end
end

"""The pencil count's two oracles at `bound`: the Float64 Bunch–Kaufman inertia and the exact
inertia of `K + bound·Kg` on the free DOFs."""
function _ec_pencil_inertia(m, Kg, bound)
    f = m._freeDOFs
    A = Matrix(m.S)[f, f] .+ bound .* Matrix(Kg)[f, f]
    A = (A .+ A') ./ 2
    return inertia(bunchkaufman(Symmetric(A)))[2], _ec_exact_neg(A)
end

"""The exact frame solve's count J(bound) = J₀ + s{K(bound)}, s exactly (256-bit)."""
function _ec_frame_count_exact(m, bound)
    prob = Asap._BucklingProblem(m)
    K = Matrix(Asap._buckling_K(prob, bound))
    return Asap._buckling_J0(prob, bound) + _ec_exact_neg((K .+ K') ./ 2)
end

@testset "Eigen certificate: bound and count (0066 §2.7)" begin

    @testset "modes: count is the eigenvalues below bound" begin
        for mt in (MASS_CONSISTENT, MASS_LUMPED)
            m = _ec_column()
            r = modal_analysis(m; n_modes = 3, mass_type = mt)
            s = _ec_modal_spectrum(m, mt)
            @test isfinite(r.bound)
            @test r.count == count(<(r.bound), s)
            @test r.count >= length(r.omegas)
            @test s[r.count] < r.bound < s[r.count + 1]
            @test r.bound > r.omegas[end]^2 * (1 + _EC_RTOL)         # past the last mode by the gap
        end
    end

    @testset "modes: a double mode is counted whole" begin
        # Iz = Iy: the two sway planes give exact doubles; asking for one mode certifies both.
        m = _ec_column(; Iz = 1.5e-5, Iy = 1.5e-5)
        s = _ec_modal_spectrum(m, MASS_CONSISTENT)
        @test abs(s[2] - s[1]) <= 1e-10 * s[1]                       # the fixture is a double
        r = modal_analysis(m; n_modes = 1)
        @test r.count == 2
        @test s[2] < r.bound < s[3]
        # a simple last mode: the count equals the modes returned
        rr = modal_analysis(_ec_column(); n_modes = 1)
        @test rr.count == 1
    end

    @testset "modes: every mode asked gives bound Inf" begin
        m = _ec_column(; n = 2)
        nf = length(m._freeDOFs)
        r = modal_analysis(m; n_modes = nf)
        @test r.bound == Inf
        @test r.count == nf
    end

    @testset "pencil buckling (σ): count is the factors in (0, bound)" begin
        m = _ec_plate(4)
        σ = [-1e5, 0.0, 0.0]                                        # N/m, near Ncr ≈ 7e5
        r = solve_buckling!(m, σ; n = 2)
        μ = _ec_pencil_mu(m, assemble_geometric_stiffness(m, σ))
        λ = sort(1 ./ filter(>(0), μ))
        @test isfinite(r.bound)
        @test r.count == count(<(r.bound), λ)
        @test r.count >= length(r.load_factors) == 2
        @test r.bound > r.load_factors[end]
        @test (r.count, r.count) == _ec_pencil_inertia(m, assemble_geometric_stiffness(m, σ), r.bound)
    end

    @testset "pencil buckling (σ): fewer factors than asked" begin
        # Pure shear: μ comes in ± pairs, so about half the DOFs have a positive factor. At a
        # load near the critical one (μ of order 1) the round-off μ ≈ 1e-17 lie far below the
        # cutoff 1e-10·max μ, so both dense solves keep the same factors.
        m = _ec_plate(3)
        σ = [0.0, 0.0, 1e5]
        nf = length(m._freeDOFs)
        r = solve_buckling!(m, σ; n = nf)
        μ = _ec_pencil_mu(m, assemble_geometric_stiffness(m, σ))
        μcut = 1e-10 * maximum(abs, μ)                              # 0066 §2.4: relative to the spectral radius
        @test length(r.load_factors) < nf
        @test r.count == length(r.load_factors)
        @test isapprox(r.bound, 1 / μcut; rtol = 1e-8)              # the cutoff; two dense solves of one matrix
        @test r.count == count(x -> 0 < x < r.bound, 1 ./ filter(>(0), μ))
        @test (r.count, r.count) == _ec_pencil_inertia(m, assemble_geometric_stiffness(m, σ), r.bound)
    end

    @testset "pencil buckling (σ): a plate in tension, count from the inertia" begin
        # Critic of piece 0 (24 Dec 2026): in tension the dense solve returns round-off factors
        # (1e16 and up, register A-782; their removal is piece 1, T6a). The count must be the
        # true one, 0, not the number returned: count < length(load_factors) exposes them.
        for σ in ([1e5, 1e5, 0.0], [1e5, 0.0, 0.0]), n in (1, 2, 4, 8)
            m = _ec_plate(4)
            r = solve_buckling!(m, σ; n = n)
            isfinite(r.bound) || continue                          # (Inf, 0): nothing returned
            @test (r.count, r.count) == _ec_pencil_inertia(m, assemble_geometric_stiffness(m, σ), r.bound)
            @test r.count == 0
        end
    end

    @testset "pencil buckling (σ): no positive factor gives (Inf, 0)" begin
        m = _ec_plate(3)
        r = @test_logs (:warn, r"No valid buckling modes") solve_buckling!(m, [0.0, 0.0, 0.0]; n = 2)
        @test length(r.load_factors) == 0
        @test r.bound == Inf
        @test r.count == 0
        # shell-only, transverse load only: no membrane force, K_G = 0, no factor (0067 D-6:
        # critical_load_factor reads isempty(load_factors), not the dropped n_modes)
        mp = _ec_plate(3; loads = nodes -> Asap.AbstractLoad[NodeForce(nodes[6], [0.0, 0.0, -1e3])])
        @test (@test_logs (:warn, r"No valid buckling modes") critical_load_factor(mp)) == Inf
    end

    @testset "exact frame solve: count against a larger solve" begin
        m = _ec_pinned()
        r = solve_buckling!(m; n = 2)
        r6 = solve_buckling!(_ec_pinned(); n = 6)
        @test isfinite(r.bound)
        @test r.load_factors[end] < r.bound <= r.load_factors[end] * (1 + 2 * _EC_RTOL)   # at most λ_n(1 + 2·rtol)
        @test r6.load_factors[end] >= r.bound                       # r6 reaches past the bound
        @test r.count == count(<(r.bound), r6.load_factors)
        @test r.count == 2
        @test r.count == _ec_frame_count_exact(m, r.bound)              # the exact inertia
    end

    @testset "exact frame solve: a double root is counted whole" begin
        m = _ec_pinned(; Iz = 1.5e-5, Iy = 1.5e-5)
        r = solve_buckling!(m; n = 1)
        r4 = solve_buckling!(_ec_pinned(; Iz = 1.5e-5, Iy = 1.5e-5); n = 4)
        @test abs(r4.load_factors[2] - r4.load_factors[1]) <= 1e-10 * r4.load_factors[1]
        @test r.count == 2
        @test r.count == count(<(r.bound), r4.load_factors)
        @test r.count == _ec_frame_count_exact(m, r.bound)
    end

    @testset "exact frame solve: nothing compressed gives (Inf, 0)" begin
        m = _ec_pinned(; P = -1e5)                                  # tension
        r = @test_logs (:warn, r"No valid buckling modes") solve_buckling!(m; n = 2)
        @test length(r.load_factors) == 0
        @test r.bound == Inf
        @test r.count == 0
    end

    # 0066 §5.2, §5.3 row "Singular lumped mass: both accept" (approved by the user 22 Dec
    # 2026): with a singular mass the pencil has r finite eigenvalues, r the reduced DOFs with
    # mass, and the sparse solve returns them. Only n_modes > r is an ArgumentError naming r
    # and the massless DOFs. This replaces 0067 U-e's interim 1.0 refusal of any singular mass.
    # A cantilever of two members, the outer one massless (ρ = 0): the tip's six DOFs carry
    # no mass in either formulation, so r = 6 (the middle node). The oracle is independent:
    # the dense pencil of the Schur complement of K on the massive DOFs, (K_mm − K_ms K_ss⁻¹ K_sm,
    # M_mm), whose eigenvalues are the finite ones of (K, M).
    @testset "U-e (0066 §5.2): a singular mass gives its r modes; n_modes > r is an ArgumentError" begin
        sec(ρ) = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 1e-4, J = 2e-5, ρ = ρ)
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([2.0, 0.0, 0.0], :free); c = Node([4.0, 0.0, 0.0], :free)
        m = Model([a, b, c], [Element(a, b, sec(7850.0)), Element(b, c, sec(0.0))],
                  AbstractLoad[NodeForce(c, [0.0, 0.0, -1.0])])
        process!(m)
        f = m._freeDOFs
        for mt in (MASS_LUMPED, MASS_CONSISTENT)
            Mg = assemble_mass_matrix(m; type = mt)
            K = Matrix(m.S[f, f]); M = Matrix(Mg[f, f])
            s = [i for i in axes(M, 1) if all(iszero, view(M, :, i))]   # massless
            mm = setdiff(axes(M, 1), s)
            @test f[s] == [13, 14, 15, 16, 17, 18] && length(mm) == 6
            Kc = K[mm, mm] - K[mm, s] * (K[s, s] \ K[s, mm])
            E = eigen(Symmetric((Kc + Kc') / 2), Symmetric(M[mm, mm]))
            for n in (7, 12)
                @test_throws ArgumentError modal_analysis(m; n_modes = n, mass_type = mt)
                @test_throws "only 6 of the 12 free DOFs carry mass" modal_analysis(m; n_modes = n, mass_type = mt)
                @test_throws "massless: global DOFs [13, 14, 15, 16, 17, 18]" modal_analysis(m; n_modes = n, mass_type = mt)
            end
            r3 = modal_analysis(m; n_modes = 3, mass_type = mt)
            @test isapprox(r3.omegas .^ 2, E.values[1:3]; rtol = 1e-10)
            @test r3.count == count(<(r3.bound), E.values) && isfinite(r3.bound)
            r6 = modal_analysis(m; n_modes = 6, mass_type = mt)          # n_modes = r
            @test isapprox(r6.omegas .^ 2, E.values; rtol = 1e-10)
            @test r6.count == 6 && r6.bound == Inf                       # every finite mode found
            @test all(i -> isapprox(dot(r6.mode_shapes[:, i], Mg * r6.mode_shapes[:, i]), 1; rtol = 1e-10), 1:6)
            @test length(natural_frequencies(m; n_modes = 1, mass_type = mt)) == 1
            # participation: total = Σ over the r dense modes of Γ², φ on all free DOFs
            # (φ_s = −K_ss⁻¹ K_sm φ_m), M-normal, Γ = φᵀ (M R)_f, R the rigid translations
            Φ = zeros(length(f), 6)
            Φ[mm, :] = E.vectors
            Φ[s, :] = -(K[s, s] \ (K[s, mm] * E.vectors))
            Φ ./= sqrt.(sum(Φ .* (M * Φ); dims = 1))
            R = zeros(m.nDOFs, 3)
            for nd in m.nodes, k in 1:3
                R[nd.globalID[k], k] = 1.0
            end
            total_dense = vec(sum((transpose(Φ) * (Mg * R)[f, :]) .^ 2; dims = 1))
            @test isapprox(modal_participation(m, r6).total, total_dense; rtol = 1e-10)
        end
        # the same cantilever with both members massive: no refusal, 12 modes
        a2 = Node([0.0, 0.0, 0.0], :fixed); b2 = Node([2.0, 0.0, 0.0], :free); c2 = Node([4.0, 0.0, 0.0], :free)
        m2 = Model([a2, b2, c2], [Element(a2, b2, sec(7850.0)), Element(b2, c2, sec(7850.0))],
                   AbstractLoad[NodeForce(c2, [0.0, 0.0, -1.0])])
        process!(m2)
        for mt in (MASS_LUMPED, MASS_CONSISTENT)
            ω = modal_analysis(m2; n_modes = 12, mass_type = mt).omegas
            @test length(ω) == 12 && issorted(ω) && all(>(0), ω)
        end
        # n_modes = 13 > the 12 free DOFs: F-2's refusal, which comes first
        @test_throws "12 free DOFs" modal_analysis(m; n_modes = 13)
    end
    @testset "critic A1/B1: eigenvalues past the resolution are refused, never dropped from the certificate" begin
        # a 10 m cantilever with a 0.1 m tip element (consistent mass, positive definite, so all
        # 12 free-DOF eigenvalues are finite). Tip density 1e-6: λ₁₂/λ₁ ≈ 1.8e18, past the
        # solve's resolution 1/(16ε) ≈ 2.8e14; density 1: ≈ 1.8e12, within it. The oracle is the
        # exact (256-bit) count and the spectrum bisected from it. Before the fix, n = 6 gave
        # bound Inf over 12 finite eigenvalues and n = 12 a BoundsError.
        function tip(ρ2)
            s1 = Section(; A = 0.01, E = 2e11, G = 8e10, Iz = 1e-4, Iy = 1e-4, J = 2e-5, ρ = 7850.0)
            s2 = Section(; A = 0.01, E = 2e11, G = 8e10, Iz = 1e-4, Iy = 1e-4, J = 2e-5, ρ = ρ2)
            a, b, c = Node([0.0, 0, 0], :fixed), Node([10.0, 0, 0], :free), Node([10.1, 0, 0], :free)
            m = Model([a, b, c], [Element(a, b, s1), Element(b, c, s2)], AbstractLoad[]); process!(m)
            f = m._freeDOFs
            return m, Matrix(m.S)[f, f], Matrix(Asap.assemble_mass_matrix(m; type = MASS_CONSISTENT))[f, f]
        end
        for (ρ2, resolved) in ((1e-6, false), (1.0, true))
            m, K, M = tip(ρ2)
            λo = _ec_exact_spectrum(K, M)
            @test length(λo) == _ec_exact_count(K, M, 1e40) == 12
            @test (λo[end] / λo[1] < 1 / (16eps())) == resolved
            r = modal_analysis(m; n_modes = 6, mass_type = MASS_CONSISTENT)
            @test isfinite(r.bound)
            @test r.count == _ec_exact_count(K, M, r.bound) == 6
            @test isapprox(r.omegas .^ 2, λo[1:6]; rtol = 1e-8)
            if resolved
                r = modal_analysis(m; n_modes = 12, mass_type = MASS_CONSISTENT)
                @test (r.bound, r.count) == (Inf, 12)
                @test isapprox(r.omegas .^ 2, λo; rtol = 1e-8)
            else
                err = try
                    modal_analysis(m; n_modes = 12, mass_type = MASS_CONSISTENT); nothing
                catch e
                    e
                end
                @test err isa AsapAnalysisError && err.kind === :nonconvergence
                @test err isa AsapAnalysisError && keys(err.data) == (:reason, :found, :counted, :bound)
                @test err isa AsapAnalysisError && err.data.reason === :unresolved
            end
        end
    end
end
