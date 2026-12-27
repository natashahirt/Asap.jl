#=
Modal analysis: known answers and exact properties
==================================================

What Asap provides (src/Dynamics/mass.jl, modal.jl)
- Three frame mass matrices: MASS_CONSISTENT (cubic-Hermite consistent
  translational mass + consistent rotary inertia, the default),
  MASS_CONSISTENT_NO_ROTATION (consistent translational mass only, i.e. the
  Euler–Bernoulli consistent mass; frames only) and MASS_LUMPED
  (ρAL/2 per node per translation plus ρIL/2 per node per rotation).
  MASS_LUMPED_NO_ROTATION was deleted (register A-21): zero mass on every
  rotational DOF, so the dense Cholesky-based eigensolve failed on any frame.
- modal_analysis solves K φ = ω² M φ densely on the free DOFs and
  mass-normalises φ.

Models. All beams lie along global X and are restrained to bend in the XZ plane
(free DOFs uz, θy; axial and out-of-plane DOFs fixed so that no axial or
torsional mode interleaves with the bending modes). With Asap's default roll
angle Ψ = π/2, a member along X has local y = global Z, so this bending uses
Iz (K.jl: I3 = Iz with local v/θz). The sections use Iz ≠ Iy so that using the
wrong inertia would move every frequency by √(Iz/Iy).

Closed forms (Euler–Bernoulli beam, m̄ = ρA):
    ωₙ = (βₙL)² √(EI / (m̄ L⁴))
  simply supported: sin βL = 0 → βₙL = nπ;
  cantilever:       cos βL cosh βL = −1.
ENGINEERING JUDGMENT: the characteristic equations follow from separating
EI w'''' + m̄ ẅ = 0 with w(0)=w'(0)=0, w''(L)=w'''(L)=0 (cantilever) and
w=w''=0 at both ends (simply supported). The cantilever roots are computed in
the test by bisection; the tabulated values 1.8751, 4.6941, 7.8548 (as given
in Blevins, Formulas for Natural Frequency and Mode Shape, Table 8-1, and
Clough & Penzien, Dynamics of Structures, §18) are checked against those roots
but were not read from the source here.

Rotary inertia (Rayleigh beam), simply supported, exact:
    EI w'''' + m̄ ẅ − ρI ẅ'' = 0, w = sin(kx) e^{iωt}, k = nπ/L
    ⇒ EI k⁴ − m̄ω² − ρI k² ω² = 0 ⇒ ω² = EI k⁴ / (m̄ + ρI k²).
ENGINEERING JUDGMENT (derived here; Rayleigh-beam equation as in Han, Benaroya
& Wei, J. Sound Vib. 225(5), 1999). The I in the rotary term is the inertia of
the bending plane, the same I as in the stiffness term.

Tolerances (stated before the runs)
- Closed-form convergence: cubic Hermite elements give eigenvalue errors of
  O(h⁴). The error must be positive (Rayleigh–Ritz upper bound for a conforming
  stiffness with consistent mass), must fall at every refinement, and the
  observed order between n = 8 and 16 must lie in [3.7, 4.3]. At n = 32 the
  first three frequencies must be within 1e-5 (the h⁴ error estimate from the
  coarser meshes is ~3e-6 for mode 3).
- Lumped mass converges at O(h²) with no bound direction guaranteed; required:
  error falls at every refinement and is below 2e-4 at n = 32 for modes 1–3.
- Exact relations (scaling, orthogonality, mirror symmetry) compare two dense
  eigensolves of matrices that are exact scalings / reflections of each other.
  Forward error is of order cond·eps with cond = ω²_max/ω²_min ≲ 1e7 here, so
  RTOL = 1e-9. Every planted defect in the mutation table moves these by ≥1e-4.
=#

using Test
using Asap
using Asap: MASS_CONSISTENT_NO_ROTATION, assemble_mass_matrix   # internal (0067: not exported)
using LinearAlgebra
using Unitful

const _DX_E = 200e9      # Pa
const _DX_G = 77e9       # Pa
const _DX_ρ = 7850.0     # kg/m³
const _DX_A = 1.0e-2     # m²
const _DX_IX = 1.0e-4    # m⁴ (governs the XZ-plane bending used below)
const _DX_IY = 4.0e-5    # m⁴ (deliberately different)
const _DX_J = 1.0e-4     # m⁴
const _DX_RTOL = 1e-9

_dx_section(; E = _DX_E, ρ = _DX_ρ, A = _DX_A, Iz = _DX_IX, Iy = _DX_IY) =
    Section(; A = A, E = E, G = _DX_G, Iz = Iz, Iy = Iy, J = _DX_J,
            ρ = ustrip(u"kg/m^3", ρ * u"kg/m^3"))

"""Beam along X with `n` elements, bending in the XZ plane (uz, θy free).
`bc` = :cant (x = 0 clamped) or :ss (uz fixed at both ends)."""
function _dx_beam(n, L, bc; sec = _dx_section())
    nodes = Node[]
    for i in 0:n
        dofs = [false, false, true, false, true, false]
        if i == 0
            dofs = bc == :cant ? fill(false, 6) : [false, false, false, false, true, false]
        elseif i == n && bc == :ss
            dofs = [false, false, false, false, true, false]
        end
        push!(nodes, Node(ustrip.(u"m", [i * L / n * u"m", 0.0u"m", 0.0u"m"]), dofs))
    end
    els = [Element(nodes[i], nodes[i+1], sec) for i in 1:n]
    model = Model(nodes, els, NodeForce[])
    process!(model)
    return model
end

"""Roots of cos z cosh z = −1, one within 0.5 of each zero (k−½)π of cos z (k = 1..m),
by bisection to machine precision. The sign change across each bracket is asserted."""
function _dx_cantilever_roots(m)
    f(z) = cos(z) * cosh(z) + 1
    roots = Float64[]
    for k in 1:m
        a, b = (k - 0.5) * π - 0.5, (k - 0.5) * π + 0.5
        @assert sign(f(a)) != sign(f(b))
        for _ in 1:200
            c = (a + b) / 2
            sign(f(c)) == sign(f(a)) ? (a = c) : (b = c)
        end
        push!(roots, (a + b) / 2)
    end
    return roots
end

_dx_omegas(model, type, nm) = modal_analysis(model; n_modes = nm, mass_type = type).omegas

@testset "Modal: closed forms and exact properties" begin

    L = 10.0
    m̄ = _DX_ρ * _DX_A
    ω_unit = sqrt(_DX_E * _DX_IX / (m̄ * L^4))
    βL_cant = _dx_cantilever_roots(3)
    βL_ss = [π, 2π, 3π]
    meshes = (2, 4, 8, 16, 32)

    @testset "cantilever βL roots match the tabulated constants" begin
        @test all(abs.(βL_cant .- [1.8751, 4.6941, 7.8548]) .< 5e-5)
        # the residual of the characteristic equation, relative to cosh(βL)
        @test all(abs.(cos.(βL_cant) .* cosh.(βL_cant) .+ 1) ./ cosh.(βL_cant) .< 1e-12)
    end

    for (bc, βL) in ((:cant, βL_cant), (:ss, βL_ss))
        @testset "Euler–Bernoulli $bc beam, consistent mass: upper bound, O(h⁴)" begin
            ω_exact = βL .^ 2 .* ω_unit
            errs = [(_dx_omegas(_dx_beam(n, L, bc), MASS_CONSISTENT_NO_ROTATION, 3) ./ ω_exact .- 1)
                    for n in meshes]
            println("Modal $bc (MASS_CONSISTENT_NO_ROTATION), ω_FE/ω_exact − 1, modes 1..3:")
            for (n, e) in zip(meshes, errs)
                println("  n = ", lpad(n, 2), ": ", join(map(x -> string(round(x, sigdigits = 4)), e), "  "))
            end
            for mode in 1:3
                e = [errs[k][mode] for k in eachindex(meshes)]
                @test all(e .> 0)                       # converges from above
                @test all(diff(e) .< 0)                 # monotonically
                order = log2(e[3] / e[4])               # n = 8 → 16
                @test 3.7 <= order <= 4.3
                @test e[end] < 1e-5                     # n = 32
            end
        end
    end

    @testset "Rayleigh SS beam: consistent rotary inertia, Iz = Iy" begin
        # Stocky beam (r/L = 0.05) so rotary inertia lowers mode 3 by ~9.5 %.
        Lr = 2.0
        sec = _dx_section(Iz = 1.0e-4, Iy = 1.0e-4)
        k = (1:3) .* π ./ Lr
        ω_R = sqrt.(_DX_E * 1.0e-4 .* k .^ 4 ./ (_DX_ρ * _DX_A .+ _DX_ρ * 1.0e-4 .* k .^ 2))
        ω_EB = sqrt.(_DX_E * 1.0e-4 .* k .^ 4 ./ (_DX_ρ * _DX_A))
        @test ω_R[3] / ω_EB[3] < 0.95   # the reference really differs from Euler–Bernoulli
        errs = [(_dx_omegas(_dx_beam(n, Lr, :ss; sec), MASS_CONSISTENT, 3) ./ ω_R .- 1)
                for n in meshes]
        println("Rayleigh SS (MASS_CONSISTENT, Iz = Iy), ω_FE/ω_R − 1:")
        for (n, e) in zip(meshes, errs)
            println("  n = ", lpad(n, 2), ": ", join(map(x -> string(round(x, sigdigits = 4)), e), "  "))
        end
        for mode in 1:3
            e = [errs[j][mode] for j in eachindex(meshes)]
            @test all(e .> 0)
            @test all(diff(e) .< 0)
            @test e[end] < 1e-5
        end
    end

    @testset "Rayleigh SS beam: rotary inertia uses the bending plane's I (Iz ≠ Iy)" begin
        # Bending in XZ uses Iz for stiffness; the rotary inertia must be ρ·Iz too.
        Lr = 2.0
        for (Iz, Iy) in ((1.0e-4, 2.5e-5), (2.5e-5, 1.0e-4))
            sec = _dx_section(; Iz, Iy)
            k = (1:3) .* π ./ Lr
            ω_R = sqrt.(_DX_E * Iz .* k .^ 4 ./ (_DX_ρ * _DX_A .+ _DX_ρ * Iz .* k .^ 2))
            model = _dx_beam(32, Lr, :ss; sec)
            e_lumped = _dx_omegas(model, MASS_LUMPED, 3) ./ ω_R .- 1
            e_cons = _dx_omegas(model, MASS_CONSISTENT, 3) ./ ω_R .- 1
            println("Rayleigh SS n = 32, Iz = $Iz, Iy = $Iy: lumped ", round.(e_lumped, sigdigits = 3),
                    "  consistent ", round.(e_cons, sigdigits = 3))
            # MASS_LUMPED puts ρ·Iz·L/2 on θy for this plane: converges to ω_R.
            @test all(abs.(e_lumped) .< 2e-4)
            # Regression: before the fix the consistent rotary terms used the other
            # plane's I and converged to the wrong limit (errors of 0.9-7.6 % here).
            @test all(abs.(e_cons) .< 1e-5)
        end
    end

    @testset "Consistent rotary inertia: each plane uses its own I (K.jl pairing)" begin
        # K.jl pairs I3 = Iz with v/θz (DOFs 2,6,8,12) and I2 = Iy with w/θy
        # (DOFs 3,5,9,11). The rotary part of the consistent mass is
        # ρI/(30L)·[36 3L −36 3L; 3L 4L² −3L −L²; −36 −3L 36 −3L; 3L −L² −3L 4L²]
        # in the v/θz plane (ρI·∫N'ᵢN'ⱼ dx over the cubic-Hermite slopes), with the
        # coupling signs flipped in the w/θy plane. Fails on the swapped code.
        L = 1.7; ρ = 7850.0; A = 0.01; I = 1.0e-4
        Mrot(I2, I3) = Asap.local_mass_consistent!(zeros(12, 12), A, 0.0, I2, I3, ρ, L) .-
                       Asap.local_mass_consistent!(zeros(12, 12), A, 0.0, 0.0, 0.0, ρ, L)
        v = [2, 6, 8, 12]; w = [3, 5, 9, 11]
        M3 = Mrot(0.0, I)    # I3 only
        M2 = Mrot(I, 0.0)    # I2 only
        @test all(M3[w, :] .== 0) && all(M3[:, w] .== 0)
        @test all(M2[v, :] .== 0) && all(M2[:, v] .== 0)
        Bv = ρ * I / (30L) .* [36 3L -36 3L; 3L 4L^2 -3L -L^2; -36 -3L 36 -3L; 3L -L^2 -3L 4L^2]
        Bw = ρ * I / (30L) .* [36 -3L -36 -3L; -3L 4L^2 3L -L^2; -36 3L 36 3L; -3L -L^2 3L 4L^2]
        @test isapprox(M3[v, v], Bv; rtol = 1e-13)
        @test isapprox(M2[w, w], Bw; rtol = 1e-13)
    end

    @testset "Lumped mass (with rotary inertia): convergence to the Rayleigh SS beam" begin
        Lr = 2.0
        sec = _dx_section(Iz = 1.0e-4, Iy = 1.0e-4)
        k = (1:3) .* π ./ Lr
        ω_R = sqrt.(_DX_E * 1.0e-4 .* k .^ 4 ./ (_DX_ρ * _DX_A .+ _DX_ρ * 1.0e-4 .* k .^ 2))
        errs = [(_dx_omegas(_dx_beam(n, Lr, :ss; sec), MASS_LUMPED, 3) ./ ω_R .- 1)
                for n in (4, 8, 16, 32)]
        println("Rayleigh SS (MASS_LUMPED), ω_FE/ω_R − 1:")
        for (n, e) in zip((4, 8, 16, 32), errs)
            println("  n = ", lpad(n, 2), ": ", join(map(x -> string(round(x, sigdigits = 4)), e), "  "))
        end
        for mode in 1:3
            e = abs.([errs[j][mode] for j in 1:4])
            @test all(diff(e) .< 0)
            @test e[end] < 2e-4
        end
    end

    @testset "Exact scaling ω ∝ √(E/ρ) and ω ∝ 1/L²" begin
        base = _dx_omegas(_dx_beam(8, L, :cant), MASS_CONSISTENT, 4)
        # E × 4, ρ / 9 → ω × 6 (holds for every mass type: K ∝ E, M ∝ ρ)
        scaled = _dx_omegas(_dx_beam(8, L, :cant; sec = _dx_section(E = 4_DX_E, ρ = _DX_ρ / 9)),
                            MASS_CONSISTENT, 4)
        @test norm(scaled .- 6 .* base) / norm(6 .* base) < _DX_RTOL
        # L × 2 at fixed topology and section → ω / 4. Exact only without rotary
        # inertia: the Rayleigh term ρIk² / m̄ depends on (r/L)², so it is not
        # length-invariant (that it is not is checked too).
        b0 = _dx_omegas(_dx_beam(8, L, :cant), MASS_CONSISTENT_NO_ROTATION, 4)
        b2 = _dx_omegas(_dx_beam(8, 2L, :cant), MASS_CONSISTENT_NO_ROTATION, 4)
        @test norm(4 .* b2 .- b0) / norm(b0) < _DX_RTOL
        r2 = _dx_omegas(_dx_beam(8, 2L, :cant), MASS_CONSISTENT, 4)
        @test norm(4 .* r2 .- base) / norm(base) > 1e-5
    end

    @testset "Mode orthogonality ΦᵀMΦ = I, ΦᵀKΦ = diag(ω²)" begin
        for type in (MASS_CONSISTENT, MASS_CONSISTENT_NO_ROTATION, MASS_LUMPED)
            model = _dx_beam(8, L, :cant)
            res = modal_analysis(model; n_modes = 6, mass_type = type)
            Φ = res.mode_shapes
            M = Matrix(assemble_mass_matrix(model; type = type))
            K = Matrix(model.S)
            @test maximum(abs, Φ' * M * Φ - I) < _DX_RTOL
            @test maximum(abs, Φ' * K * Φ - Diagonal(res.omegas .^ 2)) / maximum(res.omegas)^2 < _DX_RTOL
        end
    end
end

# -----------------------------------------------------------------------------
# Symmetric portal: every non-degenerate mode is symmetric or antisymmetric
# -----------------------------------------------------------------------------

"""Portal in the XZ plane: columns at x = 0 and x = W (height h), beam at z = h.
Each member has `n` elements. Free DOFs ux, uz, θy; bases clamped. Returns
(model, nodes). Optional `loads(nodes)` returns the load list."""
function _dx_portal(n; W = 6.0, h = 4.0, loads = nodes -> NodeForce[],
                    sec_col = _dx_section(), sec_beam = _dx_section(Iz = 2.0e-4, Iy = 5.0e-5))
    inpl = [true, false, true, false, true, false]
    pt(x, z) = [x * u"m", 0.0u"m", z * u"m"]
    left = [Node(ustrip.(u"m", pt(0.0, i * h / n)), i == 0 ? fill(false, 6) : copy(inpl)) for i in 0:n]
    right = [Node(ustrip.(u"m", pt(W, i * h / n)), i == 0 ? fill(false, 6) : copy(inpl)) for i in 0:n]
    beam_int = [Node(ustrip.(u"m", pt(i * W / n, h)), copy(inpl)) for i in 1:n-1]
    nodes = vcat(left, right, beam_int)
    beam = vcat(left[end], beam_int, right[end])
    els = vcat([Element(left[i], left[i+1], sec_col) for i in 1:n],
               [Element(right[i], right[i+1], sec_col) for i in 1:n],
               [Element(beam[i], beam[i+1], sec_beam) for i in 1:n])
    model = Model(nodes, els, loads(nodes))
    process!(model)
    return model, nodes
end

"""Mirror operator about x = W/2 on the full DOF vector: node at (x, z) ↔ (W − x, z),
(ux, uy, uz, θx, θy, θz) → (−ux, uy, uz, θx, −θy, −θz) (rotations are axial vectors)."""
function _dx_mirror(model, nodes; W = 6.0)
    S = zeros(model.nDOFs, model.nDOFs)
    pos(nd) = collect(nd.position)  # m
    sgn = [-1.0, 1.0, 1.0, 1.0, -1.0, -1.0]
    for nd in nodes
        p = pos(nd)
        partner = only(filter(q -> norm(pos(q) - [W - p[1], p[2], p[3]]) < 1e-9, nodes))
        for d in 1:6
            S[nd.globalID[d], partner.globalID[d]] = sgn[d]
        end
    end
    return S
end

@testset "Symmetric portal: mode symmetry" begin
    model, nodes = _dx_portal(4)
    S = _dx_mirror(model, nodes)
    @test S * S ≈ I
    res = modal_analysis(model; n_modes = 6, mass_type = MASS_CONSISTENT)
    # distinct frequencies (else a mode need not be ±symmetric)
    @test minimum(diff(res.omegas)) / res.omegas[end] > 1e-3
    signs = Float64[]
    for i in 1:length(res.omegas)
        φ = res.mode_shapes[:, i]
        s = sign(dot(S * φ, φ))
        push!(signs, s)
        @test norm(S * φ - s * φ) / norm(φ) < _DX_RTOL
    end
    # Mode 1 is the antisymmetric sway mode: equal top lateral displacements.
    @test signs[1] == -1
    top_l, top_r = nodes[5], nodes[10]
    φ1 = res.mode_shapes[:, 1]
    @test abs(φ1[top_l.globalID[1]]) > 0
    @test abs(φ1[top_l.globalID[1]] - φ1[top_r.globalID[1]]) / abs(φ1[top_l.globalID[1]]) < _DX_RTOL
    println("Portal modes: ω = ", round.(res.omegas, sigdigits = 5), ", mirror parity = ", Int.(signs))
end

@testset "Modal: no silent fallback (F-2)" begin
    # Before F-2, both cases returned other or fewer modes with a @warn.
    m = _dx_beam(4, 10.0, :cant)                   # 8 free DOFs (uz, θy at 4 nodes)
    @test_throws ArgumentError modal_analysis(m; n_modes = 9)
    @test_throws ArgumentError modal_analysis(m; n_modes = 0)
    @test length(modal_analysis(m; n_modes = 8).omegas) == 8
    # A free-free beam (uz, θy free at every node): two rigid-body modes, ω² = 0.
    nodes = [Node(ustrip.(u"m", [i * 2.5u"m", 0.0u"m", 0.0u"m"]), [false, false, true, false, true, false]) for i in 0:4]
    ff = Model(nodes, [Element(nodes[i], nodes[i+1], _dx_section()) for i in 1:4], NodeForce[])
    process!(ff)
    err = try modal_analysis(ff; n_modes = 3); nothing catch e; e end
    @test err isa AsapAnalysisError && err.kind === :mechanism
end
