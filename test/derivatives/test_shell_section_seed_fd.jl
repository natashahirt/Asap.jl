#=
Shell section seeds against central finite differences of the rebuilt model
==========================================================================

A thickness or modulus derivative of an isotropic slab enters Asap as a `shells` seed on
the section fields (`iso_seed`: dA = A/t, dD = 3D/t, dAs = As/t, dm = m/t, dI = 3I/t per
unit dt; dA = A/E, dD = D/E, dAs = As/E per unit dE) and, when the slab's self-weight is
one of the loads, as a `loads` seed on that `AreaLoad`: p = −ρ·g·t, so dp/dt = −ρ·g
(Asap makes no self-weight; the caller builds the load and seeds it, proposal 0038).
Each tangent here is checked against a central difference of the whole model rebuilt
at t ± h (section and self-weight load rebuilt), so a dependence on t that the seed
misses would show. `ShellTri3` reads only A, B, D, As (stiffness, resultant rows) and
m, S, I (mass); `t` only in `stress` and `volume`, which have no tangent.

Model: cantilever plate 2.0 × 1.5 m on an 8 × 6 grid (h_e = 0.25 m), t = 0.25 m, so
h_e/t = 1 and transverse shear is a large part of the deflection (thick-plate regime;
the shear stiffness As carries its own seed). Loads: self-weight (dominant) and a small
in-plane tip force (membrane rows non-zero).

Checks (central FD, relative step 1e-5; truncation O(h²) ≈ 1e-10, round-off
~1e-16·cond/h; tolerances ENGINEERING JUDGMENT): displacements, recovered moment and
shear rows (`demand_tangent`), the first eigenvalues (`modal_tangent`, consistent and
lumped mass), the condensed floor stiffness (`condense_floor_tangent`). Then the
negative checks: dropping the load seed, or the dm seed in the modal case, breaks the
match, so the tests can fail.
=#

using Test, Asap, ForwardDiff, LinearAlgebra
using Asap: solve!   # internal (0067: not exported)

const _SF_G = 9.80665
const _SF_RHO = 2400.0
const _SF_STEP = 1e-5
const _SF_RTOL = 1e-6

function _sf_model(; t = 0.25, E = 30e9)
    nx, ny = 8, 6
    g = [Node([2.0 * (i - 1) / nx, 1.5 * (j - 1) / ny, 0.0], i == 1 ? :fixed : :free)
         for i in 1:(nx + 1), j in 1:(ny + 1)]
    sec = ShellSection(; t = t, E = E, ν = 0.2, ρ = _SF_RHO)
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b, c), sec), ShellTri3((a, c, d), sec))
    end
    sw = AreaLoad(shells, -_SF_RHO * _SF_G * t)            # self-weight, the caller's load
    loads = Asap.AbstractLoad[sw, NodeForce(g[end, end], [4.0e3, 1.0e3, 0.0])]
    m = Model(vec(g), shells, loads)
    solve!(m)
    return m, shells, sw
end

const _SF_ROWS_Q = (:Mxx, :Myy, :Mxy, :Qxz, :Qyz, :Nxx, :Nxy)

function _sf_UD(m)
    f = factor_stiffness(m)
    basis = [m.loads]
    U = solve(f, load_matrix(m, f, basis))
    rows = [RecoveryRow(q, e, 0, 0.0) for e in (1, 2, 13, 47) for q in _SF_ROWS_Q]
    rm = recovery_map(m, f, rows, basis)
    return f, basis, U, rm, demands!(zeros(length(rows), 1), rm, f, U)
end

_sf_fd(F, p) = (h = _SF_STEP * p; (F(p + h) .- F(p - h)) ./ (2h))
_relerr(a, b) = norm(a .- b) / norm(b)

@testset "shell section seeds vs FD of the rebuilt model" begin
    t0, E0 = 0.25, 30e9
    m, shells, sw = _sf_model()
    sec = shells[1].section
    seed_t = ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in shells],
                           loads = [sw => -_SF_RHO * _SF_G])
    seed_t_noload = ParameterSeed(shells = [s => iso_seed(sec; dt = 1.0) for s in shells])
    seed_E = ParameterSeed(shells = [s => iso_seed(sec; dE = 1.0, E = E0) for s in shells])
    seeds = [seed_t, seed_E, seed_t_noload]

    f, basis, U, rm, D = _sf_UD(m)
    dU = displacement_tangent(m, f, U, basis, seeds)
    dD = demand_tangent(m, f, rm, U, dU, basis, seeds)

    Ufd_t = _sf_fd(t -> (mm = _sf_model(t = t)[1]; _sf_UD(mm)[3]), t0)
    Dfd_t = _sf_fd(t -> (mm = _sf_model(t = t)[1]; _sf_UD(mm)[5]), t0)
    Ufd_E = _sf_fd(E -> (mm = _sf_model(E = E)[1]; _sf_UD(mm)[3]), E0)
    Dfd_E = _sf_fd(E -> (mm = _sf_model(E = E)[1]; _sf_UD(mm)[5]), E0)

    @testset "the self-weight load term is a large part of the thickness derivative" begin
        @test norm(dU[:, 1, 1] .- dU[:, 1, 3]) > 0.5 * norm(dU[:, 1, 1])
    end

    @testset "thickness: displacements, moments and shears" begin
        @test _relerr(dU[:, 1, 1], Ufd_t[:, 1]) < _SF_RTOL
        @test _relerr(dD[:, 1, 1], Dfd_t[:, 1]) < _SF_RTOL
        # moment and shear rows each, not only the norm
        for (k, q) in enumerate(_SF_ROWS_Q), e in 0:3
            r = 7e + k
            @test isapprox(dD[r, 1, 1], Dfd_t[r, 1]; rtol = 1e-5, atol = 1e-6 * norm(Dfd_t))
        end
    end

    @testset "modulus: displacements, moments and shears" begin
        @test _relerr(dU[:, 1, 2], Ufd_E[:, 1]) < _SF_RTOL
        # Closed forms: E scales every element stiffness alike and the loads do not depend
        # on E, so u ∝ 1/E (dU/dE = −U/E) and the resultants (stiffness × u) do not move
        # (dD/dE = 0; the FD shows 4e-14 of round-off against |D|/E = 7e-7).
        @test _relerr(dU[:, 1, 2], -U[:, 1] ./ E0) < 1e-10
        @test norm(dD[:, 1, 2]) < 1e-10 * norm(D) / E0
        @test norm(dD[:, 1, 2] .- Dfd_E[:, 1]) < _SF_RTOL * norm(D) / E0
    end

    @testset "dropping the load seed breaks the match (the test can fail)" begin
        @test _relerr(dU[:, 1, 3], Ufd_t[:, 1]) > 0.1
        @test _relerr(dD[:, 1, 3], Dfd_t[:, 1]) > 0.1
    end

    @testset "modal eigenvalues ($(type))" for type in (MASS_CONSISTENT, MASS_LUMPED)
        r = modal_analysis(m; n_modes = 5, mass_type = type)
        dλ = modal_tangent(m, r, 1:3, [seed_t_noload, seed_E])     # eigenvalues take no load seed
        λfd_t = _sf_fd(t -> modal_analysis(_sf_model(t = t)[1]; n_modes = 5, mass_type = type).omegas[1:3] .^ 2, t0)
        λfd_E = _sf_fd(E -> modal_analysis(_sf_model(E = E)[1]; n_modes = 5, mass_type = type).omegas[1:3] .^ 2, E0)
        @test _relerr(dλ[:, 1], λfd_t) < _SF_RTOL
        @test _relerr(dλ[:, 2], λfd_E) < _SF_RTOL
        # without dm and dI the mass term is missing: the match breaks
        st = iso_seed(sec; dt = 1.0)
        nomass = ParameterSeed(shells = [s => (; A = st.A, D = st.D, As = st.As) for s in shells])
        @test _relerr(modal_tangent(m, r, 1:3, [nomass])[:, 1], λfd_t) > 0.1
    end

    @testset "floor condensation" begin
        function floor(t; E = E0)
            g = [Node([1.5 * (i - 1), 1.0 * (j - 1), 0.0], :free) for i in 1:4, j in 1:3]
            s = ShellSection(; t = t, E = E, ν = 0.2, ρ = 0.0)
            sh = ShellTri3[]
            for i in 1:3, j in 1:2
                a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
                push!(sh, ShellTri3((a, b, c), s; membrane_only = true), ShellTri3((a, c, d), s; membrane_only = true))
            end
            return condense_floor(floor_model(sh), [g[1, 1], g[4, 1], g[4, 3], g[1, 3]]; factor = 1.0), sh
        end
        fc, sh = floor(t0)
        dS = condense_floor_tangent(fc, sh, [ParameterSeed(shells = [s => iso_seed(s.section; dt = 1.0) for s in sh]),
                                             ParameterSeed(shells = [s => iso_seed(s.section; dE = 1.0, E = E0) for s in sh])])
        @test _relerr(dS[1], _sf_fd(t -> floor(t)[1].S, t0)) < _SF_RTOL
        @test _relerr(dS[2], _sf_fd(E -> floor(t0; E = E)[1].S, E0)) < _SF_RTOL
    end
end
