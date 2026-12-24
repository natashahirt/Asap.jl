#=
Floor diaphragm superelement tests
==================================

`condense_floor` condenses a planar floor's in-plane (membrane) stiffness onto its
retained (boundary) nodes by static condensation, S = K_bb − K_bi K_ii⁻¹ K_ib.

The reference for every "condensed equals full" check is an independent Asap
shell-only `Model` solve of the same mesh built from `membrane_only = true` `ShellTri3`
elements (Asap's own 18-DOF assembly + `solve!`), with w and all rotations fixed.
Static condensation is exact for loads on retained DOFs only, so the two must agree
to round-off. Tolerance for displacement agreement: ‖u_c − u_full‖ ≤ 1e-9·‖u_full‖
(both are direct sparse solves; 1e-9 leaves room for condition-number amplification
of ~1e-16 round-off, and is far below any modelling error).
=#

using Test
using Asap
using Asap: FloorCondensationCache   # internal (0067: not exported)
using LinearAlgebra
using SparseArrays
using Unitful

const _FC_E = 30e9    # Pa
const _FC_NU = 0.2
const _FC_T = 0.2     # m

"""Rectangular nx × ny grid of nodes on z = `z`, with `jitter(i, j) -> (dx, dy)` and a
skew dx += skew·y. Returns the (nx+1)×(ny+1) node matrix."""
function _fc_grid_nodes(nx, ny, Lx, Ly; z = 0.0, skew = 0.0, jitter = (i, j) -> (0.0, 0.0))
    grid = Matrix{Asap.Node}(undef, nx + 1, ny + 1)
    for i in 1:(nx + 1), j in 1:(ny + 1)
        x = (i - 1) * Lx / nx; y = (j - 1) * Ly / ny
        dx, dy = (i in (1, nx + 1) || j in (1, ny + 1)) ? (0.0, 0.0) : jitter(i, j)
        grid[i, j] = Asap.Node(ustrip.(u"m", [(x + dx + skew * y) * u"m", (y + dy) * u"m", z * u"m"]), :free)
    end
    return grid
end

"""Two triangles per grid cell (cells in `holes` omitted)."""
function _fc_shells(grid; t = _FC_T, E = _FC_E, ν = _FC_NU, membrane_only = false, holes = Set{Tuple{Int,Int}}())
    nx, ny = size(grid) .- 1
    shells = Asap.ShellTri3[]
    for i in 1:nx, j in 1:ny
        (i, j) in holes && continue
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, Asap.ShellTri3((a, b, c), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0); membrane_only))
        push!(shells, Asap.ShellTri3((a, c, d), ShellSection(; t = t, E = E, ν = ν, ρ = 0.0); membrane_only))
    end
    return shells
end

_fc_nodes_of(shells) = unique(n for s in shells for n in s.nodes)

"""Reference: full membrane solve in an Asap shell-only Model (membrane_only elements on the
same nodes). `fixed` nodes are pinned in plane; `loads` maps node => (Fx, Fy) [N].
Returns Dict node => (ux, uy) [m]."""
function _fc_full_solve(mem_shells, fixed, loads)
    nodes = _fc_nodes_of(mem_shells)
    for n in nodes
        n.dof = any(f -> f === n, fixed) ? fill(false, 6) : [true, true, false, false, false, false]
    end
    ld = Asap.AbstractLoad[Asap.NodeForce(n, ustrip.(u"N", [f[1] * u"N", f[2] * u"N", 0.0u"N"])) for (n, f) in loads]
    model = Model(nodes, mem_shells, ld)
    Asap._first_order_state!(model, "test")
    assert_equilibrium(model)
    return Dict(n => (n.displacement[1], n.displacement[2]) for n in nodes)
end

"""Condensed solve: S restricted to the free retained DOFs. Horizontal floors have
e1 = X, e2 = Y, so loads/displacements map directly. Returns Dict node => (u1, u2)."""
function _fc_condensed_solve(S::AbstractMatrix, fc, fixed, loads)
    nb = length(fc.retained)
    f = zeros(2nb)
    for (n, F) in loads
        f[floor_dof_index(fc, n, 1)] = F[1]; f[floor_dof_index(fc, n, 2)] = F[2]
    end
    free = [r for r in 1:2nb if !any(x -> x === fc.retained[fc.dofs[r][1]], fixed)]
    u = zeros(2nb)
    u[free] = cholesky(Symmetric(S[free, free])) \ f[free]
    return Dict(fc.retained[k] => (u[2k - 1], u[2k]) for k in 1:nb)
end

function _fc_compare(uc, uf, nodes)
    a = reduce(vcat, [collect(uc[n]) for n in nodes])
    b = reduce(vcat, [collect(uf[n]) for n in nodes])
    return norm(a - b) / norm(b)
end

const _FC_TOL = 1e-9

@testset "Floor condensation (in-plane superelement)" begin

    @testset "Condensed equals full membrane solve" begin
        # A 6 × 4 floor, 8 m × 6 m. Retained: corners, mid-edges and one interior
        # "column". Two corners pinned, in-plane loads only at retained nodes.
        # Static condensation is exact for this load pattern, so retained-node
        # displacements must match the full shell-only Model solve to round-off.
        grid = _fc_grid_nodes(6, 4, 8.0, 6.0)
        full = _fc_shells(grid)                       # full shells (bending etc.)
        mem = _fc_shells(grid; membrane_only = true)  # reference model elements
        retained = [grid[1, 1], grid[7, 1], grid[7, 5], grid[1, 5], grid[4, 1], grid[4, 5], grid[3, 3]]
        fixed = [grid[1, 1], grid[1, 5]]
        loads = Dict(grid[7, 1] => (2.0e5, 1.0e5), grid[7, 5] => (2.0e5, -3.0e4),
                     grid[3, 3] => (-5.0e4, 8.0e4), grid[4, 5] => (0.0, 1.0e5))
        fc = condense_floor(floor_model(full), retained)
        @test size(fc.S) == (14, 14)
        @test fc.S == fc.S'
        @test fc.e1 == (1.0, 0.0, 0.0) && fc.e2 == (0.0, 1.0, 0.0) && fc.normal == (0.0, 0.0, 1.0)
        @test fc.dofs[5] == (3, 1) && floor_dof_index(fc, grid[7, 5], 2) == 6
        # Unsupported S has exactly the 3 in-plane rigid modes.
        ev = eigvals(Symmetric(fc.S))
        @test count(<(1e-9 * maximum(ev)), ev) == 3
        uc = _fc_condensed_solve(fc.S, fc, fixed, loads)
        uf = _fc_full_solve(mem, fixed, loads)
        err = _fc_compare(uc, uf, retained)
        @test err < _FC_TOL
        @info "condensed vs full membrane solve" err
    end

    @testset "Exact scaling S(α) = α·S(1)" begin
        # Membrane stiffness is linear in E, so condensing with E·0.35 must equal
        # 0.35·S(1) to round-off, and the scaled solve must match a full solve at
        # 0.35·E.
        α = 0.35
        grid = _fc_grid_nodes(5, 4, 7.0, 5.0)
        retained = [grid[1, 1], grid[6, 1], grid[6, 5], grid[1, 5], grid[3, 3]]
        # A model takes its nodes from the last one built on them (an edit of that one, so its
        # FloorCondensation's readers refuse): read S1 before the next floor_model.
        S1 = condense_floor(floor_model(_fc_shells(grid)), retained)
        Sα_scaled = scaled_floor_stiffness(S1, α)
        @test_throws "finite and positive" scaled_floor_stiffness(S1, 0.0)
        @test_throws "finite and positive" scaled_floor_stiffness(S1, NaN)
        Sα_direct = condense_floor(floor_model(_fc_shells(grid; E = α * _FC_E)), retained).S
        Sα_factor = condense_floor(floor_model(_fc_shells(grid)), retained; factor = α).S
        @test norm(Sα_direct - Sα_scaled) <= 1e-12 * norm(Sα_scaled)
        @test norm(Sα_factor - Sα_scaled) <= 1e-12 * norm(Sα_scaled)
        # The (model, retained, α) form is deleted (0067 D-1): only the matrix form remains.
        @test !hasmethod(scaled_floor_stiffness, Tuple{Model, Vector{Node}, Float64})

        fixed = [grid[1, 1], grid[1, 5]]
        loads = Dict(grid[6, 1] => (1.0e5, 0.0), grid[6, 5] => (1.0e5, 5.0e4), grid[3, 3] => (0.0, -4.0e4))
        uc = _fc_condensed_solve(Sα_scaled, S1, fixed, loads)
        uf = _fc_full_solve(_fc_shells(grid; E = α * _FC_E, membrane_only = true), fixed, loads)
        @test _fc_compare(uc, uf, retained) < _FC_TOL
        # Scaling a factor-α condensation again is refused (it is not S(1)).
        @test_throws "factor = 1" scaled_floor_stiffness(condense_floor(floor_model(_fc_shells(grid)), retained; factor = α), 2.0)
    end

    @testset "Interior displacement recovery" begin
        # Recovery u_i = K_ii⁻¹ (f_i − K_ib u_b) and the condensed load
        # f_b* = f_b − K_bi K_ii⁻¹ f_i are exact, so every floor node (retained and
        # interior) must match the full membrane solve to round-off, including when
        # loads act on interior nodes (a distributed diaphragm force lumped to the mesh).
        grid = _fc_grid_nodes(6, 4, 8.0, 6.0; jitter = (i, j) -> (0.07 * sin(i + 2j), 0.05 * cos(3i - j)))
        retained = [grid[1, 1], grid[7, 1], grid[7, 5], grid[1, 5], grid[4, 1], grid[4, 5], grid[3, 3]]
        fixed = [grid[1, 1], grid[1, 5]]
        # Loads on retained AND interior nodes.
        loads = Dict(grid[7, 1] => (2.0e5, 1.0e5), grid[3, 3] => (-5.0e4, 8.0e4),
                     grid[5, 3] => (1.5e5, -6.0e4), grid[2, 4] => (3.0e4, 4.0e4),
                     grid[6, 2] => (-2.0e4, 9.0e4))

        """Condensed solve with interior loads, then recovery. Returns Dict node => (u1, u2)."""
        function solve_and_recover(fc, S, fixed, loads)
            f = zeros(2 * length(fc.nodes))
            for (n, F) in loads
                f[floor_load_index(fc, n, 1)] = F[1]; f[floor_load_index(fc, n, 2)] = F[2]
            end
            fb = condense_floor_load(fc, f)
            nb = length(fc.retained)
            free = [r for r in 1:2nb if !any(x -> x === fc.retained[fc.dofs[r][1]], fixed)]
            ub = zeros(2nb)
            ub[free] = cholesky(Symmetric(S[free, free])) \ fb[free]
            u = recover_floor_displacements(fc, ub; loads = f)
            @test u[fc._bdofs] == ub
            return Dict(n => (u[2j - 1], u[2j]) for (j, n) in enumerate(fc.nodes))
        end

        fc = condense_floor(floor_model(_fc_shells(grid)), retained)
        uc = solve_and_recover(fc, fc.S, fixed, loads)
        # Without the interior-load terms the answer is wrong (guards against the
        # recovery silently ignoring `loads`).
        f = zeros(2 * length(fc.nodes))
        for (n, F) in loads
            f[floor_load_index(fc, n, 1)] = F[1]; f[floor_load_index(fc, n, 2)] = F[2]
        end
        @test norm(condense_floor_load(fc, f) - f[fc._bdofs]) > 1e-3 * norm(f)
        uf = _fc_full_solve(_fc_shells(grid; membrane_only = true), fixed, loads)   # after fc's readers
        err = _fc_compare(uc, uf, fc.nodes)
        @test err < _FC_TOL
        @info "recovered (all nodes, interior loads) vs full membrane solve" err

        # With interior loads, a solve at α·E is matched by the condensation at α.
        α = 0.35
        # Recovery with interior loads at α goes through a condensation at α (0067 D-1:
        # the scaled FloorCondensation form is deleted); a bare α·S(1) matrix recovered
        # through the factor-1 `fc` would apply the interior loads at the wrong stiffness.
        fcα = condense_floor(floor_model(_fc_shells(grid)), retained; factor = α)
        @test fcα.factor == α
        uα2 = solve_and_recover(fcα, fcα.S, fixed, loads)
        ufα = _fc_full_solve(_fc_shells(grid; E = α * _FC_E, membrane_only = true), fixed, loads)
        @test _fc_compare(uα2, ufα, fc.nodes) < _FC_TOL

        # A cache hit from a translated storey binds recovery to the caller's own nodes.
        cache = FloorCondensationCache()
        _cf_cached(floor_model(_fc_shells(grid)), retained, cache)
        grid2 = _fc_grid_nodes(6, 4, 8.0, 6.0; z = 3.5, jitter = (i, j) -> (0.07 * sin(i + 2j), 0.05 * cos(3i - j)))
        ret2 = [grid2[1, 1], grid2[7, 1], grid2[7, 5], grid2[1, 5], grid2[4, 1], grid2[4, 5], grid2[3, 3]]
        fc2 = _cf_cached(floor_model(_fc_shells(grid2)), ret2, cache)
        @test cache.hits == 1
        @test all(n -> n.position[3] == 3.5, fc2.nodes)  # m
        loads2 = Dict(grid2[i, j] => F for ((i, j), F) in
                      zip([(7, 1), (3, 3), (5, 3), (2, 4), (6, 2)],
                          [loads[grid[7, 1]], loads[grid[3, 3]], loads[grid[5, 3]], loads[grid[2, 4]], loads[grid[6, 2]]]))
        u2 = solve_and_recover(fc2, fc2.S, [grid2[1, 1], grid2[1, 5]], loads2)
        @test maximum(abs(u2[grid2[i, j]][a] - uf[grid[i, j]][a]) for i in 1:7, j in 1:5, a in 1:2) <=
              _FC_TOL * maximum(abs(v[a]) for v in values(uf), a in 1:2)

        # Every node retained: no interior block; recovery just returns u_b.
        fcall = condense_floor(floor_model(_fc_shells(grid)), fc.nodes)
        @test fcall._F === nothing && isempty(fcall._idofs)
        ub = randn(2 * length(fc.nodes))
        @test recover_floor_displacements(fcall, ub) == ub
        @test condense_floor_load(fcall, ub) == ub

        # Fail loud on wrong shapes, non-finite values and foreign nodes.
        # A fresh condensation: `fc`'s model was edited by the reference solve above, so its
        # readers would refuse on the edit log before reaching the shape checks (0067 R-8).
        fcf = condense_floor(floor_model(_fc_shells(grid)), retained)
        nb2 = 2 * length(retained); nf = 2 * length(fcf.nodes)
        @test recover_floor_displacements(fcf, zeros(nb2); loads = zeros(nf)) == zeros(nf)
        @test_throws DimensionMismatch recover_floor_displacements(fcf, zeros(nb2 + 1))   # 0067 R-8
        @test_throws ArgumentError recover_floor_displacements(fcf, fill(NaN, nb2))
        @test_throws DimensionMismatch recover_floor_displacements(fcf, zeros(nb2); loads = zeros(nb2))
        @test_throws DimensionMismatch condense_floor_load(fcf, zeros(nb2))
        @test_throws ArgumentError condense_floor_load(fcf, fill(Inf, nf))
        @test_throws ArgumentError floor_load_index(fc, grid2[1, 1], 1)
        @test_throws ArgumentError floor_load_index(fc, grid[1, 1], 3)
    end

    @testset "Ply-stack sections: coupling detection" begin
        # Unsymmetric [0/90] layup has B ≠ 0 → the α·S(1) shortcut must throw;
        # the per-factor path still condenses. A symmetric [0/90/90/0] stack and an
        # isotropic single-ply stack are decoupled. The isotropic stack must reproduce
        # the isotropic-section result (independent check of the ply-stack path).
        grid = _fc_grid_nodes(3, 3, 4.0, 4.0)
        retained = [grid[1, 1], grid[4, 1], grid[4, 4], grid[1, 4]]
        function comp_shells(lam)
            nx, ny = size(grid) .- 1
            out = ShellTri3[]
            for i in 1:nx, j in 1:ny
                a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
                push!(out, ShellTri3((a, b, c), lam; material_axis = (1.0, 0.0, 0.0)))
                push!(out, ShellTri3((a, c, d), lam; material_axis = (1.0, 0.0, 0.0)))
            end
            out
        end
        p0 = (; t = 0.05, E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, θ = 0.0, ρ = 0.0)
        p90 = (; p0..., θ = π / 2)
        unsym = comp_shells(ShellSection([p0, p90]))
        fc_u = condense_floor(floor_model(unsym), retained)
        @test !fc_u.decoupled
        @test_throws ArgumentError scaled_floor_stiffness(fc_u, 0.35)
        fc_u35 = condense_floor(floor_model(unsym), retained; factor = 0.35)
        @test fc_u35.S == fc_u35.S'
        @test all(isfinite, fc_u35.S)
        @test count(<(1e-9 * maximum(eigvals(Symmetric(fc_u35.S)))), eigvals(Symmetric(fc_u35.S))) == 3

        sym = comp_shells(ShellSection([p0, p90, p90, p0]))
        @test condense_floor(floor_model(sym), retained).decoupled

        Giso = _FC_E / (2 * (1 + _FC_NU))
        iso = comp_shells(ShellSection([(; t = _FC_T, E1 = _FC_E, E2 = _FC_E, G12 = Giso, ν12 = _FC_NU, θ = 0.0, ρ = 0.0)]))
        fc_iso = condense_floor(floor_model(iso), retained)
        @test fc_iso.decoupled
        @test fc_iso.S ≈ condense_floor(floor_model(_fc_shells(grid)), retained).S rtol = 1e-12
    end

    @testset "Cache: content-keyed hits and misses" begin
        # Identical floors (different Node objects, same content) and a pure
        # z-translation (stacked storeys) hit; changing thickness, a coordinate,
        # or the retained set misses. Mutating a node after caching must miss.
        cache = FloorCondensationCache()
        mk(; z = 0.0, t = _FC_T, jit = (i, j) -> (0.0, 0.0)) = begin
            g = _fc_grid_nodes(4, 3, 6.0, 4.0; z, jitter = jit)
            g, _fc_shells(g; t)
        end
        ret(g) = [g[1, 1], g[5, 1], g[5, 4], g[1, 4]]

        g1, s1 = mk()
        fc1 = _cf_cached(floor_model(s1), ret(g1), cache)
        @test (cache.hits, cache.misses) == (0, 1)

        g2, s2 = mk()
        fc2 = _cf_cached(floor_model(s2), ret(g2), cache)
        @test (cache.hits, cache.misses) == (1, 1)
        @test fc2.S === fc1.S                        # shared S(1)
        @test all(fc2.retained .=== ret(g2))         # bound to the caller's nodes

        g3, s3 = mk(z = 3.5)
        fc3 = _cf_cached(floor_model(s3), ret(g3), cache)
        @test cache.hits == 2 && fc3.S === fc1.S

        gt, st = mk(t = 0.25)
        _cf_cached(floor_model(st), ret(gt), cache)
        @test cache.misses == 2

        gc, sc = mk(jit = (i, j) -> (i == 2 && j == 2) ? (0.05, 0.0) : (0.0, 0.0))
        fcc = _cf_cached(floor_model(sc), ret(gc), cache)
        @test cache.misses == 3 && fcc.S != fc1.S

        g5, s5 = mk()
        _cf_cached(floor_model(s5), [g5[1, 1], g5[5, 1], g5[5, 4]], cache)   # different retained set
        @test cache.misses == 4
        _cf_cached(floor_model(s5), [g5[5, 1], g5[1, 1], g5[5, 4], g5[1, 4]], cache)   # different order
        @test cache.misses == 5

        # Mutate an interior node of floor 1 after caching: the key is recomputed
        # from current content, so this misses and gives a different S.
        g1[3, 2].position = (g1[3, 2].position[1] + 0.1, g1[3, 2].position[2], g1[3, 2].position[3])  # m
        fcm = _cf_cached(floor_model(s1), ret(g1), cache)
        @test cache.misses == 6 && fcm.S != fc1.S
        @test fcm.S ≈ condense_floor(floor_model(s1), ret(g1)).S rtol = 0   # same as uncached

        # Changing only the factor misses (factor is part of the key).
        _cf_cached(floor_model(s2), ret(g2), cache; factor = 0.35)
        @test cache.misses == 7
        Asap.clear!(cache)
        @test length(cache) == 0
    end

    @testset "Fail-loud inputs" begin
        grid = _fc_grid_nodes(3, 2, 3.0, 2.0)
        shells = _fc_shells(grid)
        ret = [grid[1, 1], grid[4, 1], grid[4, 3]]

        # Retained node not in the floor.
        stray = Asap.Node(ustrip.(u"m", [10.0u"m", 0.0u"m", 0.0u"m"]), :free)
        err = try condense_floor(floor_model(shells), [grid[1, 1], stray]); nothing catch e; e end
        @test err isa ArgumentError && occursin("not a node of any floor element", err.msg)

        # Empty retained set.
        err = try condense_floor(floor_model(shells), Asap.Node[]); nothing catch e; e end
        @test err isa ArgumentError && occursin("empty", err.msg)

        # Duplicate retained node.
        @test_throws ArgumentError condense_floor(floor_model(shells), [grid[1, 1], grid[1, 1]])

        # Empty floor.
        @test_throws ArgumentError condense_floor(floor_model(Asap.ShellTri3[]), ret)

        # Singular interior: one retained node → in-plane rotation about it is free.
        err = try condense_floor(floor_model(shells), [grid[1, 1]]); nothing catch e; e end
        @test err isa ArgumentError && occursin("singular", err.msg) && occursin("rotate", err.msg)

        # Singular interior: a disconnected island with no retained node.
        island = _fc_grid_nodes(1, 1, 1.0, 1.0; z = 0.0)
        for n in island; n.position = (n.position[1] + 20.0, n.position[2], n.position[3]); end  # m
        err = try condense_floor(floor_model(vcat(shells, _fc_shells(island))), ret); nothing catch e; e end
        @test err isa ArgumentError && occursin("singular", err.msg) && occursin("no retained node", err.msg)

        # Singular interior: a hinge. A second square shares ONE corner node with
        # the first; it is in the same connected component but can rotate about
        # the shared node — only the pivot test catches this mechanism.
        sq = _fc_grid_nodes(1, 1, 1.0, 1.0)
        hinge = [sq[1, 1], sq[2, 1], sq[2, 2], sq[1, 2]]
        n2 = Asap.Node(ustrip.(u"m", [2.0u"m", 1.0u"m", 0.0u"m"]), :free)
        n3 = Asap.Node(ustrip.(u"m", [2.0u"m", 2.0u"m", 0.0u"m"]), :free)
        n4 = Asap.Node(ustrip.(u"m", [1.0u"m", 2.0u"m", 0.0u"m"]), :free)
        hinged = vcat(_fc_shells(sq),
                      [Asap.ShellTri3((sq[2, 2], n2, n3), ShellSection(; t = _FC_T, E = _FC_E, ν = _FC_NU, ρ = 0.0)),
                       Asap.ShellTri3((sq[2, 2], n3, n4), ShellSection(; t = _FC_T, E = _FC_E, ν = _FC_NU, ρ = 0.0))])
        err = try condense_floor(floor_model(hinged), [sq[1, 1], sq[2, 1]]); nothing catch e; e end
        @test err isa ArgumentError && occursin("singular", err.msg) && occursin("mechanism", err.msg)
        # ...and is fine once the second square is held at a second node.
        @test condense_floor(floor_model(hinged), [sq[1, 1], sq[2, 1], n3]) isa FloorCondensation

        # The same hinge rotated in plane. Depending on round-off, CHOLMOD either
        # fails outright or "succeeds" with a round-off-level pivot (e.g. at 0.1 rad);
        # the pivot-ratio check must catch the latter. Every orientation must throw.
        for θ in (0.1, 0.37, 0.9, 1.3, 2.2)
            R(x, y) = Asap.Node(ustrip.(u"m", [(cos(θ)x - sin(θ)y) * u"m", (sin(θ)x + cos(θ)y) * u"m", 0.0u"m"]), :free)
            a, b, c, d, e, f, g = R(0, 0), R(1, 0), R(1, 1), R(0, 1), R(2, 1), R(2, 2), R(1, 2)
            mk3(p, q, r) = Asap.ShellTri3((p, q, r), ShellSection(; t = _FC_T, E = _FC_E, ν = _FC_NU, ρ = 0.0))
            err = try condense_floor(floor_model([mk3(a, b, c), mk3(a, c, d), mk3(c, e, f), mk3(c, f, g)]), [a, b]); nothing catch ex; ex end
            @test err isa ArgumentError && occursin("singular", err.msg)
        end

        # Pivot-ratio check in isolation (platform-independent): an SPD-by-round-off
        # block whose second pivot is 1e-14 of its diagonal must be rejected, while
        # Cholesky itself reports success.
        Kn = sparse([1.0 1.0; 1.0 1.0 + 1e-14])
        Fn = cholesky(Symmetric(Kn); check = false)
        @test issuccess(Fn)
        @test_throws ArgumentError Asap._check_floor_pivots(Fn, Kn, [1, 2], [(sq[1, 1], 1), (sq[1, 1], 2)], Asap.PIVOT_RTOL)
        Kw = sparse([2.0 1.0; 1.0 2.0])
        @test Asap._check_floor_pivots(cholesky(Symmetric(Kw)), Kw, [1, 2], [(sq[1, 1], 1), (sq[1, 1], 2)], Asap.PIVOT_RTOL) === nothing

        # A frame element in the model is not part of the floor: the floor is the model's
        # shells (A-768: the element form, which refused a beam passed as a floor element,
        # is gone).
        S_shells = condense_floor(floor_model(shells), ret).S
        sec = Section(; A = 1.0e-2, E = ustrip(u"Pa", 200.0u"GPa"), G = ustrip(u"Pa", 80.0u"GPa"), Iz = 1e-4, Iy = 1e-4, J = 1e-5, ρ = 7850.0)
        beam = Element(grid[1, 1], grid[4, 1], sec)
        mb = Model(unique(n for s in shells for n in s.nodes), [beam], shells, Asap.AbstractLoad[])
        @test condense_floor(mb, ret).S == S_shells

        # Non-planar floor: one interior node lifted 1 cm (limit 1e-6·diag ≈ 4 µm).
        gnp = _fc_grid_nodes(3, 2, 3.0, 2.0)
        gnp[2, 2].position = (gnp[2, 2].position[1], gnp[2, 2].position[2], 0.01)  # m
        err = try condense_floor(floor_model(_fc_shells(gnp)), [gnp[1, 1], gnp[4, 1], gnp[4, 3]]); nothing catch e; e end
        @test err isa ArgumentError && occursin("not planar", err.msg)

        # Within tolerance is accepted (1 nm lift).
        gok = _fc_grid_nodes(3, 2, 3.0, 2.0)
        gok[2, 2].position = (gok[2, 2].position[1], gok[2, 2].position[2], 1e-9)  # m
        @test condense_floor(floor_model(_fc_shells(gok)), [gok[1, 1], gok[4, 1], gok[4, 3]]) isa FloorCondensation

        # Degenerate (zero-area) element.
        a = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
        b = Asap.Node(ustrip.(u"m", [1.0u"m", 0.0u"m", 0.0u"m"]), :free)
        c = Asap.Node(ustrip.(u"m", [2.0u"m", 0.0u"m", 0.0u"m"]), :free)
        err = try condense_floor(floor_model([Asap.ShellTri3((a, b, c), ShellSection(; t = _FC_T, E = _FC_E, ν = _FC_NU, ρ = 0.0))]), [a, c]); nothing catch e; e end
        @test err isa ArgumentError && occursin("degenerate", err.msg)

        # Bad factor.
        @test_throws ArgumentError condense_floor(floor_model(shells), ret; factor = -1.0)
        @test_throws ArgumentError condense_floor(floor_model(shells), ret; factor = Inf)

        # floor_dof_index on a non-retained node / bad axis.
        fc = condense_floor(floor_model(shells), ret)
        @test_throws ArgumentError floor_dof_index(fc, grid[2, 2], 1)
        @test_throws ArgumentError floor_dof_index(fc, grid[1, 1], 3)
    end

    @testset "Edge cases" begin
        @testset "Single-element floor" begin
            # Retaining all 3 nodes gives S = K_m (6×6, rank 3); retaining 2 gives a
            # 4×4 S with the same 3 rigid modes (a CST with one free node).
            n1 = Asap.Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :free)
            n2 = Asap.Node(ustrip.(u"m", [1.3u"m", 0.2u"m", 0.0u"m"]), :free)
            n3 = Asap.Node(ustrip.(u"m", [0.4u"m", 0.9u"m", 0.0u"m"]), :free)
            el = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = _FC_T, E = _FC_E, ν = _FC_NU, ρ = 0.0))
            fc = condense_floor(floor_model([el]), [n1, n2, n3])
            mem = Asap.ShellTri3((n1, n2, n3), ShellSection(; t = _FC_T, E = _FC_E, ν = _FC_NU, ρ = 0.0); membrane_only = true)
            Asap.process!(mem)
            uv = [1, 2, 7, 8, 13, 14]
            @test fc.S ≈ mem.K[uv, uv] rtol = 1e-12
            @test rank(fc.S; rtol = 1e-10) == 3
            fc2 = condense_floor(floor_model([el]), [n1, n2])
            @test size(fc2.S) == (4, 4)
            @test rank(fc2.S; rtol = 1e-10) == 1   # 4 DOFs − 3 rigid modes
        end

        @testset "Retained = all nodes (S = K)" begin
            # No interior DOFs: S must equal the assembled membrane stiffness,
            # checked against Asap's own membrane_only element K (global u_x, u_y).
            grid = _fc_grid_nodes(3, 2, 3.0, 2.0; jitter = (i, j) -> (0.1, -0.07))
            shells = _fc_shells(grid)
            mem = _fc_shells(grid; membrane_only = true)
            nodes = vec(grid)
            fc = condense_floor(floor_model(shells), nodes)
            pos = IdDict(n => k for (k, n) in enumerate(nodes))
            K = zeros(2length(nodes), 2length(nodes))
            for m in mem
                Asap.process!(m)
                for a in 1:3, b in 1:3, sa in 1:2, sb in 1:2
                    K[2pos[m.nodes[a]] - 2 + sa, 2pos[m.nodes[b]] - 2 + sb] += m.K[6(a - 1) + sa, 6(b - 1) + sb]
                end
            end
            @test norm(fc.S - K) <= 1e-12 * norm(K)
        end

        @testset "Floor with an opening" begin
            # 6 × 6 floor with a 2 × 2-cell hole (stair/shaft opening); retained
            # nodes include a node on the opening edge. Condensed = full.
            grid = _fc_grid_nodes(6, 6, 9.0, 9.0)
            holes = Set([(3, 3), (3, 4), (4, 3), (4, 4)])
            shells = _fc_shells(grid; holes)
            mem = _fc_shells(grid; membrane_only = true, holes)
            @test !any(s -> any(n -> n === grid[4, 4], s.nodes), shells)   # hole-centre node unused
            retained = [grid[1, 1], grid[7, 1], grid[7, 7], grid[1, 7], grid[3, 3], grid[5, 5], grid[4, 1]]
            fixed = [grid[1, 1], grid[1, 7]]
            loads = Dict(grid[7, 1] => (1.0e5, 2.0e4), grid[7, 7] => (1.0e5, -2.0e4),
                         grid[3, 3] => (0.0, 5.0e4), grid[5, 5] => (3.0e4, 0.0))
            fc = condense_floor(floor_model(shells), retained)
            err = _fc_compare(_fc_condensed_solve(fc.S, fc, fixed, loads), _fc_full_solve(mem, fixed, loads), retained)
            @test err < _FC_TOL
        end

        @testset "Skewed irregular triangle mesh" begin
            # Skewed (parallelogram) grid with deterministic interior jitter, so no
            # two triangles share a shape. Condensed = full.
            jit(i, j) = (0.18 * sin(1.7i + 0.3j), 0.15 * cos(0.9i - 1.3j))
            grid = _fc_grid_nodes(7, 5, 10.0, 6.0; skew = 0.4, jitter = jit)
            shells = _fc_shells(grid)
            mem = _fc_shells(grid; membrane_only = true)
            retained = [grid[1, 1], grid[8, 1], grid[8, 6], grid[1, 6], grid[4, 3], grid[6, 4]]
            fixed = [grid[1, 1], grid[8, 1]]
            loads = Dict(grid[8, 6] => (1.0e5, 1.0e5), grid[1, 6] => (1.0e5, -1.0e5),
                         grid[4, 3] => (-2.0e4, 3.0e4), grid[6, 4] => (5.0e4, 0.0))
            fc = condense_floor(floor_model(shells), retained)
            err = _fc_compare(_fc_condensed_solve(fc.S, fc, fixed, loads), _fc_full_solve(mem, fixed, loads), retained)
            @test err < _FC_TOL
        end

        @testset "Tilted planar floor" begin
            # The same floor rotated 30° about global X. Its in-plane basis is
            # e1 = X, e2 = R·Y, so S expressed in (e1, e2) must equal the horizontal S.
            gh = _fc_grid_nodes(4, 3, 6.0, 4.0; jitter = (i, j) -> (0.1, 0.05))
            gt = _fc_grid_nodes(4, 3, 6.0, 4.0; jitter = (i, j) -> (0.1, 0.05))
            θ = π / 6
            for n in gt
                y = n.position[2]; z = n.position[3]
                n.position = (n.position[1], cos(θ) * y - sin(θ) * z, sin(θ) * y + cos(θ) * z)
            end
            rh = [gh[1, 1], gh[5, 1], gh[5, 4], gh[1, 4]]
            rt = [gt[1, 1], gt[5, 1], gt[5, 4], gt[1, 4]]
            fh = condense_floor(floor_model(_fc_shells(gh)), rh)
            ft = condense_floor(floor_model(_fc_shells(gt)), rt)
            @test collect(ft.normal) ≈ [0.0, -sin(θ), cos(θ)] atol = 1e-12
            @test collect(ft.e1) ≈ [1.0, 0.0, 0.0] atol = 1e-12
            @test collect(ft.e2) ≈ [0.0, cos(θ), sin(θ)] atol = 1e-12
            @test norm(ft.S - fh.S) <= 1e-10 * norm(fh.S)
        end
    end
end
