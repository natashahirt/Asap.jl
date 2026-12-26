#=
Column springs at rigid footprints (0002 D34 item 3, implementation plan 2.5a, M2 plan
A1; B2 Gate A1). The column Node is the master of rigid links to every slab node in its
footprint (`footprint_links`), and the columns above and below are a grounded rotational
`Spring` on it. Oracles:
  - the tied set is exactly the nodes in the closed footprint, and they move as a rigid
    body with the column node (u_B = T_AB u_A, `rigid_link_transformation`);
  - the spring 4EI/L equals an explicit far-end-fixed column stub condensed onto the
    node, to solver precision, with the node's translations and torsion held (static
    condensation of the stub's rotation block, which is exactly 4EI/L about each
    bending axis when the translations are held);
  - k → ∞ tends to the fixed head, the head moment k·θ rises monotonically in k;
  - a spring change refactors on the stored symbolic analysis (the same factor object)
    and equals a fresh factor; `changed_solve` (0039) equals the refactor;
  - global equilibrium with links and spring (`check_equilibrium`);
  - refusals: a column off the mesh or outside its outline, an outline not on mesh edges.
Plain SI: m, N, Pa.
=#

using Test
using Asap
using Asap: footprint_links, get_nodes, rigid_link_transformation   # internal (0067: not exported)
using LinearAlgebra

const _FP_E, _FP_NU = 30e9, 0.2
const _FP_SLAB = ShellSection(; t = 0.2, E = _FP_E, ν = _FP_NU, ρ = 0.0)
const _FP_C, _FP_L = 0.5, 3.5                                   # column side, storey height (m)
const _FP_I = _FP_C^4 / 12
const _FP_K = 4 * _FP_E * _FP_I / _FP_L                          # far end fixed (plan 2.5a)
const _FP_COL = (2.0, 2.5)                                       # off centre: the head rotates
const _FP_HEAD = [false, false, false, true, true, false]        # held: x, y, z, θz (gravity floor)

_fp_outline(c = _FP_COL, a = _FP_C) = [(c[1] - a / 2, c[2] - a / 2), (c[1] + a / 2, c[2] - a / 2),
                                       (c[1] + a / 2, c[2] + a / 2), (c[1] - a / 2, c[2] + a / 2)]

"""A 6 × 5 m plate, pinned edges, one column at `_FP_COL` with its footprint meshed as a
patch outline. `head = :spring` (rotational spring `k`), `:stub` (an explicit column
below, far end fixed) or `:fixed` (head rotations held)."""
function _fp_model(; head = :spring, k = _FP_K)
    corners = [Node([0.0, 0.0, 0.0], :pinned), Node([6.0, 0.0, 0.0], :pinned),
               Node([6.0, 5.0, 0.0], :pinned), Node([0.0, 5.0, 0.0], :pinned)]
    col = Node([_FP_COL[1], _FP_COL[2], 0.0], head === :fixed ? :fixed : copy(_FP_HEAD))
    shells = Shell(corners, _FP_SLAB; edge_support_type = :pinned, target_edge_length = 0.4, interior_nodes = [col],
                   interior_patches = [ShellPatch(_fp_outline(), _FP_SLAB; id = :col)],
                   refinement_edge_length = 0.1, refinement_radius = 1.0)
    nodes = get_nodes(shells)
    pt = nodes[argmin([hypot(n.position[1] - 4.4, n.position[2] - 3.5) for n in nodes])]   # a point load off the column
    loads = AbstractLoad[AreaLoad(shells, 8000.0), NodeForce(pt, [0.0, 0.0, -2e4])]
    if head === :stub
        base = Node([_FP_COL[1], _FP_COL[2], -_FP_L], :fixed)
        sec = Section(; A = _FP_C^2, E = _FP_E, G = _FP_E / (2 * (1 + _FP_NU)), Iz = _FP_I, Iy = _FP_I, J = 0.141 * _FP_C^4, ρ = 0.0)
        m = Model([nodes; base], Asap.FrameElement[Element(base, col, sec)], shells, loads)
    else
        m = Model(nodes, shells, loads)
    end
    spring = Spring(col; krx = k, kry = k)
    head === :spring && add_springs!(m, [spring])
    links = footprint_links(shells, col, _fp_outline())
    append!(m.links, links)                 # the model owns its links (0061)
    process!(m)
    return m, shells, col, links, spring, loads
end

"""Full displacements of one load case (the model holds the footprint links)."""
function _fp_solve(m, links, loads)
    f = factor_stiffness(m)
    basis = [loads]
    U = solve(f, load_matrix(m, f, basis))
    check_equilibrium(m, f, U, basis)
    return f, vec(full_displacements(f, U))
end

"""Displacements of the slab nodes keyed by plan position (models with and without a stub)."""
_fp_slab(m, X) = Dict((round(n.position[1]; digits = 9), round(n.position[2]; digits = 9)) => X[n.globalID]
                      for n in m.nodes if n.position[3] == 0.0)

@testset "Column springs at rigid footprints (B2 Gate A1)" begin
    m, shells, col, links, spring, loads = _fp_model()

    @testset "the tied set is the closed footprint" begin
        o = _fp_outline()
        tol = 1e-9
        inside(p) = o[1][1] - tol <= p[1] <= o[2][1] + tol && o[1][2] - tol <= p[2] <= o[3][2] + tol
        expect = [n for n in get_nodes(shells) if n !== col && inside(n.position)]
        @test Set(l.nodeB for l in links) == Set(expect)
        @test length(links) == length(expect) >= 8                    # corners and outline nodes at least
        @test all(l.nodeA === col && l.release == ntuple(_ -> false, 6) for l in links)
    end

    f, X = _fp_solve(m, links, loads)

    @testset "the footprint moves as a rigid body with the column node" begin
        uA = X[col.globalID]
        @test abs(uA[4]) + abs(uA[5]) > 0                               # the head rotates
        scale = maximum(abs, X)
        @test maximum(maximum(abs, X[l.nodeB.globalID] .- rigid_link_transformation(col, l.nodeB) * uA)
                      for l in links) <= 1e-12 * scale
    end

    @testset "spring 4EI/L equals an explicit far-end-fixed column stub" begin
        ms, _, cs, ls, _, lds = _fp_model(head = :stub)
        _, Xs = _fp_solve(ms, ls, lds)
        a, b = _fp_slab(m, X), _fp_slab(ms, Xs)
        @test keys(a) == keys(b)
        scale = maximum(abs, X)
        @test maximum(maximum(abs, a[p] .- b[p]) for p in keys(a)) <= 1e-9 * scale
        # Mutant: 3EI/L (far end pinned) is not the stub.
        mp, _, _, lp, _, ldp = _fp_model(k = 3 * _FP_E * _FP_I / _FP_L)
        _, Xp = _fp_solve(mp, lp, ldp)
        c = _fp_slab(mp, Xp)
        @test maximum(maximum(abs, c[p] .- b[p]) for p in keys(c)) > 1e-4 * scale
    end

    @testset "k → ∞ tends to the fixed head; the head moment rises with k" begin
        mf, _, _, lf, _, ldf = _fp_model(head = :fixed)
        _, Xf = _fp_solve(mf, lf, ldf)
        ref = _fp_slab(mf, Xf)
        scale = maximum(abs, Xf)
        errs, moments = Float64[], Float64[]
        for s in (0.1, 1.0, 10.0, 100.0, 1e4, 1e6)
            mk, _, ck, lk, _, ldk = _fp_model(k = s * _FP_K)
            _, Xk = _fp_solve(mk, lk, ldk)
            d = _fp_slab(mk, Xk)
            push!(errs, maximum(maximum(abs, d[p] .- ref[p]) for p in keys(d)) / scale)
            θ = Xk[ck.globalID][4:5]
            push!(moments, s * _FP_K * norm(θ))
        end
        @test issorted(errs; rev = true)
        @test errs[end] <= 1e-5
        @test issorted(moments)
    end

    @testset "a spring change reuses the symbolic factor and equals a fresh factor" begin
        mm, _, cm, lm, sp, ldm = _fp_model()
        f1, X1 = _fp_solve(mm, lm, ldm)
        F = load_matrix(mm, f1, [ldm])[:, 1]
        k2 = 7.5 * _FP_K
        # changed_solve (0039) on the factor at k: the spring's ΔK.
        ΔK = zeros(6, 6); ΔK[4, 4] = ΔK[5, 5] = k2 - _FP_K
        Xc = changed_solve(mm, f1, [ElementChange(sp, ΔK)], ldm)
        # The spring edited, the stiffness updated in place, refactored.
        sp.stiffness = _with(sp.stiffness, 4:5, k2)
        update!(mm; values_only = true)
        obj = f1._F
        refactor!(f1, mm)
        @test f1._F === obj                                         # numeric refactor only
        U2 = solve(f1, load_matrix(mm, f1, [ldm]))
        check_equilibrium(mm, f1, U2, [ldm])
        X2 = vec(full_displacements(f1, U2))
        _, Xfresh = _fp_solve(mm, lm, ldm)
        scale = maximum(abs, X2)
        @test maximum(abs, X2 .- Xfresh) <= 1e-12 * scale
        @test maximum(abs, Xc .- X2) <= 1e-9 * scale
        @test maximum(abs, X2 .- X1) > 1e-6 * scale                     # the change did something
    end

    @testset "a column resize re-links the footprint (A-190)" begin
        # Grow c1 from 0.5 to 0.7 m. The mesh carries both outlines (the 0.5 m patch and
        # a 0.7 × 0.5 m region), standing in for the zone move (A-191), so the grown
        # outline is on mesh edges. After the move: re-link, then a new factor with the
        # new links (the model's: replace them in `m.links`, then `update!`). Links kept from
        # the first build leave the nodes the column grew over untied and soften the support.
        c1 = 0.7
        grown = [(_FP_COL[1] - c1 / 2, _FP_COL[2] - _FP_C / 2), (_FP_COL[1] + c1 / 2, _FP_COL[2] - _FP_C / 2),
                 (_FP_COL[1] + c1 / 2, _FP_COL[2] + _FP_C / 2), (_FP_COL[1] - c1 / 2, _FP_COL[2] + _FP_C / 2)]
        k2 = [0.0, 0.0, 0.0, 4 * _FP_E * (c1 * _FP_C^3 / 12) / _FP_L, 4 * _FP_E * (_FP_C * c1^3 / 12) / _FP_L, 0.0]
        M = [0.0, 0.0, 0.0, 1e5, 4e4, 0.0]
        function build(k)
            corners = [Node([0.0, 0.0, 0.0], :pinned), Node([6.0, 0.0, 0.0], :pinned),
                       Node([6.0, 5.0, 0.0], :pinned), Node([0.0, 5.0, 0.0], :pinned)]
            col = Node([_FP_COL[1], _FP_COL[2], 0.0], copy(_FP_HEAD))
            shells = Shell(corners, _FP_SLAB; edge_support_type = :pinned, target_edge_length = 0.4, interior_nodes = [col],
                           interior_patches = [ShellPatch(_fp_outline(), _FP_SLAB; id = :col)],
                           regions = [ShellRegion(grown; id = :grown, family = :footprint),
                                      ShellRegion([(0.0, 0.0), (6.0, 0.0), (6.0, 5.0), (0.0, 5.0)]; id = :slab,
                                                  family = :footprint, holes = [grown])],
                           refinement_edge_length = 0.1, refinement_radius = 1.0)
            mom = NodeMoment(col, M[4:6])
            m = Model(get_nodes(shells), shells, AbstractLoad[AreaLoad(shells, 8000.0), mom])
            sp = Spring(col; kx = k[1], ky = k[2], kz = k[3], krx = k[4], kry = k[5], krz = k[6])
            add_springs!(m, [sp])
            process!(m)
            return m, shells, col, sp, mom
        end
        head(m, f, col, mom) = vec(full_displacements(f, solve(f, load_matrix(m, f, [[mom]]))))[col.globalID][4:5]

        local m, shells, col, f
        m, shells, col, sp, mom = build([0.0, 0.0, 0.0, _FP_K, _FP_K, 0.0])
        old = footprint_links(shells, col, _fp_outline())
        append!(m.links, old)
        update!(m; values_only = true)
        f = factor_stiffness(m)
        # The resize: the spring takes the grown column's 4EI/L ...
        sp.stiffness = k2
        update!(m; values_only = true)
        # ... stale: the first build's links, refactored.
        refactor!(f, m)
        θ_stale = head(m, f, col, mom)
        # ... re-linked: the grown outline, a new factor.
        new = footprint_links(shells, col, grown)
        tol = 1e-9
        inside(p) = grown[1][1] - tol <= p[1] <= grown[2][1] + tol && grown[1][2] - tol <= p[2] <= grown[3][2] + tol
        @test Set(l.nodeB for l in new) == Set(n for n in get_nodes(shells) if n !== col && inside(n.position))
        @test issubset(Set(l.nodeB for l in old), Set(l.nodeB for l in new))
        @test length(new) > length(old)                                  # the column grew over nodes
        empty!(m.links); append!(m.links, new)
        update!(m; values_only = true)
        fn = factor_stiffness(m)
        θ_new = head(m, fn, col, mom)
        # A fresh build at the grown size: the support stiffness M/θ matches.
        mf, shf, cf, _, momf = build(k2)
        append!(mf.links, footprint_links(shf, cf, grown))
        update!(mf; values_only = true)
        ff = factor_stiffness(mf)
        θ_fresh = head(mf, ff, cf, momf)
        @test M[4:5] ./ θ_new ≈ M[4:5] ./ θ_fresh rtol = 1e-9
        # Mutant: the stale links are a softer support (larger head rotation).
        @test all(abs.(θ_stale) .> abs.(θ_new) .* (1 + 1e-6))
    end

    @testset "refusals" begin
        msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
        @test occursin("not a node of the shells", msg(() -> footprint_links(shells, Node([2.0, 2.5, 0.0], :free), _fp_outline())))
        @test occursin("not inside the outline", msg(() -> footprint_links(shells, col, _fp_outline((4.0, 2.5)))))
        # An outline the mesh does not follow: a 0.37 m square at the column.
        @test occursin("crosses the outline", msg(() -> footprint_links(shells, col, _fp_outline(_FP_COL, 0.37))))
        @test occursin("footprint_links", msg(() -> footprint_links(shells, col, [(2.0, 2.0), (2.5, 2.0), (3.0, 2.0)])))
    end
end
