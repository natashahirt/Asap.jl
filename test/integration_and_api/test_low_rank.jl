# Proposal 0039 (revision 4): exact low-rank updates for changing members
# (`ElementChange`, `changed_solve`, `change_ranking`, src/Model/analysis/low_rank.jl).
#
# Oracle: a fresh factor of the changed model, rebuilt from scratch (its own nodes,
# elements, springs and links) and solved through the pure path. `changed_solve` must equal
# it within 100·cond(K')·eps relative (K' the changed stiffness). The fresh solve is
# backward stable, so its error is of order cond(K')·eps (Higham, Accuracy and Stability,
# 2nd ed., Thm 7.2); the Woodbury update is not backward stable in general (its error grows
# with cond(M)), so for it the bound is an empirical tolerance, checked here. cond(K') is
# the dense 2-norm condition number on the small models, and Hager's 1-norm estimate times
# the ‖K'‖∞ bound on the 12×12×8 frame.
#
# Mutations each test catches are in the testset names (§4.5 of the proposal).

using LinearAlgebra, SparseArrays, ForwardDiff

const _LR_SEC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)        # m², Pa, Pa, m⁴, m⁴, m⁴
const _LR_SWAP = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 2e-4, Iy = 6e-5, J = 3e-5, ρ = 7850.0)
const _LR_CRACK = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 0.35e-4, Iy = 0.35 * 5e-5, J = 2e-5, ρ = 7850.0)   # I only
const _LR_K = (kx = 1e6, ky = 2e6, kz = 3e6, krx = 1e5, kry = 2e5, krz = 3e5)  # spring, N/m, N·m/rad

"""Moment frame of `nx × ny × nz` bays (4 m × 5 m × 3.5 m, base fixed), a lateral
(`:lat`) and a gravity (`:grav`) node force at every upper node. Changes, applied to the
built elements in this order: `section = (i, sec)`, `release = (i, sym)`, `brace = true`
(a diagonal in the first bay, base (0,0,0) to (4,0,3.5)), `stub = ks` (an outrigger node
4 m beyond the top corner in x, hung on one beam and loaded, with a spring of `ks` on
its 6 DOFs when `ks > 0`), `drop = i` (element i deleted), `spring = true` (`_LR_K` at the top
corner), `link = true` (a slave node 0.5 m off the top of column (0,0), rigidly linked to
it, with a beam from the slave to the top of column (1,1); `drop`/`section` may name it).
Returns the processed model, the node grid and the links."""
function _lr_grid(nx, ny, nz; section = nothing, release = nothing, brace = false,
                  stub = -1.0, drop = 0, spring = false, link = false)
    nodes = Node[]
    g = Array{Node, 3}(undef, nx + 1, ny + 1, nz + 1)
    for k in 0:nz, j in 0:ny, i in 0:nx
        n = Node([4.0i, 5.0j, 3.5k], k == 0 ? :fixed : :free)
        push!(nodes, n); g[i + 1, j + 1, k + 1] = n
    end
    els = Element[]
    for k in 1:nz, j in 0:ny, i in 0:nx
        push!(els, Element(g[i + 1, j + 1, k], g[i + 1, j + 1, k + 1], _LR_SEC))
        i < nx && push!(els, Element(g[i + 1, j + 1, k + 1], g[i + 2, j + 1, k + 1], _LR_SEC))
        j < ny && push!(els, Element(g[i + 1, j + 1, k + 1], g[i + 1, j + 2, k + 1], _LR_SEC))
    end
    links = RigidLink[]
    if link
        s = Node([0.0, 0.5, 3.5], :free); push!(nodes, s)
        push!(links, RigidLink(g[1, 1, 2], s))
        push!(els, Element(s, g[2, 2, 2], _LR_SEC))
    end
    top = g[end, end, end]
    if stub >= 0
        d = Node([top.position[1] + 4.0, top.position[2], top.position[3]], :free)
        push!(nodes, d); push!(els, Element(top, d, _LR_SEC))
    end
    section === nothing || (els[section[1]].section = section[2])
    if release !== nothing
        el = els[release[1]]
        els[release[1]] = Element(el.nodeStart, el.nodeEnd, el.section; release = release[2])
    end
    brace && push!(els, Element(g[1, 1, 1], g[2, 1, 2], _LR_SEC))
    drop > 0 && deleteat!(els, drop)
    loads = Asap.AbstractLoad[]
    for k in 2:(nz + 1), j in 1:(ny + 1), i in 1:(nx + 1)
        push!(loads, NodeForce(g[i, j, k], [1e3 + 10i, 0.0, 0.0]; id = :lat),
                     NodeForce(g[i, j, k], [0.0, 2e2j, -1e4]; id = :grav))
    end
    stub >= 0 && push!(loads, NodeForce(nodes[end], [2e2, 3e2, -5e3]; id = :grav))
    m = Model(nodes, els, loads)
    append!(m.links, links)                 # the model owns its links (0061)
    spring && add_springs!(m, [Spring(top; _LR_K...)])
    stub > 0 && add_springs!(m, [Spring(nodes[end]; kx = stub, ky = stub, kz = stub, krx = stub, kry = stub, krz = stub)])
    process!(m)
    return m, g, links
end

_lr_loads(m, which) = which === :all ? m.loads : filter(l -> l.id === which, m.loads)

"""Full displacements of `m` under `loads` from a fresh factor (the oracle) and the factor."""
function _lr_fresh(m, loads)
    f = factor_stiffness(m)
    return vec(full_displacements(f, solve(f, load_matrix(m, f, [loads])))), f
end

"""cond(K) of the factor `f`: dense 2-norm below 2000 solve DOFs, else Hager × ‖K‖∞ bound."""
function _lr_cond(m, f)
    length(solve_dofs(f)) > 2000 &&
        return Asap._stiffness_norm_bound(f, m) * Asap._inv_norm1_estimate(f)
    K, _, _ = Asap._solve_stiffness(m, nothing, false, Int[])
    return cond(Matrix(K))
end

_lr_err(e) = try e(); nothing catch x; x end

@testset "0039 low-rank updates for changing members" begin
    @testset "exact against a fresh factor ($name; mutations: ΔK sign, F_new ignored)" for (name, dims) in
            (("portal", (1, 1, 1)), ("12×12×8 frame", (12, 12, 8)))
        m, g, _ = _lr_grid(dims...)
        ms, _, _ = _lr_grid(dims...; spring = true)
        e, e2 = 2, 3                        # the first beam and the next member
        cand = Element(g[1, 1, 1], g[2, 1, 2], _LR_SEC)
        cases = [
            ("removal", m, [ElementChange(m.frame_elements[e], :removed)], (; drop = e)),
            ("removal, explicit ΔK", m, [ElementChange(m.frame_elements[e], -m.frame_elements[e].K)], (; drop = e)),
            ("addition", m, [ElementChange(cand, :added)], (; brace = true)),
            ("section swap", m, [ElementChange(m.frame_elements[e], _LR_SWAP)], (; section = (e, _LR_SWAP))),
            ("cracked section", m, [ElementChange(m.frame_elements[e], _LR_CRACK)], (; section = (e, _LR_CRACK))),
            ("release change", m, [ElementChange(m.frame_elements[e], :fixedfree)], (; release = (e, :fixedfree))),
            ("spring added", m, [ElementChange(Spring(g[end, end, end]; _LR_K...), :added)], (; spring = true)),
            ("spring removed", ms, [ElementChange(ms.springs[1], :removed)], (;)),
            ("k = 4 simultaneous", m, [ElementChange(m.frame_elements[e2], _LR_SWAP),
                                       ElementChange(cand, :added),
                                       ElementChange(Spring(g[end, end, end]; _LR_K...), :added),
                                       ElementChange(m.frame_elements[e], :removed)],
             (; section = (e2, _LR_SWAP), brace = true, spring = true, drop = e)),
        ]
        for (case, base, changes, mods) in cases, which in (:all, :grav)
            f = factor_stiffness(base)
            u = changed_solve(base, f, changes, _lr_loads(base, which))
            mr, _, _ = _lr_grid(dims...; mods...)
            ur, fr = _lr_fresh(mr, _lr_loads(mr, which))
            rel = norm(u - ur) / norm(ur)
            tol = 100 * _lr_cond(mr, fr) * eps()
            @test rel <= tol
            rel <= tol || @info "0039 exactness" name case which rel tol
        end
    end

    @testset "exact through the link map (mutation: missing link mapping)" begin
        m, _, links = _lr_grid(1, 1, 1; link = true)
        f = factor_stiffness(m)
        el = m.frame_elements[end]                    # the beam from the slave node
        for (changes, mods) in (([ElementChange(el, :removed)], (; drop = length(m.frame_elements))),
                                ([ElementChange(el, _LR_SWAP)], (; section = (length(m.frame_elements), _LR_SWAP))))
            u = changed_solve(m, f, changes, m.loads)
            mr, _, lr = _lr_grid(1, 1, 1; link = true, mods...)
            ur, fr = _lr_fresh(mr, mr.loads)
            @test norm(u - ur) / norm(ur) <= 100 * _lr_cond(mr, fr) * eps()
        end
    end

    @testset "mechanisms throw, naming DOF and node (mutation: skipped confirmation)" begin
        for (dims, sec) in (((12, 12, 8), _LR_SEC), ((12, 12, 8), :soft))
            m, _, _ = _lr_grid(dims...; stub = 0.0)
            if sec === :soft
                # Soft columns and beams lift cond(K) so that eps·cond(K) > PIVOT_RTOL.
                soft = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-9, Iy = 5e-10, J = 2e-10, ρ = 7850.0)
                foreach(el -> el.section = soft, m.frame_elements[1:end-1]); update!(m)
            end
            f = factor_stiffness(m)
            sec === :soft && @test eps() * _lr_cond(m, f) > Asap.PIVOT_RTOL
            stubel = m.frame_elements[end]
            x = _lr_err(() -> changed_solve(m, f, [ElementChange(stubel, :removed)], m.loads))
            @test x isa AsapAnalysisError && x.kind === :mechanism
            @test x.data.nodes == fill(length(m.nodes), 6)      # the outrigger node, 6 DOFs
            # Area A's check on the changed model names the same DOFs.
            mr, _, _ = _lr_grid(dims...; stub = 0.0, drop = length(m.frame_elements))
            xr = _lr_err(() -> factor_stiffness(mr))
            @test xr isa AsapAnalysisError && xr.data.dofs == x.data.dofs
        end
        # A near-sole path that is not a mechanism: the outrigger also on a spring, from
        # stiff (no suspect) to soft (a suspect that the factor does not confirm, solved
        # with that factor). Checked over all DOFs and over the outrigger node's own.
        for dims in ((4, 4, 3), (12, 12, 8)), ks in (1e2, 1e-2)
            m, _, _ = _lr_grid(dims...; stub = ks)
            f = factor_stiffness(m)
            u = changed_solve(m, f, [ElementChange(m.frame_elements[end], :removed)], m.loads)
            mr, _, _ = _lr_grid(dims...; stub = ks, drop = length(m.frame_elements))
            ur, fr = _lr_fresh(mr, mr.loads)
            tol = 100 * _lr_cond(mr, fr) * eps()
            gd = m.nodes[end].globalID
            @test norm(u - ur) / norm(ur) <= tol
            @test norm(u[gd] - ur[gd]) / norm(ur[gd]) <= tol
            if dims == (4, 4, 3) && ks == 1e-2
                # The case really is a suspect: the smallest eigenvalue of M (the generalized
                # eigenvalue of K' against K, dense oracle) is below τ's floor √eps.
                K = Matrix(Asap._solve_stiffness(m, nothing, false, Int[])[1])
                Kc = Matrix(Asap._solve_stiffness(mr, nothing, false, Int[])[1])
                @test minimum(eigvals(Symmetric(Kc), Symmetric(K))) < sqrt(eps())
            end
        end
        # An indefinite change (a typo'd scale) is not a mechanism but must not solve.
        m, _, _ = _lr_grid(4, 4, 3)
        f = factor_stiffness(m)
        el = m.frame_elements[2]
        x = _lr_err(() -> changed_solve(m, f, [ElementChange(el, -1.5 .* el.K)], m.loads))
        @test x isa AsapAnalysisError && x.kind === :indefinite
    end

    @testset "ranking equals central differences and the forward derivative" begin
        for (dims, links) in (((1, 1, 1), false), ((4, 4, 3), false), ((1, 1, 1), true))
            m, g, lk = _lr_grid(dims...; link = links)
            f = factor_stiffness(m)
            F = load_matrix(m, f, [m.loads])
            u = vec(full_displacements(f, solve(f, F)))
            c = zeros(m.nDOFs); c[g[end, end, end].globalID[1]] = 1.0; c[g[1, 1, 2].globalID[3]] = -0.5
            el = m.frame_elements[links ? end : 2]
            ΔK = Asap._frame_K_at_nodes(el, _LR_SWAP) .- el.K
            r = change_ranking(m, f, u, c, [ElementChange(el, ΔK), ElementChange(el, :removed)])
            y(s) = dot(c, changed_solve(m, f, [ElementChange(el, s .* ΔK)], m.loads))
            h = 1e-4
            @test isapprox(r[1], (y(h) - y(-h)) / 2h; rtol = 1e-6)
            @test isapprox(r[2], -change_ranking(m, f, u, c, [ElementChange(el, el.K)])[1]; rtol = 1e-14)
            links && continue
            # E and G together scale K_e: the forward derivative on (E, G) seeded by their
            # values is the ranking of ΔK = K_e (the tangent's own path, sensitivity.jl).
            seed = ParameterSeed(frames = [el => (; E = el.section.E, G = el.section.G)])
            dU = displacement_tangent(m, f, solve(f, F), [m.loads], [seed])
            dy = dot(c, vec(full_displacements(f, dU[:, :, 1])))
            @test isapprox(change_ranking(m, f, u, c, [ElementChange(el, el.K)])[1], dy; rtol = 1e-10)
        end
    end

    @testset "refusals name the reason" begin
        m, g, _ = _lr_grid(1, 1, 1)
        el = m.frame_elements[2]
        L = m.loads
        msg(x) = x isa ArgumentError ? x.msg : ""
        fg = factor_stiffness(m; geometric_stiffness = spzeros(m.nDOFs, m.nDOFs))
        @test occursin("geometric", msg(_lr_err(() -> changed_solve(m, fg, [ElementChange(el, :removed)], L))))
        @test occursin("geometric", msg(_lr_err(() -> change_ranking(m, fg, zeros(m.nDOFs), zeros(m.nDOFs), [ElementChange(el, :removed)]))))
        fh = Asap._factor_stiffness(m; hold = [m._freeDOFs[end]])
        @test occursin("condensation", msg(_lr_err(() -> changed_solve(m, fh, [ElementChange(el, :removed)], L))))
        fs = factor_stiffness(m)
        m.frame_elements[3].section = _LR_SWAP; update!(m)
        @test occursin("changed since factoring", msg(_lr_err(() -> changed_solve(m, fs, [ElementChange(el, :removed)], L))))
        # Shells excluded
        a, b, c = g[1, 1, 2], g[2, 1, 2], g[2, 2, 2]
        msh = Model(collect(vec(g)), Asap.FrameElement[Element(e.nodeStart, e.nodeEnd, _LR_SEC) for e in m.frame_elements],
                    [ShellTri3((a, b, c), ShellSection(; t = 0.18, E = 30e9, ν = 0.2, ρ = 0.0))], m.loads[1:0])
        process!(msh)
        fx = factor_stiffness(msh; exclude_shells = true)
        @test occursin("exclude_shells", msg(_lr_err(() -> changed_solve(msh, fx, [ElementChange(msh.frame_elements[2], :removed)], msh.loads))))
    end

    @testset "bad changes and inputs name the element" begin
        m, g, _ = _lr_grid(1, 1, 1)
        f = factor_stiffness(m)
        L = m.loads
        el = m.frame_elements[2]
        cand = Element(g[1, 1, 1], g[2, 1, 2], _LR_SEC; id = :brace)
        stranger = Element(Node([9.0, 9.0, 9.0], :free), g[1, 1, 2], _LR_SEC; id = :stranger)
        bad(f_) = (x = _lr_err(f_); x isa Union{ArgumentError, DimensionMismatch} ? sprint(showerror, x) : "no throw")
        @test occursin("elementID 2", bad(() -> ElementChange(el, :bogus)))
        @test occursin("not symmetric", bad(() -> ElementChange(el, triu(ones(12, 12)))))
        @test occursin("12 × 12", bad(() -> ElementChange(el, zeros(6, 6))))
        @test occursin("non-finite", bad(() -> ElementChange(el, fill(NaN, 12, 12))))
        @test occursin("is in the model", bad(() -> changed_solve(m, f, [ElementChange(el, :added)], L)))
        @test occursin(":brace", bad(() -> changed_solve(m, f, [ElementChange(cand, :removed)], L)))
        @test occursin(":brace", bad(() -> changed_solve(m, f, [ElementChange(cand, _LR_SWAP)], L)))
        @test occursin(":stranger", bad(() -> changed_solve(m, f, [ElementChange(stranger, :added)], L)))
        @test occursin("not in the model", bad(() -> changed_solve(m, f, [ElementChange(Spring(g[2, 2, 2]; _LR_K...), :removed)], L)))
        @test occursin("no changes", bad(() -> changed_solve(m, f, ElementChange[], L)))
        @test occursin("not a node", bad(() -> changed_solve(m, f, [ElementChange(el, :removed)],
                                                             [NodeForce(stranger.nodeStart, [1.0, 0.0, 0.0])])))
        @test occursin("two changes", bad(() -> changed_solve(m, f, [ElementChange(el, :removed), ElementChange(el, :removed)], L)))
        ml, _, _ = _lr_grid(1, 1, 1)
        push!(ml.loads, LineLoad(ml.frame_elements[2], [0.0, 0.0, -1e3])); process!(ml)
        fl = factor_stiffness(ml)
        @test occursin("member load", bad(() -> changed_solve(ml, fl, [ElementChange(ml.frame_elements[2], :fixedfree)], ml.loads)))
        @test occursin("u and c", bad(() -> change_ranking(m, f, zeros(m.nDOFs - 1), zeros(m.nDOFs - 1), [ElementChange(el, :removed)])))
    end

    # DS-2 (surface audit): the member-load basis is an argument and is checked. The oracle
    # is a fresh model with the change built in and the same loads, solved from scratch.
    _LR_TIM = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0, Ay = 8e-3, Az = 8e-3)
    _LR_TIMC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 0.35e-4, Iy = 0.35 * 5e-5, J = 2e-5, ρ = 7850.0, Ay = 8e-3, Az = 8e-3)
    @testset "member loads: exact when unchanged, refused when the change moves them (mutation: check removed)" begin
        # A column carrying a point load (shear-parameter dependent) and a UDL, section Timoshenko.
        function loaded(; section = _LR_TIM, release = :fixedfixed, drop = false, swap3 = false)
            lm, lg, _ = _lr_grid(1, 1, 1)
            les = lm.frame_elements
            swap3 && (les[3].section = _LR_SWAP)
            les[2].section = section
            if release !== :fixedfixed
                le = les[2]; les[2] = Element(le.nodeStart, le.nodeEnd, le.section; release = release)
            end
            le = les[2]
            lls = Asap.AbstractLoad[lm.loads...]
            drop || push!(lls, LineLoad(le, [0.0, 0.0, -2e3]), PointLoad(le, 0.3, [0.0, 1e4, -5e3]))
            drop && deleteat!(les, 2)
            lm = Model(lm.nodes, les, lls)
            process!(lm)
            return lm, le
        end
        m, el = loaded()
        f = factor_stiffness(m)
        udl, pt = m.loads[end-1], m.loads[end]
        # (a) a section swap with a UDL only on a fixed-fixed member: its forces do not move,
        # and the update equals the fresh solve of the swapped model.
        udlonly = filter(l -> l !== pt, m.loads)
        u = changed_solve(m, f, [ElementChange(el, _LR_TIMC)], udlonly)
        mr, elr = loaded(section = _LR_TIMC)
        ur, fr = _lr_fresh(mr, mr.loads[1:end-1])
        @test norm(u - ur) / norm(ur) <= 100 * _lr_cond(mr, fr) * eps()
        # (b) the point load makes the fixed-end forces depend on Φ (a Timoshenko section):
        # a cracked section moves them, and the update refuses rather than use the old ones.
        x = _lr_err(() -> changed_solve(m, f, [ElementChange(el, _LR_TIMC)], m.loads))
        @test x isa ArgumentError && occursin("member load", x.msg) && occursin("elementID $(el.elementID)", x.msg)
        # (c) the same refusal is not a false alarm: the forces really differ (independent
        # of the check, by `q` on the rebuilt model).
        @test maximum(abs, Asap.q(mr.loads[end]) .- Asap.q(pt)) > 1e-6 * maximum(abs, Asap.q(pt))
        # (d) a release change moves the forces of a UDL too; refused with its loads, allowed without.
        x = _lr_err(() -> changed_solve(m, f, [ElementChange(el, :fixedfree)], udlonly))
        @test x isa ArgumentError && occursin("member load", x.msg)
        free = filter(l -> !(l isa Asap.ElementLoad), m.loads)
        u = changed_solve(m, f, [ElementChange(el, :fixedfree)], free)
        mr, _ = loaded(release = :fixedfree)
        ur, fr = _lr_fresh(mr, filter(l -> !(l isa Asap.ElementLoad), mr.loads))
        @test norm(u - ur) / norm(ur) <= 100 * _lr_cond(mr, fr) * eps()
        # (e) a removed member's loads must be left out; with them out it equals the fresh solve.
        x = _lr_err(() -> changed_solve(m, f, [ElementChange(el, :removed)], m.loads))
        @test x isa ArgumentError && occursin("removed", x.msg)
        u = changed_solve(m, f, [ElementChange(el, :removed)], free)
        mr, _ = loaded(drop = true)
        ur, fr = _lr_fresh(mr, mr.loads)
        @test norm(u - ur) / norm(ur) <= 100 * _lr_cond(mr, fr) * eps()
        # (f) a load on an element that no change touches is carried: exact with a loaded model.
        other = m.frame_elements[3]
        u = changed_solve(m, f, [ElementChange(other, _LR_SWAP)], m.loads)
        mr, _ = loaded(swap3 = true)
        ur, fr = _lr_fresh(mr, mr.loads)
        @test norm(u - ur) / norm(ur) <= 100 * _lr_cond(mr, fr) * eps()
    end

    @testset "a factor that no longer matches model.S is caught (mutation: dropped residual check)" begin
        m, _, _ = _lr_grid(4, 4, 3)
        f = factor_stiffness(m)
        m.S.nzval .*= 1.01                  # S edited in place: no generation bump, record unchanged
        x = _lr_err(() -> changed_solve(m, f, [ElementChange(m.frame_elements[2], :removed)], m.loads))
        @test x isa AsapAnalysisError && x.kind === :equilibrium
    end

    # changed_solve and change_ranking use no Julia threads themselves; process! does
    # (A-12). A regression guard that nothing threaded enters this path.
    @testset "1 and 4 threads give bitwise equal results" begin
        # The builder above, then both functions on the 4×4×3 frame; the bytes are compared.
        src = read(@__FILE__, String)
        builder = src[findfirst("const _LR_SEC", src).start:(findfirst("_lr_loads(m, which)", src).start - 1)]
        script = tempname() * ".jl"
        code = """
            using Asap, LinearAlgebra
            $builder
            m, g, _ = _lr_grid(4, 4, 3)
            f = factor_stiffness(m)
            ch = [ElementChange(m.frame_elements[2], :removed), ElementChange(m.frame_elements[7], _LR_SWAP)]
            u = changed_solve(m, f, ch, m.loads)
            r = change_ranking(m, f, u, u, ch)
            write(ARGS[1], u, r)
            """
        write(script, code)
        run1(t) = (out = tempname(); run(`$(Base.julia_cmd()) --startup-file=no -t $t --project=$(Base.active_project()) $script $out`); read(out))
        b1, b4 = run1(1), run1(4)
        @test length(b1) > 1000 && b1 == b4
    end
end
