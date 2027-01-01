# Proposal 0107 costs nothing on a model with no near-rigid member (1.5.0 bench gate): the
# β pass runs once per solve (post_process!), and a later call at that u, or on a model with no
# frame member, builds nothing. Counts are the pre-0107 ones (Asap 88991ac, Julia 1.12) of the
# same calls; the internal 0107 entry points must not allocate at all on these models.
using ForwardDiff   # the sensitivities' backend

function _uc_frame()
    sec = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 0.0)
    g = Dict{NTuple{3, Int}, Node}()
    for k in 0:2, j in 0:2, i in 0:2
        g[(i, j, k)] = Node([4.0i, 5.0j, 3.5k], k == 0 ? :fixed : :free)
    end
    els = Element[]
    for k in 1:2, j in 0:2, i in 0:2
        push!(els, Element(g[(i, j, k - 1)], g[(i, j, k)], sec))
        i < 2 && push!(els, Element(g[(i, j, k)], g[(i + 1, j, k)], sec))
        j < 2 && push!(els, Element(g[(i, j, k)], g[(i, j + 1, k)], sec))
    end
    loads = Asap.AbstractLoad[NodeForce(g[(i, j, k)], [1e3, 0.0, -1e4]) for i in 0:2, j in 0:2, k in 1:2]
    m = Model(collect(values(g)), els, vec(loads))
    Asap._first_order_state!(m, "guard")
    return m
end

function _uc_shell(n)
    sec = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
    grid = [Node([(i - 1) * 0.25, (j - 1) * 0.25, 0.0], (i == 1 || i == n + 1) ? :fixed : :free)
            for i in 1:(n + 1), j in 1:(n + 1)]
    shells = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, ShellTri3((a, b, c), sec)); push!(shells, ShellTri3((a, c, d), sec))
    end
    m = Model(vec(grid), shells, Asap.AbstractLoad[NodeForce(grid[n ÷ 2, j], [0.0, 0.0, -1e3]) for j in 1:(n + 1)])
    Asap._first_order_state!(m, "guard")
    return m
end

_uc_allocs(g) = (g(); @allocations g())

@testset "0107: no cost on an unflagged model" begin
    m = _uc_frame()
    f = factor_stiffness(m)
    @test Asap._live_recovery(m) === nothing && Asap._known_unflagged(m, m.u)
    rows = [RecoveryRow(q, t, 0, 0.0) for t in eachindex(m.frame_elements) for q in (:P, :Vy, :Mz)]
    basis = [m.loads]
    seeds = ParameterSeed[ParameterSeed(frames = [e => (; A = 1.0)]) for e in m.frame_elements[1:5]]
    dJdu = collect(range(-1.0, 1.0; length = m.nDOFs))
    # The public calls: strictly fewer allocations than the same call with the marker cleared,
    # which forces the β pass. Relative, so the count does not depend on the platform.
    calls = (() -> recovery_map(m, f, rows, basis),
             () -> displacement_adjoint(m, f, m.u, dJdu, seeds),
             () -> displacement_tangent(m, f, m.u, seeds))
    marker = m._unflagged
    for g in calls
        fast = _uc_allocs(g)
        m._unflagged = Asap._UNKNOWN_FLAGS
        full = _uc_allocs(g)
        m._unflagged = marker
        @test fast < full
    end
    @test Asap._known_unflagged(m, m.u)
    # The 0107 entry points themselves: nothing.
    X = reshape(m.u, :, 1)
    @test _uc_allocs(() -> Asap._map_recovery(m, f, rows, basis)) == 0
    @test _uc_allocs(() -> Asap._sens_state(m, f, X, basis, Asap._NONE_SOLVED, "guard")) == 0
    @test _uc_allocs(() -> Asap._cluster_recovery(m, f)) == 0
    # A u other than the solved one is checked, not assumed (the β pass runs, and finds nothing).
    u2 = 2 .* m.u
    @test !Asap._known_unflagged(m, u2)
    @test Asap._sens_state(m, f, reshape(u2, :, 1), basis, nothing, "guard") === nothing
    # No frame member: nothing to flag, nothing built, whatever the basis.
    s = _uc_shell(6)
    fs = factor_stiffness(s)
    cb = [Asap.AbstractLoad[NodeForce(s.nodes[k], [0.0, 0.0, -1.0])] for k in (10, 20, 30)]
    srows = [RecoveryRow(:Mxx, t, 0, 0.0) for t in eachindex(s.shell_elements)]
    @test _uc_allocs(() -> Asap._map_recovery(s, fs, srows, cb)) == 0
    Xs = zeros(s.nDOFs, 3)
    @test _uc_allocs(() -> Asap._sens_state(s, fs, Xs, cb, nothing, "guard")) == 0
    @test _uc_allocs(() -> Asap._cluster_recovery(s, fs)) == 0
end
