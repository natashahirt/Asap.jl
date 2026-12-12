# Precompile workload (review step 3 A): the engine's pure path on a small frame and a
# meshed slab, run once while the package image is built, so their compiled code is
# cached. Included from Asap.jl only while generating the image (`jl_generating_output`),
# never at load. The thread pools are filled first, as `__init__` does at load (it refills
# them). Measured 11 Dec 2026, fresh process, julia 1.12.4, -t 1: first frame solve
# 4.0 s → 0.26 s, first pure path (load_matrix, recovery_map, demands!) 1.3 s → 0.015 s,
# first meshed-slab solve 5.9 s → 0.033 s; `using Asap` 0.35 s → 0.52 s; precompiling
# Asap 3 s → 20 s.
let
    _init_thread_pools!()
    a = Node([0.0, 0.0, 0.0], :fixed); b = Node([3.0, 0.0, 0.0], :free); c = Node([3.0, 4.0, 0.0], :fixed)
    s = Section(0.01, 200e9, 77e9, 1e-4, 2e-4, 1.5e-4, 7850.0)
    els = Element[Element(a, b, s), Element(b, c, s; release = :freefixed)]
    ldf = AbstractLoad[NodeForce(b, [0.0, 0.0, -1e3]), LineLoad(els[1], [0.0, 0.0, -1e3]),
                       PointLoad(els[2], 0.5, [0.0, 0.0, -1e3])]
    m = Model([a, b, c], els, ldf)
    process!(m)
    f = factor_stiffness(m)
    U = solve(f, load_matrix(m, f, [m.loads]))
    rows = RecoveryRow[RecoveryRow(q, 1, 0, 0.5) for q in (:P, :Vy, :Vz, :T, :My, :Mz)]
    push!(rows, RecoveryRow(:u, 2, 3, 0.0), RecoveryRow(:reaction, 1, 3, 0.0))
    demands!(zeros(length(rows), 1), recovery_map(m, f, rows, [m.loads]), f, U)
    update!(m; values_only = true); refactor!(f, m)
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :fixed)
    n3 = Node([4.0, 3.0, 0.0], :fixed); n4 = Node([0.0, 3.0, 0.0], :fixed)
    sh = Shell((n1, n2, n3, n4), ShellSection(0.2, 30e9, 0.2; ρ = 0.0); n = 4)
    ms = Model([n1, n2, n3, n4], sh, AbstractLoad[AreaLoad(sh, 1e3)])
    process!(ms)
    fs = factor_stiffness(ms)
    Us = solve(fs, load_matrix(ms, fs, [ms.loads]))
    rs = RecoveryRow[RecoveryRow(q, 1, 0, 0.0) for q in (:Mxx, :Myy, :Mxy, :Qxz, :Qyz)]
    demands!(zeros(length(rs), 1), recovery_map(ms, fs, rs, [ms.loads]), fs, Us)
end
