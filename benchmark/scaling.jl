# Factor, refactor and back-substitution as model size grows (review step 3 A).
#
#   julia -t 1 --project=benchmark benchmark/scaling.jl [--quick]
#
# Curves only, no budgets: the size to budget for (register U-8) is not decided. Each
# row times one model of the two benchmark families (`frame_grid`, `shell_plate` from
# benchmarks.jl) at one BLAS thread: a fresh `factor_stiffness` (symbolic and
# numeric), an in-place `refactor!` (numeric only, on the stored symbolic analysis), and
# a back-substitution with 1 and 32 right-hand sides.
# Times are the minimum of `REPS` runs (s); allocations are of one run. The smallest
# squared Cholesky pivot over its diagonal, d²/K_pp, is printed against PIVOT_RTOL.

include(joinpath(@__DIR__, "benchmarks.jl"))

const REPS = 3

"""Minimum wall time of `REPS` calls of `f` (one warm-up first)."""
function _tmin(f)
    f()
    return minimum(@elapsed(f()) for _ in 1:REPS)
end

"""The smallest d²/K_pp over the pivots of the Cholesky factor `f` of K."""
function _min_pivot_ratio(f, m)
    K, _, _ = Asap._solve_stiffness(m, nothing, false, Int[])
    d = diag(f._F)
    p = f._F.p
    return minimum(d[j]^2 / K.data[p[j], p[j]] for j in eachindex(d))
end

function scaling_row(family, size, m)
    process!(m)
    f = factor_stiffness(m)
    n = length(solve_dofs(f))
    nnzL = nnz(sparse(f._F.L))
    t_factor = _tmin(() -> factor_stiffness(m))
    a_factor = @allocated factor_stiffness(m)
    t_refactor = _tmin(() -> refactor!(f, m))     # the numeric refactor on the stored analysis
    a_refactor = @allocated refactor!(f, m)
    F1 = randn(Xoshiro(RNG_SEED), n, 1)
    F32 = randn(Xoshiro(RNG_SEED), n, 32)
    t_b1 = _tmin(() -> solve(f, F1))
    t_b32 = _tmin(() -> solve(f, F32))
    ρ = _min_pivot_ratio(f, m)
    println(rpad(family, 6), lpad(size, 10), lpad(n, 8), lpad(nnzL, 11),
            lpad(round(t_factor; sigdigits = 3), 10), lpad(round(t_refactor; sigdigits = 3), 10),
            lpad(round(t_b1; sigdigits = 3), 10), lpad(round(t_b32; sigdigits = 3), 10),
            lpad(round(a_factor / 2^20; sigdigits = 3), 9), lpad(round(a_refactor / 2^20; sigdigits = 3), 9),
            lpad(round(ρ; sigdigits = 3), 10))
    flush(stdout)
end

quick = "--quick" in ARGS
println("julia ", VERSION, ", threads ", Threads.nthreads(), ", BLAS ", BLAS.get_num_threads(),
        "; PIVOT_RTOL = ", Asap.PIVOT_RTOL)
println(rpad("model", 6), lpad("size", 10), lpad("dofs", 8), lpad("nnz(L)", 11),
        lpad("factor s", 10), lpad("refac s", 10), lpad("bsub1 s", 10), lpad("bsub32 s", 10),
        lpad("fac MiB", 9), lpad("ref MiB", 9), lpad("min d²/Kpp", 10))
for (nx, nz) in (quick ? ((4, 4), (8, 4)) : ((4, 4), (8, 6), (12, 8), (16, 10), (24, 12), (32, 12)))
    scaling_row("frame", "$(nx)x$(nx)x$(nz)", frame_grid(nx, nx, nz))
end
for n in (quick ? (10, 20) : (20, 40, 60, 90, 120, 160))
    scaling_row("shell", "$(n)x$(n)", shell_plate(n))
end

# The certified sparse eigen solve (0066 T12) as the frame grows: modal (10 modes), the exact
# frame buckling solve (6 roots) and `critical_load_factor`, each the minimum of `REPS` runs
# (s). The suite times the 8k-DOF frame against a budget (`eigen` group); these are curves.
println()
println(rpad("model", 6), lpad("size", 10), lpad("dofs", 8), lpad("modal s", 10),
        lpad("buckle s", 10), lpad("clf s", 10))
for (nx, nz) in (quick ? ((4, 4), (8, 4)) : ((8, 6), (12, 8), (16, 10), (24, 14)))
    m = frame_grid(nx, nx, nz; lateral = 5e3u"N", gravity = -2e5u"N")
    process!(m)
    tm = _tmin(() -> modal_analysis(m; n_modes = 10))
    tb = _tmin(() -> solve_buckling!(m; n = 6))
    tc = _tmin(() -> critical_load_factor(m))
    println(rpad("frame", 6), lpad("$(nx)x$(nx)x$(nz)", 10), lpad(length(m.freeDOFs), 8),
            lpad(round(tm; sigdigits = 3), 10), lpad(round(tb; sigdigits = 3), 10),
            lpad(round(tc; sigdigits = 3), 10))
    flush(stdout)
end
