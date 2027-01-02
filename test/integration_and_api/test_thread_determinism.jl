# Register A-12: the pure path the engine calls is bit-identical across thread counts,
# through process!, update! (geometry and values) and refactor!
# (build-practices rule 28). Assembly, element processing and the scatter map are
# threaded (`Threads.@threads`); each writes fixed slots, so S, and from it the factor, U,
# R, C and D, must not depend on the thread count. BLAS is pinned to one thread (Q9);
# the leg at four BLAS threads is measured and reported, not asserted.


const _A12_SCRIPT = raw"""
using Asap, LinearAlgebra, SparseArrays
LinearAlgebra.BLAS.set_num_threads(parse(Int, ARGS[1]))
# A 6 × 5 grid of beams on columns, a triangle pair in every bay (threaded shell paths),
# member loads of every kind, a spring.
sec = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 3e-4, Iy = 2e-4, J = 1e-4, ρ = 7850.0)
nx, ny, h = 6, 5, 3.0
top = [Node([4.0i, 3.5j, h], :free) for i in 0:nx, j in 0:ny]
base = [Node([4.0i, 3.5j, 0.0], :fixed) for i in 0:nx, j in 0:ny]
els = Asap.FrameElement[]
for i in 0:nx, j in 0:ny
    push!(els, Element(base[i + 1, j + 1], top[i + 1, j + 1], sec))
    i < nx && push!(els, Element(top[i + 1, j + 1], top[i + 2, j + 1], sec))
    j < ny && push!(els, Element(top[i + 1, j + 1], top[i + 1, j + 2], sec;
                             release = isodd(i) ? :joist : :fixedfixed))
end
shells = ShellTri3[]
for i in 1:nx, j in 1:ny
    a, b, c, d = top[i, j], top[i + 1, j], top[i + 1, j + 1], top[i, j + 1]
    push!(shells, ShellTri3((a, b, c), ShellSection(; t = 0.18, E = 30e9, ν = 0.2, ρ = 0.0)), ShellTri3((a, c, d), ShellSection(; t = 0.18, E = 30e9, ν = 0.2, ρ = 0.0)))
end
loads = Asap.AbstractLoad[]
for (k, el) in enumerate(els)
    el.nodeStart.position[3] == el.nodeEnd.position[3] || continue
    push!(loads, k % 3 == 0 ? LineLoad(el, [0.0, 0.0, -4e3 - k]) :
                 k % 3 == 1 ? PointLoad(el, 0.3, [1e2 * k, 0.0, -5e3]) : LineLoad(el, [0.0, 0.0, -el.section.ρ * el.section.A * 9.81]))
end
push!(loads, NodeForce(top[3, 3], [2e4, -1e4, 0.0]))
m = Model(vec(vcat(top, base)), els, shells, loads)
add_springs!(m, [Spring(top[end, end]; kx = 1e7, ky = 1e7, kz = 1e7, krx = 1e5, kry = 1e5, krz = 1e5)])
process!(m)
basis = [loads, loads[1:2:end], loads[2:2:end]]
f = factor_stiffness(m)
U = solve(f, load_matrix(m, f, basis))
rows = RecoveryRow[RecoveryRow(q, t, 0, ξ) for t in 1:length(els) for ξ in (0.0, 0.5, 1.0)
                   for q in (:P, :Vy, :Vz, :T, :Mz, :My)]
append!(rows, [RecoveryRow(q, t, 0, 0.0) for t in 1:length(shells)       # A-8 piece 5
               for q in (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)])
rm = recovery_map(m, f, rows, basis)
D = demands!(zeros(length(rows), 3), rm, f, U)
S = m.S
# Every Float64 of S, U, R, C and D, raw, in order (compared byte for byte by the parent).
io = open(ARGS[2], "w")
for x in (S.colptr, S.rowval, S.nzval, U, rm._R.colptr, rm._R.rowval, nonzeros(rm._R), rm.C, D)
    write(io, x)
end
# The update paths (review step 3 A): a node move with update!(; geometry = true)
# (threaded shell processing, the scatter map), a shell and section change with
# update!(; values_only = true) (threaded shell K), each followed by refactor! and a solve.
top[3, 3].position = top[3, 3].position .+ (0.05, -0.03, 0.02)
update!(m; geometry = true)
refactor!(f, m)
write(io, m.S.nzval, solve(f, load_matrix(m, f, basis)))
s7 = shells[7].section   # t × 1.1, the isotropic scaling of each field
shells[7].section = ShellSection(; A = 1.1 .* s7.A, B = s7.B, D = 1.1^3 .* s7.D, As = 1.1 .* s7.As,
                                  m = 1.1 * s7.m, S = s7.S, I = 1.1^3 * s7.I, t = 1.1 * s7.t)
els[4].section = Section(; A = 0.03, E = 200e9, G = 77e9, Iz = 4e-4, Iy = 2e-4, J = 1e-4, ρ = 7850.0)
update!(m; values_only = true)
refactor!(f, m)
write(io, m.S.nzval, solve(f, load_matrix(m, f, basis)))
close(io)
println("A12 ", Threads.nthreads(), " ", BLAS.get_num_threads())
"""

"""Run the A-12 script at `t` Julia threads and `blas` BLAS threads: (the thread
counts it reports, the raw bytes of S, U, R, C and D)."""
function _a12_run(t::Int, blas::Int)
    script = tempname() * ".jl"
    out = tempname()
    write(script, _A12_SCRIPT)
    cmd = `$(Base.julia_cmd()) --startup-file=no -t $t --project=$(Base.active_project()) $script $blas $out`
    line = only(filter(startswith("A12 "), readlines(cmd)))
    return split(line)[2:3], read(out)
end

@testset "A-12 thread determinism of the pure path" begin
    n1, t1 = _a12_run(1, 1)
    n4, t4 = _a12_run(4, 1)
    @test n1 == ["1", "1"] && n4 == ["4", "1"]    # the legs really ran at 1 and 4 threads
    @test length(t1) > 100_000                    # the arrays were written
    @test t1 == t4                                # S, U, R, C, D bitwise
    # BLAS leg (Q9): measured, not asserted. CHOLMOD's supernodal factor calls BLAS.
    nb, b4 = _a12_run(4, 4)
    @info "A-12 BLAS leg: S, U, R, C, D at $(nb[2]) BLAS threads are $(b4 == t1 ? "equal" : "not equal") bitwise to 1 BLAS thread (the asserted pin)."

    @testset "solve on one factor from 16 tasks equals serial" begin
        # A small frame (the T4 fixture shape): 16 different right-hand sides.
        a = Node([0.0, 0.0, 0.0], :fixed); b = Node([0.0, 0.0, 3.0], :free)
        c = Node([4.0, 1.0, 3.5], :free);  d = Node([4.0, 1.0, 0.0], :fixed)
        s = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 2e-4, J = 1.5e-4, ρ = 7850.0)
        m = Model([a, b, c, d], Asap.FrameElement[Element(a, b, s), Element(d, c, s), Element(b, c, s)],
                  Asap.AbstractLoad[NodeForce(b, [1e3, 0.0, 0.0])])
        process!(m)
        f = factor_stiffness(m)
        Fs = [reshape(collect(range(1.0, 2.0; length = length(solve_dofs(f)))) .* (1 + 0.1k), :, 1)
              for k in 0:15]
        serial = [solve(f, F) for F in Fs]
        par = fetch.([Threads.@spawn solve(f, Fs[k]) for k in 1:16])
        @test all(par[k] == serial[k] for k in 1:16)
    end
end
