# Full study behind docs/mitc3plus_report.md (A-44 piece 5). Not part of runtests.jl:
# it runs the complete grids (N up to 128 against N = 256 references, all sweeps and
# weird configurations, ~1–2 min); test_mitc3plus_benchmarks.jl runs a subset with the
# same windows. Run from the Asap root:
#   julia --project=<env with Asap, Test> test/elements/shell/mitc3plus_report_study.jl
# Prints the report's tables (markdown) to stdout. Relations and windows: report §1,
# written before the runs.

include(joinpath(@__DIR__, "mitc3plus_problems.jl"))
include(joinpath(@__DIR__, "..", "..", "test_helpers.jl"))   # _angle_ply_section (A-753)
using Printf

const TS = (1e-2, 1e-3, 1e-4)
f3(x) = @sprintf("%.3g", x)
f5(x) = @sprintf("%.6g", x)
tl(t) = "1/" * string(round(Int, 1 / t))
row(xs...) = println("| ", join(xs, " | "), " |")

# ---------------------------------------------------------------- clamped plate
println("\n### Clamped plate (centre w·D/(qL⁴); e, ρ, C₂ = e·N²; e_c compliance error)\n")
Ns = (4, 8, 16, 32, 64)
cref = Dict(); clamped = Dict()
for t in TS, pat in (:a, :b)
    cref[(pat, t)] = clamped_run(256, t; pattern = pat)
    for N in Ns
        clamped[(pat, t, N)] = clamped_run(N, t; pattern = pat)
    end
end
for pat in (:a, :b)
    println("\nPattern ($pat); reference: pattern (a), N = 256\n")
    row("t/L", "N", "w", "e", "ρ = e(N)/e(2N)", "C₂", "e_c", "ρ_c")
    row("---", "---", "---", "---", "---", "---", "---", "---")
    for t in TS
        ref = cref[(:a, t)]
        e(N) = abs(clamped[(pat, t, N)].w - ref.w) / abs(ref.w)
        ec(N) = abs(clamped[(pat, t, N)].c - ref.c) / abs(ref.c)
        for N in Ns
            ρ = N < 64 ? f3(e(N) / e(2N)) : "–"
            ρc = N < 64 ? f3(ec(N) / ec(2N)) : "–"
            row(tl(t), N, f5(clamped[(pat, t, N)].w), f3(e(N)), ρ, f3(e(N) * N^2), f3(ec(N)), ρc)
        end
    end
end
println("\nReferences (N = 256): ")
row("t/L", "w_ref (a)", "w_ref (b)", "|a − b|/a", "c_ref (a)")
row("---", "---", "---", "---", "---")
for t in TS
    a, b = cref[(:a, t)], cref[(:b, t)]
    row(tl(t), f5(a.w), f5(b.w), f3(abs(a.w - b.w) / abs(a.w)), f5(a.c))
end
println("\nW2: max_t C₂ / min_t C₂")
for pat in (:a, :b), N in (16, 32, 64)
    C = [abs(clamped[(pat, t, N)].w - cref[(:a, t)].w) / abs(cref[(:a, t)].w) * N^2 for t in TS]
    println("  ($pat) N = $N: ", f3(maximum(C) / minimum(C)))
end
println("W4: |w_ref(1e-3) − w_ref(1e-4)|/w = ", f3(abs(cref[(:a, 1e-3)].w - cref[(:a, 1e-4)].w) / abs(cref[(:a, 1e-4)].w)))
println("W5: c ordering (1/100 ≥ 1/1000 ≥ 1/10000) at every N, both patterns: ",
        all(clamped[(p, 1e-2, N)].c >= clamped[(p, 1e-3, N)].c >= clamped[(p, 1e-4, N)].c for p in (:a, :b), N in Ns))

# ---------------------------------------------------------------- skew plate
println("\n### Skew plate (reference N = 256; C₁ = e·N)\n")
Nsk = (8, 16, 32, 64, 128)
sref = Dict(t => skew_run(256, t) for t in TS)
skew = Dict((t, N) => skew_run(N, t) for t in TS for N in Nsk)
row("t/L", "N", "w", "e", "ρ", "C₁", "e_c", "ρ_c")
row("---", "---", "---", "---", "---", "---", "---", "---")
for t in TS
    ref = sref[t]
    e(N) = abs(skew[(t, N)].w - ref.w) / abs(ref.w)
    ec(N) = abs(skew[(t, N)].c - ref.c) / abs(ref.c)
    for N in Nsk
        ρ = N < 128 ? f3(e(N) / e(2N)) : "–"
        ρc = N < 128 ? f3(ec(N) / ec(2N)) : "–"
        row(tl(t), N, f5(skew[(t, N)].w), f3(e(N)), ρ, f3(e(N) * N), f3(ec(N)), ρc)
    end
end
for t in TS
    println("w_ref(", tl(t), ", N = 256) = ", f5(sref[t].w), ", c_ref = ", f5(sref[t].c))
end
println("S2: max_t C₁ / min_t C₁")
for N in (32, 64, 128)
    C = [abs(skew[(t, N)].w - sref[t].w) / abs(sref[t].w) * N for t in TS]
    println("  N = $N: ", f3(maximum(C) / minimum(C)))
end
println("S3: c ordering at every N: ", all(skew[(1e-2, N)].c >= skew[(1e-3, N)].c >= skew[(1e-4, N)].c for N in Nsk))

# ---------------------------------------------------------------- d sweep
println("\n### d sweep (test-only kernel)\n")
ds = (1 / 6, 1 / 10, 1 / 100, 1 / 10_000)
let
    # [2014] Fig. 4(a) triangle (PDF p. 3), Table 3 setting (PDF p. 5): t = 1e-4, κ = 1,
    # E = 1.7472e7, ν = 0.3; condensed, no drilling, θz rows dropped (15 DOFs).
    nodes = (Asap.Node([0.0, 0.0, 0.0], :free), Asap.Node([1.0, 0.0, 0.0], :free), Asap.Node([0.0, 1.0, 0.0], :free))
    el = ShellTri3(nodes, iso_section(; t = 1e-4, E = P5_E, ν = P5_ν, ρ = 0.0, κ = 1.0); drilling_scale = 0.0); Asap.process!(el)
    keep = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
    # The in-plane twisting mode (note §1; [2014] Fig. 4, PDF p. 3): (θx, θy) =
    # k(x − xc, y − yc), w = 0, which has zero constant curvature. The eigenvector with
    # the largest overlap with it is taken as the twist.
    xc = yc = 1 / 3
    v = zeros(18)
    for (i, (x, y)) in enumerate(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
        v[6(i - 1) + 4] = x - xc; v[6(i - 1) + 5] = y - yc
    end
    v = v[keep] / norm(v[keep])
    λtw = Dict{Float64, Float64}(); ov = Dict{Float64, Float64}()
    row("d", "λ_twist", "λ_twist/λmax", "overlap", "λ(d)/λ(1e-4)", "(10⁴d)²", "deviation")
    row("---", "---", "---", "---", "---", "---", "---")
    for d in ds
        K = Symmetric(p5_local_K_d(el, d)[keep, keep])
        F = eigen(K)
        o = abs.(F.vectors' * v)
        k = argmax(o)
        λtw[d] = F.values[k]; ov[d] = o[k]
    end
    for d in ds
        r = λtw[d] / λtw[1e-4]; p = (1e4 * d)^2
        Kd = Symmetric(p5_local_K_d(el, d)[keep, keep])
        row(f3(d), f5(λtw[d]), f3(λtw[d] / eigmax(Kd)), f3(ov[d]), f5(r), f5(p), f3(r / p - 1))
    end
    println("\nPlate, clamped (a), N = 16, t/L = 1/1000:")
    w0 = clamped_run(16, 1e-3; d = 1e-4).w
    for d in ds
        w = clamped_run(16, 1e-3; d = d).w
        println("  d = ", f3(d), ": w = ", f5(w), ", (w − w(1e-4))/w(1e-4) = ", f3((w - w0) / w0))
    end
end

# ---------------------------------------------------------------- t/L sweep
println("\n### t/L sweep (clamped (a), N = 16, own N = 256 reference)\n")
row("t/L", "w(16)", "w_ref", "e(16)", "c(16)")
row("---", "---", "---", "---", "---")
tsw = (1e-1, 1e-2, 1e-3, 1e-4)
cs = Float64[]
for t in tsw
    r16 = clamped_run(16, t); rr = t == 1e-1 ? clamped_run(256, t) : cref[(:a, t)]
    push!(cs, r16.c)
    row(tl(t), f5(r16.w), f5(rr.w), f3(abs(r16.w - rr.w) / abs(rr.w)), f5(r16.c))
end
println("c ordering: ", issorted(cs; rev = true))

# ---------------------------------------------------------------- distortion
println("\n### Distorted mesh ([2014] Fig. 14 grading), reference uniform (a) N = 256\n")
row("t/L", "N", "w", "e", "ρ", "C₂", "e/e_uniform")
row("---", "---", "---", "---", "---", "---", "---")
graded = Dict((t, N) => clamped_run(N, t; graded = true) for t in TS for N in Ns)
for t in TS
    ref = cref[(:a, t)]
    e(N) = abs(graded[(t, N)].w - ref.w) / abs(ref.w)
    eu(N) = abs(clamped[(:a, t, N)].w - ref.w) / abs(ref.w)
    for N in Ns
        row(tl(t), N, f5(graded[(t, N)].w), f3(e(N)), N < 64 ? f3(e(N) / e(2N)) : "–", f3(e(N) * N^2), f3(e(N) / eu(N)))
    end
end
for N in (32, 64)
    C = [abs(graded[(t, N)].w - cref[(:a, t)].w) / abs(cref[(:a, t)].w) * N^2 for t in TS]
    println("max_t C₂/min_t C₂ at N = $N: ", f3(maximum(C) / minimum(C)))
end

# ---------------------------------------------------------------- κ
println("\n### κ = 5/6 vs 1 (clamped (a), N = 16)\n")
row("t/L", "c(5/6)", "c(1)", "(c(5/6) − c(1))/c(1)", "5(t/L)²")
row("---", "---", "---", "---", "---")
for t in tsw
    a = clamped_run(16, t; κ = 5 / 6).c; b = clamped_run(16, t; κ = 1.0).c
    row(tl(t), f5(a), f5(b), f3((a - b) / b), f3(5t^2))
end

# ---------------------------------------------------------------- drilling
println("\n### Drilling scale\n")
function cook(scale; n = 16)
    W, H, Hf = 48.0, 44.0, 16.0
    X = zeros((n + 1)^2, 3)
    for j in 0:n, i in 0:n
        x = i / n * W; y0 = j / n * H
        X[_p5_id(i, j, n), 1:2] .= (x, y0 + (x / W) * (H - y0 / H * (H - Hf)))
    end
    m = P5Mesh(X, _p5_split(n, :a))
    F = zeros(6size(X, 1))
    right = sort(filter(k -> abs(X[k, 1] - W) < 1e-9, axes(X, 1)); by = k -> X[k, 2])
    for (a, k) in enumerate(right)
        lo = a == 1 ? X[k, 2] : (X[right[a - 1], 2] + X[k, 2]) / 2
        hi = a == length(right) ? X[k, 2] : (X[right[a + 1], 2] + X[k, 2]) / 2
        F[6(k - 1) + 2] = (hi - lo) / Hf
    end
    u, _ = p5_solve(m, 1.0; bc = (x, y, z) -> x < 1e-9 ? collect(1:6) : Int[], q = 0.0,
                       F_extra = F, fix_inplane = false, E = 1.0, ν = 1 / 3, drilling_scale = scale)
    return u[6(p5_node(m, W, 52.0) - 1) + 2]
end
row("scale", "Cook u_tip (16×16)", "plate w, u v θz free", "plate w / w(fixed) − 1")
row("---", "---", "---", "---")
wfix = clamped_run(16, 1e-3).w
for s in (0.1, 1.0, 10.0)
    wfree = clamped_run(16, 1e-3; fix_inplane = false, drilling_scale = s).w
    row(s, f5(cook(s)), f5(wfree), f3(wfree / wfix - 1))
end

# ---------------------------------------------------------------- needle / near-collinear
println("\n### Needle and near-collinear single elements (t = 0.01, E = 3e10, ν = 0.2)\n")
row("shape", "a", "# |λ| ≤ 1e-12 λmax", "λ₇/λmax", "λ₆/λmax")
row("---", "---", "---", "---", "---")
for (name, P) in (("needle", a -> (0.0, 0.0, 1.0, 0.0, 1.0, a)), ("near-collinear", a -> (0.0, 0.0, 1.0, 0.0, 0.5, a)))
    for a in (1.0, 1e-1, 1e-2, 1e-3, 1e-4)
        p = P(a)
        nodes = (Asap.Node([p[1], p[2], 0.0], :free), Asap.Node([p[3], p[4], 0.0], :free), Asap.Node([p[5], p[6], 0.0], :free))
        el = ShellTri3(nodes, ShellSection(; t = 0.01, E = 3e10, ν = 0.2, ρ = 0.0)); Asap.process!(el)
        λ = eigvals(Symmetric(el.K)); λm = maximum(λ)
        row(name, f3(a), count(x -> abs(x) <= 1e-12λm, λ), f3(λ[7] / λm), f3(abs(λ[6]) / λm))
    end
end

println("\nSliver in a plate (clamped (a), N = 16, t/L = 1/100; node (8, 8) towards the diagonal of cell (7, 8))\n")
function sliver_run(ε; N = 16, t = 1e-2)
    m = clamped_mesh(N)
    h = P5_L / N
    k = _p5_id(8, 8, N)
    # diagonal of cell (7, 8) runs (7, 8) → (8, 9); its midpoint is (7.5, 8.5)·h. The
    # sliver (7,8)-(8,8)-(8,9) has height ε·(h/√2) when the node sits at
    # midpoint + ε·(h/√2)·n, n the unit normal towards the old node.
    mid = [7.5h, 8.5h]; nrm = [1.0, -1.0] / sqrt(2)
    m.X[k, 1:2] .= mid .+ ε * (h / sqrt(2)) .* nrm
    u, F = p5_solve(m, t; bc = clamped_bc)
    return u[6(p5_node(m, P5_L, P5_L) - 1) + 3] * p5_D(t)
end
row("ε", "w·D/(qL⁴)", "w/w(ε=0.1) − 1")
row("---", "---", "---")
ws = Dict(ε => sliver_run(ε) for ε in (1e-1, 1e-2, 1e-3, 1e-4))
for ε in (1e-1, 1e-2, 1e-3, 1e-4)
    row(f3(ε), f5(ws[ε]), f3(ws[ε] / ws[1e-1] - 1))
end
println("unperturbed: ", f5(clamped_run(16, 1e-2).w))

# ---------------------------------------------------------------- single-node attached
println("\n### Single-node-attached triangle in a model\n")
let
    nodes = Asap.Node[]
    for j in 0:4, i in 0:4
        push!(nodes, Asap.Node([i / 4, j / 4, 0.0], i == 0 ? :fixed : :free))
    end
    shells = ShellTri3[]
    for j in 0:3, i in 0:3
        n1, n2, n3, n4 = nodes[_p5_id(i, j, 4)], nodes[_p5_id(i + 1, j, 4)], nodes[_p5_id(i, j + 1, 4)], nodes[_p5_id(i + 1, j + 1, 4)]
        push!(shells, ShellTri3((n1, n2, n4), ShellSection(; t = 0.1, E = 3e10, ν = 0.2, ρ = 0.0)), ShellTri3((n1, n4, n3), ShellSection(; t = 0.1, E = 3e10, ν = 0.2, ρ = 0.0)))
    end
    a = Asap.Node([1.3, 1.1, 0.0], :free); b = Asap.Node([1.1, 1.3, 0.0], :free)
    push!(nodes, a, b)
    push!(shells, ShellTri3((nodes[_p5_id(4, 4, 4)], a, b), ShellSection(; t = 0.1, E = 3e10, ν = 0.2, ρ = 0.0)))
    model = Model(nodes, shells, [NodeMoment(a, [100.0, 0.0, 0.0])])
    msg = try
        process!(model); "no error"
    catch err
        sprint(showerror, err)
    end
    println("process! → ", first(msg, 220))
end

# ---------------------------------------------------------------- folded plate
println("\n### Folded plate (angle section cantilever, ℓ = 20b, t = b/50)\n")
function folded(φ, ns; load)
    b, ℓ = 1.0, 20.0; t = b / 50; E, ν = 2e11, 0.3
    nx = 20ns
    d1 = (0.0, 1.0, 0.0); d2 = (0.0, cosd(φ), sind(φ))   # leg 1 in the xy plane
    # nodes: fold line s = 0 shared; leg k nodes s = 1…ns
    id = Dict{Tuple{Int, Int, Int}, Int}()
    P = Vector{NTuple{3, Float64}}()
    for i in 0:nx
        push!(P, (ℓ * i / nx, 0.0, 0.0)); id[(0, i, 0)] = length(P)
        for (k, dk) in enumerate((d1, d2)), s in 1:ns
            push!(P, (ℓ * i / nx, dk[2] * b * s / ns, dk[3] * b * s / ns)); id[(k, i, s)] = length(P)
        end
    end
    nid(k, i, s) = s == 0 ? id[(0, i, 0)] : id[(k, i, s)]
    tris = NTuple{3, Int}[]
    for k in 1:2, i in 0:nx-1, s in 0:ns-1
        n1, n2, n3, n4 = nid(k, i, s), nid(k, i + 1, s), nid(k, i, s + 1), nid(k, i + 1, s + 1)
        push!(tris, (n1, n2, n4), (n1, n4, n3))
    end
    X = reduce(vcat, [collect(p)' for p in P])
    m = P5Mesh(X, tris)
    F = zeros(6size(X, 1))
    if load === :axial
        Pax = 1e3
        for k in 1:2, s in 0:ns
            w = (s == 0 || s == ns) ? 0.5 : 1.0
            F[6(nid(k, nx, s) - 1) + 1] += Pax / 2 * w / ns
        end
        root = Set(nid(k, 0, s) for k in 1:2 for s in 0:ns)
        fold0, edge1 = nid(1, 0, 0), nid(1, 0, ns)
        bc = function (x, y, z)
            x > 1e-9 && return Int[]
            f = [1]
            (abs(y) < 1e-12 && abs(z) < 1e-12) && append!(f, (2, 3))         # fold root: u_y = u_z = 0
            (abs(y - b) < 1e-12 && abs(z) < 1e-12) && push!(f, 3)            # leg-1 edge root: u_z = 0
            return f
        end
        u, _ = p5_solve(m, t; bc, q = 0.0, F_extra = F, fix_inplane = false, E, ν)
        tip = [u[6(nid(k, nx, s) - 1) + 1] for k in 1:2 for s in 0:ns]
        exact = Pax * ℓ / (E * 2b * t)
        return maximum(abs.(tip ./ exact .- 1))
    else
        Pb = 1e3
        dir = (0.0, cosd(φ / 2), sind(φ / 2))
        tipn = nid(1, nx, 0)
        for a in 1:3
            F[6(tipn - 1) + a] = Pb * dir[a]
        end
        u, _ = p5_solve(m, t; bc = (x, y, z) -> x < 1e-9 ? collect(1:6) : Int[], q = 0.0,
                           F_extra = F, fix_inplane = false, E, ν)
        δ = sum(u[6(tipn - 1) + a] * dir[a] for a in 1:3)
        I = 2 * t * b^3 * cosd(φ / 2)^2 / 12
        return δ / (Pb * ℓ^3 / (3E * I))
    end
end
row("φ", "axial: max |u/(Pℓ/EA) − 1| (4 across)", "(8 across)", "bending δ/δ_beam (4 across)", "(8 across)")
row("---", "---", "---", "---", "---")
for φ in (30.0, π / 2)
    row("$(Int(φ))°", f3(folded(φ, 4; load = :axial)), f3(folded(φ, 8; load = :axial)),
        f5(folded(φ, 4; load = :bend)), f5(folded(φ, 8; load = :bend)))
end

# ---------------------------------------------------------------- warped mesh
println("\n### Warped mesh (clamped (a), N = 16, t/L = 1/100; u, v, θz free inside)\n")
hashu(k) = 2 * mod(sin(12.9898 * k) * 43758.5453, 1.0) - 1      # deterministic U(−1, 1)
function warped_run(δ; N = 16, t = 1e-2)
    m = clamped_mesh(N)
    h = P5_L / N
    for k in axes(m.X, 1)
        x, y = m.X[k, 1], m.X[k, 2]
        (x < 1e-9 || y < 1e-9 || abs(x - P5_L) < 1e-9 || abs(y - P5_L) < 1e-9) && continue
        m.X[k, 3] = δ * h * hashu(k)
    end
    u, _ = p5_solve(m, t; bc = clamped_bc, fix_inplane = false)
    return u[6(p5_node(m, P5_L, P5_L) - 1) + 3] * p5_D(t)
end
w0 = warped_run(0.0)
row("δ", "δh/t", "w·D/(qL⁴)", "Δw/w")
row("---", "---", "---", "---")
dw = Dict{Float64, Float64}()
for δ in (1e-3, 1e-2, 1e-1)
    w = warped_run(δ); dw[δ] = w - w0
    row(f3(δ), f3(δ / 16 / 1e-2), f5(w), f3((w - w0) / w0))
end
println("flat (u v θz free): ", f5(w0), "; flat (fixed): ", f5(clamped_run(16, 1e-2).w))
println("|Δw(1e-3)|/|Δw(1e-2)| = ", f3(abs(dw[1e-3]) / abs(dw[1e-2])))

# ---------------------------------------------------------------- laminate
println("\n### Unsymmetric laminate (clamped (a), ShellTri3 with a ply-stack ShellSection, u v θz free inside)\n")
const PLY = (E1 = 181e9, E2 = 10.3e9, G12 = 7.17e9, ν12 = 0.28, G13 = 7.17e9, G23 = 3.0e9)
ply(t, θ) = (; t, θ, ρ = 0.0, PLY...)   # θ in rad
unsym = _angle_ply_section([ply(0.03, 0.0), ply(0.05, π / 4), ply(0.02, -π / 6)])
flip = _angle_ply_section([ply(0.02, -π / 6), ply(0.05, π / 4), ply(0.03, 0.0)])
sym = ShellSection([ply(0.025, 0.0), ply(0.025, π / 2), ply(0.025, π / 2), ply(0.025, 0.0)])
function lam_run(lam, N)
    m = clamped_mesh(N)
    u, _ = p5_solve(m, 0.1; bc = clamped_bc, fix_inplane = false, laminate = lam, q = 1e3)
    return u, m
end
let
    uu, m = lam_run(unsym, 16); uf, _ = lam_run(flip, 16); us, _ = lam_run(sym, 16)
    W = 3:6:length(uu); U = sort([1:6:length(uu); 2:6:length(uu)])
    println("flip: max|w_u − w_f|/max|w| = ", f3(maximum(abs.(uu[W] - uf[W])) / maximum(abs.(uu[W]))),
            "; max|uv_u + uv_f|/max|uv| = ", f3(maximum(abs.(uu[U] + uf[U])) / maximum(abs.(uu[U]))))
    println("unsym: max|u, v|/max|w| = ", f3(maximum(abs.(uu[U])) / maximum(abs.(uu[W]))),
            "; sym: ", f3(maximum(abs.(us[U])) / maximum(abs.(us[W]))))
    wN(N) = (r = lam_run(unsym, N); r[1][6(p5_node(r[2], P5_L, P5_L) - 1) + 3])
    wr = wN(64); w8 = wN(8); w16 = wN(16); w32 = wN(32)
    e8, e16, e32 = (abs(w - wr) / abs(wr) for w in (w8, w16, w32))
    println("w(64) = ", f5(wr), "; e(8) = ", f3(e8), ", e(16) = ", f3(e16), ", e(32) = ", f3(e32),
            "; ρ(8) = ", f3(e8 / e16), ", ρ(16) = ", f3(e16 / e32))
end

# ---------------------------------------------------------------- diagnostics after misses
# Added after the first run (report §3): they explain misses; no window is changed.
println("\n### Diagnostics after the misses (report §3)\n")
let
    # D1: clamped, t/L = 1/10,000: Richardson estimate from N = 128, 256 (order 2 assumed).
    for t in TS
        w128 = clamped_run(128, t).w; w256 = cref[(:a, t)].w
        w∞ = w256 + (w256 - w128) / 3
        e(N) = abs(clamped[(:a, t, N)].w - w∞) / abs(w∞)
        println("D1 ", tl(t), ": w∞ = ", f5(w∞), "; ρ(16) = ", f3(e(16) / e(32)), ", ρ(32) = ", f3(e(32) / e(64)),
                "; e(256 vs w∞) = ", f3(abs(w256 - w∞) / abs(w∞)))
    end
    # D2: observed order of the skew plate from N = 64, 128, 256.
    for t in TS
        a, b, c = skew[(t, 64)].w, skew[(t, 128)].w, sref[t].w
        println("D2 ", tl(t), ": p = log2((w64 − w128)/(w128 − w256)) = ", f3(log2((a - b) / (b - c))))
    end
    # D3: the ĉ term's residue r = w(d)/w(10⁻⁶) − 1 against t, d and h = L/N (L = 1, the
    # half-span of the clamped plate). First run varied t and d at N = 16 only; the
    # critic's probe varied N (h) too, so N = 8…64 is swept here. Fitted law:
    # r ≈ −k·d²(h/t)²(h/L)²; k printed per run.
    for t in (1e-3, 1e-4), d in (1e-2, 1e-3, 1e-4), N in (8, 16, 32, 64)
        w = clamped_run(N, t; d = d).w; w6 = clamped_run(N, t; d = 1e-6).w
        r = w / w6 - 1; h = P5_L / N
        println("D3 ", tl(t), ", d = ", f3(d), ", N = ", N, ": r = ", f3(r),
                "; d²(h/t)²(h/L)² = ", f3(d^2 * (h / t)^2 * (h / P5_L)^2),
                "; k = −r/(d²(h/t)²(h/L)²) = ", f3(-r / (d^2 * (h / t)^2 * (h / P5_L)^2)))
    end
    for t in (1e-3, 1e-4)
        a = clamped_run(16, t; κ = 5 / 6, d = 1e-6).c; b = clamped_run(16, t; κ = 1.0, d = 1e-6).c
        println("D3 κ at d = 1e-6, ", tl(t), ": (c(5/6) − c(1))/c(1) = ", f3((a - b) / b))
    end
end

# ---------------------------------------------------------------- A-104: thick skew plate
# Why ρ3 of the soft-supported skew plate dips at t/L = 1/100 (area C, 15 Dec 2026; ~3 min,
# N up to 1024). Predictions written before the run: a soft-support boundary layer (width
# ~ t) makes the dip collapse on h/t and vanish under a clamped or hard support; a corner
# singularity does not move with t; an element defect also slows the clamped and hard cases.
println("\n### A-104: ρ3 of w (and of c) against h/t\n")
let
    ρw(f, N) = (a = f(N); b = f(2N); c = f(4N); ((a.w - b.w) / (b.w - c.w), (a.c - b.c) / (b.c - c.c)))
    memo(f) = (d = Dict{Int, Any}(); N -> get!(() -> f(N), d, N))
    hard(x, y, z = 0.0; L = P5_L, tol = 1e-9) =
        [d for (d, on) in ((3, x < tol || y < tol), (4, x < tol || abs(y - L) < tol), (5, y < tol || abs(x - L) < tol)) if on]
    soft(x, y, z = 0.0; L = P5_L, tol = 1e-9) =
        [d for (d, on) in ((3, x < tol || y < tol), (4, abs(y - L) < tol), (5, abs(x - L) < tol)) if on]
    clamped(x, y, z = 0.0) = isempty(skew_bc(x, y)) ? Int[] : [3, 4, 5]
    sq(bc, t) = memo(N -> (m = clamped_mesh(N); (u, F) = p5_solve(m, t; bc); D = p5_D(t);
                           (w = u[6(p5_node(m, P5_L, P5_L) - 1) + 3] * D, c = dot(F, u) * D)))
    cases = Any[("skew, soft (u_z = 0)", t, 2.0, memo(N -> skew_run(N, t)), (8, 16, 32, 64, 128, (t >= 1e-2 ? (256,) : ())...))
             for t in (2e-2, 1e-2, 5e-3, 2e-3, 1e-3)]
    append!(cases, [("skew, clamped", t, 2.0, memo(N -> skew_run(N, t; bc = clamped)), (8, 16, 32, 64, 128)) for t in (1e-2, 1e-3)])
    append!(cases, [(name, t, 1.0, sq(bc, t), (8, 16, 32, 64)) for (name, bc) in (("square, soft", soft), ("square, hard", hard)) for t in (1e-2, 1e-3)])
    row("case", "t/L", "N: h/t → ρ3(w) | ρ3(c)")
    for (name, t, L, f, Ns) in cases
        row(name, tl(t), join((begin r = ρw(f, N); string(N, ": ", f3(L / N / t), " → ", f3(r[1]), " | ", f3(r[2])) end for N in Ns), "; "))
    end
end
