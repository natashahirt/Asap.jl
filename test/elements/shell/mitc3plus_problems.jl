# Problem builders for the A-44 piece-5 studies (design note docs/mitc3plus_plan.md §9.3,
# §9.7; report docs/mitc3plus_report.md). Included by test_mitc3plus_benchmarks.jl (the
# test) and mitc3plus_report_study.jl (the full study behind the report).
#
# [2014] Lee, Lee & Bathe, Computers and Structures 138 (2014) 12–23, corpus
# `lee-lee-bathe-2014-mitc3plus`, PDF page = printed − 11. Plain Float64 SI throughout
# (the papers' problems are dimensionless; read lengths as m, E and q as Pa).
#
# The plates are assembled here directly (sparse K from each element's 18×18 global K),
# not through `Model`, so that the tying distance d can be varied in a test-only kernel
# (note Q12) and the fixed-DOF sets of [2014] can be written exactly as printed.

using Asap
using LinearAlgebra
using SparseArrays

const P5_E = 1.7472e7    # [2014] Fig. 7 and Fig. 9 captions, PDF p. 6
const P5_ν = 0.3
const P5_L = 1.0

"""A triangulated mid-surface: node coordinates (rows) and CCW triangles."""
struct P5Mesh
    X::Matrix{Float64}
    tris::Vector{NTuple{3, Int}}
end

_p5_id(i, j, N) = j * (N + 1) + i + 1

"""Split each cell of an (N+1)×(N+1) node grid: `:a` along n1→n4 ("/"), `:b` along n2→n3 ("\\")."""
function _p5_split(N, pattern::Symbol)
    tris = NTuple{3, Int}[]
    for j in 0:N-1, i in 0:N-1
        n1, n2 = _p5_id(i, j, N), _p5_id(i + 1, j, N)
        n3, n4 = _p5_id(i, j + 1, N), _p5_id(i + 1, j + 1, N)
        if pattern === :a
            push!(tris, (n1, n2, n4), (n1, n4, n3))
        elseif pattern === :b
            push!(tris, (n1, n2, n3), (n2, n4, n3))
        else
            throw(ArgumentError("pattern must be :a or :b, got :$pattern"))
        end
    end
    return tris
end

"""
Quarter of the clamped square plate ([2014] Fig. 7, PDF p. 6): [0, L]², A = (0, 0) the
clamped corner, C = (L, L) the plate centre. `graded = true` gives the distorted mesh of
[2014] Fig. 14 (PDF p. 8; "each edge is discretized in the following ratio:
L₁:L₂:L₃:…L_N = 1:2:3:…N", PDF p. 9): smallest cells at A on AB and AD and at C on DC
and BC, as drawn; interior nodes at the intersections of the lines joining matching
points of opposite edges.
"""
function clamped_mesh(N::Int; pattern::Symbol = :a, graded::Bool = false, L = P5_L)
    S(k) = k * (k + 1) / (N * (N + 1))          # cumulative 1:2:…:N from the small end
    X = zeros((N + 1)^2, 3)
    for j in 0:N, i in 0:N
        if graded
            xb, xt = L * S(i), L * (1 - S(N - i))   # AB small at A, DC small at C
            yl, yr = L * S(j), L * (1 - S(N - j))   # AD small at A, BC small at C
            # (xb, 0) + s·(xt − xb, L) = (0, yl) + r·(L, yr − yl)
            M = [xt-xb -L; L -(yr-yl)]
            s, _ = M \ [-xb, yl]
            X[_p5_id(i, j, N), 1:2] .= (xb + s * (xt - xb), s * L)
        else
            X[_p5_id(i, j, N), 1:2] .= (L * i / N, L * j / N)
        end
    end
    return P5Mesh(X, _p5_split(N, pattern))
end

"""
60° skew plate ([2014] Fig. 9, PDF p. 6): rhombus with edges 2L, corners (0, 0), (2L, 0),
(3L, √3L), (L, √3L); N × N cells split along the long diagonal (30° lines), as Fig. 9(b).
"""
function skew_mesh(N::Int; L = P5_L)
    e2 = (cosd(60), sind(60))
    X = zeros((N + 1)^2, 3)
    for j in 0:N, i in 0:N
        a, b = 2L * i / N, 2L * j / N
        X[_p5_id(i, j, N), 1:2] .= (a + b * e2[1], b * e2[2])
    end
    return P5Mesh(X, _p5_split(N, :a))
end

"""Clamped-plate quarter BCs as printed ([2014] PDF p. 7; [2004] Eq. (49), PDF p. 12):
u_x = θ_y = 0 on BC (x = L), u_y = θ_x = 0 on DC (y = L), u_x = u_y = u_z = θ_x = θ_y = 0
on AB (y = 0) and AD (x = 0). DOF order [u v w θx θy θz]; paper θ_x, θ_y ≡ Asap θx, θy
(report §1.1)."""
function clamped_bc(x, y, z = 0.0; L = P5_L, tol = 1e-9)
    f = Int[]
    (x < tol || y < tol) && append!(f, (1, 2, 3, 4, 5))
    abs(x - L) < tol && append!(f, (1, 5))
    abs(y - L) < tol && append!(f, (2, 4))
    return f
end

"""Skew-plate BCs as printed ([2014] PDF p. 8): u_z = 0 on all edges."""
function skew_bc(x, y, z = 0.0; L = P5_L, tol = 1e-9)
    s = sind(60)
    on = y < tol || abs(y - 2L * s) < tol ||       # AB and the top edge
         abs(x - y / tand(60)) < tol ||             # left edge through (0, 0)
         abs(x - 2L - y / tand(60)) < tol           # right edge through (2L, 0)
    return on ? [3] : Int[]
end

"""
`_shell_local_K` with the tying distance `d` passed explicitly (test only, note Q12): CST
membrane, MITC3+ bending and shear, condensation, drilling. At d = `MITC3PLUS_D` it must
equal production `local_K` (asserted by the test).
"""
function p5_local_K_d(el::ShellTri3, d)
    ec, Ae, S = el._ecoords_e, el.area, el.section
    iszero(S.B) || throw(ArgumentError("test kernel: uncoupled sections only"))
    gradN = zeros(3, 2); Asap._compute_gradN_Ae!(gradN, ec)
    Bm = zeros(3, 18); Asap._Bmmat!(Bm, gradN)
    K20 = zeros(20, 20)
    Asap._add_btdb!(K20, Bm, Ae, Matrix(S.A), zeros(3, 18))
    Asap._add_mitc3plus_bending_shear!(K20, zeros(3, 18), zeros(3, 18), zeros(2, 20), zeros(2, 20),
        zeros(1, 20), gradN, ec, Ae, Matrix(S.D), Matrix(S.As), d)
    K = Asap._condense_bubble!(zeros(18, 18), K20)
    return Asap._add_equilibrated_drilling!(K, gradN, el.drilling_scale)
end

"""
    p5_solve(mesh, t; bc, q = 1.0, F_extra = nothing, κ = 5/6, drilling_scale = 1.0,
             d = nothing, fix_inplane = true, laminate = nothing) -> (u, F)

Assemble and solve the plate under the uniform pressure `q` in global −z, lumped as
q·A_xy/3 per node (A_xy the area projected on the xy plane; pA/3 is the consistent
load for w interpolated with hᵢ, note §3.3), plus the nodal vector `F_extra` (6 DOF per
node) if given; `q = 0` skips the pressure. `bc(x, y)` returns the DOFs (1…6) fixed at a
node (it gets x, y, z). `fix_inplane` also fixes u, v, θz at every node (exact for a flat isotropic plate:
membrane and drilling decouple from bending, report §1.1). `d` replaces the production
tying distance (test-only kernel). `laminate`, a `ShellSection`, replaces the isotropic section.
"""
function p5_solve(mesh::P5Mesh, t; bc, q = 1.0, F_extra = nothing, κ = 5 / 6, drilling_scale = 1.0, d = nothing,
                  fix_inplane = true, laminate = nothing, E = P5_E, ν = P5_ν)
    X, nn = mesh.X, size(mesh.X, 1)
    nodes = [Asap.Node(X[k, :], :free) for k in 1:nn]
    ne = length(mesh.tris)
    I = Vector{Int}(undef, 324ne); J = similar(I); V = Vector{Float64}(undef, 324ne)
    F = F_extra === nothing ? zeros(6nn) : copy(F_extra)
    p = 0
    for (e, tri) in enumerate(mesh.tris)
        el = laminate === nothing ?
            ShellTri3((nodes[tri[1]], nodes[tri[2]], nodes[tri[3]]), iso_section(; t = t, E = E, ν = ν, ρ = 0.0, κ = κ); drilling_scale = drilling_scale) :
            ShellTri3((nodes[tri[1]], nodes[tri[2]], nodes[tri[3]]), laminate; drilling_scale = drilling_scale,
                      material_axis = (1.0, 0.0, 0.0))
        Asap.process!(el)
        Ke = d === nothing ? el.K : Asap._shell_K_to_global!(zeros(18, 18), p5_local_K_d(el, d), el.R)
        g = [6(tri[a] - 1) + k for a in 1:3 for k in 1:6]
        for c in 1:18, r in 1:18
            p += 1; I[p] = g[r]; J[p] = g[c]; V[p] = Ke[r, c]
        end
        iszero(q) && continue
        a, b, c = X[tri[1], 1:2], X[tri[2], 1:2], X[tri[3], 1:2]
        Axy = ((b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2])) / 2
        Axy > 0 || throw(ArgumentError("triangle $e is not counter-clockwise in xy"))
        for k in tri
            F[6(k - 1) + 3] -= q * Axy / 3
        end
    end
    K = sparse(I, J, V, 6nn, 6nn)
    fixed = falses(6nn)
    for k in 1:nn
        for dof in bc(X[k, 1], X[k, 2], X[k, 3])
            fixed[6(k - 1) + dof] = true
        end
        if fix_inplane
            fixed[6(k - 1) + 1] = fixed[6(k - 1) + 2] = fixed[6(k - 1) + 6] = true
        end
    end
    free = findall(!, fixed)
    u = zeros(6nn)
    Kff = K[free, free]
    u[free] = cholesky(Symmetric((Kff + Kff') / 2)) \ F[free]
    return u, F
end

"""Index of the node at `(x, y)` (to 1e-9)."""
function p5_node(mesh::P5Mesh, x, y)
    k = findfirst(r -> hypot(mesh.X[r, 1] - x, mesh.X[r, 2] - y) < 1e-9, axes(mesh.X, 1))
    k === nothing && throw(ArgumentError("no node at ($x, $y)"))
    return k
end

"""Plate bending rigidity D = E t³ / (12 (1 − ν²))."""
p5_D(t; E = P5_E, ν = P5_ν) = E * t^3 / (12 * (1 - ν^2))

"""Centre deflection w_C and compliance Fᵀu of the clamped quarter, normalised by D/(qL⁴)
and D/(q²L⁶) (q = 1, L = 1)."""
function clamped_run(N, t; pattern = :a, graded = false, kw...)
    m = clamped_mesh(N; pattern, graded)
    u, F = p5_solve(m, t; bc = clamped_bc, kw...)
    D = p5_D(t)
    return (w = u[6(p5_node(m, P5_L, P5_L) - 1) + 3] * D, c = dot(F, u) * D)
end

"""Centre deflection and compliance of the skew plate, normalised as `clamped_run`."""
function skew_run(N, t; kw...)
    iseven(N) || throw(ArgumentError("skew N must be even (centre node)"))
    m = skew_mesh(N)
    u, F = p5_solve(m, t; bc = skew_bc, kw...)
    D = p5_D(t)
    return (w = u[6(p5_node(m, 1.5P5_L, sind(60) * P5_L) - 1) + 3] * D, c = dot(F, u) * D)
end
