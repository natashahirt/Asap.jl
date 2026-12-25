#=
Exact element in P-Δ (proposal 0062 piece 2: T6 P-Δ part, T8 without member loads, J₀)
=====================================================================================

T8. One element per member with the exact element (`solve_pdelta!`) against the same frames
subdivided into n cubic-K_G elements per member (the K_G before 0062, kept in
`cubic_kg_oracle.jl`), run through the same fixed-point P-Δ (the A-469 end forces
R·((K + K_G,e)u_e + Q)). The subdivided models converge to the exact element (0062 §9 T6,
A-95's subdivision study): displacements and member end forces to 1e-6 of the n = 64 model;
the Richardson value of n = 32, 64 (h⁴, factor 16) to 1e-7. Frames: a 3D portal with
Timoshenko columns, one-end releases (torsion dropped and kept), a joist brace; and a
3×3-bay, 4-storey frame; and (piece 3) the portal with member loads (beam gravity, column
wind, point loads), against the same subdivided models with the loads split onto their
elements (the cubic models carry the first-order fixed-end forces, the exact element
Q(N) of §2.6).

Tension tie: a cantilever in tension with a lateral tip load at one element against McGuire,
Gallagher & Ziemian, Matrix Structural Analysis 2nd ed., Ex. 8.4 case 3, Δ = αL[1 −
tanh(kL)/(kL)], eq. (g), p. 226 (PDF 236), α = H/P, k² = P/EI.

J₀ (0062 §3): a member past one of its own buckling loads with its ends held, the
structure's S + ΔK still positive definite, must throw `:indefinite` naming the element: a
fixed-fixed member past its clamped load 4π²EI/L² (AISC Table C-A-7.1, theoretical K = 0.5)
and a pin-ended `FreeFree` brace past Euler π²EI/L² (McGuire Ex. 8.3 eq. c, p. 224). Just
below each, P-Δ converges.
=#

using Test
using Asap
using LinearAlgebra
using SparseArrays: sparse

@isdefined(cubic_local_Kg) || include(joinpath(@__DIR__, "cubic_kg_oracle.jl"))

_pe_release(::Asap.Element{R}) where {R} = R

"""Global cubic K_G of the state in `m.frame_elements[i].forces` (N, the most compressive
end, as the element reads it), and each element's global block."""
function _pe_cubic_Kg(m)
    I, J, V = Int[], Int[], Float64[]
    blocks = Matrix{Float64}[]
    for el in m.frame_elements
        N = min(-el.forces[1], el.forces[7])
        Kl = cubic_local_Kg(_pe_release(el), el.length, N, Asap._shear_params(el))
        Kg = transpose(el.R) * Kl * el.R
        push!(blocks, Kg)
        g = el.globalID
        for b in 1:12, a in 1:12
            push!(I, g[a]); push!(J, g[b]); push!(V, Kg[a, b])
        end
    end
    return sparse(I, J, V, m.nDOFs, m.nDOFs), blocks
end

"""The fixed-point P-Δ of `solve_pdelta!` with the cubic K_G; returns u and the A-469 end
forces of every element."""
function _pe_cubic_pdelta!(m; tol = 1e-10, max_iter = 200)
    Asap._first_order_state!(m, "test")
    fr = m._freeDOFs
    F = m._P[fr] .- m._Pf[fr]
    uprev = copy(m.u)
    for _ in 1:max_iter
        Kg, _ = _pe_cubic_Kg(m)
        f = factor_stiffness(m; geometric_stiffness = Kg)
        u = zeros(m.nDOFs); u[fr] = solve(f, F)
        m.u = u
        Asap.post_process_elements!(m)
        if norm(u - uprev) <= tol * norm(u)
            _, B = _pe_cubic_Kg(m)
            return u, [el.forces + el.R * (B[k] * u[el.globalID]) for (k, el) in enumerate(m.frame_elements)]
        end
        uprev = u
    end
    error("cubic P-Δ did not converge")
end

"""A frame from `xyz` (node coordinates), `fix` (support symbol per node) and `members`
(a, b, section, release symbol), each member split into `n` elements, and the member loads
`mloads`: `(member, :line, w)` a `LineLoad` w (global, N/m) on every element of the member,
`(member, :point, s, P)` a `PointLoad` P (N) at the fraction `s` of the member, on the element
that holds it. The original nodes come first, in order. Returns the model, the original nodes and, per member, its first and
last element."""
function _pe_frame(xyz, fix, members, loads, n, mloads = ())
    nodes = Node[Node(collect(p), s) for (p, s) in zip(xyz, fix)]
    els = Element[]
    ends = Tuple{Int, Int}[]
    sub = Dict(:fixedfixed => (:fixedfixed, :fixedfixed), :joist => (:freefixed_torsion, :fixedfree_torsion),
               :freefixed_torsion => (:freefixed_torsion, :fixedfixed), :fixedfree => (:fixedfixed, :fixedfree))
    for (a, b, sec, rel) in members
        pa, pb = collect(nodes[a].position), collect(nodes[b].position)
        chain = [nodes[a]; [Node(pa + (pb - pa) * i / n, :free) for i in 1:n-1]; nodes[b]]
        append!(nodes, chain[2:end-1])
        i0 = length(els) + 1
        for i in 1:n
            r = n == 1 ? rel : i == 1 ? sub[rel][1] : i == n ? sub[rel][2] : :fixedfixed
            push!(els, Element(chain[i], chain[i + 1], sec; release = r))
        end
        push!(ends, (i0, length(els)))
    end
    ld = Asap.AbstractLoad[NodeForce(nodes[i], f) for (i, f) in loads]
    for (k, kind, args...) in mloads
        i0, i1 = ends[k]
        if kind === :line
            append!(ld, [LineLoad(els[i], args[1]) for i in i0:i1])
        else
            s = args[1] * n
            j = min(floor(Int, s), n - 1)
            push!(ld, PointLoad(els[i0 + j], s - j, args[2]))
        end
    end
    return Model(nodes, els, ld), ends
end

const _PE_COL_BE = Section(; A = 8e-3, E = 200e9, G = 77e9, Iz = 6e-5, Iy = 2.5e-5, J = 3e-6, ρ = 7850.0)
const _PE_COL = Section(; A = 8e-3, E = 200e9, G = 77e9, Iz = 6e-5, Iy = 2.5e-5, J = 3e-6, ρ = 7850.0,
                        Ay = 2.5e-3, Az = 4e-3)                       # m², Pa, m⁴ (Timoshenko)
const _PE_BEAM = Section(; A = 6e-3, E = 200e9, G = 77e9, Iz = 9e-5, Iy = 1.5e-5, J = 2e-6, ρ = 7850.0)
const _PE_BRACE = Section(; A = 1.5e-3, E = 200e9, G = 77e9, Iz = 1e-6, Iy = 1e-6, J = 2e-6, ρ = 7850.0)

function _pe_portal(col = _PE_COL)
    xy = ((0.0, 0.0), (6.0, 0.0), (6.0, 5.0), (0.0, 5.0))
    xyz = [(x, y, z) for z in (0.0, 3.5, 7.0) for (x, y) in xy]
    fix = [k <= 4 ? :fixed : :free for k in 1:12]
    id(i, j) = 4j + i                                                  # i ∈ 1:4, storey j ∈ 0:2
    members = Any[]
    for j in 0:1, i in 1:4
        push!(members, (id(i, j), id(i, j + 1), col, :fixedfixed))
    end
    for j in 1:2, i in 1:4
        rel = (j, i) == (1, 2) ? :freefixed_torsion : (j, i) == (2, 3) ? :fixedfree : :fixedfixed
        push!(members, (id(i, j), id(mod1(i + 1, 4), j), _PE_BEAM, rel))
    end
    push!(members, (id(1, 0), id(2, 1), _PE_BRACE, :joist))
    loads = Any[]
    for j in 1:2, i in 1:4
        push!(loads, (id(i, j), [i == 1 ? 6e3 * j : 0.0, i == 3 ? -4e3 * j : 0.0, -5e5]))   # N
    end
    return xyz, fix, members, loads
end

"""The portal with member loads (0062 piece 3): gravity line loads on the beams (the
released ones included), wind on two columns (a line load and a point load at 0.3 of the
height), a point load on a beam at 0.3 of its span."""
function _pe_portal_loaded(col = _PE_COL)
    xyz, fix, members, loads = _pe_portal(col)
    for i in eachindex(loads)
        loads[i] = (loads[i][1], [loads[i][2][1], loads[i][2][2], -3e5])          # N
    end
    mloads = Any[(k, :line, [0.0, 0.0, -2e4]) for k in 9:16]                       # N/m
    push!(mloads, (1, :line, [1.5e3, 0.0, 0.0]), (6, :point, 0.3, [4e3, -2e3, 0.0]),
          (9, :point, 0.3, [0.0, 0.0, -3e4]))
    return xyz, fix, members, loads, mloads
end

function _pe_tower()                                                   # 3 × 3 bays, 4 storeys
    xyz = [(4.0x, 5.0y, 3.2z) for z in 0:4 for y in 0:3 for x in 0:3]
    fix = [k <= 16 ? :fixed : :free for k in eachindex(xyz)]
    id(x, y, z) = 16z + 4y + x + 1
    members = Any[]
    for z in 0:3, y in 0:3, x in 0:3
        push!(members, (id(x, y, z), id(x, y, z + 1), _PE_COL, :fixedfixed))
    end
    for z in 1:4, y in 0:3, x in 0:2
        push!(members, (id(x, y, z), id(x + 1, y, z), _PE_BEAM, :fixedfixed))
    end
    for z in 1:4, y in 0:2, x in 0:3
        push!(members, (id(x, y, z), id(x, y + 1, z), _PE_BEAM, :fixedfixed))
    end
    loads = Any[(id(x, y, z), [3e3, 1.5e3, -3e5]) for z in 1:4 for y in 0:3 for x in 0:3]
    return xyz, fix, members, loads
end

"""Exact element at n = 1 (`solve_pdelta!`), cubic models at each n: displacements of the
original nodes and member end forces (first element's start, last element's end)."""
function _pe_compare(spec, ns)
    xyz, fix, mem, ld = spec
    ml = length(spec) > 4 ? spec[5] : ()
    m1, _ = _pe_frame(xyz, fix, mem, ld, 1, ml)
    solve_pdelta!(m1; max_iter = 200, tol = 1e-13)
    fr = m1._freeDOFs
    F = m1._P[fr] .- m1._Pf[fr] .- Asap._pdelta_load_shift!(m1, false)[fr]   # P − Pf(N) (0062 §3)
    @test norm(((m1.S + assemble_geometric_stiffness(m1)) * m1.u)[fr] - F) <= 1e-8 * norm(F)
    g = reduce(vcat, [m1.nodes[i].globalID for i in eachindex(xyz)])
    u1 = m1.u[g]
    f1 = [copy(el.forces) for el in m1.frame_elements]
    U, Fm = Dict{Int, Vector{Float64}}(), Dict{Int, Vector{Vector{Float64}}}()
    for n in ns
        mn, en = _pe_frame(xyz, fix, mem, ld, n, ml)
        un, fn = _pe_cubic_pdelta!(mn)
        U[n] = un[reduce(vcat, [mn.nodes[i].globalID for i in eachindex(xyz)])]
        Fm[n] = [vcat(fn[a][1:6], fn[b][7:12]) for (a, b) in en]
    end
    uerr(v) = maximum(abs, v - u1) / maximum(abs, u1)
    ferr(Fs) = maximum(k -> norm(Fs[k] - f1[k]) / norm(f1[k]), eachindex(f1))
    lat(v) = norm(v[1:6:end])                                  # global X sway of the original nodes
    return u1, f1, U, Fm, uerr, ferr, lat
end

@testset "0062 piece 2: exact element in P-Δ (T6, T8, J₀)" begin
    # Measured (frames above): Timoshenko errors fall 4.1×, 4.0× per halving (the A-95
    # cubic's Φ terms are consistent to O(h²)), Bernoulli–Euler 15.8× (h⁴); a limit other
    # than the exact element would show ratios tending to 1. Richardson of the two finest
    # at that order: portal 1.4e-9, tower 4.4e-9 (forces), Bernoulli 1.8e-10.
    @testset "$name" for (name, spec, p, ns) in (("portal, Timoshenko columns, releases, joist brace", _pe_portal(), 2, (16, 32, 64)),
                                                ("portal, Bernoulli–Euler columns", _pe_portal(_PE_COL_BE), 4, (16, 32)),
                                                ("3×3 bays, 4 storeys", _pe_tower(), 2, (16, 32, 64)),
                                                ("portal with member loads, Timoshenko (piece 3)", _pe_portal_loaded(), 2, (16, 32, 64)),
                                                ("portal with member loads, Bernoulli–Euler (piece 3)", _pe_portal_loaded(_PE_COL_BE), 4, (16, 32)))
        u1, f1, U, Fm, uerr, ferr, lat = _pe_compare(spec, ns)
        a, b = ns[end - 1], ns[end]
        q = 2.0^p
        @test 0.85q < uerr(U[ns[1]]) / uerr(U[ns[2]]) < 1.15q        # converges, at order p, to the exact element
        if b == 64
            @test uerr(U[64]) <= 1e-6 && ferr(Fm[64]) <= 1e-6        # T8: n = 64 model to 1e-6
        end
        @test uerr((q * U[b] - U[a]) / (q - 1)) <= 1e-8               # T6: Richardson limit
        @test ferr([(q * Fm[b][k] - Fm[a][k]) / (q - 1) for k in eachindex(f1)]) <= 1e-8
        # From below (stiffer models, the same load). With member loads the cubic models'
        # load changes with n too (first-order fixed-end forces per sub-element), so the
        # argument does not hold; measured: the loaded portals converge from above.
        length(spec) > 4 || @test lat(U[ns[1]]) < lat(U[ns[2]]) < lat(u1)
    end

    @testset "tension tie: McGuire Ex. 8.4 case 3, eq. (g), one element" begin
        L, EI, P, H = 4.0, 200e9 * 3e-5, 2.0e6, 5e3                    # m, N·m², N, N
        sec = Section(; A = 8e-3, E = 200e9, G = 77e9, Iz = 3e-5, Iy = 3e-5, J = 3e-6, ρ = 7850.0)
        n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, L], :free)]
        m = Model(n, Element[Element(n[1], n[2], sec)], Asap.AbstractLoad[NodeForce(n[2], [H, 0.0, P])])
        solve_pdelta!(m; max_iter = 50, tol = 1e-13)
        k = sqrt(P / EI)
        @test m.u[n[2].globalID[1]] ≈ (H / P) * L * (1 - tanh(k * L) / (k * L)) rtol = 1e-10
        @test m.frame_elements[1].forces[7] ≈ P rtol = 1e-12           # N = +P, tension
    end

    # A member past one of its own buckling loads with its ends held: only the axial DOF of
    # the top node is free, so S + ΔK is the 1×1 EA/L and factors at any load.
    @testset "J₀: $(rel), past $(label)" for (rel, label, Pc) in
            ((:fixedfixed, "the clamped load 4π²EI/L²", L -> 4π^2 * 200e9 * 3e-5 / L^2),
             (:freefree, "Euler π²EI/L² (pin-ended brace)", L -> π^2 * 200e9 * 3e-5 / L^2))
        L = 3.0
        sec = Section(; A = 8e-3, E = 200e9, G = 77e9, Iz = 3e-5, Iy = 3e-5, J = 3e-6, ρ = 7850.0)
        function held(P)
            n = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, L], [false, false, true, false, false, false])]
            Model(n, Element[Element(n[1], n[2], sec; release = rel)], Asap.AbstractLoad[NodeForce(n[2], [0.0, 0.0, -P])])
        end
        solve_pdelta!(held(0.98 * Pc(L)); max_iter = 20, tol = 1e-12)
        err = try solve_pdelta!(held(1.02 * Pc(L)); max_iter = 20); nothing catch e; e end
        @test err isa AsapAnalysisError && err.kind == :indefinite
        @test occursin("frame element", err.message) && occursin("elementID = 1", err.message)
        @test_throws AsapAnalysisError assemble_geometric_stiffness(begin m = held(1.02 * Pc(L)); Asap._first_order_state!(m, "test"); m end)
    end
end
