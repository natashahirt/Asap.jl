# Bitwise result snapshot of Asap for the A-7 refactor (plain-SI Float64 core).
#
#   julia --project=<env> snapshot/snapshot.jl out.jls
#
# Builds a fixed, deterministic set of models with Unitful inputs and runs every
# public analysis on them. Every numerical result is normalised by `_si` (SI base
# units, Float64) into a nested Dict{String,Any} whose leaves are plain arrays
# (Float64 values; Int for DOF numbering and sparse patterns; a few Bool/Symbol
# leaves for flags), then serialised. It must run unchanged before and after A-7:
# it never reads a field's type, only its value through `_si`.
#
# Eigenvector sign convention (`_signfix`): each column is multiplied by the sign
# of its largest-magnitude entry (the first such index), so the largest entry is
# positive. Asap's own normalisation (mass or unit-max) is kept; only the sign is
# fixed, which removes LAPACK's arbitrary sign without reordering anything.
using Asap, Unitful, LinearAlgebra, SparseArrays, Serialization
using Random: MersenneTwister
using ForwardDiff          # loads AsapForwardDiffExt: displacement_tangent/_adjoint
using Meshes: Meshes, Point

# =============================================================================
# Normalisation
# =============================================================================

# `_si` relies on Unitful's default preferred units being SI; fail loudly if changed.
@assert upreferred(u"ft") == u"m" && upreferred(u"kN") == u"kg*m/s^2" && upreferred(u"psi") == u"kg/(m*s^2)"
_si(x::Unitful.Quantity) = Float64(ustrip(upreferred(unit(x)), x))   # SI base units (asserted above)
_si(x::Real) = Float64(x)

"""Any numeric value or container → plain Float64 Array (SI)."""
_f(x::Union{Real, Unitful.Quantity}) = Float64[_si(x)]
_f(x::Tuple) = Float64[_si(v) for v in x]
_f(x::NamedTuple) = Float64[_si(v) for v in values(x)]
function _f(x::AbstractVector)
    isempty(x) && return Float64[]
    first(x) isa Union{Real, Unitful.Quantity} && return Float64[_si(v) for v in x]
    rows = [_f(v) for v in x]                  # vector of vectors/tuples → matrix, one row each
    n = length(rows[1])
    all(r -> length(r) == n, rows) || error("_f: ragged vector of vectors")
    M = Matrix{Float64}(undef, length(rows), n)
    for (i, r) in enumerate(rows)
        M[i, :] .= r
    end
    return M
end
_f(x::AbstractMatrix) = Matrix{Float64}(map(_si, x))

function _sp(A::SparseMatrixCSC)
    return Dict{String, Any}("colptr" => copy(A.colptr), "rowval" => copy(A.rowval),
                             "nzval" => Vector{Float64}(A.nzval), "size" => [size(A)...])
end

"""Record a matrix as it is returned: sparse → full structure (colptr/rowval/nzval,
explicit zeros and their signs kept); dense → Matrix{Float64}. Never converts."""
_mat(A::SparseMatrixCSC) = _sp(A)
_mat(A::AbstractMatrix) = _f(A)

"""Sign-normalise eigenvector columns: largest-|.| entry (first index) made positive."""
function _signfix(V::AbstractMatrix)
    W = Matrix{Float64}(V)
    for j in axes(W, 2)
        k = argmax(abs.(view(W, :, j)))
        W[k, j] < 0 && (W[:, j] .*= -1)
    end
    return W
end

sub!(d::Dict, k::String) = get!(() -> Dict{String, Any}(), d, k)

const _SKIP = Union{Asap.AbstractElement, Asap.AbstractNode, AbstractModel, Factorization,
                    Function, AbstractDict, Asap.AbstractLoad}

"""Generic harvest of a result struct: numeric fields → arrays; refs to model objects skipped."""
function harvest!(d::Dict, key::String, x)
    if x === nothing
        d[key] = "nothing"
    elseif x isa _SKIP
        return
    elseif x isa Enum
        d[key] = string(x)
    elseif x isa Union{Bool, Symbol, AbstractString}
        d[key] = x
    elseif x isa Integer
        d[key] = Int[x]
    elseif x isa Union{Real, Unitful.Quantity}
        d[key] = _f(x)
    elseif x isa SparseMatrixCSC
        d[key] = _sp(x)
    elseif x isa Union{AbstractArray, Tuple}
        if isempty(x)
            d[key] = Float64[]
        elseif all(v -> v isa Union{Real, Unitful.Quantity} && !(v isa Bool), x) ||
               all(v -> v isa Union{AbstractVector, Tuple} && all(w -> w isa Union{Real, Unitful.Quantity}, v), x)
            d[key] = eltype(x) <: Integer ? collect(x) : _f(x)
        else
            s = sub!(d, key)
            for (i, v) in enumerate(x)
                harvest!(s, string(i), v)
            end
        end
    else
        s = sub!(d, key)
        for f in fieldnames(typeof(x))
            isdefined(x, f) || continue
            harvest!(s, string(f), getfield(x, f))
        end
    end
    return d
end

# =============================================================================
# Model-level recorders
# =============================================================================

_frames(m) = m isa Model ? m.frame_elements : (m isa ShellModel ? Any[] : m.elements)
_shells(m) = m isa Model ? m.shell_elements : (m isa ShellModel ? m.elements : Any[])

function rec_node!(d, n)
    d["position"] = _f(n.position)
    isassigned(n.displacement, 1) && (d["displacement"] = _f(n.displacement))
    isassigned(n.reaction, 1) && (d["reaction"] = _f(n.reaction))
    d["globalID"] = copy(n.globalID)
    return d
end

"""Frame element record. `u_e` = the model's u at the element's DOFs (`u[globalID]`), so
the end-force rule in TOLERANCES can size the terms of forces = R·(K·u_e + Q)
(`post_process_elements!`; trusses have no Q)."""
function rec_frame!(d, el, u)
    d["u_e"] = _f(u[el.globalID])
    d["length"] = _f(el.length)
    d["K"] = _f(el.K)
    d["R"] = _f(el.R)
    d["LCS"] = _f(el.LCS)
    d["forces"] = _f(el.forces)
    d["Psi"] = _f(el.Ψ)
    if el isa Element
        d["Q"] = _f(el.Q)
        d["ecc"] = _f(el.eccentricity)
        d["global_K"] = _f(Asap.global_K(el))
    end
    d["axial_force"] = _f(axial_force(el))
    return d
end

function rec_shell!(d, el)
    for f in (:area, :K, :M, :R, :LCS, :ecoords_e)
        d[string(f)] = _f(getfield(el, f))
    end
    if el isa ShellTri3
        d["thickness"] = _f(el.thickness); d["E"] = _f(el.E)
        d["centroid"] = _f(shell_centroid(el)); d["centroid3d"] = _f(shell_centroid_3d(el))
    end
    return d
end

"""Model state after an analysis: S, P, Pf, u, reactions, nodes, elements, springs."""
function rec_model!(d, m; elements = true)
    d["S"] = _sp(m.S)
    for f in (:P, :Pf, :u, :reactions)
        hasproperty(m, f) && (d[string(f)] = _f(getproperty(m, f)))
    end
    hasproperty(m, :compliance) && (d["compliance"] = _f(m.compliance))
    d["freeDOFs"] = copy(m.freeDOFs)
    nd = sub!(d, "nodes")
    for (i, n) in enumerate(m.nodes)
        rec_node!(sub!(nd, string(i)), n)
    end
    if elements
        fd = sub!(d, "frames")
        for (i, el) in enumerate(_frames(m))
            rec_frame!(sub!(fd, string(i)), el, m.u)
        end
        sd = sub!(d, "shells")
        for (i, el) in enumerate(_shells(m))
            rec_shell!(sub!(sd, string(i)), el)
        end
    end
    if hasproperty(m, :springs) && !isempty(m.springs)
        spd = sub!(d, "springs")
        for (i, s) in enumerate(m.springs)
            spd[string(i)] = Dict{String, Any}("K" => _f(s.K), "stiffness" => _f(s.stiffness))
        end
    end
    return d
end

"""Record an eigen result plus `spectrum`: every eigenvalue of the full problem the solver
works on, sorted, for the backward-error rules in TOLERANCES (scale max|spectrum|, gaps
to every other eigenvalue). Modal: λ = ω² of K_ff φ = λ M_ff φ, built and solved as
`_modal_analysis_impl` does (model.S and `assemble_mass_matrix!` on the free DOFs,
symmetrised, dense `eigvals`). Buckling: μ = 1/λ_buckling, the eigenvalues of
A = K_ff \\ (−Kg_ff) that `_solve_buckling_eigen` takes (model.S and
`assemble_geometric_stiffness(m[, σ])`), real parts. Each recorded eigenvalue must appear
in the spectrum (1e-6 relative), else the snapshot stops: the spectrum must be the
solver's problem, not a neighbour of it."""
function rec_modal!(d, r, m)
    harvest!(d, "result", r); d["result"]["mode_shapes"] = _signfix(r.mode_shapes)
    free = m.freeDOFs
    K = Matrix(m.S)[free, free]
    Mf = zeros(m.nDOFs, m.nDOFs); assemble_mass_matrix!(Mf, m; type = r.mass_type)
    M = Mf[free, free]
    Ks = Symmetric(0.5 * (K + K')); Ms = Symmetric(0.5 * (M + M'))
    s = sort(eigvals(Ks, Ms))
    _in_spectrum(s, r.omegas .^ 2, "modal")
    d["result"]["spectrum"] = s
    _rec_system!(d["result"], Ks, Ms, free)
    return d
end
function rec_buckling!(d, r, m; σ = nothing)
    harvest!(d, "result", r); d["result"]["mode_shapes"] = _signfix(r.mode_shapes)
    free = m.freeDOFs
    K = Matrix(m.S[free, free])
    Kg = Matrix((σ === nothing ? assemble_geometric_stiffness(m) : assemble_geometric_stiffness(m, σ))[free, free])
    Ks = Symmetric(0.5 * (K + K')); Kgs = Symmetric(0.5 * (Kg + Kg'))
    μ = sort(real.(eigvals(Ks \ Matrix(-Kgs))))
    _in_spectrum(μ, 1 ./ r.load_factors, "buckling")
    d["result"]["spectrum"] = μ
    _rec_system!(d["result"], Ks, Kgs, free)
    return d
end
"""The symmetrised free-DOF matrices the solver uses (`K_ff`; `B_ff` = M_ff for modal,
Kg_ff for buckling, unnegated) and `free_dofs`, dense, so compare.jl can check each
side's mode shapes against that side's own problem (residual rule in TOLERANCES)."""
function _rec_system!(d, K, B, free)
    d["K_ff"] = Matrix{Float64}(K); d["B_ff"] = Matrix{Float64}(B); d["free_dofs"] = copy(free)
end
function _in_spectrum(s, v, what)
    for x in v
        minimum(abs.(s .- x)) <= 1e-6 * abs(x) ||
            error("$what spectrum: recorded eigenvalue $x not in the recomputed spectrum")
    end
end

# =============================================================================
# Sections and helpers
# =============================================================================

const SEC = Section(0.012u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
const SECT = Section(0.012u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3";
                     Ay = 0.006u"m^2", Az = 0.004u"m^2")
const SECUS = Section(11.8u"inch^2", 29e6u"psi", 11.2e6u"psi", 310.0u"inch^4", 44.1u"inch^4", 1.2u"inch^4",
                      490.0u"lb/ft^3")
const COLSEC = Section(0.02u"m^2", 210e9u"Pa", 81e9u"Pa", 2e-4u"m^4", 1.2e-4u"m^4", 5e-6u"m^4", 7850.0u"kg/m^3")

N(x, y, z, f = :free) = Node([x * u"m", y * u"m", z * u"m"], f)
Nft(x, y, z, f = :free) = Node([x * u"ft", y * u"ft", z * u"ft"], f)

# =============================================================================
# Models
# =============================================================================

"""A-4 frame: all release types, inclined members, rolled Ψ, eccentric, Timoshenko,
a member along global Y, near-Y and near-vertical members, feet inputs, every frame load."""
function frame_model()
    nodes = Node[]; els = Element[]; loads = Asap.AbstractLoad[]
    base = N(0.0, 0.0, 0.0, :fixed); push!(nodes, base)
    ends = [(2.1, 1.4, 3.0), (3.0, -0.7, 0.4), (-1.2, 2.5, 1.9), (0.8, 0.3, -2.2), (1.7, -1.6, 2.6)]
    rels = (:fixedfixed, :fixedfree, :freefixed, :freefree, :joist)
    prev = base
    for (k, (e, r)) in enumerate(zip(ends, rels))
        n = N(e...); push!(nodes, n)
        el = Element(prev, n, isodd(k) ? SECT : SEC; release = r,
                     eccentricity = iseven(k) ? (0.0, 0.0, 0.2, -0.1) : nothing)   # m; transverse only:
                     # member loads on axial offsets throw (A-41(d)), every element here is loaded
        el.Ψ = 0.37 * k
        push!(els, el)
        prev = n
    end
    for n in nodes[2:end]
        el = Element(base, n, SECT; release = :fixedfixed); el.Ψ = 1.1; push!(els, el)
    end
    nY1 = N(4.0, 0.0, 1.0); nY2 = N(4.0, 3.0, 1.0)
    nNY = N(4.0 + 3.0 * 5e-6, 6.0, 1.0)
    nV = N(4.0 + 1e-7, 3.0, 4.0)
    nF1 = Nft(10.0, 3.0, 2.0); nF2 = Nft(20.0, -4.0, 9.0)
    append!(nodes, [nY1, nY2, nNY, nV, nF1, nF2])
    eY = Element(nY1, nY2, SEC); eY.Ψ = 0.3
    eNY = Element(nY2, nNY, SECT; eccentricity = (0.0, 0.0, 0.1, 0.05)); eNY.Ψ = 0.7   # m
    eV = Element(nY2, nV, SEC; release = :fixedfree); eV.Ψ = 0.0
    eF = Element(nF1, nF2, SECUS; release = :freefixed)
    append!(els, [eY, eNY, eV, eF])
    for n in (nY1, nY2, nNY, nV, nF1, nF2)
        el = Element(base, n, SECT); el.Ψ = 0.2; push!(els, el)
    end
    for (k, el) in enumerate(els)
        push!(loads, LineLoad(el, [100.0 * k, -50.0, -1e3]u"N/m"))
        push!(loads, GravityLoad(el, 9.81u"m/s^2"))
        push!(loads, PointLoad(el, 0.3, [10.0, 20.0 * k, -500.0]u"N"))
        push!(loads, TributaryLoad(el, [0.0, 0.4, 1.0], [0.5, 1.5, 0.7]u"m", 2.4e3u"Pa", (0.1, 0.0, -1.0)))
    end
    push!(loads, LineLoad(eF, [0.0, 100.0, -200.0]u"lbf/ft"))
    push!(loads, PointLoad(eF, 0.6, [1000.0, 0.0, -2000.0]u"lbf"))
    push!(loads, NodeForce(nodes[3], [1.0, 2.0, 3.0]u"kN"))
    push!(loads, NodeMoment(nodes[4], [1.0, -2.0, 0.5]u"kN*m"))
    push!(loads, NodeForce(nF2, [500.0, -200.0, 1000.0]u"lbf"))
    push!(loads, NodeMoment(nF1, [0.0, 3000.0, -1000.0]u"lbf*ft"))
    return Model(nodes, els, loads)
end

"""Two-storey 3D frame: fixed and pinned bases, rolled column, a Y beam, a brace;
gravity line loads plus lateral node forces (buckling, P-Δ, modal)."""
function portal_model(; base_fix = (:fixed, :fixed, :pinned, :fixed))
    xy = ((0.0, 0.0), (6.0, 0.0), (6.0, 5.0), (0.0, 5.0))
    lv = (0.0, 3.5, 6.8)
    nodes = Node[]
    grid = Matrix{Node}(undef, 4, 3)
    for (j, z) in enumerate(lv), (i, p) in enumerate(xy)
        grid[i, j] = N(p[1] + 0.01 * j * (i == 2), p[2], z, j == 1 ? base_fix[i] : :free)
        push!(nodes, grid[i, j])
    end
    els = Element[]
    for j in 1:2, i in 1:4
        c = Element(grid[i, j], grid[i, j + 1], COLSEC); c.Ψ = i == 3 ? 0.4 : 0.0
        push!(els, c)
    end
    beams = Element[]
    for j in 2:3, i in 1:4
        b = Element(grid[i, j], grid[mod1(i + 1, 4), j], i == 4 ? SECT : SEC;
                    release = (j == 3 && i == 2) ? :freefree : :fixedfixed)
        push!(beams, b)
    end
    append!(els, beams)
    br = Element(grid[1, 1], grid[2, 2], TrussSectionLike(); release = :freefree)
    push!(els, br)
    loads = Asap.AbstractLoad[]
    for b in beams
        push!(loads, LineLoad(b, [0.0, 0.0, -12.0]u"kN/m"))
        push!(loads, GravityLoad(b, 9.81u"m/s^2"))
    end
    for j in 2:3
        push!(loads, NodeForce(grid[1, j], [8.0 * j, 2.0, 0.0]u"kN"))
        push!(loads, NodeForce(grid[3, j], [0.0, -3.0 * j, -40.0]u"kN"))
    end
    push!(loads, NodeMoment(grid[2, 3], [0.0, 1.0, 0.5]u"kN*m"))
    return Model(nodes, els, loads), grid
end
TrussSectionLike() = Section(0.002u"m^2", 200e9u"Pa", 80e9u"Pa", 1e-7u"m^4", 1e-7u"m^4", 1e-8u"m^4", 7850.0u"kg/m^3")

"""Portal on grounded springs: every Spring constructor, with and without rotations."""
function springs_model()
    m, grid = portal_model(base_fix = (:pinned, :pinned, :pinned, :pinned))
    sp = [Spring(grid[1, 1], 5e7u"N/m"),
          Spring(grid[2, 1], [4e7u"N/m", 6e7u"N/m", 8e7u"N/m"]),
          Spring(grid[3, 1], [3e7u"N/m", 3.5e7u"N/m", 9e7u"N/m", 0.0u"N*m/rad", 0.0u"N*m/rad", 2e6u"N*m/rad"]),
          Spring(grid[4, 1], [2e5u"kN/m", 2e5u"kN/m", 7e5u"kN/m", 1e3u"kN*m/rad", 2e3u"kN*m/rad", 3e3u"kN*m/rad"]),
          Spring(grid[2, 3], [0.0u"N/m", 1.5e6u"lbf/ft", 0.0u"N/m"])]
    # Pinned bases still allow rotation; release the translations held by springs 1 and 3.
    grid[1, 1].dof .= [true, true, true, true, true, true]
    grid[3, 1].dof .= [true, true, true, true, true, true]
    grid[4, 1].dof .= [true, true, true, true, true, true]
    return m, sp
end

"""3D space truss (TrussNode/TrussElement, TrussSection and Section)."""
function truss_model()
    pts = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 3.0, 0.0), (0.0, 3.0, 0.0),
           (2.0, 1.5, 2.5), (1.0, 0.8, 1.2), (3.1, 2.2, 1.3)]
    fix = [:fixed, :fixed, :fixed, :fixed, :free, :free, :free]
    nodes = [TrussNode([p[1] * u"m", p[2] * u"m", p[3] * u"m"], f) for (p, f) in zip(pts, fix)]
    ts = TrussSection(0.003u"m^2", 200e9u"Pa", 7850.0u"kg/m^3")
    ts2 = TrussSection(4.5u"inch^2", 29e6u"psi")
    pairs = [(1, 6), (2, 6), (4, 6), (6, 5), (2, 7), (3, 7), (4, 7), (7, 5), (6, 7), (1, 5), (3, 5), (2, 5)]
    els = TrussElement[]
    for (k, (a, b)) in enumerate(pairs)
        push!(els, TrussElement(nodes[a], nodes[b], k == 9 ? SEC : (isodd(k) ? ts : ts2)))
    end
    loads = [NodeForce(nodes[5], [3.0, -2.0, -60.0]u"kN"), NodeForce(nodes[6], [1000.0, 0.0, -5000.0]u"lbf"),
             NodeForce(nodes[7], [0.0, 4.0, -10.0]u"kN")]
    return TrussModel(nodes, els, loads)
end

"""Shell plate (ShellTri3 bending): pinned/fixed edges, distorted grid, two thicknesses,
AreaLoad (pressure and vector), SelfWeight, NodeForce, NodeMoment."""
function shell_model()
    nx, ny = 4, 3
    g = [N(x + 0.08 * y^2, y + 0.05 * x, 0.02 * x * y,
           x == 0.0 ? :fixed : (y == 0.0 || x == nx ? :pinned : :free))
         for x in 0.0:1.0:nx, y in 0.0:1.0:ny]
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b, c), 0.2u"m", 30e9u"Pa", 0.2; ρ = 2400.0))
        push!(shells, ShellTri3((a, c, d), 0.18u"m", 28e9u"Pa", 0.22; ρ = 2400.0, drilling_scale = 0.5, κ = 0.8))
    end
    loads = Asap.AbstractLoad[AreaLoad(shells[1:12], 5e3u"Pa"), SelfWeight(shells[1:2:end]),
                              AreaLoad(shells[13:end], [0.3, -0.2, -4.0]u"kPa"),
                              NodeForce(g[3, 3], [1.0, 0.0, -10.0]u"kN"),
                              NodeMoment(g[4, 2], [0.5, -0.3, 0.1]u"kN*m")]
    return ShellModel(vec(g), shells, loads), g
end

"""Membrane-only ShellTri3 panel: out-of-plane and rotational DOFs fixed, in-plane loads."""
function membrane_model()
    nx, ny = 3, 2
    g = [Node([x * 1.5u"m", y * 1.2u"m" + 0.1x * u"m", 0.0u"m"],
              x == 0 ? [false, false, false, false, false, false] : [true, true, false, false, false, false])
         for x in 0:nx, y in 0:ny]
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b, c), 0.25u"m", 30e9u"Pa", 0.2; membrane_only = true))
        push!(shells, ShellTri3((a, c, d), 0.25u"m", 30e9u"Pa", 0.2; membrane_only = true))
    end
    loads = Asap.AbstractLoad[NodeForce(g[nx + 1, j], [50.0, -20.0 * j, 0.0]u"kN") for j in 1:(ny + 1)]
    return ShellModel(vec(g), shells, loads)
end

"""A-4 mixed model: slab on four columns, shells + frames, AreaLoad, SelfWeight, LineLoad."""
function mixed_model()
    g = [N(x, y + 0.1x, 3.0 + 0.05y) for x in 0.0:2.0:4.0, y in 0.0:1.5:3.0]
    bases = [N(x, y, 0.0, :fixed) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
    cols = [Element(bases[1], g[1, 1], SECT), Element(bases[2], g[3, 1], SECT),
            Element(bases[3], g[3, 3], SECT), Element(bases[4], g[1, 3], SECT)]
    bms = [Element(g[1, 1], g[2, 1], SEC), Element(g[2, 1], g[3, 1], SEC; release = :fixedfree)]
    shells = ShellTri3[]
    for i in 1:2, j in 1:2
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b, c), 0.2u"m", 30e9u"Pa", 0.2; ρ = 2400.0))
        push!(shells, ShellTri3((a, c, d), 0.18u"m", 30e9u"Pa", 0.2; ρ = 2400.0, drilling_scale = 0.5))
    end
    loads = Asap.AbstractLoad[AreaLoad(shells, 5e3u"Pa"), SelfWeight(shells[1:2:end]),
                              LineLoad(bms[1], [0.0, 0.0, -2e3]u"N/m"),
                              GravityLoad(bms[2], 9.81u"m/s^2"),
                              PointLoad(bms[1], 0.4, [0.0, 1e3, -3e3]u"N"),
                              TributaryLoad(bms[2], [0.0, 0.5, 1.0], [0.3, 0.9, 0.3]u"m", 3e3u"Pa", (0.0, 0.0, -1.0)),
                              NodeForce(g[2, 2], [2e3, 0.0, -1e4]u"N"),
                              NodeMoment(g[3, 2], [0.0, 500.0, 0.0]u"N*m")]
    return Model([vec(g); bases], [cols; bms], shells, loads), (g, bases, cols, bms, shells, loads)
end

"""A-4 trib model: one panel on four edge beams, AreaLoad distributed to the beams."""
function trib_model()
    c = [N(0.0, 0.0, 3.0), N(4.0, 0.0, 3.0), N(4.0, 3.0, 3.0), N(0.0, 3.0, 3.0)]
    b = [N(p[1], p[2], 0.0, :fixed) for p in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
    cols = [Element(b[i], c[i], SECT) for i in 1:4]
    beams = [Element(c[i], c[mod1(i + 1, 4)], SEC) for i in 1:4]
    mid = N(2.0, 1.5, 3.0)
    shells = [ShellTri3((c[i], c[mod1(i + 1, 4)], mid), 0.2u"m", 30e9u"Pa", 0.2; ρ = 2400.0) for i in 1:4]
    al = AreaLoad(shells, 4e3u"Pa"; distribute_to = beams)
    sw = SelfWeight(shells)
    return Model([c; b; mid], [cols; beams], shells, Asap.AbstractLoad[al, sw]), al
end

"""A-4 composite: CompositeShellTri3 with an unsymmetric laminate."""
function composite_model()
    g = [N(x, y, 0.02x * y, x == 0.0 ? :fixed : :free) for x in 0.0:1.0:2.0, y in 0.0:1.0:2.0]
    ply_0 = Asap.Ply("p0", 140e9, 10e9, 5e9, 0.3, 0.002, 0.0; ρ = 1600.0)
    ply_90 = Asap.Ply("p90", 140e9, 10e9, 5e9, 0.3, 0.002, 90.0; ρ = 1600.0)
    ply_45 = Asap.Ply("p45", 140e9, 10e9, 5e9, 0.3, 0.001, 45.0; ρ = 1600.0)
    lam = Asap.Laminate("asym", [ply_0, ply_90, ply_45])
    shells = Asap.CompositeShellTri3[]
    for i in 1:2, j in 1:2
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, Asap.CompositeShellTri3((a, b, c), lam)); push!(shells, Asap.CompositeShellTri3((a, c, d), lam))
    end
    loads = Asap.AbstractLoad[AreaLoad(shells, 1e3u"Pa"), NodeForce(g[3, 3], [0.0, 100.0, -200.0]u"N")]
    return ShellModel(vec(g), shells, loads), lam
end

"""Mesh record: node positions and fixities, element areas and thicknesses."""
function rec_mesh!(d, k, shells)
    s = sub!(d, k)
    nodes = get_nodes(shells)
    s["positions"] = _f([n.position for n in nodes])
    s["dof"] = Bool[x for n in nodes for x in n.dof]
    s["area"] = _f([e.area for e in shells])
    s["thickness"] = _f([e.thickness for e in shells])
    s["E"] = _f([e.E for e in shells])
    return s
end

# =============================================================================
# Analysis blocks
# =============================================================================

const MASS_TYPES = (("consistent", MASS_CONSISTENT), ("consistent_no_rot", MASS_CONSISTENT_NO_ROTATION),
                    ("lumped", MASS_LUMPED), ("lumped_no_rot", MASS_LUMPED_NO_ROTATION))

"""Mass matrix for every type; modal for each type whose M is positive definite on the
free DOFs. Asap's dense generalized eigensolve (Cholesky of M) throws PosDefException for
a no-rotation mass on a model with free rotational DOFs, so those combinations are listed
in `skip` and recorded as the string "skipped: M singular" (see README)."""
function rec_modal_types!(d, m, n; skip = ())
    for (name, t) in MASS_TYPES
        md = sub!(sub!(d, "modal"), name)
        md["M"] = _mat(assemble_mass_matrix(m; type = t))
        if name in skip
            md["result"] = "skipped: M singular"
        else
            rec_modal!(md, solve!(m, :modal; n = n, mass_type = t), m)
        end
    end
    return d
end

function snap_frame!(R)
    d = sub!(R, "frame")
    m = frame_model()
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    # per-element internal forces and displacements
    ef = sub!(d, "element_results")
    eloads = get_elemental_loads(m)
    for (i, el) in enumerate(m.frame_elements)
        e = sub!(ef, string(i))
        harvest!(e, "internal", ElementInternalForces(el, m; resolution = 11))
        harvest!(e, "disp", ElementDisplacements(el, m; resolution = 11))
        harvest!(e, "force_disp", ElementForceAndDisplacement(el, eloads[el.elementID]; resolution = 9))
        harvest!(e, "internal_api", InternalForces(el, m; resolution = 7))
    end
    harvest!(d, "internal_forces_model", ElementInternalForces(m, 0.5))
    harvest!(d, "displacements_model", displacements(m, 0.5))
    harvest!(d, "InternalForces_model", InternalForces(m; increment = 0.4))
    md = element_max_deflections(m, m.u, m.loads; resolution = 15)
    ks = sort!(collect(keys(md)))
    d["max_deflections"] = Dict{String, Any}("ids" => ks, "vals" => Float64[md[k] for k in ks])
    # multi-case solves and envelopes
    L = m.loads
    cases = [L[1:4:end], L[2:4:end], L[3:4:end], L[4:4:end], L[end-5:end]]
    d["solve_one_case"] = _f(solve(m, cases[1]))
    U = solve(m, cases)
    d["solve_cases"] = _f(U isa AbstractMatrix ? U : reduce(hcat, U))
    # load_envelopes is not snapshotted: it calls `forces`, which Asap does not define.
    # cached-factor responses
    f = zeros(m.nDOFs); f[m.freeDOFs[1:3:end]] .= 1.0e3
    d["linear_response"] = _f(linear_response(m, f))
    n = m.nodes[3]
    harvest!(d, "drift_dof", drift_participation(m, n.globalID[1]))
    harvest!(d, "drift_pair", drift_participation(m, m.nodes[6].globalID[2], m.nodes[1].globalID[2]))
    harvest!(d, "drift_node", drift_participation(m, m.nodes[8], 3))
    V = zeros(m.nDOFs, 3); V[m.freeDOFs[2], 1] = 1; V[m.freeDOFs[7], 2] = 1; V[m.freeDOFs[11], 3] = -1
    harvest!(d, "drift_batched", drift_participation(m, V))
    # release swap copy
    m2 = with_releases(m, Dict(6 => :freefixed, 16 => :fixedfree, 2 => :fixedfixed)).model
    solve!(m2)
    rec_model!(sub!(d, "with_releases"), m2)
    rec_modal_types!(d, m, 6; skip = ("lumped_no_rot",))
    return d
end

function snap_portal!(R)
    d = sub!(R, "portal")
    m, _ = portal_model()
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    d["Kg"] = _mat(assemble_geometric_stiffness(m))
    el = m.frame_elements[1]
    d["geometric_stiffness_el"] = _f(geometric_stiffness(el))
    d["geometric_stiffness_el_P"] = _f(geometric_stiffness(el, -1.5e5))
    d["local_geometric_stiffness"] = _f(local_geometric_stiffness(3.5, -2.0e5))
    rec_modal_types!(d, m, 8; skip = ("lumped_no_rot",))
    for (name, t) in MASS_TYPES
        md = sub!(sub!(d, "modal"), name)
        md["local_mass_el1"] = _f(local_mass(el; type = t))
        md["global_mass_el1"] = _f(global_mass(el; type = t))
        name == "lumped_no_rot" || (md["frequencies_api"] = _f(natural_frequencies(m; n_modes = 4, mass_type = t)))
    end
    md = sub!(d, "mode_shapes_api")
    md["consistent"] = _signfix(mode_shapes(m; n_modes = 3))
    # every node's rotations restrained: all four mass types are positive definite
    mr, gr = portal_model()
    for n in mr.nodes
        n.dof[4:6] .= false
    end
    solve!(mr)
    rec_model!(sub!(sub!(d, "norot"), "static"), mr; elements = false)
    rec_modal_types!(sub!(d, "norot"), mr, 6)
    rec_modal!(sub!(d, "modal_bang"), modal!(m; n = 5), m)
    rec_modal!(sub!(d, "modal_nonmut"), modal(m; n = 5, mass_type = MASS_LUMPED), m)
    b = solve!(m, :buckling; n = 6)
    rec_buckling!(sub!(d, "buckling"), b, m)
    d["critical_load_factor"] = _f(critical_load_factor(m))
    d["is_stable"] = is_stable(m)
    rec_model!(sub!(d, "after_buckling"), m; elements = false)
    # P-Δ on fresh models (it mutates u, forces and reactions)
    mp, _ = portal_model()
    r = solve_pdelta!(mp; max_iter = 20, tol = 1e-10)
    harvest!(d, "pdelta_result", r)
    rec_model!(sub!(d, "pdelta"), mp)
    mp2, _ = portal_model()
    harvest!(d, "pdelta_dispatch_result", solve!(mp2, :pdelta; max_iter = 3, tol = 1e-3))
    rec_model!(sub!(d, "pdelta_dispatch"), mp2; elements = false)
    mp3, _ = portal_model()
    st = solve!(mp3, :stability)
    harvest!(d, "stability_pdelta", st.pdelta)
    # :stability runs buckling on the model before its P-Δ step mutates it, so its
    # spectrum is taken from a fresh, solved copy (the state that buckling saw).
    ms, _ = portal_model(); solve!(ms)
    rec_buckling!(sub!(d, "stability_buckling"), st.buckling, ms)
    return d
end

function snap_springs!(R)
    d = sub!(R, "springs")
    m, sp = springs_model()
    process!(m)
    add_springs!(m, sp[1:3])
    add_springs!(m, sp[4])
    add_springs!(m, sp[5:5])
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    for (i, s) in enumerate(sp)
        d["spring_stiffness_$i"] = _f(spring_stiffness(s))
        d["translational_$i"] = _f(translational_stiffness(s))
        d["rotational_$i"] = _f(rotational_stiffness(s))
    end
    rec_modal!(sub!(d, "modal"), solve!(m, :modal; n = 6, mass_type = MASS_LUMPED), m)
    rec_buckling!(sub!(d, "buckling"), solve!(m, :buckling; n = 4), m)
    return d
end

function snap_truss!(R)
    d = sub!(R, "truss")
    m = truss_model()
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    d["Kg"] = _mat(assemble_geometric_stiffness(m))
    for (name, t) in MASS_TYPES
        d["local_mass_$name"] = _f(local_mass(m.elements[1]; type = t))
        d["global_mass_$name"] = _f(global_mass(m.elements[1]; type = t))
    end
    rec_buckling!(sub!(d, "buckling"), solve!(m, :buckling; n = 4), m)
    d["solve_case"] = _f(solve(m, [NodeForce(m.nodes[5], [0.0, 0.0, -1.0]u"kN")]))
    return d
end

function snap_shell!(R)
    d = sub!(R, "shell")
    m, g = shell_model()
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    harvest!(d, "internal_forces", ShellInternalForces(m))
    harvest!(d, "InternalForces", InternalForces(m))
    sd = ShellDisplacements(m)
    harvest!(d, "displacements", sd)
    harvest!(d, "Displacements", Displacements(m))
    harvest!(d, "max_deflection", max_deflection(sd))
    harvest!(d, "area_load_nodal_forces", nodal_forces(m.loads[1]))
    harvest!(d, "area_load_vec_nodal_forces", nodal_forces(m.loads[3]))
    inv = sub!(d, "invariants")
    for (i, s) in enumerate(ShellInternalForces(m))
        e = sub!(inv, string(i))
        harvest!(e, "principal_moments", principal_moments(s))
        harvest!(e, "principal_forces", principal_forces(s))
        harvest!(e, "von_mises_top", von_mises_stress(s, 0.09, 0.18))
        harvest!(e, "max_surface", max_surface_stresses(s, 0.2))
    end
    el = m.elements[5]
    d["stress_el5"] = _f(stress(el, m.u))
    d["bending_moments_el5_u"] = _f(bending_moments(el, m.u))
    d["bending_moments_el5_model"] = _f(bending_moments(el, m))
    harvest!(d, "bending_moments_at_pt", bending_moments(m, (1.3, 1.7)))
    harvest!(d, "bending_moments_region", bending_moments(m; polygon = [(0.5, 0.5), (2.5, 0.5), (2.5, 2.0), (0.5, 2.0)]))
    harvest!(d, "bending_moments_pts", bending_moments(m; pts = [(1.3, 1.7), (3.2, 0.4)]))
    d["tris_at_point"] = collect(Int, map(e -> e.elementID, shell_tris_at_point(m, (1.3, 1.7))))
    d["tris_in_region"] = collect(Int, map(e -> e.elementID, shell_tris_in_region(m, [(0.5, 0.5), (2.5, 0.5), (2.5, 2.0), (0.5, 2.0)])))
    rec_modal_types!(d, m, 6; skip = ("consistent_no_rot", "lumped_no_rot"))
    for (name, t) in MASS_TYPES
        md = sub!(sub!(d, "modal"), name)
        md["local_mass_el1"] = _f(local_mass(m.elements[1]; type = t))
        md["global_mass_el1"] = _f(global_mass(m.elements[1]; type = t))
    end
    # shell buckling: in-plane compressed plate, stress-based and prescribed-membrane
    mb = plate_buckling_model()
    rec_buckling!(sub!(d, "buckling_stress"), solve_buckling!(mb; n = 4), mb)
    rec_model!(sub!(d, "buckling_static"), mb; elements = false)
    d["Kg_stress"] = _mat(assemble_geometric_stiffness(mb))
    rec_buckling!(sub!(d, "buckling_uniform"), solve_buckling!(mb, [-1.0e5, -2.0e4, 0.0]; n = 4), mb; σ = [-1.0e5, -2.0e4, 0.0])
    d["Kg_uniform"] = _mat(assemble_geometric_stiffness(mb, [-1.0e5, -2.0e4, 0.0]))
    d["local_Kg_el1"] = _f(local_geometric_stiffness(mb.elements[1], [-1.0e5, -2.0e4, 3.0e3]))
    d["Kg_el1_model"] = _f(geometric_stiffness(mb.elements[1], mb))
    # membrane only
    mm = membrane_model()
    solve!(mm)
    rec_model!(sub!(d, "membrane_only"), mm)
    harvest!(d, "membrane_only_forces", ShellInternalForces(mm))
    return d
end

"""Simply supported square plate in uniaxial in-plane compression (shell buckling)."""
function plate_buckling_model()
    n = 4; a = 2.0
    g = [N(a * i / n, a * j / n, 0.0,
           (i == 0 && j == 0) ? :fixed : ((i == 0 || i == n || j == 0 || j == n) ? :zfixed : :free))
         for i in 0:n, j in 0:n]
    g[1, n + 1].dof .= [false, true, false, true, true, true]
    shells = ShellTri3[]
    for i in 1:n, j in 1:n
        p, q, r, s = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((p, q, r), 0.01u"m", 70e9u"Pa", 0.3))
        push!(shells, ShellTri3((p, r, s), 0.01u"m", 70e9u"Pa", 0.3))
    end
    P = 1.0e4
    loads = Asap.AbstractLoad[NodeForce(g[n + 1, j], [-(j == 1 || j == n + 1 ? P / 2 : P), 0.0, 0.0]u"N") for j in 1:(n + 1)]
    return ShellModel(vec(g), shells, loads)
end

function snap_composite!(R)
    d = sub!(R, "composite")
    m, lam = composite_model()
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    st = laminate_stiffnesses(lam)
    harvest!(d, "laminate_stiffnesses", st)
    harvest!(d, "laminate_shear", laminate_transverse_shear_stiffness(lam))
    harvest!(d, "laminate_inertias", laminate_inertias(lam))
    d["thickness"] = _f(thickness(lam))
    # ShellInternalForces is not snapshotted for CompositeShellTri3: it reads
    # laminate.A/B/D/h/E_eq/ν_eq, which Laminate does not have (FieldError).
    el = m.elements[2]
    d["membrane_forces_el2"] = _f(membrane_forces(el, m.u))
    d["bending_moments_el2"] = _f(bending_moments(el, m.u))
    for p in 1:3, z in (:top, :middle, :bottom)
        harvest!(d, "ply_stresses_$(p)_$z", ply_stresses(el, m.u, p; z_position = z))
    end
    rec_modal_types!(d, m, 4; skip = ("consistent_no_rot", "lumped_no_rot"))
    for (name, t) in MASS_TYPES
        d["local_mass_el1_$name"] = _f(local_mass(m.elements[1]; type = t))
    end
    # geometric_stiffness(::CompositeShellTri3, model) goes through the same broken
    # ShellInternalForces; the prescribed-membrane kernel is snapshotted instead.
    d["local_Kg_el1"] = _f(local_geometric_stiffness(m.elements[1], [-2.0e4, 1.0e4, 5.0e3]))
    return d
end

function snap_mixed!(R)
    d = sub!(R, "mixed")
    m, _ = mixed_model()
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    harvest!(d, "shell_forces", ShellInternalForces(m))
    harvest!(d, "frame_forces", ElementInternalForces(m, 0.25))
    harvest!(d, "frame_disps", displacements(m, 0.25))
    harvest!(d, "InternalForces", InternalForces(m; increment = 0.3))
    harvest!(d, "Displacements", Displacements(m))
    rec_modal_types!(d, m, 6; skip = ("consistent_no_rot", "lumped_no_rot"))
    d["Kg"] = _mat(assemble_geometric_stiffness(m))
    rec_buckling!(sub!(d, "buckling"), solve!(m, :buckling; n = 4), m)
    mp, _ = mixed_model()
    harvest!(d, "pdelta_result", solve_pdelta!(mp; max_iter = 15, tol = 1e-10))
    rec_model!(sub!(d, "pdelta"), mp)
    return d
end

function snap_trib!(R)
    d = sub!(R, "trib")
    m, al = trib_model()
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    harvest!(d, "frame_forces", ElementInternalForces(m, 0.25))
    md = element_max_deflections(m, m.u, m.loads)
    ks = sort!(collect(keys(md)))
    d["max_deflections"] = Dict{String, Any}("ids" => ks, "vals" => Float64[md[k] for k in ks])
    return d
end

"""Rigid links (two-storey diaphragm masters), reduced solve, multi-case, condensation."""
function snap_rigidlink!(R)
    d = sub!(R, "rigidlink")
    m, grid = portal_model()
    masters = [N(3.0, 2.5, 3.5), N(3.0, 2.5, 6.8)]
    m2 = Model([m.nodes; masters], m.frame_elements, m.loads)
    links = [RigidLink(masters[j - 1], grid[i, j]) for j in 2:3 for i in 1:4]
    links[end] = RigidLink(masters[2], grid[4, 3]; release = (false, false, true, true, true, true))
    m2.loads = Asap.AbstractLoad[m2.loads; NodeForce(masters[1], [20.0, 5.0, 0.0]u"kN");
                                 NodeMoment(masters[2], [0.0, 0.0, 15.0]u"kN*m")]
    solve!(m2, links)
    rec_model!(sub!(d, "static"), m2)
    d["T"] = _f(rigid_link_transformation(masters[1], grid[3, 2]))
    cases = [m2.loads[1:2:end], m2.loads[2:2:end]]
    U = solve(m2, cases, links)
    d["solve_cases_links"] = _f(U isa AbstractMatrix ? U : reduce(hcat, U))
    Kg = spzeros(m2.nDOFs, m2.nDOFs)          # storey P-Δ terms on the masters only
    for (k, h) in ((1, 3.5), (2, 3.3)), c in 1:2
        gd = masters[k].globalID[c]
        Kg[gd, gd] = -(k == 1 ? 6.0e5 : 3.0e5) / h
    end
    Ug = solve(m2, cases, links; geometric_stiffness = Kg)
    d["solve_cases_links_Kg"] = _f(Ug isa AbstractMatrix ? Ug : reduce(hcat, Ug))
    mdofs = vcat([masters[k].globalID for k in 1:2]...)
    cond = build_condensation(m2, links, mdofs)
    Uc = solve_condensed(cond, m2, cases)
    d["solve_condensed"] = _f(Uc isa AbstractMatrix ? Uc : reduce(hcat, Uc))
    Ucg = solve_condensed(cond, m2, cases; geometric_stiffness = Kg)
    d["solve_condensed_Kg"] = _f(Ucg isa AbstractMatrix ? Ucg : reduce(hcat, Ucg))
    harvest!(d, "drift_links", drift_participation(m2, masters[2], 1; links = links))
    f = zeros(m2.nDOFs); f[masters[2].globalID[2]] = 1.0e3
    d["linear_response_links"] = _f(linear_response(m2, f; links = links))
    return d
end

# DiaphragmSection(thickness, E, ν) in m and Pa: the positional form (A-7 step 3), or the
# keyword form of a base ref from before it (same values: 0.02 m and 2e11 Pa are exact).
_diaphragm_section(t, E, ν) = applicable(DiaphragmSection, t, E, ν) ? DiaphragmSection(t, E, ν) :
    DiaphragmSection(; thickness = t * u"m", E = E * u"Pa", ν = ν)

# SelfWeight `g`: a plain number in m/s² after A-7 step 3 (keywords take SI only), the
# quantity itself on a base ref from before it (which strips it to m/s², the same number).
_selfweight_g(g) = isdefined(Asap, :_si_number) ? ustrip(u"m/s^2", g) : g

# ParameterSeed: plain SI numbers after A-7 step 3 (seeds take SI only); a base ref from
# before it takes quantities, so there each plain SI number gets its SI unit attached
# (exact: the base strips it back to the same number).
const _SEED_FRAME_U = (E = u"Pa", G = u"Pa", A = u"m^2", Ix = u"m^4", Iy = u"m^4", J = u"m^4", Ay = u"m^2", Az = u"m^2")
const _SEED_SHELL_U = (thickness = u"m", E = u"Pa")
_seed_load_u(l) = l isa NodeForce || l isa PointLoad ? u"N" : l isa NodeMoment ? u"N*m" :
    l isa LineLoad ? u"N/m" : l isa GravityLoad ? u"m/s^2" : u"Pa"
_seed_q(v, U) = v isa Number ? v * U : map(x -> x * U, v)
_seed_nt(nt, units) = NamedTuple{keys(nt)}(Tuple(nt[k] * units[k] for k in keys(nt)))
# Sensitivities of a solved model: from A-8 piece 1c they take the factor and `u`
# explicitly (a fresh `factor_stiffness`, which factors the same matrix as the one
# `solve!` left in the model); before, they read the model's own.
_tangent(m, seeds) = isdefined(Asap, :factor_stiffness) &&
    hasmethod(displacement_tangent, Tuple{typeof(m), Asap.StiffnessFactor, Vector{Float64}, typeof(seeds)}) ?
    displacement_tangent(m, factor_stiffness(m), m.u, seeds) : displacement_tangent(m, seeds)
_adjoint(m, dJ, seeds) = isdefined(Asap, :factor_stiffness) &&
    hasmethod(displacement_adjoint, Tuple{typeof(m), Asap.StiffnessFactor, Vector{Float64}, typeof(dJ), typeof(seeds)}) ?
    displacement_adjoint(m, factor_stiffness(m), m.u, dJ, seeds) : displacement_adjoint(m, dJ, seeds)

function _seed(; nodes = (), frames = (), shells = (), loads = (), factor = 0.0)
    isdefined(Asap, :_si_number) &&
        return ParameterSeed(; nodes = nodes, frames = frames, shells = shells, loads = loads, factor = factor)
    return ParameterSeed(; nodes = [p.first => _seed_q(p.second, u"m") for p in nodes],
                         frames = [p.first => _seed_nt(p.second, _SEED_FRAME_U) for p in frames],
                         shells = [p.first => _seed_nt(p.second, _SEED_SHELL_U) for p in shells],
                         loads = [p.first => _seed_q(p.second, _seed_load_u(p.first)) for p in loads],
                         factor = factor)
end

"""Diaphragm elements (rigid in-plane, massless shells) on a column frame."""
function snap_diaphragm!(R)
    d = sub!(R, "diaphragm")
    c = [N(0.0, 0.0, 3.0), N(5.0, 0.0, 3.0), N(5.0, 4.0, 3.0), N(0.0, 4.0, 3.0)]
    b = [N(p[1], p[2], 0.0, :fixed) for p in ((0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0))]
    cols = [Element(b[i], c[i], COLSEC) for i in 1:4]
    dia = Diaphragm((c[1], c[2], c[3], c[4]), _diaphragm_section(0.02, 2e11, 0.25); n = 2)
    loads = Asap.AbstractLoad[NodeForce(c[2], [10.0, 3.0, 0.0]u"kN"), NodeForce(c[3], [0.0, -4.0, -2.0]u"kN")]
    m = Model([c; b], cols, dia, loads)
    solve!(m)
    rec_model!(sub!(d, "static"), m)
    dia2 = Diaphragm((c[1], c[2], c[3], c[4]))
    d["rigid_K_el1"] = _f(dia2[1].K)
    return d
end

"""Shell meshing: Shell from corners (graded, interior node, hole), mesh(), Shell from
points/triangles, VaultShell, get_vault_mesh_data; then solve one meshed plate."""
function snap_meshing!(R)
    d = sub!(R, "meshing")
    sec = ShellSection(0.15u"m", 30u"GPa", 0.2; ρ = 2400u"kg/m^3", name = :c150)
    rec_mesh(k, shells) = rec_mesh!(d, k, shells)
    corners() = (N(0.0, 0.0, 0.0, :fixed), N(6.0, 0.0, 0.0, :fixed), N(6.0, 4.0, 0.0, :fixed), N(0.0, 4.0, 0.0, :fixed))
    rec_mesh("corners_n4", Shell(corners(), 4, sec))
    rec_mesh("graded", Shell(corners(), sec; target_edge_length = 1.0))
    inode = N(2.2, 1.7, 0.0, :pinned)
    rec_mesh("interior_node", Shell(corners(), sec; target_edge_length = 1.2, interior_nodes = [inode],
                                    refinement_edge_length = 0.4, refinement_radius = 1.0))
    rec_mesh("hole", Shell(corners(), sec; target_edge_length = 1.0,
                           holes = [[(2.0, 1.5), (3.5, 1.5), (3.5, 2.6), (2.0, 2.6)]]))
    tri = mesh(corners(), 5)
    d["mesh_points"] = _f([(p[1], p[2]) for p in Asap.DT.get_points(tri)])
    pts = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.1), (2.0, 1.5, 0.0), (0.0, 1.5, 0.2), (1.0, 0.7, 0.3)]
    tris = [(1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5)]
    rec_mesh("points_tris", Shell(pts, tris, sec, [1, 2]))
    vc() = (N(0.0, 0.0, 0.0, :pinned), N(5.0, 0.0, 0.0, :pinned), N(5.0, 3.0, 0.0, :pinned), N(0.0, 3.0, 0.0, :pinned))
    vs = VaultShell(vc(), sec, (1.0, 0.0), 0.75; target_edge_length = 0.8)
    rec_mesh("vault", vs)
    harvest!(d, "vault_mesh_data", get_vault_mesh_data(vc(), (1.0, 0.0), 0.6; target_edge_length = 0.9))
    # solve a meshed plate
    shells = Shell(corners(), sec; target_edge_length = 1.0)
    nodes = get_nodes(shells)
    m = ShellModel(nodes, shells, Asap.AbstractLoad[AreaLoad(shells, 3e3u"Pa"), SelfWeight(shells)])
    solve!(m)
    rec_model!(sub!(d, "graded_static"), m; elements = false)
    return d
end

"""Floor condensation: factors, cache, scaled stiffness, load condensation and recovery,
membrane-only floor, and condense_floor_tangent."""
function snap_floor!(R)
    d = sub!(R, "floor")
    Nf(x, y) = Node([x * u"m", y * u"m", 3.0u"m"], :free)
    g = [Nf(x + 0.13 * y^2, y + 0.07x) for x in 0.0:1.0:4.0, y in 0.0:1.0:3.0]
    els = ShellTri3[]
    for i in 1:4, j in 1:3
        a, b, c, e = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(els, ShellTri3((a, b, c), 0.2u"m", 30e9u"Pa", 0.2))
        push!(els, ShellTri3((a, c, e), 0.15u"m", 25e9u"Pa", 0.25))
    end
    retained = [g[1, 1], g[5, 1], g[5, 4], g[1, 4], g[3, 2]]
    fc = condense_floor(els, retained)
    fc2 = condense_floor(els, retained; factor = 0.35)
    cache = FloorCondensationCache()
    fc3 = condense_floor(els, retained; factor = 0.35, cache = cache)
    fc4 = condense_floor(els, retained; factor = 0.35, cache = cache)
    for (k, x) in (("f1", fc), ("f035", fc2), ("cache_miss", fc3), ("cache_hit", fc4))
        s = sub!(d, k)
        s["S"] = _f(x.S); s["e1"] = _f(x.e1); s["e2"] = _f(x.e2); s["normal"] = _f(x.normal)
        s["factor"] = _f(x.factor); s["dofs"] = _f(x.dofs); s["K_ib"] = _sp(x.K_ib)
        s["bdofs"] = copy(x.bdofs); s["idofs"] = copy(x.idofs)
    end
    sf = scaled_floor_stiffness(fc, 0.5)
    d["scaled_fc"] = _f(sf isa AbstractMatrix ? sf : sf.S)
    se = scaled_floor_stiffness(els, retained, 0.5)
    d["scaled_els"] = _f(se isa AbstractMatrix ? se : se.S)
    d["floor_dof_index"] = Int[floor_dof_index(fc, retained[2], 1), floor_dof_index(fc, retained[5], 2)]
    nall = 2 * length(fc.nodes)
    f = [sin(0.7k) * 1e3 for k in 1:nall]
    fb = condense_floor_load(fc, f)
    d["condensed_load"] = _f(fb)
    ub = [cos(0.3k) * 1e-4 for k in 1:length(fb)]
    d["recovered"] = _f(recover_floor_displacements(fc, ub; loads = f))
    d["recovered_nof"] = _f(recover_floor_displacements(fc, ub))
    # membrane-only floor (coupled vs decoupled path)
    ms = ShellTri3[ShellTri3(e.nodes, e.thickness * u"m", e.E * u"Pa", e.ν; membrane_only = true) for e in els]
    d["membrane_only_S"] = _f(condense_floor(ms, retained; factor = 0.8).S)
    # tangent: thickness, E, in-plane node moves, factor
    # Seeds are plain SI numbers (m, m², m⁴, Pa, N, N·m, N/m, m/s²); US values name their unit.
    s1 = _seed(shells = [els[3] => (; thickness = 1.0), els[8] => (; E = 1.0)])
    s2 = _seed(nodes = [g[3, 3] => (1.0, 0.5, 0.0), g[2, 2] => (0.0, -1.0, 0.0)])
    s3 = _seed(factor = 1.0)
    s4 = _seed(shells = [e => (; thickness = 0.1, E = 2.0) for e in els], factor = 0.5)
    tg = condense_floor_tangent(fc2, els, [s1, s2, s3, s4])
    for (j, x) in enumerate(tg)
        d["tangent_$j"] = _f(x)
    end
    tg2 = condense_floor_tangent(fc, els, [s1, s3])
    d["tangent_f1_1"] = _f(tg2[1]); d["tangent_f1_2"] = _f(tg2[2])
    return d
end

"""Implicit-differentiation tangents and adjoints: frame Model (all frame load types),
mixed Model (shell + frame seeds), ShellModel."""
function snap_sensitivity!(R)
    d = sub!(R, "sensitivity")
    # (1) frame model: section seeds (all 8 keys), node seeds, every frame load type
    m = frame_model()
    solve!(m)
    els = m.frame_elements
    L = m.loads
    seeds = ParameterSeed[   # plain SI numbers; US values name their unit
        _seed(frames = [els[1] => (; E = 1.0, G = 0.5, A = 1.0, Ix = 1.0,
                                          Iy = 0.3, J = 2.0, Ay = 0.1, Az = 0.2)]),
        _seed(frames = [els[k] => (; A = 1.0) for k in (2, 4, 7, 12, 14)]),
        _seed(frames = [els[k] => (; Ix = 1.0, Iy = 1.0) for k in (3, 5, 16)]),
        _seed(nodes = [m.nodes[3] => (1.0, 0.0, 0.0),
                               m.nodes[9] => (0.0, 0.2, -0.4)]),
        _seed(nodes = [m.nodes[12] => (0.1, 0.1, 1.0)]),
        _seed(loads = [L[1] => [1.0, 0.0, 0.0], L[5] => [0.0, 1.0, 1.0]]),
        _seed(loads = [L[2] => 1.0, L[6] => 0.5]),
        _seed(loads = [L[3] => [0.0, 0.0, 1.0], L[7] => [1.0, 0.0, 0.0]]),
        _seed(loads = [L[4] => 1.0, L[8] => 2.0]),
        _seed(loads = [L[end - 3] => [1.0, 0.0, 0.0], L[end - 2] => [0.0, 1.0, 0.0]]),
        # non-SI seeds: every frame key in US units, node moves in inches, US load magnitudes
        _seed(frames = [els[1] => (; E = ustrip(u"Pa", 1.0u"psi"), G = ustrip(u"Pa", 0.5u"psi"), A = ustrip(u"m^2", 1.0u"inch^2"), Ix = ustrip(u"m^4", 1.0u"inch^4"),
                                          Iy = ustrip(u"m^4", 2.0u"inch^4"), J = ustrip(u"m^4", 0.5u"inch^4"), Ay = ustrip(u"m^2", 1.0u"inch^2"), Az = ustrip(u"m^2", 1.0u"ft^2"))]),
        _seed(nodes = [m.nodes[3] => (ustrip(u"m", 1.0u"inch"), ustrip(u"m", 0.0u"inch"), ustrip(u"m", 2.0u"inch")), m.nodes[11] => (ustrip(u"m", 0.0u"ft"), ustrip(u"m", 1.0u"ft"), ustrip(u"m", 0.0u"ft"))]),
        _seed(loads = [L[1] => ustrip.(u"N/m", [0.0, 1.0, 0.0]u"lbf/ft"), L[2] => ustrip(u"m/s^2", 1.0u"ft/s^2"), L[3] => ustrip.(u"N", [1.0, 0.0, 0.0]u"lbf"),
                               L[4] => ustrip(u"Pa", 1.0u"lbf/ft^2"), L[end - 2] => ustrip.(u"N*m", [0.0, 0.0, 1.0]u"lbf*ft")]),
    ]
    d["frame_tangent"] = _f(_tangent(m, seeds))
    dJ = [sin(0.37k) for k in 1:m.nDOFs]
    d["frame_adjoint"] = _f(_adjoint(m, dJ, seeds))
    # (2) mixed model: shell thickness/E, frame, node, area-load and selfweight seeds
    mm, (g, bases, cols, bms, shells, loads) = mixed_model()
    solve!(mm)
    seeds2 = ParameterSeed[   # plain SI numbers
        _seed(shells = [shells[4] => (; thickness = 1.0), shells[1] => (; E = 1.0)]),
        _seed(shells = [s => (; thickness = 1.0) for s in shells[1:2:end]]),
        _seed(shells = [shells[2] => (; thickness = 1.0, E = 3.0)]),
        _seed(frames = [cols[2] => (; Iy = 1.0, Az = 1.0), bms[1] => (; E = 1.0)]),
        _seed(nodes = [g[2, 2] => (0.0, 0.0, 1.0), g[3, 3] => (0.2, 0.0, 0.0)]),
        _seed(loads = [loads[1] => 1.0, loads[3] => [0.0, 0.0, 1.0],
                               loads[7] => [1.0, 1.0, 0.0], loads[8] => [0.0, 0.0, 1.0]]),
        _seed(loads = [loads[4] => 1.0, loads[5] => [0.0, 0.0, 1.0], loads[6] => 1.0]),
    ]
    d["mixed_tangent"] = _f(_tangent(mm, seeds2))
    dJ2 = [cos(0.21k) for k in 1:mm.nDOFs]
    d["mixed_adjoint"] = _f(_adjoint(mm, dJ2, seeds2))
    # (3) shell model
    sm, sg = shell_model()
    solve!(sm)
    seeds3 = ParameterSeed[   # plain SI numbers; US values name their unit
        _seed(shells = [sm.elements[k] => (; thickness = 1.0, E = 1.0) for k in (2, 10, 18)]),
        _seed(shells = [sm.elements[k] => (; thickness = 0.5) for k in 1:2:length(sm.elements)]),
        _seed(nodes = [sg[3, 2] => (0.1, 0.2, 1.0)]),
        _seed(loads = [sm.loads[1] => 1.0, sm.loads[3] => 2.0,
                               sm.loads[4] => [0.0, 0.0, 1.0]]),
        _seed(shells = [sm.elements[4] => (; thickness = ustrip(u"m", 1.0u"inch"), E = ustrip(u"Pa", 1.0u"psi"))],
                      loads = [sm.loads[1] => ustrip(u"Pa", 1.0u"lbf/ft^2"), sm.loads[5] => ustrip.(u"N*m", [1.0, 0.0, 0.0]u"lbf*ft")]),
        _seed(nodes = [sg[2, 3] => (ustrip(u"m", 1.0u"ft"), ustrip(u"m", 0.0u"ft"), ustrip(u"m", 1.0u"inch"))]),
    ]
    d["shell_tangent"] = _f(_tangent(sm, seeds3))
    d["shell_adjoint"] = _f(_adjoint(sm, [1.0 / k for k in 1:sm.nDOFs], seeds3))
    return d
end

"""Edge tributaries (straight skeleton, one-way, weights, holes, ring supports), spans,
and geodesic Voronoi vertex tributaries (convex, reflex, hull, boundary columns)."""
function snap_tributary!(R)
    d = sub!(R, "tributary")
    pts(xy) = [Point(x * u"m", y * u"m") for (x, y) in xy]
    polys = Dict(
        "rect" => [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)],
        "trapezoid" => [(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 3.0)],
        "pentagon" => [(2.0, 0.0), (4.0, 0.0), (5.0, 2.5), (3.0, 4.0), (1.0, 2.5)],
        "irregular" => [(0.0, 0.0), (5.0, 0.5), (4.5, 3.5), (0.5, 2.5)],
        "lshape" => [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)],
        "chevron" => [(0.0, 0.0), (2.0, 2.0), (4.0, 0.0), (4.0, 1.0), (2.0, 3.0), (0.0, 1.0)],
        "triangle" => [(0.0, 0.0), (8.0, 0.0), (4.0, 2.0)],
    )
    rec_tribs(k, xy, tribs) = begin
        s = sub!(d, k)
        for (i, t) in enumerate(tribs)     # keyed by position: hole edges included
            e = sub!(s, string(i))
            harvest!(e, "trib", t)
            if t.local_edge_idx <= length(xy)  # absolute vertices for outer edges
                a = xy[t.local_edge_idx]; b = xy[mod1(t.local_edge_idx + 1, length(xy))]
                e["abs_vertices"] = _f(Asap.vertices(t, a, b))
            end
        end
    end
    for name in sort!(collect(keys(polys)))
        xy = polys[name]
        P = pts(xy)
        rec_tribs("iso_$name", xy, get_tributary_polygons(P))
        rec_tribs("iso_direct_$name", xy, get_tributary_polygons_isotropic(P))
        w = [1.0 + 0.5 * isodd(i) for i in 1:length(xy)]
        rec_tribs("iso_weighted_$name", xy, get_tributary_polygons(P; weights = w))
        rec_tribs("oneway_x_$name", xy, get_tributary_polygons(P; axis = [1.0, 0.0]))
        rec_tribs("oneway_skew_$name", xy, get_tributary_polygons_one_way(P; axis = [1.0, 0.6], weights = w))
        si = SpanInfo(P)
        harvest!(d, "spaninfo_$name", si)
        harvest!(d, "spaninfo_axis_$name", SpanInfo(P; axis = (0.6, 0.8)))
        d["spans_$name"] = _f([get_polygon_span(P), get_polygon_span(P; axis = [1.0, 0.0]),
                               get_polygon_span(P; axis = [0.3, 1.0]), short_span(si), long_span(si),
                               two_way_span(si), longer_axis_span(si)])
        d["convex_$name"] = is_convex_polygon(xy)
    end
    harvest!(d, "governing_spans", governing_spans([SpanInfo(pts(polys["rect"])), SpanInfo(pts(polys["irregular"]); axis = (1.0, 0.0))]))
    # holes and ring supports
    outer = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
    hole = [(4.0, 3.0), (6.0, 3.0), (6.0, 5.0), (4.0, 5.0)]
    for sup in (true, false)
        rec_tribs("hole_iso_sup$(sup)", outer,
                  get_tributary_polygons(pts(outer); holes = [pts(hole)], hole_supports = [sup]))
        rec_tribs("hole_oneway_sup$(sup)", outer,
                  get_tributary_polygons(pts(outer); axis = [1.0, 0.0], holes = [pts(hole)], hole_supports = [sup]))
    end
    d["span_hole"] = _f([get_polygon_span(pts(outer); holes = [hole]),
                         get_polygon_span(pts(outer); axis = [1.0, 0.0], holes = [pts(hole)])])
    # geodesic Voronoi
    vor(k, cols; kw...) = begin
        s = sub!(d, k)
        for t in compute_voronoi_tributaries(cols; kw...)
            e = sub!(s, string(t.vertex_idx))
            e["polygon"] = _f(t.polygon); e["area"] = _f(t.area); e["position"] = t.position
        end
    end
    rect = [(0.0, 0.0), (12.0, 0.0), (12.0, 9.0), (0.0, 9.0)]
    gridcols = [(x, y) for x in (0.0, 4.0, 8.0, 12.0) for y in (0.0, 4.5, 9.0)]
    vor("voronoi_grid", gridcols; floor_boundary = rect)
    vor("voronoi_irregular", [(1.0, 1.0), (5.5, 0.7), (10.2, 1.9), (2.3, 6.1), (7.7, 5.2), (11.0, 8.0)];
        floor_boundary = rect)
    lfloor = [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)]
    vor("voronoi_lshape", [(1.0, 1.0), (8.5, 1.0), (8.5, 3.0), (1.0, 8.5), (3.0, 9.0), (2.0, 3.0), (6.0, 2.0)];
        floor_boundary = lfloor)
    ufloor = [(0.0, 0.0), (9.0, 0.0), (9.0, 7.0), (6.0, 7.0), (6.0, 2.0), (3.0, 2.0), (3.0, 7.0), (0.0, 7.0)]
    vor("voronoi_ushape", [(1.5, 6.0), (7.5, 6.0), (4.5, 1.0), (1.0, 1.0), (8.0, 1.0)]; floor_boundary = ufloor)
    vor("voronoi_hull", [(0.0, 0.0), (6.0, 0.5), (5.0, 5.0), (0.5, 4.0), (2.5, 2.2)])
    vor("voronoi_meshes_boundary", [(2.0, 2.0), (8.0, 6.0)]; floor_boundary = Meshes.Ring(pts(rect)...))
    # load kernels with plain numbers
    d["fem_quadratic_segment"] = _f(fem_quadratic_segment(5.0, 0.7, 3.9, 1.0e3, 2.5e3, 0.4e3))
    fm = frame_model()
    tl = filter(l -> l isa TributaryLoad, fm.loads)
    d["intensities"] = _f(reduce(vcat, intensities.(tl)))
    return d
end

"""A-7 step-4 coverage: ShellPatch, mesh adapters (SimpleMesh, Triangulation),
degenerate-shell collapse, parametric frame elements, AreaLoad polygon partition
(interior beams, one-way axis, direction), non-SI shell and load inputs, and Meshes
Points in feet through the Tributary entry points (recorded as the base computes them)."""
function snap_step4!(R)
    d = sub!(R, "step4")
    sec = ShellSection(0.2u"m", 30u"GPa", 0.2; ρ = 2400u"kg/m^3")
    stiff = ShellSection(0.4u"m", 30u"GPa", 0.2; ρ = 2400u"kg/m^3", name = :stiff)
    corners() = (N(0.0, 0.0, 0.0, :fixed), N(6.0, 0.0, 0.0, :fixed), N(6.0, 4.0, 0.0, :fixed), N(0.0, 4.0, 0.0, :fixed))
    # --- ShellPatch: Meshes.Ngon (m and ft) and Quantity methods
    ngon = Meshes.Ngon(Point(1.0u"m", 1.0u"m"), Point(2.0u"m", 1.0u"m"), Point(2.2u"m", 1.8u"m"), Point(1.0u"m", 1.8u"m"))
    ngon_ft = Meshes.Ngon(Point(13.0u"ft", 4.0u"ft"), Point(16.0u"ft", 4.0u"ft"), Point(16.0u"ft", 7.0u"ft"), Point(13.0u"ft", 7.0u"ft"))
    patches = [ShellPatch(ngon, stiff; id = :ngon), ShellPatch(ngon_ft, stiff; id = :ngon_ft),
               ShellPatch(4.6u"m", 2.9u"m", 0.6u"m", 0.5u"m", stiff; id = :q),
               ShellPatch(3.0u"ft", 10.0u"ft", 2.0u"ft", 2.0u"ft", stiff; id = :q_ft)]
    for (i, p) in enumerate(patches)
        d["patch_$(i)_vertices"] = _f(p.vertices); d["patch_$(i)_center"] = _f(p.center)
    end
    ps = Shell(corners(), sec; target_edge_length = 0.8, interior_patches = patches[[1, 3]])
    rec_mesh!(d, "patched_mesh", ps)
    pm = ShellModel(get_nodes(ps), ps, Asap.AbstractLoad[AreaLoad(ps, 4e3u"Pa")])
    solve!(pm)
    rec_model!(sub!(d, "patched_static"), pm; elements = false)
    # --- Shell(::SimpleMesh, …)
    mp = [Meshes.Point(0.0, 0.0, 0.0), Meshes.Point(1.0, 0.0, 0.0), Meshes.Point(0.5, 1.0, 0.2),
          Meshes.Point(1.5, 1.0, 0.1), Meshes.Point(2.0, 0.0, 0.0)]
    conn = [Meshes.connect((1, 2, 3)), Meshes.connect((2, 4, 3)), Meshes.connect((2, 5, 4))]
    sm = Meshes.SimpleMesh(mp, conn)
    rec_mesh!(d, "simplemesh_xy", Shell(sm, sec))
    rec_mesh!(d, "simplemesh_idx", Shell(sm, sec, [1, 5]; support_type = :fixed))
    mpf = [Meshes.Point(0.0u"ft", 0.0u"ft", 0.0u"ft"), Meshes.Point(3.0u"ft", 0.0u"ft", 0.0u"ft"),
           Meshes.Point(1.5u"ft", 3.0u"ft", 0.5u"ft")]
    rec_mesh!(d, "simplemesh_ft", Shell(Meshes.SimpleMesh(mpf, [Meshes.connect((1, 2, 3))]), sec, :none))
    # --- Shell(::DT.Triangulation, section[, supports])
    # DT draws from an RNG; a seeded one makes the triangulation (an input here) fixed.
    tri = Asap.DT.triangulate([(0.0, 0.0), (2.0, 0.0), (2.0, 1.5), (0.0, 1.5), (1.1, 0.7)];
                              rng = MersenneTwister(0x41534150))
    rec_mesh!(d, "tri_z3", Shell(tri, sec; z = 3.0))
    rec_mesh!(d, "tri_supports", Shell(tri, sec, [1, 2]; z = 0.0, support_type = :fixed))
    rec_mesh!(d, "tri_xy", Shell(tri, sec, :xy_plane))
    # --- collapse_degenerate_shells!
    p = N(0.0, 0.0, 0.0); q = N(1e-5, 0.0, 0.0); r = N(8.0, 0.0, 0.0); s_ = N(0.0, 2.0, 0.0); t = N(2.0, 2.0, 0.0)
    far3 = N(24.0, 0.0, 0.0); up = N(0.0, 1.0, 0.0); over = N(1.0, 1.0, 0.0)
    tri3(ns) = ShellTri3(ns, 0.2u"m", 30e9u"Pa", 0.2)
    shs = ShellTri3[tri3((p, q, r)), tri3((q, s_, t)), tri3((p, r, far3)), tri3((p, up, over)), tri3((r, t, s_))]
    along = collect(1:length(shs))
    collapse_degenerate_shells!(shs; alongside = along)
    d["collapse_kept"] = along
    d["collapse_area"] = _f([e.area for e in shs])
    d["collapse_nodes"] = _f([n.position for e in shs for n in e.nodes])
    # --- ParametricFrameElement and its processing (FrameModel and Model)
    for kind in ("FrameModel", "Model")
        nodes = [N(0.0, 0.0, 0.0, :fixed), N(10.0, 0.0, 0.0), N(0.0, 4.0, 0.0, :fixed), N(10.0, 4.0, 0.0)]
        nodes[2].dof .= [true, false, false, true, true, true]
        nodes[4].dof .= [false, true, false, true, true, true]
        ha = Element(nodes[1], nodes[2], SEC, :host_a; eccentricity = (0.0, 0.0, 0.03, 0.04))   # m (loaded: no axial slots, A-41(d))
        hb = Element(nodes[3], nodes[4], SECT, :host_b)
        ha.Ψ = 0.17
        br = ParametricFrameElement(ha, 0.25, hb, 0.75, SEC, :bridge; release = :fixedfree)
        br.Ψ = 0.31
        els = Asap.FrameElement[ha, hb, br]
        loads = Asap.AbstractLoad[NodeForce(nodes[2], [1.0, 2.0, -3.0]u"kN"), LineLoad(ha, [0.0, -2.0, -1.0]u"kN/m"),
                                  PointLoad(ha, 0.1, [0.0, -10.0, -5.0]u"kN"), PointLoad(ha, 0.25, [0.0, -20.0, 0.0]u"kN"),
                                  NodeMoment(nodes[4], [0.0, 1.0, 0.0]u"kN*m"), LineLoad(br, [0.0, 0.0, -1.5]u"kN/m")]
        # (GravityLoad is rejected by parametric processing at the base: ArgumentError.)
        m = if kind == "FrameModel"
            FrameModel(nodes, els, loads)
        else
            Model(nodes, els, ShellElement[ShellTri3((nodes[1], nodes[3], nodes[4]), 0.1u"m", 25.0u"GPa", 0.2)], loads)
        end
        solve!(m)
        rec_model!(sub!(d, "parametric_$kind"), m)
    end
    # --- AreaLoad polygon partition: interior beams, one-way axis, direction
    for (k, kw) in (("interior", :interior), ("oneway_x", :axis), ("direction", :direction))
        c = [N(0.0, 0.0, 3.0), N(3.0, 0.0, 3.0), N(6.0, 0.0, 3.0), N(6.0, 4.0, 3.0), N(3.0, 4.0, 3.0), N(0.0, 4.0, 3.0)]
        b = [N(x, y, 0.0, :fixed) for (x, y) in ((0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0))]
        cols = [Element(b[1], c[1], SECT), Element(b[2], c[3], SECT), Element(b[3], c[4], SECT), Element(b[4], c[6], SECT)]
        edges = [Element(c[i], c[mod1(i + 1, 6)], SEC) for i in 1:6]
        mid = Element(c[2], c[5], SEC)
        mids = [N(1.5, 2.0, 3.0), N(4.5, 2.0, 3.0)]
        shells = ShellTri3[ShellTri3((c[1], c[2], mids[1]), 0.2u"m", 30e9u"Pa", 0.2), ShellTri3((c[2], c[5], mids[1]), 0.2u"m", 30e9u"Pa", 0.2),
                           ShellTri3((c[5], c[6], mids[1]), 0.2u"m", 30e9u"Pa", 0.2), ShellTri3((c[6], c[1], mids[1]), 0.2u"m", 30e9u"Pa", 0.2),
                           ShellTri3((c[2], c[3], mids[2]), 0.2u"m", 30e9u"Pa", 0.2), ShellTri3((c[3], c[4], mids[2]), 0.2u"m", 30e9u"Pa", 0.2),
                           ShellTri3((c[4], c[5], mids[2]), 0.2u"m", 30e9u"Pa", 0.2), ShellTri3((c[5], c[2], mids[2]), 0.2u"m", 30e9u"Pa", 0.2)]
        al = if kw === :interior
            AreaLoad(shells, 4e3u"Pa"; distribute_to = [edges; mid], interior_beams = [mid])
        elseif kw === :axis
            AreaLoad(shells, 4e3u"Pa"; distribute_to = [edges; mid], interior_beams = [mid], axis = (1.0, 0.0))
        else
            AreaLoad(shells, 4e3u"Pa"; distribute_to = edges, direction = (0.1, 0.0, -1.0))
        end
        m = Model([c; b; mids], [cols; edges; mid], shells, Asap.AbstractLoad[al])
        solve!(m)
        rec_model!(sub!(d, "areaload_$k"), m; elements = false)
        tl = al._tributary_loads
        # The order of the generated tributary loads varies between processes at the
        # base (built through an object-keyed Dict); record them sorted, not in order.
        tl === nothing || for (i, x) in enumerate(sort(tl; by = x -> (x.element.elementID, x.positions, _f(x.widths))))
            d["areaload_$(k)_trib_$i"] = Dict{String, Any}("positions" => _f(x.positions), "widths" => _f(x.widths),
                                                            "elementID" => [x.element.elementID])
        end
    end
    # --- interior-beam split that does reach the combination of depths. Through AreaLoad
    # above, the 6-vertex outline is returned unsplit (beam ends on outline vertices,
    # register A-24), so the mid beam gets no load; this case calls the internal routine
    # on the plain rectangle, where the split happens. When A-24 is fixed, the AreaLoad
    # cases above change and the snapshot shows it.
    c = [N(0.0, 0.0, 3.0), N(3.0, 0.0, 3.0), N(6.0, 0.0, 3.0), N(6.0, 4.0, 3.0), N(3.0, 4.0, 3.0), N(0.0, 4.0, 3.0)]
    edges = [Element(c[i], c[mod1(i + 1, 6)], SEC) for i in 1:6]
    mid = Element(c[2], c[5], SEC)
    for (i, e) in enumerate([edges; mid])
        e.elementID = i                       # mid beam is element 7
    end
    rect = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
    # The internal helper takes the pressure in Pa as a plain number from A-7 step 3, as
    # a Quantity before it (a base ref): 4e3 Pa either way.
    p = applicable(Asap._shell_to_tributary_loads_with_interior, rect, [edges; mid], [mid], 4e3) ? 4e3 : 4e3u"Pa"
    for (k, kw) in (("twoway", (;)), ("oneway_x", (; axis = [1.0, 0.0])))
        tl = Asap._shell_to_tributary_loads_with_interior(rect, [edges; mid], [mid], p; kw...)
        for (i, x) in enumerate(sort(tl; by = x -> (x.element.elementID, x.positions, _f(x.widths))))
            d["interior_split_$(k)_$i"] = Dict{String, Any}("positions" => _f(x.positions), "widths" => _f(x.widths),
                                                            "elementID" => [x.element.elementID])
        end
    end
    # --- non-SI shell inputs and US load magnitudes
    g = [Nft(x, y, 0.0, x == 0.0 ? :fixed : :free) for x in 0.0:5.0:15.0, y in 0.0:5.0:10.0]
    shells = ShellTri3[]
    for i in 1:3, j in 1:2
        a, b_, c_, e = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, ShellTri3((a, b_, c_), 8.0u"inch", 4.0e6u"psi", 0.2; ρ = 2400.0))
        push!(shells, ShellTri3((a, c_, e), 7.5u"inch", 3.6e6u"psi", 0.2; ρ = 2400.0))
    end
    usl = Asap.AbstractLoad[AreaLoad(shells, 100.0u"lbf/ft^2"), AreaLoad(shells[1:4], [0.0, 5.0, -50.0]u"lbf/ft^2"),
                            SelfWeight(shells[1:2:end]; g = _selfweight_g(32.174u"ft/s^2")), NodeForce(g[4, 3], [0.0, 0.0, -2000.0]u"lbf")]
    um = ShellModel(vec(g), shells, usl)
    solve!(um)
    rec_model!(sub!(d, "us_shell_static"), um)
    ussec = ShellSection(8.0u"inch", 4.0e6u"psi", 0.2; ρ = 150.0u"lb/ft^3")
    usm = Shell((Nft(0.0, 0.0, 0.0, :fixed), Nft(20.0, 0.0, 0.0, :fixed), Nft(20.0, 12.0, 0.0, :fixed), Nft(0.0, 12.0, 0.0, :fixed)),
                ussec; target_edge_length = 1.5)
    rec_mesh!(d, "us_section_mesh", usm)
    d["us_section"] = _f([ussec.thickness, ussec.E, ussec.ν, ussec.ρ])
    # TributaryLoad widths in ft, pressure in lbf/ft²
    n1 = Nft(0.0, 0.0, 0.0, :fixed); n2 = Nft(20.0, 0.0, 0.0, :pinned)
    el = Element(n1, n2, SECUS)
    tlu = TributaryLoad(el, [0.0, 0.3, 0.7, 1.0], [2.0, 6.0, 6.0, 2.0]u"ft", 80.0u"lbf/ft^2", (0.0, 0.0, -1.0))
    tm = Model([n1, n2], [el], Asap.AbstractLoad[tlu])
    solve!(tm)
    rec_model!(sub!(d, "us_tributary_load"), tm)
    d["us_tributary_intensities"] = _f(intensities(tlu))
    # --- Meshes Points in feet through the Tributary entry points
    xy = [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (8.0, 12.0), (8.0, 20.0), (0.0, 20.0)]
    pft = [Point(x * u"ft", y * u"ft") for (x, y) in xy]
    ft = sub!(d, "ft_points")
    harvest!(ft, "iso", get_tributary_polygons(pft))
    harvest!(ft, "oneway", get_tributary_polygons(pft; axis = [1.0, 0.0]))
    harvest!(ft, "spaninfo", SpanInfo(pft))
    ft["span"] = _f([get_polygon_span(pft), get_polygon_span(pft; axis = [0.0, 1.0])])
    ft["convex"] = is_convex_polygon(pft)
    ft["convex_rect"] = is_convex_polygon(pft[[1, 2, 3, 6]])
    vt = compute_voronoi_tributaries([(1.0, 1.0), (5.0, 2.0), (1.5, 5.0)]; floor_boundary = Meshes.Ring(pft...))
    ft["voronoi_area"] = _f([v.area for v in vt])
    ft["voronoi_polygons"] = Dict{String, Any}(string(i) => _f(v.polygon) for (i, v) in enumerate(vt))
    return d
end

"""Repeated eigenvalues (for the `subspace` rule in TOLERANCES): a vertical cantilever of
square section (Iy = Iz) has its bending modes and buckling modes in exactly repeated
pairs (sway in X and in Y), so any basis of each pair is valid and a rounding change may
rotate it. Without this block no snapshot result has a cluster for the rule to act on."""
function snap_degenerate!(R)
    d = sub!(R, "degenerate")
    sq = Section(0.01u"m^2", 200e9u"Pa", 80e9u"Pa", 1.2e-5u"m^4", 1.2e-5u"m^4", 2e-5u"m^4", 7850.0u"kg/m^3")
    nodes = [N(0.0, 0.0, 0.0, :fixed); [N(0.0, 0.0, z) for z in (1.5, 3.0, 4.5)]]
    els = [Element(nodes[i], nodes[i + 1], sq) for i in 1:3]
    m = Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[4], [0.0, 0.0, -1.0e5]u"N")])
    solve!(m)
    rec_modal!(sub!(d, "modal"), solve!(m, :modal; n = 4, mass_type = MASS_CONSISTENT), m)
    rec_buckling!(sub!(d, "buckling"), solve!(m, :buckling; n = 4), m)
    return d
end

# =============================================================================
# Driver
# =============================================================================

function count_leaves(x)
    x isa AbstractDict || return (x isa AbstractArray ? 1 : 0, x isa AbstractArray ? 0 : 1)
    a = 0; o = 0
    for v in values(x)
        p, q = count_leaves(v); a += p; o += q
    end
    return a, o
end

function snap()
    R = Dict{String, Any}()
    for f in (snap_frame!, snap_portal!, snap_springs!, snap_truss!, snap_shell!, snap_composite!,
              snap_mixed!, snap_trib!, snap_rigidlink!, snap_diaphragm!, snap_meshing!, snap_floor!,
              snap_sensitivity!, snap_tributary!, snap_step4!, snap_degenerate!)
        f(R)
    end
    return R
end

function main(out)
    println("loaded Asap from ", dirname(dirname(pathof(Asap))))
    R = snap()
    serialize(out, R)
    tot = 0; toto = 0
    for k in sort!(collect(keys(R)))
        a, o = count_leaves(R[k]); tot += a; toto += o
        println(rpad(k, 14), lpad(a, 6), " arrays", o > 0 ? "  ($o non-array leaves)" : "")
    end
    println(rpad("total", 14), lpad(tot, 6), " arrays  ($toto non-array leaves)")
    println("snapshot written: ", out, "  (threads = ", Threads.nthreads(), ")")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=<env> snapshot/snapshot.jl out.jls")
    main(ARGS[1])
end
