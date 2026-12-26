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
using Asap: ElementDisplacements, ElementForceAndDisplacement, ElementInternalForces,
    FloorCondensationCache, MASS_CONSISTENT_NO_ROTATION, ShellInternalForces,
    assemble_mass_matrix, assemble_mass_matrix!, bending_moments, build_condensation,
    collapse_degenerate_shells!, critical_load_factor, displacements, drift_participation,
    element_max_deflections, geometric_stiffness, get_elemental_loads, get_nodes,
    global_mass, intensities, is_stable, linear_response, local_geometric_stiffness,
    local_mass, membrane_forces, natural_frequencies, nodal_forces,
    rigid_link_transformation, rotational_stiffness, solve_condensed, spring_stiffness,
    stress, translational_stiffness   # internal (0067: not exported)
using ForwardDiff          # loads AsapForwardDiffExt: displacement_tangent/_adjoint

# The first-order state and the multi-case solve on the pure path (0067 D14 deleted the
# writer `solve!` and the model-path `solve`, `drift_participation`, `linear_response`).
# `_first_order_state!` takes the caller's name from 0067 P1; before, the model alone.
_snap_state!(m) = hasmethod(Asap._first_order_state!, Tuple{Model, String}) ?
    Asap._first_order_state!(m, "snapshot") : Asap._first_order_state!(m)
_snap_solve(m, cases; kw...) =
    (f = factor_stiffness(m; kw...); X = full_displacements(f, solve(f, load_matrix(m, f, cases)));
     [X[:, j] for j in axes(X, 2)])
_snap_unit(m, dof) = (v = zeros(m.nDOFs); v[dof] = 1.0; v)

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

const _SKIP = Union{Asap.AbstractElement, Asap.Node, Model, Factorization,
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

"""The fields of a `PDeltaResult` read on every tree: `converged` went with
`AsapAnalysisError(:nonconvergence)` (a returned result has converged), so it is not recorded."""
_pdelta_rec(r) = (; iterations = r.iterations, amplification = r.amplification)

# =============================================================================
# Model-level recorders
# =============================================================================

_frames(m) = m.frame_elements
_shells(m) = m.shell_elements

function rec_node!(d, n)
    d["position"] = _f(n.position)
    isassigned(n.displacement, 1) && (d["displacement"] = _f(n.displacement))
    isassigned(n.reaction, 1) && (d["reaction"] = _f(n.reaction))
    d["globalID"] = copy(n.globalID)
    return d
end

"""Frame element record. `u_e` = the model's u at the element's DOFs (`u[globalID]`), so
the end-force rule in TOLERANCES can size the terms of forces = R·(K·u_e + Q)
(`post_process_elements!`)."""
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
    d["axial_force"] = _f(el.forces[7])   # end j, as the deleted `axial_force` (audit A-2)
    return d
end

function rec_shell!(d, el)
    for f in (:area, :K, :M, :R, :LCS, :ecoords_e)
        d[string(f)] = _f(_fld(el, f))
    end
    if el isa ShellTri3
        d["thickness"] = _f(_shell_t(el)); d["A11"] = _f(_shell_A11(el))
        d["centroid"] = _f(shell_centroid(el))
    end
    return d
end

"""Field `f` of `x`, or `_f` where 0067 §5.5 made it internal: one leaf name on every tree."""
_fld(x, f::Symbol) = hasfield(typeof(x), f) ? getfield(x, f) : getfield(x, Symbol(:_, f))

"""Model state after an analysis: S, P, Pf, u, reactions, nodes, elements, springs."""
function rec_model!(d, m; elements = true)
    d["S"] = _sp(m.S)
    for f in (:P, :Pf, :u, :reactions)
        d[string(f)] = _f(_fld(m, f))
    end
    # 0067 U-h underscored `compliance`; read whichever the tree has (drop with the C4 shim)
    hasproperty(m, :_compliance) ? (d["compliance"] = _f(m._compliance)) :
        hasproperty(m, :compliance) && (d["compliance"] = _f(getproperty(m, :compliance)))
    d["freeDOFs"] = copy(_fld(m, :freeDOFs))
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
            spd[string(i)] = Dict{String, Any}("stiffness" => _f(s.stiffness))
        end
    end
    return d
end

"""The fields of a `ModalResult` read on every tree: since 0067 D-3 it stores `omegas` only
(`frequencies`, `periods` and `n_modes` were derived from it), so those are not recorded.
The certificate `bound`, `count` (0066 §2.7) is recorded where the tree has it."""
_modal_rec(r) = hasfield(typeof(r), :bound) ?
    (; omegas = r.omegas, mode_shapes = r.mode_shapes, mass_type = r.mass_type, bound = r.bound, count = r.count) :
    (; omegas = r.omegas, mode_shapes = r.mode_shapes, mass_type = r.mass_type)
"""Record an eigen result plus `spectrum`: every eigenvalue of the full problem the solver
works on, sorted, for the backward-error rules in TOLERANCES (scale max|spectrum|, gaps
to every other eigenvalue). Modal: λ = ω² of K_ff φ = λ M_ff φ, built and solved as
`modal_analysis` does (model.S and `assemble_mass_matrix!` on the free DOFs,
symmetrised, dense `eigvals`). Buckling: μ = 1/λ_buckling, the eigenvalues of
A = K_ff \\ (−Kg_ff) that `_solve_buckling_eigen` takes (model.S and
`assemble_geometric_stiffness(m[, σ])`), real parts. Each recorded eigenvalue must appear
in the spectrum (1e-6 relative), else the snapshot stops: the spectrum must be the
solver's problem, not a neighbour of it. A model whose links tie DOFs (proposal 0061
piece 5) records the reduced problem, `(TᵀKT, TᵀBT)` on the DOFs no link ties (`_linked`)."""
function rec_modal!(d, r, m)
    harvest!(d, "result", _modal_rec(r)); d["result"]["mode_shapes"] = _signfix(r.mode_shapes)
    free = _fld(m, :freeDOFs)
    K = Matrix(m.S)[free, free]
    Mf = zeros(m.nDOFs, m.nDOFs); assemble_mass_matrix!(Mf, m; type = r.mass_type)
    M = Mf[free, free]
    if _linked(m)
        red = Asap._eigen_reduction(m); free = red.dofs
        K = Matrix(Asap._reduce_pencil(red, m.S)); M = Matrix(Asap._reduce_pencil(red, sparse(Mf)))
    end
    Ks = Symmetric(0.5 * (K + K')); Ms = Symmetric(0.5 * (M + M'))
    s = sort(eigvals(Ks, Ms))
    _in_spectrum(s, r.omegas .^ 2, "modal")
    d["result"]["spectrum"] = s
    _rec_system!(d["result"], Ks, Ms, free)
    return d
end
# The pencil solve_buckling! solves: from 0062 piece 2 the first-order term of the exact
# element (assemble_geometric_stiffness is the exact ΔK(N)); before, the cubic K_G.
# A-775: the solver's own pencil where it exists (`_first_order_kg`, which adds the links' H
# on a linked model), else the first-order term, else the cubic K_G.
_buckling_pencil(m) = isdefined(Asap, :_first_order_kg) ? Asap._first_order_kg(m) :
    hasmethod(Asap._assemble_geometric_stiffness, Tuple{Model, Bool}, (:first_order,)) ?
    Asap._assemble_geometric_stiffness(m, false; first_order = true) : assemble_geometric_stiffness(m)
"""Whether `m`'s links tie DOFs on a base whose modal and buckling read them (0061 piece 5)."""
_linked(m) = hasfield(Model, :_T) && isdefined(Asap, :_eigen_reduction) && m._T !== nothing
function rec_buckling!(d, r, m; σ = nothing)
    harvest!(d, "result", r); d["result"]["mode_shapes"] = _signfix(r.mode_shapes)
    delete!(d["result"], "n_modes")      # 0067 D-6: dropped, = length(load_factors); not recorded on any tree
    free = _fld(m, :freeDOFs)
    Kgfull = σ === nothing ? _buckling_pencil(m) : assemble_geometric_stiffness(m, σ)
    K = Matrix(m.S[free, free])
    Kg = Matrix(Kgfull[free, free])
    if _linked(m)
        red = Asap._eigen_reduction(m); free = red.dofs
        K = Matrix(Asap._reduce_pencil(red, m.S)); Kg = Matrix(Asap._reduce_pencil(red, sparse(Kgfull)))
    end
    Ks = Symmetric(0.5 * (K + K')); Kgs = Symmetric(0.5 * (Kg + Kg'))
    μ = sort(real.(eigvals(Ks \ Matrix(-Kgs))))
    # From 0062 piece 4 a frame model's roots are those of the exact K(λ)φ = 0, not of the
    # pencil (its starting estimates, recorded as the spectrum, the problem's scale): each
    # root is checked by its residual instead (a member root, zero nodal mode, has none).
    if σ === nothing && !isempty(m.frame_elements) && isdefined(Asap, :_exact_buckling)
        _exact_roots(m, r)
    else
        _in_spectrum(μ, 1 ./ r.load_factors, "buckling")
    end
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
function _exact_roots(m, r)
    prob = Asap._BucklingProblem(m)
    dofs = _linked(m) ? prob.dofs : _fld(m, :freeDOFs)           # the reduced DOFs with links (0061)
    for i in eachindex(r.load_factors)
        φ = r.mode_shapes[dofs, i]
        all(iszero, φ) && continue
        norm(Asap._buckling_K(prob, r.load_factors[i]) * φ) <= 1e-8 * norm(Asap._buckling_K(prob, 0.0) * φ) ||
            error("buckling: recorded root $(r.load_factors[i]) is not a root of K(λ)φ = 0")
    end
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

# Keyword inputs (B6, 17 Dec 2026): `Section(; A, E, G, Iz, Iy, J, ρ)`, `Spring(node; kx,
# …, krz)` and the frame seed key `:Iz` (named `:Ix` before: the same inertia, about local
# z). A base ref before it takes the positional forms; `_section`, `_spring` and
# `_frame_keys` make the same call there with the same SI numbers.
const _KW_API = hasfield(Asap.Section, :Iz)
_section(; A, E, G, Iz, Iy, J, ρ, kw...) =
    _KW_API ? Section(; A, E, G, Iz, Iy, J, ρ, kw...) : Section(A, E, G, Iz, Iy, J, ρ; kw...)
_spring(node; kw...) = _KW_API ? Spring(node; kw...) :
    Spring(node, [Float64(get(kw, k, 0.0)) for k in (:kx, :ky, :kz, :krx, :kry, :krz)])
_frame_keys(nt) = _KW_API || !haskey(nt, :Iz) ? nt :
    NamedTuple{map(k -> k === :Iz ? :Ix : k, keys(nt))}(values(nt))

const SEC = _section(; A = 0.012, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0)
const SECT = _section(; A = 0.012, E = 200e9, G = 80e9, Iz = 8e-5, Iy = 3e-5, J = 2e-6, ρ = 7850.0,
                     Ay = 0.006, Az = 0.004)
const SECUS = _section(; A = ustrip(u"m^2", 11.8u"inch^2"), E = ustrip(u"Pa", 29e6u"psi"), G = ustrip(u"Pa", 11.2e6u"psi"), Iz = ustrip(u"m^4", 310.0u"inch^4"), Iy = ustrip(u"m^4", 44.1u"inch^4"), J = ustrip(u"m^4", 1.2u"inch^4"),
                      ρ = ustrip(u"kg/m^3", 490.0u"lb/ft^3"))
const COLSEC = _section(; A = 0.02, E = 210e9, G = 81e9, Iz = 2e-4, Iy = 1.2e-4, J = 5e-6, ρ = 7850.0)

N(x, y, z, f = :free) = Node(ustrip.(u"m", [x * u"m", y * u"m", z * u"m"]), f)

# Shell API. From 16 Dec 2026 a ShellTri3 takes a stiffness-form `ShellSection` (fields
# A, B, D, As, m, I, t); a base ref before it takes ShellTri3(nodes, t, E, ν; ρ, κ) and
# Laminate/CompositeShellTri3. Inputs here are SI numbers; on the old API each base call
# is made exactly as before (Quantities in, κ only where given), and the new section
# carries bitwise the matrices 0.6 built from them (the isotropic constructor; As through
# the direct constructor for κ ≠ 5/6). The records read a shell through `_shell_t`,
# `_shell_m` (ρt) and `_shell_A11` (t·E/(1−ν²), bitwise the section's A[1,1]).
const _SECTION_API = isdefined(Asap, :ShellSection) && hasfield(Asap.ShellSection, :As)
# A-707 replaced `ElementForceAndDisplacement(element, loads)` with `(element, model, loads)`
# (the same node-field forces on a linear state); the base side keeps the old call.
const _EFD_MODEL = hasmethod(ElementForceAndDisplacement, Tuple{Asap.AbstractElement, Asap.Model, Vector{Asap.AbstractLoad}})
function _shell(nodes, t, E, ν; ρ, κ = nothing, kw...)
    if !_SECTION_API
        κ === nothing && return ShellTri3(nodes, t * u"m", E * u"Pa", ν; ρ = ρ, kw...)
        return ShellTri3(nodes, t * u"m", E * u"Pa", ν; ρ = ρ, κ = κ, kw...)
    end
    s = ShellSection(; t = t, E = E, ν = ν, ρ = ρ)
    if κ !== nothing
        kG = κ * (E / (2.0 * (1.0 + ν)))
        s = ShellSection(; A = s.A, B = s.B, D = s.D, As = [t*kG 0.0; 0.0 t*kG], m = s.m, S = s.S, I = s.I, t = s.t)
    end
    return ShellTri3(nodes, s; kw...)
end
_shell_t(el) = _SECTION_API ? el.section.t : el.thickness
_shell_m(el) = _SECTION_API ? el.section.m : el.ρ * el.thickness
_shell_A11(el) = _SECTION_API ? el.section.A[1, 1] : el.thickness * (el.E / (1.0 - el.ν^2))
"""The same shell, membrane-only and massless."""
function _membrane_copy(e)
    _SECTION_API || return ShellTri3(e.nodes, e.thickness * u"m", e.E * u"Pa", e.ν; membrane_only = true, ρ = 0.0)
    s = e.section
    return ShellTri3(e.nodes, ShellSection(; A = s.A, B = s.B, D = s.D, As = s.As, m = 0.0, S = 0.0, I = 0.0, t = s.t);
                     membrane_only = true)
end
"""A shell seed given as d(thickness), d(E) of an isotropic shell: on the new API the
tangents of its section fields at fixed ν, ρ (A, As ∝ tE, D ∝ t³E, m ∝ t, I ∝ t³)."""
function _shell_seed(el, nt)
    _SECTION_API || return nt
    s = el.section
    ν = s.A[1, 2] / s.A[1, 1]
    E = s.A[1, 1] * (1.0 - ν^2) / s.t
    a, b = get(nt, :thickness, 0.0) / s.t, get(nt, :E, 0.0) / E
    return (; A = Matrix(s.A) .* (a + b), D = Matrix(s.D) .* (3a + b), As = Matrix(s.As) .* (a + b),
            m = s.m * a, I = 3 * s.I * a)
end
# Self weight as plain loads (GravityLoad and SelfWeight were deleted in review step 2a):
# a frame element's weight per length -(ρA)g, with `dg` a seed on g; a shell set's weight
# per area (ρt)g, each set one thickness and density.
_gw(el, dg = 9.81) = [0.0, 0.0, -((el.section.ρ * el.section.A) * dg)]
_sw(shells, g = 9.80665) = AreaLoad(shells, ustrip(u"Pa", (_shell_m(shells[1]) * g) * u"Pa");
                                    direction = (0.0, 0.0, -1.0), id = :selfweight)
Nft(x, y, z, f = :free) = Node(ustrip.(u"m", [x * u"ft", y * u"ft", z * u"ft"]), f)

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
        push!(loads, LineLoad(el, ustrip.(u"N/m", [100.0 * k, -50.0, -1e3]u"N/m")))
        push!(loads, LineLoad(el, ustrip.(u"N/m", _gw(el) * u"N/m")))
        push!(loads, PointLoad(el, 0.3, ustrip.(u"N", [10.0, 20.0 * k, -500.0]u"N")))
        push!(loads, TributaryLoad(el, [0.0, 0.4, 1.0], ustrip.(u"m", [0.5, 1.5, 0.7]u"m"), ustrip(u"Pa", 2.4e3u"Pa"), (0.1, 0.0, -1.0)))
    end
    push!(loads, LineLoad(eF, ustrip.(u"N/m", [0.0, 100.0, -200.0]u"lbf/ft")))
    push!(loads, PointLoad(eF, 0.6, ustrip.(u"N", [1000.0, 0.0, -2000.0]u"lbf")))
    push!(loads, NodeForce(nodes[3], ustrip.(u"N", [1.0, 2.0, 3.0]u"kN")))
    push!(loads, NodeMoment(nodes[4], ustrip.(u"N*m", [1.0, -2.0, 0.5]u"kN*m")))
    push!(loads, NodeForce(nF2, ustrip.(u"N", [500.0, -200.0, 1000.0]u"lbf")))
    push!(loads, NodeMoment(nF1, ustrip.(u"N*m", [0.0, 3000.0, -1000.0]u"lbf*ft")))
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
        push!(loads, LineLoad(b, ustrip.(u"N/m", [0.0, 0.0, -12.0]u"kN/m")))
        push!(loads, LineLoad(b, ustrip.(u"N/m", _gw(b) * u"N/m")))
    end
    for j in 2:3
        push!(loads, NodeForce(grid[1, j], ustrip.(u"N", [8.0 * j, 2.0, 0.0]u"kN")))
        push!(loads, NodeForce(grid[3, j], ustrip.(u"N", [0.0, -3.0 * j, -40.0]u"kN")))
    end
    push!(loads, NodeMoment(grid[2, 3], ustrip.(u"N*m", [0.0, 1.0, 0.5]u"kN*m")))
    return Model(nodes, els, loads), grid
end
TrussSectionLike() = _section(; A = 0.002, E = 200e9, G = 80e9, Iz = 1e-7, Iy = 1e-7, J = 1e-8, ρ = 7850.0)

"""Portal on grounded springs: every Spring constructor, with and without rotations."""
function springs_model()
    m, grid = portal_model(base_fix = (:pinned, :pinned, :pinned, :pinned))
    sp = [_spring(grid[1, 1]; kx = 5e7, ky = 5e7, kz = 5e7),
          _spring(grid[2, 1]; kx = 4e7, ky = 6e7, kz = 8e7),
          _spring(grid[3, 1]; kx = 3e7, ky = 3.5e7, kz = 9e7, krz = 2e6),
          _spring(grid[4, 1]; kx = ustrip(u"N/m", 2e5u"kN/m"), ky = ustrip(u"N/m", 2e5u"kN/m"), kz = ustrip(u"N/m", 7e5u"kN/m"), krx = ustrip(u"N*m/rad", 1e3u"kN*m/rad"), kry = ustrip(u"N*m/rad", 2e3u"kN*m/rad"), krz = ustrip(u"N*m/rad", 3e3u"kN*m/rad")),
          _spring(grid[2, 3]; ky = ustrip(u"N/m", 1.5e6u"lbf/ft"))]
    # Pinned bases still allow rotation; release the translations held by springs 1 and 3.
    grid[1, 1].dof = [true, true, true, true, true, true]
    grid[3, 1].dof = [true, true, true, true, true, true]
    grid[4, 1].dof = [true, true, true, true, true, true]
    return m, sp
end

"""Shell plate (ShellTri3 bending): pinned/fixed edges, distorted grid, two thicknesses,
AreaLoad (pressure and vector, one a self weight), NodeForce, NodeMoment."""
function shell_model()
    nx, ny = 4, 3
    g = [N(x + 0.08 * y^2, y + 0.05 * x, 0.02 * x * y,
           x == 0.0 ? :fixed : (y == 0.0 || x == nx ? :pinned : :free))
         for x in 0.0:1.0:nx, y in 0.0:1.0:ny]
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, _shell((a, b, c), 0.2, 30e9, 0.2; ρ = 2400.0))
        push!(shells, _shell((a, c, d), 0.18, 28e9, 0.22; ρ = 2400.0, drilling_scale = 0.5, κ = 0.8))
    end
    loads = Asap.AbstractLoad[AreaLoad(shells[1:12], ustrip(u"Pa", 5e3u"Pa")), _sw(shells[1:2:end]),
                              AreaLoad(shells[13:end], ustrip.(u"Pa", [0.3, -0.2, -4.0]u"kPa")),
                              NodeForce(g[3, 3], ustrip.(u"N", [1.0, 0.0, -10.0]u"kN")),
                              NodeMoment(g[4, 2], ustrip.(u"N*m", [0.5, -0.3, 0.1]u"kN*m"))]
    return Model(vec(g), shells, loads), g
end

"""Membrane-only ShellTri3 panel: out-of-plane and rotational DOFs fixed, in-plane loads."""
function membrane_model()
    nx, ny = 3, 2
    g = [Node(ustrip.(u"m", [x * 1.5u"m", y * 1.2u"m" + 0.1x * u"m", 0.0u"m"]),
              x == 0 ? [false, false, false, false, false, false] : [true, true, false, false, false, false])
         for x in 0:nx, y in 0:ny]
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, _shell((a, b, c), 0.25, 30e9, 0.2; membrane_only = true, ρ = 0.0))
        push!(shells, _shell((a, c, d), 0.25, 30e9, 0.2; membrane_only = true, ρ = 0.0))
    end
    loads = Asap.AbstractLoad[NodeForce(g[nx + 1, j], ustrip.(u"N", [50.0, -20.0 * j, 0.0]u"kN")) for j in 1:(ny + 1)]
    return Model(vec(g), shells, loads)
end

"""A-4 mixed model: slab on four columns, shells + frames, AreaLoad (one a self weight), LineLoad."""
function mixed_model()
    g = [N(x, y + 0.1x, 3.0 + 0.05y) for x in 0.0:2.0:4.0, y in 0.0:1.5:3.0]
    bases = [N(x, y, 0.0, :fixed) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
    cols = [Element(bases[1], g[1, 1], SECT), Element(bases[2], g[3, 1], SECT),
            Element(bases[3], g[3, 3], SECT), Element(bases[4], g[1, 3], SECT)]
    bms = [Element(g[1, 1], g[2, 1], SEC), Element(g[2, 1], g[3, 1], SEC; release = :fixedfree)]
    shells = ShellTri3[]
    for i in 1:2, j in 1:2
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, _shell((a, b, c), 0.2, 30e9, 0.2; ρ = 2400.0))
        push!(shells, _shell((a, c, d), 0.18, 30e9, 0.2; ρ = 2400.0, drilling_scale = 0.5))
    end
    loads = Asap.AbstractLoad[AreaLoad(shells, ustrip(u"Pa", 5e3u"Pa")), _sw(shells[1:2:end]),
                              LineLoad(bms[1], ustrip.(u"N/m", [0.0, 0.0, -2e3]u"N/m")),
                              LineLoad(bms[2], ustrip.(u"N/m", _gw(bms[2]) * u"N/m")),
                              PointLoad(bms[1], 0.4, ustrip.(u"N", [0.0, 1e3, -3e3]u"N")),
                              TributaryLoad(bms[2], [0.0, 0.5, 1.0], ustrip.(u"m", [0.3, 0.9, 0.3]u"m"), ustrip(u"Pa", 3e3u"Pa"), (0.0, 0.0, -1.0)),
                              NodeForce(g[2, 2], ustrip.(u"N", [2e3, 0.0, -1e4]u"N")),
                              NodeMoment(g[3, 2], ustrip.(u"N*m", [0.0, 500.0, 0.0]u"N*m"))]
    return Model([vec(g); bases], [cols; bms], shells, loads), (g, bases, cols, bms, shells, loads)
end

"""A-4 composite: an unsymmetric laminate (CompositeShellTri3 on the old API, a ply-stack
ShellSection on ShellTri3 on the new; angles 0°, 90°, 45°)."""
function composite_model()
    g = [N(x, y, 0.02x * y, x == 0.0 ? :fixed : :free) for x in 0.0:1.0:2.0, y in 0.0:1.0:2.0]
    if _SECTION_API
        ply(t, θ) = (; t, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ = deg2rad(θ), ρ = 1600.0)
        plies = [ply(0.002, 0.0), ply(0.002, 90.0), ply(0.001, 45.0)]
        # From A-750/A-753 ShellSection(plies) refuses the 45° ply (its layered shear is for
        # 0/90 plies). The leaf keeps its section: the laminate sums with the pre-A-750
        # parabolic As (as the 0.8.0 constructor, operation for operation), through the
        # direct constructor. Before, the ply-stack constructor computes the same.
        lam = if isdefined(Asap, :_ply_sums)
            s = Asap._ply_sums(plies, 0.0)
            As = zero(Asap.SMatrix{2, 2, Float64, 4}); zm = -s.t / 2
            for p in s.plies
                mb, mt = zm, zm + p.t
                As += (5.0 / 4.0) .* Asap._ply_Qts_bar(p) .* ((mt - mb) - (4.0 / 3.0) * (mt^3 - mb^3) / s.t^2)
                zm = mt
            end
            ShellSection(; A = s.A, B = s.B, D = s.D, As = (As + transpose(As)) / 2, m = s.m, S = s.S, I = s.I, t = s.t)
        else
            ShellSection(plies)
        end
        # ply angles from global X (material_axis, 16 Dec 2026); before it, from each
        # element's edge 1→2
        el = hasfield(ShellTri3, :material_axis) ?
             (nodes) -> ShellTri3(nodes, lam; material_axis = (1.0, 0.0, 0.0)) :
             (nodes) -> ShellTri3(nodes, lam)
    else
        ply_0 = Asap.Ply("p0", 140e9, 10e9, 5e9, 0.3, 0.002, 0.0; ρ = 1600.0)
        ply_90 = Asap.Ply("p90", 140e9, 10e9, 5e9, 0.3, 0.002, 90.0; ρ = 1600.0)
        ply_45 = Asap.Ply("p45", 140e9, 10e9, 5e9, 0.3, 0.001, 45.0; ρ = 1600.0)
        lam = Asap.Laminate("asym", [ply_0, ply_90, ply_45])
        el = (nodes) -> Asap.CompositeShellTri3(nodes, lam)
    end
    shells = Any[]
    for i in 1:2, j in 1:2
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, el((a, b, c))); push!(shells, el((a, c, d)))
    end
    shells = [s for s in shells]   # concrete element type
    loads = Asap.AbstractLoad[AreaLoad(shells, ustrip(u"Pa", 1e3u"Pa")), NodeForce(g[3, 3], ustrip.(u"N", [0.0, 100.0, -200.0]u"N"))]
    return Model(vec(g), shells, loads), lam
end

"""Mesh record: node positions and fixities, element areas and thicknesses."""
function rec_mesh!(d, k, shells)
    s = sub!(d, k)
    nodes = get_nodes(shells)
    s["positions"] = _f([n.position for n in nodes])
    s["dof"] = Bool[x for n in nodes for x in n.dof]
    s["area"] = _f([e.area for e in shells])
    s["thickness"] = _f([_shell_t(e) for e in shells])
    s["A11"] = _f([_shell_A11(e) for e in shells])
    return s
end

# =============================================================================
# Analysis blocks
# =============================================================================

const MASS_TYPES = (("consistent", MASS_CONSISTENT), ("consistent_no_rot", MASS_CONSISTENT_NO_ROTATION),
                    ("lumped", MASS_LUMPED))
# MASS_CONSISTENT_NO_ROTATION (Euler–Bernoulli) is for frames; shells throw (A-21).
const SHELL_MASS_TYPES = (("consistent", MASS_CONSISTENT), ("lumped", MASS_LUMPED))

"""Mass matrix and modal result for every mass type in `types`."""
function rec_modal_types!(d, m, n; types = MASS_TYPES)
    for (name, t) in types
        md = sub!(sub!(d, "modal"), name)
        md["M"] = _mat(assemble_mass_matrix(m; type = t))
        rec_modal!(md, modal_analysis(m; n_modes = n, mass_type = t), m)
    end
    return d
end

function snap_frame!(R)
    d = sub!(R, "frame")
    m = frame_model()
    _snap_state!(m)
    rec_model!(sub!(d, "static"), m)
    # per-element internal forces and displacements
    ef = sub!(d, "element_results")
    eloads = get_elemental_loads(m)
    for (i, el) in enumerate(m.frame_elements)
        e = sub!(ef, string(i))
        harvest!(e, "internal", ElementInternalForces(el, m; resolution = 11))
        harvest!(e, "disp", ElementDisplacements(el, m; resolution = 11))
        harvest!(e, "force_disp", _EFD_MODEL ?
            ElementForceAndDisplacement(el, m, eloads[el.elementID]; resolution = 9) :
            ElementForceAndDisplacement(el, eloads[el.elementID]; resolution = 9))
    end
    harvest!(d, "internal_forces_model", ElementInternalForces(m, 0.5))
    harvest!(d, "displacements_model", displacements(m, 0.5))
    md = element_max_deflections(m, m.u, m.loads; resolution = 15)
    ks = sort!(collect(keys(md)))
    d["max_deflections"] = Dict{String, Any}("ids" => ks, "vals" => Float64[md[k] for k in ks])
    # multi-case solves
    L = m.loads
    cases = [L[1:4:end], L[2:4:end], L[3:4:end], L[4:4:end], L[end-5:end]]
    d["solve_one_case"] = _f(_snap_solve(m, [cases[1]])[1])
    U = _snap_solve(m, cases)
    d["solve_cases"] = _f(U isa AbstractMatrix ? U : reduce(hcat, U))
    # cached-factor responses
    f = zeros(m.nDOFs); f[_fld(m, :freeDOFs)[1:3:end]] .= 1.0e3
    fs = factor_stiffness(m)
    d["linear_response"] = _f(linear_response(m, fs, f))
    n = m.nodes[3]
    harvest!(d, "drift_dof", drift_participation(m, fs, m.u, _snap_unit(m, n.globalID[1])))
    vp = _snap_unit(m, m.nodes[6].globalID[2]); vp[m.nodes[1].globalID[2]] -= 1.0
    harvest!(d, "drift_pair", drift_participation(m, fs, m.u, vp))
    harvest!(d, "drift_node", drift_participation(m, fs, m.u, _snap_unit(m, m.nodes[8].globalID[3])))
    V = zeros(m.nDOFs, 3); V[_fld(m, :freeDOFs)[2], 1] = 1; V[_fld(m, :freeDOFs)[7], 2] = 1; V[_fld(m, :freeDOFs)[11], 3] = -1
    harvest!(d, "drift_batched", drift_participation(m, fs, m.u, V))
    rec_modal_types!(d, m, 6)
    return d
end

function snap_portal!(R)
    d = sub!(R, "portal")
    m, _ = portal_model()
    _snap_state!(m)
    rec_model!(sub!(d, "static"), m)
    d["Kg"] = _mat(assemble_geometric_stiffness(m))
    el = m.frame_elements[1]
    d["geometric_stiffness_el"] = _f(geometric_stiffness(el))
    d["geometric_stiffness_el_P"] = _f(geometric_stiffness(el, -1.5e5))
    # Bernoulli–Euler (Φ = 0): A-95 made Φ an argument; the base tree has the 2-argument form.
    # 0062 made it the exact ΔK(N), which reads EI (here the portal element's, both planes).
    lgs_EI = (el.section.E * el.section.Iz, el.section.E * el.section.Iy)
    d["local_geometric_stiffness"] = _f(
        hasmethod(local_geometric_stiffness, Tuple{Type{Asap.FixedFixed}, Float64, Float64, Tuple{Float64, Float64}, Tuple{Float64, Float64}}) ?
            local_geometric_stiffness(Asap.FixedFixed, 3.5, -2.0e5, lgs_EI, (0.0, 0.0)) :
        hasmethod(local_geometric_stiffness, Tuple{Float64, Float64, Tuple{Float64, Float64}}) ?
            local_geometric_stiffness(3.5, -2.0e5, (0.0, 0.0)) :
            local_geometric_stiffness(3.5, -2.0e5))
    rec_modal_types!(d, m, 8)
    for (name, t) in MASS_TYPES
        md = sub!(sub!(d, "modal"), name)
        md["local_mass_el1"] = _f(local_mass(el; type = t))
        md["global_mass_el1"] = _f(global_mass(el; type = t))
        # through the record's n (8, above): compare.jl's BOUND check is bitwise, and the
        # sparse solve (0066) differs at round-off with n; the dense one did not
        md["frequencies_api"] = _f(natural_frequencies(m; n_modes = 8, mass_type = t)[1:4])
    end
    md = sub!(d, "mode_shapes_api")
    md["consistent"] = _signfix(modal_analysis(m; n_modes = 8).mode_shapes[:, 1:3])   # the record's n
    # every node's rotations restrained
    mr, gr = portal_model()
    for n in mr.nodes
        n.dof = [n.dof[1], n.dof[2], n.dof[3], false, false, false]
    end
    _snap_state!(mr)
    rec_model!(sub!(sub!(d, "norot"), "static"), mr; elements = false)
    rec_modal_types!(sub!(d, "norot"), mr, 6)
    rec_modal!(sub!(d, "modal_bang"), modal_analysis(m; n_modes = 5), m)
    rec_modal!(sub!(d, "modal_nonmut"), modal_analysis(m; n_modes = 5, mass_type = MASS_LUMPED), m)
    b = solve_buckling!(m; n = 6)
    rec_buckling!(sub!(d, "buckling"), b, m)
    d["critical_load_factor"] = _f(critical_load_factor(m))
    d["is_stable"] = is_stable(m)
    rec_model!(sub!(d, "after_buckling"), m; elements = false)
    # P-Δ on fresh models (it mutates u, forces and reactions)
    mp, _ = portal_model()
    r = solve_pdelta!(mp; max_iter = 20, tol = 1e-10)
    harvest!(d, "pdelta_result", _pdelta_rec(r))
    rec_model!(sub!(d, "pdelta"), mp)
    return d
end

function snap_springs!(R)
    d = sub!(R, "springs")
    m, sp = springs_model()
    process!(m)
    add_springs!(m, sp[1:3])
    add_springs!(m, sp[4])
    add_springs!(m, sp[5:5])
    _snap_state!(m)
    rec_model!(sub!(d, "static"), m)
    for (i, s) in enumerate(sp)
        d["spring_stiffness_$i"] = _f(spring_stiffness(s))
        d["translational_$i"] = _f(translational_stiffness(s))
        d["rotational_$i"] = _f(rotational_stiffness(s))
    end
    rec_modal!(sub!(d, "modal"), modal_analysis(m; n_modes = 6, mass_type = MASS_LUMPED), m)
    rec_buckling!(sub!(d, "buckling"), solve_buckling!(m; n = 4), m)
    return d
end

function snap_shell!(R)
    d = sub!(R, "shell")
    m, g = shell_model()
    _snap_state!(m)
    rec_model!(sub!(d, "static"), m)
    harvest!(d, "internal_forces", ShellInternalForces(m))
    harvest!(d, "area_load_nodal_forces", nodal_forces(m.loads[1]))
    harvest!(d, "area_load_vec_nodal_forces", nodal_forces(m.loads[3]))
    el = m.shell_elements[5]
    d["stress_el5"] = _f(stress(el, m.u))
    d["bending_moments_el5_u"] = _f(bending_moments(el, m.u))
    rec_modal_types!(d, m, 6; types = SHELL_MASS_TYPES)
    for (name, t) in SHELL_MASS_TYPES
        md = sub!(sub!(d, "modal"), name)
        md["local_mass_el1"] = _f(local_mass(m.shell_elements[1]; type = t))
        md["global_mass_el1"] = _f(global_mass(m.shell_elements[1]; type = t))
    end
    # shell buckling: in-plane compressed plate, stress-based and prescribed-membrane
    mb = plate_buckling_model()
    rec_buckling!(sub!(d, "buckling_stress"), solve_buckling!(mb; n = 4), mb)
    rec_model!(sub!(d, "buckling_static"), mb; elements = false)
    d["Kg_stress"] = _mat(assemble_geometric_stiffness(mb))
    rec_buckling!(sub!(d, "buckling_uniform"), solve_buckling!(mb, [-1.0e5, -2.0e4, 0.0]; n = 4), mb; σ = [-1.0e5, -2.0e4, 0.0])
    d["Kg_uniform"] = _mat(assemble_geometric_stiffness(mb, [-1.0e5, -2.0e4, 0.0]))
    d["local_Kg_el1"] = _f(local_geometric_stiffness(mb.shell_elements[1], [-1.0e5, -2.0e4, 3.0e3]))
    d["Kg_el1_model"] = _f(geometric_stiffness(mb.shell_elements[1], mb))
    # membrane only
    mm = membrane_model()
    _snap_state!(mm)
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
    g[1, n + 1].dof = [false, true, false, true, true, true]
    shells = ShellTri3[]
    for i in 1:n, j in 1:n
        p, q, r, s = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, _shell((p, q, r), 0.01, 70e9, 0.3; ρ = 0.0))
        push!(shells, _shell((p, r, s), 0.01, 70e9, 0.3; ρ = 0.0))
    end
    P = 1.0e4
    loads = Asap.AbstractLoad[NodeForce(g[n + 1, j], ustrip.(u"N", [-(j == 1 || j == n + 1 ? P / 2 : P), 0.0, 0.0]u"N")) for j in 1:(n + 1)]
    return Model(vec(g), shells, loads)
end

function snap_composite!(R)
    d = sub!(R, "composite")
    m, lam = composite_model()
    _snap_state!(m)
    rec_model!(sub!(d, "static"), m)
    if _SECTION_API
        harvest!(d, "laminate_stiffnesses", (Matrix(lam.A), Matrix(lam.B), Matrix(lam.D)))
        harvest!(d, "laminate_shear", Matrix(lam.As))
        harvest!(d, "laminate_inertias", (lam.m, lam.I))
        d["thickness"] = _f(lam.t)
    else
        harvest!(d, "laminate_stiffnesses", laminate_stiffnesses(lam))
        harvest!(d, "laminate_shear", laminate_transverse_shear_stiffness(lam))
        harvest!(d, "laminate_inertias", laminate_inertias(lam))
        d["thickness"] = _f(thickness(lam))
    end
    # ShellInternalForces is not snapshotted here: on the old API it read
    # laminate.A/B/D/h/E_eq/ν_eq, which Laminate does not have (FieldError). Ply stresses
    # (`ply_stresses`) were removed with CompositeShellTri3 (16 Dec 2026).
    el = m.shell_elements[2]
    d["membrane_forces_el2"] = _f(membrane_forces(el, m.u))
    d["bending_moments_el2"] = _f(bending_moments(el, m.u))
    rec_modal_types!(d, m, 4; types = SHELL_MASS_TYPES)
    for (name, t) in SHELL_MASS_TYPES
        d["local_mass_el1_$name"] = _f(local_mass(m.shell_elements[1]; type = t))
    end
    # geometric_stiffness(::CompositeShellTri3, model) went through the same broken
    # ShellInternalForces on the old API; the prescribed-membrane kernel is snapshotted.
    d["local_Kg_el1"] = _f(local_geometric_stiffness(m.shell_elements[1], [-2.0e4, 1.0e4, 5.0e3]))
    return d
end

function snap_mixed!(R)
    d = sub!(R, "mixed")
    m, _ = mixed_model()
    _snap_state!(m)
    rec_model!(sub!(d, "static"), m)
    harvest!(d, "shell_forces", ShellInternalForces(m))
    harvest!(d, "frame_forces", ElementInternalForces(m, 0.25))
    harvest!(d, "frame_disps", displacements(m, 0.25))
    rec_modal_types!(d, m, 6; types = SHELL_MASS_TYPES)
    d["Kg"] = _mat(assemble_geometric_stiffness(m))
    rec_buckling!(sub!(d, "buckling"), solve_buckling!(m; n = 4), m)
    mp, _ = mixed_model()
    harvest!(d, "pdelta_result", _pdelta_rec(solve_pdelta!(mp; max_iter = 15, tol = 1e-10)))
    rec_model!(sub!(d, "pdelta"), mp)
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
    m2.loads = Asap.AbstractLoad[m2.loads; NodeForce(masters[1], ustrip.(u"N", [20.0, 5.0, 0.0]u"kN"));
                                 NodeMoment(masters[2], ustrip.(u"N*m", [0.0, 0.0, 15.0]u"kN*m"))]
    # The model owns its links from Asap 0.8 (proposal 0061); a base before that took them
    # as an argument, through the writer that D14 deleted, so it is no longer supported.
    owns = hasfield(Model, :links)
    owns || error("snapshot: a base before Asap 0.8 (links held by the model) is not supported")
    append!(m2.links, links)
    _snap_state!(m2)
    rec_model!(sub!(d, "static"), m2)
    d["T"] = _f(rigid_link_transformation(masters[1], grid[3, 2]))
    cases = [m2.loads[1:2:end], m2.loads[2:2:end]]
    U = _snap_solve(m2, cases)
    d["solve_cases_links"] = _f(U isa AbstractMatrix ? U : reduce(hcat, U))
    Kg = spzeros(m2.nDOFs, m2.nDOFs)          # storey P-Δ terms on the masters only
    for (k, h) in ((1, 3.5), (2, 3.3)), c in 1:2
        gd = masters[k].globalID[c]
        Kg[gd, gd] = -(k == 1 ? 6.0e5 : 3.0e5) / h
    end
    Ug = _snap_solve(m2, cases; geometric_stiffness = Kg)
    d["solve_cases_links_Kg"] = _f(Ug isa AbstractMatrix ? Ug : reduce(hcat, Ug))
    mdofs = vcat([masters[k].globalID for k in 1:2]...)
    cond = owns ? build_condensation(m2, mdofs) : build_condensation(m2, links, mdofs)
    Uc = solve_condensed(cond, m2, cases)
    d["solve_condensed"] = _f(Uc isa AbstractMatrix ? Uc : reduce(hcat, Uc))
    Ucg = solve_condensed(cond, m2, cases; geometric_stiffness = Kg)
    d["solve_condensed_Kg"] = _f(Ucg isa AbstractMatrix ? Ucg : reduce(hcat, Ucg))
    f2 = factor_stiffness(m2)
    harvest!(d, "drift_links", drift_participation(m2, f2, m2.u, _snap_unit(m2, masters[2].globalID[1])))
    f = zeros(m2.nDOFs); f[masters[2].globalID[2]] = 1.0e3
    d["linear_response_links"] = _f(linear_response(m2, f2, f))
    # Modal and buckling through the links (proposal 0061 piece 5); a base before it refused
    # a linked model, so these keys exist only from piece 5 (named in its commit).
    if _linked(m2)
        rec_modal!(sub!(d, "modal_links"), modal_analysis(m2; n_modes = 4), m2)
        rec_buckling!(sub!(d, "buckling_links"), solve_buckling!(m2; n = 3), m2)
    end
    return d
end

# ParameterSeed: plain SI numbers after A-7 step 3 (seeds take SI only); a base ref from
# before it takes quantities, so there each plain SI number gets its SI unit attached
# (exact: the base strips it back to the same number).
const _SEED_FRAME_U = (E = u"Pa", G = u"Pa", A = u"m^2", Ix = u"m^4", Iy = u"m^4", J = u"m^4", Ay = u"m^2", Az = u"m^2")
const _SEED_SHELL_U = (thickness = u"m", E = u"Pa")
_seed_load_u(l) = l isa NodeForce || l isa PointLoad ? u"N" : l isa NodeMoment ? u"N*m" :
    l isa LineLoad ? u"N/m" : u"Pa"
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
        return ParameterSeed(; nodes = nodes, frames = [p.first => _frame_keys(p.second) for p in frames], shells = [p.first => _shell_seed(p.first, p.second) for p in shells],
                             loads = loads, factor = factor)
    return ParameterSeed(; nodes = [p.first => _seed_q(p.second, u"m") for p in nodes],
                         frames = [p.first => _seed_nt(_frame_keys(p.second), _SEED_FRAME_U) for p in frames],
                         shells = [p.first => _seed_nt(p.second, _SEED_SHELL_U) for p in shells],
                         loads = [p.first => _seed_q(p.second, _seed_load_u(p.first)) for p in loads],
                         factor = factor)
end

"""Shell meshing: Shell from corners (graded, interior node, hole); then solve one meshed plate."""
function snap_meshing!(R)
    d = sub!(R, "meshing")
    sec = _SECTION_API ? ShellSection(; t = 0.15, E = 30e9, ν = 0.2, ρ = 2400.0) :
          ShellSection(0.15u"m", 30u"GPa", 0.2; ρ = 2400u"kg/m^3", name = :c150)
    rec_mesh(k, shells) = rec_mesh!(d, k, shells)
    corners() = (N(0.0, 0.0, 0.0, :fixed), N(6.0, 0.0, 0.0, :fixed), N(6.0, 4.0, 0.0, :fixed), N(0.0, 4.0, 0.0, :fixed))
    rec_mesh("corners_n4", Shell(corners(), 4, sec; edge_support_type = :pinned))
    rec_mesh("graded", Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.0))
    inode = N(2.2, 1.7, 0.0, :pinned)
    rec_mesh("interior_node", Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.2, interior_nodes = [inode],
                                    refinement_edge_length = 0.4, refinement_radius = 1.0))
    rec_mesh("hole", Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.0,
                           holes = [[(2.0, 1.5), (3.5, 1.5), (3.5, 2.6), (2.0, 2.6)]]))
    # solve a meshed plate
    shells = Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 1.0)
    nodes = get_nodes(shells)
    m = Model(nodes, shells, Asap.AbstractLoad[AreaLoad(shells, ustrip(u"Pa", 3e3u"Pa")), _sw(shells)])
    _snap_state!(m)
    rec_model!(sub!(d, "graded_static"), m; elements = false)
    return d
end

"""The floor `condense_floor` takes: the elements while the element form exists, its model
since 0061 merge C deleted it (A-768; a base between pieces 6 and 6b has both forms but
`scaled_floor_stiffness` on elements only)."""
_floor_of(els) = hasmethod(condense_floor, Tuple{Vector{ShellTri3}, Vector{Node}}) ? els :
    Model(unique(n for e in els for n in e.nodes), els, AbstractLoad[])

"""Floor condensation: factors, cache, scaled stiffness, load condensation and recovery,
membrane-only floor, and condense_floor_tangent."""
function snap_floor!(R)
    d = sub!(R, "floor")
    Nf(x, y) = Node(ustrip.(u"m", [x * u"m", y * u"m", 3.0u"m"]), :free)
    g = [Nf(x + 0.13 * y^2, y + 0.07x) for x in 0.0:1.0:4.0, y in 0.0:1.0:3.0]
    els = ShellTri3[]
    for i in 1:4, j in 1:3
        a, b, c, e = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(els, _shell((a, b, c), 0.2, 30e9, 0.2; ρ = 0.0))
        push!(els, _shell((a, c, e), 0.15, 25e9, 0.25; ρ = 0.0))
    end
    retained = [g[1, 1], g[5, 1], g[5, 4], g[1, 4], g[3, 2]]
    fm = _floor_of(els)
    fc = condense_floor(fm, retained)
    fc2 = condense_floor(fm, retained; factor = 0.35)
    cache = FloorCondensationCache()
    # the cache keyword is internal since 0067 P3 (`_condense_floor(model, …)`)
    cached(c) = hasmethod(Asap._condense_floor, Tuple{Model, Vector{Asap.Node}}) ?
        Asap._condense_floor(fm, retained; factor = 0.35, cache = c, planar_rtol = Asap.FLOOR_PLANAR_RTOL,
                             pivot_rtol = Asap.PIVOT_RTOL) :
        condense_floor(fm, retained; factor = 0.35, cache = c)
    fc3 = cached(cache)
    fc4 = cached(cache)
    for (k, x) in (("f1", fc), ("f035", fc2), ("cache_miss", fc3), ("cache_hit", fc4))
        s = sub!(d, k)
        s["S"] = _f(x.S); s["e1"] = _f(x.e1); s["e2"] = _f(x.e2); s["normal"] = _f(x.normal)
        s["factor"] = _f(x.factor); s["dofs"] = _f(x.dofs); s["K_ib"] = _sp(_fld(x, :K_ib))
        s["bdofs"] = copy(_fld(x, :bdofs)); s["idofs"] = copy(_fld(x, :idofs))
    end
    sf = scaled_floor_stiffness(fc, 0.5)
    d["scaled_fc"] = _f(sf isa AbstractMatrix ? sf : sf.S)
    se = scaled_floor_stiffness(condense_floor(fm, retained), 0.5)   # the (model, retained, α) form is deleted (0067 D-1); same numbers
    d["scaled_els"] = _f(se isa AbstractMatrix ? se : se.S)
    d["floor_dof_index"] = Int[floor_dof_index(fc, retained[2], 1), floor_dof_index(fc, retained[5], 2)]
    nall = 2 * length(fc.nodes)
    f = [sin(0.7k) * 1e3 for k in 1:nall]
    fb = condense_floor_load(fc, f)
    d["condensed_load"] = _f(fb)
    ub = [cos(0.3k) * 1e-4 for k in 1:length(fb)]
    d["recovered"] = _f(recover_floor_displacements(fc, ub; loads = f))
    d["recovered_nof"] = _f(recover_floor_displacements(fc, ub))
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
    # membrane-only floor (coupled vs decoupled path); last: its model takes the nodes
    ms = ShellTri3[_membrane_copy(e) for e in els]
    d["membrane_only_S"] = _f(condense_floor(_floor_of(ms), retained; factor = 0.8).S)
    return d
end

"""Implicit-differentiation tangents and adjoints: frame Model (all frame load types),
mixed Model (shell + frame seeds), shell-only Model."""
function snap_sensitivity!(R)
    d = sub!(R, "sensitivity")
    # (1) frame model: section seeds (all 8 keys), node seeds, every frame load type
    m = frame_model()
    _snap_state!(m)
    els = m.frame_elements
    L = m.loads
    seeds = ParameterSeed[   # plain SI numbers; US values name their unit
        _seed(frames = [els[1] => (; E = 1.0, G = 0.5, A = 1.0, Iz = 1.0,
                                          Iy = 0.3, J = 2.0, Ay = 0.1, Az = 0.2)]),
        _seed(frames = [els[k] => (; A = 1.0) for k in (2, 4, 7, 12, 14)]),
        _seed(frames = [els[k] => (; Iz = 1.0, Iy = 1.0) for k in (3, 5, 16)]),
        _seed(nodes = [m.nodes[3] => (1.0, 0.0, 0.0),
                               m.nodes[9] => (0.0, 0.2, -0.4)]),
        _seed(nodes = [m.nodes[12] => (0.1, 0.1, 1.0)]),
        _seed(loads = [L[1] => [1.0, 0.0, 0.0], L[5] => [0.0, 1.0, 1.0]]),
        _seed(loads = [L[2] => _gw(L[2].element, 1.0), L[6] => _gw(L[6].element, 0.5)]),
        _seed(loads = [L[3] => [0.0, 0.0, 1.0], L[7] => [1.0, 0.0, 0.0]]),
        _seed(loads = [L[4] => 1.0, L[8] => 2.0]),
        _seed(loads = [L[end - 3] => [1.0, 0.0, 0.0], L[end - 2] => [0.0, 1.0, 0.0]]),
        # non-SI seeds: every frame key in US units, node moves in inches, US load magnitudes
        _seed(frames = [els[1] => (; E = ustrip(u"Pa", 1.0u"psi"), G = ustrip(u"Pa", 0.5u"psi"), A = ustrip(u"m^2", 1.0u"inch^2"), Iz = ustrip(u"m^4", 1.0u"inch^4"),
                                          Iy = ustrip(u"m^4", 2.0u"inch^4"), J = ustrip(u"m^4", 0.5u"inch^4"), Ay = ustrip(u"m^2", 1.0u"inch^2"), Az = ustrip(u"m^2", 1.0u"ft^2"))]),
        _seed(nodes = [m.nodes[3] => (ustrip(u"m", 1.0u"inch"), ustrip(u"m", 0.0u"inch"), ustrip(u"m", 2.0u"inch")), m.nodes[11] => (ustrip(u"m", 0.0u"ft"), ustrip(u"m", 1.0u"ft"), ustrip(u"m", 0.0u"ft"))]),
        _seed(loads = [L[1] => ustrip.(u"N/m", [0.0, 1.0, 0.0]u"lbf/ft"), L[2] => _gw(L[2].element, ustrip(u"m/s^2", 1.0u"ft/s^2")), L[3] => ustrip.(u"N", [1.0, 0.0, 0.0]u"lbf"),
                               L[4] => ustrip(u"Pa", 1.0u"lbf/ft^2"), L[end - 2] => ustrip.(u"N*m", [0.0, 0.0, 1.0]u"lbf*ft")]),
    ]
    d["frame_tangent"] = _f(_tangent(m, seeds))
    dJ = [sin(0.37k) for k in 1:m.nDOFs]
    d["frame_adjoint"] = _f(_adjoint(m, dJ, seeds))
    # (2) mixed model: shell thickness/E, frame, node and load seeds
    mm, (g, bases, cols, bms, shells, loads) = mixed_model()
    _snap_state!(mm)
    seeds2 = ParameterSeed[   # plain SI numbers
        _seed(shells = [shells[4] => (; thickness = 1.0), shells[1] => (; E = 1.0)]),
        _seed(shells = [s => (; thickness = 1.0) for s in shells[1:2:end]]),
        _seed(shells = [shells[2] => (; thickness = 1.0, E = 3.0)]),
        _seed(frames = [cols[2] => (; Iy = 1.0, Az = 1.0), bms[1] => (; E = 1.0)]),
        _seed(nodes = [g[2, 2] => (0.0, 0.0, 1.0), g[3, 3] => (0.2, 0.0, 0.0)]),
        _seed(loads = [loads[1] => 1.0, loads[3] => [0.0, 0.0, 1.0],
                               loads[7] => [1.0, 1.0, 0.0], loads[8] => [0.0, 0.0, 1.0]]),
        _seed(loads = [loads[4] => _gw(bms[2], 1.0), loads[5] => [0.0, 0.0, 1.0], loads[6] => 1.0]),
    ]
    d["mixed_tangent"] = _f(_tangent(mm, seeds2))
    dJ2 = [cos(0.21k) for k in 1:mm.nDOFs]
    d["mixed_adjoint"] = _f(_adjoint(mm, dJ2, seeds2))
    # (3) shell model
    sm, sg = shell_model()
    _snap_state!(sm)
    seeds3 = ParameterSeed[   # plain SI numbers; US values name their unit
        _seed(shells = [sm.shell_elements[k] => (; thickness = 1.0, E = 1.0) for k in (2, 10, 18)]),
        _seed(shells = [sm.shell_elements[k] => (; thickness = 0.5) for k in 1:2:length(sm.shell_elements)]),
        _seed(nodes = [sg[3, 2] => (0.1, 0.2, 1.0)]),
        _seed(loads = [sm.loads[1] => 1.0, sm.loads[3] => 2.0,
                               sm.loads[4] => [0.0, 0.0, 1.0]]),
        _seed(shells = [sm.shell_elements[4] => (; thickness = ustrip(u"m", 1.0u"inch"), E = ustrip(u"Pa", 1.0u"psi"))],
                      loads = [sm.loads[1] => ustrip(u"Pa", 1.0u"lbf/ft^2"), sm.loads[5] => ustrip.(u"N*m", [1.0, 0.0, 0.0]u"lbf*ft")]),
        _seed(nodes = [sg[2, 3] => (ustrip(u"m", 1.0u"ft"), ustrip(u"m", 0.0u"ft"), ustrip(u"m", 1.0u"inch"))]),
    ]
    d["shell_tangent"] = _f(_tangent(sm, seeds3))
    d["shell_adjoint"] = _f(_adjoint(sm, [1.0 / k for k in 1:sm.nDOFs], seeds3))
    return d
end

"""TributaryLoad intensities."""
function snap_tributary!(R)
    d = sub!(R, "tributary")
    # load kernels with plain numbers
    fm = frame_model()
    tl = filter(l -> l isa TributaryLoad, fm.loads)
    d["intensities"] = _f(reduce(vcat, intensities.(tl)))
    return d
end

"""A-7 step-4 coverage: ShellPatch, degenerate-shell collapse and non-SI shell and load inputs (recorded as the base
computes them)."""
function snap_step4!(R)
    d = sub!(R, "step4")
    sec = _SECTION_API ? ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0) :
          ShellSection(0.2u"m", 30u"GPa", 0.2; ρ = 2400u"kg/m^3")
    stiff = _SECTION_API ? ShellSection(; t = 0.4, E = 30e9, ν = 0.2, ρ = 2400.0) :
            ShellSection(0.4u"m", 30u"GPa", 0.2; ρ = 2400u"kg/m^3", name = :stiff)
    corners() = (N(0.0, 0.0, 0.0, :fixed), N(6.0, 0.0, 0.0, :fixed), N(6.0, 4.0, 0.0, :fixed), N(0.0, 4.0, 0.0, :fixed))
    # --- ShellPatch: polygon vertices (given in m and in ft, read in m) and Quantity methods
    loop_m(xy, unit) = [(ustrip(u"m", x * unit), ustrip(u"m", y * unit)) for (x, y) in xy]
    ngon = loop_m([(1.0, 1.0), (2.0, 1.0), (2.2, 1.8), (1.0, 1.8)], u"m")
    ngon_ft = loop_m([(13.0, 4.0), (16.0, 4.0), (16.0, 7.0), (13.0, 7.0)], u"ft")
    patches = [ShellPatch(ngon, stiff; id = :ngon), ShellPatch(ngon_ft, stiff; id = :ngon_ft),
               ShellPatch(ustrip(u"m", 4.6u"m"), ustrip(u"m", 2.9u"m"), ustrip(u"m", 0.6u"m"), ustrip(u"m", 0.5u"m"), stiff; id = :q),
               ShellPatch(ustrip(u"m", 3.0u"ft"), ustrip(u"m", 10.0u"ft"), ustrip(u"m", 2.0u"ft"), ustrip(u"m", 2.0u"ft"), stiff; id = :q_ft)]
    for (i, p) in enumerate(patches)
        d["patch_$(i)_vertices"] = _f(p.vertices); d["patch_$(i)_center"] = _f(p.center)
    end
    ps = Shell(corners(), sec; edge_support_type = :pinned, target_edge_length = 0.8, interior_patches = patches[[1, 3]])
    rec_mesh!(d, "patched_mesh", ps)
    pm = Model(get_nodes(ps), ps, Asap.AbstractLoad[AreaLoad(ps, ustrip(u"Pa", 4e3u"Pa"))])
    _snap_state!(pm)
    rec_model!(sub!(d, "patched_static"), pm; elements = false)
    # --- collapse_degenerate_shells!
    p = N(0.0, 0.0, 0.0); q = N(1e-5, 0.0, 0.0); r = N(8.0, 0.0, 0.0); s_ = N(0.0, 2.0, 0.0); t = N(2.0, 2.0, 0.0)
    far3 = N(24.0, 0.0, 0.0); up = N(0.0, 1.0, 0.0); over = N(1.0, 1.0, 0.0)
    tri3(ns) = _shell(ns, 0.2, 30e9, 0.2; ρ = 0.0)
    shs = ShellTri3[tri3((p, q, r)), tri3((q, s_, t)), tri3((p, r, far3)), tri3((p, up, over)), tri3((r, t, s_))]
    along = collect(1:length(shs))
    collapse_degenerate_shells!(shs; alongside = along)
    d["collapse_kept"] = along
    d["collapse_area"] = _f([e.area for e in shs])
    d["collapse_nodes"] = _f([n.position for e in shs for n in e.nodes])
    # --- non-SI shell inputs and US load magnitudes
    g = [Nft(x, y, 0.0, x == 0.0 ? :fixed : :free) for x in 0.0:5.0:15.0, y in 0.0:5.0:10.0]
    shells = ShellTri3[]
    for i in 1:3, j in 1:2
        a, b_, c_, e = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        push!(shells, _shell((a, b_, c_), ustrip(u"m", 8.0u"inch"), ustrip(u"Pa", 4.0e6u"psi"), 0.2; ρ = 2400.0))
        push!(shells, _shell((a, c_, e), ustrip(u"m", 7.5u"inch"), ustrip(u"Pa", 3.6e6u"psi"), 0.2; ρ = 2400.0))
    end
    usl = Asap.AbstractLoad[AreaLoad(shells, ustrip(u"Pa", 100.0u"lbf/ft^2")), AreaLoad(shells[1:4], ustrip.(u"Pa", [0.0, 5.0, -50.0]u"lbf/ft^2")),
                            _sw(shells[1:2:end], ustrip(u"m/s^2", 32.174u"ft/s^2")), NodeForce(g[4, 3], ustrip.(u"N", [0.0, 0.0, -2000.0]u"lbf"))]
    um = Model(vec(g), shells, usl)
    _snap_state!(um)
    rec_model!(sub!(d, "us_shell_static"), um)
    ussec = _SECTION_API ?
        ShellSection(; t = ustrip(u"m", 8.0u"inch"), E = ustrip(u"Pa", 4.0e6u"psi"), ν = 0.2, ρ = ustrip(u"kg/m^3", 150.0u"lb/ft^3")) :
        ShellSection(8.0u"inch", 4.0e6u"psi", 0.2; ρ = 150.0u"lb/ft^3")
    usm = Shell((Nft(0.0, 0.0, 0.0, :fixed), Nft(20.0, 0.0, 0.0, :fixed), Nft(20.0, 12.0, 0.0, :fixed), Nft(0.0, 12.0, 0.0, :fixed)),
                ussec; edge_support_type = :pinned, target_edge_length = 1.5)
    rec_mesh!(d, "us_section_mesh", usm)
    # thickness, t·E/(1−ν²) and ρt: bitwise the new section's t, A[1,1] and m
    d["us_section"] = _f(_SECTION_API ? [ussec.t, ussec.A[1, 1], ussec.m] :
                         [ussec.thickness, ussec.thickness * (ussec.E / (1.0 - ussec.ν^2)), ussec.ρ * ussec.thickness])
    # TributaryLoad widths in ft, pressure in lbf/ft²
    n1 = Nft(0.0, 0.0, 0.0, :fixed); n2 = Nft(20.0, 0.0, 0.0, :pinned)
    el = Element(n1, n2, SECUS)
    tlu = TributaryLoad(el, [0.0, 0.3, 0.7, 1.0], ustrip.(u"m", [2.0, 6.0, 6.0, 2.0]u"ft"), ustrip(u"Pa", 80.0u"lbf/ft^2"), (0.0, 0.0, -1.0))
    tm = Model([n1, n2], [el], Asap.AbstractLoad[tlu])
    _snap_state!(tm)
    rec_model!(sub!(d, "us_tributary_load"), tm)
    d["us_tributary_intensities"] = _f(intensities(tlu))
    return d
end

"""Repeated eigenvalues (for the `subspace` rule in TOLERANCES): a vertical cantilever of
square section (Iy = Iz) has its bending modes and buckling modes in exactly repeated
pairs (sway in X and in Y), so any basis of each pair is valid and a rounding change may
rotate it. Without this block no snapshot result has a cluster for the rule to act on."""
function snap_degenerate!(R)
    d = sub!(R, "degenerate")
    sq = _section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1.2e-5, Iy = 1.2e-5, J = 2e-5, ρ = 7850.0)
    nodes = [N(0.0, 0.0, 0.0, :fixed); [N(0.0, 0.0, z) for z in (1.5, 3.0, 4.5)]]
    els = [Element(nodes[i], nodes[i + 1], sq) for i in 1:3]
    m = Model(nodes, els, Asap.AbstractLoad[NodeForce(nodes[4], ustrip.(u"N", [0.0, 0.0, -1.0e5]u"N"))])
    _snap_state!(m)
    rec_modal!(sub!(d, "modal"), modal_analysis(m; n_modes = 4, mass_type = MASS_CONSISTENT), m)
    rec_buckling!(sub!(d, "buckling"), solve_buckling!(m; n = 4), m)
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
    for f in (snap_frame!, snap_portal!, snap_springs!, snap_shell!, snap_composite!,
              snap_mixed!, snap_rigidlink!, snap_meshing!, snap_floor!,
              snap_sensitivity!, snap_tributary!, snap_step4!, snap_degenerate!)
        f(R)
    end
    return R
end

function main(out)
    println("loaded Asap from ", dirname(dirname(pathof(Asap))))
    # A-752: what this process compiled and ran with, one line per fact (run.sh copies "env " lines).
    println("env asap_pkgorigin ", get(Base.pkgorigins, Base.PkgId(Asap), nothing))
    println("env asap_cache ", Base.locate_package(Base.PkgId(Asap)), " -> ",
            something(Base.find_all_in_cache_path(Base.PkgId(Asap)), []))
    println("env cpu ", Sys.CPU_NAME, "  JULIA_CPU_TARGET=", get(ENV, "JULIA_CPU_TARGET", ""),
            "  julia ", VERSION, "  threads ", Threads.nthreads())
    println("env blas ", BLAS.get_config())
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
