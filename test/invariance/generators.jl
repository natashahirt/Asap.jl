# Random frame models for the invariance suite (proposal 0104 §2.3).
#
# A model is a `Spec`: plain Float64 numbers in SI (m, N, Pa, kg/m³, rad), never an Asap
# object, so a transformation is a function Spec -> Spec, a fixture is the Spec printed as
# numbers, and the shadow (shadow.jl) reads the same inputs as Asap without reading Asap.
# Draws use StableRNG(seed) with an integer seed (§2.2): the streams do not change across
# Julia versions.

using StableRNGs, Random, LinearAlgebra

"""One frame member: end nodes `i → j` (indices into `Spec.X`) and its section (SI)."""
struct MemberSpec
    i::Int
    j::Int
    A::Float64
    E::Float64
    G::Float64
    Iz::Float64
    Iy::Float64
    J::Float64
    ρ::Float64
    Ψ::Float64          # roll angle (rad); Asap's default is π/2
end

"""A frame model as plain numbers. `free[k][d]` is true where DOF d of node k is free
(Asap's `Node(position, dofs)` convention). Loads are global nodal forces and moments."""
struct Spec
    X::Vector{NTuple{3, Float64}}
    free::Vector{NTuple{6, Bool}}
    members::Vector{MemberSpec}
    springs::Vector{Tuple{Int, NTuple{6, Float64}}}
    forces::Vector{Tuple{Int, NTuple{3, Float64}}}
    moments::Vector{Tuple{Int, NTuple{3, Float64}}}
    regime::Symbol
    dim::Int
end

const DEFAULT_ROLL = π / 2     # Asap's default roll (probe, 25 Dec 2026: Element(...).Ψ == π/2)

"""Regimes and their weights (0104 A3): plain 2/9, the seven edge regimes 1/9 each. The
threshold regime (A-963, suite 2) took the upper third of suite 1's plain share, so every
seed of the other regimes draws the model it drew in suite 1."""
const REGIMES = (:plain, :threshold, :tension, :near_pole, :degenerate, :near_singular, :cancellation, :extreme)
const REGIME_WEIGHTS = (2/9, 1/9, 1/9, 1/9, 1/9, 1/9, 1/9, 1/9)

"""The integer seed of case `i` on day `yyyymmdd` (0104 §2.2; not `Base.hash`)."""
nightly_seed(yyyymmdd::Integer, i::Integer) = 1_000_003 * Int64(yyyymmdd) + i

ndofs(s::Spec) = 6 * length(s.X)
nfree(s::Spec) = sum(count, s.free)

function _draw_regime(rng)
    r = rand(rng); c = 0.0
    for (k, w) in zip(REGIMES, REGIME_WEIGHTS)
        c += w
        r < c && return k
    end
    return :plain
end

"""A rectangular b×h section (h along local y), steel or concrete, plain SI."""
function _section(rng, steel::Bool)
    b = 0.15 + 0.35 * rand(rng)
    h = b * (1.0 + 1.5 * rand(rng))
    A, Iz, Iy = b * h, b * h^3 / 12, h * b^3 / 12
    J = h * b^3 * (1 / 3 - 0.21 * (b / h) * (1 - b^4 / (12 * h^4)))   # Roark, b ≤ h
    if steel     # a thin-walled stand-in: same shape, 1/8 of the area and inertias
        A, Iz, Iy, J = A / 8, Iz / 8, Iy / 8, J / 30
        E = 2.0e11 * (0.95 + 0.1 * rand(rng)); G = E / 2.6; ρ = 7850.0
    else
        E = 3.0e10 * (0.85 + 0.3 * rand(rng)); G = E / 2.4; ρ = 2400.0
    end
    return (; A, E, G, Iz, Iy, J, ρ)
end

_member(i, j, s; Ψ = DEFAULT_ROLL) = MemberSpec(i, j, s.A, s.E, s.G, s.Iz, s.Iy, s.J, s.ρ, Ψ)

"""Connected: every node reached from node 1 through members, and every node in a member."""
function _connected(nn::Int, members)
    adj = [Int[] for _ in 1:nn]
    for m in members
        push!(adj[m.i], m.j); push!(adj[m.j], m.i)
    end
    seen = falses(nn); stack = [1]; seen[1] = true
    while !isempty(stack)
        k = pop!(stack)
        for l in adj[k]
            seen[l] || (seen[l] = true; push!(stack, l))
        end
    end
    return all(seen)
end

"""
    generate(seed) -> Spec

A connected 2D (X–Z plane) or 3D multi-storey frame of 3 to 40 members: columns, beams,
random braces and removals; base supports fixed or pinned; gravity, lateral and moment
loads at the nodes; then the drawn regime's change (0104 §2.3). Supports that leave a
mechanism are redrawn by the caller (`generate_stable`), which runs Asap's check.
"""
function generate(seed::Integer)
    rng = StableRNG(seed)
    regime = _draw_regime(rng)
    dim = rand(rng) < 0.3 ? 2 : 3
    local X, members, base, levels
    while true
        nx = rand(rng, 1:3); ny = dim == 2 ? 0 : rand(rng, 1:2); nz = rand(rng, 1:3)
        sym = regime === :cancellation
        wx = sym ? fill(3.0 + 5.0 * rand(rng), nx) : [3.0 + 5.0 * rand(rng) for _ in 1:nx]
        wy = sym ? fill(3.0 + 5.0 * rand(rng), ny) : [3.0 + 5.0 * rand(rng) for _ in 1:ny]
        hz = [2.8 + 2.0 * rand(rng) for _ in 1:nz]
        xs = cumsum([0.0; wx]); ys = cumsum([0.0; wy]); zs = cumsum([0.0; hz])
        idx = Dict{NTuple{3, Int}, Int}(); X = NTuple{3, Float64}[]; levels = Int[]
        for k in 0:nz, j in 0:ny, i in 0:nx
            push!(X, (xs[i+1], ys[j+1], zs[k+1])); idx[(i, j, k)] = length(X); push!(levels, k)
        end
        col = _section(rng, rand(rng) < 0.5); beam = _section(rng, rand(rng) < 0.5)
        brace = _section(rng, true)
        members = MemberSpec[]
        for k in 1:nz, j in 0:ny, i in 0:nx
            push!(members, _member(idx[(i, j, k-1)], idx[(i, j, k)], col))
        end
        for k in 1:nz, j in 0:ny, i in 0:nx
            i < nx && push!(members, _member(idx[(i, j, k)], idx[(i+1, j, k)], beam))
            j < ny && push!(members, _member(idx[(i, j, k)], idx[(i, j+1, k)], beam))
        end
        for k in 1:nz, j in 0:ny, i in 0:nx      # braces in vertical bays
            if i < nx && rand(rng) < 0.25
                push!(members, _member(idx[(i, j, k-1)], idx[(i+1, j, k)], brace))
            end
            if j < ny && rand(rng) < 0.25
                push!(members, _member(idx[(i, j, k-1)], idx[(i, j+1, k)], brace))
            end
        end
        # random removals of beams and braces while connected (not in the symmetric regime)
        if !sym
            for e in shuffle(rng, collect(eachindex(members)))
                e > length(members) && continue
                m = members[e]
                (X[m.i][3] == X[m.j][3] || rand(rng) < 0.5) || continue
                rand(rng) < 0.15 || continue
                trial = deleteat!(copy(members), e)
                _connected(length(X), trial) && (members = trial)
            end
        end
        base = [k for k in eachindex(X) if levels[k] == 0]
        3 <= length(members) <= 40 && break
    end
    nn = length(X)
    free = Vector{NTuple{6, Bool}}(undef, nn)
    planar(f) = dim == 2 ? (f[1], false, f[3], false, f[5], false) : f
    for k in 1:nn
        f = k in base ? (rand(rng) < 0.5 ? ntuple(_ -> false, 6) : (false, false, false, true, true, true)) :
            ntuple(_ -> true, 6)
        free[k] = planar(f)
    end
    # Loads: gravity at every upper node, lateral at some, occasional moments
    forces = Tuple{Int, NTuple{3, Float64}}[]; moments = Tuple{Int, NTuple{3, Float64}}[]
    P0 = 2.0e4 + 1.0e5 * rand(rng)
    for k in 1:nn
        levels[k] == 0 && continue
        g = regime === :cancellation ? P0 : P0 * (0.5 + rand(rng))
        lat = (regime === :cancellation || rand(rng) < 0.5) ? 0.0 : (rand(rng) - 0.5) * 0.3 * g
        laty = dim == 2 ? 0.0 : ((regime === :cancellation || rand(rng) < 0.5) ? 0.0 : (rand(rng) - 0.5) * 0.3 * g)
        push!(forces, (k, (lat, laty, -g)))
        if regime !== :cancellation && rand(rng) < 0.15
            mm = (rand(rng) - 0.5) * 0.2 * g
            push!(moments, (k, dim == 2 ? (0.0, mm, 0.0) : (mm, -mm / 2, mm / 3)))
        end
    end
    s = Spec(X, free, members, Tuple{Int, NTuple{6, Float64}}[], forces, moments, regime, dim)
    return _apply_regime(rng, s, levels)
end

_scale_member(m::MemberSpec; L = 1.0, E = 1.0) =
    MemberSpec(m.i, m.j, m.A * L^2, m.E * E, m.G * E, m.Iz * L^4, m.Iy * L^4, m.J * L^4, m.ρ, m.Ψ)

function _with(s::Spec; X = s.X, free = s.free, members = s.members, springs = s.springs,
               forces = s.forces, moments = s.moments, regime = s.regime)
    return Spec(X, free, members, springs, forces, moments, regime, s.dim)
end

function _apply_regime(rng, s::Spec, levels)
    r = s.regime
    if r === :tension
        # uplift on a random half of the loaded nodes: members in tension
        forces = [(rand(rng) < 0.5 ? (k, (f[1], f[2], -2.5 * f[3])) : (k, f)) for (k, f) in s.forces]
        return _with(s; forces)
    elseif r === :cancellation
        # equal and opposite lateral pairs at mirror nodes (x ↔ xmax − x): zero by symmetry
        xmax = maximum(x[1] for x in s.X)
        forces = copy(s.forces)
        for (k, x) in enumerate(s.X)
            levels[k] == 0 && continue
            x[1] < xmax / 2 || continue
            l = findfirst(y -> abs(y[1] - (xmax - x[1])) < 1e-9 && y[2] == x[2] && y[3] == x[3], s.X)
            l === nothing && continue
            H = 0.1 * abs(forces[1][2][3])
            push!(forces, (k, (H, 0.0, 0.0))); push!(forces, (l, (-H, 0.0, 0.0)))
        end
        return _with(s; forces)
    elseif r === :extreme
        pick() = (2.0^20, 2.0^-20, 1e6, 1e-6)[rand(rng, 1:4)]
        σL, σE, σF = pick(), pick(), pick()
        X = [σL .* x for x in s.X]
        members = [_scale_member(m; L = σL, E = σE) for m in s.members]
        forces = [(k, σF .* f) for (k, f) in s.forces]
        moments = [(k, (σF * σL) .* f) for (k, f) in s.moments]
        return _with(s; X, members, forces, moments)
    elseif r === :degenerate
        # one member split at 1e-6 of its length from its start: a member at 1e-6 of the median length
        e = rand(rng, eachindex(s.members))
        return subdivide(s, e, [1e-6])
    elseif r === :near_singular
        # the base's horizontal restraint replaced by isotropic springs at 1e-10 of the
        # median member stiffness EA/L: sway held only by near-zero springs
        return _sway_springs(s, 1e-10 * _median([m.E * m.A / _len(s, m) for m in s.members]))
    elseif r === :threshold
        return _threshold(rng, s)
    elseif r === :near_pole
        # loads scaled so that the most compressed member's axial force at load factor 1 is
        # N = (1 ± t) n²π²EI/L² (0104 §2.3), from a Float64 first-order solve of the shadow
        n = rand(rng, 1:3); t = (1e-3, 1e-6, 1e-9)[rand(rng, 1:3)] * (rand(rng) < 0.5 ? -1 : 1)
        N = shadow_axial_forces(s)
        e = argmin(N)
        N[e] < 0 || return s
        m = s.members[e]
        Pn = (1 + t) * n^2 * π^2 * m.E * min(m.Iz, m.Iy) / _len(s, m)^2
        c = Pn / -N[e]
        return _with(s; forces = [(k, c .* f) for (k, f) in s.forces],
                     moments = [(k, c .* f) for (k, f) in s.moments])
    end
    return s
end

"""`s` with the horizontal restraint of its base nodes replaced by isotropic springs of
stiffness `k0`: sway is held only by the springs."""
function _sway_springs(s::Spec, k0)
    free = copy(s.free); springs = copy(s.springs)
    for (k, f) in enumerate(s.free)
        f[3] && continue                      # a base node: its Z is restrained
        free[k] = (true, s.dim == 2 ? false : true, f[3], f[4], f[5], f[6])
        push!(springs, (k, (k0, s.dim == 2 ? 0.0 : k0, 0.0, 0.0, 0.0, 0.0)))
    end
    return _with(s; free, springs)
end

"""
    _threshold(rng, s) -> Spec

The threshold regime (0104 P4, A-963): `s` placed at c × one of Asap's documented absolute
thresholds that a frame model reaches (`absolute_tolerances.toml`), with c = 10^u, u uniform
on [−1, 1] but |u| ≥ 0.02 (within 5 % of the threshold rounding decides the outcome, so
those draws test nothing). Below the threshold Asap must refuse, with the documented
condition holding on the shadow; above it Asap must not. A threshold moved by more than a
factor c is caught by a draw between the two.

- `:modal`: Asap ≤ 0.18 refused an ω² ≤ 1e-10 rad²/s². Every ρ is scaled so the smallest
  ω² over both mass types is c · 1e-10 (ω² scales exactly as 1/ρ). Since 0.19 (0066 §2.7) a
  mechanism is decided by the pivot test alone and Asap must return these modes on both
  sides: the draw is kept (seeds unchanged) as a soft-heavy model the shadow checks.
- `:pivot`: `factor_stiffness` refuses when a squared Cholesky pivot is < `PIVOT_RTOL` = 1e-10
  of its diagonal. Every such pivot of the unit-diagonal matrix K̃ = D^{-1/2} K D^{-1/2} is a
  Schur complement's diagonal, so it is ≥ λ_min(K̃) (the Schur complement's λ_min is at least
  K̃'s). Sway springs are tuned so λ_min(K̃) = c · 1e-10: above, no pivot can be under the
  threshold; below, the smallest pivot (≈ λ_min/vₚ² for the DOF eliminated last) is.

Supports are first set to generate_stable's second draw (base nodes fully fixed), so no
redraw undoes the tuning.
"""
function _threshold(rng, s::Spec)
    kind = rand(rng) < 0.5 ? :modal : :pivot
    u = 0.0
    while abs(u) < 0.02
        u = 2 * rand(rng) - 1
    end
    target = 10.0^u * 1e-10
    s = _with(s; free = [f[3] ? f : ntuple(_ -> false, 6) for f in s.free],
              springs = Tuple{Int, NTuple{6, Float64}}[])
    if kind === :modal
        σ = shadow_min_omega2(s) / target
        return _with(s; members = [MemberSpec(m.i, m.j, m.A, m.E, m.G, m.Iz, m.Iy, m.J, m.ρ * σ, m.Ψ)
                                   for m in s.members])
    end
    k = 1e-10 * _median([m.E * m.A / _len(s, m) for m in s.members])
    for _ in 1:8                                  # λ_min(K̃) is ≈ linear in k this small
        μ = scaled_min_eig(_sway_springs(s, k))
        abs(μ / target - 1) < 1e-3 && break
        k *= target / μ
    end
    return _sway_springs(s, k)
end

_median(v) = (w = sort(v); n = length(w); isodd(n) ? w[(n+1)÷2] : (w[n÷2] + w[n÷2+1]) / 2)
_len(s::Spec, m::MemberSpec) = norm(collect(s.X[m.j]) .- collect(s.X[m.i]))

"""
    subdivide(s, e, ξs) -> Spec

Member `e` split at the interior fractions `ξs` (sorted, in (0, 1)) into consecutive
members with its section and roll; the new nodes are free in all six DOFs (in a 2D Spec
too: restraining them out of plane would brace the member and remove its out-of-plane
member roots, which T1 must keep) and are
appended after the existing nodes, the new members after the existing members except the
first piece, which keeps index `e`. (T1, and the degenerate regime.)
"""
function subdivide(s::Spec, e::Int, ξs::AbstractVector{<:Real})
    m = s.members[e]
    xa, xb = collect(s.X[m.i]), collect(s.X[m.j])
    X = copy(s.X); free = copy(s.free); members = copy(s.members)
    fr = ntuple(_ -> true, 6)   # free in all six: a 2D restraint here would brace the member out of plane
    ids = Int[m.i]
    for ξ in ξs
        push!(X, Tuple(xa .+ ξ .* (xb .- xa))); push!(free, fr); push!(ids, length(X))
    end
    push!(ids, m.j)
    members[e] = MemberSpec(ids[1], ids[2], m.A, m.E, m.G, m.Iz, m.Iy, m.J, m.ρ, m.Ψ)
    for p in 2:(length(ids) - 1)
        push!(members, MemberSpec(ids[p], ids[p+1], m.A, m.E, m.G, m.Iz, m.Iy, m.J, m.ρ, m.Ψ))
    end
    return _with(s; X, free, members)
end

"""
    build_asap(s) -> (model, nodes, elements, loads)

The Asap model of `s`, through exported constructors only, processed. Node k is
`model.nodes[k]` and member e is `model.frame_elements[e]` (Model keeps the order).
"""
function build_asap(s::Spec)
    nodes = [Node(collect(x), collect(f)) for (x, f) in zip(s.X, s.free)]
    els = map(s.members) do m
        sec = Section(; A = m.A, E = m.E, G = m.G, Iz = m.Iz, Iy = m.Iy, J = m.J, ρ = m.ρ)
        el = Element(nodes[m.i], nodes[m.j], sec)
        m.Ψ == DEFAULT_ROLL || (el.Ψ = m.Ψ)
        el
    end
    loads = Asap.AbstractLoad[]
    for (k, f) in s.forces
        push!(loads, NodeForce(nodes[k], collect(f)))
    end
    for (k, f) in s.moments
        push!(loads, NodeMoment(nodes[k], collect(f)))
    end
    model = Model(nodes, els, loads)
    isempty(s.springs) || add_springs!(model, [Spring(nodes[k]; kx = c[1], ky = c[2], kz = c[3],
                                                      krx = c[4], kry = c[5], krz = c[6]) for (k, c) in s.springs])
    process!(model)
    return model, nodes, els, loads
end

"""
    generate_stable(seed) -> (Spec, attempts)

`generate(seed)`, with the base supports redrawn as fixed (springs dropped) until the
shadow certifies the free stiffness positive definite (`shadow_stable`), at most 2 tries;
`nothing` when none is stable. 0104 §2.3 draws until Asap's mechanism check passes; the
shadow is used instead, so that Asap refusing a stable model is an outcome of the case
(allow-listed only under its documented condition), never a silent redraw.
"""
function generate_stable(seed::Integer)
    s = generate(seed)
    for attempt in 1:2
        shadow_stable(s) && return s, attempt
        s = _with(s; free = [f[3] ? f : ntuple(_ -> false, 6) for f in s.free],
                  springs = Tuple{Int, NTuple{6, Float64}}[])
    end
    return nothing, 2
end
