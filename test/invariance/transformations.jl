# The transformations of proposal 0104 §2.3, each a function Spec -> Spec with the map
# from the original observation to the expected one, and its validity domain.
#
# Each is a self-consistency check ("self-consistency under Tn"), never an oracle (§5).
#
# An observation (harness.jl, `observe`) holds per node 3×nn blocks ut (translations),
# ur (rotations), Rf, Rm (reaction forces and moments, zero where free), per member a
# 12-column row ef = [P Vy Vz T Mz My] at ξ = 0 then at ξ = 1 (local axes), the modal ω
# and certificate, and the buckling load factors and certificate.
#
# `expected(obs) -> obs′` returns the expected observation; NaN in it means "not compared".
# `scale` (T4, T5) marks a bitwise check: obs′ must equal expected(obs) exactly.

struct Transform
    name::String
    spec::Spec
    expected::Function
    bitwise::Bool
    modal::Bool        # modal outputs compared
    note::String
end

"""Domain failure: a reason string, logged and never counted as a pass (0104 §2.3)."""
struct OutOfDomain
    name::String
    reason::String
end

_rotZ(θ) = [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]
_is_vertical(s::Spec, m::MemberSpec) = (d = collect(s.X[m.j]) .- collect(s.X[m.i]);
                                        (d[1]^2 + d[2]^2) / sum(abs2, d) < 1e-12)

_masknan(ef, cols) = (e = copy(ef); e[:, setdiff(1:12, cols)] .= NaN; e)

# -----------------------------------------------------------------------------
# T1: member subdivision
# -----------------------------------------------------------------------------

"""T1: one member split at 1–4 stratified interior points (2–5 pieces, each ≥ 0.1 of it). Exact for the exact
Euler–Bernoulli element with nodal loads only (constant N per member): displacements at
the original nodes, reactions, end forces at the original ends and every buckling root
unchanged. Modal outputs are not invariant (the mass is discretized) and are not compared.
Domain: frame Specs of generators.jl (Euler–Bernoulli, nodal loads only)."""
function T1_subdivide(s::Spec, rng)
    e = rand(rng, eachindex(s.members))
    # one point per stratum of [0.1, 0.9]: pieces ≥ 0.1 of the member. Unstratified draws
    # gave near-coincident points, i.e. the degenerate regime judged with the original's κ.
    n = rand(rng, 1:4)
    ξs = [0.1 + 0.8 * (k - 0.75 + 0.5 * rand(rng)) / n for k in 1:n]
    s2 = subdivide(s, e, ξs)
    nn, ne = length(s.X), length(s.members)
    last = length(s2.members)                    # the final piece of member e
    function expected(o)
        ef = fill(NaN, length(s2.members), 12)
        ef[1:ne, :] .= o.ef
        ef[e, 7:12] .= NaN                       # piece 1 keeps the original start only
        ef[last, 7:12] .= o.ef[e, 7:12]
        ut = fill(NaN, 3, length(s2.X)); ur = copy(ut); Rf = copy(ut); Rm = copy(ut)
        ut[:, 1:nn] .= o.ut; ur[:, 1:nn] .= o.ur; Rf[:, 1:nn] .= o.Rf; Rm[:, 1:nn] .= o.Rm
        return (; o..., ut, ur, Rf, Rm, ef)
    end
    return Transform("T1", s2, expected, false, false, "member $e at ξ = $(round.(ξs; digits = 3))")
end

# -----------------------------------------------------------------------------
# T2: rigid rotation about global Z, T3: translation
# -----------------------------------------------------------------------------

"""T2: x′ = R x, R about global Z by a random angle. u, θ, reaction forces and moments
rotate; member local end forces, frequencies and buckling factors unchanged. Domain:
every restrained node holds X and Y together (and θX, θY together) and springs are
isotropic in plan — a roller in X has no rotated equivalent in global-DOF fixities. The
axis rule takes +X as the reference of a vertical member (conventions §3.1), which does not
rotate with the model: each vertical member's roll is turned with it (Ψ′ = Ψ ± θ for a
chord along ±Z), so the transformation carries its orientation."""
function T2_rotate(s::Spec, rng)
    for (k, f) in enumerate(s.free)
        (f[1] == f[2] && f[4] == f[5]) || return OutOfDomain("T2", "node $k: X/Y or θX/θY fixity differ")
    end
    for (k, c) in s.springs
        (c[1] == c[2] && c[4] == c[5]) || return OutOfDomain("T2", "spring at node $k not isotropic in plan")
    end
    θ = 2π * rand(rng)
    R = _rotZ(θ)
    rot(v) = Tuple(R * collect(v))
    X = [rot(x) for x in s.X]
    members = map(s.members) do m
        _is_vertical(s, m) || return m
        up = s.X[m.j][3] > s.X[m.i][3]
        MemberSpec(m.i, m.j, m.A, m.E, m.G, m.Iz, m.Iy, m.J, m.ρ, m.Ψ + (up ? θ : -θ))
    end
    s2 = Spec(X, s.free, members, s.springs, [(k, rot(f)) for (k, f) in s.forces],
              [(k, rot(f)) for (k, f) in s.moments], s.regime, s.dim)
    expected(o) = (; o..., ut = R * o.ut, ur = R * o.ur, Rf = R * o.Rf, Rm = R * o.Rm)
    return Transform("T2", s2, expected, false, true, "θ = $(round(θ; digits = 4))")
end

"""T3: x′ = x + c, ‖c‖ up to 10× the model's extent. Everything unchanged within the
calibrated rule. Domain: frames carry no merge or snap tolerance, so `‖c‖ε` meets the
0104 bound (no tolerance in use to cross)."""
function T3_translate(s::Spec, rng)
    ext = maximum(maximum(abs, x) for x in s.X)
    c = Tuple((10 * ext) .* (2 .* rand(rng, 3) .- 1))
    s2 = Spec([x .+ c for x in s.X], s.free, s.members, s.springs, s.forces, s.moments, s.regime, s.dim)
    return Transform("T3", s2, identity, false, true, "c = $(round.(c; sigdigits = 3))")
end

# -----------------------------------------------------------------------------
# T4: similitude, T5: material and load rescaling (bitwise at powers of 4)
# -----------------------------------------------------------------------------

"""T4: lengths ×β, A ×β², I and J ×β⁴, forces ×β², moments ×β³, translational springs ×β,
rotational ×β³; E, G and ρ unchanged. Then displacements ×β, rotations unchanged, forces
×β², moments ×β³, ω ×1/β, buckling factors unchanged, bounds ×1/β² (modal) and unchanged.
Bitwise with β = 4^k: β, β², β³ and √β, √β³ are powers of 2 (the Cholesky of the
mass pencil takes √ of the scale; 0104 says 2^k, which leaves √β³ irrational for odd k).
No self-weight: Asap makes none (ParameterSeed docstring)."""
function T4_similitude(s::Spec, rng)
    k = rand(rng, (-3, -2, -1, 1, 2, 3)); β = 4.0^k
    s2 = Spec([β .* x for x in s.X], s.free, [_scale_member(m; L = β) for m in s.members],
              [(i, (β * c[1], β * c[2], β * c[3], β^3 * c[4], β^3 * c[5], β^3 * c[6])) for (i, c) in s.springs],
              [(i, β^2 .* f) for (i, f) in s.forces], [(i, β^3 .* f) for (i, f) in s.moments], s.regime, s.dim)
    efs = [β^2, β^2, β^2, β^3, β^3, β^3, β^2, β^2, β^2, β^3, β^3, β^3]
    expected(o) = (; o..., ut = β .* o.ut, Rf = β^2 .* o.Rf, Rm = β^3 .* o.Rm, ef = o.ef .* efs',
                   ω = o.ω ./ β, ωbound = o.ωbound / β^2)
    return Transform("T4", s2, expected, true, true, "β = 4^$k")
end

"""T5: E, G and every spring ×α, then loads ×γ: displacements and rotations ×γ/α, forces
and moments ×γ, ω ×√α, buckling factors ×α/γ, bounds ×α (modal) and ×α/γ. Bitwise with
α, γ = 4^k."""
function T5_rescale(s::Spec, rng)
    α = 4.0^rand(rng, (-3, -2, -1, 1, 2, 3)); γ = 4.0^rand(rng, (-3, -2, -1, 1, 2, 3))
    s2 = Spec(s.X, s.free, [_scale_member(m; E = α) for m in s.members],
              [(i, α .* c) for (i, c) in s.springs], [(i, γ .* f) for (i, f) in s.forces],
              [(i, γ .* f) for (i, f) in s.moments], s.regime, s.dim)
    expected(o) = (; o..., ut = (γ / α) .* o.ut, ur = (γ / α) .* o.ur, Rf = γ .* o.Rf, Rm = γ .* o.Rm,
                   ef = γ .* o.ef, ω = sqrt(α) .* o.ω, ωbound = α * o.ωbound,
                   λ = (α / γ) .* o.λ, λbound = (α / γ) * o.λbound)
    return Transform("T5", s2, expected, true, true, "α = $α, γ = $γ")
end

# -----------------------------------------------------------------------------
# T6: renumbering, T7: mirror, T8: superposition
# -----------------------------------------------------------------------------

"""T6: nodes and members permuted, about half the members reversed (i ↔ j), loads
reordered. Global results permute; a member's P and T are unchanged by reversal (each is
the end-face force along, or moment about, the face's own outward x̂), so for a reversed
member P and T at ξ = 0 and 1 swap and its other local rows are not compared (its ŷ, ẑ
follow the axis rule and may flip). Not in 0104 rev 3's pilot (deferred, C5); built at the
brief's request."""
function T6_renumber(s::Spec, rng)
    nn, ne = length(s.X), length(s.members)
    p = randperm(rng, nn); ip = invperm(p)          # new node a holds old node p[a]
    q = randperm(rng, ne)                           # new member b is old member q[b]
    rev = [rand(rng) < 0.5 for _ in 1:ne]
    members = map(1:ne) do b
        m = s.members[q[b]]
        i, j = rev[b] ? (m.j, m.i) : (m.i, m.j)
        MemberSpec(ip[i], ip[j], m.A, m.E, m.G, m.Iz, m.Iy, m.J, m.ρ, m.Ψ)
    end
    s2 = Spec(s.X[p], s.free[p], members, [(ip[k], c) for (k, c) in s.springs],
              shuffle(rng, [(ip[k], f) for (k, f) in s.forces]),
              shuffle(rng, [(ip[k], f) for (k, f) in s.moments]), s.regime, s.dim)
    function expected(o)
        ef = o.ef[q, :]
        for b in 1:ne
            rev[b] || continue
            r = fill(NaN, 12)
            r[1] = ef[b, 7]; r[7] = ef[b, 1]; r[4] = ef[b, 10]; r[10] = ef[b, 4]
            ef[b, :] .= r
        end
        return (; o..., ut = o.ut[:, p], ur = o.ur[:, p], Rf = o.Rf[:, p], Rm = o.Rm[:, p], ef)
    end
    return Transform("T6", s2, expected, false, true, "$(count(rev)) of $ne members reversed")
end

"""T7: mirror x → −x (S = diag(−1, 1, 1), det −1). u′ = S u; rotations and moments are
axial vectors, θ′ = −Sθ; reaction forces S, moments −S; member P unchanged and T reversed
(T = m·x̂ with m axial, x̂ polar); frequencies and buckling factors unchanged. Other local
rows are not compared (the local y–z handedness flips). Domain: default roll on every
member (a roll angle turns the other way in the mirror); fixities and springs are
axis-aligned, so any support maps to itself."""
function T7_mirror(s::Spec, rng)
    all(m -> m.Ψ == DEFAULT_ROLL, s.members) || return OutOfDomain("T7", "a member with a non-default roll")
    S = [-1.0, 1.0, 1.0]
    s2 = Spec([(-x[1], x[2], x[3]) for x in s.X], s.free, s.members, s.springs,
              [(k, Tuple(S .* f)) for (k, f) in s.forces], [(k, Tuple(-S .* f)) for (k, f) in s.moments],
              s.regime, s.dim)
    function expected(o)
        ef = fill(NaN, size(o.ef))
        ef[:, 1] .= o.ef[:, 1]; ef[:, 7] .= o.ef[:, 7]
        ef[:, 4] .= -o.ef[:, 4]; ef[:, 10] .= -o.ef[:, 10]
        return (; o..., ut = S .* o.ut, ur = -S .* o.ur, Rf = S .* o.Rf, Rm = -S .* o.Rm, ef)
    end
    return Transform("T7", s2, expected, false, true, "x → −x")
end

"""T8 (superposition) is run inside `observe` (harness.jl) on one factor: the loads split
at random into A and B, and every statics output of A ∪ B must equal that of A plus that of
B. Linear statics only (no envelope, max or eigen output). Not in 0104 rev 3's pilot
(deferred, C5); built at the brief's request."""
const T8_NOTE = "superposition, linear statics"

const TRANSFORMS = (T1_subdivide, T2_rotate, T3_translate, T4_similitude, T5_rescale, T6_renumber, T7_mirror)
