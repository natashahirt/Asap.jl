# strip_split_tangent (A-9 G5c): the derivative of strip_split's loads with respect to
# the cell outline, against central differences of re-run splits, closed forms, and the
# total-area identity; the value part bit for bit; loud refusals.

using Test
using Asap
using ForwardDiff
using Unitful

const _SST_SEC = Section(0.01u"m^2", 200e9u"Pa", 80e9u"Pa", 1e-4u"m^4", 5e-5u"m^4", 2e-5u"m^4", 7850.0u"kg/m^3")
const _SST_P = 4.0e3
const _SST_NOHOLE = Vector{NTuple{2, Float64}}[]

"""Nodes at the vertices and a beam on every non-free edge (those in `flip` laid from the
edge's end to its start), and the split."""
function _sst_split(xy, types, ax; flip = Int[], holes = _SST_NOHOLE)
    m = length(xy)
    ns = [Node([x, y, 3.0], :free) for (x, y) in xy]
    beams = Union{Nothing, Asap.FrameElement}[
        types[i] === :free ? nothing :
        i in flip ? Element(ns[mod1(i + 1, m)], ns[i], _SST_SEC, Symbol(:e, i)) :
                    Element(ns[i], ns[mod1(i + 1, m)], _SST_SEC, Symbol(:e, i)) for i in 1:m]
    return ns, beams, strip_split(xy, beams, ax, types, _SST_P; holes = holes)
end

_sst_move(xy, d, h) = [(p[1] + h * q[1], p[2] + h * q[2]) for (p, q) in zip(xy, d)]

"""Seed entries for `split` along `d` (one per vertex) and `dh` (holes); the beam-end
nodes are seeded with their vertices' moves."""
function _sst_tangent(ns, beams, split, xy, d, types, ax; holes = _SST_NOHOLE, dholes = _SST_NOHOLE)
    nodes = [ns[i] => (d[i][1], d[i][2], 0.0) for i in eachindex(ns)]
    return strip_split_tangent(split, xy, d, beams, ax, types; holes = holes, dholes = dholes, nodes = nodes)
end

"""Piecewise-linear helpers, generic so they run in duals: ∫ f dα, ∫ α f dα, f(s)."""
_sst_int(α, f) = sum((f[i] + f[i + 1]) / 2 * (α[i + 1] - α[i]) for i in 1:(length(α) - 1); init = zero(eltype(f)))
_sst_mom(α, f) = sum((α[i + 1] - α[i]) / 6 * (2α[i] * f[i] + α[i] * f[i + 1] + α[i + 1] * f[i] + 2α[i + 1] * f[i + 1])
                     for i in 1:(length(α) - 1); init = zero(eltype(f)))
function _sst_at(α, f, s)
    i = findlast(a -> a <= s, α)
    i == length(α) && return f[end]
    return f[i] + (f[i + 1] - f[i]) * (s - α[i]) / (α[i + 1] - α[i])
end

"""Functionals of one beam load (beam length `L`, positions in its direction): its total
(m² per unit pressure), first moments about both ends, widths at three fixed points, and
per component the moment profile's integral and first moment."""
function _sst_fun(α, w, μ, M, L)
    out = [L * _sst_int(α, w), L^2 * _sst_mom(α, w), L^2 * (_sst_int(α, w) - _sst_mom(α, w))]
    append!(out, [_sst_at(α, w, s) for s in (0.1234, 0.4321, 0.8765)])
    for c in 1:3
        isempty(μ) && break
        Mc = [x[c] for x in M]
        push!(out, L * _sst_int(μ, Mc), L^2 * _sst_mom(μ, Mc))
    end
    return out
end

_sst_len(l) = hypot(l.element.nodeEnd.position[1] - l.element.nodeStart.position[1],
                    l.element.nodeEnd.position[2] - l.element.nodeStart.position[2])

"""The functionals' derivative from the seeds: the profile in duals, `L` from the beam's
node seeds (`dxy[node]`)."""
function _sst_fun_tangent(l, sd, dnode)
    ε = ForwardDiff.Dual{:sst}(0.0, 1.0)
    A, B = l.element.nodeStart.position, l.element.nodeEnd.position
    dA, dB = dnode(l.element.nodeStart), dnode(l.element.nodeEnd)
    L = hypot(B[1] - A[1] + ε * (dB[1] - dA[1]), B[2] - A[2] + ε * (dB[2] - dA[2]))
    α = l.positions .+ ε .* sd.positions
    w = l.widths .+ ε .* sd.widths
    μ = l.moment_positions .+ ε .* sd.moment_positions
    M = [ntuple(c -> l.moments[i][c] + ε * sd.moments[i][c], 3) for i in eachindex(l.moments)]
    return ForwardDiff.partials.(_sst_fun(α, w, μ, M, L), 1)
end

"""Compare the seeds with central differences of re-run splits: every beam functional and
every zone node load. The profiles at ±h must have the nodes of the split (the same
number of distinct positions, checked: a break whose one-sided values agree only up to
rounding is one node or two at the same position, which changes no functional), so the
differences are of the same piecewise-linear function and agree to difference accuracy. The step is 1e-6 m, or 1e-7 or 1e-8 m where a profile bisection
decision flips within ±h (a cell with hundreds of nodes); `rtol` (of each quantity's
scale) covers the rounding, ~eps·scale/h. Returns the worst relative error."""
function _sst_check(xy, d, types, ax; flip = Int[], holes = _SST_NOHOLE, dholes = _SST_NOHOLE)
    ns, beams, split = _sst_split(xy, types, ax; flip = flip, holes = holes)
    seeds = _sst_tangent(ns, beams, split, xy, d, types, ax; holes = holes, dholes = dholes)
    sd = Dict{Any, Any}(seeds)
    @test length(seeds) == length(split.loads) + length(split.node_loads)
    dnode(n) = d[findfirst(x -> x === n, ns)]
    distinct(a) = isempty(a) ? 0 : 1 + count(i -> a[i + 1] - a[i] > 1e-12, 1:(length(a) - 1))
    nodes_of(s) = [(distinct(l.positions), distinct(l.moment_positions)) for l in s.loads]
    local h, sp, sm
    for outer h in (1e-6, 1e-7, 1e-8)
        mv(s) = (_sst_move(xy, d, s * h), Vector{NTuple{2, Float64}}[_sst_move(H, dH, s * h) for (H, dH) in zip(holes, dholes)])
        (xp, hp), (xm, hm) = mv(1), mv(-1)
        _, _, sp = _sst_split(xp, types, ax; flip = flip, holes = hp)
        _, _, sm = _sst_split(xm, types, ax; flip = flip, holes = hm)
        nodes_of(sp) == nodes_of(split) == nodes_of(sm) && break
    end
    @test nodes_of(sp) == nodes_of(split) == nodes_of(sm)
    rtol = 1e-12 / h
    worst = 0.0
    for (k, l) in enumerate(split.loads)
        lp, lm = sp.loads[k], sm.loads[k]
        f0 = _sst_fun(l.positions, l.widths, l.moment_positions, l.moments, _sst_len(l))
        fd = (_sst_fun(lp.positions, lp.widths, lp.moment_positions, lp.moments, _sst_len(lp)) .-
              _sst_fun(lm.positions, lm.widths, lm.moment_positions, lm.moments, _sst_len(lm))) ./ (2h)
        t = _sst_fun_tangent(l, sd[l], dnode)
        scale = max(1.0, maximum(abs, f0), maximum(abs, fd))
        err = maximum(abs.(t .- fd)) / scale
        worst = max(worst, err)
        @test err <= rtol
    end
    @test length(sp.node_loads) == length(split.node_loads) == length(sm.node_loads)
    for (k, l) in enumerate(split.node_loads)
        fd = (sp.node_loads[k].value .- sm.node_loads[k].value) ./ (2h)
        scale = max(1.0, maximum(abs, l.value), maximum(abs, fd))
        err = maximum(abs.(sd[l] .- fd)) / scale
        worst = max(worst, err)
        @test err <= rtol
    end
    return worst
end

@testset "strip_split_tangent (A-9 G5c)" begin
    X, Y, XY = [(1.0, 0.0)], [(0.0, 1.0)], [(1.0, 0.0), (0.0, 1.0)]

    @testset "rectangles along the axes, every edge-type mix, one and two axes" begin
        # The profile is exact here (constant shares), so the seeds are the exact
        # derivative of the true load. Step h = 1e-6 m on a 6 × 4 m cell: rounding
        # ~eps·scale/h ≈ 1e-10 and truncation ~h² relative, so rtol 1e-6 has room and still
        # catches any missing term (each is O(1) of the scale).
        a, b = 6.0, 4.0
        xy = [(0.0, 0.0), (a, 0.0), (a, b), (0.0, b)]
        seeds = ("d/da" => [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)],
                 "d/db" => [(0.0, 0.0), (0.0, 0.0), (0.0, 1.0), (0.0, 1.0)],
                 "shift" => [(0.7, -0.3) for _ in 1:4])
        n, worst = 0, 0.0
        for types in Iterators.product(ntuple(_ -> (:continuous, :discontinuous, :free), 4)...),
            ax in (X, Y, XY), (_, d) in seeds
            types = collect(types)
            # Skip the mixes strip_split itself refuses (no beam, one-axis strips free at
            # both ends, a strip with no support along either axis between beams).
            ok = try
                _sst_split(xy, types, ax; flip = [2, 3]); true
            catch e
                e isa ArgumentError || rethrow()
                false
            end
            ok || continue
            n += 1
            worst = max(worst, _sst_check(xy, d, types, ax; flip = [2, 3]))
        end
        @test n >= 150
        @info "G5c rectangles" cases = n worst
    end

    @testset "closed forms: a square and a rectangle, two axes, all :discontinuous; one axis; a cantilever" begin
        # Square a × a, two axes, every strip pinned at both ends with the same length:
        # share 1/2 each way, and each strip sends half its load to each end, so every edge
        # carries width a/2 · 1/2 = a/4, uniform. d/da (the square grown from a corner):
        # dw = 1/4 at every node, the nodes (0 and 1) do not move.
        a = 5.0
        xy = [(0.0, 0.0), (a, 0.0), (a, a), (0.0, a)]
        d = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        types = fill(:discontinuous, 4)
        ns, beams, split = _sst_split(xy, types, XY)
        seeds = _sst_tangent(ns, beams, split, xy, d, types, XY)
        @test all(l -> all(≈(a / 4; rtol = 1e-14), l.widths), split.loads)
        @test all(((_, s),) -> all(≈(0.25; rtol = 1e-13), s.widths) && all(iszero, s.positions), seeds)
        # Rectangle a × b, the same: the x-strips (length a) take s₁ = b⁴/(a⁴ + b⁴), so the
        # edges along y carry a·s₁/2 = a b⁴ / (2(a⁴ + b⁴)) and the edges along x carry
        # b·s₂/2 = b a⁴ / (2(a⁴ + b⁴)). d/da: b⁴(b⁴ − 3a⁴) / (2(a⁴ + b⁴)²) and
        # 2a³b⁵ / (a⁴ + b⁴)².
        a, b = 6.0, 4.0
        xy = [(0.0, 0.0), (a, 0.0), (a, b), (0.0, b)]
        d = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)]
        ns, beams, split = _sst_split(xy, types, XY)
        seeds = _sst_tangent(ns, beams, split, xy, d, types, XY)
        D = a^4 + b^4
        for (i, (l, s)) in enumerate(seeds)
            along_x = isodd(i)
            @test all(≈(along_x ? b * a^4 / (2D) : a * b^4 / (2D); rtol = 1e-13), l.widths)
            @test all(≈(along_x ? 2a^3 * b^5 / D^2 : b^4 * (b^4 - 3a^4) / (2D^2); rtol = 1e-12), s.widths)
            @test all(iszero, s.positions)
        end
        # One axis along x: the edges along y carry a/2 each, d/da = 1/2; the others none.
        ns, beams, split = _sst_split(xy, types, X)
        seeds = _sst_tangent(ns, beams, split, xy, d, types, X)
        @test [maximum(s.widths) for (_, s) in seeds] ≈ [0.0, 0.5, 0.0, 0.5] atol = 1e-15
        # A cantilever: one axis along x, the right edge free, the left :discontinuous: the
        # left beam carries width a and root moment a²/2 per unit length along
        # n × (0, 0, −1); d/da: dw = 1 and dM = a·(that direction) = 2M/a.
        types = [:continuous, :free, :continuous, :discontinuous]
        ns, beams, split = _sst_split(xy, types, X)
        seeds = _sst_tangent(ns, beams, split, xy, d, types, X)
        l, s = seeds[3]
        @test l.element === beams[4]
        @test all(≈(a; rtol = 1e-14), l.widths) && all(≈(1.0; rtol = 1e-14), s.widths)
        @test all(m -> isapprox(sqrt(sum(abs2, m)), a^2 / 2; rtol = 1e-14), l.moments)
        @test all(isapprox(collect(s.moments[i]), collect(2 .* l.moments[i] ./ a); rtol = 1e-13)
                  for i in eachindex(l.moments))
    end

    @testset "L-shaped cell, trapezoid, parallelogram, hole: $name, axes $ax" for (name, xy, types, ax, d, holes, dholes) in [
            ("L, arm width", [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
             [:continuous, :discontinuous, :continuous, :discontinuous, :continuous, :discontinuous], X,
             [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)], _SST_NOHOLE, _SST_NOHOLE),
            ("L, arm width", [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
             [:continuous, :discontinuous, :continuous, :discontinuous, :continuous, :discontinuous], XY,
             [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)], _SST_NOHOLE, _SST_NOHOLE),
            ("L, overall", [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
             [:discontinuous, :free, :discontinuous, :continuous, :discontinuous, :discontinuous], XY,
             [(0.0, 0.0), (1.0, 0.0), (1.0, 0.3), (0.0, 0.3), (0.0, 0.0), (0.0, 0.0)], _SST_NOHOLE, _SST_NOHOLE),
            ("trapezoid, top width", [(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 3.0)],
             fill(:discontinuous, 4), X, [(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (-1.0, 0.0)], _SST_NOHOLE, _SST_NOHOLE),
            ("trapezoid, top width", [(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 3.0)],
             [:continuous, :discontinuous, :continuous, :discontinuous], XY,
             [(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (-1.0, 0.0)], _SST_NOHOLE, _SST_NOHOLE),
            ("trapezoid, height", [(0.0, 0.0), (6.0, 0.0), (5.0, 3.0), (1.0, 3.0)],
             [:continuous, :discontinuous, :free, :discontinuous], XY,
             [(0.0, 0.0), (0.0, 0.0), (0.0, 1.0), (0.0, 1.0)], _SST_NOHOLE, _SST_NOHOLE),
            # A parallelogram whose side is turned: the crossing strips start to vary in
            # length along a stretch where they are all one length (the constant-share
            # branch's derivative).
            ("parallelogram, one vertex", [(0.0, 0.0), (6.0, 0.0), (8.0, 4.0), (2.0, 4.0)],
             fill(:discontinuous, 4), XY, [(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 0.0)], _SST_NOHOLE, _SST_NOHOLE),
            ("parallelogram, one vertex, free top", [(0.0, 0.0), (6.0, 0.0), (8.0, 4.0), (2.0, 4.0)],
             [:discontinuous, :continuous, :free, :discontinuous], XY,
             [(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 0.0)], _SST_NOHOLE, _SST_NOHOLE),
            ("hole moved", [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)],
             [:continuous, :discontinuous, :continuous, :discontinuous], X, fill((0.0, 0.0), 4),
             [[(3.0, 3.0), (6.0, 3.0), (6.0, 5.0), (3.0, 5.0)]], [fill((1.0, 0.5), 4)]),
            ("hole moved", [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)],
             [:continuous, :discontinuous, :continuous, :discontinuous], XY, fill((0.0, 0.0), 4),
             [[(3.0, 3.0), (6.0, 3.0), (6.0, 5.0), (3.0, 5.0)]], [fill((1.0, 0.5), 4)]),
            ("hole grown, skew axes", [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)],
             [:continuous, :discontinuous, :continuous, :discontinuous], [(cosd(20), sind(20)), (-sind(20), cosd(20))],
             fill((0.0, 0.0), 4), [[(3.0, 3.0), (6.0, 3.0), (6.0, 5.0), (3.0, 5.0)]],
             [[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]]),
        ]
        # Same nodes at ±h (checked), so the differences are of the same piecewise-linear
        # profile: they agree to difference accuracy, as on the rectangles, even where the
        # profile is only within 1e-4 of its peak of the true load.
        worst = _sst_check(xy, d, types, ax; holes = holes, dholes = dholes)
        @info "G5c $name" axes = length(ax) worst
        # Against the true load, through its total: the true split carries the net area
        # (less unsupported zones) exactly, the profile to within its tolerance, 1e-4 of
        # its peak times the edge lengths. The derivative of that interpolation error has
        # no proven bound; the seeds' total must match d(area) to 1e-3 of the area's scale,
        # ten times the value's relative bound.
        ns, beams, split = _sst_split(xy, types, ax; holes = holes)
        seeds = _sst_tangent(ns, beams, split, xy, d, types, ax; holes = holes, dholes = dholes)
        ε = ForwardDiff.Dual{:sst}(0.0, 1.0)
        area(P) = abs(sum(P[i][1] * P[mod1(i + 1, length(P))][2] - P[mod1(i + 1, length(P))][1] * P[i][2]
                          for i in eachindex(P)) / 2)
        dual(P, dP) = [(p[1] + ε * q[1], p[2] + ε * q[2]) for (p, q) in zip(P, dP)]
        dA = ForwardDiff.partials(area(dual(xy, d)) - sum(area(dual(H, dH)) for (H, dH) in zip(holes, dholes); init = 0.0), 1)
        dnode(n) = d[findfirst(x -> x === n, ns)]
        dT = sum(_sst_fun_tangent(l, s, dnode)[1] for (l, s) in seeds if l isa TributaryLoad)
        @test isempty(split.node_loads)
        @test abs(dT - dA) <= 1e-3 * area(xy)
        @info "G5c $name total" axes = length(ax) dT dA rel = abs(dT - dA) / area(xy)
    end

    @testset "zone node loads: $name" for (name, xy, types, ax, d) in [
            ("corner L, outer corner", [(6.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0), (0.0, 6.0), (6.0, 6.0)],
             [:free, :free, :free, :free, :discontinuous, :discontinuous], XY,
             [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)]),
            ("corner L, inner corner", [(6.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0), (0.0, 6.0), (6.0, 6.0)],
             [:free, :free, :free, :free, :discontinuous, :discontinuous], XY,
             [(0.5, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.5), (0.5, 0.5)]),
            ("past both ends", [(-1.5, 0.0), (0.0, 0.0), (6.0, 0.0), (7.5, 0.0), (7.5, 2.0), (-1.5, 2.0)],
             [:free, :discontinuous, :free, :free, :free, :free], XY,
             [(-1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.3), (-1.0, 0.3)]),
        ]
        # Zones are exact polygon integrals and the moment arm ends at the seeded node.
        ns, beams, split = _sst_split(xy, types, ax)
        @test !isempty(split.node_loads)
        worst = _sst_check(xy, d, types, ax)
        @info "G5c zones $name" worst
        seeds = _sst_tangent(ns, beams, split, xy, d, types, ax)
        @test all(any(s -> s.first === l, seeds) for l in split.node_loads)
    end

    @testset "refusals" begin
        xy = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
        d = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)]
        types = fill(:discontinuous, 4)
        ns, beams, split = _sst_split(xy, types, XY)
        msg(f) = try
            f(); ""
        catch e
            e isa ArgumentError ? sprint(showerror, e) : rethrow()
        end
        # A vertex moved without its beam-end node: named by edge and vertex.
        m1 = msg(() -> strip_split_tangent(split, xy, d, beams, XY, types))
        @test occursin("edge 1", m1) && occursin("vertex 2", m1) && occursin("off its beam's end", m1)
        nodes = [ns[i] => (d[i][1], d[i][2], 0.0) for i in 1:4]
        nodes[3] = ns[3] => (1.0 + 1e-9, 0.0, 0.0)
        @test occursin("vertex 3", msg(() -> strip_split_tangent(split, xy, d, beams, XY, types; nodes = nodes)))
        # A split from other arguments (another pressure is fine, another axis set is not).
        good = [ns[i] => (d[i][1], d[i][2], 0.0) for i in 1:4]
        @test occursin("was not built", msg(() -> strip_split_tangent(split, xy, d, beams, X, types; nodes = good)))
        @test msg(() -> strip_split_tangent(strip_split(xy, beams, XY, types, 1.0), xy, d, beams, XY, types; nodes = good)) == ""
        @test occursin("doutline has 3", msg(() -> strip_split_tangent(split, xy, d[1:3], beams, XY, types; nodes = good)))
        @test occursin("finite", msg(() -> strip_split_tangent(split, xy, [(NaN, 0.0); d[2:4]], beams, XY, types; nodes = good)))
        # A seed that changes the split's topology (critic probe, G5c F1): one corner of the
        # rectangle moved, turning an edge off an axis. The derivative is one-sided (one axis,
        # corner up: edge 2's total 1.5 forward, 3.0 backward), so it throws, naming the edge.
        for (ax, dc, edge) in ((X, (0.0, 1.0), "edge 3"), (Y, (1.0, 0.0), "edge 2"), (XY, (0.0, 1.0), "edge 3"),
                               (XY, (1.0, 0.0), "edge 2"))
            dd = [(0.0, 0.0), (0.0, 0.0), dc, (0.0, 0.0)]
            tt = fill(:continuous, 4)
            nsx, bx, sx = _sst_split(xy, tt, ax)
            mt = msg(() -> _sst_tangent(nsx, bx, sx, xy, dd, tt, ax))
            @test occursin(edge, mt) && occursin("topology changes", mt) && occursin("vertex 3 of the outline", mt)
        end
        # Two vertices on one strip line that are not an edge: a U whose two arm tops share
        # y = 10; raising one arm (its top edge rigidly) splits that band line.
        xl = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (6.0, 10.0), (6.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)]
        tl = fill(:discontinuous, 8)
        dl = [i in (3, 4) ? (0.0, 1.0) : (0.0, 0.0) for i in 1:8]
        nsl, bl, sl = _sst_split(xl, tl, X)
        ml = msg(() -> _sst_tangent(nsl, bl, sl, xl, dl, tl, X))
        @test occursin("topology changes", ml) && occursin("vertex 4 of the outline and vertex 7", ml) && !occursin("runs along", ml)
        # The same with the arm tops 1e-7 m apart: within the split's length tolerance the
        # split merges their band lines (A-47 3b-6), so they are tied and the seed is refused.
        xm = [(x, y == 10.0 && x >= 6.0 ? 10.0 + 1e-7 : y) for (x, y) in xl]
        nsm, bm, sm = _sst_split(xm, tl, X)
        mm = msg(() -> _sst_tangent(nsm, bm, sm, xm, dl, tl, X))
        @test occursin("topology changes", mm) && occursin("vertex 8 of the outline and vertex 3", mm)
        @test occursin("dholes", msg(() -> strip_split_tangent(split, xy, d, beams, XY, types; nodes = good,
                                                               holes = [[(2.0, 1.0), (3.0, 1.0), (3.0, 2.0)]])))
    end
end
