# Two-way straight skeleton: any number of beam rings in one bay (register
# A-53(v) item 2). Several fronts can come into contact at one event (two rings
# meeting the outer front together), a ring corner can meet a front corner
# head-on, and loops can touch from the start; every contact is joined before
# time moves on. Openings that overlap, or a ring that crosses or lies outside
# the outer loop, are refused by a geometric test naming the loops.

using Test
using Asap
using Random

_sr_sq(a, b, c, d) = [(a, b), (c, b), (c, d), (a, d)]
_sr_edges(l) = [(l[j], l[mod1(j + 1, length(l))]) for j in eachindex(l)]
_sr_sarea(l) = Asap._polygon_area(l)
_sr_rot(p, θ) = (cos(θ) * p[1] - sin(θ) * p[2], sin(θ) * p[1] + cos(θ) * p[2])
_sr_rotl(l, k) = vcat(l[k:end], l[1:(k - 1)])
# Endpoints rounded to µm (+ 0.0 makes a rounded -0.0 equal 0.0 as a key).
_sr_key(a, b, θ) = Set([round.(_sr_rot(a, -θ); digits = 6) .+ 0.0, round.(_sr_rot(b, -θ); digits = 6) .+ 0.0])

"""
Skeleton of `outer` with beam rings `rings`: a Dict from each edge's endpoint
set (in the frame before the rotation `θ`) to its face polygon, after checking
that every edge has one result, every face is simple with its reported area,
and the areas sum to the floor within `sum_atol`. With `simple = false` (loops
that touch) a face may touch itself: a loop touching an edge cuts that edge's
face in two pieces joined at the contact.
"""
function _sr_faces(outer, rings; θ = 0.0, sum_atol = nothing, simple = true)
    tribs = get_tributary_polygons_isotropic(outer; holes = rings,
                                             hole_supports = fill(true, length(rings)))
    E = vcat(_sr_edges(outer), [_sr_edges(r) for r in rings]...)
    @test sort([t.local_edge_idx for t in tribs]) == collect(eachindex(E))
    floor = abs(_sr_sarea(outer)) - sum(abs(_sr_sarea(r)) for r in rings)
    @test abs(sum(t.area for t in tribs) - floor) <= something(sum_atol, 1e-12 * floor)
    out = Dict{Set{NTuple{2,Float64}}, Tuple{Float64, Vector{NTuple{2,Float64}}}}()
    for t in tribs
        a, b = E[t.local_edge_idx]
        f = Asap.vertices(t, a, b)
        if length(f) >= 3
            simple && @test Asap._check_polygon(f, "face $(t.local_edge_idx)") isa Vector
            @test abs(_sr_sarea(f)) ≈ t.area atol = 1e-9 * floor
        end
        out[_sr_key(a, b, θ)] = (t.area, f)
    end
    return out
end

"""
Every way of giving the same floor: each loop started at each vertex and
walked either way, the whole floor rotated by each of `θs`. Returns
`(θ, outer, rings)` triples.
"""
function _sr_variants(outer, rings; θs = (0.0, 0.3))
    vs = Any[]
    for k in eachindex(outer), fl in (false, true)
        o = _sr_rotl(outer, k)
        push!(vs, (fl ? reverse(o) : o, rings))
    end
    for (ri, r) in enumerate(rings), k in eachindex(r), fl in (false, true)
        rr = copy(rings)
        x = _sr_rotl(r, k)
        rr[ri] = fl ? reverse(x) : x
        push!(vs, (outer, rr))
    end
    return [(θ, [_sr_rot(p, θ) for p in o], [[_sr_rot(p, θ) for p in r] for r in rr])
            for θ in θs for (o, rr) in vs]
end

# Independent reference for floors whose corners are all 90° or 270°: a point
# belongs to the edge whose front reaches it first, the nearest edge (by
# perpendicular distance) among those whose 45° end wedges contain it. Points
# within 1e-6 m of a tie are not sampled.
function _sr_ref_face(p, E)
    best, bi, second = Inf, 0, Inf
    for (k, (a, b)) in enumerate(E)
        L = hypot(b[1] - a[1], b[2] - a[2])
        u = ((b[1] - a[1]) / L, (b[2] - a[2]) / L)
        perp = (p[1] - a[1]) * -u[2] + (p[2] - a[2]) * u[1]
        s = (p[1] - a[1]) * u[1] + (p[2] - a[2]) * u[2]
        ex = s < 0 ? -s : (s > L ? s - L : 0.0)
        (perp > 0 && ex <= perp) || continue
        if perp < best
            second, best, bi = best, perp, k
        else
            second = min(second, perp)
        end
    end
    return bi, second - best
end

"""Sampled points of the floor, each in the face of its reference edge only."""
function _sr_against_reference(outer, rings; npts = 400, seed = 1, simple = true)
    o = Asap._ensure_ccw(outer)
    rs = [reverse(Asap._ensure_ccw(r)) for r in rings]
    E = vcat(_sr_edges(o), [_sr_edges(r) for r in rs]...)
    rng = MersenneTwister(seed)
    (xl, xh), (yl, yh) = extrema(first.(o)), extrema(last.(o))
    P, F = NTuple{2,Float64}[], Int[]
    while length(P) < npts
        p = (xl + rand(rng) * (xh - xl), yl + rand(rng) * (yh - yl))
        Asap._point_in_polygon(p, o) || continue
        any(Asap._point_in_polygon(p, r) for r in rs) && continue
        k, gap = _sr_ref_face(p, E)
        gap < 1e-6 && continue
        push!(P, p)
        push!(F, k)
    end
    keyof = [_sr_key(a, b, 0.0) for (a, b) in E]
    for (θ, O, R) in _sr_variants(outer, rings)
        faces = _sr_faces(O, R; θ = θ, simple = simple)
        bad = 0
        for (p, f) in zip(P, F)
            pr = _sr_rot(p, θ)
            hits = [k for (k, key) in enumerate(keyof)
                    if length(faces[key][2]) >= 3 && Asap._point_in_polygon(pr, faces[key][2])]
            hits == [f] || (bad += 1)
        end
        @test bad == 0
    end
end

const _SR_BAY = _sr_sq(0.0, 0.0, 12.0, 6.0)
const _SR_L = [(0.0, 0.0), (12.0, 0.0), (12.0, 6.0), (6.0, 6.0), (6.0, 12.0), (0.0, 12.0)]
_sr_dia(cx, cy, r) = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]

@testset "Straight skeleton: several beam rings in one bay" begin
    @testset "two rings: hand values per edge, every variant" begin
        # Each half of the bay is a 6 × 6 square around a ring of side
        # s = 6 - 2g, a gap g all round; the bay's mid-line x = 6 is where the
        # two rings' fronts meet. Fronts facing each other meet at g/2.
        # - Short bay side (6): trapezoid of bases 6 and 6 - g, height g/2.
        # - Ring side not facing the other ring: bases s and s + g, height g/2.
        # - Ring side facing the other ring: it runs to x = 6, an s × g
        #   rectangle, plus at each end the triangle of base g and height g/2
        #   cut off by its corner bisector and the bay side's mid-line: s·g + g²/2.
        # - Long bay side (12): the strip of height g/2 cut at 45° at the bay
        #   corners, bases 12 and 12 - g, plus the triangle between the two
        #   rings' facing corners, base g and height g/2: (24 - g)·g/4 + g²/4 = 6g.
        for (g, rings) in ((2.0, [_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(8.0, 2.0, 10.0, 4.0)]),
                           (1.0, [_sr_sq(1.0, 1.0, 5.0, 5.0), _sr_sq(7.0, 1.0, 11.0, 5.0)]))
            s = 6 - 2g
            long = 6g
            short = (12 - g) / 2 * g / 2
            side = (2s + g) / 2 * g / 2
            facing = s * g + g^2 / 2
            # Edges of the bay: bottom, right, top, left. Ring edges in the
            # given order: bottom, right, top, left.
            want = Dict(_sr_key(a, b, 0.0) => w for ((a, b), w) in zip(
                vcat(_sr_edges(_SR_BAY), _sr_edges(rings[1]), _sr_edges(rings[2])),
                [long, short, long, short,
                 side, facing, side, side,
                 side, side, side, facing]))
            @test sum(values(want)) ≈ 72 - 2s^2 atol = 1e-12
            for (θ, O, R) in _sr_variants(_SR_BAY, rings)
                faces = _sr_faces(O, R; θ = θ)
                @test all(abs(faces[k][1] - w) <= 1e-9 for (k, w) in want)
            end
        end
    end

    @testset "many rings, any sizes and positions: reference, no throw" begin
        _sr_against_reference(_sr_sq(0.0, 0.0, 18.0, 6.0),
            [_sr_sq(2.0 + 6i, 2.0, 4.0 + 6i, 4.0) for i in 0:2])                 # three in a row
        _sr_against_reference(_sr_sq(0.0, 0.0, 18.0, 12.0),
            [_sr_sq(1.0 + 6i, 1.0 + 6j, 5.0 + 6i, 5.0 + 6j) for i in 0:2 for j in 0:1])  # 3 × 2 grid
        _sr_against_reference(_SR_BAY, [_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(7.0, 1.0, 11.0, 5.0)])
        _sr_against_reference(_sr_sq(0.0, 0.0, 13.0, 7.0),
            [_sr_sq(1.5, 2.0, 4.0, 3.5), _sr_sq(7.2, 3.1, 10.0, 6.0)])           # off centre
        _sr_against_reference(_SR_L, [_sr_sq(7.0, 2.0, 9.0, 4.0), _sr_sq(2.0, 7.0, 4.0, 9.0)])
        # A ring corner meeting the L's re-entrant corner head-on (threw at
        # 28d161f with one ring), and two rotated squares corner to corner.
        _sr_against_reference(_SR_L, [_sr_sq(3.0, 3.0, 5.0, 5.0)])
        _sr_against_reference(_SR_BAY, [_sr_dia(3.0, 3.0, 1.5), _sr_dia(9.0, 3.0, 1.5)])
        # Five non-overlapping rings of random sizes and positions.
        for seed in 1:3
            rng = MersenneTwister(seed)
            boxes = NTuple{4,Float64}[]
            while length(boxes) < 5
                w, h = 0.5 + 3rand(rng), 0.5 + 3rand(rng)
                x, y = 0.3 + (19.4 - w)rand(rng), 0.3 + (11.4 - h)rand(rng)
                r = (x, y, x + w, y + h)
                any(q -> !(r[3] + 0.2 < q[1] || q[3] + 0.2 < r[1] ||
                           r[4] + 0.2 < q[2] || q[4] + 0.2 < r[2]), boxes) && continue
                push!(boxes, r)
            end
            _sr_against_reference(_sr_sq(0.0, 0.0, 20.0, 12.0), [_sr_sq(b...) for b in boxes])
        end
    end

    @testset "loops that touch are joined from the start" begin
        # The floor is still the outer loop less the openings. A face an
        # opening touches is cut in two at the contact (simple = false).
        _sr_against_reference(_SR_BAY, [_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(4.0, 2.0, 6.0, 4.0)]; simple = false)  # shared edge
        _sr_against_reference(_SR_BAY, [_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(4.0, 3.0, 6.0, 5.0)]; simple = false)  # part of an edge
        _sr_against_reference(_SR_BAY, [_sr_sq(2.0, 1.0, 4.0, 3.0), _sr_sq(4.0, 3.0, 6.0, 5.0)]; simple = false)  # corner to corner
        _sr_against_reference(_SR_BAY, [_sr_sq(0.0, 2.0, 2.0, 4.0)]; simple = false)                            # on the outer edge
        _sr_against_reference(_SR_BAY, [_sr_dia(3.0, 1.5, 1.5)]; simple = false)                                 # corner on the outer edge
        _sr_against_reference(_SR_L, [_sr_sq(4.0, 4.0, 6.0, 6.0)]; simple = false)                               # at the re-entrant corner
        # Rings 1e-6 m apart, closer than ε (1.3e-6 m here), are in contact:
        # no throw, and the 2e-6 m² gap between them is within ε × boundary.
        rings = [_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(4.000001, 2.0, 6.0, 4.0)]
        ε = Asap._geom_length_tol(vcat([_SR_BAY], rings))
        _sr_faces(_SR_BAY, rings; sum_atol = ε * (36 + 16), simple = false)
    end

    @testset "invalid floors are refused, naming the loops" begin
        refused(rings, pattern) = try
            get_tributary_polygons_isotropic(_SR_BAY; holes = rings,
                                             hole_supports = fill(true, length(rings)))
            false
        catch e
            e isa ArgumentError && occursin(pattern, e.msg)
        end
        @test refused([_sr_sq(2.0, 2.0, 5.0, 4.0), _sr_sq(4.0, 2.5, 7.0, 3.5)], "openings 1 and 2 overlap")
        @test refused([_sr_sq(2.0, 1.0, 6.0, 5.0), _sr_sq(3.0, 2.0, 4.0, 3.0)], "openings 1 and 2 overlap")
        @test refused([_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(2.0, 2.0, 4.0, 4.0)], "openings 1 and 2 overlap")
        @test refused([_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(-1.0, 2.0, 1.0, 4.0)],
                      "beam ring (opening 2) crosses or lies outside the outer loop")
        @test refused([_sr_sq(13.0, 2.0, 15.0, 4.0)], "beam ring (opening 1) crosses or lies outside")
        @test refused([_sr_sq(12.0, 2.0, 14.0, 4.0)], "beam ring (opening 1) crosses or lies outside")
        @test refused([[(2.0, 2.0), (4.0, 4.0), (4.0, 2.0), (2.0, 4.0)]], "opening 1 encloses zero area")
        # A free opening overlapping a ring takes area off twice: refused too.
        @test try
            get_tributary_polygons_isotropic(_SR_BAY; holes = [_sr_sq(2.0, 2.0, 5.0, 4.0),
                                             _sr_sq(4.0, 2.5, 7.0, 3.5)], hole_supports = [true, false])
            false
        catch e
            e isa ArgumentError && occursin("openings 1 and 2 overlap", e.msg)
        end
    end

    @testset "jitter: two rings, within a bound proportional to δ" begin
        # Each distinct x and y moved by its own seeded amount in [-δ, δ]. A
        # face's corners are meetings of offset lines and 45° bisectors, which
        # move by at most 2δ, so its area moves by at most 2δ times its
        # perimeter, here below the floor's boundary length B.
        jitter(l, xs, ys, δ, rng) = [(get!(() -> p[1] + δ * (2rand(rng) - 1), xs, p[1]),
                                      get!(() -> p[2] + δ * (2rand(rng) - 1), ys, p[2])) for p in l]
        for rings in ([_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(8.0, 2.0, 10.0, 4.0)],
                      [_sr_sq(1.0, 1.0, 5.0, 5.0), _sr_sq(7.0, 1.0, 11.0, 5.0)])
            base = _sr_faces(_SR_BAY, rings)
            B = 36 + sum(4 * abs(r[2][1] - r[1][1]) for r in rings)
            for δ in (1e-12, 1e-9, 1e-7), seed in 1:5
                rng = MersenneTwister(seed)
                xs, ys = Dict{Float64,Float64}(), Dict{Float64,Float64}()
                O = jitter(_SR_BAY, xs, ys, δ, rng)
                R = [jitter(r, xs, ys, δ, rng) for r in rings]
                tribs = get_tributary_polygons_isotropic(O; holes = R, hole_supports = [true, true])
                E0 = vcat(_sr_edges(_SR_BAY), [_sr_edges(r) for r in rings]...)
                worst = maximum(abs(t.area - base[_sr_key(E0[t.local_edge_idx]..., 0.0)][1])
                                for t in tribs)
                @test worst <= 2δ * B
            end
        end
    end
end
