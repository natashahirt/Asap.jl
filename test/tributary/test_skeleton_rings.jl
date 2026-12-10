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

"""
One floor given one way (loops as listed, rotated by `θ`), against the
reference at `npts` sampled points: no throw, the areas sum to the net floor,
and each point lies in the face of its reference edge only. `free` are free
openings: they emit no front, so the reference is the floor with the beam
rings alone, sampled outside every opening; a face's area is its polygon less
its part in the free openings.
"""
function _sr_check_one(outer, rings; θ = 0.0, free = Vector{NTuple{2,Float64}}[], npts = 300, seed = 1)
    o = Asap._ensure_ccw(outer)
    rs = [reverse(Asap._ensure_ccw(r)) for r in rings]
    E = vcat(_sr_edges(o), [_sr_edges(r) for r in rs]...)
    rng = MersenneTwister(seed)
    (xl, xh), (yl, yh) = extrema(first.(o)), extrema(last.(o))
    P, F = NTuple{2,Float64}[], Int[]
    while length(P) < npts
        p = (xl + rand(rng) * (xh - xl), yl + rand(rng) * (yh - yl))
        Asap._point_in_polygon(p, o) || continue
        any(Asap._point_in_polygon(p, r) for r in vcat(rs, free)) && continue
        k, gap = _sr_ref_face(p, E)
        gap < 1e-6 && continue
        push!(P, p)
        push!(F, k)
    end
    rot(l) = [_sr_rot(q, θ) for q in l]
    O, R, H = rot(o), [rot(r) for r in rs], [rot(h) for h in free]
    tribs = get_tributary_polygons_isotropic(O; holes = vcat(R, H),
        hole_supports = vcat(fill(true, length(R)), fill(false, length(H))))
    EO = vcat(_sr_edges(O), [_sr_edges(r) for r in R]...)
    floor = Asap._net_area(O, Vector{NTuple{2,Float64}}[R; H])
    # Loops closer than ε touch: the merge moves the area by at most ε times
    # the boundary length (`_GEOM_RTOL`).
    ε = Asap._geom_length_tol(vcat([O], R, H))
    bl = sum(hypot((b .- a)...) for l in vcat([O], R, H) for (a, b) in _sr_edges(l))
    @test abs(sum(t.area for t in tribs) - floor) <= max(1e-9 * floor, ε * bl)
    faces = Dict(t.local_edge_idx => Asap.vertices(t, EO[t.local_edge_idx]...) for t in tribs)
    bad = 0
    for (p, f) in zip(P, F)
        pr = _sr_rot(p, θ)
        hits = [k for (k, fc) in faces if length(fc) >= 3 && Asap._point_in_polygon(pr, fc)]
        hits == [f] || (bad += 1)
    end
    @test bad == 0
    return nothing
end

"""`N` axis-aligned rectangles of random size and position, at least `gap` apart, in a `W × H` bay."""
function _sr_many(seed, N, W, H; gap = 0.1)
    rng = MersenneTwister(seed)
    boxes = NTuple{4,Float64}[]
    while length(boxes) < N
        w, h = 0.4 + 1.5rand(rng), 0.4 + 1.5rand(rng)
        x, y = 0.2 + (W - w - 0.4)rand(rng), 0.2 + (H - h - 0.4)rand(rng)
        r = (x, y, x + w, y + h)
        any(q -> !(r[3] + gap <= q[1] || q[3] + gap <= r[1] ||
                   r[4] + gap <= q[2] || q[4] + gap <= r[2]), boxes) && continue
        push!(boxes, r)
    end
    return [_sr_sq(b...) for b in boxes]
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

    # Fix round (critic of f0f6a56). Each set failed at f0f6a56.
    @testset "many rings, rotated: spikes dropped, no event limit" begin
        # A split whose piece runs back along the edge it split leaves a spike
        # (a reversal); it is dropped with its contact arc, as in the
        # one-front skeleton. Without that the front split and re-joined at
        # t = 0 forever (and an event limit of 200 stopped large floors).
        for (seed, N, W, H) in ((9105, 5, 20.0, 12.0), (9120, 20, 30.0, 20.0),
                                (9150, 50, 40.0, 30.0)), θ in (0.0, 0.3, 1.1)
            _sr_check_one(_sr_sq(0.0, 0.0, W, H), _sr_many(seed, N, W, H); θ = θ)
        end
        _sr_check_one(_sr_sq(0.0, 0.0, 80.0, 60.0), _sr_many(9200, 200, 80.0, 60.0); θ = 1.1)
        # L rings in L and U bays, rotated.
        Lr(x, y, w, h, a, b) = [(x, y), (x + w, y), (x + w, y + b), (x + a, y + b), (x + a, y + h), (x, y + h)]
        U = [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (14.0, 12.0), (14.0, 5.0), (6.0, 5.0), (6.0, 12.0), (0.0, 12.0)]
        for θ in (0.0, 0.3, 1.1)
            _sr_check_one(U, [Lr(1.0, 1.0, 3.0, 3.0, 1.2, 1.4), _sr_sq(15.0, 6.0, 18.0, 8.5),
                              Lr(8.0, 0.5, 4.0, 3.5, 1.0, 1.5)]; θ = θ)
            _sr_check_one(_SR_L, [Lr(1.0, 1.0, 3.0, 3.0, 1.2, 1.4), Lr(7.0, 1.0, 3.5, 3.0, 2.0, 1.0),
                                  _sr_sq(1.0, 7.0, 4.0, 10.0)]; θ = θ)
        end
        # A 15 × 15 grid of rings of slightly different sizes (no event exactly
        # simultaneous): 225 rings.
        n = 15
        _sr_check_one(_sr_sq(0.0, 0.0, 3.0n, 3.0n),
            [_sr_sq(3.0i + 0.5, 3.0j + 0.5, 3.0i + 1.5 + 0.01i, 3.0j + 1.6 + 0.013j) for i in 0:n-1 for j in 0:n-1])
    end

    @testset "two touching L rings enclosing a slab island" begin
        P1 = [(2.0, 2.0), (8.0, 2.0), (8.0, 3.0), (3.0, 3.0), (3.0, 7.0), (2.0, 7.0)]
        P2 = [(8.0, 2.0), (9.0, 2.0), (9.0, 8.0), (2.0, 8.0), (2.0, 7.0), (8.0, 7.0)]
        for θ in (0.0, 0.3, 1.1)
            _sr_check_one(_sr_sq(0.0, 0.0, 10.0, 10.0), [P1, P2]; θ = θ)
        end
    end

    @testset "gaps around ε: every vertex is in contact or an event" begin
        # Gap g = m ε between rings, and between a ring and the bay: edge to
        # edge, offset, corner to corner (contact or event at a corner, where
        # a vertex up to √2 ε from it is in contact), three in a row.
        ε = Asap._GEOM_RTOL * hypot(20, 12)
        for m in (0.1, 0.5, 0.9, 1.0, 1.1, 1.3, 1.5, 2.0, 10.0, 1000.0), θ in (0.0, 0.3)
            g = m * ε
            for rings in ([_sr_sq(3.0, 3.0, 7.0, 7.0), _sr_sq(7.0 + g, 3.0, 11.0, 7.0)],
                          [_sr_sq(3.0, 3.0, 7.0, 7.0), _sr_sq(7.0 + g, 4.5, 11.0, 9.0)],
                          [_sr_sq(3.0, 3.0, 7.0, 7.0), _sr_sq(7.0 + g, 7.0 + g, 11.0, 10.0)],
                          [_sr_sq(g, 3.0, 4.0, 7.0), _sr_sq(8.0, 3.0, 11.0, 7.0)],
                          [_sr_sq(3.0, 3.0, 7.0, 7.0), _sr_sq(7.0 + g, 3.0, 11.0, 7.0),
                           _sr_sq(11.0 + 2g, 2.0, 14.0, 6.0)])
                _sr_check_one(_sr_sq(0.0, 0.0, 20.0, 12.0), rings; θ = θ)
            end
        end
    end

    @testset "free openings cut ring faces as they cut outer faces" begin
        # A free opening next to a ring lies in the ring's swept face; that
        # face loses its part in the opening (the sum was 96 on a 92 m² floor).
        B = _sr_sq(0.0, 0.0, 10.0, 10.0)
        for θ in (0.0, 0.3)
            _sr_check_one(B, [_sr_sq(4.0, 2.0, 6.0, 4.0)]; free = [_sr_sq(2.0, 2.0, 4.0, 4.0)], θ = θ)
            _sr_check_one(B, [_sr_sq(4.0, 2.0, 6.0, 4.0)]; free = [_sr_sq(2.0, 2.0, 3.9, 4.0)], θ = θ)
            _sr_check_one(B, [_sr_sq(4.0, 2.0, 6.0, 4.0), _sr_sq(6.5, 6.0, 8.5, 8.0)];
                          free = [_sr_sq(2.0, 5.0, 5.0, 6.0)], θ = θ)
        end
    end

    @testset "a ring along whole bay edges" begin
        # The ring lies along two bay edges from the start: those edges take
        # no slab (empty faces), the rest is the 5 × 5 square.
        B = _sr_sq(0.0, 0.0, 10.0, 10.0)
        Lring = [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (5.0, 5.0), (5.0, 10.0), (0.0, 10.0)]
        for θ in (0.0, 0.3)
            _sr_check_one(B, [Lring]; θ = θ)
        end
        # A ring filling the bay leaves every face empty, as a free opening
        # filling it does (test_tributary_balance.jl).
        @test all(t -> t.area == 0.0, get_tributary_polygons_isotropic(B; holes = [B], hole_supports = [true]))
        # A face with fewer than 3 vertices is empty only if every arc of it
        # lies within ε of its edge; any other such face still throws.
        ε = 1e-6
        a, b = (0.0, 0.0), (10.0, 0.0)
        dcel = Asap.DCEL()
        reg = Asap.VertexRegistry(dcel; tol = ε)
        Asap._record_skeleton_arc!(dcel, reg, a, (5.0, 0.5ε), 1, 2)
        Asap._record_skeleton_arc!(dcel, reg, (5.0, 0.5ε), b, 1, 3)
        @test Asap._face_on_edge(dcel, 1, a, b, ε)
        Asap._record_skeleton_arc!(dcel, reg, b, (5.0, 2ε), 1, 4)          # 2ε off the edge
        @test !Asap._face_on_edge(dcel, 1, a, b, ε)
        @test !Asap._face_on_edge(dcel, 2, (0.0, 1.0), (10.0, 1.0), ε)   # another edge
        # A slab tooth narrower than about 2ε: the faces of its two sides lie
        # within ε of their edges and are empty, so the floor loses at most the
        # tooth's own area (½ · 2e-6 · 4 m²), with a ring in the bay as without.
        tooth = [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (7.000002, 12.0), (7.0, 16.0), (7.0, 12.0), (0.0, 12.0)]
        for rings in (Vector{NTuple{2,Float64}}[], [_sr_sq(3.0, 3.0, 5.0, 5.0)])
            tribs = get_tributary_polygons_isotropic(tooth; holes = rings,
                                                     hole_supports = fill(true, length(rings)))
            floor = abs(_sr_sarea(tooth)) - sum((abs(_sr_sarea(r)) for r in rings); init = 0.0)
            @test abs(sum(t.area for t in tribs) - floor) <= 4e-6 + 1e-12 * floor
        end
    end

    @testset "near-parallel ring edges: joined, or refused as overlapping" begin
        # Two rings sharing the line x = 7, the second turned about (7, 3) by
        # δ: for δ > 0 its top end crosses into the first by 4δ. The openings
        # check takes contact as the wavefronts do (a whole piece within ε),
        # so each such tilt is either joined (balance holds) or refused as an
        # overlap, never left to the propagation (ε ≈ 2.3e-6 m).
        B = _sr_sq(0.0, 0.0, 20.0, 12.0)
        A0 = _sr_sq(3.0, 3.0, 7.0, 7.0)
        rot(l, δ) = [(7.0 + cos(δ) * (p[1] - 7.0) - sin(δ) * (p[2] - 3.0),
                      3.0 + sin(δ) * (p[1] - 7.0) + cos(δ) * (p[2] - 3.0)) for p in l]
        outcome(δ) = try
            rings = [A0, rot(_sr_sq(7.0, 3.0, 10.0, 7.0), δ)]
            tribs = get_tributary_polygons_isotropic(B; holes = rings, hole_supports = [true, true])
            abs(sum(t.area for t in tribs) - (240.0 - 16.0 - 12.0)) < 1e-4 ? :joined : :wrong
        catch e
            e isa ArgumentError && occursin("openings 1 and 2 overlap", e.msg) ? :refused :
                (e isa ErrorException && occursin("straight skeleton", e.msg) ? :skeleton_error : e)
        end
        n_join = n_refuse = 0
        for δ in [collect(-5e-7:2e-8:1.2e-6); 1e-5; 1e-4]
            o = outcome(δ)
            @test o in (:joined, :refused)
            n_join += o === :joined
            n_refuse += o === :refused
            δ >= 1e-5 && @test o === :refused
            δ <= 0 && @test o === :joined
        end
        @test n_join > 0 && n_refuse > 0
        # δ < 0 opens a slab sliver of angle |δ| between the rings, 4|δ| wide
        # at its open end. Every tilt is joined, the sliver turned about
        # either end of the shared line and the floor rotated: the areas sum
        # to the floor within the sliver's own area, ½ · 4 · 4|δ| = 8|δ| (a
        # sliver under ε wide is contact and its slab is not assigned; a wider
        # one is closed by events). Before the fix a sliver between about ε and
        # 1.3 ε wide threw.
        rotc(l, c, δ) = [(c[1] + cos(δ) * (p[1] - c[1]) - sin(δ) * (p[2] - c[2]),
                          c[2] + sin(δ) * (p[1] - c[1]) + cos(δ) * (p[2] - c[2])) for p in l]
        for c in ((7.0, 3.0), (7.0, 7.0)), θ in (0.0, 0.3),
            δ in [-1e-4; -1e-5; collect(-1.4e-6:2e-8:-3e-7)]
            rings = [[_sr_rot(p, θ) for p in r] for r in
                     (A0, rotc(_sr_sq(7.0, 3.0, 10.0, 7.0), c, c[2] == 3.0 ? δ : -δ))]
            tribs = get_tributary_polygons_isotropic([_sr_rot(p, θ) for p in B]; holes = rings,
                                                     hole_supports = [true, true])
            @test abs(sum(t.area for t in tribs) - 212.0) <= 8 * abs(δ) + 1e-12 * 212.0
        end
        @test outcome(-6.5e-7) === :joined
    end

    @testset "skew bay, two rings side by side: channel faces at hand value" begin
        # Critic case C558: rings 2.86 and 2.22 m wide, 1.86 m apart, the second
        # off true by up to d ≈ 6e-6 m. Each channel edge (length L) takes a
        # trapezoid to the mid-line h = gap/2 with 45° ends: (L + h)·h. With the
        # event window at ε/2 a sliver tip ran past an earlier event and the base
        # gave 4.630/4.650 m² (θ = 3.39) or threw (θ = 0.7). Moving ring 2's
        # vertices by d moves each face by at most d·(L + 2h).
        O = [(-0.06475636217092344, 0.10916289629266475), (14.516580195352157, -0.14013928780132714),
             (14.423160952433566, 15.166322561331501), (-0.06595327505100658, 15.045456367887347)]
        R = [[(4.790840526751626, 3.9842819991534135), (7.650010145056831, 3.9842819991534135),
              (7.650010145056831, 6.779921969061611), (4.790840526751626, 6.779921969061611)],
             [(9.514677740316303, 3.9842819991551153), (11.731733987310818, 3.984284445465871),
              (11.731727817865064, 6.779924415370665), (9.514674655593426, 6.779921969061611)]]
        L = R[1][3][2] - R[1][2][2]
        h = (R[2][1][1] - R[1][2][1]) / 2
        true2 = _sr_sq(R[2][1][1], R[1][1][2], R[2][2][1], R[1][3][2])
        d = maximum(hypot((R[2][k] .- true2[k])...) for k in 1:4)
        for (θ, sc) in ((3.3937573915203147, 0.2578123173771472), (0.0, 1.0), (2.0, 1.0), (0.7, 1.0))
            tf(p) = sc .* _sr_rot(p, θ)
            tribs = get_tributary_polygons_isotropic(tf.(O); holes = [tf.(r) for r in R],
                                                     hole_supports = [true, true])
            a = Dict(t.local_edge_idx => t.area / sc^2 for t in tribs)
            for k in (6, 12)   # ring 1's right edge, ring 2's left edge
                @test a[k] ≈ (L + h) * h atol = d * (L + 2h)
            end
        end
    end

    @testset "slab features between ε and 2ε wide close" begin
        # A slab tooth, and the slab between two openings side by side or one
        # above the other, of width w = k·ε and length 4 m, rotated and
        # scaled. Nothing throws, every face is simple, the areas sum to the
        # floor within the feature's own area w · 4 (a feature under ε wide
        # is contact and its slab is not assigned), and each face's area is
        # the same in every variant within w · 4 plus the √2 ε · 4 a contact
        # join may move it by ([`Asap._join_contacts`](@ref)). Before the fix
        # a tooth up to about √2 ε wide threw (its side faces, w/2 wide, lost
        # their skeleton vertices to the identity length).
        Bb = _sr_sq(0.0, 0.0, 20.0, 12.0)
        cases = (
            (w -> [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (7.0 + w, 12.0), (7.0 + w, 16.0),
                   (7.0, 16.0), (7.0, 12.0), (0.0, 12.0)], w -> Vector{NTuple{2,Float64}}[], Bool[]),
            (w -> Bb, w -> [_sr_sq(3.0, 3.0, 7.0, 7.0), _sr_sq(7.0 + w, 3.0, 10.0, 7.0)], [true, true]),
            (w -> Bb, w -> [_sr_sq(3.0, 3.0, 7.0, 6.0), _sr_sq(3.0, 6.0 + w, 7.0, 9.0)], [true, true]),
            (w -> Bb, w -> [_sr_sq(3.0, 3.0, 7.0, 7.0), _sr_sq(7.0 + w, 3.0, 10.0, 7.0)], [false, false]),
            (w -> Bb, w -> [_sr_sq(3.0, 3.0, 7.0, 7.0), _sr_sq(7.0 + w, 3.0, 10.0, 7.0)], [true, false]))
        for (mk_outer, mk_holes, sup) in cases, k in (0.5, 0.9, 1.1, 1.3, 1.6, 2.0, 3.0, 10.0)
            ε = Asap._geom_length_tol(vcat([mk_outer(0.0)], mk_holes(0.0)))
            w = k * ε
            outer, holes = mk_outer(w), mk_holes(w)
            floor = abs(_sr_sarea(outer)) - sum((abs(_sr_sarea(h)) for h in holes); init = 0.0)
            ref = nothing
            for θ in (0.0, 0.3), sc in (1.0, 1e-2, 1e3)
                tf(p) = sc .* _sr_rot(p, θ)
                O = tf.(outer)
                H = [tf.(h) for h in holes]
                tribs = isempty(H) ? get_tributary_polygons_isotropic(O) :
                    get_tributary_polygons_isotropic(O; holes = H, hole_supports = sup)
                E = vcat(_sr_edges(O), [_sr_edges(h) for h in H]...)
                for t in tribs
                    f = Asap.vertices(t, E[t.local_edge_idx]...)
                    length(f) >= 3 && @test Asap._check_polygon(f, "face") isa Vector
                end
                areas = [t.area / sc^2 for t in sort(tribs; by = t -> t.local_edge_idx)]
                @test abs(sum(areas) - floor) <= w * 4.0 + 1e-9 * floor
                ref === nothing && (ref = areas)
                @test maximum(abs.(areas .- ref)) <= (w + sqrt(2) * ε) * 4.0 + 1e-9 * floor
            end
        end
    end

    @testset "free openings overlapping only outside the bay are a valid floor" begin
        # The floor is the bay less the openings: two free openings that cross
        # the bay's right edge and overlap only beyond it cut 2 × 2 m² from the
        # right edge's triangle (21 m²); the other edges keep 25 m².
        B = _sr_sq(0.0, 0.0, 10.0, 10.0)
        free = [_sr_sq(8.0, 4.0, 12.0, 6.0), _sr_sq(11.0, 4.0, 13.0, 6.0)]
        tribs = get_tributary_polygons_isotropic(B; holes = free, hole_supports = [false, false])
        @test [t.area for t in sort(tribs; by = t -> t.local_edge_idx)] ≈ [25.0, 21.0, 25.0, 25.0] atol = 1e-9
        for θ in (0.0, 0.3)
            _sr_check_one(B, [_sr_sq(2.0, 2.0, 4.0, 4.0)]; free = free, θ = θ)
        end
        # Overlap inside the bay is still refused, also when the openings
        # cross the bay's edge and overlap on both sides of it.
        refused(h) = try
            get_tributary_polygons_isotropic(B; holes = h, hole_supports = fill(false, length(h)))
            false
        catch e
            e isa ArgumentError && occursin("openings 1 and 2 overlap", e.msg)
        end
        @test refused([_sr_sq(2.0, 2.0, 4.0, 4.0), _sr_sq(3.0, 2.0, 6.0, 4.0)])
        @test refused([_sr_sq(8.0, 4.0, 12.0, 6.0), _sr_sq(9.0, 4.5, 13.0, 5.5)])
    end

end
