using Asap
using Test
using Unitful

# Register A-31: an AreaLoad's pressure acts per TRUE (sloped) area (user decision,
# 3 Dec 2026). Its tributary split onto frame elements used plan coordinates, so on
# a roof 8 m in plan by 6 m rising 4 m the beams took 257.7 kN at 5 kPa: neither
# p·A_true = 268.3 kN nor p·A_plan = 240.0 kN. The plan skeleton was stretched onto
# the sloped beams (ramps of 3·√80/8 = 3.354 m) while depths stayed plan depths.
# The split is now made in the slab's own plane.
#
# Hand values: the sloped panel is a rectangle Ls × 6 m in its plane, Ls = √(8² + 4²)
# = √80 m, A_true = 6√80 m². Its two-way split is that of the same rectangle laid
# flat: the 6 m edges a triangle of depth 3 m, the Ls edges a trapezoid of depth 3 m
# with 3 m ramps.

const _A31_SEC = Section(0.012u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
_a31_node(p) = Node([p[1] * u"m", p[2] * u"m", p[3] * u"m"], :fixed)

"""Quadrilateral panel on corners `P` (4 points, in order): four edge beams, fixed
corners, and four shells meeting at the centroid."""
function _a31_panel(P; pressure = 5000.0, direction = (0.0, 0.0, -1.0), axis = nothing)
    c = [_a31_node(p) for p in P]
    ctr = _a31_node(ntuple(k -> sum(p[k] for p in P) / 4, 3))
    beams = [Element(c[i], c[mod1(i + 1, 4)], _A31_SEC; release = :freefree) for i in 1:4]
    shells = [ShellTri3((c[i], c[mod1(i + 1, 4)], ctr), 0.2u"m", 30e9u"Pa", 0.2; ρ = 0.0) for i in 1:4]
    al = AreaLoad(shells, pressure * u"Pa"; distribute_to = beams, direction = direction, axis = axis)
    model = FrameModel(c, beams, Asap.AbstractLoad[al])
    return model, al, beams, shells
end

"""True length (m) of a frame element from its nodes (valid before processing)."""
_a31_length(el) = sqrt(sum(abs2, el.nodeEnd.position .- el.nodeStart.position))

"""Integrated load magnitude (N) of a TributaryLoad over its element's true length."""
function _a31_resultant(t)
    L = _a31_length(t.element)
    w = Asap.intensities(t)
    s = t.positions
    return sum(0.5 * (w[i] + w[i + 1]) * (s[i + 1] - s[i]) * L for i in 1:length(s) - 1)
end

"""A beam's profile in local coordinates: (distance from its start node in m, depth in m)."""
_a31_profile(t) = (t.positions .* _a31_length(t.element), copy(t.widths))

"""
Largest depth difference (m) of two piecewise-linear profiles over one beam. Both are
linear between consecutive points of the union of their breakpoints (merged within
1e-9 m), so they are equal when they agree at 1/3 and 2/3 of every such interval;
duplicated breakpoints (steps or zero-length pieces) do not matter.
"""
function _a31_profile_gap(prof, ref)
    (s, w), (r, v) = prof, ref
    xs = sort!(vcat(s, r))
    knots = [xs[1]]
    for x in xs
        x - knots[end] > 1e-9 && push!(knots, x)
    end
    gap = 0.0
    for i in 1:length(knots) - 1, f in (1 / 3, 2 / 3)
        x = knots[i] + f * (knots[i + 1] - knots[i])
        gap = max(gap, abs(Asap._profile_limit(s, w, x, true) - Asap._profile_limit(r, v, x, true)))
    end
    return gap
end

const _A31_ROOF = [(0.0, 0.0, 0.0), (8.0, 0.0, 4.0), (8.0, 6.0, 4.0), (0.0, 6.0, 0.0)]

@testset "AreaLoad on an inclined slab: pressure per true area (A-31)" begin
    p = 5000.0
    Ls = sqrt(80.0)
    A_true = 6.0 * Ls

    @testset "inclined roof: the beams take p·A_true" begin
        model, al, beams, _ = _a31_panel(_A31_ROOF; pressure = p)
        solve!(model)
        assert_equilibrium(model)
        @test sum(_a31_resultant, al._tributary_loads) ≈ p * A_true rtol = 1e-12
        @test sum(model.reactions[3:6:end]) ≈ p * A_true rtol = 1e-12
    end

    @testset "per-beam profiles equal the same panel laid flat" begin
        # Sloped panels: the roof above, and the same roof turned 30° about z (its
        # slope then runs skew to the plan axes). The flat panel has the same true
        # dimensions, corners in the same order.
        θ = π / 6
        rot(q) = (cos(θ) * q[1] - sin(θ) * q[2], sin(θ) * q[1] + cos(θ) * q[2], q[3])
        flat = [(0.0, 0.0, 0.0), (Ls, 0.0, 0.0), (Ls, 6.0, 0.0), (0.0, 6.0, 0.0)]
        _, alf, beamsf, _ = _a31_panel(flat; pressure = p)
        reff = Asap._tributary_split!(alf)
        for P in (_A31_ROOF, rot.(_A31_ROOF))
            _, al, beams, _ = _a31_panel(P; pressure = p)
            tribs = Asap._tributary_split!(al)
            @test length(tribs) == length(reff) == 4
            for (t, tf) in zip(tribs, reff)
                @test findfirst(x -> x === t.element, beams) == findfirst(x -> x === tf.element, beamsf)
                @test _a31_length(t.element) ≈ _a31_length(tf.element) rtol = 1e-14
                @test _a31_profile_gap(_a31_profile(t), _a31_profile(tf)) <= 1e-12
            end
            # Hand values: the Ls edges carry a trapezoid of depth 3 m with 3 m ramps.
            s, w = _a31_profile(tribs[1])
            @test maximum(w) ≈ 3.0 atol = 1e-12
            @test s[findfirst(x -> x > 3.0 - 1e-9, w)] ≈ 3.0 atol = 1e-12
            @test s[findlast(x -> x > 3.0 - 1e-9, w)] ≈ Ls - 3.0 atol = 1e-12
        end
    end

    @testset "interior beam on an inclined slab" begin
        # A level joist at mid-slope (plan x = 4, z = 2) splits the roof into two
        # Ls/2 × 6 panels; each sums to p·A_true/2 and the total is p·A_true.
        P = _A31_ROOF
        c = [_a31_node(q) for q in P]
        m1, m2 = _a31_node((4.0, 0.0, 2.0)), _a31_node((4.0, 6.0, 2.0))
        cs, cn = _a31_node((2.0, 3.0, 1.0)), _a31_node((6.0, 3.0, 3.0))
        beams = [Element(c[1], m1, _A31_SEC), Element(m1, c[2], _A31_SEC), Element(c[2], c[3], _A31_SEC),
                 Element(c[3], m2, _A31_SEC), Element(m2, c[4], _A31_SEC), Element(c[4], c[1], _A31_SEC)]
        joist = Element(m1, m2, _A31_SEC)
        tri(a, b, d) = ShellTri3((a, b, d), 0.2u"m", 30e9u"Pa", 0.2; ρ = 0.0)
        shells = [tri(c[1], m1, cs), tri(m1, m2, cs), tri(m2, c[4], cs), tri(c[4], c[1], cs),
                  tri(m1, c[2], cn), tri(c[2], c[3], cn), tri(c[3], m2, cn), tri(m2, m1, cn)]
        al = AreaLoad(shells, p * u"Pa"; distribute_to = [beams; joist], interior_beams = [joist])
        tribs = Asap._tributary_split!(al)
        @test sum(_a31_resultant, tribs) ≈ p * A_true rtol = 1e-12
        # Each half panel is a = Ls/2 = √20 (along the slope) by 6 m; a < 6, so its
        # 6 m edges (the joist among them) take a trapezoid of depth h = a/2 = √5 with
        # ramps h, area h (6 - h). The joist takes one from each side.
        h = sqrt(5.0)
        tj = only(t for t in tribs if t.element === joist)
        @test _a31_resultant(tj) ≈ p * 2h * (6.0 - h) rtol = 1e-12
    end

    @testset "level slab: the plan split, unchanged" begin
        # A level slab keeps plan coordinates exactly: the same split bit for bit at
        # any elevation, and beams off the slab's level are still matched in plan.
        lvl(z) = [(0.0, 0.0, z), (8.0, 0.0, z), (8.0, 6.0, z), (0.0, 6.0, z)]
        _, al0, _, _ = _a31_panel(lvl(0.0); pressure = p)
        _, al3, _, _ = _a31_panel(lvl(3.0); pressure = p)
        t0, t3 = Asap._tributary_split!(al0), Asap._tributary_split!(al3)
        @test [t.positions for t in t0] == [t.positions for t in t3]
        @test [t.widths for t in t0] == [t.widths for t in t3]
        _, _, _, shells3 = _a31_panel(lvl(3.0); pressure = p)
        cb = [_a31_node(q) for q in lvl(2.7)]
        beams_below = [Element(cb[i], cb[mod1(i + 1, 4)], _A31_SEC) for i in 1:4]
        tb = Asap._shell_to_tributary_loads(shells3, beams_below, p)
        @test [t.positions for t in tb] == [t.positions for t in t0]
        @test [t.widths for t in tb] == [t.widths for t in t0]
        @test sum(_a31_resultant, t0) ≈ p * 48.0 rtol = 1e-12
    end

    @testset "oblique load direction on the inclined roof" begin
        d = (1.0, 0.0, -1.0) ./ sqrt(2.0)
        model, al, _, _ = _a31_panel(_A31_ROOF; pressure = p, direction = (1.0, 0.0, -1.0))
        solve!(model)
        assert_equilibrium(model)
        F = sum(_a31_resultant, al._tributary_loads)
        @test F ≈ p * A_true rtol = 1e-12
        @test all(t -> all(t.direction .≈ d), al._tributary_loads)
        R = (sum(model.reactions[1:6:end]), sum(model.reactions[2:6:end]), sum(model.reactions[3:6:end]))
        @test R[1] ≈ -p * A_true * d[1] rtol = 1e-12
        @test abs(R[2]) <= 1e-9 * p * A_true
        @test R[3] ≈ -p * A_true * d[3] rtol = 1e-12
    end

    @testset "fails loudly" begin
        # Shells of one split not coplanar (a gable: two slopes in one AreaLoad).
        a, b = _a31_node((0.0, 0.0, 0.0)), _a31_node((4.0, 0.0, 2.0))
        cc, dd = _a31_node((8.0, 0.0, 0.0)), _a31_node((4.0, 6.0, 2.0))
        e, f = _a31_node((0.0, 6.0, 0.0)), _a31_node((8.0, 6.0, 0.0))
        tri(x, y, z) = ShellTri3((x, y, z), 0.2u"m", 30e9u"Pa", 0.2; ρ = 0.0)
        gable = [tri(a, b, dd), tri(a, dd, e), tri(b, cc, f), tri(b, f, dd)]
        edge = [Element(a, cc, _A31_SEC), Element(cc, f, _A31_SEC), Element(f, e, _A31_SEC), Element(e, a, _A31_SEC)]
        @test_throws ArgumentError Asap._shell_to_tributary_loads(gable, edge, p)
        # A one-way plan axis has no defined direction in an inclined plane.
        @test_throws ArgumentError _a31_panel(_A31_ROOF; pressure = p, axis = (1.0, 0.0))[1] |> solve!
        # A beam off the inclined slab's plane.
        _, _, beams, shells = _a31_panel(_A31_ROOF; pressure = p)
        low = [_a31_node((q[1], q[2], q[3] - 0.3)) for q in _A31_ROOF]
        off = [Element(low[i], low[mod1(i + 1, 4)], _A31_SEC) for i in 1:4]
        @test_throws ArgumentError Asap._shell_to_tributary_loads(shells, off, p)
    end
end
