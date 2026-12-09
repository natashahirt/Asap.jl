using Asap
using Test
using Unitful

# Register A-28: the member loads of an AreaLoad distributed to frame elements
# (its cached TributaryLoads, the ones load assembly applies to P) must reach
# member-force recovery. Before the fix get_elemental_loads skipped AreaLoad (it
# has no `element` field), so a member loaded only through an AreaLoad showed the
# end forces alone: zero moment on a beam between fixed nodes.
#
# Hand calculations (simply supported span L, load w(x) acting on that span):
#   uniform w:                      R = wL/2,  M(L/2) = wL²/8
#   symmetric triangle, peak w0
#   at midspan (two-way short edge): W = w0 L/2, R = W/2 = w0 L/4,
#                                    M(L/2) = R L/2 - (W/2)(L/6) = w0 L²/12
#   symmetric trapezoid, peak w0,
#   ramps of length a at both ends:  W = w0 (L - a), R = W/2,
#                                    M(L/2) = w0 (3L² - 4a²)/24
#     (a = L/2 gives w0 L²/12, the triangle; a = 0 gives w0 L²/8, uniform)
#   fixed-fixed span L, point load P at midspan: end shears P/2,
#                                    M_end = M(L/2) = PL/8 (magnitudes)
# Tributary shapes (straight skeleton / one-way strips, Asap's conversion):
#   two-way 8 × 6 rectangle: long edges a trapezoid of depth 3 m with 3 m
#     ramps, short edges a triangle of depth 3 m at midspan;
#   one-way along y with an interior joist at y = 3 on an 8 × 6 bay: edge
#     joists a uniform 1.5 m strip, the interior joist a uniform 3 m strip,
#     the girders (x = 0, x = 8) nothing.

const _A28_SEC = Section(0.012u"m^2", 200e9u"Pa", 80e9u"Pa", 8e-5u"m^4", 3e-5u"m^4", 2e-6u"m^4", 7850.0u"kg/m^3")
_a28_node(x, y, f = :free) = Node([x * u"m", y * u"m", 3.0u"m"], f)
_a28_shell(a, b, c) = ShellTri3((a, b, c), 0.2u"m", 30e9u"Pa", 0.2; ρ = 0.0)

"""Integrated tributary load (N) of every TributaryLoad on `el` in `loads`."""
function _a28_trib_resultant(el, loads)
    L = el.length
    tot = 0.0
    for t in loads
        t isa TributaryLoad || continue
        w = Asap.intensities(t)
        s = t.positions
        for i in 1:length(s) - 1
            tot += 0.5 * (w[i] + w[i + 1]) * (s[i + 1] - s[i]) * L
        end
    end
    return tot
end

"""Midspan |My|, end |Vy|s and shear jump of `f` (resolution must be odd)."""
function _a28_read(f)
    n = length(f.x)
    @assert isodd(n)
    return (Mmid = abs(f.My[(n + 1) ÷ 2]), V0 = abs(f.Vy[1]), VL = abs(f.Vy[end]),
            jump = abs(f.Vy[1] - f.Vy[end]), Mz = maximum(abs, f.Mz), Vz = maximum(abs, f.Vz))
end

@testset "AreaLoad member loads reach force recovery (A-28)" begin

    @testset "two-way rectangle on simply supported edge beams" begin
        p = 5000.0
        Lx, Ly = 8.0, 6.0
        c = [_a28_node(0.0, 0.0, :fixed), _a28_node(Lx, 0.0, :fixed),
             _a28_node(Lx, Ly, :fixed), _a28_node(0.0, Ly, :fixed)]
        ctr = _a28_node(Lx / 2, Ly / 2)
        # Corners fixed and every beam :freefree, so each beam is a simple span
        # whose end displacements are zero: all of its force comes from its load.
        beams = [Element(c[i], c[mod1(i + 1, 4)], _A28_SEC; release = :freefree) for i in 1:4]
        shells = [_a28_shell(c[i], c[mod1(i + 1, 4)], ctr) for i in 1:4]
        al = AreaLoad(shells, p * u"Pa"; distribute_to = beams)
        model = FrameModel(c, beams, Asap.AbstractLoad[al])
        solve!(model)
        assert_equilibrium(model)

        a = Ly / 2
        w0 = p * a
        expect = Dict(
            # long edges (8 m): trapezoid, depth 3 m, ramps a = 3 m
            1 => (M = w0 * (3Lx^2 - 4a^2) / 24, V = w0 * (Lx - a) / 2),
            3 => (M = w0 * (3Lx^2 - 4a^2) / 24, V = w0 * (Lx - a) / 2),
            # short edges (6 m): triangle, peak w0 at midspan
            2 => (M = w0 * Ly^2 / 12, V = w0 * Ly / 4),
            4 => (M = w0 * Ly^2 / 12, V = w0 * Ly / 4),
        )
        emap = get_elemental_loads(model)
        for (i, el) in enumerate(beams)
            f = _a28_read(ElementInternalForces(el, model; resolution = 41))
            @test f.Mmid ≈ expect[i].M rtol = 1e-9
            @test f.V0 ≈ expect[i].V rtol = 1e-9
            @test f.VL ≈ expect[i].V rtol = 1e-9
            @test f.jump ≈ _a28_trib_resultant(el, emap[el.elementID]) rtol = 1e-9
            @test f.Mz < 1e-6 * expect[i].M && f.Vz < 1e-6 * expect[i].V
        end
        # Every member load the map carries is one assembly applied (same objects).
        @test Set(objectid.(reduce(vcat, emap))) == Set(objectid.(al._tributary_loads))
        @test sum(_a28_trib_resultant(el, emap[el.elementID]) for el in beams) ≈ p * Lx * Ly rtol = 1e-12
    end

    # The A-24 path: one-way slab split along an interior joist whose ends land on
    # outline vertices (the girder mid nodes). The interior joist hangs between two
    # free nodes and is axial-only (:freefree), so before A-28 its recovered moment
    # and shear were exactly zero.
    function oneway_bay(p)
        Lx, Ly = 8.0, 6.0
        c = [_a28_node(0.0, 0.0, :fixed), _a28_node(Lx, 0.0, :fixed),
             _a28_node(Lx, Ly, :fixed), _a28_node(0.0, Ly, :fixed)]
        mE, mW = _a28_node(Lx, Ly / 2), _a28_node(0.0, Ly / 2)
        sS, sN = _a28_node(Lx / 2, Ly / 4), _a28_node(Lx / 2, 3Ly / 4)
        jS = Element(c[1], c[2], _A28_SEC, :edge_joist; release = :freefree)
        jN = Element(c[3], c[4], _A28_SEC, :edge_joist; release = :freefree)
        jI = Element(mW, mE, _A28_SEC, :joist; release = :freefree)
        gE = [Element(c[2], mE, _A28_SEC, :girder), Element(mE, c[3], _A28_SEC, :girder)]
        gW = [Element(c[4], mW, _A28_SEC, :girder), Element(mW, c[1], _A28_SEC, :girder)]
        els = [jS; jN; jI; gE; gW]
        shells = [_a28_shell(c[1], c[2], sS), _a28_shell(c[2], mE, sS), _a28_shell(mE, mW, sS),
                  _a28_shell(mW, c[1], sS), _a28_shell(mW, mE, sN), _a28_shell(mE, c[3], sN),
                  _a28_shell(c[3], c[4], sN), _a28_shell(c[4], mW, sN)]
        al = AreaLoad(shells, p * u"Pa"; distribute_to = els, interior_beams = [jI], axis = (0.0, 1.0))
        model = FrameModel([c; mE; mW], els, Asap.AbstractLoad[al])
        return model, al, (; jS, jN, jI, gE, gW, Lx, Ly)
    end

    @testset "one-way bay, interior joist (A-24 path)" begin
        p = 7200.0
        model, al, g = oneway_bay(p)
        solve!(model)
        assert_equilibrium(model)
        wI, wE = p * g.Ly / 2, p * g.Ly / 4      # interior 3 m strip, edge 1.5 m strips
        for (el, w) in ((g.jI, wI), (g.jS, wE), (g.jN, wE))
            f = _a28_read(ElementInternalForces(el, model; resolution = 41))
            @test f.Mmid ≈ w * g.Lx^2 / 8 rtol = 1e-9
            @test f.V0 ≈ w * g.Lx / 2 rtol = 1e-9
            @test f.VL ≈ w * g.Lx / 2 rtol = 1e-9
        end
        # Girders: no area load (one-way along y), the interior joist's reaction
        # P = wI Lx / 2 at midspan of a 6 m span fixed at both corners and built
        # from two continuous elements. Unchanged by A-28 (the load was already in P).
        P = wI * g.Lx / 2
        emap = get_elemental_loads(model)
        for half in (g.gE..., g.gW...)
            # The conversion gives a touched girder a zero-width load; it carries nothing.
            @test _a28_trib_resultant(half, emap[half.elementID]) == 0.0
            f = ElementInternalForces(half, model; resolution = 41)
            @test abs(f.Vy[1]) ≈ P / 2 rtol = 1e-6
            @test maximum(abs, f.My) ≈ P * g.Ly / 8 rtol = 1e-6
        end
        # Equilibrium on every member: shear jump = its integrated tributary load,
        # and the loads in the map sum to the slab load.
        tot = 0.0
        for el in model.elements
            r = _a28_trib_resultant(el, emap[el.elementID])
            f = _a28_read(ElementInternalForces(el, model; resolution = 41))
            @test f.jump ≈ r atol = 1e-9 * p * g.Lx * g.Ly
            tot += r
        end
        @test tot ≈ p * g.Lx * g.Ly rtol = 1e-12
        @test sum(model.reactions[3:6:end]) ≈ p * g.Lx * g.Ly rtol = 1e-9

        # Displacement recovery uses the same map: simply supported uniform load,
        # δ = 5 w L⁴ / (384 E I) on top of the end settlement (mean of the two girder
        # mid-node deflections).
        D = ElementDisplacements(g.jI, model; resolution = 41)
        ends = 0.5 * (D.uglobal[3, 1] + D.uglobal[3, end])
        E, Ix = 200e9, 8e-5                     # _A28_SEC: gravity bends about the strong axis
        δ = abs(D.uglobal[3, 21] - ends)
        @test δ ≈ 5 * wI * g.Lx^4 / (384 * E * Ix) rtol = 1e-6
    end

    @testset "multi-case map (loads, n) carries the same tributary loads" begin
        p = 7200.0
        model, al, g = oneway_bay(p)
        solve!(model)
        assert_equilibrium(model)
        n = length(model.elements)
        cmap = get_elemental_loads(model.loads, n)
        mmap = get_elemental_loads(model)
        for el in model.elements
            @test map(objectid, cmap[el.elementID]) == map(objectid, mmap[el.elementID])
            a = ElementInternalForces(el, model; resolution = 21)
            b = ElementInternalForces(el, cmap[el.elementID]; resolution = 21)
            @test a.My == b.My && a.Vy == b.Vy
        end
        f = _a28_read(ElementInternalForces(g.jI, cmap[g.jI.elementID]; resolution = 41))
        @test f.Mmid ≈ p * g.Ly / 2 * g.Lx^2 / 8 rtol = 1e-9
        # A pressure change is seen through the same objects. A plain solve! does not
        # re-assemble a processed model, so u and the reactions still belong to p while the
        # loads carry 2p: the equilibrium check fails, as it must (residual p × area).
        al.pressure = 2p
        solve!(model)
        @test_throws r"^AsapAnalysisError \(:equilibrium\)" check_equilibrium(model)
        # Re-assembled (update!), the solve matches the loads.
        update!(model; loads_only = true)
        solve!(model)
        assert_equilibrium(model)
        f2 = _a28_read(ElementInternalForces(g.jI, get_elemental_loads(model.loads, n)[g.jI.elementID]; resolution = 41))
        @test f2.Mmid ≈ 2f.Mmid rtol = 1e-9
    end

    @testset "mixed Model: shells in the model, equilibrium per beam" begin
        # Same layout as the snapshot's trib model: the panel shells are in the model
        # (stiffness) and the AreaLoad goes to the edge beams.
        p = 4000.0
        c = [_a28_node(0.0, 0.0), _a28_node(4.0, 0.0), _a28_node(4.0, 3.0), _a28_node(0.0, 3.0)]
        b = [Node([x * u"m", y * u"m", 0.0u"m"], :fixed) for (x, y) in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))]
        cols = [Element(b[i], c[i], _A28_SEC) for i in 1:4]
        beams = [Element(c[i], c[mod1(i + 1, 4)], _A28_SEC) for i in 1:4]
        mid = _a28_node(2.0, 1.5)
        shells = [_a28_shell(c[i], c[mod1(i + 1, 4)], mid) for i in 1:4]
        al = AreaLoad(shells, p * u"Pa"; distribute_to = beams)
        model = Model([c; b; mid], [cols; beams], shells, Asap.AbstractLoad[al])
        solve!(model)
        assert_equilibrium(model)
        emap = get_elemental_loads(model)
        tot = 0.0
        for el in beams
            r = _a28_trib_resultant(el, emap[el.elementID])
            @test r > 0
            f = _a28_read(ElementInternalForces(el, model; resolution = 41))
            @test f.jump ≈ r rtol = 1e-9
            tot += r
        end
        @test tot ≈ p * 12.0 rtol = 1e-12
        for el in cols
            @test isempty(emap[el.elementID])
        end
    end

    @testset "fails loudly when the tributary loads were never assembled" begin
        c = [_a28_node(0.0, 0.0, :fixed), _a28_node(4.0, 0.0, :fixed),
             _a28_node(4.0, 3.0, :fixed), _a28_node(0.0, 3.0, :fixed)]
        ctr = _a28_node(2.0, 1.5)
        beams = [Element(c[i], c[mod1(i + 1, 4)], _A28_SEC; release = :freefree) for i in 1:4]
        shells = [_a28_shell(c[i], c[mod1(i + 1, 4)], ctr) for i in 1:4]
        al = AreaLoad(shells, 1e3u"Pa"; distribute_to = beams)
        @test_throws ArgumentError get_elemental_loads(Asap.AbstractLoad[al], 4)
        # An AreaLoad on the shell nodes has no member loads and is skipped.
        @test all(isempty, get_elemental_loads(Asap.AbstractLoad[AreaLoad(shells, 1e3u"Pa")], 4))
    end

    # Register A-30: the tributary split is cached on the AreaLoad. Moving nodes and
    # calling update! (geometry=true or the default) or process! kept the old split:
    # an 8 × 6 bay stretched to 12 × 6 carried 315 kN of the 360 kN, so 12.5% of the
    # load was lost. Hand values on the 12 × 6 bay (two-way, p = 5 kPa): long edges a
    # trapezoid of depth a = 3 m, M(L/2) = w0 (3L² - 4a²)/24 with w0 = p a.
    function stretch_bay(kind, Lx)
        c = [_a28_node(0.0, 0.0, :fixed), _a28_node(Lx, 0.0, :fixed),
             _a28_node(Lx, 6.0, :fixed), _a28_node(0.0, 6.0, :fixed)]
        ctr = _a28_node(Lx / 2, 3.0)
        beams = [Element(c[i], c[mod1(i + 1, 4)], _A28_SEC; release = :freefree) for i in 1:4]
        shells = [_a28_shell(c[i], c[mod1(i + 1, 4)], ctr) for i in 1:4]
        al = AreaLoad(shells, 5000.0u"Pa"; distribute_to = beams)
        model = kind === :frame ? FrameModel(c, beams, Asap.AbstractLoad[al]) :
                                  Model(c, beams, shells, Asap.AbstractLoad[al])
        return model, c, ctr, beams, al
    end
    mmid(el, model) = _a28_read(ElementInternalForces(el, model; resolution = 41)).Mmid

    @testset "geometry change recomputes the split ($kind, $mode)" for kind in (:frame, :model),
            mode in (:geometry, :default, :process)
        p, w0, L, a = 5000.0, 5000.0 * 3.0, 12.0, 3.0
        model, c, ctr, beams, al = stretch_bay(kind, 8.0)
        solve!(model)
        assert_equilibrium(model)
        @test sum(model.reactions[3:6:end]) ≈ p * 48.0 rtol = 1e-12
        c[2].position = (12.0, 0.0, 3.0)
        c[3].position = (12.0, 6.0, 3.0)
        ctr.position = (6.0, 3.0, 3.0)
        mode === :geometry ? update!(model; geometry = true) :
            mode === :default ? update!(model) : process!(model)
        solve!(model)
        assert_equilibrium(model)
        fresh, _, _, fbeams, _ = stretch_bay(kind, 12.0)
        solve!(fresh)
        assert_equilibrium(fresh)
        @test sum(model.reactions[3:6:end]) ≈ p * 72.0 rtol = 1e-12
        emap = get_elemental_loads(model)
        @test sum(_a28_trib_resultant(el, emap[el.elementID]) for el in beams) ≈ p * 72.0 rtol = 1e-12
        for i in 1:4
            @test mmid(beams[i], model) ≈ mmid(fbeams[i], fresh) rtol = 1e-12
        end
        @test mmid(beams[1], model) ≈ w0 * (3L^2 - 4a^2) / 24 rtol = 1e-9
    end

    @testset "load-only and values-only updates keep the split" begin
        model, c, ctr, beams, al = stretch_bay(:frame, 8.0)
        solve!(model)
        assert_equilibrium(model)
        cached = al._tributary_loads
        al.pressure = 8000.0
        update!(model; loads_only = true)
        solve!(model)
        assert_equilibrium(model)
        @test al._tributary_loads === cached
        @test sum(model.reactions[3:6:end]) ≈ 8000.0 * 48.0 rtol = 1e-12
        w0, L, a = 8000.0 * 3.0, 8.0, 3.0
        @test mmid(beams[1], model) ≈ w0 * (3L^2 - 4a^2) / 24 rtol = 1e-9
        update!(model; values_only = true)
        @test al._tributary_loads === cached
    end

    # Register A-36: an AreaLoad held only in a load-case vector (not in model.loads)
    # kept its split after the geometry changed, since only model.loads splits were
    # dropped: the stretched bay's beam-1 live deflection read 0.07948 m from the
    # 8 m split against 0.09107 m (12.7% unconservative). The split now carries the
    # geometry it was built from and is rebuilt on any difference.
    # Hand values, simply supported span L, symmetric trapezoid of peak w0 with
    # ramps a: resultant w0 (L - a); midspan deflection
    #   δ = w0 (25 L⁴ - 40 a² L² + 16 a⁴) / (1920 E I)
    # (a = 0: 5 w L⁴/384; a = L/2: w0 L⁴/120). Load in -z on a beam along x bends
    # about the section's 8e-5 m⁴ axis; E = 200 GPa.
    trap_defl(w0, L, a) = w0 * (25L^4 - 40a^2 * L^2 + 16a^4) / (1920 * 200e9 * 8e-5)
    live_on(al, p) = AreaLoad(al.shells, p * u"Pa"; distribute_to = al.distribute_to)
    beam_res(beams, loads) = (emap = get_elemental_loads(loads, 4);
                              [_a28_trib_resultant(b, emap[b.elementID]) for b in beams])
    maxdefl(model, loads) = Asap.element_max_deflections(model, zeros(model.nDOFs), loads;
                                                         resolution = 21)

    @testset "case-held AreaLoad follows a stretched bay (A-36)" begin
        p, a = 2000.0, 3.0
        model, c, ctr, beams, al = stretch_bay(:frame, 8.0)
        solve!(model)
        assert_equilibrium(model)
        live = Asap.AbstractLoad[live_on(al, p)]
        @test maxdefl(model, live)[1] ≈ trap_defl(p * a, 8.0, a) rtol = 1e-9
        @test beam_res(beams, live)[1] ≈ p * a * 5.0 rtol = 1e-12
        c[2].position = (12.0, 0.0, 3.0)
        c[3].position = (12.0, 6.0, 3.0)
        ctr.position = (6.0, 3.0, 3.0)
        update!(model; geometry = true)
        solve!(model)
        assert_equilibrium(model)
        fresh, _, _, fbeams, fal = stretch_bay(:frame, 12.0)
        solve!(fresh)
        assert_equilibrium(fresh)
        flive = Asap.AbstractLoad[live_on(fal, p)]
        d, fd = maxdefl(model, live), maxdefl(fresh, flive)
        for i in 1:4
            @test d[i] ≈ fd[i] rtol = 1e-12
        end
        @test d[1] ≈ trap_defl(p * a, 12.0, a) rtol = 1e-9
        r, fr = beam_res(beams, live), beam_res(fbeams, flive)
        @test r ≈ fr rtol = 1e-12
        @test r[1] ≈ p * a * 9.0 rtol = 1e-12     # long edge: w0 (L - a)
        @test r[2] ≈ p * a * 3.0 rtol = 1e-12     # short edge: w0 Ly / 2
        @test sum(r) ≈ p * 72.0 rtol = 1e-12
    end

    @testset "case-held AreaLoad on an inclined bay follows a stretch (A-36)" begin
        # Plane z = 3 + x/2: the split is per true area, A = Lx · 6 · √(1 + 1/4).
        p = 2000.0
        function tilted(Lx)
            local c, ctr, beams, shells, model   # not the testset's variables
            z(x) = 3.0 + x / 2
            c = [Node([x * u"m", y * u"m", z(x) * u"m"], :fixed)
                 for (x, y) in ((0.0, 0.0), (Lx, 0.0), (Lx, 6.0), (0.0, 6.0))]
            ctr = Node([Lx / 2 * u"m", 3.0u"m", z(Lx / 2) * u"m"], :free)
            beams = [Element(c[i], c[mod1(i + 1, 4)], _A28_SEC; release = :freefree) for i in 1:4]
            shells = [_a28_shell(c[i], c[mod1(i + 1, 4)], ctr) for i in 1:4]
            model = FrameModel(c, beams, Asap.AbstractLoad[])
            process!(model)
            return model, c, ctr, beams, AreaLoad(shells, p * u"Pa"; distribute_to = beams)
        end
        model, c, ctr, beams, live = tilted(8.0)
        loads = Asap.AbstractLoad[live]
        @test sum(beam_res(beams, (maxdefl(model, loads); loads))) ≈ p * 48.0 * sqrt(1.25) rtol = 1e-12
        c[2].position = (12.0, 0.0, 9.0)
        c[3].position = (12.0, 6.0, 9.0)
        ctr.position = (6.0, 3.0, 6.0)
        update!(model; geometry = true)
        fresh, _, _, fbeams, flive = tilted(12.0)
        floads = Asap.AbstractLoad[flive]
        d, fd = maxdefl(model, loads), maxdefl(fresh, floads)
        @test maximum(abs(d[i] - fd[i]) / fd[i] for i in 1:4) <= 1e-12
        r = beam_res(beams, loads)
        @test r ≈ beam_res(fbeams, floads) rtol = 1e-12
        @test sum(r) ≈ p * 72.0 * sqrt(1.25) rtol = 1e-12
    end

    @testset "nodes moved without update!: no stale split (A-36)" begin
        model, c, ctr, beams, al = stretch_bay(:frame, 8.0)
        solve!(model)
        assert_equilibrium(model)
        live = Asap.AbstractLoad[live_on(al, 2000.0)]
        maxdefl(model, live)
        c[2].position = (12.0, 0.0, 3.0)
        c[3].position = (12.0, 6.0, 3.0)
        ctr.position = (6.0, 3.0, 3.0)
        # The beams' lengths are those of the 8 m bay: every reader refuses.
        @test_throws ArgumentError maxdefl(model, live)
        @test_throws ArgumentError get_elemental_loads(live, 4)
        @test_throws ArgumentError update!(model; loads_only = true)
        @test_throws ArgumentError update!(model; values_only = true)
        update!(model; geometry = true)
        fresh, _, _, fbeams, fal = stretch_bay(:frame, 12.0)
        process!(fresh)
        flive = Asap.AbstractLoad[live_on(fal, 2000.0)]
        @test beam_res(beams, live) ≈ beam_res(fbeams, (maxdefl(fresh, flive); flive)) rtol = 1e-12
    end

    @testset "axis or direction change rebuilds the split (A-36)" begin
        model, c, ctr, beams, al = stretch_bay(:frame, 8.0)
        solve!(model)
        assert_equilibrium(model)
        live = live_on(al, 2000.0)
        loads = Asap.AbstractLoad[live]
        @test beam_res(beams, (maxdefl(model, loads); loads))[2] ≈ 2000.0 * 3.0 * 3.0 rtol = 1e-12
        # One-way along y: the x-direction edges (beams 1, 3) take 3 m strips, the
        # y-direction edges nothing.
        live.axis = (0.0, 1.0)
        r = beam_res(beams, loads)
        oneway = Asap.AbstractLoad[AreaLoad(al.shells, 2000.0u"Pa"; distribute_to = beams,
                                            axis = (0.0, 1.0))]
        @test r ≈ beam_res(beams, (maxdefl(model, oneway); oneway)) rtol = 1e-12
        @test r[1] ≈ 2000.0 * 3.0 * 8.0 rtol = 1e-12
        @test r[2] == 0.0
        live.direction = (0.0, 0.0, 1.0)
        @test all(t -> t.direction == (0.0, 0.0, 1.0), get_elemental_loads(loads, 4)[1])
    end

    @testset "pressure-only change keeps the split, results scale (A-36)" begin
        model, c, ctr, beams, al = stretch_bay(:frame, 8.0)
        solve!(model)
        assert_equilibrium(model)
        live = live_on(al, 2000.0)
        loads = Asap.AbstractLoad[live]
        d1 = maxdefl(model, loads)
        cached = live._tributary_loads
        live.pressure = 5000.0
        d2 = maxdefl(model, loads)
        @test live._tributary_loads === cached
        @test all(d2[i] ≈ 2.5 * d1[i] for i in 1:4)
        @test beam_res(beams, loads)[1] ≈ 5000.0 * 3.0 * 5.0 rtol = 1e-12
        @test live._tributary_loads === cached
        update!(model; geometry = true)       # same positions: split kept
        @test al._tributary_loads !== nothing
        cal = al._tributary_loads
        update!(model)
        @test al._tributary_loads === cal
    end

    # Critic of A-36: a length-preserving move. The 8 × 6 bay sheared to a
    # parallelogram (c3, c4 swung through θ about c2, c1) keeps every beam length;
    # without update! the assembly used the 8 × 6 split (48 kN) while recovery
    # silently rebuilt a 44.2 kN one (beam-1 shear jump 13.8 kN against 15 kN
    # assembled). A split an assembly used is never rebuilt by recovery, and a
    # rebuild checks each processed beam's axis as well as its length.
    @testset "sheared bay, lengths kept, no update!: throws (A-36)" begin
        p, θ = 5000.0, 0.4
        shear!(c, ctr) = (c[4].position = (6sin(θ), 6cos(θ), 3.0);
                          c[3].position = (8 + 6sin(θ), 6cos(θ), 3.0);
                          ctr.position = ((8 + 6sin(θ)) / 2, 3cos(θ), 3.0))
        model, c, ctr, beams, al = stretch_bay(:frame, 8.0)
        solve!(model)
        assert_equilibrium(model)
        live = Asap.AbstractLoad[live_on(al, 2000.0)]
        maxdefl(model, live)
        shear!(c, ctr)
        @test length(beams[2]) == beams[2].length          # the length guard alone passes
        @test_throws ArgumentError get_elemental_loads(model)
        @test_throws ArgumentError ElementInternalForces(beams[1], model)
        @test_throws ArgumentError get_elemental_loads(model.loads, 4)
        @test_throws ArgumentError maxdefl(model, model.loads)
        @test_throws ArgumentError maxdefl(model, live)       # beams 2, 4 turned
        # Re-assembled, recovery and reactions agree on the sheared bay.
        update!(model; geometry = true)
        solve!(model)
        assert_equilibrium(model)
        emap = get_elemental_loads(model)
        tot = sum(_a28_trib_resultant(el, emap[el.elementID]) for el in beams)
        @test tot ≈ p * 48.0 * cos(θ) rtol = 1e-12
        @test sum(model.reactions[3:6:end]) ≈ tot rtol = 1e-12
        @test sum(beam_res(beams, live)) ≈ 2000.0 * 48.0 * cos(θ) rtol = 1e-12
    end
end
