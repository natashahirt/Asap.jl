#=
Member loads on eccentric elements (register A-41(d))
=====================================================

An element with transverse offsets (slots 3-4, `e_f2`, `e_f3`) is a beam on the
offset line `node + r`, r = e_f2·y + e_f3·z (local axes), tied to its nodes by rigid
arms: K = Rᵀ Teᵀ K_l Te R (`_frame_K_to_global!`). A member load acts on that beam,
so its nodal forces are F = Rᵀ Teᵀ q and the recovered nodal end forces are
element.forces = Teᵀ (K_l Te R u_e + q).

References (each exact, so tolerances are round-off, stated before the runs):
- Explicit model: the beam drawn on the offset line between offset nodes, tied to the
  original nodes with `RigidLink`s (master/slave reduction, exact kinematics
  u_B = u_A + θ_A × r). Node displacements agree to rtol 1e-9 (relative to the
  largest |u|), and element.forces equals Teᵀ times the explicit beam's forces to
  rtol 1e-9 (relative to the largest end force or moment).
- Statics: Σ reactions + Σ applied loads = 0 in force and in moment about the
  origin, with each member load's resultant on the offset member line. Moment
  residual ≤ 1e-9 · (Σ|F|·extent), force residual ≤ 1e-9 · Σ|F|.
- Zero offsets: the assembled Pf equals Rᵀ q bitwise (no change from 6247fbe).
- Axial offsets (slots 1-2): a member load throws an `ArgumentError` naming the element.

The explicit models' reactions are not used: a supported link master is register
A-40. Statics are checked on the eccentric models only.
=#

using Test
using Asap
using LinearAlgebra
using ForwardDiff

const _EL_RTOL = 1e-9
const _EL_SEC = Section(; A = 1.0e-2, E = 200e9, G = 80e9, Iz = 1.0e-4, Iy = 2.0e-4, J = 1.0e-5, ρ = 7850.0)

_el_node(x, f = :free) = Node(collect(Float64, x), f)

"""Global offset vector of an element with transverse slots only (before processing)."""
function _el_offset(el)
    x = collect(el.nodeEnd.position) .- collect(el.nodeStart.position)
    LCS = Asap.lcs(x, el.Ψ)
    return el.eccentricity[3] .* LCS[2] .+ el.eccentricity[4] .* LCS[3]
end

"""A copy of `load` on element `el`."""
_el_reload(l::LineLoad, el) = LineLoad(el, copy(l.value))
_el_reload(l::PointLoad, el) = PointLoad(el, l.position, copy(l.value))
_el_reload(l::TributaryLoad, el) = TributaryLoad(el, copy(l.positions), copy(l.widths), l.pressure, l.direction)
_el_reload(l::NodeForce, _) = NodeForce(l.node, copy(l.value))
_el_reload(l::NodeMoment, _) = NodeMoment(l.node, copy(l.value))

"""
    _el_explicit(nodes, elements, loads) -> (model, links, beams)

The explicit counterpart: each eccentric element becomes a beam between offset nodes
(same section, release and Ψ), the offset nodes are rigid-link slaves of the original
nodes, and its member loads move onto the beam. `beams[i]` is the counterpart of
`elements[i]`.
"""
# Release type -> the `release` keyword that builds it.
_el_release(::Element{R}) where {R} =
    Dict(FixedFixed => :fixedfixed, FixedFree => :fixedfree, FreeFixed => :freefixed,
         FreeFree => :freefree, Asap.Joist => :joist)[R]

function _el_explicit(nodes, elements, loads)
    xnodes = copy(nodes); beams = Element[]; links = RigidLink[]
    for el in elements
        if has_eccentricity(el)
            @assert el.eccentricity[1] == 0 && el.eccentricity[2] == 0
            r = _el_offset(el)
            ps = _el_node(collect(el.nodeStart.position) .+ r)
            pe = _el_node(collect(el.nodeEnd.position) .+ r)
            push!(xnodes, ps, pe)
            push!(links, RigidLink(el.nodeStart, ps), RigidLink(el.nodeEnd, pe))
            b = Element(ps, pe, el.section; release = _el_release(el))
        else
            b = Element(el.nodeStart, el.nodeEnd, el.section; release = _el_release(el))
        end
        b.Ψ = el.Ψ
        push!(beams, b)
    end
    xloads = Asap.AbstractLoad[]
    for l in loads
        target = l isa Asap.ElementLoad ? beams[findfirst(e -> e === l.element, elements)] : nothing
        push!(xloads, _el_reload(l, target))
    end
    return Model(xnodes, beams, xloads), links, beams
end

"""Force and moment about the origin of a member load on the offset member line."""
function _el_resultant(l::Asap.ElementLoad)
    el = l.element
    xs = collect(el.nodeStart.position) .+ _el_offset(el)
    xv = collect(el.nodeEnd.position) .- collect(el.nodeStart.position)
    L = norm(xv); xhat = xv ./ L
    p(s) = xs .+ s .* xhat
    if l isa PointLoad
        F = copy(l.value)
        return F, cross(p(l.position * L), F)
    end
    # Distributed: intensity vector w(s), piecewise linear; Simpson per segment is exact
    # for the force (linear) and the moment (quadratic) integrands.
    if l isa LineLoad
        brk = [0.0, 1.0]; wv = (s -> l.value)
    elseif l isa TributaryLoad
        brk = l.positions
        wv = function (s)
            ξ = s / L
            k = clamp(searchsortedlast(brk, ξ), 1, length(brk) - 1)
            t = (ξ - brk[k]) / (brk[k + 1] - brk[k])
            return l.pressure * ((1 - t) * l.widths[k] + t * l.widths[k + 1]) .* collect(l.direction)
        end
    end
    F = zeros(3); M = zeros(3)
    for k in 1:(length(brk) - 1)
        a = brk[k] * L; b = brk[k + 1] * L
        b - a < 1e-14 && continue
        m = (a + b) / 2
        ε = 1e-12 * L        # evaluate each segment from its own side of a breakpoint
        wa = wv(a + ε) .- (wv(a + 2ε) .- wv(a + ε)); wb = wv(b - ε) .+ (wv(b - ε) .- wv(b - 2ε))
        wm = wv(m)
        F .+= (b - a) / 6 .* (wa .+ 4 .* wm .+ wb)
        M .+= (b - a) / 6 .* (cross(p(a), wa) .+ 4 .* cross(p(m), wm) .+ cross(p(b), wb))
    end
    return F, M
end
_el_resultant(l::NodeForce) = (copy(l.value), cross(collect(l.node.position), l.value))
_el_resultant(l::NodeMoment) = (zeros(3), copy(l.value))

"""Global statics of a solved eccentric model: (force residual, moment residual, scales)."""
function _el_statics(model, loads)
    F = zeros(3); M = zeros(3); fs = 0.0; ext = 0.0
    for n in model.nodes
        r = model.reactions[n.globalID]
        x = collect(n.position)
        F .+= r[1:3]; M .+= cross(x, r[1:3]) .+ r[4:6]
        ext = max(ext, norm(x))
    end
    for l in loads
        f, m = _el_resultant(l)
        F .+= f; M .+= m; fs += norm(f)
    end
    return norm(F), norm(M), fs, max(ext, 1.0)
end

"""Solve the eccentric and explicit models and check displacements, recovered forces,
statics. Returns the eccentric model."""
function _el_check(nodes, elements, loads)
    m = Model(nodes, elements, copy(loads))
    solve!(m)
    xm, links, beams = _el_explicit(nodes, elements, loads)
    solve!(xm, links)

    # Displacements of the original nodes
    ue = reduce(vcat, [m.u[n.globalID] for n in nodes])
    ux = reduce(vcat, [xm.u[n.globalID] for n in nodes])
    @test norm(ue .- ux, Inf) <= _EL_RTOL * norm(ux, Inf)

    # Recovered nodal end forces = Teᵀ × explicit beam forces; axial entry unchanged
    Te = zeros(12, 12)
    for (el, b) in zip(elements, beams)
        Asap.eccentricity_transformation!(Te, el.eccentricity...)
        ref = transpose(Te) * b.forces
        @test norm(el.forces .- ref, Inf) <= _EL_RTOL * norm(ref, Inf)
        @test el.forces[1] ≈ b.forces[1] rtol = _EL_RTOL atol = _EL_RTOL * norm(ref, Inf)
    end

    # Statics with member-load resultants on the offset line
    rF, rM, fs, ext = _el_statics(m, loads)
    @test rF <= _EL_RTOL * fs
    @test rM <= _EL_RTOL * fs * ext
    return m
end

@testset "A-41(d): member loads on eccentric elements" begin

    @testset "critic cantilever: offset in slot $slot" for slot in (3, 4)
        # Slot 4 (local z) is horizontal for this member at the default roll: the
        # critic's case (support torque w L e = −2000 N·m). Slot 3 (local y) is vertical:
        # no torque under a vertical load, unchanged by the fix.
        L = 4.0; e = 0.5; w = -1.0e3
        a = _el_node([0.0, 0, 0], :fixed); b = _el_node([L, 0, 0])
        ecc = slot == 3 ? (0.0, 0.0, e, 0.0) : (0.0, 0.0, 0.0, e)
        el = Element(a, b, _EL_SEC; eccentricity = ecc)
        loads = Asap.AbstractLoad[LineLoad(el, [0.0, 0.0, w])]
        m = _el_check([a, b], [el], loads)
        r = _el_offset(el)
        @test norm(r) ≈ e
        # Load wL on the offset line at (L/2, r_y, r_z): its moment about x is r_y·wL,
        # so the support torque is −r_y·w·L.
        Mx = m.reactions[a.globalID[4]]
        if slot == 4
            @test abs(r[3]) < 1e-12
            @test Mx ≈ -r[2] * w * L rtol = _EL_RTOL
            @test abs(Mx) ≈ abs(w * L * e) rtol = _EL_RTOL      # 2000 N·m
            @test abs(m.u[b.globalID[4]]) < 1e-9                 # tip twist ≈ 0 (critic: −0.005 rad before)
        else
            @test abs(r[2]) < 1e-12
            @test abs(Mx) <= 1e-9 * abs(w * L * e)
        end
    end

    @testset "vertical offset under lateral load (portal)" begin
        H = 3.0; S = 6.0
        b1 = _el_node([0.0, 0, 0], :fixed); b2 = _el_node([S, 0, 0], :fixed)
        t1 = _el_node([0.0, 0, H]); t2 = _el_node([S, 0, H])
        c1 = Element(b1, t1, _EL_SEC); c2 = Element(b2, t2, _EL_SEC)
        bm = Element(t1, t2, _EL_SEC; eccentricity = (0.0, 0.0, 0.4, 0.0))   # local y = +Z here
        r = _el_offset(bm)
        @test r ≈ [0.0, 0.0, 0.4] atol = 1e-12          # physically 0.4 m above the node line
        loads = Asap.AbstractLoad[LineLoad(bm, [0.0, 2.0e3, 0.0]),
                                  PointLoad(bm, 0.3, [500.0, 4.0e3, 0.0])]
        _el_check([b1, b2, t1, t2], [c1, c2, bm], loads)
    end

    @testset "inclined member with offset (axial load component)" begin
        a = _el_node([0.0, 0, 0], :fixed); b = _el_node([3.0, 1.0, 2.0])
        el = Element(a, b, _EL_SEC; eccentricity = (0.0, 0.0, 0.3, -0.2)); el.Ψ = 0.4
        loads = Asap.AbstractLoad[LineLoad(el, [300.0, -200.0, -1.5e3]),
                                  LineLoad(el, [0.0, 0.0, -el.section.ρ * el.section.A * 9.81]),
                                  PointLoad(el, 0.7, [1.0e3, 2.0e3, -3.0e3])]
        _el_check([a, b], [el], loads)
    end

    @testset "released end with offset ($rel)" for rel in (:fixedfree, :freefixed)
        # Beam with offset, its released end on a column (rotational restraint there).
        a = _el_node([0.0, 0, 3.0], :fixed); b = _el_node([5.0, 0, 3.0]); base = _el_node([5.0, 0, 0], :fixed)
        bm = Element(a, b, _EL_SEC; release = rel, eccentricity = (0.0, 0.0, 0.25, 0.1)); bm.Ψ = 0.3
        col = Element(base, b, _EL_SEC)
        loads = Asap.AbstractLoad[LineLoad(bm, [100.0, 400.0, -2.0e3]),
                                  PointLoad(bm, 0.4, [0.0, 1.0e3, -2.0e3])]
        _el_check([a, b, base], [bm, col], loads)
    end

    @testset "each member load type alone: $name" for (name, mk) in (
            ("LineLoad", el -> LineLoad(el, [200.0, 800.0, -1.2e3])),
            ("PointLoad", el -> PointLoad(el, 0.35, [300.0, 1.5e3, -2.5e3])),
            ("TributaryLoad", el -> TributaryLoad(el, [0.0, 0.4, 1.0], [0.5, 1.5, 0.7], 2.4e3, (0.3, 0.2, -1.0))))
        H = 3.0; S = 6.0
        b1 = _el_node([0.0, 0, 0], :fixed); b2 = _el_node([S, 0.5, 0], :fixed)
        t1 = _el_node([0.0, 0, H]); t2 = _el_node([S, 0.5, H + 0.4])
        c1 = Element(b1, t1, _EL_SEC); c2 = Element(b2, t2, _EL_SEC)
        bm = Element(t1, t2, _EL_SEC; eccentricity = (0.0, 0.0, -0.35, 0.15)); bm.Ψ = 1.2
        _el_check([b1, b2, t1, t2], [c1, c2, bm], Asap.AbstractLoad[mk(bm)])
    end

    @testset "every assembly path ($M): Pf, element.Q, load_matrix, solve(model, cases)" for M in (Model,)
        # The populate_load! methods (model::Model, Pf::Vector via load_matrix) give the same Rᵀ Teᵀ q; element.Q (read by
        # post_process_elements!) holds it; the multi-case solve matches solve!.
        a = _el_node([0.0, 0, 0], :fixed); b = _el_node([3.0, 1.0, 2.0])
        el = Element(a, b, _EL_SEC; eccentricity = (0.0, 0.0, 0.3, -0.2)); el.Ψ = 0.4
        lds = Asap.AbstractLoad[LineLoad(el, [300.0, -200.0, -1.5e3]), LineLoad(el, [0.0, 0.0, -el.section.ρ * el.section.A * 9.81]),
                                PointLoad(el, 0.7, [1.0e3, 2.0e3, -3.0e3]),
                                TributaryLoad(el, [0.0, 0.5, 1.0], [1.0, 2.0, 0.5], 1.0e3, (0.0, 1.0, -1.0))]
        m = M([a, b], [el], copy(lds)); solve!(m)
        Te = Asap.eccentricity_transformation!(zeros(12, 12), el.eccentricity...)
        ref = zeros(12)
        for l in lds
            ref .+= transpose(el.R) * (transpose(Te) * Asap.q(l))
        end
        @test m.Pf[el.globalID] ≈ ref rtol = 1e-14
        @test el.Q == m.Pf[el.globalID]
        @test load_matrix(m, factor_stiffness(m), [lds])[:, 1] == (m.P .- m.Pf)[m.freeDOFs]
        u1 = solve(m, lds)
        @test u1 ≈ m.u rtol = 1e-12
        cases = [lds[1:2], lds[3:4]]
        us = solve(m, cases)
        @test us[1] .+ us[2] ≈ m.u rtol = 1e-12
        @test us[1] ≈ solve(m, lds[1:2]) rtol = 1e-12
        # The critic's case through this model type: support torque |w L e| = 2000 N·m.
        c = _el_node([0.0, 0, 0], :fixed); d = _el_node([4.0, 0, 0])
        ec = Element(c, d, _EL_SEC; eccentricity = (0.0, 0.0, 0.0, 0.5))
        mc = M([c, d], [ec], Asap.AbstractLoad[LineLoad(ec, [0.0, 0.0, -1.0e3])]); solve!(mc)
        @test abs(mc.reactions[c.globalID[4]]) ≈ 2000.0 rtol = _EL_RTOL
    end

    @testset "zero offsets: Pf is Rᵀq bitwise" begin
        a = _el_node([0.0, 0, 0], :fixed); b = _el_node([3.0, 1.0, 2.0])
        el = Element(a, b, _EL_SEC); el.Ψ = 0.4
        lds = Asap.AbstractLoad[LineLoad(el, [300.0, -200.0, -1.5e3]), LineLoad(el, [0.0, 0.0, -el.section.ρ * el.section.A * 9.81]),
                                PointLoad(el, 0.7, [1.0e3, 2.0e3, -3.0e3]),
                                TributaryLoad(el, [0.0, 0.5, 1.0], [1.0, 2.0, 0.5], 1.0e3, (0.0, 0.0, -1.0))]
        m = Model([a, b], [el], lds); process!(m)
        ref = zeros(12)
        for l in lds
            ref .+= transpose(el.R) * Asap.q(l)
        end
        @test m.Pf[el.globalID] == ref
    end

    @testset "axial offsets throw, naming the element (C-9: one rule)" begin
        for ecc in ((0.1, 0.0, 0.0, 0.0), (0.0, -0.05, 0.2, 0.0))
            a = _el_node([0.0, 0, 0], :fixed); b = _el_node([4.0, 0, 0])
            err = try
                Element(a, b, _EL_SEC; id = :axially_offset, eccentricity = ecc); nothing
            catch ex
                ex
            end
            @test err isa ArgumentError && occursin("axially_offset", sprint(showerror, err))
            # Set on the field afterwards: the stiffness refuses it too, with or without
            # member loads (it used to assemble and solve with nodal loads only).
            for mk in (el -> LineLoad(el, [0.0, 0.0, -1.0e3]), _ -> NodeForce(b, [0.0, 0.0, -1.0e3]))
                el = Element(a, b, _EL_SEC; id = :axially_offset)
                el.eccentricity = ecc
                m = Model([a, b], [el], Asap.AbstractLoad[mk(el)])
                err = try
                    solve!(m); nothing
                catch ex
                    ex
                end
                @test err isa ArgumentError && occursin("axially_offset", sprint(showerror, err))
            end
        end
    end

    @testset "sensitivities: tangent matches FD of the production solve" begin
        # p = (beam line load w_y, beam end x coordinate)
        function build(wy, xe)
            H = 3.0
            b1 = _el_node([0.0, 0, 0], :fixed); b2 = _el_node([xe, 0, 0], :fixed)
            t1 = _el_node([0.0, 0, H]); t2 = _el_node([xe, 0, H])
            els = [Element(b1, t1, _EL_SEC), Element(b2, t2, _EL_SEC),
                   Element(t1, t2, _EL_SEC; eccentricity = (0.0, 0.0, 0.4, -0.2))]
            ld = LineLoad(els[3], [300.0, wy, -1.0e3])
            m = Model([b1, b2, t1, t2], els, Asap.AbstractLoad[ld, LineLoad(els[3], [0.0, 0.0, -els[3].section.ρ * els[3].section.A * 9.81])])
            solve!(m)
            return m, ld, b2, t2
        end
        m, ld, b2, t2 = build(2.0e3, 6.0)
        seeds = [ParameterSeed(loads = [ld => [0.0, 1.0, 0.0]]),
                 ParameterSeed(nodes = [b2 => (1.0, 0.0, 0.0), t2 => (1.0, 0.0, 0.0)])]
        du = displacement_tangent(m, factor_stiffness(m), m.u, seeds)
        h = 1e-4
        fd(f) = (f(h) .- f(-h)) ./ (2h)
        ref1 = fd(d -> build(2.0e3 + d * 2.0e3, 6.0)[1].u) ./ 2.0e3
        ref2 = fd(d -> build(2.0e3, 6.0 + d)[1].u)
        @test du[:, 1] ≈ ref1 rtol = 1e-7
        @test du[:, 2] ≈ ref2 rtol = 1e-6
    end
end
