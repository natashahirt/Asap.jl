using Asap, Test, LinearAlgebra

# Area F, plan claim "every recovery row equals the free-body cut of the full solve":
# member force rows (:P … :My) against a cut of the whole frame, with no member kernel.
# Fixture: `_rm_frame` of test_recovery_map.jl (included first in runtests.jl) (two fixed-base columns a–b, d–c and a
# rolled, inclined beam b–c with a spring at c), every release and member-load type.
#
# Oracle: the part on the start side of the station (the member's start node and,
# through it, everything on that side) carries, from the full solve, the support
# reactions `model.reactions` (force on the structure) and the loads on it: node forces
# and moments at its nodes, the member loads on its members and, on the cut member, the
# loads on [0, x] (a point load at the station counts: the row is just right of it).
# With G the resultant force and Mo the moment about the station, in the cut member's
# local axes (local = el.R[1:3, 1:3] · global), the rows are (the start-end map of
# `_internal_forces!` extended to the whole part):
#     P = −G_x,  Vy = G_y,  Vz = G_z,  T = −Mo_x,  Mz = −Mo_z,  My = Mo_y.
# Member loads are integrated exactly: intensities are piecewise linear, so a moment arm
# times an intensity is quadratic on each piece and Simpson's rule is exact.
# Tolerance: 1e-9 of the largest term on the part (as the :cut rows, 0037 §4).
# Found (F-7): VPoint_fixedfree gave the shear just LEFT of a point load at the load's own
# station (fixedfree, point: Vz off by 2899 N on ac7fa7c); fixed in force_functions.jl.

const _FB_TOL = 1e-9

"""Force and moment about `P` of a member load `load` on [0, x] of its member (global)."""
function _fb_member_load(load, x::Float64, P)
    el = load.element
    xs, xe = collect(el.nodeStart.position), collect(el.nodeEnd.position)
    L = norm(xe .- xs); t̂ = (xe .- xs) ./ L
    pos(s) = xs .+ s .* t̂
    F = zeros(3); M = zeros(3)
    if load isa PointLoad
        s = load.position * L
        s <= x + 1e-12 * L || return F, M
        F .+= load.value; M .+= cross(pos(s) .- P, collect(load.value))
        return F, M
    end
    # Piecewise-linear force intensity q(s) and moment intensity m(s) (N/m, N·m/m).
    if load isa LineLoad
        breaks = [0.0, L]; q = s -> collect(load.value); mom = nothing
    else
        bp = load.positions .* L
        w(s) = (k = clamp(searchsortedlast(bp, s), 1, length(bp) - 1);
                θ = (s - bp[k]) / (bp[k + 1] - bp[k]); (1 - θ) * load.widths[k] + θ * load.widths[k + 1])
        q = s -> load.pressure * w(s) .* collect(load.direction)
        breaks = copy(bp)
        mom = nothing
        if !isempty(load.moment_positions)
            mp = load.moment_positions .* L
            append!(breaks, mp)
            mom = (s, side) -> begin       # side −1: limit from the left (jumps)
                # Zero outside [mp[1], mp[end]], one-sided at the ends (the profile jumps there).
                (s < mp[1] || s > mp[end] || (side < 0 && s == mp[1]) || (side > 0 && s == mp[end])) &&
                    return zeros(3)
                k = side < 0 ? max(searchsortedfirst(mp, s) - 1, 1) : min(searchsortedlast(mp, s), length(mp) - 1)
                θ = (s - mp[k]) / (mp[k + 1] - mp[k])
                load.pressure .* ((1 - θ) .* collect(load.moments[k]) .+ θ .* collect(load.moments[k + 1]))
            end
        end
    end
    pts = sort!(unique!(filter(s -> 0.0 <= s <= x, vcat(breaks, [0.0, x]))))
    for i in 1:(length(pts) - 1)
        a, b = pts[i], pts[i + 1]
        b - a > 1e-14 * L || continue
        c = (a + b) / 2
        # Evaluate just inside the piece so a jump or a breakpoint belongs to its piece.
        ea, eb = a + 1e-13 * L, b - 1e-13 * L
        qa, qc, qb = q(ea), q(c), q(eb)
        F .+= (b - a) / 6 .* (qa .+ 4 .* qc .+ qb)
        M .+= (b - a) / 6 .* (cross(pos(a) .- P, qa) .+ 4 .* cross(pos(c) .- P, qc) .+ cross(pos(b) .- P, qb))
        if mom !== nothing
            M .+= (b - a) / 6 .* (mom(a, 1) .+ 4 .* mom(c, 1) .+ mom(b, -1))
        end
    end
    return F, M
end

"""Rows (P, Vy, Vz, T, Mz, My) of frame element `t` at `ξ`, from the free-body cut, and
the largest term on the part (the tolerance scale)."""
function _fb_rows(m, t, ξ)
    el = m.frame_elements[t]
    xs, xe = collect(el.nodeStart.position), collect(el.nodeEnd.position)
    L = norm(xe .- xs); x = ξ * L
    P = xs .+ x .* (xe .- xs) ./ L
    # The start side: nodes reached from the start node without crossing element t.
    side = Set{Node}([el.nodeStart]); grew = true
    while grew
        grew = false
        for (k, e) in enumerate(m.frame_elements)
            k == t && continue
            ns, ne = e.nodeStart, e.nodeEnd
            if (ns in side) ⊻ (ne in side)
                push!(side, ns); push!(side, ne); grew = true
            end
        end
    end
    @assert !(el.nodeEnd in side) "the fixture has a closed loop through element $t"
    G = zeros(3); Mo = zeros(3); scale = 0.0
    add!(f, mm) = (G .+= f; Mo .+= mm; scale = max(scale, maximum(abs, f), maximum(abs, mm)))
    for n in side
        r = m.reactions[n.globalID]
        add!(r[1:3], cross(collect(n.position) .- P, r[1:3]) .+ r[4:6])
    end
    for sp in m.springs
        sp.node in side || continue
        f = -sp.stiffness .* m.u[sp.globalID]
        add!(f[1:3], cross(collect(sp.node.position) .- P, f[1:3]) .+ f[4:6])
    end
    for l in m.loads
        if l isa NodeForce
            l.node in side && add!(collect(l.value), cross(collect(l.node.position) .- P, collect(l.value)))
        elseif l isa NodeMoment
            l.node in side && add!(zeros(3), collect(l.value))
        elseif l.element === el
            add!(_fb_member_load(l, x, P)...)
        elseif l.element.nodeStart in side
            e = l.element
            add!(_fb_member_load(l, norm(collect(e.nodeEnd.position) .- collect(e.nodeStart.position)), P)...)
        end
    end
    Λ = el.R[1:3, 1:3]; Gl = Λ * G; Ml = Λ * Mo
    return [-Gl[1], Gl[2], Gl[3], -Ml[1], -Ml[3], Ml[2]], scale
end

@testset "recovery rows equal the free-body cut of the full solve (area F)" begin
    @testset "$rel, $kind" for rel in _RM_RELEASES, kind in _RM_LOADS
        m = _rm_frame(rel, kind)
        rows = RecoveryRow[]
        for t in eachindex(m.frame_elements), ξ in _RM_XI, q in (:P, :Vy, :Vz, :T, :Mz, :My)
            push!(rows, RecoveryRow(q, t, 0, ξ))
        end
        f = factor_stiffness(m)
        basis = [m.loads]
        U = solve(f, load_matrix(m, f, basis))
        D = demands!(zeros(length(rows), 1), recovery_map(m, f, rows, basis), f, U)
        i = 0
        for t in eachindex(m.frame_elements), ξ in _RM_XI
            ref, scale = _fb_rows(m, t, ξ)
            got = D[i .+ (1:6), 1]; i += 6
            @test maximum(abs, got .- ref) <= _FB_TOL * scale
        end
    end
end
