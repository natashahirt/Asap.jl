#=
Shell-to-Beam Load Distribution (Internal Implementation)
=========================================================

Internal functions for converting shell panel geometry into TributaryLoads.
These are implementation details used by AreaLoad when distribute_to=elements.

Public API: Use `AreaLoad(shells, pressure; distribute_to=beams)` instead.

Attribution: Part of the ASAP structural analysis framework.
=#

using Meshes: Point, coords
using Unitful: ustrip, @u_str, Quantity

# =============================================================================
# Beams along panel edges (Internal)
# =============================================================================

"""
Internal: coordinates (m) of a beam's start and end nodes in the slab plane `pl`
(plan coordinates for a level slab). On an inclined slab both ends must lie in its
plane, within its tolerance; otherwise throws an `ArgumentError` naming the beam.
"""
function _beam_ends_xy(beam::FrameElement, pl::_SlabPlane = _PLAN)
    if !pl.level
        for p in (beam.nodeStart.position, beam.nodeEnd.position)
            d = abs(_dot3(_sub3(p, pl.o), pl.n))
            d <= pl.ltol || throw(ArgumentError(
                "Beam $(beam.id) has an end $d m off the plane of the inclined slab it should " *
                "carry: a beam taking load from an inclined slab must lie in its plane."))
        end
    end
    return _plane_xy(pl, beam.nodeStart.position), _plane_xy(pl, beam.nodeEnd.position)
end

"""
Internal: where the panel edge `P → Q` lies on the beam `A → B`.

The edge lies along the beam when both its ends are within `ltol` of the beam's
line. `sP`, `sQ` are their positions on the beam as fractions of its length
(within `ltol` of an end is that end); `[lo, hi]` is the part of the beam the
edge covers. Returns `nothing` when the edge is off the line or overlaps the
beam by no more than `ltol`.
"""
function _edge_on_beam(P::NTuple{2, Float64}, Q::NTuple{2, Float64},
                       A::NTuple{2, Float64}, B::NTuple{2, Float64}, ltol::Float64)
    Lb = hypot(B[1] - A[1], B[2] - A[2])
    Lb <= ltol && return nothing
    ux, uy = (B[1] - A[1]) / Lb, (B[2] - A[2]) / Lb
    off(X) = abs(ux * (X[2] - A[2]) - uy * (X[1] - A[1]))
    (off(P) <= ltol && off(Q) <= ltol) || return nothing
    function at(X)
        x = ux * (X[1] - A[1]) + uy * (X[2] - A[2])
        abs(x) <= ltol && return 0.0
        abs(x - Lb) <= ltol && return 1.0
        return x / Lb
    end
    sP, sQ = at(P), at(Q)
    lo, hi = max(0.0, min(sP, sQ)), min(1.0, max(sP, sQ))
    (hi - lo) * Lb <= ltol && return nothing
    return (sP, sQ, lo, hi, Lb)
end

"""
Internal: an edge's load profile `(σs, ws)` (σ ∈ [0, 1] from `P` to `Q`) as a
profile on the whole beam, in the beam's direction (`s` from its start node):
the part over `[lo, hi]`, zero elsewhere. Profiles of one beam add with
[`_sum_profiles`](@ref).
"""
function _profile_on_beam(σs::Vector{Float64}, ws::Vector{Float64},
                          sP::Float64, sQ::Float64, lo::Float64, hi::Float64)
    s = if sP == 0.0 && sQ == 1.0
        copy(σs)
    elseif sP == 1.0 && sQ == 0.0
        [1.0 - σ for σ in σs]
    else
        x = [sP + σ * (sQ - sP) for σ in σs]
        σs[1] == 0.0 && (x[1] = sP)
        σs[end] == 1.0 && (x[end] = sQ)
        x
    end
    w = copy(ws)
    if sQ < sP
        reverse!(s)
        reverse!(w)
    end
    if !(s[1] >= lo && s[end] <= hi)
        keep = [k for k in eachindex(s) if lo < s[k] < hi]
        rlo = _profile_limit(s, w, lo, false)
        lhi = _profile_limit(s, w, hi, true)
        s, w = [lo; s[keep]; hi], [rlo; w[keep]; lhi]
    end
    if s[1] > 0.0
        s, w = [0.0; s[1]; s], [0.0; 0.0; w]
    end
    if s[end] < 1.0
        s, w = [s; s[end]; 1.0], [w; 0.0; 0.0]
    end
    return (s, w)
end
