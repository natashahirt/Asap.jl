# =============================================================================
# GEOMETRIC TOLERANCE
# =============================================================================
# One relative tolerance for plan geometry, and the absolute length it gives a
# geometry of a given size. Code that decides whether two points are the same
# point, an edge has length, or a vertex lies on a line takes its tolerance from
# here (or from a stated multiple of it), so those decisions cannot disagree.

"""
    _GEOM_RTOL

Relative tolerance of plan geometry: in a geometry of size `D` (its bounding-box
diagonal, m), lengths up to `_GEOM_RTOL · D` are zero.

Value `1e-7`, between two bounds.

- Below: `√eps() ≈ 1.5e-8`. Two fronts closer than the tolerance are in contact;
  slightly farther apart they enclose a sliver of width `w`, which ends in a tip
  whose bisector is the sum of two nearly opposite unit normals. Its direction is
  known only to about `eps() · D / w`, so over a length `D` the tip lands about
  `eps() · D² / w` off. At `w` just above `_GEOM_RTOL · D` that is
  `eps() / _GEOM_RTOL · D`, under the tolerance only if `_GEOM_RTOL² > eps()`.
  `1e-7` gives a factor 45. (At `1e-9` a rotated beam ring with sides 1e-7 m off
  true threw.)
- Above: `1e-7 · D` is 1.4 µm on a 10 m bay and 14 µm on a 100 m floor, far
  under any dimension that is built or drawn, so the features it merges are one
  feature. Merging them moves an outline by at most the tolerance: a dropped
  vertex lies within it of the chord between the kept vertices at the ends of
  its run, so the enclosed area moves by at most
  the tolerance times the boundary length. That bounds the outline, not each
  tributary face: a face's area is checked against an exact reference in the
  tests, not bounded here.
"""
const _GEOM_RTOL = 1e-7

"""
    _geom_length_tol(loops) -> Float64

Length tolerance (m) of the plan geometry made of the vertex loops `loops`:
`_GEOM_RTOL` times the diagonal of their common bounding box. It scales with the
geometry, so a scaled input takes scaled decisions. Throws on a geometry with no
extent.
"""
function _geom_length_tol(loops)
    xlo, xhi, ylo, yhi = Inf, -Inf, Inf, -Inf
    for loop in loops, p in loop
        xlo, xhi = min(xlo, p[1]), max(xhi, p[1])
        ylo, yhi = min(ylo, p[2]), max(yhi, p[2])
    end
    D = hypot(xhi - xlo, yhi - ylo)
    (isfinite(D) && D > 0) || throw(ArgumentError(
        "geometric tolerance: the geometry has no extent (bounding-box diagonal $D m)"))
    return _GEOM_RTOL * D
end

"""The snap tolerance of a meshed floor (every test on a mesh): `_geom_length_tol` of its node positions."""
_mesh_plan_tol(shells) = _geom_length_tol(tuple(n.position for s in shells for n in s.nodes))
