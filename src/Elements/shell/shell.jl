#=
Shell Elements for Asap.jl
==========================

`ShellTri3`: a 3-node flat triangular shell, MITC3+ (flat-facet).

Mathematical foundation:
- Membrane: constant strain triangle (CST)
- Bending: Reissner–Mindlin, rotations interpolated with the cubic bubble of [1] Eq. (7),
  the bubble condensed at element level ([1] PDF p. 2)
- Transverse shear: the MITC3+ assumed shear field, [1] Eq. (17)
- Drilling: a penalty tying θz to the element's in-plane rotation (not in [1]; [2])

Each element is a flat facet with one normal (the paper's directors set to the facet
normal, design note docs/mitc3plus_plan.md §3.2). On a flat plate this is the MITC3+
element of [1]; curved shells are faceted, each node has 6 DOF in global axes with the
drilling penalty, and fold lines are assembled facet to facet, so on curved or folded
meshes it is a flat-facet specialisation of [1], not the paper's element.

References:
[1] Lee, Lee & Bathe, "The MITC3+ shell element and its performance",
    Computers and Structures 138 (2014) 12–23 (corpus `lee-lee-bathe-2014-mitc3plus`)
[2] Hughes & Brezzi, "On drilling degrees of freedom", CMAME 72 (1989) 105–121

Geometry and transformation code originally from FinEtoolsFlexStructures.jl by Petr
Krysl, adapted for Asap.jl with permission - MIT License
=#

using LinearAlgebra: norm, dot, cross, mul!, lmul!

# Inline mean to avoid Statistics dependency
_mean(x) = sum(x) / length(x)

# =============================================================================
# Abstract Types
# =============================================================================

"""Abstract type for all shell elements."""
abstract type ShellElement <: AbstractElement end

# =============================================================================
# ShellTri3: 3-Node Triangular Shell Element
# =============================================================================

"""
    ShellTri3(nodes, section::ShellSection; id = :shell, drilling_scale = 1.0, membrane_only = false,
              material_axis = nothing, reference_normal = (0.0, 0.0, 1.0))

A 3-node flat triangular shell element, MITC3+ (flat-facet) of Lee, Lee & Bathe (2014),
"The MITC3+ shell element and its performance", Computers and Structures 138, 12–23:
membrane, Reissner–Mindlin bending and the MITC3+ assumed transverse shear.

Uses 6 DOFs per node: [u, v, w, θx, θy, θz] for a total of 18 DOFs. The element is a
flat facet: curved shells are faceted, fold lines are assembled facet to facet, and θz
(not in the paper, which has 5 DOF per node) carries a drilling penalty.
Suitable for flat or nearly-flat shell structures, plates, and slabs.

# Arguments
- `nodes::NTuple{3, Node}`: Three corner nodes (counter-clockwise order defines +Z normal)
- `section::ShellSection`: the resultant stiffnesses A, B, D, As and inertias m, S, I
  ([`ShellSection`](@ref): isotropic, ply stack or direct). The element reads nothing
  else; move it to another section by assigning `elem.section`.

# Keywords
- `id::Symbol`: Element identifier (default: `:shell`)
- `drilling_scale::Real`: Drilling DOF stabilization scale (default: 1.0)
- `membrane_only::Bool`: Keep only the membrane stiffness Kₘ (default: `false`). The element
  then resists in-plane stretch and shear and nothing else: `w`, `θx`, `θy`, and `θz` get no
  stiffness from it, so a node that only membrane elements touch must have those DOFs fixed.
  Refused for a section with membrane–bending coupling (B ≠ 0), whose in-plane response
  is not A alone.
- `material_axis`: a global direction (3 numbers, any length) for the section's 1-axis and
  the x axis of the resultant outputs, or `nothing` (default: global X for the outputs).
  Required for an anisotropic section; see Material orientation.
- `reference_normal`: a global direction (default +Z) that says which side of the shell
  is the section's +z (its top: plies are listed from the other side, `offset` is measured
  towards it, B, S and the bending sign follow it), and the z of the resultant outputs.
  A wall gives its own (a horizontal normal): +Z does not cross a vertical plane.

# Material orientation

A section's matrices are in its own axes (1, 2, z; [`ShellSection`](@ref)). Each element
places them (user decision, 16 Dec 2026):
1. the oriented normal n is the element normal (node order, right-hand rule), flipped
   if it points away from `reference_normal`; the section's z is n;
2. the section's 1-axis is `material_axis` projected onto the element plane, and
   φ = the angle from the element x axis (edge 1→2) to it, counter-clockwise about n;
3. A, B, D and As are rotated by φ into the element axes with the ply transformation
   (`_rotate_plane_stiffness`, `_rotate_shear_stiffness`); where n is the opposite of
   the element normal, the element's y and z are the oriented frame's −y and −z, so the
   entries 13, 23 of A and D flip sign, B also changes sign as a whole (z flips), and As₁₂
   flips (`_element_section`).
So the result does not depend on the node order or on which edge is first. Both are
computed from the current node positions each time the stiffness is built (also in dual
numbers, so coordinate derivatives include them).

The same frame, with global X as the axis when none is given, is the frame of every
resultant input and output (user decision 16 Dec 2026, register A-497): internal forces
(`ShellInternalForces`, `membrane_forces`, `bending_moments`, `stress`), recovery rows
and their tangents, and the prescribed membrane forces of `solve_buckling!` and
`geometric_stiffness`. Elements of a plane with the same keywords share axes. `Br` stays
the element-axis map (the stiffness kernel's); the outputs rotate it.

An isotropic section with B = 0 (within `_ORIENT_RTOL` of its own scale) is the same in
every axis and on both sides: it needs neither keyword and is used as is. An isotropic
section with B ≠ 0 (an offset stack of isotropic plies) needs only the side: B is
multiplied by ±1; so does the first mass moment S in the mass (`local_mass`). Any other section needs `material_axis`. Assembly throws, naming the
element, when the section needs an axis and has none, when the axis is within 1° of the
oriented normal (the angle is reported), and when the element normal is within 1° of
perpendicular to `reference_normal` (the side is undefined). The frame is formed where it
is used: an isotropic element whose frame is undefined (a wall with the defaults) still
assembles, solves and gives modes, and refuses, with the keyword to pass, only when its
resultants or a prescribed membrane state are asked for. There is no automatic switch to
another axis or side: every rule that orients all planes jumps somewhere, so a wall
names its own `reference_normal` (and, where X is normal to it, `material_axis`).

# Formulation Parameters

**Drilling scale**: Scales the penalty that ties each node's drilling rotation θz to the
triangle's own in-plane rotation, relative to the mean bending-rotation diagonal of the
condensed stiffness. The penalty is self-equilibrated (no net force, no net moment).
Values 0.1–1.0 are typical. Set to 0.0 to disable (not recommended: the drilling
rotation is then unrestrained).

**Attachment**: a triangle that is not `membrane_only` must share an edge with another
such shell element or receive rotational stiffness at two of its nodes; `process!` of a
model refuses one that hangs from a single node (its in-plane twisting mode is held
only by the O(d²) MITC3+ stiffness, design note docs/mitc3plus_plan.md §1.1, §9.2).

# Example
```julia
n1 = Node([0.0, 0.0, 0.0], :free)
n2 = Node([1.0, 0.0, 0.0], :free)
n3 = Node([0.5, 1.0, 0.0], :free)
slab = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
shell = ShellTri3((n1, n2, n3), slab)
```

# Mathematical Formulation
The element stiffness is K = condense(Kₘ + K_c + Kᵦ + Kₛ) + Kᵈ where:
- Kₘ: Membrane stiffness (CST), A
- K_c: membrane–bending coupling B on the CST strains and the corner curvature (zero for
  B = 0; it does not reach the bubble, design note §4.3)
- Kᵦ: Bending stiffness D, rotations interpolated with the cubic bubble of [2014] Eq. (7)
- Kₛ: Transverse shear stiffness As, the MITC3+ assumed shear of [2014] Eq. (17)
- condense: static condensation of the two bubble rotations ([2014] PDF p. 2)
- Kᵈ: Equilibrated drilling penalty (θz tied to the element's in-plane rotation)

ENGINEERING JUDGMENT (design note Q7): [2014] and Lee & Bathe (2004) test isotropic
homogeneous shells only. Using a laminate's A, B, D and As in MITC3+ rests on the
assumed-strain field being independent of the material; the evidence is this package's
own tests (rank, isotropy, coupling and unsymmetric-laminate patch tests).
"""
mutable struct ShellTri3 <: ShellElement
    nodes::NTuple{3, Node}
    section::ShellSection
    drilling_scale::Float64     # Drilling DOF stabilization scale
    elementID::Int64
    globalID::Vector{Int64}     # 18 DOFs
    area::Float64               # [m²]
    K::Matrix{Float64}          # 18×18 global stiffness
    _Br::Matrix{Float64}        # 8×18 centroid resultants from the global u_e, built with K (global_K!)
    M::Matrix{Float64}          # 18×18 lumped mass, global (diagonal unless section.S ≠ 0)
    R::Matrix{Float64}          # 18×18 transformation GCS→LCS
    LCS::Vector{Vector{Float64}}  # Local axes [x̂, ŷ, ẑ] in GCS
    _ecoords_e::Matrix{Float64} # Node coords in element frame (3×2)
    id::Symbol
    membrane_only::Bool         # In-plane stiffness only (no bending, shear, or drilling)
    material_axis::NTuple{3, Float64}     # global direction of the section's 1-axis; (0, 0, 0) = none
    reference_normal::NTuple{3, Float64}  # global direction of the section's +z side
    _log::Union{Nothing, EditLog}         # the edit log of the model that owns it (0060)

    function ShellTri3(nodes::NTuple{3, Node}, section::ShellSection; id::Symbol = :shell,
                       drilling_scale::Real = 1.0, membrane_only::Bool = false,
                       material_axis = nothing, reference_normal = (0.0, 0.0, 1.0))
        ds = _shell_drilling_scale(drilling_scale)
        axis = _shell_material_axis(material_axis)
        ref = _direction3(reference_normal, "reference_normal")
        _check_membrane_only(membrane_only, section)
        return new(nodes, section, ds, 0, Vector{Int64}(undef, 18),
                   _compute_triangle_area(nodes), zeros(18, 18), zeros(8, 18), zeros(18, 18),
                   zeros(18, 18), [zeros(3), zeros(3), zeros(3)], zeros(3, 2), id, membrane_only,
                   axis, ref, nothing)
    end
end

# The constructor's rules, applied also by assignment (`shell.drilling_scale = …`; 0060 §2.3).
function _shell_drilling_scale(drilling_scale::Real)
    (isfinite(drilling_scale) && drilling_scale >= 0) || throw(ArgumentError(
        "ShellTri3: drilling_scale = $drilling_scale must be finite and ≥ 0."))
    return Float64(drilling_scale)
end
_shell_material_axis(material_axis) =
    material_axis === nothing ? (0.0, 0.0, 0.0) : _direction3(material_axis, "material_axis")
function _check_membrane_only(membrane_only::Bool, section::ShellSection)
    (membrane_only && !iszero(section.B)) && throw(ArgumentError(
        "ShellTri3: membrane_only is refused for a section with coupling B ≠ 0 " *
        "(its in-plane response is not A alone)."))
    return nothing
end

"""A direction keyword (3 finite plain numbers, not all zero) as an `NTuple{3, Float64}`."""
function _direction3(v, name::String)
    (length(v) == 3 && all(x -> x isa Real && isfinite(x), v) && any(!iszero, v)) ||
        throw(ArgumentError("ShellTri3: $name = $(repr(v)) must be 3 finite plain numbers, not all zero."))
    return (Float64(v[1]), Float64(v[2]), Float64(v[3]))
end

# =============================================================================
# Core Geometry Functions
# =============================================================================

"""Compute triangle area from three nodes: Area = 0.5 * ||(p2-p1) × (p3-p1)||"""
function _compute_triangle_area(nodes::NTuple{3, Node})
    p1 = [nodes[1].position[j] for j in 1:3]
    p2 = [nodes[2].position[j] for j in 1:3]
    p3 = [nodes[3].position[j] for j in 1:3]
    v1 = p2 - p1
    v2 = p3 - p1
    cross_prod = [v1[2]*v2[3] - v1[3]*v2[2],
                  v1[3]*v2[1] - v1[1]*v2[3],
                  v1[1]*v2[2] - v1[2]*v2[1]]
    return 0.5 * sqrt(sum(c^2 for c in cross_prod))
end

"""
    _ddot3(a, b)

The dot product of two 3-vectors as `dot(view, view)` computed it in the element frame
before it was written on tuples: for `Float64` that call went to BLAS `ddot`, whose
n = 3 result is the fma chain below (OpenBLAS, verified bitwise on arm64); any other
number type (dual numbers) took LinearAlgebra's generic `dot(::AbstractArray,
::AbstractArray)`, a sum started from zero.
"""
@inline _ddot3(a::NTuple{3, Float64}, b::NTuple{3, Float64}) =
    fma(a[3], b[3], fma(a[2], b[2], a[1] * b[1]))
@inline function _ddot3(a, b)
    s = zero(a[1] * b[1])
    return ((s + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3]
end

"""
    _shell_axes(p1, p2, p3) -> (E_G, ecoords_e, Ae)

The element frame of a flat triangle from its node positions `p1`, `p2`, `p3` (3-tuples,
metres), allocation-free and generic in the number type; the one implementation behind
`lcs!`, `_shell_frame`, the geometry check of a stiffness factor and the floor
condensation kernel.

- `E_G = (x̂, ŷ, ẑ)`, each a 3-tuple in global coordinates: x̂ along edge 1→2, ẑ the
  normal (x̂ × edge 1→3, normalised), ŷ = ẑ × x̂.
- `ecoords_e = ((0, 0), (x₂, y₂), (x₃, y₃))`: the nodes in the element frame.
- `Ae`: the area, (x₂ y₃ − y₂ x₃)/2 (`_tri_jacobian`).
"""
@inline function _shell_axes(p1, p2, p3)
    # Edges 1→2 and 1→3 (the Jacobian columns).
    j1 = (p2[1] - p1[1], p2[2] - p1[2], p2[3] - p1[3])
    j2 = (p3[1] - p1[1], p3[2] - p1[2], p3[3] - p1[3])
    # x̂ = edge 1→2 normalised.
    n = sqrt(j1[1]^2 + j1[2]^2 + j1[3]^2)
    x = (j1[1] / n, j1[2] / n, j1[3] / n)
    # ẑ = x̂ × edge 1→3, normalised.
    z1 = -x[3] * j2[2] + x[2] * j2[3]
    z2 =  x[3] * j2[1] - x[1] * j2[3]
    z3 = -x[2] * j2[1] + x[1] * j2[2]
    n = sqrt(z1^2 + z2^2 + z3^2)
    z = (z1 / n, z2 / n, z3 / n)
    # ŷ = ẑ × x̂.
    y = (-z[3] * x[2] + z[2] * x[3],
          z[3] * x[1] - z[1] * x[3],
         -z[2] * x[1] + z[1] * x[2])
    o = zero(x[1])
    ec = ((o, o), (_ddot3(j1, x), _ddot3(j1, y)), (_ddot3(j2, x), _ddot3(j2, y)))
    _, _, _, _, J = _tri_jacobian(ec)
    return (x, y, z), ec, J / 2.0
end

"""
    shell_centroid(elem::ShellElement) -> NamedTuple{(:x, :y)}

Plan centroid `(x = …, y = …)` of a shell element: the mean of its corners' global X and
Y (m). Membership and reads are by region and recovery row, never by centroid
(proposal 0037); this is a plotting and indexing helper.
"""
function shell_centroid(elem::ShellElement)
    x = sum(n.position[1] for n in elem.nodes) / length(elem.nodes)
    y = sum(n.position[2] for n in elem.nodes) / length(elem.nodes)
    return (x=x, y=y)
end

"""Node positions of a shell element, three 3-tuples (m)."""
@inline _shell_positions(elem::ShellElement) =
    (elem.nodes[1].position, elem.nodes[2].position, elem.nodes[3].position)

"""
    _tri_jacobian(ec) -> (a, b, c, d, J)

Edge components and twice the area of a triangle with element-frame node coordinates
`ec` (3×2 matrix, or three 2-tuples): a = x2 − x1, b = y2 − y1, c = x3 − x1,
d = y3 − y1, J = a d − b c.
"""
@inline function _tri_jacobian(ec)
    # Triangle with vertices at (x1,y1), (x2,y2), (x3,y3) in local coords
    a = _ec(ec, 2, 1) - _ec(ec, 1, 1)  # x2 - x1
    b = _ec(ec, 2, 2) - _ec(ec, 1, 2)  # y2 - y1
    c = _ec(ec, 3, 1) - _ec(ec, 1, 1)  # x3 - x1
    d = _ec(ec, 3, 2) - _ec(ec, 1, 2)  # y3 - y1
    return a, b, c, d, a * d - b * c  # J = 2 × Area
end
@inline _ec(ec::AbstractMatrix, i, j) = ec[i, j]
@inline _ec(ec::Tuple, i, j) = ec[i][j]

"""Compute shape function gradients and element area."""
function _compute_gradN_Ae!(gradN_e::AbstractMatrix, ecoords_e::AbstractMatrix)
    # Using standard area coordinates
    a, b, c, d, J = _tri_jacobian(ecoords_e)
    
    # ∂N/∂x, ∂N/∂y for each node
    gradN_e[1, 1] = (b - d) / J
    gradN_e[2, 1] = d / J
    gradN_e[3, 1] = -b / J
    gradN_e[1, 2] = (c - a) / J
    gradN_e[2, 2] = -c / J
    gradN_e[3, 2] = a / J
    
    return gradN_e, J / 2.0  # Area
end

# =============================================================================
# Strain-Displacement Matrices (B-matrices)
# =============================================================================

"""
Membrane strain-displacement matrix Bm (3×18).

Maps nodal DOFs to in-plane strains [εxx, εyy, γxy].
Uses constant strain triangle (CST) formulation.
"""
function _Bmmat!(Bm::AbstractMatrix, gradN::AbstractMatrix)
    fill!(Bm, zero(eltype(Bm)))
    for i in 1:3
        offset = (i - 1) * 6
        Bm[1, offset + 1] = gradN[i, 1]       # ∂u/∂x → εxx
        Bm[2, offset + 2] = gradN[i, 2]       # ∂v/∂y → εyy
        Bm[3, offset + 1] = gradN[i, 2]       # ∂u/∂y → γxy
        Bm[3, offset + 2] = gradN[i, 1]       # ∂v/∂x → γxy
    end
    return Bm
end

"""
Bending curvature-displacement matrix Bb (3×18).

Maps nodal DOFs to curvatures [κxx, κyy, κxy]: the constant curvature of the linear
Reissner–Mindlin rotation field Σ hᵢθᵢ (the corner part of the MITC3+ bending; the bubble
part is in `_add_mitc3plus_bending_shear!`).
"""
function _Bbmat!(Bb::AbstractMatrix, gradN::AbstractMatrix)
    fill!(Bb, zero(eltype(Bb)))
    for i in 1:3
        offset = (i - 1) * 6
        Bb[1, offset + 5] = gradN[i, 1]       # ∂θy/∂x → κxx
        Bb[2, offset + 4] = -gradN[i, 2]      # -∂θx/∂y → κyy
        Bb[3, offset + 4] = -gradN[i, 1]      # -∂θx/∂x → κxy
        Bb[3, offset + 5] = gradN[i, 2]       # ∂θy/∂y → κxy
    end
    return Bb
end

# =============================================================================
# Stiffness Matrix Assembly
# =============================================================================

"""Add B'DB contribution to upper triangle of K, then complete lower triangle."""
function _add_btdb!(K::AbstractMatrix, B::AbstractMatrix,
                    factor::Real, D::AbstractMatrix, DB::AbstractMatrix)
    # DB = D * B
    mul!(DB, D, B)
    
    # K += factor * B' * DB (upper triangle only)
    n = size(B, 2)
    for j in 1:n
        for i in 1:j
            for k in axes(B, 1)
                K[i, j] += factor * B[k, i] * DB[k, j]
            end
        end
    end
    
    return K
end

"""
    _add_equilibrated_drilling!(K, gradN, scale, Kw = K, zc = 0) -> K

Penalize, at each node, the gap between the drilling rotation θz and the
triangle's constant in-plane rotation at height `zc` above the reference surface,

    ω(zc) = ½ (∂v/∂x − ∂u/∂y) − (zc/2)(∂θx/∂x + ∂θy/∂y),

from u(z) = u + z·θy, v(z) = v − z·θx (`_Bbmat!` signs). `zc` is the section centroid
(`_shell_local_K` step 5; 0 for B = 0, which leaves the classical ω).

A rigid rotation about the shell normal has θz = ω at every node, so the
penalty stores no energy on any of the six rigid modes. It is the Hessian of
a potential of that relative rotation, and the nodal forces it produces sum to
zero force and zero moment. A diagonal spring on θz alone is anchored to the
ground and leaks moment out of the element.

`scale` multiplies the mean of the bending-rotation diagonals of `Kw` (default `K`
itself; for `ShellTri3`, the condensed MITC3+ stiffness: design note
docs/mitc3plus_plan.md §4.2, Q5, built with the reference-surface-invariant bending
stiffness, see [`_shell_local_K`](@ref) step 5).
That product is the stiffness of a pure drilling mode (ω = 0). `scale ≤ 0`
adds nothing.

This is the penalty form of tying the drilling rotation to the continuum spin
(Hughes & Brezzi, "On drilling degrees of freedom", CMAME 72 (1989) 105–121).
"""
function _add_equilibrated_drilling!(K::AbstractMatrix, gradN::AbstractMatrix, scale::Real,
                                     Kw::AbstractMatrix = K, zc = false)
    scale > 0.0 || return K
    kavg = _mean((Kw[4, 4], Kw[5, 5], Kw[10, 10], Kw[11, 11], Kw[16, 16], Kw[17, 17]))
    kpen = kavg * Float64(scale)
    kpen > 0.0 || return K

    # ω = Bω · d: the in-plane translations, and θx, θy when zc ≠ 0. Bω and Gᵢ are tuples, not
    # arrays, so the kernel allocates nothing whatever the compiler's escape analysis
    # decides (benchmark gate); the arithmetic is the same operation for operation.
    T = eltype(K)
    Bω = ntuple(Val(18)) do j
        i, r = divrem(j - 1, 6)                    # node i + 1, DOF r + 1
        r == 0 ? T(-0.5 * gradN[i + 1, 2]) :       # u
        r == 1 ? T( 0.5 * gradN[i + 1, 1]) :       # v
        iszero(zc) ? zero(T) :
        r == 3 ? T(-0.5 * zc * gradN[i + 1, 1]) :  # θx
        r == 4 ? T(-0.5 * zc * gradN[i + 1, 2]) :  # θy
        zero(T)
    end

    # K += kpen · Σᵢ Gᵢᵀ Gᵢ with Gᵢ = e_{θzᵢ} − Bω, so Gᵢ · d = θzᵢ − ω.
    @inbounds for i in 1:3
        k = (i - 1) * 6 + 6
        G = ntuple(j -> j == k ? T(-Bω[j] + 1.0) : -Bω[j], Val(18))
        for a in 1:18
            ga = kpen * G[a]
            iszero(ga) && continue
            for b in 1:18
                K[a, b] += ga * G[b]
            end
        end
    end
    return K
end

"""Complete lower triangle from upper triangle (symmetric matrix)."""
function _complete_lt!(K::AbstractMatrix)
    n = size(K, 1)
    for i in 2:n
        for j in 1:(i-1)
            K[i, j] = K[j, i]
        end
    end
    return K
end

# =============================================================================
# MITC3+ kernels (register A-44; design note docs/mitc3plus_plan.md §3)
# =============================================================================
#
# Flat-facet MITC3+ of Lee, Lee & Bathe (2014), Computers and Structures 138, 12–23
# (corpus `lee-lee-bathe-2014-mitc3plus`, cited [2014] with PDF page = printed − 11),
# in the element frame. 20 local DOFs: [u v w θx θy θz] × 3 corners, then the bubble
# b = (bx, by). Rotations θ = Σᵢ hᵢ θᵢ + f₄ b with h = (1 − r − s, r, s) and
# f₄ = 27 r s (1 − r − s): [2014] Eq. (7), PDF p. 2, written with b = θ₄ − θ̄ (θ̄ the
# corner mean), a change of the two internal variables only (note §3.3). r, s run from
# node 1 to nodes 2 and 3 ([2014] Eq. (1)). Signs as `_Bbmat!`: transverse shear
# γ = (w,x + θy, w,y − θx). θz takes no part (drilling is added after condensation).

"""
Distance d of the tying points (D), (E), (F) from the barycentre, [2014] Table 1 (PDF
p. 3); "we choose and always use the distance d = 1/10,000" ([2014] PDF p. 5).
"""
const MITC3PLUS_D = 1 / 10_000

"""
    _add_mitc3plus_tying!(B, k, α, β, r, s, xr, yr, xs, ys) -> B

Add α·e_rt + β·e_st, the displacement-based covariant transverse shear strains at the
point (r, s), to row `k` of `B` (20 columns). With the director equal to the facet
normal, e_rt = x,r·γ and e_st = x,s·γ up to the common factor t/4, which cancels
(note §3.2 item 3); x,r = (xr, yr), x,s = (xs, ys).
"""
@inline function _add_mitc3plus_tying!(B::AbstractMatrix, k::Int, α, β, r, s, xr, yr, xs, ys)
    px = α * xr + β * xs                 # coefficient of θy (γx = w,x + θy)
    py = α * yr + β * ys                 # minus the coefficient of θx (γy = w,y − θx)
    h = (1 - r - s, r, s)
    f4 = 27 * r * s * (1 - r - s)
    B[k, 3] -= α + β                     # w,r = w₂ − w₁, w,s = w₃ − w₁
    B[k, 9] += α
    B[k, 15] += β
    @inbounds for i in 1:3
        o = 6 * (i - 1)
        B[k, o + 4] -= h[i] * py
        B[k, o + 5] += h[i] * px
    end
    B[k, 19] -= f4 * py
    B[k, 20] += f4 * px
    return B
end

"""
    _mitc3plus_shear_B!(Bc, Bĉ, ec, d) -> (Bc, Bĉ)

The MITC3+ assumed transverse shear of [2014] Eq. (17) (PDF p. 4) on a flat triangle
with element-frame node coordinates `ec`, tying points of Table 1 (PDF p. 3) at
distance `d` (production: `MITC3PLUS_D`):

    γ(r, s) = Bc·u + (Bĉ·u / 3) · J⁻ᵀ (3s − 1, 1 − 3r)

- `Bc` (2×20): the Cartesian constant part, J⁻ᵀ of Eq. (15) (tying points (A), (B), (C)).
- `Bĉ` (1×20): ĉ of Eq. (16), (e_rt⁽ᶠ⁾ − e_rt⁽ᴰ⁾) − (e_st⁽ᶠ⁾ − e_st⁽ᴱ⁾), covariant.

J = [x,r x,s] is the constant Jacobian of the facet. Generic in the number type.
"""
function _mitc3plus_shear_B!(Bc::AbstractMatrix, Bĉ::AbstractMatrix, ec, d)
    xr, yr, xs, ys, J = _tri_jacobian(ec)
    T = eltype(Bc)
    fill!(Bc, zero(T))
    fill!(Bĉ, zero(T))
    o3 = one(T) / 3
    o6 = one(T) / 6
    tw3 = 2 * one(T) / 3
    g = (xr, yr, xs, ys)
    # Eq. (15): ê_rt = ⅔(e_rt⁽ᴮ⁾ − ½e_st⁽ᴮ⁾) + ⅓(e_rt⁽ᶜ⁾ + e_st⁽ᶜ⁾),
    #           ê_st = ⅔(e_st⁽ᴬ⁾ − ½e_rt⁽ᴬ⁾) + ⅓(e_rt⁽ᶜ⁾ + e_st⁽ᶜ⁾);
    # (A) = (1/6, 2/3), (B) = (2/3, 1/6), (C) = (1/6, 1/6).
    _add_mitc3plus_tying!(Bc, 1, tw3, -o3, tw3, o6, g...)     # (B)
    _add_mitc3plus_tying!(Bc, 1, o3, o3, o6, o6, g...)        # (C)
    _add_mitc3plus_tying!(Bc, 2, -o3, tw3, o6, tw3, g...)     # (A)
    _add_mitc3plus_tying!(Bc, 2, o3, o3, o6, o6, g...)        # (C)
    # Eq. (16): (D) = (1/3 + d, 1/3 − 2d), (E) = (1/3 − 2d, 1/3 + d), (F) = (1/3 + d, 1/3 + d).
    _add_mitc3plus_tying!(Bĉ, 1, one(T), -one(T), o3 + d, o3 + d, g...)   # (F)
    _add_mitc3plus_tying!(Bĉ, 1, -one(T), zero(T), o3 + d, o3 - 2d, g...) # (D)
    _add_mitc3plus_tying!(Bĉ, 1, zero(T), one(T), o3 - 2d, o3 + d, g...)  # (E)
    # Cartesian γ = J⁻ᵀ (e_rt, e_st), J⁻ᵀ = [ys −yr; −xs xr] / J (note §3.2 item 3).
    @inbounds for j in 1:20
        er, es = Bc[1, j], Bc[2, j]
        Bc[1, j] = (ys * er - yr * es) / J
        Bc[2, j] = (xr * es - xs * er) / J
    end
    return Bc, Bĉ
end

"""
    _add_mitc3plus_bending_shear!(K, Bb, DBb, Bc, DBc, Bĉ, gradN, ec, Ae, Db, H, d) -> K

Add the MITC3+ bending and transverse shear stiffness to the upper triangle of the
20×20 `K` (complete it with `_complete_lt!`), in closed form (note §3.5; no quadrature):

- corner bending A·Bbᵀ Db Bb, the constant curvature of Σ hᵢθᵢ (`_Bbmat!`);
- corner–bubble bending 0, since ∫∇f₄ dA = 0 (f₄ vanishes on the boundary);
- bubble–bubble bending from ∫∇f₄∇f₄ᵀ dA = (81/20)·A·Σₐ ∇λₐ∇λₐᵀ;
- shear A·Bcᵀ H Bc + (1/9)·tr(J⁻¹ H J⁻ᵀ V)·Bĉᵀ Bĉ, V = [A/2 A/4; A/4 A/2]
  (∫(3s − 1)² dA = ∫(1 − 3r)² dA = A/2, ∫(3s − 1)(1 − 3r) dA = A/4, ∫(3s − 1) dA =
  ∫(1 − 3r) dA = 0), with `Bc`, `Bĉ` from `_mitc3plus_shear_B!`.

`Db` (3×3) is the bending rigidity (t³/12·Dps for a homogeneous plate), `H` (2×2) the
transverse shear rigidity (κGt·I), `gradN` the Cartesian ∇λₐ (`_compute_gradN_Ae!`),
`Ae` the area, `d` the tying distance. Buffers: `Bb`, `DBb` 3×18; `Bc`, `DBc` 2×20;
`Bĉ` 1×20. Generic in the number type.
"""
function _add_mitc3plus_bending_shear!(K::AbstractMatrix, Bb::AbstractMatrix, DBb::AbstractMatrix,
                                       Bc::AbstractMatrix, DBc::AbstractMatrix, Bĉ::AbstractMatrix,
                                       gradN::AbstractMatrix, ec, Ae, Db::AbstractMatrix,
                                       H::AbstractMatrix, d)
    # Corner bending.
    _Bbmat!(Bb, gradN)
    _add_btdb!(K, Bb, Ae, Db, DBb)

    # Bubble bending. κ(f₄b) = g₁·L₁b + g₂·L₂b with g = ∇f₄ (`_Bbmat!` signs): L₁b =
    # (by, 0, −bx), L₂b = (0, −bx, by). Lp·e_α as (row of κ, sign), indexed [p][α].
    c = 81 * Ae / 20
    g11 = c * (gradN[1, 1]^2 + gradN[2, 1]^2 + gradN[3, 1]^2)
    g12 = c * (gradN[1, 1] * gradN[1, 2] + gradN[2, 1] * gradN[2, 2] + gradN[3, 1] * gradN[3, 2])
    g22 = c * (gradN[1, 2]^2 + gradN[2, 2]^2 + gradN[3, 2]^2)
    G = ((g11, g12), (g12, g22))
    L = (((3, -1), (1, 1)), ((2, -1), (3, 1)))
    @inbounds for β in 1:2, α in 1:β
        kαβ = zero(eltype(K))
        for p in 1:2, q in 1:2
            (i, si), (j, sj) = L[p][α], L[q][β]
            kαβ += (si * sj) * G[p][q] * Db[i, j]
        end
        K[18 + α, 18 + β] += kαβ
    end

    # Shear, constant part.
    _mitc3plus_shear_B!(Bc, Bĉ, ec, d)
    _add_btdb!(K, Bc, Ae, H, DBc)

    # Shear, linear part: (1/9)·tr(M V)·Bĉᵀ Bĉ with M = J⁻¹ H J⁻ᵀ, J⁻¹ rows
    # (ys, −xs)/J and (−yr, xr)/J.
    xr, yr, xs, ys, J = _tri_jacobian(ec)
    a1, a2 = ys / J, -xs / J
    b1, b2 = -yr / J, xr / J
    m11 = a1 * (H[1, 1] * a1 + H[1, 2] * a2) + a2 * (H[2, 1] * a1 + H[2, 2] * a2)
    m22 = b1 * (H[1, 1] * b1 + H[1, 2] * b2) + b2 * (H[2, 1] * b1 + H[2, 2] * b2)
    m12 = a1 * (H[1, 1] * b1 + H[1, 2] * b2) + a2 * (H[2, 1] * b1 + H[2, 2] * b2)
    m21 = b1 * (H[1, 1] * a1 + H[1, 2] * a2) + b2 * (H[2, 1] * a1 + H[2, 2] * a2)
    kĉ = (Ae / 2 * (m11 + m22) + Ae / 4 * (m12 + m21)) / 9
    @inbounds for j in 1:20
        cj = kĉ * Bĉ[1, j]
        for i in 1:j
            K[i, j] += Bĉ[1, i] * cj
        end
    end
    return K
end

"""
    _condense_bubble!(Kc, K) -> Kc

Static condensation of the bubble DOFs 19:20 of the symmetric 20×20 `K` into the 18×18
`Kc = K_cc − K_cb K_bb⁻¹ K_bc` ([2014] PDF p. 2: "static condensation can be carried
out on the element level for the rotations α₄ and β₄"; note §3.3). The bubble carries
no load (note §3.3), so the condensed load term is zero. K_bb⁻¹ is the explicit 2×2
inverse, so any number type passes. Reads only the upper triangle of `K`, as the kernels
fill it.
"""
function _condense_bubble!(Kc::AbstractMatrix, K::AbstractMatrix)
    @inbounds for j in 1:18
        w1, w2 = _bubble_weights(K, j)
        for i in 1:j
            Kc[i, j] = K[i, j] - K[i, 19] * w1 - K[i, 20] * w2
        end
    end
    return _complete_lt!(Kc)
end

"""Column `j` of `K_bb⁻¹ K_bc` (explicit 2×2 inverse) from the upper triangle of the
20×20 `K`: the bubble rotations of the corner unit vector `e_j` are minus these."""
@inline function _bubble_weights(K::AbstractMatrix, j::Int)
    p, q, r = K[19, 19], K[19, 20], K[20, 20]
    Δ = p * r - q * q
    return (r * K[j, 19] - q * K[j, 20]) / Δ, (p * K[j, 20] - q * K[j, 19]) / Δ
end

"""
    _condensed_shear!(Q, K, DBc) -> Q

Centroid transverse shear `Q = H·γ_c` as a 2×18 map of the corner DOFs (local), with the
bubble condensed as the stiffness condenses it (design note docs/mitc3plus_plan.md §6):
`Q = DBc[:, 1:18] − DBc[:, 19:20]·K_bb⁻¹K_bc`, where `DBc = H·Bc` is the constant part of
the MITC3+ assumed shear ([2014] Eq. (15), PDF p. 4) on the 20 DOFs and `K` the 20×20
upper triangle, both as `_add_mitc3plus_bending_shear!` leaves them. At the barycentre the
linear part Eq. (17) vanishes (3s − 1 = 1 − 3r = 0), and ∫(3s − 1) dA = ∫(1 − 3r) dA = 0,
so this is also the element mean of H·γ. Membrane, coupling and drilling do not reach
the bubble, so `K` may hold them.
"""
function _condensed_shear!(Q::AbstractMatrix, K::AbstractMatrix, DBc::AbstractMatrix)
    @inbounds for j in 1:18
        w1, w2 = _bubble_weights(K, j)
        Q[1, j] = DBc[1, j] - DBc[1, 19] * w1 - DBc[1, 20] * w2
        Q[2, j] = DBc[2, j] - DBc[2, 19] * w1 - DBc[2, 20] * w2
    end
    return Q
end

"""
    local_K(elem::ShellTri3) -> Matrix{Float64}

Compute 18×18 element stiffness matrix in local coordinates.

The stiffness combines (design note docs/mitc3plus_plan.md §3.3, §4):
- Membrane (CST) and, for a coupled section, the membrane–bending coupling B
- MITC3+ bending and transverse shear on 20 DOFs (corners + bubble rotations), the bubble
  condensed out
- Equilibrated drilling penalty (θz tied to the in-plane rotation), weighted from the
  condensed stiffness

Reads the section's A, B, D, As and the element's drilling_scale and membrane_only.
"""
local_K(elem::ShellTri3) = _shell_local_K(elem._ecoords_e, elem.area,
                                          _element_section(elem, _stored_axes(elem)...),
                                          elem.drilling_scale, elem.membrane_only)

"""
    _shell_local_K(ecoords_e, Ae, s, drilling_scale, membrane_only[, Br])

The `ShellTri3` local stiffness kernel (see [`local_K`](@ref)) from the element-frame
node coordinates `ecoords_e` (3×2), area `Ae` and section stiffnesses `s` (anything with
fields `A`, `B`, `D` (3×3) and `As` (2×2): a [`ShellSection`](@ref), or the same
matrices in dual numbers). Generic in the number type: buffers take the promoted type of
`ecoords_e`, `Ae` and the matrices, so dual-number inputs give the derivative of the
local stiffness.

1. Membrane: Ae·Bmᵀ A Bm (CST). A `membrane_only` element stops here (it refuses B ≠ 0).
2. Coupling (B ≠ 0 only): Ae·(Bmᵀ B Bb + Bbᵀ B Bm) on the corner DOFs, ε₀ the CST strains
   and κ the corner curvature (`_add_shell_coupling!`); B does not reach the bubble (its
   curvature integrates to zero over the element, design note §4.3).
3. MITC3+ bending and shear on the 20 local DOFs (`_add_mitc3plus_bending_shear!`), with
   bending rigidity D and transverse shear rigidity As, tying distance `MITC3PLUS_D`
   ([2014] PDF p. 5).
4. Static condensation of the bubble (`_condense_bubble!`) to 18×18.
5. Drilling penalty from the mean θx, θy diagonal of the condensed 18×18 (design note
   §4.2, Q5). Those diagonals see only D and As (membrane and coupling do not reach the
   θθ entries or the bubble). With coupling B ≠ 0 they are taken from the condensed
   bending and shear stiffness built with D* = D − B·A⁻¹·B instead of D (A-706): D
   depends on the reference surface (shifting it by e gives D + 2e·B + e²·A, so an
   offset homogeneous section has D = D_c + e²A and the penalty grew with e²), while
   D* does not (it is the inverse of the bending block of [A B; B D]⁻¹, the moment–
   curvature stiffness at N = 0, a property of the section, not of the reference
   surface; derived, ENGINEERING JUDGMENT: classical laminate theory has no corpus
   source, A-494). For a homogeneous offset section D* = D_c, so the penalty equals
   that of the same shell at its centroid (the rigid-link model). The tie is taken at
   the section centroid z_c = I(B)/I(A), I(X) = X₁₁ + X₂₂ + 2X₁₂ (A-706): I is
   invariant under in-plane rotation of the section and shifts with the reference
   surface (B + d·A), so z_c moves with it; for a homogeneous offset section B = z_c·A
   and z_c is its mid-plane. (For an unsymmetric laminate there is no single neutral
   surface; this z_c is a definition, ENGINEERING JUDGMENT.) With both, the element of
   an offset section equals the rigid-link model of the centroid shell up to
   discretization (test_shell_section, offset vs rigid link, O(h²)). B = 0: D* = D and
   z_c = 0, unchanged (bitwise).

Given an 8×18 `Br`, also writes there the centroid resultants
`[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (N/m, N·m/m, N/m; local axes) as a map of the
18 local DOFs, from the same matrices: N = A·Bm + B·Bb, M = B·Bm + D·Bb (the corner
curvature; the bubble's curvature vanishes at the barycentre), Q = As·γ_c
(`_condensed_shear!`). A `membrane_only` element has no bending or shear stiffness and
carries no M or Q: those rows are 0.

The section matrices are copied into `Matrix` buffers (one 3×3 for A then D, one 2×2 for
As) so the products go through the same BLAS calls as Asap 0.6's isotropic kernel.
"""
function _shell_local_K(ecoords_e::AbstractMatrix, Ae, s, drilling_scale,
                        membrane_only::Bool, Br = nothing)
    T = float(promote_type(eltype(ecoords_e), typeof(Ae), eltype(s.A), eltype(s.B),
                           eltype(s.D), eltype(s.As)))
    coupled = !iszero(s.B)
    membrane_only && coupled && throw(ArgumentError(
        "ShellTri3: membrane_only is refused for a section with coupling B ≠ 0."))
    gradN_e = zeros(T, 3, 2)
    B = zeros(T, 3, 18)              # Bm, then reused as Bb
    DB = zeros(T, 3, 18)             # A·Bm, then D·Bb
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, ecoords_e)
    C = copyto!(Matrix{T}(undef, 3, 3), s.A)   # A, then reused in place as D
    _Bmmat!(B, gradN_e)

    if membrane_only
        # In-plane element: w, θx, θy, and θz carry no stiffness from it.
        K = zeros(T, 18, 18)
        _add_btdb!(K, B, Ae, C, DB)
        _complete_lt!(K)
        if Br !== nothing
            Br[1:3, :] .= DB
            Br[4:8, :] .= 0
        end
        return K
    end

    # Membrane, coupling, bending and shear on [u v w θx θy θz]×3 + bubble (upper triangle).
    K20 = zeros(T, 20, 20)
    _add_btdb!(K20, B, Ae, C, DB)
    if Br !== nothing
        Br[1:3, :] .= DB                            # DB = A·Bm
        Br[4:6, :] .= 0     # rows 4:6 are added to below: never keep an earlier assembly's
    end
    Bm = coupled ? copy(B) : B                      # Bm is overwritten by Bb below
    Db = copyto!(C, s.D)                            # A is not needed after the membrane
    H = copyto!(Matrix{T}(undef, 2, 2), s.As)
    S = zeros(T, 3, 20)              # rows 1:2 H·Bc, row 3 Bĉ
    _add_mitc3plus_bending_shear!(K20, B, DB, zeros(T, 2, 20), view(S, 1:2, :),
                                  view(S, 3:3, :), gradN_e, ecoords_e, Ae, Db, H, MITC3PLUS_D)
    coupled && _add_shell_coupling!(K20, Bm, B, Ae, s.B, Br)   # B now holds Bb
    if Br !== nothing
        @views Br[4:6, :] .+= DB                    # DB = D·Bb (rows 4:6 hold B·Bm if coupled)
        _condensed_shear!(view(Br, 7:8, :), K20, view(S, 1:2, :))
    end
    K = _condense_bubble!(zeros(T, 18, 18), K20)

    # Drilling penalty. Ties θz to the element's own in-plane rotation, so a
    # rigid rotation stores no energy and the element leaks no moment. Weighted from the
    # reference-surface-invariant bending stiffness (step 5; A-706).
    Kw = coupled && drilling_scale > 0 ?
        _drilling_weight_matrix(gradN_e, ecoords_e, Ae, s, T) : K
    zc = coupled ? (s.B[1, 1] + s.B[2, 2] + 2 * s.B[1, 2]) / (s.A[1, 1] + s.A[2, 2] + 2 * s.A[1, 2]) : false
    _add_equilibrated_drilling!(K, gradN_e, drilling_scale, Kw, zc)

    return K
end

"""
    _drilling_weight_matrix(gradN_e, ecoords_e, Ae, s, T) -> Matrix (18×18)

The condensed MITC3+ bending and shear stiffness of the element on the bending stiffness
D* = D − B·A⁻¹·B of section `s` (no membrane, no coupling): the matrix whose θx, θy
diagonals weight the drilling penalty of a coupled section (`_shell_local_K` step 5,
A-706). Generic in the number type `T`.
"""
function _drilling_weight_matrix(gradN_e, ecoords_e, Ae, s, ::Type{T}) where {T}
    A = Matrix{T}(s.A); Bc = Matrix{T}(s.B)
    Dstar = Matrix{T}(s.D) - Bc * (A \ Bc)
    Dstar = (Dstar + Dstar') / 2                     # symmetric to round-off
    K20 = zeros(T, 20, 20)
    _add_mitc3plus_bending_shear!(K20, zeros(T, 3, 18), zeros(T, 3, 18), zeros(T, 2, 20),
                                  zeros(T, 2, 20), zeros(T, 1, 20), gradN_e, ecoords_e, Ae,
                                  Dstar, Matrix{T}(s.As), MITC3PLUS_D)
    return _condense_bubble!(zeros(T, 18, 18), K20)
end

"""
    _add_shell_coupling!(K, Bm, Bb, Ae, Bc, Br) -> K

Membrane–bending coupling of a section with B ≠ 0 on the corner DOFs: the off-diagonal
blocks of Ae·[Bm; Bb]ᵀ [0 B; B 0] [Bm; Bb], i.e. K += Ae·(Bmᵀ B Bb + Bbᵀ B Bm) (B is
symmetric, `ShellSection`), upper triangle of the 18 corner DOFs only, as the kernel
fills it. Given `Br` (8×18, rows 1:3 already A·Bm, rows 4:6 still zero), adds the
coupling resultants N += B·Bb and sets M = B·Bm, so N = A·ε₀ + B·κ and M = B·ε₀ + D·κ
once the kernel adds D·Bb.
"""
function _add_shell_coupling!(K::AbstractMatrix, Bm::AbstractMatrix, Bb::AbstractMatrix,
                              Ae, Bc::AbstractMatrix, Br)
    BBb = Bc * Bb                    # 3×18
    BBm = Bc * Bm
    @inbounds for j in 1:18, i in 1:j
        kij = zero(eltype(K))
        for k in 1:3
            kij += Bm[k, i] * BBb[k, j] + Bb[k, i] * BBm[k, j]
        end
        K[i, j] += Ae * kij
    end
    if Br !== nothing
        @views Br[1:3, :] .+= BBb
        Br[4:6, :] .= BBm
    end
    return K
end

"""
    _shell_K_global(elem::ShellTri3, X, s = elem.section, Br = nothing) -> Matrix

Global 18×18 stiffness of `elem` from node coordinates `X` (3×3, row = node, metres)
and section stiffnesses `s` in the section's own axes (a `ShellSection` or
`_dual_section`'s dual matrices), placed in the element axes of `X` by
`_element_section`; generic in the number type. drilling_scale and membrane_only come from `elem`. Same functions as
`lcs!` → `R!` → `global_K!`: `_shell_frame`, `_build_transformation!`, `_shell_local_K`,
`_shell_K_to_global!`. Given an 8×18 `Br` (of the promoted type), also writes there the
global centroid resultant map `Br_local·R`, as `global_K!` stores in `elem._Br`.
"""
function _shell_K_global(elem::ShellTri3, X::AbstractMatrix, s = elem.section, Br = nothing)
    E_G, ecoords_e, Ae = _shell_frame(X)
    se = _element_section(elem, (E_G[1, 1], E_G[2, 1], E_G[3, 1]), (E_G[1, 3], E_G[2, 3], E_G[3, 3]), s)
    Kl = _shell_local_K(ecoords_e, Ae, se, elem.drilling_scale, elem.membrane_only, Br)
    R = zeros(eltype(Kl), 18, 18)
    _build_transformation!(R, E_G)
    Br === nothing || (Br .= Br * R)
    return _shell_K_to_global!(zeros(eltype(Kl), 18, 18), Kl, R)
end

"""
    _ORIENT_RTOL

A section counts as isotropic (rotation-free) when each anisotropic residual of A, D and
As (A₁₁ − A₂₂, A₁₃, A₂₃, A₃₃ − (A₁₁ − A₁₂)/2; As₁₁ − As₂₂, As₁₂) is at most `_ORIENT_RTOL`
times the largest entry of its matrix, and its B as zero when max|Bᵢⱼ| ≤ `_ORIENT_RTOL`·
√(max|A|·max|D|). ENGINEERING JUDGMENT: the constructors leave residuals of a few ulp
(1e-16 relative); a residual below 1e-12 changes a result by less than that relative
amount, so treating it as zero is invisible, while a real anisotropy is far above it.
"""
const _ORIENT_RTOL = 1e-12
const _ORIENT_MIN_ANGLE = deg2rad(1.0)   # axis-to-normal and normal-to-reference limits (user, 16 Dec 2026)

_maxabs(M) = maximum(abs, M)
function _iso3(M)
    sc = _maxabs(M)
    r = max(abs(M[1, 1] - M[2, 2]), abs(M[1, 3]), abs(M[2, 3]), abs(M[3, 3] - (M[1, 1] - M[1, 2]) / 2))
    return r <= _ORIENT_RTOL * sc
end
_iso2(M) = max(abs(M[1, 1] - M[2, 2]), abs(M[1, 2])) <= _ORIENT_RTOL * _maxabs(M)
_zeroB(A, B, D) = iszero(B) || _maxabs(B) <= _ORIENT_RTOL * sqrt(_maxabs(A) * _maxabs(D))

"""
    _orientation_need(A, B, D, As) -> (axis::Bool, side::Bool)

Whether a section (Float64 matrices) needs a material axis (it is not isotropic) and a
side (it needs an axis, or B ≠ 0). See `_ORIENT_RTOL`.
"""
function _orientation_need(A, B, D, As)
    axis = !(_iso3(A) && _iso3(D) && _iso3(B) && _iso2(As))
    return (axis, axis || !_zeroB(A, B, D))
end
_orientation_need(s::ShellSection) = _orientation_need(s.A, s.B, s.D, s.As)
# `_dual_section` gives the need of the section and its seed together; a bare NamedTuple
# of matrices (a direct call of the kernel) is classified by its values.
_orientation_need(s::NamedTuple) = haskey(s, :need) ? s.need : _orientation_need(s.A, s.B, s.D, s.As)

const _FLIP3 = @SMatrix [1.0 1.0 -1.0; 1.0 1.0 -1.0; -1.0 -1.0 1.0]
const _FLIP2 = @SMatrix [1.0 -1.0; -1.0 1.0]

"""
    _element_section(elem::ShellTri3, x̂, ẑ, s = elem.section) -> (; A, B, D, As)

The section stiffnesses of `elem` in its element axes, from the element x axis `x̂` and
normal `ẑ` (unit 3-vectors in global coordinates, any number type) and the section `s`
in its own axes (a `ShellSection`, or `_dual_section`'s dual matrices). See Material
orientation in [`ShellTri3`](@ref):

- σ = sign(ẑ·r) with r the unit `reference_normal`, n = σẑ the oriented normal;
- the 1-axis m = a − (a·n)n normalised (a = `material_axis`), c = x̂·m, s = (n × x̂)·m,
  so m is at φ = atan(s, c) counter-clockwise about n from x̂;
- A′, B′, D′ = `_rotate_plane_stiffness`(·, c, s), As′ = `_rotate_shear_stiffness`(As, c, s)
  (the oriented frame x̂, n × x̂, n), each symmetrised (the products leave round-off);
- σ = −1: the element frame is (x̂, −y′, −z′), so ε and N keep their normal parts and flip
  the shear (Voigt S = diag(1, 1, −1)), κ and M also flip with z: A = S A′ S, D = S D′ S,
  B = −S B′ S, and (γxz, γyz) → (−γxz, γyz): As = J As′ J, J = diag(−1, 1).

An isotropic section with B = 0 is returned as is; isotropic with B ≠ 0 gets B·σ only.
Throws (naming the element) as listed in [`ShellTri3`](@ref).
"""
function _element_section(elem::ShellTri3, x, z, s = elem.section)
    need_axis, need_side = _orientation_need(s)
    need_side || return (A = s.A, B = s.B, D = s.D, As = s.As)
    need_axis || return (A = s.A, B = _section_side(elem, z) * s.B, D = s.D, As = s.As)
    all(iszero, elem.material_axis) && throw(ArgumentError(
        "ShellTri3 (id :$(elem.id), nodes at $(join(_fmt_xyz.(elem.nodes), ", "))): the section is not " *
        "isotropic, so the element needs a material_axis (the global direction of the section's " *
        "1-axis); none was given."))
    c, sn, σ = _material_frame(elem, x, z)
    sym(M) = (M + transpose(M)) / 2
    A = sym(_rotate_plane_stiffness(s.A, c, sn))
    B = sym(_rotate_plane_stiffness(s.B, c, sn))
    D = sym(_rotate_plane_stiffness(s.D, c, sn))
    As = sym(_rotate_shear_stiffness(s.As, c, sn))
    σ > 0 && return (A = A, B = B, D = D, As = As)
    return (A = A .* _FLIP3, B = -(B .* _FLIP3), D = D .* _FLIP3, As = As .* _FLIP2)
end

"""
    _material_frame(elem::ShellTri3, x̂, ẑ) -> (c, s, σ)

The material frame of `elem` relative to its element axes, from the element x axis `x̂`
and normal `ẑ` (unit 3-vectors, global, any number type): σ = `_section_side` (the frame's
z is n = σẑ), and the frame's x axis m, the unit projection of `material_axis` (global X
when none is given) onto the element plane, at angle φ counter-clockwise about n from x̂:
c = cos φ = x̂·m, s = sin φ = (n × x̂)·m. The frame's y is n × m. The section's own axes
and the resultant outputs are in this frame (see Material orientation in
[`ShellTri3`](@ref)). Throws, naming the element and the keyword to pass, when the side is
undefined (`_section_side`) or the axis is within 1° of the element normal.
"""
function _material_frame(elem::ShellTri3, x, z)
    σ = _section_side(elem, z)
    given = !all(iszero, elem.material_axis)
    a = given ? elem.material_axis : (1.0, 0.0, 0.0)
    n = (σ * z[1], σ * z[2], σ * z[3])
    la = sqrt(a[1]^2 + a[2]^2 + a[3]^2)
    an = (a[1] * n[1] + a[2] * n[2] + a[3] * n[3]) / la
    if abs(an) > cos(_ORIENT_MIN_ANGLE)
        what = given ? "material_axis = $(a)" : "global X (the default material axis)"
        throw(ArgumentError(
            "ShellTri3 (id :$(elem.id), nodes at $(join(_fmt_xyz.(elem.nodes), ", "))): $what is " *
            "$(round(rad2deg(acos(clamp(abs(_plain_value(an)), 0.0, 1.0))); sigdigits = 4))° from the " *
            "element normal, within 1°: its projection on the element plane is undefined. Pass a " *
            "material_axis that lies in (or near) the element's plane."))
    end
    m = (a[1] / la - an * n[1], a[2] / la - an * n[2], a[3] / la - an * n[3])
    lm = sqrt(m[1]^2 + m[2]^2 + m[3]^2)
    m = (m[1] / lm, m[2] / lm, m[3] / lm)
    y = (n[2] * x[3] - n[3] * x[2], n[3] * x[1] - n[1] * x[3], n[1] * x[2] - n[2] * x[1])
    return x[1] * m[1] + x[2] * m[2] + x[3] * m[3], y[1] * m[1] + y[2] * m[2] + y[3] * m[3], σ
end

"""
    _resultant_rotation(c, s, σ) -> SMatrix{8,8}

The map from the centroid resultants [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz] in element
axes to the material frame (`_material_frame`'s c, s, σ). First the side: with σ = −1 the
oriented frame is (x̂, −ŷ, −ẑ), so Nxy, Mxx, Myy and Qxz change sign (diag(1, 1, σ),
diag(σ, σ, 1), diag(σ, 1); the stiffness reflection of `_element_section`), then the
rotation by φ of a symmetric tensor (N, M: the stress transformation T of
[`_ply_Qbar`](@ref), applied to [Nxx, Nyy, Nxy] whose third entry is the tensor
component, not an engineering strain) and of a vector (Q, [c s; −s c]). Generic in the
number type.
"""
function _resultant_rotation(c, s, σ)
    o = zero(c)
    f = σ > 0 ? one(c) : -one(c)
    t11, t12, t13 = c^2, s^2, 2 * c * s
    t21, t22, t23 = s^2, c^2, -2 * c * s
    t31, t32, t33 = -c * s, c * s, c^2 - s^2
    return @SMatrix [t11 t12 f*t13 o o o o o;
                     t21 t22 f*t23 o o o o o;
                     t31 t32 f*t33 o o o o o;
                     o o o f*t11 f*t12 t13 o o;
                     o o o f*t21 f*t22 t23 o o;
                     o o o f*t31 f*t32 t33 o o;
                     o o o o o o f*c s;
                     o o o o o o -f*s c]
end

"""
    material_axes(elem::ShellTri3) -> (x, y, z)

The global unit vectors of the element's material frame: the frame its resultants are
reported in (`ShellInternalForces`, `bending_moments`, `membrane_forces`, recovery rows)
and its prescribed membrane forces are read in (A-497). z is the side `reference_normal`
picks, x the projection of `material_axis` (global X by default) onto the element plane,
y = z × x. Throws, naming the keyword to pass, where the frame is undefined (see
Material orientation in [`ShellTri3`](@ref)). Uses the axes stored by the last
`process!`.
"""
function material_axes(elem::ShellTri3)
    x̂, ẑ = _stored_axes(elem)
    c, s, σ = _material_frame(elem, x̂, ẑ)
    ŷ = (ẑ[2] * x̂[3] - ẑ[3] * x̂[2], ẑ[3] * x̂[1] - ẑ[1] * x̂[3], ẑ[1] * x̂[2] - ẑ[2] * x̂[1])
    x = ntuple(i -> c * x̂[i] + σ * s * ŷ[i], 3)       # m = c x̂ + s (n × x̂), n × x̂ = σ ŷ
    z = ntuple(i -> σ * ẑ[i], 3)
    y = (z[2] * x[3] - z[3] * x[2], z[3] * x[1] - z[1] * x[3], z[1] * x[2] - z[2] * x[1])
    return x, y, z
end

"""
    _section_side(elem::ShellTri3, ẑ) -> ±1

σ = sign(ẑ·r), r = `reference_normal`: +1 where the section's z is the element normal `ẑ`
(unit, global, any number type), −1 where it is −ẑ. Throws, naming the element, when ẑ
is within 1° of perpendicular to r (the side is undefined).
"""
function _section_side(elem::ShellTri3, z)
    r = elem.reference_normal
    zr = (z[1] * r[1] + z[2] * r[2] + z[3] * r[3]) / sqrt(r[1]^2 + r[2]^2 + r[3]^2)
    abs(zr) < sin(_ORIENT_MIN_ANGLE) && throw(ArgumentError(
        "ShellTri3 (id :$(elem.id), nodes at $(join(_fmt_xyz.(elem.nodes), ", "))): its normal is " *
        "$(round(rad2deg(acos(clamp(abs(_plain_value(zr)), 0.0, 1.0))); sigdigits = 4))° from " *
        "reference_normal = $(r), within 1° of perpendicular: which side is the section's top " *
        "is undefined. Give a reference_normal that crosses this element's plane."))
    return zr > 0 ? 1 : -1
end

"""The element axes (x̂, ẑ) stored by `lcs!`, as tuples."""
_stored_axes(elem::ShellTri3) = ((elem.LCS[1][1], elem.LCS[1][2], elem.LCS[1][3]),
                                 (elem.LCS[3][1], elem.LCS[3][2], elem.LCS[3][3]))

"""
    _shell_frame(X) -> (E_G, ecoords_e, Ae)

Element frame of a flat triangle from its node coordinates `X` (3×3, row = node,
metres): local axes `E_G` (columns x̂, ŷ, ẑ in global coordinates), node coordinates in
that frame `ecoords_e` (3×2) and area `Ae`. Generic in the number type; `lcs!` stores
exactly these (`LCS`, `ecoords_e`, `area`), and the sensitivity path evaluates them
with dual coordinates.
"""
function _shell_frame(X::AbstractMatrix)
    T = float(eltype(X))
    row(i) = (T(X[i, 1]), T(X[i, 2]), T(X[i, 3]))
    (x, y, z), ec, Ae = _shell_axes(row(1), row(2), row(3))
    E_G = T[x[1] y[1] z[1]; x[2] y[2] z[2]; x[3] y[3] z[3]]
    ecoords_e = T[ec[1][1] ec[1][2]; ec[2][1] ec[2][2]; ec[3][1] ec[3][2]]
    return E_G, ecoords_e, Ae
end

# =============================================================================
# Transformation Matrix
# =============================================================================

"""
Build 18×18 transformation matrix from global to local coordinates.

For each node, transforms [u,v,w,θx,θy,θz]_global → [u,v,w,θx,θy,θz]_local.
"""
function _build_transformation!(R::AbstractMatrix, E_G::AbstractMatrix)
    fill!(R, zero(eltype(R)))
    
    # E_G columns are local basis vectors in global coords
    # To transform from global to local: multiply by E_G'
    T3 = E_G'  # 3×3 transformation
    
    for node_idx in 1:3
        offset = (node_idx - 1) * 6
        
        # Translation DOFs
        for i in 1:3
            for j in 1:3
                R[offset + i, offset + j] = T3[i, j]
            end
        end
        
        # Rotation DOFs (same transformation)
        for i in 1:3
            for j in 1:3
                R[offset + 3 + i, offset + 3 + j] = T3[i, j]
            end
        end
    end
    
    return R
end

# =============================================================================
# Element Processing Functions
# =============================================================================

"""
    lcs!(elem::ShellElement)

Compute local coordinate system and element geometry (`ShellTri3`).
"""
function lcs!(elem::ShellElement)
    (x, y, z), ec, elem.area = _shell_axes(_shell_positions(elem)...)
    for i in 1:3, j in 1:2
        elem._ecoords_e[i, j] = ec[i][j]
    end
    
    # Store LCS axes
    elem.LCS[1] = collect(x)
    elem.LCS[2] = collect(y)
    elem.LCS[3] = collect(z)
    
    return elem
end

"""
    R!(elem::ShellElement)

Compute and store transformation matrix.
"""
function R!(elem::ShellElement)
    E_G = reduce(hcat, elem.LCS)  # Reconstruct E_G from stored LCS (infers Matrix{Float64}; a splat does not)
    _build_transformation!(elem.R, E_G)
    return elem
end

"""
    _shell_K_to_global!(K, Kl, R) -> K

Global shell stiffness `K = Rᵀ Kl R` (18×18). `R` is block-diagonal with the same
3×3 rotation `T = R[1:3, 1:3]` on all six DOF triples (see `_build_transformation!`),
so each 3×3 block is transformed as `Tᵀ K_ab T`. Generic in the number type: the
production path (`global_K!`) and the derivative path (`_shell_K_global`) both call it.
"""
function _shell_K_to_global!(K::AbstractMatrix, Kl::AbstractMatrix, R::AbstractMatrix)
    @inbounds for bj in 0:5, bi in 0:5
        oi = 3bi; oj = 3bj
        for j in 1:3
            w1 = Kl[oi+1, oj+1] * R[1, j] + Kl[oi+1, oj+2] * R[2, j] + Kl[oi+1, oj+3] * R[3, j]
            w2 = Kl[oi+2, oj+1] * R[1, j] + Kl[oi+2, oj+2] * R[2, j] + Kl[oi+2, oj+3] * R[3, j]
            w3 = Kl[oi+3, oj+1] * R[1, j] + Kl[oi+3, oj+2] * R[2, j] + Kl[oi+3, oj+3] * R[3, j]
            for i in 1:3
                K[oi+i, oj+j] = R[1, i] * w1 + R[2, i] * w2 + R[3, i] * w3
            end
        end
    end
    return K
end

"""
    global_K!(elem::ShellTri3)

Compute and store the global stiffness `K = Rᵀ K_local R` (`_shell_K_to_global!`) and,
in the same call and from the same matrices, the centroid resultant map
`Br = Br_local·R` (8×18, [`_shell_local_K`](@ref)), so the resultants a solve recovers
always belong to the stiffness it solved with (register A-8 piece 4).
"""
function global_K!(elem::ShellTri3)
    size(elem.K) == (18, 18) || (elem.K = zeros(18, 18))
    Br, R = elem._Br, elem.R
    Kl = _shell_local_K(elem._ecoords_e, elem.area, _element_section(elem, _stored_axes(elem)...),
                        elem.drilling_scale, elem.membrane_only, Br)
    _shell_K_to_global!(elem.K, Kl, R)
    # Br ← Br·R in place: R is block-diagonal with the same 3×3 rotation on all six DOF
    # triples (`_build_transformation!`), so each row's triple maps as (a₁ a₂ a₃)·T.
    @inbounds for b in 0:5, i in 1:8
        o = 3b
        a1, a2, a3 = Br[i, o+1], Br[i, o+2], Br[i, o+3]
        for j in 1:3
            Br[i, o+j] = a1 * R[1, j] + a2 * R[2, j] + a3 * R[3, j]
        end
    end
    return elem
end

"""
    process!(elem::ShellTri3)

Full element processing: compute LCS, R, K, and M.
"""
function process!(elem::ShellTri3)
    lcs!(elem)
    R!(elem)
    global_K!(elem)
    
    # Lumped mass matrix (if the section has mass): m·Ae/3 on each translation and
    # I·Ae/3 on each rotation (`_shell_local_mass`, lumped); a first mass moment couples
    # them, and that mass is not diagonal, so it is `global_mass`'s.
    sec = elem.section
    if !iszero(sec.S)
        elem.M .= global_mass(elem; type = MASS_LUMPED)
    elseif sec.m > 0.0
        mass_per_node = sec.m * elem.area / 3.0
        rot_inertia = sec.I * elem.area / 3.0
        fill!(elem.M, 0.0)
        for i in 1:3
            offset = (i - 1) * 6
            for d in 1:3
                elem.M[offset + d, offset + d] = mass_per_node
            end
            for d in 4:6
                elem.M[offset + d, offset + d] = rot_inertia
            end
        end
    end

    return elem
end

# =============================================================================
# Stress Recovery
# =============================================================================

"""
    stress(elem::ShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Mean membrane stresses [σxx, σyy, τxy] = [Nxx, Nyy, Nxy]/t (Pa) in the material frame (A-497):
the membrane forces ([`membrane_forces`](@ref)) over the section thickness. For an
isotropic section this is the plane-stress Dps·ε₀.
"""
stress(elem::ShellTri3, u_global::Vector{Float64}) = membrane_forces(elem, u_global) ./ elem.section.t

# =============================================================================
# DOF Indexing for Preprocessing
# =============================================================================

"""Assign global DOF indices for a ShellTri3 element."""
function populate_globalID!(elem::ShellTri3)
    elem.globalID = vcat([n.globalID for n in elem.nodes]...)
    return elem
end