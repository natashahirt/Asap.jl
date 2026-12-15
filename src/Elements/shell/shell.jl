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
    ShellTri3(nodes, thickness, E, ν; ρ, id=:shell, κ=5/6, drilling_scale=1.0, membrane_only=false)

A 3-node flat triangular shell element, MITC3+ (flat-facet) of Lee, Lee & Bathe (2014),
"The MITC3+ shell element and its performance", Computers and Structures 138, 12–23:
membrane, Reissner–Mindlin bending and the MITC3+ assumed transverse shear.

Uses 6 DOFs per node: [u, v, w, θx, θy, θz] for a total of 18 DOFs. The element is a
flat facet: curved shells are faceted, fold lines are assembled facet to facet, and θz
(not in the paper, which has 5 DOF per node) carries a drilling penalty.
Suitable for flat or nearly-flat shell structures, plates, and slabs.

# Arguments
- `nodes::NTuple{3, Node}`: Three corner nodes (counter-clockwise order defines +Z normal)
- `thickness::Real`: Shell thickness (m)
- `E::Real`: Young's modulus (Pa)

Every value is a plain number in SI; the `Unitful` methods (`AsapUnitfulExt`) accept a
thickness and modulus as quantities and convert them once.
- `ν::Real`: Poisson's ratio

# Keywords
- `ρ::Real`: Mass density in kg/m³, required (no default: a missing density would make
  the mass silently zero; pass `ρ = 0.0` for a stiffness-only model)
- `id::Symbol`: Element identifier (default: `:shell`)
- `κ::Real`: Shear correction factor (default: 5/6 ≈ 0.833 for rectangular sections)
- `drilling_scale::Real`: Drilling DOF stabilization scale (default: 1.0)
- `membrane_only::Bool`: Keep only the membrane stiffness Kₘ (default: `false`). The element
  then resists in-plane stretch and shear and nothing else: `w`, `θx`, `θy`, and `θz` get no
  stiffness from it, so a node that only membrane elements touch must have those DOFs fixed.

# Formulation Parameters

**Shear correction factor (κ)**: Accounts for non-uniform shear stress distribution through 
thickness. Standard value 5/6 is for rectangular cross-sections. Use:
- κ = 5/6 (≈0.833): Rectangular sections (default)
- κ = 0.9: Parabolic shear distribution approximation
- κ = 1.0: No correction (conservative for thin shells)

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

# Default parameters
shell = ShellTri3((n1, n2, n3), 0.2, 30e9, 0.2; ρ=2400.0)

# Custom parameters for thick shell
shell = ShellTri3((n1, n2, n3), 0.5, 30e9, 0.2; ρ=2400.0, κ=0.9, drilling_scale=0.5)
```

# Mathematical Formulation
The element stiffness is K = condense(Kₘ + Kᵦ + Kₛ) + Kᵈ where:
- Kₘ: Membrane stiffness (CST)
- Kᵦ: Bending stiffness, rotations interpolated with the cubic bubble of [2014] Eq. (7)
- Kₛ: Transverse shear stiffness, the MITC3+ assumed shear of [2014] Eq. (17)
- condense: static condensation of the two bubble rotations ([2014] PDF p. 2)
- Kᵈ: Equilibrated drilling penalty (θz tied to the element's in-plane rotation)
"""
mutable struct ShellTri3 <: ShellElement
    nodes::NTuple{3, Node}
    thickness::Float64          # [m]
    E::Float64                  # [Pa]
    ν::Float64                  # [-]
    ρ::Float64                  # [kg/m³]
    κ::Float64                  # Shear correction factor
    drilling_scale::Float64     # Drilling DOF stabilization scale
    elementID::Int64
    globalID::Vector{Int64}     # 18 DOFs
    area::Float64               # [m²]
    K::Matrix{Float64}          # 18×18 global stiffness
    Br::Matrix{Float64}         # 8×18 centroid resultants from the global u_e, built with K (global_K!)
    M::Matrix{Float64}          # 18×18 lumped mass (diagonal)
    R::Matrix{Float64}          # 18×18 transformation GCS→LCS
    LCS::Vector{Vector{Float64}}  # Local axes [x̂, ŷ, ẑ] in GCS
    ecoords_e::Matrix{Float64}  # Node coords in element frame (3×2)
    id::Symbol
    membrane_only::Bool         # In-plane stiffness only (no bending, shear, or drilling)
    
    function ShellTri3(
        nodes::NTuple{3, Node},
        thickness::Real,
        E::Real,
        ν::Real;
        ρ::Real,
        id::Symbol = :shell,
        κ::Real = 5.0/6.0,
        drilling_scale::Real = 1.0,
        membrane_only::Bool = false
    )
        @assert 0.0 <= ν < 0.5 "Poisson's ratio must be in [0, 0.5)"
        @assert 0.0 < κ <= 1.0 "Shear correction factor must be in (0, 1]"
        @assert drilling_scale >= 0.0 "Drilling scale must be non-negative"
        
        area = _compute_triangle_area(nodes)
        
        new(
            nodes,
            thickness,
            E,
            Float64(ν),
            Float64(ρ),
            Float64(κ),
            Float64(drilling_scale),
            0,
            Vector{Int64}(undef, 18),
            area,
            zeros(18, 18),
            zeros(8, 18),
            zeros(18, 18),
            zeros(18, 18),
            [zeros(3), zeros(3), zeros(3)],
            zeros(3, 2),
            id,
            membrane_only
        )
    end
    
    # Constructor with ShellMaterial
    function ShellTri3(
        nodes::NTuple{3, Node},
        thickness::Real,
        material::ShellMaterial;
        id::Symbol = :shell,
        κ::Real = 5.0/6.0,
        drilling_scale::Real = 1.0
    )
        @assert 0.0 < κ <= 1.0 "Shear correction factor must be in (0, 1]"
        @assert drilling_scale >= 0.0 "Drilling scale must be non-negative"
        
        area = _compute_triangle_area(nodes)
        
        new(
            nodes,
            thickness,
            material.E,
            material.ν,
            material.ρ,
            Float64(κ),
            Float64(drilling_scale),
            0,
            Vector{Int64}(undef, 18),
            area,
            zeros(18, 18),
            zeros(8, 18),
            zeros(18, 18),
            zeros(18, 18),
            [zeros(3), zeros(3), zeros(3)],
            zeros(3, 2),
            id,
            false
        )
    end
    
    # Constructor with Material (Asap's frame material type)
    function ShellTri3(
        nodes::NTuple{3, Node},
        thickness::Real,
        material::Material;
        id::Symbol = :shell
    )
        E_val = material.E
        ρ_val = material.ρ
        area = _compute_triangle_area(nodes)
        
        new(
            nodes,
            thickness,
            E_val,
            material.ν,
            ρ_val,
            5.0/6.0,
            1.0,
            0,
            Vector{Int64}(undef, 18),
            area,
            zeros(18, 18),
            zeros(8, 18),
            zeros(18, 18),
            zeros(18, 18),
            [zeros(3), zeros(3), zeros(3)],
            zeros(3, 2),
            id,
            false
        )
    end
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
# Material Stiffness Matrices
# =============================================================================

"""
Plane stress constitutive matrix Dps (3×3), generic in the number type.

For membrane and bending: σ = Dps · ε
"""
function _plane_stress_D(E::Real, ν::Real)
    c = E / (1.0 - ν^2)
    return _plane_stress_D!(Matrix{typeof(c)}(undef, 3, 3), E, ν)
end

"""
Transverse shear constitutive matrix Dt (2×2).

For transverse shear: τ = Dt · γ
"""
function _transverse_shear_D(E::Real, ν::Real, κ::Real)
    G = E / (2.0 * (1.0 + ν))
    return _transverse_shear_D!(Matrix{typeof(κ*G)}(undef, 2, 2), E, ν, κ)
end

"""Fill the transverse shear D matrix (see `_transverse_shear_D`) in place."""
function _transverse_shear_D!(D::AbstractMatrix, E::Real, ν::Real, κ::Real)
    G = E / (2.0 * (1.0 + ν))
    z = zero(κ*G)
    D[1,1] = κ*G;     D[1,2] = z
    D[2,1] = z;       D[2,2] = κ*G
    return D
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
    _add_equilibrated_drilling!(K, gradN, scale) -> K

Penalize, at each node, the gap between the drilling rotation θz and the
triangle's constant in-plane rotation

    ω = ½ (∂v/∂x − ∂u/∂y).

A rigid rotation about the shell normal has θz = ω at every node, so the
penalty stores no energy on any of the six rigid modes. It is the Hessian of
a potential of that relative rotation, and the nodal forces it produces sum to
zero force and zero moment. A diagonal spring on θz alone is anchored to the
ground and leaks moment out of the element.

`scale` multiplies the mean of the bending-rotation diagonals already in `K`
(for `ShellTri3`, the condensed MITC3+ stiffness: design note docs/mitc3plus_plan.md
§4.2, Q5).
That product is the stiffness of a pure drilling mode (ω = 0). `scale ≤ 0`
adds nothing.

This is the penalty form of tying the drilling rotation to the continuum spin
(Hughes & Brezzi, "On drilling degrees of freedom", CMAME 72 (1989) 105–121).
"""
function _add_equilibrated_drilling!(K::AbstractMatrix, gradN::AbstractMatrix, scale::Real)
    scale > 0.0 || return K
    kavg = _mean((K[4, 4], K[5, 5], K[10, 10], K[11, 11], K[16, 16], K[17, 17]))
    kpen = kavg * Float64(scale)
    kpen > 0.0 || return K

    # ω = Bω · d. Only the in-plane translations take part. Bω and Gᵢ are tuples, not
    # arrays, so the kernel allocates nothing whatever the compiler's escape analysis
    # decides (benchmark gate); the arithmetic is the same operation for operation.
    T = eltype(K)
    Bω = ntuple(Val(18)) do j
        i, r = divrem(j - 1, 6)                    # node i + 1, DOF r + 1
        r == 0 ? T(-0.5 * gradN[i + 1, 2]) :       # u
        r == 1 ? T( 0.5 * gradN[i + 1, 1]) :       # v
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
- Membrane (CST)
- MITC3+ bending and transverse shear on 20 DOFs (corners + bubble rotations), the bubble
  condensed out
- Equilibrated drilling penalty (θz tied to the in-plane rotation), weighted from the
  condensed stiffness

Uses element's configurable parameters: κ (shear correction), drilling_scale.
"""
local_K(elem::ShellTri3) = _shell_local_K(elem.ecoords_e, elem.area, elem.thickness, elem.E,
                                          elem.ν, elem.κ, elem.drilling_scale,
                                          elem.membrane_only)

"""
    _shell_local_K(ecoords_e, Ae, t, E, ν, κ, drilling_scale, membrane_only[, Br])

The `ShellTri3` local stiffness kernel (see [`local_K`](@ref)) from the element-frame
node coordinates `ecoords_e` (3×2), area `Ae`, thickness `t` and modulus `E`. Generic in
the number type: buffers take the promoted type of `ecoords_e`, `Ae`, `t` and `E`, so
dual-number inputs give the derivative of the local stiffness.

1. Membrane: t·A·Bmᵀ Dps Bm (CST). A `membrane_only` element stops here.
2. MITC3+ bending and shear on the 20 local DOFs (`_add_mitc3plus_bending_shear!`), with
   bending rigidity Db = (t³/12)·Dps and transverse shear rigidity H = κGt·I
   (`_transverse_shear_D` is κG·I, Pa; times t gives N/m), tying distance
   `MITC3PLUS_D` ([2014] PDF p. 5).
3. Static condensation of the bubble (`_condense_bubble!`) to 18×18.
4. Drilling penalty from the mean θx, θy diagonal of the condensed 18×18 (design note
   §4.2, Q5): `_add_equilibrated_drilling!` takes that mean from the matrix it is given.

Given an 8×18 `Br`, also writes there the centroid resultants
`[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (N/m, N·m/m, N/m; local axes) as a map of the
18 local DOFs, from the same matrices: N = t·Dps·Bm, M = Db·Bb (the corner curvature; the
bubble's curvature vanishes at the barycentre), Q = H·γ_c (`_condensed_shear!`). A
`membrane_only` element has no bending or shear stiffness and carries no M or Q: those
rows are 0.
"""
function _shell_local_K(ecoords_e::AbstractMatrix, Ae, t, E, ν, κ,
                        drilling_scale, membrane_only::Bool, Br = nothing)
    T = float(promote_type(eltype(ecoords_e), typeof(Ae), typeof(t), typeof(E)))
    gradN_e = zeros(T, 3, 2)
    B = zeros(T, 3, 18)              # Bm, then reused as Bb
    DB = zeros(T, 3, 18)             # D·Bm, then D·Bb
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, ecoords_e)
    Dps = _plane_stress_D!(Matrix{T}(undef, 3, 3), E, ν)   # in T: reused in place as Db
    _Bmmat!(B, gradN_e)

    if membrane_only
        # In-plane element: w, θx, θy, and θz carry no stiffness from it.
        K = zeros(T, 18, 18)
        _add_btdb!(K, B, t * Ae, Dps, DB)
        _complete_lt!(K)
        if Br !== nothing
            Br[1:3, :] .= t .* DB
            Br[4:8, :] .= 0
        end
        return K
    end

    # Membrane, bending and shear on [u v w θx θy θz]×3 + bubble (upper triangle).
    K20 = zeros(T, 20, 20)
    _add_btdb!(K20, B, t * Ae, Dps, DB)
    Br === nothing || (Br[1:3, :] .= t .* DB)       # DB = Dps·Bm
    Db = Dps .= (t^3 / 12.0) .* Dps                 # Dps is not needed after the membrane
    H = _transverse_shear_D!(Matrix{T}(undef, 2, 2), E, ν, κ)
    H .= t .* H
    S = zeros(T, 3, 20)              # rows 1:2 H·Bc, row 3 Bĉ
    _add_mitc3plus_bending_shear!(K20, B, DB, zeros(T, 2, 20), view(S, 1:2, :),
                                  view(S, 3:3, :), gradN_e, ecoords_e, Ae, Db, H, MITC3PLUS_D)
    if Br !== nothing
        Br[4:6, :] .= DB                            # DB = Db·Bb
        _condensed_shear!(view(Br, 7:8, :), K20, view(S, 1:2, :))
    end
    K = _condense_bubble!(zeros(T, 18, 18), K20)

    # Drilling penalty. Ties θz to the element's own in-plane rotation, so a
    # rigid rotation stores no energy and the element leaks no moment.
    _add_equilibrated_drilling!(K, gradN_e, drilling_scale)

    return K
end

"""
    _shell_K_global(elem::ShellTri3, X, t, E, Br = nothing) -> Matrix

Global 18×18 stiffness of `elem` from node coordinates `X` (3×3, row = node, metres),
thickness `t` and modulus `E`, generic in the number type. The other properties (ν, κ,
drilling_scale, membrane_only) come from `elem`. Same functions as `lcs!` →
`R!` → `global_K!`: `_shell_frame`, `_build_transformation!`, `_shell_local_K`,
`_shell_K_to_global!`. Given an 8×18 `Br` (of the promoted type), also writes there the
global centroid resultant map `Br_local·R`, as `global_K!` stores in `elem.Br`.
"""
function _shell_K_global(elem::ShellTri3, X::AbstractMatrix, t, E, Br = nothing)
    E_G, ecoords_e, Ae = _shell_frame(X)
    T = float(promote_type(eltype(E_G), typeof(t), typeof(E)))
    Kl = _shell_local_K(ecoords_e, Ae, t, E, elem.ν, elem.κ, elem.drilling_scale,
                        elem.membrane_only, Br)
    R = zeros(T, 18, 18)
    _build_transformation!(R, E_G)
    Br === nothing || (Br .= Br * R)
    return _shell_K_to_global!(zeros(T, 18, 18), Kl, R)
end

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

Compute local coordinate system and element geometry (`ShellTri3` and
`CompositeShellTri3`).
"""
function lcs!(elem::ShellElement)
    (x, y, z), ec, elem.area = _shell_axes(_shell_positions(elem)...)
    for i in 1:3, j in 1:2
        elem.ecoords_e[i, j] = ec[i][j]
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
    Br, R = elem.Br, elem.R
    Kl = _shell_local_K(elem.ecoords_e, elem.area, elem.thickness, elem.E, elem.ν, elem.κ,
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
    
    # Lumped mass matrix (if density specified)
    if elem.ρ > 0.0
        mass_per_node = elem.ρ * elem.thickness * elem.area / 3.0
        rot_inertia = elem.ρ * (elem.thickness^3 / 12.0) * elem.area / 3.0
        
        fill!(elem.M, 0.0)
        for i in 1:3
            offset = (i - 1) * 6
            # Translational mass
            for d in 1:3
                elem.M[offset + d, offset + d] = mass_per_node
            end
            # Rotational inertia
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

Compute membrane stresses [σxx, σyy, τxy] in local coordinates.

# Arguments
- `elem`: Processed shell element
- `u_global`: Global displacement vector (must contain all 18 DOFs for this element)
"""
function stress(elem::ShellTri3, u_global::Vector{Float64})
    # Extract element DOFs from global vector
    u_elem = zeros(18)
    for (i, node) in enumerate(elem.nodes)
        for j in 1:3  # Only translation DOFs for membrane
            global_dof = node.globalID[j]
            u_elem[(i-1)*6 + j] = u_global[global_dof]
        end
    end
    
    # Transform to local
    u_local = elem.R * u_elem
    
    # Compute membrane strain
    gradN_e = zeros(3, 2)
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, elem.ecoords_e)
    
    Bm = zeros(3, 18)
    _Bmmat!(Bm, gradN_e)
    
    ε = Bm * u_local
    
    # Compute stress
    Dps = _plane_stress_D(elem.E, elem.ν)
    σ = Dps * ε
    
    return σ
end

"""Fill the plane-stress D matrix (see `_plane_stress_D`) in place."""
function _plane_stress_D!(D::AbstractMatrix, E::Real, ν::Real)
    c = E / (1.0 - ν^2)
    z = zero(c)
    D[1,1] = c;       D[1,2] = c*ν;     D[1,3] = z
    D[2,1] = c*ν;     D[2,2] = c;       D[2,3] = z
    D[3,1] = z;       D[3,2] = z;       D[3,3] = c*(1.0-ν)/2.0
    return D
end

# =============================================================================
# DOF Indexing for Preprocessing
# =============================================================================

"""Assign global DOF indices for a ShellTri3 element."""
function populate_globalID!(elem::ShellTri3)
    elem.globalID = vcat([n.globalID for n in elem.nodes]...)
    return elem
end