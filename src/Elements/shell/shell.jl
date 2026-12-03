#=
Shell Elements for Asap.jl
==========================

Full shell element implementation with membrane, bending, and transverse shear stiffness.
Based on the T3FF (Triangular Flat-Facet) formulation with Discrete Shear Gap (DSG) technology.

Mathematical foundation:
- Membrane: constant strain triangle (CST)
- Bending: Discrete Kirchhoff Triangle (DKT) style curvature-displacement
- Transverse Shear: DSG formulation to avoid shear locking

References:
[1] Cui et al, "Analysis of plates and shells using an edge-based smoothed FEM"
    Comput Mech (2010) 45:141–156, DOI 10.1007/s00466-009-0429-9
[2] Lyly, Stenberg, Vihinen, "A stable bilinear element for Reissner-Mindlin plate"
    CMAME 110 (1993) 343-357

Original FinEtools implementation by Petr Krysl (FinEtoolsFlexStructures.jl)
Adapted for Asap.jl with permission - MIT License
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
    ShellTri3(nodes, thickness, E, ν; id=:shell, ρ=0.0, κ=5/6, drilling_scale=1.0, shear_stab=5/18)

A 3-node triangular shell element with full membrane, bending, and transverse shear stiffness.

Uses 6 DOFs per node: [u, v, w, θx, θy, θz] for a total of 18 DOFs.
Suitable for flat or nearly-flat shell structures, plates, and slabs.

# Arguments
- `nodes::NTuple{3, Node}`: Three corner nodes (counter-clockwise order defines +Z normal)
- `thickness::Quantity{Length}`: Shell thickness
- `E::Quantity{Pressure}`: Young's modulus
- `ν::Real`: Poisson's ratio

# Optional
- `id::Symbol`: Element identifier (default: `:shell`)
- `ρ::Real`: Mass density in kg/m³ (default: 0.0)
- `κ::Real`: Shear correction factor (default: 5/6 ≈ 0.833 for rectangular sections)
- `drilling_scale::Real`: Drilling DOF stabilization scale (default: 1.0)
- `shear_stab::Real`: Lyly-Stenberg-Vihinen shear stabilization factor (default: 5/18 ≈ 0.278)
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
triangle's own in-plane rotation, relative to the average bending-rotation stiffness.
The penalty is self-equilibrated (no net force, no net moment). Values 0.1–1.0 are
typical. Set to 0.0 to disable (not recommended: the drilling rotation is then unrestrained).

**Shear stabilization (shear_stab)**: Controls the Lyly-Stenberg-Vihinen transverse shear 
stabilization. Factor appears as: t³/(t² + shear_stab·h²) where h² ≈ 2·Area.
Standard value 5/18 from [Lyly, Stenberg, Vihinen 1993].

# Example
```julia
n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :free)
n2 = Node([1.0u"m", 0.0u"m", 0.0u"m"], :free)
n3 = Node([0.5u"m", 1.0u"m", 0.0u"m"], :free)

# Default parameters
shell = ShellTri3((n1, n2, n3), 0.2u"m", 30e9u"Pa", 0.2)

# Custom parameters for thick shell
shell = ShellTri3((n1, n2, n3), 0.5u"m", 30e9u"Pa", 0.2; κ=0.9, drilling_scale=0.5)
```

# Mathematical Formulation
The element stiffness is K = Kₘ + Kᵦ + Kₛ + Kᵈ where:
- Kₘ: Membrane stiffness (in-plane)
- Kᵦ: Bending stiffness (curvature)
- Kₛ: Transverse shear stiffness (DSG formulation)
- Kᵈ: Equilibrated drilling penalty (θz tied to the element's in-plane rotation)

The shear stabilization factor follows Lyly-Stenberg-Vihinen (1993).
"""
mutable struct ShellTri3 <: ShellElement
    nodes::NTuple{3, Node}
    thickness::Float64          # [m]
    E::Float64                  # [Pa]
    ν::Float64                  # [-]
    ρ::Float64                  # [kg/m³]
    κ::Float64                  # Shear correction factor
    drilling_scale::Float64     # Drilling DOF stabilization scale
    shear_stab::Float64         # Shear stabilization factor
    elementID::Int64
    globalID::Vector{Int64}     # 18 DOFs
    area::Float64               # [m²]
    K::Matrix{Float64}          # 18×18 global stiffness
    M::Matrix{Float64}          # 18×18 lumped mass (diagonal)
    R::Matrix{Float64}          # 18×18 transformation GCS→LCS
    LCS::Vector{Vector{Float64}}  # Local axes [x̂, ŷ, ẑ] in GCS
    ecoords_e::Matrix{Float64}  # Node coords in element frame (3×2)
    id::Symbol
    membrane_only::Bool         # In-plane stiffness only (no bending, shear, or drilling)
    
    function ShellTri3(
        nodes::NTuple{3, Node},
        thickness::Quantity,
        E::Quantity,
        ν::Real;
        id::Symbol = :shell,
        ρ::Real = 0.0,
        κ::Real = 5.0/6.0,
        drilling_scale::Real = 1.0,
        shear_stab::Real = 5.0/18.0,
        membrane_only::Bool = false
    )
        @assert 0.0 <= ν < 0.5 "Poisson's ratio must be in [0, 0.5)"
        @assert 0.0 < κ <= 1.0 "Shear correction factor must be in (0, 1]"
        @assert drilling_scale >= 0.0 "Drilling scale must be non-negative"
        @assert shear_stab >= 0.0 "Shear stabilization must be non-negative"
        
        t = ustrip(u"m", thickness)
        E_val = ustrip(u"Pa", E)
        area = _compute_triangle_area(nodes)
        
        new(
            nodes,
            t,
            E_val,
            Float64(ν),
            Float64(ρ),
            Float64(κ),
            Float64(drilling_scale),
            Float64(shear_stab),
            0,
            Vector{Int64}(undef, 18),
            area,
            zeros(18, 18),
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
        thickness::Quantity,
        material::ShellMaterial;
        id::Symbol = :shell,
        κ::Real = 5.0/6.0,
        drilling_scale::Real = 1.0,
        shear_stab::Real = 5.0/18.0
    )
        @assert 0.0 < κ <= 1.0 "Shear correction factor must be in (0, 1]"
        @assert drilling_scale >= 0.0 "Drilling scale must be non-negative"
        @assert shear_stab >= 0.0 "Shear stabilization must be non-negative"
        
        t = ustrip(u"m", thickness)
        area = _compute_triangle_area(nodes)
        
        new(
            nodes,
            t,
            material.E,
            material.ν,
            material.ρ,
            Float64(κ),
            Float64(drilling_scale),
            Float64(shear_stab),
            0,
            Vector{Int64}(undef, 18),
            area,
            zeros(18, 18),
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
        thickness::Quantity,
        material::Material;
        id::Symbol = :shell
    )
        t = ustrip(u"m", thickness)
        E_val = ustrip(u"Pa", material.E)
        ρ_val = ustrip(u"kg/m^3", material.ρ)
        area = _compute_triangle_area(nodes)
        
        new(
            nodes,
            t,
            E_val,
            material.ν,
            ρ_val,
            5.0/6.0,
            1.0,
            5.0/18.0,
            0,
            Vector{Int64}(undef, 18),
            area,
            zeros(18, 18),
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

"""Extract node coordinates as 3×3 matrix (row = node, col = x,y,z)."""
function _get_coords(elem::ShellElement)
    ecoords = zeros(3, 3)
    for (i, node) in enumerate(elem.nodes)
        for j in 1:3
            ecoords[i, j] = ustrip(u"m", node.position[j])
        end
    end
    return ecoords
end

"""Compute triangle area from three nodes: Area = 0.5 * ||(p2-p1) × (p3-p1)||"""
function _compute_triangle_area(nodes::NTuple{3, Node})
    p1 = [ustrip(u"m", nodes[1].position[j]) for j in 1:3]
    p2 = [ustrip(u"m", nodes[2].position[j]) for j in 1:3]
    p3 = [ustrip(u"m", nodes[3].position[j]) for j in 1:3]
    v1 = p2 - p1
    v2 = p3 - p1
    cross_prod = [v1[2]*v2[3] - v1[3]*v2[2],
                  v1[3]*v2[1] - v1[1]*v2[3],
                  v1[1]*v2[2] - v1[2]*v2[1]]
    return 0.5 * sqrt(sum(c^2 for c in cross_prod))
end

"""Compute Jacobian matrix J0 (3×2) from node coordinates."""
function _compute_J!(J0::AbstractMatrix, ecoords::AbstractMatrix)
    # J0[:,1] = edge 1→2
    # J0[:,2] = edge 1→3
    for j in 1:3
        J0[j, 1] = ecoords[2, j] - ecoords[1, j]
        J0[j, 2] = ecoords[3, j] - ecoords[1, j]
    end
    return J0
end

"""
Compute element local coordinate system E_G (3×3).

Columns are: [x̂_e, ŷ_e, ẑ_e] expressed in global coordinates.
- x̂_e: along edge 1→2 (normalized)
- ẑ_e: normal to element (J0[:,1] × J0[:,2], normalized)
- ŷ_e: ẑ_e × x̂_e (completes right-handed system)
"""
function _compute_E_G!(E_G::AbstractMatrix, J0::AbstractMatrix)
    # x̂ = J0[:,1] normalized
    for j in 1:3
        E_G[j, 1] = J0[j, 1]
    end
    n = sqrt(E_G[1,1]^2 + E_G[2,1]^2 + E_G[3,1]^2)
    for j in 1:3
        E_G[j, 1] /= n
    end
    
    # ẑ = x̂ × J0[:,2] normalized (using J0[:,1] not normalized x̂)
    E_G[1, 3] = -E_G[3, 1] * J0[2, 2] + E_G[2, 1] * J0[3, 2]
    E_G[2, 3] =  E_G[3, 1] * J0[1, 2] - E_G[1, 1] * J0[3, 2]
    E_G[3, 3] = -E_G[2, 1] * J0[1, 2] + E_G[1, 1] * J0[2, 2]
    n = sqrt(E_G[1,3]^2 + E_G[2,3]^2 + E_G[3,3]^2)
    for j in 1:3
        E_G[j, 3] /= n
    end
    
    # ŷ = ẑ × x̂
    E_G[1, 2] = -E_G[3, 3] * E_G[2, 1] + E_G[2, 3] * E_G[3, 1]
    E_G[2, 2] =  E_G[3, 3] * E_G[1, 1] - E_G[1, 3] * E_G[3, 1]
    E_G[3, 2] = -E_G[2, 3] * E_G[1, 1] + E_G[1, 3] * E_G[2, 1]
    
    return E_G
end

"""Project global coords to element local 2D coords (3×2 matrix)."""
function _compute_ecoords_e!(ecoords_e::AbstractMatrix, J0::AbstractMatrix, E_G::AbstractMatrix)
    # Node 1 is at origin
    ecoords_e[1, 1] = zero(eltype(ecoords_e))
    ecoords_e[1, 2] = zero(eltype(ecoords_e))
    # Node 2: project J0[:,1] onto x̂, ŷ
    ecoords_e[2, 1] = dot(view(J0, :, 1), view(E_G, :, 1))
    ecoords_e[2, 2] = dot(view(J0, :, 1), view(E_G, :, 2))
    # Node 3: project J0[:,2] onto x̂, ŷ  
    ecoords_e[3, 1] = dot(view(J0, :, 2), view(E_G, :, 1))
    ecoords_e[3, 2] = dot(view(J0, :, 2), view(E_G, :, 2))
    return ecoords_e
end

"""Compute shape function gradients and element area."""
function _compute_gradN_Ae!(gradN_e::AbstractMatrix, ecoords_e::AbstractMatrix)
    # Triangle with vertices at (x1,y1), (x2,y2), (x3,y3) in local coords
    # Using standard area coordinates
    a = ecoords_e[2, 1] - ecoords_e[1, 1]  # x2 - x1
    b = ecoords_e[2, 2] - ecoords_e[1, 2]  # y2 - y1
    c = ecoords_e[3, 1] - ecoords_e[1, 1]  # x3 - x1
    d = ecoords_e[3, 2] - ecoords_e[1, 2]  # y3 - y1
    
    J = a * d - b * c  # 2 × Area
    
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

Maps nodal DOFs to curvatures [κxx, κyy, κxy].
Uses DKT-style formulation.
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

"""
Transverse shear strain-displacement matrix Bs (2×18).

Uses Discrete Shear Gap (DSG) formulation to avoid shear locking.
Averages contributions from three node orderings.
"""
function _Bsmat!(Bs::AbstractMatrix, ecoords_e::AbstractMatrix, Ae::Real)
    fill!(Bs, zero(eltype(Bs)))
    
    # Average three orderings for isotropy
    for ordering in [(1, 2, 3), (2, 3, 1), (3, 1, 2)]
        _add_Bsmat_ordering!(Bs, ecoords_e, Ae, ordering)
    end
    
    Bs .*= (1.0 / 3.0)
    return Bs
end

"""Add DSG shear contribution for one node ordering."""
function _add_Bsmat_ordering!(Bs::AbstractMatrix, ecoords_e::AbstractMatrix,
                              Ae::Real, ordering::NTuple{3, Int})
    s, p, q = ordering
    
    a = ecoords_e[p, 1] - ecoords_e[s, 1]
    b = ecoords_e[p, 2] - ecoords_e[s, 2]
    c = ecoords_e[q, 1] - ecoords_e[s, 1]
    d = ecoords_e[q, 2] - ecoords_e[s, 2]
    
    m = 1.0 / (2.0 * Ae)
    
    # Node s contributions
    co = (s - 1) * 6
    Bs[1, co + 3] += m * (b - d)
    Bs[1, co + 5] += m * Ae
    Bs[2, co + 3] += m * (c - a)
    Bs[2, co + 4] += m * (-Ae)
    
    # Node p contributions
    co = (p - 1) * 6
    Bs[1, co + 3] += m * d
    Bs[1, co + 4] += m * (-b * d / 2)
    Bs[1, co + 5] += m * (a * d / 2)
    Bs[2, co + 3] += m * (-c)
    Bs[2, co + 4] += m * (b * c / 2)
    Bs[2, co + 5] += m * (-a * c / 2)
    
    # Node q contributions
    co = (q - 1) * 6
    Bs[1, co + 3] += m * (-b)
    Bs[1, co + 4] += m * (b * d / 2)
    Bs[1, co + 5] += m * (-b * c / 2)
    Bs[2, co + 3] += m * a
    Bs[2, co + 4] += m * (-a * d / 2)
    Bs[2, co + 5] += m * (a * c / 2)
    
    return Bs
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
    z = zero(κ*G)
    return [κ*G  z;
            z    κ*G]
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

`scale` multiplies the mean of the bending-rotation diagonals already in `K`.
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

    # ω = Bω · d. Only the in-plane translations take part.
    Bω = zeros(eltype(K), 18)
    @inbounds for i in 1:3
        base = (i - 1) * 6
        Bω[base + 1] = -0.5 * gradN[i, 2]   # u
        Bω[base + 2] =  0.5 * gradN[i, 1]   # v
    end

    # K += kpen · Σᵢ Gᵢᵀ Gᵢ with Gᵢ = e_{θzᵢ} − Bω, so Gᵢ · d = θzᵢ − ω.
    G = zeros(eltype(K), 18)
    @inbounds for i in 1:3
        for j in 1:18
            G[j] = -Bω[j]
        end
        G[(i - 1) * 6 + 6] += 1.0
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

"""
    local_K(elem::ShellTri3) -> Matrix{Float64}

Compute 18×18 element stiffness matrix in local coordinates.

The stiffness combines:
- Membrane (in-plane stretch/shear)
- Bending (plate curvature)
- Transverse shear (DSG formulation with Lyly-Stenberg-Vihinen stabilization)
- Equilibrated drilling penalty (θz tied to the in-plane rotation)

Uses element's configurable parameters: κ (shear correction), drilling_scale, shear_stab.
"""
local_K(elem::ShellTri3) = _shell_local_K(elem.ecoords_e, elem.area, elem.thickness, elem.E,
                                          elem.ν, elem.κ, elem.shear_stab, elem.drilling_scale,
                                          elem.membrane_only)

"""
    _shell_local_K(ecoords_e, Ae, t, E, ν, κ, shear_stab, drilling_scale, membrane_only)

The `ShellTri3` local stiffness kernel (see [`local_K`](@ref)) from the element-frame
node coordinates `ecoords_e` (3×2), area `Ae`, thickness `t` and modulus `E`. Generic in
the number type: buffers take the promoted type of `ecoords_e`, `Ae`, `t` and `E`, so
dual-number inputs give the derivative of the local stiffness.
"""
function _shell_local_K(ecoords_e::AbstractMatrix, Ae, t, E, ν, κ, shear_stab,
                        drilling_scale, membrane_only::Bool)
    T = float(promote_type(eltype(ecoords_e), typeof(Ae), typeof(t), typeof(E)))
    # Preallocate
    K = zeros(T, 18, 18)
    gradN_e = zeros(T, 3, 2)
    Bm = zeros(T, 3, 18)
    Bb = zeros(T, 3, 18)
    Bs = zeros(T, 2, 18)
    DBm = zeros(T, 3, 18)
    DBb = zeros(T, 3, 18)
    DBs = zeros(T, 2, 18)
    
    # Compute gradients
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, ecoords_e)
    
    # Material matrices
    Dps = _plane_stress_D(E, ν)
    Dt = _transverse_shear_D(E, ν, κ)
    
    # Membrane stiffness: K_m = t * Ae * Bm' * Dps * Bm
    _Bmmat!(Bm, gradN_e)
    _add_btdb!(K, Bm, t * Ae, Dps, DBm)

    if membrane_only
        # In-plane element: w, θx, θy, and θz carry no stiffness from it.
        _complete_lt!(K)
        return K
    end
    
    # Bending stiffness: K_b = (t³/12) * Ae * Bb' * Dps * Bb
    _Bbmat!(Bb, gradN_e)
    _add_btdb!(K, Bb, (t^3 / 12.0) * Ae, Dps, DBb)
    
    # Transverse shear stiffness with Lyly-Stenberg-Vihinen stabilization
    # Shear factor: t³/(t² + shear_stab·h²) where h² ≈ 2·Ae
    shear_factor = (t^3 / (t^2 + shear_stab * 2.0 * Ae)) * Ae
    
    _Bsmat!(Bs, ecoords_e, Ae)
    _add_btdb!(K, Bs, shear_factor, Dt, DBs)
    
    # Complete symmetric matrix
    _complete_lt!(K)
    
    # Drilling penalty. Ties θz to the element's own in-plane rotation, so a
    # rigid rotation stores no energy and the element leaks no moment.
    _add_equilibrated_drilling!(K, gradN_e, drilling_scale)
    
    return K
end

"""
    _shell_K_global(elem::ShellTri3, X, t, E) -> Matrix

Global 18×18 stiffness of `elem` from node coordinates `X` (3×3, row = node, metres),
thickness `t` and modulus `E`, generic in the number type. The other properties (ν, κ,
shear_stab, drilling_scale, membrane_only) come from `elem`. Same functions as `lcs!` →
`R!` → `global_K!`: `_shell_frame`, `_build_transformation!`, `_shell_local_K`,
`_shell_K_to_global!`.
"""
function _shell_K_global(elem::ShellTri3, X::AbstractMatrix, t, E)
    E_G, ecoords_e, Ae = _shell_frame(X)
    T = float(promote_type(eltype(E_G), typeof(t), typeof(E)))
    Kl = _shell_local_K(ecoords_e, Ae, t, E, elem.ν, elem.κ, elem.shear_stab,
                        elem.drilling_scale, elem.membrane_only)
    R = zeros(T, 18, 18)
    _build_transformation!(R, E_G)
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
    J0 = zeros(T, 3, 2)
    E_G = zeros(T, 3, 3)
    ecoords_e = zeros(T, 3, 2)
    gradN = zeros(T, 3, 2)
    _compute_J!(J0, X)
    _compute_E_G!(E_G, J0)
    _compute_ecoords_e!(ecoords_e, J0, E_G)
    _, Ae = _compute_gradN_Ae!(gradN, ecoords_e)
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
    E_G, ecoords_e, elem.area = _shell_frame(_get_coords(elem))
    copyto!(elem.ecoords_e, ecoords_e)
    
    # Store LCS axes
    elem.LCS[1] = E_G[:, 1]
    elem.LCS[2] = E_G[:, 2]
    elem.LCS[3] = E_G[:, 3]
    
    return elem
end

"""
    R!(elem::ShellElement)

Compute and store transformation matrix.
"""
function R!(elem::ShellElement)
    E_G = hcat(elem.LCS...)  # Reconstruct E_G from stored LCS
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

Compute and store global stiffness matrix `K = Rᵀ K_local R` (`_shell_K_to_global!`).
"""
function global_K!(elem::ShellTri3)
    size(elem.K) == (18, 18) || (elem.K = zeros(18, 18))
    _shell_K_to_global!(elem.K, local_K(elem), elem.R)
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

"""
    bending_moments(elem::ShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Compute bending moments [Mxx, Myy, Mxy] in local coordinates.
"""
function bending_moments(elem::ShellTri3, u_global::Vector{Float64})
    # Extract element DOFs
    u_elem = zeros(18)
    for (i, node) in enumerate(elem.nodes)
        for j in 1:6
            global_dof = node.globalID[j]
            u_elem[(i-1)*6 + j] = u_global[global_dof]
        end
    end
    
    # Transform to local
    u_local = elem.R * u_elem
    
    # Compute curvature
    gradN_e = zeros(3, 2)
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, elem.ecoords_e)
    
    Bb = zeros(3, 18)
    _Bbmat!(Bb, gradN_e)
    
    κ = Bb * u_local
    
    # Compute moments: M = D_bending * κ where D_bending = (t³/12) * Dps
    Dps = _plane_stress_D(elem.E, elem.ν)
    M = (elem.thickness^3 / 12.0) * Dps * κ
    
    return M
end

# =============================================================================
# Zero-Allocation Bending Moments Workspace
# =============================================================================

"""
Thread-local workspace for zero-allocation `bending_moments!` calls.
Holds all temporary buffers needed to compute shell bending moments.
"""
struct ShellMomentWorkspace
    u_elem::Vector{Float64}     # length 18
    u_local::Vector{Float64}    # length 18
    gradN_e::Matrix{Float64}    # 3×2
    Bb::Matrix{Float64}         # 3×18
    κ::Vector{Float64}          # length 3
    Dps::Matrix{Float64}        # 3×3
end

function ShellMomentWorkspace()
    ShellMomentWorkspace(
        zeros(18), zeros(18), zeros(3, 2),
        zeros(3, 18), zeros(3), zeros(3, 3)
    )
end

# Per-thread pool, filled in `Asap.__init__` (see threading.jl).
const _MOMENT_WS = ShellMomentWorkspace[]

"""Fill the plane-stress D matrix (see `_plane_stress_D`) in place."""
function _plane_stress_D!(D::AbstractMatrix, E::Real, ν::Real)
    c = E / (1.0 - ν^2)
    z = zero(c)
    D[1,1] = c;       D[1,2] = c*ν;     D[1,3] = z
    D[2,1] = c*ν;     D[2,2] = c;       D[2,3] = z
    D[3,1] = z;       D[3,2] = z;       D[3,3] = c*(1.0-ν)/2.0
    return D
end

"""
    bending_moments!(M, elem, u_global [, ws])

Compute bending moments `[Mxx, Myy, Mxy]` in local coordinates,
writing into the pre-allocated 3-vector `M`.  **Zero heap allocations.**
"""
function bending_moments!(M::AbstractVector{Float64}, elem::ShellTri3,
                          u_global::Vector{Float64},
                          ws::ShellMomentWorkspace = _thread_buffer(_MOMENT_WS))
    # Extract element DOFs
    fill!(ws.u_elem, 0.0)
    @inbounds for i in 1:3
        base = (i - 1) * 6
        node = elem.nodes[i]
        for j in 1:6
            ws.u_elem[base + j] = u_global[node.globalID[j]]
        end
    end

    # Transform to local: u_local = R * u_elem
    mul!(ws.u_local, elem.R, ws.u_elem)

    # Curvature: κ = Bb * u_local
    _compute_gradN_Ae!(ws.gradN_e, elem.ecoords_e)
    _Bbmat!(ws.Bb, ws.gradN_e)
    mul!(ws.κ, ws.Bb, ws.u_local)

    # M = (t³/12) * Dps * κ
    _plane_stress_D!(ws.Dps, elem.E, elem.ν)
    mul!(M, ws.Dps, ws.κ)
    lmul!(elem.thickness^3 / 12.0, M)
    return M
end

# =============================================================================
# DOF Indexing for Preprocessing
# =============================================================================

"""Assign global DOF indices for a ShellTri3 element."""
function populate_globalID!(elem::ShellTri3)
    elem.globalID = vcat([n.globalID for n in elem.nodes]...)
    return elem
end