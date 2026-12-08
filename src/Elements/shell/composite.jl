#=
Composite Shell Elements for Asap.jl
====================================

Triangular shell element for layered (composite) materials using Classical 
Laminate Theory (CLT) and ABD matrix formulation.

Same flat-facet MITC3+ kinematics as ShellTri3 (see `local_K`), with the laminate's
stiffness in place of the isotropic one.

Mathematical foundation:
- ABD matrices computed from ply stack using CLT
- Membrane-bending coupling (B matrix) included
- Transverse shear stiffness H with Vinson-Sierakowski correction

References:
[1] R.M. Jones, "Mechanics of Composite Materials", 2nd Ed., 1999
[2] Barbero, "Introduction to Composite Materials Design", 3rd Ed., 2015
[3] Lee, Lee & Bathe, "The MITC3+ shell element and its performance",
    Computers and Structures 138 (2014) 12–23

Original FinEtools implementation by Petr Krysl (FinEtoolsFlexStructures.jl)
Adapted for Asap.jl with permission - MIT License
=#

# _mean is defined in shell.jl and shared across the module

# =============================================================================
# CompositeShellTri3: 3-Node Triangular Shell with Laminate Material
# =============================================================================

"""
    CompositeShellTri3(nodes, laminate; id=:composite_shell)

A 3-node triangular shell element for layered composite materials.

Uses 6 DOFs per node: [u, v, w, θx, θy, θz] for a total of 18 DOFs.
Material stiffness is computed from Classical Laminate Theory using the 
ABD matrix formulation.

# Arguments
- `nodes::NTuple{3, Node}`: Three corner nodes (counter-clockwise order defines +Z normal)
- `laminate::Laminate`: Composite laminate definition (see `Laminate`)

# Optional
- `id::Symbol`: Element identifier (default: `:composite_shell`)

# Example
```julia
# Define plies
ply_0 = Ply("T300", 181e9, 10.3e9, 7.17e9, 0.28, 0.125e-3, 0.0; ρ=1600.0)
ply_90 = Ply("T300", 181e9, 10.3e9, 7.17e9, 0.28, 0.125e-3, 90.0; ρ=1600.0)

# Create symmetric laminate [0/90/90/0]
laminate = Laminate("CFRP_sym", [ply_0, ply_90, ply_90, ply_0])

# Create nodes
n1 = Node([0.0, 0.0, 0.0], :free)
n2 = Node([1.0, 0.0, 0.0], :free)
n3 = Node([0.5, 1.0, 0.0], :free)

# Create composite shell element
shell = CompositeShellTri3((n1, n2, n3), laminate)
```

# Constitutive Relation
The laminate constitutive relation is:
```
[N]   [A  B] [ε₀]
[M] = [B  D] [κ ]
```
where:
- N: membrane forces [Nxx, Nyy, Nxy] (N/m)
- M: bending moments [Mxx, Myy, Mxy] (N·m/m)
- ε₀: mid-plane strains
- κ: curvatures
- A: membrane stiffness (N/m)
- B: extension-bending coupling (N)
- D: bending stiffness (N·m)
"""
mutable struct CompositeShellTri3 <: ShellElement
    nodes::NTuple{3, Node}
    laminate::Laminate
    elementID::Int64
    globalID::Vector{Int64}     # 18 DOFs
    area::Float64               # [m²]
    K::Matrix{Float64}          # 18×18 global stiffness
    M::Matrix{Float64}          # 18×18 lumped mass
    R::Matrix{Float64}          # 18×18 transformation GCS→LCS
    LCS::Vector{Vector{Float64}}  # Local axes [x̂, ŷ, ẑ] in GCS
    ecoords_e::Matrix{Float64}  # Node coords in element frame (3×2)
    id::Symbol
    
    function CompositeShellTri3(
        nodes::NTuple{3, Node},
        laminate::Laminate;
        id::Symbol = :composite_shell
    )
        new(
            nodes,
            laminate,
            0,
            Vector{Int64}(undef, 18),
            0.0,
            zeros(18, 18),
            zeros(18, 18),
            zeros(18, 18),
            [zeros(3), zeros(3), zeros(3)],
            zeros(3, 2),
            id
        )
    end
end

# =============================================================================
# Composite Stiffness Matrix Assembly
# =============================================================================

"""
    local_K(elem::CompositeShellTri3) -> Matrix{Float64}

18×18 element stiffness in the element frame: **MITC3+ (flat-facet)** with a laminate
(Lee, Lee & Bathe 2014, Computers and Structures 138, 12–23, corpus
`lee-lee-bathe-2014-mitc3plus`; design note `docs/mitc3plus_plan.md` §3, §4.3), the same
kinematics as `ShellTri3`:

- membrane A and extension–bending coupling B on the corner DOFs (CST strains ε₀ and the
  constant corner curvature κ, `_Bmmat!`, `_Bbmat!`): Ae·[Bm; Bb]ᵀ [A B; Bᵀ 0] [Bm; Bb];
- bending D and transverse shear H through the MITC3+ kernel
  (`_add_mitc3plus_bending_shear!`: cubic-bubble rotation, [2014] Eq. (7), and the
  assumed transverse shear of Eq. (17)); the bubble is condensed (`_condense_bubble!`);
- the equilibrated drilling penalty (`_add_equilibrated_drilling!`, scale 1), added after
  condensation (note §4.2, Q5).

The coupling B does not reach the bubble: ε₀ is constant and the bubble curvature
integrates to zero over the element (f₄ = 0 on the boundary), so ∫ε₀ᵀ B κ_bubble dA = 0
(note §4.3, derived). No shear stabilisation factor is applied to H (note §3.6, Q3).

ENGINEERING JUDGMENT (note Q7): [2014] and Lee & Bathe (2004) test isotropic homogeneous
shells only. Using the laminate's A, B, D and H in MITC3+ rests on the assumed-strain
field being independent of the material; the evidence is this package's own tests
(rank, isotropy, B-coupling and unsymmetric-laminate membrane and bending patch tests,
`test/elements/shell/test_composite_mitc3plus.jl`). Curved shells are faceted, each
node has 6 DOF (θz through the drilling penalty), and fold lines are facet-assembled.
"""
function local_K(elem::CompositeShellTri3)
    gradN = zeros(3, 2)
    _compute_gradN_Ae!(gradN, elem.ecoords_e)
    K20 = _composite_K20(elem.ecoords_e, gradN, elem.area, elem.laminate)
    K = _condense_bubble!(zeros(18, 18), K20)
    return _add_equilibrated_drilling!(K, gradN, 1.0)
end

"""
    _composite_K20(ec, gradN, Ae, lam) -> Matrix{Float64}

The uncondensed 20×20 laminate stiffness of [`local_K`](@ref) (corner DOFs
`[u v w θx θy θz]`×3, then the bubble (bx, by)), without drilling, **upper triangle
only** (as the MITC3+ kernel fills it; `_condense_bubble!` reads only that triangle).
`ec` element-frame node coordinates (3×2), `gradN` from `_compute_gradN_Ae!`, `Ae` the
area. Membrane and coupling rows have no bubble entries (columns 19:20 never written).
"""
function _composite_K20(ec::AbstractMatrix, gradN::AbstractMatrix, Ae::Float64, lam::Laminate)
    A, B, D = laminate_stiffnesses(lam)
    H = laminate_transverse_shear_stiffness(lam)
    K = zeros(20, 20)
    # Generalised strains [ε₀; κ] = Bε·d on the corner DOFs; [A B; Bᵀ 0] adds membrane
    # and both coupling blocks (B need not be symmetric), D goes through the kernel.
    Bε = zeros(6, 18)
    _Bmmat!(view(Bε, 1:3, :), gradN)
    _Bbmat!(view(Bε, 4:6, :), gradN)
    _add_btdb!(K, Bε, Ae, [A B; B' zeros(3, 3)], zeros(6, 18))
    _add_mitc3plus_bending_shear!(K, zeros(3, 18), zeros(3, 18), zeros(2, 20), zeros(2, 20),
                                  zeros(1, 20), gradN, ec, Ae, D, H, MITC3PLUS_D)
    return K
end

# =============================================================================
# Element Processing
# =============================================================================

"""
    global_K!(elem::CompositeShellTri3)

Compute and store global stiffness matrix.
"""
function global_K!(elem::CompositeShellTri3)
    K_local = local_K(elem)
    elem.K = elem.R' * K_local * elem.R
    return elem
end

"""
    process!(elem::CompositeShellTri3)

Full element processing: compute LCS, R, K, and M.
"""
function process!(elem::CompositeShellTri3)
    lcs!(elem)
    R!(elem)
    global_K!(elem)
    
    # Lumped mass matrix from laminate inertias
    ρ_area, ρ_inertia = laminate_inertias(elem.laminate)
    
    if ρ_area > 0.0
        mass_per_node = ρ_area * elem.area / 3.0
        rot_per_node = ρ_inertia * elem.area / 3.0
        
        fill!(elem.M, 0.0)
        for i in 1:3
            offset = (i - 1) * 6
            for d in 1:3
                elem.M[offset + d, offset + d] = mass_per_node
            end
            for d in 4:6
                elem.M[offset + d, offset + d] = rot_per_node
            end
        end
    end
    
    return elem
end

"""Assign global DOF indices for a CompositeShellTri3 element."""
function populate_globalID!(elem::CompositeShellTri3)
    elem.globalID = vcat([n.globalID[1:6] for n in elem.nodes]...)
    return elem
end

# =============================================================================
# Stress/Moment Recovery
# =============================================================================

"""
    membrane_forces(elem::CompositeShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Compute membrane forces [Nxx, Nyy, Nxy] in local coordinates (N/m).
"""
function membrane_forces(elem::CompositeShellTri3, u_global::Vector{Float64})
    u_elem = zeros(18)
    for (i, node) in enumerate(elem.nodes)
        for j in 1:6
            global_dof = node.globalID[j]
            u_elem[(i-1)*6 + j] = u_global[global_dof]
        end
    end
    
    u_local = elem.R * u_elem
    
    gradN_e = zeros(3, 2)
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, elem.ecoords_e)
    
    Bm = zeros(3, 18)
    Bb = zeros(3, 18)
    _Bmmat!(Bm, gradN_e)
    _Bbmat!(Bb, gradN_e)
    
    ε = Bm * u_local  # Mid-plane strains
    κ = Bb * u_local  # Curvatures
    
    A, B, _ = laminate_stiffnesses(elem.laminate)
    
    # N = A*ε + B*κ
    N = A * ε + B * κ
    
    return N
end

"""
    bending_moments(elem::CompositeShellTri3, u_global::Vector{Float64}) -> Vector{Float64}

Compute bending moments [Mxx, Myy, Mxy] in local coordinates (N·m/m).
"""
function bending_moments(elem::CompositeShellTri3, u_global::Vector{Float64})
    u_elem = zeros(18)
    for (i, node) in enumerate(elem.nodes)
        for j in 1:6
            global_dof = node.globalID[j]
            u_elem[(i-1)*6 + j] = u_global[global_dof]
        end
    end
    
    u_local = elem.R * u_elem
    
    gradN_e = zeros(3, 2)
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, elem.ecoords_e)
    
    Bm = zeros(3, 18)
    Bb = zeros(3, 18)
    _Bmmat!(Bm, gradN_e)
    _Bbmat!(Bb, gradN_e)
    
    ε = Bm * u_local
    κ = Bb * u_local
    
    _, B, D = laminate_stiffnesses(elem.laminate)
    
    # M = B*ε + D*κ
    M = B * ε + D * κ
    
    return M
end

"""
    ply_stresses(elem::CompositeShellTri3, u_global::Vector{Float64}, ply_idx::Int, z_position::Symbol=:middle)

Compute stresses in a specific ply at given through-thickness position.

# Arguments
- `ply_idx`: Index of ply (1 = bottom ply)
- `z_position`: `:top`, `:middle`, or `:bottom` of the ply

Returns: [σ1, σ2, τ12] in ply material coordinates (Pa)
"""
function ply_stresses(elem::CompositeShellTri3, u_global::Vector{Float64}, 
                      ply_idx::Int; z_position::Symbol=:middle)
    lam = elem.laminate
    @assert 1 <= ply_idx <= length(lam.plies) "Invalid ply index"
    
    # Get strains and curvatures
    u_elem = zeros(18)
    for (i, node) in enumerate(elem.nodes)
        for j in 1:6
            global_dof = node.globalID[j]
            u_elem[(i-1)*6 + j] = u_global[global_dof]
        end
    end
    u_local = elem.R * u_elem
    
    gradN_e = zeros(3, 2)
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, elem.ecoords_e)
    
    Bm = zeros(3, 18)
    Bb = zeros(3, 18)
    _Bmmat!(Bm, gradN_e)
    _Bbmat!(Bb, gradN_e)
    
    ε0 = Bm * u_local  # Mid-plane strains
    κ = Bb * u_local   # Curvatures
    
    # Find z-coordinate of ply
    t_total = thickness(lam)
    z = -t_total / 2 - lam.offset
    for i in 1:(ply_idx-1)
        z += lam.plies[i].thickness
    end
    
    ply = lam.plies[ply_idx]
    z_local = if z_position == :bottom
        z
    elseif z_position == :top
        z + ply.thickness
    else  # :middle
        z + ply.thickness / 2
    end
    
    # Strain at z: ε(z) = ε0 + z*κ
    ε_z = ε0 + z_local * κ
    
    # Transform strain from laminate to ply coordinates
    θ = ply.angle * π / 180
    Tbar = _strain_transform_matrix(θ)
    ε_ply = Tbar * ε_z
    
    # Stress in ply coordinates: σ = Q * ε
    σ_ply = ply.Qbar * ε_ply
    
    return σ_ply
end

# Note: SurfaceLoad works with CompositeShellTri3 automatically since it's a ShellElement
