#=
Stiffness Matrix Module for Asap.jl
===================================

Provides element stiffness matrices using the natural deformation formulation
for improved numerical stability, with both Bernoulli-Euler (shear-rigid) and
Timoshenko (shear-flexible) beam formulations.

Natural Deformation Formulation:
The 12 Cartesian DOFs are transformed to 6 natural deformations:
- dN[1]: Axial elongation
- dN[2]: Symmetric bending in x1-x2 plane
- dN[3]: Anti-symmetric bending in x1-x2 plane  
- dN[4]: Symmetric bending in x1-x3 plane
- dN[5]: Anti-symmetric bending in x1-x3 plane
- dN[6]: Axial torque

This provides better numerical conditioning and clearer physical interpretation.

Eccentric connection support transforms element stiffness to account for
offset connections from node positions.

Mathematical formulations based on:
[1] J.H. Argyris, P.C. Dunne, D.W. Scharpf, "On large displacement-small strain 
    analysis of structures with rotational DOFs", CMAME 14 (1978) 401-451
[2] FinEtoolsFlexStructures.jl by Petr Krysl - MIT License

=#

using LinearAlgebra: mul!, Transpose, I

# =============================================================================
# Thread-Local Workspace Buffers
# =============================================================================

struct _KWorkspace{T}
    aN::Matrix{T}        # 6×12
    DN::Matrix{T}        # 6×6
    K_local::Matrix{T}   # 12×12
    temp6x12::Matrix{T}  # 6×12  (for mul! in natural stiffness)
    temp12x12::Matrix{T} # 12×12 (for mul! in the global transform)
    Te::Matrix{T}        # 12×12 (eccentricity transformation)
end

"""Frame stiffness workspace in number type `T`: Float64 for assembly (thread-local
pool below), a dual number type when the kernel is differentiated."""
_KWorkspace(::Type{T} = Float64) where {T} = _KWorkspace{T}(
    zeros(T, 6, 12), zeros(T, 6, 6), zeros(T, 12, 12),
    zeros(T, 6, 12), zeros(T, 12, 12), zeros(T, 12, 12)
)

# Per-thread pool, filled in `Asap.__init__` (see threading.jl).
const _K_WS_POOL = _KWorkspace{Float64}[]

@inline _get_k_ws() = _thread_buffer(_K_WS_POOL)

# =============================================================================
# Natural Deformation Formulation
# =============================================================================

"""
    local_cartesian_to_natural!(aN, L)

Compute transformation matrix from local Cartesian displacements to natural deformations.

Matrix defined in Eq (4.8) of Argyris, Dunne & Scharpf (1978).

# Arguments
- `aN`: Output 6×12 transformation matrix (modified in place)
- `L`: Element length [m]

# Natural deformations
1. Axial elongation
2. Symmetric bending (x1-x2)
3. Anti-symmetric bending (x1-x2)
4. Symmetric bending (x1-x3)
5. Anti-symmetric bending (x1-x3)
6. Torsional twist
"""
function local_cartesian_to_natural!(aN::AbstractMatrix, L)
    fill!(aN, zero(eltype(aN)))
    
    aN[1, 1] = -1;  aN[1, 7] = +1                           # Axial
    aN[2, 6] = +1;  aN[2, 12] = -1                          # Symmetric bending (x1-x2)
    aN[3, 2] = 2/L; aN[3, 6] = +1; aN[3, 8] = -2/L; aN[3, 12] = +1  # Anti-sym bending (x1-x2)
    aN[4, 5] = -1;  aN[4, 11] = +1                          # Symmetric bending (x1-x3)
    aN[5, 3] = 2/L; aN[5, 5] = -1; aN[5, 9] = -2/L; aN[5, 11] = -1  # Anti-sym bending (x1-x3)
    aN[6, 4] = -1;  aN[6, 10] = +1                          # Torsion
    
    return aN
end

"""
    natural_stiffness_bernoulli!(DN, E, G, A, I2, I3, J, L)

Natural stiffness matrix for Bernoulli-Euler (shear-rigid) beam.

# Arguments
- `DN`: Output 6×6 natural stiffness matrix
- `E`: Young's modulus [Pa]
- `G`: Shear modulus [Pa]  
- `A`: Cross-sectional area [m²]
- `I2`: Moment of inertia about local y (x1–x3 plane, `Section.Iy`) [m⁴]
- `I3`: Moment of inertia about local z (x1–x2 plane, `Section.Iz`) [m⁴]
- `J`: Torsional constant [m⁴]
- `L`: Element length [m]
"""
function natural_stiffness_bernoulli!(DN::AbstractMatrix, E, G, A, I2, I3, J, L)
    fill!(DN, zero(eltype(DN)))
    DN[1, 1] = E * A / L        # Axial
    DN[2, 2] = E * I3 / L       # Symmetric bending (x1-x2)
    DN[3, 3] = 3 * E * I3 / L   # Anti-symmetric bending (x1-x2)
    DN[4, 4] = E * I2 / L       # Symmetric bending (x1-x3)
    DN[5, 5] = 3 * E * I2 / L   # Anti-symmetric bending (x1-x3)
    DN[6, 6] = G * J / L        # Torsion
    return DN
end

"""
    natural_stiffness_timoshenko!(DN, E, G, A, I2, I3, J, Ay, Az, L)

Natural stiffness matrix for Timoshenko (shear-flexible) beam.

The shear correction modifies the anti-symmetric bending stiffnesses.

# Arguments
- `DN`: Output 6×6 natural stiffness matrix
- `E`: Young's modulus [Pa]
- `G`: Shear modulus [Pa]
- `A`: Cross-sectional area [m²]  
- `I2`: Moment of inertia about local y (x1–x3 plane, `Section.Iy`) [m⁴]
- `I3`: Moment of inertia about local z (x1–x2 plane, `Section.Iz`) [m⁴]
- `J`: Torsional constant [m⁴]
- `Ay`: Shear area in y-direction [m²]
- `Az`: Shear area in z-direction [m²]
- `L`: Element length [m]
"""
function natural_stiffness_timoshenko!(DN::AbstractMatrix, E, G, A, I2, I3, J, Ay, Az, L)
    fill!(DN, zero(eltype(DN)))
    
    DN[1, 1] = E * A / L        # Axial
    DN[2, 2] = E * I3 / L       # Symmetric bending (x1-x2)
    DN[4, 4] = E * I2 / L       # Symmetric bending (x1-x3)
    DN[6, 6] = G * J / L        # Torsion
    
    # Shear-corrected anti-symmetric bending
    Phi3 = 12 * E * I3 / (G * Ay * L^2)
    Phi2 = 12 * E * I2 / (G * Az * L^2)
    
    DN[3, 3] = 3 * E * I3 / L / (1 + Phi3)  # Anti-sym (x1-x2)
    DN[5, 5] = 3 * E * I2 / L / (1 + Phi2)  # Anti-sym (x1-x3)
    
    return DN
end

"""
    natural_stiffness!(DN, E, G, A, I2, I3, J, Ay, Az, L)

Natural stiffness matrix: Timoshenko when both shear areas are finite, Bernoulli–Euler
when both are `Inf`. `Section` refuses one finite and one infinite (conventions C-10).
"""
function natural_stiffness!(DN::AbstractMatrix, E, G, A, I2, I3, J, Ay, Az, L)
    if !isfinite(Ay) || !isfinite(Az)
        return natural_stiffness_bernoulli!(DN, E, G, A, I2, I3, J, L)
    else
        return natural_stiffness_timoshenko!(DN, E, G, A, I2, I3, J, Ay, Az, L)
    end
end

"""
    local_stiffness_natural!(K, E, G, A, I2, I3, J, Ay, Az, L, aN, DN, temp6x12)

Compute local stiffness matrix using natural deformation formulation.
Uses mul! to avoid intermediate allocations:
  K = aN' * DN * aN  →  temp = DN * aN;  K = aN' * temp

# Arguments
- `K`: Output 12×12 stiffness matrix
- Other parameters: Material and geometric properties
- `aN`: Pre-allocated 6×12 transformation matrix
- `DN`: Pre-allocated 6×6 natural stiffness matrix
- `temp6x12`: Pre-allocated 6×12 workspace
"""
function local_stiffness_natural!(K::AbstractMatrix, E, G, A, I2, I3, J, Ay, Az, L,
                                  aN::AbstractMatrix, DN::AbstractMatrix,
                                  temp6x12::AbstractMatrix)
    local_cartesian_to_natural!(aN, L)
    natural_stiffness!(DN, E, G, A, I2, I3, J, Ay, Az, L)
    mul!(temp6x12, DN, aN)          # 6×12 = 6×6 × 6×12
    mul!(K, transpose(aN), temp6x12) # 12×12 = 12×6 × 6×12
    return K
end

# =============================================================================
# Eccentricity Transformation
# =============================================================================

"""
    eccentricity_transformation!(Te, e_f1_1, e_f1_2, e_f2, e_f3)

Compute transformation matrix for eccentric beam connections.

When a beam is offset from the node positions, the stiffness must be
transformed to account for the rigid link between the node and beam end.

# Arguments
- `Te`: Output 12×12 transformation matrix
- `e_f1_1`: Axial eccentricity at start node [m]
- `e_f1_2`: Axial eccentricity at end node [m]
- `e_f2`: Transverse eccentricity in f2 (y) direction [m]
- `e_f3`: Transverse eccentricity in f3 (z) direction [m]

The transformation relates master (node) DOFs to slave (beam end) DOFs:
U_slave = Te * U_master
"""
function eccentricity_transformation!(Te::AbstractMatrix, e_f1_1, e_f1_2, e_f2, e_f3)
    fill!(Te, zero(eltype(Te)))

    # Identity blocks for direct DOF connections
    @inbounds begin
        Te[1,1] = 1.0; Te[2,2] = 1.0; Te[3,3] = 1.0
        Te[4,4] = 1.0; Te[5,5] = 1.0; Te[6,6] = 1.0
        Te[7,7] = 1.0; Te[8,8] = 1.0; Te[9,9] = 1.0
        Te[10,10] = 1.0; Te[11,11] = 1.0; Te[12,12] = 1.0
        
        # Coupling at start node (rows 1-3 from cols 4-6)
        Te[1, 4] = 0.0;    Te[1, 5] = e_f3;    Te[1, 6] = -e_f2
        Te[2, 4] = -e_f3;  Te[2, 5] = 0.0;     Te[2, 6] = e_f1_1
        Te[3, 4] = e_f2;   Te[3, 5] = -e_f1_1; Te[3, 6] = 0.0
        
        # Coupling at end node (rows 7-9 from cols 10-12)
        Te[7, 10] = 0.0;    Te[7, 11] = e_f3;    Te[7, 12] = -e_f2
        Te[8, 10] = -e_f3;  Te[8, 11] = 0.0;     Te[8, 12] = e_f1_2
        Te[9, 10] = e_f2;   Te[9, 11] = -e_f1_2; Te[9, 12] = 0.0
    end
    
    return Te
end

"""
    _offset_Te!(Te, element::Element, quantity::String) -> Te

The eccentricity transform of `element` written into `Te` (`eccentricity_transformation!`),
after the one rule for axial offsets (conventions C-9): `e_start_f1`, `e_end_f1` (slots
1-2) must be zero, else an `ArgumentError` names `quantity` and the element. The element
keeps its node-to-node length, so the length and end positions of a member with axial
offsets are not defined until rigid end zones are (register A-16, A-41(d), A-46).
`Element` refuses them at construction; this check catches a field set afterwards, on
every path that uses `Te`: stiffness, geometric stiffness, mass, recovery.
"""
function _offset_Te!(Te::AbstractMatrix, element::Element, quantity::String)
    e = element.eccentricity
    (e[1] == 0 && e[2] == 0) || _throw_axial_offset(element.id, element.elementID, e, quantity)
    return eccentricity_transformation!(Te, e...)
end

# Concrete arguments (not the element), so a caller holding an abstract `Element` calls it
# statically (no runtime dispatch on the hot path's error branch).
@noinline _throw_axial_offset(id::Symbol, eid::Int, e::NTuple{4, Float64}, quantity::String) =
    throw(ArgumentError(
    "$quantity of element (id :$id, elementID $eid) with axial " *
    "offsets (e_start_f1, e_end_f1) = ($(e[1]), " *
    "$(e[2])) m: the member's length and end positions are not defined " *
    "for axial offsets (rigid end zones are not defined; register A-41(d)). Use transverse " *
    "offsets only."))

"""
    _member_line_global(element, X_local, quantity::String) -> Matrix{Float64}

The global 12×12 form `Rᵀ X_local R` of a member matrix `X_local` (local geometric
stiffness, local mass) of a frame element, and on an eccentric `Element`
`Rᵀ Teᵀ X_local Te R`. An eccentric element is a member on the offset line tied to its
nodes by rigid arms, `u_member = Te u_node` (`eccentricity_transformation!`), and its
elastic stiffness is `Rᵀ Teᵀ K_l Te R` (`_frame_K_to_global!`); every other matrix of the
same member takes the same congruence (geometric stiffness: Register A-46; mass: A-16).
Without eccentricity the operations are exactly `R' * X_local * R`. Axial offsets throw,
naming `quantity` and the element (`_offset_Te!`).
"""
_member_line_global(element::FrameElement, X_local::Matrix{Float64}, quantity::String) =
    _member_line_congruence(element, X_local, element.R, quantity)

"""
    _member_line_congruence(element, X_local, R, quantity) -> Matrix

`_member_line_global` with the 12×12 rotation `R` given, generic in the number type:
`Rᵀ X_local R`, and `Rᵀ Teᵀ X_local Te R` on an eccentric `Element` (`Te` is constant:
the offsets are not parameters). The sensitivities pass a dual `R` built from dual end
positions (`_frame_geometry`, `_fill_R12!`); `_member_line_global` passes `element.R`.
"""
function _member_line_congruence(element::FrameElement, X_local::AbstractMatrix,
                                 R::AbstractMatrix, quantity::String)
    if element isa Element && has_eccentricity(element)
        Te = _offset_Te!(Matrix{Float64}(undef, 12, 12), element, quantity)
        X_local = transpose(Te) * X_local * Te
    end
    return R' * X_local * R
end


# =============================================================================
# Released-Element Local Stiffness (member end releases)
# =============================================================================

"""
    _condense_released_dofs!(K, released) -> K

Statically condense the `released` local DOFs out of the symmetric 12×12 frame stiffness
`K`, in place: the retained block becomes the Schur complement `K_rr − K_rc K_cc⁻¹ K_cr`
and the released rows and columns become zero. A member end release makes the force
conjugate to each released DOF zero (f_c = 0); eliminating u_c gives that complement
(McGuire, Gallagher & Ziemian, "Matrix Structural Analysis", 2nd ed., §7.4 (static
condensation) and §13.x (member releases); Kassimali, "Structural Analysis", 5th ed.,
Tables 8.1–8.2; Weaver & Gere, "Matrix Analysis of Framed Structures", 3rd ed., §6.5).
One DOF at a time: eliminating DOFs in turn gives the block complement (quotient
property of Schur complements); `K_cc` is non-singular for every release handled here.
Each update `K_ij −= K_ic K_cj / K_cc` keeps an exactly symmetric `K` symmetric.

A plane with both end rotations released (θz at DOFs 6 and 12: x–y plane, translations
2 and 8; θy at 5 and 11: x–z plane, translations 3 and 9) carries no end moment, so by
moment equilibrium about either end its end shears vanish, V·L = M_i + M_j = 0, whatever
the end translations: the condensed 2×2 block on (v_i, v_j) is exactly zero for any EI, L
and shear parameter Φ (statics only; ENGINEERING JUDGMENT hand derivation, register
A-1084; it agrees with the pinned–pinned member of Kassimali 5e Table 8.2, which keeps
only the axial terms). Computed, each entry of that block is a difference of near-equal
terms (12EI/L³-sized) that leaves rounding dust, so exactly those four entries per such
plane are set to zero after the condensation, in any number type. No other entry is
touched: every other entry of the condensed matrix is nonzero in closed form (EA/L, GJ/L, and for one released end the propped-cantilever
plane 12EI/((4 + Φ)L³)·[1 L −1; L L² −L; −1 −L 1], signs per plane) or is a structural
zero of the fixed-fixed matrix that the updates keep exactly zero (`0·x/k = 0`).
(Before 1.2.1 every entry below 1e-9·max|K| was cut, which on a short member, where
max|K| = 12EI/L³, removed real EA/L and 3EI/L: register A-1084.)
"""
function _condense_released_dofs!(K::AbstractMatrix, released)
    n = size(K, 1)
    @inbounds for c in released
        kcc = K[c, c]
        for j in 1:n, i in 1:n
            (i == c || j == c) && continue
            K[i, j] -= K[i, c] * K[c, j] / kcc
        end
        for k in 1:n
            K[k, c] = zero(eltype(K)); K[c, k] = zero(eltype(K))
        end
    end
    # Both end rotations of a plane released: its transverse block is exactly zero (docstring).
    @inbounds for (θi, θj, vi, vj) in ((6, 12, 2, 8), (5, 11, 3, 9))
        if θi in released && θj in released
            K[vi, vi] = K[vi, vj] = K[vj, vi] = K[vj, vj] = zero(eltype(K))
        end
    end
    return K
end

# Released DOFs condensed out of the fixed-fixed matrix, per release type.
# Local DOFs: 1-6 node i, 7-12 node j, each (u_x, u_y, u_z, theta_x, theta_y, theta_z).
_released_dofs(::Type{<:_FixedFreeBending}) = (11, 12)   # theta_y,j  theta_z,j
_released_dofs(::Type{<:_FreeFixedBending}) = (5, 6)     # theta_y,i  theta_z,i
_released_dofs(::Type{FreeFree})  = (5, 6, 11, 12)
_released_dofs(::Type{Joist})     = (5, 6, 11, 12)

# =============================================================================
# Frame element stiffness: the one kernel (Float64 assembly and derivatives)
# =============================================================================

"""
    _frame_local_K!(ws, release, L, E, G, A, Iz, Iy, J, Ay, Az) -> ws.K_local

The local 12×12 stiffness of a frame member with end-release type `release`, written
into `ws.K_local`, from its length `L` and section properties in SI (the order of
[`_frame_section_props`](@ref)). Generic in the number type: `ws` is a
`_KWorkspace{T}` (the thread-local Float64 one for assembly, a dual-number one for
derivatives), so the production path and the derivative path run the same code.

- `FixedFixed`: natural deformation formulation, `K = aNᵀ DN aN`, Bernoulli–Euler or
  Timoshenko from `Ay`, `Az` (`natural_stiffness!`). I2 = Iy (about local y), I3 = Iz (about local z).
- Released types: the fixed-fixed matrix (Bernoulli–Euler or Timoshenko from `Ay`,
  `Az`, as for `FixedFixed`), symmetrised as `0.5(K + Kᵀ)`, with the released bending
  rotations condensed out exactly (`_condense_released_dofs!`, the Schur complement;
  McGuire–Gallagher–Ziemian §7.4; Kassimali 5e Table 8.2). `:fixedfree` /
  `:freefixed`: one end's bending rotations released, a propped cantilever in each
  plane: 12EI/((4 + Φ)L³)·[1 L −1; L L² −L; −1 −L 1] on (v_fixed, θ_fixed, v_free), i.e.
  3EI/L³ transverse and 3EI/L at the fixed end divided by 1 + Φ/4 (Φ = 12EI/(G·As·L²),
  0 for Bernoulli–Euler; hand condensation, checked against the cantilever's
  δ = PL³/3EI + PL/(G·As) in the tests); torsion released at that end, so J = 0
  member-wide (G stays: it sets Φ). `:fixedfree_torsion` /
  `:freefixed_torsion`: the same bending, torsion retained (real G, J), so St. Venant
  ±GJ/L at local (4, 4), (4, 10), (10, 4), (10, 10). `:freefree`: both ends,
  torsion released (J = 0): only the axial EA/L survives. `:joist`: both ends,
  torsion retained (real G, J): axial EA/L and St. Venant GJ/L survive.
"""
function _frame_local_K!(ws::_KWorkspace, ::Type{FixedFixed}, L, E, G, A, Iz, Iy, J, Ay, Az)
    return local_stiffness_natural!(ws.K_local, E, G, A, Iy, Iz, J, Ay, Az, L,
                                    ws.aN, ws.DN, ws.temp6x12)
end

function _frame_local_K!(ws::_KWorkspace, ::Type{R}, L, E, G, A, Iz, Iy, J, Ay, Az) where {R<:Release}
    # Torsion is released member-wide except for `_TorsionKept` (see docstring), by
    # J = 0 alone: G also sets the Timoshenko shear parameter.
    Jr = R <: _TorsionKept ? J : zero(J)
    K = ws.K_local
    local_stiffness_natural!(K, E, G, A, Iy, Iz, Jr, Ay, Az, L, ws.aN, ws.DN, ws.temp6x12)
    @inbounds for j in 1:12, i in 1:(j - 1)            # symmetrise: 0.5(K + Kᵀ), in place
        K[i, j] = K[j, i] = 0.5 * (K[i, j] + K[j, i])
    end
    return _condense_released_dofs!(K, _released_dofs(R))
end

"""
    _frame_K_to_global!(K, ws, Rm, element) -> K

The global stiffness `K = Rmᵀ Teᵀ K_local Te Rm` of `element` from the local stiffness
in `ws.K_local` (overwritten) and the 12×12 rotation `Rm`; the eccentricity transform
`Te` (`_offset_Te!`, which refuses axial offsets) applies only when the element is
eccentric. Generic in the number type, like `_frame_local_K!`.
"""
function _frame_K_to_global!(K::AbstractMatrix, ws::_KWorkspace, Rm::AbstractMatrix, element::Element)
    Kl = ws.K_local
    if has_eccentricity(element)
        _offset_Te!(ws.Te, element, "stiffness")
        mul!(ws.temp12x12, Kl, ws.Te)
        mul!(Kl, transpose(ws.Te), ws.temp12x12)
    end
    mul!(ws.temp12x12, Kl, Rm)
    return mul!(K, transpose(Rm), ws.temp12x12)
end

"""Section properties of a frame element in SI, in the order (E, G, A, Iz, Iy, J, Ay, Az),
as a concrete `NTuple{8, Float64}` (the `Section` fields are `Float64` in SI)."""
function _frame_section_props(element::Element)
    s = element.section
    return (s.E, s.G, s.A, s.Iz, s.Iy, s.J, s.Ay, s.Az)
end

"""
    global_K!(element::Element)

Compute and store the element's global stiffness from its processed geometry (`R`,
`length`) and section, allocation-free for fixed-fixed members (thread-local
workspace): `_frame_local_K!` then `_frame_K_to_global!`.
"""
function global_K!(element::Element{R}) where {R}
    ws = _get_k_ws()
    _frame_local_K!(ws, R, element.length, _frame_section_props(element)...)
    return _frame_K_to_global!(element.K, ws, element.R, element)
end

"""
    global_K(element::Element) -> Matrix{Float64}

The global stiffness `global_K!` would store, returned in a new matrix without
changing the element (same kernel, same processed `R` and `length`).
"""
function global_K(element::Element{R}) where {R}
    ws = _get_k_ws()
    _frame_local_K!(ws, R, element.length, _frame_section_props(element)...)
    return _frame_K_to_global!(zeros(12, 12), ws, element.R, element)
end

"""
    local_K(element::Element) -> Matrix{Float64}

The element's local 12×12 stiffness (`_frame_local_K!` at its processed length and
section), in a new matrix.
"""
local_K(element::Element{R}) where {R} =
    _frame_local_K(R, element.length, _frame_section_props(element)...)

"""
    _frame_local_K(release, L, E, G, A, Iz, Iy, J, Ay, Az) -> Matrix

`_frame_local_K!` in a fresh workspace of the promoted input type (plain numbers,
duals or BigFloat), returned as a new matrix.
"""
function _frame_local_K(::Type{R}, L, E, G, A, Iz, Iy, J, Ay, Az) where {R}
    # The eight properties are named, not splatted: Julia does not specialise a
    # pass-through `props...`, which made this a dynamic call (40 allocations).
    T = float(promote_type(typeof(L), typeof(E), typeof(G), typeof(A), typeof(Iz),
                           typeof(Iy), typeof(J), typeof(Ay), typeof(Az)))
    return _frame_local_K!(_KWorkspace(T), R, L, E, G, A, Iz, Iy, J, Ay, Az)
end

"""
    _frame_K_global(element::Element, xs, xe, E, G, A, Iz, Iy, J, Ay, Az) -> Matrix

Global 12×12 stiffness of `element` from its end-node positions `xs`, `xe` (metres,
3-vectors) and section properties (SI), generic in the number type: dual-number
arguments give the derivative of the global stiffness. Only the roll `Ψ`, release
type and eccentricity are taken from `element`. The steps are the production ones:
`_frame_geometry` (what `lcs!`, `R!`, `length!` store), `_fill_R12!`,
`_frame_local_K!`, `_frame_K_to_global!`. Allocates its buffers; a caller evaluating
many elements in one number type passes one `_FrameKBuffers` to `_frame_K_global!`.
"""
function _frame_K_global(element::Element, xs::AbstractVector, xe::AbstractVector,
                         E, G, A, Iz, Iy, J, Ay, Az)
    # Named, not splatted (see `_frame_local_K`).
    T = float(promote_type(eltype(xs), eltype(xe), typeof(E), typeof(G), typeof(A),
                           typeof(Iz), typeof(Iy), typeof(J), typeof(Ay), typeof(Az)))
    return copy(_frame_K_global!(_FrameKBuffers(T), element, xs, xe, E, G, A, Iz, Iy, J, Ay, Az))
end

"""Reusable buffers of `_frame_K_global!` in number type `T`: the kernel workspace, the
global stiffness and the 12×12 rotation (whose off-diagonal 3×3 blocks stay zero, as
`_fill_R12!` writes only the diagonal blocks)."""
struct _FrameKBuffers{T}
    ws::_KWorkspace{T}
    K::Matrix{T}
    Rm::Matrix{T}
end
_FrameKBuffers(::Type{T}) where {T} = _FrameKBuffers{T}(_KWorkspace(T), zeros(T, 12, 12), zeros(T, 12, 12))

"""
    _frame_K_global!(buf::_FrameKBuffers, element, xs, xe, E, G, A, Iz, Iy, J, Ay, Az) -> buf.K

`_frame_K_global` written into `buf.K`, which the next call overwrites. Every buffer is
fully rewritten per call (the production assembly reuses its thread-local workspace the
same way), so results do not depend on the previous element.
"""
function _frame_K_global!(buf::_FrameKBuffers, element::Element{R}, xs::AbstractVector,
                          xe::AbstractVector, E, G, A, Iz, Iy, J, Ay, Az) where {R}
    L, _, Λ = _frame_geometry(xs, xe, element.Ψ)
    _frame_local_K!(buf.ws, R, L, E, G, A, Iz, Iy, J, Ay, Az)
    return _frame_K_to_global!(buf.K, buf.ws, _fill_R12!(buf.Rm, Λ), element)
end
