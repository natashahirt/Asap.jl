#=
Geometric Stiffness for Frame Elements
======================================

Computes the geometric stiffness matrix (Kg) that accounts for the destabilizing
effect of axial loads on transverse stiffness.

Mathematical Background:
- Linear stiffness K captures material behavior
- Geometric stiffness Kg captures the P-Δ effect
- Total tangent stiffness: Kt = K + Kg
- Buckling: solve (K + λ·Kg)φ = 0

For a beam element with axial force P:
- Positive P (tension) increases transverse stiffness
- Negative P (compression) decreases transverse stiffness
- At critical load: det(K + Kg) = 0 → buckling

References:
- McGuire, Gallagher, Ziemian "Matrix Structural Analysis" Ch. 9
- Cook et al. "Concepts and Applications of FEA" Ch. 14
- Przemieniecki "Theory of Matrix Structural Analysis"
=#

using LinearAlgebra: norm
using SparseArrays: sparse, SparseMatrixCSC

# =============================================================================
# Element-Level Geometric Stiffness
# =============================================================================

"""
    local_geometric_stiffness(L, P, Φ) -> Matrix

The 12×12 local geometric stiffness of a fixed-fixed frame member of length `L` (m) under
axial force `P` (N, tension positive), with Timoshenko shear parameters `Φ = (Φy, Φz)`
([`_shear_params`](@ref): Φ = 12EI/(G·As·L²) per bending plane, `(0, 0)` for a
Bernoulli–Euler section). Local DOFs `[u₁, v₁, w₁, θx₁, θy₁, θz₁, u₂, v₂, w₂, θx₂, θy₂, θz₂]`.
Generic in the number type (dual numbers for the sensitivities, register A-14).

Each bending plane is `P ∫₀ᴸ v′ᵀ v′ dx` over the shape functions of the elastic stiffness
(the interdependent Timoshenko shapes of `_shape_sum`, `displacements.jl`; the cubic
Hermite shapes at Φ = 0), with the axial force working on the total slope v′ (user
decision A-95, 15 Dec 2026: the Engesser form; a refined mesh converges to
P_E/(1 + P_E/(G·As))). On (v₁, θ₁, v₂, θ₂), θ = s·v′ (s = +1 for (v, θz), −1 for (w, θy)):

    P/(L(1 + Φ)²) · [ a    sb   −a    sb
                      sb   d    −sb   e
                      −a   −sb   a    −sb
                      sb   e    −sb   d ]

a = 6/5 + 2Φ + Φ², b = L/10, d = L²(2/15 + Φ/6 + Φ²/12), e = −L²(1/30 + Φ/6 + Φ²/12).
At Φ = 0 this is the consistent cubic form (Przemieniecki 1968; Cook et al.). ENGINEERING
JUDGMENT: the Φ terms are the hand integral of the `_shape_sum` shapes, checked in the
tests against Gauss quadrature of that integral; no table in the corpus gives them. There
are no axial or torsion terms.
"""
function local_geometric_stiffness(L::Real, P::Real, Φ::Tuple{Real, Real})
    T = float(promote_type(typeof(L), typeof(P), typeof(Φ[1]), typeof(Φ[2])))
    return _local_Kg_ff!(Matrix{T}(undef, 12, 12), L, P, Φ)
end

"""The fixed-fixed local geometric stiffness written into `Kg` (12×12, any number type),
the kernel of [`local_geometric_stiffness(L, P, Φ)`](@ref)."""
function _local_Kg_ff!(Kg::AbstractMatrix, L::Real, P::Real, Φ::Tuple{Real, Real})
    fill!(Kg, zero(eltype(Kg)))
    # Plane DOFs (v1, θ1, v2, θ2), rotation sign s and Φ: x–y (2, 6, 8, 12), +1, Φy;
    # x–z (3, 5, 9, 11), −1, Φz.
    for (v1, θ1, v2, θ2, s, ϕ) in ((2, 6, 8, 12, 1, Φ[1]), (3, 5, 9, 11, -1, Φ[2]))
        # Written so that Φ = 0 is bitwise the cubic form (P/L)·[6/5, L/10, 2L²/15, −L²/30].
        c = P / L
        den = (1 + ϕ)^2
        a = (6 / 5 + 2ϕ + ϕ^2) / den * c
        b = s * (L / 10 / den) * c
        d = (2 * L^2 / 15 + L^2 * ϕ / 6 + L^2 * ϕ^2 / 12) / den * c
        e = -(L^2 / 30 + L^2 * ϕ / 6 + L^2 * ϕ^2 / 12) / den * c
        Kg[v1, v1] = Kg[v2, v2] = a
        Kg[v1, v2] = Kg[v2, v1] = -a
        Kg[v1, θ1] = Kg[θ1, v1] = Kg[v1, θ2] = Kg[θ2, v1] = b
        Kg[v2, θ1] = Kg[θ1, v2] = Kg[v2, θ2] = Kg[θ2, v2] = -b
        Kg[θ1, θ1] = Kg[θ2, θ2] = d
        Kg[θ1, θ2] = Kg[θ2, θ1] = e
    end
    return Kg
end

"""
    local_geometric_stiffness(R, L, P, Φ) -> Matrix

12×12 local geometric stiffness of a frame member with end release `R`, consistent with
its elastic stiffness for every section and release (register A-50, A-95): the
fixed-fixed form [`local_geometric_stiffness(L, P, Φ)`](@ref) with each released bending
rotation replaced by the member's own end rotation, the one that makes its elastic end
moment zero (`release_end_rotations!`, `_frame_local_K!`):

- one end released: θ_rel = s·c·(v₂ − v₁)/L − d·θ_other, c = 6/(4 + Φ), d = (2 − Φ)/(4 + Φ)
  (3/2 and 1/2 for Bernoulli–Euler);
- both ends released (`FreeFree`, `Joist`): θ₁ = θ₂ = s·(v₂ − v₁)/L; the shape is then the
  straight chord for any Φ, and the form is the chord form `(P/L)[1 −1; −1 1]` on each
  translation pair (Wilson & Habibullah 1987, Eq. 7, `wilson-habibullah-1987-pdelta`,
  PDF p. 6).

That is `Tᵀ K_G T`, `T` the identity with each released rotation's row replaced by its
map. A released rotation gets no geometric stiffness (it is not a member DOF); torsion
releases do not enter (no torsion terms).
"""
local_geometric_stiffness(::Type{R}, L::Real, P::Real, Φ::Tuple{Real, Real}) where {R<:Release} =
    _local_Kg!(Matrix{float(promote_type(typeof(L), typeof(P), typeof(Φ[1]), typeof(Φ[2])))}(undef, 12, 12),
               R, L, P, Φ, nothing)

"""
    _local_Kg!(Kg, R, L, P, Φ, ws) -> Kg

[`local_geometric_stiffness(R, L, P, Φ)`](@ref) written into `Kg`: the one kernel of the
release forms. `ws` holds the one-end-release buffers `Kff`, `T`, `t` (12×12, the type of
`Kg`), or is `nothing` to allocate them (the allocating form and the dual numbers).
"""
_local_Kg!(Kg::AbstractMatrix, ::Type{FixedFixed}, L::Real, P::Real, Φ::Tuple{Real, Real}, ws) =
    _local_Kg_ff!(Kg, L, P, Φ)

# Both ends released: the congruence gives the chord form for any Φ (the shape is the
# straight chord), written out so it is exact.
function _local_Kg!(Kg::AbstractMatrix, ::Type{<:Union{FreeFree, Joist}}, L::Real, P::Real, Φ::Tuple{Real, Real}, ws)
    fill!(Kg, zero(eltype(Kg)))
    c = P / L
    for (i, j) in ((2, 8), (3, 9))   # (v1, v2), (w1, w2)
        Kg[i, i] = c
        Kg[j, j] = c
        Kg[i, j] = -c
        Kg[j, i] = -c
    end
    return Kg
end

# One end released in bending: Tᵀ K_G T with the elastic zero-moment map, symmetrised
# (as `_frame_local_K!` symmetrises the elastic form).
function _local_Kg!(K::AbstractMatrix, ::Type{R}, L::Real, P::Real, Φ::Tuple{Real, Real}, ws) where {R<:Union{_FixedFreeBending, _FreeFixedBending}}
    E = eltype(K)
    Kff = _local_Kg_ff!(ws === nothing ? Matrix{E}(undef, 12, 12) : ws.Kff, L, P, Φ)
    T = ws === nothing ? Matrix{E}(undef, 12, 12) : ws.T
    copyto!(T, I)
    for (v1, θ1, v2, θ2, s, ϕ) in ((2, 6, 8, 12, 1, Φ[1]), (3, 5, 9, 11, -1, Φ[2]))
        θr, θo = R <: _FreeFixedBending ? (θ1, θ2) : (θ2, θ1)   # released, retained
        c, d = 6 / (4 + ϕ), (2 - ϕ) / (4 + ϕ)
        T[θr, θr] = 0
        T[θr, v1] = -s * c / L
        T[θr, v2] = s * c / L
        T[θr, θo] = -d
    end
    t = ws === nothing ? Matrix{E}(undef, 12, 12) : ws.t
    mul!(t, transpose(T), Kff)
    mul!(K, t, T)
    @inbounds for j in 1:12, i in 1:(j - 1)
        K[i, j] = K[j, i] = (K[i, j] + K[j, i]) / 2
    end
    return K
end

"""Scratch of [`_frame_Kg_global!`](@ref): the local form, the one-end-release buffers and
the congruence temporaries (12×12 each). One per loop; the kernel then allocates nothing.
Mutable only so that passing it through the per-element dynamic dispatch (abstract
`frame_elements`) does not box it on every call."""
mutable struct _KgScratch
    const Kl::Matrix{Float64}
    const Kff::Matrix{Float64}
    const T::Matrix{Float64}
    const t::Matrix{Float64}
    const X::Matrix{Float64}
    const Te::Matrix{Float64}
end
_kg_scratch() = _KgScratch(zeros(12, 12), zeros(12, 12), zeros(12, 12), zeros(12, 12),
                           zeros(12, 12), zeros(12, 12))

"""
    _frame_Kg_global!(out, element, P, ws) -> out

The global 12×12 geometric stiffness of a frame element under axial force `P` (N, tension
positive) written into `out`, with the scratch `ws` ([`_kg_scratch`](@ref)), allocating
nothing: the local form ([`_local_Kg!`](@ref), Timoshenko from the section's shear areas)
and the congruence `Rᵀ Kl R`, `Rᵀ Teᵀ Kl Te R` on an eccentric element, in the operations of
[`_member_line_global`](@ref) (Register A-46). The one kernel of `geometric_stiffness`,
`assemble_geometric_stiffness` and the second-order end forces (register A-469, A-708).
"""
function _frame_Kg_global!(out::Matrix{Float64}, element::FrameElement{R}, P::Float64, ws) where {R}
    Kl = _local_Kg!(ws.Kl, R, element.length, P, _shear_params(element), ws)
    if element isa Element && has_eccentricity(element)
        Te = _offset_Te!(ws.Te, element, "geometric stiffness")
        mul!(ws.t, transpose(Te), Kl)
        Kl = mul!(ws.X, ws.t, Te)
    end
    mul!(ws.t, element.R', Kl)
    return mul!(out, ws.t, element.R)
end

"""
    geometric_stiffness(element::Element) -> Matrix{Float64}

Compute the 12×12 global geometric stiffness matrix for a frame element
using its current internal axial force.

# Returns
- `Kg::Matrix{Float64}`: 12×12 geometric stiffness in global coordinates

# Notes
- Uses the axial force from the most recent solve
- Call `solve!(model)` first to get the internal forces
- The element's transformation matrix R is used for coordinate transformation; on an
  eccentric element also its eccentricity transform Te, `Rᵀ Teᵀ Kg_local Te R`
  (`_member_line_global`, Register A-46)
"""
geometric_stiffness(element::FrameElement) =
    geometric_stiffness(element, -element.forces[1])   # forces[1]: −N at node 1, tension positive

"""
    geometric_stiffness(element::Element, P::Float64) -> Matrix{Float64}

Compute the 12×12 global geometric stiffness matrix for a frame element
using a specified axial force.

# Arguments
- `element::Element`: The frame element
- `P::Float64`: Axial force in Newtons (positive = tension)

On an eccentric element the transform is `Rᵀ Teᵀ Kg_local Te R` (`_member_line_global`).
"""
geometric_stiffness(element::FrameElement, P::Float64) =
    _frame_Kg_global!(Matrix{Float64}(undef, 12, 12), element, P, _kg_scratch())

"""
    _frame_Kg_global(element::Element, xs, xe, N, E, G, A, Ix, Iy, J, Ay, Az) -> Matrix

Global 12×12 geometric stiffness of `element` from its end positions `xs`, `xe` (m), axial
force `N` (N, tension positive) and section properties (SI, the order of
[`_frame_section_props`](@ref); E, G, Ix, Iy, Ay, Az set the shear parameters Φ, A-95),
generic in the number type: the steps of `geometric_stiffness(element, N)`
(`_frame_geometry` for L and R, as `lcs!`/`R!`/`length!` store them, `_shear_params` at
that L, then `local_geometric_stiffness` and `_member_line_congruence`). Dual inputs give
dKg/dp (register A-14).
"""
function _frame_Kg_global(element::Element{R}, xs::AbstractVector, xe::AbstractVector, N,
                          E, G, A, Ix, Iy, J, Ay, Az) where {R}
    L, _, Λ = _frame_geometry(xs, xe, element.Ψ)
    Φ = _shear_params(E, G, Ix, Iy, Ay, Az, L)
    Kl = local_geometric_stiffness(R, L, N, Φ)
    # From L, N and Φ, not eltype(Kl): inferable when the release R is not (the K_G form
    # depends on R, A-50), so the buffer is concretely typed.
    T = promote_type(float(promote_type(typeof(L), typeof(N), typeof(Φ[1]))), eltype(Λ))
    return _member_line_congruence(element, Kl, _fill_R12!(zeros(T, 12, 12), Λ), "geometric stiffness")
end

# =============================================================================
# Global Assembly
# =============================================================================

"""
    assemble_geometric_stiffness(model::Model) -> SparseMatrixCSC

Assemble the global geometric stiffness matrix from current internal forces: the frame
elements from their axial forces, then the shell elements from their membrane forces.

# Prerequisites
- Model must be processed (`process!(model)`)
- Static analysis must be run (`solve!(model)`) to compute internal forces

# Returns
- `Kg::SparseMatrixCSC{Float64}`: Global geometric stiffness matrix

# Example
```julia
model = Model(nodes, elements, loads)
solve!(model)  # Get internal forces first
Kg = assemble_geometric_stiffness(model)
```
"""
assemble_geometric_stiffness(model::Model) = _assemble_geometric_stiffness(model, false)

"""
    _assemble_geometric_stiffness(model, end_forces) -> Kg

[`assemble_geometric_stiffness`](@ref); with `end_forces = true` it also adds each frame
element's `R·K_G,e·u_e` to its end forces from the `K_G,e` it assembles
([`_add_geometric_end_force!`](@ref); `_post_process_pdelta!`, register A-469), so the
second-order state costs one `K_G,e` per element (A-708).
"""
function _assemble_geometric_stiffness(model::Model, end_forces::Bool)
    !model.processed && error("Model must be processed. Call process!(model) first.")

    I, J, V = _kg_contributions(144 * length(model.frame_elements) + 324 * length(model.shell_elements))
    buf = Matrix{Float64}(undef, 12, 12)
    ws = _kg_scratch()
    u_e = Vector{Float64}(undef, 12)
    g = Vector{Float64}(undef, 12)
    for element in model.frame_elements
        _frame_Kg_state!(buf, element, ws)     # the only call that dispatches on the release
        gid = element.globalID::Vector{Int64}
        end_forces && _add_geometric_end_force!(element.forces::Vector{Float64},
                                                element.R::Matrix{Float64}, gid, model.u, u_e, g, buf)
        _push_element_Kg!(I, J, V, gid, buf)
    end
    for elem in model.shell_elements
        _push_element_Kg!(I, J, V, elem.globalID, geometric_stiffness(elem, model))
    end
    return _sparse_from_contributions(I, J, V, model.nDOFs)
end

"""`geometric_stiffness(element)` into `buf` with the scratch `ws` (no allocation): the
axial force of the stored state, `−forces[1]`."""
_frame_Kg_state!(buf::Matrix{Float64}, element::FrameElement, ws) =
    _frame_Kg_global!(buf, element, -element.forces[1], ws)

"""Empty coordinate lists `(I, J, V)` for `n` element-matrix entries."""
_kg_contributions(n::Int) = (sizehint!(Int[], n), sizehint!(Int[], n), sizehint!(Float64[], n))

"""Push an element's global geometric stiffness `Kg_elem` at its global DOFs `gid` onto the
coordinate lists, entry by entry in the order the assembly always used (`i` outer, `j` inner)."""
function _push_element_Kg!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64},
                           gid::Vector{Int64}, Kg_elem::Matrix{Float64})
    n = length(gid)
    for i in 1:n, j in 1:n
        push!(I, gid[i]); push!(J, gid[j]); push!(V, Kg_elem[i, j])
    end
    return nothing
end

"""
    _sparse_from_contributions(I, J, V, n) -> SparseMatrixCSC

The `n × n` matrix the entry-by-entry assembly `Kg[I[k], J[k]] += V[k]` into `spzeros`
gives, bitwise and with the same stored pattern, built in one pass (register A-708):
`sparse` combines repeated entries in input order, so each sum is the `+=` sum (a leading
zero adds nothing), and an entry is kept only when one of its contributions is nonzero, as
`+=` stores no zero into an empty entry. An entry whose nonzero contributions cancel stays
stored, as with `+=`.
"""
function _sparse_from_contributions(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, n::Int)
    K = sparse(I, J, V, n, n)
    C = sparse(I, J, Float64[v != 0 for v in V], n, n)    # nonzero contributions; K's pattern
    colptr, rowval, nzval = K.colptr, K.rowval, K.nzval
    k_out = 0
    @inbounds for j in 1:n
        lo, hi = colptr[j], colptr[j + 1] - 1
        colptr[j] = k_out + 1
        for k in lo:hi
            C.nzval[k] == 0 && continue
            k_out += 1
            rowval[k_out] = rowval[k]
            nzval[k_out] = nzval[k]
        end
    end
    colptr[n + 1] = k_out + 1
    resize!(rowval, k_out)
    resize!(nzval, k_out)
    return K
end

# =============================================================================
# Shell Element Geometric Stiffness
# =============================================================================

"""
    local_geometric_stiffness(elem::ShellTri3, σ_membrane::Vector{Float64}) -> Matrix{Float64}

Compute the 18×18 local geometric stiffness matrix for a ShellTri3 element.

# Mathematical Background
The geometric stiffness for a flat shell under membrane forces (Nxx, Nyy, Nxy)
captures the destabilizing effect of in-plane loads on out-of-plane stability.

The geometric potential energy is:
    Πg = (1/2) ∫∫ [Nxx(∂w/∂x)² + Nyy(∂w/∂y)² + 2Nxy(∂w/∂x)(∂w/∂y)] dA

This leads to:
    Kg = Ae · Bg' · σ · Bg

where:
- Bg relates nodal DOFs to ∂w/∂x, ∂w/∂y (using shape function gradients)
- σ = [Nxx Nxy; Nxy Nyy] is the membrane force tensor
- Ae is the element area

# Arguments
- `elem::ShellTri3`: Processed shell element (must have ecoords_e computed)
- `σ_membrane::Vector{Float64}`: [Nxx, Nyy, Nxy] membrane forces [N/m] in the element's
  material frame, as every shell resultant ([`ShellInternalForces`](@ref)); converted to
  element axes here (`_membrane_to_element`)

# Returns
- `Kg::Matrix{Float64}`: 18×18 geometric stiffness in local (element) coordinates

# References
- Cook et al. "Concepts and Applications of FEA" Ch. 14
- Przemieniecki "Theory of Matrix Structural Analysis"
- FEniCSx-Shells nonlinear Naghdi formulation
"""
local_geometric_stiffness(elem::ShellTri3, σ_membrane::Vector{Float64}) =
    _local_Kg(elem, _membrane_to_element(elem, σ_membrane)...)

"""
    _membrane_to_element(elem, N) -> (Nxx, Nyy, Nxy)

Membrane forces `N` = [Nxx, Nyy, Nxy] given in the material frame of `elem`
(`_material_frame`, which throws where it is undefined) in element axes: the inverse of
the N block of `_resultant_rotation`, diag(1, 1, σ)·T(−φ)·N (T(φ)⁻¹ = T(−φ)).
"""
function _membrane_to_element(elem::ShellTri3, N::AbstractVector)
    length(N) == 3 || throw(ArgumentError("membrane forces: give [Nxx, Nyy, Nxy] (N/m); got $(length(N)) values."))
    c, s, σ = _material_frame(elem, _stored_axes(elem)...)
    Nx, Ny, Nxy = N[1], N[2], N[3]
    ex = c^2 * Nx + s^2 * Ny - 2 * c * s * Nxy
    ey = s^2 * Nx + c^2 * Ny + 2 * c * s * Nxy
    exy = c * s * (Nx - Ny) + (c^2 - s^2) * Nxy
    return ex, ey, σ * exy
end

"""The element-axis geometric stiffness (18×18, local) for membrane forces Nxx, Nyy, Nxy in
element axes: the kernel of [`local_geometric_stiffness`](@ref)."""
function _local_Kg(elem::ShellTri3, Nxx, Nyy, Nxy)
    Ae = elem.area
    
    # Compute shape function gradients in local coordinates
    gradN_e = zeros(3, 2)
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, elem.ecoords_e)
    
    # Build Bg matrix: relates nodal w displacements to [∂w/∂x; ∂w/∂y]
    # For CST-type element: w = Σ Ni * wi, so ∂w/∂x = Σ (∂Ni/∂x) * wi
    # Bg is 2×3 (2 gradients, 3 nodes with w DOFs)
    Bg = zeros(2, 3)
    for i in 1:3
        Bg[1, i] = gradN_e[i, 1]  # ∂Ni/∂x
        Bg[2, i] = gradN_e[i, 2]  # ∂Ni/∂y
    end
    
    # Membrane stress tensor (2×2)
    σ_mat = [Nxx Nxy; Nxy Nyy]
    
    # Geometric stiffness for w DOFs: Kg_ww = Ae · Bg' · σ · Bg (3×3)
    Kg_ww = Ae * (Bg' * σ_mat * Bg)
    
    # Expand to full 18×18 element matrix
    # DOF ordering per node: [u, v, w, θx, θy, θz]
    # Node 1: DOFs 1-6, Node 2: DOFs 7-12, Node 3: DOFs 13-18
    # w DOFs are at indices 3, 9, 15
    Kg = zeros(18, 18)
    w_dofs = [3, 9, 15]
    
    for i in 1:3
        for j in 1:3
            Kg[w_dofs[i], w_dofs[j]] = Kg_ww[i, j]
        end
    end
    
    return Kg
end

"""
    geometric_stiffness(elem::ShellTri3, model::Model) -> Matrix{Float64}

Compute the 18×18 global geometric stiffness matrix for a shell element
using its current membrane forces from a solved model.

# Arguments
- `elem::ShellTri3`: The shell element
- `model::Model`: Solved model with displacement vector

# Returns
- `Kg_global::Matrix{Float64}`: 18×18 geometric stiffness in global coordinates
"""
function geometric_stiffness(elem::ShellTri3, model::Model)
    # Membrane forces of the solved model in element axes: the element-axis kernel elem.Br,
    # so no material frame is needed (a wall without keywords buckles too).
    r = elem.Br * _shell_dofs!(zeros(18), elem, model.u)
    Kg_local = _local_Kg(elem, r[1], r[2], r[3])
    
    # Transform to global coordinates: Kg_global = R' · Kg_local · R
    Kg_global = elem.R' * Kg_local * elem.R
    
    return Kg_global
end

"""
    geometric_stiffness(elem::ShellTri3, σ_membrane::Vector{Float64}) -> Matrix{Float64}

Compute geometric stiffness with specified membrane forces.

# Arguments
- `elem::ShellTri3`: Processed shell element
- `σ_membrane::Vector{Float64}`: [Nxx, Nyy, Nxy] membrane forces [N/m] in the element's
  material frame (`material_axis`, `reference_normal`; see [`ShellTri3`](@ref))
"""
function geometric_stiffness(elem::ShellTri3, σ_membrane::Vector{Float64})
    Kg_local = local_geometric_stiffness(elem, σ_membrane)
    return elem.R' * Kg_local * elem.R
end

# =============================================================================
# Assembly for Shell Models
# =============================================================================

"""
    assemble_geometric_stiffness(model::Model, σ_uniform::Vector{Float64}) -> SparseMatrixCSC

Assemble global geometric stiffness matrix with specified uniform membrane forces.

This is useful for buckling analysis when you want to prescribe a known stress state
(e.g., for validation against analytical solutions) rather than computing it from
a static solve.

# Arguments
- `model::Model`: Processed shell-only model (a frame element throws: the prescribed
  membrane forces give it no geometric stiffness)
- `σ_uniform::Vector{Float64}`: [Nxx, Nyy, Nxy] uniform membrane forces [N/m], in each
  element's material frame (the same state on every element of a plane with the same
  `material_axis` and `reference_normal`, whatever the node order)

# Example
```julia
# Uniform uniaxial compression of 1000 N/m
Kg = assemble_geometric_stiffness(model, [-1000.0, 0.0, 0.0])
```
"""
function assemble_geometric_stiffness(model::Model, σ_uniform::Vector{Float64})
    !model.processed && error("Model must be processed. Call process!(model) first.")
    isempty(model.frame_elements) || throw(ArgumentError(
        "assemble_geometric_stiffness(model, σ_uniform): the model has " *
        "$(length(model.frame_elements)) frame elements; a prescribed membrane state " *
        "applies to shell-only models."))

    I, J, V = _kg_contributions(324 * length(model.shell_elements))
    for elem in model.shell_elements
        _push_element_Kg!(I, J, V, elem.globalID, geometric_stiffness(elem, σ_uniform))
    end
    return _sparse_from_contributions(I, J, V, model.nDOFs)
end
