#=
Geometric Stiffness
===================

Frame elements: the exact stiffness change with axial force, ΔK_e(N) = K_e(N) − K_e(0), of
the exact beam-column element (proposal 0062, `stability_functions.jl`): every consumer of
the geometric stiffness (P-Δ factor, reactions, A-469 end forces, recovery) takes ΔK in
place of the cubic K_G it had (A-95), with no change of form. The axial force of a member is
the most compressive of its two end values (0062 Q2, user decision 17 Dec 2026). Buckling's
starting pencil uses the first-order term N·∂ΔK/∂N|₀, which is the cubic K_G (0062 §2.3).

Shell elements: the linear membrane K_G (σ form), unchanged.

References:
- Proposal 0062 (Appendix A, ENGINEERING JUDGMENT), Wittrick & Williams (1971)
- Cook et al. "Concepts and Applications of FEA" Ch. 14 (shell K_G)
=#

using LinearAlgebra: norm, lmul!
using SparseArrays: dropzeros!, sparse, SparseMatrixCSC

# =============================================================================
# Element-Level Geometric Stiffness
# =============================================================================

"""
    local_geometric_stiffness(R, L, N, EI, Φ) -> Matrix

The 12×12 local exact stiffness change with axial force, `ΔK(N) = K(N) − K(0)`, of a frame
member with end release `R` (`FixedFixed`, …), length `L` (m) and axial force `N` (N, tension
positive), with `EI = (E·Iz, E·Iy)` (N·m²) and Timoshenko parameters `Φ = (Φy, Φz)`
([`_shear_params`](@ref); `(0, 0)` for Bernoulli–Euler). Local DOFs
`[u₁, v₁, w₁, θx₁, θy₁, θz₁, u₂, v₂, w₂, θx₂, θy₂, θz₂]`. Exact for any N below the member's
clamped buckling loads (proposal 0062 §2.2–§2.5, [`_local_ΔK!`](@ref); ENGINEERING
JUDGMENT, 0062 Appendix A); its first-order term in N is the cubic consistent K_G (A-95).
Generic in the number type. Throws `AsapAnalysisError(:indefinite)` when −N ≥ G·A_s.
"""
function local_geometric_stiffness(::Type{R}, L::Real, N::Real, EI::Tuple{Real, Real},
                                   Φ::Tuple{Real, Real}) where {R<:Release}
    T = float(promote_type(typeof(L), typeof(N), typeof.(EI)..., typeof.(Φ)...))
    return _local_ΔK!(Matrix{T}(undef, 12, 12), R, L, N, EI, Φ, "(local_geometric_stiffness)")
end

"""Scratch of [`_frame_Kg_global!`](@ref): the local form, the congruence temporaries and the
eccentricity transform (12×12 each). One per loop; the kernel then allocates nothing.
Mutable only so that passing it through the per-element dynamic dispatch (abstract
`frame_elements`) does not box it on every call."""
mutable struct _KgScratch
    const Kl::Matrix{Float64}
    const t::Matrix{Float64}
    const X::Matrix{Float64}
    const Te::Matrix{Float64}
end
_kg_scratch() = _KgScratch(zeros(12, 12), zeros(12, 12), zeros(12, 12), zeros(12, 12))

"""The bending stiffnesses `(E·Iz, E·Iy)` of a frame element (N·m²), plane order of `_local_ΔK!`."""
_frame_EI(el::Element) = (s = el.section; (s.E * s.Iz, s.E * s.Iy))

"""How a frame element is named in an analysis error."""
_kg_who(el::FrameElement) = (id = el.id, elementID = el.elementID)

"""
    _element_axial_force(forces) -> N

The axial force (N, tension positive) a frame element's geometric stiffness reads from its
local end forces `forces` (end 1: `forces[1] = −N₁`; end 2: `forces[7] = N₂`): the most
compressive end value, `min(N₁, N₂)` (0062 Q2, user decision 17 Dec 2026). Exact when no
axial member load acts (N₁ = N₂); with one (a column's self-weight), conservative for the
buckling factor (the stiffness is monotone in N, 0062 Appendix A.7) and independent of the
node order.
"""
_element_axial_force(forces::AbstractVector) = min(-forces[1], forces[7])

"""
    _frame_Kg_global!(out, element, N, ws; deriv = false) -> out

The global 12×12 exact stiffness change `ΔK_e(N)` of a frame element under axial force `N`
(N, tension positive), or with `deriv = true` its derivative `∂ΔK_e/∂N`, written into `out`
with the scratch `ws` ([`_kg_scratch`](@ref)), allocating nothing: the local form
([`_local_ΔK!`](@ref), Timoshenko from the section's shear areas) and the congruence
`Rᵀ Kl R`, `Rᵀ Teᵀ Kl Te R` on an eccentric element, in the operations of
[`_member_line_global`](@ref) (Register A-46). The one kernel of `geometric_stiffness`,
`assemble_geometric_stiffness`, the second-order end forces and the P-Δ Jacobian
(register A-469, A-708).
"""
function _frame_Kg_global!(out::Matrix{Float64}, element::FrameElement{R}, N::Float64, ws;
                           deriv::Bool = false,
                           border::NTuple{2, NTuple{2, Bool}} = ((false, false), (false, false))) where {R}
    return _frame_Kg_global!(out, element, R, N, ws; deriv, border)
end

# The same at the release `Q` in place of the element's own (`:freefree`: the chord form,
# [`chord_geometric_stiffness`](@ref), 0096 D475).
function _frame_Kg_global!(out::Matrix{Float64}, element::FrameElement, ::Type{Q}, N::Float64, ws;
                           deriv::Bool = false,
                           border::NTuple{2, NTuple{2, Bool}} = ((false, false), (false, false))) where {Q<:Release}
    Kl = _local_ΔK!(ws.Kl, Q, element.length, N, _frame_EI(element), _shear_params(element),
                    _kg_who(element); deriv = deriv, border = border)
    if has_eccentricity(element)
        Te = _offset_Te!(ws.Te, element, "geometric stiffness")
        mul!(ws.t, transpose(Te), Kl)
        Kl = mul!(ws.X, ws.t, Te)
    end
    mul!(ws.t, element.R', Kl)
    return mul!(out, ws.t, element.R)
end

"""
    geometric_stiffness(element::Element) -> Matrix{Float64}

The 12×12 global exact stiffness change with axial force, `ΔK_e(N) = K_e(N) − K_e(0)`
(proposal 0062), of a frame element at the axial force of its stored end forces (the most
compressive end, [`_element_axial_force`](@ref)); `solve!` or `solve_pdelta!` first. On an
eccentric element `Rᵀ Teᵀ ΔK_local Te R` (`_member_line_global`, Register A-46).
"""
geometric_stiffness(element::FrameElement) =
    geometric_stiffness(element, _element_axial_force(element.forces))

"""
    geometric_stiffness(element::Element, N::Float64) -> Matrix{Float64}

The 12×12 global exact stiffness change with axial force `ΔK_e(N)` of a frame element at
the axial force `N` (N, tension positive): [`local_geometric_stiffness`](@ref) of its release,
section and length, in global axes (`Rᵀ Teᵀ ΔK_local Te R` on an eccentric element).
"""
geometric_stiffness(element::FrameElement, N::Float64) =
    _frame_Kg_global!(Matrix{Float64}(undef, 12, 12), element, N, _kg_scratch())

"""
    _frame_Kg_global(element::Element, xs, xe, N, E, G, A, Iz, Iy, J, Ay, Az; deriv = false) -> Matrix

Global 12×12 `ΔK_e(N)` (with `deriv`, `∂ΔK_e/∂N`) of `element` from its end positions `xs`,
`xe` (m), axial force `N` (N, tension positive) and section properties (SI, the order of
[`_frame_section_props`](@ref)), generic in the number type: the steps of
`geometric_stiffness(element, N)` (`_frame_geometry` for L and R, as `lcs!`/`R!`/`length!`
store them, `_shear_params` at that L, then [`_local_ΔK!`](@ref) and
`_member_line_congruence`). Dual inputs give the partials (register A-14).
"""
function _frame_Kg_global(element::Element{R}, xs::AbstractVector, xe::AbstractVector, N,
                          E, G, A, Iz, Iy, J, Ay, Az; deriv::Bool = false,
                          border::NTuple{2, NTuple{2, Bool}} = ((false, false), (false, false))) where {R}
    L, _, Λ = _frame_geometry(xs, xe, element.Ψ)
    Φ = _shear_params(E, G, Iz, Iy, Ay, Az, L)
    EI = (E * Iz, E * Iy)
    T = promote_type(float(promote_type(typeof(L), typeof(N), typeof(Φ[1]), typeof(EI[1]))), eltype(Λ))
    Kl = _local_ΔK!(zeros(T, 12, 12), R, L, N, EI, Φ, _kg_who(element); deriv = deriv, border = border)
    return _member_line_congruence(element, Kl, _fill_R12!(zeros(T, 12, 12), Λ), "geometric stiffness")
end

# =============================================================================
# Global Assembly
# =============================================================================

"""
    assemble_geometric_stiffness(model::Model; state = nothing) -> SparseMatrixCSC

Assemble the global geometric stiffness from the current internal forces: each frame
element's exact stiffness change `ΔK_e(N)` at its axial force ([`geometric_stiffness`](@ref),
proposal 0062), then the shell elements' K_G from their membrane forces. Throws
`AsapAnalysisError(:indefinite)` naming the element when a frame member is past one of its
own buckling loads with its ends held (J₀ > 0, [`_member_J0`](@ref); `S + ΔK` may still
factor there, 0062 §3) or −N ≥ G·A_s.

It reads the solved state a public solve wrote, as that solve's outputs (`model.u` and the
element forces; 0067 U-a): `solve_buckling!` or `critical_load_factor` (the first-order
state) or `solve_pdelta!` (the second-order state). It refuses by name, never reading
zeros or a stale `u`: a model never solved, a model edited since its solve (any
`update!`, `process!` or `add_springs!`), and a `state` other than the one the model
holds. `state`:
- `:first_order`: a linear solve's state, `c = S u − (P − Pf)` (the link term as `solve_buckling!`'s);
- `:pdelta`: a `solve_pdelta!` state, `c = (S + K_G)u − (P − Pf − dPf)`, dPf the member
  loads' fixed-end-force shift at N(u) (as `solve_pdelta!` builds its next iterate);
- `nothing` (the default): the state the model holds, on a model without rigid links.
A model with rigid links also gets the links' own term at their link forces ([`_link_kg`](@ref),
proposal 0061 Q2, register A-765), and those depend on which state `model.u` is, so `state`
is required then (an `ArgumentError` without it; user decision 21 Dec 2026).

# Prerequisites
- Model must be processed (`process!(model)`)
- The model must hold the state of a public solve on its current edits, as above

# Returns
- `Kg::SparseMatrixCSC{Float64}`: Global geometric stiffness matrix

# Example
```julia
solve_buckling!(model)                                # writes the first-order state
Kg = assemble_geometric_stiffness(model; state = :first_order)
```
"""
function assemble_geometric_stiffness(model::Model; state::Union{Nothing, Symbol} = nothing)
    (state === nothing || state === :first_order || state === :pdelta) || throw(ArgumentError(
        "assemble_geometric_stiffness: state = :$state; it must be :first_order or :pdelta."))
    Kg = _assemble_geometric_stiffness(model, false)   # refuses a model never solved or edited since
    held = model._reactions_from === :linear ? :first_order : model._reactions_from
    (state === nothing || state === held) || throw(ArgumentError(
        "assemble_geometric_stiffness: state = :$state, but the model holds " *
        (held === :pdelta ? "a solve_pdelta! state (:pdelta)" : held === :first_order ?
         "a linear solve's state (:first_order)" :
         "a state whose reactions were not written (`post_process!` with `targets = :elements`), which cannot be told from a P-Δ state") *
        "; K_G would be read from another state's forces (0067 U-a, register A-765)."))
    model._T === nothing && return Kg
    state === nothing && throw(ArgumentError(
        "assemble_geometric_stiffness: the model has rigid links, whose own geometric stiffness " *
        "depends on the state's link forces; pass `state = :first_order` (a linear solve) or " *
        "`state = :pdelta` (a solve_pdelta! state) (proposal 0061 Q2, register A-765)."))
    state === :pdelta && return _with_link_kg(model, Kg, _pdelta_load_shift!(model, false))
    return Kg + _first_order_link_kg(model)::SparseMatrixCSC{Float64, Int}
end

"""
    chord_geometric_stiffness(model::Model, elements, N) -> SparseMatrixCSC{Float64, Int}

The chord geometric stiffness of the frame `elements` of `model` at the axial forces `N`
(N, tension positive, one per element), reduced through the model's rigid links: the
storey P-Δ matrix of proposal 0096 D475 (Wilson & Habibullah 1987). Each element's term is
its exact stiffness change at the `:freefree` release whatever its own release, which is
the chord form `(N/L)[1 −1; −1 1]` on its end translations normal to its axis
([`local_geometric_stiffness`](@ref) of `FreeFree`, in global axes as
[`geometric_stiffness`](@ref)); with links it is `Gᵀ K_chord G` on the model's link
reduction G (proposal 0061 §3.2). Rows of supported DOFs are kept: they are the columns'
second-order base shears, so the reactions `(S + K_G) u − p` are in equilibrium.

It is an `nDOFs × nDOFs` matrix for [`solve`](@ref)'s `geometric_stiffness`, linear in `N`.
When every element end is a support or a slave tied in u_x and u_y (as
[`diaphragm_links`](@ref) ties a floor), its entries on free DOFs lie on the masters', as
[`solve_condensed`](@ref) requires (it throws on any other free entry).

Processes an unprocessed model, as [`build_condensation`](@ref). Throws `ArgumentError`
naming the element when one is not a frame element of `model`, or `N` is not finite;
`DimensionMismatch` when the lengths differ; `AsapAnalysisError(:indefinite)` when
−N ≥ G·A_s.
"""
function chord_geometric_stiffness(model::Model, elements::AbstractVector{<:FrameElement},
                                   N::AbstractVector{<:Real})
    K = _chord_stiffness(model, elements, N, "chord_geometric_stiffness")
    T = model._T
    T === nothing || (K = transpose(T.G) * K * T.G)
    return dropzeros!(K)
end

"""
    unreduced_chord_geometric_stiffness(model::Model, elements, N) -> SparseMatrixCSC{Float64, Int}

The chord geometric stiffness `K_chord` of the frame `elements` of `model` at the axial
forces `N` (N, tension positive, one per element) before the link reduction: the matrix
[`chord_geometric_stiffness`](@ref) builds and then reduces, which is
`Gᵀ K_chord G` on the model's link reduction G (`K_chord` itself without links). Each
element's term is its exact stiffness change at the `:freefree` release whatever its own
release, `(N/L)[1 −1; −1 1]` on its end translations normal to its axis, in global axes
(proposal 0096 §3.3, AR1). An `nDOFs × nDOFs` matrix, linear in `N`; its rows at a tied
slave's DOFs are the columns' chord forces at that node, `(K_chord u)_n`, which the
reduced matrix moves onto the masters.

The same arguments, processing and refusals as `chord_geometric_stiffness`: processes an
unprocessed model; throws `ArgumentError` naming the element when one is not a frame
element of `model` or `N` is not finite; `DimensionMismatch` when the lengths differ;
`AsapAnalysisError(:indefinite)` when −N ≥ G·A_s.
"""
unreduced_chord_geometric_stiffness(model::Model, elements::AbstractVector{<:FrameElement},
                                    N::AbstractVector{<:Real}) =
    dropzeros!(_chord_stiffness(model, elements, N, "unreduced_chord_geometric_stiffness"))

"""The unreduced chord stiffness of [`unreduced_chord_geometric_stiffness`](@ref) with its
zeros stored, the one builder of it and of [`chord_geometric_stiffness`](@ref); `who`
names the caller in the refusals."""
function _chord_stiffness(model::Model, elements::AbstractVector{<:FrameElement},
                          N::AbstractVector{<:Real}, who::String)
    length(elements) == length(N) || throw(DimensionMismatch(
        "$who: $(length(elements)) elements and $(length(N)) axial forces."))
    model._processed || process!(model)
    _check_synced(model._log, _VALUES, who)   # globalID and G current
    frames = model.frame_elements
    n = model.nDOFs
    I = Int[]; J = Int[]; V = Float64[]
    Ke = Matrix{Float64}(undef, 12, 12)
    ws = _kg_scratch()
    for (e, Ne) in zip(elements, N)
        k = e.elementID
        (1 <= k <= length(frames) && frames[k] === e) || throw(ArgumentError(
            "$who: element :$(e.id) is not a frame element of this model."))
        isfinite(Ne) || throw(ArgumentError(
            "$who: element :$(e.id) has axial force $Ne."))
        _frame_Kg_global!(Ke, e, FreeFree, Float64(Ne), ws)
        g = e.globalID
        for b in 1:12, a in 1:12
            push!(I, g[a]); push!(J, g[b]); push!(V, Ke[a, b])
        end
    end
    return sparse(I, J, V, n, n)
end

"""
    _assemble_geometric_stiffness(model, end_forces; first_order = false) -> Kg

[`assemble_geometric_stiffness`](@ref); with `end_forces = true` it also adds each frame
element's `R·ΔK_e·u_e` to its end forces from the `ΔK_e` it assembles
([`_add_geometric_end_force!`](@ref); `_post_process_pdelta!`, register A-469), so the
second-order state costs one `ΔK_e` per element (A-708). With `first_order = true` the frame
part is the first-order term `N·∂ΔK_e/∂N|₀` instead (the cubic K_G of A-95, 0062 §2.3; the
buckling pencil), with no J₀ check.
"""
function _assemble_geometric_stiffness(model::Model, end_forces::Bool; first_order::Bool = false)
    _check_solved(model, "assemble_geometric_stiffness")   # reads element.forces (0060 §2.7a)
    model._processed || throw(ArgumentError("Model must be processed. Call process!(model) first."))

    I, J, V = _kg_contributions(144 * length(model.frame_elements) + 324 * length(model.shell_elements))
    buf = Matrix{Float64}(undef, 12, 12)
    ws = _kg_scratch()
    u_e = Vector{Float64}(undef, 12)
    g = Vector{Float64}(undef, 12)
    for element in model.frame_elements
        _frame_Kg_state!(buf, element, ws, first_order)   # the only call that dispatches on the release
        gid = element.globalID::Vector{Int64}
        end_forces && _add_geometric_end_force!(element.forces::Vector{Float64},
                                                element.R::Matrix{Float64}, gid, model.u, u_e, g, buf)
        _push_element_Kg!(I, J, V, gid, buf)
    end
    _push_shells_Kg!(I, J, V, model.shell_elements, model)
    return sparse(I, J, V, model.nDOFs, model.nDOFs)
end

"""`geometric_stiffness(element)` into `buf` with the scratch `ws` (no allocation), at the
axial force of the stored state ([`_element_axial_force`](@ref)), after the member's own
buckling count ([`_check_element_J0`](@ref)); with `first_order`, `N·∂ΔK_e/∂N|₀`."""
function _frame_Kg_state!(buf::Matrix{Float64}, element::FrameElement{R}, ws, first_order::Bool) where {R}
    N = _element_axial_force(element.forces)
    first_order && return lmul!(N, _frame_Kg_global!(buf, element, 0.0, ws; deriv = true))
    _check_element_J0(element, N)
    return _frame_Kg_global!(buf, element, N, ws)
end

"""Throw `AsapAnalysisError(:indefinite)` naming the frame element when it is past one of its
own buckling loads with its ends held at the axial force `N` (J₀ > 0, [`_member_J0`](@ref)).
"""
function _check_element_J0(element::Element, N::Float64)
    _engesser_ratio_ok(element, N)
    J0 = _element_J0(element, N)
    J0 == 0 || _throw_member_J0(_kg_who(element), N, J0)
    return nothing
end

"""The Engesser range of both planes, checked before the count (it reads z)."""
function _engesser_ratio_ok(element::Element, N::Float64)
    EI, Φ = _frame_EI(element), _shear_params(element)
    for p in 1:2
        _engesser_ratio(EI[p], element.length, Φ[p], N) > 0 ||
            _throw_engesser_range(_kg_who(element), N, EI[p], element.length, Φ[p])
    end
    return nothing
end

@noinline _throw_member_J0(who, N, J0) = throw(AsapAnalysisError(:indefinite,
    "frame element $who: at the axial force N = $N N the member is past $J0 of its own " *
    "buckling load(s) with its end DOFs held (Wittrick–Williams count J₀ = $J0, proposal " *
    "0062 §3, §4.2): the state is past buckling, although S + ΔK may still factor.", (;)))

"""Empty coordinate lists `(I, J, V)` for `n` element-matrix entries."""
_kg_contributions(n::Int) = (sizehint!(Int[], n), sizehint!(Int[], n), sizehint!(Float64[], n))

"""Each shell's `geometric_stiffness(elem, state)` (`state`: the solved model, or a prescribed
membrane state σ) pushed into the triplets."""
function _push_shells_Kg!(I, J, V, shells, state)
    for elem in shells
        _push_element_Kg!(I, J, V, elem.globalID, geometric_stiffness(elem, state))
    end
    return nothing
end

"""
    _push_element_Kg!(I, J, V, gid, Kg_elem)

Push the nonzero entries of an element's global geometric stiffness `Kg_elem` at its global
DOFs `gid` onto the coordinate lists, in the order the assembly always used (`i` outer, `j`
inner). `sparse(I, J, V, n, n)` then gives, bitwise and with the same stored pattern, the
entry-by-entry assembly `Kg[gid[i], gid[j]] += Kg_elem[i, j]` into `spzeros` (register
A-708, A-709): `sparse` combines repeated entries in input order, so each sum is the `+=`
sum, and a skipped ±0 adds nothing to it (from `+0.0`, a sum is never `-0.0`); an entry is
stored only when one of its contributions is nonzero, as `+=` stores no zero into an empty
entry, and an entry whose nonzero contributions cancel stays stored, as with `+=`.
"""
function _push_element_Kg!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64},
                           gid::Vector{Int64}, Kg_elem::Matrix{Float64})
    n = length(gid)
    for i in 1:n, j in 1:n
        v = Kg_elem[i, j]
        v == 0 && continue
        push!(I, gid[i]); push!(J, gid[j]); push!(V, v)
    end
    return nothing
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
    gradN_e, _ = _compute_gradN_Ae!(gradN_e, elem._ecoords_e)
    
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
    _check_solved(model, "geometric_stiffness")   # reads model.u (0060 §2.7a)
    # Membrane forces of the solved model in element axes: the element-axis kernel elem._Br,
    # so no material frame is needed (a wall without keywords buckles too).
    r = elem._Br * _shell_dofs!(zeros(18), elem, model.u)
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
    model._processed || throw(ArgumentError("Model must be processed. Call process!(model) first."))
    _check_synced(model._log, _VALUES, "assemble_geometric_stiffness")   # 0060 §2.7
    isempty(model.frame_elements) || throw(ArgumentError(
        "assemble_geometric_stiffness(model, σ_uniform): the model has " *
        "$(length(model.frame_elements)) frame elements; a prescribed membrane state " *
        "applies to shell-only models."))

    I, J, V = _kg_contributions(324 * length(model.shell_elements))
    _push_shells_Kg!(I, J, V, model.shell_elements, σ_uniform)
    return sparse(I, J, V, model.nDOFs, model.nDOFs)
end
