# =============================================================================
# Drift participation — virtual-work (unit-load) sensitivity
# =============================================================================
#
# For a solved model, a lateral displacement functional δ = vᵀu_r (the drift at
# a DOF, an inter-story drift, or any linear combination of DOFs selected by the
# virtual-load vector `v`) decomposes into per-element contributions by the
# unit-load theorem. Apply the virtual load `v`; on the stiffness factor the caller
# holds (`v` is just one more right-hand side — no refactorization), the
# virtual displacement field u_v gives each frame element's participation
#
#     c_e = u_{v,e}ᵀ K_e u_{r,e}           (K_e the element's GCS stiffness)
#
# and, by reciprocity (Maxwell–Betti),
#
#     Σ_e c_e = u_vᵀ S u_r = vᵀ u_r = δ.
#
# This is exact and free of any moment sign convention: it reuses only the
# assembled element stiffness `element.K`. `c_e` is the element's share of the
# drift functional and is the drift-participation coefficient the
# optimality-criteria resizer consumes (δ = Σ c_e, and ∂δ/∂(stiffness)_e =
# −c_e / stiffness_e, so material goes where participation-per-unit-weight is
# highest).
#
# For a frame-only model `Σ c_e == δ` to rounding (`nonframe ≈ 0`), a built-in
# correctness check. For a model whose core/walls are shells (a dual system),
# `nonframe = δ − Σ c_e` is the non-frame (core) share of the drift — a
# meaningful quantity, not an error, and exactly the "core background" the dual
# drift governor sizes the frame against (δ_eff = δ_allow − nonframe).
#
# Virtual loads supported:
#   * a single free DOF            → absolute displacement at that DOF;
#   * a differential DOF pair      → inter-story drift u[i] − u[i−1] (the
#                                    governing ASCE 7-22 §12.8.6 limit);
#   * an arbitrary vector `v`      → any linear displacement functional;
#   * a matrix `V` (columns = v_k) → several functionals from ONE multi-RHS
#                                    back-substitution (per-story multi-λ sizing).
#
# Rigid-link (rigid-diaphragm) models are solved in the reduced master/slave
# space: on a factor that ties slaves (`factor_stiffness(model; links)`), the virtual
# load is mapped through Gᵀ, solved on the reduced factor, and the virtual field
# recovered through G — the same condensation `solve!(model, links)` uses — so the
# diaphragm-master story DOFs participate correctly.
#
# The core methods here take the factor (and the real displacement `u`) explicitly
# (docs/solve_plan.md §5.1, A-8 piece 1c). The keyword forms `(model, …; links)`, which
# use the writer's factor slot and `model.u`, are legacy adapters in legacy_writer.jl
# (register L-3).
#
# References: Maxwell–Mohr unit-load theorem; Baker (1990), energy-based design
# of lateral systems; Chan, Grierson & Sherbourne (1995), optimality criteria
# for drift-controlled tall steel buildings.

"""
    DriftParticipation

Result of [`drift_participation`](@ref) for one virtual load:

- `δ`        — the drift functional value `vᵀ u_r` (real displacement).
- `element_ids` — frame-element IDs, aligned with `c`.
- `c`        — per-element drift-participation coefficients (`Σ c ≈ δ` for a
               frame-only model).
- `nonframe` — `δ − Σ c`: ~0 for a frame-only model (a correctness check), or
               the non-frame (shell/core, spring, rigid-link) share of the
               drift for a mixed model.
"""
struct DriftParticipation
    δ::Float64
    element_ids::Vector{Int64}
    c::Vector{Float64}
    nonframe::Float64
end

"""
    BatchedDriftParticipation

Result of [`drift_participation`](@ref) for several virtual loads (a matrix `V`
whose columns are the virtual-load vectors `v_k`), from one multi-RHS solve:

- `δ`        — drift functional value for each column, `δ[k] = v_kᵀ u_r`.
- `element_ids` — frame-element IDs, aligned with the rows of `c`.
- `c`        — `c[e, k]`, element `e`'s participation in functional `k`.
- `nonframe` — `nonframe[k] = δ[k] − Σ_e c[e, k]`, the non-frame share of each.
"""
struct BatchedDriftParticipation
    δ::Vector{Float64}
    element_ids::Vector{Int64}
    c::Matrix{Float64}
    nonframe::Vector{Float64}
end

# Frame elements that carry a 12-DOF `globalID` and GCS `K`.
_participation_elements(model::FrameModel) = model.elements
_participation_elements(model::TrussModel) = model.elements
_participation_elements(model::Model)      = model.frame_elements

"""
    _virtual_fields(f, V) -> Matrix

Displacement fields (full `nDOFs × k`, m or rad per unit load) for the load columns of
`V` (full `nDOFs × k`) on the factor `f`, by one multi-RHS back-substitution: the columns
restricted to the solve DOFs, `V[f.dofs, :]`, or reduced through the rigid-link map,
`(Gᵀ V)[f.dofs, :]`, when `f` ties slaves; then padded and mapped back through `G`
([`full_displacements`](@ref); Bathe §4.4).
"""
function _virtual_fields(f::StiffnessFactor, V::Matrix{Float64})
    G = f.G
    F = G === nothing ? V[f.dofs, :] : Matrix((transpose(G) * V)[f.dofs, :])
    return full_displacements(f, solve(f, F))
end

"""
    _participation(model, f, u, V, δ) -> (ids, c, nonframe)

Per-element participation `c[e, k] = u_{v,e}(k)ᵀ K_e u_{e}` for every virtual field
(column `k`, solved on `f`) and the non-frame remainder `δ[k] − Σ_e c[e, k]`.
"""
function _participation(model::AbstractModel, f::StiffnessFactor, u::AbstractVector,
                        V::Matrix{Float64}, δ::AbstractVector)
    uv = _virtual_fields(f, V)
    els = _participation_elements(model)
    nk = size(V, 2)
    ids = Vector{Int64}(undef, length(els))
    c = Matrix{Float64}(undef, length(els), nk)
    _participation!(c, ids, els, u, uv)
    nonframe = [δ[k] - sum(view(c, :, k)) for k in 1:nk]
    return ids, c, nonframe
end

# Function barrier over the model's abstractly typed frame-element vector (one dynamic
# call per participation, not one per element).
function _participation!(c::Matrix{Float64}, ids::Vector{Int64}, els::Vector{E},
                         u::AbstractVector, uv::Matrix{Float64}) where {E}
    nk = size(c, 2)
    @inbounds for (i, el) in enumerate(els)
        g = el.globalID
        Kur = el.K * view(u, g)               # real element end forces, once
        for k in 1:nk
            c[i, k] = dot(view(uv, g, k), Kur)
        end
        ids[i] = el.elementID
    end
    return nothing
end

function _check_participation_sizes(model::AbstractModel, u::AbstractVector, n::Int,
                                    who::String)
    n == model.nDOFs || throw(DimensionMismatch(
        "$who: the virtual load has $n rows; the model has nDOFs = $(model.nDOFs)."))
    length(u) == model.nDOFs || throw(DimensionMismatch(
        "$who: u has length $(length(u)); the model has nDOFs = $(model.nDOFs)."))
    return nothing
end

"""
    drift_participation(model, f::StiffnessFactor, u::AbstractVector, v::AbstractVector)
        -> DriftParticipation

Decompose the displacement functional `δ = vᵀ u` into per-element participation
`c_e = u_vᵀ K_e u_e` by the unit-load theorem: the virtual load `v` (an `nDOFs`-vector)
is one back-substitution on the caller's factor `f` (no refactorization), and `u` (m,
rad; all `nDOFs`) is the real displacement the caller solved on `f`
(`full_displacements(f, solve(f, F))`). With a factor that ties slaves
(`factor_stiffness(model; links)`) the virtual load is solved on the reduced system, as
the real one was. `Σ c_e == δ` for a frame-only model; the shortfall is `nonframe` (the
core/shell, spring or geometric-stiffness share).

Throws `ArgumentError` when `f` is not usable with `model` (another model, a stiffness or
DOF-set change since factoring, a deepcopy, a record mismatch such as a moved node or a
section assigned without `update!`, or a condensation's internal factor), and
`DimensionMismatch` on sizes. `u` is not checked against `f`: it must be the solution on
`f`, or the decomposition is of another state.
"""
function drift_participation(model::AbstractModel, f::StiffnessFactor,
                             u::AbstractVector{<:Real}, v::AbstractVector{<:Real})
    _check_participation_sizes(model, u, length(v), "drift_participation")
    _check_consumer_factor(f, model, "drift_participation")
    V = reshape(collect(Float64, v), model.nDOFs, 1)
    δ = [dot(v, u)]
    ids, c, nonframe = _participation(model, f, u, V, δ)
    return DriftParticipation(δ[1], ids, vec(c), nonframe[1])
end

"""
    drift_participation(model, f::StiffnessFactor, u::AbstractVector, V::AbstractMatrix)
        -> BatchedDriftParticipation

Participation for several virtual loads at once: the columns of `V` (each an
`nDOFs`-vector) are solved on `f` in ONE multi-RHS back-substitution, returning
`c[e, k]` for element `e` and functional `k`. This is the per-story multi-λ sizing path
— 40–80 story/direction drift constraints at the cost of one solve rather than one per
constraint. Same requirements and errors as the vector method.
"""
function drift_participation(model::AbstractModel, f::StiffnessFactor,
                             u::AbstractVector{<:Real}, V::AbstractMatrix{<:Real})
    _check_participation_sizes(model, u, size(V, 1), "drift_participation")
    _check_consumer_factor(f, model, "drift_participation")
    Vf = Matrix{Float64}(V)
    δ = [dot(view(Vf, :, k), u) for k in 1:size(Vf, 2)]
    ids, c, nonframe = _participation(model, f, u, Vf, δ)
    return BatchedDriftParticipation(δ, ids, c, nonframe)
end

# =============================================================================
# Linear response — reuse the caller's factor for an arbitrary load (first-order
# sizing sensitivity)
# =============================================================================

"""
    linear_response(model, f::StiffnessFactor, p::AbstractVector) -> Vector

Full displacement response `u = K⁻¹ p` (m, rad; all `nDOFs`) to a nodal load vector `p`
(N, N·m; length `nDOFs`) on the caller's factor `f`: one back-substitution, no
refactorization. With a factor that ties slaves, `p` is reduced through `Gᵀ`, solved on
the reduced factor, and the response recovered through `G` (`u = G u_retained`).

This is the primitive behind first-order drift-sizing sensitivity: under a fixed
external load, perturbing the element stiffnesses by `ΔK` shifts the
displacement by

    Δu ≈ −K⁻¹ (ΔK · u) = linear_response(model, f, −ΔK*u),

so a resize step's redistributed displacements (and hence member demands) can be
predicted from the *current* factor without a fresh solve — one extra RHS, like
the virtual-load solve in [`drift_participation`](@ref). Same factor checks and errors
as `drift_participation(model, f, u, v)`.
"""
function linear_response(model::AbstractModel, f::StiffnessFactor, p::AbstractVector{<:Real})
    length(p) == model.nDOFs || throw(DimensionMismatch(
        "linear_response: the load vector has length $(length(p)); the model has " *
        "nDOFs = $(model.nDOFs)."))
    _check_consumer_factor(f, model, "linear_response")
    F = reshape(collect(Float64, p), model.nDOFs, 1)
    return vec(_virtual_fields(f, F))
end
