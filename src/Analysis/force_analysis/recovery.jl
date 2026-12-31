# =============================================================================
# ElementInternalForces  —  struct
# =============================================================================

"""
    ElementInternalForces

Internal force results for a frame element (beam/column).

# Fields
- `element::Element` - Reference to the frame element
- `resolution::Integer` - Number of sampling points
- `x::Vector{Float64}` - Position along element [m]
- `P::Vector{Float64}` - Axial force [N], positive in tension
- `Mz::Vector{Float64}` - Bending moment in the local **x–y plane** (moment vector along
  local **z**; the plane of `Vy` and of `Iz`) [N·m], positive with the
  −y fibres in tension; `dMz/dx = Vy`
- `Vy::Vector{Float64}` - Shear force along local y [N]
- `My::Vector{Float64}` - Bending moment in the local **x–z plane** (moment vector along
  local **y**; the plane of `Vz` and of `Iy`) [N·m], positive with the −z fibres in
  tension; `dMy/dx = Vz`
- `Vz::Vector{Float64}` - Shear force along local z [N]
- `T::Vector{Float64}` - Torsion about the local x axis [N·m] (see [`_internal_forces!`](@ref))
"""
struct ElementInternalForces
    element::Element
    resolution::Integer
    x::Vector{Float64}
    P::Vector{Float64}
    Mz::Vector{Float64}
    Vy::Vector{Float64}
    My::Vector{Float64}
    Vz::Vector{Float64}
    T::Vector{Float64}
end

# =============================================================================
# The sampled-force kernel
# =============================================================================

"""
    _frame_scratch() -> NamedTuple

Scratch for the frame recovery kernels ([`_internal_forces!`](@ref),
[`_deflections!`](@ref)): two 12-vectors and a 12×12 matrix for `Te`. One per task;
the kernels share nothing else.
"""
_frame_scratch() = (a = zeros(12), b = zeros(12), Te = zeros(12, 12))

"""
    _forces_out(n) -> NamedTuple

Output vectors `(P, Vy, Vz, T, Mz, My)` of length `n` for [`_internal_forces!`](@ref).
"""
_forces_out(n::Integer) = (P = Vector{Float64}(undef, n), Vy = Vector{Float64}(undef, n),
                           Vz = Vector{Float64}(undef, n), T = Vector{Float64}(undef, n),
                           Mz = Vector{Float64}(undef, n), My = Vector{Float64}(undef, n))

"""
    _member_Te!(ws, element, quantity) -> Union{Nothing, Matrix{Float64}}

The eccentricity transform `Te` of `element` (`eccentricity_transformation!`, written into
`ws.Te`), or `nothing` when the element has no offset. An eccentric element is a member
on the offset line tied to its nodes by rigid arms, `u_member = Te·u_node` in local
coordinates (`_frame_K_to_global!`). Axial offsets throw, naming `quantity` and the
element (`_offset_Te!`, conventions C-9).
"""
function _member_Te!(ws, element::Element, quantity::String)
    has_eccentricity(element) || return nothing
    return _offset_Te!(ws.Te, element, quantity)
end

"""
    _internal_forces!(out, element, u_e, loads, xs, ws) -> out

The one sampled-force kernel. Writes the internal forces of `element` at the stations
`xs` (m from the start node) into `out = (P, Vy, Vz, T, Mz, My)` (N, N·m), for the
global element displacement vector `u_e` (the 12 entries of `u` at `element.globalID`;
m, rad) and the member loads `loads` on the element. Reads no node or model field;
`ws` is the caller's [`_frame_scratch`](@ref).

The end-force part is `f̃ = Te⁻ᵀ·R·K·u_e` masked by `etype2DOF` (`Te⁻ᵀ` only on an
eccentric element: `R·K·u_e = Teᵀ·K_l·Te·R·u_e` is the force at the nodes, so
`f̃ = K_l·Te·R·u_e` is the force at the member ends on the offset line; `Te` is unit
upper triangular, so the solve is exact). With the start-end sign map

    P = −f̃₁,  Vy = f̃₂,  Vz = f̃₃,  T = −f̃₄,  Mz = Vy·x − f̃₆,  My = Vz·x + f̃₅,

then each load's field from `accumulate_force!`. The end-force part of the torsion is
zero by construction for `FixedFree`, `FreeFixed` and `FreeFree`, whose local K has
`G = J = 0` (`_frame_local_K!`; `Joist` and the `_torsion` one-end releases keep GJ); a `TributaryLoad` with a distributed torque adds its
own field (its start share after the release, less the torque applied up to `x`).
"""
function _internal_forces!(out, element::Element, u_e::AbstractVector{Float64},
                           loads, xs::AbstractVector{Float64}, ws)
    mul!(ws.a, element.K, u_e)
    return _internal_forces_Ku!(out, element, ws.a, loads, xs, ws)
end

"""
    _internal_forces!(out, element, u_e, loads, xs, ws, N, dout) -> out

The second-order form of the kernel (register A-469; user decision 16 Dec 2026), for a
state solved with the geometric stiffness of the axial force `N` (N, tension positive):
the end forces of the matrix solved, `f̃` from `(K + K_G,e(N))·u_e + Q_e(N)`
(`K_G,e = geometric_stiffness(element, N)`, undeformed member axes; the member loads'
fixed-end forces at N, [`_load_q_shift!`](@ref), 0062 §2.6), and the moments of the free
body `[0, x]` about its deformed section,

    Mz(x) += N·(Dy(x) − Dy(0)),    My(x) += N·(Dz(x) − Dz(0)),

`Dy`, `Dz` the member's exact local deflection at N ([`_deflections_exact!`](@ref) into
`dout`, member loads included; on an eccentric member the offset line; 0062 §2.7). From `x = 0` to `x = L` the
added moment is `N·(v₂ − v₁)`, which is `uᵀK_G,e ρ` for the rigid rotation `ρ`, so the
moments at both ends equal the end forces. P, T, Vy and Vz are unchanged in form
(`K_G,e` has no axial or torsion row; the shears stay transverse to the undeformed axis,
so `dMz/dx = Vy + N·Dy′`).
"""
function _internal_forces!(out, element::Element, u_e::AbstractVector{Float64},
                           loads, xs::AbstractVector{Float64}, ws, N::Float64, dout)
    mul!(ws.a, element.K, u_e)
    mul!(ws.a, geometric_stiffness(element, N), u_e, 1.0, 1.0)
    ws.a .+= _load_q_shift!(ws.b, element, loads, N)
    _internal_forces_Ku!(out, element, ws.a, loads, xs, ws)
    _deflections_exact!(dout, element, u_e, loads, xs, ws, N)
    v1, w1 = ws.a[2], ws.a[3]           # the member line's end-1 transverse displacement
    @inbounds for j in eachindex(xs)
        out.Mz[j] += N * (dout.Dy[j] - v1)
        out.My[j] += N * (dout.Dz[j] - w1)
    end
    return out
end

"""
    _internal_forces_Ku!(out, element, Ku, loads, xs, ws, Rm = element.R,
                         ep = ElementProps(element), magof = _load_magnitude) -> out

[`_internal_forces!`](@ref) from `Ku = K·u_e` (N, N·m; the element's global end forces)
in place of `u_e`. `Ku` may be `ws.a`. Generic in the number type: the demand tangent
([`demand_tangent`](@ref)) evaluates a member row with dual `Ku`, stations `xs`,
rotation `Rm` and properties `ep` (the element's geometry and section at dual end
positions) and `magof(load)`, each load's data in the form of [`_load_magnitude`](@ref)
(the load's own by default; in dual numbers for the tangent).
`out` and `ws.a`, `ws.b` are then dual vectors; `ws.Te` stays `Float64` (the offsets are
not parameters).
"""
function _internal_forces_Ku!(out, element::Element, Ku::AbstractVector,
                              loads, xs::AbstractVector, ws, Rm::AbstractMatrix = element.R,
                              ep::ElementProps = ElementProps(element), magof = _load_magnitude)
    f = ws.b
    mul!(f, Rm, Ku)
    Te = _member_Te!(ws, element, "internal forces")
    Te === nothing || ldiv!(transpose(UnitUpperTriangular(Te)), f)
    mask = etype2DOF[typeof(element)]
    @inbounds for i in 1:12
        f[i] *= mask[i]
    end

    Pstart  = -f[1]
    Vystart =  f[2]
    Vzstart =  f[3]
    Tstart  = -f[4]
    Mzstart =  f[6]
    Mystart = -f[5]
    @inbounds for (j, x) in enumerate(xs)
        out.P[j]  = Pstart
        out.Vy[j] = Vystart
        out.Vz[j] = Vzstart
        out.T[j]  = Tstart
        out.Mz[j] = Vystart * x - Mzstart
        out.My[j] = Vzstart * x - Mystart
    end

    for load in loads
        accumulate_force!(load, xs, out.P, out.Mz, out.Vy, out.My, out.Vz, out.T, ep, magof)
    end
    return out
end

# =============================================================================
# ElementInternalForces  —  constructors
# =============================================================================

"""Sample `element` at `resolution` evenly spaced stations ([`_internal_forces!`](@ref));
with `N`, its second-order form."""
function _element_internal_forces(element::Element, u_e::AbstractVector{Float64},
                                  loads, resolution::Integer, N::Union{Nothing, Float64} = nothing;
                                  Ku::Union{Nothing, Vector{Float64}} = nothing)
    xs = range(0, element.length, resolution)
    o = _forces_out(resolution); ws = _frame_scratch()
    if Ku !== nothing                                 # a routed member (0107 §5.1)
        _internal_forces_Ku!(o, element, Ku, loads, xs, ws)
    elseif N === nothing
        _internal_forces!(o, element, u_e, loads, xs, ws)
    else
        _internal_forces!(o, element, u_e, loads, xs, ws, N, _deflections_out(resolution))
    end
    return ElementInternalForces(element, resolution, collect(xs), o.P, o.Mz, o.Vy, o.My, o.Vz, o.T)
end

"""K̂_e u_e of a member of a solved near-rigid cluster, from the record (0107 §5.1; not from
`element.forces`, which `post_process!(…; targets = :none)` leaves unwritten), else `nothing`."""
function _routed_Ku(element::AbstractElement, model::Model)
    rec = _live_recovery(model)
    (rec !== nothing && element isa Element && _is_model_frame_element(model, element) &&
     insorted(element.elementID, rec.routed)) || return nothing
    for c in rec.clusters
        k = c.solved ? findfirst(==(element.elementID), c.members) : nothing
        k === nothing || return c.Ku[:, k]
    end
    return nothing
end

"""
    ElementInternalForces(element, model; resolution=20)

Internal force sampling for a frame element from a solved model (`model.u` and the
model's member loads on the element). On a second-order state (`solve_pdelta!`,
`model._reactions_from === :pdelta`) the forces are those of the matrix solved, with
`ΔK_e` (0062) from the element's axial force ([`_element_axial_force`](@ref), the state's) and
the P-δ moment along the member (register A-469; [`_internal_forces!`](@ref)). A member
of a solved near-rigid cluster (`model._recovery`, proposal 0107 §5.1) is sampled from the end
forces of its cluster's 256-bit solve.
"""
function ElementInternalForces(element::AbstractElement, model::Model; resolution = 20)
    _check_solved(model, "ElementInternalForces")
    loads = get_elemental_loads(model)[element.elementID]
    Ku = _routed_Ku(element, model)
    Ku === nothing || return _element_internal_forces(element, model.u[element.globalID], loads, resolution; Ku)
    N = model._reactions_from === :pdelta ? _element_axial_force(element.forces) : nothing
    return _element_internal_forces(element, model.u[element.globalID], loads, resolution, N)
end

"""
    ElementInternalForces(element, model, loads; resolution = 20)

Internal force sampling for a frame element of `model` from its nodes' `displacement`
fields and the member loads `loads`. On a linear state `loads` may be any subset of the
element's loads (one case, one pattern): linear results superpose. On a second-order state
(`solve_pdelta!`, `model._reactions_from === :pdelta`) the forces are those of the matrix
solved, as `ElementInternalForces(element, model)`, and `loads` must be the element's
solved loads: second-order results do not superpose, and the axial force that builds
`K_G,e` belongs to the full solved state, so any other subset is refused (register A-707).
"""
function ElementInternalForces(element::AbstractElement, model::Model,
                               loads::AbstractVector{<:AbstractLoad}; resolution = 20)
    _check_solved(model, "ElementInternalForces")
    u_e = _fill_uglobal!(Vector{Float64}(undef, 12), element)
    Ku = _routed_Ku(element, model)
    Ku === nothing || return _element_internal_forces(element, u_e, loads, resolution; Ku)
    model._reactions_from === :pdelta || return _element_internal_forces(element, u_e, loads, resolution)
    _check_solved_loads(element, model, loads)
    return _element_internal_forces(element, u_e, loads, resolution, _element_axial_force(element.forces))
end

"""Refuse `loads` on a second-order state unless they are the loads solved on `element`
(the same load objects, in any order)."""
function _check_solved_loads(element::AbstractElement, model::Model, loads::AbstractVector{<:AbstractLoad})
    solved = get(get_elemental_loads(model), element.elementID, AbstractLoad[])
    same = length(loads) == length(solved) && all(l -> any(s -> s === l, solved), loads) &&
           all(s -> any(l -> l === s, loads), solved)
    same || throw(ArgumentError("element $(element.elementID): member forces on a second-order " *
        "state (solve_pdelta!) exist only for the solved loads ($(length(solved)) on this element); " *
        "this subset of $(length(loads)) has no meaning, since second-order results do not superpose " *
        "and the axial force that builds K_G belongs to the full solved state. Pass the solved " *
        "loads or call ElementInternalForces(element, model)."))
    return nothing
end

"""
    ElementInternalForces(model::Model, increment)

Get the internal forces of all frame elements in a Model.

# Arguments
- `model` - Model (may contain both frame and shell elements)
- `increment` - Distance between sampling points, a plain number in m (SI; convert a `Unitful` length at the call site, naming the unit)

# Returns
Vector of `ElementInternalForces`, one per frame element.
"""
function ElementInternalForces(model::Model, increment::Real)
    return [ElementInternalForces(element, model; resolution = max(Int(round(element.length / increment)), 2))
            for element in model.frame_elements]
end
