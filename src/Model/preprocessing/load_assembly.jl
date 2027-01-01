# =============================================================================
# Load Population
# =============================================================================

"""
    populate_load!(model::Model, load::NodeForce)

Populate the global load vector `model._P` with a nodal force.
"""
function populate_load!(model::Model, load::NodeForce)
    gid = load.node.globalID
    @inbounds for i in 1:3
        model._P[gid[i]] += load.value[i]
    end
end

"""
    populate_load!(P::Vector{Float64}, load::NodeForce)

Populate the global load vector P with a nodal force.
"""
function populate_load!(P::Vector{Float64}, load::NodeForce)
    gid = load.node.globalID
    @inbounds for i in 1:3
        P[gid[i]] += load.value[i]
    end
end

"""
    populate_load!(model, load::NodeMoment)

Populate the global load vector `model._P` with a nodal moment.
"""
function populate_load!(model::Model, load::NodeMoment)
    gid = load.node.globalID
    @inbounds for i in 1:3
        model._P[gid[i+3]] += load.value[i]
    end
end

"""
    populate_load!(P::Vector{Float64}, load::NodeMoment)

Populate the global load vector P with a nodal moment.
"""
function populate_load!(P::Vector{Float64}, load::NodeMoment)
    gid = load.node.globalID
    @inbounds for i in 1:3
        P[gid[i+3]] += load.value[i]
    end
end

"""
    _offset_q(element, q) -> q or Teᵀ q

Local fixed-end forces `q` of a member load moved from the beam ends to the element's
nodes. An eccentric element is a beam on the offset line tied to its nodes by rigid arms,
`u_beam = Te u_node` (`eccentricity_transformation!`), and its stiffness is
`Teᵀ K_l Te` (`_frame_K_to_global!`); the member load acts on that beam, so its nodal
forces are `Teᵀ q` (the moment of each beam-end force about its node added). The
released ends of `q` (`_q_release`) are beam ends, as in `K_l`. Without eccentricity `q`
is returned unchanged (the same object). Generic in the number type: the assembly and the
sensitivity path (`_element_load_global`) both call it.

Axial offsets (slots 1-2) throw an `ArgumentError` naming the element: the element keeps
its node-to-node length in `K_l` and in `q`, so a member load on it has no defined line
(register A-41(d); rigid end zones are not defined yet).
"""
function _offset_q(element::Element, q::AbstractVector)
    has_eccentricity(element) || return q
    e = element.eccentricity
    (e[1] == 0 && e[2] == 0) || throw(ArgumentError(
        "member load on element (id :$(element.id), elementID $(element.elementID)) with " *
        "axial offsets (e_start_f1, e_end_f1) = ($(e[1]), $(e[2])) m: member loads on " *
        "axially offset elements are not defined (register A-41(d)). Use transverse " *
        "offsets only, or apply the load as nodal forces."))
    Te = eccentricity_transformation!(_get_k_ws().Te, e...)
    return transpose(Te) * q
end

"""
    _element_load_nodal!(buf, load::ElementLoad) -> buf

Global nodal forces of a member load, `F = Rᵀ Teᵀ q` (`q(load)`, `_offset_q`), written
into `buf`. The one kernel of every `populate_load!` method for element loads.
"""
function _element_load_nodal!(buf::Vector{Float64}, load::ElementLoad)
    el = load.element
    return mul!(buf, transpose(el.R), _offset_q(el, q(load)))
end

"""
    populate_load!(model::Model, load::ElementLoad)

Generate the nodal forces of a member load (`_element_load_nodal!`) and add them to the
element's `Q` and the global fixed-end force vector `Pf`.
"""
function populate_load!(model::Model, load::ElementLoad)
    idx = load.element.globalID
    buf = _element_load_nodal!(_thread_buffer(_POPULATE_LOAD_BUF), load)
    @inbounds for i in eachindex(idx)
        load.element.Q[i] += buf[i]
        model._Pf[idx[i]] += buf[i]
    end
end

"""
    populate_load!(Pf::Vector{Float64}, load::ElementLoad[, buf])

Populate an external fixed-end force vector Pf with respect to an elemental load. `buf`
(length 12) is the scratch for its nodal forces; without it the thread pool's is used.
"""
populate_load!(Pf::Vector{Float64}, load::ElementLoad) =
    populate_load!(Pf, load, _thread_buffer(_POPULATE_LOAD_BUF))
function populate_load!(Pf::Vector{Float64}, load::ElementLoad, buf::Vector{Float64})
    idx = load.element.globalID
    _element_load_nodal!(buf, load)
    @inbounds for i in eachindex(idx)
        Pf[idx[i]] += buf[i]
    end
end

"""
    populate_load!(model, load::AreaLoad)

Populate the global load vector with forces from an area load: equivalent nodal forces
on the shell nodes.
"""
function populate_load!(model::Model, load::AreaLoad)
    # inline nodal forces — zero allocations
    d1, d2, d3 = load.direction
    _accumulate_shell_pressure!(model._P, load, parent(load.shells), d1, d2, d3)
end

"""
    _shell_pressure_per_node(p, area, nnodes)

Force magnitude at each node of a shell of `area` under pressure `p` (the pressure
resultant shared equally, `p·area/nnodes`). Generic in the number type: the load
assembly and the sensitivity path call it.
"""
_shell_pressure_per_node(p, area, nnodes) = p * area / nnodes

"""
Add an area load's nodal forces. `shells` (the load's) is stored as
`Vector{<:ShellElement}`; the barrier makes `area` and `nodes` concrete.
"""
function _accumulate_shell_pressure!(
    P::Vector{Float64}, load::AreaLoad, shells::AbstractVector{S}, d1::Float64, d2::Float64, d3::Float64,
) where {S}
    @inbounds for shell in shells
        fpn = _shell_pressure_per_node(load.pressure, shell.area, length(shell.nodes))
        for node in shell.nodes
            gid = node.globalID
            P[gid[1]] += fpn * d1
            P[gid[2]] += fpn * d2
            P[gid[3]] += fpn * d3
        end
    end
    return P
end

"""
    populate_load!(P::Vector{Float64}, load::AreaLoad)

Populate an external load vector with area load contributions: the forces of
[`nodal_forces`](@ref), added in the same order with the same arithmetic, written straight
into `P` (no per-shell vectors).
"""
populate_load!(P::Vector{Float64}, load::AreaLoad) =
    _add_area_load!(P, parent(load.shells), load.pressure, load.direction)

# Function barrier: `AreaLoad.shells` has an abstract element type.
function _add_area_load!(P::Vector{Float64}, shells::AbstractVector, pressure::Float64,
                         d::NTuple{3, Float64})
    for shell in shells
        f = _shell_pressure_per_node(pressure, shell.area, length(shell.nodes))
        F = (f * d[1], f * d[2], f * d[3])
        for node in shell.nodes
            gid = node.globalID
            @inbounds for k in 1:3
                P[gid[k]] += F[k]
            end
        end
    end
    return nothing
end

# =============================================================================
# Load Vector Assembly
# =============================================================================

"""
    populate_loads!(model::Model)

Generate the nodal force vectors `model._P` (external) and `model._Pf` (fixed-end) and
start a new load generation (`model._load_generation`): every `update!` mode and
`process!` call this, so a solution written before belongs to an older generation and its
readers refuse it (proposal 0060 §2.7a). A non-finite entry throws `ArgumentError` naming
the load (`_throw_nonfinite_load`). A load whose node, element or shell is not this
model's (the object at its id, `===`) throws `ArgumentError` naming the load and that
object before anything is added ([`_check_basis_load`](@ref), register A-32): its DOF
indices would be another model's, read `@inbounds`.
"""
function populate_loads!(model::Model)
    _populate_loads!(model, model.loads)
    (all(isfinite, model._P) && all(isfinite, model._Pf)) ||
        _throw_nonfinite_load(model.loads, length(model._P), "populate_loads!")
    model._load_generation += 1
    return nothing
end

"""Check every load of `model` (`loads`, its `model.loads`), then assemble them into the zeroed
`model._P` and `model._Pf`, in order. A function barrier: the field is
`ModelVector{<:AbstractLoad}`, and a loop over it in `populate_loads!` boxed its iteration
state, one allocation per load past the 512th."""
function _populate_loads!(model::Model, loads::AbstractVector{<:AbstractLoad})
    for load in loads
        _check_model_load(model, load)
    end
    fill!(model._P, 0.0)
    fill!(model._Pf, 0.0)
    for load in loads
        populate_load!(model, load)
    end
    return nothing
end

"""
    _throw_nonfinite_load(loads, n, who)

The assembled loads have a non-finite entry: assemble each load alone (length-`n`
vectors) and throw `ArgumentError` naming the first whose nodal forces are not finite.
A non-finite load passes every `demand ≤ capacity` comparison downstream, so it is
refused where loads are assembled.
"""
@noinline function _throw_nonfinite_load(loads, n::Int, who::String)
    q = zeros(n)
    buf = zeros(12)
    for (k, load) in enumerate(loads)
        fill!(q, 0.0)
        load isa ElementLoad ? populate_load!(q, load, buf) : populate_load!(q, load)
        all(isfinite, q) || throw(ArgumentError(
            "$who: load $k ($(nameof(typeof(load)))) has a non-finite value or gives " *
            "non-finite nodal forces."))
    end
    throw(ArgumentError("$who: the assembled loads are not finite (their sum overflows)."))
end

"""One load of `model.loads`, dispatched on its type (no boxed index; `loadID` is its place,
`make_ids!`), checked by [`_check_basis_load`](@ref) (register A-32)."""
_check_model_load(model::Model, load::AbstractLoad) =
    _check_basis_load(model, load, load.loadID, "populate_loads!", "load")

"""The solution `model.u` now belongs to the loads of the current generation; the
near-rigid recovery record of the previous `u` is cleared (`post_process!` writes the new
one, proposal 0107 §5.1)."""
_mark_u_solved!(model::Model) = (model._u_generation = model._load_generation; model._recovery = nothing;
                                  model._unflagged = _UNKNOWN_FLAGS; nothing)

"""`model.u` was written by a solve that is not the linear one of the current loads (P-Δ,
a rigid-link solve): the linear sensitivities must refuse it (register A-14), while the
other readers of the solved state accept it until the next load generation."""
# Sign convention (0060 build adaptation 3): `_u_generation` is +g after the linear solve
# of generation g and −g after any other solve of it; `_u_current` compares the absolute
# value, the sensitivities the signed one. The constructor's `typemin(Int)` matches none.
# It also clears the near-rigid recovery record (0107 §5.1, critic R3-2): a first-order record
# must not survive into a P-Δ iterate.
_mark_u_unsolved!(model::Model) = (model._u_generation = -model._load_generation; model._recovery = nothing;
                                    model._unflagged = _UNKNOWN_FLAGS; nothing)

"""Whether `model.u` was solved (by any solve) from the current load generation."""
_u_current(model::Model) = abs(model._u_generation) == model._load_generation

"""
    _check_solved(model, who)

The one check of every reader of the solved state (`model.u`, `reactions`, element
`forces`, node `displacement`; proposal 0060 §2.7a): no edit pending, and `model.u`
solved from the current load generation. Throws `ArgumentError` naming `who` otherwise.
"""
function _check_solved(model::Model, who::String)
    _check_synced(model._log, _LOADS, who)
    _u_current(model) || throw(ArgumentError(
        "$who: the solved state (model.u, reactions, element forces) is from before the " *
        "last update!, process! or add_springs! (or the model was never solved)."))
    return nothing
end
