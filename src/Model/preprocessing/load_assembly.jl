# =============================================================================
# Load Population
# =============================================================================

"""
    populate_load!(model::AbstractModel, load::NodeForce)

Populate the global load vector `model.P` with a nodal force.
"""
function populate_load!(model::AbstractModel, load::NodeForce)
    gid = load.node.globalID
    @inbounds for i in 1:3
        model.P[gid[i]] += load.value[i]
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

Populate the global load vector `model.P` with a nodal moment.
"""
function populate_load!(model::AbstractModel, load::NodeMoment)
    gid = load.node.globalID
    @inbounds for i in 1:3
        model.P[gid[i+3]] += load.value[i]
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
_offset_q(::FrameElement, q::AbstractVector) = q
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
    populate_load!(model::FrameModel, load::ElementLoad)

Generate the nodal forces of a member load (`_element_load_nodal!`) and add them to the
element's `Q` and the global fixed-end force vector `Pf`.
"""
function populate_load!(model::FrameModel, load::ElementLoad)
    idx = load.element.globalID
    buf = _element_load_nodal!(_thread_buffer(_POPULATE_LOAD_BUF), load)
    @inbounds for i in eachindex(idx)
        load.element.Q[i] += buf[i]
        model.Pf[idx[i]] += buf[i]
    end
end

"""
    populate_load!(model::Model, load::ElementLoad)

Generate the nodal forces of a member load in a unified model (`_element_load_nodal!`).
"""
function populate_load!(model::Model, load::ElementLoad)
    idx = load.element.globalID
    buf = _element_load_nodal!(_thread_buffer(_POPULATE_LOAD_BUF), load)
    @inbounds for i in eachindex(idx)
        load.element.Q[i] += buf[i]
        model.Pf[idx[i]] += buf[i]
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

Populate the global load vector with forces from an area load.

Behavior depends on `load.distribute_to`:
- `:nodes` → FEM approach: equivalent nodal forces on shell nodes
- `Vector{FrameElement}` → Tributary approach: compute tributary loads for beams
"""
function populate_load!(model::AbstractModel, load::AreaLoad)
    if load.distribute_to == :nodes
        # FEM approach: inline nodal forces — zero allocations
        d1, d2, d3 = load.direction
        _accumulate_shell_pressure!(model.P, load, load.shells, d1, d2, d3)
    else
        # Tributary approach: the split is cached with the geometry it was built from
        # and rebuilt whenever that geometry differs (`_tributary_split!`, A-36).
        split = _tributary_split!(load; assembly = true)
        p = _tributary_pressure(load)
        for trib_load in split
            trib_load.pressure = p
        end
        
        # Apply each tributary load
        for trib_load in split
            populate_load!(model, trib_load)
        end
    end
end

"""
    _shell_pressure_per_node(p, area, nnodes)

Force magnitude at each node of a shell of `area` under pressure `p` (the pressure
resultant shared equally, `p·area/nnodes`). Generic in the number type: the load
assembly and the sensitivity path call it.
"""
_shell_pressure_per_node(p, area, nnodes) = p * area / nnodes

"""
Add an area load's nodal forces, each shell at its own pressure (`_shell_pressure`).
`shells` (the load's) is stored as `Vector{<:ShellElement}`; the barrier makes `area`
and `nodes` concrete.
"""
function _accumulate_shell_pressure!(
    P::Vector{Float64}, load::AreaLoad, shells::Vector{S}, d1::Float64, d2::Float64, d3::Float64,
) where {S}
    @inbounds for shell in shells
        fpn = _shell_pressure_per_node(_shell_pressure(load, shell), shell.area, length(shell.nodes))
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

Populate an external load vector with area load contributions.
"""
function populate_load!(P::Vector{Float64}, load::AreaLoad)
    if load.distribute_to == :nodes
        for (node, fvec) in nodal_forces(load)
            gid = node.globalID
            @inbounds for k in 1:3
                P[gid[k]] += fvec[k]
            end
        end
    else
        error("Tributary distribution requires model context. Use populate_load!(model, load) instead.")
    end
end

# =============================================================================
# Load Vector Assembly
# =============================================================================

"""
    populate_loads!(model::FrameModel)

Generate the nodal force vectors `model.P` (external) and `model.Pf` (fixed-end)
"""
function populate_loads!(model::FrameModel)
    fill!(model.P, 0.0)
    fill!(model.Pf, 0.0)

    for load in model.loads
        populate_load!(model, load)
    end
end

"""
    populate_loads!(model::ShellModel)

Generate the nodal force vectors `model.P` for a shell model.
"""
function populate_loads!(model::ShellModel)
    fill!(model.P, 0.0)

    for load in model.loads
        populate_load!(model, load)
    end
    _record_loads!(model)
end

"""
    populate_loads!(model::Model)

Generate the nodal force vectors for a unified model.
"""
function populate_loads!(model::Model)
    fill!(model.P, 0.0)
    fill!(model.Pf, 0.0)

    for load in model.loads
        populate_load!(model, load)
    end
    _record_loads!(model)
end

# =============================================================================
# Load records (staleness check for the sensitivities)
# =============================================================================

#=
`populate_loads!` records, per load and in load order, every input its assembled
nodal forces depend on, apart from node positions:
- a type tag;
- the `objectid` of each object it references (node, element, each shell, each
  beam);
- the raw bits of each Float64 input, in SI: magnitude, position, widths, breakpoints,
  direction, the element's length and eccentricity (with A and ρ for GravityLoad), and for AreaLoad
  its SelfWeight g and each shell's area (and, for a SelfWeight, each shell's areal density).
The record is one flat `Vector{UInt64}`. The sensitivities replay the same emission
in check mode and compare it entry by entry (`_check_stored_loads`). That comparison
is exact: no hashing, no sums, and NaN and −0.0 compare as their bits. It needs one
dynamic dispatch per load and allocates nothing.
Recording also bumps `model._load_generation`, and the linear solves copy that to
`model._u_generation` when they write `model.u`. A populate with no solve after it
then shows up as `u` belonging to older loads.
Node positions are not recorded. A node moved without re-processing is caught by the
per-load dual check (`_check_primal_load`).
=#

# Record (`record = true`: append) or check (compare with `buf` from `pos` on) mode.
mutable struct _FPCursor
    buf::Vector{UInt64}
    pos::Int
    k::Int            # current load
    bad::Int          # first load whose record differs (0 = none)
    unsupported::Int  # first load of a type without a record (0 = none)
    record::Bool
end
@inline function _fp!(c::_FPCursor, x::UInt64)
    if c.record
        push!(c.buf, x)
    else
        c.pos += 1
        (c.bad == 0 && (c.pos > length(c.buf) || @inbounds(c.buf[c.pos]) != x)) && (c.bad = c.k)
    end
    return nothing
end
@inline _fp!(c::_FPCursor, x::Float64) = _fp!(c, reinterpret(UInt64, x))
@inline _fp!(c::_FPCursor, x::Int) = _fp!(c, x % UInt64)
@inline _fp_id!(c::_FPCursor, x) = _fp!(c, UInt64(objectid(x)))
@inline _fp_dir!(c::_FPCursor, d::NTuple{3, Float64}) = (_fp!(c, d[1]); _fp!(c, d[2]); _fp!(c, d[3]))

function _fp_load!(c::_FPCursor, l::Union{NodeForce, NodeMoment})
    _fp!(c, l isa NodeForce ? 1 : 2); _fp_id!(c, l.node)
    v = l.value
    _fp!(c, length(v))
    for x in v
        _fp!(c, x)
    end
end
# Function barrier: a load's `element` field is abstract, so the inline Float64 `length`
# is read here, after dispatch on the concrete element type, and is not boxed.
@noinline function _fp_elem!(c::_FPCursor, el)
    _fp_id!(c, el); _fp!(c, el.length::Float64)
    el isa Element && foreach(x -> _fp!(c, x), el.eccentricity)   # Teᵀ q (`_offset_q`)
    return nothing
end
function _fp_load!(c::_FPCursor, l::LineLoad)
    _fp!(c, 3); _fp_elem!(c, l.element)
    v = l.value
    _fp!(c, length(v))
    for x in v
        _fp!(c, x)
    end
end
function _fp_load!(c::_FPCursor, l::PointLoad)
    _fp!(c, 4); _fp_elem!(c, l.element); _fp!(c, l.position)
    v = l.value
    _fp!(c, length(v))
    for x in v
        _fp!(c, x)
    end
end
function _fp_load!(c::_FPCursor, l::GravityLoad{R}) where {R}
    _fp!(c, 5); _fp!(c, l.factor)
    el = l.element
    # Narrow to the concrete element type so reading its (inline) section does not box it.
    el isa Element{R} ? _fp_gravity_el!(c, el) : _fp_gravity_other!(c, el)
end
@inline function _fp_gravity_el!(c::_FPCursor, el)
    _fp_elem!(c, el)
    _fp!(c, el.section.A)
    _fp!(c, el.section.ρ)
end
@noinline _fp_gravity_other!(c::_FPCursor, el) = (_fp_gravity_el!(c, el); nothing)
function _fp_load!(c::_FPCursor, l::TributaryLoad)
    _fp!(c, 6); _fp_elem!(c, l.element); _fp!(c, l.pressure); _fp_dir!(c, l.direction)
    w = l.widths; x = l.positions
    _fp!(c, length(w)); _fp!(c, length(x))
    for v in w; _fp!(c, v); end
    for v in x; _fp!(c, v); end
    _fp!(c, length(l.moment_positions))
    for v in l.moment_positions; _fp!(c, v); end
    for m in l.moments; _fp_dir!(c, m); end
end
function _fp_load!(c::_FPCursor, l::AreaLoad)
    _fp!(c, 7); _fp!(c, getfield(l, :pressure)); _fp_dir!(c, l.direction)
    _fp!(c, l._selfweight_g)
    _fp_shells!(c, l.shells, !isnan(l._selfweight_g))
    d = l.distribute_to
    d isa Symbol ? _fp_id!(c, d) : _fp_ids!(c, d)
    _fp_ids!(c, l.interior_beams)
end
function _fp_shells!(c::_FPCursor, shells::AbstractVector, selfweight::Bool)
    _fp!(c, length(shells))
    for sh in shells
        _fp_id!(c, sh); _fp!(c, sh.area::Float64)
        selfweight && _fp!(c, _areal_density(sh)::Float64)
    end
end
function _fp_ids!(c::_FPCursor, xs::AbstractVector)
    _fp!(c, length(xs))
    for x in xs
        _fp_id!(c, x)
    end
end
function _fp_load!(c::_FPCursor, ::AbstractLoad)      # no record: the check refuses it
    _fp!(c, 0)
    c.unsupported == 0 && (c.unsupported = c.k)
end
function _fp_step!(c::_FPCursor, load)
    c.k += 1
    _fp_load!(c, load)
    return nothing
end

"""Record every load's inputs (see "Load records" above) after the loads are assembled,
and start a new load generation."""
function _record_loads!(model)
    buf = model._load_record
    empty!(buf)
    _fp_foreach!(_FPCursor(buf, 0, 0, 0, 0, true), model.loads)
    model._load_generation += 1
    return buf
end

"""The solution `model.u` now belongs to the loads of the current generation."""
_mark_u_solved!(model::Union{Model, ShellModel}) = (model._u_generation = model._load_generation; nothing)
_mark_u_solved!(::AbstractModel) = nothing      # models without sensitivities

"""`model.u` was written by a solve that is not the linear one of the current loads (P-Δ):
the linear sensitivities must refuse it (register A-14)."""
_mark_u_unsolved!(model::Union{Model, ShellModel}) = (model._u_generation = -1; nothing)
_mark_u_unsolved!(::AbstractModel) = nothing

# Function barrier: `model.loads` has an abstract field type, so its iteration is made
# concrete here.
function _fp_foreach!(c::_FPCursor, loads::AbstractVector)
    for load in loads
        _fp_step!(c, load)
    end
    return c
end

"""
    populate_loads!(model::TrussModel)

Generate the nodal force vectors `model.P`
"""
function populate_loads!(model::TrussModel)
    fill!(model.P, 0.0)

    for load in model.loads
        populate_load!(model, load)
    end
end

