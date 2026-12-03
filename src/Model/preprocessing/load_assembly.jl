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
        model.P[gid[i]] += to_newtons(load.value[i])
    end
end

"""
    populate_load!(P::Vector{Float64}, load::NodeForce)

Populate the global load vector P with a nodal force.
"""
function populate_load!(P::Vector{Float64}, load::NodeForce)
    gid = load.node.globalID
    @inbounds for i in 1:3
        P[gid[i]] += to_newtons(load.value[i])
    end
end

"""
    populate_load!(model, load::NodeMoment)

Populate the global load vector `model.P` with a nodal moment.
"""
function populate_load!(model::AbstractModel, load::NodeMoment)
    gid = load.node.globalID
    @inbounds for i in 1:3
        model.P[gid[i+3]] += to_newton_meters(load.value[i])
    end
end

"""
    populate_load!(P::Vector{Float64}, load::NodeMoment)

Populate the global load vector P with a nodal moment.
"""
function populate_load!(P::Vector{Float64}, load::NodeMoment)
    gid = load.node.globalID
    @inbounds for i in 1:3
        P[gid[i+3]] += to_newton_meters(load.value[i])
    end
end

"""
    populate_load!(model::FrameModel, load::ElementLoad)

Generate the fixed-end force vector `Q` for a given load, and populate the global fixed-end force vector `Pf`.
"""
function populate_load!(model::FrameModel, load::ElementLoad)
    idx = load.element.globalID
    q_local = q(load)
    buf = _thread_buffer(_POPULATE_LOAD_BUF)
    mul!(buf, transpose(load.element.R), q_local)
    @inbounds for i in eachindex(idx)
        load.element.Q[i] += buf[i]
        model.Pf[idx[i]] += buf[i]
    end
end

"""
    populate_load!(model::Model, load::ElementLoad)

Generate the fixed-end force vector for a given load in a unified model.
"""
function populate_load!(model::Model, load::ElementLoad)
    idx = load.element.globalID
    q_local = q(load)
    buf = _thread_buffer(_POPULATE_LOAD_BUF)
    mul!(buf, transpose(load.element.R), q_local)
    @inbounds for i in eachindex(idx)
        load.element.Q[i] += buf[i]
        model.Pf[idx[i]] += buf[i]
    end
end

"""
    populate_load!(Pf::Vector{Float64}, load::ElementLoad)

Populate an external fixed-end force vector Pf with respect to an elemental load.
"""
function populate_load!(Pf::Vector{Float64}, load::ElementLoad)
    idx = load.element.globalID
    q_local = q(load)
    buf = _thread_buffer(_POPULATE_LOAD_BUF)
    mul!(buf, transpose(load.element.R), q_local)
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
        p = ustrip(u"Pa", load.pressure)
        d1, d2, d3 = load.direction
        _accumulate_shell_pressure!(model.P, load.shells, p, d1, d2, d3)
    else
        # Tributary approach: geometry cached, only pressure updated
        if isnothing(load._tributary_loads)
            axis_vec = isnothing(load.axis) ? nothing : [load.axis[1], load.axis[2]]
            load._tributary_loads = _shell_to_tributary_loads(
                load.shells, 
                load.distribute_to, 
                load.pressure;
                axis=axis_vec,
                direction=load.direction,
                interior_beams=load.interior_beams
            )
        else
            # Geometry unchanged — just update pressure on cached loads
            for trib_load in load._tributary_loads
                trib_load.pressure = load.pressure
            end
        end
        
        # Apply each tributary load
        for trib_load in load._tributary_loads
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
Add an area load's nodal forces. `shells` is stored as
`Vector{<:ShellElement}`; the barrier makes `area` and `nodes` concrete.
"""
function _accumulate_shell_pressure!(
    P::Vector{Float64}, shells::Vector{S}, p::Float64, d1::Float64, d2::Float64, d3::Float64,
) where {S}
    @inbounds for shell in shells
        fpn = _shell_pressure_per_node(p, shell.area, length(shell.nodes))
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
    _record_load_fingerprints!(model)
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
    _record_load_fingerprints!(model)
end

# =============================================================================
# Load fingerprints (staleness check for the sensitivities)
# =============================================================================

#=
One Float64 per load. It is a fixed weighted sum of every input its assembled nodal
forces depend on, apart from node positions:
- the magnitude (value, factor or pressure);
- the position, widths and breakpoints of an element load, and its direction;
- for element loads, the element's length, and for GravityLoad its A and ρ;
- for AreaLoad, its distribution, its SelfWeight g, and its shells' areas.
`populate_loads!` records it, and the sensitivities recompute it and compare
(`_check_stored_loads`). A load changed after it was assembled then makes the check
fail, by scalar comparisons only: no `q(load)` and no allocation.
Node positions are not in it. A node moved without re-processing is caught by the
per-load dual check (`_check_primal_load`).
Each SI value is read directly when its quantity already has the SI type (the usual
case); any other unit goes through the converter.
=#
const _FP_W = (1.0, 1.6180339887498949, 2.718281828459045, 3.141592653589793,
               1.4142135623730951, 1.7320508075688772, 2.23606797749979)

# SI value of a quantity field as Float64, inline: a type test and a field read when it
# already has the SI type Q (no dynamic call, no allocation), the converter otherwise.
macro _fp_si(v, Q, conv)
    return esc(:(let x = $v
        x isa $Q ? Float64(x.val) : Float64($conv(x))::Float64
    end))
end
const _FP_M = typeof(1.0u"m")
const _FP_M2 = typeof(1.0u"m^2")
const _FP_KGM3 = typeof(1.0u"kg/m^3")
const _FP_MS2 = typeof(1.0u"m/s^2")

@inline _fp3(v1, v2, v3) = v1 + _FP_W[2] * v2 + _FP_W[3] * v3
@inline _fp_dir(d::NTuple{3, Float64}) = _FP_W[5] * d[1] + _FP_W[6] * d[2] + _FP_W[7] * d[3]

function _load_fingerprint(l::NodeForce)
    v = l.value
    length(v) == 3 || return NaN
    return _fp3(@_fp_si(v[1], ForceQuantity, to_newtons), @_fp_si(v[2], ForceQuantity, to_newtons),
                @_fp_si(v[3], ForceQuantity, to_newtons))
end
function _load_fingerprint(l::NodeMoment)
    v = l.value
    length(v) == 3 || return NaN
    return _fp3(@_fp_si(v[1], MomentQuantity, to_newton_meters), @_fp_si(v[2], MomentQuantity, to_newton_meters),
                @_fp_si(v[3], MomentQuantity, to_newton_meters))
end
function _load_fingerprint(l::LineLoad)
    v = l.value
    length(v) == 3 || return NaN
    return _fp3(@_fp_si(v[1], ForcePerLength, to_newtons_per_meter), @_fp_si(v[2], ForcePerLength, to_newtons_per_meter),
                @_fp_si(v[3], ForcePerLength, to_newtons_per_meter)) +
           _FP_W[4] * @_fp_si(l.element.length, _FP_M, to_meters)
end
function _load_fingerprint(l::PointLoad)
    v = l.value
    length(v) == 3 || return NaN
    return _fp3(@_fp_si(v[1], ForceQuantity, to_newtons), @_fp_si(v[2], ForceQuantity, to_newtons),
                @_fp_si(v[3], ForceQuantity, to_newtons)) +
           _FP_W[4] * @_fp_si(l.element.length, _FP_M, to_meters) + _FP_W[5] * l.position
end
function _load_fingerprint(l::GravityLoad{R}) where {R}
    g = @_fp_si(l.factor, _FP_MS2, to_m_per_s2)
    el = l.element
    # Narrow to the concrete element type so reading its (inline) section does not box it.
    el isa Element{R} || return _fp_gravity_other(g, el)
    return _fp_gravity(g, el)
end
@inline function _fp_gravity(g::Float64, el)
    A = el.section.A; ρ = el.section.ρ
    return g + _FP_W[2] * @_fp_si(A, _FP_M2, to_meters_squared) +
           _FP_W[3] * @_fp_si(ρ, _FP_KGM3, to_kg_per_m3) + _FP_W[4] * @_fp_si(el.length, _FP_M, to_meters)
end
@noinline _fp_gravity_other(g::Float64, el)::Float64 = _fp_gravity(g, el)
@inline function _fp_gravity(factor, el)
    A = el.section.A; ρ = el.section.ρ
    return @_fp_si(factor, _FP_MS2, to_m_per_s2) + _FP_W[2] * @_fp_si(A, _FP_M2, to_meters_squared) +
           _FP_W[3] * @_fp_si(ρ, _FP_KGM3, to_kg_per_m3) + _FP_W[4] * @_fp_si(el.length, _FP_M, to_meters)
end
function _load_fingerprint(l::TributaryLoad)
    f = l._pressure_Pa + _FP_W[4] * @_fp_si(l.element.length, _FP_M, to_meters) + _fp_dir(l.direction)
    w = l._widths_m; x = l.positions
    @inbounds for i in eachindex(w, x)
        f += (i + _FP_W[2]) * w[i] + (i + _FP_W[3]) * x[i]
    end
    return f
end
function _load_fingerprint(l::AreaLoad)
    f = @_fp_si(l.pressure, PressureQuantity, to_pascals) + _fp_dir(l.direction) +
        (isnan(l._selfweight_g) ? 0.0 : _FP_W[4] * l._selfweight_g) +
        (l.distribute_to isa Symbol ? 0.0 : _FP_W[2] * length(l.distribute_to))
    for (i, sh) in enumerate(l.shells)
        f += (i + _FP_W[3]) * (sh.area::Float64)
    end
    return f
end
_load_fingerprint(::AbstractLoad) = NaN      # load types without a fingerprint: never matches

# One dynamic call per load, through a mutable cursor so that neither the index nor the
# Float64 result is boxed at the call boundary: recording and checking allocate nothing.
mutable struct _FPCursor
    fp::Vector{Float64}
    k::Int
    bad::Int      # first load whose fingerprint does not match (0 = none)
end
function _fp_record!(c::_FPCursor, load)
    c.k += 1
    @inbounds c.fp[c.k] = _load_fingerprint(load)
    return nothing
end
function _fp_check!(c::_FPCursor, load)
    c.k += 1
    (c.bad == 0 && !(_load_fingerprint(load) == @inbounds c.fp[c.k])) && (c.bad = c.k)
    return nothing
end

"""Record one fingerprint per load (`_load_fingerprint`) after the loads are assembled."""
function _record_load_fingerprints!(model)
    fp = model._load_fingerprint
    resize!(fp, length(model.loads))
    _fp_foreach!(_fp_record!, _FPCursor(fp, 0, 0), model.loads)
    return fp
end

# Function barrier: `model.loads` has an abstract field type, so its iteration is made
# concrete here.
function _fp_foreach!(f::F, c::_FPCursor, loads::AbstractVector) where {F}
    for load in loads
        f(c, load)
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

