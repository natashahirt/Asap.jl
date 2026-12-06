"""
    ElementInternalForces(elements::Vector{<:FrameElement}, model; resolution=20)

Get internal force results for a group of ordered elements that form a single physical element.
"""
function ElementInternalForces(elements::AbstractVector{<:AbstractElement}, model::Union{FrameModel, Model}; resolution = 20)
    per_elem_res = max(Int(round(resolution / length(elements))), 2)
    total_pts = per_elem_res * length(elements)

    xstore = Vector{Float64}(undef, total_pts)
    store = _forces_out(total_pts)
    tmp = _forces_out(per_elem_res)   # per-element samples, reused
    ws = _frame_scratch()
    element_loads_map = get_elemental_loads(model)
    k = 0

    for element in elements
        xinc = range(0, element.length, per_elem_res)
        _internal_forces!(tmp, element, model.u[element.globalID],
                          element_loads_map[element.elementID], xinc, ws)
        x_offset = k > 0 ? xstore[k] : 0.0
        @inbounds for j in 1:per_elem_res
            k += 1
            xstore[k] = x_offset + xinc[j]
            for c in 1:6
                store[c][k] = tmp[c][j]
            end
        end
    end

    return ElementInternalForces(elements[1], resolution, xstore,
                                 store.P, store.My, store.Vy, store.Mz, store.Vz, store.T)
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
    inc_m = Float64(increment)

    if isempty(model.frame_elements)
        return ElementInternalForces[]
    end

    results = Vector{ElementInternalForces}()
    sizehint!(results, length(model.frame_elements))
    element_loads_map = get_elemental_loads(model)

    for element in model.frame_elements
        L = element.length
        n = max(Int(round(L / inc_m)), 2)

        push!(results, ElementInternalForces(element, element_loads_map[element.elementID]; resolution = n))
    end

    return results
end

