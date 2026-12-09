"""
    planarize!(model::Model, plane = :XY)

Fix all nodal DOFs to remain on plane = `plane`
"""
function planarize!(model::Model, plane = :XY)
    planarize!(model.nodes, plane)
    if plane == :XY
        for element in model.frame_elements
            element.Ψ = 0.
        end
    end
end

"""
    update_DOF!(model::Model)

Update the free/fixed degrees of freedom for a model
"""
function update_DOF!(model::Model)
    _populate_DOFs_flat!(model)
end

"""
    volume(model::Model)

Get the material volume of a structural model.
"""
function volume(model::Model)
    vol = 0.0
    
    # Frame elements
    if !isempty(model.frame_elements)
        lengths = [el.length for el in model.frame_elements]
        areas = [el.section.A for el in model.frame_elements]
        vol += dot(lengths, areas)
    end
    
    # Shell elements
    for elem in model.shell_elements
        vol += elem.area * elem.thickness
    end
    
    return vol
end

