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

