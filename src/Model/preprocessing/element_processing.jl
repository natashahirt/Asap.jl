# =============================================================================
# Element Processing
# =============================================================================

"""
    process_elements!(model::Model)

Process every element of the model: the frame elements in order, then the shell
elements thread-parallel (each element is independent).
"""
function process_elements!(model::Model)
    process_elements!(model.frame_elements)
    # Shell elements: embarrassingly parallel
    shells = model.shell_elements
    Threads.@threads for i in eachindex(shells)
        process!(shells[i])
    end
end

"""
    process_elements!(elements::AbstractVector{<:FrameElement})
    
Populate the transformation matrix and global elemental stiffness matrix of the elements in a vector of elements.
"""
function process_elements!(elements::AbstractVector{T}) where {T<:FrameElement}
    for element in elements
        fill!(element.Q, 0.0)
        lcs!(element, element.Ψ)
        R!(element)
        length!(element)
        global_K!(element)
    end
end

