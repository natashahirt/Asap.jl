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
    process_elements!(elements::Vector{<:FrameElement})
    
Populate the transformation matrix and global elemental stiffness matrix of the elements in a vector of elements.
"""
function process_elements!(elements::Vector{T}) where {T<:FrameElement}
    for element in elements
        fill!(element.Q, 0.0)
        lcs!(element, element.Ψ)
        R!(element)
        length!(element)
        global_K!(element)
    end
end

"""
    process_elements!(elements::Vector{<:ShellElement})

Process a vector of shell elements: compute LCS, transformation R, stiffness K, and mass M.
Thread-parallel: each element's processing is independent.
"""
function process_elements!(elements::Vector{T}) where {T<:ShellElement}
    Threads.@threads for i in eachindex(elements)
        process!(elements[i])
        populate_globalID!(elements[i])
    end
end

