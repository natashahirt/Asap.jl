
# =============================================================================
# Internal Helpers
# =============================================================================

"""
Internal: Generate TributaryLoads from multiple shell panels.

For multi-bay slabs where each bay is a separate panel (Vector of shells),
this function combines tributary contributions from adjacent panels.
Interior beams that appear in multiple panels get combined load.
"""
function _shell_panels_to_tributary_loads(
    panels::Vector{Vector{S}},
    beams::Vector{<:FrameElement},
    pressure::Quantity;
    axis::Union{Nothing, Vector{Float64}} = nothing,
    direction::NTuple{3, Float64} = (0.0, 0.0, -1.0),
    tol::Float64 = 1e-6
)::Vector{TributaryLoad} where S <: ShellElement
    isempty(panels) && return TributaryLoad[]
    isempty(beams) && return TributaryLoad[]
    
    # One plane for all panels: the panels must be coplanar.
    all_shells = reduce(vcat, panels)
    isempty(all_shells) && return TributaryLoad[]
    plane = _slab_plane(all_shells, tol)
    boundaries = Vector{NTuple{2, Float64}}[]
    for panel_shells in panels
        isempty(panel_shells) && continue
        boundary = _get_shell_panel_boundary(panel_shells; plane=plane)
        isempty(boundary) || push!(boundaries, boundary)
    end
    isempty(boundaries) && return TributaryLoad[]
    combined, touched = _pieces_to_tributary_loads(boundaries, beams, pressure;
        axis=axis, direction=direction, ltol=_partition_length_tol(reduce(vcat, boundaries), tol),
        plane=plane)
    
    # Check for unmatched beams
    if !all(touched)
        beam_ids = [b.id for (b, t) in zip(beams, touched) if !t]
        error("Beams do not match any panel edge: $beam_ids. " *
              "All beams must lie on at least one panel boundary.")
    end
    
    # Zero-load beams get a flat zero profile
    loads = TributaryLoad[]
    for ld in combined
        if maximum(ld._widths_m; init = 0.0) < 1e-9
            push!(loads, TributaryLoad(ld.element, [0.0, 1.0], [0.0u"m", 0.0u"m"], pressure, direction))
        else
            push!(loads, ld)
        end
    end
    return loads
end

"""
Linear interpolation of depth at position s.
"""
function _interpolate_depth(s::Float64, positions::Vector{Float64}, depths::Vector{Float64})::Float64
    n = length(positions)
    n == 0 && return 0.0
    n == 1 && return depths[1]
    
    # Clamp to range
    s <= positions[1] && return depths[1]
    s >= positions[end] && return depths[end]
    
    # Find bracketing interval
    for i in 1:(n-1)
        if positions[i] <= s <= positions[i+1]
            t = (s - positions[i]) / (positions[i+1] - positions[i])
            return depths[i] + t * (depths[i+1] - depths[i])
        end
    end
    
    return 0.0
end
