# =============================================================================
# update!  —  public API for property/load changes (topology unchanged)
# =============================================================================

"""
    update!(model; values_only=false, loads_only=false, geometry=false)

Rebuild element stiffness matrices, load vector, and global stiffness
matrix after property or load changes.  Topology must be unchanged
(same nodes, elements, DOFs) — use `process!` after topology changes.

# Keyword arguments
- `values_only=false` (default): full property update — recomputes element
  geometry (LCS, R, length), stiffness K, loads P, and reassembles S from
  COO triplets.  Drops the symbolic factorization.  Use when element
  connectivity changed.

- `values_only=true`: lightweight update — only recomputes element K
  matrices from current section/material properties and rebuilds P.
  Updates S values **in-place** (same sparsity pattern, avoids COO →
  sparse reconstruction), and the next solve refactors `S` reusing the
  previous symbolic analysis.  Use when only E, t, ν, I, A, or load
  magnitudes changed but geometry is unchanged.

- `geometry=true`: node positions moved, connectivity did not. Recomputes
  element geometry and K, scatters K into the existing sparsity pattern,
  and keeps the symbolic factorization. Requires a model that has already
  been processed.

The tributary split of an `AreaLoad` distributed to frame elements is cached with the
geometry it was built from and rebuilt in every mode whenever that geometry differs
(Register A-30, A-36); with the geometry unchanged the cached split is kept and pressure
changes reach it. `loads_only` and `values_only` do not reprocess the elements, so a
rebuild there finds the beams' lengths stale and throws.

Every option except `loads_only` rebuilds `S` from the elements, then adds the stored
`model.springs` back, as `process!` does. To change which springs act, edit `model.springs` before the
update (for example `empty!(model.springs)`, then `update!`, then
[`add_springs!`](@ref) with the new set).
"""
function update!(model::Model; values_only::Bool = false, loads_only::Bool = false,
                 geometry::Bool = false)
    for element in model.frame_elements
        element isa Element && fill!(element.Q, 0.0)
    end

    if loads_only
        # Only load magnitudes changed — K and S untouched, keep factorization
        populate_loads!(model)
    elseif geometry
        process_elements!(model)
        populate_loads!(model)
        _update_S_values!(model)
    elseif values_only
        # K-only pass: skip geometry — reuse existing LCS, R, length, area
        for element in model.frame_elements
            global_K!(element)
        end
        # Shell global_K! is thread-safe (writes only to per-element fields)
        _recompute_shell_K!(model.shell_elements)
        populate_loads!(model)
        _update_S_values!(model)
    else
        # Full element reprocess + S rebuild (supports or springs may have changed)
        _check_shell_attachment(model, model.shell_elements, model.frame_elements,
                                model.springs)
        process_elements!(model)
        populate_loads!(model)
        create_S!(model)
        model._factor = nothing
    end

    model._elemental_loads = nothing
    model.processed = true
end

"""
    stale_frame_elements(model; rtol = 1e-9) -> Vector{Int}

Indices of the frame elements whose stored stiffness `K` differs from the one
their current section and release give. Such an element got a new section
without [`update!`](@ref) or [`process!`](@ref), so a solve still uses the old
stiffness. The model is left unchanged.
"""
function stale_frame_elements(model::Model; rtol::Real = 1e-9)
    stale = Int[]
    for (i, el) in enumerate(model.frame_elements)
        el isa Element || continue
        stored = copy(el.K)
        global_K!(el)
        scale = max(norm(stored), norm(el.K))
        scale > 0 && norm(el.K - stored) > rtol * scale && push!(stale, i)
        copyto!(el.K, stored)
    end
    return stale
end


