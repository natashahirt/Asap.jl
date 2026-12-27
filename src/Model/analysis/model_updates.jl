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
  COO triplets.  Drops the symbolic factorization.  It does not renumber DOFs
  (`element.globalID`, `model._freeDOFs` keep their values): when supports,
  connectivity or the DOF set changed, call `process!` instead.

- `values_only=true`: lightweight update — only recomputes element K
  matrices from current section/material properties and rebuilds P.
  Updates S values **in-place** (same sparsity pattern, avoids COO →
  sparse reconstruction), and the next solve refactors `S` reusing the
  previous symbolic analysis.  Use when only E, t, ν, I, A, or load
  magnitudes changed but geometry is unchanged.

- `geometry=true`: node positions moved, connectivity did not. Recomputes
  element geometry and K, scatters K into the existing sparsity pattern,
  and keeps the symbolic factorization.

Every mode requires a model that has been `process!`ed at least once: a model never
processed is refused with an `ArgumentError` naming `process!` (its DOF numbering, which
every mode writes through, does not exist yet).

Each mode covers the edits at its level and below (proposal 0060 §2.1: `loads_only` covers
load edits; `values_only` also sections, eccentricities, shell section fields and springs;
`geometry` also node positions and `Ψ`; the full update also `membrane_only`). An edit the
mode does not cover is refused before anything is rebuilt, naming the edit and the call
that covers it: node supports (`dof`), element ends, shell `nodes` and the node and
element containers need [`process!`](@ref).

Every write counts, including one that restores an earlier value: an undo is an edit and
needs its covering call like any other. After any `update!`/`process!` the solved state
(`model.u`, reactions, element forces) is stale until the next solve, and a factor,
recovery map or condensation built before the edit refuses until it is rebuilt.

Every option except `loads_only` rebuilds `S` from the elements, then adds the stored
`model.springs` back, as `process!` does, and rebuilds the rigid-link reduction
`model._T` from `model.links` (proposal 0061 §2.2; a link edit is a value-level edit). To change which springs act, edit `model.springs` before the
update (for example `empty!(model.springs)`, then `update!`, then
[`add_springs!`](@ref) with the new set).
"""
function update!(model::Model; values_only::Bool = false, loads_only::Bool = false,
                 geometry::Bool = false)
    # Break-it B1: every mode writes through the DOF numbering process! assigns (element ids,
    # node DOFs, S's pattern); before it they are unassigned and the scatters run @inbounds.
    model._processed || throw(ArgumentError(
        "update!: the model was never processed, or its last process! was refused; call " *
        "process!(model) first (it numbers the DOFs every update! writes through)."))
    hi = loads_only ? _LOADS : geometry ? _GEOMETRY : values_only ? _VALUES : _FULL
    _check_synced(model._log, hi + 1, "update!")   # levels above hi are not covered (0060 §2.4)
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
    end
    # The links, their nodes' positions and the supports they meet (0061 §2.2): rebuilt by
    # every mode but `loads_only`, after S (whose write bumped the stiffness generation).
    loads_only || (model._T = _build_link_reduction(model))

    model._elemental_loads = nothing
    _sync!(model._log, hi)
    model._processed = true
end


