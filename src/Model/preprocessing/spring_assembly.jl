# =============================================================================
# Spring Element Support
# =============================================================================

"""
    populate_globalID!(spring::Spring)

Set the global DOF indices for a spring element based on its attached node.
"""
function populate_globalID!(spring::Spring)
    spring.globalID = spring.node.globalID
end

"""
    make_ids!(springs::Vector{Spring})

Number `springs` 1, 2, … in order. Called on the whole of `model.springs`, so
every stored spring has a unique `elementID`.
"""
function make_ids!(springs::Vector{Spring})
    for (i, spring) in enumerate(springs)
        spring.elementID = i
    end
end

"""
Add `springs` into `model.S` and invalidate the cached factorization.

A spring sits on its node's own DOFs, which elements already store, so the
sparsity pattern usually holds. The factor is then only marked stale and the
next solve refactors it numerically, reusing the symbolic analysis. A spring
that adds a stored entry changes the pattern, and the factor is dropped.
"""
function _assemble_springs!(model::Union{FrameModel,Model}, springs::Vector{Spring})
    for spring in springs
        populate_globalID!(spring)
    end
    n_before = nnz(model.S)
    assemble_stiffness!(model.S, springs)
    if nnz(model.S) == n_before
        _invalidate_factor_values!(model)
    else
        model._scatter = nothing
        clear_factorization!(model)
    end
    return model
end

function _assemble_model_springs!(model::Union{FrameModel,Model})
    isempty(model.springs) && return model
    make_ids!(model.springs)
    return _assemble_springs!(model, model.springs)
end

"""
    add_springs!(model::AbstractModel, springs::Vector{Spring})

Add grounded springs to a model. Springs add diagonal stiffness terms at their
attached nodes' DOFs.

A `FrameModel` or `Model` stores its springs in `model.springs`. `process!` and
every `update!` that rebuilds `S` add the stored springs back, so a spring is
added once and stays. Only springs not already stored (by `===`) are stored and
added to `S`; adding a stored spring again does nothing. Before `process!` the
springs are only stored. To remove springs or change the set, edit
`model.springs` and call `update!` (or `process!`):

```julia
empty!(model.springs)
update!(model; values_only = true)   # S without springs
add_springs!(model, active)          # S with the new set
```

Springs are supported on `FrameModel` and `Model` only; a `ShellModel` or
`TrussModel` throws an `ArgumentError`.

# Example
```julia
model = Model(nodes, elements, loads)
process!(model)

springs = [Spring(node1, 1000u"kN/m"), Spring(node2, [0.0u"N/m", 0.0u"N/m", 500u"kN/m"])]
add_springs!(model, springs)

solve!(model)
```
"""
function add_springs!(
    model::Union{FrameModel,Model},
    springs::Vector{Spring},
)
    # A stored spring is already in S: process! and update! put it back.
    seen = Base.IdSet{Spring}(model.springs)
    new = Spring[]
    for spring in springs
        spring in seen && continue
        push!(seen, spring)
        push!(new, spring)
    end
    isempty(new) && return model
    append!(model.springs, new)
    make_ids!(model.springs)
    model.processed || return model
    return _assemble_springs!(model, new)
end

function add_springs!(
    model::Union{ShellModel,TrussModel},
    springs::Vector{Spring},
)
    throw(ArgumentError(
        "add_springs!: grounded springs are supported on FrameModel and Model, " *
        "not $(nameof(typeof(model)))."))
end

"""
    add_springs!(model::AbstractModel, spring::Spring)

Add a single spring to a model. Convenience wrapper.
"""
add_springs!(
    model::AbstractModel,
    spring::Spring,
) = add_springs!(model, [spring])
