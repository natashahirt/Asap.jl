# =============================================================================
# Spring Element Support
# =============================================================================

"""
    populate_globalID!(spring::Spring)

Set the global DOF indices for a spring element based on its attached node: the
spring holds its node's `globalID` vector itself (`===`).
"""
function populate_globalID!(spring::Spring)
    spring.globalID = spring.node.globalID
end

"""
    make_ids!(springs::AbstractVector{Spring})

Number `springs` 1, 2, … in order. Called on the whole of `model.springs`, so
every stored spring has a unique `elementID`.
"""
function make_ids!(springs::AbstractVector{Spring})
    for (i, spring) in enumerate(springs)
        spring.elementID = i
    end
end

"""
Add every stored spring into `model.S` (each spring's `stiffness` on the diagonal at
its node's DOFs) and bump the stiffness generation. Called right after the element part of S is assembled.

A spring sits on its node's own DOFs, which elements already store, so the
sparsity pattern usually holds, and the next solve refactors numerically, reusing
the symbolic analysis (`refactor!` compares the pattern). A spring that adds a
stored entry changes the pattern: the scatter map is dropped and the next solve
factors afresh. A spring object stored twice (`===`, pushed into `model.springs`
directly) throws, naming it: it would be assembled twice (O(n²) over the springs).
A spring whose node is not in `model.nodes` throws, naming it, before anything is
added: its node's `globalID` would name DOFs of another model (register A-51(a)).
"""
function _assemble_model_springs!(model::Model)
    springs = model.springs
    for i in eachindex(springs), j in 1:(i - 1)
        springs[j] === springs[i] && throw(ArgumentError("model.springs holds spring " *
            "$j (id :$(springs[i].id)) again at $i: each spring is stored once (add " *
            "springs with add_springs!, which skips stored ones)."))
    end
    for spring in springs
        _check_element_nodes(model, spring, (spring.node,))   # A-51(a)
    end
    isempty(springs) && return model
    make_ids!(springs)
    S = model.S
    n_before = nnz(S)
    for spring in springs
        populate_globalID!(spring)
        g, k = spring.globalID, spring.stiffness
        for j in 1:6
            S[g[j], g[j]] += k[j]
        end
    end
    nnz(S) == n_before || (model._scatter = nothing)
    model._stiffness_generation += 1
    return model
end

"""
    add_springs!(model::Model, springs::AbstractVector{Spring})

Add grounded springs to a model. Springs add diagonal stiffness terms at their
attached nodes' DOFs.

A model stores its springs in `model.springs`. `process!` and
every `update!` that rebuilds `S` add the stored springs back, so a spring is
added once and stays. Only springs not already stored (by `===`) are stored;
adding a stored spring again does nothing. On a processed model the spring part
of `S` is then rebuilt in full from the elements' `K` and every stored spring's
current `stiffness`; it throws, naming the edit, if the processed model has an edit no
`update!` has covered yet (proposal 0060 §2.4). The solved state (`model.u`, forces) and
every factor built before it are then stale until a new solve and `refactor!`. Before
`process!` the springs are only stored. To remove springs or change the set, edit
`model.springs` and call `update!` (or `process!`):

```julia
empty!(model.springs)
update!(model; values_only = true)   # S without springs
add_springs!(model, active)          # S with the new set
```

# Example
```julia
model = Model(nodes, elements, loads)
process!(model)

springs = [Spring(node1; kx = 1e6, ky = 1e6, kz = 1e6), Spring(node2; kz = 5e5)]   # N/m
add_springs!(model, springs)

f = factor_stiffness(model)   # S with the springs
```
"""
function add_springs!(model::Model, springs::AbstractVector{Spring})
    # A stored spring is already in S: process! and update! put it back.
    seen = Base.IdSet{Spring}(model.springs)
    new = Spring[]
    for spring in springs
        spring in seen && continue
        push!(seen, spring)
        push!(new, spring)
    end
    isempty(new) && return model
    # It writes S's spring part from the elements' stored K, so a processed model must have
    # no pending edit; it marks nothing and syncs nothing (0060 §2.4).
    if model._processed
        _check_synced(model._log, _LOADS, "add_springs!")
        for spring in new          # before anything is stored: a refused spring is not kept
            _check_element_nodes(model, spring, (spring.node,))   # A-51(a)
        end
    end
    for spring in new
        _own_entry!(model._log, spring)
    end
    append!(parent(model.springs), new)
    make_ids!(model.springs)
    model._processed || return model
    _update_S_values!(model)                      # the elements, then every stored spring
    model._u_generation = typemin(Int)            # u is of the old S: solve again (0060 §2.7a)
    return model
end

"""
    add_springs!(model::Model, spring::Spring)

Add a single spring to a model. Convenience wrapper.
"""
add_springs!(model::Model, spring::Spring) = add_springs!(model, [spring])
