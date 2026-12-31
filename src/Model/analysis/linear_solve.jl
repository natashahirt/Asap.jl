# =============================================================================
# The stiffness factor a caller holds (docs/solve_plan.md §2.1, §2.3; Register A-8)
# =============================================================================
#
# `StiffnessFactor` (the type is in src/Model/model/model_common.jl, before the model
# types) is a factor of
#
#     K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]
#
# with an exact record of the state it was factored from. A write of S or of the DOF
# set bumps `model._stiffness_generation` (`_set_S!`, `_update_S_values!`,
# `_assemble_model_springs!`, `_populate_DOFs_flat!`); a factor is used only at the
# generation it was factored at, with no edit since (its edit snapshot, 0060), and is
# refactored only after a generation change. Nothing refactors on an edit: that throws.

"""
    factor_stiffness(model; geometric_stiffness = nothing, exclude_shells = false)
        -> StiffnessFactor

Factor the stiffness of a processed `model` on its solve DOFs and record the state it
was factored from (docs/solve_plan.md §2.1, §2.3).

The model's rigid links (`model.links`, proposal 0061) enter through its link reduction
`model._T`: tied slave DOFs leave the solve DOFs and K is `Gᵀ S G` on the rest (Bathe
§4.4); with nothing tied, K is `S[free, free]`. The factor keeps that `G` (`f._G`).

- `geometric_stiffness`: an `nDOFs × nDOFs` signed `K_G` added to `S` (N/m, N·m/rad);
  reduced with S, `Tᵀ(S + K_G)T` (0061 §3.2). [`refactor!`](@ref) then needs a `K_G`
  every time.
- `exclude_shells` (`Model` only): the shell stiffness is removed and the DOFs that
  only a shell touches are held (not solve DOFs).

Without `geometric_stiffness`, K is factored by Cholesky only: a K that is singular to
[`PIVOT_RTOL`](@ref) throws an [`AsapAnalysisError`](@ref) of kind `:mechanism` naming
the DOFs whose pivots fail, and one that is not positive semidefinite throws kind
`:indefinite` (Register A-10). With it, also Cholesky only (A-82, user decision 12 Dec
2026): `S + K_G` is positive definite exactly below the first elastic buckling load, so a
non-positive pivot, or one below `PIVOT_RTOL`, throws kind `:indefinite` naming the DOF
and its node (the load is at or beyond the first elastic buckling load). Throws `ArgumentError` on an unprocessed
model and, before anything is factored, when the model has an edit at the value level or
above that no `update!`/`process!` has covered (proposal 0060 §2.7: S would not hold it;
a link edit is a value-level edit). The factor stores the model's edit counts (`edits`);
its users refuse it after a later edit at those levels (load edits never change S).
"""
factor_stiffness(model::Model; geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing,
                 exclude_shells::Bool = false) =
    _factor_stiffness(model; geometric_stiffness = geometric_stiffness,
                      exclude_shells = exclude_shells)

"""
    _factor_stiffness(model; geometric_stiffness, exclude_shells, hold = Int[])
        -> StiffnessFactor

[`factor_stiffness`](@ref) with `hold`: DOFs also left out of the solve DOFs (after the
tied slaves and the held shell-only DOFs), recorded in `f._hold`. Only
[`build_condensation`](@ref) passes a non-empty `hold` (its masters), to factor the
internal block `K_II` (docs/solve_plan.md §2.1, §2.5; S8). `hold` must be ascending free
DOFs that are neither tied nor held; the caller checks that.
"""
function _factor_stiffness(model::Model;
                           geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing,
                           exclude_shells::Bool = false, hold::Vector{Int} = _NO_DOFS)
    model._processed || throw(ArgumentError(
        "factor_stiffness: the model is not processed; call process!(model) first."))
    hd = isempty(hold) ? _NO_DOFS : copy(hold)
    log = model._log
    _check_synced(log, _VALUES, "factor_stiffness")
    K, G, dofs = _solve_stiffness(model, geometric_stiffness, exclude_shells, hd)
    fact = _factor_spd(K, model, dofs, geometric_stiffness !== nothing)
    return StiffnessFactor(fact, model, _counts(log), model._stiffness_generation,
                           dofs === model._freeDOFs ? copy(dofs) : dofs,
                           G, hd, exclude_shells,
                           geometric_stiffness !== nothing, _kg_copy(nothing, geometric_stiffness),
                           K.data.colptr, K.data.rowval)
end

"""The factor's record of the K_G it solved: `nothing` without one, else a
`SparseMatrixCSC{Float64, Int}` copy of the caller's `Kg`, written into `dst` (the record
being replaced) when that has `Kg`'s pattern, so refactoring with a new K_G of the same
pattern (`solve_pdelta!`) does not allocate."""
_kg_copy(dst, ::Nothing) = nothing
function _kg_copy(dst, Kg::AbstractMatrix)
    if dst isa SparseMatrixCSC && Kg isa SparseMatrixCSC && size(dst) == size(Kg) &&
       dst.colptr == Kg.colptr && dst.rowval == Kg.rowval
        copyto!(dst.nzval, Kg.nzval)
        return dst
    end
    return Kg isa SparseMatrixCSC{Float64, Int} ? copy(Kg) : SparseMatrixCSC{Float64, Int}(sparse(Kg))
end

"""
    refactor!(f::StiffnessFactor, model; geometric_stiffness = nothing) -> f

Refactor `f` from the model's current stiffness: `G` is the model's link reduction now
(`model._T`, rebuilt by the `update!` that covered a link edit) and K as in
[`factor_stiffness`](@ref). When K's sparsity pattern equals the stored one, it is
refactored in place with `cholesky!(f._F, K; check = false)`, reusing the symbolic
analysis (the factor object is kept); otherwise it is factored afresh (a new factor
object). Either way the factor is checked as in [`factor_stiffness`](@ref) (a mechanism
or a `S + K_G` that is not positive definite throws). The
generation, the edit counts (`edits`) and the pattern are then refreshed.

Throws `ArgumentError` when `f` belongs to another model, when `geometric_stiffness`
is given for a factor built without one or missing for a factor built with one, and when
the model has an edit at the value level or above that no `update!`/`process!` has
covered (proposal 0060 §2.7).
"""
refactor!(f::StiffnessFactor, model::Model;
          geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing) =
    _refactor!(f, model, geometric_stiffness)

"""
    _refactor!(f, model, geometric_stiffness) -> f

[`refactor!`](@ref). A factor with a `hold` (a condensation's internal factor) is refactored on the same
held DOFs.
"""
function _refactor!(f::StiffnessFactor, model::Model,
                    geometric_stiffness::Union{Nothing, AbstractMatrix})
    f._model === model || throw(ArgumentError(
        "refactor!: the StiffnessFactor was factored from another model."))
    if f.has_geometric && geometric_stiffness === nothing
        throw(ArgumentError("refactor!: the factor includes a geometric stiffness; " *
                            "pass the K_G to refactor with (geometric_stiffness = …)."))
    elseif !f.has_geometric && geometric_stiffness !== nothing
        throw(ArgumentError("refactor!: the factor was built without a geometric stiffness; " *
                            "build one with factor_stiffness(model; geometric_stiffness = …)."))
    end
    model._processed || throw(ArgumentError(
        "refactor!: the model is not processed; call process!(model) first."))
    _check_synced(model._log, _VALUES, "refactor!")
    K, G, dofs = _solve_stiffness(model, geometric_stiffness, f._exclude_shells, f._hold)
    old = f._F
    # A deepcopy (generation -1) shares its factor object with the original: never
    # refactor that in place.
    inplace = f._generation >= 0 && K.data.colptr == f._colptr && K.data.rowval == f._rowval
    # Until `_record!` the factor is refused by every use (generation -1), so a throw below leaves it
    # refused (a K_G change does not bump the model's generation, so the old one would
    # still match) and the next refactor! starts afresh.
    f._generation = -1
    f._Kg = _kg_copy(f._Kg, geometric_stiffness)
    if inplace
        # Same pattern: numeric refactor on the stored symbolic analysis.
        cholesky!(old, K; check = false)
        _check_spd(old, K, model, dofs, f.has_geometric)
        return _record!(f, model, G, dofs)
    end
    f._F = _factor_spd(K, model, dofs, f.has_geometric)
    f._colptr = K.data.colptr
    f._rowval = K.data.rowval
    return _record!(f, model, G, dofs)
end

# =============================================================================
# The pure solve (docs/solve_plan.md §2.1, §2.2, §2.7): load_matrix, solve, full_displacements
# =============================================================================

"""
    load_matrix(model, f::StiffnessFactor, basis) -> Matrix{Float64}

The right-hand sides on the solve DOFs, `length(f._dofs) × length(basis)` (N, N·m): for
each basis column `j` (a vector of loads of `model`), the full-length `p_j − pf_j` is
assembled with the load kernels in load order (node loads into `p`, member loads'
`Rᵀ Teᵀ q` into `pf`) and restricted, `F[:, j] = (p_j − pf_j)[f._dofs]`, or
`(Gᵀ (p_j − pf_j))[f._dofs]` when the factor ties slaves (`G = f._G`).

Writes nothing but its output (no model field, no load cache, no thread-pool scratch).
Throws `ArgumentError` when `f` is not usable with `model` (another model, a stiffness or
DOF-set change since factoring, or an edit since factoring or one no `update!`/`process!` has covered (the edit log, 0060); see `_check_factor_use`), and when a basis load is not of `model` (its
node, element or shells are not the model's own).
"""
function load_matrix(model::Model, f::StiffnessFactor,
                     basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    _check_no_hold(f, "load_matrix")
    _check_factor_use(f, model, "load_matrix")
    for (j, loads) in enumerate(basis), load in loads
        _check_basis_load(model, load, j, "load_matrix")
    end
    dofs = f._dofs
    F = Matrix{Float64}(undef, length(dofs), length(basis))
    p = Vector{Float64}(undef, model.nDOFs)
    pf = Vector{Float64}(undef, model.nDOFs)
    buf = Vector{Float64}(undef, 12)            # member-load scratch, this call's own
    for (j, loads) in enumerate(basis)
        c = _basis_rhs!(p, pf, loads, buf, f._G)
        @inbounds for (k, d) in enumerate(dofs)
            F[k, j] = c[d]
        end
    end
    return F
end

"""
    solve_dofs(f::StiffnessFactor) -> Vector{Int}

The factor's solve DOFs in its order (0067 P10): row `k` of [`load_matrix`](@ref)`(model, f, …)`,
of [`solve`](@ref)`(f, …)` and of every array on the solve DOFs is the model's global DOF
`solve_dofs(f)[k]` (its free DOFs, less those a rigid link ties and those `exclude_shells`
holds). A copy. Throws `ArgumentError` as `solve` does when the factor is not usable (no
valid factor, an edit since factoring or pending, a stiffness or DOF-set change).
"""
function solve_dofs(f::StiffnessFactor)
    f._generation >= 0 || throw(ArgumentError(
        "solve_dofs: the StiffnessFactor holds no valid factor (a deepcopy, or a refactor! " *
        "that threw); refactor!(f, model) first."))
    model = f._model
    _check_factor_edits(f, model, _VALUES, "solve_dofs")
    f._generation == (model._stiffness_generation::Int) || throw(ArgumentError(
        "solve_dofs: the factor's model changed its stiffness or DOF set since factoring " *
        "(add_springs!); refactor!(f, model) first."))
    return copy(f._dofs)
end

"""
    load_vector(model; loads = nothing) -> Vector{Float64}

The applied load vector of `loads` (`nothing`: the model's own, `model.loads`) on all
`model.nDOFs` global DOFs (N, N·m; 0067 P10):
`p − pf` from the load kernels in load order (node loads into `p`, member loads'
fixed-end forces `Rᵀ Teᵀ q` into `pf`), as one column of [`load_matrix`](@ref) before the
rigid-link reduction `Gᵀ` and the restriction to [`solve_dofs`](@ref). Writes nothing but
its output. Throws `ArgumentError` for a model never processed, any edit not covered by an
`update!`/`process!` (the edit log, 0060), and a load not of `model`.
"""
function load_vector(model::Model; loads::Union{Nothing, AbstractVector{<:AbstractLoad}} = nothing)
    model._processed || throw(ArgumentError(
        "load_vector: the model was never processed; call process!(model) first."))
    loads === nothing && (loads = model.loads)
    _check_synced(model._log, _LOADS, "load_vector")
    for load in loads
        _check_basis_load(model, load, 1, "load_vector")
    end
    p = Vector{Float64}(undef, model.nDOFs)
    pf = Vector{Float64}(undef, model.nDOFs)
    return _basis_rhs!(p, pf, loads, Vector{Float64}(undef, 12), nothing)
end

"""
    cell_unit_basis(model, cells) -> Vector{Vector{AreaLoad}}

The per-cell unit live-load basis (Register A-17): column `c` is
`[AreaLoad(cells[c], 1.0)]`, a uniform pressure of 1 Pa (unit intensity) on the shells of
cell `c`, acting in −z (gravity) per true shell area and distributed to the shell nodes.
Columns are in the order of `cells`; pass the result to [`load_matrix`](@ref) and
[`solve`](@ref) for one factorization and one column per cell.

Which shells form a cell is the caller's (the mesher's) decision: `cells[c]` is the
vector of shell elements of cell `c`. Asap does no geometry here, so a cell's shells
should not straddle cell edges (a mesh conforming to the cells); this is not checked.

Throws `ArgumentError` naming the cell for an empty cell, a shell that is not a shell
element of `model` (as `load_matrix`), and a shell listed twice, in one cell or in two
(a shared shell would count its live load twice).
"""
function cell_unit_basis(model::Model,
                         cells::AbstractVector{<:AbstractVector{<:ShellElement}})
    _check_synced(model._log, _VALUES, "cell_unit_basis")   # 0060 §2.7
    nel = model.nFrameElements + length(model.shell_elements)
    owner = zeros(Int, nel)                     # by elementID: the cell holding the shell
    basis = Vector{Vector{AreaLoad}}(undef, length(cells))
    for (c, cell) in enumerate(cells)
        isempty(cell) && throw(ArgumentError("cell_unit_basis: cell $c has no shells."))
        load = AreaLoad(collect(cell), 1.0)
        _check_basis_load(model, load, c, "cell_unit_basis")
        for sh in cell
            i = sh.elementID
            owner[i] == 0 || throw(ArgumentError(
                "cell_unit_basis: shell (id :$(sh.id), elementID $i) of cell $c is " *
                (owner[i] == c ? "listed twice in cell $c." : "also in cell $(owner[i]).") *
                " A shell belongs to one cell."))
            owner[i] = c
        end
        basis[c] = [load]
    end
    return basis
end

"""
    _basis_rhs!(p, pf, loads, buf, G) -> Vector{Float64}

The full-length right-hand side of one basis column: `p − pf` (written into `p`) from
the load kernels in load order, or `Gᵀ (p − pf)` (a new vector) when `G` ties slaves.
A non-finite entry throws `ArgumentError` naming the load (`_throw_nonfinite_load`).
`load_matrix` restricts it to the solve DOFs; the reaction rows of `recovery_map` read
it at the restrained DOFs; `solve_condensed` takes it with `G = nothing`.
"""
function _basis_rhs!(p::Vector{Float64}, pf::Vector{Float64}, loads::AbstractVector,
                     buf::Vector{Float64}, G::Union{Nothing, SparseMatrixCSC{Float64, Int}})
    fill!(p, 0.0)
    fill!(pf, 0.0)
    _assemble_basis_column!(p, pf, loads, buf)
    p .-= pf
    all(isfinite, p) || _throw_nonfinite_load(loads, length(p), "load assembly")
    return G === nothing ? p : transpose(G) * p
end

# Function barrier: a basis column's element type is abstract.
function _assemble_basis_column!(p::Vector{Float64}, pf::Vector{Float64},
                                 loads::AbstractVector, buf::Vector{Float64})
    for load in loads
        if load isa ElementLoad
            populate_load!(pf, load, buf)
        else
            populate_load!(p, load)
        end
    end
    return nothing
end

"""
    _check_basis_load(model, load, j, who)

A basis load must be of `model` (docs/solve_plan.md §2.2, S4): a node load's node is
`model.nodes[nodeID]`, a member load's element is the model's frame element at its
`elementID`, an `AreaLoad`'s shells are the model's shell elements. Throws
`ArgumentError` naming the caller `who`, the load and the basis column (`what` `j`;
`populate_loads!` passes `"load"` and the load's place in `model.loads`, register A-32).
"""
function _check_basis_load(model::Model, load::NodeLoad, j::Int, who::String,
                           what::String = "basis column")
    _is_model_node(model, load.node) || throw(ArgumentError(
        "$who: $what $j, $(nameof(typeof(load))) :$(load.id): its node is " *
        "not a node of this model."))
    return nothing
end
function _check_basis_load(model::Model, load::ElementLoad, j::Int, who::String,
                           what::String = "basis column")
    el = load.element
    _is_model_frame_element(model, el) || throw(ArgumentError(
        "$who: $what $j, $(nameof(typeof(load))) :$(load.id): its element " *
        "(id :$(el.id)) is not a frame element of this model."))
    return nothing
end
function _check_basis_load(model::Model, load::AreaLoad, j::Int, who::String,
                           what::String = "basis column")
    k = _first_foreign_shell(model, parent(load.shells))   # barrier: `shells` is abstract
    k == 0 || throw(ArgumentError(
        "$who: $what $j, AreaLoad :$(load.id): shell (id :$(load.shells[k].id)) is " *
        "not a shell element of this model."))
    return nothing
end
"""The index of the first of `shells` that is not a shell element of `model`; 0 if none."""
function _first_foreign_shell(model::Model, shells::AbstractVector{S}) where {S}
    for (k, sh) in enumerate(shells)
        _is_model_shell(model, sh) || return k
    end
    return 0
end
_check_basis_load(::Model, load::AbstractLoad, j::Int, who::String,
                  what::String = "basis column") = throw(ArgumentError(
    "$who: $what $j: a $(nameof(typeof(load))) is not a supported load."))

function _is_model_node(model::Model, node)
    i = node.nodeID
    nodes = model.nodes
    return 1 <= i <= length(nodes) && nodes[i] === node
end
_is_model_frame_element(model::Model, el) = _is_listed(model.frame_elements, el, el.elementID)
_is_model_shell(model::Model, sh) =
    _is_listed(model.shell_elements, sh, sh.elementID - model.nFrameElements)
_is_listed(v::AbstractVector, x, i::Int) = 1 <= i <= length(v) && v[i] === x

"""
    solve(f::StiffnessFactor, F::StridedVecOrMat{Float64}) -> Vector or Matrix

`f._F \\ F`: the displacements on the solve DOFs `f._dofs` (m, rad), one column per
column of `F` (from [`load_matrix`](@ref)), by one multi-right-hand-side
back-substitution. Refuses a deepcopied factor (generation -1), a factor whose model
changed its stiffness since factoring (`add_springs!`), and one whose model was edited at
the value level or above since factoring (proposal 0060 §2.7).
"""
function solve(f::StiffnessFactor, F::StridedVecOrMat{Float64})
    f._generation >= 0 || throw(ArgumentError(
        "solve: the StiffnessFactor holds no valid factor (a deepcopy, or a refactor! " *
        "that threw); refactor!(f, model) first."))
    model = f._model
    _check_factor_edits(f, model, _VALUES, "solve")   # names the edit, so first
    f._generation == (model._stiffness_generation::Int) || throw(ArgumentError(
        "solve: the factor's model changed its stiffness or DOF set since factoring " *
        "(add_springs!); refactor!(f, model) and solve again."))
    size(F, 1) == length(f._dofs) || throw(DimensionMismatch(
        "solve: F has $(size(F, 1)) rows; the factor has $(length(f._dofs)) solve DOFs."))
    return f._F \ F
end

"""
    full_displacements(f::StiffnessFactor, U::StridedMatrix{Float64}) -> Matrix{Float64}

The displacements on every DOF, `nDOFs × size(U, 2)` (m, rad): `U` (rows `f._dofs`) padded
with zeros on the fixed (and held) DOFs, then mapped through the rigid-link map,
`G · u`, when the factor ties slaves. Throws `ArgumentError` when the factor's model
changed its stiffness or DOF set since factoring, when the model has a pending edit or one
at the value level or above since factoring (proposal 0060 §2.7), and on a factor with a
`hold` (a condensation's internal factor, whose held masters are not zero).
"""
function full_displacements(f::StiffnessFactor, U::StridedMatrix{Float64})
    _check_no_hold(f, "full_displacements")
    model = f._model
    f._generation == (model._stiffness_generation::Int) || throw(ArgumentError(
        "full_displacements: the factor's model changed its stiffness or DOF set since " *
        "factoring; refactor!(f, model) and solve again."))
    _check_factor_edits(f, model, _LOADS, "full_displacements")
    size(U, 1) == length(f._dofs) || throw(DimensionMismatch(
        "full_displacements: U has $(size(U, 1)) rows; the factor has " *
        "$(length(f._dofs)) solve DOFs."))
    return _expand(_reduction(f), U, model.nDOFs::Int)
end

"""
    _check_factor_use(f, model, who)

The use-time checks of the pure path (docs/solve_plan.md §2.3): `f` is of `model`, at the
model's stiffness generation, the model has no edit that no `update!`/`process!` has
covered, and none at the value level or above since `f` was factored (proposal 0060 §2.7,
§2.8). Throws `ArgumentError` naming the mismatch or the edit; nothing refactors here.
"""
function _check_factor_use(f::StiffnessFactor, model::Model, who::String)
    f._model === model || throw(ArgumentError(
        "$who: the StiffnessFactor was factored from another model."))
    f._generation == model._stiffness_generation || throw(ArgumentError(
        "$who: the model's stiffness or DOF set changed since factoring (generation " *
        "$(f._generation) → $(model._stiffness_generation)); refactor!(f, model) first."))
    _check_factor_edits(f, model, _LOADS, who)
    return nothing
end

"""
    _check_factor_edits(f, model, lo, who)

The model's log has no pending edit at levels `lo`–5, and none at levels 2–5 since `f`
was factored (load edits never change S; 0060 §2.8).
"""
function _check_factor_edits(f::StiffnessFactor, model::Model, lo::Int, who::String)
    log = model._log
    _check_synced(log, lo, who)
    _check_snapshot(log, f._edits, _VALUES, who, "StiffnessFactor",
                    "Call refactor!(f, model) (or factor_stiffness) and solve again.")
    return nothing
end

"""
    _check_no_hold(f, who)

The demand path and the factor's consumers refuse a factor with a non-empty `hold` (a
[`build_condensation`](@ref) internal factor, docs/solve_plan.md §2.1, S8): its solve
DOFs leave out the condensation masters, which are not supports.
"""
function _check_no_hold(f::StiffnessFactor, who::String)
    isempty(f._hold) || throw(ArgumentError(
        "$who: the StiffnessFactor is a condensation's internal factor (it holds " *
        "$(length(f._hold)) master DOFs out of its solve DOFs); use solve_condensed, or " *
        "factor_stiffness(model; …) for a factor of the whole system."))
    return nothing
end

"""
    _check_consumer_factor(f, model, who)

The checks every consumer of a caller's factor (drift participation, linear response,
the sensitivities; A-8 piece 1c) runs before using it: not a condensation's
internal factor (`_check_no_hold`), then `_check_factor_use` (of `model`, at its stiffness
generation, so a deepcopy (generation -1) or a stale factor is refused, and no edit is
pending or made since factoring (the edit log, 0060).
"""
function _check_consumer_factor(f::StiffnessFactor, model::Model, who::String)
    _check_no_hold(f, who)
    _check_factor_use(f, model, who)
    return nothing
end

"""
    _factor_spd(K::Symmetric, model, dofs, has_geometric) -> factor

The one factorisation of a [`StiffnessFactor`](@ref), Cholesky (CHOLMOD) only, never a
fallback; `dofs` are the global DOFs of K's rows.

- Without a geometric stiffness (Register A-10, Q11): a linear elastic K is symmetric
  positive semidefinite, and definite exactly when nothing is a mechanism, so a failed
  Cholesky or a pivot below [`PIVOT_RTOL`](@ref) throws (`_throw_singular`).
- With one (A-82, user decision 12 Dec 2026): `S + K_G` is positive definite exactly
  below the first elastic buckling load (K_G from compression lowers it to singular at
  λ = 1), so the same failure throws kind `:indefinite` naming the DOF where the
  elimination met the first non-positive pivot (`_throw_buckled`). The LDLᵀ/LU fallbacks
  and their e₁ residual spot-check are deleted: an indefinite `S + K_G` has no physical
  P-Δ solution, and a rigid-link, shell-excluded or held factor is `Gᵀ S G` (+ K_G) on
  its solve DOFs, positive definite by the same argument.
"""
function _factor_spd(K::Symmetric{Float64, SparseMatrixCSC{Float64, Int}},
                     model::Model, dofs::Vector{Int}, has_geometric::Bool)
    fact = cholesky(K; check = false)
    _check_spd(fact, K, model, dofs, has_geometric)
    return fact
end

"""
    _check_spd(F, K, model, dofs, has_geometric)

Throw unless K is finite and the Cholesky factor `F` of K succeeded with every pivot
above [`PIVOT_RTOL`](@ref). A non-finite entry throws `ArgumentError` naming its DOF
(`_throw_nonfinite_stiffness`): CHOLMOD can report success on NaN pivots, and a NaN
result passes every `demand ≤ capacity` comparison. Without a geometric stiffness a
failure is localised (`_throw_singular`, `_throw_mechanism`; Register A-10). With one
(K = S + K_G), a failure means the loads are at or beyond the first elastic buckling
load, and throws kind `:indefinite` naming the DOF (`_throw_buckled`; A-82).
"""
function _check_spd(F, K, model::Model, dofs::Vector{Int}, has_geometric::Bool)
    all(isfinite, K.data.nzval) || _throw_nonfinite_stiffness(K, model, dofs)
    if !issuccess(F)
        has_geometric || _throw_singular(K, model, dofs)
        _throw_buckled(F, model, dofs)
    end
    bad = _small_pivots(F, K)
    isempty(bad) && return nothing
    has_geometric || _throw_mechanism(model, dofs, bad)
    _throw_buckled(model, dofs, bad)
end

@noinline function _throw_nonfinite_stiffness(K, model::Model, dofs::Vector{Int})
    A = K.data
    k = findfirst(!isfinite, A.nzval)
    g = dofs[A.rowval[k]]
    i = findfirst(nd -> g in nd.globalID, model.nodes)
    throw(ArgumentError("factor_stiffness: the stiffness has a non-finite entry ($(A.nzval[k])) " *
        "at global DOF $g (node $i, id :$(model.nodes[i].id)); a section, material, spring, " *
        "shell or geometric-stiffness value (the axial forces it is built from) is not finite."))
end

"""
    _small_pivots(F, K) -> Vector{Int}

The rows of K (ascending) whose Cholesky pivot `d` in the successful factor `F` has
`d² < PIVOT_RTOL · K[p, p]` (`d² = 0` counted when `K[p, p] ≤ 0`), the floor
condensation's test (`_check_floor_pivots`).
"""
function _small_pivots(F::SparseArrays.CHOLMOD.Factor{Float64, Int},
                       K::Symmetric{Float64, SparseMatrixCSC{Float64, Int}})
    d = diag(F)                          # diagonal of L, in elimination order
    p = F.p
    A = K.data
    bad = Int[]
    @inbounds for j in eachindex(d)
        kd = A[p[j], p[j]]
        (kd > 0 ? d[j]^2 / kd : 0.0) < PIVOT_RTOL && push!(bad, p[j])
    end
    return sort!(bad)
end

"""
    _throw_singular(K, model, dofs)

Cholesky of K failed: find the rows of the mechanisms and throw. K is factored twice
with a diagonal shift, `δ·s` then `10δ·s` (`δ = 1e-12`, `s` the diagonal of K, or its
largest entry where an entry is zero), on one symbolic analysis, so the elimination order
is the same. A pivot of a mechanism mode is linear in the shift (d² ∝ δ), and a stable
pivot is not (d² = its unshifted value + O(δ)), so the rows whose d² grows by more than
3× are the mechanism rows: one per independent mechanism, whatever the size of the
mode. If a shifted K is still not positive definite, K is indefinite (a negative
stiffness), kind `:indefinite`.
"""
@noinline function _throw_singular(K::Symmetric{Float64, SparseMatrixCSC{Float64, Int}},
                                   model::Model, dofs::Vector{Int})
    A = K.data
    dg = diag(A)
    top = maximum(dg; init = 0.0)
    s = top > 0 ? [x > 0 ? x : top for x in dg] : ones(length(dg))
    δ = 1e-12
    F = cholesky(Symmetric(A + spdiagm(δ .* s)); check = false)
    issuccess(F) || _throw_indefinite(model)
    d1 = diag(F)
    cholesky!(F, Symmetric(A + spdiagm(10δ .* s)); check = false)
    issuccess(F) || _throw_indefinite(model)
    d2 = diag(F)
    p = F.p
    bad = sort!([p[j] for j in eachindex(d1) if d2[j]^2 > 3 * d1[j]^2])
    _throw_mechanism(model, dofs, bad)
end

@noinline _throw_indefinite(model::Model) = throw(AsapAnalysisError(:indefinite,
    "the stiffness of the $(nameof(typeof(model))) (without a geometric stiffness) is not " *
    "positive semidefinite: some element or spring has a negative stiffness. Check the " *
    "section and material values.", (;)))

const _DOF_NAMES = ("ux", "uy", "uz", "rx", "ry", "rz")

"""
    _throw_mechanism(model, dofs, rows)

Throw the `:mechanism` [`AsapAnalysisError`](@ref) for K's rows `rows` (global DOFs
`dofs[rows]`), naming each DOF's node (index in `model.nodes`, id, position) and
direction. With no row localised, the message says so.
"""
@noinline function _throw_mechanism(model::Model, dofs::Vector{Int}, rows::Vector{Int})
    gs = dofs[rows]
    nodes, ks = _dof_owners(model, gs)
    io = IOBuffer()
    print(io, "the stiffness of the $(nameof(typeof(model))) is singular: it has a mechanism ",
          "(a pivot below PIVOT_RTOL = $(PIVOT_RTOL) of its diagonal). ")
    if isempty(gs)
        print(io, "No single DOF could be localised; check supports, releases and ",
              "disconnected parts.")
    else
        print(io, length(gs), " unrestrained DOF", length(gs) == 1 ? "" : "s",
              " (one per independent mechanism): ")
        _print_dofs(io, model, gs, nodes, ks)
        print(io, ". Add a support or a restraint, or remove a release, there.")
    end
    throw(AsapAnalysisError(:mechanism, String(take!(io)),
                            (dofs = gs, nodes = nodes, local_dofs = ks)))
end

"""
    _throw_buckled(F, model, dofs)
    _throw_buckled(model, dofs, rows)

`S + K_G` is not positive definite (A-82): throw the `:indefinite`
[`AsapAnalysisError`](@ref) naming the DOF and node where the elimination met the first
non-positive pivot (from the failed factor `F`: CHOLMOD's `minor`, the failing column in
elimination order, mapped through `F.p`), or the rows whose pivots fell below
[`PIVOT_RTOL`](@ref) in a successful factor. The applied loads are at or beyond the first
elastic buckling load (λ₁ ≤ 1).
"""
@noinline function _throw_buckled(F::SparseArrays.CHOLMOD.Factor{Float64, Int},
                                  model::Model, dofs::Vector{Int})
    minor = Int(unsafe_load(pointer(F)).minor)          # 0-based, in elimination order
    _throw_buckled(model, dofs, minor < length(F.p) ? [F.p[minor + 1]] : Int[])
end

@noinline function _throw_buckled(model::Model, dofs::Vector{Int}, rows::Vector{Int})
    gs = dofs[rows]
    nodes, ks = _dof_owners(model, gs)
    io = IOBuffer()
    print(io, "the stiffness S + K_G of the $(nameof(typeof(model))) is not positive ",
          "definite: the applied loads are at or beyond the first elastic buckling load ",
          "(load factor λ₁ ≤ 1), so there is no second-order (P-Δ) solution. ")
    if isempty(gs)
        print(io, "No DOF could be localised.")
    else
        print(io, "First non-positive (or below PIVOT_RTOL = $(PIVOT_RTOL)) pivot at ")
        _print_dofs(io, model, gs, nodes, ks)
        print(io, ".")
    end
    print(io, " Check the buckling load factors (solve_buckling!).")
    throw(AsapAnalysisError(:indefinite, String(take!(io)),
                            (dofs = gs, nodes = nodes, local_dofs = ks)))
end

"""The node (index in `model.nodes`) and local direction (1–6) of each global DOF in `gs`."""
function _dof_owners(model::Model, gs::Vector{Int})
    owner = Dict{Int, Tuple{Int, Int}}()         # error path only: global DOF => (node, k)
    for (i, nd) in enumerate(model.nodes), (k, g) in enumerate(nd.globalID)
        owner[g] = (i, k)
    end
    return [owner[g][1] for g in gs], [owner[g][2] for g in gs]
end

"""Print the DOFs `gs` as "ux of node i (id :…, at … m; global DOF g)", at most 20."""
function _print_dofs(io::IO, model::Model, gs, nodes, ks)
    for (m, g) in enumerate(gs)
        m > 20 && (print(io, "… and $(length(gs) - 20) more"); break)
        nd = model.nodes[nodes[m]]
        print(io, m > 1 ? "; " : "", _DOF_NAMES[ks[m]], " of node ", nodes[m], " (id :",
              nd.id, ", at ", nd.position, " m; global DOF ", g, ")")
    end
end

"""
    _solve_stiffness(model, geometric_stiffness, exclude_shells, hold) -> (K, G, dofs)

The matrix a [`StiffnessFactor`](@ref) factors, with the same operations as the solves
it serves: `Symmetric(S[free, free])` with nothing tied (`model._T === nothing`),
`Symmetric((Gᵀ S G)[dofs, dofs])` with the model's link reduction `G = model._T.G`
(proposal 0061 §3.1), the shell subtraction and `K_G` as in `solve(model, cases; …)`.
`hold` (a condensation's masters) leaves the solve DOFs last, so `K` is the internal
block `K_II` in the order `build_condensation` partitions the retained DOFs; with an
empty `hold`, `K` is the whole retained block that `build_condensation` splits.
"""
@inline function _solve_stiffness(model::Model,
                          geometric_stiffness::Union{Nothing, AbstractMatrix},
                          exclude_shells::Bool, hold::Vector{Int})
    T = model._T
    G = T === nothing ? nothing : T.G
    dependent = T === nothing ? _NO_DOFS : T.dependent
    S = model.S
    held = _NO_DOFS
    if exclude_shells
        S, held = _exclude_shells(S, model.frame_elements, model.shell_elements, dependent)
    end
    if geometric_stiffness !== nothing
        size(geometric_stiffness) == size(S) || throw(DimensionMismatch(
            "geometric_stiffness is $(size(geometric_stiffness)); the model has $(size(S))."))
        S = S + sparse(geometric_stiffness)    # reduced with S below: TᵀK_G T (0061 §3.2)
    end
    if G === nothing
        # Nothing tied or held: `model._freeDOFs` itself (`_factor_stiffness` copies it).
        dofs = isempty(held) && isempty(hold) ? model._freeDOFs :
                                                setdiff(model._freeDOFs, held, hold)
        return Symmetric(S[dofs, dofs]), G, dofs
    end
    Sc = transpose(G) * S * G
    dofs = isempty(held) && isempty(hold) ? setdiff(model._freeDOFs, dependent) :
                                            setdiff(model._freeDOFs, dependent, held, hold)
    return Symmetric(Sc[dofs, dofs]), G, dofs
end

# A shared empty vector, read only: `_solve_stiffness` starts from `_NO_DOFS`.
const _NO_DOFS = Int[]

"""`S` without the shell stiffness, and the DOFs only a shell touches that are not tied
slaves (held), as `solve(model, cases; exclude_shells = true)` builds them; one
function barrier over a Model's element vectors."""
function _exclude_shells(S::SparseMatrixCSC{Float64, Int}, frames::AbstractVector{F},
                         shells::AbstractVector{Sh}, dependent::Vector{Int}) where {F, Sh}
    isempty(shells) || (S = S - assemble_stiffness(shells, size(S, 1)))
    return S, setdiff(_shell_only_dofs(frames, shells), dependent)
end

"""Refresh `f` after a refactor (the pattern is set by the caller): the generation, the
model's edit counts (0060 §2.8), the solve DOFs and `G`. `dofs === model._freeDOFs`
(nothing tied or held) stores a copy of the free DOFs as the solve DOFs, refilling the
factor's own vector in place when its length still fits."""
function _record!(f::StiffnessFactor, model::Model,
                  G::Union{Nothing, SparseMatrixCSC{Float64, Int}}, dofs::Vector{Int})
    f._generation = model._stiffness_generation
    f._edits = _counts(model._log)
    if dofs !== model._freeDOFs
        f._dofs = dofs
    elseif length(f._dofs) == length(dofs)
        copyto!(f._dofs, dofs)                # the factor's own vector, refilled in place
    else
        f._dofs = copy(dofs)
    end
    f._G = G
    return f
end

