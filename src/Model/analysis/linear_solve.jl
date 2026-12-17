# =============================================================================
# The stiffness factor a caller holds (docs/solve_plan.md §2.1, §2.3; Register A-8)
# =============================================================================
#
# `StiffnessFactor` (the type is in src/Model/model/model_common.jl, before the model
# types, whose `_factor` slot holds one) is a factor of
#
#     K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]
#
# with an exact record of the state it was factored from. A write of S or of the DOF
# set bumps `model._stiffness_generation` (`_set_S!`, `_update_S_values!`,
# `_assemble_model_springs!`, `_populate_DOFs_flat!`); a factor is used only at the
# generation it was factored at, after the record matches, and is refactored only
# after a generation change. Nothing refactors on a record mismatch: that throws.

"""
    factor_stiffness(model; links = RigidLink[], geometric_stiffness = nothing,
                     exclude_shells = false) -> StiffnessFactor

Factor the stiffness of a processed `model` on its solve DOFs and record the state it
was factored from (docs/solve_plan.md §2.1, §2.3).

- `links`: rigid links. Tied slave DOFs leave the solve DOFs and K is `Gᵀ S G` on the
  rest (Bathe §4.4), as `solve!(model, links)` does; with nothing tied, `G` is
  skipped and K is `S[free, free]`.
- `geometric_stiffness`: an `nDOFs × nDOFs` signed `K_G` added to `S` (N/m, N·m/rad);
  it must have no term on a tied slave DOF. [`refactor!`](@ref) then needs a `K_G`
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
model and, before anything is factored, on element geometry that differs from the nodes
(`_check_geometry`: a node moved without `update!`/`process!`, or
`update!(; values_only = true)` after a move, or an edited `Ψ`).
"""
factor_stiffness(model::Model; links::AbstractVector = _NO_LINKS,
                 geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing,
                 exclude_shells::Bool = false) =
    _factor_stiffness(model; links = links, geometric_stiffness = geometric_stiffness,
                      exclude_shells = exclude_shells)

"""
    _factor_stiffness(model; links, geometric_stiffness, exclude_shells, hold = Int[])
        -> StiffnessFactor

[`factor_stiffness`](@ref) with `hold`: DOFs also left out of the solve DOFs (after the
tied slaves and the held shell-only DOFs), recorded in `f.hold`. Only
[`build_condensation`](@ref) passes a non-empty `hold` (its masters), to factor the
internal block `K_II` (docs/solve_plan.md §2.1, §2.5; S8). `hold` must be ascending free
DOFs that are neither tied nor held; the caller checks that.
"""
function _factor_stiffness(model::Model; links::AbstractVector = _NO_LINKS,
                           geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing,
                           exclude_shells::Bool = false, hold::Vector{Int} = _NO_DOFS)
    model.processed || throw(ArgumentError(
        "factor_stiffness: the model is not processed; call process!(model) first."))
    ls = isempty(links) ? _NO_LINKS : RigidLink[l for l in links]
    hd = isempty(hold) ? _NO_DOFS : copy(hold)
    _check_geometry(model)
    _check_springs_assembled(model)
    K, G, dofs = _solve_stiffness(model, ls, geometric_stiffness, exclude_shells, hd)
    fact = _factor_spd(K, model, dofs, geometric_stiffness !== nothing)
    free = copy(model.freeDOFs)
    secs, eccs = _frame_record!(_NO_SECTIONS, _NO_ECCENTRICITIES, model)
    return StiffnessFactor(fact, model, _node_positions!(_NO_POSITIONS, model),
                           _spring_record!(_NO_SPRING_K, model), secs, eccs,
                           model._stiffness_generation,
                           free, dofs === model.freeDOFs ? free : dofs,
                           ls, _link_state!(_NO_LINK_STATE, ls), G, hd, exclude_shells,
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

Refactor `f` from the model's current stiffness: `G` is rebuilt from `f.links` and K as
in [`factor_stiffness`](@ref). When K's sparsity pattern equals the stored one, it is
refactored in place with `cholesky!(f.factor, K; check = false)`, reusing the symbolic
analysis (the factor object is kept); otherwise it is factored afresh (a new factor
object). Either way the factor is checked as in [`factor_stiffness`](@ref) (a mechanism
or a `S + K_G` that is not positive definite throws). The
record (generation, free DOFs, positions, springs, links, pattern) is then refreshed.

Throws `ArgumentError` when `f` belongs to another model, when `geometric_stiffness`
is given for a factor built without one or missing for a factor built with one, when
the generation is unchanged but the record differs (nothing refactors on a record
mismatch), and on stale element geometry (`_check_geometry`).
"""
refactor!(f::StiffnessFactor, model::Model;
          geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing) =
    _refactor!(f, model, geometric_stiffness, true)

"""
    _refactor!(f, model, geometric_stiffness, reuse::Bool) -> f

[`refactor!`](@ref) (`reuse = true`). With `reuse = false` it factors afresh (no
symbolic reuse) and the record is not checked first, as a fresh
[`factor_stiffness`](@ref) would do; the record arrays of `f` are refilled in place.
A factor with a `hold` (a condensation's internal factor) is refactored on the same
held DOFs.
"""
function _refactor!(f::StiffnessFactor, model::Model,
                    geometric_stiffness::Union{Nothing, AbstractMatrix}, reuse::Bool)
    f.model === model || throw(ArgumentError(
        "refactor!: the StiffnessFactor was factored from another model."))
    if f.has_geometric && geometric_stiffness === nothing
        throw(ArgumentError("refactor!: the factor includes a geometric stiffness; " *
                            "pass the K_G to refactor with (geometric_stiffness = …)."))
    elseif !f.has_geometric && geometric_stiffness !== nothing
        throw(ArgumentError("refactor!: the factor was built without a geometric stiffness; " *
                            "build one with factor_stiffness(model; geometric_stiffness = …)."))
    end
    model.processed || throw(ArgumentError(
        "refactor!: the model is not processed; call process!(model) first."))
    reuse && f.generation == model._stiffness_generation && _check_factor_state(f, model)
    _check_geometry(model)
    _check_springs_assembled(model)
    K, G, dofs = _solve_stiffness(model, f.links, geometric_stiffness, f.exclude_shells, f.hold)
    old = f.factor
    # A deepcopy (generation -1) shares its factor object with the original: never
    # refactor that in place.
    inplace = reuse && f.generation >= 0 && K.data.colptr == f.colptr && K.data.rowval == f.rowval
    # Until `_record!` the factor is refused by every use, so a throw below leaves it
    # refused (a K_G change does not bump the model's generation, so the old one would
    # still match) and the next refactor! starts afresh.
    f.generation = -1
    f.Kg = _kg_copy(f.Kg, geometric_stiffness)
    if inplace
        # Same pattern: numeric refactor on the stored symbolic analysis.
        cholesky!(old, K; check = false)
        _check_spd(old, K, model, dofs, f.has_geometric)
        return _record!(f, model, G, dofs)
    end
    f.factor = _factor_spd(K, model, dofs, f.has_geometric)
    f.colptr = K.data.colptr
    f.rowval = K.data.rowval
    return _record!(f, model, G, dofs)
end

# =============================================================================
# The pure solve (docs/solve_plan.md §2.1, §2.2, §2.7): load_matrix, solve, full_displacements
# =============================================================================

"""
    load_matrix(model, f::StiffnessFactor, basis) -> Matrix{Float64}

The right-hand sides on the solve DOFs, `length(f.dofs) × length(basis)` (N, N·m): for
each basis column `j` (a vector of loads of `model`), the full-length `p_j − pf_j` is
assembled with the load kernels in load order (node loads into `p`, member loads'
`Rᵀ Teᵀ q` into `pf`) and restricted, `F[:, j] = (p_j − pf_j)[f.dofs]`, or
`(Gᵀ (p_j − pf_j))[f.dofs]` when the factor ties slaves (`G = f.G`).

Writes nothing but its output (no model field, no load cache, no thread-pool scratch).
Throws `ArgumentError` when `f` is not usable with `model` (another model, a stiffness or
DOF-set change since factoring, or a record mismatch: a moved node, an edited spring, a
changed link; see `_check_factor_use`), and when a basis load is not of `model` (its
node, element or shells are not the model's own).
"""
function load_matrix(model::Model, f::StiffnessFactor,
                     basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    _check_no_hold(f, "load_matrix")
    _check_factor_use(f, model, "load_matrix")
    for (j, loads) in enumerate(basis), load in loads
        _check_basis_load(model, load, j, "load_matrix")
    end
    dofs = f.dofs
    F = Matrix{Float64}(undef, length(dofs), length(basis))
    p = Vector{Float64}(undef, model.nDOFs)
    pf = Vector{Float64}(undef, model.nDOFs)
    buf = Vector{Float64}(undef, 12)            # member-load scratch, this call's own
    for (j, loads) in enumerate(basis)
        c = _basis_rhs!(p, pf, loads, buf, f.G)
        @inbounds for (k, d) in enumerate(dofs)
            F[k, j] = c[d]
        end
    end
    return F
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
`ArgumentError` naming the caller `who`, the load and the basis column.
"""
function _check_basis_load(model::Model, load::NodeLoad, j::Int, who::String)
    _is_model_node(model, load.node) || throw(ArgumentError(
        "$who: basis column $j, $(nameof(typeof(load))) :$(load.id): its node is " *
        "not a node of this model."))
    return nothing
end
function _check_basis_load(model::Model, load::ElementLoad, j::Int, who::String)
    el = load.element
    _is_model_frame_element(model, el) || throw(ArgumentError(
        "$who: basis column $j, $(nameof(typeof(load))) :$(load.id): its element " *
        "(id :$(el.id)) is not a frame element of this model."))
    return nothing
end
function _check_basis_load(model::Model, load::AreaLoad, j::Int, who::String)
    for sh in load.shells
        _is_model_shell(model, sh) || throw(ArgumentError(
            "$who: basis column $j, AreaLoad :$(load.id): shell (id :$(sh.id)) is " *
            "not a shell element of this model."))
    end
    return nothing
end
_check_basis_load(::Model, load::AbstractLoad, j::Int, who::String) = throw(ArgumentError(
    "$who: basis column $j: a $(nameof(typeof(load))) is not a supported load."))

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

`f.factor \\ F`: the displacements on the solve DOFs `f.dofs` (m, rad), one column per
column of `F` (from [`load_matrix`](@ref)), by one multi-right-hand-side
back-substitution. Reads only `f.factor`; refuses a deepcopied factor (generation -1).
"""
function solve(f::StiffnessFactor, F::StridedVecOrMat{Float64})
    f.generation >= 0 || throw(ArgumentError(
        "solve: the StiffnessFactor holds no valid factor (a deepcopy, or a refactor! " *
        "that threw); refactor!(f, model) first."))
    size(F, 1) == length(f.dofs) || throw(DimensionMismatch(
        "solve: F has $(size(F, 1)) rows; the factor has $(length(f.dofs)) solve DOFs."))
    return f.factor \ F
end

"""
    full_displacements(f::StiffnessFactor, U::StridedMatrix{Float64}) -> Matrix{Float64}

The displacements on every DOF, `nDOFs × size(U, 2)` (m, rad): `U` (rows `f.dofs`) padded
with zeros on the fixed (and held) DOFs, then mapped through the rigid-link map,
`G · u`, when the factor ties slaves. Throws `ArgumentError` when the factor's model
changed its stiffness or DOF set since factoring, and on a factor with a `hold` (a
condensation's internal factor, whose held masters are not zero).
"""
function full_displacements(f::StiffnessFactor, U::StridedMatrix{Float64})
    _check_no_hold(f, "full_displacements")
    model = f.model::Model                      # `Any` field: assert the model type
    f.generation == (model._stiffness_generation::Int) || throw(ArgumentError(
        "full_displacements: the factor's model changed its stiffness or DOF set since " *
        "factoring; refactor!(f, model) and solve again."))
    size(U, 1) == length(f.dofs) || throw(DimensionMismatch(
        "full_displacements: U has $(size(U, 1)) rows; the factor has " *
        "$(length(f.dofs)) solve DOFs."))
    X = zeros(model.nDOFs::Int, size(U, 2))
    X[f.dofs, :] = U
    G = f.G
    return G === nothing ? X : G * X
end

"""
    _check_factor_use(f, model, who)

The use-time checks of the pure path (docs/solve_plan.md §2.3): `f` is of `model`, at the
model's stiffness generation, and its record matches the model (`_check_factor_state`).
Throws `ArgumentError` naming the mismatch; nothing refactors here.
"""
function _check_factor_use(f::StiffnessFactor, model::Model, who::String)
    f.model === model || throw(ArgumentError(
        "$who: the StiffnessFactor was factored from another model."))
    f.generation == model._stiffness_generation || throw(ArgumentError(
        "$who: the model's stiffness or DOF set changed since factoring (generation " *
        "$(f.generation) → $(model._stiffness_generation)); refactor!(f, model) first."))
    _check_factor_state(f, model)
    return nothing
end

"""Whether a factor's links `a` are the links `b`: the same objects, in order."""
function _same_links(a::Vector{RigidLink}, b::AbstractVector)
    length(a) == length(b) || return false
    for i in eachindex(a, b)
        a[i] === b[i] || return false
    end
    return true
end

"""
    _check_no_hold(f, who)

The demand path and the factor's consumers refuse a factor with a non-empty `hold` (a
[`build_condensation`](@ref) internal factor, docs/solve_plan.md §2.1, S8): its solve
DOFs leave out the condensation masters, which are not supports.
"""
function _check_no_hold(f::StiffnessFactor, who::String)
    isempty(f.hold) || throw(ArgumentError(
        "$who: the StiffnessFactor is a condensation's internal factor (it holds " *
        "$(length(f.hold)) master DOFs out of its solve DOFs); use solve_condensed, or " *
        "factor_stiffness(model; …) for a factor of the whole system."))
    return nothing
end

"""
    _check_consumer_factor(f, model, who)

The checks every consumer of a caller's factor (drift participation, linear response,
the sensitivities; A-8 piece 1c) runs before using it: not a condensation's
internal factor (`_check_no_hold`), then `_check_factor_use` (of `model`, at its stiffness
generation, so a deepcopy (generation -1) or a stale factor is refused, and its record
(free DOFs, node positions, springs, frame sections and eccentricities, links) matches).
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
    _solve_stiffness(model, links, geometric_stiffness, exclude_shells, hold) -> (K, G, dofs)

The matrix a [`StiffnessFactor`](@ref) factors, with the same operations as the solves
it serves: `Symmetric(S[free, free])` with nothing tied (the model-path solve),
`Symmetric((Gᵀ S G)[dofs, dofs])` with ties (`solve!(model, links)`), the
shell subtraction and `K_G` as in `solve(model, cases, links; …)`. `hold` (a
condensation's masters) leaves the solve DOFs last, so `K` is the internal block `K_II`
in the order `build_condensation` partitions the retained DOFs.
"""
@inline function _solve_stiffness(model::Model, links::Vector{RigidLink},
                          geometric_stiffness::Union{Nothing, AbstractMatrix},
                          exclude_shells::Bool, hold::Vector{Int})
    G = nothing
    dependent = _NO_DOFS
    if !isempty(links)
        G0, dependent = _build_rigidlink_reduction(model, links)
        isempty(dependent) || (G = G0)
    end
    S = model.S
    held = _NO_DOFS
    if exclude_shells
        S, held = _exclude_shells(S, model.frame_elements, model.shell_elements, dependent)
    end
    if geometric_stiffness !== nothing
        size(geometric_stiffness) == size(S) || throw(DimensionMismatch(
            "geometric_stiffness is $(size(geometric_stiffness)); the model has $(size(S))."))
        Kg = sparse(geometric_stiffness)
        depset = Set(dependent)
        rows = rowvals(Kg)
        vals = nonzeros(Kg)
        for k in eachindex(rows)
            (vals[k] != 0 && rows[k] in depset) && throw(ArgumentError(
                "geometric_stiffness has terms on tied slave DOF $(rows[k]). " *
                "Put story terms on the master."))
        end
        S = S + Kg
    end
    if G === nothing
        # Nothing tied or held: `model.freeDOFs` itself (the record copies it).
        dofs = isempty(held) && isempty(hold) ? model.freeDOFs :
                                                setdiff(model.freeDOFs, held, hold)
        return Symmetric(S[dofs, dofs]), G, dofs
    end
    Sc = transpose(G) * S * G
    dofs = isempty(held) && isempty(hold) ? setdiff(model.freeDOFs, dependent) :
                                            setdiff(model.freeDOFs, dependent, held, hold)
    return Symmetric(Sc[dofs, dofs]), G, dofs
end

# Shared empty records, read only: `_solve_stiffness` starts from `_NO_DOFS`; a factor
# with no links holds `_NO_LINKS` and `_NO_LINK_STATE`, and with no springs
# `_NO_SPRING_K`; the record writers fill a buffer in place only when it already has the
# needed (non-zero) length, and allocate otherwise, so these are never written.
const _NO_DOFS = Int[]
const _NO_LINKS = RigidLink[]
const _NO_LINK_STATE = _LinkState[]
const _NO_SPRING_K = Float64[]
const _NO_POSITIONS = NTuple{3, Float64}[]
const _NO_SECTIONS = Section[]
const _NO_ECCENTRICITIES = NTuple{4, Float64}[]

"""`S` without the shell stiffness, and the DOFs only a shell touches that are not tied
slaves (held), as `solve(model, cases, links; exclude_shells = true)` builds them; one
function barrier over a Model's element vectors."""
function _exclude_shells(S::SparseMatrixCSC{Float64, Int}, frames::AbstractVector{F},
                         shells::AbstractVector{Sh}, dependent::Vector{Int}) where {F, Sh}
    isempty(shells) || (S = S - assemble_stiffness(shells, size(S, 1)))
    return S, setdiff(_shell_only_dofs(frames, shells), dependent)
end

"""Refresh `f`'s record after a refactor (the pattern is set by the caller), refilling
its arrays in place when their sizes still fit. `dofs === model.freeDOFs` (nothing tied
or held) stores the copied free DOFs as the solve DOFs."""
function _record!(f::StiffnessFactor, model::Model,
                  G::Union{Nothing, SparseMatrixCSC{Float64, Int}}, dofs::Vector{Int})
    f.positions = _node_positions!(f.positions, model)
    f.spring_k = _spring_record!(f.spring_k, model)
    f.sections, f.eccentricities = _frame_record!(f.sections, f.eccentricities, model)
    f.generation = model._stiffness_generation
    free = model.freeDOFs
    if length(f.free) == length(free)
        copyto!(f.free, free)
    else
        f.free = copy(free)
    end
    f.dofs = dofs === free ? f.free : dofs
    f.link_state = _link_state!(f.link_state, f.links)
    f.G = G
    return f
end

"""Every node position of the model, written into `buf` when it has the node count
(a fresh vector otherwise)."""
function _node_positions!(buf::Vector{NTuple{3, Float64}}, model::Model)
    nodes = model.nodes
    length(buf) == length(nodes) || (buf = Vector{NTuple{3, Float64}}(undef, length(nodes)))
    for i in eachindex(nodes)
        buf[i] = nodes[i].position
    end
    return buf
end

"""Every frame element's `section` and `eccentricity` (user decision, 5 Dec 2026: a
section or eccentricity assigned without `update!` must throw), written into `secs` and
`eccs` when they have the frame-element count (fresh vectors otherwise)."""
function _frame_record!(secs::Vector{Section}, eccs::Vector{NTuple{4, Float64}},
                        model::Model)
    elements = model.frame_elements
    n = length(elements)
    length(secs) == n || (secs = Vector{Section}(undef, n))
    length(eccs) == n || (eccs = Vector{NTuple{4, Float64}}(undef, n))
    _fill_frame_record!(secs, eccs, elements)
    return secs, eccs
end

# Function barrier over the frame-element vector: the loop is compiled for its element
# type when the caller holds the model abstractly (`Model` without parameters). Returns
# `nothing`, so nothing is boxed across the call.
function _fill_frame_record!(secs::Vector{Section}, eccs::Vector{NTuple{4, Float64}},
                             elements::AbstractVector{E}) where {E}
    for i in eachindex(elements, secs, eccs)
        el = elements[i]
        el isa Element || _not_an_element(i)
        secs[i] = el.section
        eccs[i] = el.eccentricity
    end
    return nothing
end

"""A processed model's frame elements are `Element`s; anything else throws, naming the
position."""
@noinline _not_an_element(i::Int) = throw(ArgumentError(
    "StiffnessFactor: frame element $i is not an Element; process! the model first."))

"""Per link (master, slave, release), written into
`buf` when it has the link count (a fresh vector otherwise)."""
function _link_state!(buf::Vector{_LinkState}, links::Vector{RigidLink})
    length(buf) == length(links) || (buf = Vector{_LinkState}(undef, length(links)))
    for (k, l) in enumerate(links)
        buf[k] = (l.nodeA, l.nodeB, l.release)
    end
    return buf
end

"""`spring.stiffness` of every spring of the model, concatenated, written into `buf` when
it has that length (a fresh vector otherwise)."""
function _spring_record!(buf::Vector{Float64}, model::Model)
    springs = model.springs
    n = 0
    for s in springs
        n += length(s.stiffness)
    end
    length(buf) == n || (buf = Vector{Float64}(undef, n))
    k = 0
    for s in springs, x in s.stiffness
        buf[k += 1] = x
    end
    return buf
end

"""
    _check_factor_state(f, model)

The use-time record check at an unchanged generation (docs/solve_plan.md §2.3): the
free DOFs, every node position, every spring's `stiffness`,
every frame element's `section` and `eccentricity` (`===`; user decision 5 Dec 2026),
and every link's master, slave and release equal the record exactly (link nodes are
model nodes, `_check_link_nodes`, so their positions are among the node positions).
Throws `ArgumentError` naming the first mismatch (`_factor_state_mismatch`).
"""
function _check_factor_state(f::StiffnessFactor, model::Model)
    msg = _factor_state_mismatch(f, model)
    msg === nothing || throw(ArgumentError(msg))
    return nothing
end

"""The first difference between `f`'s record and `model`, as a message, or `nothing`."""
function _factor_state_mismatch(f::StiffnessFactor, model::Model)
    f.free == model.freeDOFs || return "StiffnessFactor: the model's free DOFs differ " *
        "from those factored (a fixity changed without process!/update!): re-process the model."
    nodes = model.nodes
    length(nodes) == length(f.positions) || return "StiffnessFactor: the model has " *
        "$(length(nodes)) nodes, the factor recorded $(length(f.positions)): re-process the model."
    for i in eachindex(nodes)
        nodes[i].position == f.positions[i] || return "StiffnessFactor: node $i moved " *
            "since factoring ($(f.positions[i]) → $(nodes[i].position)) without " *
            "update!(model) or process!(model)."
    end
    msg = _spring_record_mismatch(f, model)
    msg === nothing || return msg
    msg = _frame_record_mismatch(f, model)
    msg === nothing || return msg
    for (k, l) in enumerate(f.links)
        st = f.link_state[k]
        (l.nodeA === st[1] && l.nodeB === st[2]) || return "StiffnessFactor: rigid link " *
            "$k (id :$(l.id)) has a different master or slave node than when factored."
        l.release == st[3] || return "StiffnessFactor: rigid link $k (id :$(l.id)) " *
            "release changed since factoring ($(st[3]) → $(l.release))."
    end
    return nothing
end

_frame_record_mismatch(f::StiffnessFactor, model::Model) =
    _frame_record_mismatch(f.sections, f.eccentricities, model.frame_elements)
# Function barrier over the frame-element field, as `_fill_frame_record!`.
function _frame_record_mismatch(secs::Vector{Section}, eccs::Vector{NTuple{4, Float64}},
                                elements::AbstractVector{E}) where {E}
    length(elements) == length(secs) || return "StiffnessFactor: the model has " *
        "$(length(elements)) frame elements, the factor recorded $(length(secs)): " *
        "re-process the model."
    for i in eachindex(elements, secs, eccs)
        el = elements[i]
        el isa Element || _not_an_element(i)
        el.section === secs[i] || return "StiffnessFactor: frame element $i (id :$(el.id)) " *
            "was given another section since factoring without update!(model) or " *
            "process!(model), so S does not hold it."
        el.eccentricity === eccs[i] || return "StiffnessFactor: frame element $i " *
            "(id :$(el.id)) was given another eccentricity since factoring " *
            "($(eccs[i]) → $(el.eccentricity)) without update!(model) or process!(model), " *
            "so S does not hold it."
    end
    return nothing
end

_spring_record_mismatch(f::StiffnessFactor, model::Model) =
    _spring_record_mismatch(f.spring_k, model, "factoring")

"""The first spring whose `stiffness` differs from the record `rec` (a `_spring_record!`
vector, written at `since`), or that is not at the DOFs it was assembled at, as a message
naming the spring, or `nothing`. A spring assembled into S holds its node's `globalID`
vector itself (`populate_globalID!`), so `s.globalID !== s.node.globalID` is a spring
stored or given another node since, or a node renumbered since; the node must also be
this model's (a spring assembled in another model; register A-51).
Allocates only the message."""
function _spring_record_mismatch(rec::Vector{Float64}, model::Model,
                                 since::String)
    k = 0
    for (i, s) in enumerate(model.springs)
        n = length(s.stiffness)
        k + n <= length(rec) || return _springs_changed(since)
        (s.globalID === s.node.globalID && _is_model_node(model, s.node)) || return "StiffnessFactor: spring $i " *
            "(id :$(s.id)) is not the spring S holds at its node's DOFs (stored, given " *
            "another node, or its node renumbered since $since) without update!(model) " *
            "or process!(model)."
        for j in 1:n
            s.stiffness[j] == rec[k + j] || return "StiffnessFactor: spring $i (id :$(s.id)) " *
                "stiffness[$j] (DOF $j of its node) changed since $since without " *
                "update!(model) or process!(model), so S does not hold it."
        end
        k += n
    end
    return k == length(rec) ? nothing : _springs_changed(since)
end

_springs_changed(since::String) = "StiffnessFactor: the model's springs (their number " *
    "or sizes) differ from those at $since: update!(model) after changing springs."

"""Every stored spring's `stiffness` equals what S was last assembled with
(`model._spring_k`); throws `ArgumentError` naming the spring and the DOF otherwise.
Run before anything is factored from S (Register A-41(g))."""
function _check_springs_assembled(model::Model)
    msg = _spring_record_mismatch(model._spring_k, model, "S was assembled")
    msg === nothing || throw(ArgumentError(msg))
    return nothing
end

"""
    _check_geometry(model)

Every element's stored geometry equals what its nodes give now, exactly
(docs/solve_plan.md §2.3): for frame elements `length(el) == el.length` and
`_lcs_unit` of the unit chord against `el.LCS` (all three axes, so an edited `Ψ` is
caught); for shells `_shell_axes` of the node positions against the stored `area`,
`ecoords_e` and `LCS`. These are the functions `length!`, `lcs!` store, so a processed,
unmoved element matches bitwise; all of them are allocation-free. Throws `ArgumentError` naming the element: a node
moved without `update!`/`process!`, `update!(; values_only = true)` after a move
(which skips `lcs!`/`length!`), an edited `Ψ`, or an element never processed. `who`
starts the message. Run first by the factor paths, `modal_analysis` and the buckling
eigen solve (register A-38); the sensitivities check each seeded element's stiffness
against its current geometry instead. A move that keeps every length and axis (a rigid translation) leaves
`S`, the mass and `K_G` unchanged, so only the factor record (positions) names it.
"""
function _check_geometry(model::Model, who::String = "StiffnessFactor")
    _check_element_geometry(model.frame_elements, "frame element", who)
    _check_element_geometry(model.shell_elements, "shell element", who)
    return nothing
end

function _check_element_geometry(elements::AbstractVector{E}, what::String, who::String) where {E}
    for (i, el) in enumerate(elements)
        _geometry_matches(el) || throw(ArgumentError(
            "$who: $what $i (id :$(el.id)) has stored geometry (length, local " *
            "axes or area) that differs from its nodes' positions: a node moved without " *
            "update!(model) or process!(model), update!(model; values_only = true) after a " *
            "move, Ψ edited without process!, or the element was never processed."))
    end
    return nothing
end

function _geometry_matches(el::Element)
    x = _chord(el)
    return norm(x) == el.length && _lcs_equal(_lcs_unit(_normalize3(x), el.Ψ), el.LCS)
end

function _geometry_matches(el::ShellElement)
    axes, ec, area = _shell_axes(_shell_positions(el)...)
    E = el.ecoords_e
    return area == el.area && size(E) == (3, 2) &&
           ec[1][1] == E[1, 1] && ec[1][2] == E[1, 2] && ec[2][1] == E[2, 1] &&
           ec[2][2] == E[2, 2] && ec[3][1] == E[3, 1] && ec[3][2] == E[3, 2] &&
           _lcs_equal(axes, el.LCS)
end
