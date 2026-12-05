# =============================================================================
# The stiffness factor a caller holds (docs/solve_plan.md §2.1, §2.3; Register A-8)
# =============================================================================
#
# `StiffnessFactor` (the type is in src/Model/model/model_common.jl, before the model
# types, whose `_factorization` slot holds one) is a factor of
#
#     K = (Gᵀ (S [− S_shell] [+ K_G]) G)[dofs, dofs]
#
# with an exact record of the state it was factored from. A write of S or of the DOF
# set bumps `model._stiffness_generation` (`_set_S!`, `_assemble_S!`,
# `_assemble_springs!`, `_populate_DOFs_flat!`); a factor is used only at the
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

The ladder is Cholesky, then LDLᵀ, then LU (`_factor_ladder`); `kind` records the
rung. Throws `ArgumentError` on an unprocessed model and, before anything is
factored, on element geometry that differs from the nodes (`_check_geometry`: a
node moved without `update!`/`process!`, or `update!(; values_only = true)` after a
move, or an edited `Ψ`). Emits the `:factor` analysis event.
"""
function factor_stiffness(model::AbstractModel;
                          links::AbstractVector = RigidLink[],
                          geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing,
                          exclude_shells::Bool = false)
    model.processed || throw(ArgumentError(
        "factor_stiffness: the model is not processed; call process!(model) first."))
    ls = RigidLink[l for l in links]
    _check_geometry(model)
    K, G, dofs = _solve_stiffness(model, ls, geometric_stiffness, exclude_shells)
    log_analysis!(model, :factor; n_free = length(dofs))
    fact, kind = _factor_ladder(K)
    return StiffnessFactor(fact, kind, model, _node_positions(model), _spring_record(model),
                           model._stiffness_generation, copy(model.freeDOFs), dofs,
                           ls, _link_state(ls), G, exclude_shells,
                           geometric_stiffness !== nothing, K.data.colptr, K.data.rowval)
end

"""
    refactor!(f::StiffnessFactor, model; geometric_stiffness = nothing) -> f

Refactor `f` from the model's current stiffness: `G` is rebuilt from `f.links` and K as
in [`factor_stiffness`](@ref). When K's sparsity pattern equals the stored one and the
factor is a Cholesky factor, it is refactored in place with `cholesky!(f.factor, K;
check = false)`, reusing the symbolic analysis (`:refactor` event); otherwise, or if
that refactor is not positive definite, the ladder runs afresh (`:factor` event). The
record (generation, free DOFs, positions, springs, links, pattern) is then refreshed.

Throws `ArgumentError` when `f` belongs to another model, when `geometric_stiffness`
is given for a factor built without one or missing for a factor built with one, when
the generation is unchanged but the record differs (nothing refactors on a record
mismatch), and on stale element geometry (`_check_geometry`).
"""
function refactor!(f::StiffnessFactor, model::AbstractModel;
                   geometric_stiffness::Union{Nothing, AbstractMatrix} = nothing)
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
    f.generation == model._stiffness_generation && _check_factor_state(f, model)
    _check_geometry(model)
    K, G, dofs = _solve_stiffness(model, f.links, geometric_stiffness, f.exclude_shells)
    old = f.factor
    if f.kind === :cholesky && old isa SparseArrays.CHOLMOD.Factor{Float64, Int} &&
       K.data.colptr == f.colptr && K.data.rowval == f.rowval
        # Same pattern: numeric refactor on the stored symbolic analysis.
        cholesky!(old, K; check = false)
        if issuccess(old)
            log_analysis!(model, :refactor; n_free = length(dofs))
            return _record!(f, model, G, dofs)
        end
    end
    log_analysis!(model, :factor; n_free = length(dofs))
    f.factor, f.kind = _factor_ladder(K)
    f.colptr = K.data.colptr
    f.rowval = K.data.rowval
    return _record!(f, model, G, dofs)
end

"""
    _factor_ladder(K::Symmetric) -> (factor, kind)

The one factorisation ladder: Cholesky (CHOLMOD) for the symmetric positive-definite
case, then LDLᵀ (CHOLMOD) for symmetric indefinite, then LU (UMFPACK) on `K.data`
with a residual spot-check. `check = false` avoids exception overhead. Policy and
warnings are today's (docs/solve_plan.md §2.3, Q11); the A-10 hook (naming the
unrestrained DOFs) belongs here.
"""
function _factor_ladder(K::Symmetric{Float64, SparseMatrixCSC{Float64, Int}})
    fact = cholesky(K; check = false)
    issuccess(fact) && return fact, :cholesky
    @warn "Stiffness matrix not SPD — trying LDLᵀ"
    fact = ldlt(K; check = false)
    issuccess(fact) && return fact, :ldlt
    @warn "LDLᵀ failed — falling back to LU"
    K_unsym = K.data
    lfact = lu(K_unsym)
    # Spot-check: solve K*x = e₁ and verify the residual is not huge.
    n = size(K_unsym, 1)
    if n > 0
        e1 = zeros(n); e1[1] = 1.0
        x1 = lfact \ e1
        resid = norm(K_unsym * x1 - e1) / max(norm(e1), 1.0)
        if resid > 1e-6
            @error "Stiffness matrix appears singular or severely ill-conditioned " *
                   "(residual = $(resid)). Check boundary conditions and supports."
        end
    end
    return lfact, :lu
end

"""
    _solve_stiffness(model, links, geometric_stiffness, exclude_shells) -> (K, G, dofs)

The matrix a [`StiffnessFactor`](@ref) factors, with the same operations as the solves
it serves: `Symmetric(S[free, free])` with nothing tied (`_get_factorization` before
A-8), `Symmetric((Gᵀ S G)[dofs, dofs])` with ties (`solve!(model, links)`), the
shell subtraction and `K_G` as in `solve(model, cases, links; …)`.
"""
function _solve_stiffness(model::AbstractModel, links::Vector{RigidLink},
                          geometric_stiffness::Union{Nothing, AbstractMatrix},
                          exclude_shells::Bool)
    G = nothing
    dependent = Int[]
    if !isempty(links)
        G0, dependent = _build_rigidlink_reduction(model, links)
        isempty(dependent) || (G = G0)
    end
    S = model.S
    held = Int[]
    if exclude_shells
        model isa Model || throw(ArgumentError(
            "factor_stiffness: exclude_shells applies to a Model with shells, not a " *
            "$(nameof(typeof(model)))."))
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
        dofs = isempty(held) ? copy(model.freeDOFs) : setdiff(model.freeDOFs, held)
        return Symmetric(S[dofs, dofs]), G, dofs
    end
    Sc = transpose(G) * S * G
    dofs = isempty(held) ? setdiff(model.freeDOFs, dependent) :
                           setdiff(model.freeDOFs, dependent, held)
    return Symmetric(Sc[dofs, dofs]), G, dofs
end

"""`S` without the shell stiffness, and the DOFs only a shell touches that are not tied
slaves (held), as `solve(model, cases, links; exclude_shells = true)` builds them; one
function barrier over a Model's element vectors."""
function _exclude_shells(S::SparseMatrixCSC{Float64, Int}, frames::Vector{F},
                         shells::Vector{Sh}, dependent::Vector{Int}) where {F, Sh}
    isempty(shells) || (S = S - assemble_stiffness(shells, size(S, 1)))
    return S, setdiff(_shell_only_dofs(frames, shells), dependent)
end

"""Refresh `f`'s record after a refactor (the pattern is set by the caller)."""
function _record!(f::StiffnessFactor, model::AbstractModel,
                  G::Union{Nothing, SparseMatrixCSC{Float64, Int}}, dofs::Vector{Int})
    f.positions = _node_positions(model)
    f.spring_k = _spring_record(model)
    f.generation = model._stiffness_generation
    f.free = copy(model.freeDOFs)
    f.dofs = dofs
    f.link_state = _link_state(f.links)
    f.G = G
    return f
end

_node_positions(model::AbstractModel) = NTuple{3, Float64}[node.position for node in model.nodes]

_link_state(links::Vector{RigidLink}) =
    Tuple{Node, Node, NTuple{6, Bool}, NTuple{3, Float64}, NTuple{3, Float64}}[
        (l.nodeA, l.nodeB, l.release, l.nodeA.position, l.nodeB.position) for l in links]

"""`diag(spring.K)` of every spring of the model. `S` assembles `spring.K`, not
`spring.stiffness` (Register A-41(g)), so a spring whose `stiffness` no longer equals
`diag(spring.K)` (edited in place) throws, naming it."""
function _spring_record(model::Union{FrameModel, Model})
    rec = Vector{Vector{Float64}}(undef, length(model.springs))
    for (i, s) in enumerate(model.springs)
        msg = _spring_stiffness_mismatch(s, i)
        msg === nothing || throw(ArgumentError(msg))
        rec[i] = diag(s.K)
    end
    return rec
end
_spring_record(::Union{ShellModel, TrussModel}) = Vector{Float64}[]

function _spring_stiffness_mismatch(s::Spring, i::Int)
    for j in eachindex(s.stiffness)
        s.stiffness[j] == s.K[j, j] || return "StiffnessFactor: spring $i (id :$(s.id)) " *
            "has stiffness[$j] = $(s.stiffness[j]) but its assembled K[$j, $j] = " *
            "$(s.K[j, j]): `stiffness` was edited in place, which S does not see. Build a " *
            "new Spring and update!(model) instead."
    end
    return nothing
end

"""
    _check_factor_state(f, model)

The use-time record check at an unchanged generation (docs/solve_plan.md §2.3): the
free DOFs, every node position, every spring's `diag(K)` (and `stiffness == diag(K)`),
and every link's master, slave, release and positions equal the record exactly.
Throws `ArgumentError` naming the first mismatch (`_factor_state_mismatch`).
"""
function _check_factor_state(f::StiffnessFactor, model::AbstractModel)
    msg = _factor_state_mismatch(f, model)
    msg === nothing || throw(ArgumentError(msg))
    return nothing
end

"""The first difference between `f`'s record and `model`, as a message, or `nothing`."""
function _factor_state_mismatch(f::StiffnessFactor, model::AbstractModel)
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
    for (k, l) in enumerate(f.links)
        st = f.link_state[k]
        (l.nodeA === st[1] && l.nodeB === st[2]) || return "StiffnessFactor: rigid link " *
            "$k (id :$(l.id)) has a different master or slave node than when factored."
        l.release == st[3] || return "StiffnessFactor: rigid link $k (id :$(l.id)) " *
            "release changed since factoring ($(st[3]) → $(l.release))."
        (l.nodeA.position == st[4] && l.nodeB.position == st[5]) || return "StiffnessFactor: " *
            "a node of rigid link $k (id :$(l.id)) moved since factoring."
    end
    return nothing
end

function _spring_record_mismatch(f::StiffnessFactor, model::Union{FrameModel, Model})
    springs = model.springs
    length(springs) == length(f.spring_k) || return "StiffnessFactor: the model has " *
        "$(length(springs)) springs, the factor recorded $(length(f.spring_k)): " *
        "update!(model) after changing springs."
    for (i, s) in enumerate(springs)
        k = f.spring_k[i]
        for j in eachindex(k)
            s.K[j, j] == k[j] || return "StiffnessFactor: spring $i (id :$(s.id)) " *
                "K[$j, $j] changed since factoring."
        end
        msg = _spring_stiffness_mismatch(s, i)
        msg === nothing || return msg
    end
    return nothing
end
_spring_record_mismatch(::StiffnessFactor, ::Union{ShellModel, TrussModel}) = nothing

"""
    _check_geometry(model)

Every element's stored geometry equals what its nodes give now, exactly
(docs/solve_plan.md §2.3): for frame and truss elements `length(el) == el.length` and
`_lcs_unit(local_x(el), el.Ψ) == el.LCS` (all three axes, so an edited `Ψ` is
caught); for shells `_shell_frame(_get_coords(el))` against the stored `area`,
`ecoords_e` and `LCS`. These are the functions `length!`, `lcs!` store, so a processed,
unmoved element matches bitwise. Throws `ArgumentError` naming the element: a node
moved without `update!`/`process!`, `update!(; values_only = true)` after a move
(which skips `lcs!`/`length!`), an edited `Ψ`, or an element never processed.
"""
_check_geometry(model::Union{FrameModel, ShellModel, TrussModel}) =
    _check_element_geometry(model.elements, "element")
# One function barrier over a Model's two abstractly typed element vectors.
_check_geometry(model::Model) = _check_geometry(model.frame_elements, model.shell_elements)
function _check_geometry(frames::Vector{F}, shells::Vector{Sh}) where {F, Sh}
    _check_element_geometry(frames, "frame element")
    _check_element_geometry(shells, "shell element")
    return nothing
end

function _check_element_geometry(elements::Vector{E}, what::String) where {E}
    for (i, el) in enumerate(elements)
        _geometry_matches(el) || throw(ArgumentError(
            "StiffnessFactor: $what $i (id :$(el.id)) has stored geometry (length, local " *
            "axes or area) that differs from its nodes' positions: a node moved without " *
            "update!(model) or process!(model), update!(model; values_only = true) after a " *
            "move, Ψ edited without process!, or the element was never processed."))
    end
    return nothing
end

_geometry_matches(el::Union{Element, TrussElement}) =
    length(el) == el.length && _lcs_unit(local_x(el), el.Ψ) == el.LCS

function _geometry_matches(el::ShellElement)
    E_G, ecoords_e, area = _shell_frame(_get_coords(el))
    return area == el.area && ecoords_e == el.ecoords_e &&
           view(E_G, :, 1) == el.LCS[1] && view(E_G, :, 2) == el.LCS[2] &&
           view(E_G, :, 3) == el.LCS[3]
end
