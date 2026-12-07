# =============================================================================
# The recovery map: demands D = R·U + C (docs/solve_plan.md §2.1, §2.4; Register A-8)
# =============================================================================
#
# Every row is affine in (u, loads) and separable. R is the existing kernel applied to
# each unit vector of the row's DOFs with no loads, composed with the rigid-link map
# `G[:, dofs]` (or the selection of `dofs`); C is the kernel with u = 0 and the column's
# loads. No new formula: the kernels are `_internal_forces!`, `_deflections!` (piece 2)
# and the reaction rows `Gᵀ(S·u − F)` of `_restrained_rows!`.

"""
    RecoveryRow(quantity, target, k, ξ)

One demand row of a [`RecoveryMap`](@ref) (docs/solve_plan.md §2.4):

| `quantity` | `target` | `k` | row |
|---|---|---|---|
| `:u` | node | 1–6 (1–3 truss) | nodal displacement, global axes (m, rad) |
| `:reaction` | node | 1–6 (1–3 truss), a restrained DOF | the force the support applies to the structure, `(Gᵀ(S·u − F))[d]` (N, N·m), as `reactions!` |
| `:spring_force` | spring | 1–6 | force the spring exerts on the structure, `−K[k, k]·u` (N, N·m); 0 on a restrained DOF |
| `:P, :Vy, :Vz, :T, :My, :Mz` | frame element | 0 | internal force at `x = ξ·L` (N, N·m; [`_internal_forces!`](@ref)) |
| `:deflection` | frame element | 1–3 global X, Y, Z; 4–6 local x, y, z | member displacement at `x = ξ·L` (m; [`_deflections!`](@ref)) |

`target` is a position in `model.nodes`, in the model's frame elements
(`model.elements` of a `FrameModel`, `model.frame_elements` of a `Model`) or in
`model.springs`. `ξ` is the station as a fraction of the element length, in [0, 1] (as
`PointLoad.position`), and `0.0` for node and spring rows. End forces are the rows at
`ξ = 0` and `ξ = 1`. At a point load's position a shear row gives the value just right
of the load. On an eccentric member, force rows are the member-end forces on the offset
line and deflection rows the displacements of that line (Q16); members with axial
offsets throw.
"""
struct RecoveryRow
    quantity::Symbol
    target::Int
    k::Int
    ξ::Float64
end

"""
    RecoveryMap

The affine demand map of [`recovery_map`](@ref): for basis column `j`,
`D[:, j] = R·U[:, j] + C[:, j]` ([`demands!`](@ref)).

- `rows`: the caller's [`RecoveryRow`](@ref)s, in the caller's order;
- `R`: `length(rows) × length(dofs)`, the rows on the solve DOFs;
- `C`: `length(rows) × nb`, the load term (member-load fields and sag, applied loads at
  supports);
- `dofs`: the factor's solve DOFs (rows of `U`);
- `generation`: the factor's stiffness generation at build.

R and C hold stiffness, geometry and load values: rebuild after any size or geometry
change (docs/solve_plan.md §2.4, rebuild rule).
"""
struct RecoveryMap
    rows::Vector{RecoveryRow}
    R::SparseMatrixCSC{Float64, Int}
    C::Matrix{Float64}
    dofs::Vector{Int}
    generation::Int
end

const _FORCE_ROWS = (:P, :Vy, :Vz, :T, :My, :Mz)
const _SHELL_ROWS = (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)
const _NO_MEMBER_LOADS = AbstractLoad[]

"""
    recovery_map(model, f::StiffnessFactor, rows, basis) -> RecoveryMap

The recovery map of `rows` (a vector of [`RecoveryRow`](@ref)) for the load basis
`basis` (one vector of loads of `model` per column, as [`load_matrix`](@ref)) on the
factor `f` (docs/solve_plan.md §2.4):

- R: row `r` is `Σₖ cₖ · Gs[gidₖ, :]`, `Gs = G[:, f.dofs]` (or the selection of
  `f.dofs` with nothing tied), where `cₖ` is the row's kernel on the k-th unit vector of
  its DOFs with no loads: 1 for `:u`, `−K[k, k]` for `:spring_force`, the row `d` of
  `Gᵀ S` for `:reaction` (so `R[r, :] = (Gᵀ S G)[d, f.dofs]`), and
  `_internal_forces!`/`_deflections!` on each of the element's 12 unit vectors.
- C: for column `j`, the kernel with `u = 0` and column `j`'s loads: the member loads on
  the row's element (`accumulate_force!`, `accumulatedisp!`) for member rows,
  `−(Gᵀ (p_j − pf_j))[d]` for `:reaction`, 0 for `:u` and `:spring_force`.

With `exclude_shells` the reaction rows use `S` without the shell stiffness, the matrix
the factor solved. Writes nothing but its output.

Throws `ArgumentError`, naming the row or load: `f` not usable with `model` (as
`load_matrix`), a condensation's internal factor, a basis load not of `model` or an
`AreaLoad` distributed to beams (A-8 piece 3b), an unknown quantity, a target, `k` or
`ξ` out of range, a reaction row on an unrestrained DOF, a member row on an element that
is not an `Element` or has axial offsets, shell rows (A-8 piece 4), and reaction rows
on a factor with a geometric stiffness (the factor does not hold `K_G`).
"""
function recovery_map(model::AbstractModel, f::StiffnessFactor,
                      rows::AbstractVector{RecoveryRow},
                      basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    _check_no_hold(f, "recovery_map")
    _check_factor_use(f, model, "recovery_map")
    for (j, loads) in enumerate(basis), load in loads
        _check_basis_load(model, load, j, "recovery_map")
    end
    for (r, row) in enumerate(rows)
        _check_row(model, f, row, r)
    end
    nr = length(rows)
    I = Int[]; J = Int[]; V = Float64[]
    C = zeros(nr, length(basis))
    St = nothing                                  # (Gᵀ S)ᵀ: column d is row d of Gᵀ S
    sc = _row_scratch()
    for (r, row) in enumerate(rows)
        q = row.quantity
        if q === :u
            push!(I, r); push!(J, model.nodes[row.target].globalID[row.k]); push!(V, 1.0)
        elseif q === :spring_force
            s = model.springs[row.target]
            push!(I, r); push!(J, s.globalID[row.k]); push!(V, -s.K[row.k, row.k])
        elseif q === :reaction
            St === nothing && (St = sparse(transpose(_reaction_rows(model, f))))
            d = model.nodes[row.target].globalID[row.k]
            rv = rowvals(St); nz = nonzeros(St)
            for p in nzrange(St, d)
                push!(I, r); push!(J, rv[p]); push!(V, nz[p])
            end
        else
            el = _frame_elements(model)[row.target]
            _member_coefficients!(I, J, V, r, row, el, sc)
        end
    end
    _load_terms!(C, model, f, rows, basis, sc)
    Rfull = sparse(I, J, V, nr, model.nDOFs)
    G = f.G
    R = G === nothing ? Rfull[:, f.dofs] : Rfull * G[:, f.dofs]
    return RecoveryMap(collect(rows), R, C, copy(f.dofs), f.generation)
end

"""
    demands!(D, m::RecoveryMap, f::StiffnessFactor, U) -> D

`D = m.R·U + m.C` (`length(m.rows) × nb`), for the displacements `U` on the solve DOFs
(`solve(f, load_matrix(model, f, basis))` for the basis `m` was built with). Throws
`ArgumentError` when `f`'s model changed its stiffness or DOF set since factoring, or
`m` was built at another stiffness state or on other solve DOFs (rebuild it); and
`DimensionMismatch` on sizes.
"""
function demands!(D::StridedMatrix{Float64}, m::RecoveryMap, f::StiffnessFactor,
                  U::StridedMatrix{Float64})
    model = f.model                             # abstractly typed field: assert the read
    f.generation == (model._stiffness_generation::Int) || throw(ArgumentError(
        "demands!: the factor's model changed its stiffness or DOF set since factoring; " *
        "refactor!(f, model), rebuild the recovery map and solve again."))
    (m.generation == f.generation && m.dofs == f.dofs) || throw(ArgumentError(
        "demands!: the recovery map was built at another stiffness state or on other " *
        "solve DOFs than the factor; rebuild it with recovery_map."))
    size(U, 1) == length(m.dofs) || throw(DimensionMismatch(
        "demands!: U has $(size(U, 1)) rows; the map has $(length(m.dofs)) solve DOFs."))
    size(U, 2) == size(m.C, 2) || throw(DimensionMismatch(
        "demands!: U has $(size(U, 2)) columns; the map's basis has $(size(m.C, 2))."))
    size(D) == (length(m.rows), size(U, 2)) || throw(DimensionMismatch(
        "demands!: D is $(size(D)); expected $((length(m.rows), size(U, 2)))."))
    mul!(D, m.R, U)
    D .+= m.C
    return D
end

"""
    _check_row(model, f, row, r)

The row checks of [`recovery_map`](@ref) (docs/solve_plan.md §2.1). Throws
`ArgumentError` naming row `r`.
"""
function _check_row(model::AbstractModel, f::StiffnessFactor, row::RecoveryRow, r::Int)
    q = row.quantity; t = row.target; k = row.k; ξ = row.ξ
    bad(msg) = throw(ArgumentError(
        "recovery_map: row $r (:$q, target $t, k $k, ξ $ξ): $msg"))
    if q === :u || q === :reaction || q === :spring_force
        ξ == 0.0 || bad("ξ must be 0.0 for a node or spring row.")
        if q === :spring_force
            model isa Union{FrameModel, Model} || bad("a $(nameof(typeof(model))) has no springs.")
            n = length(model.springs)
            1 <= t <= n || bad("spring index outside 1:$n.")
            1 <= k <= 6 || bad("k must be in 1:6.")
            return nothing
        end
        n = length(model.nodes)
        1 <= t <= n || bad("node index outside 1:$n.")
        gid = model.nodes[t].globalID
        1 <= k <= length(gid) || bad("k must be in 1:$(length(gid)).")
        q === :reaction && insorted(gid[k], f.free) && bad(
            "DOF $(gid[k]) is not restrained; a reaction row needs a fixed DOF.")
        q === :reaction && f.has_geometric && bad(
            "the factor includes a geometric stiffness K_G, which it does not hold; reaction " *
            "rows of a K_G factor (which include K_G, Q13) are not built.")
        return nothing
    elseif q in _FORCE_ROWS || q === :deflection
        model isa Union{FrameModel, Model} || bad(
            "a $(nameof(typeof(model))) has no frame elements with force or deflection rows.")
        els = _frame_elements(model)
        1 <= t <= length(els) || bad("frame element index outside 1:$(length(els)).")
        els[t] isa Element || bad("the element is not an Element; only Element rows are built.")
        if q === :deflection
            1 <= k <= 6 || bad("k must be in 1:6 (1–3 global X, Y, Z; 4–6 local x, y, z).")
        else
            k == 0 || bad("k must be 0 for a force row.")
        end
        0.0 <= ξ <= 1.0 || bad("ξ must be in [0, 1].")
        return nothing
    elseif q in _SHELL_ROWS
        bad("shell rows are not built yet (A-8 piece 4).")
    end
    bad("unknown quantity.")
end

"""Scratch of [`recovery_map`](@ref), its own per call: the frame kernels' scratch, one
station, a unit vector and the one-station kernel outputs."""
_row_scratch() = (ws = _frame_scratch(), xs = [0.0], e = zeros(12), zero_u = zeros(12),
                  fo = _forces_out(1), dout = _deflections_out(1))

"""Row `d` of `Gᵀ S` (`S` without the shells for an `exclude_shells` factor), as a
matrix whose rows are the reaction coefficients over the full DOFs."""
function _reaction_rows(model::AbstractModel, f::StiffnessFactor)
    S = _factored_S(model, f)
    G = f.G
    return G === nothing ? S : transpose(G) * S
end
_factored_S(model::Model, f::StiffnessFactor) = f.exclude_shells ?
    first(_exclude_shells(model.S, model.frame_elements, model.shell_elements, _NO_DOFS)) : model.S
_factored_S(model::AbstractModel, ::StiffnessFactor) = model.S

"""
    _member_coefficients!(I, J, V, r, row, el, sc)

R coefficients of member row `r`: the kernel on each unit vector `e_k` of `el`'s 12
DOFs with no loads, pushed at `el.globalID[k]` (exact zeros are not stored).
"""
function _member_coefficients!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int,
                               row::RecoveryRow, el::Element, sc)
    sc.xs[1] = row.ξ * el.length
    gid = el.globalID
    e = sc.e
    for k in 1:12
        fill!(e, 0.0)
        e[k] = 1.0
        c = _member_row(row, el, e, _NO_MEMBER_LOADS, sc)
        c == 0.0 || (push!(I, r); push!(J, gid[k]); push!(V, c))
    end
    return nothing
end

"""
    _member_row(row, el, u_e, loads, sc) -> Float64

The value of member row `row` at the one station `sc.xs[1]`: the `row.quantity` entry of
[`_internal_forces!`](@ref), or for `:deflection` the `_deflections!` entry, local
(`k` 4–6) or rotated to global by the element's local axes (`k` 1–3), as
`ElementDisplacements` does.
"""
function _member_row(row::RecoveryRow, el::Element, u_e::AbstractVector{Float64}, loads, sc)
    q = row.quantity
    if q === :deflection
        D = _deflections!(sc.dout, el, u_e, loads, sc.xs, sc.ws)
        dx, dy, dz = D.Dx[1], D.Dy[1], D.Dz[1]
        k = row.k
        k == 4 && return dx
        k == 5 && return dy
        k == 6 && return dz
        lx, ly, lz = el.LCS[1], el.LCS[2], el.LCS[3]
        return dx*lx[k] + dy*ly[k] + dz*lz[k]
    end
    F = _internal_forces!(sc.fo, el, u_e, loads, sc.xs, sc.ws)
    q === :P && return F.P[1]
    q === :Vy && return F.Vy[1]
    q === :Vz && return F.Vz[1]
    q === :T && return F.T[1]
    q === :My && return F.My[1]
    return F.Mz[1]
end

"""
    _load_terms!(C, model, f, rows, basis, sc) -> C

C of [`recovery_map`](@ref), column by column: the reaction rows from the projected
right-hand side `Gᵀ (p_j − pf_j)` (`_basis_rhs!`, as `load_matrix`), the member rows from
the kernel with `u = 0` and the column's member loads on the row's element, in load order
(the basis checks have run: every member load is on a frame element of the model, and
no `AreaLoad` is distributed to beams).
"""
function _load_terms!(C::Matrix{Float64}, model::AbstractModel, f::StiffnessFactor,
                      rows::AbstractVector{RecoveryRow},
                      basis::AbstractVector{<:AbstractVector{<:AbstractLoad}}, sc)
    any(row -> row.quantity === :reaction, rows) && _reaction_load_terms!(C, model, f, rows, basis)
    any(row -> row.quantity in _FORCE_ROWS || row.quantity === :deflection, rows) || return C
    els = _frame_elements(model)
    by_el = [AbstractLoad[] for _ in eachindex(els)]
    for (j, loads) in enumerate(basis)
        for load in loads
            load isa ElementLoad && push!(by_el[load.element.elementID::Int], load)
        end
        for (r, row) in enumerate(rows)
            (row.quantity in _FORCE_ROWS || row.quantity === :deflection) || continue
            el_loads = by_el[row.target]
            isempty(el_loads) || (C[r, j] = _member_load_term(row, els[row.target], el_loads, sc))
        end
        for load in loads
            load isa ElementLoad && empty!(by_el[load.element.elementID::Int])
        end
    end
    return C
end

# Function barrier over the abstractly typed frame-element vector.
function _member_load_term(row::RecoveryRow, el::Element, loads, sc)
    sc.xs[1] = row.ξ * el.length
    return _member_row(row, el, sc.zero_u, loads, sc)
end

function _reaction_load_terms!(C::Matrix{Float64}, model::AbstractModel, f::StiffnessFactor,
                               rows::AbstractVector{RecoveryRow},
                               basis::AbstractVector{<:AbstractVector{<:AbstractLoad}})
    p = Vector{Float64}(undef, model.nDOFs)
    pf = Vector{Float64}(undef, model.nDOFs)
    buf = Vector{Float64}(undef, 12)
    for (j, loads) in enumerate(basis)
        c = _basis_rhs!(p, pf, loads, buf, f.G)
        for (r, row) in enumerate(rows)
            row.quantity === :reaction || continue
            C[r, j] = -c[model.nodes[row.target].globalID[row.k]]
        end
    end
    return C
end
