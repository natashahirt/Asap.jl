# =============================================================================
# The recovery map: demands D = R·U + C (docs/solve_plan.md §2.1, §2.4; Register A-8)
# =============================================================================
#
# Every row is affine in (u, loads) and separable. R is the existing kernel applied to
# each unit vector of the row's DOFs with no loads, composed with the rigid-link map
# `G[:, dofs]` (or the selection of `dofs`); C is the kernel with u = 0 and the column's
# loads. No new formula: the kernels are `_internal_forces!`, `_deflections!` (piece 2),
# the reaction rows `Gᵀ(S·u − F)` of `_restrained_rows!` and the shell resultant map
# `Br` stored with each ShellTri3's stiffness (piece 4).

"""
    RecoveryRow(quantity, target, k, ξ)

One demand row of a [`RecoveryMap`](@ref) (docs/solve_plan.md §2.4):

| `quantity` | `target` | `k` | row |
|---|---|---|---|
| `:u` | node | 1–6 | nodal displacement, global axes (m, rad) |
| `:reaction` | node | 1–6, a restrained DOF | the force the support applies to the structure, `(Gᵀ(S·u − F))[d]` (N, N·m), as `reactions!` |
| `:spring_force` | spring | 1–6 | force the spring exerts on the structure, `−stiffness[k]·u` (N, N·m); 0 on a restrained DOF |
| `:P, :Vy, :Vz, :T, :My, :Mz` | frame element | 0 | internal force at `x = ξ·L` (N, N·m; [`_internal_forces!`](@ref)) |
| `:deflection` | frame element | 1–3 global X, Y, Z; 4–6 local x, y, z | member displacement at `x = ξ·L` (m; [`_deflections!`](@ref)) |
| `:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz` | ShellTri3 | 0 element axes, 1 plan axes | centroid resultant (N/m, N·m/m; [`_shell_resultants!`](@ref)) |

`target` is a position in `model.nodes`, in `model.frame_elements`, in
`model.shell_elements` or in `model.springs`. `ξ` is the station as a fraction of the
element length, in [0, 1] (as `PointLoad.position`), and `0.0` for node, spring and
shell rows. Shell rows are centroid values (Q6; a point value is the caller's
weighted sum of centroid rows); a `membrane_only` shell's M and Q rows are 0, as its
stiffness. Shell `k = 0` gives the element's own axes (x̂ along edge 1→2, each element
different: never sum these across elements); `k = 1` gives plan axes, the same for every
element of a plane: x along e1, y along e2, z along the element normal ẑ, with
(e1, e2) = `_plane_axes(ẑ)` (global X, Y on a floor wound counter-clockwise from +Z),
the resultants rotated as a tensor (N, M) and a vector (Q). Signs are those of
`ShellInternalForces` in either frame (+z face in tension: hogging-positive on such a
floor). A point read sums `k = 1` rows (G-3). End forces are the rows at `ξ = 0` and `ξ = 1`. At a point load's position a shear row gives the value just right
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
change, or any change to a basis load's value (docs/solve_plan.md §2.4, rebuild rule).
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

"""
    recovery_map(model, f::StiffnessFactor, rows, basis) -> RecoveryMap

The recovery map of `rows` (a vector of [`RecoveryRow`](@ref)) for the load basis
`basis` (one vector of loads of `model` per column, as [`load_matrix`](@ref)) on the
factor `f` (docs/solve_plan.md §2.4):

- R: row `r` is `Σₖ cₖ · Gs[gidₖ, :]`, `Gs = G[:, f.dofs]` (or the selection of
  `f.dofs` with nothing tied), where `cₖ` is the row's kernel on the k-th unit vector of
  its DOFs with no loads: 1 for `:u`, `−stiffness[k]` for `:spring_force`, the row `d` of
  `Gᵀ S` for `:reaction` (so `R[r, :] = (Gᵀ S G)[d, f.dofs]`),
  `_internal_forces!`/`_deflections!` on each of the element's 12 unit vectors, and for
  shell rows the row of the element's `Br` (its kernel on the 18 unit vectors).
- C: for column `j`, the kernel with `u = 0` and column `j`'s loads: the member loads on
  the row's element (`accumulate_force!`, `accumulatedisp!`) for member rows,
  `−(Gᵀ (p_j − pf_j))[d]` for `:reaction`, 0 for `:u`, `:spring_force` and shell rows.

With `exclude_shells` the reaction rows use `S` without the shell stiffness, the matrix
the factor solved, and shell rows are 0: shells not in the solved stiffness carry
nothing. Writes nothing but its output.

Throws `ArgumentError`, naming the row or load: `f` not usable with `model` (as
`load_matrix`), a condensation's internal factor, a basis load not of `model`, an unknown
quantity, a target, `k` or `ξ` out of range, a reaction row on an unrestrained DOF, a
member row on an element that is not an `Element` or has axial offsets, a shell row on an
element that is not a `ShellTri3` (`CompositeShellTri3` rows wait for A-20), and reaction rows
on a factor with a geometric stiffness (the factor does not hold `K_G`).
"""
function recovery_map(model::Model, f::StiffnessFactor,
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
            push!(I, r); push!(J, s.globalID[row.k]); push!(V, -s.stiffness[row.k])
        elseif q === :reaction
            St === nothing && (St = sparse(transpose(_reaction_rows(model, f))))
            d = model.nodes[row.target].globalID[row.k]
            rv = rowvals(St); nz = nonzeros(St)
            for p in nzrange(St, d)
                push!(I, r); push!(J, rv[p]); push!(V, nz[p])
            end
        elseif q in _SHELL_ROWS
            f.exclude_shells || _shell_coefficients!(I, J, V, r, q, row.k, model.shell_elements[row.target]::ShellTri3)
        else
            el = model.frame_elements[row.target]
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
    model = f.model::Model                      # `Any` field: assert the model type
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
function _check_row(model::Model, f::StiffnessFactor, row::RecoveryRow, r::Int)
    q = row.quantity; t = row.target; k = row.k; ξ = row.ξ
    bad(msg) = throw(ArgumentError(
        "recovery_map: row $r (:$q, target $t, k $k, ξ $ξ): $msg"))
    if q === :u || q === :reaction || q === :spring_force
        ξ == 0.0 || bad("ξ must be 0.0 for a node or spring row.")
        if q === :spring_force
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
        els = model.frame_elements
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
        els = model.shell_elements
        1 <= t <= length(els) || bad("shell element index outside 1:$(length(els)).")
        els[t] isa ShellTri3 || bad("the element is not a ShellTri3; laminate rows wait for A-20.")
        k == 0 || k == 1 || bad("k must be 0 (element axes) or 1 (plan axes) for a shell row.")
        ξ == 0.0 || bad("ξ must be 0.0 for a shell row (centroid).")
        return nothing
    end
    bad("unknown quantity.")
end

"""Scratch of [`recovery_map`](@ref), its own per call: the frame kernels' scratch, one
station, a unit vector and the one-station kernel outputs."""
_row_scratch() = (ws = _frame_scratch(), xs = [0.0], e = zeros(12), zero_u = zeros(12),
                  fo = _forces_out(1), dout = _deflections_out(1))

"""Row `d` of `Gᵀ S` (`S` without the shells for an `exclude_shells` factor), as a
matrix whose rows are the reaction coefficients over the full DOFs."""
function _reaction_rows(model::Model, f::StiffnessFactor)
    S = _factored_S(model, f)
    G = f.G
    return G === nothing ? S : transpose(G) * S
end
_factored_S(model::Model, f::StiffnessFactor) = f.exclude_shells ?
    first(_exclude_shells(model.S, model.frame_elements, model.shell_elements, _NO_DOFS)) : model.S

"""
    _member_coefficients!(I, J, V, r, row, el, sc)

R coefficients of member row `r`: the kernel on each unit vector `e_k` of `el`'s 12
DOFs with no loads, pushed at `el.globalID[k]` (exact zeros are not stored).
"""
function _member_coefficients!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int,
                               row::RecoveryRow, el::Element, sc)
    gid = el.globalID
    e = sc.e
    for k in 1:12
        fill!(e, 0.0)
        e[k] = 1.0
        c = _member_row(row, el, e, (), sc)
        c == 0.0 || (push!(I, r); push!(J, gid[k]); push!(V, c))
    end
    return nothing
end

"""
    _shell_coefficients!(I, J, V, r, q, k, el::ShellTri3)

R coefficients of shell row `r` (quantity `q`, frame `k`): `w·el.Br`, pushed at
`el.globalID` (exact zeros are not stored), with `w` from [`_shell_row_weights`](@ref).
"""
function _shell_coefficients!(I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}, r::Int,
                              q::Symbol, k::Int, el::ShellTri3)
    w = _shell_row_weights(q, k, el)
    for j in 1:18
        c = 0.0
        for i in 1:8
            c += w[i] * el.Br[i, j]
        end
        c == 0.0 || (push!(I, r); push!(J, el.globalID[j]); push!(V, c))
    end
    return nothing
end

"""
    _shell_row_weights(q, k, el) -> NTuple{8, Float64}

Weights on `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qxz, Qyz]` (element axes) giving quantity `q`
in frame `k`: the unit vector of `q` for `k = 0`; for `k = 1` the rotation to plan axes
(e1, e2) = `_plane_axes(ẑ)`. With c = x̂·e1, s = x̂·e2 (x̂ = c·e1 + s·e2,
ŷ = −s·e1 + c·e2), a symmetric tensor A goes to T·A·Tᵀ, T = [c −s; s c]:
A₁₁ = c²Axx + s²Ayy − 2cs·Axy, A₂₂ = s²Axx + c²Ayy + 2cs·Axy,
A₁₂ = cs(Axx − Ayy) + (c² − s²)Axy; and Q goes to T·Q (derived).
"""
function _shell_row_weights(q::Symbol, k::Int, el::ShellTri3)
    i = findfirst(==(q), _SHELL_ROWS)::Int
    k == 0 && return ntuple(j -> j == i ? 1.0 : 0.0, 8)
    x̂, _, ẑ = el.LCS
    e1, e2 = _plane_axes(ẑ)
    c, s = _dot3(x̂, e1), _dot3(x̂, e2)
    o = 0.0
    tensor(a) = (a == 1 ? (c^2, s^2, -2c * s) : a == 2 ? (s^2, c^2, 2c * s) : (c * s, -c * s, c^2 - s^2))
    if i <= 3
        t = tensor(i);     return (t..., o, o, o, o, o)
    elseif i <= 6
        t = tensor(i - 3); return (o, o, o, t..., o, o)
    end
    return i == 7 ? (o, o, o, o, o, o, c, -s) : (o, o, o, o, o, o, s, c)
end

"""
    _member_row(row, el, u_e, loads, sc) -> Float64

The value of member row `row` at `x = row.ξ · L` (written to `sc.xs[1]`): the
`row.quantity` entry of [`_internal_forces!`](@ref), or for `:deflection` the
`_deflections!` entry, local
(`k` 4–6) or rotated to global by the element's local axes (`k` 1–3), as
`ElementDisplacements` does.
"""
function _member_row(row::RecoveryRow, el::Element, u_e::AbstractVector{Float64}, loads, sc)
    sc.xs[1] = row.ξ * el.length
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
    return _force_entry(_internal_forces!(sc.fo, el, u_e, loads, sc.xs, sc.ws), q)
end

"""The `q` entry (`:P`, `:Vy`, `:Vz`, `:T`, `:My`, `:Mz`) of a one-station force output."""
function _force_entry(F, q::Symbol)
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
(the basis checks have run: every member load is on a frame element of the model).
"""
function _load_terms!(C::Matrix{Float64}, model::Model, f::StiffnessFactor,
                      rows::AbstractVector{RecoveryRow},
                      basis::AbstractVector{<:AbstractVector{<:AbstractLoad}}, sc)
    nel = length(model.frame_elements)
    by_el = [AbstractLoad[] for _ in 1:nel]
    p = Vector{Float64}(undef, model.nDOFs)
    pf = Vector{Float64}(undef, model.nDOFs)
    buf = Vector{Float64}(undef, 12)
    G = f.G
    for (j, loads) in enumerate(basis)
        c = _basis_rhs!(p, pf, loads, buf, G)
        for load in loads
            load isa ElementLoad && push!(by_el[load.element.elementID::Int], load)
        end
        for (r, row) in enumerate(rows)
            q = row.quantity
            if q === :reaction
                C[r, j] = -c[model.nodes[row.target].globalID[row.k]]
            elseif q in _FORCE_ROWS || q === :deflection
                el_loads = by_el[row.target]
                isempty(el_loads) && continue
                el = model.frame_elements[row.target]       # function barrier: _member_row
                C[r, j] = _member_row(row, el, sc.zero_u, el_loads, sc)
            end
        end
        for load in loads
            load isa ElementLoad && empty!(by_el[load.element.elementID::Int])
        end
    end
    return C
end

# =============================================================================
# The demand tangent dD = R·dU + dR·U + dC (0010 §3.3; Register A-9 G2)
# =============================================================================

"""
    demand_tangent(model, f::StiffnessFactor, rm::RecoveryMap, U, dU, basis,
                   seeds::AbstractVector{ParameterSeed}) -> Array{Float64, 3}

Tangent of the demands `D = rm.R·U + rm.C` ([`demands!`](@ref)) for the load basis
`basis` the map was built with: `dD[:, b, j] = R·dU[:, b, j] + (dR/dp_j)·U[:, b] +
dC[:, b]/dp_j`, `length(rm.rows) × nb × ns` (0010 §3.3), with `dU` from the basis method
of [`displacement_tangent`](@ref). The partial `(dR·U + dC)` (each row at fixed element
displacements) is:

- `:u`, `:spring_force`: 0 (a spring's stiffness is not a parameter);
- `:reaction`: `((dK/dp)·u_b − dF_b/dp)[d]`, the negated restrained rows of the
  tangent right-hand side (`_basis_tangent_rhs`);
- member force rows on element `e` (A-9 G5a): when the seed moves a node of `e`, seeds
  its section, or seeds one of column `b`'s loads on `e`, the row is evaluated once in
  dual numbers carrying the seed, at `u_e` fixed: `K_e`, the rotation `Λ_e` and the
  length `L_e` from dual end positions and section (`_dK_element`, `_frame_geometry`);
  the loads at that geometry with their dual magnitudes and profiles
  (`_dual_magnitude`, G5b); the station `x = ξ·L_e`; through the production kernels
  (`_internal_forces_Ku!`, `accumulate_force!`). Its partial is the row's. A point
  load stays at its fraction of the member and a tributary profile at its normalised
  breakpoints and widths unless the seed moves them.

Throws `ArgumentError` for: `:deflection` rows (the in-span sag depends on EI; not
implemented), shell rows (`∂Br/∂p` not implemented), a transverse move of one end of a member along global Y (its local axes
are not differentiable there, `_frame_dual_ends`), a profile seed that opens a
zero-length segment, a magnitude seed on a zero-pressure `TributaryLoad`, a map not
built at `f`'s stiffness state, and what the basis method of `displacement_tangent`
refuses; `DimensionMismatch` on sizes. Requires `using ForwardDiff`.
"""
function demand_tangent(model::Model, f::StiffnessFactor, rm::RecoveryMap,
                        U::StridedMatrix{Float64}, dU::AbstractArray{Float64, 3},
                        basis::AbstractVector{<:AbstractVector{<:AbstractLoad}},
                        seeds::AbstractVector{ParameterSeed})
    who = "demand_tangent"
    nb, ns, nr = length(basis), length(seeds), length(rm.rows)
    (rm.generation == f.generation && rm.dofs == f.dofs) || throw(ArgumentError(
        "$who: the recovery map was built at another stiffness state or on other solve " *
        "DOFs than the factor; rebuild it with recovery_map."))
    size(rm.C, 2) == nb || throw(DimensionMismatch(
        "$who: the map's basis has $(size(rm.C, 2)) columns; basis has $nb."))
    size(dU) == (length(f.dofs), nb, ns) || throw(DimensionMismatch(
        "$who: dU is $(size(dU)); expected $((length(f.dofs), nb, ns))."))
    for row in rm.rows
        row.quantity === :deflection && throw(ArgumentError(
            "$who: :deflection rows are not differentiated (the in-span sag depends on EI)."))
        row.quantity in _SHELL_ROWS && throw(ArgumentError(
            "$who: shell rows are not differentiated (their map Br depends on the section and the node positions)."))
    end
    # Checks of U, the factor, the basis and the seeds; the reaction partials.
    rhs = _basis_tangent_rhs(model, f, U, basis, seeds, who)
    X = full_displacements(f, U)
    dD = Array{Float64}(undef, nr, nb, ns)
    for j in 1:ns
        mul!(view(dD, :, :, j), rm.R, view(dU, :, :, j))
    end
    els = model.frame_elements
    by_el = [[AbstractLoad[] for _ in eachindex(els)] for _ in 1:nb]
    for (b, loads) in enumerate(basis), load in loads
        load isa ElementLoad && push!(by_el[b][load.element.elementID::Int], load)
    end
    Td = typeof(_tangent_number(0.0, 0.0))
    buf = _FrameKBuffers(Td)
    sc = (ws = (a = zeros(Td, 12), b = zeros(Td, 12), Te = zeros(12, 12)), Ku = zeros(Td, 12),
          xs = zeros(Td, 1), fo = (P = zeros(Td, 1), Vy = zeros(Td, 1), Vz = zeros(Td, 1),
                                   T = zeros(Td, 1), My = zeros(Td, 1), Mz = zeros(Td, 1)))
    for (j, s) in enumerate(seeds)
        idx = _SeedIndex(s)
        members = IdDict{Element, Any}()           # dual K, rotation and properties, per element
        for (r, row) in enumerate(rm.rows)
            row.quantity in _FORCE_ROWS || continue
            el = els[row.target]::Element
            moved = haskey(idx.frames, el) || _seed_of(idx, el.nodeStart) != _ZERO3 ||
                    _seed_of(idx, el.nodeEnd) != _ZERO3
            for b in 1:nb
                loads = by_el[b][row.target]
                (moved || any(l -> haskey(idx.loads, l), loads)) || continue
                g = get!(() -> _dual_member(el, idx, buf), members, el)
                dD[r, b, j] += _tangent_part(_dual_member_row(row, el, g, view(X, el.globalID, b),
                                                              loads, idx, sc))
            end
        end
    end
    return _add_reaction_partials!(dD, model, rm, rhs)
end

"""The reaction-row partials `−rhs[d, b, j]` added into `dD`."""
function _add_reaction_partials!(dD, model, rm::RecoveryMap, rhs::Array{Float64, 3})
    for (r, row) in enumerate(rm.rows)
        row.quantity === :reaction || continue
        d = model.nodes[row.target].globalID[row.k]
        @views dD[r, :, :] .-= rhs[d, :, :]
    end
    return dD
end

"""
    _dual_member(el, idx, buf) -> (K, Rm, ep)

Frame element `el` at the dual end positions and section of seed `idx`: its global
stiffness `K` (`_dK_element`, after the stored-vs-recomputed check), its 12×12 rotation
`Rm` and its [`ElementProps`](@ref) `ep` (dual `L`, direction cosines and section, which
the deflection kernels and the shear parameters of the load fields read), from the same
`_frame_geometry` and `_frame_dual_props` that `_dK_element` and the load kernels use.
"""
function _dual_member(el::Element, idx::_SeedIndex, buf::_FrameKBuffers{Td}) where {Td}
    K = copy(_dK_element(el, idx, buf))
    Xs, Xe = _frame_dual_ends(el, idx)
    L, _, Λ = _frame_geometry(Xs, Xe, el.Ψ)
    Rm = _fill_R12!(zeros(Td, 12, 12), Λ)
    E, G, A, Ix, Iy, _, Ay, Az = _frame_dual_props(el, idx)
    ep = ElementProps(view(Rm, 1:3, 1:3), L, E, G, A, Ix, Iy, Ay, Az)
    return (K = K, Rm = Rm, ep = ep)
end

"""Member force row `row` of `el` in dual numbers: the force kernel on `K·u_e` at the
station `ξ·L`, with the loads `loads` at their dual data (`_dual_magnitude`)."""
function _dual_member_row(row::RecoveryRow, el::Element, g, u_e::AbstractVector{Float64},
                          loads, idx::_SeedIndex, sc)
    mul!(sc.Ku, g.K, u_e)
    sc.xs[1] = row.ξ * g.ep.L
    magof(l) = _dual_magnitude(l, get(idx.loads, l, _ZERO_LOAD_SEED), idx)
    F = _internal_forces_Ku!(sc.fo, el, sc.Ku, loads, sc.xs, sc.ws, g.Rm, g.ep, magof)
    return _force_entry(F, row.quantity)
end
