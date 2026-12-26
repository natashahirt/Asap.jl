# Helpers shared by the test files, included once by runtests.jl (and by
# test_type_stability.jl, which runs on its own). To run one test file alone, include
# this file first, e.g. from test/:
#   julia --project=<env> -e 'using Asap, Test, Unitful, LinearAlgebra;
#       include("test_helpers.jl"); include("loads/test_area_load.jl")'

"""
    iso_section(; t, E, ν, ρ, κ = 5/6) -> ShellSection

Isotropic `ShellSection(; t, E, ν, ρ)` with the transverse shear correction `κ` in place
of the constructor's 5/6: As = t·κ·G·I₂, G = E/(2(1 + ν)) (the Asap 0.6 `ShellTri3(...; κ)`
arithmetic, so the matrices are bitwise those of 0.6), through the direct constructor.
"""
function iso_section(; t, E, ν, ρ, κ = 5 / 6)
    s = ShellSection(; t = t, E = E, ν = ν, ρ = ρ)
    κ == 5 / 6 && return s
    kG = κ * (E / (2.0 * (1.0 + ν)))
    return ShellSection(; A = s.A, B = s.B, D = s.D, As = [t*kG 0.0; 0.0 t*kG], m = s.m, S = s.S, I = s.I, t = s.t)
end

"""
    iso_matrices(t, E, ν) -> NamedTuple

The isotropic section matrices (A, B, D, As) as plain matrices, generic in the number
type of `t` and `E` (duals, BigFloat): the `ShellSection(; t, E, ν, ρ)` formulas, for
tests that differentiate a shell kernel with respect to t or E.
"""
function iso_matrices(t, E, ν)
    c = E / (1 - ν^2)
    Dps = [c c*ν 0; c*ν c 0; 0 0 c*(1-ν)/2]
    kG = (5 / 6) * (E / (2 * (1 + ν)))
    return (; A = t .* Dps, B = zero(Dps), D = (t^3 / 12) .* Dps, As = [t*kG 0; 0 t*kG])
end

"""
    iso_seed(sec; dt = 0.0, dE = 0.0, E = NaN) -> NamedTuple

The `ParameterSeed` `shells` value for d/dp of an isotropic section (`ShellSection(; t, E,
ν, ρ)`, any shear correction) under dt/dp = `dt` and dE/dp = `dE` at fixed ν and ρ:
A, As ∝ t·E, D ∝ t³·E, m ∝ t, I ∝ t³ (the constructor's formulas), so
dA = A·(dt/t + dE/E), dD = D·(3dt/t + dE/E), dAs = As·(dt/t + dE/E), dm = m·dt/t,
dI = 3I·dt/t, with t = `sec.t`; `E`, the section's modulus, is needed only for `dE`.
"""
function iso_seed(sec::ShellSection; dt = 0.0, dE = 0.0, E = NaN)
    a, b = dt / sec.t, iszero(dE) ? 0.0 : dE / E
    return (; A = Matrix(sec.A) .* (a + b), D = Matrix(sec.D) .* (3a + b), As = Matrix(sec.As) .* (a + b),
            m = sec.m * a, I = 3 * sec.I * a)
end

"""
    assert_equilibrium(model)

Register A-11: assert that the linear static solve of a processed `model` under its own
loads is in global equilibrium (Σ reactions + Σ applied loads = 0, forces and moments about
the model's centre) at the default tolerance of [`check_equilibrium`](@ref), on a fresh
factor (`factor_stiffness`, `solve`; the model-state form was deleted, 0067 U-a). An
imbalance or a model the check refuses is recorded as a test error carrying the residuals
or the reason.
"""
assert_equilibrium(model) = @test (equilibrium(model); true)

"""
    equilibrium(model; defect! = nothing, rtol = 1e-8) -> NamedTuple

[`check_equilibrium`](@ref) of the linear static solve of `model` under its own loads (one
basis column), on a fresh factor. `defect!(F, dofs)`, when given, alters the load column
`F` on the solve DOFs `dofs` (`solve_dofs`) before the solve: a planted load-assembly
defect, whose displacements the check compares with the loads' own definitions.
"""
function equilibrium(model; defect! = nothing, rtol = 1e-8)
    f = factor_stiffness(model)
    basis = [AbstractLoad[model.loads...]]
    F = load_matrix(model, f, basis)
    defect! === nothing || defect!(view(F, :, 1), solve_dofs(f))
    return only(check_equilibrium(model, f, solve(f, F), basis; rtol))
end

"""
    planarize_xy!(model)

Restrict `model` to the global XY plane (out-of-plane z translation and x, y rotations
fixed at every node; every frame element's roll Ψ = 0), for the 2-D test models. Asap's
`planarize!` was a test-only helper and was deleted in review step 2a (D7).
"""
function planarize_xy!(model)
    foreach(n -> n.dof = _with(n.dof, [3, 4, 5], false), model.nodes)
    foreach(el -> el.Ψ = 0.0, model.frame_elements)
    return model
end

"""
    factor_events(action, getf) -> (kinds, value)

The factorizations `action()` ran on the `StiffnessFactor` that `getf()` returns, seen
from the factor itself (review step 3 A, D3: replaces the deleted analysis log): `[]` when
`getf()` is afterwards the same factor holding the same CHOLMOD object at the same
generation (used as it was); `[:refactor]` when it is the same factor and factor object at
a new generation (refactored in place on its stored symbolic analysis); `[:factor]` when
there was no factor before, or it is another `StiffnessFactor` or holds another factor
object (factored afresh); `[]` too when there is no factor afterwards. `value` is
what `action()` returned. A refactor at an unchanged generation (a factor with a
geometric stiffness) shows as `[]`.
"""
function factor_events(action, getf)
    f0 = getf()
    F0, g0 = f0 === nothing ? (nothing, 0) : (f0._F, f0._generation)
    v = action()
    f1 = getf()
    kinds = f1 === nothing ? Symbol[] :
            (f0 === nothing || f1 !== f0 || f1._F !== F0) ? [:factor] :
            f1._generation == g0 ? Symbol[] : [:refactor]
    return kinds, v
end

"""
    case_displacements(model, cases; kw...) -> Vector{Vector{Float64}}

The full displacements (m, rad) of each load case on a fresh factor (`kw`: its variant,
`geometric_stiffness`, `exclude_shells`), by the pure path: `factor_stiffness`,
`load_matrix`, `solve(f, F)`, `full_displacements`. The operations of the
`solve(model, cases; …)` adapter that 0067 D14 deleted.
"""
function case_displacements(model, cases; kw...)
    f = factor_stiffness(model; kw...)
    X = full_displacements(f, solve(f, load_matrix(model, f, cases)))
    return [X[:, j] for j in axes(X, 2)]
end

"""
    to_material_frame(el::ShellTri3, v) -> Vector (8)

The test's own map of element-axis centroid resultants v = [N; M; Q] (element frame:
`el.LCS`) to the material frame of A-497, built from the keywords with plain 3-D
algebra and none of Asap's rotation code: z_m = σẑ with σ = sign(ẑ·reference_normal),
x_m the unit projection of `material_axis` (global X if none) onto the plane, y_m =
z_m × x_m. N is a tensor, N_m = Fᵀ(E N Eᵀ)F; M and Q flip with the side (moments and
transverse shears are taken about / along z), M_m = σ Fᵀ(E M Eᵀ)F, Q_m = σ Fᵀ(E Q),
E = [x̂ ŷ], F = [x_m y_m].
"""
function to_material_frame(el::ShellTri3, v)
    x, y, z = el.LCS
    σ = sign(dot(z, collect(el.reference_normal)))
    a = all(iszero, el.material_axis) ? [1.0, 0.0, 0.0] : collect(el.material_axis)
    zm = σ * z
    xm = normalize(a - dot(a, zm) * zm)
    ym = cross(zm, xm)
    E, F = hcat(x, y), hcat(xm, ym)
    N = F' * E * [v[1] v[3]; v[3] v[2]] * E' * F
    M = σ * F' * E * [v[4] v[6]; v[6] v[5]] * E' * F
    Q = σ * F' * E * [v[7], v[8]]
    return [N[1, 1], N[2, 2], N[1, 2], M[1, 1], M[2, 2], M[1, 2], Q[1], Q[2]]
end

"""
    own_axes(nodes) -> (; material_axis, reference_normal)

`ShellTri3` keywords that put a section's axes on the element's own axes (x along edge
1→2, z the node-order normal): the convention before `material_axis` (16 Dec 2026), for
element-level tests that check the kernel against the section's matrices in element axes.
"""
function own_axes(nodes)
    p = [collect(Float64, nd.position) for nd in nodes]
    x = p[2] - p[1]
    return (; material_axis = Tuple(x), reference_normal = Tuple(cross(x, p[3] - p[1])))
end

"""`t` with entries `idx` replaced by `v` (one value, or one per index): the whole-field
form of an in-place write into a tuple input field (`node.dof`, `spring.stiffness`),
which proposal 0060 makes immutable, e.g. `n.dof = _with(n.dof, 1:3, false)`."""
function _with(t::Tuple, idx, v)
    ix = collect(idx)
    vals = v isa Union{AbstractVector, Tuple} ? v : fill(v, length(ix))
    return ntuple(i -> (j = findfirst(==(i), ix); j === nothing ? t[i] : vals[j]), length(t))
end

"""
    floor_model(shells) -> Model

A model of the floor `shells` alone (their nodes, in order of first appearance; no loads),
for `condense_floor(model, retained)`: a floor is condensed through its model (A-768).
"""
floor_model(shells) = Model(unique(n for s in shells for n in s.nodes), shells, Asap.AbstractLoad[])

"""`condense_floor` with the internal content cache (0067 P3: `cache` is not a public keyword)."""
_cf_cached(m, retained, cache; factor = 1.0) = Asap._condense_floor(m, retained; factor, cache,
    planar_rtol = Asap.FLOOR_PLANAR_RTOL, pivot_rtol = Asap.PIVOT_RTOL)

"""
    link!(model, links) -> model

Put `links` in `model.links` and cover the edit (proposal 0061: the model owns its links):
`update!(model; values_only = true)` on a processed model, `process!` otherwise.
"""
function link!(m, links)
    append!(m.links, links)
    m._processed ? update!(m; values_only = true) : process!(m)
    return m
end

# ---- Published-reference rows (proposal 0023 amendment D164b) --------------------------

"""One published-reference check: the fields of [`reference_check`](@ref) and its result."""
const ReferenceRow = @NamedTuple{source::String, reference::String, label::String, kind::Symbol,
                                 expected::Float64, value::Float64, unit::String,
                                 rtol::Float64, atol::Float64, judgment::Bool, pass::Bool}

"""The rows recorded by `reference_check` in this run; `runtests.jl` empties it first.
Not locked: calls are single-task."""
const REFERENCE_ROWS = ReferenceRow[]

"""
    reference_check(; source, reference, label, kind, expected, value, unit,
                      rtol = 0, atol = 0, judgment = false) -> Bool

A comparison of an Asap result with a published source (0023 D164b), called as
`@test reference_check(...)`. `source` is a corpus `source_id`; `reference` the example,
equation or table with its page (`"Ex. 1, PDF p. 39"`); `label` one scalar; `kind` is
`:value` (a number printed in the source) or `:formula` (an equation in the source,
evaluated by the test); `expected` the number in the printed unit named by `unit`, and
`value` Asap's result converted to that unit. Throws on an empty `source`, `reference`
or `label`, on tolerances not both ≥ 0 with one > 0, on any other `kind`, and on a
repeated (source, reference, label). Appends one row to `REFERENCE_ROWS` and returns
`isapprox(value, expected; rtol, atol)`.
"""
function reference_check(; source, reference, label, kind, expected, value, unit,
                         rtol = 0, atol = 0, judgment = false)
    (isempty(source) || isempty(reference) || isempty(label)) &&
        throw(ArgumentError("reference_check: empty source, reference or label ($(repr(source)), $(repr(reference)), $(repr(label)))"))
    (rtol >= 0 && atol >= 0 && (rtol > 0 || atol > 0)) ||
        throw(ArgumentError("reference_check: tolerances must be ≥ 0 with one > 0 (rtol = $rtol, atol = $atol) for $(repr(label))"))
    kind in (:value, :formula) ||
        throw(ArgumentError("reference_check: kind must be :value or :formula, got $(repr(kind)) for $(repr(label))"))
    any(r -> r.source == source && r.reference == reference && r.label == label, REFERENCE_ROWS) &&
        throw(ArgumentError("reference_check: duplicate key ($(repr(source)), $(repr(reference)), $(repr(label)))"))
    pass = isapprox(value, expected; rtol = rtol, atol = atol)
    push!(REFERENCE_ROWS, (; source = String(source), reference = String(reference), label = String(label),
                           kind, expected = Float64(expected), value = Float64(value), unit = String(unit),
                           rtol = Float64(rtol), atol = Float64(atol), judgment = Bool(judgment), pass))
    return pass
end

# ---- Angle-ply sections for element tests (register A-750 / A-753) ---------------------

"""
    _angle_ply_section(plies; offset = 0.0) -> ShellSection

A ply-stack section whose plies may be at any angle, for tests of the shell element, the
material axis and the laminate sums. `ShellSection(plies)` refuses angles other than 0/90
(interim guard, register A-753), because its layered transverse shear stiffness (A-750) is
built for 0/90 plies only. A, B, D, m, S, I are Asap's own sums (`Asap._ply_sums`); `As` is
the pre-A-750 parabolic weight Σ (5/4)·Q̄tsₖ·[(zₖ − zₖ₋₁) − (4/3)(zₖ³ − zₖ₋₁³)/h²] (z from the
mid-plane), operation for operation the 0.8.0 constructor, so these tests keep their
numbers. That As is a positive-definite test input only, not a laminate's shear stiffness.
"""
function _angle_ply_section(plies; offset = 0.0)
    s = Asap._ply_sums(plies, offset)
    h = s.t
    As = zero(Asap.SMatrix{2, 2, Float64, 4})
    zm = -h / 2
    for p in s.plies
        mb, mt = zm, zm + p.t
        As += (5.0 / 4.0) .* Asap._ply_Qts_bar(p) .* ((mt - mb) - (4.0 / 3.0) * (mt^3 - mb^3) / h^2)
        zm = mt
    end
    return ShellSection(; A = s.A, B = s.B, D = s.D, As = (As + transpose(As)) / 2,
                        m = s.m, S = s.S, I = s.I, t = h)
end
