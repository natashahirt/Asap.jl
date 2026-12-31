# Proposal 0060: the readers and the derived objects (§2.7, §2.7a, §2.8). T1 (every
# reader against a write at every level), T1a (every input field of the table marks its
# level), T4 (derived objects), T4a (stale solutions), T6 (ownership and copies), T8
# (seeds leave the log alone), and the build-adaptation tests (17 Dec 2026).
using Asap, Test, LinearAlgebra, ForwardDiff
using Asap: ElementDisplacements, ElementForceAndDisplacement, ElementInternalForces,
    ShellInternalForces, assemble_mass_matrix, assemble_mass_matrix!, bending_moments!,
    build_condensation, compliance_gradient, condense_floor_adjoint, critical_load_factor,
    demand_adjoint, displacements, drift_participation, geometric_stiffness,
    get_elemental_loads, is_stable, linear_response, natural_frequencies,
    solve_condensed   # internal (0067: not exported)

const _RD_SEC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
const _RD_SLAB = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)

# -----------------------------------------------------------------------------
# Fixtures. Each returns `h`, a NamedTuple with the model `m` and the objects the level
# writes touch. A level write assigns a field its own value: an edit that changes nothing
# (an undo is an edit, 0060 §2.4), so a reader that must not refuse computes what it
# would have computed anyway.
# -----------------------------------------------------------------------------

# A portal frame under gravity and sway, with a member load on the beam: the linear,
# buckling, P-Δ, modal and sensitivity readers all run on it.
function _rd_portal()
    ns = [Node([0.0, 0.0, 0.0], :fixed), Node([0.0, 0.0, 3.0], :free),
          Node([4.0, 0.0, 3.0], :free), Node([4.0, 0.0, 0.0], :fixed)]
    els = Element[Element(ns[1], ns[2], _RD_SEC), Element(ns[2], ns[3], _RD_SEC),
                  Element(ns[3], ns[4], _RD_SEC)]
    l = NodeForce(ns[2], [1e3, 0.0, -1e5])
    loads = Asap.AbstractLoad[l, NodeForce(ns[3], [0.0, 0.0, -1e5]), LineLoad(els[2], [0.0, 0.0, -1e3])]
    m = Model(ns, els, loads)
    process!(m)
    return (; m, n = ns[2], el = els[2], load = l, basis = [Asap.AbstractLoad[l]])
end
const _RD_FRAME_WRITES = (1 => (h -> (h.load.value = h.load.value), "value"),
                          2 => (h -> (h.el.section = h.el.section), "section"),
                          3 => (h -> (h.n.position = h.n.position), "position"),
                          5 => (h -> (h.n.dof = h.n.dof), "dof"))

# A meshed slab with regions (region_cut), pinned on its outline and fixed at a column.
const _RD_RECT = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
_rd_regions() = [ShellRegion([(0.0, 0.0), (3.3, 0.0), (2.7, 4.0), (0.0, 4.0)]; id = :L, family = :halves),
                 ShellRegion([(3.3, 0.0), (6.0, 0.0), (6.0, 4.0), (2.7, 4.0)]; id = :R, family = :halves)]
function _rd_slab()
    corners = [Node([p[1], p[2], 0.0], :pinned) for p in _RD_RECT]
    col = Node([3.0, 2.0, 0.0], :fixed)
    regions = _rd_regions()
    shells = Shell(corners, _RD_SLAB; edge_support_type = :pinned, target_edge_length = 1.0,
                   interior_nodes = [col], regions)
    l = AreaLoad(shells, 5e3)
    m = Model(Node[], shells, Asap.AbstractLoad[l])
    process!(m)
    sh = m.shell_elements[1]
    n = sh.nodes[findfirst(x -> x.dof[3], sh.nodes)]
    return (; m, shells = collect(m.shell_elements), sh, n, load = l, regions)
end
const _RD_SHELL_WRITES = (1 => (h -> (h.load.pressure = h.load.pressure), "pressure"),
                          2 => (h -> (h.sh.section = h.sh.section), "section"),
                          3 => (h -> (h.n.position = h.n.position), "position"),
                          4 => (h -> (h.sh.membrane_only = h.sh.membrane_only), "membrane_only"),
                          5 => (h -> (h.n.dof = h.n.dof), "dof"))

# A plate on two edges, its shells owned by the model: the floor condensation readers.
function _rd_plate()
    n = 4
    grid = [Node([(i - 1) * 0.25, (j - 1) * 0.25, 0.0], (i == 1 || i == n + 1) ? :fixed : :free)
            for i in 1:(n + 1), j in 1:(n + 1)]
    shells = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(shells, ShellTri3((a, b, c), _RD_SLAB), ShellTri3((a, c, d), _RD_SLAB))
    end
    l = NodeForce(grid[3, 3], [0.0, 0.0, -1e3])
    m = Model(vec(grid), shells, Asap.AbstractLoad[l])
    process!(m)
    retained = [grid[1, 1], grid[5, 1], grid[1, 5], grid[5, 5], grid[3, 3]]
    return (; m, shells = collect(m.shell_elements), sh = m.shell_elements[1], n = grid[3, 3],
            load = l, retained, grid)
end
const _RD_PLATE_WRITES = (1 => (h -> (h.load.value = h.load.value), "value"),
                          _RD_SHELL_WRITES[2:end]...)

_rd_seeds(h) = [ParameterSeed(frames = [h.el => (; E = 1.0)])]
_rd_rows() = [RecoveryRow(q, 2, 0, 0.5) for q in (:P, :Mz, :My)]

# name => (fixture, setup(h) -> ctx, read(h, ctx)). `setup` builds the state the reader
# reads (a solve, a factor, a map) before the write; `read` is the call under test.
const _RD_CASES = Dict{Symbol, Tuple{Function, Function, Function}}(
    # solves and the factor
    :solve => (_rd_portal, h -> (f = factor_stiffness(h.m); (; f, F = load_matrix(h.m, f, h.basis))),
               (h, c) -> solve(c.f, c.F)),
    :factor_stiffness => (_rd_portal, h -> nothing, (h, c) -> factor_stiffness(h.m)),
    :refactor! => (_rd_portal, h -> factor_stiffness(h.m), (h, f) -> refactor!(f, h.m)),
    :load_matrix => (_rd_portal, h -> factor_stiffness(h.m), (h, f) -> load_matrix(h.m, f, h.basis)),
    :solve_dofs => (_rd_portal, h -> factor_stiffness(h.m), (h, f) -> solve_dofs(f)),
    :load_vector => (_rd_portal, h -> nothing, (h, c) -> load_vector(h.m)),
    :full_displacements => (_rd_portal,
        h -> (f = factor_stiffness(h.m); (; f, U = solve(f, load_matrix(h.m, f, h.basis)))),
        (h, c) -> full_displacements(c.f, c.U)),
    :build_condensation => (_rd_portal, h -> nothing,
        (h, c) -> build_condensation(h.m, [h.n.globalID[1]])),
    :solve_condensed => (_rd_portal, h -> build_condensation(h.m, [h.n.globalID[1]]),
        (h, cond) -> solve_condensed(cond, h.m, h.basis)),
    :cell_unit_basis => (_rd_slab, h -> nothing, (h, c) -> cell_unit_basis(h.m, [h.shells[1:2]])),
    :chord_geometric_stiffness => (_rd_portal, h -> nothing,
        (h, c) -> chord_geometric_stiffness(h.m, [h.el], [-1.0e3])),
    :unreduced_chord_geometric_stiffness => (_rd_portal, h -> nothing,
        (h, c) -> unreduced_chord_geometric_stiffness(h.m, [h.el], [-1.0e3])),
    # recovery
    :recovery_map => (_rd_portal, h -> factor_stiffness(h.m),
        (h, f) -> recovery_map(h.m, f, _rd_rows(), h.basis)),
    :demands! => (_rd_portal,
        h -> (f = factor_stiffness(h.m); U = solve(f, load_matrix(h.m, f, h.basis));
              (; f, U, rm = recovery_map(h.m, f, _rd_rows(), h.basis))),
        (h, c) -> demands!(zeros(3, 1), c.rm, c.f, c.U)),
    :region_cut => (_rd_slab, h -> region_triangles(h.shells, h.regions),
        (h, tri) -> region_cut(h.m, h.shells, h.regions, tri, :L, [2])),
    # the solved state
    :post_process! => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> Asap.post_process!(h.m)),
    :displacements => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> displacements(h.m, 1.0)),
    :ElementInternalForces => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> ElementInternalForces(h.el, h.m)),
    :ElementDisplacements => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> ElementDisplacements(h.el, h.m)),
    :ElementForceAndDisplacement => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"),
        (h, c) -> ElementForceAndDisplacement(h.el, h.m, get_elemental_loads(h.m)[h.el.elementID])),
    :ShellInternalForces => (_rd_slab, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> ShellInternalForces(h.m)),
    :check_equilibrium => (_rd_portal, h -> (f = factor_stiffness(h.m); (; f, U = solve(f, load_matrix(h.m, f, h.basis)))),
        (h, c) -> check_equilibrium(h.m, c.f, c.U, h.basis)),
    :element_deflection_profiles => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"),
        (h, c) -> Asap.element_deflection_profiles(h.m, h.m.u, h.m.loads)),
    :element_max_deflections => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"),
        (h, c) -> Asap.element_max_deflections(h.m, h.m.u, h.m.loads)),
    :frame_loads_by_element => (_rd_portal, h -> nothing, (h, c) -> Asap.frame_loads_by_element(h.m, h.m.loads)),
    :get_elemental_loads => (_rd_portal, h -> nothing, (h, c) -> get_elemental_loads(h.m)),
    # eigen and second order
    :modal_analysis => (_rd_portal, h -> nothing, (h, c) -> modal_analysis(h.m; n_modes = 2)),
    :natural_frequencies => (_rd_portal, h -> nothing, (h, c) -> natural_frequencies(h.m; n_modes = 2)),
    :modal_participation => (_rd_portal, h -> modal_analysis(h.m; n_modes = 2),
        (h, r) -> modal_participation(h.m, r)),
    :assemble_mass_matrix => (_rd_portal, h -> nothing, (h, c) -> assemble_mass_matrix(h.m)),
    :assemble_mass_matrix! => (_rd_portal, h -> nothing,
        (h, c) -> assemble_mass_matrix!(zeros(h.m.nDOFs, h.m.nDOFs), h.m)),
    :assemble_geometric_stiffness => (_rd_portal, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> assemble_geometric_stiffness(h.m)),
    :geometric_stiffness => (_rd_slab, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> geometric_stiffness(h.sh, h.m)),
    :solve_buckling! => (_rd_portal, h -> nothing, (h, c) -> solve_buckling!(h.m; n = 2)),
    :critical_load_factor => (_rd_portal, h -> nothing, (h, c) -> critical_load_factor(h.m)),
    :is_stable => (_rd_portal, h -> nothing, (h, c) -> is_stable(h.m)),
    :solve_pdelta! => (_rd_portal, h -> nothing, (h, c) -> solve_pdelta!(h.m; tol = 1e-8, max_iter = 100)),
    # tangents and adjoints
    :displacement_tangent => (_rd_portal, h -> (Asap._first_order_state!(h.m, "test"); factor_stiffness(h.m)),
        (h, f) -> displacement_tangent(h.m, f, h.m.u, _rd_seeds(h))),
    :displacement_adjoint => (_rd_portal, h -> (Asap._first_order_state!(h.m, "test"); factor_stiffness(h.m)),
        (h, f) -> displacement_adjoint(h.m, f, h.m.u, ones(h.m.nDOFs), _rd_seeds(h))),
    :compliance_gradient => (_rd_portal,
        h -> (f = factor_stiffness(h.m); (; f, U = solve(f, load_matrix(h.m, f, h.basis)))),
        (h, c) -> compliance_gradient(h.m, c.f, c.U, h.basis, _rd_seeds(h))),
    :demand_tangent => (_rd_portal,
        h -> (f = factor_stiffness(h.m); U = solve(f, load_matrix(h.m, f, h.basis));
              (; f, U, rm = recovery_map(h.m, f, _rd_rows(), h.basis),
                 dU = displacement_tangent(h.m, f, U, h.basis, _rd_seeds(h)))),
        (h, c) -> demand_tangent(h.m, c.f, c.rm, c.U, c.dU, h.basis, _rd_seeds(h))),
    :demand_adjoint => (_rd_portal,
        h -> (f = factor_stiffness(h.m); U = solve(f, load_matrix(h.m, f, h.basis));
              (; f, U, rm = recovery_map(h.m, f, _rd_rows(), h.basis))),
        (h, c) -> demand_adjoint(h.m, c.f, c.rm, c.U, ones(3, 1), h.basis, _rd_seeds(h))),
    :modal_tangent => (_rd_portal, h -> modal_analysis(h.m; n_modes = 2),
        (h, r) -> modal_tangent(h.m, r, [1], _rd_seeds(h))),
    :modal_cluster_tangent => (_rd_portal, h -> modal_analysis(h.m; n_modes = 2),
        (h, r) -> modal_cluster_tangent(h.m, r, 1:1, _rd_seeds(h))),
    :mode_shape_tangent => (_rd_portal, h -> modal_analysis(h.m; n_modes = 2),
        (h, r) -> mode_shape_tangent(h.m, r, 1:1, _rd_seeds(h))),
    :modal_participation_tangent => (_rd_portal, h -> modal_analysis(h.m; n_modes = 2),
        (h, r) -> modal_participation_tangent(h.m, r, 1:1, _rd_seeds(h))),
    :buckling_tangent => (_rd_portal, h -> (r = solve_buckling!(h.m; n = 2); (; r, f = factor_stiffness(h.m))),
        (h, c) -> buckling_tangent(h.m, c.f, c.r, [1], _rd_seeds(h))),
    :pdelta_tangent => (_rd_portal, h -> solve_pdelta!(h.m; tol = 1e-12, max_iter = 100),
        (h, c) -> pdelta_tangent(h.m, h.m.u, _rd_seeds(h))),
    :pdelta_adjoint => (_rd_portal, h -> solve_pdelta!(h.m; tol = 1e-12, max_iter = 100),
        (h, c) -> pdelta_adjoint(h.m, h.m.u, ones(h.m.nDOFs), _rd_seeds(h))),
    :pdelta_demand_tangent => (_rd_portal, h -> solve_pdelta!(h.m; tol = 1e-12, max_iter = 100),
        (h, c) -> pdelta_demand_tangent(h.m, _rd_rows(), _rd_seeds(h))),
    :pdelta_demand_adjoint => (_rd_portal, h -> solve_pdelta!(h.m; tol = 1e-12, max_iter = 100),
        (h, c) -> pdelta_demand_adjoint(h.m, _rd_rows(), ones(3), _rd_seeds(h))),
    :changed_solve => (_rd_portal,
        h -> (f = factor_stiffness(h.m); (; f)),
        (h, c) -> changed_solve(h.m, c.f, [ElementChange(h.el, 0.1 .* h.el.K)], h.basis[1])),
    :change_ranking => (_rd_portal, h -> (Asap._first_order_state!(h.m, "test"); factor_stiffness(h.m)),
        (h, f) -> change_ranking(h.m, f, h.m.u, ones(h.m.nDOFs), [ElementChange(h.el, 0.1 .* h.el.K)])),
    :drift_participation => (_rd_portal, h -> (Asap._first_order_state!(h.m, "test"); factor_stiffness(h.m)),
        (h, f) -> drift_participation(h.m, f, h.m.u, Float64.(1:h.m.nDOFs .== h.n.globalID[1]))),
    :linear_response => (_rd_portal, h -> factor_stiffness(h.m),
        (h, f) -> linear_response(h.m, f, load_vector(h.m))),
    # the floor condensation (through its model, 0061 §3.3)
    :condense_floor => (_rd_plate, h -> nothing, (h, c) -> condense_floor(h.m, h.retained)),
    :recover_floor_displacements => (_rd_plate, h -> condense_floor(h.m, h.retained),
        (h, fc) -> recover_floor_displacements(fc, zeros(2 * length(h.retained)))),
    :condense_floor_load => (_rd_plate, h -> condense_floor(h.m, h.retained),
        (h, fc) -> condense_floor_load(fc, zeros(2 * length(fc.nodes)))),
    :scaled_floor_stiffness => (_rd_plate, h -> condense_floor(h.m, h.retained),
        (h, fc) -> scaled_floor_stiffness(fc, 2.0)),
    :condense_floor_tangent => (_rd_plate, h -> condense_floor(h.m, h.retained),
        (h, fc) -> condense_floor_tangent(fc, h.shells, [ParameterSeed(nodes = [h.grid[3, 3] => (1.0, 0.0, 0.0)])])),
    :condense_floor_adjoint => (_rd_plate, h -> condense_floor(h.m, h.retained),
        (h, fc) -> condense_floor_adjoint(fc, h.shells, ones(size(fc.S)),
                                          [ParameterSeed(nodes = [h.grid[3, 3] => (1.0, 0.0, 0.0)])])),
)

_rd_writes(fixture) = fixture === _rd_portal ? _RD_FRAME_WRITES :
                      fixture === _rd_slab ? _RD_SHELL_WRITES : _RD_PLATE_WRITES

_rd_tracked_types() = (Asap.Model, StiffnessFactor, Asap.RecoveryMap, Asap.RigidLinkCondensation,
                       Asap.FloorCondensation)
function _rd_takes_tracked(x)
    for m in methods(x)
        m.module === Asap || continue
        sig = Base.unwrap_unionall(m.sig)
        any(p -> p isa Type && p !== Union{} && any(T -> p <: T, _rd_tracked_types()),
            sig.parameters[2:end]) && return true
    end
    return false
end

@testset "0060 readers and derived objects" begin

@testset "T1 meta: every exported function taking a model or derived object is classified" begin
    for n in names(Asap)
        isdefined(Asap, n) || continue
        x = getfield(Asap, n)
        (x isa Function || x isa Type) || continue
        _rd_takes_tracked(x) || continue
        @test (n in keys(Asap._READERS)) ⊻ (n in Asap._NON_READERS)
    end
    for n in (keys(Asap._READERS)..., Asap._NON_READERS...)
        @test isdefined(Asap, n)
    end
    @test Set(keys(_RD_CASES)) == Set(keys(Asap._READERS))      # each reader has a T1 case
end

@testset "T1: $(name) against a write at every level" for name in sort(collect(keys(Asap._READERS)))
    lo = Asap._READERS[name]
    fixture, setup, read = _RD_CASES[name]
    for (lv, (w!, field)) in _rd_writes(fixture)
        h = fixture()
        c = setup(h)
        w!(h)
        err = try read(h, c); nothing catch e; e end
        if lv >= lo
            ok = err isa ArgumentError && occursin("field `$field`", err.msg) &&
                 occursin(Asap._COVERING_CALL[lv], err.msg)
            ok || @info "T1 $name, level $lv" err
            @test ok
        else
            err === nothing || @info "T1 $name, level $lv" err
            @test err === nothing
        end
    end
end

@testset "T1c: the first-order-state readers name themselves in the stale-edit refusal (0067 P1)" begin
    for name in (:solve_buckling!, :critical_load_factor, :solve_pdelta!)
        fixture, setup, read = _RD_CASES[name]
        for (lv, (w!, field)) in _rd_writes(fixture)   # a write at every level, no update!
            h = fixture(); c = setup(h)
            w!(h)
            err = try read(h, c); nothing catch e; e end
            ok = err isa ArgumentError && startswith(err.msg, "$name: ")
            ok || @info "T1c $name, level $lv" err
            @test ok
        end
    end
end

# The methods T1 does not reach by name: the model-free readers of 0060 §2.7 (a caller's
# `u` or loads) and the `condense_floor` build, which snapshots the counts (§2.8). They
# take elements, not a model, so the T1 meta test does not classify them.
_RD_MODEL_FREE = (
    (:ElementInternalForces_loads, 1, _rd_portal, h -> Asap._first_order_state!(h.m, "test"),
     (h, c) -> ElementInternalForces(h.el, h.m, Asap.AbstractLoad[])),
    (:ShellInternalForces_u, 1, _rd_slab, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> ShellInternalForces(h.sh, h.m.u)),
    (:bending_moments!, 1, _rd_slab, h -> Asap._first_order_state!(h.m, "test"), (h, c) -> bending_moments!(zeros(3), h.sh, h.m.u)),
    # (element, loads) replaced by (element, model, loads) (register A-718, as A-707)
    (:ElementDisplacements_loads, 1, _rd_portal, h -> Asap._first_order_state!(h.m, "test"),
     (h, c) -> ElementDisplacements(h.el, h.m, Asap.AbstractLoad[])),
    (:element_deflection_profile, 1, _rd_portal, h -> Asap._first_order_state!(h.m, "test"),   # model form (A-718)
     (h, c) -> Asap.element_deflection_profile(h.el, h.m, h.m.u, Asap.AbstractLoad[])),
    # the prescribed-membrane K_G reads no solved state: structure levels only
    (:assemble_geometric_stiffness_σ, 2, _rd_slab, h -> nothing,
     (h, c) -> assemble_geometric_stiffness(h.m, [-1000.0, 0.0, 0.0])))

@testset "T1b: $(name) against a write at every level" for (name, lo, fixture, setup, read) in _RD_MODEL_FREE
    for (lv, (w!, field)) in _rd_writes(fixture)
        h = fixture()
        c = setup(h)
        w!(h)
        err = try read(h, c); nothing catch e; e end
        if lv >= lo
            ok = err isa ArgumentError && occursin("field `$field`", err.msg) &&
                 occursin(Asap._COVERING_CALL[lv], err.msg)
            ok || @info "T1b $name, level $lv" err
            @test ok
        else
            err === nothing || @info "T1b $name, level $lv" err
            @test err === nothing
        end
    end
end

@testset "T1a: every input field marks its level, once" begin
    h = _rd_portal(); s = _rd_slab()
    sp = Spring(h.n; kz = 1e6); add_springs!(h.m, sp)
    lk = RigidLink(h.n, h.m.nodes[3])
    tl = TributaryLoad(h.el, [0.0, 0.5, 1.0], [1.0, 1.0, 1.0], 1e3)
    objs = Any[h.n, h.el, s.sh, sp, lk, h.load, NodeMoment(h.n, [0.0, 1.0, 0.0]), h.m.loads[3],
               PointLoad(h.el, 0.5, [0.0, 0.0, -1.0]), tl, s.load]
    seen = Set{DataType}()
    for x in objs
        log = Asap.EditLog()
        Asap._own!(log, x)
        push!(seen, typeof(x))
        noted = Set{Int}()
        for (f, lv) in pairs(Asap._inputs(typeof(x)))
            lv == Asap._REFUSED && continue
            b = Asap._counts(log)
            v = getproperty(x, f)
            v = v isa Asap._Frozen ? collect(v) :
                (f === :material_axis && all(iszero, v)) ? nothing : v   # (0,0,0) is the constructor's `nothing`
            setproperty!(x, f, v)
            @test Asap._counts(log) .- b == ntuple(k -> k == lv ? 1 : 0, 5)
            lv in noted || @test log.first[lv].field === f     # the first edit of its level is noted
            push!(noted, lv)
        end
    end
    # every tracked type is exercised
    @test all(T -> any(S -> S <: T, seen), Base.uniontypes(Asap._Tracked))
end

@testset "T4: derived objects refuse after a covered edit; a rebuild matches a fresh one" begin
    # factor (S2: solve(f, F) after a covered section edit)
    h = _rd_portal()
    f = factor_stiffness(h.m); F = load_matrix(h.m, f, h.basis)
    h.el.section = Section(; A = 0.02, E = 200e9, G = 80e9, Iz = 2e-4, Iy = 1e-4, J = 4e-5, ρ = 7850.0)
    update!(h.m; values_only = true)
    @test_throws r"StiffnessFactor was built before an edit.*field `section`" solve(f, F)
    @test_throws ArgumentError load_matrix(h.m, f, h.basis)     # the generation check fires first
    refactor!(f, h.m)
    g = _rd_portal(); g.el.section = h.el.section; process!(g.m)
    fg = factor_stiffness(g.m)
    @test solve(f, load_matrix(h.m, f, h.basis)) == solve(fg, load_matrix(g.m, fg, g.basis))
    # recovery map (E3: a load edit covered by update!(loads_only) leaves the map's C stale)
    h = _rd_portal()
    ll = h.m.loads[3]
    basis = [Asap.AbstractLoad[ll]]
    f = factor_stiffness(h.m); rm = recovery_map(h.m, f, _rd_rows(), basis)
    ll.value = (0.0, 0.0, -2e3)
    update!(h.m; loads_only = true)
    U = solve(f, load_matrix(h.m, f, basis))                     # the factor is still good
    @test_throws r"RecoveryMap was built before an edit.*LineLoad.*field `value`" demands!(zeros(3, 1), rm, f, U)
    rm2 = recovery_map(h.m, f, _rd_rows(), basis)
    g = _rd_portal(); g.m.loads[3].value = (0.0, 0.0, -2e3); update!(g.m; loads_only = true)
    fg = factor_stiffness(g.m); bg = [Asap.AbstractLoad[g.m.loads[3]]]
    Ug = solve(fg, load_matrix(g.m, fg, bg))
    @test demands!(zeros(3, 1), rm2, f, U) == demands!(zeros(3, 1), recovery_map(g.m, fg, _rd_rows(), bg), fg, Ug)
    # S3: a map after a covered value edit (generation check and snapshot)
    h = _rd_portal()
    f = factor_stiffness(h.m); U = solve(f, load_matrix(h.m, f, h.basis)); rm = recovery_map(h.m, f, _rd_rows(), h.basis)
    h.el.section = h.el.section
    update!(h.m; values_only = true); refactor!(f, h.m)
    @test_throws ArgumentError demands!(zeros(3, 1), rm, f, U)  # the generation check fires first
    # rigid-link condensation: refactoring its internal factor does not make it current
    h = _rd_portal()
    cond = build_condensation(h.m, [h.n.globalID[1]])
    h.el.section = h.el.section
    update!(h.m; values_only = true)
    @test_throws ArgumentError solve_condensed(cond, h.m, h.basis)
    c2 = build_condensation(h.m, [h.n.globalID[1]]; factor = cond.fact_II)
    @test solve_condensed(c2, h.m, h.basis) == solve_condensed(build_condensation(h.m, [h.n.globalID[1]]), h.m, h.basis)
    # floor condensation
    p = _rd_plate()
    fc = condense_floor(p.m, p.retained)
    p.n.position = (p.n.position[1] + 0.01, p.n.position[2], 0.0)
    update!(p.m; geometry = true)
    @test_throws r"FloorCondensation was built before an edit.*field `position`" scaled_floor_stiffness(fc, 2.0)
    q = _rd_plate(); q.n.position = p.n.position; process!(q.m)
    @test condense_floor(p.m, p.retained).S == condense_floor(q.m, q.retained).S
    # a floor is condensed through its model only: the element form is gone (A-768), so a
    # floor of two models, or of a model and none, cannot be asked for
    @test !hasmethod(condense_floor, Tuple{Vector{ShellTri3}, Vector{Node}})
    @test !hasmethod(scaled_floor_stiffness, Tuple{Vector{ShellTri3}, Vector{Node}, Float64})
end

@testset "T4a: covered edits make the solved state stale until solve!" begin
    solved_readers = (m -> Asap.post_process!(m), m -> displacements(m, 1.0),
                      m -> ElementInternalForces(m.frame_elements[2], m),
                      m -> ElementDisplacements(m.frame_elements[2], m),
                      m -> assemble_geometric_stiffness(m))   # K_G reads the element forces
    # element_deflection_profiles and element_max_deflections take the caller's u and are
    # not solved-state readers (user, 18 Dec 2026): see the test below.
    covering = (1 => (; loads_only = true), 2 => (; values_only = true), 3 => (; geometry = true), 5 => nothing)
    for (lv, (w!, _)) in _RD_FRAME_WRITES
        kw = Dict(covering)[lv]
        for r in solved_readers
            h = _rd_portal(); Asap._first_order_state!(h.m, "test")
            w!(h)
            kw === nothing ? process!(h.m) : update!(h.m; kw...)
            @test_throws "solved state" r(h.m)
            Asap._first_order_state!(h.m, "test")
            @test (r(h.m); true)
        end
    end
    # shells
    s = _rd_slab(); Asap._first_order_state!(s.m, "test"); update!(s.m; loads_only = true)
    @test_throws "solved state" ShellInternalForces(s.m)
    # the critic's probe (0060 §2.7a): move a node, update!(geometry), the old moment is refused
    h = _rd_portal(); Asap._first_order_state!(h.m, "test")
    h.n.position = (0.0, 0.0, 3.5)
    update!(h.m; geometry = true)
    @test_throws "solved state" ElementInternalForces(h.el, h.m)
    Asap._first_order_state!(h.m, "test")
    g = _rd_portal(); g.n.position = (0.0, 0.0, 3.5); process!(g.m); Asap._first_order_state!(g.m, "test")
    @test h.m.u == g.m.u
    @test ElementInternalForces(h.el, h.m).My == ElementInternalForces(g.el, g.m).My
end

@testset "deflection profiles take the caller's u (user, 18 Dec 2026)" begin
    # A u from solve(f, F) on a model never solve!d is accepted and gives the profiles of
    # the same u after solve!.
    h = _rd_portal()
    f = factor_stiffness(h.m)
    u = full_displacements(f, solve(f, load_matrix(h.m, f, [Asap.AbstractLoad[h.m.loads...]])))[:, 1]
    p0 = Asap.element_deflection_profiles(h.m, u, h.m.loads)
    d0 = Asap.element_max_deflections(h.m, u, h.m.loads)
    Asap._first_order_state!(h.m, "test")
    @test maximum(abs, u .- h.m.u) <= 1e-12 * maximum(abs, h.m.u)
    p1 = Asap.element_deflection_profiles(h.m, h.m.u, h.m.loads)
    @test all(maximum(abs, a .- b) <= 1e-12 * maximum(abs, b) + 1e-300 for (a, b) in zip(p0, p1))
    @test any(b -> maximum(abs, b) > 0, p1)
    @test keys(d0) == keys(Asap.element_max_deflections(h.m, h.m.u, h.m.loads))
    # A structural edit after u was sized, not followed by update!, is refused at every level.
    for (lv, (w!, field)) in _RD_FRAME_WRITES
        g = _rd_portal(); fg = factor_stiffness(g.m)
        ug = full_displacements(fg, solve(fg, load_matrix(g.m, fg, [Asap.AbstractLoad[g.m.loads...]])))[:, 1]
        w!(g)
        @test_throws "field `$field`" Asap.element_deflection_profiles(g.m, ug, g.m.loads)
        @test_throws "field `$field`" Asap.element_max_deflections(g.m, ug, g.m.loads)
    end
    # The no-u readers still need a solved model.
    @test_throws "solved state" displacements(_rd_portal().m, 1.0)
end

@testset "critic fixes (17 Dec 2026)" begin
    # A basis load outside model.loads is owned by the map: its edit is refused (0060 §2.5).
    h = _rd_portal(); f = factor_stiffness(h.m)
    q = NodeForce(h.n, [0.0, 0.0, -1e3]); basis = [Asap.AbstractLoad[q]]
    rm = recovery_map(h.m, f, _rd_rows(), basis)
    @test q._log === h.m._log
    q.value = (0.0, 0.0, -2e3)
    update!(h.m; loads_only = true)
    U = solve(f, load_matrix(h.m, f, basis))
    @test_throws r"RecoveryMap was built before an edit.*NodeForce.*field `value`" demands!(zeros(3, 1), rm, f, U)

    # add_springs! rewrites S: the solved state and an older factor are stale until solve!.
    h = _rd_portal(); Asap._first_order_state!(h.m, "test"); f = factor_stiffness(h.m); F = load_matrix(h.m, f, h.basis)
    add_springs!(h.m, Spring(h.n; kx = 1e6))
    @test_throws "solved state" ElementInternalForces(h.el, h.m)
    @test_throws "changed its stiffness" solve(f, F)
    Asap._first_order_state!(h.m, "test")
    g = _rd_portal(); add_springs!(g.m, Spring(g.n; kx = 1e6)); Asap._first_order_state!(g.m, "test")
    @test h.m.u == g.m.u

    # Modal participation of shapes from before a stiffness-only edit (M unchanged).
    h = _rd_portal(); r = modal_analysis(h.m; n_modes = 2)
    @test (modal_participation(h.m, r); true)
    h.el.section = Section(; A = 0.01, E = 100e9, G = 40e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
    update!(h.m; values_only = true)
    @test_throws "not an eigenpair" modal_participation(h.m, r)
end

@testset "adaptation 3: signed _u_generation (linked and P-Δ solves)" begin
    # a linked solve! is a linear solve (0061 §2.4): the solved-state readers and the
    # sensitivities accept it; after a load edit both refuse it
    h = _rd_portal()
    push!(h.m.links, RigidLink(h.m.nodes[2], h.m.nodes[3]; release = (false, true, true, true, true, true)))
    update!(h.m; values_only = true)
    Asap._first_order_state!(h.m, "test")
    @test h.m._u_generation == h.m._load_generation
    @test (ElementInternalForces(h.el, h.m); Asap.post_process!(h.m); true)
    f = factor_stiffness(h.m)
    @test displacement_tangent(h.m, f, h.m.u, _rd_seeds(h)) isa Matrix{Float64}
    h.load.value = h.load.value
    update!(h.m; loads_only = true)
    @test_throws "solved state" ElementInternalForces(h.el, h.m)
    @test_throws "not solved from the current load assembly" displacement_tangent(h.m, f, h.m.u, _rd_seeds(h))
    # solve_pdelta!
    h = _rd_portal()
    solve_pdelta!(h.m; tol = 1e-10, max_iter = 100)
    @test h.m._u_generation == -h.m._load_generation
    @test (ElementInternalForces(h.el, h.m); true)
    f = factor_stiffness(h.m)
    @test_throws "not solved from the current load assembly" displacement_tangent(h.m, f, h.m.u, _rd_seeds(h))
    h.load.value = h.load.value
    update!(h.m; loads_only = true)
    @test_throws "solved state" ElementInternalForces(h.el, h.m)
    @test_throws "not solved from the current load assembly" displacement_tangent(h.m, f, h.m.u, _rd_seeds(h))
    # a never-solved model: neither sign matches
    h = _rd_portal()
    @test_throws "solved state" Asap.post_process!(h.m)
end

@testset "adaptation 2: copy on entry (a pushed load edited later; the caller's vector)" begin
    h = _rd_portal()
    f = factor_stiffness(h.m)
    l2 = NodeForce(h.m.nodes[3], [1e3, 0.0, 0.0])
    push!(h.m.loads, l2)
    update!(h.m; loads_only = true)
    b2 = [Asap.AbstractLoad[l2]]
    @test (load_matrix(h.m, f, b2); true)
    l2.value = (2e3, 0.0, 0.0)                                  # the model owns l2: an edit
    @test_throws r"NodeForce.*field `value`" load_matrix(h.m, f, b2)
    @test_throws ArgumentError Asap._first_order_state!(h.m, "test")
    # the caller's original vector, written after entry, changes nothing
    ns = [Node([0.0, 0.0, 0.0], :fixed), Node([4.0, 0.0, 0.0], :free)]
    loads = Asap.AbstractLoad[NodeForce(ns[2], [0.0, 0.0, -1e3])]
    m = Model(ns, Element[Element(ns[1], ns[2], _RD_SEC)], loads)
    Asap._first_order_state!(m, "test")
    u = copy(m.u)
    loads[1] = NodeForce(ns[2], [0.0, 0.0, -9e3]); ns[2] = Node([9.0, 0.0, 0.0], :free)
    @test Asap._pending(m._log) == (0, 0, 0, 0, 0)
    Asap._first_order_state!(m, "test")
    @test m.u == u
end

@testset "adaptation 1: shell fields, a T2 row each (write, cover, solve = fresh build)" begin
    ortho = ShellSection([(t = 0.2, E1 = 40e9, E2 = 10e9, G12 = 5e9, ν12 = 0.2, θ = 0.0, ρ = 2400.0)])
    function build(; section = ortho, drilling_scale = nothing, material_axis = (1.0, 0.0, 0.0),
                   reference_normal = nothing)
        p = _rd_plate()
        for sh in p.m.shell_elements
            setfield!(sh, :section, section)                    # before process!: no edit
            drilling_scale === nothing || setfield!(sh, :drilling_scale, drilling_scale)
            setfield!(sh, :material_axis, material_axis)
            reference_normal === nothing || setfield!(sh, :reference_normal, reference_normal)
        end
        process!(p.m); Asap._first_order_state!(p.m, "test")
        return p
    end
    rows = [(:section, ShellSection([(t = 0.25, E1 = 40e9, E2 = 10e9, G12 = 5e9, ν12 = 0.2, θ = 0.0, ρ = 2400.0)])),
            (:drilling_scale, 2.0), (:material_axis, (0.0, 1.0, 0.0)),
            (:reference_normal, (0.0, 0.0, -1.0))]
    for (f, v) in rows
        p = build()
        K0 = copy(p.sh.K)
        for sh in p.m.shell_elements
            setproperty!(sh, f, v)
        end
        @test_throws ArgumentError Asap._first_order_state!(p.m, "test")
        update!(p.m; values_only = true)
        Asap._first_order_state!(p.m, "test")
        q = build(; (f => v,)...)
        @test p.m.u == q.m.u
        f === :material_axis && @test p.sh.K != K0          # the level-2 sync visibly ran
    end
    # membrane_only (level 4): update!(values_only) refuses, update! covers
    p = _rd_plate()
    for sh in p.m.shell_elements; sh.membrane_only = false; end
    @test_throws r"update!\(model\)" update!(p.m; values_only = true)
    update!(p.m); Asap._first_order_state!(p.m, "test")
    # assigning a coupled section (B ≠ 0) to a membrane-only shell is refused
    a, b, c = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed), Node([0.0, 1.0, 0.0], :fixed)
    sh = ShellTri3((a, b, c), _RD_SLAB; membrane_only = true)
    coupled = ShellSection([(t = 0.2, E1 = 30e9, E2 = 30e9, G12 = 12.5e9, ν12 = 0.2, θ = 0.0, ρ = 2400.0)]; offset = 0.05)
    @test_throws ArgumentError (sh.section = coupled)
end

@testset "T6: deepcopy solves without re-processing; edits stay on their side" begin
    h = _rd_portal(); Asap._first_order_state!(h.m, "test")
    c = deepcopy(h.m)
    @test (Asap._first_order_state!(c, "test"); true)
    @test c.u == h.m.u
    c.nodes[2].position = (0.0, 0.0, 3.2)
    @test Asap._pending(h.m._log) == (0, 0, 0, 0, 0)
    @test (ElementInternalForces(h.el, h.m); true)
    h.n.position = (0.0, 0.0, 3.4)
    @test Asap._pending(c._log)[3] == 1
    # build B from A's nodes: A refuses, naming the taken object
    h = _rd_portal(); Asap._first_order_state!(h.m, "test")
    B = Model(h.m.nodes, h.m.frame_elements, Asap.AbstractLoad[])
    @test_throws r"was taken by another model" ElementInternalForces(h.el, h.m)
end

@testset "T8: tangents and adjoints leave the log alone; perturb-restore without update! throws" begin
    for name in (:displacement_tangent, :displacement_adjoint, :compliance_gradient, :demand_tangent,
                 :demand_adjoint, :modal_tangent, :modal_cluster_tangent, :mode_shape_tangent,
                 :modal_participation_tangent, :buckling_tangent, :pdelta_tangent, :pdelta_adjoint,
                 :condense_floor_tangent, :condense_floor_adjoint, :changed_solve, :change_ranking)
        fixture, setup, read = _RD_CASES[name]
        h = fixture(); c = setup(h)
        log = h.m._log
        b = Asap._counts(log)
        read(h, c)
        @test Asap._counts(log) == b
    end
    # node, spring, load and shell seeds on the slab and a spring on the portal
    h = _rd_portal(); sp = Spring(h.n; kz = 1e6); add_springs!(h.m, sp); process!(h.m); Asap._first_order_state!(h.m, "test")
    f = factor_stiffness(h.m); b = Asap._counts(h.m._log)
    seeds = [ParameterSeed(nodes = [h.n => (1.0, 0.0, 0.0)]), ParameterSeed(springs = [sp => (0.0, 0.0, 1.0)]),
             ParameterSeed(loads = [h.load => [1.0, 0.0, 0.0]])]
    displacement_tangent(h.m, f, h.m.u, seeds)
    @test Asap._counts(h.m._log) == b
    # finite differences by perturb-and-restore need update! around each read
    p0 = h.n.position
    h.n.position = (p0[1] + 1e-6, p0[2], p0[3]); h.n.position = p0
    @test_throws ArgumentError Asap._first_order_state!(h.m, "test")
end

end   # 0060 readers and derived objects
