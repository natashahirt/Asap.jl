# Proposal 0060: edit tracking, one edit log per model. Tests T1–T8 of §5 (T9 mutation
# checks are run by hand at build and listed in the merge report; T10 is the gates).
using Asap, Test, LinearAlgebra

# Concrete instances of the tracked types (the union holds UnionAlls for the parametric
# ones): a new tracked type, or a new field on one, is checked automatically.
_concrete(T::DataType) = T
_concrete(T::UnionAll) = T{Asap.FixedFixed}

const _E1_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 1e-4, J = 1e-4, ρ = 7850.0)
const _E1_SEC2 = Section(; A = 0.02, E = 200e9, G = 77e9, Iz = 2e-4, Iy = 2e-4, J = 2e-4, ρ = 7850.0)
const _SLAB = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
const _SLAB_B = ShellSection([(t = 0.2, E1 = 30e9, E2 = 30e9, G12 = 12.5e9, ν12 = 0.2, θ = 0.0,
                               ρ = 2400.0)]; offset = 0.05)      # B ≠ 0

@testset "0060 edit log" begin

@testset "field table: every field is an input or derived (meta-test)" begin
    for T in Base.uniontypes(Asap._Tracked)
        C = _concrete(T)
        ins = keys(Asap._inputs(C))
        der = Asap._derived(C)
        @test isempty(intersect(ins, der))
        @test Set(fieldnames(C)) == Set((ins..., der...))
        for f in ins
            @test Asap._inputs(C)[f] in (Asap._REFUSED, 1, 2, 3, 4, 5)
        end
    end
    # the level lookup folds to a constant: a derived-field write is a bare setfield!
    n = Node([0.0, 0.0, 0.0], :free)
    ci = only(code_typed(x -> (x.nodeID = 7; nothing), (Node,)))[1]
    @test count(st -> Meta.isexpr(st, :invoke) || Meta.isexpr(st, :call), ci.code) == 1
end

@testset "T5: in-place writes into inputs throw" begin
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :free)
    el = Element(n1, n2, _E1_SEC)
    @test_throws MethodError (n2.dof[3] = false)
    sp = Spring(n2; kz = 1e6)
    @test_throws MethodError (sp.stiffness[3] = 2e6)
    for l in (NodeForce(n2, [0.0, 0.0, -1.0]), NodeMoment(n2, [0.0, 1.0, 0.0]),
              LineLoad(el, [0.0, 0.0, -1.0]), PointLoad(el, 0.5, [0.0, 0.0, -1.0]))
        @test_throws MethodError (l.value[3] = -2.0)
    end
    tl = TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0;
                       moment_positions = [0.0, 1.0], moments = [(0.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
    for (f, v) in ((:positions, 0.5), (:widths, 2.0), (:moment_positions, 0.5),
                   (:moments, (0.0, 2.0, 0.0)))
        err = try; getproperty(tl, f)[1] = v; nothing; catch e; e; end
        @test err isa ArgumentError && occursin("TributaryLoad.$f", err.msg)
    end
    a, b, c = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed), Node([0.0, 1.0, 0.0], :free)
    sh = ShellTri3((a, b, c), _SLAB)
    al = AreaLoad([sh], 1000.0)
    err = try; al.shells[1] = sh; nothing; catch e; e; end
    @test err isa ArgumentError && occursin("AreaLoad.shells", err.msg)
    # the profile vectors are copies: the caller's vector is not the field
    w = [1.0, 1.0]
    tl2 = TributaryLoad(el, [0.0, 1.0], w, 100.0)
    w[1] = 5.0
    @test tl2.widths == [1.0, 1.0]
    shells = [sh]
    al2 = AreaLoad(shells, 1.0)
    push!(shells, sh)
    @test length(al2.shells) == 1
    # E4 (an in-place ply write) is moot: ShellSection is immutable (isbits) since the
    # stiffness-form section (16 Dec 2026); there is no laminate field.
    @test isbitstype(ShellSection)
end

@testset "T4b: assignment applies the constructor's rules" begin
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :free)
    el = Element(n1, n2, _E1_SEC)
    # each refused value: the assignment throws what the constructor throws
    @test_throws ArgumentError Node([0.0, NaN, 0.0], :free)
    @test_throws ArgumentError (n2.position = [0.0, NaN, 0.0])
    @test_throws DimensionMismatch Node([0.0, 0.0, 0.0], [true, true, true, true, true])
    @test_throws DimensionMismatch (n2.dof = [true, true, true, true, true])
    n2.position = (4.0, 1.0, 0.0)                 # a tuple or a vector of 3 numbers
    @test n2.position === (4.0, 1.0, 0.0)
    n2.dof = [true, true, false, true, true, true]
    @test n2.dof === (true, true, false, true, true, true)
    @test_throws ArgumentError Element(n1, n2, _E1_SEC; eccentricity = (0.1, 0.0, 0.0, 0.0))
    @test_throws ArgumentError (el.eccentricity = (0.1, 0.0, 0.0, 0.0))
    el.eccentricity = (0, 0, 0.2, 0)
    @test el.eccentricity === (0.0, 0.0, 0.2, 0.0)
    # loads: values, directions, positions, profiles
    @test_throws DimensionMismatch LineLoad(el, [0.0, -1.0])                 # 0067 R-4
    ll = LineLoad(el, [0.0, 0.0, -1.0])
    @test_throws DimensionMismatch (ll.value = [0.0, -1.0])
    @test_throws ArgumentError PointLoad(el, 1.5, [0.0, 0.0, -1.0])
    pl = PointLoad(el, 0.5, [0.0, 0.0, -1.0])
    @test_throws ArgumentError (pl.position = 1.5)
    tl = TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0)
    @test_throws ArgumentError TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0, (0.0, 0.0, 0.0))
    @test_throws ArgumentError (tl.direction = (0.0, 0.0, 0.0))
    tl.direction = (0.0, 0.0, -2.0)               # normalised as the constructor does
    @test tl.direction === TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0, (0.0, 0.0, -2.0)).direction
    # widths may be negative (an upward share; 0067 R-4, 0092 MT1), never non-finite
    @test TributaryLoad(el, [0.0, 1.0], [1.0, -1.0], 100.0).widths == [1.0, -1.0]
    tl.widths = [1.0, -1.0]
    @test tl.widths == [1.0, -1.0]
    tl.widths = [1.0, 1.0]
    @test_throws ArgumentError TributaryLoad(el, [0.0, 1.0], [1.0, NaN], 100.0)
    @test_throws ArgumentError (tl.widths = [1.0, Inf])
    @test_throws DimensionMismatch (tl.widths = [1.0, 1.0, 1.0])     # length of the profile kept
    @test_throws ArgumentError (tl.positions = [1.0, 0.0])
    @test_throws ArgumentError TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0;
                                             moment_positions = [0.5], moments = [(0.0, 1.0, 0.0)])
    @test_throws ArgumentError (tl.moment_positions = [0.5])
    @test_throws ArgumentError (tl.moments = [(0.0, 1.0, 0.0)])
    a, b, c = Node([0.0, 0.0, 0.0], :fixed), Node([1.0, 0.0, 0.0], :fixed), Node([0.0, 1.0, 0.0], :free)
    sh = ShellTri3((a, b, c), _SLAB)
    al = AreaLoad([sh], 1000.0)
    @test_throws ArgumentError AreaLoad([sh], 1000.0; direction = (NaN, 0.0, 0.0))
    @test_throws ArgumentError (al.direction = (NaN, 0.0, 0.0))
    al.direction = (3.0, 0.0, 0.0)
    @test al.direction === AreaLoad([sh], 1000.0; direction = (3.0, 0.0, 0.0)).direction
    # what a load is applied to is not assignable
    @test_throws ArgumentError (ll.element = el)
    @test_throws ArgumentError (NodeForce(n2, [1.0, 0.0, 0.0]).node = n1)
    @test_throws ArgumentError (al.shells = [sh])
    # shells
    @test_throws ArgumentError ShellTri3((a, b, c), _SLAB; drilling_scale = -1.0)
    @test_throws ArgumentError (sh.drilling_scale = -1.0)
    @test_throws ArgumentError ShellTri3((a, b, c), _SLAB; material_axis = (0.0, 0.0, 0.0))
    @test_throws ArgumentError (sh.material_axis = (0.0, 0.0, 0.0))
    @test_throws ArgumentError (sh.reference_normal = (0.0, NaN, 1.0))
    sh.material_axis = [2.0, 0.0, 0.0]
    @test sh.material_axis === (2.0, 0.0, 0.0)
    sh.material_axis = nothing
    @test sh.material_axis === (0.0, 0.0, 0.0)
    @test_throws ArgumentError ShellTri3((a, b, c), _SLAB_B; membrane_only = true)
    shm = ShellTri3((a, b, c), _SLAB; membrane_only = true)
    @test_throws ArgumentError (shm.section = _SLAB_B)        # B ≠ 0 on a membrane_only shell
    shb = ShellTri3((a, b, c), _SLAB_B)
    @test_throws ArgumentError (shb.membrane_only = true)
    # springs
    sp = Spring(n2; kz = 1e6)
    @test_throws DimensionMismatch (sp.stiffness = [1.0, 2.0])
    sp.stiffness = [0, 0, 2e6, 0, 0, 0]
    @test sp.stiffness === (0.0, 0.0, 2e6, 0.0, 0.0, 0.0)
end

@testset "containers: copy on entry, every mutation marked, entries owned" begin
    sec = _E1_SEC
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :free)
    el = Element(n1, n2, sec)
    nodes = [n1, n2]; els = [el]; loads = Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])]
    m = Model(nodes, els, loads)
    log = m._log
    # copy on entry: the caller's vectors are not the model's
    push!(loads, NodeForce(n2, [1.0, 0.0, 0.0])); push!(nodes, Node([8.0, 0.0, 0.0], :free))
    @test length(m.loads) == 1 && length(m.nodes) == 2
    @test Asap._pending(log) == (0, 0, 0, 0, 0)
    @test all(x -> getfield(x, :_log) === log, (n1, n2, el, m.loads[1]))
    # each mutating method marks the container's level, once per call
    pend(k) = Asap._pending(log)[k]
    for (f!, k) in ((v -> push!(v, NodeForce(n2, [0.0, 1.0, 0.0])), 1),
                    (v -> pushfirst!(v, NodeForce(n2, [0.0, 1.0, 0.0])), 1),
                    (v -> append!(v, [NodeForce(n2, [0.0, 1.0, 0.0]), NodeForce(n2, [0.0, 1.0, 0.0])]), 1),
                    (v -> insert!(v, 2, NodeForce(n2, [0.0, 1.0, 0.0])), 1),
                    (v -> (v[1] = NodeForce(n2, [0.0, 2.0, 0.0])), 1),
                    (v -> deleteat!(v, 1), 1), (pop!, 1), (popfirst!, 1),
                    (v -> splice!(v, 1), 1), (v -> resize!(v, 1), 1), (empty!, 1))
        before = pend(k)
        f!(m.loads)
        @test pend(k) == before + 1
    end
    @test_throws ArgumentError resize!(m.loads, 5)
    # an object entering through a container is owned, and so is the element a load names
    l = LineLoad(el, [0.0, 0.0, -1.0])
    el2 = Element(n1, n2, sec)
    l2 = LineLoad(el2, [0.0, 0.0, -1.0])
    push!(m.loads, l, l2)
    @test getfield(l, :_log) === log && getfield(el2, :_log) === log
    before = pend(1)
    l.value = (0.0, 0.0, -2.0)
    @test pend(1) == before + 1
    # container levels: springs 2, nodes and elements 5; assignment marks too
    b = Asap._pending(log)
    push!(m.springs, Spring(n2; kz = 1e6))
    @test Asap._pending(log)[2] == b[2] + 1
    push!(m.frame_elements, Element(n1, n2, sec))
    @test Asap._pending(log)[5] == b[5] + 1
    m.loads = [NodeForce(n2, [0.0, 0.0, -1.0])]
    @test m.loads isa Asap.ModelVector && Asap._pending(log)[1] == b[1] + 1
    raw = [n1, n2]
    m.nodes = raw
    @test m.nodes !== raw && Asap._pending(log)[5] == b[5] + 2
    @test_throws ErrorException (m.frame_elements = Element[])      # const field
end

@testset "move and mark: a model taking another model's object marks the other" begin
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :free)
    el = Element(n1, n2, _E1_SEC)
    a = Model([n1, n2], [el], Asap.AbstractLoad[])
    @test Asap._pending(a._log) == (0, 0, 0, 0, 0)
    b = Model([n1, n2], [el], Asap.AbstractLoad[])
    @test getfield(n1, :_log) === b._log
    @test Asap._pending(a._log)[5] == 3                 # n1, n2, el taken
    @test a._log.first[5].field === :_taken
    # an edit now reaches b only
    n2.position = (4.0, 1.0, 0.0)
    @test Asap._pending(b._log)[3] == 1 && Asap._pending(a._log)[3] == 0
    # deepcopy copies the log once: the copy's objects report to the copy's log
    c = deepcopy(b)
    @test getfield(c.nodes[1], :_log) === c._log && c._log !== b._log
    @test Asap._pending(c._log) == Asap._pending(b._log)
end

# A cantilever, 4 m, tip load; a third node off the beam for E2.
function _t3_model()
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([4.0, 0.0, 0.0], :free)
    n3 = Node([2.0, 0.0, 0.0], :free)
    el = Element(n1, n2, _E1_SEC)
    sp = Spring(n3; kx = 1e6, ky = 1e6, kz = 1e6, krx = 1e6, kry = 1e6, krz = 1e6)
    a, b, c = Node([0.0, 2.0, 0.0], :fixed), Node([1.0, 2.0, 0.0], :fixed), Node([0.0, 3.0, 0.0], :fixed)
    sh = ShellTri3((a, b, c), _SLAB)
    l = NodeForce(n2, [0.0, 0.0, -1e3])
    m = Model([n1, n2, n3], Asap.FrameElement[el], ShellTri3[sh], Asap.AbstractLoad[l])
    add_springs!(m, sp)
    process!(m)
    return (; m, n1, n2, n3, el, sp, sh, l)
end

# One write per level (0060 §2.2 table): level => writes.
_T3_WRITES = [
    1 => [h -> (h.l.value = (0.0, 0.0, -2e3)), h -> push!(h.m.loads, NodeForce(h.n2, [1.0, 0.0, 0.0]))],
    2 => [h -> (h.el.section = _E1_SEC2), h -> (h.el.eccentricity = (0.0, 0.0, 0.1, 0.0)),
          h -> (h.sh.section = ShellSection(; t = 0.25, E = 30e9, ν = 0.2, ρ = 2400.0)),
          h -> (h.sh.drilling_scale = 2.0), h -> (h.sh.material_axis = (0.0, 1.0, 0.0)),
          h -> (h.sh.reference_normal = (0.0, 0.0, -1.0)),
          h -> (h.sp.stiffness = (2e6, 1e6, 1e6, 1e6, 1e6, 1e6)), h -> empty!(h.m.springs)],
    3 => [h -> (h.n2.position = (4.0, 0.5, 0.0)), h -> (h.el.Ψ = 0.3)],
    4 => [h -> (h.sh.membrane_only = true)],
    5 => [h -> (h.n2.dof = (false, false, false, true, true, true)),          # E1
          h -> (h.el.nodeEnd = h.n3),                                          # E2
          h -> (h.sh.nodes = (h.sh.nodes[2], h.sh.nodes[3], h.sh.nodes[1])),
          h -> push!(h.m.nodes, Node([9.0, 0.0, 0.0], :free)),
          h -> push!(h.m.frame_elements, Element(h.n1, h.n3, _E1_SEC))],
]
_T3_MODES = [1 => (; loads_only = true), 2 => (; values_only = true),
                   3 => (; geometry = true), 4 => (;)]

@testset "T3: update! refuses what it does not cover, covers the rest (E1, E2)" begin
    for (lv, writes) in _T3_WRITES, (k, w!) in enumerate(writes)
        for (mode, kw) in _T3_MODES
            h = _t3_model()
            w!(h)
            if mode < lv
                err = try update!(h.m; kw...); nothing catch e; e end
                @test err isa ArgumentError && occursin("update!:", err.msg) &&
                      occursin(Asap._COVERING_CALL[lv], err.msg)
                @test Asap._pending(h.m._log)[lv] > 0            # nothing synced
            else
                update!(h.m; kw...)
                @test Asap._pending(h.m._log) == (0, 0, 0, 0, 0)
            end
        end
        h = _t3_model(); w!(h); process!(h.m)
        @test Asap._pending(h.m._log) == (0, 0, 0, 0, 0)
    end
    # E1: a new support after update! used to be ignored (tip -0.0853 m); now refused,
    # and process! gives the fixed tip.
    h = _t3_model()
    h.n2.dof = (false, false, false, false, false, false)
    @test_throws ArgumentError update!(h.m)
    process!(h.m); solve!(h.m)
    @test h.m.u[h.n2.globalID[3]] == 0.0
    # the message names the first edit: type, id, index and field
    h = _t3_model()
    h.n2.dof = (false, false, false, true, true, true); h.el.nodeEnd = h.n3
    err = try update!(h.m; geometry = true); nothing catch e; e end
    @test occursin("Node :node (index 2), field `dof`", err.msg) && occursin("2 edits pending", err.msg)
end

@testset "add_springs! refuses pending edits on a processed model and syncs nothing" begin
    h = _t3_model()
    h.el.section = _E1_SEC2
    @test_throws ArgumentError add_springs!(h.m, Spring(h.n2; kz = 1e5))
    update!(h.m; values_only = true)
    b = Asap._counts(h.m._log)
    sp = Spring(h.n2; kz = 1e5)
    add_springs!(h.m, sp)
    @test Asap._counts(h.m._log) == b && getfield(sp, :_log) === h.m._log
    # unprocessed: the spring is only stored, and owned
    n = Node([0.0, 0.0, 0.0], :free)
    m = Model([n], Asap.FrameElement[], Asap.AbstractLoad[])
    s2 = Spring(n; kz = 1.0)
    add_springs!(m, s2)
    @test length(m.springs) == 1 && getfield(s2, :_log) === m._log
end

@testset "process! takes back objects another model took" begin
    h = _t3_model()
    m2 = Model(h.m.nodes, h.m.frame_elements, Asap.AbstractLoad[])
    @test Asap._pending(h.m._log)[5] > 0
    @test_throws ArgumentError update!(h.m)
    process!(h.m)
    @test getfield(h.n1, :_log) === h.m._log && Asap._pending(m2._log)[5] > 0
end

end   # 0060 edit log
