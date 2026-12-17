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
    @test_throws AssertionError LineLoad(el, [0.0, -1.0])
    ll = LineLoad(el, [0.0, 0.0, -1.0])
    @test_throws AssertionError (ll.value = [0.0, -1.0])
    @test_throws AssertionError PointLoad(el, 1.5, [0.0, 0.0, -1.0])
    pl = PointLoad(el, 0.5, [0.0, 0.0, -1.0])
    @test_throws AssertionError (pl.position = 1.5)
    tl = TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0)
    @test_throws ArgumentError TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0, (0.0, 0.0, 0.0))
    @test_throws ArgumentError (tl.direction = (0.0, 0.0, 0.0))
    tl.direction = (0.0, 0.0, -2.0)               # normalised as the constructor does
    @test tl.direction === TributaryLoad(el, [0.0, 1.0], [1.0, 1.0], 100.0, (0.0, 0.0, -2.0)).direction
    @test_throws AssertionError TributaryLoad(el, [0.0, 1.0], [1.0, -1.0], 100.0)
    @test_throws AssertionError (tl.widths = [1.0, -1.0])
    @test_throws AssertionError (tl.widths = [1.0, 1.0, 1.0])     # length of the profile kept
    @test_throws AssertionError (tl.positions = [1.0, 0.0])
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

end   # 0060 edit log
