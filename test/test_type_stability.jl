# Type stability of the hot paths: JET (`report_opt`, `report_call`) and `@inferred`.
#
#   julia --project=test/typestability -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/typestability test/test_type_stability.jl
#
# Runs as its own CI job (.github/workflows/tests.yml), not inside Pkg.test: JET is
# tied to the Julia minor version and is not a test dependency of Asap.
#
# Each target's JET reports are counted with `target_modules = (Asap,)` (problems that
# arise in Asap's own code, not inside Base or the stdlibs). A count above the
# allow-list fails: a new instability or error. A count below it also fails, so that
# a fix tightens the list in the same commit instead of leaving room for a regression.

using Asap, JET, Test, Unitful, LinearAlgebra, SparseArrays
using ForwardDiff   # loads AsapForwardDiffExt (displacement_tangent / _adjoint)
include("test_helpers.jl")   # assert_equilibrium (Register A-11)

# -----------------------------------------------------------------------------
# Allow-list of known problems: (report_opt count, report_call count, reason).
# Reasons name the root cause and where it is; fix in src, then lower the count.
# -----------------------------------------------------------------------------
const ALLOWED = Dict{String, Tuple{Int, Int, String}}(
    # A-7 step 3 made `Element.length` Float64: the 2 findings per global_K!(Element) are gone.
    # A-7 step 6: `R!(ShellTri3)` rebuilds E_G with `reduce(hcat, elem.LCS)` (shell.jl:741), which
    # infers; the splat findings of R!(ShellTri3) and process!(ShellTri3) are gone.
    "process_elements!(Model)"       => (5, 0, "`Model.frame_elements::Vector{<:FrameElement}` " *
        "(src/Model/model/mixed_model.jl:27) is abstract, so the per-element calls at " *
        "src/Model/preprocessing/element_processing.jl:42-46 dispatch at run time (one dispatch per " *
        "element and call; mixed release types make some dispatch inherent, but it needs a function barrier)."),
    # A-8 piece 1a: the factor is a `StiffnessFactor` whose `factor` field is a concrete
    # two-member Union, so the abstract-factorisation findings are gone (solve!, tangent,
    # adjoint, and `_get_factorization`'s `cholesky!` narrowing). `factor_stiffness` adds two
    # function barriers over `Model`'s abstract element vectors, once per factorisation.
    "factorize!(Model)"              => (4, 0, "`Model.frame_elements::Vector{<:FrameElement}` " *
        "and `Model.shell_elements::Vector{<:ShellElement}` (src/Model/model/mixed_model.jl:27-28) " *
        "are abstract, so factor_stiffness reaches them through two function barriers, one call " *
        "each per factorisation: the geometry check `_check_geometry(frames, shells)` " *
        "(src/Model/analysis/linear_solve.jl) and `_exclude_shells` (the exclude_shells variant)." *
        " A-8 piece 1b fix 5 (user decision 5 Dec 2026: the factor records every frame " *
        "element's section and eccentricity) adds two more barriers over " *
        "`frame_elements`, one dynamic call each: `_fill_frame_record!` (record) and " *
        "`_frame_record_mismatch` (check), src/Model/analysis/linear_solve.jl."),
    "_get_factorization(Model)"      => (4, 0, "As factorize!(Model): the four function barriers " *
        "over Model's abstract element vectors, once per factorisation or check."),
    "solve!(Model)"                  => (44, 1, "Abstract model fields reached from process!: the " *
        "abstract load vector (src/Model/preprocessing/load_assembly.jl; A-7 step 3 removed 2), " *
        "parametric topology (src/Model/parametricprocessing.jl:197-342), ids " *
        "(src/Model/model/mixed_model.jl:190-200), DOF indices " *
        "(src/Model/preprocessing/dof_indexing.jl:93), assembly over abstract element vectors " *
        "(src/Model/preprocessing/stiffness_assembly.jl:83-106), post-processing " *
        "(src/Model/postprocessing.jl:185-188) and the two function barriers of factor_stiffness " *
        "(see factorize!(Model)), and the two frame-record barriers of A-8 piece 1b fix 5 " *
        "(see factorize!(Model)). report_call: `Element` inner constructor " *
        "converts an `id` that may be `nothing` to Symbol (src/Elements/elements.jl:97)."),
    "displacement_tangent"           => (16, 0, "A-3 load records: one dispatch per load in the " *
        "staleness check (by design, per load not per DOF). Loads and elements gathered into abstract " *
        "vectors (src/Model/analysis/sensitivity.jl:592,636-649), `_elem_nodes` and " *
        "`_dK_u_element` on `AbstractElement` (sensitivity.jl:219-224,608,613). Per touched element, " *
        "not per DOF. A-7 step 2 made `Node.position` an `NTuple{3,Float64}` (4 findings gone); A-8 " *
        "piece 1a typed the held factor (`StiffnessFactor.factor`, 5 findings gone)."),
    "displacement_adjoint"           => (16, 0, "As displacement_tangent (A-8 piece 1a: 6 " *
        "abstract-factorisation findings gone, the back-substitution included)."),
    # A-8 piece 1b: the pure path. A basis column is a vector of abstract loads, so the
    # basis check and the load kernel are dispatched once per load (by design, as in
    # `populate_loads!`; src/Model/analysis/linear_solve.jl, `load_matrix`).
    "load_matrix(Model)"             => (4, 0, "One dispatch per basis load: " *
        "`_check_basis_load` and `populate_load!` for node loads and for member loads " *
        "(src/Model/analysis/linear_solve.jl, `load_matrix`/`_assemble_basis_column!`); and " *
        "the frame-record check barrier `_frame_record_mismatch` of the use-time check " *
        "(A-8 piece 1b fix 5, user decision 5 Dec 2026), once per call."),
)

# -----------------------------------------------------------------------------
# Fixtures (small; JET analyses types, not sizes)
# -----------------------------------------------------------------------------
const SEC = Section(0.01u"m^2", 200e9u"Pa", 80e9u"Pa", 1e-4u"m^4", 5e-5u"m^4", 2e-5u"m^4", 7850.0u"kg/m^3")

function _one_element(rel)
    n1 = Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed)
    n2 = Node([3.0u"m", 4.0u"m", 2.0u"m"], :free)
    el = Element(n1, n2, SEC; release = rel)
    process!(Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, [1.0u"N", 0.0u"N", 0.0u"N"])]))
    return el
end

function _portal()
    ns = [Node([0.0u"m", 0.0u"m", 0.0u"m"], :fixed), Node([0.0u"m", 0.0u"m", 3.0u"m"], :free),
          Node([4.0u"m", 0.0u"m", 3.0u"m"], :free), Node([4.0u"m", 0.0u"m", 0.0u"m"], :fixed)]
    els = Element[Element(ns[1], ns[2], SEC), Element(ns[2], ns[3], SEC), Element(ns[3], ns[4], SEC)]
    m = Model(ns, els, Asap.AbstractLoad[NodeForce(ns[2], [1e3u"N", 0.0u"N", -1e3u"N"])])
    solve!(m)
    assert_equilibrium(m)
    return m
end

function _plate(n; membrane_only = false)
    grid = [Node([(i - 1) * 0.25u"m", (j - 1) * 0.25u"m", 0.0u"m"], (i == 1 || i == n + 1) ? :fixed : :free)
            for i in 1:(n + 1), j in 1:(n + 1)]
    sh = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), 0.2u"m", 30e9u"Pa", 0.2; membrane_only))
        push!(sh, ShellTri3((a, c, d), 0.2u"m", 30e9u"Pa", 0.2; membrane_only))
    end
    return grid, sh
end

const RELEASES = (FixedFixed => :fixedfixed, FixedFree => :fixedfree, FreeFixed => :freefixed,
                  FreeFree => :freefree, Asap.Joist => :joist)
const ELS = Dict(T => _one_element(r) for (T, r) in RELEASES)
const FM = _portal()
const SEEDS = [ParameterSeed(frames = [FM.frame_elements[1] => (; E = 1.0)])]
const DJDU = ones(FM.nDOFs)
const PGRID, PSHELLS = _plate(4)
const SM = let m = Model(vec(PGRID), PSHELLS, Asap.AbstractLoad[NodeForce(PGRID[3, 3], [0.0u"N", 0.0u"N", -1e3u"N"])])
    solve!(m); assert_equilibrium(m); m
end
const FGRID, FSHELLS = _plate(4; membrane_only = true)
const RETAINED = [FGRID[1, 1], FGRID[5, 1], FGRID[1, 5], FGRID[5, 5], FGRID[3, 3]]
const S1 = PSHELLS[1]
const X1 = [S1.nodes[a].position[c] for a in 1:3, c in 1:3]

# name => (function, argument types)
const TARGETS = Pair{String, Tuple{Any, Any}}[
    ["global_K!(Element{$(nameof(T))})" => (Asap.global_K!, (typeof(ELS[T]),)) for (T, _) in RELEASES]...,
    "R!(Element)"                 => (Asap.R!, (Element{FixedFixed},)),
    "global_K!(ShellTri3)"        => (Asap.global_K!, (ShellTri3,)),
    "R!(ShellTri3)"               => (Asap.R!, (ShellTri3,)),
    "process!(ShellTri3)"         => (process!, (ShellTri3,)),
    "process_elements!(Model)"    => (Asap.process_elements!, (Model,)),
    "factorize!(Model)"           => (factorize!, (Model,)),
    "_get_factorization(Model)"   => (Asap._get_factorization, (Model,)),
    "solve!(Model)"               => (solve!, (Model,)),
    "load_matrix(Model)"          => (load_matrix, (Model, StiffnessFactor, Vector{Vector{Asap.AbstractLoad}})),
    "solve(StiffnessFactor)"      => (solve, (StiffnessFactor, Matrix{Float64})),
    "full_displacements"          => (full_displacements, (StiffnessFactor, Matrix{Float64})),
    "condense_floor"              => (condense_floor, (Vector{ShellTri3}, Vector{Node})),
    "displacement_tangent"        => (displacement_tangent, (Model, Vector{ParameterSeed})),
    "displacement_adjoint"        => (displacement_adjoint, (Model, Vector{Float64}, Vector{ParameterSeed})),
    # generic (number-type) kernels at Float64
    ["_frame_K_global($(nameof(T)))" => (Asap._frame_K_global,
        (typeof(ELS[T]), Vector{Float64}, Vector{Float64}, ntuple(_ -> Float64, 8)...)) for (T, _) in RELEASES]...,
    "_shell_K_global"             => (Asap._shell_K_global, (ShellTri3, Matrix{Float64}, Float64, Float64)),
    "_floor_element_K!"           => (Asap._floor_element_K!, (Asap._FloorElemWS{Float64}, Matrix{Float64},
                                      NTuple{3, Int}, Matrix{Float64}, Float64, Vector{Float64}, Vector{Float64})),
]

@testset "Type stability" begin
    @testset "JET: $name" for (name, (f, tt)) in TARGETS
        nopt = length(JET.get_reports(JET.report_opt(f, tt; target_modules = (Asap,))))
        ncall = length(JET.get_reports(JET.report_call(f, tt; target_modules = (Asap,))))
        aopt, acall, why = get(ALLOWED, name, (0, 0, ""))
        if (nopt, ncall) != (aopt, acall)
            println("JET $name: report_opt $nopt (allowed $aopt), report_call $ncall (allowed $acall)")
            nopt > aopt && JET.report_opt(f, tt; target_modules = (Asap,)) |> display
            ncall > acall && JET.report_call(f, tt; target_modules = (Asap,)) |> display
        end
        @test nopt == aopt
        @test ncall == acall
    end

    @testset "@inferred (Float64)" begin
        for (T, _) in RELEASES
            @inferred Asap._frame_K_global(ELS[T], [0.0, 0, 0], [3.0, 4, 2], 2e11, 8e10, 0.01, 1e-4, 5e-5, 2e-5, Inf, Inf)
            @inferred Asap.global_K!(ELS[T])
        end
        @inferred Asap._frame_Λ([0.6, 0.8, 0.0], π / 2)
        @inferred Asap._fill_R12!(zeros(12, 12), ntuple(i -> Float64(i), 9))
        @inferred Asap.R!(ELS[FixedFixed])
        @inferred Asap._shell_K_global(S1, X1, 0.2, 3e10)
        @inferred Asap._plane_stress_D(3e10, 0.2)
        @inferred Asap._shell_membrane_A(0.2, 3e10, 0.2)
        @inferred Asap.global_K!(S1)
        @inferred condense_floor(FSHELLS, RETAINED)
        @inferred displacement_tangent(FM, SEEDS)
        @inferred displacement_adjoint(FM, DJDU, SEEDS)
    end
end
