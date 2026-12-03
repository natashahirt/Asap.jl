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

# -----------------------------------------------------------------------------
# Allow-list of known problems: (report_opt count, report_call count, reason).
# Reasons name the root cause and where it is; fix in src, then lower the count.
# -----------------------------------------------------------------------------
const SECTION_FIELDS = "Section fields are abstract (`A::Area`, `E::Pressure`, … = " *
    "`Quantity{T,D,U} where {T,U}`, src/Sections/section.jl:38-46), so every " *
    "to_pascals/to_meters* call on them dispatches at run time and allocates"
const ALLOWED = Dict{String, Tuple{Int, Int, String}}(
    # A-4 (one kernel for every release): each of the 9 section/length reads dispatches twice,
    # the to_* converter on the abstract field and `_as_f64` on its untyped result
    # (src/Elements/K.jl:386, 399, 410). Measured speed and allocations went down
    # (critic, 3 Dec 2026). A-7 (plain SI fields) removes all 18.
    "global_K!(Element{FixedFixed})" => (18, 0, SECTION_FIELDS * " (src/Elements/K.jl:386-410)."),
    "global_K!(Element{FixedFree})"  => (18, 0, "As FixedFixed: the same kernel."),
    "global_K!(Element{FreeFixed})"  => (18, 0, "As FixedFixed: the same kernel."),
    "global_K!(Element{FreeFree})"   => (18, 0, "As FixedFixed: the same kernel."),
    "global_K!(Element{Joist})"      => (18, 0, "As FixedFixed: the same kernel."),
    "R!(ShellTri3)"                  => (1, 1, "`hcat(elem.LCS...)` splats a Vector{Vector{Float64}} " *
        "(src/Elements/shell/shell.jl:741): inferred Union{Matrix, Vector{Any}} (an empty splat " *
        "gives Vector{Any}), so `_build_transformation!` dispatches and JET sees a no-method branch."),
    "process!(ShellTri3)"            => (1, 1, "Calls R!(ShellTri3); same cause."),
    "process_elements!(Model)"       => (5, 0, "`Model.frame_elements::Vector{<:FrameElement}` " *
        "(src/Model/model/mixed_model.jl:27) is abstract, so the per-element calls at " *
        "src/Model/preprocessing/element_processing.jl:42-46 dispatch at run time (one dispatch per " *
        "element and call; mixed release types make some dispatch inherent, but it needs a function barrier)."),
    "_get_factorization(Model)"      => (1, 0, "`cholesky!(old, K; check=false)` on " *
        "`old` narrowed from `_factorization::Union{Nothing, Factorization}` " *
        "(src/Model/analysis/factorization_cache.jl:74); once per factorisation."),
    "solve!(Model)"                  => (47, 1, "Abstract model fields reached from process!: load " *
        "vectors (src/Loads/loads.jl:24,49; src/Model/preprocessing/load_assembly.jl:219), " *
        "parametric topology (src/Model/parametricprocessing.jl:197-342), ids " *
        "(src/Model/model/mixed_model.jl:182-192), DOF indices " *
        "(src/Model/preprocessing/dof_indexing.jl:93), assembly over abstract element vectors " *
        "(src/Model/preprocessing/stiffness_assembly.jl:83-106), post-processing " *
        "(src/Model/postprocessing.jl:152-155) and `_factorization::Union{Nothing, Factorization}` " *
        "(src/Model/analysis/linear_static.jl:79-83). report_call: `Element` inner constructor " *
        "converts an `id` that may be `nothing` to Symbol (src/Elements/elements.jl:97)."),
    "displacement_tangent"           => (25, 0, "A-3 load records: one dispatch per load in the " *
        "staleness check (by design, per load not per DOF). Loads and elements gathered into abstract " *
        "vectors (src/Model/analysis/sensitivity.jl:292,314-316), `_elem_nodes` and " *
        "`_dK_u_element` on `AbstractElement` (sensitivity.jl:183,307), node positions " *
        "(`Node.position::Vector{Length}`, src/Elements/utilities.jl:168) and the abstract " *
        "factorisation (sensitivity.jl:332,369). Per touched element, not per DOF."),
    "displacement_adjoint"           => (26, 0, "As displacement_tangent; the back-substitution " *
        "at src/Model/analysis/sensitivity.jl:394."),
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
const SEEDS = [ParameterSeed(frames = [FM.frame_elements[1] => (; E = 1.0u"Pa")])]
const DJDU = ones(FM.nDOFs)
const PGRID, PSHELLS = _plate(4)
const SM = let m = Model(vec(PGRID), PSHELLS, Asap.AbstractLoad[NodeForce(PGRID[3, 3], [0.0u"N", 0.0u"N", -1e3u"N"])])
    solve!(m); m
end
const FGRID, FSHELLS = _plate(4; membrane_only = true)
const RETAINED = [FGRID[1, 1], FGRID[5, 1], FGRID[1, 5], FGRID[5, 5], FGRID[3, 3]]
const S1 = PSHELLS[1]
const X1 = [Asap.to_meters(S1.nodes[a].position[c]) for a in 1:3, c in 1:3]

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
