# Legacy-writer allow-list (docs/solve_plan.md §5.2; registers L-3, L-4), after 0067 D14.
#
# The writer (src/Model/analysis/legacy_writer.jl: `solve!`, the `solve(model, …)` and
# `(model, …)` drift/linear adapters, `_writer_factor!` and the slot `model._factor`) was
# deleted by 0067 D14. What stays is its relabelled state `model._elemental_loads`, the
# lazy per-element load index that `get_elemental_loads` fills and `process!` and `update!`
# reset. This test parses every `.jl` file under src/ and records, by (file, enclosing
# function), each:
# - call to `solve!` (none may come back) or to a deleted writer internal;
# - read or write of `._elemental_loads` or of the deleted slot `._factor`.
# A hit outside the list fails; a list entry with no hit fails too (remove it).

using Test
using Asap

# (file under src/, enclosing function) => why it is allowed. Function names as written
# at the definition (`Base.copy` → "copy").
const _WRITER_ALLOW = Dict{Tuple{String, String}, String}(
    # Resets of the load index to `nothing` (invalidations, not writes of content).
    ("Model/analysis/processing_pipeline.jl", "process!") => "resets the load index",
    ("Model/analysis/model_updates.jl", "update!") => "resets the load index",
    # The load index, filled lazily by its reader.
    ("Analysis/force_analysis/elemental_load_index.jl", "get_elemental_loads") => "lazy L-4 load index",
)

const _WRITER_CALLS = (:_writer_factor!, :_writer_solve!, :_adapter_solve, :_adapter_factor!,
                       :_drift_factor!)
const _WRITER_FIELDS = (:_factor, :_elemental_loads)

_callee(f) = f isa Symbol ? f :
    (f isa Expr && f.head === :. && f.args[2] isa QuoteNode) ? f.args[2].value : nothing

"""The name of the function `ex` defines (`function f(…)`, `f(…) = …`), or `nothing`."""
function _defined_name(ex)
    ex isa Expr || return nothing
    if ex.head === :function || (ex.head === :(=) && ex.args[1] isa Expr &&
                                  ex.args[1].head in (:call, :where))
        sig = ex.args[1]
        while sig isa Expr && sig.head in (:where, :(::))
            sig = sig.args[1]
        end
        sig isa Expr && sig.head === :call || return nothing
        return _callee(sig.args[1])
    end
    return nothing
end

function _writer_hits!(hits, ex, fn, line::Ref{Int})
    if ex isa LineNumberNode
        line[] = ex.line
        return hits
    end
    ex isa Expr || return hits
    name = _defined_name(ex)
    name === nothing || (fn = string(name))
    if ex.head === :call
        c = _callee(ex.args[1])
        if c === :solve! || c in _WRITER_CALLS
            push!(hits, (fn, line[], string(c)))
        end
    elseif ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode &&
           ex.args[2].value in _WRITER_FIELDS
        push!(hits, (fn, line[], "." * string(ex.args[2].value)))
    end
    for a in ex.args
        _writer_hits!(hits, a, fn, line)
    end
    return hits
end

"""(file under src/, enclosing function, line, what) of every writer use outside the writer."""
function writer_uses(root::AbstractString = normpath(joinpath(@__DIR__, "..", "..")))
    found = Tuple{String, String, Int, String}[]
    for (dir, _, files) in walkdir(joinpath(root, "src")), f in files
        endswith(f, ".jl") || continue
        path = joinpath(dir, f)
        ast = Meta.parseall(read(path, String); filename = path)
        Meta.isexpr(ast, :error) && error("writer allow-list: $path does not parse")
        rel = relpath(path, joinpath(root, "src"))
        for (fn, ln, what) in _writer_hits!(Tuple{String, Int, String}[], ast, "<top>", Ref(0))
            push!(found, (rel, fn, ln, what))
        end
    end
    return found
end

@testset "legacy writer allow-list (L-3, L-4)" begin
    # The walker sees what it must (and not the dispatch form or a docstring).
    probe = Meta.parseall("""
        function a(m); solve!(m); end
        b(m) = m._elemental_loads
        c(m) = m._factor
        \"\"\"solve!(model)\"\"\"
        function d(m) Asap._writer_factor!(m) end
        """)
    @test [(h[1], h[3]) for h in _writer_hits!(Tuple{String, Int, String}[], probe, "<top>", Ref(0))] ==
          [("a", "solve!"), ("b", "._elemental_loads"), ("c", "._factor"), ("d", "_writer_factor!")]

    found = writer_uses()
    seen = Set((h[1], h[2]) for h in found)
    for (file, fn, line, what) in found
        haskey(_WRITER_ALLOW, (file, fn)) && continue
        println("legacy writer used outside the allow-list: src/$file:$line in $fn ($what)")
    end
    @test all(h -> haskey(_WRITER_ALLOW, (h[1], h[2])), found)
    stale = [k for k in keys(_WRITER_ALLOW) if !(k in seen)]
    isempty(stale) || println("allow-list entries with no use (remove them): ", stale)
    @test isempty(stale)
end

@testset "the writer's methods are gone (0067 D14)" begin
    n1 = Node([0.0, 0.0, 0.0], :fixed); n2 = Node([3.0, 0.0, 0.0], :free)
    sec = Section(; A = 1.0e-2, E = 200e9, G = 77e9, Iz = 1.0e-4, Iy = 5.0e-5, J = 2.0e-5, ρ = 7850.0)
    m = Model([n1, n2], [Element(n1, n2, sec)], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0e3])])
    process!(m)
    v = zeros(m.nDOFs); v[n2.globalID[3]] = 1.0
    @test !isdefined(Asap, :solve!)
    @test !hasfield(typeof(m), :_factor)
    @test_throws MethodError solve(m, m.loads)
    @test_throws MethodError solve(m, [m.loads])
    @test_throws MethodError Asap.drift_participation(m, v)
    @test_throws MethodError Asap.drift_participation(m, n2.globalID[3])
    @test_throws MethodError Asap.drift_participation(m, reshape(v, :, 1))
    @test_throws MethodError Asap.linear_response(m, v)
    # the pure path is what stays
    f = factor_stiffness(m)
    @test Asap.linear_response(m, f, v) isa Vector{Float64}
end
