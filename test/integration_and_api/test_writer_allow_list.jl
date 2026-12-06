# Legacy-writer allow-list (docs/solve_plan.md §5.2; registers L-3, L-4).
#
# The writer (src/Model/analysis/legacy_writer.jl) is for legacy code and the viewer. In
# `src/` outside that file, it may be reached only from the functions listed below, and
# the list may only shrink. This test parses every `.jl` file under src/ and records, by
# (file, enclosing function), each:
# - call to `solve!` other than the analysis dispatch form `solve!(model, :symbol; …)`
#   (the writer's methods are all `solve!`);
# - call to `_writer_factor!`, `_writer_solve!`, `_adapter_solve`, `_adapter_factor!` or
#   `_get_factorization` (the writer's internals);
# - read or write of the writer state `._factor` and `._elemental_loads` (L-4).
# A hit outside the list fails; a list entry with no hit fails too (remove it).
#
# Not covered: the `solve(model, …)` adapters are methods of `solve`, which the pure path's
# `solve(f, F)` also is; a call cannot be told apart from `solve(f, F)` by the AST alone
# (it depends on the argument types), so calls of `solve` are not recorded. Their
# internals `_adapter_solve` and `_adapter_factor!` are.

using Test

const _WRITER_FILE = joinpath("src", "Model", "analysis", "legacy_writer.jl")

# (file under src/, enclosing function) => why it is allowed. Function names as written
# at the definition (`Base.copy` → "copy").
const _WRITER_ALLOW = Dict{Tuple{String, String}, String}(
    # Calls of the writer (§5.2 allow-list).
    ("Model/analysis/dispatch.jl", "solve!") => "`:static` and `:all` arms of solve!(model, ::Symbol)",
    ("Model/utilities.jl", "copy") => "Base.copy(::TrussModel) solves the copy",
    ("Analysis/force_analysis/envelopes.jl", "load_envelopes") => "until A-8 piece 3 deletes it",
    ("Nonlinear/pdelta.jl", "solve_pdelta!") => "first-order solve; P-Δ moves onto the factor in 1d",
    ("Nonlinear/buckling.jl", "solve_buckling!") => "reference axial forces; until A-14",
    # Resets of the L-4 state to `nothing` (invalidations, not writes of content).
    ("Model/analysis/processing_pipeline.jl", "process!") => "resets the slot and the load index",
    ("Model/analysis/model_updates.jl", "update!") => "resets the slot and the load index",
    ("Model/parametricprocessing.jl", "_invalidate_parametric_caches!") => "topology commit reset",
    # The relabelled L-4 load index, filled lazily by its reader (moves behind the
    # checked entry point `_model_path_state` in piece 2).
    ("Analysis/force_analysis/elemental_load_index.jl", "get_elemental_loads") => "lazy L-4 load index",
    # Deleted or moved onto an explicit factor in A-8 piece 1c.
    ("Model/analysis/factorization_cache.jl", "factorize!") => "deleted in 1c",
    ("Model/analysis/factorization_cache.jl", "clear_factorization!") => "deleted in 1c",
    ("Model/analysis/factorization_cache.jl", "_get_factorization") => "deleted in 1c",
    ("Model/analysis/drift_participation.jl", "_virtual_fields") => "drift adapters move into the writer in 1c",
    ("Model/analysis/sensitivity.jl", "_sensitivity_state") => "takes the factor explicitly in 1c",
)

const _WRITER_CALLS = (:_writer_factor!, :_writer_solve!, :_adapter_solve, :_adapter_factor!,
                       :_get_factorization)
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

"""Whether call `ex` (a `solve!` call) is the analysis dispatch `solve!(m, :sym; …)`."""
function _is_dispatch(ex)
    pos = [a for a in ex.args[2:end] if !(a isa Expr && a.head === :parameters)]
    return length(pos) >= 2 && pos[2] isa QuoteNode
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
        if (c === :solve! && !_is_dispatch(ex)) || c in _WRITER_CALLS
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
        relpath(path, root) == _WRITER_FILE && continue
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
        b(m) = solve!(m, :modal; n = 2)
        c(m) = m._factor
        \"\"\"solve!(model)\"\"\"
        function d(m) Asap._writer_factor!(m) end
        """)
    @test [(h[1], h[3]) for h in _writer_hits!(Tuple{String, Int, String}[], probe, "<top>", Ref(0))] ==
          [("a", "solve!"), ("c", "._factor"), ("d", "_writer_factor!")]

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
