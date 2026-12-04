# Units boundary guard (A-7 step 3): every `ustrip` names its target unit.
#
# A one-argument `ustrip(x)` (or `ustrip.(xs)`) returns the number in whatever unit `x`
# happens to carry, so a value in kN or mm passes through as if it were SI. This test
# parses every `.jl` file under src/, ext/, test/, benchmark/ and snapshot/ and fails on
# any call to `ustrip` (bare or qualified, plain or broadcast) with exactly one
# positional argument, on the type-only form `ustrip(Float64, x)`, and on `ustrip` passed
# as a function value (`map(ustrip, xs)`, `x |> ustrip`), listing file and line.

using Test

const _GUARD_ROOT = normpath(joinpath(@__DIR__, ".."))
const _GUARD_DIRS = ("src", "ext", "test", "benchmark", "snapshot")

_is_ustrip(f) = f === :ustrip ||
    (f isa Expr && f.head === :. && length(f.args) == 2 && f.args[2] == QuoteNode(:ustrip))

_npositional(args) = count(a -> !(a isa Expr && a.head === :parameters), args)
_positional(args) = filter(a -> !(a isa Expr && a.head === :parameters), args)

# Number types that make `ustrip(T, x)` strip without naming a unit.
const _TYPE_ONLY = (:Float64, :Float32, :Float16, :Int, :Int64, :Real, :Number, :BigFloat)

"""Every one-argument `ustrip` call in `ex`, as (line, text) pairs."""
function _bare_ustrips!(hits, ex, line::Ref{Int})
    if ex isa LineNumberNode
        line[] = ex.line
    elseif ex isa Expr
        if ex.head === :call && _is_ustrip(ex.args[1]) && _npositional(ex.args[2:end]) == 1
            push!(hits, (line[], string(ex)))
        elseif ex.head === :call && _is_ustrip(ex.args[1]) &&
               (p = _positional(ex.args[2:end]); length(p) == 2 && p[1] in _TYPE_ONLY)
            push!(hits, (line[], string(ex)))
        elseif ex.head === :call && any(_is_ustrip, ex.args[2:end])
            push!(hits, (line[], string(ex)))   # ustrip passed as a function value
        elseif ex.head === :. && length(ex.args) == 2 && _is_ustrip(ex.args[1]) &&
               ex.args[2] isa Expr && ex.args[2].head === :tuple && _npositional(ex.args[2].args) == 1
            push!(hits, (line[], string(ex)))
        end
        for a in ex.args
            _bare_ustrips!(hits, a, line)
        end
    end
    return hits
end

"""(file, line, text) of every one-argument `ustrip` in the `.jl` files under `dirs`."""
function bare_ustrip_calls(root::AbstractString = _GUARD_ROOT, dirs = _GUARD_DIRS)
    found = Tuple{String, Int, String}[]
    for d in dirs, (dir, _, files) in walkdir(joinpath(root, d)), f in files
        endswith(f, ".jl") || continue
        path = joinpath(dir, f)
        ast = Meta.parseall(read(path, String); filename = path)
        rel = relpath(path, root)
        Meta.isexpr(ast, :error) && error("units guard: $rel does not parse")
        for (ln, txt) in _bare_ustrips!(Tuple{Int, String}[], ast, Ref(0))
            push!(found, (rel, ln, txt))
        end
    end
    return found
end

@testset "units guard: no one-argument ustrip" begin
    # The walker finds the forms it must refuse (and leaves the two-argument ones alone).
    probe = Meta.parseall("a = ustrip(x)\nb = ustrip.(xs)\nc = Unitful.ustrip(y)\n" *
                          "d = ustrip(u\"m\", x)\ne = ustrip.(u\"m\", xs)\nf = ustrip(Float64, u\"m\", x)\n" *
                          "g = ustrip(Float64, x)\nh = map(ustrip, xs)\ni = x |> ustrip\nj = ustrip(U, x)")
    @test [h[1] for h in _bare_ustrips!(Tuple{Int, String}[], probe, Ref(0))] == [1, 2, 3, 7, 8, 9]

    found = bare_ustrip_calls()
    for (file, line, txt) in found
        println("one-argument ustrip (name the target unit): $file:$line  $txt")
    end
    @test isempty(found)
end
