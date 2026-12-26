#!/usr/bin/env julia
# The engine check of the freeze policy (proposal 0067 §5.5, §7, piece P7): code outside Asap
# uses only Asap's frozen surface. It parses every `.jl` file under the paths given and fails
#   (1) on every `Asap.x`, `A.x` for an alias of Asap (`const A = Asap`, `import Asap as A`),
#       and every name in `using Asap: …` / `import Asap: …` that is not in `names(Asap)`;
#   (2) on every field read `v._f` whose name is a private field of a type defined in Asap
#       (an underscore field: the snapshot, snapshot/surface.jl, records none).
# Julia syntax does not carry the receiver's type, so (2) reads names. Not flagged: a name
# that is also a field of a struct, or a name of a named tuple, defined in the same package
# (the files under the same nearest Project.toml) as the read; and `M._f` whose receiver `M`
# is a module or type the scanned code declares (`module`, `struct`, `abstract type`), loads
# (`using`/`import`) or aliases (`const M = Pkg`): its own constant. Not seen: a field read
# through `getfield` or a computed `getproperty`, a module or type a package exports by a
# plain `using` (its name is not in the code; `P._f` on it is flagged when `_f` is an Asap
# private field), and a public (no underscore) field of a type Asap does not export (a name
# check on those flags every same-named field of the engine's and other packages' types).
# No exemption list (§7).
#
#   julia --project=<env with Asap> snapshot/check_engine_surface.jl <file or folder>...
#
# Exit 0 with "engine surface: clean", or 1 with one line per use.

module AsapEngineSurface

using Asap

"""Every field name of every struct type defined in Asap or a module inside it."""
function asap_field_names()
    out, seen = Set{Symbol}(), Set{Module}()
    function walk(mod::Module)
        mod in seen && return
        push!(seen, mod)
        for n in names(mod; all = true)
            isdefined(mod, n) || continue
            obj = getfield(mod, n)
            if obj isa Module && obj !== mod && parentmodule(obj) === mod
                walk(obj)
            elseif obj isa Type
                T = Base.unwrap_unionall(obj)
                T isa DataType && isstructtype(T) && parentmodule(T) === mod &&
                    union!(out, fieldnames(T))
            end
        end
    end
    walk(Asap)
    return out
end


jl_files(path::AbstractString) = isfile(path) ? [path] :
    sort!([joinpath(d, f) for (d, _, fs) in walkdir(path) for f in fs if endswith(f, ".jl")])

_field_name(x) = x isa Symbol ? x :
    x isa Expr && x.head in (:(::), :(=), :const) ? _field_name(x.args[1]) : nothing

"""Names the scanned code defines as its own: struct fields and named-tuple names."""
function own_names!(acc::Set{Symbol}, ex)
    ex isa Expr || return acc
    if ex.head === :struct
        for a in ex.args[3].args
            n = _field_name(a); n isa Symbol && push!(acc, n)
        end
    elseif ex.head === :tuple || ex.head === :parameters
        for a in ex.args
            a isa Expr && a.head in (:(=), :kw) && a.args[1] isa Symbol && push!(acc, a.args[1])
        end
    end
    foreach(a -> own_names!(acc, a), ex.args)
    return acc
end

"""The modules and types the scanned code declares, loads or aliases (`mods`), and its
aliases of Asap (`asap`): `module`, `struct`, `abstract type` and `primitive type` names,
the names `using` and `import` bring in, and `const X = Y` (or `import Y as X`) for a known
`Y`, to a fixed point."""
function known_modules(parsed)
    mods, asap, alias = Set{Symbol}([:Asap]), Set{Symbol}([:Asap]), Tuple{Symbol, Symbol}[]
    _tail(x) = x isa Expr && x.head === :. ? x.args[end] : x
    function walk(ex)
        ex isa Expr || return
        if ex.head === :module
            push!(mods, ex.args[2])
        elseif ex.head in (:struct, :abstract, :primitive)
            T = ex.args[ex.head === :struct ? 2 : 1]
            while T isa Expr; T = T.args[1]; end          # strip `{…}` and `<: …`
            T isa Symbol && push!(mods, T)
        elseif ex.head in (:using, :import)
            for a in ex.args
                if a isa Expr && a.head === :as
                    push!(alias, (a.args[2], _tail(a.args[1])))
                elseif a isa Expr && a.head === :(:)
                    push!(mods, _tail(a.args[1]))
                    foreach(b -> b isa Expr && b.head === :as ? push!(mods, b.args[2]) :
                                 push!(mods, _tail(b)), a.args[2:end])
                else
                    push!(mods, _tail(a))
                end
            end
        elseif ex.head === :const && ex.args[1] isa Expr && ex.args[1].head === :(=) &&
               ex.args[1].args[1] isa Symbol && ex.args[1].args[2] isa Symbol
            push!(alias, (ex.args[1].args[1], ex.args[1].args[2]))
        end
        foreach(walk, ex.args)
    end
    foreach(p -> walk(p[2]), parsed)
    changed = true
    while changed
        changed = false
        for (x, y) in alias
            y in asap && !(x in asap) && (push!(asap, x); changed = true)
            y in mods && !(x in mods) && (push!(mods, x); changed = true)
        end
    end
    return mods, asap
end

"""The directory of the nearest Project.toml above `file` (its package), or "" if none."""
function package_root(file::AbstractString)
    d = dirname(abspath(file))
    while true
        isfile(joinpath(d, "Project.toml")) && return d
        p = dirname(d)
        p == d && return ""
        d = p
    end
end

"""(line, kind, name) of every use the check reads, from the parsed file `ex`: `:name` for
a name read from Asap or an alias of it (`asap`), `:field` for a field read on any receiver
but a module or type in `mods`."""
function uses!(out::Vector, ex, line::Ref{Int}, mods::Set{Symbol}, asap::Set{Symbol})
    ex isa LineNumberNode && (line[] = ex.line; return out)
    ex isa Expr || return out
    if ex.head in (:using, :import)
        for a in ex.args
            # `using Asap: x, y` parses as (:(:), (:., :Asap), (:., :x), (:., :y))
            if a isa Expr && a.head === :(:) && a.args[1] == Expr(:., :Asap)
                for b in a.args[2:end]
                    push!(out, (line[], :name, b.args[end] isa Symbol ? b.args[end] : Symbol(b.args[end])))
                end
            elseif a isa Expr && a.head === :. && length(a.args) == 2 && a.args[1] === :Asap
                push!(out, (line[], :name, a.args[2]))           # `import Asap.x`
            end
        end
        return out
    end
    if ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        f, v = ex.args[2].value, ex.args[1]
        if v in asap
            push!(out, (line[], :name, f))
        elseif !(v in mods)
            push!(out, (line[], :field, f))
        end
    end
    foreach(a -> uses!(out, a, line, mods, asap), ex.args)
    return out
end

function check(paths)
    exported = Set(names(Asap))
    private = filter(n -> startswith(string(n), "_"), asap_field_names())
    files = reduce(vcat, jl_files.(paths); init = String[])
    parsed = [(f, Meta.parseall(read(f, String); filename = f)) for f in files]
    own = Dict{String, Set{Symbol}}()                 # per package
    foreach(p -> own_names!(get!(own, package_root(p[1]), Set{Symbol}()), p[2]), parsed)
    mods, asap = known_modules(parsed)
    bad = String[]
    for (f, ex) in parsed, (line, kind, n) in uses!(Any[], ex, Ref(0), mods, asap)
        if kind === :name && n ∉ exported
            push!(bad, "$f:$line: Asap.$n is not exported")
        elseif kind === :field && n in private && n ∉ own[package_root(f)]
            push!(bad, "$f:$line: .$n is a private field of an Asap type")
        end
    end
    return files, unique!(bad)
end

function main(args)
    isempty(args) && (println(stderr, "usage: check_engine_surface.jl <file or folder>..."); return 2)
    missing_ = filter(!ispath, args)
    isempty(missing_) || error("check_engine_surface: no such path: $(join(missing_, ", "))")
    files, bad = check(args)
    isempty(files) && error("check_engine_surface: no .jl file under $(join(args, ", "))")
    isempty(bad) && (println("engine surface: clean ($(length(files)) files)"); return 0)
    println("engine surface: ", length(bad), " use(s) outside Asap's frozen surface")
    foreach(l -> println("  ", l), bad)
    return 1
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    exit(AsapEngineSurface.main(ARGS))
end
