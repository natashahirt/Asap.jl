#!/usr/bin/env julia
# The frozen public surface of Asap (proposal 0067 §5.1): the export list, every exported
# type's parameters and supertype, the public fields (name and type) of every exported
# struct type, every method of every exported function or type (positional argument names
# and types, keyword names and types), and the value of every exported constant. Written to
# snapshot/surface.jl; checked by test/test_frozen_surface.jl. Asap's own copy of the
# mechanism of MenegrothRoot's scripts/snapshot_surface.jl (which loads MenegrothRoot and
# records its surface), with 0067's additions (types, field types, methods, constants, the
# refusal of a `kw...` keyword and of an extension method on an exported name).
#
#   julia --project=<env with Asap> snapshot/snapshot_surface.jl            # print
#   julia --project=<env with Asap> snapshot/snapshot_surface.jl --check    # compare, exit 1 on a difference
#   julia --project=<env with Asap> snapshot/snapshot_surface.jl --write    # regenerate
#
# Run with --write only in a commit that names the surface change (0067 §5.6). An extension
# of Asap may add no method to an exported name (§5.3), so the surface is the same whether
# or not one is loaded; the script refuses a method of an exported name defined outside
# Asap. Underscore fields are private and not recorded. Types print relative to Asap, so
# the text does not depend on what the calling process has loaded.
# Not recorded (0067 §5.4): return types, exception types, keyword defaults (pinned by
# snapshot/defaults.jl), docstrings, non-exported names, and the methods Asap adds to Base
# functions on its types (`length(::Element)`, `show`, indexing): behaviour outside this
# snapshot (register A-955).

module AsapSurface

using Asap

const _ROOT = dirname(@__DIR__)
const SURFACE_FILE = joinpath(_ROOT, "snapshot", "surface.jl")

_in_asap(mod::Module) = mod === Asap || (parentmodule(mod) !== mod && _in_asap(parentmodule(mod)))

"""Refuse a method of the exported `name` defined outside Asap (an extension's; 0067 §5.3)."""
function check_method_module(name::Symbol, m::Method)
    _in_asap(m.module) || error("snapshot_surface: $(m.module) adds a method to the exported " *
        "$name ($(m.sig), $(m.file):$(m.line)); an extension may not extend the frozen " *
        "surface (0067 §5.3).")
    return nothing
end

"""`struct Name{T<:B, …} <: Super` for an exported type: its kind (abstract, primitive,
mutable or immutable struct), parameters and supertype."""
function type_string(obj::Type)
    T = Base.unwrap_unionall(obj)
    T isa DataType || return string("= ", _str(obj))           # an exported alias of a Union
    tvs(p) = p isa TypeVar ?
        string(p.name, p.lb === Union{} ? "" : string(">:", _str(p.lb)),
               p.ub === Any ? "" : string("<:", _str(p.ub))) : _str(p)
    ps = isempty(T.parameters) ? "" : string("{", join(map(tvs, T.parameters), ", "), "}")
    kind = isabstracttype(T) ? "abstract type " : isprimitivetype(T) ? "primitive type " :
           ismutabletype(T) ? "mutable struct " : "struct "
    return string(kind, nameof(T), ps, " <: ", _str(supertype(T)))
end

_unwrap(obj) = obj isa UnionAll ? Base.unwrap_unionall(obj) : obj

# Types print relative to a module: a name it can see prints bare, any other qualified. The
# reference module is Asap, not the active one (Main), so the text does not depend on what
# the calling process has loaded.
const _CTX = Base.ImmutableDict{Symbol, Any}(:module, Asap)
_str(x) = sprint(show, x; context = _CTX)

"""The positional arguments of `m` as (name, type) pairs, and its type variables, printed
relative to Asap (`Base.arg_decl_parts` with the reference module fixed)."""
function _decls(m::Method)
    tv, sig = Any[], m.sig
    while sig isa UnionAll
        push!(tv, sig.var); sig = sig.body
    end
    env = _CTX
    for t in tv; env = Base.ImmutableDict(env, :unionall_env => t); end
    argnames = Base.method_argnames(m)
    return tv, [Base.argtype_decl(env, argnames[i], sig, i, m.nargs, m.isva) for i in 2:m.nargs]
end

_decl_string((a, t)) = isempty(t) ? string(a) : string(a, "::", t)

"""The keywords of `m` as `k::T` (bare `k` when untyped; 0067 §1 item 3 freezes their
types): the leading positional arguments of its keyword-body method, which
`Base.bodyfunction` finds, or for an inner constructor the closure its code calls."""
function _kw_decls(m::Method)
    kws = Base.kwarg_decl(m)
    isempty(kws) && return String[]
    f = Base.bodyfunction(m)
    if f === nothing
        q = [st.value for st in Base.uncompressed_ast(m).code if st isa QuoteNode && st.value isa Function]
        length(q) == 1 || error("snapshot_surface: no keyword body found for $(m.sig) ($(m.file):$(m.line)).")
        f = only(q)
    end
    body = only(o for o in methods(f) if o.nargs == m.nargs + length(kws) + 1)
    _, decls = _decls(body)
    first.(decls[1:length(kws)]) == string.(kws) ||
        error("snapshot_surface: the keyword body of $(m.sig) does not lead with its keywords.")
    return _decl_string.(decls[1:length(kws)])
end

"""`name(a::A, b::B; k1::K1, k2) where {T}` for method `m` of the exported `name`.
Keywords sorted (their order is not part of a call). A method generated for an omitted
positional default forwards its keywords as `kwargs...`; it takes the keywords of the
method it was generated from (same file and line, more positional arguments). Any other
`...` keyword is an error: reflection cannot see the names behind it (0067 §5.1)."""
function method_string(name::Symbol, m::Method, all::Vector{Method})
    tv, decls = _decls(m)
    args = join(_decl_string.(decls), ", ")
    kws = string.(Base.kwarg_decl(m))
    if any(k -> endswith(k, "..."), kws)
        full = [o for o in all if o !== m && o.file === m.file && o.line == m.line &&
                o.nargs > m.nargs && !any(k -> endswith(string(k), "..."), Base.kwarg_decl(o))]
        isempty(full) && error("snapshot_surface: $name has a method with a varargs keyword " *
            "($(m.sig), $(m.file):$(m.line)); spell its keywords (0067 §5.1).")
        kws = _kw_decls(first(full))
    else
        kws = _kw_decls(m)
    end
    s = string(name, "(", args, isempty(kws) ? "" : "; " * join(sort!(kws), ", "), ")")
    return isempty(tv) ? s : string(s, " where {", join(_str.(tv), ", "), "}")
end

function surface()
    exports = sort!([String(n) for n in names(Asap) if n !== :Asap])
    types = Dict{String, String}()
    fields = Dict{String, Vector{String}}()
    methods_ = Dict{String, Vector{String}}()
    constants = Dict{String, String}()
    for n in exports
        obj = getfield(Asap, Symbol(n))
        T = _unwrap(obj)
        obj isa Type && (types[n] = type_string(obj))
        if T isa DataType && isstructtype(T) && !(T <: Enum) && fieldcount(T) > 0
            fields[n] = [string(f, "::", _str(fieldtype(T, f))) for f in fieldnames(T)
                         if !startswith(string(f), "_")]
        end
        if obj isa Function || obj isa Type
            ms = collect(methods(obj))
            foreach(m -> check_method_module(Symbol(n), m), ms)
            isempty(ms) || (methods_[n] = sort!([method_string(Symbol(n), m, ms) for m in ms]))
        else
            v = string(_str(obj), "::", _str(typeof(obj)))
            constants[n] = obj isa Enum ? string(v, " = ", Integer(obj)) : v
        end
    end
    return (exports = exports, types = types, fields = fields, methods = methods_, constants = constants)
end

function _render_dict(io::IO, key::String, d::Dict{String, V}) where V
    println(io, "    ", key, " = Dict{String, ", V, "}(")
    for k in sort!(collect(keys(d)))
        println(io, "        ", repr(k), " => ", repr(d[k]), ",")
    end
    println(io, "    ),")
end

function render(io::IO, s)
    println(io, "# Generated by snapshot/snapshot_surface.jl (0067 §5.1). Regenerate only in a commit")
    println(io, "# that names the surface change (§5.6); never edit by hand.")
    println(io, "(")
    println(io, "    exports = [")
    foreach(n -> println(io, "        ", repr(n), ","), s.exports)
    println(io, "    ],")
    _render_dict(io, "types", s.types)
    _render_dict(io, "fields", s.fields)
    _render_dict(io, "methods", s.methods)
    _render_dict(io, "constants", s.constants)
    println(io, ")")
end

"""The differences between the recorded surface `old` and the live one `new`, one line each."""
function diff_lines(old, new)
    out = String[]
    for n in setdiff(old.exports, new.exports); push!(out, "export removed: $n"); end
    for n in setdiff(new.exports, old.exports); push!(out, "export added: $n"); end
    for key in (:types, :fields, :methods, :constants)
        a, b = getfield(old, key), getfield(new, key)
        for k in sort!(collect(union(keys(a), keys(b))))
            va, vb = get(a, k, nothing), get(b, k, nothing)
            va == vb && continue
            if va isa Vector && vb isa Vector
                for x in setdiff(va, vb); push!(out, "$key $k removed: $x"); end
                for x in setdiff(vb, va); push!(out, "$key $k added: $x"); end
                isempty(setdiff(va, vb)) && isempty(setdiff(vb, va)) && push!(out, "$key $k reordered")
            else
                push!(out, "$key $k: $(repr(va)) => $(repr(vb))")
            end
        end
    end
    return out
end

recorded() = Base.include(Module(), SURFACE_FILE)

function main(args)
    if "--write" in args
        s = surface()                    # before opening: a failure must not truncate the file
        open(io -> render(io, s), SURFACE_FILE, "w")
        println("wrote ", SURFACE_FILE)
    elseif "--check" in args
        d = diff_lines(recorded(), surface())
        isempty(d) && (println("frozen surface: identical"); return 0)
        println("frozen surface: ", length(d), " difference(s) against ", SURFACE_FILE)
        foreach(l -> println("  ", l), d)
        return 1
    else
        render(stdout, surface())
    end
    return 0
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    exit(AsapSurface.main(ARGS))
end
