# Compare two snapshots from snapshot.jl bit for bit.
#
#   julia snapshot/compare.jl ref.jls new.jls [--rtol=1e-12]
#
# Leaves are compared with `isequal`, which distinguishes +0.0 from -0.0 and treats
# NaN as equal to NaN. Every mismatch is printed with its path, size, max|Δ| and
# max|Δ|/max|ref|; keys present on one side only are printed as MISSING. With
# --rtol, each mismatch is also marked "within rtol" or "BEYOND rtol"; it is still a
# mismatch. Exit status: 0 when identical, 1 on any mismatch or missing key.
using Serialization, SparseArrays, LinearAlgebra

function parse_args(args)
    files = String[]; rtol = nothing
    for a in args
        if startswith(a, "--rtol=")
            rtol = parse(Float64, a[8:end])
        else
            push!(files, a)
        end
    end
    length(files) == 2 || error("usage: julia compare.jl ref.jls new.jls [--rtol=1e-12]")
    return files[1], files[2], rtol
end

mutable struct Tally
    checked::Int
    mismatched::Int
    within::Int
    missing::Int
end

_num(x) = x isa AbstractArray && eltype(x) <: Real && !(eltype(x) <: Bool)

function leaf!(t::Tally, path, x, y, rtol)
    t.checked += 1
    isequal(x, y) && return
    t.mismatched += 1
    if _num(x) && _num(y) && size(x) == size(y)
        d = isempty(x) ? 0.0 : maximum(abs.(Float64.(x) .- Float64.(y)))
        sx = isempty(x) ? 0.0 : maximum(abs, Float64.(x))
        rel = sx > 0 ? d / sx : (d == 0 ? 0.0 : Inf)
        nd = count(i -> !isequal(x[i], y[i]), eachindex(x, y))
        tag = ""
        if rtol !== nothing
            ok = rel <= rtol
            ok && (t.within += 1)
            tag = ok ? "  within rtol" : "  BEYOND rtol"
        end
        println("MISMATCH $path  size $(size(x))  entries $nd  max|Δ| = $d  max|Δ|/max|x| = $rel$tag")
    elseif _num(x) && _num(y)
        println("MISMATCH $path  size $(size(x)) vs $(size(y))")
    else
        println("MISMATCH $path  $(repr(x; context = :limit => true)) vs $(repr(y; context = :limit => true))")
    end
end

function walk!(t::Tally, path, x, y, rtol)
    if x isa AbstractDict && y isa AbstractDict
        for k in sort!(collect(union(keys(x), keys(y))))
            p = isempty(path) ? string(k) : "$path/$k"
            if !haskey(y, k)
                t.missing += 1; println("MISSING in new: $p")
            elseif !haskey(x, k)
                t.missing += 1; println("MISSING in ref: $p")
            else
                walk!(t, p, x[k], y[k], rtol)
            end
        end
    elseif x isa AbstractDict || y isa AbstractDict
        t.checked += 1; t.mismatched += 1
        println("MISMATCH $path  structure: $(typeof(x)) vs $(typeof(y))")
    else
        leaf!(t, path, x, y, rtol)
    end
end

function main(args)
    fa, fb, rtol = parse_args(args)
    a = deserialize(fa); b = deserialize(fb)
    t = Tally(0, 0, 0, 0)
    walk!(t, "", a, b, rtol)
    msg = "checked $(t.checked) leaves: $(t.mismatched) mismatches, $(t.missing) missing keys"
    rtol === nothing || (msg *= "; $(t.within) of the mismatches within rtol = $rtol")
    println(msg)
    return t.mismatched + t.missing == 0 ? 0 : 1
end

exit(main(ARGS))
