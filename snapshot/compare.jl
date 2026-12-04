# Compare two snapshots from snapshot.jl bit for bit.
#
#   julia snapshot/compare.jl ref.jls new.jls [--rtol=1e-12]
#
# Leaves are compared with `isequal`, which distinguishes +0.0 from -0.0 and treats
# NaN as equal to NaN. Every mismatch is printed with its path, size, the number of
# differing entries, and over those entries only: max|Δ|, max|Δ|/max|ref| (relative
# to the array's largest finite |entry|) and max_i |Δᵢ|/|refᵢ| (per entry; Inf where
# refᵢ = 0 and Δᵢ ≠ 0, or where one side is NaN/Inf). Keys present on one side only
# are printed as MISSING. With --rtol, a mismatch is tagged "within rtol" only when
# BOTH relative measures are ≤ rtol, else "BEYOND rtol"; it is still a mismatch.
# Both snapshots' leaf counts are printed and must reach the floor in MIN_LEAVES, and
# each top-level block must have exactly the leaf count in LEAF_COUNTS (both files
# next to this script), on both sides. Exit status: 0 when identical, 1 on any
# mismatch, missing key, leaf count below the floor or block count that differs.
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
        idx = [i for i in eachindex(x, y) if !isequal(x[i], y[i])]   # differing entries only
        d = 0.0; rent = 0.0
        for i in idx
            a = Float64(x[i]); b = Float64(y[i])
            Δ = isfinite(a) && isfinite(b) ? abs(a - b) : Inf
            d = max(d, Δ)
            rent = max(rent, Δ == 0 ? 0.0 : (a == 0 ? Inf : Δ / abs(a)))
        end
        fin = [abs(Float64(v)) for v in x if isfinite(v)]
        sx = isempty(fin) ? 0.0 : maximum(fin)
        rarr = d == 0 ? 0.0 : (sx > 0 ? d / sx : Inf)
        tag = ""
        if rtol !== nothing
            ok = rarr <= rtol && rent <= rtol
            ok && (t.within += 1)
            tag = ok ? "  within rtol" : "  BEYOND rtol"
        end
        println("MISMATCH $path  size $(size(x))  entries $(length(idx))  max|Δ| = $d  " *
                "max|Δ|/max|x| = $rarr  max|Δᵢ|/|xᵢ| = $rent$tag")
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

nleaves(x) = x isa AbstractDict ? sum(nleaves, values(x); init = 0) : 1

function main(args)
    fa, fb, rtol = parse_args(args)
    a = deserialize(fa); b = deserialize(fb)
    floor = parse(Int, strip(read(joinpath(@__DIR__, "MIN_LEAVES"), String)))
    na, nb = nleaves(a), nleaves(b)
    println("leaves: ref $na, new $nb (floor $floor from MIN_LEAVES)")
    low = na < floor || nb < floor
    low && println("TOO FEW LEAVES: a snapshot is below the floor in MIN_LEAVES")
    # exact per-block counts
    expected = Dict{String, Int}()
    for ln in eachline(joinpath(@__DIR__, "LEAF_COUNTS"))
        ln = strip(ln); (isempty(ln) || startswith(ln, "#")) && continue
        k, v = split(ln); expected[k] = parse(Int, v)
    end
    for (side, snap) in (("ref", a), ("new", b)), k in sort!(collect(union(keys(expected), keys(snap))))
        n = haskey(snap, k) ? nleaves(snap[k]) : 0
        e = get(expected, k, 0)
        if n != e
            low = true
            println("BLOCK COUNT $side/$k: $n leaves, LEAF_COUNTS expects $e")
        end
    end
    t = Tally(0, 0, 0, 0)
    walk!(t, "", a, b, rtol)
    msg = "checked $(t.checked) leaves: $(t.mismatched) mismatches, $(t.missing) missing keys"
    rtol === nothing || (msg *= "; $(t.within) of the mismatches within rtol = $rtol")
    println(msg)
    return t.mismatched + t.missing == 0 && !low ? 0 : 1
end

exit(main(ARGS))
