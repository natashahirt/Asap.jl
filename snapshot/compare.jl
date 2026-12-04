# Compare two snapshots from snapshot.jl bit for bit, then judge each mismatch by its rule.
#
#   julia snapshot/compare.jl ref.jls new.jls [--rtol=1e-12]
#
# Leaves are compared with `isequal`, which distinguishes +0.0 from -0.0 and treats
# NaN as equal to NaN. Every mismatch is printed with its path, size, the number of
# differing entries, and over those entries only: max|Δ|, max|Δ|/max|ref| (relative
# to the array's largest finite |entry|) and max_i |Δᵢ|/|refᵢ| (per entry; Inf where
# refᵢ = 0 and Δᵢ ≠ 0, or where one side is NaN/Inf). Keys present on one side only
# are printed as MISSING.
#
# Without --rtol the gate is bitwise: any mismatch fails. With --rtol, each mismatch
# is judged by the rule `TOLERANCES` (next to this script) assigns to its path and is
# printed with that rule, its measure and "within" or "BEYOND":
#
#   rel        (default, every path no pattern matches) max|Δ|/max|x| ≤ rtol AND
#              max|Δᵢ|/|xᵢ| ≤ rtol;
#   scale=…    max_i |Δᵢ| / sᵢ ≤ rtol, sᵢ the size of the terms that cancel in entry i,
#              taken from the reference snapshot;
#   normwise   max|Δ| / max|x| ≤ rtol (no per-entry measure);
#   subspace   modes grouped into clusters by eigenvalue gap; a lone mode is judged by
#              `rel`, a cluster by the largest principal angle between the two spans
#              (sin θ ≤ rtol) and by its normalisation (see `subspace_measure`).
#
# Exit status: 0 when identical, or (with --rtol) when every mismatch is within its
# rule; 1 on a mismatch beyond its rule (or any mismatch without --rtol), a missing
# key, a leaf count below MIN_LEAVES, a block count that differs from LEAF_COUNTS, or
# a TOLERANCES error (bad line, a pattern that matches nothing, a pattern that matches
# a leaf its rule may not govern, a leaf matched by two patterns).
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

# =============================================================================
# TOLERANCES
# =============================================================================
#
# One rule per line: `<pattern> <rule> [key=value …]`. A pattern is a leaf path whose
# segments are literal keys or `*` (exactly one segment, any key). Its last segment
# is literal, or several literals joined by `|` (one rule per name, each of which
# must match a leaf). Each rule may govern only the leaf names in GUARD, and only where
# the leaf's parent record has the listed sibling keys, so no pattern can reach K, u,
# reactions, end forces or any other primary result.

struct Rule
    line::Int
    pattern::Vector{String}
    kind::Symbol            # :drift, :endforce, :normwise, :subspace
    opts::Dict{String, String}
    hits::Base.RefValue{Int}
end

# kind => (leaf names it may govern, sibling keys the parent record must have)
const GUARD = Dict(
    :drift    => (("nonframe",), ("δ", "c", "element_ids", "nonframe")),
    :endforce => (("axial_force",), ("forces", "axial_force", "K", "R", "LCS")),
    :normwise => (("P", "Vy", "Vz", "My", "Mz", "T"), ("x", "resolution")),
    :subspace => (("mode_shapes", "consistent"), ()),
)

function parse_tolerances(file)
    rules = Rule[]; errs = String[]
    for (i, raw) in enumerate(eachline(file))
        ln = strip(split(raw, '#'; limit = 2)[1])
        isempty(ln) && continue
        tok = split(ln)
        length(tok) >= 2 || (push!(errs, "line $i: expected `<pattern> <rule> [key=value …]`"); continue)
        pat = String.(split(tok[1], '/'))
        if any(isempty, pat) || any(s -> occursin('*', s) && s != "*", pat) ||
           any(s -> occursin('|', s), pat[1:end-1]) || any(isempty, split(last(pat), '|')) ||
           occursin('*', last(pat))
            push!(errs, "line $i: pattern $(tok[1]): segments must be literal or `*`; the last literal, or literals joined by `|`")
            continue
        end
        opts = Dict{String, String}()
        for t in tok[3:end]
            k, v = occursin('=', t) ? split(t, '='; limit = 2) : (t, "")
            opts[String(k)] = String(v)
        end
        r = tok[2]
        kind = r == "scale=drift(δ,c)"        ? :drift :
               r == "scale=maxabs(forces)"    ? :endforce :
               r == "normwise"                ? :normwise :
               r == "subspace"                ? :subspace : nothing
        if kind === nothing
            push!(errs, "line $i: unknown rule $r (scale=drift(δ,c), scale=maxabs(forces), normwise, subspace)")
            continue
        end
        names = String.(split(last(pat), '|'))
        bad = filter(n -> n ∉ GUARD[kind][1], names)
        if !isempty(bad)
            push!(errs, "line $i: rule $r may not govern a leaf named $(join(bad, ", ")) (allowed: $(join(GUARD[kind][1], ", ")))")
            continue
        end
        if kind == :subspace
            for k in ("eig", "gap", "norm")
                haskey(opts, k) || push!(errs, "line $i: subspace needs $k=…")
            end
            get(opts, "norm", "mass") in ("mass", "max") || push!(errs, "line $i: norm must be mass or max")
            haskey(opts, "gap") && tryparse(Float64, opts["gap"]) === nothing && push!(errs, "line $i: bad gap")
            haskey(opts, "gap") && (g = tryparse(Float64, opts["gap"]); g !== nothing && !(0 < g < 1)) &&
                push!(errs, "line $i: gap must be in (0, 1)")
            setdiff(keys(opts), ("eig", "gap", "norm")) |> s -> isempty(s) || push!(errs, "line $i: unknown options $s")
        else
            isempty(opts) || push!(errs, "line $i: rule $r takes no options")
        end
        for n in names     # `a|b` is one rule per name, each must match something
            push!(rules, Rule(i, [pat[1:end-1]; n], kind, opts, Ref(0)))
        end
    end
    return rules, errs
end

matches(r::Rule, segs) = length(segs) == length(r.pattern) &&
                         all(p == "*" || p == s for (p, s) in zip(r.pattern, segs))

"""Resolve `spec` against the leaf at `segs`: `/a/b` from the root, else relative to the
leaf's parent record (`..` goes up one)."""
function resolve(root, segs, spec)
    if startswith(spec, "/")
        path = String.(split(spec[2:end], '/'))
    else
        path = copy(segs[1:end-1])
        for s in split(spec, '/')
            s == ".." ? pop!(path) : s == "." ? nothing : push!(path, String(s))
        end
    end
    x = root
    for s in path
        (x isa AbstractDict && haskey(x, s)) || return nothing
        x = x[s]
    end
    return x
end

parent_of(root, segs) = resolve(root, segs, ".")   # the leaf's parent record

# =============================================================================
# Measures
# =============================================================================

_num(x) = x isa AbstractArray && eltype(x) <: Real && !(eltype(x) <: Bool)
_absdiff(a, b) = isfinite(a) && isfinite(b) ? abs(a - b) : (isequal(a, b) ? 0.0 : Inf)
_maxfin(x) = (f = [abs(Float64(v)) for v in x if isfinite(v)]; isempty(f) ? 0.0 : maximum(f))
_ratio(d, s) = d == 0 ? 0.0 : (s > 0 ? d / s : Inf)

"""`rel` over the entries `idx` of x and y: (max|Δ|/max|x| over all of x, max|Δᵢ|/|xᵢ|)."""
function rel_measure(x, y, idx = eachindex(x))
    d = 0.0; rent = 0.0
    for i in idx
        a = Float64(x[i]); b = Float64(y[i])
        Δ = _absdiff(a, b)
        d = max(d, Δ)
        rent = max(rent, Δ == 0 ? 0.0 : (a == 0 ? Inf : Δ / abs(a)))
    end
    return _ratio(d, _maxfin(x)), rent
end

"""scale=drift(δ,c): nonframe = δ − Σc, so entry j is measured against
max(|δⱼ|, Σᵢ |cᵢⱼ|) from the reference record (c is a vector, or a matrix with one
column per virtual load)."""
function drift_scale(par)
    δ = par["δ"]; c = par["c"]
    c isa AbstractVector && (c = reshape(c, :, 1))
    size(c, 2) == length(δ) == length(par["nonframe"]) || error("drift record shapes: c $(size(c)), δ $(size(δ))")
    return [max(abs(δ[j]), sum(abs, view(c, :, j))) for j in eachindex(δ)]
end

"""scale=maxabs(forces): a member result read from its end forces is measured against
the element's largest |end force| in the reference record."""
endforce_scale(par) = fill(_maxfin(par["forces"]), 1)

function scale_measure(x, y, s)
    length(s) == length(x) || error("scale has $(length(s)) entries, leaf $(length(x))")
    m = 0.0
    for i in eachindex(x)
        m = max(m, _ratio(_absdiff(Float64(x[i]), Float64(y[i])), s[i]))
    end
    return m
end

"""Eigenvalue clusters: consecutive indices whose relative gap
|λᵢ₊₁ − λᵢ| / max(|λᵢ|, |λᵢ₊₁|) is below `gap`."""
function clusters(λ, gap)
    cl = [[1]]
    for i in 2:length(λ)
        g = abs(λ[i] - λ[i-1]) / max(abs(λ[i]), abs(λ[i-1]))
        g < gap ? push!(cl[end], i) : push!(cl, [i])
    end
    return cl
end

"""Largest-angle sine between span(X) and span(Y) (same dimension), accurate for small
angles: ‖Qy − Qx (Qxᵀ Qy)‖₂ with Qx, Qy orthonormal bases (not √(1 − σ_min²), which
loses everything below √eps)."""
function sin_largest_angle(X, Y)
    Qx = Matrix(qr(X).Q); Qy = Matrix(qr(Y).Q)
    return opnorm(Qy - Qx * (Qx' * Qy))
end

"""subspace: for each eigenvalue cluster (from the reference eigenvalues `λ`) of the
columns of x and y:
- a single mode: `rel` (both measures) over its column, against max|x| of the whole array;
- a cluster: (a) sin of the largest principal angle between the two spans, Euclidean
  inner product (the span does not depend on the inner product; sin θ = 0 iff the
  spans agree); (b) normalisation. `norm=mass` (φᵀMφ = 1): two M-orthonormal bases of
  one subspace differ by an orthogonal k×k matrix, so Q = x_J \\ y_J must be orthogonal,
  max|QᵀQ − I| ≤ rtol. This needs no M and is equivalent to y_J being M-orthonormal
  given x_J is. `norm=max` (each column scaled to max|φ| = 1): any basis of the
  eigenspace is valid, so each column's max|entry| must match, relative.
Returns (measure, description)."""
function subspace_measure(x, y, λ, gap, norm)
    size(x) == size(y) || return Inf, "size $(size(x)) vs $(size(y))"
    k = size(x, 2)
    length(λ) >= k || error("subspace: $(length(λ)) eigenvalues for $k modes")
    worst = 0.0; parts = String[]
    sx = _maxfin(x)
    for J in clusters(view(λ, 1:k), gap)
        isequal(x[:, J], y[:, J]) && continue
        if length(J) == 1
            idx = [CartesianIndex(i, J[1]) for i in axes(x, 1) if !isequal(x[i, J[1]], y[i, J[1]])]
            ra, re = rel_measure(x, y, idx)
            m = max(ra, re)
            push!(parts, "mode $(J[1]) rel: max|Δ|/max|x| = $ra, max|Δᵢ|/|xᵢ| = $re")
        else
            X = x[:, J]; Y = y[:, J]
            if !(all(isfinite, X) && all(isfinite, Y))
                m = Inf; push!(parts, "modes $J non-finite")
            else
                s = sin_largest_angle(X, Y)
                if norm == "mass"
                    Q = X \ Y
                    nm = maximum(abs, Q' * Q - I)
                    push!(parts, "modes $(first(J))-$(last(J)) cluster: sinθ = $s, max|QᵀQ − I| = $nm")
                else
                    nm = maximum(abs(_maxfin(view(Y, :, j)) - _maxfin(view(X, :, j))) / _maxfin(view(X, :, j)) for j in axes(X, 2))
                    push!(parts, "modes $(first(J))-$(last(J)) cluster: sinθ = $s, max rel Δ(max|φⱼ|) = $nm")
                end
                m = max(s, nm)
            end
        end
        worst = max(worst, m)
    end
    return worst, join(parts, "; ")
end

# =============================================================================
# Walk
# =============================================================================

mutable struct Tally
    checked::Int
    mismatched::Int
    missing::Int
    beyond::Int
    within::Dict{String, Int}       # rule name => mismatches within it
end

rulename(r::Nothing) = "rel"
rulename(r::Rule) = r.kind == :drift ? "scale=drift(δ,c)" : r.kind == :endforce ? "scale=maxabs(forces)" :
                    r.kind == :normwise ? "normwise" : "subspace"

"""Find the rule for a leaf, checking every guard; errors go to `errs`."""
function rule_for(rules, root, segs, errs)
    hit = nothing
    for r in rules
        matches(r, segs) || continue
        r.hits[] += 1
        p = join(segs, "/")
        if hit !== nothing
            push!(errs, "$p matched by lines $(hit.line) and $(r.line)")
            continue
        end
        par = parent_of(root, segs)
        need = GUARD[r.kind][2]
        if !(par isa AbstractDict) || !all(k -> haskey(par, k), need)
            push!(errs, "line $(r.line) matches $p, whose record lacks $(join(need, ", ")): not a result this rule may govern")
            continue
        end
        leaf = par[last(segs)]
        if !_num(leaf) || (r.kind == :subspace && !(leaf isa AbstractMatrix))
            push!(errs, "line $(r.line) matches $p, which is not a numeric $(r.kind == :subspace ? "matrix" : "array")")
            continue
        end
        hit = r
    end
    return hit
end

function judge(r, x, y, ref, segs, rtol)
    size(x) == size(y) || return Inf, "size $(size(x)) vs $(size(y))"
    if r === nothing
        ra, re = rel_measure(x, y)
        return max(ra, re), ""
    end
    par = parent_of(ref, segs)
    if r.kind == :drift
        s = drift_scale(par)
        return scale_measure(x, y, s), "max|Δᵢ|/max(|δ|, Σ|c|) with scale $(s)"
    elseif r.kind == :endforce
        s = endforce_scale(par)
        return scale_measure(x, y, s), "max|Δ|/max|forces| with scale $(s[1])"
    elseif r.kind == :normwise
        m = _ratio(maximum(i -> _absdiff(Float64(x[i]), Float64(y[i])), eachindex(x)), _maxfin(x))
        return m, "max|Δ|/max|x|"
    else
        λ = resolve(ref, segs, r.opts["eig"])
        λ isa AbstractVector{<:Real} || error("line $(r.line): eig=$(r.opts["eig"]) is not a vector at $(join(segs, "/"))")
        return subspace_measure(x, y, λ, parse(Float64, r.opts["gap"]), r.opts["norm"])
    end
end

function leaf!(t::Tally, segs, x, y, rtol, rules, ref, errs)
    t.checked += 1
    path = join(segs, "/")
    r = rule_for(rules, ref, segs, errs)
    isequal(x, y) && return
    t.mismatched += 1
    if _num(x) && _num(y) && size(x) == size(y)
        idx = [i for i in eachindex(x, y) if !isequal(x[i], y[i])]   # differing entries only
        d = maximum(i -> _absdiff(Float64(x[i]), Float64(y[i])), idx)
        ra, re = rel_measure(x, y, idx)
        tag = ""
        if rtol !== nothing
            m, how = judge(r, x, y, ref, segs, rtol)
            ok = m <= rtol
            name = rulename(r)
            ok ? (t.within[name] = get(t.within, name, 0) + 1) : (t.beyond += 1)
            tag = "  rule $name$(isempty(how) ? "" : " [$how]") = $m  $(ok ? "within" : "BEYOND") rtol"
        end
        println("MISMATCH $path  size $(size(x))  entries $(length(idx))  max|Δ| = $d  " *
                "max|Δ|/max|x| = $ra  max|Δᵢ|/|xᵢ| = $re$tag")
    else
        t.beyond += 1
        if _num(x) && _num(y)
            println("MISMATCH $path  size $(size(x)) vs $(size(y))")
        else
            println("MISMATCH $path  $(repr(x; context = :limit => true)) vs $(repr(y; context = :limit => true))")
        end
    end
end

function walk!(t::Tally, segs, x, y, rtol, rules, ref, errs)
    if x isa AbstractDict && y isa AbstractDict
        for k in sort!(collect(union(keys(x), keys(y))))
            s = [segs; string(k)]
            if !haskey(y, k)
                t.missing += 1; println("MISSING in new: $(join(s, "/"))")
            elseif !haskey(x, k)
                t.missing += 1; println("MISSING in ref: $(join(s, "/"))")
            else
                walk!(t, s, x[k], y[k], rtol, rules, ref, errs)
            end
        end
    elseif x isa AbstractDict || y isa AbstractDict
        t.checked += 1; t.mismatched += 1; t.beyond += 1
        println("MISMATCH $(join(segs, "/"))  structure: $(typeof(x)) vs $(typeof(y))")
    else
        leaf!(t, segs, x, y, rtol, rules, ref, errs)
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
    rules, errs = parse_tolerances(joinpath(@__DIR__, "TOLERANCES"))
    t = Tally(0, 0, 0, 0, Dict{String, Int}())
    walk!(t, String[], a, b, rtol, rules, a, errs)
    for r in rules
        r.hits[] == 0 && push!(errs, "line $(r.line): pattern $(join(r.pattern, "/")) matches no leaf (stale rule)")
    end
    foreach(e -> println("TOLERANCES ERROR $e"), errs)
    msg = "checked $(t.checked) leaves: $(t.mismatched) mismatches, $(t.missing) missing keys"
    if rtol === nothing
        println(msg, " (bitwise: any mismatch fails)")
        ok = t.mismatched == 0
    else
        w = join(("$v by $k" for (k, v) in sort!(collect(t.within))), ", ")
        println(msg, "; rtol = $rtol: $(t.mismatched - t.beyond) within their rule",
                isempty(w) ? "" : " ($w)", ", $(t.beyond) BEYOND")
        ok = t.beyond == 0
    end
    pass = ok && t.missing == 0 && !low && isempty(errs)
    println("VERDICT ", pass ? (t.mismatched == 0 ? "PASS (identical)" : "PASS (every mismatch within its rule)") : "FAIL")
    return pass ? 0 : 1
end

exit(main(ARGS))
