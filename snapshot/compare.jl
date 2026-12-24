# Compare two snapshots from snapshot.jl bit for bit, then judge each mismatch by its rule.
#
#   julia snapshot/compare.jl ref.jls new.jls [--rtol=1e-12] [--base=<full sha of ref>]
#
# Leaves are compared with `isequal`, which distinguishes +0.0 from -0.0 and treats
# NaN as equal to NaN. Every mismatch is printed with its path, size, the number of
# differing entries, and over those entries only: max|Δ|, max|Δ|/max|ref| (relative
# to the array's largest finite |entry|) and max_i |Δᵢ|/|refᵢ| (per entry; Inf where
# refᵢ = 0 and Δᵢ ≠ 0, or where one side is NaN/Inf). Keys present on one side only
# are printed as MISSING.
#
# Listed additions only (user, 21 Dec 2026): with `--base=<sha>` (run.sh passes the base's
# full sha), `ADDED_<prefix>` next to this script, `<prefix>` a leading part (≥ 7 hex) of that
# sha, lists one key path per line (`block/key[/…]`, `#` comments) that the head adds. A listed
# key may be missing in ref, and only a listed one; its leaves leave the ref side's block
# count (LEAF_COUNTS less them) and floor (MIN_LEAVES less them); the head is held to
# LEAF_COUNTS and MIN_LEAVES as they stand. A listed key the head does not produce, or that
# ref already has (not an addition), is an error, so the list can neither go stale nor hide
# a typo. Comparison over the common leaves is unchanged.
#
# Without --rtol the gate is bitwise: any mismatch fails. With --rtol, each mismatch
# is judged by the rule `TOLERANCES` (next to this script) assigns to its path and is
# printed with that rule, its measure and "within" or "BEYOND":
#
#   rel        (default, every path no pattern matches) max|Δ|/max|x| ≤ rtol AND, for
#              every entry, |Δᵢ| ≤ rtol·|xᵢ| or |Δᵢ| ≤ 16·eps·max|x| (the floor);
#   scale=…    max_i |Δᵢ| / sᵢ ≤ rtol, sᵢ the size of the terms that cancel in entry i,
#              taken from the reference snapshot (end forces: also max|Δ|/max|x| ≤ rtol);
#   normwise   max|Δ| / max|x| ≤ rtol (no per-entry measure);
#   eigval     eigenvalues against the solver's backward error: |Δsᵢ| ≤ rtol·S, s the
#              eigenvalue in the solver's own units, S = max|spectrum| of the full
#              problem (recorded `spectrum`); ω, f, T and buckling factors through
#              the first-order derivative of their map from s (see `eigval_measure`);
#              and, except `spectrum`, |Δqᵢ|/|qᵢ| ≤ 1e-9 per entry (`EIG_CAP`);
#   subspace   modes grouped into clusters by relative eigenvalue gap; each lone mode
#              and each cluster is judged by sin of the largest principal angle against
#              rtol·S/gap, gap the absolute distance (solver units) to the nearest other
#              eigenvalue of the full spectrum outside it, and by its normalisation
#              against rtol with no gap factor (mass: new-side max|YᵀMY − I|; max: the
#              columns' max|φ|) (see `subspace_measure`); and every new mode shape must satisfy its
#              own side's eigenproblem: r = ‖Kφ − λBφ‖₂ / (‖K‖₂‖φ‖₂) ≤ rtol
#              (see `residuals`).
#
# Exit status: 0 when identical, or (with --rtol) when every mismatch is within its
# rule; 1 on a mismatch beyond its rule (or any mismatch without --rtol), a missing
# key, a leaf count below MIN_LEAVES, a block count that differs from LEAF_COUNTS, or
# a TOLERANCES error (bad line, a pattern that matches nothing, a pattern that matches
# a leaf its rule may not govern, a leaf matched by two patterns).
using Serialization, SparseArrays, LinearAlgebra

function parse_args(args)
    files = String[]; rtol = nothing; base = nothing
    for a in args
        if startswith(a, "--rtol=")
            rtol = parse(Float64, a[8:end])
        elseif startswith(a, "--base=")
            base = a[8:end]
        else
            push!(files, a)
        end
    end
    length(files) == 2 || error("usage: julia compare.jl ref.jls new.jls [--rtol=1e-12] [--base=<sha>]")
    return files[1], files[2], rtol, base
end

# =============================================================================
# ADDED_<base>: the keys the head adds (listed additions only)
# =============================================================================

"""The key paths of the `ADDED_<prefix>` file in `dir` whose prefix (≥ 7 hex) begins the
full sha `base`; none without `base` or a matching file. Two matching files are an error."""
function load_added(dir::String, base::Union{Nothing, String})
    base === nothing && return Vector{String}[]
    hits = filter(f -> (m = match(r"^ADDED_([0-9a-f]{7,40})$", f); m !== nothing && startswith(base, m[1])),
                  readdir(dir))
    length(hits) <= 1 || error("more than one ADDED file matches base $base: $(join(hits, ", "))")
    isempty(hits) && return Vector{String}[]
    paths = Vector{String}[]
    for ln in eachline(joinpath(dir, only(hits)))
        ln = strip(ln); (isempty(ln) || startswith(ln, "#")) && continue
        push!(paths, String.(split(ln, "/"; keepempty = false)))
    end
    return paths
end

"""The value at key path `p` of a nested Dict snapshot, or `nothing` when absent."""
function at_path(x, p::Vector{String})
    for k in p
        (x isa AbstractDict && haskey(x, k)) || return nothing
        x = x[k]
    end
    return x
end

"""Check the listed additions against ref `a` and head `b`: errors for a key the head lacks
or ref has; the leaves each block of ref is short by (the listed keys' leaves in the head)."""
function check_added(a, b, added::Vector{Vector{String}})
    errs = String[]; less = Dict{String, Int}()
    for p in added
        path = join(p, "/")
        if at_path(b, p) === nothing
            push!(errs, "ADDED $path: the head has no such key (stale or mistyped entry)")
        elseif at_path(a, p) !== nothing
            push!(errs, "ADDED $path: ref has it, so it is not an addition")
        else
            less[p[1]] = get(less, p[1], 0) + nleaves(at_path(b, p))
        end
    end
    return errs, less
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
    :endterms => (("forces",), ("forces", "axial_force", "K", "R", "LCS", "u_e")),
    :normwise => (("P", "Vy", "Vz", "My", "Mz", "T"), ("x", "resolution")),
    :subspace => (("mode_shapes", "consistent"), ()),
    :eigval   => (("omegas", "frequencies_api", "load_factors",
                   "critical_load_factor", "spectrum"), ()),
)

# eigval `as=`: the recorded quantity q as a function of the solver eigenvalue s, and
# |dq/ds| at the reference value q (modal s = λ = ω², buckling s = μ = 1/λ_buckling).
const EIG_AS = Dict(
    "lambda"     => q -> 1.0,                         # s itself (modal spectrum)
    "mu"         => q -> 1.0,                         # s itself (buckling spectrum)
    "omega"      => q -> 1 / (2q),                    # ω = √λ
    "freq"       => q -> 1 / (8π^2 * q),              # f = √λ / 2π
    "loadfactor" => q -> q^2,                         # λ_b = 1/μ: |dλ_b/dμ| = λ_b²
)
# subspace `as=`: recorded eigenvalue → solver units
const TO_SOLVER = Dict("omega" => q -> q^2, "loadfactor" => q -> 1 / q)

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
               r == "scale=terms(K,u_e,Q)"    ? :endterms :
               r == "normwise"                ? :normwise :
               r == "eigval"                  ? :eigval :
               r == "subspace"                ? :subspace : nothing
        if kind === nothing
            push!(errs, "line $i: unknown rule $r (scale=drift(δ,c), scale=maxabs(forces), scale=terms(K,u_e,Q), normwise, eigval, subspace)")
            continue
        end
        names = String.(split(last(pat), '|'))
        bad = filter(n -> n ∉ GUARD[kind][1], names)
        if !isempty(bad)
            push!(errs, "line $i: rule $r may not govern a leaf named $(join(bad, ", ")) (allowed: $(join(GUARD[kind][1], ", ")))")
            continue
        end
        if kind == :subspace
            for k in ("eig", "spectrum", "system", "gap", "norm")
                haskey(opts, k) || push!(errs, "line $i: subspace needs $k=…")
            end
            get(opts, "norm", "mass") in ("mass", "max") || push!(errs, "line $i: norm must be mass or max")
            haskey(opts, "gap") && tryparse(Float64, opts["gap"]) === nothing && push!(errs, "line $i: bad gap")
            haskey(opts, "gap") && (g = tryparse(Float64, opts["gap"]); g !== nothing && !(0 < g < 1)) &&
                push!(errs, "line $i: gap must be in (0, 1)")
            setdiff(keys(opts), ("eig", "as", "spectrum", "system", "gap", "norm")) |> s -> isempty(s) || push!(errs, "line $i: unknown options $s")
        elseif kind == :eigval
            haskey(opts, "spectrum") || push!(errs, "line $i: eigval needs spectrum=…")
            setdiff(keys(opts), ("as", "spectrum")) |> s -> isempty(s) || push!(errs, "line $i: unknown options $s")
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
function respath(segs, spec)
    startswith(spec, "/") && return String.(split(spec[2:end], '/'))
    path = copy(segs[1:end-1])
    for s in split(spec, '/')
        s == ".." ? (isempty(path) || pop!(path)) : s == "." ? nothing : push!(path, String(s))
    end
    return path
end
resolve(root, segs, spec) = getpath(root, respath(segs, spec))
function getpath(root, path)
    x = root
    for s in path
        (x isa AbstractDict && haskey(x, s)) || return nothing
        x = x[s]
    end
    return x
end

parent_of(root, segs) = resolve(root, segs, ".")   # the leaf's parent record

# The eigen options are checked against the snapshot, not trusted:
# - `as` is derived from the leaf name (eigval) or the eig= leaf name (subspace); an
#   explicit `as=` must agree. `spectrum` is lambda (modal) or mu (buckling), decided by
#   whether its record holds omegas or load_factors.
# - spectrum=, eig= and system= must land in a system record (one holding K_ff, B_ff and
#   free_dofs, written by `_rec_system!`): spectrum= on its leaf `spectrum`, eig= on its
#   `omegas` or `load_factors`, system= on the record itself. The record's kind (modal:
#   omegas; buckling: load_factors) must match `as`.
# - A leaf that itself lives in a system record must use that record (no redirect); for
#   subspace, eig=, spectrum= and system= must all name one record, and norm= is mass for
#   modal and max for buckling shapes.
const SYSKEYS = ("K_ff", "B_ff", "free_dofs")
const AS_OF_NAME = Dict("omegas" => "omega", "frequencies_api" => "freq", "load_factors" => "loadfactor",
                        "critical_load_factor" => "loadfactor")
issystem(x) = x isa AbstractDict && all(k -> haskey(x, k), SYSKEYS)
# The leaves that live outside a system record and so name one: each must equal, on the
# reference, the leading entries (columns) of the named record's own result, through
# BOUND_AS (`natural_frequencies` is ω/2π of the record's `omegas`: 0067 D-3).
const BOUND = Dict("frequencies_api" => "omegas", "critical_load_factor" => "load_factors",
                   "consistent" => "mode_shapes")
const BOUND_AS = Dict("frequencies_api" => w -> w ./ (2π))
bound_to(v::AbstractVector, w::AbstractVector) = length(v) <= length(w) && isequal(v, w[1:length(v)])
bound_to(v::AbstractMatrix, w::AbstractMatrix) = size(v, 1) == size(w, 1) && size(v, 2) <= size(w, 2) &&
                                                 isequal(v, w[:, 1:size(v, 2)])
bound_to(v, w) = false
modal_as(as) = as in ("omega", "freq", "lambda")
_isvec(x) = x isa AbstractVector{<:Real}

"""The `as` a leaf named `name` (parent record `par`) must use, or nothing."""
function derive_as(name, par)
    name == "spectrum" || return get(AS_OF_NAME, name, nothing)
    return haskey(par, "omegas") ? "lambda" : haskey(par, "load_factors") ? "mu" : nothing
end

"""Check an eigval/subspace rule's options at the leaf `segs` of `root`. Returns the
derived `as`, or nothing after pushing every reason to `errs`."""
function eig_options(r, root, segs, errs)
    L = "line $(r.line) at $(join(segs, "/"))"
    par = parent_of(root, segs)
    nerr = length(errs)
    own = issystem(par) ? segs[1:end-1] : nothing          # the leaf's own system record
    sp = respath(segs, r.opts["spectrum"])
    (last(sp) == "spectrum" && issystem(getpath(root, sp[1:end-1])) && _isvec(getpath(root, sp))) ||
        push!(errs, "$L: spectrum=$(r.opts["spectrum"]) is not the `spectrum` leaf of a record holding $(join(SYSKEYS, ", "))")
    own !== nothing && sp[1:end-1] != own &&
        push!(errs, "$L: spectrum=$(r.opts["spectrum"]) leaves the leaf's own record $(join(own, "/"))")
    if own === nothing      # outside a system record: must be bound to the record it names
        rec = getpath(root, sp[1:end-1]); name = last(segs); leaf = par isa AbstractDict ? get(par, name, nothing) : nothing
        if !haskey(BOUND, name)
            push!(errs, "$L: a $name leaf outside a system record may not point to another record (only $(join(sort!(collect(keys(BOUND))), ", ")))")
        elseif !(rec isa AbstractDict && haskey(rec, BOUND[name]) && bound_to(leaf, get(BOUND_AS, name, identity)(rec[BOUND[name]])))
            push!(errs, "$L: its values are not the leading entries of $(join(sp[1:end-1], "/"))/$(BOUND[name])$(haskey(BOUND_AS, name) ? " / 2π" : "") (reference): not the record that produced it")
        end
    end
    if r.kind == :eigval
        as = derive_as(last(segs), par)
    else
        ep = respath(segs, r.opts["eig"]); yp = respath(segs, r.opts["system"])
        (last(ep) in ("omegas", "load_factors") && issystem(getpath(root, ep[1:end-1])) && _isvec(getpath(root, ep))) ||
            push!(errs, "$L: eig=$(r.opts["eig"]) is not the omegas or load_factors leaf of a record holding $(join(SYSKEYS, ", "))")
        issystem(getpath(root, yp)) ||
            push!(errs, "$L: system=$(r.opts["system"]) is not a record holding $(join(SYSKEYS, ", "))")
        ep[1:end-1] == yp == sp[1:end-1] ||
            push!(errs, "$L: eig=, spectrum= and system= must name one record (got $(join(ep[1:end-1], "/")), $(join(sp[1:end-1], "/")), $(join(yp, "/")))")
        own !== nothing && yp != own &&
            push!(errs, "$L: system=$(r.opts["system"]) leaves the leaf's own record $(join(own, "/"))")
        as = last(ep) in ("omegas", "load_factors") ? AS_OF_NAME[last(ep)] : nothing
        as !== nothing && r.opts["norm"] != (as == "omega" ? "mass" : "max") &&
            push!(errs, "$L: norm=$(r.opts["norm"]), but $(as == "omega" ? "modal shapes are mass-normalised (norm=mass)" : "buckling shapes are unit-max (norm=max)")")
    end
    if as === nothing
        push!(errs, "$L: cannot derive as= from the leaf name")
    else
        haskey(r.opts, "as") && r.opts["as"] != as &&
            push!(errs, "$L: as=$(r.opts["as"]) disagrees with the leaf name (must be as=$as)")
        rec = getpath(root, sp[1:end-1])
        rec isa AbstractDict && !haskey(rec, modal_as(as) ? "omegas" : "load_factors") &&
            push!(errs, "$L: spectrum=$(r.opts["spectrum"]) is not a $(modal_as(as) ? "modal" : "buckling") record, but as=$as")
    end
    return length(errs) == nerr ? as : nothing
end

# =============================================================================
# Measures
# =============================================================================

_num(x) = x isa AbstractArray && eltype(x) <: Real && !(eltype(x) <: Bool)
_absdiff(a, b) = isfinite(a) && isfinite(b) ? abs(a - b) : (isequal(a, b) ? 0.0 : Inf)
_maxfin(x) = (f = [abs(Float64(v)) for v in x if isfinite(v)]; isempty(f) ? 0.0 : maximum(f))
_ratio(d, s) = d == 0 ? 0.0 : (s > 0 ? d / s : Inf)

"""`rel` over the entries `idx` of x and y: (max|Δ|/max|x| over all of x, max|Δᵢ|/|xᵢ|,
floored per-entry measure). The floored measure is max_i |Δᵢ| / max(|xᵢ|, 16·eps·max|x|/rtol):
≤ rtol exactly when |Δᵢ| ≤ rtol·|xᵢ| or |Δᵢ| ≤ 16·eps·max|x| (max|x| of the reference
array), i.e. an entry at round-off level of its array is held to 16 ulps of the array."""
function rel_measure(x, y, idx = eachindex(x); rtol = 1e-12)
    d = 0.0; rent = 0.0; rfl = 0.0
    sx = _maxfin(x)
    fl = 16 * eps(Float64) * sx / rtol
    for i in idx
        a = Float64(x[i]); b = Float64(y[i])
        Δ = _absdiff(a, b)
        d = max(d, Δ)
        rent = max(rent, Δ == 0 ? 0.0 : (a == 0 ? Inf : Δ / abs(a)))
        rfl = max(rfl, _ratio(Δ, max(abs(a), fl)))
    end
    return _ratio(d, sx), rent, rfl
end

"""eigval: entry i of the recorded quantity q against rtol·S·|dq/ds|ᵢ, S = max|spectrum|
of the reference (the solver's λ_max), |dq/ds| at the reference qᵢ (`EIG_AS`). First
order in Δs, which at rtol·S is exact to O(rtol²)."""
function eigval_measure(x, y, S, as)
    dq = EIG_AS[as]
    m = 0.0
    for i in eachindex(x)
        m = max(m, _ratio(_absdiff(Float64(x[i]), Float64(y[i])), S * dq(Float64(x[i]))))
    end
    return m
end

"""eigval cap (user rule): every entry of a recorded eigen result (omegas,
frequencies_api, load_factors, critical_load_factor) must also satisfy
|Δqᵢ|/|qᵢ| ≤ EIG_CAP in its recorded units. EIG_CAP = 1e-9 is ENGINEERING JUDGMENT:
about 100× the largest 1-ulp eigenvalue change measured (1.2e-11). A change above it, a
reordering included, must be investigated and named, never waved through. `spectrum`
is not capped: it is the solver's full problem, recorded to set S, and includes
buckling entries at round-off level near zero (as small as 7.5e-19) that a 1-ulp change
moves by several times their size; the modes used are capped through their recorded
results. Returns max|Δqᵢ|/|qᵢ| (Inf where qᵢ = 0 and Δqᵢ ≠ 0)."""
const EIG_CAP = 1e-9
function eigval_cap(x, y)
    m = 0.0
    for i in eachindex(x)
        Δ = _absdiff(Float64(x[i]), Float64(y[i]))
        m = max(m, Δ == 0 ? 0.0 : (x[i] == 0 ? Inf : Δ / abs(Float64(x[i]))))
    end
    return m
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

"""scale=terms(K,u_e,Q): forces = R·(K·u_e + Q) (`post_process_elements!`), so
entry i is the sum of the terms R_ij·K_jk·u_k and R_ij·Q_j. It is measured
against their size sᵢ = Σ_j |R_ij|·(Σ_k |K_jk|·|u_k| + |Q_j|), from the reference. K·u_e
is itself a cancelling sum (end forces of an unloaded direction are ~0 while each
K_jk·u_k is not), so its terms are counted one by one, not as |(K u_e)_j|."""
function endterms_scale(par)
    R = par["R"]; K = par["K"]; u = par["u_e"]
    Q = haskey(par, "Q") ? par["Q"] : zeros(size(K, 1))
    return abs.(R) * (abs.(K) * abs.(u) .+ abs.(Q))
end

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

"""Match each solver-unit eigenvalue in `v` to the nearest unused entry of `spec`;
return the matched indices."""
function match_spectrum(v, spec)
    used = Int[]
    for x in v
        k = argmin([j in used ? Inf : abs(spec[j] - x) for j in eachindex(spec)])
        push!(used, k)
    end
    return used
end

"""subspace: clusters by relative gap `gap` of the reference eigenvalues `λ` (recorded
units). For each lone mode or cluster J of the columns of x and y:
- B = S / g: S = max|spectrum| (reference, solver units), g = min |sᵢ − sⱼ| over i ∈ J and
  every spectrum entry j not matched to J (absolute gap, solver units). The allowed
  angle is rtol·B (the eigenvector backward-error bound eps-scaled to rtol).
- (a) sin of the largest principal angle between span(x_J) and span(y_J), Euclidean
  inner product (the span does not depend on it): ‖Qy − Qx Qxᵀ Qy‖₂ with Qx, Qy from QR.
- (b) normalisation, which does not depend on the gap and so gets no S/gap factor.
  `norm=mass` (φᵀMφ = 1): the new shapes on the free DOFs, Y_f = y[free_dofs, J], must
  be M-orthonormal in the new side's own mass matrix `B_ff` (`sys`, the recorded
  system): max|Y_fᵀ B_ff Y_f − I| (|φᵀMφ − 1| for a lone mode). `norm=max` (each column
  scaled to max|φ| = 1): each column's max|entry| must match the reference's, relative.
The measure is max((a)/B, (b)); ≤ rtol passes. Returns (measure, description)."""
function subspace_measure(x, y, λ, spec, as, gap, norm, sys)
    size(x) == size(y) || return Inf, "size $(size(x)) vs $(size(y))"
    k = size(x, 2)
    length(λ) >= k || error("subspace: $(length(λ)) eigenvalues for $k modes")
    S = maximum(abs, spec)
    sv = TO_SOLVER[as].(Float64.(λ[1:k]))
    worst = 0.0; parts = String[]
    for J in clusters(view(λ, 1:k), gap)
        isequal(x[:, J], y[:, J]) && continue
        X = x[:, J]; Y = y[:, J]
        lbl = length(J) == 1 ? "mode $(J[1])" : "modes $(first(J))-$(last(J)) cluster"
        if !(all(isfinite, X) && all(isfinite, Y))
            m = Inf; push!(parts, "$lbl non-finite")
        else
            mine = match_spectrum(sv[J], spec)
            g = minimum(abs(sv[i] - spec[j]) for i in J, j in eachindex(spec) if j ∉ mine)
            B = S / g
            sθ = sin_largest_angle(X, Y)
            if norm == "mass"
                Yf = Y[sys["free_dofs"], :]
                nm = maximum(abs, Yf' * (sys["B_ff"] * Yf) - I)
                push!(parts, "$lbl: sinθ = $sθ (S/gap = $B), max|YᵀMY − I| (new side) = $nm")
            else
                nm = maximum(abs(_maxfin(view(Y, :, j)) - _maxfin(view(X, :, j))) / _maxfin(view(X, :, j)) for j in axes(X, 2))
                push!(parts, "$lbl: sinθ = $sθ (S/gap = $B), max rel Δ(max|φⱼ|) = $nm")
            end
            m = isfinite(B) ? max(sθ / B, nm) : Inf
        end
        worst = max(worst, m)
    end
    return worst, join(parts, "; ")
end

"""Residual of each column of the new mode shapes `y` in the new side's own problem
(`system` = the record holding `K_ff`, `B_ff`, `free_dofs`, as solved): modal
(`as=omega`, λ = ω²) Kφ = λMφ; buckling (`as=loadfactor`) (K + λ_b·Kg)φ = 0, i.e.
B = −Kg in Kφ = λBφ. r = ‖Kφ − λBφ‖₂ / (‖K‖₂·‖φ‖₂) on the free DOFs, ‖K‖₂ exact
(`opnorm`, a dense SVD of at most a few hundred rows)."""
function residuals(y, λ, sys, as)
    K = sys["K_ff"]; B = sys["B_ff"]; f = sys["free_dofs"]
    nK = opnorm(K)
    return map(axes(y, 2)) do j
        φ = y[f, j]
        Bφ = B * φ
        res = as == "omega" ? K * φ - λ[j]^2 * Bφ : K * φ + λ[j] * Bφ
        all(isfinite, φ) ? norm(res) / (nK * norm(φ)) : Inf
    end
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
                    r.kind == :endterms ? "scale=terms(K,u_e,Q)" :
                    r.kind == :normwise ? "normwise" : r.kind == :eigval ? "eigval" : "subspace"

"""Find the rule for a leaf, checking every guard; errors go to `errs`."""
function rule_for(rules, root, segs, errs)
    hit = nothing; as = nothing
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
        if r.kind in (:eigval, :subspace)
            a = eig_options(r, root, segs, errs)
            a === nothing && continue
            as = a
        end
        hit = r
    end
    return hit, as
end

function judge(r, as, x, y, ref, new, segs, rtol)
    size(x) == size(y) || return Inf, "size $(size(x)) vs $(size(y))"
    if r === nothing
        ra, re, rf = rel_measure(x, y; rtol)
        return max(ra, rf), "max|Δ|/max|x| = $ra, floored per entry = $rf"
    end
    par = parent_of(ref, segs)
    if r.kind == :drift
        s = drift_scale(par)
        return scale_measure(x, y, s), "max|Δᵢ|/max(|δ|, Σ|c|) with scale $(s)"
    elseif r.kind == :endforce
        s = endforce_scale(par)
        return scale_measure(x, y, s), "max|Δ|/max|forces| with scale $(s[1])"
    elseif r.kind == :endterms
        s = endterms_scale(par)
        ma = _ratio(maximum(i -> _absdiff(Float64(x[i]), Float64(y[i])), eachindex(x)), _maxfin(x))
        mt = scale_measure(x, y, s)
        return max(ma, mt), "max|Δ|/max|x| = $ma, max|Δᵢ|/(|R|(|K||u_e| + |Q|))ᵢ = $mt"
    elseif r.kind == :normwise
        m = _ratio(maximum(i -> _absdiff(Float64(x[i]), Float64(y[i])), eachindex(x)), _maxfin(x))
        return m, "max|Δ|/max|x|"
    elseif r.kind == :eigval
        spec = resolve(ref, segs, r.opts["spectrum"])
        spec isa AbstractVector{<:Real} || error("line $(r.line): spectrum=$(r.opts["spectrum"]) is not a vector at $(join(segs, "/"))")
        S = maximum(abs, spec)
        bw = eigval_measure(x, y, S, as)
        if last(segs) == "spectrum"     # no cap: see EIG_CAP
            return bw, "backward error max|Δsᵢ|/S = $bw (S = max|spectrum| = $S, ≤ rtol); no cap on spectrum"
        end
        rc = eigval_cap(x, y)
        m = max(bw, rc * rtol / EIG_CAP)       # ≤ rtol iff bw ≤ rtol and rc ≤ EIG_CAP
        gov = bw >= rc * rtol / EIG_CAP ? "backward error" : "cap"
        return m, "backward error max|Δqᵢ|/(S·|dq/ds|ᵢ) = $bw (S = max|spectrum| = $S, ≤ rtol); " *
                  "cap max|Δqᵢ|/|qᵢ| = $rc (≤ $EIG_CAP); governed by $gov"
    else
        λ = resolve(ref, segs, r.opts["eig"])
        λ isa AbstractVector{<:Real} || error("line $(r.line): eig=$(r.opts["eig"]) is not a vector at $(join(segs, "/"))")
        spec = resolve(ref, segs, r.opts["spectrum"])
        spec isa AbstractVector{<:Real} || error("line $(r.line): spectrum=$(r.opts["spectrum"]) is not a vector at $(join(segs, "/"))")
        λn = resolve(new, segs, r.opts["eig"]); sys = resolve(new, segs, r.opts["system"])
        (issystem(sys) && _isvec(λn)) ||
            error("line $(r.line): system=$(r.opts["system"]) or eig= missing in the new snapshot at $(join(segs, "/"))")
        m, how = subspace_measure(x, y, λ, spec, as, parse(Float64, r.opts["gap"]), r.opts["norm"], sys)
        res = residuals(y, λn, sys, as)
        rs = join((string(round(q; sigdigits = 2)) for q in res), " ")
        return max(m, maximum(res)), "$how; residual r (new side) = [$rs]"
    end
end

function leaf!(t::Tally, segs, x, y, rtol, rules, ref, new, errs)
    t.checked += 1
    path = join(segs, "/")
    r, as = rule_for(rules, ref, segs, errs)
    isequal(x, y) && return
    t.mismatched += 1
    if _num(x) && _num(y) && size(x) == size(y)
        idx = [i for i in eachindex(x, y) if !isequal(x[i], y[i])]   # differing entries only
        d = maximum(i -> _absdiff(Float64(x[i]), Float64(y[i])), idx)
        ra, re, _ = rel_measure(x, y, idx)
        tag = ""
        if rtol !== nothing
            m, how = judge(r, as, x, y, ref, new, segs, rtol)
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

function walk!(t::Tally, segs, x, y, rtol, rules, ref, new, errs, added = Set{String}())
    if x isa AbstractDict && y isa AbstractDict
        for k in sort!(collect(union(keys(x), keys(y))))
            s = [segs; string(k)]
            if !haskey(y, k)
                t.missing += 1; println("MISSING in new: $(join(s, "/"))")
            elseif !haskey(x, k)
                path = join(s, "/")
                if path in added
                    println("ADDED in new (listed): $path, $(nleaves(y[k])) leaves")
                else
                    t.missing += 1; println("MISSING in ref: $path")
                end
            else
                walk!(t, s, x[k], y[k], rtol, rules, ref, new, errs, added)
            end
        end
    elseif x isa AbstractDict || y isa AbstractDict
        t.checked += 1; t.mismatched += 1; t.beyond += 1
        println("MISMATCH $(join(segs, "/"))  structure: $(typeof(x)) vs $(typeof(y))")
    else
        leaf!(t, segs, x, y, rtol, rules, ref, new, errs)
    end
end

nleaves(x) = x isa AbstractDict ? sum(nleaves, values(x); init = 0) : 1

function main(args)
    fa, fb, rtol, base = parse_args(args)
    a = deserialize(fa); b = deserialize(fb)
    floor = parse(Int, strip(read(joinpath(@__DIR__, "MIN_LEAVES"), String)))
    expected = Dict{String, Int}()
    for ln in eachline(joinpath(@__DIR__, "LEAF_COUNTS"))
        ln = strip(ln); (isempty(ln) || startswith(ln, "#")) && continue
        k, v = split(ln); expected[k] = parse(Int, v)
    end
    rules, errs = parse_tolerances(joinpath(@__DIR__, "TOLERANCES"))
    return judge(a, b, rtol, load_added(@__DIR__, base), expected, floor, rules, errs)
end

"""The verdict on ref `a` and head `b` (printed; 0 pass, 1 fail): `added` the listed
additions, `expected` LEAF_COUNTS, `floor` MIN_LEAVES, `rules` and `errs` from TOLERANCES."""
function judge(a, b, rtol, added::Vector{Vector{String}}, expected::Dict{String, Int}, floor::Int,
               rules, errs::Vector{String})
    aerrs, less = check_added(a, b, added)
    foreach(e -> println("ERROR $e"), aerrs)
    nless = sum(values(less); init = 0)
    na, nb = nleaves(a), nleaves(b)
    println("leaves: ref $na, new $nb (floor $floor from MIN_LEAVES" *
            (nless == 0 ? ")" : "; ref $(floor - nless), less $nless listed in ADDED)"))
    low = na < floor - nless || nb < floor
    low && println("TOO FEW LEAVES: a snapshot is below the floor in MIN_LEAVES")
    # exact per-block counts (ref: less the listed additions)
    for (side, snap) in (("ref", a), ("new", b)), k in sort!(collect(union(keys(expected), keys(snap))))
        n = haskey(snap, k) ? nleaves(snap[k]) : 0
        e = get(expected, k, 0) - (side == "ref" ? get(less, k, 0) : 0)
        if n != e
            low = true
            println("BLOCK COUNT $side/$k: $n leaves, LEAF_COUNTS expects $e" *
                    (side == "ref" && haskey(less, k) ? " (less $(less[k]) listed in ADDED)" : ""))
        end
    end
    t = Tally(0, 0, 0, 0, Dict{String, Int}())
    walk!(t, String[], a, b, rtol, rules, a, b, errs, Set(join(p, "/") for p in added))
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
    pass = ok && t.missing == 0 && !low && isempty(errs) && isempty(aerrs)
    println("VERDICT ", pass ? (t.mismatched == 0 ? "PASS (identical)" : "PASS (every mismatch within its rule)") : "FAIL")
    return pass ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__; exit(main(ARGS)); end   # not when included (test_compare.jl)
