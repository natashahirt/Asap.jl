"""
Dual numbers for Asap's implicit-differentiation sensitivities
(`src/Model/analysis/sensitivity.jl`). The element kernels are generic in the number
type; this extension supplies the one-partial dual number they are evaluated with.
The tag is private to Asap, so these duals never mix with a caller's ForwardDiff duals.
"""
module AsapForwardDiffExt

using Asap
using ForwardDiff

struct AsapTangentTag end

const _TangentDual = ForwardDiff.Dual{AsapTangentTag, Float64, 1}

Asap._tangent_number(x::Float64, dx::Float64) = _TangentDual(x, ForwardDiff.Partials((dx,)))
Asap._tangent_value(y::_TangentDual) = ForwardDiff.value(y)
Asap._tangent_part(y::_TangentDual) = ForwardDiff.partials(y, 1)
Asap._nonzero_part(y::_TangentDual) = ForwardDiff.partials(y, 1) != 0

# The 256-bit tangent number of proposal 0107 §5.2 (near-rigid clusters).
const _TangentDualBig = ForwardDiff.Dual{AsapTangentTag, BigFloat, 1}

Asap._tangent_number(x::BigFloat, dx::BigFloat) = _TangentDualBig(x, ForwardDiff.Partials((dx,)))
Asap._tangent_value(y::_TangentDualBig) = ForwardDiff.value(y)
Asap._tangent_part(y::_TangentDualBig) = ForwardDiff.partials(y, 1)

# The dual number of `strip_split_tangent` (A-9 G5c): every comparison is on the value, so
# the split's decisions (sorting, merging, branches, the profile bisection) are those of
# the Float64 run. ForwardDiff's own comparisons break ties in value by the partials
# (`==` and `isequal` also compare them), which would add nodes and change branches.
struct AsapSplitTag end

const _SplitDual = ForwardDiff.Dual{AsapSplitTag, Float64, 1}

Asap._split_number(x::Float64, dx::Float64) = _SplitDual(x, ForwardDiff.Partials((dx,)))
Asap._tangent_value(y::_SplitDual) = ForwardDiff.value(y)
Asap._tangent_part(y::_SplitDual) = ForwardDiff.partials(y, 1)

for f in (:<, :<=, :isless, :(==), :isequal)
    @eval Base.$f(x::_SplitDual, y::_SplitDual) = $f(ForwardDiff.value(x), ForwardDiff.value(y))
    for R in ForwardDiff.AMBIGUOUS_TYPES
        @eval Base.$f(x::_SplitDual, y::$R) = $f(ForwardDiff.value(x), y)
        @eval Base.$f(x::$R, y::_SplitDual) = $f(x, ForwardDiff.value(y))
    end
end

end
