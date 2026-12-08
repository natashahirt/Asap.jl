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

end
