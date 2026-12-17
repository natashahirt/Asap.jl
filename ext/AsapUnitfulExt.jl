"""
Unitful boundary for Asap's constructors. Asap's structs hold plain `Float64` values
in SI units (m, m², m⁴, Pa, kg/m³, N, N·m, N/m). These methods accept `Unitful`
quantities and convert each one to SI once, with `ustrip(u"…", x)` of the dimension the
field expects; a quantity of another dimension throws a `DimensionError`. Only
positional arguments dispatch here. Keyword-only inputs (`Section`, `Spring`, `id`) and
`ParameterSeed` components take plain SI numbers only: a caller holding quantities
converts each one with a named unit at the call site. (`Element`'s `eccentricity`
keyword is read through `_si_number` in the core and refuses a quantity.)

A-7 (docs/plan_phase0_finish.md §2.3) moves the constructors here one step at a time:
step 1, sections and materials (deleted with the keyword `Section`, B6); step 2, nodes; step 3, elements, loads, springs,
shells and seeds; step 4, shell meshing (raw-point `Shell`, `ShellPatch`). Mesh-size keywords and sampling increments take plain SI numbers only. Step 5
made Unitful a weak dependency of Asap: this extension loads only when Unitful is
loaded, and Asap defines no units of its own.
"""
module AsapUnitfulExt

using Asap
using Unitful: Quantity, @u_str, ustrip

# -----------------------------------------------------------------------------
# Nodes (A-7 step 2): position in m
# -----------------------------------------------------------------------------

_position_m(position::AbstractVector{<:Quantity}) = [ustrip(u"m", p) for p in position]

Asap.Node(position::AbstractVector{<:Quantity}, dofs::Union{AbstractVector, Tuple}; id::Symbol = :node) =
    Asap.Node(_position_m(position), dofs; id)

Asap.Node(position::AbstractVector{<:Quantity}, fixity::Symbol; id::Symbol = :node) =
    Asap.Node(_position_m(position), fixity; id)

# -----------------------------------------------------------------------------
# Loads (A-7 step 3): N, N·m, N/m, m, Pa
# -----------------------------------------------------------------------------

Asap.NodeForce(node::Asap.Node, value::AbstractVector{<:Quantity}; id::Symbol = :force) =
    Asap.NodeForce(node, [ustrip(u"N", v) for v in value]; id)

Asap.NodeMoment(node::Asap.Node, value::AbstractVector{<:Quantity}; id::Symbol = :moment) =
    Asap.NodeMoment(node, [ustrip(u"N*m", v) for v in value]; id)

Asap.LineLoad(element::Asap.FrameElement, value::AbstractVector{<:Quantity}; id::Symbol = :lineload) =
    Asap.LineLoad(element, [ustrip(u"N/m", v) for v in value]; id)

Asap.PointLoad(element::Asap.FrameElement, position::Float64, value::AbstractVector{<:Quantity};
               id::Symbol = :pointload) =
    Asap.PointLoad(element, position, [ustrip(u"N", v) for v in value]; id)

Asap.TributaryLoad(element::Asap.FrameElement, positions::Vector{Float64},
                   widths::AbstractVector{<:Quantity}, pressure::Quantity,
                   direction::NTuple{3, Float64} = (0.0, 0.0, -1.0);
                   kwargs...) =   # id, moment_positions, moments: keywords (SI only)
    Asap.TributaryLoad(element, positions, [ustrip(u"m", w) for w in widths],
                       ustrip(u"Pa", pressure), direction; kwargs...)

Asap.AreaLoad(shells::Vector{<:Asap.ShellElement}, pressure::Quantity; kwargs...) =
    Asap.AreaLoad(shells, ustrip(u"Pa", pressure); kwargs...)

Asap.AreaLoad(shells::Vector{<:Asap.ShellElement}, load_vector::AbstractVector{<:Quantity}; kwargs...) =
    Asap.AreaLoad(shells, [ustrip(u"Pa", v) for v in load_vector]; kwargs...)

# -----------------------------------------------------------------------------
# Shell meshing (A-7 step 4): coordinates and lengths in m
# -----------------------------------------------------------------------------

Asap.ShellPatch(cx::Quantity, cy::Quantity, c1::Quantity, c2::Quantity,
                section::Asap.ShellSection; id::Symbol = :patch) =
    Asap.ShellPatch(Float64(ustrip(u"m", cx)), Float64(ustrip(u"m", cy)),
                    Float64(ustrip(u"m", c1)), Float64(ustrip(u"m", c2)), section; id = id)

end
