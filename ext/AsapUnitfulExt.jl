"""
Unitful boundary for Asap's constructors. Asap's structs hold plain `Float64` values
in SI units (m, m², m⁴, Pa, kg/m³, N, N·m, N/m, m/s²). These methods accept `Unitful`
quantities and convert each one to SI once, with `ustrip(u"…", x)` of the dimension the
field expects; a quantity of another dimension throws a `DimensionError`. Only
positional arguments dispatch here. Core keywords (`Spring` has none; `SelfWeight` `g`,
`Element` `eccentricity`) and `ParameterSeed` components take plain SI numbers only and
refuse a quantity; the `Section` shear areas `Ay`/`Az` are keywords of the `Quantity`
`Section` methods below and are converted inside them.

A-7 (docs/plan_phase0_finish.md §2.3) moves the constructors here one step at a time:
step 1, sections and materials; step 2, nodes; step 3, elements, loads, springs,
shells and seeds; step 4, shell meshing (raw-point `Shell`, `ShellPatch`, the vault
rise). Mesh-size keywords and sampling increments take plain SI numbers only. Step 5
made Unitful a weak dependency of Asap: this extension loads only when Unitful is
loaded, and Asap defines no units of its own.
"""
module AsapUnitfulExt

using Asap
using Unitful: Quantity, @u_str, ustrip

# -----------------------------------------------------------------------------
# Sections and materials (A-7 step 1)
# -----------------------------------------------------------------------------

Asap.Material(E::Quantity, G::Quantity, ρ::Quantity, ν::Real) =
    Asap.Material(ustrip(u"Pa", E), ustrip(u"Pa", G), ustrip(u"kg/m^3", ρ), ν)

function Asap.Section(A::Quantity, E::Quantity, G::Quantity, Ix::Quantity, Iy::Quantity,
                      J::Quantity, ρ::Quantity = 1.0u"kg/m^3";
                      Ay::Quantity = Inf * u"m^2", Az::Quantity = Inf * u"m^2")
    return Asap.Section(ustrip(u"m^2", A), ustrip(u"Pa", E), ustrip(u"Pa", G),
                        ustrip(u"m^4", Ix), ustrip(u"m^4", Iy), ustrip(u"m^4", J),
                        ustrip(u"kg/m^3", ρ);
                        Ay = ustrip(u"m^2", Ay), Az = ustrip(u"m^2", Az))
end

function Asap.Section(mat::Asap.Material, A::Quantity, Ix::Quantity, Iy::Quantity, J::Quantity;
                      Ay::Quantity = Inf * u"m^2", Az::Quantity = Inf * u"m^2")
    return Asap.Section(mat, ustrip(u"m^2", A), ustrip(u"m^4", Ix), ustrip(u"m^4", Iy),
                        ustrip(u"m^4", J); Ay = ustrip(u"m^2", Ay), Az = ustrip(u"m^2", Az))
end

Asap.TrussSection(A::Quantity, E::Quantity, ρ::Quantity = 1.0u"kg/m^3") =
    Asap.TrussSection(ustrip(u"m^2", A), ustrip(u"Pa", E), ustrip(u"kg/m^3", ρ))

Asap.TrussSection(mat::Asap.Material, A::Quantity) = Asap.TrussSection(mat, ustrip(u"m^2", A))

Asap.ShellSection(thickness::Quantity, E::Quantity, ν::Real;
                  ρ::Quantity = 0.0u"kg/m^3", name::Symbol = :section) =
    Asap.ShellSection(ustrip(u"m", thickness), ustrip(u"Pa", E), ν;
                      ρ = ustrip(u"kg/m^3", ρ), name = name)

Asap.ShellSection(thickness::Quantity, material::Asap.ShellMaterial) =
    Asap.ShellSection(ustrip(u"m", thickness), material)

# -----------------------------------------------------------------------------
# Nodes (A-7 step 2): position in m
# -----------------------------------------------------------------------------

_position_m(position::AbstractVector{<:Quantity}) = [ustrip(u"m", p) for p in position]

Asap.Node(position::AbstractVector{<:Quantity}, dofs::Vector{Bool}, id = :node) =
    Asap.Node(_position_m(position), dofs, id)

Asap.Node(position::AbstractVector{<:Quantity}, fixity::Symbol, id = :node) =
    Asap.Node(_position_m(position), fixity, id)

Asap.TrussNode(position::AbstractVector{<:Quantity}, dofs::Vector{Bool}, id = :node) =
    Asap.TrussNode(_position_m(position), dofs, id)

Asap.TrussNode(position::AbstractVector{<:Quantity}, fixity::Symbol, id = :node) =
    Asap.TrussNode(_position_m(position), fixity, id)

# -----------------------------------------------------------------------------
# Loads (A-7 step 3): N, N·m, N/m, m/s², m, Pa
# -----------------------------------------------------------------------------

Asap.NodeForce(node::Asap.AbstractNode, value::AbstractVector{<:Quantity}, id::Symbol = :force) =
    Asap.NodeForce(node, [ustrip(u"N", v) for v in value], id)

Asap.NodeMoment(node::Asap.Node, value::AbstractVector{<:Quantity}, id::Symbol = :moment) =
    Asap.NodeMoment(node, [ustrip(u"N*m", v) for v in value], id)

Asap.LineLoad(element::Asap.FrameElement, value::AbstractVector{<:Quantity}, id::Symbol = :lineload) =
    Asap.LineLoad(element, [ustrip(u"N/m", v) for v in value], id)

Asap.PointLoad(element::Asap.FrameElement, position::Float64, value::AbstractVector{<:Quantity},
               id::Symbol = :pointload) =
    Asap.PointLoad(element, position, [ustrip(u"N", v) for v in value], id)

Asap.GravityLoad(element::Asap.FrameElement, factor::Quantity, id::Symbol = :gravityload) =
    Asap.GravityLoad(element, ustrip(u"m/s^2", factor), id)

Asap.TributaryLoad(element::Asap.FrameElement, positions::Vector{Float64},
                   widths::AbstractVector{<:Quantity}, pressure::Quantity,
                   direction::NTuple{3, Float64} = (0.0, 0.0, -1.0), id::Symbol = :tributaryload) =
    Asap.TributaryLoad(element, positions, [ustrip(u"m", w) for w in widths],
                       ustrip(u"Pa", pressure), direction, id)

Asap.AreaLoad(shells::Vector{<:Asap.ShellElement}, pressure::Quantity; kwargs...) =
    Asap.AreaLoad(shells, ustrip(u"Pa", pressure); kwargs...)

Asap.AreaLoad(shells::Vector{<:Asap.ShellElement}, load_vector::AbstractVector{<:Quantity}; kwargs...) =
    Asap.AreaLoad(shells, [ustrip(u"Pa", v) for v in load_vector]; kwargs...)

# -----------------------------------------------------------------------------
# Springs (A-7 step 3): N/m translational, N·m/rad rotational
# -----------------------------------------------------------------------------

function Asap.Spring(node::Asap.Node, k::Quantity, id::Symbol = :spring)
    k_si = ustrip(Float64, u"N/m", k)
    return Asap.Spring(node, [k_si, k_si, k_si, 0.0, 0.0, 0.0], id)
end

function Asap.Spring(node::Asap.Node, k::AbstractVector{<:Quantity}, id::Symbol = :spring)
    if length(k) == 3
        stiff = [[ustrip(Float64, u"N/m", ki) for ki in k]..., 0.0, 0.0, 0.0]
    elseif length(k) == 6
        stiff = [[ustrip(Float64, u"N/m", k[i]) for i in 1:3]...,
                 [ustrip(Float64, u"N*m/rad", k[i]) for i in 4:6]...]
    else
        error("Stiffness vector must be length 3 or 6, got $(length(k))")
    end
    return Asap.Spring(node, stiff, id)
end

# -----------------------------------------------------------------------------
# Shells (A-7 step 3): thickness in m, modulus in Pa, density in kg/m³
# -----------------------------------------------------------------------------

Asap.ShellMaterial(E::Quantity, ν::Real; ρ::Quantity = 0.0u"kg/m^3", name::Symbol = :material) =
    Asap.ShellMaterial(ustrip(u"Pa", E), ν; ρ = ustrip(u"kg/m^3", ρ), name = name)

Asap.DiaphragmSection(thickness::Quantity, E::Quantity, ν::Real = 0.3; name::Symbol = :diaphragm) =
    Asap.DiaphragmSection(ustrip(u"m", thickness), ustrip(u"Pa", E), ν; name = name)

Asap.ShellTri3(nodes::NTuple{3, Asap.Node}, thickness::Quantity, E::Quantity, ν::Real; kwargs...) =
    Asap.ShellTri3(nodes, ustrip(u"m", thickness), ustrip(u"Pa", E), ν; kwargs...)

Asap.ShellTri3(nodes::NTuple{3, Asap.Node}, thickness::Quantity,
               material::Union{Asap.ShellMaterial, Asap.Material}; kwargs...) =
    Asap.ShellTri3(nodes, ustrip(u"m", thickness), material; kwargs...)

# -----------------------------------------------------------------------------
# Shell meshing (A-7 step 4): coordinates and lengths in m
# -----------------------------------------------------------------------------

_points_m(pts::Vector{<:NTuple{3, Quantity}}) =
    [(ustrip(u"m", p[1]), ustrip(u"m", p[2]), ustrip(u"m", p[3])) for p in pts]
_points_m(pts::Vector{<:AbstractVector{<:Quantity}}) =
    [(ustrip(u"m", p[1]), ustrip(u"m", p[2]), ustrip(u"m", p[3])) for p in pts]
function _points_m(pts::AbstractMatrix{<:Quantity})
    size(pts, 2) == 3 || error("Point matrix must have 3 columns (x, y, z)")
    return [(ustrip(u"m", pts[i, 1]), ustrip(u"m", pts[i, 2]), ustrip(u"m", pts[i, 3]))
            for i in 1:size(pts, 1)]
end

Asap.Shell(points::Union{Vector{<:NTuple{3, Quantity}}, Vector{<:AbstractVector{<:Quantity}},
                         AbstractMatrix{<:Quantity}},
           triangles::Union{Vector{<:NTuple{3, Int}}, Vector{<:AbstractVector{Int}}},
           section::Asap.ShellSection, supports::Union{Symbol, Vector{Int}} = :xy_plane; kwargs...) =
    Asap.Shell(_points_m(points), triangles, section, supports; kwargs...)

Asap.ShellPatch(cx::Quantity, cy::Quantity, c1::Quantity, c2::Quantity,
                section::Asap.ShellSection; id::Symbol = :patch) =
    Asap.ShellPatch(Float64(ustrip(u"m", cx)), Float64(ustrip(u"m", cy)),
                    Float64(ustrip(u"m", c1)), Float64(ustrip(u"m", c2)), section; id = id)

Asap.VaultShell(corner_input::Union{Tuple, AbstractVector}, section::Asap.ShellSection,
                span_axis::Tuple{<:Real, <:Real}, rise::Quantity; kwargs...) =
    Asap.VaultShell(corner_input, section, span_axis, ustrip(u"m", rise); kwargs...)

Asap.get_vault_mesh_data(corners::Union{NTuple{4, Asap.Node}, Vector{Asap.Node}},
                         span_axis::Tuple{Float64, Float64}, rise::Quantity; kwargs...) =
    Asap.get_vault_mesh_data(corners, span_axis, ustrip(u"m", rise); kwargs...)

end
