"""
Unitful boundary for Asap's constructors. Asap's structs hold plain `Float64` values
in SI units (m, m², m⁴, Pa, kg/m³). These methods accept `Unitful` quantities and
convert each one to SI once, with `ustrip(u"…", x)` of the dimension the field
expects; a quantity of another dimension throws a `DimensionError`.

A-7 (docs/plan_phase0_finish.md §2.3) moves the constructors here one step at a time:
step 1, sections and materials; step 2, nodes.
"""
module AsapUnitfulExt

using Asap
using Unitful: Quantity, @u_str, ustrip

# A shear area given as a plain number is in m² (the pre-A-7 behaviour: `Ay * u"m^2"`).
_shear_area_m2(x::Quantity) = ustrip(u"m^2", x)
_shear_area_m2(x::Real) = x

# -----------------------------------------------------------------------------
# Sections and materials (A-7 step 1)
# -----------------------------------------------------------------------------

Asap.Material(E::Quantity, G::Quantity, ρ::Quantity, ν::Real) =
    Asap.Material(ustrip(u"Pa", E), ustrip(u"Pa", G), ustrip(u"kg/m^3", ρ), ν)

function Asap.Section(A::Quantity, E::Quantity, G::Quantity, Ix::Quantity, Iy::Quantity,
                      J::Quantity, ρ::Quantity = 1.0u"kg/m^3";
                      Ay::Union{Quantity, Real} = Inf * u"m^2",
                      Az::Union{Quantity, Real} = Inf * u"m^2")
    return Asap.Section(ustrip(u"m^2", A), ustrip(u"Pa", E), ustrip(u"Pa", G),
                        ustrip(u"m^4", Ix), ustrip(u"m^4", Iy), ustrip(u"m^4", J),
                        ustrip(u"kg/m^3", ρ);
                        Ay = _shear_area_m2(Ay), Az = _shear_area_m2(Az))
end

function Asap.Section(mat::Asap.Material, A::Quantity, Ix::Quantity, Iy::Quantity, J::Quantity;
                      Ay::Union{Quantity, Real} = Inf * u"m^2",
                      Az::Union{Quantity, Real} = Inf * u"m^2")
    return Asap.Section(mat, ustrip(u"m^2", A), ustrip(u"m^4", Ix), ustrip(u"m^4", Iy),
                        ustrip(u"m^4", J); Ay = _shear_area_m2(Ay), Az = _shear_area_m2(Az))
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

end
