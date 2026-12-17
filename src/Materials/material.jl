"""
    Material(E, G, ρ, ν)

Define a structural material. Every value is a plain number in SI units; the
`Unitful` method (`AsapUnitfulExt`) converts quantities to these once.

# Fields (`Float64`, SI)
- `E` Modulus of Elasticity [Pa]
- `G` Shear Modulus [Pa]
- `ρ` Density [kg/m³]
- `ν` Poisson's Ratio [-]

`E`, `G` must be finite and positive, `ρ` finite and ≥ 0, `ν` in (−1, 0.5); otherwise an
`ArgumentError` names the field (register A-34).

# Examples
```julia
Material(200e9, 77e9, 7850.0, 0.3)
Material(200u"GPa", 77u"GPa", 7850u"kg/m^3", 0.3)   # with Unitful loaded
```
"""
struct Material
    E::Float64    # Young's modulus [Pa]
    G::Float64    # Shear modulus [Pa]
    ρ::Float64    # Density [kg/m³]
    ν::Float64    # Poisson's ratio [-]

    function Material(E::Real, G::Real, ρ::Real, ν::Real)
        _check_property("Material", "E", E, true)
        _check_property("Material", "G", G, true)
        _check_property("Material", "ρ", ρ, false)
        (isfinite(ν) && -1 < ν < 0.5) || throw(ArgumentError(
            "Material: ν = $ν must be in (−1, 0.5)."))
        return new(E, G, ρ, ν)
    end
end

"""
    _check_property(what, field, x, positive::Bool)

Throws `ArgumentError` naming `field` of `what` unless `x` is finite and `> 0`
(`positive`) or `≥ 0` (register A-34; user decision 15 Dec 2026: an exact zero area,
inertia or density is allowed, for legacy's inert placeholder section).
"""
function _check_property(what::String, field::String, x::Real, positive::Bool)
    (isfinite(x) && (positive ? x > 0 : x >= 0)) || throw(ArgumentError(
        "$what: $field = $x must be finite and $(positive ? "> 0" : "≥ 0") (SI)."))
    return nothing
end
