"""
    Section(; A, E, G, Iz, Iy, J, ρ, Ay = Inf, Az = Inf)

A cross section assigned to a frame element. Keyword-only: every value is named, so no
two of them can be swapped by position. Every value is a plain number in SI units
(keywords take SI only; a caller holding `Unitful` quantities converts each one with a
named unit, e.g. `E = ustrip(u"Pa", E)`).

# Fields (`Float64`, SI)
- `A` Area [m²]
- `E` Modulus of Elasticity [Pa]
- `G` Shear Modulus [Pa]
- `Iz` Moment of inertia about the local **z** axis [m⁴]: bending in the local x–y plane
  (local y displacements and θz), paired with the shear area `Ay`
- `Iy` Moment of inertia about the local **y** axis [m⁴]: bending in the local x–z plane
  (local z displacements and θy), paired with the shear area `Az`
- `J` Torsional constant [m⁴]
- `ρ` Density [kg/m³], required: it sets the mass matrix
- `Ay` Effective shear area for shear along local y [m²] (default: Inf for Bernoulli-Euler)
- `Az` Effective shear area for shear along local z [m²] (default: Inf for Bernoulli-Euler)

Asap does not know which axis is strong: that depends on how the caller orients the
member (local axes: [`Element`](@ref)). On a horizontal member local y is +Z (U-5), so
`Iz` carries gravity bending.

# Beam Formulation
- **Bernoulli-Euler** (default): Set `Ay=Inf, Az=Inf` - shear-rigid, good for slender beams
- **Timoshenko**: Set finite `Ay, Az` - shear-flexible, better for stocky beams

Every value must be finite (shear areas: finite and positive, or `Inf`); `E` and `G`
positive; `A`, `Iz`, `Iy`, `J` and `ρ` ≥ 0 (an exact zero is allowed: legacy's inert
placeholder section). A value outside this throws an `ArgumentError` naming the field
(register A-34; user decision 15 Dec 2026).
Give both shear areas or neither: one finite and one infinite throws an `ArgumentError`
(the stiffness is Timoshenko in both bending planes or in neither, `natural_stiffness!`;
conventions finding C-10).

For rectangular sections: `Ay ≈ Az ≈ 5/6 * A`
For I-sections (web along local y): `Ay ≈ web_area`, `Az ≈ 5/6 * flange_area`

# Examples
```julia
# Bernoulli-Euler beam (default, shear-rigid)
Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 2e-4, Iy = 1e-4, J = 1e-4, ρ = 7850.0)

# Name the material once and splat it into several sections
steel = (E = 200e9, G = 77e9, ρ = 7850.0)
beam = Section(; steel..., A = 0.01, Iz = 2e-4, Iy = 1e-4, J = 1e-4)
stocky = Section(; steel..., A = 0.02, Iz = 4e-4, Iy = 3e-4, J = 5e-4,
                 Ay = 0.0167, Az = 0.0167)   # Timoshenko
```
"""
struct Section
    A::Float64              # Area [m²]
    E::Float64              # Young's modulus [Pa]
    G::Float64              # Shear modulus [Pa]
    Iz::Float64             # I about local z (x–y plane, with Ay) [m⁴]
    Iy::Float64             # I about local y (x–z plane, with Az) [m⁴]
    J::Float64              # Torsional constant [m⁴]
    ρ::Float64              # Density [kg/m³]
    Ay::Float64             # Effective shear area, local y [m²] (Inf for Bernoulli-Euler)
    Az::Float64             # Effective shear area, local z [m²] (Inf for Bernoulli-Euler)

    function Section(; A::Real, E::Real, G::Real, Iz::Real, Iy::Real, J::Real, ρ::Real,
                     Ay::Real = Inf, Az::Real = Inf)
        _check_property("Section", "E", E, true)
        _check_property("Section", "G", G, true)
        _check_property("Section", "A", A, false)
        _check_property("Section", "Iz", Iz, false)
        _check_property("Section", "Iy", Iy, false)
        _check_property("Section", "J", J, false)
        _check_property("Section", "ρ", ρ, false)
        Ay == Inf || _check_property("Section", "Ay", Ay, true)
        Az == Inf || _check_property("Section", "Az", Az, true)
        isfinite(Ay) == isfinite(Az) || throw(ArgumentError(
            "Section: shear areas (Ay, Az) = ($Ay, $Az) m²: give both finite (Timoshenko) " *
            "or both Inf (Bernoulli–Euler). The frame stiffness is shear-flexible in both " *
            "bending planes or in neither."))
        return new(A, E, G, Iz, Iy, J, ρ, Ay, Az)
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

"""
Check if section uses Timoshenko (shear-flexible) formulation.
"""
is_timoshenko(sec::Section) = isfinite(sec.Ay) && isfinite(sec.Az)

"""
Check if section uses Bernoulli-Euler (shear-rigid) formulation.
"""
is_bernoulli_euler(sec::Section) = !is_timoshenko(sec)
