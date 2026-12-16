"""
    Section(A, E, G, Ix, Iy, J, ρ; Ay=Inf, Az=Inf)
    Section(mat::Material, A, Ix, Iy, J; Ay=Inf, Az=Inf)

A cross section assigned to an element. Every value is a plain number in SI units;
the `Unitful` methods (`AsapUnitfulExt`) convert quantities to these once.

# Fields (`Float64`, SI)
- `A` Area [m²]
- `E` Modulus of Elasticity [Pa]
- `G` Shear Modulus [Pa]
- `Ix` Strong axis moment of inertia [m⁴]
- `Iy` Weak axis moment of inertia [m⁴]
- `J` Torsional constant [m⁴]
- `ρ` Density [kg/m³], required: it sets the mass matrix
- `Ay` Effective shear area in Y direction [m²] (default: Inf for Bernoulli-Euler)
- `Az` Effective shear area in Z direction [m²] (default: Inf for Bernoulli-Euler)

# Beam Formulation
- **Bernoulli-Euler** (default): Set `Ay=Inf, Az=Inf` - shear-rigid, good for slender beams
- **Timoshenko**: Set finite `Ay, Az` - shear-flexible, better for stocky beams

Every value must be finite (shear areas: finite and positive, or `Inf`); `E` and `G`
positive; `A`, `Ix`, `Iy`, `J` and `ρ` ≥ 0 (an exact zero is allowed: legacy's inert
placeholder section). A value outside this throws an `ArgumentError` naming the field
(register A-34; user decision 15 Dec 2026).
Give both shear areas or neither: one finite and one infinite throws an `ArgumentError`
(the stiffness is Timoshenko in both bending planes or in neither, `natural_stiffness!`;
conventions finding C-10).

For rectangular sections: `Ay ≈ Az ≈ 5/6 * A`
For I-sections: `Ay ≈ web_area`, `Az ≈ 5/6 * flange_area`

# Examples
```julia
# Bernoulli-Euler beam (default, shear-rigid), SI numbers
Section(0.01, 200e9, 77e9, 1e-4, 1e-4, 1e-4, 7850.0)

# Timoshenko beam (shear-flexible), with Unitful loaded
Section(0.01u"m^2", 200u"GPa", 77u"GPa", 1e-4u"m^4", 1e-4u"m^4", 1e-4u"m^4", 7850u"kg/m^3";
        Ay=0.0083u"m^2", Az=0.0083u"m^2")
```
"""
struct Section
    A::Float64              # Area [m²]
    E::Float64              # Young's modulus [Pa]
    G::Float64              # Shear modulus [Pa]
    Ix::Float64             # Strong axis I [m⁴]
    Iy::Float64             # Weak axis I [m⁴]
    J::Float64              # Torsional constant [m⁴]
    ρ::Float64              # Density [kg/m³]
    Ay::Float64             # Effective shear area Y [m²] (Inf for Bernoulli-Euler)
    Az::Float64             # Effective shear area Z [m²] (Inf for Bernoulli-Euler)

    function Section(A::Real, E::Real, G::Real, Ix::Real, Iy::Real, J::Real, ρ::Real;
                     Ay::Real = Inf, Az::Real = Inf)
        _check_property("Section", "E", E, true)
        _check_property("Section", "G", G, true)
        _check_property("Section", "A", A, false)
        _check_property("Section", "Ix", Ix, false)
        _check_property("Section", "Iy", Iy, false)
        _check_property("Section", "J", J, false)
        _check_property("Section", "ρ", ρ, false)
        Ay == Inf || _check_property("Section", "Ay", Ay, true)
        Az == Inf || _check_property("Section", "Az", Az, true)
        isfinite(Ay) == isfinite(Az) || throw(ArgumentError(
            "Section: shear areas (Ay, Az) = ($Ay, $Az) m²: give both finite (Timoshenko) " *
            "or both Inf (Bernoulli–Euler). The frame stiffness is shear-flexible in both " *
            "bending planes or in neither."))
        return new(A, E, G, Ix, Iy, J, ρ, Ay, Az)
    end
end

Section(mat::Material, A::Real, Ix::Real, Iy::Real, J::Real; Ay::Real = Inf, Az::Real = Inf) =
    Section(A, mat.E, mat.G, Ix, Iy, J, mat.ρ; Ay = Ay, Az = Az)

"""
Check if section uses Timoshenko (shear-flexible) formulation.
"""
is_timoshenko(sec::Section) = isfinite(sec.Ay) && isfinite(sec.Az)

"""
Check if section uses Bernoulli-Euler (shear-rigid) formulation.
"""
is_bernoulli_euler(sec::Section) = !is_timoshenko(sec)
