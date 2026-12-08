abstract type AbstractCrossSection end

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
- `ρ` Density [kg/m³], required: it sets `GravityLoad` and the mass matrix
- `Ay` Effective shear area in Y direction [m²] (default: Inf for Bernoulli-Euler)
- `Az` Effective shear area in Z direction [m²] (default: Inf for Bernoulli-Euler)

# Beam Formulation
- **Bernoulli-Euler** (default): Set `Ay=Inf, Az=Inf` - shear-rigid, good for slender beams
- **Timoshenko**: Set finite `Ay, Az` - shear-flexible, better for stocky beams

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
struct Section <: AbstractCrossSection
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

"""
    TrussSection(A, E, ρ)
    TrussSection(mat::Material, A)

A cross section assigned to a truss element. Every value is a plain number in SI
units; the `Unitful` methods (`AsapUnitfulExt`) convert quantities to these once.

# Fields (`Float64`, SI)
- `A` Area [m²]
- `E` Modulus of Elasticity [Pa]
- `ρ` Density [kg/m³], required: it sets the mass matrix

# Examples
```julia
TrussSection(0.01, 200e9, 7850.0)
TrussSection(0.01u"m^2", 200u"GPa", 7850u"kg/m^3")   # with Unitful loaded
```
"""
struct TrussSection <: AbstractCrossSection
    A::Float64              # Area [m²]
    E::Float64              # Young's modulus [Pa]
    ρ::Float64              # Density [kg/m³]

    TrussSection(A::Real, E::Real, ρ::Real) = new(A, E, ρ)
end

TrussSection(mat::Material, A::Real) = TrussSection(A, mat.E, mat.ρ)
