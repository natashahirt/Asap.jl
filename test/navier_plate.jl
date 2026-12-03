#=
Navier series for the centre deflection of a simply supported rectangular plate
under uniform load. One definition, shared by
test/elements/shell/test_plate_analytical.jl and
test/sensitivity/test_exact_properties.jl.

Kirchhoff plate (Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells,
2nd ed., §30, Navier solution). Plate 0 ≤ x ≤ a, 0 ≤ y ≤ b, load
q = Σ q_mn sin(mπx/a) sin(nπy/b), q_mn = 16q/(π² m n) for m, n odd (0 otherwise),
w = Σ W_mn sin(mπx/a) sin(nπy/b), W_mn = q_mn / (D λ_mn²),
λ_mn = π² (m²/a² + n²/b²).
At the centre x = a/2, y = b/2 the mode shape is sin(mπ/2) sin(nπ/2)
= (-1)^((m-1)/2) (-1)^((n-1)/2); leaving that factor out overestimates w
(square: α = 0.004293 instead of 0.004062).

Reissner–Mindlin plate (shear correction κ, shear modulus G = E/(2(1+ν))).
The Mindlin equations for an isotropic plate reduce to
    D ∇⁴w = q − (D / (κ G t)) ∇²q
(Mindlin, J. Appl. Mech. 18 (1951) 31-38). Derivation, so that nothing rests on a
quoted page: with w and q in the same direction, rotations ψ, Φ = ∂ψx/∂x + ∂ψy/∂y,
Mx = D(∂ψx/∂x + ν ∂ψy/∂y), My = D(∂ψy/∂y + ν ∂ψx/∂x), Mxy = D(1-ν)/2 (∂ψx/∂y + ∂ψy/∂x),
Q = κGt(ψ + ∇w), equilibrium ∇·Q + q = 0 and (Mx,x + Mxy,y, Mxy,x + My,y) = Q.
The divergence of the moment equations gives D ∇²Φ = ∇·Q = −q; the shear law gives
∇·Q = κGt(Φ + ∇²w), so Φ = −∇²w − q/(κGt). Substituting: D∇⁴w = q − D∇²q/(κGt).
With hard simple support on all edges (w = 0, M_n = 0, tangential rotation = 0)
the Navier fields w ∝ sin sin, ψx ∝ cos sin, ψy ∝ sin cos satisfy every
boundary condition, so the series stays exact. Per mode ∇²q_mn = −λ_mn q_mn, hence
    W_mn = q_mn / (D λ_mn²) + q_mn / (κ G t λ_mn),
i.e. the Kirchhoff term plus a shear term. The shear term at the centre equals
𝓜/(κGt), with 𝓜 = (Mx + My)/(1 + ν) the Kirchhoff moment sum; for the square
plate Σ q_mn/λ_mn at the centre is 0.073671 q a², i.e. Mx = My = 0.04789 q a² at
ν = 0.3, which agrees with the T&W tabulated centre-moment coefficient 0.0479
(quoted from memory, book page not checked: ENGINEERING JUDGMENT; not asserted).

Truncation: terms decay like 1/(m n (m² + n²)) (shear) and faster (bending);
nmax = 401 changes the square-plate shear sum by 3e-8 relative to nmax = 2001.
=#

"""
    navier_ss_udl_center(q, a, b, D; κGt = Inf, nmax = 401)

Centre deflection (positive in the load direction) of a hard simply supported
a × b plate under uniform load q. `κGt = Inf` gives the Kirchhoff plate; a finite
κGt (shear correction × shear modulus × thickness) gives the Reissner–Mindlin
plate. See the header of this file for the derivation and source.
"""
function navier_ss_udl_center(q, a, b, D; κGt = Inf, nmax::Int = 401)
    s = 0.0
    for m in 1:2:nmax, n in 1:2:nmax
        λ = π^2 * (m^2 / a^2 + n^2 / b^2)
        centre = (-1)^((m - 1) ÷ 2 + (n - 1) ÷ 2)   # sin(mπ/2)·sin(nπ/2)
        s += centre / (m * n) * (1 / (D * λ^2) + 1 / (κGt * λ))
    end
    return 16 * q / π^2 * s
end
