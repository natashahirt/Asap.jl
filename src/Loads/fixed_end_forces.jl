#=
Fixed-end forces of element loads
=================================

Each load type has one kernel that maps plain SI inputs to the local fixed-end force
vector [ax1, vy1, vz1, t1, my1, mz1, ax2, vy2, vz2, t2, my2, mz2]: `_q_local_point`,
`_q_local_udl` (line and gravity loads), `_q_local_trib`. The release modification is
`_q_release`. The kernels are generic in the number type: the production path
(`q_local(load)`, `q(load)`) calls them with the element's processed Float64 geometry
(`length`, `LCS`, `R`), the sensitivity path (`Model/analysis/sensitivity.jl`) with
dual-number geometry, section and load magnitude, so dF/dp comes from the same code.
=#

"""
    _q_local_point(L, LCS, R3, P, position)

Local fixed-end forces of a point load `P` (global 3-vector, N) at `position × L` from
the start of a member of length `L` with local axes `LCS` and direction-cosine block
`R3` (3×3, the top-left block of the element rotation).
"""
function _q_local_point(L, LCS, R3, P, position)
    l = L

    # load vector in LCS
    plocal = R3 * P .* LCS

    #position of load from start node
    a = position * l
    b = l - a #remainder

    # axial end forces: a bar fixed axially at both ends with uniform EA
    # carries P b / L to the start and P a / L to the end
    px = - dot(plocal[1], LCS[1])
    ax1 = px * b / l
    ax2 = px * a / l

    # perpendicular load in local Y
    py = - dot(plocal[2], LCS[2])

    # moments in local Z
    mz1 = py * b^2 * a / l^2 
    mz2 = -py * a^2 * b / l^2

    # shear in local Y
    vy1 = py * b^2 / l^3 * (3a + b)
    vy2 = py * a^2 / l^3 * (a + 3b)

    # perpendicular load in local Z
    pz = - dot(plocal[3], LCS[3])

    # moments in local Y
    my1 = -pz * b^2 * a / l^2
    my2 = pz * a^2 * b / l^2

    # shear in local Z
    vz1 = pz * b^2 / l^3 * (3a + b)
    vz2 = pz * a^2 / l^3 * (a + 3b)

    return [ax1, vy1, vz1, 0., my1, mz1, ax2, vy2, vz2, 0., my2, mz2]
end

"""
    q_local(load::PointLoad)

Equivalent fixed end forces for a point load.
"""
q_local(load::PointLoad) = _q_local_point(to_meters(load.element.length), load.element.LCS,
                                          load.element.R[1:3, 1:3],
                                          [to_newtons(v) for v in load.value], load.position)

"""
    _q_local_udl(L, LCS, R3, w)

Local fixed-end forces of a uniform distributed load `w` (global 3-vector, N/m) over a
member of length `L` (local axes `LCS`, direction cosines `R3`): wL/2 shears and axial
forces, wL²/12 end moments.
"""
function _q_local_udl(L, LCS, R3, w)
    l = L

    # load vector in LCS
    plocal = R3 * w .* LCS

    #axial end forces
    ax1 = ax2 = - dot(plocal[1], LCS[1]) * l / 2

    #perpendicular load in local y
    py = - dot(plocal[2], LCS[2])

    vy1 = vy2 = py * l / 2 #shears in Y
    mz1 = py * l^2 / 12 #moment 1 in Z
    mz2 = -mz1 #moment 2 in Z

    # perpendicular load in local z
    pz = -dot(plocal[3], LCS[3])

    vz1 = vz2 = pz * l / 2 #shears
    my1 = -pz * l^2 / 12 #moment 1 in Y
    my2 = -my1 #moment 2 in y

    return [ax1, vy1, vz1, 0., my1, mz1, ax2, vy2, vz2, 0., my2, mz2]
end

"""
    q_local(load::LineLoad)

Equivalent fixed end forces for a line load
"""
q_local(load::LineLoad) = _q_local_udl(to_meters(load.element.length), load.element.LCS,
                                       load.element.R[1:3, 1:3],
                                       [to_newtons_per_meter(v) for v in load.value])

"""Gravity line load (N/m, global −Z) of a member: w = ρ A g."""
_gravity_w(ρ, A, g) = [0., 0., -1.] .* ρ .* A .* g

"""
    q_local(load::GravityLoad)

Equivalent fixed end forces for a gravity (line) load, w = ρ A g along global −Z.
"""
q_local(load::GravityLoad) = _q_local_udl(to_meters(load.element.length), load.element.LCS,
                                          load.element.R[1:3, 1:3],
                                          _gravity_w(to_kg_per_m3(load.element.section.ρ),
                                                     to_meters_squared(load.element.section.A),
                                                     to_m_per_s2(load.factor)))

"""
    _q_release(release, q, L)

Fixed-end forces `q` (fixed-fixed, local) of a member of length `L` modified for its
end-release type: the released end moments are redistributed as end shears.
"""
_q_release(::Type{FixedFixed}, q, L) = q

function _q_release(::Type{FixedFree}, q, L)
    #length of element
    factor = 3 / 2 / L
    #fixed end components
    FAb, FSby, FSbz, FTb, FMby, FMbz, FAe, FSey, FSez, FTe, FMey, FMez = q

    #modified fixed end forces
    return [FAb, 
        FSby - factor*FMez,
        FSbz + factor*FMey,
        FTb + FTe,
        FMby - 1/2 * FMey,
        FMbz - 1/2 * FMez,
        FAe,
        FSey + factor*FMez,
        FSez - factor*FMey,
        0,
        0,
        0]
end

function _q_release(::Type{FreeFixed}, q, L)
    #length of element
    factor = 3 / 2 / L
    #fixed end components
    FAb, FSby, FSbz, FTb, FMby, FMbz, FAe, FSey, FSez, FTe, FMey, FMez = q

    #modified fixed end forces
    return [FAb, #axial beginning
        FSby - factor*FMbz, #shear local Y
        FSbz + factor*FMby, #shear local Z
        0, #torsion beginning
        0, #moment local Y
        0, #moment local Z
        FAe, # axial end
        FSey + factor*FMbz, #shear local Y
        FSez - factor*FMby, #shear local Z
        FTb + FTe, #torsion end
        FMey - 1/2*FMby, #moment local Y
        FMez - 1/2*FMbz] #moment local Z
end

# Both ends released (FreeFree and Joist): end moments become end shears.
function _q_release(::Type{<:Union{FreeFree, Joist}}, q, L)
    #length of element
    factor = 1 / L
    #fixed end components
    FAb, FSby, FSbz, FTb, FMby, FMbz, FAe, FSey, FSez, FTe, FMey, FMez = q

    #modified fixed end forces
    return [FAb, 
        FSby - factor*(FMbz + FMez),
        FSbz + factor*(FMby + FMey),
        FTb,
        0,
        0,
        FAe,
        FSey + factor*(FMbz + FMez),
        FSez - factor*(FMby + FMey),
        FTe,
        0,
        0]
end

"""
    q(load::ElementLoad)

Local fixed-end forces of an element load, modified for its element's end releases.
"""
q(load::ElementLoad{R}) where {R} = _q_release(R, q_local(load), to_meters(load.element.length))

# =============================================================================
# TributaryLoad - Piecewise Linear Distributed Load
# =============================================================================

"""
    _q_local_trib(L, R3, positions, w, direction)

Local fixed-end forces of a piecewise-linear load of intensity `w[i]` (N/m) at the
normalized breakpoints `positions[i]` along a member of length `L`, acting along the
unit global `direction` (`R3`: the element's 3×3 direction-cosine block). Exact
analytical integration of each linear segment.
"""
function _q_local_trib(L, R3, positions, w_vals, direction)
    # Inline rotation: global direction → negated local projections (zero alloc)
    d1, d2, d3 = direction
    @inbounds begin
        px = -(R3[1,1]*d1 + R3[1,2]*d2 + R3[1,3]*d3)
        py = -(R3[2,1]*d1 + R3[2,2]*d2 + R3[2,3]*d3)
        pz = -(R3[3,1]*d1 + R3[3,2]*d2 + R3[3,3]*d3)
    end
    
    # Initialize FEM accumulator [ax1, vy1, vz1, 0, my1, mz1, ax2, vy2, vz2, 0, my2, mz2]
    fem = zeros(promote_type(typeof(L), eltype(w_vals), typeof(px)), 12)
    
    # Sum contributions from each linear segment — in-place accumulation
    for i in 1:(length(positions) - 1)
        s_a = positions[i]
        s_b = positions[i + 1]
        w_a = w_vals[i]
        w_b = w_vals[i + 1]
        
        # Skip zero-length or zero-load segments
        (s_b - s_a) < 1e-12 && continue
        (abs(w_a) + abs(w_b)) < 1e-12 && continue
        
        _fem_linear_segment!(fem, L, s_a, s_b, w_a, w_b, px, py, pz)
    end
    
    return fem
end

"""
    q_local(load::TributaryLoad)

Equivalent fixed end forces for a piecewise-linear tributary load.
"""
q_local(load::TributaryLoad) = _q_local_trib(to_meters(load.element.length),
                                             view(load.element.R, 1:3, 1:3),
                                             load.positions, intensities(load), load.direction)

"""
Accumulate fixed-end forces for a linear load segment into `fem` (in-place).

`px, py, pz` are the negated local-axis direction projections:
  px = -(R * d)[1],  py = -(R * d)[2],  pz = -(R * d)[3]
(where d is the global load direction and R rotates to local).
"""
function _fem_linear_segment!(fem::AbstractVector, L::Real, s_a::Real, s_b::Real,
                              w_a::Real, w_b::Real, px::Real, py::Real, pz::Real)
    # Absolute positions
    a = s_a * L
    b = s_b * L

    # Decompose into uniform + triangular:
    # w(x) = w_a + (w_b - w_a)*(x - a)/ℓ
    Δw = w_b - w_a

    # Fixed-end forces for uniform + triangular partial loads
    R_A_u, R_B_u, M_A_u, M_B_u = _fem_uniform_partial(L, a, b, w_a)
    R_A_t, R_B_t, M_A_t, M_B_t = _fem_triangular_partial(L, a, b, Δw)

    R_A = R_A_u + R_A_t
    R_B = R_B_u + R_B_t
    M_A = M_A_u + M_A_t
    M_B = M_B_u + M_B_t
    N_A, N_B = _fem_axial_partial(L, a, b, w_a, Δw, 0.0)

    @inbounds begin
        fem[1]  += px * N_A       # ax1
        fem[7]  += px * N_B       # ax2
        # Transverse Y and Z. Signs match `q_local(::LineLoad)`: M_A < 0 for a
        # load along +py, and LineLoad has mz1 = +py wL²/12, my1 = -pz wL²/12.
        fem[2]  += py * R_A       # vy1
        fem[8]  += py * R_B       # vy2
        fem[6]  += -py * M_A      # mz1
        fem[12] += -py * M_B      # mz2
        fem[3]  += pz * R_A       # vz1
        fem[9]  += pz * R_B       # vz2
        fem[5]  += pz * M_A       # my1
        fem[11] += pz * M_B       # my2
    end
    return fem
end

"""
Fixed-end forces for uniform load w over partial span [a, b] on beam of length L.
Returns (R_A=..., R_B=..., M_A=..., M_B=...) where positive M is counterclockwise.
"""
function _fem_uniform_partial(L::Real, a::Real, b::Real, w::Real)
    abs(w) < 1e-15 && return (R_A=0.0, R_B=0.0, M_A=0.0, M_B=0.0)
    
    # Integrals for fixed-fixed beam FEMs
    # R_A = ∫[a,b] w*(L-x)²*(L+2x)/L³ dx
    # R_B = ∫[a,b] w*x²*(3L-2x)/L³ dx
    # M_A = -∫[a,b] w*x*(L-x)²/L² dx
    # M_B = ∫[a,b] w*x²*(L-x)/L² dx
    
    L2 = L^2
    L3 = L^3
    
    # Evaluate antiderivatives at b and a
    # For R_A: F(x) = (L-x)³*(L+2x)/(-3L³) + 2(L-x)⁴/(12L³) ... using integration by parts
    # Let's use direct polynomial integration instead
    
    # Expand (L-x)²*(L+2x) = (L²-2Lx+x²)(L+2x) = L³+2L²x-2L²x-4Lx²+Lx²+2x³ = L³-3Lx²+2x³
    # Wait, let me redo: (L-x)² = L²-2Lx+x², (L+2x) = L+2x
    # (L²-2Lx+x²)(L+2x) = L³ + 2L²x - 2L²x - 4Lx² + Lx² + 2x³ = L³ - 3Lx² + 2x³
    
    # R_A = w/L³ * ∫[a,b] (L³ - 3Lx² + 2x³) dx = w/L³ * [L³x - Lx³ + x⁴/2]|[a,b]
    I_RA(x) = L3*x - L*x^3 + x^4/2
    R_A = w/L3 * (I_RA(b) - I_RA(a))
    
    # For R_B: x²*(3L-2x) = 3Lx² - 2x³
    # R_B = w/L³ * ∫[a,b] (3Lx² - 2x³) dx = w/L³ * [Lx³ - x⁴/2]|[a,b]
    I_RB(x) = L*x^3 - x^4/2
    R_B = w/L3 * (I_RB(b) - I_RB(a))
    
    # For M_A: -x*(L-x)² = -x*(L² - 2Lx + x²) = -L²x + 2Lx² - x³
    # M_A = -w/L² * ∫[a,b] (L²x - 2Lx² + x³) dx = -w/L² * [L²x²/2 - 2Lx³/3 + x⁴/4]|[a,b]
    I_MA(x) = L2*x^2/2 - 2L*x^3/3 + x^4/4
    M_A = -w/L2 * (I_MA(b) - I_MA(a))
    
    # For M_B: x²*(L-x) = Lx² - x³
    # M_B = w/L² * ∫[a,b] (Lx² - x³) dx = w/L² * [Lx³/3 - x⁴/4]|[a,b]
    I_MB(x) = L*x^3/3 - x^4/4
    M_B = w/L2 * (I_MB(b) - I_MB(a))
    
    return (R_A=R_A, R_B=R_B, M_A=M_A, M_B=M_B)
end

"""
Fixed-end forces for triangular load (0 at a, w_peak at b) over [a, b] on beam of length L.
Returns (R_A=..., R_B=..., M_A=..., M_B=...) where positive M is counterclockwise.
"""
function _fem_triangular_partial(L::Real, a::Real, b::Real, w_peak::Real)
    abs(w_peak) < 1e-15 && return (R_A=0.0, R_B=0.0, M_A=0.0, M_B=0.0)
    
    ℓ = b - a
    ℓ < 1e-12 && return (R_A=0.0, R_B=0.0, M_A=0.0, M_B=0.0)
    
    # Load function: w(x) = w_peak * (x - a) / ℓ  for a ≤ x ≤ b
    # Need to integrate: w_peak/ℓ * (x - a) * [FEM kernel]
    
    L2 = L^2
    L3 = L^3
    
    # For R_A: ∫[a,b] (w_peak/ℓ)*(x-a)*(L-x)²*(L+2x)/L³ dx
    # Expand (x-a)*(L-x)²*(L+2x) = (x-a)*(L³ - 3Lx² + 2x³)
    # = L³x - 3Lx³ + 2x⁴ - aL³ + 3aLx² - 2ax³
    # = -aL³ + L³x + 3aLx² - 3Lx³ - 2ax³ + 2x⁴
    I_RA(x) = -a*L3*x + L3*x^2/2 + a*L*x^3 - 3L*x^4/4 - 2a*x^4/4 + 2x^5/5
    R_A = (w_peak/ℓ)/L3 * (I_RA(b) - I_RA(a))
    
    # For R_B: ∫[a,b] (w_peak/ℓ)*(x-a)*x²*(3L-2x)/L³ dx
    # (x-a)*x²*(3L-2x) = (x-a)*(3Lx² - 2x³) = 3Lx³ - 2x⁴ - 3aLx² + 2ax³
    I_RB(x) = 3L*x^4/4 - 2x^5/5 - a*L*x^3 + a*x^4/2
    R_B = (w_peak/ℓ)/L3 * (I_RB(b) - I_RB(a))
    
    # For M_A: -∫[a,b] (w_peak/ℓ)*(x-a)*x*(L-x)²/L² dx
    # (x-a)*x*(L-x)² = (x-a)*x*(L² - 2Lx + x²) = (x-a)*(L²x - 2Lx² + x³)
    # = L²x² - 2Lx³ + x⁴ - aL²x + 2aLx² - ax³
    I_MA(x) = L2*x^3/3 - 2L*x^4/4 + x^5/5 - a*L2*x^2/2 + 2a*L*x^3/3 - a*x^4/4
    M_A = -(w_peak/ℓ)/L2 * (I_MA(b) - I_MA(a))
    
    # For M_B: ∫[a,b] (w_peak/ℓ)*(x-a)*x²*(L-x)/L² dx
    # (x-a)*x²*(L-x) = (x-a)*(Lx² - x³) = Lx³ - x⁴ - aLx² + ax³
    I_MB(x) = L*x^4/4 - x^5/5 - a*L*x^3/3 + a*x^4/4
    M_B = (w_peak/ℓ)/L2 * (I_MB(b) - I_MB(a))
    
    return (R_A=R_A, R_B=R_B, M_A=M_A, M_B=M_B)
end

# =============================================================================
# Quadratic distributed load
# =============================================================================

"""Gauss–Legendre nodes and weights on `[-1, 1]`. Three points integrate a
polynomial of degree ≤ 5 exactly."""
const _GAUSS3_ξ = (-sqrt(0.6), 0.0, sqrt(0.6))
const _GAUSS3_W = (5 / 9, 8 / 9, 5 / 9)

"""
    _fem_axial_partial(L, a, b, w0, w1, w2) -> (N_A, N_B)

Axial end reactions of a bar of uniform `EA`, fixed axially at both ends, under

    w(x) = w0 + w1 τ + w2 τ²,    τ = (x - a) / (b - a)

on `[a, b]`: `N_A = ∫ w (L - x) / L dx` and `N_B = ∫ w x / L dx`. These are the
simple-span reactions, not the bending end shears `R_A`, `R_B`. The integrand
has degree at most 3, so three-point Gauss–Legendre is exact.
"""
function _fem_axial_partial(L::Real, a::Real, b::Real, w0::Real, w1::Real, w2::Real)
    ℓ = b - a
    (ℓ < 1e-12 || L < 1e-12) && return (0.0, 0.0)
    half = 0.5 * ℓ
    mid = 0.5 * (a + b)
    F = zero(promote_type(typeof(L), typeof(w0), typeof(w1), typeof(w2), Float64))
    Fx = F
    @inbounds for k in 1:3
        x = mid + half * _GAUSS3_ξ[k]
        τ = (x - a) / ℓ
        dw = _GAUSS3_W[k] * half * (w0 + w1 * τ + w2 * τ * τ)
        F += dw
        Fx += dw * x
    end
    N_B = Fx / L
    return (F - N_B, N_B)
end

"""
    fem_quadratic_segment(L, a, b, w0, w1, w2) -> (R_A, R_B, M_A, M_B)

Fixed-end forces for a load on `[a, b]` of a member of length `L` (metres,
newtons per metre):

    w(x) = w0 + w1 τ + w2 τ²,    τ = (x - a) / (b - a)

`R_A` and `R_B` are the end shears. `M_A` is counterclockwise at the start
and `M_B` clockwise at the end, the same sign convention as the uniform
partial-span forces above.

The integrands are polynomials of degree at most 5, so three-point
Gauss–Legendre is exact. `w1 == w2 == 0` is a uniform load.
"""
function fem_quadratic_segment(L::Float64, a::Float64, b::Float64,
                               w0::Float64, w1::Float64, w2::Float64)
    ℓ = b - a
    (ℓ < 1e-12 || L < 1e-12) && return (R_A=0.0, R_B=0.0, M_A=0.0, M_B=0.0)
    L2 = L^2
    L3 = L^3
    half = 0.5 * ℓ
    mid = 0.5 * (a + b)
    R_A = R_B = M_A = M_B = 0.0
    @inbounds for k in 1:3
        x = mid + half * _GAUSS3_ξ[k]
        τ = (x - a) / ℓ
        w = w0 + w1 * τ + w2 * τ * τ
        dw = _GAUSS3_W[k] * half * w
        R_A += dw * (L3 - 3 * L * x^2 + 2 * x^3) / L3
        R_B += dw * (3 * L * x^2 - 2 * x^3) / L3
        M_A += dw * (-(x * (L - x)^2) / L2)
        M_B += dw * (x^2 * (L - x) / L2)
    end
    return (R_A=R_A, R_B=R_B, M_A=M_A, M_B=M_B)
end

"""
Accumulate fixed-end forces for

    w(x) = w0 + w1 τ + w2 τ²,    τ = (x - a) / (b - a),    a = s_a L,  b = s_b L

into `fem`, with the same layout and direction factors as
[`_fem_linear_segment!`](@ref). A zero quadratic coefficient reproduces a
linear segment.
"""
function _fem_quadratic_segment!(fem::Vector{Float64},
                                 L::Float64, s_a::Float64, s_b::Float64,
                                 w0::Float64, w1::Float64, w2::Float64,
                                 px::Float64, py::Float64, pz::Float64)
    a = s_a * L
    b = s_b * L
    R = fem_quadratic_segment(L, a, b, w0, w1, w2)
    R_A = R.R_A
    R_B = R.R_B
    M_A = R.M_A
    M_B = R.M_B
    N_A, N_B = _fem_axial_partial(L, a, b, w0, w1, w2)
    @inbounds begin
        fem[1]  += px * N_A
        fem[7]  += px * N_B
        fem[2]  += py * R_A
        fem[8]  += py * R_B
        fem[6]  += -py * M_A
        fem[12] += -py * M_B
        fem[3]  += pz * R_A
        fem[9]  += pz * R_B
        fem[5]  += pz * M_A
        fem[11] += pz * M_B
    end
    return fem
end