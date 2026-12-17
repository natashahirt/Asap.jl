#=
Mass of eccentric members (Register A-16)
=========================================

An eccentric element is a member on the offset line tied to its nodes by rigid arms,
u_member = Te u_node (`eccentricity_transformation!`), with elastic stiffness
Rᵀ Teᵀ K_l Te R. Its mass is that of the same member: Rᵀ Teᵀ M_l Te R. Before A-16 the
mass was Rᵀ M_l R (mass on the node line, stiffness on the offset line).

Oracles (none restates Rᵀ Teᵀ M_l Te R):

(a) Explicit model. The same cantilever column built on the offset line. Per node the
    arm is the invertible map A = [I −[e]×; 0 I] (u_B = u_N + θ × e, θ_B = θ_N), so with
    T = blockdiag(A): K_ecc = Tᵀ K_explicit T and M_ecc = Tᵀ M_explicit T. The generalized
    eigenvalues of (K, M) are invariant under a congruence, and the mode shapes map as
    φ_N = T⁻¹ φ_B (u_N = u_B − θ × e), with the same mass normalisation φᵀMφ = 1. The
    base arm ends on a support, so the member's base end is fixed in both models. The
    only differences are rounding in assembly and in the dense eigensolve; the tolerance
    (1e-9 relative) is far above that (measured ≈ 1e-14) and far below the effect of the
    missing Te (measured in "dropping Te is visible": ≥ 1e-2 on ω₁).

(b) Closed forms from rigid-body kinematics.
    A point mass m rigidly attached at offset e from a node moves with
        v = u̇ + ω × e = [I  −[e]×] [u̇; ω],
    so its kinetic energy ½ m |v|² gives the nodal mass
        m [I, −[e]×; [e]×, [e]×ᵀ[e]×],   [e]×ᵀ[e]× = |e|² I − e eᵀ   (parallel-axis theorem):
    about any axis n ⊥ e the node picks up the rotational inertia m·|e|², about e itself 0.
    MASS_LUMPED is a point mass m = ρAL/2 at each member end plus the section rotary
    inertias ρ·I·L/2 (unchanged by the offset, θ_B = θ_N), so each node block of the
    global lumped mass must be exactly the matrix above (global e) plus R₃ᵀ diag(ρJL/2,
    ρIyL/2, ρIxL/2) R₃, and the two node blocks must not couple.
    MASS_CONSISTENT is exact for rigid-body motion (cubic Hermite and linear shape
    functions reproduce a linear transverse field, a constant rotation, a linear axial
    field), so for a rigid motion (v, ω) about a point O, u̇_i = v + ω × (x_i − O),
    θ̇_i = ω, the quadratic form must equal the rigid-body kinetic energy of the bar on the
    offset line:
        [m I, −m[c]×; m[c]×, J_c + m(|c|² I − c cᵀ)],  c = centroid − O,
        J_c = R₃ᵀ diag(ρ L J, ρ L Iy + m L²/12, ρ L Iz + m L²/12) R₃
    (local y bending uses Iz with θz, local z bending Iy with θy: K.jl, I3 = Iz, I2 = Iy;
    Asap's torsional mass uses the section's J, so J = Iz + Iy is used to make it the
    polar inertia of the section). ENGINEERING JUDGMENT: derived here from the kinetic
    energy of a rigid body; no published page.

(c) Zero eccentricity: bitwise the node-line form R' * M_l * R for all three mass types.

Axial offsets (e_start_f1, e_end_f1 ≠ 0) throw, as geometric stiffness and member loads
do (A-46, A-41(d)); the stiffness still accepts them.
=#

using Test
using Asap
using LinearAlgebra

const _EM_ρ = 7850.0                                              # kg/m³
const _EM_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 6e-5, J = 1.6e-4, ρ = _EM_ρ)  # SI; J = Iz + Iy
const _EM_L = 4.0                     # m, column height
const _EM_NE = 3                      # elements along the column
const _EM_ECC = (0.0, 0.0, 0.3, -0.2) # m: transverse offsets (local y, local z)

_em_skew(e) = [0.0 -e[3] e[2]; e[3] 0.0 -e[1]; -e[2] e[1] 0.0]   # [e]× a = e × a
_em_rel(a, b) = norm(a - b) / norm(b)

"""Cantilever column along global Z on the node line, every element offset by `ecc`."""
function _em_eccentric(ecc = _EM_ECC; M = Model)
    n = [Node([0.0, 0.0, _EM_L * i / _EM_NE], i == 0 ? :fixed : :free) for i in 0:_EM_NE]
    els = Element[Element(n[i], n[i + 1], _EM_SEC; eccentricity = ecc) for i in 1:_EM_NE]
    m = M(n, els, Asap.AbstractLoad[NodeForce(n[end], [0.0, 0.0, -1.0])])
    process!(m)
    return m, n
end

"""The global offset vector (m) of an element's member line: e₂·y + e₃·z (local axes)."""
_em_offset(el) = el.eccentricity[3] .* collect(el.LCS[2]) .+ el.eccentricity[4] .* collect(el.LCS[3])

"""The same column built on the offset line `eg`."""
function _em_explicit(eg; M = Model)
    n = [Node(collect([0.0, 0.0, _EM_L * i / _EM_NE] .+ eg), i == 0 ? :fixed : :free) for i in 0:_EM_NE]
    els = Element[Element(n[i], n[i + 1], _EM_SEC) for i in 1:_EM_NE]
    m = M(n, els, Asap.AbstractLoad[NodeForce(n[end], [0.0, 0.0, -1.0])])
    process!(m)
    return m, n
end

"""Node-line mode shape (6 per node) from the member-line one: u_N = u_B − θ × e."""
function _em_to_node_line(φ, nodes, eg)
    out = Float64[]
    for nd in nodes
        g = nd.globalID
        append!(out, φ[g[1:3]] .- cross(φ[g[4:6]], eg), φ[g[4:6]])
    end
    return out
end

"""Rigid-motion map B (12×6): the element's nodal velocities for (v, ω) about `O`."""
function _em_rigid_B(el, O)
    B = zeros(12, 6)
    for (k, x) in ((0, el.nodeStart.position), (6, el.nodeEnd.position))
        r = collect(x) .- O
        B[k+1:k+3, 1:3] = I(3)
        B[k+1:k+3, 4:6] = -_em_skew(r)          # ω × r = −[r]× ω
        B[k+4:k+6, 4:6] = I(3)
    end
    return B
end

@testset "Eccentric mass (A-16)" begin
    m0, _ = _em_eccentric()
    eg = _em_offset(m0.frame_elements[1])
    @test norm(eg) ≈ hypot(_EM_ECC[3], _EM_ECC[4])
    @test abs(eg[3]) < 1e-12                       # transverse offset of a vertical column
    @test all(_em_offset(el) ≈ eg for el in m0.frame_elements)

    @testset "(a) modal: equals the column built on the offset line ($M, $type)" for
            M in (Model,), type in (MASS_CONSISTENT, MASS_LUMPED)
        mA, nA = _em_eccentric(; M = M)
        mB, nB = _em_explicit(eg; M = M)
        nm = 8
        rA = modal_analysis(mA; n_modes = nm, mass_type = type)
        rB = modal_analysis(mB; n_modes = nm, mass_type = type)
        @test rA.n_modes == rB.n_modes == nm
        dω = _em_rel(rA.omegas, rB.omegas)
        println("A-16 (a) $M $type: ω rel. diff vs explicit offset model = ", dω,
                "; ω₁..₃ = ", round.(rA.omegas[1:3]; sigdigits = 8))
        @test dω <= 1e-9
        # Mode shapes (mass-normalised in both) map by u_N = u_B − θ × e, up to sign;
        # checked on the free nodes for the well-separated modes 1..4.
        for k in 1:4
            φA = vcat((rA.mode_shapes[nd.globalID, k] for nd in nA[2:end])...)
            φB = _em_to_node_line(rB.mode_shapes[:, k], nB[2:end], eg)
            s = sign(dot(φA, φB))
            @test _em_rel(φA, s .* φB) <= 1e-7
        end
    end

    @testset "(a) assembled mass is the congruence of the explicit model's (Tᵀ M_B T)" begin
        for type in (MASS_CONSISTENT, MASS_CONSISTENT_NO_ROTATION, MASS_LUMPED)
            mA, nA = _em_eccentric()
            mB, nB = _em_explicit(eg)
            MA = Matrix(assemble_mass_matrix(mA; type = type))
            MB = Matrix(assemble_mass_matrix(mB; type = type))
            # T maps node-line DOFs of A to member-line DOFs of B (node k ↔ node k).
            T = zeros(mB.nDOFs, mA.nDOFs)
            for k in eachindex(nA)
                gA, gB = nA[k].globalID, nB[k].globalID
                T[gB, gA] = [I(3) -_em_skew(eg); zeros(3, 3) I(3)]
            end
            @test norm(MA - T' * MB * T) <= 1e-12 * norm(MB)
        end
    end

    @testset "(b) lumped: parallel-axis nodal mass, m(|e|²I − eeᵀ) and ±m[e]×" begin
        n1 = Node([0.0, 0.0, 0.0], :free); n2 = Node([3.0, 1.0, 2.0], :free)
        el = Element(n1, n2, _EM_SEC; eccentricity = (0.0, 0.0, 0.25, -0.4))
        m = Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])])
        process!(m)
        e = _em_offset(el)
        L = el.length
        mh = _EM_ρ * _EM_SEC.A * L / 2                       # kg, point mass per end
        R3 = el.R[1:3, 1:3]
        Jrot = R3' * Diagonal([_EM_ρ * _EM_SEC.J * L / 2, _EM_ρ * _EM_SEC.Iy * L / 2,
                                _EM_ρ * _EM_SEC.Iz * L / 2]) * R3
        Mnode = [mh * I(3) -mh * _em_skew(e); mh * _em_skew(e) mh * (dot(e, e) * I(3) - e * e') + Jrot]
        Mg = global_mass(el; type = MASS_LUMPED)
        @test norm(Mg[1:6, 1:6] - Mnode) <= 1e-13 * norm(Mnode)
        @test norm(Mg[7:12, 7:12] - Mnode) <= 1e-13 * norm(Mnode)
        @test norm(Mg[1:6, 7:12]) <= 1e-13 * norm(Mnode)
        # m·e² about the axes normal to e: the member axis and e × axis.
        x = collect(el.LCS[1]); n⊥ = normalize(cross(e, x))
        for a in (x, n⊥)
            @test dot(a, Mg[4:6, 4:6] * a) - dot(a, Jrot * a) ≈ mh * dot(e, e) rtol = 1e-12
        end
        @test dot(normalize(e), (Mg[4:6, 4:6] - Jrot) * normalize(e)) ≈ 0 atol = 1e-12 * mh * dot(e, e)
    end

    @testset "(b) rigid-body kinetic energy of the offset bar ($type)" for
            type in (MASS_CONSISTENT, MASS_LUMPED)
        n1 = Node([0.0, 0.0, 0.0], :free); n2 = Node([3.0, 1.0, 2.0], :free)
        el = Element(n1, n2, _EM_SEC; eccentricity = (0.0, 0.0, 0.25, -0.4))
        m = Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])])
        process!(m)
        e = _em_offset(el)
        L = el.length
        mt = _EM_ρ * _EM_SEC.A * L
        R3 = el.R[1:3, 1:3]
        sec = _EM_SEC
        for O in ([0.0, 0.0, 0.0], [1.0, -2.0, 0.5])
            xs, xe = collect(n1.position) .+ e .- O, collect(n2.position) .+ e .- O
            if type == MASS_CONSISTENT       # continuous bar: centroid + J_c
                c = (xs .+ xe) ./ 2
                Jc = R3' * Diagonal([_EM_ρ * L * sec.J, _EM_ρ * L * sec.Iy + mt * L^2 / 12,
                                      _EM_ρ * L * sec.Iz + mt * L^2 / 12]) * R3
                Jo = Jc + mt * (dot(c, c) * I(3) - c * c')
            else                             # two point masses + section rotary inertia
                c = (xs .+ xe) ./ 2
                Jo = R3' * Diagonal([_EM_ρ * L * sec.J, _EM_ρ * L * sec.Iy, _EM_ρ * L * sec.Iz]) * R3 +
                     sum(mt / 2 * (dot(r, r) * I(3) - r * r') for r in (xs, xe))
            end
            Mrb = [mt * I(3) -mt * _em_skew(c); mt * _em_skew(c) Jo]
            B = _em_rigid_B(el, O)
            @test norm(B' * global_mass(el; type = type) * B - Mrb) <= 1e-12 * norm(Mrb)
        end
    end

    @testset "(c) zero eccentricity: bitwise the node-line form" begin
        for ecc in ((0.0, 0.0, 0.0, 0.0), nothing)
            n1 = Node([0.0, 0.0, 0.0], :free); n2 = Node([3.0, 1.0, 2.0], :free)
            el = ecc === nothing ? Element(n1, n2, _EM_SEC) : Element(n1, n2, _EM_SEC; eccentricity = ecc)
            m = Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, [0.0, 0.0, -1.0])])
            process!(m)
            @test !has_eccentricity(el)
            for type in (MASS_CONSISTENT, MASS_CONSISTENT_NO_ROTATION, MASS_LUMPED)
                Ml = local_mass(el; type = type)
                @test global_mass(el; type = type) == el.R' * Ml * el.R
                @test global_mass!(el, zeros(12, 12); type = type) == global_mass(el; type = type)
            end
        end
    end

    @testset "dropping Te is visible" begin
        # Node-line mass with member-line stiffness (the pre-A-16 form) moves ω₁ by more
        # than 1e-2 on this column, so the 1e-9 comparison in (a) cannot pass without Te.
        mA, _ = _em_eccentric()
        rA = modal_analysis(mA; n_modes = 4, mass_type = MASS_CONSISTENT)
        K = Matrix(mA.S)[mA.freeDOFs, mA.freeDOFs]
        Mn = zeros(mA.nDOFs, mA.nDOFs)
        for el in mA.frame_elements
            g = el.globalID
            Mn[g, g] .+= el.R' * local_mass(el; type = MASS_CONSISTENT) * el.R
        end
        Mn = Mn[mA.freeDOFs, mA.freeDOFs]
        λ = eigen(Symmetric(0.5 * (K + K')), Symmetric(0.5 * (Mn + Mn'))).values
        ω_node_line = sqrt(minimum(λ[λ .> 1e-10]))
        d = abs(ω_node_line / rA.omegas[1] - 1)
        println("A-16 dropping Te: ω₁ node-line mass / member-line mass − 1 = ", d)
        @test d >= 1e-2
    end

    @testset "axial offsets throw (not defined, A-41(d); C-9)" begin
        @test_throws ArgumentError _em_eccentric((0.1, 0.0, 0.0, 0.2))   # at construction
        # Set on the field of a processed model: every mass path refuses it.
        function axial!(ecc)
            m, n = _em_eccentric((0.0, 0.0, 0.0, 0.2))
            foreach(el -> (el.eccentricity = ecc), m.frame_elements)
            return m, n
        end
        m1, _ = axial!((0.1, 0.0, 0.0, 0.2))
        @test_throws ArgumentError global_mass(m1.frame_elements[1])
        @test_throws ArgumentError global_mass!(m1.frame_elements[1], zeros(12, 12))
        @test_throws ArgumentError assemble_mass_matrix(m1)
        @test_throws ArgumentError modal_analysis(m1)
        m2, _ = axial!((0.0, -0.1, 0.0, 0.0))
        @test_throws ArgumentError modal_analysis(m2; mass_type = MASS_LUMPED)
        @test_throws ArgumentError assemble_mass_matrix(m2)
    end
end
