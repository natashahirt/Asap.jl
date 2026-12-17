#=
Geometric stiffness of eccentric members (Register A-46, A-8 piece 1d)
======================================================================

An eccentric element is a member on the offset line tied to its nodes by rigid arms,
u_member = Te u_node, with elastic stiffness Rᵀ Teᵀ K_l Te R. Its geometric stiffness is
Rᵀ Teᵀ K_G,l Te R. Oracle: the same column built explicitly on the offset line.

Equivalence (exact in exact arithmetic). Per node the arm is the invertible map
A = [I −[e]×; 0 I] (u_B = u_N + θ × e, θ_B = θ_N), so with T = blockdiag(A):
K_ecc = Tᵀ K_explicit T and K_G,ecc = Tᵀ K_G,explicit T, the axial forces being equal
(row 1 of Te is the unit row). Then
- static and P-Δ: (Tᵀ K T) u_N = F_N  ⇔  K (T u_N) = T⁻ᵀ F_N, i.e. the explicit model
  under the node loads moved to the member line (force F, moment −e × F) has
  u_B = T u_N, and u_N = u_B − θ × e;
- buckling: the generalized eigenvalues of (K, K_G) are invariant under the congruence.
The only differences are rounding, amplified by the conditioning of K + K_G; the
tolerances below (1e-9 relative) are well above that (measured ≤ 1e-13) and far below
the effect of the missing Te (measured in the "dropping Te" testset: ≥ 1e-3).

The explicit model's base arm ends on a support, so its member end is a support; its top
arm carries only the loads, so it is applied as the moved loads (the P-Δ and buckling
solvers take no links). A third model ties the load node to the member end with a
RigidLink and runs one (S + K_G) solve on the pure path, so the arm itself is also
checked against the rigid-link kinematics (rigidlink.jl), not only against hand statics.
=#

using Test
using Asap
using LinearAlgebra

const _EK_SEC = Section(; A = 0.01, E = 200e9, G = 77e9, Iz = 1e-4, Iy = 6e-5, J = 1e-5, ρ = 7850.0)   # SI: m², Pa, Pa, m⁴, m⁴, m⁴
const _EK_L = 4.0            # m, column height
const _EK_NE = 3             # elements along the column
const _EK_ECC = (0.0, 0.0, 0.3, -0.2)   # m: transverse offsets (local y, local z)
const _EK_F = [3.0e3, 2.0e3, -200.0e3]  # N at the top: lateral X, Y and axial compression

"""Column along global Z on the node line, every element offset by `ecc`."""
function _ek_eccentric(ecc = _EK_ECC)
    n = [Node([0.0, 0.0, _EK_L * i / _EK_NE], i == 0 ? :fixed : :free) for i in 0:_EK_NE]
    els = Element[Element(n[i], n[i + 1], _EK_SEC; eccentricity = ecc) for i in 1:_EK_NE]
    return Model(n, els, Asap.AbstractLoad[NodeForce(n[end], _EK_F)]), n
end

"""The global offset vector (m) of the eccentric column's member line."""
function _ek_offset(m)
    process!(m)
    el = m.frame_elements[1]
    y, z = el.LCS[2], el.LCS[3]
    return _EK_ECC[3] .* collect(y) .+ _EK_ECC[4] .* collect(z)
end

"""The same column built on the offset line `eg`; the top node's loads moved there."""
function _ek_explicit(eg)
    n = [Node(collect([0.0, 0.0, _EK_L * i / _EK_NE] .+ eg), i == 0 ? :fixed : :free) for i in 0:_EK_NE]
    els = Element[Element(n[i], n[i + 1], _EK_SEC) for i in 1:_EK_NE]
    M = cross(-eg, _EK_F)                      # moment of F about the member end
    return Model(n, els, Asap.AbstractLoad[NodeForce(n[end], _EK_F), NodeMoment(n[end], M)]), n
end

"""Node-line displacements (6 per node) recovered from the member-line ones: u_N = u_B − θ × e."""
function _ek_to_node_line(u, nodes, eg)
    out = Float64[]
    for nd in nodes
        g = nd.globalID
        uB = u[g[1:3]]; θ = u[g[4:6]]
        append!(out, uB .- cross(θ, eg), θ)
    end
    return out
end

_ek_rel(a, b) = norm(a - b) / norm(b)

@testset "Eccentric geometric stiffness (A-46)" begin
    mA, nA = _ek_eccentric()
    eg = _ek_offset(mA)
    @test norm(eg) ≈ hypot(_EK_ECC[3], _EK_ECC[4])
    @test abs(eg[3]) < 1e-12                       # a transverse offset of a vertical column

    @testset "P-Δ displacements equal the explicit offset model" begin
        mA, nA = _ek_eccentric()
        mB, nB = _ek_explicit(_ek_offset(mA))
        rA = solve_pdelta!(mA; max_iter = 50, tol = 1e-13)
        rB = solve_pdelta!(mB; max_iter = 50, tol = 1e-13)
        @test rA.converged && rB.converged
        @test rA.iterations == rB.iterations
        uA = vcat((mA.u[nd.globalID] for nd in nA)...)
        uB = _ek_to_node_line(mB.u, nB, _ek_offset(mA))
        @test _ek_rel(uA, uB) <= 1e-9
        # The second-order effect is present (not the first-order answer).
        @test rA.amplification > 1.01
    end

    @testset "buckling load factors equal the explicit offset model" begin
        mA, _ = _ek_eccentric()
        mB, _ = _ek_explicit(_ek_offset(mA))
        bA = solve_buckling!(mA; n = 4)
        bB = solve_buckling!(mB; n = 4)
        @test bA.n_modes == bB.n_modes >= 2
        @test _ek_rel(bA.load_factors, bB.load_factors) <= 1e-9
    end

    @testset "one (S + K_G) solve equals a RigidLink offset model (geometric_stiffness(el, P))" begin
        P = _EK_F[3]                                 # N, axial force (tension positive): −200 kN
        mA, nA = _ek_eccentric()
        eg = _ek_offset(mA)
        # Load node on the node line, tied as a slave to the member's top end.
        nB = [Node(collect([0.0, 0.0, _EK_L * i / _EK_NE] .+ eg), i == 0 ? :fixed : :free) for i in 0:_EK_NE]
        top = Node([0.0, 0.0, _EK_L], :free)
        elsC = Element[Element(nB[i], nB[i + 1], _EK_SEC) for i in 1:_EK_NE]
        mC = Model(vcat(nB, top), elsC, Asap.AbstractLoad[NodeForce(top, _EK_F)])
        process!(mC)
        links = [RigidLink(nB[end], top)]
        function kg(m, els)
            K = zeros(m.nDOFs, m.nDOFs)
            for el in els
                g = el.globalID
                K[g, g] .+= geometric_stiffness(el, P)
            end
            return K
        end
        fA = factor_stiffness(mA; geometric_stiffness = kg(mA, mA.frame_elements))
        uA = full_displacements(fA, reshape(solve(fA, load_matrix(mA, fA, [mA.loads])), :, 1))[:, 1]
        fC = factor_stiffness(mC; links = links, geometric_stiffness = kg(mC, mC.frame_elements))
        uC = full_displacements(fC, reshape(solve(fC, load_matrix(mC, fC, [mC.loads])), :, 1))[:, 1]
        @test _ek_rel(uA[nA[end].globalID], uC[top.globalID]) <= 1e-9
        for k in 2:_EK_NE                            # interior nodes: u_N = u_B − θ × e
            @test _ek_rel(uA[nA[k].globalID], _ek_to_node_line(uC, [nB[k]], eg)) <= 1e-9
        end
    end

    @testset "dropping Te is visible" begin
        # The node-line form (Rᵀ K_G,l R) differs from the member-line form by more than
        # 1e-3 on this column, so the 1e-9 comparisons above cannot pass without Te.
        mA, _ = _ek_eccentric()
        solve!(mA)
        el = mA.frame_elements[end]
        Kn = el.R' * local_geometric_stiffness(FixedFixed, el.length, Asap._element_axial_force(el.forces), Asap._frame_EI(el), Asap._shear_params(el)) * el.R
        Km = geometric_stiffness(el)
        @test norm(Km - Kn) >= 1e-3 * norm(Kn)
    end

    @testset "zero eccentricity: bitwise the node-line form" begin
        m0, _ = _ek_eccentric((0.0, 0.0, 0.0, 0.0))
        solve!(m0)
        for el in m0.frame_elements
            @test !has_eccentricity(el)
            Kl = local_geometric_stiffness(FixedFixed, el.length, Asap._element_axial_force(el.forces), Asap._frame_EI(el), Asap._shear_params(el))
            @test geometric_stiffness(el) == el.R' * Kl * el.R
            @test geometric_stiffness(el, -1.5e5) ==
                  el.R' * local_geometric_stiffness(FixedFixed, el.length, -1.5e5, Asap._frame_EI(el), Asap._shear_params(el)) * el.R
        end
    end

    @testset "axial offsets throw (not defined, A-41(d); C-9)" begin
        @test_throws ArgumentError _ek_eccentric((0.1, 0.0, 0.0, 0.2))   # at construction
        # Set on the field of a solved model: every geometric-stiffness path refuses it.
        m1, _ = _ek_eccentric((0.0, 0.0, 0.0, 0.2))
        solve!(m1)
        foreach(el -> (el.eccentricity = (0.1, 0.0, 0.0, 0.2)), m1.frame_elements)
        @test_throws ArgumentError geometric_stiffness(m1.frame_elements[1])
        @test_throws ArgumentError geometric_stiffness(m1.frame_elements[1], -1.0e5)
        @test_throws ArgumentError assemble_geometric_stiffness(m1)
        @test_throws ArgumentError solve_buckling!(m1)
        m2, _ = _ek_eccentric()
        foreach(el -> (el.eccentricity = (0.0, -0.1, 0.0, 0.0)), m2.frame_elements)
        @test_throws ArgumentError solve_pdelta!(m2)
    end
end
