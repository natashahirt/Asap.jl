#=
Material orientation of a shell section (`material_axis`, `reference_normal`)
=============================================================================

User decision 16 Dec 2026 (option a): the section's z is the element normal flipped to the
`reference_normal` side, its 1-axis is `material_axis` projected on the element plane, and
A, B, D, As are rotated into the element axes with the ply transformation
(`_element_section`; Material orientation in `ShellTri3`). No published worked example is
in the corpus (register A-494), so the checks are exactness and invariance properties and
closed forms (ENGINEERING JUDGMENT for the tolerances):

  (i)   an isotropic section gives results that do not depend on the axis (bitwise);
  (ii)  a laminate plate rotated rigidly, axis and reference normal rotated with it, gives
        the rotated displacements (in plane, and tilted out of the XY plane);
  (iii) a 0° orthotropic strip, axis along the strip or across it: membrane stretch and
        constant-moment bending against the closed forms 1/(E1·t), 1/(E2·t) and
        12/(E1·t³), 12/(E2·t³), on a mesh whose element x axes point in many directions;
  (iv)  the rotation and the side flip by hand (φ = 90°, the reflection σ = −1, and
        φ = 30° against the hand-checked Q̄ of test_shell_section);
  (v)   reversing the node order of every triangle (an unsymmetric angle-ply stack, so
        A₁₆ ≠ 0 and B ≠ 0) leaves displacements, resultants (as global tensors on the
        reference side) and derivatives (section seed and node seed) unchanged, and the
        node-seed tangent matches a central difference;
  plus the refusals, the seed check and the floor condensation path.
=#

using Test, Asap, LinearAlgebra, ForwardDiff
using Asap: ShellInternalForces   # internal (0067: not exported)

const _MO_PLIES = [
    (; t = 0.004, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ = π / 6, ρ = 1600.0, G13 = 5e9, G23 = 3.5e9),
    (; t = 0.004, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ = -π / 3, ρ = 1600.0, G13 = 5e9, G23 = 3.5e9),
    (; t = 0.006, E1 = 40e9, E2 = 8e9, G12 = 4e9, ν12 = 0.25, θ = 0.0, ρ = 1900.0)]
const _MO_SEC = _angle_ply_section(_MO_PLIES; offset = 0.001)       # unsymmetric: A₁₆, B ≠ 0

_mo_rot(axis, ang) = (k = normalize(collect(Float64, axis));
    K = [0 -k[3] k[2]; k[3] 0 -k[1]; -k[2] k[1] 0]; I(3) + sin(ang) * K + (1 - cos(ang)) * K * K)

"""Plate 1.0 × 0.8 m (5 × 4 quads, two triangles each), clamped at x = 0, rotated by `R`;
`reverse` lists every triangle's nodes the other way round."""
function _mo_plate(sec; R = Matrix(1.0I, 3, 3), reverse = false, axis = (1.0, 0.4, 0.0),
                   ref = (0.0, 0.0, 1.0), nodeshift = nothing)
    nx, ny = 5, 4
    shift(i, j) = (nodeshift !== nothing && (i, j) == (3, 3)) ? nodeshift : zeros(3)
    g = [Node(R * [1.0 * (i - 1) / nx, 0.8 * (j - 1) / ny, 0.0] + shift(i, j), i == 1 ? :fixed : :free)
         for i in 1:(nx + 1), j in 1:(ny + 1)]
    ax = axis === nothing ? nothing : Tuple(R * collect(axis))
    rf = Tuple(R * collect(ref))
    shells = ShellTri3[]
    for i in 1:nx, j in 1:ny
        a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
        tris = reverse ? ((a, c, b), (a, d, c)) : ((a, b, c), (a, c, d))
        for t in tris
            push!(shells, ShellTri3(t, sec; material_axis = ax, reference_normal = rf))
        end
    end
    loads = Asap.AbstractLoad[NodeForce(g[end, end], R * [300.0, -200.0, -150.0]),
                              NodeForce(g[end, 1], R * [-100.0, 250.0, 80.0]),
                              NodeForce(g[3, 4], R * [0.0, 0.0, -120.0])]
    m = Model(vec(g), shells, loads)
    Asap._first_order_state!(m, "test")
    return m, g, shells
end

_mo_u(m) = reduce(vcat, [n.displacement for n in m.nodes])

const _MO_Q = (:Nxx, :Nyy, :Nxy, :Mxx, :Myy, :Mxy, :Qxz, :Qyz)

function _mo_recover(m, shells, seeds = nothing)
    f = factor_stiffness(m)
    basis = [m.loads]
    U = solve(f, load_matrix(m, f, basis))
    rows = [RecoveryRow(q, e, 0, 0.0) for e in eachindex(shells) for q in _MO_Q]
    rm = recovery_map(m, f, rows, basis)
    D = demands!(zeros(length(rows), 1), rm, f, U)[:, 1]
    seeds === nothing && return U, D
    dU = displacement_tangent(m, f, U, basis, seeds)
    dD = demand_tangent(m, f, rm, U, dU, basis, seeds)
    return U, D, dU, dD
end

_rel(a, b) = norm(a - b) / norm(b)

@testset "shell material orientation" begin

    @testset "(i) isotropic: no axis needed, the axis changes nothing" begin
        iso = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 2400.0)
        u0 = _mo_u(_mo_plate(iso; axis = nothing)[1])
        @test _mo_u(_mo_plate(iso; axis = (1.0, 0.0, 0.0))[1]) == u0
        @test _mo_u(_mo_plate(iso; axis = (0.3, 1.0, 0.2))[1]) == u0
        # an isotropic stack with an offset (B = −e·A ≠ 0) needs the side, not the axis
        isoply = (; t = 0.2, E1 = 30e9, E2 = 30e9, G12 = 12.5e9, ν12 = 0.2, θ = 0.0, ρ = 2400.0)
        off = ShellSection([isoply]; offset = 0.03)
        @test !iszero(off.B)
        uo = _mo_u(_mo_plate(off; axis = nothing)[1])
        @test _mo_u(_mo_plate(off; axis = (0.3, 1.0, 0.0))[1]) == uo
        @test _rel(_mo_u(_mo_plate(off; axis = nothing, reverse = true)[1]), uo) < 1e-11
        # the side matters: the offset on the other side (reference −Z) is a different plate
        @test _rel(_mo_u(_mo_plate(off; axis = nothing, ref = (0.0, 0.0, -1.0))[1]), uo) > 1e-3
        # an isotropic wall (normal ⟂ the default reference) needs nothing
        n1, n2, n3 = Node([0.0, 0.0, 0.0], :free), Node([1.0, 0.0, 0.0], :free), Node([0.0, 0.0, 1.0], :free)
        @test (process!(ShellTri3((n1, n2, n3), iso)); true)
    end

    @testset "(ii) rigid rotation of plate, axis and reference normal" begin
        m0, g0, _ = _mo_plate(_MO_SEC)
        for R in (_mo_rot((0.0, 0.0, 1.0), 0.7), _mo_rot((1.0, 2.0, 3.0), 0.9))
            m1, g1, _ = _mo_plate(_MO_SEC; R = R)
            # Normwise over all DOFs. Measured (16 Dec 2026): 5.4e-13 (about Z) and 1.5e-11
            # (tilted) for this laminate; the isotropic plate of the same thickness, where
            # no orientation enters, gives 2.4e-12 and 1.3e-11: round-off of the rotated
            # geometry (single nodes reach 1e-9 where their displacement is small). A wrong
            # orientation changes u by more than 1e-2 (the axis check below).
            Ur = reduce(vcat, [[R * n.displacement[1:3]; R * n.displacement[4:6]] for n in g0])
            @test _rel(_mo_u(m1), Ur) < 1e-10
            # A-497: the output frame turns with the axis and reference normal, so every
            # resultant row is unchanged (same round-off as u)
            @test _rel(_mo_recover(m1, m1.shell_elements)[2], _mo_recover(m0, m0.shell_elements)[2]) < 1e-10
        end
        # a CLT-like wall: the plate stood up (plate x → global Z, y → X, z → Y), its axis
        # along Z, its reference normal horizontal (+Y): the same plate, the same rows
        Rw = [0.0 1.0 0.0; 0.0 0.0 1.0; 1.0 0.0 0.0]
        mf, _, shf = _mo_plate(_MO_SEC; axis = (1.0, 0.0, 0.0))
        mw, _, shw = _mo_plate(_MO_SEC; R = Rw, axis = (1.0, 0.0, 0.0))
        @test all(el -> el.material_axis == (0.0, 0.0, 1.0) && el.reference_normal == (0.0, 1.0, 0.0), shw)
        @test _rel(_mo_recover(mw, shw)[2], _mo_recover(mf, shf)[2]) < 1e-12
        # an axis given out of the plane projects: axis + k·normal is the same axis
        @test _rel(_mo_u(_mo_plate(_MO_SEC; axis = (1.0, 0.4, 0.7))[1]), _mo_u(m0)) < 1e-13
        # and the axis matters for this section
        @test _rel(_mo_u(_mo_plate(_MO_SEC; axis = (0.0, 1.0, 0.0))[1]), _mo_u(m0)) > 1e-2
    end

    @testset "(iii) 0° orthotropic strip: E1 along the axis, E2 across" begin
        E1, E2, t, L, b = 140e9, 10e9, 0.01, 2.0, 0.5
        ply = (; t = t, E1 = E1, E2 = E2, G12 = 5e9, ν12 = 0.3, θ = 0.0, ρ = 0.0)
        strip = ShellSection([ply])
        # mesh with element x axes in many directions: quads cut on alternating diagonals,
        # each triangle starting at a different corner
        function stripmodel(axis, load)
            nx, ny = 6, 3
            g = [Node([L * (i - 1) / nx, b * (j - 1) / ny, 0.0], :free) for i in 1:(nx + 1), j in 1:(ny + 1)]
            shells = ShellTri3[]
            for i in 1:nx, j in 1:ny
                a, bb, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
                tris = isodd(i + j) ? ((a, bb, c), (c, d, a)) : ((bb, c, d), (d, a, bb))
                append!(shells, [ShellTri3(tt, strip; material_axis = axis) for tt in tris])
            end
            loads = Asap.AbstractLoad[]
            if load === :stretch          # Nx = F/b, membrane only
                F = 1.0e5
                for n in g
                    n.dof = _with(n.dof, 3:6, false)
                end
                for j in 1:(ny + 1)
                    g[1, j].dof = _with(g[1, j].dof, 1, false)
                    push!(loads, NodeForce(g[end, j], [F / ny * ((j == 1 || j == ny + 1) ? 0.5 : 1.0), 0.0, 0.0]))
                end
                g[1, 1].dof = _with(g[1, 1].dof, 2, false)
            else                          # Mx = M/b per unit width, constant
                M = 2.0e2
                for n in g
                    n.dof = _with(n.dof, [1, 2, 6], false)
                end
                for j in 1:(ny + 1)
                    g[1, j].dof = _with(g[1, j].dof, 5, false)            # dw/dx = 0 at x = 0
                    push!(loads, NodeMoment(g[end, j], [0.0, M / ny * ((j == 1 || j == ny + 1) ? 0.5 : 1.0), 0.0]))
                end
                g[1, 1].dof = _with(g[1, 1].dof, 3:4, false)             # w and dw/dy at (0, 0)
                g[2, 1].dof = _with(g[2, 1].dof, 1, false)
            end
            m = Model(vec(g), shells, loads)
            Asap._first_order_state!(m, "test")
            return g
        end
        for (axis, E) in (((1.0, 0.0, 0.0), E1), ((0.0, 1.0, 0.0), E2))
            g = stripmodel(axis, :stretch)
            # u(L) = Nx·L·(A⁻¹)₁₁ = (F/b)·L/(E·t) for a single 0° ply along x (or across)
            @test all(isapprox(n.displacement[1], 1.0e5 / b * L / (E * t); rtol = 1e-9) for n in g[end, :])
            g = stripmodel(axis, :bend)
            # θ(L) = κx·L, κx = (D⁻¹)₁₁·Mx = 12·Mx/(E·t³)
            @test all(isapprox(abs(n.displacement[5]), 12 * (2.0e2 / b) / (E * t^3) * L; rtol = 1e-9) for n in g[end, :])
        end
    end

    @testset "(iv) the rotation and the side flip by hand" begin
        S = _MO_SEC
        mk(p3) = (e = ShellTri3((Node([0.0, 0.0, 0.0], :free), Node([1.0, 0.0, 0.0], :free), Node(p3, :free)), S;
                                material_axis = (0.0, 1.0, 0.0)); Asap.lcs!(e); e)
        # x̂ = X, normal +Z, axis Y: φ = 90°. new x = old y, new y = −old x:
        # A₁₁ ↔ A₂₂, A₁₂ and A₃₃ kept, A₁₃ = −A₂₃(old), A₂₃ = −A₁₃(old); As₁₁ ↔ As₂₂, As₁₂ → −As₁₂
        se = Asap._element_section(mk([0.0, 1.0, 0.0]), Asap._stored_axes(mk([0.0, 1.0, 0.0]))...)
        for (Me, M) in ((se.A, S.A), (se.B, S.B), (se.D, S.D))
            @test isapprox(Me, [M[2, 2] M[1, 2] -M[2, 3]; M[1, 2] M[1, 1] -M[1, 3]; -M[2, 3] -M[1, 3] M[3, 3]];
                           rtol = 1e-14, atol = 1e-15 * maximum(abs, M))
        end
        @test isapprox(se.As, [S.As[2, 2] -S.As[1, 2]; -S.As[1, 2] S.As[1, 1]]; rtol = 1e-14)
        # x̂ = X, element normal −Z (node 3 at −Y): σ = −1, oriented frame (X, Y, +Z), axis Y
        # again φ = 90° there; then the element's (y, z) = −(y′, z′): entries 13, 23 flip
        # in A and D, B flips as a whole besides, As₁₂ flips.
        e = mk([0.0, -1.0, 0.0])
        @test e.LCS[3] ≈ [0.0, 0.0, -1.0]
        sr = Asap._element_section(e, Asap._stored_axes(e)...)
        F3 = [1 1 -1; 1 1 -1; -1 -1 1]
        @test isapprox(sr.A, se.A .* F3; rtol = 1e-14, atol = 1e-15 * maximum(abs, S.A))
        @test isapprox(sr.D, se.D .* F3; rtol = 1e-14, atol = 1e-15 * maximum(abs, S.D))
        @test isapprox(sr.B, -(se.B .* F3); rtol = 1e-14, atol = 1e-15 * maximum(abs, S.B))
        @test isapprox(sr.As, se.As .* [1 -1; -1 1]; rtol = 1e-14)
        # φ = 30°: a 0° ply with its axis 30° from x̂ is the ply at θ = 30° with the axis on
        # x̂, whose Q̄ test_shell_section checks against hand values
        p0 = (; t = 0.01, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ = 0.0, ρ = 0.0)
        s0, s30 = ShellSection([p0]), _angle_ply_section([merge(p0, (; θ = π / 6))])
        e30 = ShellTri3((Node([0.0, 0.0, 0.0], :free), Node([1.0, 0.0, 0.0], :free), Node([0.0, 1.0, 0.0], :free)),
                        s0; material_axis = (cos(π / 6), sin(π / 6), 0.0))
        Asap.lcs!(e30)
        so = Asap._element_section(e30, Asap._stored_axes(e30)...)
        @test isapprox(so.A, s30.A; rtol = 1e-13)
        @test isapprox(so.D, s30.D; rtol = 1e-13)
        @test isapprox(so.As, s30.As; rtol = 1e-13)
    end

    @testset "(v) node order reversed on every triangle" begin
        alt = _angle_ply_section([merge(p, (; θ = p.θ + 0.4)) for p in _MO_PLIES]; offset = -0.002)
        mA, gA, shA = _mo_plate(_MO_SEC)
        mB, gB, shB = _mo_plate(_MO_SEC; reverse = true)
        @test any(el -> el.LCS[3][3] < 0, shB) && all(el -> el.LCS[3][3] > 0, shA)
        sec_seed(shells) = ParameterSeed(shells = [s => (; A = alt.A, B = alt.B, D = alt.D, As = alt.As) for s in shells])
        node_seed(g) = ParameterSeed(nodes = [g[3, 3] => (0.3, 1.0, 0.1)])
        UA, DA, dUA, dDA = _mo_recover(mA, shA, [sec_seed(shA), node_seed(gA)])
        UB, DB, dUB, dDB = _mo_recover(mB, shB, [sec_seed(shB), node_seed(gB)])
        @test _rel(UB, UA) < 1e-11
        # A-497: the resultants are in the material frame, so the reversed plate reports the
        # same numbers row for row, with no rotation by the reader
        @test _rel(DB, DA) < 1e-10
        # and they are the element-axis kernel rotated by the test's own formula
        @test _rel(reduce(vcat, (to_material_frame(el, el._Br * mB.u[el.globalID]) for el in shB)), DB) < 1e-12
        @test _rel(dUB[:, 1, 1], dUA[:, 1, 1]) < 1e-10                 # section seed
        @test _rel(dDB[:, 1, 1], dDA[:, 1, 1]) < 1e-10
        @test _rel(dUB[:, 1, 2], dUA[:, 1, 2]) < 1e-10                 # node seed (frames move)
        # node seed against a central difference of the rebuilt reversed model
        h = 1e-6
        fd(s) = (mm = _mo_plate(_MO_SEC; reverse = true, nodeshift = s .* [0.3, 1.0, 0.1])[1];
                 f = factor_stiffness(mm); solve(f, load_matrix(mm, f, [mm.loads]))[:, 1])
        @test _rel(dUB[:, 1, 2], (fd(h) - fd(-h)) / (2h)) < 1e-6
        # and the material-frame rows' node tangent (the frame moves with the node) vs FD
        fdD(s) = (mm = _mo_plate(_MO_SEC; reverse = true, nodeshift = s .* [0.3, 1.0, 0.1]);
                  _mo_recover(mm[1], mm[3])[2])
        @test _rel(dDB[:, 1, 2], (fdD(h) - fdD(-h)) / (2h)) < 1e-6
        # without the orientation the reversed plate is a different plate (the test can fail)
        @test _rel(_mo_u(_mo_plate(_MO_SEC; reverse = true, ref = (0.0, 0.0, -1.0))[1]), _mo_u(mA)) > 1e-3
    end

    @testset "refusals name the element" begin
        n1, n2 = Node([0.0, 0.0, 0.0], :free), Node([1.0, 0.0, 0.0], :free)
        flat = (n1, n2, Node([0.0, 1.0, 0.0], :free))
        @test_throws "needs a material_axis" process!(ShellTri3(flat, _MO_SEC))
        a05 = (sin(deg2rad(0.5)), 0.0, cos(deg2rad(0.5)))
        @test_throws "0.5° from the element normal" process!(ShellTri3(flat, _MO_SEC; material_axis = a05))
        a2 = (sin(deg2rad(2.0)), 0.0, cos(deg2rad(2.0)))
        @test (process!(ShellTri3(flat, _MO_SEC; material_axis = a2)); true)
        wall = (n1, n2, Node([0.0, 0.0, 1.0], :free))
        @test_throws "within 1° of perpendicular" process!(ShellTri3(wall, _MO_SEC; material_axis = (1.0, 0.0, 0.0)))
        @test (process!(ShellTri3(wall, _MO_SEC; material_axis = (1.0, 0.0, 0.0), reference_normal = (0.0, -1.0, 0.0))); true)
        @test_throws "reference_normal" ShellTri3(flat, _MO_SEC; reference_normal = (0.0, 0.0, 0.0))
        @test_throws "material_axis" ShellTri3(flat, _MO_SEC; material_axis = (NaN, 0.0, 0.0))
        # A-497, lazy frame: an isotropic wall with the defaults assembles and solves, and
        # only a resultant read refuses, naming the keyword; a wall in the YZ plane given
        # its side still refuses the default axis (global X is its normal) by name
        iso0 = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        Rw = [0.0 1.0 0.0; 0.0 0.0 1.0; 1.0 0.0 0.0]
        mw, _, shw = _mo_plate(iso0; R = Rw, axis = nothing, ref = (0.0, 0.0, 1.0))
        @test all(el -> el.reference_normal == (0.0, 1.0, 0.0), shw)       # Rw·Z = Y: crosses the wall
        w0 = _mo_plate(iso0; R = Rw, axis = nothing, ref = (0.0, 1.0, 0.0))  # Rw·ref = X: in the wall's plane
        @test norm(_mo_u(w0[1])) > 0                                        # solved
        @test_throws "Give a reference_normal" ShellInternalForces(w0[3][1], w0[1].u)
        @test_throws "Give a reference_normal" _mo_recover(w0[1], w0[3])
        yz = (Node([0.0, 0.0, 0.0], :free), Node([0.0, 1.0, 0.0], :free), Node([0.0, 0.0, 1.0], :free))
        for (i, nd) in enumerate(yz); nd.globalID = collect((6i - 5):6i); end   # not in a model
        e = ShellTri3(yz, iso0; reference_normal = (1.0, 0.0, 0.0)); process!(e)
        @test_throws "global X (the default material axis)" ShellInternalForces(e, zeros(18))
        e = ShellTri3(yz, iso0; reference_normal = (1.0, 0.0, 0.0), material_axis = (0.0, 0.0, 1.0)); process!(e)
        @test maximum(norm.(collect.(material_axes(e)) .- [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])) < 1e-15
        # an anisotropic seed on an isotropic element without an axis: refused, not dropped
        iso = ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0)
        m, g, sh = _mo_plate(iso; axis = nothing)
        f = factor_stiffness(m); U = solve(f, load_matrix(m, f, [m.loads]))
        aniso = ParameterSeed(shells = [s => (; A = _MO_SEC.A) for s in sh])
        @test_throws "needs a material_axis" displacement_tangent(m, f, U, [m.loads], [aniso])
    end

    @testset "mesher keywords and floor condensation" begin
        corners = [Node([x, y, 0.0], :pinned) for (x, y) in ((0.0, 0.0), (2.0, 0.0), (2.0, 1.5), (0.0, 1.5))]
        s0 = (; t = 0.01, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ = 0.0, ρ = 0.0)
        ortho = ShellSection([s0])
        sh = Shell(corners, ortho; target_edge_length = 0.5, edge_support_type = :pinned,
                   material_axis = (0.0, 1.0, 0.0))
        @test all(el -> el.material_axis == (0.0, 1.0, 0.0) && el.reference_normal == (0.0, 0.0, 1.0), sh)
        # floor: axis Y on the 0° ply = axis X on the 90° ply, and reversing the node order
        # of every triangle leaves S unchanged
        ret = corners
        fcY = condense_floor(floor_model(sh), ret; factor = 1.0)
        for el in sh
            el.section = ShellSection([merge(s0, (; θ = π / 2))]); el.material_axis = (1.0, 0.0, 0.0)
        end
        @test _rel(condense_floor(floor_model(sh), ret; factor = 1.0).S, fcY.S) < 1e-11
        for el in sh
            el.section = ortho; el.material_axis = (0.0, 1.0, 0.0)
        end
        rv = [ShellTri3((el.nodes[1], el.nodes[3], el.nodes[2]), ortho; material_axis = (0.0, 1.0, 0.0)) for el in sh]
        @test _rel(condense_floor(floor_model(rv), ret; factor = 1.0).S, fcY.S) < 1e-11
        # coordinate tangent of an anisotropic floor (the element axes move) vs FD
        function flr(dx)
            g = [Node([0.7 * (i - 1) + ((i, j) == (2, 2) ? dx : 0.0), 0.6 * (j - 1), 0.0], :free) for i in 1:4, j in 1:3]
            els = ShellTri3[]
            for i in 1:3, j in 1:2
                a, b, c, d = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
                push!(els, ShellTri3((a, b, c), ortho; material_axis = (1.0, 0.6, 0.0), membrane_only = true),
                      ShellTri3((a, c, d), ortho; material_axis = (1.0, 0.6, 0.0), membrane_only = true))
            end
            foreach(process!, els)
            return condense_floor(floor_model(els), [g[1, 1], g[4, 1], g[4, 3], g[1, 3]]; factor = 1.0), els, g
        end
        h = 1e-6
        Sp, Sm = flr(h)[1].S, flr(-h)[1].S
        fc, els, g = flr(0.0)
        dS = condense_floor_tangent(fc, els, [ParameterSeed(nodes = [g[2, 2] => (1.0, 0.0, 0.0)])])
        @test _rel(dS[1], (Sp - Sm) / (2h)) < 1e-6
    end
end
