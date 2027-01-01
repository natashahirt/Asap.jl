# wall_panel: the vertical wall-panel mesher (M3 spec G-1; port of legacy wall_mesh.jl).
# T-1a node lines present and shared by identity; T-1b the output frame (sign of N_xy);
# T-1c CST convergence at the candidate production density (decision S5 pending).

using Test
using Asap

@testset "wall_panel (M3 G-1)" begin
    sec = ShellSection(; t = 0.3, E = 30.0e9, ν = 0.2, ρ = 0.0)
    levels = [0.0, 3.5, 7.0, 10.5]

    """
    Hold the out-of-plane translation of the off-level nodes of panel `p`'s end line `i`
    (1 or size(p.grid, 1)): a free wall end that no other panel engages (the mesher leaves end
    lines free for a junction).
    """
    function hold_end!(p, i, levels)
        along_x = p.grid[1, 1].position[2] == p.grid[end, 1].position[2]
        for n in p.grid[i, :]
            n.position[3] in levels && continue
            n.dof = along_x ? (true, false, true, false, false, false) : (false, true, true, false, false, false)
        end
    end

    "Node objects of a set of shells, by identity."
    nodeset(shells) = Set(objectid(n) for sh in shells for n in sh.nodes)

    """
    Model of panels `ps`: base lines fixed, each floor line of every panel tied to one master
    per level by `diaphragm_links`; `mdofs` the masters' DOFs. Returns (model, masters).
    """
    function tied_model(ps, levels; mdofs = (true, true, false, false, false, true), xy = (0.0, 0.0),
                        floors = [reduce(vcat, [p.floors[k] for p in ps]) for k in 1:(length(levels) - 1)])
        nodes = unique(n for p in ps for n in p.grid)
        for p in ps, n in p.base
            n.dof = (false, false, false, false, false, false)
        end
        masters = [Node([xy[1], xy[2], zl], mdofs; id = :master) for zl in levels[2:end]]
        model = Model([nodes; masters], reduce(vcat, [p.shells for p in ps]), AbstractLoad[])
        process!(model)
        for (m, fl) in zip(masters, floors)
            append!(model.links, diaphragm_links(model, m, unique(fl)))
        end
        update!(model; values_only = true)
        return model, masters
    end

    @testset "grid, frame and floor lines" begin
        p = wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 4, rows = 2)
        @test p.s == [0.0, 1.5, 3.0, 4.5, 6.0]
        @test p.z == [0.0, 1.75, 3.5, 5.25, 7.0, 8.75, 10.5]
        @test size(p.grid) == (5, 7)
        @test length(p.shells) == 2 * 4 * 6
        @test all(sh -> sh.id === :wall, p.shells)
        # every node of the mesh at a level elevation is on that floor line, and only those
        allnodes = unique(n for sh in p.shells for n in sh.nodes)
        @test length(allnodes) == 35
        for (k, zl) in enumerate(levels[2:end])
            on = Set(objectid(n) for n in allnodes if n.position[3] == zl)
            @test length(p.floors[k]) == 5
            @test Set(objectid.(p.floors[k])) == on
        end
        @test Set(objectid.(p.base)) == Set(objectid(n) for n in allnodes if n.position[3] == 0.0)
        # positions
        for j in 1:7, i in 1:5
            @test p.grid[i, j].position == (p.s[i], 0.0, p.z[j])
        end
        # frame: x along e₁, y = +Z, for the wall along +X and the one along −Y
        for (a, b, e1) in (((0.0, 0.0), (6.0, 0.0), (1.0, 0.0, 0.0)), ((2.0, 5.0), (2.0, 1.0), (0.0, -1.0, 0.0)))
            q = wall_panel(a, b, levels, sec; divisions = 2, rows = 1)
            process!.(q.shells)
            for sh in q.shells
                ax = material_axes(sh)
                @test collect(ax[1]) ≈ collect(e1) atol = 1e-14
                @test collect(ax[2]) ≈ [0.0, 0.0, 1.0] atol = 1e-14
            end
        end
        # DOFs of created nodes: interior holds u_y and rotations; end lines keep u_y free,
        # floor lines u_y and θz
        @test p.grid[2, 2].dof == (true, false, true, false, false, false)   # interior
        @test p.grid[2, 3].dof == (true, true, true, false, false, true)     # floor line
        @test p.grid[1, 2].dof == (true, true, true, false, false, false)    # end line
        q = wall_panel((1.0, 0.0), (1.0, 6.0), levels, sec; divisions = 4, rows = 2)
        @test q.grid[2, 2].dof == (false, true, true, false, false, false)   # a wall along Y holds u_x
        # lines: a prescribed station, and the equal-division station near it dropped
        r = wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 4, rows = 2, lines = [2.0])
        @test r.s == [0.0, 2.0, 3.0, 4.5, 6.0]
        @test r.grid[2, 2].dof == (true, true, true, false, false, false)
        # refusals
        @test_throws ArgumentError wall_panel((0.0, 0.0), (0.0, 0.0), levels, sec; divisions = 2, rows = 1)
        @test_throws ArgumentError wall_panel((0.0, 0.0), (6.0, 0.0), [0.0, 3.0, 3.0], sec; divisions = 2, rows = 1)
        @test_throws ArgumentError wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 0, rows = 1)
        @test_throws ArgumentError wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 2, rows = 1, lines = [6.0])
        @test_throws ArgumentError wall_panel((0.0, 0.0), (6.0, 3.0), levels, sec; divisions = 2, rows = 2)   # skewed
        # rule 5 holds with no interior node at all (critic G-1: checked up front)
        @test_throws ArgumentError wall_panel((0.0, 0.0), (6.0, 3.0), levels, sec; divisions = 1, rows = 1)
        # a passed node keeps its own DOFs (rule 4: a frame end attaches there)
        odd = (true, false, true, true, false, true)
        line = [Node([6.0, 0.0, zz], odd; id = :given) for zz in p.z]
        pg = wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 4, rows = 2, nodes = line)
        @test all(j -> pg.grid[end, j] === line[j] && line[j].dof == odd, 1:7)
    end

    # T-1a: two panels at a junction share every junction node, by count and identity
    @testset "T-1a: junction nodes shared by identity" begin
        a = wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 4, rows = 2)
        b = wall_panel((6.0, 0.0), (6.0, 4.0), levels, sec; divisions = 4, rows = 2, nodes = a.grid[end, :])
        shared = intersect(nodeset(a.shells), nodeset(b.shells))
        @test length(shared) == length(a.z) == 7
        @test all(j -> b.grid[1, j] === a.grid[end, j], 1:7)
        @test Set(objectid.(a.grid[end, :])) == shared
        # a T: the web meets the flange at a prescribed line
        f = wall_panel((0.0, 4.0), (6.0, 4.0), levels, sec; divisions = 4, rows = 2, lines = [2.5])
        i = findfirst(==(2.5), f.s)
        w = wall_panel((2.5, 4.0), (2.5, 0.0), levels, sec; divisions = 3, rows = 2, nodes = f.grid[i, :])
        @test length(intersect(nodeset(f.shells), nodeset(w.shells))) == 7
        @test all(j -> w.grid[1, j] === f.grid[i, j], 1:7)
        # a partial junction is refused, naming the station: one level node left out (the
        # diaphragm would tie u_x, u_y, θz of the duplicate and hide the vertical split), or an
        # intermediate one
        for k in (3, 2)
            part = a.grid[end, setdiff(1:7, k)]
            @test_throws ArgumentError wall_panel((6.0, 0.0), (6.0, 4.0), levels, sec; divisions = 4, rows = 2, nodes = part)
        end
        @test_throws ArgumentError wall_panel((0.0, 4.0), (6.0, 4.0), levels, sec; divisions = 4, rows = 2, lines = [2.5],
                                              nodes = w.grid[1, 1:6])
        # a given node 1 mm off the junction line is refused, not merged or duplicated
        off = [Node([n.position[1], n.position[2] + 1e-3, n.position[3]], n.dof) for n in a.grid[end, :]]
        @test_throws ArgumentError wall_panel((6.0, 0.0), (6.0, 4.0), levels, sec; divisions = 4, rows = 2, nodes = off)
        # two given nodes at one station are refused
        @test_throws ArgumentError wall_panel((6.0, 0.0), (6.0, 4.0), levels, sec; divisions = 4, rows = 2,
                                              nodes = [a.grid[end, 2], Node(collect(a.grid[end, 2].position), :free)])
        # the L solves as one structure: under a master load along Y, the flange along Y carries it
        # and the web along X carries none of it in shear, which needs the shared corner line
        # (an open L has no torsional stiffness from membranes: the masters hold θz)
        hold_end!(a, 1, levels)
        hold_end!(b, size(b.grid, 1), levels)
        model, ms = tied_model([a, b], levels; xy = (3.0, 2.0), mdofs = (true, true, false, false, false, false))
        f0 = factor_stiffness(model)
        basis = [AbstractLoad[NodeForce(ms[end], [0.0, 1.0e6, 0.0])]]
        U = solve(f0, load_matrix(model, f0, basis))
        @test (check_equilibrium(model, f0, U, basis); true)
    end

    # Omitting one intermediate floor-line node from the ties leaves it a mechanism: the
    # floor lines the mesher returns are what the model needs (spec §1.1 rule 3)
    @testset "an omitted floor-line node fails" begin
        p = wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 4, rows = 2)
        hold_end!(p, 1, levels); hold_end!(p, 5, levels)
        planar = (true, false, false, false, false, false)
        model, _ = tied_model([p], levels; mdofs = planar, xy = (3.0, 0.0))
        @test factor_stiffness(model) isa StiffnessFactor
        p2 = wall_panel((0.0, 0.0), (6.0, 0.0), levels, sec; divisions = 4, rows = 2)
        hold_end!(p2, 1, levels); hold_end!(p2, 5, levels)
        fl = [copy(f) for f in p2.floors]
        deleteat!(fl[2], 3)                    # one intermediate node of the second floor line
        model2, _ = tied_model([p2], levels; mdofs = planar, xy = (3.0, 0.0), floors = fl)
        @test_throws AsapAnalysisError factor_stiffness(model2)
    end

    # T-1b: the output frame. A square panel, base fixed, top line tied, a shear H along +X at
    # the top: the lower body receives +H along e₁ through a horizontal cut (face normal +y =
    # +Z), so N_xy > 0 with the mean N_xy·L = H; along e₁ = −X the same load gives N_xy < 0.
    @testset "T-1b: sign of N_xy under a known in-plane shear" begin
        H = 1.0e6
        # the isotropic section, and the user's one-ply orthotropic wall section (proposal 0110,
        # ENGINEERING JUDGMENT): E1 = E2 = k E_c, G12 = 0.4 E_c, ν12 = 0.2; k = 0.7 here (the
        # sign and the mean do not depend on it)
        Ec, k = 30.0e9, 0.7
        ortho = ShellSection([(; t = 0.3, E1 = k * Ec, E2 = k * Ec, G12 = 0.4 * Ec, ν12 = 0.2, θ = 0.0, ρ = 0.0)])
        for s1 in (sec, ortho),
            (a, b, sgn) in (((0.0, 0.0), (4.0, 0.0), 1.0), ((4.0, 0.0), (0.0, 0.0), -1.0),
                            ((0.0, 0.0), (0.0, 4.0), 1.0), ((0.0, 4.0), (0.0, 0.0), -1.0))
            p = wall_panel(a, b, [0.0, 4.0], s1; divisions = 8, rows = 8)
            hold_end!(p, 1, [0.0, 4.0]); hold_end!(p, 9, [0.0, 4.0])
            along_x = a[2] == b[2]
            model, ms = tied_model([p], [0.0, 4.0]; xy = ((a[1] + b[1]) / 2, (a[2] + b[2]) / 2),
                                   mdofs = along_x ? (true, false, false, false, false, false) :
                                                     (false, true, false, false, false, false))
            f = factor_stiffness(model)
            # the shear along +X (a wall along X) or +Y (along Y): +H along e₁ when sgn = 1
            basis = [AbstractLoad[NodeForce(ms[1], along_x ? [H, 0.0, 0.0] : [0.0, H, 0.0])]]
            U = solve(f, load_matrix(model, f, basis))
            # elements of the two rows at mid-height (z in 1.5 … 2.5 m), away from base and top
            idx = [k for (k, sh) in enumerate(model.shell_elements)
                   if 1.5 <= sum(n.position[3] for n in sh.nodes) / 3 <= 2.5]
            rm = recovery_map(model, f, [RecoveryRow(:Nxy, k, 0, 0.0) for k in idx], basis)
            N = demands!(zeros(length(idx), 1), rm, f, U)[:, 1]
            areas = [model.shell_elements[k].area for k in idx]
            mean = sum(N .* areas) / sum(areas)
            @test all(x -> sgn * x > 0, N)
            @test isapprox(sgn * mean * 4.0, H; rtol = 0.02)
        end
    end

    # Rule 4: a column ending on a wall node passed in `nodes` keeps its end rotations. A
    # one-storey wall (z = 3.5 … 7 m) spans as a deep beam between two columns from the ground;
    # the column tops are the wall's bottom corners, passed in (with their end lines) with all
    # DOFs free. Oracle: the
    # same structure with the corners created by the mesher and then freed by hand. Under a
    # master shear the column tops rotate (θ_y); holding them would stiffen the frame.
    @testset "rule 4: a column on a passed node is not grounded" begin
        lv2 = [3.5, 7.0]
        col = Section(; A = 0.36, E = 30.0e9, G = 12.5e9, Iz = 0.0108, Iy = 0.0108, J = 0.018, ρ = 0.0)
        function frame_wall(pass)
            c1 = Node([0.0, 0.0, 3.5], :free; id = :coltop)
            c2 = Node([6.0, 0.0, 3.5], :free; id = :coltop)
            # a passed end line is whole (partial junctions are refused): the column top, then
            # the wall's own end nodes above it, with the DOFs the mesher would give them
            endline(c, x) = [c, Node([x, 0.0, 5.25], (true, false, true, false, false, false)),
                             Node([x, 0.0, 7.0], (true, true, true, false, false, true))]
            p = pass ? wall_panel((0.0, 0.0), (6.0, 0.0), lv2, sec; divisions = 4, rows = 2,
                                  nodes = [endline(c1, 0.0); endline(c2, 6.0)]) :
                       wall_panel((0.0, 0.0), (6.0, 0.0), lv2, sec; divisions = 4, rows = 2)
            if !pass
                c1, c2 = p.grid[1, 1], p.grid[end, 1]
                c1.dof = c2.dof = (true, true, true, true, true, true)
            end
            hold_end!(p, 1, lv2); hold_end!(p, size(p.grid, 1), lv2)
            b1, b2 = Node([0.0, 0.0, 0.0], :fixed), Node([6.0, 0.0, 0.0], :fixed)
            els = [Element(b1, c1, col), Element(b2, c2, col)]
            mdof = (true, false, false, false, false, false)
            m0 = Node([3.0, 0.0, 3.5], mdof; id = :master)
            m1 = Node([3.0, 0.0, 7.0], mdof; id = :master)
            nodes = [unique(vec(p.grid)); b1; b2; m0; m1]
            model = Model(nodes, els, p.shells, AbstractLoad[])
            process!(model)
            append!(model.links, diaphragm_links(model, m0, collect(p.base)))
            append!(model.links, diaphragm_links(model, m1, collect(p.floors[1])))
            update!(model; values_only = true)
            f = factor_stiffness(model)
            basis = [AbstractLoad[NodeForce(m1, [1.0e6, 0.0, 0.0])]]
            u = full_displacements(f, solve(f, load_matrix(model, f, basis)))[:, 1]
            return u[m1.globalID[1]], u[c1.globalID[5]], c1.dof
        end
        dp, θp, dofp = frame_wall(true)
        do_, θo, _ = frame_wall(false)
        @test dofp == (true, true, true, true, true, true)
        @test abs(θp) > 0
        @test isapprox(dp, do_; rtol = 1e-10)
        @test isapprox(θp, θo; rtol = 1e-10)
    end

    # T-1c: the CST membrane locks in in-plane bending, so the mesh density is a gate. A
    # 6 m × 28 m cantilever wall (8 storeys of 3.5 m, t = 0.3 m, E = 30 GPa, ν = 0.2), base
    # fixed, every floor line tied to its master, a tip shear P at the top master; tip drift
    # against the Timoshenko cantilever, flexure plus shear with κ = 5/6:
    #     δ_T = P H³/(3 E I) + P H/(κ G A),  I = t Lw³/12, A = t Lw, G = E/(2(1 + ν)).
    # CANDIDATE production density (decision S5, tolerance proposed 2 % on tip drift, not yet
    # set by the user): element edges about Lw/24 in both directions (24 divisions along the
    # wall, 14 rows per storey). G-0 study (side-session note m3-g0-benchmark.md): −1.43 %
    # here, of which about 0.9 % is the model, not the mesh (Poisson restraint from the floor
    # ties and the fixed base: the converged model is −0.91 % from Timoshenko) and about 0.5 %
    # is mesh (−0.52 % from the Richardson limit). 16 divisions (9 rows) give −2.12 %. The
    # assertion that the coarser density fails encodes a tolerance the user has not set yet
    # (0110 Q2): it changes with that decision.
    @testset "T-1c: CST convergence at the candidate production density" begin
        Lw, t, ns, P = 6.0, 0.3, 8, 1.0e6
        E, ν = 30.0e9, 0.2
        lv = [3.5 * k for k in 0:ns]
        sec1 = ShellSection(; t = t, E = E, ν = ν, ρ = 0.0)
        Hw = lv[end]
        δT = P * Hw^3 / (3 * E * t * Lw^3 / 12) + P * Hw / ((5 / 6) * E / (2 * (1 + ν)) * t * Lw)
        function tip(divisions, rows)
            p = wall_panel((0.0, 0.0), (Lw, 0.0), lv, sec1; divisions, rows)
            hold_end!(p, 1, lv); hold_end!(p, size(p.grid, 1), lv)
            model, ms = tied_model([p], lv; mdofs = (true, false, false, false, false, false), xy = (Lw / 2, 0.0))
            f = factor_stiffness(model)
            basis = [AbstractLoad[NodeForce(ms[end], [P, 0.0, 0.0])]]
            U = solve(f, load_matrix(model, f, basis))
            return full_displacements(f, U)[ms[end].globalID[1], 1]
        end
        e_prod = tip(24, 14) / δT - 1
        e_coarse = tip(16, 9) / δT - 1
        @test abs(e_prod) <= 0.02
        @test abs(e_coarse) > 0.02          # the density is the coarsest of the ladder that passes
        @test e_prod < 0                    # the CST is stiff: drift converges from below
    end
end
