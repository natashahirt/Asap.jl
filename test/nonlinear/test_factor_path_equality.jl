#=
G-6 (P-Δ and buckling): the factor path equals the writer path on the snapshot models
=====================================================================================

`solve_buckling!` and `solve_pdelta!` start from `_first_order_state!` (a `StiffnessFactor`
of S, `solve(f, F)`, post-processing) and P-Δ iterates on its own factor of S + K_G; neither
touches the writer (`solve!`, `model._factor`). This file checks, on the frame models the
snapshot runs P-Δ and buckling on (portal, springs, mixed), that each equals the same
analysis rebuilt on the writer path:

- buckling: writer `solve!`, then the same pencil (the first-order term N·∂ΔK/∂N|₀ of
  the exact element, 0062 piece 2, until piece 4's nonlinear root solve) and the same eigen
  solve. Bitwise: the first-order state is the writer's operations in its order.
- P-Δ: writer `solve!`, then per iteration the legacy adapter
  `solve(model, [loads], links; geometric_stiffness = K_G)` (a fresh factor and a freshly
  assembled load each call) and the second-order post-processing (`_post_process_pdelta!`,
  the K_G of each state in reactions and element forces, A-469), with the same convergence
  test. Bitwise until 0062 piece 3 (measured on all three at review step 3): the factor path
  refactors one factor (`refactor!`) and reads the assembled P − Pf, the writer path factors
  afresh and assembles the load per call. Since piece 3 the load is P − Pf(N) (0062 §3) and
  the adapter takes load cases only, so the writer path adds the member loads' change dPf
  by a second solve on a fresh factor of the same S + K_G: equal to rtol 1e-12 (measured
  ≤ ~1e-15 relative), not bitwise.

When D14 deletes the writer this file goes with it; the claim it proves is that the
deletion changes no P-Δ or buckling result.
=#

using Test
using Asap
using LinearAlgebra

module _G6Snap
    # The snapshot's model builders (its `main` only runs as a script).
    include(joinpath(@__DIR__, "..", "..", "snapshot", "snapshot.jl"))
end

"""The writer-path P-Δ: `solve!`, then adapter solves of S + K_G until the relative change
is below `tol` (the loop of `solve_pdelta!`, without its factor)."""
function _g6_writer_pdelta!(m; max_iter, tol)
    solve!(m)
    u_prev = copy(m.u)
    links = Asap.RigidLink[]
    dPf = Asap._pdelta_load_shift!(m, false)
    for i in 1:max_iter
        Kg = assemble_geometric_stiffness(m)
        u = solve(m, [m.loads], links; geometric_stiffness = Kg)[1]
        # The member loads' change to Pf(N) (0062 §3): the adapter takes load cases only,
        # so it is a second solve on a fresh factor of the same S + K_G.
        fK = factor_stiffness(m; geometric_stiffness = Kg)
        u[fK.dofs] .-= solve(fK, dPf[fK.dofs])
        m.u = u
        _, dPf = Asap._post_process_pdelta!(m)
        norm(m.u - u_prev) / max(norm(m.u), 1e-10) < tol && return i
        u_prev = copy(m.u)
    end
    return max_iter
end

@testset "G-6: P-Δ and buckling, factor path = writer path (snapshot models)" begin
    builders = (
        "portal" => () -> first(_G6Snap.portal_model()),
        "mixed" => () -> first(_G6Snap.mixed_model()),
        "springs" => function ()
            m, sp = _G6Snap.springs_model()
            process!(m); add_springs!(m, sp)
            m
        end,
    )
    for (name, build) in builders
        @testset "$name: buckling (bitwise)" begin
            mf = build(); mw = build()
            bf = solve_buckling!(mf; n = 4)
            solve!(mw)
            bw = Asap._solve_buckling_eigen(mw, Asap._assemble_geometric_stiffness(mw, false; first_order = true), 4)
            @test bf.load_factors == bw.load_factors
            @test bf.mode_shapes == bw.mode_shapes
            @test mf.u == mw.u
            @test all(e -> e[1].forces == e[2].forces, zip(mf.frame_elements, mw.frame_elements))
        end
        @testset "$name: P-Δ (to round-off)" begin
            mf = build(); mw = build()
            r = solve_pdelta!(mf; max_iter = 30, tol = 1e-10)
            @test r.converged
            it = _g6_writer_pdelta!(mw; max_iter = 30, tol = 1e-10)
            @test it == r.iterations
            # One solve of F − dPf against the adapter's solve of F plus a second of −dPf
            # (0062 §3): the same state to round-off, not the same bits.
            @test mf.u ≈ mw.u rtol = 1e-12
            @test mf.reactions ≈ mw.reactions rtol = 1e-12
            @test all(e -> isapprox(e[1].forces, e[2].forces; rtol = 1e-12), zip(mf.frame_elements, mw.frame_elements))
        end
    end
end
