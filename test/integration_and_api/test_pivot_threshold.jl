# PIVOT_RTOL from both sides, on a model whose smallest pivot is exact (0104 P4, A-963;
# moved from the invariance harness, test/invariance/boundary/test_thresholds.jl at c9e4d67).
#
# The invariance suite's threshold regime reaches PIVOT_RTOL only from above (every pivot of
# the unit-diagonal K is ≥ λ_min); below it a random model need not be refused (a pivot can
# sit far above λ_min), so a PIVOT_RTOL moved down is invisible to random models. This model
# has an exact pivot instead:
#
# Two collinear DOFs: a bar of axial stiffness k_a = EA/L along X between nodes 1 and 2, each
# free in X only, and a spring k_s in X at node 2. K = [k_a  −k_a; −k_a  k_a + k_s]. Eliminating
# either DOF first leaves the pivot k_s (node 1 first) or k_a k_s/(k_a + k_s) (node 2 first);
# over its diagonal entry that is k_s/(k_a + k_s) in both orders, so the smallest squared
# pivot over its diagonal is exactly r = k_s/(k_a + k_s) whatever the ordering. (Its rounding
# error is ≈ ε k_a/k_s relative, 2e-6 at r = 1e-10, far inside the factors of 2 used here.)
#
# The harness file's second half, the modal mechanism threshold ω² ≤ 1e-10 rad²/s², is not
# moved: 0066 (Asap 0.19) removed that threshold; a mechanism is decided by the stiffness
# factor alone (modal_analysis docstring; 0066 §2.7).

function _pt_two_dof_bar(r; E = 2.0e11, A = 1.0e-2, L = 2.0)     # Pa, m², m
    ka = E * A / L
    ks = r / (1 - r) * ka                      # k_s/(k_a + k_s) = r
    n1 = Node([0.0, 0.0, 0.0], [true, false, false, false, false, false])
    n2 = Node([L, 0.0, 0.0], [true, false, false, false, false, false])
    sec = Section(; A, E, G = E / 2.6, Iz = 1e-5, Iy = 1e-5, J = 2e-5, ρ = 7850.0)
    model = Model([n1, n2], [Element(n1, n2, sec)], [NodeForce(n2, [1.0, 0.0, 0.0])])
    add_springs!(model, [Spring(n2; kx = ks)])
    process!(model)
    return model
end

@testset "PIVOT_RTOL = 1e-10 from both sides: exact pivot r = k_s/(k_a + k_s) (A-963)" begin
    piv = 1e-10                                # PIVOT_RTOL as documented, not read from Asap
    for r in (1e-8, 1e-9, 2 * piv)             # above: factors (a threshold moved up refuses)
        @test factor_stiffness(_pt_two_dof_bar(r)) !== nothing
    end
    for r in (piv / 2, piv / 10, piv / 1000)   # below: refused as a mechanism (moved down passes)
        err = try factor_stiffness(_pt_two_dof_bar(r)); nothing catch e; e end
        @test err isa AsapAnalysisError && err.kind === :mechanism
    end
end
