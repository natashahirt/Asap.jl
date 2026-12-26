# PROPOSED for Asap's own suite (0104 P4, A-963): boundary tests of the two documented
# absolute thresholds a frame model reaches, from both sides. Not included by runtests.jl or
# smoke.jl; the coordinator moves it to test/ (and adds it to runtests.jl) if accepted.
#
# The invariance suite's threshold regime tests each threshold from the side where a theorem
# fixes the outcome: above PIVOT_RTOL no pivot can be under it (every pivot of the
# unit-diagonal K is ≥ λ_min), and the modal threshold from both sides. Below PIVOT_RTOL a
# random model need not be refused (a pivot can sit far above λ_min), so a PIVOT_RTOL moved
# down is invisible to random models. These models have an exact pivot instead:
#
# Two collinear DOFs: a bar of axial stiffness k_a = EA/L along X between nodes 1 and 2, each
# free in X only, and a spring k_s in X at node 2. K = [k_a  −k_a; −k_a  k_a + k_s]. Eliminating
# either DOF first leaves the pivot k_s (node 1 first) or k_a k_s/(k_a + k_s) (node 2 first);
# over its diagonal entry that is k_s/(k_a + k_s) in both orders, so the smallest squared
# pivot over its diagonal is exactly r = k_s/(k_a + k_s) whatever the ordering. (Its rounding
# error is ≈ ε k_a/k_s relative, 2e-6 at r = 1e-10, far inside the factors of 2 used here.)
#
# The modal threshold uses ω² ∝ 1/ρ (exact: K is unchanged and M scales by ρ): a model with
# ω₁² measured at ρ₀ is set to ω₁² = c · 1e-10 by ρ = ρ₀ ω₁²/(c · 1e-10).

using Asap, Test

const PIVOT = 1e-10      # PIVOT_RTOL (src/Elements/shell/floor_condensation.jl), as documented
const OMEGA2 = 1e-10     # modal mechanism threshold, rad²/s² (modal_analysis docstring, F-2)

function two_dof_bar(r; E = 2.0e11, A = 1.0e-2, L = 2.0, ρ = 7850.0, fix_first = false)
    ka = E * A / L
    ks = r / (1 - r) * ka                      # k_s/(k_a + k_s) = r
    n1 = Node([0.0, 0.0, 0.0], fix_first ? [false, false, false, false, false, false] :
                                           [true, false, false, false, false, false])
    n2 = Node([L, 0.0, 0.0], [true, false, false, false, false, false])
    sec = Section(; A, E, G = E / 2.6, Iz = 1e-5, Iy = 1e-5, J = 2e-5, ρ)
    model = Model([n1, n2], [Element(n1, n2, sec)], [NodeForce(n2, [1.0, 0.0, 0.0])])
    add_springs!(model, [Spring(n2; kx = ks)])
    process!(model)
    return model
end

@testset "documented thresholds, both sides (0104 A-963)" begin
    @testset "PIVOT_RTOL: exact pivot r = k_s/(k_a + k_s)" begin
        for r in (1e-8, 1e-9, 2 * PIVOT)          # above: factors (a threshold moved up refuses)
            @test factor_stiffness(two_dof_bar(r)) !== nothing
        end
        for r in (PIVOT / 2, PIVOT / 10, PIVOT / 1000)   # below: refuses as a mechanism
            err = try factor_stiffness(two_dof_bar(r)); nothing catch e; e end
            @test err isa AsapAnalysisError
        end
    end
    @testset "modal mechanism: ω₁² = c · 1e-10 rad²/s²" begin
        for mt in (MASS_CONSISTENT, MASS_LUMPED)
            ρ0 = 7850.0
            w0 = modal_analysis(two_dof_bar(0.5; ρ = ρ0, fix_first = true); n_modes = 1, mass_type = mt).omegas[1]^2
            for c in (1000.0, 10.0, 2.0)          # above: modes returned
                m = two_dof_bar(0.5; ρ = ρ0 * w0 / (c * OMEGA2), fix_first = true)
                @test modal_analysis(m; n_modes = 1, mass_type = mt).omegas[1]^2 ≈ c * OMEGA2 rtol = 1e-6
            end
            for c in (0.5, 0.1, 0.001)            # below: refused
                m = two_dof_bar(0.5; ρ = ρ0 * w0 / (c * OMEGA2), fix_first = true)
                @test_throws AsapAnalysisError modal_analysis(m; n_modes = 1, mass_type = mt)
            end
        end
    end
end
