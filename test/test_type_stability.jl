# Type stability of the hot paths: JET (`report_opt`, `report_call`) and `@inferred`.
#
#   julia --project=test/typestability -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/typestability test/test_type_stability.jl
#
# Runs as its own CI job (.github/workflows/tests.yml), not inside Pkg.test: JET is
# tied to the Julia minor version and is not a test dependency of Asap.
#
# Each target's JET reports are counted with `target_modules = (Asap,)` (problems that
# arise in Asap's own code, not inside Base or the stdlibs). A count above the
# allow-list fails: a new instability or error. A count below it also fails, so that
# a fix tightens the list in the same commit instead of leaving room for a regression.
#
# Error-only helpers are not counted (A-144): every function named `_throw_*` throws on
# every path and is `@noinline` (tested below), so `report_opt` skips the dispatched calls
# into one (`function_filter`) and the reports inside one (`ignored_modules`,
# `JET.AnyFrameMethod`). An error-only helper must take the `_throw_` name; any other
# name is counted.

using Asap, JET, Test, Unitful, LinearAlgebra, SparseArrays
using Asap: FixedFixed, FixedFree, FreeFixed, FreeFree, RigidLinkCondensation,
    ShellForcesWorkspace, ShellInternalForces, drift_participation, linear_response,
    solve_condensed   # internal (0067: not exported)
using StaticArrays: SMatrix
using ForwardDiff   # loads AsapForwardDiffExt (displacement_tangent / _adjoint)
include("test_helpers.jl")   # assert_equilibrium (Register A-11)

const THROW_HELPERS = filter(n -> startswith(String(n), "_throw_"), names(Asap; all = true))
_not_throw_helper(@nospecialize f) = !(f isa Function && nameof(f) in THROW_HELPERS)
_report_opt(f, tt) = JET.report_opt(f, tt; target_modules = (Asap,),
    ignored_modules = map(JET.AnyFrameMethod, THROW_HELPERS), function_filter = _not_throw_helper)

# -----------------------------------------------------------------------------
# Allow-list of known problems: (report_opt count, report_call count, reason).
# Reasons name the root cause and where it is; fix in src, then lower the count.
# -----------------------------------------------------------------------------
const ALLOWED = Dict{String, Tuple{Int, Int, String}}(
    # A-778 critic S1 (31 Dec 2026): on a solve_pdelta! state (`_u_generation < 0`) reactions!
    # re-runs `_post_process_pdelta!`, whose two existing dispatches (`_frame_Kg_state!` over
    # the element vector in `_assemble_geometric_stiffness`, `hasproperty` over the abstract
    # load vector in `get_elemental_loads`) JET reports three times each. The linear path is
    # one integer test and reaches none of them.
    "reactions!(Model)"              => (6, 0, "A-778 critic S1: the P-Δ branch reaches `_post_process_pdelta!` (2 dispatches, reported 3 times each); the linear path reaches none."),
    # A-7 step 3 made `Element.length` Float64: the 2 findings per global_K!(Element) are gone.
    # A-7 step 6: `R!(ShellTri3)` rebuilds E_G with `reduce(hcat, elem.LCS)` (shell.jl:741), which
    # infers; the splat findings of R!(ShellTri3) and process!(ShellTri3) are gone.
    "process_elements!(Model)"       => (3, 0, "`Model.frame_elements::Vector{Element}` " *
        "(the fixture's `F = Element`, a UnionAll over the releases) is abstract, so the per-element calls at " *
        "src/Model/preprocessing/element_processing.jl:42-46 dispatch at run time (one dispatch per " *
        "element and call; mixed release types make some dispatch inherent, but it needs a function barrier)." *
        " A-50 step 1 (9 Dec 2026): `Model{F,S}` stores its element vectors concretely typed (loads stay `Vector{<:AbstractLoad}`, so assignment keeps the caller's vector); the target is `typeof(FM)` (`Element[]` frames, `AbstractLoad[]` loads). 5 to 3."),
    # A-8 piece 1a: the factor is a `StiffnessFactor` whose `factor` field is a concrete
    # two-member Union, so the abstract-factorisation findings are gone (solve!, tangent,
    # adjoint, and the slot refactor's `cholesky!` narrowing). `factor_stiffness` adds two
    # function barriers over `Model`'s abstract element vectors, once per factorisation.
    # A-8 piece 1c: the old factorisation-cache targets were deleted with their functions;
    # they are `factor_stiffness(Model)` (a fresh factor) and `_writer_factor!(Model)` (the
    # slot; deleted with the writer, 0067 D14).
    "factor_stiffness(Model)"        => (0, 0, "`Model.frame_elements::Vector{<:FrameElement}` " *
        "and `Model.shell_elements::Vector{<:ShellElement}` (src/Model/model/mixed_model.jl:27-28) " *
        "are abstract, so factor_stiffness reaches them through function barriers, one call " *
        "each per factorisation: the geometry check `_check_geometry`, " *
        "`_exclude_shells` (the exclude_shells variant) and the frame record " *
        "`_fill_frame_record!` (A-8 piece 1b fix 5, user decision 5 Dec 2026), all in " *
        "src/Model/analysis/linear_solve.jl. A-8 piece 1c: 3, not the 4 of the deleted " *
        "slot-filling target, whose refill also reached the record check " *
        "`_frame_record_mismatch`; a fresh factor records and never compares." *
        " A-50 step 1 (9 Dec 2026): `Model{F,S}` stores its element vectors concretely typed (loads stay `Vector{<:AbstractLoad}`, so assignment keeps the caller's vector); the target is `typeof(FM)` (`Element[]` frames, `AbstractLoad[]` loads). 3 to 1: the shell barriers infer." *
        " 0060 piece 4 (17 Dec 2026): 1 to 0, the geometry check `_check_geometry` (the last barrier) is deleted; the edit log replaces it."),
    # 0067 D14: the writer `solve!(Model)` is deleted; its target is the first-order state
    # `_first_order_state!(Model, String)` that solve_buckling! and solve_pdelta! start from
    # (the same operations; the history below is solve!'s).
    "_first_order_state!(Model)"     => (24, 0, "Merge of 0107 into Asap 1.4.0 after the bench fix (31 Dec 2026): 22 + 0107's 2. 0107 piece 3: report_call 1→0, `_plain_value(::BigFloat)` added (src/Model/analysis/eigen_sensitivity.jl). 0107 piece 2 (+2), on the flagged path only (a model with a near-rigid member; src/Model/cluster_recovery.jl): the `_rigid_split_estimate!` and `_frame_K_big` barriers on the abstract `Element`. 1.4.0 bench fix (31 Dec 2026): 23→22, `populate_loads!` loops over the loads behind one barrier (`_populate_loads!`, typed vector; the check and the assembly dispatch once per load inside it). A-778 critic S1 (31 Dec 2026): 17→23, the 6 of reactions!(Model) below through post_process! (a branch the first-order state never takes). A-32 (31 Dec 2026): 16→17, `populate_loads!` checks each load is the model's (`_check_model_load`, one dispatch per load over the abstract load vector, as `populate_load!`; allocation-free). 0060 critic: 18→16, `_mark_taken!` folded into `_mark!`. Abstract model fields reached from process!: the ownership loop over the abstract element and load vectors (`_own_all!`, 3; proposal 0060 §2.5, allocation-free), the " *
        "function barrier of the A-44 single-node-attachment check " *
        "(`_check_shell_attachment`, src/Model/analysis/processing_pipeline.jl; typed inside, own target), " *
        "abstract load vector (src/Model/preprocessing/load_assembly.jl; A-7 step 3 removed 2), " *
        "ids " *
        "(src/Model/model/mixed_model.jl:190-200), DOF indices " *
        "(src/Model/preprocessing/dof_indexing.jl:93), assembly over abstract element vectors " *
        "(src/Model/preprocessing/stiffness_assembly.jl:83-106), post-processing " *
        "(src/Model/postprocessing.jl:185-188) and the two function barriers of factor_stiffness " *
        "(see factor_stiffness(Model)), and the two frame-record barriers of A-8 piece 1b fix 5 " *
        "(see factor_stiffness(Model) and _writer_factor!(Model)). Deleting the parametric frame " *
        "landing removed 6 report_opt findings (its topology code) and the one report_call finding " *
        "(the `Element` inner constructor reached with an `id` that may be `nothing`, from its clones). " *
        "A-50 folds (8 Dec 2026): 41 at 69e48f1 to 33, the COO stiffness fill of create_S! now " *
        "goes through the per-element barrier `_coo_fill!` (src/Model/preprocessing/stiffness_assembly.jl)." *
        " A-50 step 1 (9 Dec 2026): `Model{F,S}` stores its element vectors concretely typed (loads stay `Vector{<:AbstractLoad}`, so assignment keeps the caller's vector); the target is `typeof(FM)` (`Element[]` frames, `AbstractLoad[]` loads). 33 to 17." *
        " A-144 (15 Dec 2026): +1, the load-record check (barrier over Vector{<:AbstractLoad}, A-50 design), `_check_loads_assembled` in `_free_load` (A-41(h)); `_throw_*` error-only helpers are no longer counted." *
        " 0060 piece 4 (17 Dec 2026): 21 to 18, the geometry check, the frame record and the load record are deleted (the edit log replaces them)."),
    "displacement_tangent"           => (21, 0, "Merge of Asap 1.4.0 into 0107 (19→21): 1.4.0's `_check_zone_seeds` message sites (`l.node.nodeID` on an abstract load, its `string`) on the 0107 `skip` call path of `_foreach_rhs`, error path only. 0107 piece 3 (14→19), only on a model with a near-rigid member (src/Model/cluster_recovery.jl, `_sens_state`/`_sens_seed`): the decision pass's `_rigid_split_estimate!` and the block's `_frame_K_big` barriers on the abstract `Element` (once per flagged member or block element), `_sens_add_rhs!` and `_check_sens_moves` on the clusters' state (once per seed) and the `_foreach_rhs` callback's added call path. 0060 piece 2: one fewer in `_check_load_record` (ModelVector loads). A-3 load records: one dispatch per load in the " *
        "staleness check (by design, per load not per DOF). Loads and elements gathered into abstract " *
        "vectors (src/Model/analysis/sensitivity.jl:592,636-649), `_elem_nodes` and " *
        "`_dK_u_element` on `AbstractElement` (sensitivity.jl:219-224,608,613). Per touched element, " *
        "not per DOF. A-7 step 2 made `Node.position` an `NTuple{3,Float64}` (4 findings gone); A-8 " *
        "piece 1a typed the held factor (`StiffnessFactor.factor`, 5 findings gone). A-8 piece " *
        "1c (+1, 16 to 17): the caller's factor is checked at use (`_check_consumer_factor`), " *
        "whose frame-record check reaches `Model.frame_elements` through the barrier " *
        "`_frame_record_mismatch` (src/Model/analysis/linear_solve.jl), once per call; the " *
        "record check at every point of use is the user decision of 5 Dec 2026." *
        " A-50 (9 Dec 2026): +1, a `Vector{<:AbstractLoad}` read, since the loads field went back to abstract in the c7d8a70 merge." *
        " A-144 (15 Dec 2026): `_throw_*` error-only helpers are no longer counted; the stale-load message `_throw_stale_load` (2) goes." *
        " 0060 piece 4 (17 Dec 2026): 15 to 14, the load-record replay `_fp_foreach!` is deleted; the dF/dp type check is a plain loop."),
    "displacement_adjoint"           => (17, 0, "0107 piece 3 (14→17): as displacement_tangent's 0107 sites (the decision pass, the block's `_frame_K_big`, the per-seed 256-bit pass through `_basis_adjoint`). As displacement_tangent (A-8 piece 1a: 6 " *
        "abstract-factorisation findings gone, the back-substitution included; A-8 piece 1c: " *
        "+1, the record-check barrier `_frame_record_mismatch`, once per call)." *
        " A-50 (9 Dec 2026): +1, a `Vector{<:AbstractLoad}` read, since the loads field went back to abstract in the c7d8a70 merge." *
        " A-144 (15 Dec 2026): `_throw_*` error-only helpers are no longer counted; the stale-load message `_throw_stale_load` (2) goes." *
        " 0060 piece 4 (17 Dec 2026): 15 to 14, as displacement_tangent."),
    # A-8 piece 1c: the factor's consumers on an explicit factor. A-50 step 1: the
    # drift_participation and linear_response findings (2, 2, 1) are gone.
    "solve_condensed"                => (3, 0, "0060 piece 2: +1, `getindex` on the abstractly typed `ModelVector{F}` in `_frame_record_mismatch` (deleted with the record in piece 4). The record-check barrier `_frame_record_mismatch` " *
        "on the internal factor, once per call; and the case right-hand side `_basis_rhs!` " *
        "(src/Model/analysis/linear_solve.jl), one " *
        "`populate_load!` dispatch per load over the abstract load vector (by design, as " *
        "`populate_loads!`)." *
        " 0060 piece 4 (17 Dec 2026): 4 to 3, `_frame_record_mismatch` is deleted."),
    # A-8 piece 1b: the pure path. A basis column is a vector of abstract loads, so the
    # basis check and the load kernel are dispatched once per load (by design, as in
    # `populate_loads!`; src/Model/analysis/linear_solve.jl, `load_matrix`).
    "load_matrix(Model)"             => (3, 0, "One dispatch per basis load: " *
        "`_check_basis_load` and `populate_load!` for node loads and for member loads " *
        "(src/Model/analysis/linear_solve.jl, `load_matrix`/`_assemble_basis_column!`); and " *
        "the frame-record check barrier `_frame_record_mismatch` of the use-time check " *
        "(A-8 piece 1b fix 5, user decision 5 Dec 2026), once per call." *
        " A-50 step 1 (9 Dec 2026): `Model{F,S}` stores its element vectors concretely typed (loads stay `Vector{<:AbstractLoad}`, so assignment keeps the caller's vector); the target is `typeof(FM)` (`Element[]` frames, `AbstractLoad[]` loads). 4 to 3."),
    # A-8 piece 3: the recovery map. Rows reach the frame elements of a `Model` through
    # its abstract element vector, and basis columns are vectors of abstract loads.
    "recovery_map(Model)"            => (13, 0, "0107 piece 3 (11→13), only on a solved near-rigid cluster (src/Model/cluster_recovery.jl): the block's per-element `_frame_K_big` barrier and the routed member rows' `_internal_forces_Ku!` (unit vectors), both on the abstract `Element`, once per block element or routed row. 0107 piece 2 (9→11), only with a K_G (the second-order guard `_check_no_near_rigid`, src/Model/cluster_recovery.jl): per basis load, `_check_basis_load` and the two `populate_load!` dispatches of `_basis_rhs!` (the same three as load_matrix), and per flagged member the `_rigid_split_estimate!` barrier on the abstract `Element`: four sites, a net count of +2. " *
        "Once per call: the record-check barrier " *
        "Once per basis load: `_own!` of the abstract load (0060 §2.5, critic fix 1, 9→10; with 0062 Q5's 9 to 8, 9 at the merge of 18 Dec 2026). " *
        "`_frame_record_mismatch` (src/Model/analysis/linear_solve.jl) and the `_exclude_shells` " *
        "barrier (`_factored_S`, reaction rows). Once per basis load, as load_matrix: " *
        "`_check_basis_load`, the two `populate_load!` dispatches of `_basis_rhs!` (reaction " *
        "rows) and the two `load.element.elementID` reads that group member loads by element " *
        "(`_load_terms!`). Once per member row: indexing `Model.frame_elements::" *
        "Vector{<:FrameElement}` (src/Model/model/mixed_model.jl:27) in `_check_row`, before " *
        "`_member_coefficients!` and before `_member_row` in `_load_terms!` (3), and those two " *
        "function barriers (2); all in src/Analysis/recovery_map.jl." *
        " A-50 step 1 (9 Dec 2026): `Model{F,S}` stores its element vectors concretely typed (loads stay `Vector{<:AbstractLoad}`, so assignment keeps the caller's vector); the target is `typeof(FM)` (`Element[]` frames, `AbstractLoad[]` loads). 12 to 7." *
        " G-1 (area F): once per AreaLoad per cut row, the `_cut_area_load` barrier over `AreaLoad.shells::Vector{<:ShellElement}` (as `_accumulate_shell_pressure!`). 7 to 8." *
        " Audit S-1 (16 Dec 2026): once per call on a factor with K_G and cut rows, the attribution check's `assemble_geometric_stiffness`, whose per-frame-element `geometric_stiffness` and `_add_element_Kg!` dispatch over `Element[]` (src/Nonlinear/geometric_stiffness.jl:240). 8 to 10." *
        " A-708 (17 Dec 2026): the assembly pushes each element matrix with the element's `globalID::Vector{Int64}` (`_push_element_Kg!`, no dispatch), so only the frame kernel `_frame_Kg_state!` dispatches per element. 10 to 9." *
        " 0062 piece 2 (Q5, 17 Dec 2026): `:cut` and member force rows are refused on every factor with K_G, so the attribution check and its assembly are deleted. 9 to 8."),
    # A-14: eigenvalue and P-Δ sensitivities. Shared with displacement_tangent: the seed
    # context over the abstract element vector (`_sens_elements`, `_SensContext`,
    # src/Model/analysis/sensitivity.jl:220-225,602; 5 findings), once per call. Every other
    # finding is a function barrier or check dispatched once per element, load or call.
    "modal_tangent"                  => (6, 0, "The 5 shared seed-context findings; the mass " *
        "assembly barrier `_add_element_mass!` (src/Dynamics/modal.jl, 1, once per element; 2 " *
        "before the A-50 fold of assemble_mass_matrix!); the per-element barrier " *
        "`_modal_element_terms!` over `ctx.elems::Vector{AbstractElement}` " *
        "(src/Model/analysis/eigen_sensitivity.jl, `_modal_terms`), once per touched element." *
        " A-50 step 1 (9 Dec 2026): `Model{F,S}` stores its element vectors concretely typed (loads stay `Vector{<:AbstractLoad}`, so assignment keeps the caller's vector); the target is `typeof(FM)` (`Element[]` frames, `AbstractLoad[]` loads). 7 to 6."),
    "modal_cluster_tangent"          => (6, 0, "As modal_tangent (same `_modal_terms`)."),
    "_buckling_B"                    => (2, 0, "0066 piece 2b (24 Dec 2026): B(λ), K(λ) bordered by the " *
        "slots in A(λ) (src/Nonlinear/buckling.jl): the per-element barrier `_add_buckling_Ke!` onto " *
        "the fixed pattern (as solve_buckling!) and the per-slot barrier `_slot_pivot` of " *
        "`_border_state` over the abstract frame vector, 2, once per element or slot."),
    "buckling_tangent"               => (33, 0, "0107 piece 3 (30→33): displacement_adjoint's three 0107 sites, through its call for the response through N⁰. The 16 of displacement_tangent (it calls it " *
        "for du: load-record check, seed context, `_foreach_rhs` dispatch, `_touched_loads` " *
        "messages, `_frame_record_mismatch`); `_check_frames_only` error message (1); the Kg " *
        "assembly barriers `geometric_stiffness`/`_add_element_Kg!` over the abstract element " *
        "vectors (src/Nonlinear/geometric_stiffness.jl, 3, once per element); `_dQ_by_element` " *
        "(`_dF_load` per touched load, 1) and `_LoadIndex` (1); the per-element barriers " *
        "`_buckling_dK_terms!` and `_buckling_dKg_terms!` (src/Model/analysis/eigen_sensitivity.jl, " *
        "2, once per element)." *
        " A-50 step 1 (9 Dec 2026): `Model{F,S}` stores its element vectors concretely typed (loads stay `Vector{<:AbstractLoad}`, so assignment keeps the caller's vector); the target is `typeof(FM)` (`Element[]` frames, `AbstractLoad[]` loads). 25 to 23." *
        " A-50 (9 Dec 2026): +1, a `Vector{<:AbstractLoad}` read, since the loads field went back to abstract in the c7d8a70 merge." *
        " 0062 piece 4 (17 Dec 2026): K(λ) of the exact root solve replaces the pencil's K_G; the barrier `_frame_Kg_state!` becomes `_push_buckling_Ke!` (src/Nonlinear/buckling.jl, once per element), and `_BucklingProblem` adds `_engesser_limit` (λ_max, once per element) and `_geometry_matches` (its stored-geometry check, A-38). 21 to 23." *
        " A-144 (15 Dec 2026): `_throw_*` error-only helpers are no longer counted; the stale-load message `_throw_stale_load` (2) goes." *
        " A-708 (17 Dec 2026): the assembly pushes each element matrix with `globalID::Vector{Int64}` (`_push_element_Kg!`) and no longer dispatches on it per element. 22 to 21." *
        " 0062 piece 5 (17 Dec 2026), 23 to 27, the count now: `displacement_adjoint` for the response through N⁰, one per mode, in place of displacement_tangent (16: its load-record check, seed context, `_foreach_basis_rhs` dispatch and messages, the call and its argument vector, src/Model/analysis/sensitivity.jl:1118); `_dQ_by_element` (`_dF_load`, 1) and `_LoadIndex` (1); the per-element barriers `_buckling_dK_terms!`, `_buckling_dKg_terms!` and `_nodal_root_du!` (3); for member roots `_member_root_term`, `_axial_force_du` and `_member_root_explicit` (3, once per root or touched element); `_BucklingProblem`'s `_engesser_limit`, the per-element barrier of K(λ) (`_push_buckling_Ke!`, since 0062 piece 6 `_add_buckling_Ke!` onto the fixed pattern) and `_geometry_matches` (3)." *
        " 0060 piece 4 (17 Dec 2026): 20 to 19, as displacement_tangent. Merge of 0060 into 0062 (18 Dec 2026), 27 to 24: displacement_adjoint's load-record check and `_frame_record_mismatch` go with 0060's records (−2, as displacement_adjoint 16 to 14); `_BucklingProblem`'s stored-geometry barrier (named `_geometry_matches` above, the `_check_geometry` scan) goes with 0060's scan, replaced by the log check `_check_solved` (−1)." *
        " 0061 Q2 (A-765, 21 Dec 2026): the links' own term reads each seed's dF/dp − dS/dp u through `_foreach_rhs` (`_link_kg_mode_terms!`, eigen_sensitivity.jl): its per-element `_dK_u_element` barrier, the callback and `_dF_load` per touched load, 3, once per element or load. 24 to 27." *
        " 0066 piece 2b (24 Dec 2026), 27 to 30: the root's kind from the structure at λᵢ and B(λᵢ): " *
        "`_BucklingBorder`'s `_border_vector` (once per compressed element), `_root_columns`'s " *
        "`_element_rises` (once per element) and `_border_state`'s `_slot_pivot` (once per slot)."),
    "pdelta_tangent"                 => (21, 0, "The load-record check (3; 0060 piece 2), the seed context (5), " *
        "`_foreach_rhs` dispatch (3) and `_touched_loads` messages (2), as displacement_tangent; " *
        "`_check_frames_only` error message (1); `_dQ_by_element` (1) and `_LoadIndex` (1); the " *
        "per-element barriers `_pdelta_element!` (Jacobian assembly) and `_pdelta_dKg_rhs!` " *
        "(src/Model/analysis/pdelta_sensitivity.jl, 2, once per element)." *
        " A-50 (9 Dec 2026): +1, a `Vector{<:AbstractLoad}` read, since the loads field went back to abstract in the c7d8a70 merge." *
        " A-144 (15 Dec 2026): `_throw_*` error-only helpers are no longer counted; the stale-load message `_throw_stale_load` (2) goes." *
        " 0062 piece 3 (17 Dec 2026): +4, `get_elemental_loads` (the per-element load map of the member loads' Q(N), once per call; its build loop reads `hasproperty` and `elementID` on an `AbstractLoad`)." *
        " 0060 piece 4 (17 Dec 2026): 18 to 17, as displacement_tangent. Merge of 0060 into 0062 (18 Dec 2026): base 19, 0060 −2, 0062 +4: 21."),
    "pdelta_demand_tangent"          => (25, 0, "0062 piece 5 (17 Dec 2026). The setup and right-hand " *
        "sides of pdelta_tangent (22: the load-record check, the seed context, `_foreach_rhs` " *
        "dispatch and messages, `_dQ_by_element`, `_LoadIndex`, `_pdelta_element!`, " *
        "`get_elemental_loads`), with `_fem_linear_partial` in a load partial (1); `_pdelta_rhs!` on " *
        "the setup's state, whose `lidx` field is `Union{Nothing, _LoadIndex}` (1); per member row, " *
        "the element cache `get!` on an `IdDict{Element, Any}` and `_pdelta_member_row` (2, as " *
        "`_foreach_member_partial`) and `_fill_R12!` in `_dual_member` (1). Merge of 0060 into 0062 (18 Dec 2026), 27 to 25: the shared setup's load-record check loses 2, as pdelta_tangent (0060)."),
    "pdelta_demand_adjoint"          => (29, 0, "0062 piece 5 (17 Dec 2026). As pdelta_demand_tangent " *
        "(22 shared, `_fem_linear_partial` twice, `_fill_R12!`, `_pdelta_rhs!`, the cache `get!` and " *
        "`_pdelta_member_row`: 27), plus the D_u pass's `_pdelta_row_element` and " *
        "`_pdelta_member_row` (2) and `_pdelta_row_touched` (1). Merge of 0060 into 0062 (18 Dec 2026), 31 to 29: as pdelta_demand_tangent."),
)

# -----------------------------------------------------------------------------
# Fixtures (small; JET analyses types, not sizes)
# -----------------------------------------------------------------------------
const SEC = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)

function _one_element(rel)
    n1 = Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed)
    n2 = Node(ustrip.(u"m", [3.0u"m", 4.0u"m", 2.0u"m"]), :free)
    el = Element(n1, n2, SEC; release = rel)
    process!(Model([n1, n2], Element[el], Asap.AbstractLoad[NodeForce(n2, ustrip.(u"N", [1.0u"N", 0.0u"N", 0.0u"N"]))]))
    return el
end

function _portal(; P = 1e3, solve = true)
    ns = [Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 0.0u"m"]), :fixed), Node(ustrip.(u"m", [0.0u"m", 0.0u"m", 3.0u"m"]), :free),
          Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 3.0u"m"]), :free), Node(ustrip.(u"m", [4.0u"m", 0.0u"m", 0.0u"m"]), :fixed)]
    els = Element[Element(ns[1], ns[2], SEC), Element(ns[2], ns[3], SEC), Element(ns[3], ns[4], SEC)]
    m = Model(ns, els, Asap.AbstractLoad[NodeForce(ns[2], ustrip.(u"N", [1e3u"N", 0.0u"N", -P * u"N"]))])
    solve || (process!(m); return m)
    Asap._first_order_state!(m, "test")
    assert_equilibrium(m)
    return m
end

function _plate(n; membrane_only = false)
    grid = [Node(ustrip.(u"m", [(i - 1) * 0.25u"m", (j - 1) * 0.25u"m", 0.0u"m"]), (i == 1 || i == n + 1) ? :fixed : :free)
            for i in 1:(n + 1), j in 1:(n + 1)]
    sh = ShellTri3[]
    for i in 1:n, j in 1:n
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
        push!(sh, ShellTri3((a, b, c), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only))
        push!(sh, ShellTri3((a, c, d), ShellSection(; t = 0.2, E = 30e9, ν = 0.2, ρ = 0.0); membrane_only))
    end
    return grid, sh
end

const RELEASES = (FixedFixed => :fixedfixed, FixedFree => :fixedfree, FreeFixed => :freefixed,
                  FreeFree => :freefree, Asap.Joist => :joist,
                  Asap.FixedFreeTorsion => :fixedfree_torsion, Asap.FreeFixedTorsion => :freefixed_torsion)
const ELS = Dict(T => _one_element(r) for (T, r) in RELEASES)
const FM = _portal()
const FMF = factor_stiffness(FM)
const SEEDS = [ParameterSeed(frames = [FM.frame_elements[1] => (; E = 1.0)])]
const DJDU = ones(FM.nDOFs)
const FMR = modal_analysis(FM; n_modes = 3)
# A-14 fixtures: the portal under gravity (a converged P-Δ state; a buckling result).
const PDM = let m = _portal(P = 1e5, solve = false); solve_pdelta!(m; tol = 1e-12, max_iter = 100); m end
const PDSEEDS = [ParameterSeed(frames = [PDM.frame_elements[1] => (; Iy = 1.0)])]
const PDROWS = [RecoveryRow(:Mz, 1, 0, 0.5), RecoveryRow(:deflection, 1, 2, 0.5), RecoveryRow(:u, 2, 1, 0.0),
                RecoveryRow(:reaction, 1, 1, 0.0)]
const BKM = _portal(P = 1e5, solve = false)
const BKSEEDS = [ParameterSeed(frames = [BKM.frame_elements[1] => (; Iy = 1.0)])]
const BKR = solve_buckling!(BKM; n = 3)
const BKPROB = Asap._BucklingProblem(BKM)    # 0066 §9c.3: B(λ), the bordered K(λ)
const PGRID, PSHELLS = _plate(4)
const SM = let m = Model(vec(PGRID), PSHELLS, Asap.AbstractLoad[NodeForce(PGRID[3, 3], ustrip.(u"N", [0.0u"N", 0.0u"N", -1e3u"N"]))])
    Asap._first_order_state!(m, "test"); assert_equilibrium(m); m
end
const FGRID, FSHELLS = _plate(4; membrane_only = true)
const RETAINED = [FGRID[1, 1], FGRID[5, 1], FGRID[1, 5], FGRID[5, 5], FGRID[3, 3]]
const FMODEL = Model(unique(n for s in FSHELLS for n in s.nodes), FSHELLS, Asap.AbstractLoad[])
const S1 = PSHELLS[1]
const X1 = [S1.nodes[a].position[c] for a in 1:3, c in 1:3]
# An unsymmetric ply stack (B ≠ 0): the coupling branch of the shell kernel.
const PLY_SEC = _angle_ply_section([(; t = 0.002, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ = 0.0, ρ = 1600.0),
                              (; t = 0.001, E1 = 140e9, E2 = 10e9, G12 = 5e9, ν12 = 0.3, θ = π / 4, ρ = 1600.0)])

# The model fixtures' concrete types: `Model` is parametric in its element and load
# types (A-50), so a target names the type of a model the tests build. FM is built from
# `Element[]` and `AbstractLoad[]`, as the frame callers build theirs.
const FMT = typeof(FM)

# name => (function, argument types)
const TARGETS = Pair{String, Tuple{Any, Any}}[
    ["global_K!(Element{$(nameof(T))})" => (Asap.global_K!, (typeof(ELS[T]),)) for (T, _) in RELEASES]...,
    "R!(Element)"                 => (Asap.R!, (Element{FixedFixed},)),
    "global_K!(ShellTri3)"        => (Asap.global_K!, (ShellTri3,)),
    "R!(ShellTri3)"               => (Asap.R!, (ShellTri3,)),
    "process!(ShellTri3)"         => (process!, (ShellTri3,)),
    "process_elements!(Model)"    => (Asap.process_elements!, (FMT,)),
    "factor_stiffness(Model)"     => (factor_stiffness, (FMT,)),
    # 0061: the model's link reduction T (built by process!/update!) and the reaction
    # rows that read it
    "_build_link_reduction(Model)" => (Asap._build_link_reduction, (FMT,)),
    "reactions!(Model)"           => (Asap.reactions!, (FMT,)),
    "_first_order_state!(Model)"  => (Asap._first_order_state!, (FMT, String)),
    "load_matrix(Model)"          => (load_matrix, (FMT, StiffnessFactor, Vector{Vector{Asap.AbstractLoad}})),
    "solve(StiffnessFactor)"      => (solve, (StiffnessFactor, Matrix{Float64})),
    "full_displacements"          => (full_displacements, (StiffnessFactor, Matrix{Float64})),
    "recovery_map(Model)"         => (recovery_map, (FMT, StiffnessFactor, Vector{RecoveryRow}, Vector{Vector{Asap.AbstractLoad}})),
    "demands!"                    => (demands!, (Matrix{Float64}, RecoveryMap, StiffnessFactor, Matrix{Float64})),
    "condense_floor"              => (condense_floor, (typeof(FMODEL), Vector{Node})),
    "displacement_tangent"        => (displacement_tangent, (FMT, StiffnessFactor, Vector{Float64}, Vector{ParameterSeed})),
    "displacement_adjoint"        => (displacement_adjoint, (FMT, StiffnessFactor, Vector{Float64}, Vector{Float64}, Vector{ParameterSeed})),
    "drift_participation(f, v)"   => (drift_participation, (FMT, StiffnessFactor, Vector{Float64}, Vector{Float64})),
    "drift_participation(f, V)"   => (drift_participation, (FMT, StiffnessFactor, Vector{Float64}, Matrix{Float64})),
    "linear_response(f)"          => (linear_response, (FMT, StiffnessFactor, Vector{Float64})),
    "solve_condensed"             => (solve_condensed, (RigidLinkCondensation, Model, Vector{Vector{Asap.AbstractLoad}})),
    # A-14: eigenvalue and P-Δ sensitivities
    "modal_tangent"               => (modal_tangent, (FMT, ModalResult, Vector{Int}, Vector{ParameterSeed})),
    "modal_cluster_tangent"       => (modal_cluster_tangent, (FMT, ModalResult, UnitRange{Int}, Vector{ParameterSeed})),
    "_buckling_B"                 => (Asap._buckling_B, (typeof(BKPROB), Float64)),
    "buckling_tangent"            => (buckling_tangent, (FMT, StiffnessFactor, BucklingResult, Vector{Int}, Vector{ParameterSeed})),
    "pdelta_tangent"              => (pdelta_tangent, (FMT, Vector{Float64}, Vector{ParameterSeed})),
    "pdelta_demand_tangent"       => (pdelta_demand_tangent, (FMT, Vector{RecoveryRow}, Vector{ParameterSeed})),
    "pdelta_demand_adjoint"       => (pdelta_demand_adjoint, (FMT, Vector{RecoveryRow}, Vector{Float64}, Vector{ParameterSeed})),
    # generic (number-type) kernels at Float64
    ["_frame_K_global($(nameof(T)))" => (Asap._frame_K_global,
        (typeof(ELS[T]), Vector{Float64}, Vector{Float64}, ntuple(_ -> Float64, 8)...)) for (T, _) in RELEASES]...,
    "_shell_K_global"             => (Asap._shell_K_global, (ShellTri3, Matrix{Float64}, ShellSection)),
    # A-44 piece 2: ShellTri3 on the MITC3+ kernel; the single-node-attachment check
    "_shell_local_K"              => (Asap._shell_local_K, (Matrix{Float64}, Float64, ShellSection, Float64, Bool)),
    "_shell_local_K(Br)"          => (Asap._shell_local_K, (Matrix{Float64}, Float64, ShellSection, Float64, Bool, Matrix{Float64})),
    "_add_shell_coupling!"        => (Asap._add_shell_coupling!, (Matrix{Float64}, Matrix{Float64}, Matrix{Float64}, Float64,
                                      SMatrix{3, 3, Float64, 9}, Matrix{Float64})),
    "_check_shell_attachment"     => (Asap._check_shell_attachment, (Model{Element{FixedFixed}, ShellTri3}, Vector{ShellTri3},
                                      Vector{Element{FixedFixed}}, Vector{Spring})),
    # A-44 piece 1: MITC3+ kernels (no caller yet)
    "_mitc3plus_shear_B!"         => (Asap._mitc3plus_shear_B!, (Matrix{Float64}, Matrix{Float64}, Matrix{Float64}, Float64)),
    "_add_mitc3plus_bending_shear!" => (Asap._add_mitc3plus_bending_shear!, (ntuple(_ -> Matrix{Float64}, 7)...,
                                      Matrix{Float64}, Float64, Matrix{Float64}, Matrix{Float64}, Float64)),
    "_condense_bubble!"           => (Asap._condense_bubble!, (Matrix{Float64}, Matrix{Float64})),
    "local_K(ShellTri3)"          => (Asap.local_K, (ShellTri3,)),
    # A-44 piece 4: shell recovery with the MITC3+ bubble
    "_shell_resultants!"          => (Asap._shell_resultants!, (Vector{Float64}, ShellTri3, Vector{Float64})),
    "ShellInternalForces(ShellTri3)" => (ShellInternalForces, (ShellTri3, Vector{Float64}, ShellForcesWorkspace)),
    "_frame_M_global"             => (Asap._frame_M_global, (Element{FixedFixed}, Vector{Float64}, Vector{Float64},
                                      Float64, Float64, Float64, Float64, MassMatrixType)),
    "_frame_Kg_global"            => (Asap._frame_Kg_global, (Element{FixedFixed}, Vector{Float64}, Vector{Float64}, Float64, ntuple(_ -> Float64, 8)...)),
    # 0062 piece 1: the exact beam-column kernel, every bending-release form
    ["_local_ΔK!($(nameof(T)))" => (Asap._local_ΔK!, (Matrix{Float64}, Type{T}, Float64, Float64,
        NTuple{2, Float64}, NTuple{2, Float64}, Symbol)) for T in (FixedFixed, FixedFree, FreeFixed, Asap.FreeFree)]...,
    "_shell_M_global"             => (Asap._shell_M_global, (ShellTri3, Matrix{Float64}, MassMatrixType)),
    "_shell_local_mass"           => (Asap._shell_local_mass, (Float64, Float64, Float64, Float64, MassMatrixType)),
    "_floor_element_K!"           => (Asap._floor_element_K!, (Asap._FloorElemWS{Float64}, Matrix{Float64},
                                      NTuple{3, Int}, Matrix{Float64}, Float64, Vector{Float64}, Vector{Float64})),
    # L5 S6a: strip support moments per load column, and the unit-load solve it shares
    "strip_line_support_moments"  => (strip_line_support_moments, (Vector{Float64}, Vector{Float64}, Matrix{Float64}, NTuple{2, Symbol})),
    "strip_line_support_moments(Dual EI)" => (strip_line_support_moments, (Vector{Float64},
                                      Vector{ForwardDiff.Dual{Nothing, Float64, 3}}, Matrix{Float64}, NTuple{2, Symbol})),
    "_strip_line_solve"           => (Asap._strip_line_solve, (Vector{Float64}, NTuple{2, Bool})),
]

@testset "Type stability" begin
    @testset "JET: $name" for (name, (f, tt)) in TARGETS
        nopt = length(JET.get_reports(_report_opt(f, tt)))
        ncall = length(JET.get_reports(JET.report_call(f, tt; target_modules = (Asap,))))
        aopt, acall, why = get(ALLOWED, name, (0, 0, ""))
        if (nopt, ncall) != (aopt, acall)
            println("JET $name: report_opt $nopt (allowed $aopt), report_call $ncall (allowed $acall)")
            nopt > aopt && _report_opt(f, tt) |> display
            ncall > acall && JET.report_call(f, tt; target_modules = (Asap,)) |> display
        end
        @test nopt == aopt
        @test ncall == acall
    end

    # The `_throw_*` filter hides only error paths: each method infers to `Union{}` on
    # its declared signature (it cannot return) and is `@noinline` (A-144).
    @testset "error-only helper $n" for n in THROW_HELPERS, m in methods(getfield(Asap, n))
        @test only(Base.return_types(getfield(Asap, n), Base.tuple_type_tail(m.sig))) === Union{}
        @test Base.uncompressed_ast(m).inlining == 2
    end

    @testset "@inferred (Float64)" begin
        for (T, _) in RELEASES
            @inferred Asap._frame_K_global(ELS[T], [0.0, 0, 0], [3.0, 4, 2], 2e11, 8e10, 0.01, 1e-4, 5e-5, 2e-5, Inf, Inf)
            @inferred Asap.global_K!(ELS[T])
        end
        @inferred Asap._frame_Λ([0.6, 0.8, 0.0], π / 2)
        @inferred Asap._fill_R12!(zeros(12, 12), ntuple(i -> Float64(i), 9))
        @inferred Asap.R!(ELS[FixedFixed])
        @inferred Asap._shell_K_global(S1, X1, S1.section)
        @inferred Asap._shell_local_K(S1._ecoords_e, S1.area, S1.section, 1.0, false)
        @inferred Asap._shell_local_K(S1._ecoords_e, S1.area, PLY_SEC, 1.0, false, zeros(8, 18))
        @inferred Asap._mitc3plus_shear_B!(zeros(2, 20), zeros(1, 20), S1._ecoords_e, Asap.MITC3PLUS_D)
        @inferred Asap._add_mitc3plus_bending_shear!(zeros(20, 20), zeros(3, 18), zeros(3, 18), zeros(2, 20),
            zeros(2, 20), zeros(1, 20), zeros(3, 2), S1._ecoords_e, S1.area, Matrix(1.0I, 3, 3),
            Matrix(1.0I, 2, 2), Asap.MITC3PLUS_D)
        @inferred Asap._condense_bubble!(zeros(18, 18), Matrix(1.0I, 20, 20))
        @inferred Asap.global_K!(S1)
        @inferred condense_floor(FMODEL, RETAINED)
        @inferred displacement_tangent(FM, FMF, FM.u, SEEDS)
        @inferred displacement_adjoint(FM, FMF, FM.u, DJDU, SEEDS)
        @inferred drift_participation(FM, FMF, FM.u, DJDU)
        @inferred linear_response(FM, FMF, DJDU)
        @inferred Asap._frame_M_global(ELS[FixedFixed], [0.0, 0, 0], [3.0, 4, 2], 0.01, 1e-4, 5e-5, 2e-5, MASS_CONSISTENT)
        @inferred Asap._frame_Kg_global(ELS[FixedFixed], [0.0, 0, 0], [3.0, 4, 2], -1e3, Asap._frame_section_props(ELS[FixedFixed])...)
        @inferred Asap._shell_M_global(S1, X1, MASS_LUMPED)
        @inferred modal_tangent(FM, FMR, [1], SEEDS)
        @inferred modal_cluster_tangent(FM, FMR, 1:1, SEEDS)
        @inferred pdelta_tangent(PDM, PDM.u, PDSEEDS)
        @inferred pdelta_demand_tangent(PDM, PDROWS, PDSEEDS)
        @inferred pdelta_demand_adjoint(PDM, PDROWS, ones(length(PDROWS)), PDSEEDS)
        @inferred buckling_tangent(BKM, factor_stiffness(BKM), BKR, [1], BKSEEDS)
    end
end
