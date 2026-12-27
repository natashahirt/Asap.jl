# Proposal 0060 §5 T7: writes from many tasks into one model's edit log. Run the suite at
# `-t 4` for this to exercise threads; at `-t 1` the same writes run on one thread.
# A non-atomic increment would lose counts only under a race, so this test does not
# reliably catch that mutant (0060 §5, T7): the counters are `@atomic` by construction.
using Asap, Test

const _TH_SEC1 = Section(; A = 0.01, E = 200e9, G = 80e9, Iz = 1e-4, Iy = 5e-5, J = 2e-5, ρ = 7850.0)
const _TH_SEC2 = Section(; A = 0.012, E = 200e9, G = 80e9, Iz = 1.3e-4, Iy = 6e-5, J = 2.5e-5, ρ = 7850.0)

# A cantilevered chain of `n` frame elements along X, loaded at its tip.
function _th_chain(n, sec)
    ns = [Node([4.0 * i / n, 0.0, 0.0], i == 0 ? :fixed : :free) for i in 0:n]
    els = Element[Element(ns[i], ns[i + 1], sec) for i in 1:n]
    m = Model(ns, els, Asap.AbstractLoad[NodeForce(ns[end], [0.0, 1e3, -1e4])])
    process!(m)
    return m
end

@testset "T7: writes from many tasks are all counted; readers pass after update!" begin
    n, reps = 400, 25
    m = _th_chain(n, _TH_SEC1)
    Asap._first_order_state!(m, "test")
    log = m._log
    before = Asap._counts(log)
    Threads.@threads for i in 1:n
        el = m.frame_elements[i]
        for r in 1:reps
            el.section = isodd(r) ? _TH_SEC2 : _TH_SEC1   # the last write (r = reps, odd) leaves SEC2
        end
    end
    after = Asap._counts(log)
    @test after[2] - before[2] == n * reps                      # every write counted, none lost
    @test after[[1, 3, 4, 5]] == before[[1, 3, 4, 5]]           # no other level moved
    @test log.first[2].field === :section                       # the first edit is noted
    @test_throws "field `section`" Asap._first_order_state!(m, "test")                    # pending: readers refuse
    update!(m; values_only = true)
    @test Asap._pending(log) == (0, 0, 0, 0, 0)
    Asap._first_order_state!(m, "test")
    fresh = _th_chain(n, _TH_SEC2)
    Asap._first_order_state!(fresh, "test")
    @test m.u == fresh.u                                        # exactly a fresh build
end
