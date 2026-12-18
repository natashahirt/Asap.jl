# reference_check (0023 D164b): the refusals, and the row it appends. The one row this file
# records is removed again, so the ledger sees only the published checks.
@testset "reference_check" begin
    ok = (; source = "s", reference = "Eq. 1, PDF p. 1", label = "x", kind = :value,
          expected = 1.0, value = 1.0, unit = "1", rtol = 1e-9)
    n = length(REFERENCE_ROWS)
    for bad in ((; source = ""), (; reference = ""), (; label = ""))
        @test_throws ArgumentError reference_check(; merge(ok, bad)...)
    end
    for (rtol, atol) in ((0, 0), (-1e-9, 1.0), (1e-9, -1.0))
        @test_throws ArgumentError reference_check(; merge(ok, (; rtol, atol))...)
    end
    @test_throws ArgumentError reference_check(; merge(ok, (; kind = :table))...)
    @test length(REFERENCE_ROWS) == n                       # refusals append nothing
    @test !reference_check(; merge(ok, (; value = 1.0 + 2e-9))...)
    @test REFERENCE_ROWS[end] == (; source = "s", reference = "Eq. 1, PDF p. 1", label = "x", kind = :value,
                                  expected = 1.0, value = 1.0 + 2e-9, unit = "1", rtol = 1e-9, atol = 0.0,
                                  judgment = false, pass = false)
    @test_throws ArgumentError reference_check(; ok...)    # the same key again
    pop!(REFERENCE_ROWS)
    @test length(REFERENCE_ROWS) == n
end
