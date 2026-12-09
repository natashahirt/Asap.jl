# Speed benchmarks

`benchmarks.jl` times Asap's hot paths at representative sizes (fixed grids, fixed
seeds); `compare.jl` runs them and compares with `baseline.json`. This is a separate
environment: BenchmarkTools is not a dependency of Asap.

## Before merging into `main`

Timing is not run in GitHub CI (shared runners are too noisy). Run the gate locally,
on a quiet machine (no other Julia jobs), from the repository root:

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'   # once
julia -t 1 --project=benchmark benchmark/compare.jl
```

It fails, naming each benchmark, when

- the **median** time is more than **15 %** above the baseline, and stays above it
  on two immediate re-runs of that benchmark, or
- the **allocation count** grew beyond the benchmark's measured run-to-run jitter
  (0 for every benchmark except `displacement_tangent(10)` and `modal_tangent(1:3, 5)`,
  see `ALLOC_JITTER`; modal_tangent: 44 898-44 906 over five runs on two commits, 7 Dec 2026).

Allocated bytes are printed (as a ratio) but not gated; see below.

The baseline is specific to the machine, Julia version and thread count, and
`compare.jl` refuses to compare across them. To gate a branch on another machine,
record a baseline from `main` there first and compare the branch with it:

```sh
git switch main
for i in 1 2 3 4 5; do julia -t 1 --project=benchmark benchmark/compare.jl --save-baseline --out=/tmp/run$i.json; done
julia --project=benchmark benchmark/compare.jl --merge-baseline /tmp/run*.json
git switch branch && julia -t 1 --project=benchmark benchmark/compare.jl
```

(`--save-baseline` alone records a single run; the merge makes the baseline the
per-benchmark median over separate processes, which is far less noisy.)

Commit a new `baseline.json` only with a change that is meant to move the numbers
(a speed-up, or an accepted cost), and say so in the commit message.

## What is measured

| group | benchmark | size |
|---|---|---|
| frame | `process!`, `solve!(; reprocess = true)`, `factorize!`, back-substitution | 12×12×8 moment frame: 3848 elements, 8112 free DOFs |
| kernels | `global_K!` per release type, `R!` (frame, shell), `global_K!`/`process!` (ShellTri3) | one element |
| shell | `process!`, `factorize!`, back-substitution; `recovery_map` and `demands!` for every resultant of every shell (57,600 rows) over the 36-cell unit basis (A-8 pieces 4–5) | 60×60 plate, 7200 ShellTri3 (nova e6c6 floors: 6423–16162) |
| floor | `condense_floor` | 4608 membrane triangles, 25 retained nodes |
| derivatives | `displacement_tangent` (10 seeds), `displacement_adjoint` (1000 seeds) | the solved frame |
| modal | `modal_analysis(; n_modes = 10)`; `modal_tangent` (modes 1-3, 5 seeds) | 5×5×4 frame, 864 free DOFs (dense eigensolve) |
| nonlinear | `solve_pdelta!`; `buckling_tangent` (mode 1, 5 seeds), `pdelta_tangent` (5 seeds, state at tol = 1e-10) | 3×3×4 frame, fresh model per sample (`solve_pdelta!`) |

Runs use one Julia thread and one BLAS thread (`-t 1`, `BLAS.set_num_threads(1)`):
allocation counts depend on the thread count, and single-threaded times vary much
less on a shared machine.

## Noise and the threshold

Current baseline: recorded at A-7 step 6 (Asap 0.5.0, plain-SI core) on the
baseline machine (Apple M5 Pro, Julia 1.12.4, `-t 1`, one BLAS thread) over 8 runs
of the whole suite, each in its own process, 2026-12-04, with no other Julia
process running (checked with `ps` before each run; load average 1.5-2.8).
`baseline.json` is the per-benchmark median of those 8 runs (allocations: the
smallest count).

| benchmark | median | max deviation of a run from the 8-run median | allocations | bytes |
|---|---|---|---|---|
| frame/process! | 62.5 ms | 19.9 % (two runs 12.7 %, 19.9 %; others ≤ 2.2 %) | 2 471 461 | 81.9 MiB |
| frame/solve!(reprocess) | 105.0 ms | 1.6 % | 2 722 383 | varies |
| frame/factorize! | 34.7 ms | 0.4 % | 57; 67 since 7 Dec 2026 (the A-10 pivot test: `diag(F)`, `F.p`, the result, per factorization) | varies |
| frame/backsub | 962 µs | 2.2 % | 20 | 262 KiB |
| shell/process! | 67.7 ms | 1.6 % | 317 120 | varies |
| shell/factorize! | 47.3 ms | 0.4 % | 57; 67 since 7 Dec 2026 (as frame) | 102 MiB |
| shell/backsub | 1.80 ms | 1.4 % | 20 | 708 KiB |
| floor/condense_floor | 10.4 ms | 0.5 % | 29 837 | 30.0 MiB |
| derivatives/displacement_tangent(10) | 20.8 ms | 1.6 % | 339 949-339 951 | varies |
| derivatives/displacement_adjoint(1000) | 6.62 ms | 1.4 % | 107 299 | 9.2 MiB |
| modal/modal_analysis(10) | 182 ms | 0.2 % | 390 251 | 86.4 MiB |
| nonlinear/solve_pdelta! | 9.65 ms | 4.3 % | 302 840 | 17.0 MiB |
| kernels/global_K!(fixedfixed) | 830 ns | 2.0 % | 0 | 0 B |
| kernels/global_K!(fixedfree) | 2.08 µs | 2.5 % | 28 | 7.0 KiB |
| kernels/global_K!(freefixed) | 2.07 µs | 2.7 % | 28 | 7.0 KiB |
| kernels/global_K!(freefree) | 2.33 µs | 2.0 % | 29 | 6.1 KiB |
| kernels/global_K!(joist) | 2.33 µs | 1.3 % | 29 | 6.1 KiB |
| kernels/R!(Element) | 36.5 ns | 66.2 % (one run; others ≤ 0.7 %) | 2 | 80 B |
| kernels/R!(ShellTri3) | 82.2 ns | 1.1 % | 2 | 144 B |
| kernels/global_K!(ShellTri3) | 2.78 µs | 1.3 % | 21 | 6.3 KiB |
| kernels/process!(ShellTri3) | 3.08 µs | 0.6 % | 39 | 7.4 KiB |

On this quiet machine 2 of the 168 run-benchmark pairs were more than 15 % above
the median (one run each of `frame/process!` and `R!(Element)`).

The tolerance and the re-run rule below were set from the first baseline (c914b3f,
8 runs on 2026-12-03 with the machine shared with other Julia jobs, load average
2-12), which was much noisier; they are kept.

What this means for the gate:

- **Time.** 15 of 21 benchmarks never moved more than 7 % from their median. The
  other six (the back-substitutions, the two derivative benchmarks, `solve!` and
  shell `process!`) are short or memory-bound and show occasional one-run spikes
  of 15-36 %: 9 of the 168 run-benchmark pairs were more than 15 % above the
  median. A single-shot 15 % gate would therefore fail a clean branch on most runs
  of the suite (21 benchmarks × 5 %). 15 % is about twice the 7 % worst deviation
  of the steady benchmarks, so a real 15 % slowdown is outside their noise; the
  spikes are handled by re-running a benchmark that fails, immediately, twice, and
  failing only if all three runs exceed 15 %. A smaller tolerance (10 %) would sit
  inside the spike band of the noisy six and need many more re-runs; regressions
  below 15 % are caught only on a quiet machine, by reading the printed ratios.

  Checked on three gate runs against the first baseline (same code): in two of them
  several benchmarks came out 3.5-4.1× slower on their first run (most likely the
  process sharing or landing on efficiency cores) and all recovered on the first
  re-run, so both passed. With the baseline of `frame/process!` lowered by 30 % and
  one allocation removed from `global_K!(fixedfixed)` (an injected regression), the
  gate failed on exactly those two (`frame/process!` 1.75, 1.40, 1.41× on its three
  runs). If a failure looks like such a spike (≈4×, on unrelated benchmarks), run
  the gate again before investigating.
- **Allocations.** The counts were identical in all 8 runs for 20 of 21
  benchmarks, so any growth fails. `displacement_tangent(10)` varies between runs
  (by up to 6 in the first baseline, 397 091-397 097; by 2 at A-7 step 6, 339 949-339 951;
  an object-identity-dependent hash table in the seed handling is the likely cause),
  so it may grow by 6 before failing.
- **Bytes.** Allocated bytes varied between runs for 5 benchmarks with identical
  allocation counts in the first baseline (both `factorize!`, frame `solve!`, shell `process!` and
  `displacement_tangent`) and for 4 at A-7 step 6 (frame `factorize!`, frame `solve!`, shell
  `process!` and `displacement_tangent`), so they are not gated; the ratio is printed.

## Why there is no gate in GitHub CI

Timing is not gated in CI: shared runners vary by more than the tolerance. Neither
are allocation counts: the baseline is per machine and Julia version (counts change
with the Julia patch release, which CI's `1.12` floats over, and with the platform),
there is no Linux baseline yet, and one benchmark is not deterministic. Allocation
regressions are caught by `compare.jl` locally, and type instabilities, the usual
cause of new allocations, by the JET job in CI (`test/test_type_stability.jl`).
