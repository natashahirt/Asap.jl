# Speed benchmarks

`benchmarks.jl` times Asap's hot paths at representative sizes (fixed grids, fixed
seeds). `compare.jl` runs them in worker processes, in two modes on one mechanism: the
same `benchmarks.jl`, the same worker, and the same tuning and timing code. This is a
separate environment: BenchmarkTools is not a dependency of Asap.

- **The merge gate** (`--base`) compares this tree with a base tree, timed alternately
  in one job. It reads no stored numbers.
- **The benchmark history** (`--save-baseline`, `--merge-baseline`) records
  `baseline.json` on the reserved cluster node type. It is never a merge gate.

Every run needs `OMP_CANCELLATION=TRUE OMP_PROC_BIND=TRUE` set before Julia starts (SPRAL
SSIDS, the eigen group), and `OMP_NUM_THREADS=1` to keep SSIDS on one thread like BLAS.

## The merge gate: paired

menegroth's cluster gate runs it as its `bench` step, with this tree at the gated Asap
commit and the base at main's Asap pointer. To run it by hand (both environments
instantiated first):

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'         # once, in each tree
julia --project=benchmark benchmark/compare.jl --base=<base Asap tree> [--rounds=N]
```

**The base is the judge.** The gate's configuration, `benchmark/gate.toml` (tolerance,
re-runs, rounds, allocation jitter), and its benchmark list are the base's, never the judged
commit's: a change to either takes effect for the merges after it. (A base older than
`gate.toml` uses the judged tree's, and the log says so loudly.) The menegroth gate pins the
base's benchmark environment to the judged tree's Manifest, so only Asap differs between the
sides; any shared dependency that still differs is printed.

Each tree's own `benchmark/benchmarks.jl` is loaded in a worker of its own (`-t 1`, its
own `benchmark/` environment). Each benchmark is tuned on this tree and the base gets the
same evals. Then, over `rounds` (15) rounds, every benchmark runs for 0.25 s on each side,
and the side that goes first alternates. Each side keeps its minimum time and its smallest
allocation count. The gate fails, naming each benchmark, when

- `min(this) / min(base)` is above **1.10**, and stays above it on two fresh paired
  measurements of that benchmark (each `rounds` rounds), or
- the **allocation count** grew beyond the benchmark's measured run-to-run jitter
  (`alloc_jitter`; 0 for most benchmarks), or
- a base benchmark is **missing or throws** in this tree, unless this tree's `gate.toml`
  names it in `removed` (a visible, reviewed removal; empty the list in the next commit).

Allocated bytes are printed (as a ratio) but not gated. Benchmarks new in this tree, removed
by it, or throwing on the base are not gated; the log says "N benchmarks not gated: …" and
lists each. Both sides share the machine at the same time, so the gate needs neither a quiet
nor a reserved machine.

The gate compares each merge only with its base, so a slowdown under 10 % per merge can add
up across merges; the absolute record (the speed ledger and this history) is the backstop
for that creep.

## The benchmark history: `baseline.json`

The history is recorded on one reserved node type of the Engaging cluster, off the merge
path: menegroth's `scripts/tools/cluster_gate.sh --record-baseline <asap-rev>` runs

```sh
for i in 1 2 3 4 5; do julia --project=benchmark benchmark/compare.jl --save-baseline --out=/tmp/run$i.json; done
julia --project=benchmark benchmark/compare.jl --merge-baseline /tmp/run*.json
```

on a whole node of that type. Each run tunes every benchmark and runs it for 3 s in one
worker on this tree; `baseline.json` is the per-benchmark median over the runs (smallest
allocation count), with the machine it was recorded on. Commit a new `baseline.json` with
a change that is meant to move the numbers, and say so in the commit message.

## What is measured

| group | benchmark | size |
|---|---|---|
| frame | `process!`, `solve!(; reprocess = true)`, `factorize!`, back-substitution | 12×12×8 moment frame: 3848 elements, 8112 free DOFs |
| kernels | `global_K!` per release type, `R!` (frame, shell), `global_K!`/`process!` (ShellTri3) | one element |
| shell | `process!`, `factorize!`, back-substitution; `recovery_map` and `demands!` for every resultant of every shell (57,600 rows) over the 36-cell unit basis (A-8 pieces 4–5) | 60×60 plate, 7200 ShellTri3 (nova e6c6 floors: 6423–16162) |
| floor | `condense_floor` | 4608 membrane triangles, 25 retained nodes |
| mesh | `Shell` (Ruppert path: column Nodes, patches, a core opening, refinement) | the U-8 condensation floor: 48 × 32 m, ~32,000 ShellTri3 |
| derivatives | `displacement_tangent` (10 seeds), `displacement_adjoint` (1000 seeds) | the solved frame |
| lowrank | `changed_solve` (one member removed), `change_ranking` (every member's removal, one output) (proposal 0039) | the solved frame |
| modal | `modal_analysis(; n_modes = 10)`; `modal_tangent` (modes 1-3, 5 seeds) | 5×5×4 frame, 864 free DOFs |
| eigen | the certified sparse eigen solve (proposal 0066 T12): `modal_analysis(; n_modes = 10)` at 8112 and 52 500 free DOFs; the exact frame `solve_buckling!(; n = 6)` and `critical_load_factor` at 8112; σ-form `solve_buckling!(σ; n = 6)` at 48 594 | `frame_grid(12, 12, 8)` (with lateral and gravity loads for buckling), `frame_grid(24, 24, 14)`, `shell_plate(90)` |
| nonlinear | `solve_pdelta!`; `buckling_tangent` (mode 1, 5 seeds), `pdelta_tangent` (5 seeds, state at tol = 1e-10) | 3×3×4 frame, fresh model per sample (`solve_pdelta!`) |

Runs use one Julia thread and one BLAS thread (`-t 1`, `BLAS.set_num_threads(1)`):
allocation counts depend on the thread count, and single-threaded times vary much
less on a shared machine.

## Noise and the threshold

**The paired gate (31 Dec 2026).** Measured on the Mac (Apple M5 Pro, 18 cores) while other
sessions' Julia jobs held the load average at 35-75, far noisier than a cluster node:

- Asap 1711cfc against itself (A/A, 15 rounds, 44 benchmarks, 48 min): first-pass ratios
  0.59-1.29; 12 above 1.05 and 6 above 1.10. Every one fell back on a re-run, so the gate
  passed even at 5 %.
- 1711cfc with a planted slowdown (`global_K!(::Element)` computes the local stiffness twice)
  against 1711cfc (5 rounds): the five frame `global_K!` kernels failed at 1.42-1.60 on all
  three measurements; `frame/process!`, which calls it 3848 times, came out 1.07-1.17. At 5 %,
  three unrelated benchmarks (`shell/process!`, `mesh/Shell(U-8 floor)`,
  `strip_split_tangent(20x20 floor)`) also stayed above it through both re-runs; at 10 %,
  none did.

So the tolerance (`gate.toml`) is 10 %, with two confirming re-runs. Both tests should be repeated on the
cluster's bench step, whose node is shared but far less loaded; if its A/A spread is a few
per cent, the tolerance can come down.

**The history.** Current baseline: recorded at Asap main 12bdf6a (0.6.0) in piece 0 of the production
review, on the baseline machine (Apple M5 Pro, Julia 1.12.4, `-t 1`, one BLAS thread)
over 8 runs of the whole suite, each in its own process, 2026-12-11, each run started
only when no other Julia process was running (checked with `pgrep` before each run;
load average 1.2-3.0 from other work). `baseline.json` is the per-benchmark median of
those 8 runs (allocations: the smallest count). Run spreads are wider than on
2026-12-04 (most 10-15 %, up to 24 %), so the shared machine was not as quiet as then;
the gate's tolerance and re-run rule below are unchanged.

Against the 2026-12-04 baseline (A-7 step 6, 0.5.0) the large moves come from merged
work, not from this re-record: `frame/process!` −78 % and `frame/solve!(reprocess)`
−50 % (A-50 Model merge), `nonlinear/solve_pdelta!` −66 %, released `global_K!` −44 %
and 0 allocations, `shell/demands!` −36 % and `shell/recovery_map` −31 %;
`shell/process!` +7.7 % and `kernels/process!(ShellTri3)` +15 % (A-44 MITC3+ element).

| benchmark | median | run spread | allocations | bytes |
|---|---|---|---|---|
| derivatives/displacement_adjoint(1000) | 6.65 ms | 15.0 % | 84 716 | 8.0 MiB |
| derivatives/displacement_tangent(10) | 20 ms | 12.0 % | 239 401 | 28.0 MiB |
| floor/condense_floor | 10.3 ms | 3.2 % | 29 833 | 30.0 MiB |
| frame/backsub | 1 ms | 15.2 % | 20 | 262.5 KiB |
| frame/demands! | 92.2 µs | 13.7 % | 0 | 0 B |
| frame/factorize! | 35.8 ms | 13.1 % | 67 | 47.1 MiB |
| frame/process! | 13.7 ms | 15.3 % | 60 345 | 33.1 MiB |
| frame/recovery_map | 49.5 ms | 6.0 % | 73 782 | 27.2 MiB |
| frame/solve!(reprocess) | 52 ms | 10.3 % | 66 542 | 81.1 MiB |
| kernels/R!(Element) | 24.3 ns | 14.0 % | 0 | 0 B |
| kernels/R!(ShellTri3) | 82 ns | 10.5 % | 2 | 144 B |
| kernels/global_K!(ShellTri3) | 3.41 µs | 11.5 % | 20 | 9.1 KiB |
| kernels/global_K!(fixedfixed) | 837 ns | 12.5 % | 0 | 0 B |
| kernels/global_K!(fixedfree) | 1.16 µs | 11.4 % | 0 | 0 B |
| kernels/global_K!(freefixed) | 1.12 µs | 10.1 % | 0 | 0 B |
| kernels/global_K!(freefree) | 1.32 µs | 10.4 % | 0 | 0 B |
| kernels/global_K!(joist) | 1.32 µs | 5.4 % | 0 | 0 B |
| kernels/process!(ShellTri3) | 3.55 µs | 12.0 % | 28 | 9.5 KiB |
| modal/modal_analysis(10) | 176 ms | 10.7 % | 2 843 | 76.8 MiB |
| modal/modal_tangent(1:3  5) | 8.57 ms | 11.7 % | 44 897 | 13.5 MiB |
| nonlinear/buckling_tangent(1  5) | 7 ms | 24.2 % | 89 994 | 18.9 MiB |
| nonlinear/pdelta_tangent(5) | 3.33 ms | 19.7 % | 32 551 | 11.1 MiB |
| nonlinear/solve_pdelta! | 3.24 ms | 18.2 % | 3 590 | 6.1 MiB |
| shell/backsub | 1.87 ms | 3.6 % | 20 | 708.0 KiB |
| shell/demands!(57600 rows  36 cells) | 7.31 ms | 0.9 % | 0 | 0 B |
| shell/factorize! | 48.7 ms | 1.8 % | 67 | 102.5 MiB |
| shell/process! | 72.9 ms | 3.3 % | 237 932 | 190.7 MiB |
| shell/recovery_map(57600 rows  36 cells) | 19.3 ms | 5.6 % | 115 722 | 66.7 MiB |
| tributary/strip_split(10-gon) | 5.82 µs | 9.4 % | 290 | 19.9 KiB |
| tributary/strip_split(6x8) | 1.52 µs | 7.1 % | 126 | 6.6 KiB |
| tributary/strip_split(6x8  two axes) | 11 µs | 10.9 % | 557 | 27.6 KiB |
| tributary/strip_split(L  free edge  two holes  two axes) | 2.21 ms | 0.6 % | 5 703 | 454.5 KiB |
| tributary/strip_split(L  two axes) | 1.22 ms | 0.5 % | 2 259 | 175.2 KiB |

The stored-baseline gate this history used to serve (a 15 % tolerance on the median) was
set from the first baseline (c914b3f, 8 runs on 2026-12-03, load average 2-12). Its noise
notes still describe the suite:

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
  benchmarks, so any growth fails. The paired runs added `eigen/modal_analysis(10, 8k)`
  (35 463-35 602 over four processes) and `eigen/solve_buckling!(6, 8k)` (see the eigen
  group) to `gate.toml`'s `alloc_jitter`. `displacement_tangent(10)` varies between runs
  (by up to 6 in the first baseline, 397 091-397 097; by 2 at A-7 step 6, 339 949-339 951;
  an object-identity-dependent hash table in the seed handling is the likely cause),
  so it may grow by 6 before failing.
- **Bytes.** Allocated bytes varied between runs for 5 benchmarks with identical
  allocation counts in the first baseline (both `factorize!`, frame `solve!`, shell `process!` and
  `displacement_tangent`) and for 4 at A-7 step 6 (frame `factorize!`, frame `solve!`, shell
  `process!` and `displacement_tangent`), so they are not gated; the ratio is printed.

## Why there is no gate in GitHub CI

The paired gate runs in menegroth's cluster gate, not in GitHub CI: the full suite takes
the better part of an hour per pair. Type instabilities, the usual cause of new
allocations, are also caught by the JET job in CI (`test/test_type_stability.jl`).

### The eigen group (proposal 0066 T12, 24 Dec 2026)

Median over 5 separate julia processes (`-t 1`, one BLAS thread, Apple M5 Pro), before the
gate machine's baseline is re-recorded with them:

| benchmark | median | run spread | allocations | bytes |
|---|---|---|---|---|
| eigen/modal_analysis(10, 8k) | 482 ms | 0.2 % | 35 251 | 166 MiB |
| eigen/modal_analysis(10, 52k) | 14.2 s | 0.9 % | 209 249 | 1.41 GiB |
| eigen/solve_buckling!(6, 8k) | 1.90 s ‡ | 0.4 % | 6 455 963–6 455 966 ‡ | 1.10 GiB ‡ |
| eigen/critical_load_factor(8k) | 897 ms ‡ | 6.6 % | 1 466 005 ‡ | 570–590 MiB ‡ |
| eigen/solve_buckling!(σ, 6, 49k) | 1.08 s | 2.1 % | 377 781–377 826 | 1.17 GiB |

‡ Proposal 0066 piece 2b (25 Dec 2026) changes these two rows: local bordering (B(λ) has a
border row only for the slots active at some count so far; none in this frame's window, so
B = K) and `critical_load_factor` on the same SSIDS search. The allocations are 2b's; the
times are piece 3's and are not yet re-measured on a quiet machine. Concurrent runs against
piece 3 (min and median of 9, load 9–18) gave 2b/piece 3 = 0.99–1.01× for
`solve_buckling!(6, 8k)` and 0.79–0.87× for `critical_load_factor(8k)`. The allocation count
is the per-slot border state (about 4 per candidate slot per count, 10 624 slots), not bytes.
The SSIDS scaling (0066 §2.7, 25 Dec 2026) left both rows' times unchanged: against 2a93f6f,
concurrent, 1.00–1.01× (min) for `solve_buckling!(6, 8k)` and 0.77–0.99× for
`critical_load_factor(8k)`; the allocations above are measured with it.

The exact frame solve at 52 500 DOFs (about 37 s for 6 roots, 38 s for `critical_load_factor`
before piece 2b; not re-measured on a quiet machine since)
is a curve in `scaling.jl`, not a gated entry: one sample per run would hold the suite.

SSIDS (the sparse indefinite LDLᵀ behind every eigen and exact buckling count) runs on OpenMP
threads, which `-t 1` and the one BLAS thread do not limit; set `OMP_NUM_THREADS` to pin it.
Its numbers are not comparable with CHOLMOD's single-thread ones, and a gate machine with a
different core count gives different times.
