#!/bin/bash
# Recalibrate the invariance suite on ORCD Engaging (proposal 0104 A3, A6 step 1), from an
# Asap checkout on the cluster at the commit to calibrate (after 1.0.0: the final code).
#
#   test/invariance/cluster/recalibrate.sh submit [--hit-rate]
#
# submits, as dependent jobs on mit_preemptable (requeued on preemption):
#   setup        instantiate and precompile test/invariance (one job, so no parallel compile)
#   cal <k>      array: run_seeds.jl on block k of [calibrate] in seeds.toml
#   calibrate    calibrate.jl over every block (fails, naming them, if any block is missing);
#                writes test/invariance/tolerances.toml in the checkout
#   fa <k>       array: run_seeds.jl on block k of [false_alarm], judged with the new τ,
#                fixtures kept for failing cases
#   summary      summarize.jl over the false-alarm blocks
#   hitrate      (--hit-rate) run_mutations.jl, [hit_rate] sets on 32 cores
# and prints the job ids. Results go to $RUN (printed); nothing is committed or pushed:
# the coordinator reviews tolerances.toml and summary.txt and commits them with the reason
# (build-practices 17). Nothing here mails or resubmits itself.
#
# Depots: $RUN/depot (setup's) over the gate's shared depot, which is only read; every other
# job writes to a private layer of its own on top (emptied per attempt), so a node of another
# CPU model recompiles into its own layer and never replaces a cache another node has loaded
# (gate_job.sh, gates 20261221-145322 and -214151).
set -euo pipefail
STEP="${1:?step}"
# sbatch runs a spooled copy of this script, so jobs take the checkout from RECAL_HOME
HERE="${RECAL_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SUITE="$(dirname "$HERE")"
ASAP="$(cd "$SUITE/../.." && pwd)"
export PATH="$HOME/.juliaup/bin:$PATH"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_MAX_NUM_PRECOMPILE_FILES=200
# SPRAL SSIDS (every modal and buckling call) reads both before Asap loads; setting them
# in-process has no effect (menegroth scripts/runners/cluster/env.sh, 0066 §9b N1)
export OMP_CANCELLATION=TRUE OMP_PROC_BIND=TRUE
SHARED_DEPOT="${SHARED_DEPOT:-$HOME/orcd/pool/julia_depot_gate}"
PARTITION="${PARTITION:-mit_preemptable}"
CAP=7200                                   # seconds per block: a hang is a failure, not a lost run

seedval() {  # seedval <table> <key>
    julia --startup-file=no -e 'using TOML; print(TOML.parsefile(ARGS[1])[ARGS[2]][ARGS[3]])' "$HERE/seeds.toml" "$1" "$2"
}

if [ "$STEP" = submit ]; then
    SHA="$(git -C "$ASAP" rev-parse --short HEAD)"
    [ -z "$(git -C "$ASAP" status --porcelain -- src ext test/invariance)" ] ||
        { echo "recalibrate: the checkout has uncommitted changes; calibrate a commit" >&2; exit 1; }
    RUN="${RUN:-$HOME/orcd/pool/asap-quality/recal-$SHA-$(date +%Y%m%d-%H%M%S)}"
    mkdir -p "$RUN/logs" "$RUN/cal" "$RUN/fa"
    ncal=$(( ($(seedval calibrate last) - $(seedval calibrate first) + 1 + $(seedval calibrate block) - 1) / $(seedval calibrate block) ))
    nfa=$(( ($(seedval false_alarm last) - $(seedval false_alarm first) + 1 + $(seedval false_alarm block) - 1) / $(seedval false_alarm block) ))
    sb() {  # sb <name> <sbatch args...> -- <step args>
        local name="$1"; shift
        sbatch --parsable --job-name="asap-recal-$name" --partition="$PARTITION" --requeue \
               --open-mode=append --output="$RUN/logs/$name-%A_%a.out" \
               --export=ALL,RUN="$RUN",RECAL_HOME="$HERE" "$@"
    }
    j0=$(sb setup --cpus-per-task=4 --mem=16G --time=2:00:00 "$HERE/recalibrate.sh" setup)
    j1=$(sb cal --array=0-$((ncal - 1)) --cpus-per-task=1 --mem=4G --time=3:00:00 \
            --dependency=afterok:$j0 "$HERE/recalibrate.sh" cal)
    j2=$(sb calibrate --cpus-per-task=1 --mem=8G --time=1:00:00 --dependency=afterany:$j1 "$HERE/recalibrate.sh" calibrate)
    j3=$(sb fa --array=0-$((nfa - 1)) --cpus-per-task=1 --mem=4G --time=3:00:00 \
            --dependency=afterok:$j2 "$HERE/recalibrate.sh" fa)
    j4=$(sb summary --cpus-per-task=1 --mem=8G --time=1:00:00 --dependency=afterany:$j3 "$HERE/recalibrate.sh" summary)
    echo "run $RUN (Asap $SHA)"
    echo "setup $j0"; echo "cal $j1 ($ncal blocks)"; echo "calibrate $j2"; echo "fa $j3 ($nfa blocks)"; echo "summary $j4"
    if [ "${2:-}" = --hit-rate ]; then
        j5=$(sb hitrate --cpus-per-task=32 --mem=64G --time=2-00:00:00 --dependency=afterok:$j2 "$HERE/recalibrate.sh" hitrate)
        echo "hitrate $j5"
    fi
    exit 0
fi

: "${RUN:?RUN is set by submit}"
TASK="$STEP${SLURM_ARRAY_TASK_ID:+-$SLURM_ARRAY_TASK_ID}"
if [ "$STEP" = setup ]; then
    export JULIA_DEPOT_PATH="$RUN/depot:$SHARED_DEPOT"
else
    rm -rf "$RUN/depots/$TASK"; mkdir -p "$RUN/depots/$TASK"
    export JULIA_DEPOT_PATH="$RUN/depots/$TASK:$RUN/depot:$SHARED_DEPOT"
fi
echo "=== $TASK attempt $(( ${SLURM_RESTART_COUNT:-0} + 1 )) on $(hostname), $(date)"
J=(julia --startup-file=no --project="$SUITE")

block() {  # block <table> <k> -> "first last"
    local f l b; f=$(seedval "$1" first); l=$(seedval "$1" last); b=$(seedval "$1" block)
    local d; d=$(seedval "$1" day)
    local a=$(( f + $2 * b )); local z=$(( a + b - 1 )); [ $z -le $l ] || z=$l
    echo "$(( 1000003 * d + a )) $(( 1000003 * d + z ))"
}

case "$STEP" in
setup)
    "${J[@]}" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); using Asap, ForwardDiff, StableRNGs'
    ;;
cal|fa)
    table=$([ "$STEP" = cal ] && echo calibrate || echo false_alarm)
    read -r A Z <<< "$(block "$table" "$SLURM_ARRAY_TASK_ID")"
    extra=(); [ "$STEP" = fa ] && extra=(--fixtures "$RUN/fa/fixtures")
    perl -e 'alarm shift; exec @ARGV' $CAP "${J[@]}" "$SUITE/run_seeds.jl" "$A" "$Z" \
        "$RUN/$STEP/part$SLURM_ARRAY_TASK_ID.toml" "${extra[@]}"
    ;;
calibrate)
    n=$(ls "$RUN"/cal/part*.toml 2>/dev/null | wc -l)
    want=$(( ($(seedval calibrate last) - $(seedval calibrate first) + 1 + $(seedval calibrate block) - 1) / $(seedval calibrate block) ))
    [ "$n" = "$want" ] || { echo "calibrate: $n of $want blocks have results; missing:"; \
        for k in $(seq 0 $((want - 1))); do [ -e "$RUN/cal/part$k.toml" ] || echo "  block $k"; done; exit 1; }
    "${J[@]}" "$SUITE/calibrate.jl" "$RUN"/cal/part*.toml | tee "$RUN/calibration.txt"
    cp "$SUITE/tolerances.toml" "$RUN/tolerances.toml"
    ;;
summary)
    "${J[@]}" "$SUITE/summarize.jl" "$RUN"/fa/part*.toml | tee "$RUN/summary.txt"
    ;;
hitrate)
    "${J[@]}" "$SUITE/run_mutations.jl" "$RUN/mut" "$(seedval hit_rate day)" "$(seedval hit_rate sets)" \
        "$(seedval hit_rate size)" 32 | tee "$RUN/hitrate.txt"
    ;;
*) echo "recalibrate.sh: unknown step $STEP" >&2; exit 2 ;;
esac
