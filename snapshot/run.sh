#!/bin/bash
# Snapshot the base ref and the working tree with the same snapshot.jl, then compare.
#
#   SNAP_ENV=<env dir> snapshot/run.sh [base_ref] [--rtol=1e-12]
#
# base_ref   git ref to compare against (default: the contents of snapshot/BASE_REF)
# SNAP_ENV   a Julia environment with Asap, Unitful and ForwardDiff (required;
#            e.g. one of the test envs). It is copied twice; each copy has Asap
#            dev'd to one of the two trees, so both runs use the same dependency
#            versions. The original environment is not touched.
# SNAP_THREADS  Julia threads for both runs (default 4; see README, determinism).
# JULIA      julia binary (default: ~/.juliaup/bin/julia, else julia on PATH)
# KEEP=1     keep the temporary directory (snapshots, logs, envs) for inspection
#
# "HEAD" here is the working tree that contains this script, uncommitted edits
# included. The base ref is checked out into a temporary detached worktree, and the
# snapshot.jl from the working tree is run against both, so the base ref need not
# contain snapshot/. Exit status is compare.jl's: 0 identical, 1 otherwise.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
BASE="$(tr -d '[:space:]' < "$HERE/BASE_REF")"
RTOL=()
for a in "$@"; do
  case "$a" in
    --rtol=*) RTOL=("$a") ;;
    *) BASE="$a" ;;
  esac
done
: "${SNAP_ENV:?set SNAP_ENV to a Julia environment with Asap, Unitful and ForwardDiff}"
SNAP_THREADS="${SNAP_THREADS:-4}"
if [ -z "${JULIA:-}" ]; then
  if [ -x "$HOME/.juliaup/bin/julia" ]; then JULIA="$HOME/.juliaup/bin/julia"; else JULIA="julia"; fi
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/asap-snapshot.XXXXXX")"
TMP="$(printf '%s' "$TMP" | sed 's#//*#/#g')"   # a TMPDIR ending in / gives "//", which the log path check would miss
cleanup() {
  git -C "$REPO" worktree remove --force "$TMP/base" >/dev/null 2>&1 || true
  if [ "${KEEP:-0}" = 1 ]; then echo "kept $TMP"; else rm -rf "$TMP"; fi
}
trap cleanup EXIT

BASE_SHA="$(git -C "$REPO" rev-parse --verify "$BASE^{commit}")"
git -C "$REPO" worktree add --detach "$TMP/base" "$BASE_SHA" >/dev/null 2>&1
echo "base: $BASE ($BASE_SHA)   head: $REPO (working tree, $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD || echo ', with uncommitted changes'))"
echo "env template: $SNAP_ENV   threads: $SNAP_THREADS"

mkenv() {  # mkenv <dir> <asap tree>
  mkdir -p "$1"
  cp "$SNAP_ENV/Project.toml" "$1/"
  [ -f "$SNAP_ENV/Manifest.toml" ] && cp "$SNAP_ENV/Manifest.toml" "$1/"
  JULIA_PKG_OFFLINE=true "$JULIA" --project="$1" -e \
    'using Pkg; Pkg.develop(Pkg.PackageSpec(path = ARGS[1]); preserve = Pkg.PRESERVE_ALL, io = devnull)' "$2"
}
mkenv "$TMP/env_base" "$TMP/base"
mkenv "$TMP/env_head" "$REPO"

for side in base head; do
  "$JULIA" -t "$SNAP_THREADS" --project="$TMP/env_$side" "$HERE/snapshot.jl" "$TMP/$side.jls" \
    > "$TMP/$side.log" 2>&1 || { echo "snapshot at $side FAILED:"; tail -40 "$TMP/$side.log"; exit 2; }
  echo "--- $side"; grep -E "^total|loaded Asap|^env " "$TMP/$side.log" || true
done
# Each run must have loaded Asap from its own tree, or the comparison means nothing.
grep -qxF "loaded Asap from $TMP/base" "$TMP/base.log" ||
  { echo "FAILED: the base snapshot did not load Asap from $TMP/base"; exit 2; }
grep -qxF "loaded Asap from $REPO" "$TMP/head.log" ||
  { echo "FAILED: the head snapshot did not load Asap from $REPO"; exit 2; }

set +e
"$JULIA" "$HERE/compare.jl" "$TMP/base.jls" "$TMP/head.jls" --base="$BASE_SHA" "${RTOL[@]+"${RTOL[@]}"}"
status=$?
set -e
exit $status
