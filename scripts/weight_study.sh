#!/usr/bin/env bash
# The weight study (docs/weight-study.md) for one checkpoint, on the CPU: attribution,
# perturbations, then targeted edits. Each step is skipped when its report exists.
#
#   scripts/weight_study.sh <checkpoint> <loops> <name> [data-dir]
#   scripts/weight_study.sh runs/wp-noloop 1 noloop
#
# Reports go to runs/study/<step>-<name>.{json,md} and logs next to them. It builds a
# CPU-only binary in target-study/, so a GPU training run keeps its own binary and its GPU.
set -u
cd "$(dirname "$0")/.." || exit 1
if [ $# -lt 3 ]; then
  echo "usage: $0 <checkpoint> <loops> <name> [data-dir]" >&2
  exit 1
fi
CHECKPOINT=$1
LOOPS=$2
NAME=$3
DATA=${4:-data/prepared-mix50m/pretrain}
OUT=runs/study
BIN=target-study/release/loopmind
mkdir -p "$OUT"
if [ ! -x "$BIN" ] || [ -n "${REBUILD:-}" ]; then
  CARGO_TARGET_DIR=target-study nice -n 15 cargo build -q --release -p loopmind || exit 1
fi

step() {
  local kind=$1 out=$OUT/$1-$NAME.json
  shift
  if [ -e "$out" ]; then
    echo "$out exists, skipping"
    return 0
  fi
  echo "=== $(date '+%F %T') $kind $NAME"
  nice -n 10 "$BIN" "study-$kind" --checkpoint "$CHECKPOINT" --loops "$LOOPS" --data-dir "$DATA" \
    --out "$out" "$@" > "$OUT/$kind-$NAME.log" 2>&1 || echo "$kind failed, see $OUT/$kind-$NAME.log"
}

step attribute --limit 670
step perturb --limit 670
step tune --limit 1340 --targets agreement --rounds 6 --step 0.001
echo "=== $(date '+%F %T') done: $OUT/*-$NAME.md"
