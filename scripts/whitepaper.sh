#!/usr/bin/env bash
# The whitepaper pipeline (docs/whitepaper.md): comparison runs at 50M tokens, the 500M
# runs, SFT, benchmarks, and the results tables in runs/whitepaper/results.md.
#
#   setsid nohup scripts/whitepaper.sh > /dev/null 2>&1 &
#   cat runs/whitepaper/STATUS; tail -f runs/whitepaper/pipeline.log
#
# Every stage leaves runs/whitepaper/<stage>.done, and a training stage resumes from its
# latest checkpoint, so running the script again continues where it stopped, including
# after a reboot. When CUDA fails (CUDA_ERROR_UNKNOWN, usually after a laptop suspend), the
# script waits and checks again every 5 minutes: reload the driver
# (sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm) or reboot and run it again.
#
# Decisions it makes, each written to runs/whitepaper/choices.env:
#   learning rate: the 50M LoopMind run at 6e-4 or 3e-4, whichever ends with the lower
#                  validation loss at r = 4.
#   loop depth:    loop mean 8 replaces mean 4 for the 500M run only if its best held-out
#                  loss (over r, on the whole 50M-mix validation split) is lower than
#                  mean 4's by at least 0.02 nats. (Until 2026-11-28 16:30 this rule used
#                  the benchmark mean. The first 50M benchmarks came out near chance, so
#                  it was changed before the mean-8 model was trained.)
#   ablations:     four 50M variants of LoopMind (docs/next-steps.md), run before round two.
#                  A variant that fails to train is skipped.
#   round two:     50M variants of the looped model (scripts/whitepaper_select.py holds the
#                  list and the rules). `base` decides which ablations every variant
#                  carries; `final` picks the configuration for the 500M runs factor by
#                  factor, each change needing to beat what it replaces by
#                  T = max(0.03, twice the gap between two seeds of the no-loop model).
#                  A chosen combination that was never trained gets one more 50M run and
#                  is kept if it is within 0.01 of the best single variant.
#   micro-batch:   when every sequence in a step runs the same number of loops, sequences
#                  are trained 2 or 4 at a time if a short probe shows that is at least
#                  10% faster.
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=${BIN:-./target/release/loopmind}
PY=${PY:-python3}
WP=runs/whitepaper
mkdir -p "$WP/configs" runs/bench runs/eval
LOG=$WP/pipeline.log
log() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; }
status() { echo "$(date '+%F %T') $*" > "$WP/STATUS"; }
is_done() { [ -e "$WP/$1.done" ]; }
done_mark() { touch "$WP/$1.done"; }

exec 9> "$WP/lock"
if ! flock -n 9; then
  echo "another whitepaper pipeline is running" >&2
  exit 1
fi

for need in data/prepared-mix50m/pretrain/manifest.json data/prepared-500m/pretrain/manifest.json \
  data/prepared-wp/sft/manifest.json data/bench/manifest.json data/bench-quick/quick.jsonl "$BIN"; do
  if [ ! -e "$need" ]; then
    log "missing $need; see docs/whitepaper.md, Reproducing"
    status "stopped: missing $need"
    exit 1
  fi
done

cuda_ok() {
  "$BIN" bench --checkpoint runs/pretrain --tasks piqa --limit 2 --loops 1 --device cuda \
    --out "$WP/probe.json" > "$WP/probe.log" 2>&1
}

wait_for_cuda() {
  local waited=0
  until cuda_ok; do
    if [ "$waited" = 0 ]; then
      log "CUDA is not usable ($WP/probe.log). Waiting: reload nvidia_uvm or reboot."
      waited=1
    fi
    status "waiting for CUDA: sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm, or reboot"
    sleep 300
  done
  if [ "$waited" = 1 ]; then
    log "CUDA is back"
  fi
}

trim_metrics() {
  "$PY" - "$1" << 'PY'
import json, sys
run = sys.argv[1]
step = json.load(open(f"{run}/latest.json"))["step"]
path = f"{run}/metrics.jsonl"
try:
    rows = [line for line in open(path) if json.loads(line)["step"] <= step]
except FileNotFoundError:
    rows = []
open(path, "w").writelines(rows)
PY
}

# train STAGE KIND CONFIG RUN: pretrain or sft, resuming whenever RUN/latest.json exists.
train() {
  local stage=$1 kind=$2 config=$3 run=$4
  is_done "$stage" && return 0
  local failures=0 cuda_failures=0 start
  mkdir -p "$run"
  while [ "$failures" -le 5 ] && [ "$cuda_failures" -le 20 ]; do
    wait_for_cuda
    local args=()
    if [ -e "$run/latest.json" ]; then
      trim_metrics "$run"
      args=(--resume)
    else
      rm -f "$run/metrics.jsonl"
    fi
    status "training $stage: $kind --config $config ${args[*]}"
    log "$stage: $kind --config $config ${args[*]}"
    start=$(wc -l < "$run/train.log" 2> /dev/null || echo 0)
    "$BIN" "$kind" --config "$config" "${args[@]}" >> "$run/train.log" 2>&1
    if tail -3 "$run/train.log" | grep -q "^finished"; then
      log "$stage: $(tail -1 "$run/train.log")"
      done_mark "$stage"
      return 0
    fi
    if tail -n +"$((start + 1))" "$run/train.log" | grep -q "CUDA_ERROR"; then
      cuda_failures=$((cuda_failures + 1))
      log "$stage: CUDA error"
      continue
    fi
    failures=$((failures + 1))
    log "$stage: exited without finishing ($failures)"
    sleep 60
  done
  log "$stage: giving up"
  status "stopped: $stage failed, see $run/train.log"
  exit 1
}

# bench STAGE CHECKPOINT LOOPS [bench flags]: writes runs/bench/STAGE.json and .md, and
# leaves bench-STAGE.done, so a run and its benchmarks can share a name.
bench() {
  local stage=$1 checkpoint=$2 loops=$3
  shift 3
  is_done "bench-$stage" && return 0
  local attempt
  for attempt in 1 2 3; do
    wait_for_cuda
    status "benchmarks $stage: $checkpoint at r = $loops $*"
    log "$stage: bench $checkpoint at r = $loops $*"
    if "$BIN" bench --checkpoint "$checkpoint" --loops "$loops" --device cuda \
      --out "runs/bench/$stage.json" "$@" >> "$WP/bench.log" 2>&1; then
      log "$stage: $(grep '^bench mean' "$WP/bench.log" | tail -1)"
      done_mark "bench-$stage"
      return 0
    fi
    log "$stage: bench failed (attempt $attempt, $WP/bench.log)"
    sleep 60
  done
  status "stopped: $stage failed, see $WP/bench.log"
  exit 1
}

# evaluate STAGE RUN LOOPS: the FABLE held-out eval of an SFT model, into
# runs/eval/STAGE.json. Leaves eval-STAGE.done.
evaluate() {
  local stage=$1 run=$2 loops=$3
  is_done "eval-$stage" && return 0
  local attempt
  for attempt in 1 2 3; do
    wait_for_cuda
    status "eval $stage"
    log "$stage: eval $run at r = $loops"
    if "$BIN" eval --checkpoint "$run" --out "runs/eval/$stage.json" --device cuda \
      --eval-file data/prepared-wp/sft/eval.jsonl --nll-loops "$loops" --gen-loops "$loops" \
      --sampling greedy \
      >> "$WP/eval.log" 2>&1; then
      log "$stage: $(grep '^eval recommended' "$WP/eval.log" | tail -1)"
      done_mark "eval-$stage"
      return 0
    fi
    log "$stage: eval failed (attempt $attempt, $WP/eval.log)"
    sleep 60
  done
  status "stopped: $stage failed, see $WP/eval.log"
  exit 1
}

report() {
  "$PY" scripts/whitepaper_report.py > /dev/null 2>> "$LOG" || log "report failed"
}

# last_val RUN KEY: the last validation loss at KEY (r4, r1, ...) in RUN/metrics.jsonl.
last_val() {
  "$PY" - "$1/metrics.jsonl" "$2" << 'PY'
import json, sys
value = None
for line in open(sys.argv[1]):
    row = json.loads(line)
    if row.get("val_loss"):
        value = row["val_loss"].get(sys.argv[2], value)
print(value)
PY
}

# valloss STAGE CHECKPOINT LOOPS DATA [flags]: held-out loss over DATA's validation split,
# into runs/bench/val-STAGE.json. Leaves val-STAGE.done.
valloss() {
  local stage=$1 checkpoint=$2 loops=$3 data=$4
  shift 4
  is_done "val-$stage" && return 0
  local attempt
  for attempt in 1 2 3; do
    wait_for_cuda
    status "held-out loss $stage: $checkpoint at r = $loops"
    log "$stage: val-loss $checkpoint at r = $loops on $data"
    if "$BIN" val-loss --checkpoint "$checkpoint" --data-dir "$data" --loops "$loops" \
      --device cuda --out "runs/bench/val-$stage.json" "$@" >> "$WP/val.log" 2>&1; then
      log "$stage: $(grep '^val-loss r' "$WP/val.log" | tail -"$(echo "$loops" | tr ',' '\n' | wc -l)" | tr '\n' ' ')"
      done_mark "val-$stage"
      return 0
    fi
    log "$stage: val-loss failed (attempt $attempt, $WP/val.log)"
    sleep 60
  done
  status "stopped: val-loss $stage failed, see $WP/val.log"
  exit 1
}

# best_val STAGE: the lowest held-out loss over loop counts in runs/bench/val-STAGE.json.
best_val() {
  "$PY" -c 'import json, sys; print(min(json.load(open(sys.argv[1]))["loss"].values()))' \
    "runs/bench/val-$1.json"
}

# with_lr SRC DEST: SRC with the chosen peak and floor learning rates.
with_lr() {
  sed -e "s|^learning_rate = .*|learning_rate = $LR|" \
    -e "s|^min_learning_rate = .*|min_learning_rate = $MIN_LR|" "$1" > "$2"
}

# ablations: train, score, and BLiMP-test each recipe variant. A failure skips that variant
# instead of stopping the pipeline, so each step runs in a subshell.
ABLATIONS="statenorm fixed4 fullbptt loop2"
ablations() {
  is_done ablations && return 0
  local name
  for name in $ABLATIONS; do
    with_lr "configs/whitepaper/pretrain-50m-abl-$name.toml" "$WP/configs/pretrain-50m-abl-$name.toml"
    if (train "wp-abl-$name" pretrain "$WP/configs/pretrain-50m-abl-$name.toml" "runs/wp-abl-$name") \
      && (valloss "wp-abl-$name" "runs/wp-abl-$name" "$DEEP" "$MIX50") \
      && (bench "wp-abl-$name" "runs/wp-abl-$name" 1,4 --tasks blimp); then
      report
    else
      log "wp-abl-$name: skipped after failures"
    fi
  done
  done_mark ablations
}

# make_pretrain SRC DEST MODEL RUN: SRC's recipe at the chosen learning rate, for MODEL,
# writing to RUN, with validation at every loop count.
make_pretrain() {
  with_lr "$1" "$2"
  sed -i -e "s|^model = .*|model = \"$3\"|" -e "s|^run_dir = .*|run_dir = \"$4\"|" \
    -e "s|^val_loops = .*|val_loops = [1, 2, 4, 8, 16, 32]|" "$2"
  # A caller's own change to the config, as a sed program (rule 8 uses it).
  if [ -n "${EXTRA_SED:-}" ]; then
    sed -i "$EXTRA_SED" "$2"
  fi
}

# probe_speed MODEL: median training tokens/s of MODEL on the 50M recipe, over steps 11 to
# 40 of a throwaway run. Two models probed back to back share the machine's conditions
# (other jobs, temperature), which the speeds logged by their full runs did not.
# Prints 0 if three attempts fail. Its stdout is the answer, so log lines go to stderr.
probe_speed() {
  local config=$WP/configs/probe-speed.toml attempt
  for attempt in 1 2 3; do
    wait_for_cuda >&2
    probe_speed_once "$1" && return 0
    log "speed probe of $1 failed (attempt $attempt, $WP/probe-speed.log)" >&2
    sleep "${PROBE_RETRY:-60}"
  done
  echo 0
}

# The power state the probes may run in: mains, and not the power-saver profile. Capping
# the CPU slows a single-pass model more than a looped one, so a probe taken that way
# would give the baseline too few steps and favor the loop.
probe_conditions() {
  local online profile
  online=$(cat /sys/class/power_supply/A*/online 2> /dev/null | head -1)
  profile=$(powerprofilesctl get 2> /dev/null || echo unknown)
  if [ "${online:-1}" = 0 ]; then
    echo battery
  else
    echo "$profile"
  fi
}

probe_speed_once() {
  rm -rf runs/probe-speed
  with_lr configs/whitepaper/pretrain-50m-loop4.toml "$config"
  sed -i -e "s|^model = .*|model = \"$1\"|" -e 's|^run_dir = .*|run_dir = "runs/probe-speed"|' \
    -e 's|^val_every = .*|val_every = 0|' "$config"
  if ! "$BIN" pretrain --config "$config" --max-steps 40 > "$WP/probe-speed.log" 2>&1; then
    return 1
  fi
  "$PY" -c '
import json, statistics, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
print(round(statistics.median(r["tokens_per_sec"] for r in rows if r["step"] > 10)))' runs/probe-speed/metrics.jsonl || return 1
  rm -rf runs/probe-speed
}

# probe_batch CONFIG: prints the micro-batch (1, 2, or 4) that trains CONFIG fastest,
# measured over a few steps each. A size that fails (out of memory) ends the probe.
# Callers read the last line of its output; progress goes to the log file only.
probe_batch() {
  local config=$1 best=1 best_speed=0 size speed
  for size in 1 2 4; do
    wait_for_cuda
    rm -rf runs/probe-batch
    sed -e "s|^micro_batch = .*|micro_batch = $size|" -e 's|^run_dir = .*|run_dir = "runs/probe-batch"|' \
      -e 's|^val_every = .*|val_every = 0|' "$config" > "$WP/configs/probe-batch.toml"
    if ! "$BIN" pretrain --config "$WP/configs/probe-batch.toml" --max-steps 8 > "$WP/probe-batch.log" 2>&1; then
      break
    fi
    speed=$("$PY" -c '
import json, sys
rows = [json.loads(line) for line in open("runs/probe-batch/metrics.jsonl")][3:]
print(int(sum(row["tokens_per_sec"] for row in rows) / max(len(rows), 1)))')
    echo "=== $(date '+%F %T') probe: micro-batch $size trains at $speed tokens/s" >> "$LOG"
    # A larger size must be at least 10% faster than the best so far.
    if [ "$size" = 1 ] || [ "$speed" -gt $((best_speed * 11 / 10)) ]; then
      best=$size
      best_speed=$speed
    fi
  done
  rm -rf runs/probe-batch
  echo "$best"
}

# has_fixed_loops MODEL: whether every sequence runs the same number of loops.
has_fixed_loops() {
  grep -q '^fixed_loops = true' "$1" || grep -q '^loop_count_max = 1$' "$1"
}

# variant STAGE MODEL LOOPS [SEED]: train a 50M variant, score its held-out loss, and run
# the two benchmarks that move at this scale. A failure skips the variant.
variant() {
  local stage=$1 model=$2 loops=$3 config=$WP/configs/pretrain-50m-$1.toml
  make_pretrain configs/whitepaper/pretrain-50m-loop4.toml "$config" "$model" "runs/$stage"
  if [ -n "${4:-}" ]; then
    sed -i "s|^seed = .*|seed = $4|" "$config"
  fi
  if [ "${R2_BATCH:-1}" != 1 ] && has_fixed_loops "$model"; then
    sed -i "s|^micro_batch = .*|micro_batch = $R2_BATCH|" "$config"
  fi
  if (train "$stage" pretrain "$config" "runs/$stage") \
    && (valloss "$stage" "runs/$stage" "$loops" "$MIX50") \
    && (bench "$stage" "runs/$stage" "${loops%%,8*}" --tasks blimp) \
    && (bench "quick-$stage" "runs/$stage" "${loops%%,8*}" --bench-dir "$QUICK"); then
    report
  else
    log "$stage: skipped after failures"
  fi
}

DEEP="1,2,4,8,16,32"
LIMITED=(--limit 1000)
# 400 very easy questions (evals/quick.jsonl), kept apart from the eight standard tasks.
QUICK=data/bench-quick
MIX50=data/prepared-mix50m/pretrain
MIX500=data/prepared-500m/pretrain

# 1. Learning rate, on LoopMind at 50M tokens.
train wp-loop4 pretrain configs/whitepaper/pretrain-50m-loop4.toml runs/wp-loop4
train wp-loop4-lr3e-4 pretrain configs/whitepaper/pretrain-50m-loop4-lr3e-4.toml runs/wp-loop4-lr3e-4
if [ ! -e "$WP/choices.env" ]; then
  high=$(last_val runs/wp-loop4 r4)
  low=$(last_val runs/wp-loop4-lr3e-4 r4)
  if "$PY" -c "import sys; sys.exit(0 if float('$high') <= float('$low') else 1)"; then
    printf 'LR=6.0e-4\nMIN_LR=6.0e-5\nLOOP4_RUN=runs/wp-loop4\n' > "$WP/choices.env"
  else
    printf 'LR=3.0e-4\nMIN_LR=3.0e-5\nLOOP4_RUN=runs/wp-loop4-lr3e-4\n' > "$WP/choices.env"
  fi
  log "learning rate: r4 val $high at 6e-4, $low at 3e-4; $(grep '^LR=' "$WP/choices.env")"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"
report

# 2. The comparison runs at 50M tokens, at the chosen learning rate.
bench wp-loop4 "$LOOP4_RUN" "$DEEP"
valloss wp-loop4 "$LOOP4_RUN" "$DEEP" "$MIX50"
for name in noloop unshared loop8; do
  with_lr "configs/whitepaper/pretrain-50m-$name.toml" "$WP/configs/pretrain-50m-$name.toml"
done
train wp-noloop pretrain "$WP/configs/pretrain-50m-noloop.toml" runs/wp-noloop
valloss wp-noloop runs/wp-noloop 1 "$MIX50"
bench wp-noloop runs/wp-noloop 1
train wp-unshared pretrain "$WP/configs/pretrain-50m-unshared.toml" runs/wp-unshared
valloss wp-unshared runs/wp-unshared 1 "$MIX50"
bench wp-unshared runs/wp-unshared 1
train wp-loop8 pretrain "$WP/configs/pretrain-50m-loop8.toml" runs/wp-loop8
valloss wp-loop8 runs/wp-loop8 "$DEEP" "$MIX50"
report

# 3. Loop depth for the 500M run, from held-out loss.
if ! grep -q '^LOOP_MODEL=' "$WP/choices.env"; then
  four=$(best_val wp-loop4)
  eight=$(best_val wp-loop8)
  if "$PY" -c "import sys; sys.exit(0 if float('$eight') <= float('$four') - 0.02 else 1)"; then
    printf 'LOOP_MODEL=configs/whitepaper/model-loop8.toml\n' >> "$WP/choices.env"
  else
    printf 'LOOP_MODEL=configs/default.toml\n' >> "$WP/choices.env"
  fi
  log "loop depth: best held-out loss $four at mean 4, $eight at mean 8; $(grep '^LOOP_MODEL=' "$WP/choices.env")"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"
report
# The mean-8 model's benchmarks are for the paper, not the decision, so they run after it.
bench wp-loop8 runs/wp-loop8 "$DEEP"

# 3b. The four recipe ablations.
ablations
report

# 3c. Round two. First, which ablations every variant carries.
if ! grep -q '^R2_BASE=' "$WP/choices.env"; then
  "$PY" scripts/whitepaper_select.py base >> "$WP/choices.env" 2>> "$LOG"
  log "round two base: $(grep '^R2_BASE=' "$WP/choices.env")"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"

# A second seed of the no-loop model sets the threshold the choices below must clear.
with_lr configs/whitepaper/pretrain-50m-noloop.toml "$WP/configs/pretrain-50m-noloop-s7.toml"
sed -i -e 's|^seed = .*|seed = 7|' -e 's|^run_dir = .*|run_dir = "runs/wp-noloop-s7"|' "$WP/configs/pretrain-50m-noloop-s7.toml"
train wp-noloop-s7 pretrain "$WP/configs/pretrain-50m-noloop-s7.toml" runs/wp-noloop-s7
valloss wp-noloop-s7 runs/wp-noloop-s7 1 "$MIX50"
bench wp-noloop-s7 runs/wp-noloop-s7 1

# Sequences per forward for the variants, probed once on the widest one.
if ! grep -q '^R2_BATCH=' "$WP/choices.env"; then
  # shellcheck disable=SC2086
  "$PY" scripts/whitepaper_variant.py configs/default.toml "$WP/configs/model-probe.toml" $R2_BASE experts_per_token=8
  batch=1
  if has_fixed_loops "$WP/configs/model-probe.toml"; then
    make_pretrain configs/whitepaper/pretrain-50m-loop4.toml "$WP/configs/pretrain-probe.toml" \
      "$WP/configs/model-probe.toml" runs/probe-batch
    batch=$(probe_batch "$WP/configs/pretrain-probe.toml" | tail -1)
  fi
  printf 'R2_BATCH=%s\n' "$batch" >> "$WP/choices.env"
  log "round two micro-batch: $batch"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"

# The state-normalized model run once. State normalization alone is the best looped model
# of the ablations, and its fair opponent has the norm too: the plain no-recurrence model
# is 256 parameters short of it.
# shellcheck disable=SC2046
"$PY" scripts/whitepaper_variant.py configs/default.toml "$WP/configs/model-wp-statenorm-noloop.toml" \
  $("$PY" scripts/whitepaper_select.py twin state_norm=true)
variant wp-statenorm-noloop "$WP/configs/model-wp-statenorm-noloop.toml" 1

# The variants, then the no-loop twin of the eight-expert one. The list depends on results
# as they land (the control, then the width retest), so it is read again after every run;
# `tried` keeps a failed variant from being picked twice.
tried=" "
while :; do
  next=""
  while read -r stage settings; do
    case "$tried" in *" $stage "*) continue ;; esac
    next="$stage $settings"
    break
  done < <("$PY" scripts/whitepaper_select.py variants)
  [ -n "$next" ] || break
  stage=${next%% *}
  settings=${next#* }
  tried="$tried$stage "
  # shellcheck disable=SC2086
  "$PY" scripts/whitepaper_variant.py configs/default.toml "$WP/configs/model-$stage.toml" $settings
  variant "$stage" "$WP/configs/model-$stage.toml" "1,2,4,8,16"
done
# shellcheck disable=SC2046,SC2086
"$PY" scripts/whitepaper_variant.py configs/default.toml "$WP/configs/model-wp-r2-w8-noloop.toml" \
  $("$PY" scripts/whitepaper_select.py twin $R2_BASE experts_per_token=8)
variant wp-r2-w8-noloop "$WP/configs/model-wp-r2-w8-noloop.toml" 1

# 3d. The configuration for the long runs.
if ! grep -q '^R2_SETTINGS=' "$WP/choices.env"; then
  "$PY" scripts/whitepaper_select.py final >> "$WP/choices.env" 2>> "$LOG"
  log "round two choice: $(grep '^R2_SETTINGS=\|^R2_TRAINED=' "$WP/choices.env" | tr '\n' ' ')"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"
if ! grep -q '^LONG_MODEL=' "$WP/choices.env"; then
  # shellcheck disable=SC2086
  "$PY" scripts/whitepaper_variant.py configs/default.toml "$WP/configs/model-long.toml" $R2_SETTINGS
  long_stage=$R2_TRAINED
  if [ -z "$R2_TRAINED" ]; then
    # The chosen combination was never trained as a whole: one more 50M run, unless it is
    # the round-two base itself, which has its own control run (wp-r2-base).
    combo_stage=wp-r2-combo
    if [ "$(tr ' ' '\n' <<< "$R2_SETTINGS" | sort)" = "$(tr ' ' '\n' <<< "$R2_BASE" | sort)" ] \
      && [ -e "$WP/val-wp-r2-base.done" ]; then
      combo_stage=wp-r2-base
    else
      variant wp-r2-combo "$WP/configs/model-long.toml" "1,2,4,8,16"
    fi
    best_single=$(COMBO=$combo_stage "$PY" -c '
import json, glob, os
losses = {}
for path in glob.glob("runs/bench/val-wp-*.json"):
    stage = path.split("val-")[1][:-5]
    if "noloop" in stage or "unshared" in stage or stage in ("wp-r2-combo", os.environ["COMBO"]):
        continue
    losses[stage] = min(json.load(open(path))["loss"].values())
stage = min(losses, key=losses.get)
print(stage, losses[stage])')
    combo=$(best_val "$combo_stage" 2> /dev/null || echo 99)
    single_stage=${best_single%% *}
    if "$PY" -c "import sys; sys.exit(0 if float('$combo') <= float('${best_single##* }') + 0.01 else 1)"; then
      log "combination kept: $combo against best single $best_single"
      long_stage=$combo_stage
    else
      log "combination dropped: $combo against best single $best_single; using $single_stage"
      long_stage=$single_stage
      case "$single_stage" in
        wp-loop4) cp configs/default.toml "$WP/configs/model-long.toml" ;;
        wp-loop8) cp configs/whitepaper/model-loop8.toml "$WP/configs/model-long.toml" ;;
        wp-abl-*) cp "configs/whitepaper/model-${single_stage#wp-abl-}.toml" "$WP/configs/model-long.toml" ;;
        *) cp "$WP/configs/model-$single_stage.toml" "$WP/configs/model-long.toml" ;;
      esac
    fi
  fi
  # The no-loop twin: the same model run once.
  "$PY" scripts/whitepaper_variant.py "$WP/configs/model-long.toml" "$WP/configs/model-long-noloop.toml" \
    loop_count_mean=1.0 loop_count_max=1 bptt_passes=1 fixed_loops=false
  # The twin's own 50M run: the state-norm model run once if that is the choice, which
  # round two already trained, and otherwise a run made below.
  twin_stage=wp-long-noloop
  if [ "$long_stage" = wp-abl-statenorm ] && is_done val-wp-statenorm-noloop; then
    twin_stage=wp-statenorm-noloop
  fi
  printf 'LONG_MODEL=%s\nLONG_TWIN=%s\nLONG_STAGE=%s\nLONG_TWIN_STAGE=%s\n' "$WP/configs/model-long.toml" \
    "$WP/configs/model-long-noloop.toml" "$long_stage" "$twin_stage" >> "$WP/choices.env"
  log "long runs: $(grep -v '^#' "$WP/configs/model-long.toml" | grep -v '^$' | tr '\n' ' ')"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"
# The chosen model against its twin at 50M tokens, known before the long runs start.
if [ "${LONG_TWIN_STAGE:-wp-long-noloop}" = wp-long-noloop ]; then
  variant wp-long-noloop "$LONG_TWIN" 1
fi
# The 500M baseline is the stronger single-pass model at 50M: the chosen model run once,
# or the plain no-recurrence model. Settings that help a loop can hurt a single pass (the
# state norm did), and a looped model should be measured against the best single pass of
# its size, not a handicapped one.
if ! grep -q '^LONG_BASELINE=' "$WP/choices.env"; then
  twin_loss=$(best_val "${LONG_TWIN_STAGE:-wp-long-noloop}" 2> /dev/null || echo 99)
  plain_loss=$(best_val wp-noloop 2> /dev/null || echo 99)
  if "$PY" -c "import sys; sys.exit(0 if float('$plain_loss') < float('$twin_loss') else 1)"; then
    printf 'LONG_BASELINE=%s\nLONG_BASELINE_STAGE=%s\n' configs/whitepaper/model-noloop.toml wp-noloop >> "$WP/choices.env"
  else
    printf 'LONG_BASELINE=%s\nLONG_BASELINE_STAGE=%s\n' "$LONG_TWIN" "${LONG_TWIN_STAGE:-wp-long-noloop}" >> "$WP/choices.env"
  fi
  log "500M baseline: $(grep '^LONG_BASELINE_STAGE=' "$WP/choices.env") (twin $twin_loss, plain no-loop $plain_loss)"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"
report

# 3e. Equal training time. The single-pass baseline trains several times faster per token,
# so it is also trained for as long as the looped model took on its 50M tokens: more steps,
# drawn at random from the 500M build of the same sources and mix, with the learning-rate
# schedule spanning them. Validation documents are chosen per document by a seeded hash,
# so no document of the 50M validation split is in the 500M training split. (Duplicated web
# text is another matter: docs/whitepaper.md, Section 4.6, gives the measured overlap.)
#
# equal_time MINUTES: waits up to MINUTES for the power state the probes need. If it does
# not come, or a probe fails, nothing is recorded and the stage is tried again at the end
# of the pipeline, so a promised control is never dropped in silence.
equal_time() {
  local waited=0 state loop_speed base_speed steps config=$WP/configs/pretrain-time-baseline.toml
  if ! grep -q '^EQUAL_TIME_STEPS=' "$WP/choices.env"; then
    while :; do
      state=$(probe_conditions)
      case "$state" in battery | power-saver) ;; *) break ;; esac
      # On battery nothing heavy should start, so that wait has no limit.
      if [ "$state" != battery ]; then
        if [ "$waited" -ge "$1" ]; then
          log "equal time: still in $state after $waited minutes; put off to the end"
          return 0
        fi
        waited=$((waited + 1))
      fi
      status "equal time: waiting for mains power and a profile other than power-saver (now: $state)"
      sleep "${PROBE_WAIT:-60}"
    done
    loop_speed=$(probe_speed "$LONG_MODEL")
    base_speed=$(probe_speed "$LONG_BASELINE")
    if [ "${loop_speed:-0}" -le 0 ] || [ "${base_speed:-0}" -le 0 ] || [ "$(probe_conditions)" != "$state" ]; then
      log "equal time: no usable probe ($loop_speed, $base_speed, $state then $(probe_conditions)); put off to the end"
      return 0
    fi
    steps=$("$PY" -c "print(round(1526 * $base_speed / $loop_speed))")
    printf 'EQUAL_TIME_PROFILE=%s\nEQUAL_TIME_SPEEDS=%s/%s\nEQUAL_TIME_STEPS=%s\n' \
      "$state" "$loop_speed" "$base_speed" "$steps" >> "$WP/choices.env"
    log "equal time: looped $loop_speed tokens/s, baseline $base_speed tokens/s ($state); baseline gets $steps steps"
  fi
  # shellcheck disable=SC1091
  source "$WP/choices.env"
  if [ ! -e runs/wp-time-baseline/latest.json ]; then
    make_pretrain configs/whitepaper/pretrain-50m-noloop.toml "$config" "$LONG_BASELINE" runs/wp-time-baseline
    sed -i -e "s|^data_dir = .*|data_dir = \"$MIX500\"|" -e 's|^val_loops = .*|val_loops = [1]|' \
      -e "s|^max_steps = .*|max_steps = 0\ntotal_steps = $EQUAL_TIME_STEPS|" "$config"
  fi
  if (train wp-time-baseline pretrain "$config" runs/wp-time-baseline) \
    && (valloss wp-time-baseline runs/wp-time-baseline 1 "$MIX50") \
    && (bench wp-time-baseline runs/wp-time-baseline 1 --tasks blimp) \
    && (bench quick-wp-time-baseline runs/wp-time-baseline 1 --bench-dir "$QUICK"); then
    report
  else
    log "wp-time-baseline: not finished; tried again at the end"
  fi
}
equal_time 60

# 3f. Rule 7: the learning rate of each 500M model, from a sweep at 50M tokens. The rates
# to try and the choice are scripts/whitepaper_select.py sweep. A run that cannot finish
# stops the pipeline: the rule allows no choice until every planned run has a result.
sweep_model() {
  local key=$1 model=$2 loops=$3 what name stage rate last=""
  while read -r what name stage rate < <("$PY" scripts/whitepaper_select.py sweep "$key"); [ "$what" = run ]; do
    if [ "$stage" = "$last" ]; then
      status "stopped: learning-rate sweep, $stage has no result"
      log "sweep: $stage has no result; stopping, no choice is made"
      exit 1
    fi
    last=$stage
    log "sweep: $name at $rate"
    (
      LR=$rate
      MIN_LR=$("$PY" -c "print('%.1e' % (float('$rate') / 10))")
      variant "$stage" "$model" "$loops"
    )
  done
  if [ "$what" != best ]; then
    status "stopped: learning-rate sweep, no answer for $key"
    exit 1
  fi
  SWEEP_STAGE=$stage
  SWEEP_RATE=$rate
}
if ! grep -q '^SWEEP_BASE_LR=' "$WP/choices.env"; then
  sweep_model base "$LONG_BASELINE" 1
  base_stage=$SWEEP_STAGE base_rate=$SWEEP_RATE
  sweep_model loop "$LONG_MODEL" "1,2,4,8,16"
  printf 'SWEEP_LOOP_LR=%s\nSWEEP_LOOP_STAGE=%s\nSWEEP_BASE_STAGE=%s\nSWEEP_BASE_LR=%s\n' \
    "$SWEEP_RATE" "$SWEEP_STAGE" "$base_stage" "$base_rate" >> "$WP/choices.env"
  log "sweep: looped model $SWEEP_RATE ($SWEEP_STAGE), baseline $base_rate ($base_stage)"
fi
# shellcheck disable=SC1091
source "$WP/choices.env"
report

# rate_of RATE COMMAND...: run COMMAND with that peak rate, and a tenth of it as the floor.
rate_of() {
  local LR=$1 MIN_LR
  MIN_LR=$("$PY" -c "print('%.1e' % (float('$1') / 10))")
  shift
  "$@"
}
# 3g. Rule 8, between the sweep and the 500M runs: does the best rate fall with run length
# (single pass, 12.5M tokens), and is beta2 = 0.997 better than 0.95 (each model)?
rule8() {
  local key=$1 model=$2 loops=$3 rate=$4 extra=$5 ask=$6 what stage answer last=""
  # shellcheck disable=SC2086
  while read -r what stage answer < <("$PY" scripts/whitepaper_select.py $ask); [ "$what" = run ]; do
    if [ "$stage" = "$last" ]; then
      status "stopped: rule 8, $stage has no result"
      log "rule 8: $stage has no result; stopping, no choice is made"
      exit 1
    fi
    last=$stage
    log "rule 8: $stage"
    (
      EXTRA_SED=$extra
      if [ "$ask" = horizon ]; then rate=$answer; fi
      rate_of "$rate" variant "$stage" "$model" "$loops"
    )
  done
  if [ "$what" != best ]; then
    status "stopped: rule 8, no answer for $key"
    exit 1
  fi
  printf '%s=%s\n' "$key" "$answer" >> "$WP/choices.env"
  log "rule 8: $key=$answer"
}
have() { grep -q "^$1=" "$WP/choices.env"; }
have LR500_DIVISOR || rule8 LR500_DIVISOR "$LONG_BASELINE" 1 - 's|^max_steps = .*|max_steps = 0\ntotal_steps = 382|' horizon
have BETA2_BASE || rule8 BETA2_BASE "$LONG_BASELINE" 1 "$SWEEP_BASE_LR" 's|^beta2 = .*|beta2 = 0.997|' "beta2 base"
have BETA2_LOOP || rule8 BETA2_LOOP "$LONG_MODEL" "1,2,4,8,16" "$SWEEP_LOOP_LR" 's|^beta2 = .*|beta2 = 0.997|' "beta2 loop"
# shellcheck disable=SC1091
source "$WP/choices.env"
report
BASE_LR500=$("$PY" -c "print('%.2e' % (float('$SWEEP_BASE_LR') / $LR500_DIVISOR))")
LOOP_LR500=$("$PY" -c "print('%.2e' % (float('$SWEEP_LOOP_LR') / $LR500_DIVISOR))")

# The 500M baseline had started at 6e-4 before rule 7; it goes on if nothing changed.
kept=runs/wp-500m-noloop.stopped-6e-4
if [ "$SWEEP_BASE_LR/$LR500_DIVISOR/$BETA2_BASE" = 6e-4/1/0.95 ] && [ -e "$kept/latest.json" ] && [ ! -e runs/wp-500m-noloop ]; then
  mv "$kept" runs/wp-500m-noloop
  log "500M baseline: resuming the run stopped for the sweep"
fi

# 4. The 500M runs: the single-pass baseline first, as a rehearsal of the recipe over a
# full schedule and a reference curve, then the looped model.
if ! is_done wp-500m-noloop && [ ! -e runs/wp-500m-noloop/latest.json ]; then
  rate_of "$BASE_LR500" with_lr configs/whitepaper/pretrain-500m-noloop.toml "$WP/configs/pretrain-500m-noloop.toml"
  sed -i "s|^beta2 = .*|beta2 = $BETA2_BASE|" "$WP/configs/pretrain-500m-noloop.toml"
  sed -i "s|^model = .*|model = \"$LONG_BASELINE\"|" "$WP/configs/pretrain-500m-noloop.toml"
  batch=$(probe_batch "$WP/configs/pretrain-500m-noloop.toml" | tail -1)
  sed -i "s|^micro_batch = .*|micro_batch = $batch|" "$WP/configs/pretrain-500m-noloop.toml"
  log "500M no-loop micro-batch: $batch"
fi
train wp-500m-noloop pretrain "$WP/configs/pretrain-500m-noloop.toml" runs/wp-500m-noloop
valloss wp-500m-noloop runs/wp-500m-noloop 1 "$MIX500" --sequences 960
bench wp-500m-noloop runs/wp-500m-noloop 1
bench quick-wp-500m-noloop runs/wp-500m-noloop 1 --bench-dir "$QUICK"
report
if ! is_done wp-500m-loop && [ ! -e runs/pretrain-500m/latest.json ]; then
  EXTRA_SED="s|^beta2 = .*|beta2 = $BETA2_LOOP|" rate_of "$LOOP_LR500" make_pretrain configs/pretrain-500m.toml "$WP/configs/pretrain-500m-loop.toml" "$LONG_MODEL" runs/pretrain-500m
  if has_fixed_loops "$LONG_MODEL"; then
    batch=$(probe_batch "$WP/configs/pretrain-500m-loop.toml" | tail -1)
    sed -i "s|^micro_batch = .*|micro_batch = $batch|" "$WP/configs/pretrain-500m-loop.toml"
    log "500M looped micro-batch: $batch"
  fi
fi
train wp-500m-loop pretrain "$WP/configs/pretrain-500m-loop.toml" runs/pretrain-500m
valloss wp-500m-loop runs/pretrain-500m "$DEEP" "$MIX500" --sequences 960
bench wp-500m-loop runs/pretrain-500m "$DEEP"
bench quick-wp-500m-loop runs/pretrain-500m "$DEEP" --bench-dir "$QUICK"
report

# 5. Learning curves: every 6th checkpoint (49M tokens apart), 1,000 items per task.
for step in 1500 3000 4500 6000 7500 9000 10500 12000 13500 15000; do
  dir=$(printf 'checkpoints/step-%08d' "$step")
  bench "curve-loop-$step" "runs/pretrain-500m/$dir" 1,4,8 "${LIMITED[@]}"
  bench "curve-noloop-$step" "runs/wp-500m-noloop/$dir" 1 "${LIMITED[@]}"
done
report

# 6. SFT both 500M models, on two mixes. First the quick-question mix (short pairs from
# text the model read in pretraining, short chat answers, every row weighted equally),
# then the general chat mix (FABLE + smol-smoltalk). Each gets the held-out eval and the
# benchmarks; the easy questions are also scored in chat format, with the model's own
# greedy answers.
sft_stage() {
  local stage=$1 config=$2 run=$3 loops=$4
  train "$stage" sft "$config" "$run"
  evaluate "$stage" "$run" "${loops%%,16*}"
  bench "$stage" "$run" "$loops"
  bench "quick-$stage" "$run" "$loops" --bench-dir "$QUICK"
  bench "quick-chat-$stage" "$run" "$loops" --bench-dir "$QUICK" --format chat --generate 32
  report
}
sft_stage wp-sftq-loop configs/whitepaper/sft-500m-loop-quick.toml runs/wp-sft-loop-quick "$DEEP"
sft_stage wp-sftq-noloop configs/whitepaper/sft-500m-noloop-quick.toml runs/wp-sft-noloop-quick 1
sft_stage wp-sft-loop configs/whitepaper/sft-500m-loop.toml runs/wp-sft-loop "$DEEP"
sft_stage wp-sft-noloop configs/whitepaper/sft-500m-noloop.toml runs/wp-sft-noloop 1

# 7. Run-to-run spread of the chosen pair at 50M tokens: a second seed of the looped
# model and of the 500M baseline. $LONG_STAGE and $LONG_BASELINE_STAGE are the two at seed 42.
rate_of "$SWEEP_LOOP_LR" variant wp-long-s7 "$LONG_MODEL" "1,2,4,8,16" 7
# The plain no-recurrence model already has its second seed (wp-noloop-s7).
if [ "$SWEEP_BASE_STAGE" != wp-noloop ]; then
  rate_of "$SWEEP_BASE_LR" variant wp-long-noloop-s7 "$LONG_BASELINE" 1 7
fi
report

# The equal-time control, if it could not run or finish earlier.
equal_time 0

# 8. The recipe ablations, if they did not run before the 500M runs.
ablations
report

log "all stages done; results in $WP/results.md"
status "done: results in $WP/results.md"
