#!/usr/bin/env bash
# Stop everything cleanly before a reboot or before closing the laptop.
#
#   scripts/pause_all.sh       stop the GPU pipeline, the CPU study jobs, and the thermal guard
#   scripts/resume_all.sh      start them again afterwards
#
# Nothing finished is lost. The pipeline keeps a marker per finished stage, and a training
# run restarts from its last checkpoint (one every 250 steps for the 50M runs). A study job
# that was running has no checkpoint: it goes back in the queue and starts over, and the
# rounds it had finished stay readable in <its log>.partial. The file runs/PAUSED marks the
# pause as deliberate until scripts/resume_all.sh removes it; scripts/status.py shows it.
set -u
cd "$(dirname "$0")/.." || exit 1

gone() { # gone PATTERN: wait up to 30 s for matching processes to exit
  local n=0
  while pgrep -f "$1" > /dev/null && [ "$n" -lt 30 ]; do
    sleep 1
    n=$((n + 1))
  done
  ! pgrep -f "$1" > /dev/null
}

stop() { # stop PATTERN LABEL
  local pids
  pids=$(pgrep -f "$1" || true)
  [ -n "$pids" ] || return 0
  # shellcheck disable=SC2086
  kill $pids 2> /dev/null
  # shellcheck disable=SC2086
  kill -CONT $pids 2> /dev/null # a job the thermal guard paused only dies once resumed
  gone "$1" && echo "stopped $2" || echo "WARNING: $2 is still running: $(pgrep -f "$1" | tr '\n' ' ')"
}

# 0. The marker first: from here on nothing and nobody restarts the work before
# resume_all.sh. Written last, the supervisor could restart the pipeline halfway through.
date "+paused on purpose at %F %T: ${PAUSE_REASON:-by scripts/pause_all.sh}" > runs/PAUSED

# 1. The GPU pipeline: the script first, so it does not start the next stage, then its job.
stop '^bash scripts/whitepaper.sh' "the pipeline script"
stop '^(\./)?target/release/loopmind (pretrain|sft|bench|val-loss|eval) ' "the pipeline's training or evaluation"

# 2. The thermal guard, then the CPU jobs: workers first, so they do not record the jobs
# as failed, then the jobs themselves.
scripts/thermal_guard.sh stop > /dev/null 2>&1
touch runs/jobs/stop
stop '^bash scripts/jobs.sh worker ' "the job workers"
for job in runs/jobs/running/*.sh; do
  [ -e "$job" ] || continue
  # Keep what an interrupted study wrote so far; the rerun writes its log afresh.
  for log in $(grep -o 'runs/study/[A-Za-z0-9._-]*\.log' "$job" | sort -u); do
    [ -s "$log" ] && cp "$log" "$log.partial"
  done
done
stop '^bash runs/jobs/running/' "the job scripts"
stop '(^|/)target-study/release/(loopmind|loopmind-lab) ' "the study jobs"
stop '^bash runs/preflight/run.sh' "the rehearsal jobs"
for job in runs/jobs/running/*.sh; do
  [ -e "$job" ] || continue
  mv "$job" runs/jobs/pending/
  echo "requeued $(basename "$job")"
done

# 3. Where things stand.
echo
echo "pipeline: $(cat runs/whitepaper/STATUS 2> /dev/null)"
echo "stages finished: $(find runs/whitepaper -maxdepth 1 -name '*.done' | wc -l) markers"
echo "jobs waiting: $(find runs/jobs/pending -name '*.sh' | wc -l)"
echo "git: $(git status --short | wc -l) uncommitted files, $(git log --oneline '@{u}..HEAD' 2> /dev/null | wc -l) unpushed commits"
echo "Safe to reboot. Afterwards: scripts/resume_all.sh"
