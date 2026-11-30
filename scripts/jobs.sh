#!/usr/bin/env bash
# A small job queue for CPU experiments, so studies run a few at a time beside GPU training
# without anyone watching.
#
#   scripts/jobs.sh add <name> -- <command...>   queue a job (runs from the repo root)
#   scripts/jobs.sh work [N]                      start N workers, detached (default 3)
#   scripts/jobs.sh status                        what is pending, running, done, failed
#   scripts/jobs.sh stop                          workers exit after their current job
#   scripts/jobs.sh log <name>                    print a job's log
#
#   scripts/jobs.sh add tune-loop4 -- scripts/weight_study.sh runs/wp-loop4 4 loop4
#   scripts/jobs.sh work 3
#
# Jobs run in the order added, each at nice 10, with output in runs/jobs/logs/<name>.log.
# A job is a file: it moves from pending/ to running/ to done/ or failed/. Workers claim a
# job by renaming it, which only one of them can win. They idle when the queue is empty, so
# jobs added later are picked up; `stop` ends them.
set -u
cd "$(dirname "$0")/.." || exit 1
Q=runs/jobs
mkdir -p "$Q"/{pending,running,done,failed,logs}

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
}

add() {
  local name=$1
  shift
  [ "${1:-}" = "--" ] && shift
  [ $# -gt 0 ] || usage
  case "$name" in *[!A-Za-z0-9._-]*) echo "job names use letters, digits, . _ -" >&2; exit 1 ;; esac
  if [ -n "$(find "$Q/pending" "$Q/running" -name "*-$name.sh" 2> /dev/null)" ]; then
    echo "a job named $name is already pending or running" >&2
    exit 1
  fi
  local file
  file="$Q/pending/$(date +%Y%m%d-%H%M%S)-$name.sh"
  {
    echo '#!/usr/bin/env bash'
    printf 'exec'
    printf ' %q' "$@"
    echo
  } > "$file"
  echo "queued $name: $*"
}

worker() {
  local id=$1 job base name
  while [ ! -e "$Q/stop" ]; do
    job=$(find "$Q/pending" -name '*.sh' 2> /dev/null | sort | head -1)
    if [ -z "$job" ]; then
      sleep 20
      continue
    fi
    base=$(basename "$job")
    # Renaming is atomic: if another worker took it first, this fails and we look again.
    mv "$job" "$Q/running/$base" 2> /dev/null || continue
    name=${base#*-*-}
    name=${name%.sh}
    echo "=== $(date '+%F %T') worker $id starts $name" >> "$Q/workers.log"
    if nice -n 10 bash "$Q/running/$base" > "$Q/logs/$name.log" 2>&1; then
      mv "$Q/running/$base" "$Q/done/$base"
      echo "=== $(date '+%F %T') worker $id finished $name" >> "$Q/workers.log"
    else
      mv "$Q/running/$base" "$Q/failed/$base"
      echo "=== $(date '+%F %T') worker $id: $name FAILED, see $Q/logs/$name.log" >> "$Q/workers.log"
    fi
  done
}

status() {
  local state file name
  for state in running pending failed done; do
    for file in $(find "$Q/$state" -name '*.sh' 2> /dev/null | sort); do
      name=$(basename "$file" .sh)
      name=${name#*-*-}
      printf '%-8s %-28s %s\n' "$state" "$name" "$(tail -1 "$file" | cut -c6-110)"
    done
  done
  local workers
  workers=$(pgrep -fc "^bash scripts/jobs.sh worker " || true)
  # A job the thermal guard has paused is still in running/, but it is not running.
  local pid
  for pid in $(pgrep -f '(^|/)target-study/release/(loopmind|loopmind-lab) ' || true); do
    case "$(ps -o stat= -p "$pid" 2> /dev/null)" in T*) echo "PAUSED by the thermal guard, not running: pid $pid, $(ps -o time= -p "$pid" | tr -d ' ') of CPU time so far" ;; esac
  done
  echo "workers: ${workers:-0}$([ -e "$Q/stop" ] && echo ' (stopping)')"
}

case "${1:-}" in
  add)
    [ $# -ge 3 ] || usage
    shift
    add "$@"
    ;;
  work)
    rm -f "$Q/stop"
    for id in $(seq "${2:-3}"); do
      setsid nohup bash scripts/jobs.sh worker "$id" > /dev/null 2>&1 < /dev/null &
    done
    echo "started ${2:-3} workers"
    ;;
  worker)
    worker "${2:-0}"
    ;;
  status)
    status
    ;;
  stop)
    touch "$Q/stop"
    echo "workers will exit after their current job"
    ;;
  log)
    [ $# -ge 2 ] || usage
    cat "$Q/logs/$2.log"
    ;;
  *)
    usage
    ;;
esac
