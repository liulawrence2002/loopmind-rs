#!/usr/bin/env bash
# Keep the pipeline going unattended.
#
#   scripts/supervise.sh start | stop | status
#
# Once a minute:
#   - if the pipeline has died, start it again, at most 3 times in an hour;
#   - if the thermal guard has died, start it again;
#   - if the guard stopped everything for a low battery, resume once the laptop is back on
#     mains and charged to 40%.
# It never overrides a person: any other pause (runs/PAUSED) is left alone, and so is a
# pipeline that stopped itself ("stopped: ..." or "done: ..." in runs/whitepaper/STATUS),
# since that needs a decision. It changes no system setting and does not survive a reboot
# (scripts/resume_all.sh starts it). What it did is in runs/jobs/supervise.log.
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=runs/jobs/supervise.log
PIDFILE=runs/jobs/supervise.pid
EVERY=${EVERY:-60}
mkdir -p runs/jobs

say() { echo "=== $(date '+%F %T') $*" >> "$LOG"; }
on_mains() { [ "$(cat /sys/class/power_supply/A*/online 2> /dev/null | head -1)" != 0 ]; }
charge() { cat /sys/class/power_supply/BAT*/capacity 2> /dev/null | head -1; }
pipeline_running() { pgrep -f '^bash scripts/whitepaper.sh' > /dev/null; }
guard_running() { pgrep -f '^bash scripts/thermal_guard.sh run' > /dev/null; }
start_pipeline() { setsid nohup scripts/whitepaper.sh > /dev/null 2>&1 < /dev/null 9>&- & }
resume_all() { scripts/resume_all.sh >> "$LOG" 2>&1; }
start_guard() { scripts/thermal_guard.sh start >> "$LOG" 2>&1; }

# decide: what to do now, in one word. Reads the state and changes nothing.
decide() {
  local status
  if [ -e runs/PAUSED ]; then
    if grep -q 'battery' runs/PAUSED && on_mains && [ "$(charge)" -ge 40 ]; then echo resume; else echo paused; fi
    return
  fi
  guard_running || { echo guard; return; }
  pipeline_running && { echo running; return; }
  status=$(cut -c21- runs/whitepaper/STATUS 2> /dev/null)
  case "$status" in
    stopped:* | done:*) echo needs-a-person ;;
    *) echo restart ;;
  esac
}

watch() {
  local act last="" starts=() now kept t
  trap 'say "supervisor stopped"; rm -f "$PIDFILE"; exit 0' TERM INT
  say "supervisor started"
  while :; do
    act=$(decide)
    [ "$act" = "$last" ] || say "$act: $(cat runs/whitepaper/STATUS 2> /dev/null | cut -c1-140)"
    case "$act" in
      resume) resume_all ;;
      guard) start_guard ;;
      restart)
        now=$(date +%s)
        kept=()
        for t in ${starts[@]+"${starts[@]}"}; do [ $((now - t)) -lt 3600 ] && kept+=("$t"); done
        starts=(${kept[@]+"${kept[@]}"})
        if [ "${#starts[@]}" -lt 3 ]; then
          starts+=("$now")
          say "restarting the pipeline (${#starts[@]} of 3 this hour)"
          start_pipeline
        elif [ "$last" != gave-up ]; then
          say "the pipeline died 3 times in an hour; leaving it for a person"
          act=gave-up
        else
          act=gave-up
        fi
        ;;
    esac
    last=$act
    sleep "$EVERY" &
    wait $!
  done
}

case "${1:-}" in
  start)
    if pgrep -f '^bash scripts/supervise.sh run' > /dev/null; then
      echo "supervisor already running"
    else
      setsid nohup bash scripts/supervise.sh run > /dev/null 2>&1 < /dev/null &
      sleep 1
      echo "supervisor started"
    fi
    ;;
  run)
    echo $$ > "$PIDFILE"
    watch
    ;;
  stop)
    pkill -TERM -f '^bash scripts/supervise.sh run' && echo "supervisor stopped" || echo "supervisor was not running"
    ;;
  status)
    pgrep -f '^bash scripts/supervise.sh run' > /dev/null && echo "supervisor running" || echo "supervisor NOT running"
    echo "now: $(decide)"
    tail -5 "$LOG" 2> /dev/null
    ;;
  *)
    sed -n '2,4p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
