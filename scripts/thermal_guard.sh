#!/usr/bin/env bash
# Keep CPU study jobs from overheating the laptop, or draining its battery, while the GPU trains.
#
#   scripts/thermal_guard.sh start     run detached; one guard at a time
#   scripts/thermal_guard.sh stop      resume anything paused and exit
#   scripts/thermal_guard.sh status    temperature, what is paused, recent log lines
#
# When this laptop overheats, the firmware clocks every core down to about 800 MHz until
# it cools. GPU training is bound by one CPU thread, so that more than halves its speed,
# and with a study job still running the clamp can last for many minutes. The guard
# pauses the study jobs (SIGSTOP) when the clamp shows on two readings in a row, or when
# the package averages HOT (default 90 C) over a minute, and resumes them (SIGCONT) after
# CALM (default 300) seconds with no clamp and an average under COOL (default 84 C).
# Single readings swing by 20 C within seconds, so only the average is acted on. Only
# processes run from target-study/release are touched; the GPU pipeline never is. Paused
# jobs lose no work. Transitions are logged in runs/jobs/thermal.log.
#
# On battery the study jobs are paused too, and resumed when the charger is back. If the
# battery falls to LOW percent (default 20) while discharging, the guard runs
# scripts/pause_all.sh, which stops the pipeline cleanly before the laptop powers off
# mid-write; scripts/resume_all.sh starts everything again.
set -u
cd "$(dirname "$0")/.." || exit 1
HOT=${HOT:-90}
COOL=${COOL:-84}
CALM=${CALM:-300}
LOW=${LOW:-20}
EVERY=15
LOG=runs/jobs/thermal.log
PIDFILE=runs/jobs/thermal.pid
mkdir -p runs/jobs

package_temp() {
  local zone
  for zone in /sys/class/thermal/thermal_zone*; do
    if [ "$(cat "$zone/type" 2> /dev/null)" = x86_pkg_temp ]; then
      echo $(($(cat "$zone/temp") / 1000))
      return 0
    fi
  done
  return 1
}

# 1 when the laptop runs on battery, 0 on mains or when there is no battery to read.
on_battery() {
  local online
  online=$(cat /sys/class/power_supply/A*/online 2> /dev/null | head -1)
  [ "${online:-1}" = 0 ] && echo 1 || echo 0
}

battery_percent() { cat /sys/class/power_supply/BAT*/capacity 2> /dev/null | head -1; }

study_pids() { pgrep -f '^(\./)?target-study/release/(loopmind|loopmind-lab) ' || true; }

signal_all() {
  local pid
  for pid in $(study_pids); do
    kill "-$1" "$pid" 2> /dev/null || true
  done
}

# The fastest core, in MHz. Under the clamp no core is above about 800.
fastest_core() { awk '/^cpu MHz/ { if ($4 > top) top = $4 } END { printf "%d\n", top }' /proc/cpuinfo; }

guard() {
  local paused=0 heat=0 battery temp mean clamped=0 calm=0 percent
  local -a recent=()
  trap 'signal_all CONT; rm -f "$PIDFILE"; exit 0' TERM INT
  echo "=== $(date '+%F %T') guard started: pause on the clamp or a ${HOT} C minute, resume after ${CALM}s under ${COOL} C; pause on battery, stop everything at ${LOW}%" >> "$LOG"
  while :; do
    temp=$(package_temp) || { echo "=== $(date '+%F %T') no x86_pkg_temp zone; guard exits" >> "$LOG"; break; }
    recent+=("$temp")
    if [ "${#recent[@]}" -gt 4 ]; then recent=("${recent[@]:1}"); fi
    mean=$(( ($(IFS=+; echo "${recent[*]}")) / ${#recent[@]} ))
    if [ "$(fastest_core)" -lt 1000 ]; then clamped=$((clamped + 1)); else clamped=0; fi
    # Heat, with hysteresis: on at the clamp or a hot minute, off after CALM cool seconds.
    if [ "$heat" = 0 ]; then
      if [ "$clamped" -ge 2 ] || { [ "${#recent[@]}" -ge 4 ] && [ "$mean" -ge "$HOT" ]; }; then
        heat=1
        calm=0
      fi
    else
      if [ "$clamped" = 0 ] && [ "$mean" -le "$COOL" ]; then calm=$((calm + EVERY)); else calm=0; fi
      [ "$calm" -ge "$CALM" ] && heat=0
    fi
    battery=$(on_battery)
    if [ "$battery" = 1 ]; then
      percent=$(battery_percent)
      if [ -n "$percent" ] && [ "$percent" -le "$LOW" ]; then
        echo "=== $(date '+%F %T') battery at ${percent}%: pausing everything (scripts/pause_all.sh)" >> "$LOG"
        rm -f "$PIDFILE"
        PAUSE_REASON="battery at ${percent}%" setsid nohup scripts/pause_all.sh >> "$LOG" 2>&1 < /dev/null &
        exit 0
      fi
    fi
    if [ "$heat" = 1 ] || [ "$battery" = 1 ]; then
      if [ "$paused" = 0 ] && [ -n "$(study_pids)" ]; then
        echo "=== $(date '+%F %T') mean ${mean} C, clamp readings ${clamped}, on battery ${battery}: paused $(study_pids | tr '\n' ' ')" >> "$LOG"
        paused=1
      fi
      # Also catches a job that started while the others were paused.
      [ "$paused" = 1 ] && signal_all STOP
    elif [ "$paused" = 1 ]; then
      signal_all CONT
      paused=0
      echo "=== $(date '+%F %T') mean ${mean} C, on mains: resumed" >> "$LOG"
    fi
    sleep "$EVERY" &
    wait $!
  done
  signal_all CONT
  rm -f "$PIDFILE"
}

case "${1:-}" in
  start)
    if [ -e "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2> /dev/null; then
      echo "guard already running (pid $(cat "$PIDFILE"))"
      exit 0
    fi
    setsid nohup bash scripts/thermal_guard.sh run > /dev/null 2>&1 < /dev/null &
    sleep 1
    echo "guard started (pid $(cat "$PIDFILE" 2> /dev/null))"
    ;;
  run)
    echo $$ > "$PIDFILE"
    guard
    ;;
  stop)
    if [ -e "$PIDFILE" ] && pid=$(cat "$PIDFILE") && kill "$pid" 2> /dev/null; then
      # Wait for it to resume the jobs and remove its pid file, so a start right after
      # this does not find the old guard.
      n=0
      while kill -0 "$pid" 2> /dev/null && [ "$n" -lt 40 ]; do
        sleep 0.5
        n=$((n + 1))
      done
      echo "guard stopped"
    else
      signal_all CONT
      rm -f "$PIDFILE"
      echo "no guard was running; resumed any paused study jobs"
    fi
    ;;
  status)
    echo "package $(package_temp || echo '?') C, fastest core $(fastest_core) MHz, on battery $(on_battery) at $(battery_percent || echo '?')%"
    echo "pause on the clamp or a ${HOT} C minute, resume after ${CALM}s under ${COOL} C; pause on battery; stop everything at ${LOW}%"
    if [ -e "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2> /dev/null; then
      echo "guard running (pid $(cat "$PIDFILE"))"
    else
      echo "guard not running"
    fi
    for pid in $(study_pids); do
      echo "  $pid $(ps -o stat= -p "$pid" | cut -c1) $(ps -o args= -p "$pid" | cut -c1-90)"
    done
    tail -5 "$LOG" 2> /dev/null
    ;;
  *)
    sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
