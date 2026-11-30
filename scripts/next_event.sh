#!/usr/bin/env bash
# Wait until something about the pipeline is worth a person's or an assistant's attention,
# print it, and exit: a scored run, a recorded choice, a pause, a stop, a lost GPU, a dead
# pipeline, or no progress for 25 minutes.
#
#   scripts/next_event.sh
set -u
cd "$(dirname "$0")/.." || exit 1
WP=runs/whitepaper
EVERY=${EVERY:-30}
marks() { find "$WP" -maxdepth 1 \( -name 'val-*.done' -o -name 'eval-*.done' -o -name 'bench-quick-chat-*.done' \) -printf '%f\n' | sort; }
before=$(marks)
choices=$(md5sum < "$WP/choices.env")
missing=0
while :; do
  status=$(cut -c21- "$WP/STATUS")
  if [ -e runs/PAUSED ]; then echo "PAUSED: $(cat runs/PAUSED)"; break; fi
  case "$status" in stopped:* | done:* | *"waiting for CUDA"*) echo "ATTENTION: $status"; break ;; esac
  new=$(comm -13 <(echo "$before") <(marks))
  if [ -n "$new" ]; then echo "SCORED: $new" | tr '\n' ' '; echo; break; fi
  if [ "$(md5sum < "$WP/choices.env")" != "$choices" ]; then echo "CHOICE RECORDED"; tail -6 "$WP/choices.env"; break; fi
  # Long enough for the supervisor to restart a pipeline that died.
  if pgrep -f '^bash scripts/whitepaper.sh' > /dev/null; then missing=0; else missing=$((missing + 1)); fi
  if [ "$missing" -ge 8 ]; then echo "PIPELINE GONE"; break; fi
  newest=$(find "$WP" runs -maxdepth 2 \( -name train.log -o -name '*.log' -o -name STATUS \) -newermt '-25 minutes' -print -quit 2> /dev/null)
  if [ -z "$newest" ]; then echo "NO PROGRESS for 25 minutes: $status"; break; fi
  sleep "$EVERY"
done
date '+%F %T'
echo "now: $(cat "$WP/STATUS")"
