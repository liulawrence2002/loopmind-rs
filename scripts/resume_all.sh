#!/usr/bin/env bash
# Start everything again after scripts/pause_all.sh, a reboot, or a crash.
#
#   scripts/resume_all.sh
#
# Safe to run twice: each part starts only if it is not already running. The pipeline
# picks up at the first unfinished stage and resumes a training run from its last
# checkpoint. Jobs that were running when the machine went down go back in the queue.
set -u
cd "$(dirname "$0")/.." || exit 1

# A reboot in the middle of a checkpoint can leave latest.json cut short. Point such a run
# back at its newest whole checkpoint.
python3 - << 'PY'
import json, pathlib
for latest in pathlib.Path("runs").glob("*/latest.json"):
    try:
        json.loads(latest.read_text())
        continue
    except ValueError:
        pass
    for state in sorted(latest.parent.glob("checkpoints/step-*/state.json"), reverse=True):
        try:
            json.loads(state.read_text())
        except ValueError:
            continue
        if (state.parent / "model.bpk").exists() and (state.parent / "optim.bpk").exists():
            latest.write_text(state.read_text())
            print(f"repaired {latest} from {state.parent.name}")
            break
    else:
        print(f"WARNING: {latest} is damaged and no whole checkpoint was found")
PY

rm -f runs/PAUSED

if ! nvidia-smi > /dev/null 2>&1; then
  echo "WARNING: nvidia-smi fails. The pipeline will wait for the GPU and retry every 5 minutes."
fi

if pgrep -f '^bash scripts/whitepaper.sh' > /dev/null; then
  echo "pipeline already running"
else
  setsid nohup scripts/whitepaper.sh > /dev/null 2>&1 < /dev/null &
  echo "pipeline started"
fi

scripts/thermal_guard.sh start
scripts/supervise.sh start

if pgrep -f '^bash scripts/jobs.sh worker ' > /dev/null; then
  echo "job workers already running"
else
  # No worker is alive, so anything listed as running was cut off: queue it again.
  for job in runs/jobs/running/*.sh; do
    [ -e "$job" ] || continue
    mv "$job" runs/jobs/pending/
    echo "requeued $(basename "$job")"
  done
  scripts/jobs.sh work "${1:-1}"
fi

sleep 20
echo
python3 scripts/status.py | sed -n '1,6p'
