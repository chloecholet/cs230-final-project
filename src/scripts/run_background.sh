#!/bin/bash
# Run a group of experiments from experiments.py (3 seeds) in the background.
# Works on macOS (prevents sleep) and on a Linux machine (e.g. AWS EC2).
#
#   bash src/scripts/run_background.sh                 # group 'long_routes': E5-long -> results/long_routes
#   bash src/scripts/run_background.sh heldout         # group 'heldout': unseen artery -> results/heldout
#   WORKERS=9 bash src/scripts/run_background.sh heldout
#   tail -f results/<group>/launcher.log                # follow progress
#
# If the run stops, launch the same command again: finished runs are skipped
# (an interrupted run restarts from scratch).
set -e
cd "$(dirname "$0")/.."                       # src/

GROUP="${1:-long_routes}"
WORKERS="${WORKERS:-3}"
PY="${PYTHON:-../.venv/bin/python}"            # project virtualenv if present
[ -x "$PY" ] || PY="$(command -v python3)"     # otherwise the active python3

ROOT="../results/$GROUP"
mkdir -p "$ROOT"

CMD=("$PY" experiments.py run --group "$GROUP" --seeds 0 1 2 --workers "$WORKERS" --root "$ROOT")
if command -v caffeinate >/dev/null; then
    CMD=(caffeinate -is "${CMD[@]}")           # macOS: no sleep while running
fi

nohup "${CMD[@]}" > "$ROOT/launcher.log" 2>&1 &
echo "Started group '$GROUP', $WORKERS in parallel (PID $!)."
echo "Progress: tail -f \"$(cd "$ROOT" && pwd)/launcher.log\""
