#!/bin/bash
# Held-out test (leave-one-artery-out on the 3 aortas) on AWS, in one command.
# Run ON THE AWS MACHINE, from the repository root, after src/scripts/aws_setup.sh:
#
#   source ~/venv/bin/activate
#   bash src/scripts/aws_heldout.sh                  # 9 runs: 3 test arteries x 3 seeds, 400k steps
#   STEPS=600000 bash src/scripts/aws_heldout.sh     # same budget as E5-long (longer)
#   SEEDS="0 1" bash src/scripts/aws_heldout.sh      # if the machine has fewer than 9 cores
#   EVAL_ONLY=1 bash src/scripts/aws_heldout.sh      # no retraining: reload last.pt/best.pt
#                                                    # and redo the evaluations (log: eval.log)
#
# Each run uses the E5-long settings, is trained on 2 aortas and tested once at the
# end on the 3rd (last.pt and best.pt, with and without the anti-loop rule).
# It runs in the background (nohup), so the SSH session can be closed. At the end:
#   results/heldout/heldout_summary.txt, fig_HO_vs_distance.png/.pdf
#   ~/heldout_results.tar.gz
set -e
cd "$(dirname "$0")/.."                    # src/

PY="${PYTHON:-$(command -v python3)}"
STEPS="${STEPS:-400000}"
SEEDS="${SEEDS:-0 1 2}"
EVAL_ONLY="${EVAL_ONLY:-0}"
EXTRA=""; [ "$EVAL_ONLY" = "1" ] && EXTRA="--eval-only"
N_RUNS=$(( 3 * $(echo $SEEDS | wc -w) ))
CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
WORKERS="${WORKERS:-$(( CORES < N_RUNS ? CORES : N_RUNS ))}"
ROOT="$(cd .. && pwd)/results/heldout"
mkdir -p "$ROOT"

echo "Python: $PY ($("$PY" -c 'import torch; print("torch", torch.__version__)'))"
echo "Cores: $CORES | runs: $N_RUNS | in parallel: $WORKERS | steps per run: $STEPS"
[ "$EVAL_ONLY" = "1" ] && echo "EVALUATION ONLY: no retraining (existing checkpoints)"
if [ "$WORKERS" -lt "$N_RUNS" ]; then
    echo "WARNING: fewer cores than runs -> some runs will wait (twice the duration)."
fi

# Quick simulator check (a few seconds) before hours of compute.
"$PY" simulator/check_env.py ../data/processed/0028 ../data/processed/0029 ../data/processed/0030

nohup bash -c "
  '$PY' experiments.py run --group heldout --seeds $SEEDS --workers $WORKERS \
        --steps $STEPS --root '$ROOT' $EXTRA
  '$PY' analysis/summarize_heldout.py --root '$ROOT'
  tar czf ~/heldout_results.tar.gz -C '$(dirname "$ROOT")' heldout
  echo 'ARCHIVE READY: ~/heldout_results.tar.gz'
" > "$ROOT/launcher.log" 2>&1 &

echo
echo "Started in the background (PID $!). You can close the connection."
echo "Progress:   tail -f $ROOT/launcher.log"
echo "One run:    tail $ROOT/HO-0030/seed0/train.log"
