#!/bin/bash
# Generalization across anatomies on AWS, in one command:
#   (1) zero-shot test of the E5-long checkpoints (3 aortas) on 0050 and 0082
#   (2) RZ:   radius-normalized simulator, trained on the 3 aortas, tested on 0050 + 0082
#   (3) L5-*: leave-one-out over the 5 arteries (train on 4, test on the 5th), radius-normalized
# (1) and (2) use the same test tasks: (2) - (1) = effect of the normalization alone.
#
# Run ON THE AWS MACHINE, from the repository root, after src/scripts/aws_setup.sh:
#   source ~/venv/bin/activate
#   bash src/scripts/aws_generalization.sh
#
# Options (environment variables):
#   STEPS=400000        training steps per run
#   SEEDS="0 1 2"       seeds (18 runs with 3 seeds, 12 with 2)
#   LIDAR=hybrid        'edge' = ~10x faster but conservative rays at junctions
#                       (then no longer directly comparable with the held-out test or with (1))
#   ZEROSHOT=1          0 to skip (1)
#   EVAL_ONLY=1         no retraining for (2)-(3): reload last.pt/best.pt and redo the evaluations
#   WORKERS / ZS_WORKERS   training / evaluation processes (automatic by default)
#
# Everything runs in the background (nohup). At the end:
#   results/generalization/heldout_summary.txt + fig_L5_vs_distance / fig_RZ_vs_distance
#   results/zeroshot/zeroshot_summary.txt + fig_zeroshot
#   ~/generalization_results.tar.gz
set -e
cd "$(dirname "$0")/.."                    # src/

PY="${PYTHON:-$(command -v python3)}"
STEPS="${STEPS:-400000}"
SEEDS="${SEEDS:-0 1 2}"
LIDAR="${LIDAR:-hybrid}"
ZEROSHOT="${ZEROSHOT:-1}"
EVAL_ONLY="${EVAL_ONLY:-0}"
EXTRA=""; [ "$EVAL_ONLY" = "1" ] && EXTRA="--eval-only"
N_RUNS=$(( 6 * $(echo $SEEDS | wc -w) ))   # RZ + 5 L5 folds, per seed
CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
if [ "$ZEROSHOT" = "1" ]; then
    ZS_WORKERS="${ZS_WORKERS:-$(( CORES - N_RUNS >= 12 ? 12 : (CORES - N_RUNS >= 4 ? CORES - N_RUNS : 4) ))}"
else
    ZS_WORKERS=0
fi
FREE=$(( CORES - ZS_WORKERS ))
WORKERS="${WORKERS:-$(( FREE < N_RUNS ? FREE : N_RUNS ))}"
PROJECT="$(cd .. && pwd)"
ROOT="$PROJECT/results/generalization"
ZS="$PROJECT/results/zeroshot"
mkdir -p "$ROOT" "$ZS"

echo "Python: $PY ($("$PY" -c 'import torch; print("torch", torch.__version__)'))"
echo "Cores: $CORES | training: $N_RUNS runs, $WORKERS in parallel, $STEPS steps, lidar $LIDAR"
echo "Zero-shot test: $([ "$ZEROSHOT" = "1" ] && echo "$ZS_WORKERS processes" || echo "disabled")"
if [ "$WORKERS" -lt "$N_RUNS" ]; then
    echo "WARNING: $N_RUNS runs for $WORKERS slots -> a second wave (twice the duration)."
fi
if [ "$ZEROSHOT" = "1" ] && ! ls ../results/long_routes/E5-long/seed*/last.pt >/dev/null 2>&1; then
    echo "ERROR: E5-long checkpoints not found in results/long_routes/"; exit 1
fi

# Quick simulator check on the 5 arteries (a few seconds).
"$PY" simulator/check_env.py ../data/processed/0028 ../data/processed/0029 \
      ../data/processed/0030 ../data/processed/0050 ../data/processed/0082

nohup bash -c "
  if [ '$ZEROSHOT' = '1' ]; then
    '$PY' analysis/eval_zero_shot.py run --workers $ZS_WORKERS --out '$ZS' --rz-root '$ROOT' \
          > '$ZS/launcher.log' 2>&1 &
    ZS_PID=\$!
  fi
  '$PY' experiments.py run --group generalization --seeds $SEEDS --workers $WORKERS \
        --steps $STEPS --lidar-mode $LIDAR --root '$ROOT' $EXTRA
  [ -n \"\$ZS_PID\" ] && wait \$ZS_PID
  '$PY' analysis/summarize_heldout.py --root '$ROOT'
  [ '$ZEROSHOT' = '1' ] && '$PY' analysis/eval_zero_shot.py summarize --out '$ZS' --rz-root '$ROOT'
  tar czf ~/generalization_results.tar.gz -C '$PROJECT/results' generalization zeroshot
  echo 'ARCHIVE READY: ~/generalization_results.tar.gz'
" > "$ROOT/launcher.log" 2>&1 &

echo
echo "Started in the background (PID $!). You can close the connection."
echo "Training:   tail -f $ROOT/launcher.log"
echo "Zero-shot:  tail -f $ZS/launcher.log"
echo "One run:    tail $ROOT/L5-0050/seed0/train.log"
