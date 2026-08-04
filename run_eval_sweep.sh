#!/usr/bin/env bash
# Train every nerf_synthetic scene with a real holdout (--eval) and dump per-splat
# contribution/blame statistics for both splits.
#
# Existing output/*_beta_* models cannot be used for this: they were trained with
# eval=False, which folds transforms_test.json into the training set, so their "test"
# split is contaminated and any generalisation number computed on it is meaningless.
#
#   ./run_eval_sweep.sh          # all scenes
#   ./run_eval_sweep.sh lego     # one scene
set -uo pipefail
cd "$(dirname "$0")"

PY=/home/nero/miniconda3/envs/2dgs/bin/python
REC=/home/nero/code/real-ty/recordings/nerf_synthetic
OUT=output/eval_sweep
SCENES=${@:-"chair drums ficus hotdog lego materials mic ship"}

mkdir -p "$OUT"
for scene in $SCENES; do
    dir="$OUT/$scene"
    if [ ! -f "$dir/point_cloud/iteration_30000/point_cloud.ply" ]; then
        echo "=== training $scene  ($(date +%H:%M))"
        $PY train.py -s "$REC/$scene" -m "$dir" --iterations 30000 \
            --lambda_contrast_edge 0.04 --sharpen_factor 0.1 --eval --quiet --port 6120 \
            > "$dir.trainlog" 2>&1 || { echo "  !! training failed, see $dir.trainlog"; continue; }
    else
        echo "=== $scene already trained"
    fi

    for split in test train; do
        echo "--- stats $scene/$split  ($(date +%H:%M))"
        $PY splat_stats.py -m "$dir" --iteration 30000 --split $split \
            --save "$dir/stats_$split.npz" --top 8 --verify 3 \
            > "$dir/stats_$split.txt" 2>&1 || echo "  !! stats failed for $scene/$split"
    done
    grep -E "oversized|zero contribution|prune all|baseline" "$dir/stats_test.txt" | head -8
done
echo "=== sweep done ($(date +%H:%M))"
