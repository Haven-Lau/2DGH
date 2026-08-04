#!/usr/bin/env bash
# Replicate the needle_ablation/H_nonormal recipe on every nerf_synthetic scene.
#
# H_nonormal was NOT a no-normal run: it trained 20k iterations WITH normal consistency,
# then resumed for 10k with --lambda_normal 0. The surfels keep the orientation the
# regulariser gave them, but stop being pushed to grow by it.
#
# Everything else is deliberately off (no beta clamp, no late prune, no ramp) so this
# matches H_nonormal rather than the fix_sweep configuration.
set -uo pipefail
cd "$(dirname "$0")"

PY=/home/nero/miniconda3/envs/2dgs/bin/python
REC=/home/nero/code/real-ty/recordings/nerf_synthetic
BASE=output/eval_sweep
OUT=output/nonormal_sweep
SCENES=${@:-"materials lego drums ship chair ficus hotdog mic"}

mkdir -p "$OUT"
for scene in $SCENES; do
    dir="$OUT/$scene"
    ckpt="$BASE/$scene/point_cloud/iteration_20000/point_cloud.ply"
    [ -f "$ckpt" ] || { echo "!! no 20k checkpoint for $scene"; continue; }
    if [ ! -f "$dir/point_cloud/iteration_30000/point_cloud.ply" ]; then
        echo "=== $scene: 20k -> 30k with lambda_normal 0  ($(date +%H:%M))"
        $PY train.py -s "$REC/$scene" -m "$dir" --iterations 30000 \
            --lambda_contrast_edge 0.04 --sharpen_factor 0.1 --eval --quiet --port 6213 \
            --start_checkpoint "$ckpt" --lambda_normal 0 --beta_clamp_max 0 \
            > "$dir.trainlog" 2>&1 || { echo "  !! failed, see $dir.trainlog"; continue; }
    fi
    $PY splat_stats.py -m "$dir" --iteration 30000 --split test \
        --save "$dir/stats_test.npz" --top 3 --verify 1 > "$dir/stats_test.txt" 2>&1
    echo "--- $scene done ($(date +%H:%M))"
done
echo "=== nonormal sweep complete ($(date +%H:%M))"
