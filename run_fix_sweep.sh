#!/usr/bin/env bash
# Does ramping lambda_normal fix the pathology across all of nerf_synthetic?
#
# Deployable configuration: ramp + beta clamp [1,64] (now default) + late size cull.
# late pruning is off (default), so anything that improves is attributable to removing
# the iteration-7000 discontinuity and nothing else. Baseline for comparison is
# output/eval_sweep/<scene>, trained identically except for the step-function lambda_normal.
set -uo pipefail
cd "$(dirname "$0")"

PY=/home/nero/miniconda3/envs/2dgs/bin/python
REC=/home/nero/code/real-ty/recordings/nerf_synthetic
OUT=output/fix_sweep
SCENES=${@:-"lego drums ship mic chair drums ficus hotdog materials"}
SCENES=$(echo "$SCENES" | tr ' ' '\n' | awk '!seen[$0]++' | tr '\n' ' ')

mkdir -p "$OUT"
for scene in $SCENES; do
    dir="$OUT/$scene"
    if [ ! -f "$dir/point_cloud/iteration_30000/point_cloud.ply" ]; then
        echo "=== training $scene with ramp  ($(date +%H:%M))"
        $PY train.py -s "$REC/$scene" -m "$dir" --iterations 30000 \
            --lambda_contrast_edge 0.04 --sharpen_factor 0.1 --eval --quiet --port 6212 \
            --normal_ramp_iters 3000 --late_prune_interval 1000 \
            > "$dir.trainlog" 2>&1 || { echo "  !! failed, see $dir.trainlog"; continue; }
    fi
    $PY splat_stats.py -m "$dir" --iteration 30000 --split test \
        --save "$dir/stats_test.npz" --top 3 --verify 1 > "$dir/stats_test.txt" 2>&1
    echo "--- $scene done ($(date +%H:%M))"
done
echo "=== ramp sweep complete ($(date +%H:%M))"
