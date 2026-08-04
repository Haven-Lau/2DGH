#!/usr/bin/env bash
# Needle-splat ablation: resume ship from its 20k checkpoint and run to 30k under
# four conditions, then compare how large the biggest surfel gets.
#
# Between 20k and 30k the original run went from max scale 16.7 -> 85.8 world units,
# in a scene whose radius is 4.68. That is the thing we are trying to kill.
#
# Arms A/B use the stock rasterizer (CLAMP_AWARE_ALPHA_GRAD=0).
# Arms C/D need the rasterizer rebuilt with CLAMP_AWARE_ALPHA_GRAD=1.
#
#   ./run_needle_ablation.sh stock     # A + B
#   ./run_needle_ablation.sh rebuild   # flip the define, recompile
#   ./run_needle_ablation.sh clamped   # C + D
#   ./run_needle_ablation.sh compare   # diagnose all four
#
# All four arms resume from the same PLY, so all four lose Adam state identically --
# the comparison between arms is fair even though none of them exactly reproduces
# the original uninterrupted 20k->30k run.
set -euo pipefail

cd "$(dirname "$0")"
PY=/home/nero/miniconda3/envs/2dgs/bin/python
SRC=/home/nero/code/real-ty/recordings/nerf_synthetic/ship
CKPT=output/ship_beta_0-04_0-25/point_cloud/iteration_20000/point_cloud.ply
OUT=output/needle_ablation
CONFIG=submodules/diff-surfel-rasterization/cuda_rasterizer/config.h

# ship_beta_0-04_0-25 was trained with these; keep them identical across arms.
# port 6109 so this never fights the web viewer on the default 6009
COMMON=(-s "$SRC" --iterations 30000 --lambda_contrast_edge 0.04 --sharpen_factor 0.25
        --start_checkpoint "$CKPT" --quiet --port 6109)

run_arm () {
    local name="$1"; shift
    if [ -f "$OUT/$name/point_cloud/iteration_30000/point_cloud.ply" ]; then
        echo "== $name already done, skipping"
        return
    fi
    echo "== $name  ($*)"
    $PY train.py "${COMMON[@]}" -m "$OUT/$name" "$@" 2>&1 | tail -20
}

case "${1:-stock}" in
  stock)
    grep -q "CLAMP_AWARE_ALPHA_GRAD 0" "$CONFIG" || { echo "config.h is not on 0 - run 'rebuild' first"; exit 1; }
    run_arm A_control
    run_arm B_lateprune --late_prune_interval 1000
    ;;
  rebuild)
    sed -i 's/#define CLAMP_AWARE_ALPHA_GRAD 0/#define CLAMP_AWARE_ALPHA_GRAD 1/' "$CONFIG"
    grep -n "CLAMP_AWARE_ALPHA_GRAD" "$CONFIG" | tail -1
    /home/nero/miniconda3/envs/2dgs/bin/pip install submodules/diff-surfel-rasterization --no-build-isolation
    ;;
  clamped)
    grep -q "CLAMP_AWARE_ALPHA_GRAD 1" "$CONFIG" || { echo "config.h is not on 1 - run 'rebuild' first"; exit 1; }
    run_arm C_clampfix
    run_arm D_both --late_prune_interval 1000
    ;;
  repair)
    # Three ways to deny the runaway, compared for collateral damage.
    run_arm E_sizeprune --late_prune_interval 1000
    run_arm F_clamp     --late_clamp_scale 0.1
    run_arm G_split     --late_split_interval 500
    ;;
  compare)
    $PY diagnose_beta_blobs.py output/ship_beta_0-04_0-25 "$OUT"/*/
    ;;
  *)
    echo "usage: $0 {stock|rebuild|clamped|compare}"; exit 1
    ;;
esac
