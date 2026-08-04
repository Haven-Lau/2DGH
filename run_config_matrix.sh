#!/usr/bin/env bash
# Config matrix for visual comparison: trains named configurations across scenes and
# saves PLYs densely so you can see WHERE in training an artifact first appears.
#
# Runs stop at 20000 iterations. Artifacts appear between 5000 and 10000, and quality
# barely moves after 20000, so the last 10k of a 30k run costs time and shows nothing.
#
# The LR schedule is deliberately left at its 30000-step default. That means the first
# 20000 iterations here are identical to the first 20000 of the existing 30k runs, so
# output/eval_sweep/<scene>/point_cloud/iteration_20000 is directly comparable.
#
# Checkpoints cluster on the two events that matter:
#   ~7000  lambda_normal switches on  -> artifacts start here
#   15000  densify_until_iter         -> all culling and opacity reset stop
#
#   ./run_config_matrix.sh baseline lego
#   ./run_config_matrix.sh normal10k,normal12k lego,drums
#   ./run_config_matrix.sh all lego
#   SAVE_ITERS="7000 15000 20000" ./run_config_matrix.sh baseline lego   # lighter on disk
#
# Disk: ~12 checkpoints x ~35 MB = ~400 MB per run.
set -uo pipefail
cd "$(dirname "$0")"

PY=/home/nero/miniconda3/envs/2dgs/bin/python
REC=/home/nero/code/real-ty/recordings/nerf_synthetic
OUT=output/matrix
PORT=${PORT:-6300}
ITERS=${ITERS:-20000}

SAVE_ITERS=${SAVE_ITERS:-"5000 6000 7000 7500 8000 8500 9000 10000 12000 15000 17500 20000"}
BASE_ARGS="--iterations $ITERS --lambda_contrast_edge 0.04 --sharpen_factor 0.1 --eval --quiet"

# Every config is a delta from stock. Keep these names stable - the findings doc and the
# skill refer to them. Windows are sized for a 20000-iteration run.
config_args () {
  case "$1" in
    baseline)     echo "--beta_clamp_max 0" ;;                                   # stock 2DGS+beta
    nonormal)     echo "--beta_clamp_max 0 --lambda_normal 0" ;;                 # normal loss never on
    normal10k)    echo "--beta_clamp_max 0 --normal_until_iter 10000" ;;         # window: off right after onset
    normal12k)    echo "--beta_clamp_max 0 --normal_until_iter 12000" ;;
    normal15k)    echo "--beta_clamp_max 0 --normal_until_iter 15000" ;;         # off when densification ends
    latenormal)   echo "--beta_clamp_max 0 --normal_from_iter 15000" ;;          # start it late instead
    halfnormal)   echo "--beta_clamp_max 0 --lambda_normal 0.025" ;;             # weaken instead of windowing
    maskednormal) echo "--beta_clamp_max 0 --normal_mask_alpha 0.5" ;;           # only where a surface exists
    masked_win)   echo "--beta_clamp_max 0 --normal_mask_alpha 0.5 --normal_until_iter 12000" ;;
    betaclamp)    echo "" ;;                                                     # beta clamp is on by default
    lateprune)    echo "--beta_clamp_max 0 --late_prune_interval 1000" ;;
    # --- edge loss / background 2x2. lambda_contrast_edge was an uncontrolled constant
    # in every earlier experiment, so its role was never tested. User reports
    # white_noedge is completely clean and white alone limits growth.
    noedge)       echo "--beta_clamp_max 0 --lambda_contrast_edge 0" ;;
    white)        echo "--beta_clamp_max 0 --white_background" ;;
    white_noedge) echo "--beta_clamp_max 0 --white_background --lambda_contrast_edge 0" ;;
    # Does fixing the zero-padding border artifact let the edge loss survive?
    white_fixpad) echo "--beta_clamp_max 0 --white_background --border_pad_mode replicate" ;;
    fixpad)       echo "--beta_clamp_max 0 --border_pad_mode replicate" ;;
    *) return 1 ;;
  esac
}

ALL_CONFIGS="baseline nonormal normal10k normal12k normal15k maskednormal halfnormal betaclamp"
CONFIGS=${1:-baseline}
[ "$CONFIGS" = "all" ] && CONFIGS="$ALL_CONFIGS"
SCENES=${2:-lego}
CONFIGS=$(echo "$CONFIGS" | tr ',' ' ')
SCENES=$(echo "$SCENES" | tr ',' ' ')

echo "configs: $CONFIGS"
echo "scenes : $SCENES"
echo "iters  : $ITERS"
echo "saves  : $SAVE_ITERS"
echo

for cfg in $CONFIGS; do
    extra=$(config_args "$cfg") || { echo "!! unknown config '$cfg'"; continue; }
    for scene in $SCENES; do
        dir="$OUT/${scene}__${cfg}"
        if [ -f "$dir/point_cloud/iteration_${ITERS}/point_cloud.ply" ]; then
            echo "=== $scene/$cfg already done"; continue
        fi
        echo "=== $scene / $cfg  ($(date +%H:%M))   extra: ${extra:-none}"
        mkdir -p "$dir"
        $PY train.py -s "$REC/$scene" -m "$dir" $BASE_ARGS $extra \
            --save_iterations $SAVE_ITERS --port $PORT \
            > "$dir/train.log" 2>&1 || { echo "  !! failed, see $dir/train.log"; continue; }
        # Per-checkpoint health numbers, so you can line up what you see against the data.
        $PY diagnose_beta_blobs.py "$dir" > "$dir/diagnose.txt" 2>&1
        grep -E "^ *[0-9]+ " "$dir/diagnose.txt" | head -20
    done
done
echo "=== matrix complete ($(date +%H:%M))"
echo "compare with:  python diagnose_beta_blobs.py $OUT/<scene>__<cfg>"
