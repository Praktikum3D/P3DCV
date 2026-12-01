#!/bin/bash
#SBATCH --job-name=hires-teil0
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# The two remaining artifacts of Teil 0 for ONE checkpoint, in one job:
#   * gaussian_stats.txt, the size of the Gaussians IN PIXELS and their opacity, in rings from the
#     middle of the image to the rim, which on a 195 degree fisheye are different questions. Run it
#     on both models: a head with u = 2 should show half the median of a head with u = 1, and that
#     is the direct check on whether it does what it exists for.
#   * input_target_*.png, a view the Gaussians were BUILT on beside one they were not, with the two
#     sources as the ceiling, which is the picture of the gap psnr_input and psnr measure.
#   * sharpen_probe.txt and .png, what the objective says when a finished rendering is sharpened,
#     measured by psnr, ssim AND the VGG term that carries most of this loss, plus the training
#     loss built from them. Higher is better for the first two, LOWER for the last two. If every
#     term judges the sharpened image worse, the whole objective prefers softness; if the VGG term
#     prefers it while psnr does not, the two halves pull against each other and what decides the
#     outcome is gradient strength rather than the weights. It needs the VGG weight file, which is
#     PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat, and fails loudly without it.
#
# Variables: RUN_NAME, CKPT, CONFIG, ENV_NAME, DIFFICULTY, CAMERA, DATA_PATH, OUT_DIR, SCENES,
# RINGS, CROP, ZOOM, SEED, IMAGE. Everything after the script name is passed to BOTH tools.
#
# Example:
#   sbatch --export=ALL,REPO_DIR=$PWD,RUN_NAME=hires-long,ENV_NAME=Restaurant slurm/hires_teil0.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

RUN_NAME="${RUN_NAME:-hires-long}"
RUN_DIR="${RUN_DIR:-$RUNS_DIR/$RUN_NAME}"
ENV_NAME="${ENV_NAME:-HongKong}"
DIFFICULTY="${DIFFICULTY:-Data_hard}"
CAMERA="${CAMERA:-lcam_fish}"
DATA_PATH="${DATA_PATH:-$DATA_DIR/tartanair}"

if [[ "$ENV_NAME" == *.zip || "$ENV_NAME" == /* ]]; then
    EVAL_PATH="$ENV_NAME"
else
    EVAL_PATH="$DATA_PATH/$ENV_NAME/$DIFFICULTY/image_$CAMERA.zip"
fi

CKPT="${CKPT:-$RUN_DIR/last.pt}"
CONFIG="${CONFIG:-$RUN_DIR/config.yaml}"
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/diag/teil0-$RUN_NAME-$ENV_NAME-${SLURM_JOB_ID:-local}}"

for path in "$CKPT" "$CONFIG"; do
    if [[ ! -f "$path" ]]; then echo "Missing $path" >&2; exit 1; fi
done
if [[ ! -e "$EVAL_PATH" ]]; then echo "No data at $EVAL_PATH" >&2; exit 1; fi

COMMON=(
    --checkpoint "$CKPT"
    --config "$CONFIG"
    --data "$EVAL_PATH"
    --out-dir "$OUT_DIR"
    --seed "${SEED:-20261201}"
    -s dataset.camera_name "$CAMERA"
)
# The holdout is read as stored, the same default as the other jobs here.
if [[ -n "${CAMERA_AUG:-}" && "$CAMERA_AUG" != "0" ]]; then
    COMMON+=(-s dataset.camera_augmentation true)
else
    COMMON+=(-s dataset.camera_augmentation false)
fi

# Everything goes into ONE array per tool, including the caller's extra arguments, and only that
# array is ever expanded. `printf '%q ' "$@"` interpolated straight into the command line is the
# trap: bash applies the format once even when there is nothing to format, so with no extra
# arguments it prints '' and the tool is handed an empty argument it cannot parse. The other job
# scripts here never hit it only because each of them expands a single array that always carries
# its --config, and an array that is never empty cannot show the bug.
STATS_ARGS=("${COMMON[@]}" --scenes "${SCENES:-8}" --rings "${RINGS:-4}")
PANEL_ARGS=("${COMMON[@]}" --scenes "${PANELS:-4}" --crop "${CROP:-96}" --zoom "${ZOOM:-3}")
SHARPEN_ARGS=("${COMMON[@]}" --scenes "${SCENES:-8}" --amounts "${AMOUNTS:-0.25,0.5,1.0,2.0}"
              --sigma "${SIGMA:-1.0}" --crop "${CROP:-96}" --zoom "${ZOOM:-3}" --panel)
STATS_ARGS+=("$@")
PANEL_ARGS+=("$@")
SHARPEN_ARGS+=("$@")

mkdir -p "$OUT_DIR"
echo "Teil 0 artifacts for $CKPT on $EVAL_PATH"
in_container bash -c "cd '$REPO_DIR' && python scripts/hires_gaussian_stats.py \
    $(printf '%q ' "${STATS_ARGS[@]}")"
in_container bash -c "cd '$REPO_DIR' && python scripts/hires_input_target_panel.py \
    $(printf '%q ' "${PANEL_ARGS[@]}")"
in_container bash -c "cd '$REPO_DIR' && python scripts/hires_sharpen_probe.py \
    $(printf '%q ' "${SHARPEN_ARGS[@]}")"

cat "$OUT_DIR/gaussian_stats.txt"
cat "$OUT_DIR/sharpen_probe.txt"
ls -la "$OUT_DIR"
