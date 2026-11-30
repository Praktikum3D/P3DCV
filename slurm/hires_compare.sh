#!/bin/bash
#SBATCH --job-name=hires-compare
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Writes the side by side pictures of scripts/hires_compare_images.py: for one scene and one target
# view, the source at the fine resolution, the source at the token resolution, the old model's
# rendering and the new model's, each with the same detail magnified underneath. A psnr column says
# whether a reconstruction got closer; only a picture says whether it got sharper.
#
# Two runs, named by their directories under $RUNS_DIR, each scored under its OWN config.yaml, which
# is what carries its camera settings and its model.gs_per_pixel_sqrt. Either checkpoint may be from
# the middle of a run; nothing here reads a step count.
#
# Variables: OLD_RUN, NEW_RUN, OLD_CKPT, NEW_CKPT, OLD_CONFIG, NEW_CONFIG, ENV_NAME, DIFFICULTY,
# CAMERA, OUT_DIR, SCENES, CROP, ZOOM, SEED, IMAGE. Everything after the script name is passed on.
#
# Example:
#   sbatch --export=ALL,OLD_RUN=we-combo-aug-line,NEW_RUN=hires-long,ENV_NAME=HongKong \
#          slurm/hires_compare.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

OLD_RUN="${OLD_RUN:-we-combo-aug-line}"
NEW_RUN="${NEW_RUN:-hires-long}"
OLD_DIR="${OLD_DIR:-$RUNS_DIR/$OLD_RUN}"
NEW_DIR="${NEW_DIR:-$RUNS_DIR/$NEW_RUN}"
ENV_NAME="${ENV_NAME:-HongKong}"
DIFFICULTY="${DIFFICULTY:-Data_hard}"
CAMERA="${CAMERA:-lcam_fish}"
DATA_PATH="${DATA_PATH:-$DATA_DIR/tartanair}"

if [[ "$ENV_NAME" == *.zip || "$ENV_NAME" == /* ]]; then
    EVAL_PATH="$ENV_NAME"
else
    EVAL_PATH="$DATA_PATH/$ENV_NAME/$DIFFICULTY/image_$CAMERA.zip"
fi

OLD_CKPT="${OLD_CKPT:-$OLD_DIR/last.pt}"
NEW_CKPT="${NEW_CKPT:-$NEW_DIR/last.pt}"
OLD_CONFIG="${OLD_CONFIG:-$OLD_DIR/config.yaml}"
NEW_CONFIG="${NEW_CONFIG:-$NEW_DIR/config.yaml}"
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/compare/$NEW_RUN-vs-$OLD_RUN-$ENV_NAME-${SLURM_JOB_ID:-local}}"

for path in "$OLD_CKPT" "$NEW_CKPT" "$OLD_CONFIG" "$NEW_CONFIG"; do
    if [[ ! -f "$path" ]]; then echo "Missing $path" >&2; exit 1; fi
done
if [[ ! -e "$EVAL_PATH" ]]; then echo "No data at $EVAL_PATH" >&2; exit 1; fi

COMPARE_ARGS=(
    --old-checkpoint "$OLD_CKPT"
    --old-config "$OLD_CONFIG"
    --new-checkpoint "$NEW_CKPT"
    --new-config "$NEW_CONFIG"
    --data "$EVAL_PATH"
    --out-dir "$OUT_DIR"
    --scenes "${SCENES:-6}"
    --crop "${CROP:-96}"
    --zoom "${ZOOM:-3}"
    --seed "${SEED:-20261201}"
    -s dataset.camera_name "$CAMERA"
)
# The holdout is read as stored unless asked otherwise, the same default as slurm/hires_evaluate.sh.
if [[ -n "${CAMERA_AUG:-}" && "$CAMERA_AUG" != "0" ]]; then
    COMPARE_ARGS+=(-s dataset.camera_augmentation true)
else
    COMPARE_ARGS+=(-s dataset.camera_augmentation false)
fi
COMPARE_ARGS+=("$@")

mkdir -p "$OUT_DIR"
echo "Comparing $NEW_CKPT against $OLD_CKPT on $EVAL_PATH"
in_container bash -c "cd '$REPO_DIR' && python scripts/hires_compare_images.py \
    $(printf '%q ' "${COMPARE_ARGS[@]}")"

ls -la "$OUT_DIR"
