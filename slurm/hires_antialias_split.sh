#!/bin/bash
#SBATCH --job-name=hires-aa
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Splits the gain of a finer head into the part that is anti aliasing and the part that is
# sharpness, by scoring three renderings of the same checkpoint against the same target:
#   A  the coarse model at the token resolution, the old number
#   B  the coarse model's OWN Gaussians drawn fine and averaged down, A plus anti aliasing
#   C  the fine model drawn fine and averaged down, the new number
# B - A is available to any model without a finer head; C - B is what the head bought.
#
# Point CKPT at the model to split. For the step 0 question that is the old checkpoint, whose fine
# arm is it widened; for the finished run it is that run's own checkpoint.
#
# Variables: RUN_NAME, CKPT, CONFIG, ENV_NAME, DIFFICULTY, CAMERA, DATA_PATH, OUT_DIR, SCENES,
# FACTOR, SEED, IMAGE. Everything after the script name is passed on.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

RUN_NAME="${RUN_NAME:-we-combo-aug-line}"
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
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/diag/aa-$RUN_NAME-$ENV_NAME-${SLURM_JOB_ID:-local}}"

for path in "$CKPT" "$CONFIG"; do
    if [[ ! -f "$path" ]]; then echo "Missing $path" >&2; exit 1; fi
done
if [[ ! -e "$EVAL_PATH" ]]; then echo "No data at $EVAL_PATH" >&2; exit 1; fi

SPLIT_ARGS=(
    --checkpoint "$CKPT"
    --config "$CONFIG"
    --data "$EVAL_PATH"
    --out-dir "$OUT_DIR"
    --factor "${FACTOR:-2}"
    --scenes "${SCENES:-0}"
    --seed "${SEED:-20261201}"
    -s dataset.camera_name "$CAMERA"
)
# The holdout is read as stored, the same default as the other jobs here. It also matters more than
# usual: with the augmentation on, the coarse frame is a resampling of the fine one and A is no
# longer the old number.
if [[ -n "${CAMERA_AUG:-}" && "$CAMERA_AUG" != "0" ]]; then
    SPLIT_ARGS+=(-s dataset.camera_augmentation true)
else
    SPLIT_ARGS+=(-s dataset.camera_augmentation false)
fi
SPLIT_ARGS+=("$@")

mkdir -p "$OUT_DIR"
echo "Splitting the gain of $CKPT on $EVAL_PATH"
in_container bash -c "cd '$REPO_DIR' && python scripts/hires_antialias_split.py \
    $(printf '%q ' "${SPLIT_ARGS[@]}")"

cat "$OUT_DIR/antialias_split.txt"
