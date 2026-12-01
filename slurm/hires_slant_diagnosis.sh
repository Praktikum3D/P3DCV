#!/bin/bash
#SBATCH --job-name=hires-slant
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Asks whether the step 0 cost of widening a trained head onto four Gaussians per pixel comes from
# SLANTED surfaces: the four children of a pixel inherit their parent's range and sit on their own
# sub pixel rays, so they lie on a sphere around the camera rather than on the local tangent plane,
# and that is a sub pixel depth error wherever the surface is not facing the camera.
#
# Writes slant_diagnosis.txt, the mean error binned by slant with a control that carries the
# resolution change and no tiling, and slant_diagnosis.png, the error map beside the slant map.
#
# THE ANSWER IS IN THE BINS. A rebuild column that climbs across them, and climbs faster than the
# control, supports the suspicion. A flat column says slant is not the cause; that is a real answer
# and the reason this runs before anything is built.
#
# Only needs the OLD checkpoint: the fine model is that checkpoint widened, at step 0, which is
# exactly the state whose cost is being explained. A mid run checkpoint works too.
#
# Variables: RUN_NAME, CKPT, CONFIG, ENV_NAME, DIFFICULTY, CAMERA, OUT_DIR, SCENES, BINS, FACTOR,
# SEED, IMAGE. Everything after the script name is passed on.
#
# Example:
#   sbatch --export=ALL,REPO_DIR=$PWD,RUN_NAME=we-combo-aug-line,ENV_NAME=HongKong \
#          slurm/hires_slant_diagnosis.sh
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
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/diag/$RUN_NAME-$ENV_NAME-${SLURM_JOB_ID:-local}}"

for path in "$CKPT" "$CONFIG"; do
    if [[ ! -f "$path" ]]; then echo "Missing $path" >&2; exit 1; fi
done
if [[ ! -e "$EVAL_PATH" ]]; then echo "No data at $EVAL_PATH" >&2; exit 1; fi

DIAG_ARGS=(
    --checkpoint "$CKPT"
    --config "$CONFIG"
    --data "$EVAL_PATH"
    --out-dir "$OUT_DIR"
    --factor "${FACTOR:-2}"
    --scenes "${SCENES:-8}"
    --bins "${BINS:-6}"
    --seed "${SEED:-20261201}"
    -s dataset.camera_name "$CAMERA"
)
# The holdout is read as stored, the same default as the other two jobs here.
if [[ -n "${CAMERA_AUG:-}" && "$CAMERA_AUG" != "0" ]]; then
    DIAG_ARGS+=(-s dataset.camera_augmentation true)
else
    DIAG_ARGS+=(-s dataset.camera_augmentation false)
fi
DIAG_ARGS+=("$@")

mkdir -p "$OUT_DIR"
echo "Diagnosing the tiling of $CKPT on $EVAL_PATH"
in_container bash -c "cd '$REPO_DIR' && python scripts/hires_slant_diagnosis.py \
    $(printf '%q ' "${DIAG_ARGS[@]}")"

cat "$OUT_DIR/slant_diagnosis.txt"
