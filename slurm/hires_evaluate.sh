#!/bin/bash
#SBATCH --job-name=hires-eval
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Scores ONE checkpoint on ONE held out TartanAir environment and prints metrics.txt.
#
# A run with model.gs_per_pixel_sqrt above 1 renders at that many times the token resolution, and
# the evaluation then reports TWO numbers: psnr at the fine resolution and psnr_lowres, the same
# rendering averaged down to the token resolution and scored against the real frame at that
# resolution. psnr_lowres is the one to compare with every number measured before the finer head
# existed; metrics.txt carries the note saying in what way it is and is not the same measurement.
#
# The checkpoint may be from the middle of a run. Nothing here reads a step count, and the run's own
# config.yaml is used by default, so the camera settings of the run are the ones it is scored under.
#
# CAMERA_AUG=1 resamples the holdout to a randomly drawn camera per sample, which is how the
# TRAINING data is built. Unset, and that is the default, the holdout is read as it is stored, which
# is the path every holdout number of this project so far came from. Do not change it in the same
# step as the thing being measured.
#
# Variables: RUN_NAME, CKPT, CONFIG, ENV_NAME, DIFFICULTY, CAMERA, OUT_DIR, MAX_BATCHES,
# SAVE_EXAMPLES, IMAGE. Everything after the script name is passed on to evaluate.py.
#
# Examples:
#   sbatch --export=ALL,RUN_NAME=hires-long,ENV_NAME=HongKong slurm/hires_evaluate.sh
#   sbatch --export=ALL,RUN_NAME=we-combo-aug-line,ENV_NAME=HongKong slurm/hires_evaluate.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

RUN_NAME="${RUN_NAME:-erayzer-multi}"
RUN_DIR="${RUN_DIR:-$RUNS_DIR/$RUN_NAME}"
ENV_NAME="${ENV_NAME:-HongKong}"
DIFFICULTY="${DIFFICULTY:-Data_hard}"
CAMERA="${CAMERA:-lcam_fish}"
DATA_PATH="${DATA_PATH:-$DATA_DIR/tartanair}"

# A directory name under $DATA_PATH, or a path to an image_*.zip archive of its own.
if [[ "$ENV_NAME" == *.zip || "$ENV_NAME" == /* ]]; then
    EVAL_PATH="$ENV_NAME"
else
    EVAL_PATH="$DATA_PATH/$ENV_NAME/$DIFFICULTY/image_$CAMERA.zip"
fi

# The run directory keeps the full config of the run, which carries its camera settings and its
# model.gs_per_pixel_sqrt. Falling back to the repository config is what a released checkpoint needs.
if [[ -z "${CKPT:-}" && -f "$RUN_DIR/last.pt" ]]; then CKPT="$RUN_DIR/last.pt"; fi
CKPT="${CKPT:-$PRETRAINED_DIR/erayzer_multi.pt}"
if [[ -z "${CONFIG:-}" && -f "$RUN_DIR/config.yaml" ]]; then CONFIG="$RUN_DIR/config.yaml"; fi
CONFIG="${CONFIG:-config/erayzer_train_tartanair.yaml}"
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/eval/$RUN_NAME-$ENV_NAME-${SLURM_JOB_ID:-local}}"

if [[ ! -f "$CKPT" ]]; then echo "No checkpoint at $CKPT" >&2; exit 1; fi
if [[ ! -e "$EVAL_PATH" ]]; then echo "No data at $EVAL_PATH" >&2; exit 1; fi

EVAL_ARGS=(
    --config "$CONFIG"
    -s dataset.eval_path "$EVAL_PATH"
    -s dataset.camera_name "$CAMERA"
    -s evaluation.checkpoint_path "$CKPT"
    -s evaluation.out_dir "$OUT_DIR"
    -s evaluation.max_batches "${MAX_BATCHES:-0}"
    -s evaluation.save_examples "${SAVE_EXAMPLES:-8}"
    # The weights come from evaluation.checkpoint_path; a second path in the config would make it
    # ambiguous which one was scored.
    -s training.resume_ckpt none
    -s training.num_workers "${NUM_WORKERS:-4}"
)
# SEED pins what the run sees. It only matters where the loader DRAWS its data, which is
# CAMERA_AUG=1: there the camera of every sample is drawn, and until this was pinned every run saw
# different cameras, so two runs differed by their draw as much as by their subject. Keep it equal
# across the arms of a comparison and check that metrics.txt reports the same data_fingerprint
# before subtracting their numbers; vary it to measure what the draw itself is worth.
EVAL_ARGS+=(-s evaluation.seed "${SEED:-20261201}")
# ORACLE_CAMERA=1 / ORACLE_POSE=1 build the scene with the TRUE camera or the TRUE poses from the
# batch instead of what the network predicts, which says how much of the blur is on their account.
# Both need CAMERA_AUG=1: only the augmentation knows the truth, and the stored frames carry a
# nominal fx = width / 2 that is not the camera of a 195 degree lcam_fish. An oracle run's absolute
# numbers are comparable only with a run of the same config and the same scenes with the oracle
# off; metrics.txt says so too.
if [[ -n "${ORACLE_CAMERA:-}" && "$ORACLE_CAMERA" != "0" ]]; then
    EVAL_ARGS+=(-s evaluation.oracle_camera true)
fi
if [[ -n "${ORACLE_POSE:-}" && "$ORACLE_POSE" != "0" ]]; then
    EVAL_ARGS+=(-s evaluation.oracle_pose true)
fi
# RENDER_INPUT_VIEWS=1 also renders and scores the INPUT views, adding psnr_input, ssim_input and
# the gap to psnr. It costs a second render of the whole scene and answers where the blur is: in the
# representation, or in carrying it to a viewpoint the Gaussians were not built on.
if [[ -n "${RENDER_INPUT_VIEWS:-}" && "$RENDER_INPUT_VIEWS" != "0" ]]; then
    EVAL_ARGS+=(-s model.render_input_views true)
fi
# The fly through costs six times the frames that are scored and no metric reads it, so it is off.
# RENDER_VIDEO=1 brings it back for a run that wants to look at one.
if [[ -n "${RENDER_VIDEO:-}" && "$RENDER_VIDEO" != "0" ]]; then
    EVAL_ARGS+=(-s evaluation.render_video true)
fi
# Off by default: the holdout is read as stored, which is where the comparable numbers come from.
if [[ -n "${CAMERA_AUG:-}" && "$CAMERA_AUG" != "0" ]]; then
    EVAL_ARGS+=(-s dataset.camera_augmentation true)
else
    EVAL_ARGS+=(-s dataset.camera_augmentation false)
fi
EVAL_ARGS+=("$@")

mkdir -p "$OUT_DIR"
echo "Evaluating $CKPT on $EVAL_PATH with $CONFIG"
in_container bash -c "cd '$REPO_DIR' && python evaluate.py $(printf '%q ' "${EVAL_ARGS[@]}")"

cat "$OUT_DIR/metrics.txt"
