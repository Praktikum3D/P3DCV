#!/bin/bash
#SBATCH --job-name=overfit-kb
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-OVERFIT] Overfit E-RayZer (KB camera head) on one TartanAir fisheye
# sequence, config/erayzer_overfit_kb_tartanair.yaml, starting from
# erayzer_multi.pt, with Weights & Biases logging. A sanity check that the
# whole pipeline can learn, not a real training run.
#
# Weights & Biases: put your API key (https://wandb.ai/authorize) once in
#   /mnt/home/$USER/.config/wandb/api_key      (chmod 600, never in the repo)
# This script reads it inside the container and exports WANDB_API_KEY for
# train.py only. Without the file, W&B logs offline into the run folder
# (upload later with `wandb sync <run folder>/wandb/offline-run-*`).
# WANDB_PROJECT / WANDB_ENTITY / WANDB_MODE are passed through if set.
#
# Same partition and container as slurm/train_tartanair.sh. The gsplat fork
# (third_party/gsplat) is installed first, as in slurm/smoke_kb.sh: the image's
# gsplat cannot render camera_model="kb". slurm/common.sh is only sourced.
#
# Examples:
#   sbatch slurm/train_overfit.sh
#   sbatch --export=ALL,STEPS=500 slurm/train_overfit.sh
#   sbatch slurm/train_overfit.sh -s model.camera.model pinhole     # same overfit, old pinhole head
#   sbatch --export=ALL,CONFIG=config/other.yaml,RUN_NAME=my-run slurm/train_overfit.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    RUN_NAME="${RUN_NAME:-overfit-kb-${SLURM_JOB_ID:-manual}}"
    RUN_DIR="${RUN_DIR:-$RUNS_DIR/$RUN_NAME}"
    WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    WANDB_KEY_FILE="${WANDB_KEY_FILE:-/mnt/home/$USER/.config/wandb/api_key}"
    mkdir -p "$RUN_DIR" "$WHEEL_CACHE"
    if [[ -r "$WANDB_KEY_FILE" ]]; then
        echo "W&B key file found: $WANDB_KEY_FILE"
    else
        echo "WARNING: no W&B key file at $WANDB_KEY_FILE, W&B will log offline"
    fi
    EXTRA=""
    if (($#)); then EXTRA="$(printf '%q ' "$@")"; fi
    # Only the PATH of the key file goes on the command line, never the key.
    in_container bash -c "env REPO_DIR='$REPO_DIR' RUN_DIR='$RUN_DIR' RUN_NAME='$RUN_NAME' \
        WHEEL_CACHE='$WHEEL_CACHE' WANDB_KEY_FILE='$WANDB_KEY_FILE' \
        CONFIG='${CONFIG:-config/erayzer_overfit_kb_tartanair.yaml}' STEPS='${STEPS:-}' \
        WANDB_PROJECT='${WANDB_PROJECT:-}' WANDB_ENTITY='${WANDB_ENTITY:-}' WANDB_MODE='${WANDB_MODE:-}' \
        bash '$REPO_DIR/slurm/train_overfit.sh' --inside $EXTRA"
    exit $?
fi
shift  # --inside

# ---------------------------------------------------------------- in container
cd "$REPO_DIR"
nvidia-smi -L
for var in WANDB_PROJECT WANDB_ENTITY WANDB_MODE; do
    [[ -z "${!var}" ]] && unset "$var"
done
if [[ -r "$WANDB_KEY_FILE" ]]; then
    WANDB_API_KEY="$(tr -d '[:space:]' < "$WANDB_KEY_FILE")"
    export WANDB_API_KEY
fi
export WANDB_DIR="$RUN_DIR"

echo "== 1/2 gsplat fork"
install_gsplat_fork

echo "== 2/2 overfit: $CONFIG -> $RUN_DIR"
ARGS=(
    -s training.checkpoint_dir "$RUN_DIR"
    -s training.resume_ckpt "$PRETRAINED_DIR/erayzer_multi.pt"
    -s training.reset_training_state true
    -s training.perceptual_loss_weight_path "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"
    -s training.wandb.run_name "$RUN_NAME"
)
if [[ -n "$STEPS" ]]; then ARGS+=(-s training.max_fwdbwd_passes "$STEPS"); fi
torchrun --standalone --nproc_per_node 1 train.py --config "$CONFIG" "${ARGS[@]}" "$@" 2>&1 \
    | tee "$RUN_DIR/train.log"
exit "${PIPESTATUS[0]}"
