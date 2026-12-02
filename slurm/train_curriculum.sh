#!/bin/bash
#SBATCH --job-name=kb-curriculum
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-CURRICULUM] Train E-RayZer with the KB camera head on TartanAir with the
# curriculum and the held-out validation of config/erayzer_train_kb_curriculum.yaml,
# logged to Weights & Biases.
#
# Checkpoints go to $RUNS_DIR/$RUN_NAME. If a checkpoint is already there, the
# job resumes from the newest one (same W&B run); otherwise it starts from
# erayzer_multi.pt. So resubmitting the same RUN_NAME continues a run after the
# 24 h limit. Only the newest KEEP_CKPTS ckpt_*.pt (3 GB each) are kept.
#
# W&B key: /mnt/home/$USER/.config/wandb/api_key (chmod 600, never in the repo),
# read inside the container, as in slurm/train_overfit.sh.
# The gsplat fork is installed first (install_gsplat_fork in slurm/common.sh,
# which is only sourced here).
#
# Examples:
#   sbatch slurm/train_curriculum.sh
#   sbatch --export=ALL,RUN_NAME=kb-curr-equi slurm/train_curriculum.sh -s model.camera.prior equidistant
#   sbatch --export=ALL,STEPS=300 slurm/train_curriculum.sh -s validation.every 100   # quick check
#   sbatch --export=ALL,DATA_PATH=/some/other/tartanair/folder slurm/train_curriculum.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    RUN_NAME="${RUN_NAME:-kb-curriculum}"
    RUN_DIR="${RUN_DIR:-$RUNS_DIR/$RUN_NAME}"
    WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    WANDB_KEY_FILE="${WANDB_KEY_FILE:-/mnt/home/$USER/.config/wandb/api_key}"
    KEEP_CKPTS="${KEEP_CKPTS:-2}"
    mkdir -p "$RUN_DIR" "$WHEEL_CACHE"
    if [[ -r "$WANDB_KEY_FILE" ]]; then
        echo "W&B key file found: $WANDB_KEY_FILE"
    else
        echo "WARNING: no W&B key file at $WANDB_KEY_FILE, W&B will log offline"
    fi

    prune_checkpoints() {
        { ls -1 "$RUN_DIR"/ckpt_*.pt 2>/dev/null || true; } | sort | head -n "-$KEEP_CKPTS" | xargs -r rm -f --
    }
    LATEST="$(ls -1t "$RUN_DIR"/ckpt_*.pt "$RUN_DIR"/last.pt 2>/dev/null | head -n 1 || true)"
    if [[ -n "$LATEST" ]]; then
        RESUME_CKPT="$LATEST"; RESET_TRAINING_STATE=false
        echo "Continuing run $RUN_NAME from $RESUME_CKPT"
    else
        RESUME_CKPT="$PRETRAINED_DIR/erayzer_multi.pt"; RESET_TRAINING_STATE=true
        echo "Starting run $RUN_NAME from $RESUME_CKPT"
    fi
    prune_checkpoints
    ( while sleep 600; do prune_checkpoints; done ) &
    PRUNER_PID=$!
    trap 'kill "$PRUNER_PID" 2>/dev/null || true' EXIT

    EXTRA=""
    if (($#)); then EXTRA="$(printf '%q ' "$@")"; fi
    # Only the PATH of the key file goes on the command line, never the key.
    set +e
    in_container bash -c "env REPO_DIR='$REPO_DIR' RUN_DIR='$RUN_DIR' RUN_NAME='$RUN_NAME' \
        WHEEL_CACHE='$WHEEL_CACHE' WANDB_KEY_FILE='$WANDB_KEY_FILE' \
        RESUME_CKPT='$RESUME_CKPT' RESET_TRAINING_STATE='$RESET_TRAINING_STATE' \
        CONFIG='${CONFIG:-config/erayzer_train_kb_curriculum.yaml}' STEPS='${STEPS:-}' DATA_PATH='${DATA_PATH:-}' \
        WANDB_PROJECT='${WANDB_PROJECT:-}' WANDB_ENTITY='${WANDB_ENTITY:-}' WANDB_MODE='${WANDB_MODE:-}' \
        bash '$REPO_DIR/slurm/train_curriculum.sh' --inside $EXTRA"
    status=$?
    set -e
    prune_checkpoints
    exit $status
fi
shift  # --inside

# ---------------------------------------------------------------- in container
cd "$REPO_DIR"
nvidia-smi -L
for var in WANDB_PROJECT WANDB_ENTITY WANDB_MODE; do
    if [[ -z "${!var}" ]]; then unset "$var"; fi
done
if [[ -r "$WANDB_KEY_FILE" ]]; then
    WANDB_API_KEY="$(tr -d '[:space:]' < "$WANDB_KEY_FILE")"
    export WANDB_API_KEY
fi
export WANDB_DIR="$RUN_DIR"

echo "== 1/2 gsplat fork"
install_gsplat_fork

echo "== 2/2 curriculum training: $CONFIG -> $RUN_DIR"
ARGS=(
    -s training.checkpoint_dir "$RUN_DIR"
    -s training.resume_ckpt "$RESUME_CKPT"
    -s training.reset_training_state "$RESET_TRAINING_STATE"
    -s training.perceptual_loss_weight_path "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"
    -s training.wandb.run_name "$RUN_NAME"
)
if [[ -n "$STEPS" ]]; then ARGS+=(-s training.max_fwdbwd_passes "$STEPS"); fi
if [[ -n "$DATA_PATH" ]]; then  # the TartanAir folder, for both cameras of the mixed config
    ARGS+=(-s dataset.mix.tartanair_fish.train_path "$DATA_PATH" -s dataset.mix.tartanair_front.train_path "$DATA_PATH")
fi
torchrun --standalone --nproc_per_node 1 train.py --config "$CONFIG" "${ARGS[@]}" "$@" 2>&1 \
    | tee -a "$RUN_DIR/train.log"
exit "${PIPESTATUS[0]}"
