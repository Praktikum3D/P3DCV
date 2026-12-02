#!/bin/bash
#SBATCH --job-name=train-tartanair
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Fine-tunes E-RayZer on zipped TartanAir V2 archives on one 24 GB GPU.
# Archives are read directly from $DATA_PATH without unpacking.
#
# Checkpoints go to $RUNS_DIR/$RUN_NAME. If a checkpoint already exists there,
# the job resumes from the newest one; otherwise it starts from INIT_CKPT.
#
# Example:
#   sbatch --export=ALL,RUN_NAME=tartanair-fish slurm/train_tartanair.sh
#   sbatch slurm/train_tartanair.sh -s training.lr 0.00005
#   sbatch --export=ALL,CONFIG=config/erayzer_train_kb_tartanair.yaml,RUN_NAME=kb-tartanair slurm/train_tartanair.sh
#   ([P3DCV-KB] CONFIG selects the config file, relative to the repository)
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

RUN_NAME="${RUN_NAME:-tartanair-finetune}"
CONFIG="${CONFIG:-config/erayzer_train_tartanair.yaml}"  # [P3DCV-KB]
RUN_DIR="${RUN_DIR:-$RUNS_DIR/$RUN_NAME}"
INIT_CKPT="${INIT_CKPT:-$PRETRAINED_DIR/erayzer_multi.pt}"
DATA_PATH="${DATA_PATH:-$DATA_DIR/tartanair}"
CAMERA="${CAMERA:-lcam_fish}"
KEEP_CKPTS="${KEEP_CKPTS:-2}"

# Defaults for one 24 GB GPU (effective batch size = BATCH_SIZE_PER_GPU * GRAD_ACCUM_STEPS).
BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-2}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
MAX_STEPS="${MAX_STEPS:-20000}"
LR="${LR:-0.0001}"
WARMUP="${WARMUP:-500}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-1000}"
NUM_WORKERS="${NUM_WORKERS:-4}"

mkdir -p "$RUN_DIR"

prune_checkpoints() {
    { ls -1 "$RUN_DIR"/ckpt_*.pt 2>/dev/null || true; } | sort | head -n "-$KEEP_CKPTS" | xargs -r rm -f --
}

LATEST="$(ls -1t "$RUN_DIR"/ckpt_*.pt "$RUN_DIR"/last.pt 2>/dev/null | head -n 1 || true)"
if [[ -n "$LATEST" ]]; then
    RESUME_CKPT="$LATEST"
    RESET_TRAINING_STATE=false
    echo "Continuing run $RUN_NAME from $RESUME_CKPT"
else
    RESUME_CKPT="$INIT_CKPT"
    RESET_TRAINING_STATE=true
    echo "Starting run $RUN_NAME from $RESUME_CKPT"
fi
prune_checkpoints

PRUNER_PID=""
cleanup() {
    [[ -n "$PRUNER_PID" ]] && kill "$PRUNER_PID" 2>/dev/null || true
}
trap cleanup EXIT

( while sleep 600; do prune_checkpoints; done ) &
PRUNER_PID=$!

EXTRA_ARGS=(
    -s dataset.train_path "$DATA_PATH"
    -s dataset.camera_name "$CAMERA"
    -s training.checkpoint_dir "$RUN_DIR"
    -s training.resume_ckpt "$RESUME_CKPT"
    -s training.reset_training_state "$RESET_TRAINING_STATE"
    -s training.batch_size_per_gpu "$BATCH_SIZE_PER_GPU"
    -s training.grad_accum_steps "$GRAD_ACCUM_STEPS"
    -s training.max_fwdbwd_passes "$MAX_STEPS"
    -s training.lr "$LR"
    -s training.warmup "$WARMUP"
    -s training.checkpoint_every "$CHECKPOINT_EVERY"
    -s training.num_workers "$NUM_WORKERS"
    -s training.perceptual_loss_weight_path "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"
    "$@"
)

in_container bash -c "cd '$REPO_DIR' && torchrun --standalone --nproc_per_node 1 train.py \
    --config '$CONFIG' $(printf '%q ' "${EXTRA_ARGS[@]}")"

prune_checkpoints
