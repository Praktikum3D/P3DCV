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
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

RUN_NAME="${RUN_NAME:-tartanair-finetune}"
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
# Learning rate of the camera heads (focal length and UCM alpha) as a factor of LR, decaying to zero
# over CAMERA_LR_DECAY_STEPS forward/backward steps (same unit as MAX_STEPS, 0 turns the decay off).
CAMERA_LR_SCALE="${CAMERA_LR_SCALE:-1.0}"
CAMERA_LR_DECAY_STEPS="${CAMERA_LR_DECAY_STEPS:-0}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-1000}"
NUM_WORKERS="${NUM_WORKERS:-4}"
# Weights & Biases logging. Set WANDB_PROJECT= (empty) to turn it off.
# The key file holds one line WANDB_API_KEY=... and should be readable only by you.
WANDB_PROJECT="${WANDB_PROJECT-p3dcv}"
WANDB_KEY_FILE="${WANDB_KEY_FILE:-/mnt/home/$USER/.secrets/wandb.env}"
VIS_EVERY="${VIS_EVERY:-500}"
# Camera model for rays and rendering: pinhole, fisheye (equidistant), ucm (unified camera model with a
# learned alpha per scene, starting at ALPHA_INIT; 0.62 matches the TartanAir fisheye) or eucm (the
# enhanced unified camera model, alpha plus a second shape parameter beta; beta stays pinned at 1,
# where eucm is exactly ucm, unless LEARN_BETA is set).
# The fisheye F_SCALE turns the focal length of erayzer_multi.pt on TartanAir (about 1.1) into
# px per radian near 195 degrees (0.29).
CAMERA_MODEL="${CAMERA_MODEL:-pinhole}"
# How 3DGEER assigns its tiles (only used with RENDERER=geer): pbf is its own bounding function, which
# renders nothing beyond 90 degrees off axis, projection projects the centres with the camera model and
# fills a fisheye image out to its border. The loss mask follows and covers the whole image circle then.
GEER_TILE_MODE="${GEER_TILE_MODE:-pbf}"
# A small near plane keeps fisheye content close to 90 degrees from being dropped.
if [[ "$CAMERA_MODEL" != pinhole ]]; then F_SCALE="${F_SCALE:-0.26}" NEAR="${NEAR:-0.01}"; else F_SCALE="${F_SCALE:-1.0}" NEAR="${NEAR:-0.2}"; fi

mkdir -p "$RUN_DIR"
# The camera settings are not stored in the checkpoint, so a resumed run must use the same ones.
SAVED_MODEL="$(sed -n 's/^ *camera_model: *//p' "$RUN_DIR/config.yaml" 2>/dev/null | head -n 1 || true)"
if [[ -f "$RUN_DIR/config.yaml" && "${SAVED_MODEL:-pinhole}" != "$CAMERA_MODEL" ]]; then
    echo "CAMERA_MODEL=$CAMERA_MODEL differs from $RUN_DIR/config.yaml, use the same one or a new RUN_NAME" >&2
    exit 1
fi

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
    -s training.camera_lr_scale "$CAMERA_LR_SCALE"
    -s training.camera_lr_decay_steps "$CAMERA_LR_DECAY_STEPS"
    -s training.checkpoint_every "$CHECKPOINT_EVERY"
    -s training.num_workers "$NUM_WORKERS"
    -s training.perceptual_loss_weight_path "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"
    -s training.vis_every "$VIS_EVERY"
    -s model.camera_model "$CAMERA_MODEL"
    -s model.f_scale "$F_SCALE"
    -s model.near_plane "$NEAR"
    -s model.alpha_init "${ALPHA_INIT:-0.62}"
    -s model.renderer "${RENDERER:-gsplat}"
    -s model.geer_tile_mode "$GEER_TILE_MODE"
    "$@"
)
# CAMERA_AUG=1 resamples every sample to its own randomly drawn camera (needs CAMERA=lcam_fish).
# Unset means the dataset behaves exactly as before.
if [[ -n "${CAMERA_AUG:-}" ]]; then
    EXTRA_ARGS=(
        -s dataset.camera_augmentation true
        "${EXTRA_ARGS[@]}"
    )
fi
# CAMERA_AUG_RANGES widens or narrows the bounds CAMERA_AUG draws from, as whitespace separated
# triples of name, low and high, for example
#   CAMERA_AUG_RANGES="pinhole 45 130 fisheye 110 215 ucm 110 215 alpha 0.25 0.95"
# Whitespace rather than commas because sbatch --export cuts values at every comma, and one value
# rather than one per bound because -s parses a single scalar; `normalize_aug_ranges` in
# training/camera_augmentation.py reads this form and fills the rest from the defaults. Unset means
# the bounds every run so far has drawn from, pinhole 60 to 120, fisheye and UCM 120 to 195,
# alpha 0.3 to 0.9.
if [[ -n "${CAMERA_AUG_RANGES:-}" ]]; then
    if [[ -z "${CAMERA_AUG:-}" ]]; then
        echo "WARNING: CAMERA_AUG_RANGES without CAMERA_AUG, no sample is resampled and the" \
             "bounds do nothing" >&2
    fi
    EXTRA_ARGS=(
        -s dataset.camera_aug_ranges "$CAMERA_AUG_RANGES"
        "${EXTRA_ARGS[@]}"
    )
fi
# LEARN_BETA=1 lets CAMERA_MODEL=eucm learn its beta. Unset keeps beta at exactly 1, which is the UCM.
if [[ -n "${LEARN_BETA:-}" ]]; then
    EXTRA_ARGS=(
        -s model.learn_beta true
        "${EXTRA_ARGS[@]}"
    )
fi
# LINE_LOSS_WEIGHT turns the plumb line loss on and switches the line detection in the loader on with
# it, since the loss is silent without the lines. Leave it unset for every run that does not want it.
# LINE_CACHE_DIR points at what slurm/precompute_lines.sh built and is what makes the term affordable:
# detecting in the training step costs about 12 seconds of CPU per sample against one second of GPU,
# which is a job sitting at 25 percent GPU utilisation. With the cache the lines cost nothing
# measurable and are detected at the full native resolution, which is also the only resolution where
# the term points the right way, see the measurement in train.plumbline_loss.
if [[ -n "${LINE_LOSS_WEIGHT:-}" ]]; then
    EXTRA_ARGS=(
        -s dataset.detect_lines true
        -s training.line_loss_weight "$LINE_LOSS_WEIGHT"
        "${EXTRA_ARGS[@]}"
    )
    if [[ -n "${LINE_CACHE_DIR:-}" ]]; then
        EXTRA_ARGS=(-s dataset.line_cache_dir "$LINE_CACHE_DIR" "${EXTRA_ARGS[@]}")
    else
        echo "WARNING: LINE_LOSS_WEIGHT without LINE_CACHE_DIR, every sample will detect its own" \
             "lines and the GPU will idle; run slurm/precompute_lines.sh first" >&2
    fi
fi
if [[ -n "$WANDB_PROJECT" ]]; then
    EXTRA_ARGS=(
        -s training.wandb_project "$WANDB_PROJECT"
        -s training.wandb_run_name "$RUN_NAME"
        -s training.wandb_key_file "$WANDB_KEY_FILE"
        "${EXTRA_ARGS[@]}"
    )
fi

in_container bash -c "cd '$REPO_DIR' && torchrun --standalone --nproc_per_node 1 train.py \
    --config config/erayzer_train_tartanair.yaml $(printf '%q ' "${EXTRA_ARGS[@]}")"

prune_checkpoints
