#!/bin/bash
#SBATCH --job-name=kb-frozen-dl3dv
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-FREEZE] Like slurm/train_curriculum.sh, but with
# config/erayzer_train_kb_frozen_dl3dv.yaml: most of E-RayZer frozen
# (training.freeze) and DL3DV mixed in next to TartanAir fish + front.
#
# DL3DV: data/dl3dv/benchmark_fd96.zip (140 scenes x 10 images) is unpacked to
# the node's local /tmp (never into the shared folder) and prepared with
# scripts/prepare_dl3dv_train.py: DL3DV_HOLDOUT scenes (default 20, seed 0, the
# same on every resume) are kept for validation ($RUN_DIR/holdout_scenes.txt)
# and DL3DV_TEST (20) more for the final test set ($RUN_DIR/test_scenes.txt,
# see slurm/evaluate_test.sh). Note: these are the scenes of the paper's DL3DV
# benchmark, so after this run only the test scenes are a fair DL3DV test.
#
# Checkpoints, resuming (same RUN_NAME), pruning and the W&B key work as in
# slurm/train_curriculum.sh. The gsplat fork is installed first.
#
# Examples:
#   sbatch slurm/train_frozen_dl3dv.sh
#   sbatch --export=ALL,STEPS=300 slurm/train_frozen_dl3dv.sh -s validation.every 100   # quick check
#   sbatch --export=ALL,RUN_NAME=kb-frozen-headonly slurm/train_frozen_dl3dv.sh \
#       -s training.freeze.trainable pose_predictor.kb_head          # camera head only
#   (several prefixes: -s training.freeze.trainable pose_predictor.kb_head,mlp_fuse)
#   sbatch --export=ALL,SCANNETPP=1,CONFIG=config/erayzer_train_kb_gt_reproj_scannetpp.yaml,RUN_NAME=... slurm/train_frozen_dl3dv.sh
#       ([P3DCV-SCANNETPP] mounts ScanNet++ for the scannetpp source, see slurm/mount_scannetpp.sh)
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    RUN_NAME="${RUN_NAME:-kb-frozen-dl3dv-enc}"  # run 1 (head only) was kb-frozen-dl3dv
    RUN_DIR="${RUN_DIR:-$RUNS_DIR/$RUN_NAME}"
    WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    WANDB_KEY_FILE="${WANDB_KEY_FILE:-/mnt/home/$USER/.config/wandb/api_key}"
    KEEP_CKPTS="${KEEP_CKPTS:-2}"
    DL3DV_ARCHIVE="${DL3DV_ARCHIVE:-$DATA_DIR/dl3dv/benchmark_fd96.zip}"
    DL3DV_HOLDOUT="${DL3DV_HOLDOUT:-20}"
    DL3DV_TEST="${DL3DV_TEST:-20}"   # [P3DCV-TEST] keep equal to slurm/evaluate_test.sh
    DL3DV_DIR="/tmp/$USER-dl3dv-frozen-${SLURM_JOB_ID:-$$}"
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
    # [P3DCV-SCANNETPP] SCANNETPP=1 mounts ScanNet++ (read-only, lazily, no copy) for a config with a
    # scannetpp source (config/erayzer_train_kb_gt_reproj_scannetpp.yaml) and points that source at it.
    SPP_DIR="/tmp/$USER-scannetpp-${SLURM_JOB_ID:-$$}"
    trap 'kill "$PRUNER_PID" 2>/dev/null || true; if type unmount_scannetpp >/dev/null 2>&1; then unmount_scannetpp "$SPP_DIR"; fi; rm -rf "$DL3DV_DIR"' EXIT
    if [[ -n "${SCANNETPP:-}" ]]; then
        source "$REPO_DIR/slurm/mount_scannetpp.sh"
        mount_scannetpp "$SPP_DIR"
        set -- "$@" -s dataset.mix.scannetpp.data_path "$SCANNETPP_DATA" -s dataset.mix.scannetpp.splits_path "$SCANNETPP_SPLITS"
    fi

    EXTRA=""
    if (($#)); then EXTRA="$(printf '%q ' "$@")"; fi
    # Only the PATH of the key file goes on the command line, never the key.
    set +e
    in_container bash -c "env REPO_DIR='$REPO_DIR' RUN_DIR='$RUN_DIR' RUN_NAME='$RUN_NAME' \
        WHEEL_CACHE='$WHEEL_CACHE' WANDB_KEY_FILE='$WANDB_KEY_FILE' \
        RESUME_CKPT='$RESUME_CKPT' RESET_TRAINING_STATE='$RESET_TRAINING_STATE' \
        CONFIG='${CONFIG:-config/erayzer_train_kb_frozen_dl3dv.yaml}' STEPS='${STEPS:-}' DATA_PATH='${DATA_PATH:-}' \
        DL3DV_ARCHIVE='$DL3DV_ARCHIVE' DL3DV_HOLDOUT='$DL3DV_HOLDOUT' DL3DV_TEST='$DL3DV_TEST' DL3DV_DIR='$DL3DV_DIR' \
        WANDB_PROJECT='${WANDB_PROJECT:-}' WANDB_ENTITY='${WANDB_ENTITY:-}' WANDB_MODE='${WANDB_MODE:-}' \
        bash '$REPO_DIR/slurm/train_frozen_dl3dv.sh' --inside $EXTRA"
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

echo "== 1/3 gsplat fork"
install_gsplat_fork

echo "== 2/3 DL3DV: $DL3DV_ARCHIVE -> $DL3DV_DIR"
mkdir -p "$DL3DV_DIR"
python -m zipfile -e "$DL3DV_ARCHIVE" "$DL3DV_DIR"
python scripts/prepare_dl3dv_train.py "$DL3DV_DIR" \
    --holdout "$DL3DV_HOLDOUT" --holdout-list "$RUN_DIR/holdout_scenes.txt" \
    --test "$DL3DV_TEST" --test-list "$RUN_DIR/test_scenes.txt"

echo "== 3/3 frozen training: $CONFIG -> $RUN_DIR"
ARGS=(
    -s training.checkpoint_dir "$RUN_DIR"
    -s training.resume_ckpt "$RESUME_CKPT"
    -s training.reset_training_state "$RESET_TRAINING_STATE"
    -s training.perceptual_loss_weight_path "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"
    -s training.wandb.run_name "$RUN_NAME"
    -s dataset.mix.dl3dv.train_manifest_path "$DL3DV_DIR/manifests/train.txt"
    -s dataset.mix.dl3dv.eval_manifest_path "$DL3DV_DIR/manifests/holdout.txt"
    -s dataset.mix.dl3dv.test_manifest_path "$DL3DV_DIR/manifests/test.txt"
)
if [[ -n "$STEPS" ]]; then ARGS+=(-s training.max_fwdbwd_passes "$STEPS"); fi
if [[ -n "$DATA_PATH" ]]; then  # the TartanAir folder, for both cameras of the mixed config
    ARGS+=(-s dataset.mix.tartanair_fish.train_path "$DATA_PATH" -s dataset.mix.tartanair_front.train_path "$DATA_PATH")
fi
torchrun --standalone --nproc_per_node 1 train.py --config "$CONFIG" "${ARGS[@]}" "$@" 2>&1 \
    | tee -a "$RUN_DIR/train.log"
exit "${PIPESTATUS[0]}"
