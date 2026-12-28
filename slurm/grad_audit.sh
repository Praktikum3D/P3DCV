#!/bin/bash
#SBATCH --job-name=grad-audit
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-GRAD-AUDIT] scripts/grad_audit.py on a few training batches (same data setup as
# slurm/train_frozen_dl3dv.sh: gsplat fork, DL3DV unpacked to the node's /tmp). Writes only
# its log; no checkpoint, no W&B.
#   sbatch --export=ALL,REPO_DIR=...,CONFIG=...,CKPT=...,PASSES="1 2" slurm/grad_audit.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    DL3DV_DIR="/tmp/$USER-dl3dv-audit-${SLURM_JOB_ID:-$$}"
    trap 'rm -rf "$DL3DV_DIR"' EXIT
    in_container bash -c "env REPO_DIR='$REPO_DIR' CONFIG='${CONFIG:?}' CKPT='${CKPT:?}' PASSES='${PASSES:-}' \
        STEP='${STEP:-10000}' BATCHES='${BATCHES:-6}' DL3DV_DIR='$DL3DV_DIR' \
        WHEEL_CACHE='${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}' \
        bash '$REPO_DIR/slurm/grad_audit.sh' --inside"
    exit $?
fi

cd "$REPO_DIR"
nvidia-smi -L
install_gsplat_fork
mkdir -p "$DL3DV_DIR"
python -m zipfile -e "$DATA_DIR/dl3dv/benchmark_fd96.zip" "$DL3DV_DIR"
python scripts/prepare_dl3dv_train.py "$DL3DV_DIR" --holdout 20 --holdout-list "$DL3DV_DIR/holdout.txt" \
    --test 20 --test-list "$DL3DV_DIR/test.txt"
EXTRA=()
if [[ -n "$PASSES" ]]; then EXTRA+=(--passes $PASSES); fi
python scripts/grad_audit.py -c "$CONFIG" --batches "$BATCHES" --step "$STEP" "${EXTRA[@]}" \
    -s training.resume_ckpt "$CKPT" \
    -s training.perceptual_loss_weight_path "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat" \
    -s training.wandb.enabled false \
    -s validation.enabled false \
    -s dataset.mix.dl3dv.train_manifest_path "$DL3DV_DIR/manifests/train.txt" \
    -s dataset.mix.dl3dv.eval_manifest_path "$DL3DV_DIR/manifests/holdout.txt" \
    -s dataset.mix.dl3dv.test_manifest_path "$DL3DV_DIR/manifests/test.txt"
