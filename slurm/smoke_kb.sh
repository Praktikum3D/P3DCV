#!/bin/bash
#SBATCH --job-name=smoke-kb
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-KB] Smoke run of the Kannala-Brandt camera head: 200 fwd/bwd passes of
# config/erayzer_train_kb_tartanair.yaml on the TartanAir sample archive,
# starting from erayzer_multi.pt, without saving checkpoints. Prints seconds per
# step and the peak GPU memory at the end (scripts/smoke_kb.py).
#
# Same partition and container as slurm/train_tartanair.sh. Inside the
# container the gsplat fork (third_party/gsplat) is installed first, with the
# wheel cache of slurm/test_gsplat_kb.sh (install_gsplat_fork in common.sh):
# the image's gsplat cannot render camera_model="kb".
#
# Example:
#   sbatch slurm/smoke_kb.sh
#   sbatch --export=ALL,STEPS=50 slurm/smoke_kb.sh -s training.batch_size_per_gpu 1
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/smoke-kb-${SLURM_JOB_ID:-manual}}"
    WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    mkdir -p "$OUT_DIR" "$WHEEL_CACHE"
    EXTRA=""
    if (($#)); then EXTRA="$(printf '%q ' "$@")"; fi
    in_container bash -c "env REPO_DIR='$REPO_DIR' OUT_DIR='$OUT_DIR' WHEEL_CACHE='$WHEEL_CACHE' \
        STEPS='${STEPS:-200}' bash '$REPO_DIR/slurm/smoke_kb.sh' --inside $EXTRA"
    exit $?
fi
shift  # --inside

# ---------------------------------------------------------------- in container
cd "$REPO_DIR"
nvidia-smi -L
echo "== 1/2 gsplat fork"
install_gsplat_fork

echo "== 2/2 ${STEPS} fwd/bwd passes"
ARCHIVE="$DATA_DIR/tartanair/ArchVizTinyHouseNight/Data_hard/image_lcam_fish.zip"
python scripts/smoke_kb.py --config config/erayzer_train_kb_tartanair.yaml \
    -s dataset.train_path "$ARCHIVE" \
    -s dataset.camera_name lcam_fish \
    -s training.checkpoint_dir "$OUT_DIR/checkpoints" \
    -s training.resume_ckpt "$PRETRAINED_DIR/erayzer_multi.pt" \
    -s training.reset_training_state true \
    -s training.max_fwdbwd_passes "$STEPS" \
    -s training.checkpoint_every 100000000 \
    -s training.save_last false \
    -s training.print_every 20 \
    -s training.perceptual_loss_weight_path "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat" \
    "$@" 2>&1 | tee "$OUT_DIR/smoke.log"
exit "${PIPESTATUS[0]}"
