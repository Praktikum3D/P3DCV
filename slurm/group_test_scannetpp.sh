#!/bin/bash
#SBATCH --job-name=group-test-spp
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-SCANNETPP] Group test add-on on real fisheye images (config/group_test_scannetpp_v1.yaml):
# ScanNet++ DSLR, official nvs_sem_val scenes, mounted read-only from /mnt/datasets (no copy).
# Same arguments as slurm/group_test.sh; installs the gsplat KB fork first (KB-head checkpoints).
#
#   sbatch --export=ALL,RUN=kb-gt-reproj slurm/group_test_scannetpp.sh
#   sbatch --export=ALL,CKPT=/path/last.pt,MODEL_CONFIG=/path/config.yaml,RUN_NAME=x slurm/group_test_scannetpp.sh
# MAX_SAMPLES limits the samples for a quick look, EXTRA_ARGS goes to evaluation/group_test.py.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"
source "$REPO_DIR/slurm/mount_scannetpp.sh"

PROTOCOL="${PROTOCOL:-config/group_test_scannetpp_v1.yaml}"
SPLIT="${SPLIT:-test}"
if [[ -n "${RUN:-}" ]]; then
    CKPT="${CKPT:-$(ls -t "$RUNS_DIR/$RUN"/*.pt | head -n 1)}"
    MODEL_CONFIG="${MODEL_CONFIG:-$RUNS_DIR/$RUN/config.yaml}"
fi
: "${CKPT:?set RUN or CKPT}"
: "${MODEL_CONFIG:?set RUN or MODEL_CONFIG}"
NAME="${RUN_NAME:-${RUN:-$(basename "$CKPT" .pt)}}"
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/group_test/$NAME-scannetpp-$SPLIT-$SLURM_JOB_ID}"

SPP_DIR="/tmp/$USER-scannetpp-$SLURM_JOB_ID"
trap 'unmount_scannetpp "$SPP_DIR"' EXIT
mount_scannetpp "$SPP_DIR"

export WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
mkdir -p "$WHEEL_CACHE"
echo "checkpoint $CKPT"
echo "config     $MODEL_CONFIG"
echo "split      $SPLIT -> $OUT_DIR"
in_container bash -c "cd '$REPO_DIR' && export WHEEL_CACHE='$WHEEL_CACHE' && source slurm/common.sh && install_gsplat_fork && python -m evaluation.group_test \
    --protocol '$PROTOCOL' --split '$SPLIT' \
    --model-config '$MODEL_CONFIG' --checkpoint '$CKPT' \
    --out-dir '$OUT_DIR' --run-name '$NAME' \
    -s sources.scannetpp.data_path '$SCANNETPP_DATA' -s sources.scannetpp.splits_path '$SCANNETPP_SPLITS' \
    ${MAX_SAMPLES:+--max-samples $MAX_SAMPLES} ${EXTRA_ARGS:-}"

cat "$OUT_DIR/summary.md"
