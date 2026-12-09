#!/bin/bash
#SBATCH --job-name=eval-remap-3d
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Evaluates 3D point cloud (Accuracy, Completeness, Chamfer, F-Score, Outlier%) and
# Depth (AbsRel, RMSE, delta<1.25) metrics across fisheye remapping & black-border masking.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

TEST_DIR="${TEST_DIR:-$DATA_DIR/test_set_v1}"
TARTANAIR_DIR="${TARTANAIR_DIR:-$DATA_DIR/tartanair}"
CKPT="${CKPT:-$PRETRAINED_DIR/erayzer_multi.pt}"
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/eval_remapping_3d}"

in_container python "$REPO_DIR/scripts/eval_remapping_3d.py" \
    --test-dir "$TEST_DIR" \
    --tartanair-dir "$TARTANAIR_DIR" \
    --ckpt "$CKPT" \
    --out "$OUT_DIR" \
    "$@"
