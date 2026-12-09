#!/bin/bash
#SBATCH --job-name=eval-remap
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=00:45:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Evaluates fisheye-to-pinhole remapping variants and black-border Gaussian masking
# with pretrained E-RayZer on the fisheye scenes of test_set_v1.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

TEST_DIR="${TEST_DIR:-$DATA_DIR/test_set_v1}"
CKPT="${CKPT:-$PRETRAINED_DIR/erayzer_multi.pt}"
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/eval_remapping}"

in_container python "$REPO_DIR/scripts/eval_remapping.py" \
    --test-dir "$TEST_DIR" \
    --ckpt "$CKPT" \
    --out "$OUT_DIR" \
    "$@"
