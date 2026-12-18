#!/bin/bash
#SBATCH --job-name=check-3dgeer-angular
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err
# [P3DCV-3DGEER] Patched 3DGEER build against a brute-force renderer (scripts/check_3dgeer_angular.py).
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"
export WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
in_container bash -c "cd '$REPO_DIR' && export WHEEL_CACHE='$WHEEL_CACHE' && \
    source slurm/install_gsplat_geer.sh && install_gsplat_geer && python scripts/check_3dgeer_angular.py"
