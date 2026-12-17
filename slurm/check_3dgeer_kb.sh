#!/bin/bash
#SBATCH --job-name=check-3dgeer-kb
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err
# [P3DCV-3DGEER] Image / gradient / memory check of the public 3DGEER build against the gsplat KB fork
# (scripts/check_3dgeer_kb.py). Builds the 3DGEER wheel into the cache on first use (~10-20 min).
#   sbatch slurm/check_3dgeer_kb.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"
export WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
OUT="/mnt/home/$USER/runs/check-3dgeer-kb-${SLURM_JOB_ID}.pt"
in_container bash -c "cd '$REPO_DIR' && export WHEEL_CACHE='$WHEEL_CACHE' && source slurm/common.sh && \
    install_gsplat_fork && python scripts/check_3dgeer_kb.py --phase kb --out '$OUT' && \
    source slurm/install_gsplat_geer.sh && install_gsplat_geer && python scripts/check_3dgeer_kb.py --phase geer --out '$OUT'"
