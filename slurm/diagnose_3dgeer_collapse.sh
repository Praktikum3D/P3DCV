#!/bin/bash
#SBATCH --job-name=diag-3dgeer
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err
# [P3DCV-3DGEER] Which Gaussians does 3DGEER drop, and why (scripts/diagnose_3dgeer_collapse.py)?
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"
export WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
OUT="/mnt/home/$USER/runs/diag-3dgeer-$SLURM_JOB_ID"
mkdir -p "$OUT"
A="$RUNS_DIR/kb-gt-reproj-3dgeer-kbgrad-v2"; B="$RUNS_DIR/kb-gt-reproj"
# CKPTS: space separated NAME=ckpt.pt:config.yaml
CKPTS="${CKPTS:-geer=$A/ckpt_0000000000015000.pt:$A/config.yaml kbfork=$B/last.pt:$B/config.yaml}"
# DUMP: d.pt of an earlier run of this script; only measure the render gradient for the camera on it
if [ -n "${DUMP:-}" ]; then
    in_container bash -c "cd '$REPO_DIR' && export WHEEL_CACHE='$WHEEL_CACHE' && source slurm/common.sh && \
        source slurm/install_gsplat_geer.sh && install_gsplat_geer && \
        python scripts/diagnose_3dgeer_collapse.py --phase grad --out '$DUMP'"
    exit 0
fi
in_container bash -c "cd '$REPO_DIR' && export WHEEL_CACHE='$WHEEL_CACHE' && source slurm/common.sh && install_gsplat_fork && \
    python scripts/diagnose_3dgeer_collapse.py --phase dump --out '$OUT/d.pt' --ckpt $CKPTS && \
    python scripts/diagnose_3dgeer_collapse.py --phase kb --out '$OUT/d.pt' && \
    source slurm/install_gsplat_geer.sh && install_gsplat_geer && \
    python scripts/diagnose_3dgeer_collapse.py --phase geer --out '$OUT/d.pt'"
