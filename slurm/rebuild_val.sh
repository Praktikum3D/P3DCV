#!/bin/bash
#SBATCH --job-name=sampson-rebuild
#SBATCH --partition=24g
#SBATCH --qos=students_opportunistic
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err
# Rebuild the VAL scenes with refined camera and poses:  sbatch --export=ALL,RUNS="a b" slurm/rebuild_val.sh
set -euo pipefail
export REPO_DIR=${REPO_DIR:-/mnt/home/$USER/code/P3DCV-rebuild2} IMAGE=/mnt/home/$USER/envs/p3dcv-beyond90-alex.sqsh
source "$REPO_DIR/slurm/common.sh"
W=/tmp/$USER-rebuild-$SLURM_JOB_ID; trap 'rm -rf "$W"' EXIT; mkdir -p "$W"
in_container python -m zipfile -e "$DATA_DIR/dl3dv/benchmark_fd96.zip" "$W/dl3dv"
in_container python "$REPO_DIR/scripts/prepare_dl3dv_train.py" "$W/dl3dv" --holdout 20 --test 20 --seed 0 >/dev/null
A=""; for r in $RUNS; do A="$A --run $r /mnt/home/$USER/checkpoints/runs/$r/config.yaml /mnt/home/$USER/checkpoints/runs/$r/last.pt"; done
C="python scripts/rebuild_val.py $A --refined /mnt/home/$USER/runs/team/refine --dl3dv-manifest $W/dl3dv/manifests/holdout.txt"
in_container bash -c "cd '$REPO_DIR'; pip install -q --target $W/pyt pytest 2>/dev/null; PYTHONPATH=$W/pyt python -m pytest tests/test_pose_gauge.py tests/test_sampson_refine.py -q"
in_container bash -c "cd '$REPO_DIR' && $C --out $W/smoke --max-samples 2 --steps 10 && echo SMOKE OK && $C --out /mnt/home/$USER/runs/team/refine"
