#!/bin/bash
#SBATCH --job-name=train-team
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Trains on the team data (config/erayzer_train_team.yaml) and nothing else: TartanAir fisheye and
# front frames plus the DL3DV training scenes, all from the shared folder. DL3DV is unpacked to the
# local disk of the node and removed again. Every option of slurm/train_tartanair.sh works here too,
# except DATA_PATH, CAMERA and CAMERA_AUG, which would change the data.
#
# Example:
#   sbatch --export=ALL,RUN_NAME=eucm-team,CAMERA_MODEL=eucm,RENDERER=geer,GEER_TILE_MODE=projection slurm/train_team.sh
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

for name in DATA_PATH CAMERA CAMERA_AUG; do
    if [[ -n "${!name:-}" ]]; then
        echo "$name is set, but slurm/train_team.sh always uses the team data. Unset it." >&2
        exit 1
    fi
done

export RUN_NAME="${RUN_NAME:-erayzer-team}"
export RUN_DIR="${RUN_DIR:-/mnt/home/$USER/checkpoints/runs/$RUN_NAME}"
export CONFIG="${CONFIG:-config/erayzer_train_team.yaml}"
DL3DV_DIR="/tmp/$USER-dl3dv-team-${SLURM_JOB_ID:-$$}"
trap 'rm -rf "$DL3DV_DIR"' EXIT
mkdir -p "$RUN_DIR" "$DL3DV_DIR"

in_container python -m zipfile -e "$DATA_DIR/dl3dv/benchmark_fd96.zip" "$DL3DV_DIR"
in_container python "$REPO_DIR/scripts/prepare_dl3dv_train.py" "$DL3DV_DIR" --holdout 20 --test 20 --seed 0

bash "$REPO_DIR/slurm/train_tartanair.sh" \
    -s dataset.mix.dl3dv.train_manifest_path "$DL3DV_DIR/manifests/train.txt" \
    -s dataset.mix.dl3dv.eval_manifest_path "$DL3DV_DIR/manifests/holdout.txt" \
    -s dataset.mix.dl3dv.test_manifest_path "$DL3DV_DIR/manifests/test.txt" \
    "$@"
