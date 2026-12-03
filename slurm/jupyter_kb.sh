#!/bin/bash
#SBATCH --job-name=jupyter-kb
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Same as slurm/jupyter.sh, but installs the gsplat fork (third_party/gsplat,
# install_gsplat_fork in slurm/common.sh, cached wheel) inside the container
# first, so notebooks can render Kannala-Brandt cameras (camera_model="kb"),
# e.g. notebooks/infer_unseen_views.ipynb with a KB checkpoint.
#
# The log prints the URL, reachable from inside the VPN only. 24g cancels jobs
# that leave the GPU idle for two hours; scancel the job when you are done.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    PORT=$((20000 + RANDOM % 10000))
    TOKEN=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
    echo "URL: http://$(hostname -i):$PORT/lab?token=$TOKEN"
    WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    mkdir -p "$WHEEL_CACHE"
    in_container bash -c "env REPO_DIR='$REPO_DIR' WHEEL_CACHE='$WHEEL_CACHE' NB_HOME='/mnt/home/$USER' \
        PORT='$PORT' TOKEN='$TOKEN' bash '$REPO_DIR/slurm/jupyter_kb.sh' --inside"
    exit $?
fi

# ---------------------------------------------------------------- in container
cd "$REPO_DIR"
install_gsplat_fork
cd "$NB_HOME"
exec jupyter lab --no-browser --allow-root --ip 0.0.0.0 --port "$PORT" \
    --ServerApp.token="$TOKEN" --notebook-dir "$NB_HOME"
