#!/bin/bash
#SBATCH --job-name=build-image
#SBATCH --partition=data
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Builds the container image from docker/Dockerfile and stores it as a single
# squashfs file in the shared team folder. Only needed when docker/ changes.
#
# The build needs no GPU, but the cluster hands out memory per GPU. Without one a
# job gets 4 GB and compiling gsplat runs out of memory, and --mem is refused.
# The data partition has old TITAN X cards that cannot run our code anyway.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

# IMAGE sets the output file, GSPLAT_REPO and GSPLAT_REF another gsplat (see docker/Dockerfile).
TAG="p3dcv-$(basename "$IMAGE" .sqsh)"

podman build -t "$TAG" ${GSPLAT_REPO:+--build-arg GSPLAT_REPO="$GSPLAT_REPO"} \
    ${GSPLAT_REF:+--build-arg GSPLAT_REF="$GSPLAT_REF"} \
    -f "$REPO_DIR/docker/Dockerfile" "$REPO_DIR/docker"

# Write next to the final location and rename at the end, so running jobs
# never see a partial image. The image is too large for /tmp.
mkdir -p "$(dirname "$IMAGE")"
rm -f "$IMAGE.tmp"
# On this cluster `enroot import` exits with status 127 after it has written
# the complete image, so its exit status is ignored and the result is
# verified instead.
enroot import -o "$IMAGE.tmp" "podman://$TAG" || echo "enroot import exited with status $?"
[ "$(head -c 4 "$IMAGE.tmp")" = hsqs ] || { echo "no squashfs image was written" >&2; exit 1; }
chmod 660 "$IMAGE.tmp"
mv "$IMAGE.tmp" "$IMAGE"

ls -lh "$IMAGE"
echo "Image written. Verify it with: sbatch $REPO_DIR/slurm/check_env.sh"
