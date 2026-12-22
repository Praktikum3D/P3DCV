# Shared paths for all job scripts. Source this file, do not execute it.
# Every value can be overridden from the environment.

# Shared team folder: data, checkpoints and the container image.
export PROJECT_DIR="${PROJECT_DIR:-/mnt/projects/p3dcv/anycam}"
# Personal clone of this repository.
export REPO_DIR="${REPO_DIR:-/mnt/home/$USER/code/P3DCV}"

export DATA_DIR="$PROJECT_DIR/data"
export PRETRAINED_DIR="$PROJECT_DIR/checkpoints/pretrained"
export RUNS_DIR="$PROJECT_DIR/checkpoints/runs"
export IMAGE="${IMAGE:-$PROJECT_DIR/envs/p3dcv.sqsh}"

# The image holds two builds of the Python package gsplat. The fork of E-RayZer is
# the default, RENDERER=geer puts our 3DGEER in /opt/3dgeer in front of it.
GEER_PATH=/opt/3dgeer

# Prints the renderer a run was trained with, read from its config.yaml.
config_renderer() {
    sed -n 's/^ *renderer: *\([a-z]*\).*/\1/p' "$1" | head -n 1
}

# Run a command inside the container with /mnt and /tmp mounted.
in_container() {
    local prefix=()
    if [[ "${RENDERER:-gsplat}" == geer ]]; then prefix=(env "PYTHONPATH=$GEER_PATH"); fi
    enroot start --root --rw --mount /mnt:mnt --mount /tmp:tmp "$IMAGE" \
        ${prefix[@]+"${prefix[@]}"} "$@"
}
