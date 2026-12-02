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

# Run a command inside the container with /mnt and /tmp mounted.
in_container() {
    enroot start --root --rw --mount /mnt:mnt --mount /tmp:tmp "$IMAGE" "$@"
}

# [P3DCV-KB] Build (or reuse) and install the gsplat fork of third_party/gsplat.
# Call inside the container, from $REPO_DIR. Same build and wheel cache as
# slurm/test_gsplat_kb.sh: the cache key is a hash of the gsplat sources plus
# the GPU architecture and the torch version. Installs over the image's gsplat
# (the container's root file system is thrown away afterwards).
install_gsplat_fork() {
    local cache="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    local arch torch_version src_hash wheel_dir
    arch="$(python -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())")"
    torch_version="$(python -c "import torch; print(torch.__version__)")"
    src_hash="$(cd third_party/gsplat && find setup.py gsplat -type f \
        \( -name '*.py' -o -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.cpp' \
           -o -name '*.hpp' -o -name '*.inl' \) -not -path '*/__pycache__/*' -print0 \
        | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)"
    wheel_dir="$cache/${src_hash}-sm${arch/./}-torch${torch_version}"
    mkdir -p "$cache"
    if ls "$wheel_dir"/gsplat-*.whl >/dev/null 2>&1; then
        echo "reusing cached wheel $wheel_dir"
    else
        echo "building wheel for sm_${arch/./} into $wheel_dir"
        rm -rf "$wheel_dir.tmp"
        mkdir -p "$wheel_dir.tmp"
        TORCH_CUDA_ARCH_LIST="$arch" MAX_JOBS=4 \
            pip wheel --no-build-isolation --no-deps -w "$wheel_dir.tmp" third_party/gsplat
        mv "$wheel_dir.tmp" "$wheel_dir"
    fi
    pip install --no-deps --force-reinstall "$wheel_dir"/gsplat-*.whl
    python -c "
from gsplat.cuda._backend import _C
assert hasattr(_C.CameraModelType, 'KANNALA_BRANDT'), 'the installed gsplat is not the modified fork'
import gsplat; print('using gsplat fork:', gsplat.__file__)
"
}

# [P3DCV-KB] Make pytest importable (the image has none): install it into a
# separate folder without dependencies and put that folder on PYTHONPATH.
ensure_pytest() {
    local target="$1/pytest-site"
    if ! python -c "import pytest" 2>/dev/null; then
        pip install --no-deps --target "$target" pytest==7.4.4 iniconfig
        export PYTHONPATH="$target${PYTHONPATH:+:$PYTHONPATH}"
    fi
}
