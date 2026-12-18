# [P3DCV-3DGEER] Build (or reuse) and install the PUBLIC 3DGEER build of gsplat
# (https://github.com/Praktikum3D/3dgeer, branch gsplat-geer @ f15cee2) instead of our gsplat KB fork.
# Source it inside the container, from $REPO_DIR, then call install_gsplat_geer.
#
# The source is a checkout at GEER_SRC (default p3dcv-3dgeer-src next to WHEEL_CACHE, i.e. ~/.cache/p3dcv-3dgeer-src, cloned once on the head
# node: compute nodes may have no GitHub access); glm is cloned at the commit gsplat 1.5.3 pins when the
# submodule is missing, as in docker/Dockerfile of alex-developer. The wheel is cached per commit,
# GPU architecture and torch version next to the KB fork's (WHEEL_CACHE).
#
# This build gives gradients for the Gaussians only (no view matrix / Ks / radial_coeffs gradients),
# see render_opencv_cam_geer_kb in erayzer_core/model/gaussians_renderer.py.

# Inside the container $USER is root: the default is next to the wheel cache, which the job passes in.
GEER_SRC="${GEER_SRC:-$(dirname "${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}")/p3dcv-3dgeer-src}"
GEER_COMMIT="${GEER_COMMIT:-f15cee225206944e38acdd0ab4a7ab4e4aae78a1}"

# [P3DCV] Our patch on top of it (GEER_PATCH= for the unmodified public build, which went blank in training):
# Gaussians get tiles from the cone of directions they cover instead of 3DGEER's tangent-space PBF, which drops
# every Gaussian that is large relative to its depth, far off axis or behind the camera plane; and the fisheye
# rays are solved by bisection (the original Newton solve leaves pixels of strongly distorted lenses empty).
# The backward pass also returns the gradient of every pixel ray (geer_rays), for the intrinsics.
# Checked against a brute-force renderer by scripts/check_3dgeer_angular.py.
GEER_PATCH="${GEER_PATCH-$(dirname "${BASH_SOURCE[0]}")/3dgeer_angular_tiles.patch}"

install_gsplat_geer() {
    local cache="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    local arch torch_version wheel_dir head
    head="$(git -c safe.directory='*' -C "$GEER_SRC" rev-parse HEAD)"
    if [[ "$head" != "$GEER_COMMIT" ]]; then
        echo "ERROR: $GEER_SRC is at $head, expected $GEER_COMMIT" >&2
        return 1
    fi
    arch="$(python -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())")"
    torch_version="$(python -c "import torch; print(torch.__version__)")"
    wheel_dir="$cache/geer-${GEER_COMMIT:0:12}-sm${arch/./}-torch${torch_version}"
    local patch=""
    if [[ -n "$GEER_PATCH" ]]; then
        patch="$(realpath "$GEER_PATCH")"
        wheel_dir="$wheel_dir-patch$(sha256sum "$patch" | cut -c1-12)"
    fi
    mkdir -p "$cache"
    if ls "$wheel_dir"/gsplat-*.whl >/dev/null 2>&1; then
        echo "reusing cached 3DGEER wheel $wheel_dir"
    else
        echo "building the 3DGEER wheel for sm_${arch/./} into $wheel_dir"
        local build="/tmp/$USER-geer-build-$$"
        cp -r "$GEER_SRC" "$build"
        rm -rf "$build/.git" "$build/gsplat/cuda/csrc/third_party/glm/.git"
        if [[ -n "$patch" ]]; then (cd "$build" && git apply --verbose "$patch") || return 1; fi
        rm -rf "$wheel_dir.tmp" && mkdir -p "$wheel_dir.tmp"
        (cd "$build" && TORCH_CUDA_ARCH_LIST="$arch" MAX_JOBS=4 \
            pip wheel --no-build-isolation --no-deps -w "$wheel_dir.tmp" .) || return 1
        mv "$wheel_dir.tmp" "$wheel_dir"
        rm -rf "$build"
    fi
    # uninstall first: the KB fork ships glm/.git as a file, a wheel built from a plain clone as a folder
    pip uninstall -y gsplat
    pip install --no-deps --force-reinstall "$wheel_dir"/gsplat-*.whl
    python -c "
import inspect
from gsplat import rasterization
p = inspect.signature(rasterization).parameters
assert 'with_geer' in p and ('geer_rays' in p or not '$patch'), 'the installed gsplat is not the (patched) 3DGEER build'
import gsplat; print('using the public 3DGEER build of gsplat:', gsplat.__file__)
"
}
