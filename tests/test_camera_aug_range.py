"""The drawing bounds of the camera augmentation are configurable and default to today's values.

Why this file exists: the cameras that fail the evaluation harness are exactly the ones at the
edges of the drawing range, and the drawing range is today hard coded to the same bounds the
harness tests. Making the bounds a parameter lets a later run push the test cameras into the
interior of the training distribution. Nothing here changes what an unconfigured run draws, and the
first test is what pins that down.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.camera_augmentation import (  # noqa: E402
    DEFAULT_AUG_RANGES,
    camera_rays,
    focal_for_fov,
    normalize_aug_ranges,
    remap_views,
    sample_camera,
    ucm_theta_max,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "slurm", "train_tartanair.sh")

# Twelve consecutive draws of `sample_camera(np.random.default_rng(seed))`, read off the code as it
# stood before the bounds became a parameter (commit c007e1d) and written out with repr, which
# round trips a float exactly. Hard coded on purpose: a reference computed from the current code
# would only prove the code equals itself.
REFERENCE_DRAWS = {
    0: [
        ("ucm", 140.23400353229027, 0.3245841143617168),
        ("pinhole", 108.79621435201634, None),
        ("ucm", 165.49768318253848, 0.7376979365903991),
        ("ucm", 190.13043178408262, 0.7895121324729193),
        ("pinhole", 111.44425659525416, None),
        ("pinhole", 103.77932678579664, None),
        ("pinhole", 111.7907353409932, None),
        ("ucm", 142.47839179030387, 0.5536123327185951),
        ("pinhole", 67.45699658997384, None),
        ("ucm", 168.53921336806877, 0.6692310668887523),
        ("fisheye", 194.79074518419083, None),
        ("ucm", 171.4156488360521, 0.6902755657606898),
    ],
    12345: [
        ("pinhole", 79.00550038258517, None),
        ("ucm", 170.7191003063231, 0.5346657303611454),
        ("fisheye", 164.87315651903924, None),
        ("pinhole", 100.36536264087728, None),
        ("ucm", 138.61842859721781, 0.8693286910999911),
        ("ucm", 127.19234516955841, 0.5651037997006877),
        ("ucm", 172.30901249115166, 0.49588371844206725),
        ("ucm", 136.51012166591147, 0.34895674172532487),
        ("pinhole", 80.40601109728232, None),
        ("fisheye", 139.98157712180782, None),
        ("ucm", 134.4970791967121, 0.3776814457063202),
        ("pinhole", 95.91408081989479, None),
    ],
}


def _draw(seed: int, count: int, **kwargs):
    rng = np.random.default_rng(seed)
    return [sample_camera(rng, **kwargs) for _ in range(count)]


# 1. The default is bit for bit what it was, which is what keeps every finished run comparable.


@pytest.mark.parametrize("seed", sorted(REFERENCE_DRAWS))
def test_the_default_bounds_draw_exactly_what_they_drew_before(seed):
    drawn = _draw(seed, 12)
    # Without this the zip below would silently compare a prefix and pass on a short draw.
    assert len(drawn) == len(REFERENCE_DRAWS[seed]) == 12
    for camera, (model, fov, alpha) in zip(drawn, REFERENCE_DRAWS[seed]):
        assert camera.model == model
        assert camera.fov_deg == fov, "bit identity, not closeness"
        assert camera.alpha == alpha


@pytest.mark.parametrize("seed", sorted(REFERENCE_DRAWS))
def test_passing_the_defaults_explicitly_changes_nothing(seed):
    """`ranges=None` and `ranges=DEFAULT_AUG_RANGES` must be the same draw, down to the bit."""
    plain = _draw(seed, 12)
    spelled_out = _draw(seed, 12, ranges=DEFAULT_AUG_RANGES)
    as_text = _draw(seed, 12, ranges="pinhole 60 120 fisheye 120 195 ucm 120 195 alpha 0.3 0.9")
    assert plain == spelled_out == as_text


def test_the_defaults_are_the_numbers_the_harness_tests():
    assert DEFAULT_AUG_RANGES == {
        "pinhole": (60.0, 120.0),
        "fisheye": (120.0, 195.0),
        "ucm": (120.0, 195.0),
        "alpha": (0.3, 0.9),
    }


# 2. Given bounds are kept, and over many draws both edges are approached.


WIDE = {"pinhole": (45.0, 130.0), "fisheye": (110.0, 215.0), "ucm": (110.0, 215.0), "alpha": (0.25, 0.95)}


@pytest.mark.parametrize("ranges", [WIDE, "pinhole 45 130 fisheye 110 215 ucm 110 215 alpha 0.25 0.95"])
def test_the_draws_stay_inside_the_given_bounds_and_reach_both_edges(ranges):
    cameras = _draw(7, 4000, ranges=ranges)
    bounds = normalize_aug_ranges(ranges)
    for model in ("pinhole", "fisheye", "ucm"):
        fovs = np.array([c.fov_deg for c in cameras if c.model == model])
        low, high = bounds[model]
        assert len(fovs) > 100, f"too few {model} draws to judge"
        assert fovs.min() >= low and fovs.max() <= high
        span = high - low
        assert fovs.min() < low + 0.05 * span, "the lower edge is never approached"
        assert fovs.max() > high - 0.05 * span, "the upper edge is never approached"

    alphas = np.array([c.alpha for c in cameras if c.model == "ucm"])
    assert alphas.min() >= bounds["alpha"][0] and alphas.max() <= bounds["alpha"][1]
    # The UCM rejection biases alpha towards 0.5, so only ask that it spreads past the old bounds.
    assert alphas.min() < 0.3 and alphas.max() > 0.9


def test_a_partial_range_leaves_the_others_at_their_default():
    assert normalize_aug_ranges({"pinhole": (45.0, 130.0)}) == {
        **DEFAULT_AUG_RANGES,
        "pinhole": (45.0, 130.0),
    }
    assert normalize_aug_ranges("alpha 0.1 0.95")["fisheye"] == DEFAULT_AUG_RANGES["fisheye"]


@pytest.mark.parametrize(
    "bad",
    [
        {"wideangle": (10.0, 20.0)},
        {"pinhole": (120.0, 60.0)},
        {"pinhole": (60.0, 185.0)},
        {"fisheye": (0.0, 195.0)},
        {"alpha": (0.3, 1.5)},
        {"fisheye": (360.0, 360.0)},
        {"ucm": (120.0, 400.0)},
        {"ucm": (120.0,)},
        "pinhole 45",
        "pinhole 45 ninety",
        "pinhole 45 130 pinhole 50 140",
    ],
)
def test_nonsense_bounds_are_rejected(bad):
    with pytest.raises(ValueError):
        normalize_aug_ranges(bad)


# 3. A camera wider than the 195 degree source still renders, masked where the source ends.


def _source_frame(size=1000):
    """A coloured gradient, so an unfilled pixel is visibly zero rather than accidentally black."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    frame = np.stack([x / size, y / size, np.full_like(x, 0.5)], axis=-1)
    return (np.clip(frame, 0.0, 1.0) * 254.0 + 1.0).astype(np.uint8)


def test_a_camera_wider_than_the_source_renders_with_a_mask_that_is_not_everywhere(capsys):
    from training.camera_augmentation import FISH_FOV_DEG, AugCamera

    frame = _source_frame()
    size = 128
    images, mask, intr, _ = remap_views([frame], AugCamera("fisheye", 215.0, None), size, 2)
    assert images.shape == (1, 3, size, size)
    fraction = float(mask.mean())
    with capsys.disabled():
        print(f"\n215 degree fisheye on a {FISH_FOV_DEG} degree source: {fraction:.4f} valid pixels")
    assert 0.0 < fraction < 1.0, "a camera past the source must lose its outer ring"
    # The image circle alone is pi / 4 of the square, so that is the ceiling, and the source cuts
    # it down by (195 / 215) squared.
    assert fraction == pytest.approx(math.pi / 4.0 * (FISH_FOV_DEG / 215.0) ** 2, abs=0.02)

    centre = size // 2
    middle = mask[:, :, centre - 8 : centre + 8, centre - 8 : centre + 8]
    assert float(middle.min()) == 1.0, "the middle of the image must be fully valid"
    assert float(mask[0, 0, 0, 0]) == 0.0, "the corner is outside the image circle"
    assert float(images[0, :, centre, centre].max()) > 0.0


# 4. A very narrow pinhole camera is a plain crop and is valid everywhere.


def test_a_narrow_pinhole_camera_is_valid_everywhere(capsys):
    from training.camera_augmentation import AugCamera

    images, mask, _, _ = remap_views([_source_frame()], AugCamera("pinhole", 45.0, None), 128, 2)
    fraction = float(mask.mean())
    with capsys.disabled():
        print(f"45 degree pinhole: {fraction:.4f} valid pixels")
    assert fraction == 1.0
    assert float(images.min()) > 0.0


# 5. A wider alpha range still only yields UCM cameras the model can actually image.


@pytest.mark.parametrize(
    "ranges",
    [
        {"ucm": (110.0, 215.0), "alpha": (0.05, 0.99)},
        {"ucm": (120.0, 195.0), "alpha": (0.01, 0.99)},
    ],
)
def test_the_wider_alpha_range_still_only_draws_cameras_that_exist(ranges):
    cameras = _draw(3, 400, mix={"ucm": 1.0}, ranges=ranges)
    assert all(c.model == "ucm" for c in cameras)
    for camera in cameras:
        half = math.radians(camera.fov_deg) / 2.0
        assert half < ucm_theta_max(camera.alpha), "the rejection loop let an impossible camera through"
        # Both of these raise for a camera outside the model, so reaching the end is the assertion.
        assert focal_for_fov("ucm", camera.fov_deg, 64, camera.alpha) > 0.0
        _, valid, _, _ = camera_rays("ucm", camera.fov_deg, 32, camera.alpha)
        assert bool(valid[16, 16])


def test_an_alpha_range_that_can_never_reach_the_field_of_view_fails_loudly():
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError):
        sample_camera(rng, {"ucm": 1.0}, {"ucm": (200.0, 215.0), "alpha": (0.9, 0.95)})


# 6. The training script translates the environment variable into one -s argument, and adds
#    nothing at all when it is unset.


def _run_training_script(tmp_path, **env_extra):
    """Run `slurm/train_tartanair.sh` for real and return the argv `train.py` would have seen.

    The cluster parts are stubbed out: a fake `slurm/common.sh` supplies the paths and makes
    `in_container` run its argument locally, a fake `torchrun` on PATH writes its argv to a file,
    and a fake `sleep` ends the checkpoint pruner loop at once instead of leaving a background
    process holding the pipes.
    """
    stub_repo = tmp_path / "repo"
    (stub_repo / "slurm").mkdir(parents=True)
    (stub_repo / "slurm" / "common.sh").write_text(
        f'export PROJECT_DIR="{tmp_path}/project"\n'
        'export DATA_DIR="$PROJECT_DIR/data"\n'
        'export PRETRAINED_DIR="$PROJECT_DIR/pretrained"\n'
        'export RUNS_DIR="$PROJECT_DIR/runs"\n'
        'export IMAGE="$PROJECT_DIR/image.sqsh"\n'
        'in_container() { "$@"; }\n'
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_file = tmp_path / "argv.txt"
    (bin_dir / "torchrun").write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGV_OUT"\n')
    (bin_dir / "sleep").write_text("#!/bin/bash\nexit 1\n")
    for name in ("torchrun", "sleep"):
        os.chmod(bin_dir / name, 0o755)

    env = dict(os.environ)
    env.update(
        REPO_DIR=str(stub_repo),
        ARGV_OUT=str(argv_file),
        PATH=f"{bin_dir}{os.pathsep}{env['PATH']}",
        RUN_NAME="aug-range-test",
        WANDB_PROJECT="",
        # The script runs under `set -u` and reads $USER for the default paths; a bare container
        # has no USER, so give it one rather than failing on an unrelated line.
        USER=env.get("USER", "tester"),
    )
    env.update({k: str(v) for k, v in env_extra.items()})
    log = tmp_path / "log.txt"
    with open(log, "w", encoding="utf-8") as handle:
        subprocess.run(
            ["bash", SCRIPT], env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=120, check=True
        )
    assert argv_file.exists(), f"the script never reached train.py:\n{log.read_text()}"
    return argv_file.read_text().split("\n")[:-1], log.read_text(encoding="utf-8")


def _setting(argv, key):
    """The value the script passed for `-s <key>`, or None."""
    for i, token in enumerate(argv):
        if token == "-s" and argv[i + 1] == key:
            return argv[i + 2]
    return None


def test_without_the_variable_the_command_line_is_untouched(tmp_path):
    argv, _ = _run_training_script(tmp_path, CAMERA_AUG="1")
    assert "dataset.camera_aug_ranges" not in argv
    assert _setting(argv, "dataset.camera_augmentation") == "true"


def test_the_variable_arrives_as_one_argument_with_its_spaces_intact(tmp_path):
    wide = "pinhole 45 130 fisheye 110 215 ucm 110 215 alpha 0.25 0.95"
    argv, _ = _run_training_script(tmp_path, CAMERA_AUG="1", CAMERA_AUG_RANGES=wide)
    assert _setting(argv, "dataset.camera_aug_ranges") == wide
    # And what arrives is something the dataset can actually read.
    assert normalize_aug_ranges(_setting(argv, "dataset.camera_aug_ranges")) == {
        "pinhole": (45.0, 130.0),
        "fisheye": (110.0, 215.0),
        "ucm": (110.0, 215.0),
        "alpha": (0.25, 0.95),
    }


def test_ranges_without_the_augmentation_warn_instead_of_passing_silently(tmp_path):
    argv, log = _run_training_script(tmp_path, CAMERA_AUG_RANGES="pinhole 45 130")
    assert _setting(argv, "dataset.camera_aug_ranges") == "pinhole 45 130"
    assert "CAMERA_AUG_RANGES without CAMERA_AUG" in log


def _build_from_config(root, ranges=None, extra=()):
    """Go the way a job goes: `-s` pairs into `load_config`, then `build_dataset`."""
    from train import load_config
    from training.datasets import build_dataset

    overrides = [
        ("dataset.train_path", str(root)),
        ("dataset.camera_name", "lcam_fish"),
        ("dataset.camera_augmentation", "true"),
        ("training.num_views", "2"),
        ("training.num_input_views", "1"),
        ("model.image_tokenizer.image_size", "32"),
        *extra,
    ]
    if ranges is not None:
        overrides.append(("dataset.camera_aug_ranges", ranges))
    config = load_config(os.path.join(REPO, "config", "erayzer_train_tartanair.yaml"), overrides)
    return build_dataset(config, split="train")


def test_the_bounds_survive_the_whole_way_from_a_minus_s_pair_to_the_dataset(tiny_root):
    wide = "pinhole 45 130 fisheye 110 215 ucm 110 215 alpha 0.25 0.95"
    dataset = _build_from_config(tiny_root, wide)
    assert dataset.camera_aug_ranges == {
        "pinhole": (45.0, 130.0),
        "fisheye": (110.0, 215.0),
        "ucm": (110.0, 215.0),
        "alpha": (0.25, 0.95),
    }
    assert _build_from_config(tiny_root).camera_aug_ranges == DEFAULT_AUG_RANGES


@pytest.mark.parametrize("bad", ["pinhole 120 60", "pinhole 45 130 fishey 110 215", "pinhole 45"])
def test_a_misspelled_bound_fails_when_the_dataset_is_built_not_mid_training(tiny_root, bad):
    with pytest.raises(ValueError):
        _build_from_config(tiny_root, bad)


# And the whole way through: a dataset given bounds really draws inside them.


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory):
    from PIL import Image

    root = tmp_path_factory.mktemp("tartanair")
    traj = root / "Scene" / "Data_hard" / "P000"
    (traj / "image_lcam_fish").mkdir(parents=True)
    frame = _source_frame()
    for i in range(3):
        Image.fromarray(np.roll(frame, 17 * i, axis=0)).save(
            traj / "image_lcam_fish" / f"{i:06d}_lcam_fish_image.png"
        )
    poses = np.zeros((3, 7), dtype=np.float64)
    poses[:, 0] = np.arange(3)
    poses[:, 6] = 1.0
    np.savetxt(traj / "pose_lcam_fish.txt", poses)
    return str(root)


def _dataset(root, **kwargs):
    from training.tartanair_dataset import TartanAirDataset

    return TartanAirDataset(
        root,
        image_size=32,
        patch_size=16,
        num_views=2,
        num_input_views=1,
        view_selector={"type": "uniform"},
        camera_name="lcam_fish",
        camera_augmentation=True,
        camera_aug_supersample=1,
        **kwargs,
    )


def test_a_dataset_given_bounds_draws_inside_them(tiny_root):
    import random

    narrow = "pinhole 50 55 fisheye 200 210 ucm 200 210 alpha 0.4 0.6"
    dataset = _dataset(tiny_root, camera_aug_ranges=narrow)
    assert dataset.camera_aug_ranges == normalize_aug_ranges(narrow)

    seen = set()
    for seed in range(12):
        random.seed(seed)
        batch = dataset[0]
        fov = float(batch["aug_fov_true"])
        model = int(batch["aug_model"])
        seen.add(model)
        assert (50.0 <= fov <= 55.0) if model == 0 else (200.0 <= fov <= 210.0)
    assert len(seen) > 1, "only one model was ever drawn, the check is weaker than it looks"


def test_a_dataset_without_bounds_keeps_the_old_ones(tiny_root):
    import random

    dataset = _dataset(tiny_root)
    assert dataset.camera_aug_ranges == DEFAULT_AUG_RANGES
    for seed in range(8):
        random.seed(seed)
        fov = float(dataset[0]["aug_fov_true"])
        assert 60.0 <= fov <= 195.0
