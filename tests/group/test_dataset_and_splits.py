from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch
from easydict import EasyDict as edict

from training.camera_dataset import CameraTartanAirDataset, remap_equidistant
from training.cameras import Camera, pixel_rays
from training.datasets import build_dataset
from training.splits import dl3dv_split, environment_of, load_split_file

KW = dict(image_size=64, patch_size=16, num_views=4, num_input_views=2, view_selector={"type": "two_frame", "min_frame_dist": 3, "max_frame_dist": 6})


# --- splits ---------------------------------------------------------------------------------------


def test_environment_of() -> None:
    assert environment_of("/data/tartanair/RetroOffice/Data_hard/image_lcam_fish.zip") == "RetroOffice"
    assert environment_of("Office/Data_easy/P000/image_lcam_fish/000.png") == "Office"


def test_group_split_file_is_consistent() -> None:
    split = load_split_file()
    assert split["name"] == "group_v1"
    assert not set(split["tartanair"]["val"]) & set(split["tartanair"]["test"])


def test_dl3dv_split_matches_prepare_script() -> None:
    ids = [f"scene{i:03d}" for i in range(30)]
    random.shuffle(ids)
    split = dl3dv_split(ids, {"dl3dv": {"val": 5, "test": 4, "seed": 0}})
    # the rule of scripts/prepare_dl3dv_train.py
    holdout = set(random.Random(0).sample(sorted(ids), 5))
    rest = sorted(s for s in ids if s not in holdout)
    test = set(random.Random(1).sample(rest, 4))
    assert set(split["val"]) == holdout and set(split["test"]) == test
    assert len(split["train"]) == 21 and not set(split["train"]) & (holdout | test)


@pytest.mark.parametrize("split,envs", [("train", {"RetroOffice", "Kitchen"}), ("val", {"HongKong"}), ("test", {"AmericanDiner"})])
def test_loader_keeps_only_its_split(tartanair_root, split_file, split, envs) -> None:
    ds = CameraTartanAirDataset(str(tartanair_root), split=split, split_file=split_file, camera_name="lcam_fish", **KW)
    assert {environment_of(r.archive_path) for r in ds.trajectories} == envs  # RetroOffice is not Office


# --- resampling -----------------------------------------------------------------------------------


def _theta_image(size: int, fov_deg: float) -> np.ndarray:
    """An equidistant source whose red channel is theta / (pi / 2)."""
    c = (np.arange(size) + 0.5 - size / 2) / (size / math.radians(fov_deg))
    yy, xx = np.meshgrid(c, c, indexing="ij")
    theta = np.hypot(xx, yy)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[..., 0] = np.clip(theta / (math.pi / 2) * 255, 0, 255).round()
    image[..., 1] = 128
    return image


@pytest.mark.parametrize("camera", [Camera("pinhole", 100), Camera("ucm", 160, alpha=0.62), Camera("kb", 150, k=(0.05, -0.01)), Camera("eucm", 170, alpha=0.6, beta=1.4)], ids=lambda c: c.camera_id)
def test_remap_puts_every_ray_where_the_camera_says(camera: Camera) -> None:
    source = _theta_image(1000, 195.0)
    images, mask = remap_equidistant([source], camera, 64, supersample=2)
    rays, valid = pixel_rays(camera, 64)
    theta = torch.atan2(rays[..., :2].norm(dim=-1), rays[..., 2])
    inside = (mask[0, 0] > 0) & (theta < math.radians(85))  # red saturates at 90 degrees
    measured = images[0, 0][inside] * (math.pi / 2)
    assert float((measured - theta[inside]).abs().mean()) < math.radians(0.8)
    assert torch.allclose(images[0, 1][inside], torch.full_like(measured, 128 / 255), atol=0.01)


def test_identity_remap_reproduces_the_source() -> None:
    source = _theta_image(256, 195.0)
    images, mask = remap_equidistant([source], Camera("fisheye", 195), 256, supersample=1)
    inner = mask[0, 0] > 0
    ref = torch.from_numpy(source).permute(2, 0, 1).float() / 255
    assert float((images[0][:, inner] - ref[:, inner]).abs().max()) < 1.5 / 255


# --- the loader -------------------------------------------------------------------------------------

CAMERAS = {"mode": "product", "list": [{"model": "pinhole", "fov_deg": 90}, {"model": "ucm", "fov_deg": 160, "alpha": 0.62}, {"model": "kb", "fov_deg": 150, "k": [0.05, 0, 0, 0]}]}


def test_test_split_is_deterministic_and_complete(tartanair_root, split_file) -> None:
    ds = CameraTartanAirDataset(str(tartanair_root), split="test", split_file=split_file, camera_name="lcam_fish", cameras=CAMERAS, windows_per_trajectory=2, **KW)
    assert len(ds) == 2 * 2 * 3  # trajectories x windows x cameras
    a, b = ds[5], ds[5]
    assert torch.equal(a["image"], b["image"]) and a["sample_id"] == b["sample_id"]
    ids = [ds[i]["sample_id"] for i in range(len(ds))]
    assert len(set(ids)) == len(ids)
    assert a["image"].shape == (4, 3, 64, 64) and a["data_mask"].shape == (4, 1, 64, 64)
    assert a["fxfycxcy"].shape == (4, 4) and a["camera_params"].shape == (4,)
    assert a["environment"] == "AmericanDiner"
    # the same window seen through each camera uses the same frames
    assert ds[0]["frames"] == ds[1]["frames"] == ds[2]["frames"]
    assert {ds[i]["camera_id"] for i in range(3)} == {"pinhole_fov90", "ucm_fov160_a0.62", "kb_fov150_k0.05_0_0_0"}


def test_native_cameras(tartanair_root, split_file) -> None:
    fish = CameraTartanAirDataset(str(tartanair_root), split="val", split_file=split_file, camera_name="lcam_fish", cameras="native", **KW)[0]
    assert fish["camera_id"] == "fisheye_fov195"
    assert float(fish["fxfycxcy"][0, 0]) == pytest.approx(1 / math.radians(195))
    assert 0.6 < float(fish["data_mask"].mean()) < 0.85  # the image circle
    front = CameraTartanAirDataset(str(tartanair_root), split="val", split_file=split_file, camera_name="lcam_front", cameras="native", **KW)[0]
    assert front["camera_id"] == "pinhole_fov90" and float(front["data_mask"].mean()) == 1.0
    with pytest.raises(ValueError):
        CameraTartanAirDataset(str(tartanair_root), split="val", split_file=split_file, camera_name="lcam_front", cameras=CAMERAS, **KW)


def test_training_through_build_dataset(tartanair_root, split_file) -> None:
    config = edict(
        {
            "dataset": {"name": "tartanair_cameras", "data_path": str(tartanair_root), "camera_name": "lcam_fish", "split_file": split_file, "cameras": {"mode": "random"}},
            "model": {"image_tokenizer": {"image_size": 64, "patch_size": 16}},
            "training": {"num_views": 4, "num_input_views": 2, "view_selector": KW["view_selector"]},
        }
    )
    train = build_dataset(config, split="train")
    random.seed(0)
    models = {int(train[i]["camera_model"]) for i in range(len(train))}
    assert len(models) >= 2
    assert {environment_of(r.archive_path) for r in train.trajectories} == {"RetroOffice", "Kitchen"}
    evaluation = build_dataset(config, split="eval")
    assert evaluation.split == "val"


# --- alex-developer integration -------------------------------------------------------------------


def test_samples_carry_the_aug_fields_train_py_scores(tartanair_root, split_file) -> None:
    cameras = {"mode": "product", "list": [{"model": "pinhole", "fov_deg": 90}, {"model": "ucm", "fov_deg": 160, "alpha": 0.62}, {"model": "fisheye", "fov_deg": 195}]}
    ds = CameraTartanAirDataset(str(tartanair_root), split="test", split_file=split_file, camera_name="lcam_fish", cameras=cameras, windows_per_trajectory=1, **KW)
    seen = {}
    for i in range(len(ds)):
        s = ds[i]
        seen[int(s["aug_model"])] = (float(s["aug_fov_true"]), float(s["aug_alpha_true"]))
        assert int(s["aug_model"]) == int(s["camera_model"])
        assert float(s["aug_fov_true"]) == pytest.approx(float(s["camera_fov_deg"]))
    assert seen[0] == (pytest.approx(90.0), 0.0)
    assert seen[2] == (pytest.approx(160.0), pytest.approx(0.62))
    assert 0.5 < seen[1][1] < 0.75  # UCM fit of the 195 degree equidistant fisheye, about 0.62


def test_train_split_still_refuses_held_out_environments(tartanair_root, tmp_path) -> None:
    # A split file that does not hold HongKong back: the guard of tartanair_dataset.py must still fire.
    leaky = tmp_path / "leaky.yaml"
    leaky.write_text("name: leaky\ntartanair:\n  val: [Kitchen]\n  test: [AmericanDiner]\ndl3dv: {val: 3, test: 2, seed: 0}\n")
    with pytest.raises(ValueError, match="held out"):
        CameraTartanAirDataset(str(tartanair_root), split="train", split_file=str(leaky), camera_name="lcam_fish", cameras={"mode": "random"}, **KW)


def test_train_split_is_not_deterministic(tartanair_root, split_file) -> None:
    ds = CameraTartanAirDataset(str(tartanair_root), split="train", split_file=split_file, camera_name="lcam_fish", cameras={"mode": "random"}, **KW)
    assert ds.is_eval is False


def test_lines_reach_the_batch_and_unknown_cameras_fail(tartanair_root, split_file) -> None:
    pytest.importorskip("cv2")
    cameras = {"mode": "product", "list": [{"model": "ucm", "fov_deg": 160, "alpha": 0.62}, {"model": "kb", "fov_deg": 150, "k": [0.05, -0.01, 0, 0]}]}
    ds = CameraTartanAirDataset(str(tartanair_root), split="test", split_file=split_file, camera_name="lcam_fish", cameras=cameras, windows_per_trajectory=1, detect_lines=True, **KW)
    ucm = next(i for i in range(len(ds)) if ds._eval_location(i)[2] == 0)
    s = ds[ucm]
    assert s["line_pixels"].shape[:2] == (KW["num_views"], ds.line_max_count)
    assert s["line_count"].shape == (KW["num_views"],)
    kb = next(i for i in range(len(ds)) if ds._eval_location(i)[2] == 1)
    with pytest.raises(ValueError, match="detect_lines"):
        ds[kb]
