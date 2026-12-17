"""[P3DCV-SCANNETPP] ScanNet++ DSLR loader on a tiny fake scene tree (CPU only, no real data).

The fake tree has the layout of the mounted zips: <root>/data/<scene>/dslr/{nerfstudio/transforms.json,
resized_images/*.JPG} and <splits>/splits/nvs_sem_{train,val}.txt.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.cameras import MODEL_CODES, camera_from_fields, rho_of_theta  # noqa: E402
from training.scannetpp_dataset import (  # noqa: E402
    GL_TO_CV,
    ScanNetppDSLRDataset,
    crop_intrinsics,
    load_scene_meta,
    scene_camera,
    scenes_of_split,
    square_crop_box,
)

W, H = 120, 80
FX, FY, CX, CY = 40.0, 40.2, 60.0, 40.0
K = (0.05, 0.006, -0.0001, -0.0002)
FRAMES = 40
TRAIN = [f"tr{i:02d}" for i in range(6)]
TEST = ["te00", "te01"]


def _pose(i: int) -> np.ndarray:
    """OpenGL camera-to-world: walking along x, rotating slowly about the up axis."""
    a = 0.05 * i
    c2w = np.eye(4)
    c2w[:3, :3] = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    c2w[:3, 3] = [0.1 * i, 0.0, 0.0]
    return c2w


def _write_scene(root: Path, scene: str, bad: tuple = ()) -> None:
    dslr = root / "data" / scene / "dslr"
    (dslr / "nerfstudio").mkdir(parents=True)
    (dslr / "resized_images").mkdir()
    frames = []
    rng = np.random.default_rng(abs(hash(scene)) % 2**32)
    # written out of order: the loader sorts by file name
    for i in reversed(range(FRAMES)):
        name = f"DSC{i:05d}.JPG"
        Image.fromarray(rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)).save(dslr / "resized_images" / name)
        frames.append({"file_path": name, "transform_matrix": _pose(i).tolist(), "is_bad": i in bad})
    meta = {"fl_x": FX, "fl_y": FY, "cx": CX, "cy": CY, "w": W, "h": H, "camera_model": "OPENCV_FISHEYE",
            "k1": K[0], "k2": K[1], "k3": K[2], "k4": K[3], "frames": frames}
    (dslr / "nerfstudio" / "transforms.json").write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("scannetpp")
    for scene in TRAIN + TEST:
        _write_scene(root / "dslr", scene, bad=(3,) if scene == "tr00" else ())
    splits = root / "splits" / "splits"
    splits.mkdir(parents=True)
    (splits / "nvs_sem_train.txt").write_text("\n".join(TRAIN + ["missing_scene"]) + "\n")
    (splits / "nvs_sem_val.txt").write_text("\n".join(TEST) + "\n")
    return root / "dslr", root / "splits"


def _dataset(tree, split, **kw):
    data, splits = tree
    kw.setdefault("image_size", 32)
    kw.setdefault("num_views", 10)
    kw.setdefault("val_scenes", 2)
    return ScanNetppDSLRDataset(str(data), splits_path=str(splits), split=split, **kw)


def test_splits_are_disjoint_and_deterministic(tree):
    _, splits = tree
    train = scenes_of_split(str(splits), "train", val_scenes=2, seed=0)
    val = scenes_of_split(str(splits), "val", val_scenes=2, seed=0)
    test = scenes_of_split(str(splits), "test")
    assert len(val) == 2 and set(val) <= set(TRAIN + ["missing_scene"])
    assert not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
    assert val == scenes_of_split(str(splits), "val", val_scenes=2, seed=0)
    assert test == TEST


def test_missing_scenes_are_skipped(tree):
    for split in ("train", "val", "test"):
        assert "missing_scene" not in _dataset(tree, split).scenes


def test_meta_sorts_drops_bad_and_converts_to_opencv(tree):
    data, _ = tree
    meta = load_scene_meta(str(data / "data" / "tr00"))
    assert meta["names"] == sorted(meta["names"]) and len(meta["names"]) == FRAMES - 1
    assert "DSC00003.JPG" not in meta["names"]
    i = meta["names"].index("DSC00005.JPG")
    np.testing.assert_allclose(meta["c2w"][i], _pose(5) @ GL_TO_CV)
    # OpenCV: the camera looks along +z of its frame, i.e. along -z of the OpenGL frame
    np.testing.assert_allclose(meta["c2w"][i][:3, 2], -_pose(5)[:3, 2])


def test_crop_and_intrinsics():
    assert square_crop_box(1752, 1168, 876.0, 584.0) == (292, 0, 1168)
    assert square_crop_box(100, 80, 5.0, 40.0) == (0, 0, 80)  # clamped to the image
    meta = {"w": W, "h": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY, "k": K}
    f4, (x0, y0, side) = crop_intrinsics(meta)
    assert (x0, y0, side) == (20, 0, 80)
    torch.testing.assert_close(f4, torch.tensor([FX / 80, FY / 80, 0.5, 0.5]))
    cam = scene_camera(meta)
    assert cam.model == "kb" and cam.k == K
    # the field of view is the one the crop's half width spans with the mean focal length
    half = math.radians(cam.fov_deg) / 2
    rho = float(rho_of_theta(torch.tensor(half, dtype=torch.float64), cam))
    assert rho == pytest.approx(0.5 / ((FX + FY) / 2 / 80), rel=1e-6)


def test_sample_fields(tree):
    ds = _dataset(tree, "train", data_repeat=3)
    assert len(ds) == len(ds.scenes) * 3
    s = ds[0]
    v, S = 10, 32
    assert s["image"].shape == (v, 3, S, S) and 0.0 <= float(s["image"].min()) and float(s["image"].max()) <= 1.0
    assert s["c2w"].shape == (v, 4, 4) and s["index"].shape == (v, 2)
    assert s["data_mask"].shape == (v, 1, S, S) and bool((s["data_mask"] == 1).all())
    assert s["fxfycxcy"].shape == (v, 4)
    torch.testing.assert_close(s["fxfycxcy"][0], torch.tensor([FX / 80, FY / 80, 0.5, 0.5]))
    assert int(s["camera_model"]) == MODEL_CODES["kb"] and int(s["camera_family"]) == 1
    torch.testing.assert_close(s["gt_radial_coeffs"][0], torch.tensor(K, dtype=torch.float32))
    torch.testing.assert_close(s["camera_params"], torch.tensor(K, dtype=torch.float32))
    cam = camera_from_fields(int(s["camera_model"]), float(s["camera_fov_deg"]), s["camera_params"].tolist())
    assert cam.model == "kb" and cam.fov_deg == pytest.approx(float(s["camera_fov_deg"]))
    frames = [int(x) for x in s["frames"].split(",")]
    assert frames == sorted(frames) and len(set(frames)) == v
    assert ds.min_frame_dist <= frames[-1] - frames[0] <= ds.max_frame_dist
    assert s["source"] == "scannetpp" and s["sample_id"].startswith("scannetpp/")


def test_eval_is_deterministic(tree):
    ds = _dataset(tree, "test", windows_per_trajectory=2, eval_frame_dist=30)
    assert len(ds) == len(TEST) * 2
    a, b = ds[1], ds[1]
    assert a["sample_id"] == b["sample_id"] and a["frames"] == b["frames"]
    torch.testing.assert_close(a["image"], b["image"])
    frames = [int(x) for x in a["frames"].split(",")]
    assert frames[-1] - frames[0] == 30
    assert ds[0]["frames"] != ds[1]["frames"]  # two different windows


def test_mixes_with_the_group_loader_fields(tree):
    """The keys must equal those of CameraTartanAirDataset samples (MixedDataset checks them)."""
    keys = {"image", "c2w", "index", "data_mask", "fxfycxcy", "camera_model", "camera_params", "camera_fov_deg",
            "gt_radial_coeffs", "camera_family", "sample_id", "source", "environment", "trajectory",
            "camera_id", "frames"}
    assert set(_dataset(tree, "val")[0]) == keys
