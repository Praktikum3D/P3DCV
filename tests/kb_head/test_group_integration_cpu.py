"""[P3DCV-GROUP] This branch on the group loader, split and metrics (docs/group_benchmark.md), CPU.

* the angle curriculum and the validation levels on top of tartanair_cameras,
* the model reads the group loader's data_mask,
* a KB head result is scored by the shared metrics (the path of validation and ERayZerPredictor).
"""

from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path

import pytest
import torch
from easydict import EasyDict as edict

from kb_helpers import setup_imports

setup_imports()  # repository on sys.path, stubs for xformers & co.

# the fake TartanAir archives of tests/group (by path: every test folder has a conftest module)
_spec = importlib.util.spec_from_file_location("group_conftest", Path(__file__).resolve().parents[1] / "group" / "conftest.py")
_group = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_group)
make_archive = _group.make_archive

from evaluation.adapters import prediction_from_result  # noqa: E402
from evaluation.group_test import score_batch  # noqa: E402
from training.cameras import Camera, camera_fields, fit_kb  # noqa: E402
from training.curriculum_camera_dataset import CurriculumCameraTartanAirDataset  # noqa: E402
from training.datasets import build_dataset, build_validation_datasets  # noqa: E402

ANGLE = {"type": "angle", "min_frame_dist": 3, "max_frame_dist": 8, "max_angle_deg": 30}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("tartanair")
    for env in ("HongKong", "AmericanDiner", "RetroOffice", "Kitchen"):
        make_archive(root, env, "lcam_fish")
        make_archive(root, env, "lcam_front")
    split = tmp_path_factory.mktemp("splits") / "split.yaml"
    split.write_text("name: fake\ntartanair:\n  val: [HongKong]\n  test: [AmericanDiner]\ndl3dv: {val: 3, test: 2, seed: 0}\n")
    return root, str(split)


def _config(root, split, cameras, **training):
    source = {"name": "tartanair_cameras", "data_path": str(root), "camera_name": "lcam_fish", "split_file": split,
              "cameras": cameras, "windows_per_trajectory": 2, "weight": 1.0}
    return edict({
        "dataset": {"name": "mixed", "mix": {"tartanair_fish": source}},
        "model": {"image_tokenizer": {"image_size": 32, "patch_size": 16}},
        "training": {"num_views": 4, "num_input_views": 2, "view_selector": dict(ANGLE), "curriculum": None, **training},
        "validation": {"levels": [{"name": "easy", **ANGLE},
                                  {"name": "fish195", **ANGLE, "cameras": {"mode": "list", "list": [{"model": "fisheye", "fov_deg": 195}]}}]},
    })


def test_angle_curriculum_on_group_loader(data) -> None:
    root, split = data
    stages = {"stages": [{"from_step": 0, **ANGLE, "mix_weights": {"tartanair_fish": 1.0}}]}
    config = _config(root, split, {"mode": "random"}, curriculum=stages)
    train = build_dataset(config, split="train")
    sub = train.datasets["tartanair_fish"]
    assert isinstance(sub, CurriculumCameraTartanAirDataset) and sub.curriculum
    random.seed(0)
    sample = train[0]
    assert sample["image"].shape == (4, 3, 32, 32) and sample["source"] == "tartanair_fish"
    assert sample["environment"] in ("RetroOffice", "Kitchen")


def test_validation_levels_are_fixed_and_take_cameras(data) -> None:
    root, split = data
    config = _config(root, split, {"mode": "random", "models": {"ucm": {"fov_deg": [120, 180], "alpha": [0.3, 0.9]}}})
    val = build_validation_datasets(config)
    assert set(val) == {"easy/tartanair_fish", "fish195/tartanair_fish"}
    easy = val["easy/tartanair_fish"]
    assert len(easy) == 4  # 2 trajectories x 2 windows of the val environment
    a, b = easy[1], easy[1]
    assert a["frames"] == b["frames"] and a["camera_id"] == b["camera_id"]
    assert all(easy[i]["environment"] == "HongKong" for i in range(len(easy)))
    assert easy[0]["camera_id"].startswith("ucm")
    fish = val["fish195/tartanair_fish"][0]
    assert fish["camera_id"].startswith("fisheye") and abs(float(fish["camera_fov_deg"]) - 195) < 1e-6


def test_model_reads_data_mask() -> None:
    from erayzer_core.model.erayzer import ERayZer

    images = torch.rand(1, 3, 3, 8, 8)
    mask = torch.ones(1, 2, 1, 8, 8)
    mask[..., 0, 0] = 0
    dummy = edict(black_border_mask=False)
    out = ERayZer._pixel_valid_mask(dummy, {"data_mask": mask}, images, 3)
    assert out.dtype == torch.bool and out.shape == (1, 3, 1, 8, 8)
    assert not bool(out[0, 2, 0, 0, 0]) and bool(out[0, 2, 0, 1, 1])  # padded view repeats the last
    assert ERayZer._pixel_valid_mask(dummy, {"data_mask": torch.ones(1, 3, 1, 8, 8)}, images, 3) is None


def test_exact_kb_result_scores_perfectly() -> None:
    v, size = 4, 32
    gt = Camera("kb", 170.0, k=(0.02, -0.004, 0.0, 0.0))
    c2w = torch.eye(4).repeat(v, 1, 1)
    c2w[:, 0, 3] = torch.arange(v, dtype=torch.float32)  # a camera moving along x
    batch = {"image": torch.rand(1, v, 3, size, size), "c2w": c2w[None],
             **{k: x[None] for k, x in camera_fields(gt, v).items()}}
    k = torch.tensor(fit_kb(gt), dtype=torch.float32)
    target_idx = torch.tensor([[1, 2]])
    result = edict(
        fxfycxcy=batch["fxfycxcy"].reshape(v, 4), radial_coeffs=k.expand(v, 4), c2w=batch["c2w"].reshape(v, 4, 4),
        render=batch["image"][:, 1:3], target_idx=target_idx, theta_e=torch.tensor([math.radians(85.0)]),
    )
    pred = prediction_from_result(result, batch, "pinhole")
    assert pred["camera_model"] == "kb"
    row = score_batch(batch, pred, ray_grid=32, with_lpips=False)[0]
    assert row["gt_model"] == "kb" and row["pred_model"] == "kb"
    assert row["fov_err_deg"] < 0.05 and row["ray_err_deg"] < 0.05
    assert row["psnr"] > 60 and row["RPA@5"] == 1.0
