from __future__ import annotations

import json
import math
import os

import pytest
import torch

from erayzer_core.utils.metrics import camera_metrics, image_metrics, pose_metrics
from evaluation import build_test_datasets, compare_runs, filter_rows, group_summary, load_results, run_test
from evaluation.adapters import GroundTruthPredictor
from evaluation.results import main as results_main
from training.cameras import Camera

# --- metrics ---------------------------------------------------------------------------------------


def test_image_metrics_respect_the_mask() -> None:
    target = torch.rand(2, 3, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    mask[..., 8:24, 8:24] = 1
    pred = target.clone()
    pred[..., :4, :] = 0  # wrong only outside the mask
    out = image_metrics(pred, target, mask, with_lpips=False)
    assert torch.all(out["psnr"] == 100.0)  # mse clamped at 1e-10
    assert torch.all(out["ssim"] > 0.99)
    assert torch.all(out["psnr_full"] < 30)
    assert out["mask_fraction"][0] == pytest.approx(0.25)


def test_camera_metrics() -> None:
    gt = Camera("ucm", 160, alpha=0.62)
    same = camera_metrics(gt, gt, grid=64)
    assert same["ray_err_deg"] == pytest.approx(0, abs=1e-3) and same["fov_err_deg"] == 0 and same["pred_coverage"] == 1
    wrong = camera_metrics(gt, Camera("pinhole", 120), grid=64)
    assert wrong["fov_err_deg"] == pytest.approx(40) and wrong["ray_err_deg"] > 5
    # equal focal length, different lens: the ray error sees it although the focal error does not
    fish = Camera("fisheye", 160)
    other = Camera.from_focal("kb", fish.focal_norm, k=(0.1, 0, 0, 0))
    m = camera_metrics(fish, other, grid=64)
    assert m["focal_rel_err"] == pytest.approx(0, abs=1e-9) and m["ray_err_deg"] > 1


def test_pose_metrics() -> None:
    c2w = torch.eye(4).repeat(5, 1, 1)
    c2w[:, 0, 3] = torch.arange(5.0)
    perfect = pose_metrics(c2w, c2w)
    assert perfect["RPA@5"] == 1 and perfect["AUC@30"] == 1 and perfect["rot_err_deg"] < 1e-3
    rot = torch.eye(4).repeat(5, 1, 1)
    angle = math.radians(20)
    rot[2, :3, :3] = torch.tensor([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    bad = pose_metrics(c2w, c2w @ rot)
    assert bad["RPA@5"] < 1 and bad["rot_err_deg"] > 1


# --- the test runner -------------------------------------------------------------------------------


@pytest.fixture
def protocol(tartanair_root, split_file):
    return {
        "split_file": split_file,
        "split": "test",
        "seed": 0,
        "image_size": 64,
        "num_views": 4,
        "num_input_views": 2,
        "windows_per_trajectory": 2,
        "frame_dist": 6,
        "sources": {
            "tartanair": {
                "type": "tartanair",
                "data_path": str(tartanair_root),
                "camera_name": "lcam_fish",
                "cameras": {"mode": "product", "list": [{"model": "pinhole", "fov_deg": 90}, {"model": "ucm", "fov_deg": 160, "alpha": 0.62}]},
            },
            "tartanair_front": {"type": "tartanair", "data_path": str(tartanair_root), "camera_name": "lcam_front", "cameras": "native"},
            "dl3dv": {"type": "dl3dv", "test_manifest": ""},
        },
    }


class PinholeGuess:
    """A model that always predicts a 90 degree pinhole and the true poses."""

    def __call__(self, batch):
        b, v = batch["image"].shape[:2]
        f = torch.tensor([0.5, 0.5, 0.5, 0.5]).expand(b, v, 4)
        idx = torch.arange(2, v)
        return {"render": batch["image"][:, idx] * 0.9, "target_idx": idx, "c2w": batch["c2w"], "camera_model": "pinhole", "fxfycxcy": f}


def test_ground_truth_scores_perfectly_and_the_report_filters(protocol, tmp_path, capsys) -> None:
    from easydict import EasyDict as edict

    datasets = build_test_datasets(edict(protocol))
    assert set(datasets) == {"tartanair", "tartanair_front"}  # dl3dv skipped without a manifest
    out = tmp_path / "gt"
    rows = run_test(GroundTruthPredictor(2), datasets, str(out), run_name="gt", device="cpu", num_workers=0, save_images=2, with_lpips=False)
    assert len(rows) == 2 * 2 * 2 + 2 * 2  # fish: traj x windows x cameras, front: traj x windows
    for row in rows:
        assert row["psnr"] == 100.0 and row["RPA@5"] == 1.0
        assert row["fov_err_deg"] < 1e-4 and row["ray_err_deg"] < 1e-3  # float32 intrinsics
    for name in ("samples.csv", "samples.jsonl", "summary.json", "summary.md", "info.json"):
        assert (out / name).exists()
    assert len(os.listdir(out / "images")) == 2
    info = json.loads((out / "info.json").read_text())
    assert info["num_rows"] == len(rows) and len(info["fingerprint"]) == 16

    loaded = load_results(str(out))
    assert len(loaded) == len(rows)
    ucm = filter_rows(loaded, gt_model="ucm")
    assert len(ucm) == 4 and all(r["camera_id"] == "ucm_fov160_a0.62" for r in ucm)
    by_model = {r["gt_model"]: r for r in group_summary(loaded, "gt_model")}
    assert by_model["pinhole"]["n"] == 8  # 4 resampled + 4 native front
    wide = filter_rows(loaded, fov_gt_deg=lambda f: f > 100)
    assert {r["gt_model"] for r in wide} == {"ucm"}

    guess = tmp_path / "guess"
    run_test(PinholeGuess(), datasets, str(guess), run_name="guess", device="cpu", num_workers=0, with_lpips=False)
    table = {r["gt_model"]: r for r in compare_runs({"gt": str(out), "guess": str(guess)}, by="gt_model", metric="fov_err_deg")}
    assert table["ucm"]["gt"] < 1e-4 and table["ucm"]["guess"] == pytest.approx(70)
    assert table["pinhole"]["guess"] < 1e-4

    results_main(["summarize", str(guess), "--by", "camera_id", "--where", "source=tartanair"])
    printed = capsys.readouterr().out
    assert "ucm_fov160_a0.62" in printed and "pinhole_fov90" in printed
