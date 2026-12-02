"""[P3DCV-KB] Camera metrics of evaluate.py (erayzer_core/model/camera_metrics.py), CPU."""

import math

import torch
from easydict import EasyDict as edict

from kb_helpers import setup_imports

setup_imports()
from erayzer_core.model import camera_metrics as cm  # noqa: E402

INFO = edict(height=64, width=64)


def _batch(f_gt, family, k_gt=None):
    b = len(f_gt)
    fx = torch.tensor([[f, f, 0.5, 0.5] for f in f_gt])[:, None].expand(b, 2, 4)
    return {
        "image": torch.zeros(b, 2, 3, 64, 64),
        "fxfycxcy": fx,
        "gt_radial_coeffs": (torch.zeros(b, 2, 4) if k_gt is None else k_gt[:, None].expand(b, 2, 4)),
        "camera_family": torch.tensor(family),
    }


def test_exact_kb_prediction_has_zero_error():
    f = 293.8 / 1000
    batch = _batch([f], [1])
    theta_e = 0.5 / f  # equidistant
    result = edict(fxfycxcy=torch.tensor([[f, f, 0.5, 0.5]] * 2), radial_coeffs=torch.zeros(2, 4),
                   theta_e=torch.tensor([theta_e]), k_tilde=torch.zeros(1, 4), target_mask=None)
    row = cm.camera_metrics(result, batch, INFO)[0]
    assert row["ray_err_deg"] < 1e-3 and row["fov_err_deg"] < 1e-3
    assert abs(row["theta_e_gt_deg"] - math.degrees(theta_e)) < 1e-3
    assert abs(row["f_px"] - f * 64) < 1e-4


def test_pinhole_prediction_against_pinhole_gt():
    batch = _batch([0.5], [0])  # 90 deg HFOV
    result = edict(fxfycxcy=torch.tensor([[1.25, 1.25, 0.5, 0.5]] * 2), target_mask=None)  # pinhole mode
    row = cm.camera_metrics(result, batch, INFO)[0]
    expected_fov = 2 * (45.0 - math.degrees(math.atan(0.5 / 1.25)))
    assert abs(row["fov_err_deg"] - expected_fov) < 1e-3
    assert row["ray_err_deg"] > 1.0 and math.isnan(row["k_tilde1"])
    avg = cm.family_averages([row, dict(row, camera_family=1)])
    assert set(avg) == {"pinhole", "kb"} and avg["pinhole"]["count"] == 1


def test_mask_restricts_ray_error():
    batch = _batch([0.5], [0])
    mask = torch.zeros(1, 2, 1, 64, 64, dtype=torch.bool)
    mask[..., 30:34, 30:34] = True  # only the centre: tiny error there
    full = cm.camera_metrics(edict(fxfycxcy=torch.tensor([[0.6, 0.6, 0.5, 0.5]] * 2), target_mask=None), batch, INFO)
    centre = cm.camera_metrics(edict(fxfycxcy=torch.tensor([[0.6, 0.6, 0.5, 0.5]] * 2), target_mask=mask), batch, INFO)
    assert centre[0]["ray_err_deg"] < 0.2 * full[0]["ray_err_deg"]
