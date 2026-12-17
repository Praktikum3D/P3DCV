"""[P3DCV-GT] CPU tests of the ground-truth losses.

    python -m pytest tests/test_gt_losses.py -q
"""

from __future__ import annotations

import math

import pytest
import torch
from easydict import EasyDict as edict

from training.cameras import Camera, camera_fields
from training.gt_losses import gt_losses, schedule_value

S = 256


def _rot(axis, angle):
    axis = torch.tensor(axis, dtype=torch.float32)
    axis = axis / axis.norm()
    K = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return torch.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _poses(v=4):
    c2w = torch.eye(4).repeat(v, 1, 1)
    for i in range(v):
        c2w[i, :3, :3] = _rot([0.1, 1.0, 0.2], 0.1 * i)
        c2w[i, :3, 3] = torch.tensor([0.4 * i, 0.0, 0.1 * i])
    return c2w


def _batch(camera: Camera, v=4, source="tartanair_fish"):
    fields = camera_fields(camera, v)
    batch = {k: val[None] for k, val in fields.items()}
    batch["c2w"] = _poses(v)[None]
    batch["data_mask"] = torch.ones(1, v, 1, S, S)
    batch["source"] = [source]
    return batch


def _result_from(batch, theta_scale=1.0, pose_noise=0.0, scale=2.0):
    """A 'prediction' equal to the GT camera (KB fit) and GT poses up to a global scale."""
    v = batch["c2w"].shape[1]
    f4 = batch["fxfycxcy"][0].clone()
    f4[:, :2] = f4[:, :2] / theta_scale
    f4.requires_grad_(True)
    fam = int(batch["camera_family"].reshape(-1)[0])
    rc = batch["gt_radial_coeffs"][0] if fam == 1 else None
    c2w = batch["c2w"].clone()
    c2w[..., :3, 3] *= scale  # poses are only known up to scale
    if pose_noise:
        c2w[0, 1, :3, :3] = c2w[0, 1, :3, :3] @ _rot([1, 0, 0], pose_noise)
    theta = torch.deg2rad(batch["camera_fov_deg"].reshape(-1)) / 2 * theta_scale
    res = edict(c2w=c2w, fxfycxcy=f4, theta_e=theta)
    if rc is not None:
        res.radial_coeffs = rc
    return res, f4


@pytest.mark.parametrize("camera", [Camera("fisheye", 190.0), Camera("kb", 170.0, k=(0.02, -0.004, 0.0, 0.0))])
def test_zero_at_truth_kb_family(camera):
    batch = _batch(camera)
    res, _ = _result_from(batch)
    out = gt_losses(res, batch, {}, S, S)
    assert float(out["ray"]) < 1e-4
    assert float(out["fov"]) < 1e-5
    assert float(out["pose_rot"]) < 1e-5 and float(out["pose_trans"]) < 1e-4


def test_pinhole_family_uses_pinhole_rays():
    batch = _batch(Camera("pinhole", 90.0), source="tartanair_front")
    res, _ = _result_from(batch)
    out = gt_losses(res, batch, {}, S, S)
    assert float(out["ray"]) < 1e-4


def test_wrong_camera_and_pose_give_loss_and_gradient():
    batch = _batch(Camera("fisheye", 190.0))
    res, f4 = _result_from(batch, theta_scale=0.6, pose_noise=0.2)
    res.radial_coeffs = torch.zeros(4, 4)  # predicted equidistant with a too long focal length
    out = gt_losses(res, batch, {}, S, S)
    assert float(out["ray"]) > 0.05 and float(out["fov"]) > 0.3 and float(out["pose_rot"]) > 0.01
    out["ray"].backward()
    # f too long (narrow FOV) -> decreasing f lowers the loss -> positive gradient
    assert float(f4.grad[0, 0]) > 0


def test_source_filter():
    batch = _batch(Camera("fisheye", 190.0), source="dl3dv")
    res, _ = _result_from(batch, theta_scale=0.6)
    out = gt_losses(res, batch, {}, S, S)
    assert float(out["ray"]) == 0.0 and float(out["n_samples"]) == 0.0


def test_schedule():
    sched = [[0, 1.0], [3000, 1.0], [6000, 0.0]]
    assert schedule_value(sched, 0) == 1.0
    assert schedule_value(sched, 4500) == pytest.approx(0.5)
    assert schedule_value(sched, 10000) == 0.0
