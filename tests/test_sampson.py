"""The tangent Sampson term: pixels, any angle, and a minimum at the true camera."""

import math

import pytest
import torch

from training.epipolar_losses import pixel_rays, project_points, sampson_residual, triple_residual

torch.manual_seed(0)
DT = torch.float64
CAMERAS = {
    "pinhole": [128.0, 128.0, 128.0, 128.0],
    "fisheye": [75.0, 75.0, 128.0, 128.0],
    "ucm": [75.0, 75.0, 128.0, 128.0, 0.62],
    "eucm": [75.0, 75.0, 128.0, 128.0, 0.6, 1.5],
}


def _pose(angle, t):
    c, s = math.cos(angle), math.sin(angle)
    p = torch.eye(4, dtype=DT)
    p[:3, :3] = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=DT)
    p[:3, 3] = torch.tensor(t, dtype=DT)
    return p


def _scene(model, n=4000, noise=0.0):
    k = torch.tensor(CAMERAS[model], dtype=DT)
    a, b = _pose(0.0, [0, 0, 0]), _pose(0.15, [0.4, 0.1, 0.2])
    uv = torch.rand(n, 2, dtype=DT) * 236 + 10
    d, ok1 = pixel_rays(k, model, uv)
    X = d * (torch.rand(n, 1, dtype=DT) * 4 + 1.5)
    q, ok2 = project_points((X - b[:3, 3]) @ b[:3, :3], k, model)
    keep = ok1 & ok2 & (q > 4).all(-1) & (q < 252).all(-1)
    m = torch.cat([uv, q], -1)[keep]
    angle = torch.rad2deg(torch.atan2(d[..., :2].norm(dim=-1), d[..., 2]))[keep]
    return k, a.expand(len(m), 4, 4), b.expand(len(m), 4, 4), m + noise * torch.randn_like(m), angle


@pytest.mark.parametrize("model", list(CAMERAS))
def test_zero_at_the_truth_and_measured_in_pixels(model):
    k, a, b, m, angle = _scene(model)
    assert len(m) > 300 and (model == "pinhole" or angle.max() > 92)
    r, ok = sampson_residual(k.expand(len(m), -1), k.expand(len(m), -1), a, b, m, model)
    assert ok.float().mean() > 0.95 and r[ok].max() < 1e-3
    # isotropic pixel noise of 0.5 px moves a match by 0.5 px across the epipolar constraint
    k, a, b, m, _ = _scene(model, noise=0.5)
    r, ok = sampson_residual(k.expand(len(m), -1), k.expand(len(m), -1), a, b, m, model)
    assert 0.45 < r[ok].pow(2).mean().sqrt() < 0.55


@pytest.mark.parametrize("model", ["fisheye", "ucm", "eucm"])
def test_minimum_stays_at_the_true_focal_length_under_noise(model):
    k, a, b, m, _ = _scene(model, noise=0.5)
    scales = torch.linspace(0.8, 1.25, 46, dtype=DT)
    costs = []
    for s in scales:
        ks = k.clone()
        ks[:2] *= s
        r, ok = sampson_residual(ks.expand(len(m), -1), ks.expand(len(m), -1), a, b, m, model)
        costs.append((r[ok] ** 2).mean())
    assert abs(scales[int(torch.stack(costs).argmin())] - 1) <= 0.021


def test_gradients_are_finite():
    k, a, b, m, _ = _scene("eucm", noise=0.5)
    k = k.float().requires_grad_()
    bb = b.float().clone().requires_grad_()
    r, ok = sampson_residual(k.expand(len(m), -1), k.expand(len(m), -1), a.float(), bb, m.float(), "eucm")
    r[ok].mean().backward()
    assert torch.isfinite(k.grad).all() and k.grad[4:].abs().min() > 0 and torch.isfinite(bb.grad).all()


def test_ramp_can_be_set_on_the_command_line():
    from train import _parse_value

    assert _parse_value("[2000,4000]") == [2000, 4000]
    assert _parse_value("0.02") == 0.02
