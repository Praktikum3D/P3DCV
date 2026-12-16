"""[P3DCV-PLUCKER] CPU tests of the Plücker losses and the SIFT correspondences.

    python -m pytest tests/test_plucker_losses.py -q

Synthetic scene: a KB (equidistant + k) camera, 4 views with a general motion, random 3D points
projected into every view. With the true camera and poses both residuals are ~0; a wrong focal
length makes them grow, and the gradient on the focal length points back to the truth.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch
from easydict import EasyDict as edict

from erayzer_core.utils import camera_utils
from training.correspondences import CorrespondenceBuilder, view_pairs
from training.geometry_losses import plucker_losses, rays_at_pixels, schedule_value

S = 256


def _rot(axis, angle):
    axis = torch.tensor(axis, dtype=torch.float64)
    axis = axis / axis.norm()
    K = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _kb_project(Xc, f, k):
    """camera-frame points [N, 3] -> pixels [N, 2] (square image S, centred), KB model."""
    r = Xc[:, :2].norm(dim=-1)
    theta = torch.atan2(r, Xc[:, 2])
    psi = camera_utils.kb_psi(theta, k)
    scale = psi / r.clamp_min(1e-12)
    return torch.stack([Xc[:, 0] * scale * f + S / 2, Xc[:, 1] * scale * f + S / 2], dim=-1)


def _scene(n_views=4, n_pts=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    f_norm = 0.32  # ~ 180 deg+ fisheye at 256 px
    k = torch.tensor([0.02, -0.005, 0.0, 0.0], dtype=torch.float64)
    c2w = torch.eye(4, dtype=torch.float64).repeat(n_views, 1, 1)
    for i in range(n_views):
        c2w[i, :3, :3] = _rot([0.2, 1.0, 0.1 * i], 0.12 * i)
        c2w[i, :3, 3] = torch.tensor([0.3 * i, 0.05 * i, 0.1 * i], dtype=torch.float64)
    # the scene is the plane z = 5 (world), so the input depth maps are exact at every pixel
    X = torch.rand(n_pts, 3, generator=g, dtype=torch.float64) * torch.tensor([8.0, 8.0, 0.0], dtype=torch.float64)
    X += torch.tensor([-3.0, -4.0, 5.0], dtype=torch.float64)
    pix = []
    for i in range(n_views):
        Xc = (X - c2w[i, :3, 3]) @ c2w[i, :3, :3]  # R^T (X - c)
        pix.append(_kb_project(Xc, f_norm * S, k))
    return f_norm, k, c2w, X, torch.stack(pix)


def _batch_and_result(f_norm, k, c2w, pix, X, f_scale=1.0):
    v = c2w.shape[0]
    pairs = view_pairs(v, [1, 2])
    n = pix.shape[1]
    uv = torch.stack([torch.cat([pix[a], pix[b]], dim=-1) for a, b in pairs])[None].float()
    ok = ((uv >= 1) & (uv <= S - 1)).all(-1).float()
    batch = {"corr_pairs": torch.tensor(pairs)[None], "corr_uv": uv, "corr_w": ok}
    f4 = torch.tensor([f_norm * f_scale, f_norm * f_scale, 0.5, 0.5], dtype=torch.float32, requires_grad=True)
    input_idx = torch.tensor([[0, 2]])
    xyz = torch.zeros(1, 2, 3, S, S)
    ys, xs = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
    grid = torch.stack([xs + 0.5, ys + 0.5], dim=-1).reshape(1, -1, 2).float()
    for s_, vi in enumerate(input_idx[0].tolist()):
        o, d, _ = rays_at_pixels(c2w[vi : vi + 1].float(), torch.tensor([[f_norm, f_norm, 0.5, 0.5]]), k.float()[None], grid, S, S)
        t = (5.0 - o[..., 2]) / d[..., 2].clamp_min(1e-3)
        xyz[0, s_] = (o + t[..., None] * d)[0].T.reshape(3, S, S)
    result = edict(
        c2w=c2w[None].float(),
        fxfycxcy=f4[None].expand(v, 4),
        radial_coeffs=k.float()[None].expand(v, 4),
        input_idx=input_idx,
        input_xyz=xyz,
    )
    return batch, result, f4


def test_schedule_value():
    sched = [[500, 0.0], [1500, 1.0]]
    assert schedule_value(sched, 0) == 0.0
    assert schedule_value(sched, 1000) == pytest.approx(0.5)
    assert schedule_value(sched, 9000) == 1.0
    assert schedule_value(None, 7) == 1.0


def test_rays_match_cam_info_to_plucker():
    pytest.importorskip("xformers")  # erayzer.py needs it (in the container)
    from erayzer_core.model.erayzer import cam_info_to_plucker

    f4 = torch.tensor([[0.3, 0.3, 0.5, 0.5]])
    k = torch.tensor([[0.02, -0.004, 0.0, 0.0]])
    c2w = torch.eye(4)[None]
    c2w[0, :3, :3] = _rot([0, 1, 0], 0.3).float()
    pl = cam_info_to_plucker(c2w, f4, edict(height=S, width=S), normalized=True, return_moment=False, radial_coeffs=k)
    ys, xs = torch.tensor([10, 100, 200]), torch.tensor([30, 128, 250])
    uv = torch.stack([xs + 0.5, ys + 0.5], dim=-1)[None].float()
    _, d, _ = rays_at_pixels(c2w, f4, k, uv, S, S)
    ref = pl[0, 3:, ys, xs].T
    assert torch.allclose(d[0], ref, atol=1e-5)


def test_zero_at_truth_and_grows_with_wrong_focal():
    f_norm, k, c2w, X, pix = _scene()
    cfg = {"robust_c": 0.0}
    vals = {}
    for s in (0.8, 1.0, 1.25):
        batch, result, _ = _batch_and_result(f_norm, k, c2w, pix, X, s)
        out = plucker_losses(result, batch, cfg, S, S)
        vals[s] = (float(out["plucker_reciprocal"]), float(out["ray_distance"]))
    assert vals[1.0][0] < 1e-4
    assert vals[1.0][1] < 2e-3      # bilinear interpolation of the depth map only
    for s in (0.8, 1.25):
        assert vals[s][0] > 10 * vals[1.0][0]
        assert vals[s][1] > 3 * vals[1.0][1]


def test_gradient_points_to_true_focal():
    f_norm, k, c2w, X, pix = _scene()
    for s, sign in ((0.85, -1.0), (1.2, 1.0)):
        batch, result, f4 = _batch_and_result(f_norm, k, c2w, pix, X, s)
        out = plucker_losses(result, batch, {"robust_c": 0.05}, S, S)
        (out["plucker_reciprocal"] + out["ray_distance"]).backward()
        # too small f -> loss decreases when f grows -> negative gradient, and vice versa
        assert float(f4.grad[0]) * sign > 0, (s, f4.grad)


def test_no_correspondences_is_zero():
    f_norm, k, c2w, X, pix = _scene()
    batch, result, _ = _batch_and_result(f_norm, k, c2w, pix, X)
    batch["corr_w"] = torch.zeros_like(batch["corr_w"])
    out = plucker_losses(result, batch, {}, S, S)
    assert float(out["plucker_reciprocal"]) == 0.0 and float(out["ray_distance"]) == 0.0


def _textured_views(v=10, seed=0):
    rng = np.random.default_rng(seed)
    big = rng.random((S + 10 * v, S + 10 * v)).astype(np.float32)
    import cv2

    big = cv2.GaussianBlur(big, (0, 0), 2.0)
    big = (big - big.min()) / (big.max() - big.min())
    imgs = [torch.from_numpy(big[3 * i : 3 * i + S, 2 * i : 2 * i + S].copy())[None].repeat(3, 1, 1) for i in range(v)]
    return torch.stack(imgs)


def test_sift_matches_recover_the_shift_and_time_it():
    images = _textured_views()
    sample = {"image": images, "data_mask": torch.ones(10, 1, S, S)}
    builder = CorrespondenceBuilder({"matcher": "sift"})
    builder(dict(sample))  # warm up
    t0 = time.perf_counter()
    out = builder(dict(sample))
    dt = time.perf_counter() - t0
    print(f"SIFT correspondences for 10 views / {len(out['corr_pairs'])} pairs: {dt * 1000:.0f} ms")
    p = 0  # pair (0, 1): view 1 is view 0 shifted by (-2, -3) px
    sel = out["corr_w"][p] > 0
    assert int(sel.sum()) >= 20
    d = out["corr_uv"][p, sel, 2:] - out["corr_uv"][p, sel, :2]
    med = d.median(dim=0).values
    assert torch.allclose(med, torch.tensor([-2.0, -3.0]), atol=0.3)
    assert out["corr_uv"].shape == (17, 128, 4)


def test_reprojection_minimum_at_true_focal_under_match_noise():
    """[v2] With pixel noise on the matches the pixel reprojection error is smallest at the true
    camera, and a narrower or wider camera never lowers it (v1's angular terms were suspected of
    rewarding a narrow camera on real data)."""
    f_norm, k, c2w, X, pix = _scene()
    g = torch.Generator().manual_seed(0)
    noisy = pix + torch.randn(pix.shape, generator=g, dtype=pix.dtype) * 1.5
    cfg = {"reprojection": {"weight": 1.0, "robust_c_px": 2.0}}
    vals = {}
    for s in (0.7, 0.85, 1.0, 1.2, 1.5, 3.0):
        batch, result, _ = _batch_and_result(f_norm, k, c2w, noisy, X, s)
        vals[s] = float(plucker_losses(result, batch, cfg, S, S)["reprojection"])
    assert min(vals, key=vals.get) == 1.0, vals
    assert vals[3.0] > vals[1.5] > vals[1.2] > vals[1.0]
    assert vals[0.7] > vals[0.85] > vals[1.0]


def test_reprojection_gradient_points_to_true_focal():
    f_norm, k, c2w, X, pix = _scene()
    for s, sign in ((0.85, -1.0), (1.2, 1.0)):
        batch, result, f4 = _batch_and_result(f_norm, k, c2w, pix, X, s)
        out = plucker_losses(result, batch, {"reprojection": {"weight": 1.0}}, S, S)
        out["reprojection"].backward()
        assert float(f4.grad[0]) * sign > 0, (s, f4.grad)
