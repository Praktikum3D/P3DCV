"""Epipolar losses (training/epipolar_losses.py) on a synthetic EUCM scene with rays beyond 90 degrees.

    python -m pytest tests/test_epipolar_losses.py -q
"""

import math

import pytest
import torch
from easydict import EasyDict as edict

from erayzer_core.model.utils_gaussian import camera_rays
from training import epipolar_losses as E

torch.manual_seed(0)
H = W = 256
MODEL = "eucm"
K_TRUE = torch.tensor([62.0, 62.0, 128.0, 128.0, 0.6, 1.3], dtype=torch.float64)


def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = axis
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    return torch.tensor([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ], dtype=torch.float64)


def pose(R, t):
    p = torch.eye(4, dtype=torch.float64)
    p[:3, :3] = R
    p[:3, 3] = torch.tensor(t, dtype=torch.float64)
    return p


POSES = [
    pose(torch.eye(3, dtype=torch.float64), [0.0, 0.0, 0.0]),
    pose(rot((0.2, 1.0, 0.1), 12), [0.35, -0.10, 0.20]),
    pose(rot((1.0, -0.3, 0.4), -9), [-0.15, 0.30, 0.25]),
]


def scene(n=400, noise_px=0.0, seed=0):
    """Matches between view 0 and views 1, 2 under K_TRUE. Returns list of (a, b, uv [m, 4])."""
    g = torch.Generator().manual_seed(seed)
    # pixels of view 0 inside the image circle, rays out to well beyond 90 degrees
    uv0 = torch.rand(n * 3, 2, generator=g, dtype=torch.float64) * W
    k = K_TRUE.expand(len(uv0), 6)
    d0, ok0 = E.pixel_rays(k, MODEL, uv0)
    uv0, d0 = uv0[ok0], d0[ok0]
    depth = 1.5 + 4 * torch.rand(len(uv0), generator=g, dtype=torch.float64)
    X = d0 * depth[:, None]                                 # world = camera 0
    out = []
    for b in (1, 2):
        q, ok = E.project_points(E._to_cam(POSES[b].expand(len(X), 4, 4), X), K_TRUE.expand(len(X), 6), MODEL)
        inside = ok & (q >= 1).all(-1) & (q <= W - 1).all(-1)
        uv = torch.cat([uv0[inside], q[inside]], dim=-1)[:n]
        if noise_px:
            uv = uv + noise_px * torch.randn(uv.shape, generator=g, dtype=torch.float64)
        out.append((0, b, uv, X[inside][:n]))
    return out


def term_value(name, k, data, max_px=64.0):
    vals = []
    for a, b, uv, X in data:
        ka, kb = k.expand(len(uv), -1), k.expand(len(uv), -1)
        pa, pb = POSES[a].expand(len(uv), 4, 4), POSES[b].expand(len(uv), 4, 4)
        if name == "triple":
            r, ok = E.triple_residual(ka, kb, pa, pb, uv, MODEL)
        elif name == "prd":
            r, ok = E.prd_residual(ka, kb, pa, pb, uv, MODEL, max_px=max_px)
        else:  # reprojection of the true 3D points of view a into view b
            r, ok = E.reprojection_residual(X, kb, pb, uv[:, 2:], MODEL, max_px=max_px)
            ok = torch.ones_like(ok)
        vals.append(E.robust(r[ok], 2.0 if name != "triple" else 0.0).mean())
    return torch.stack(vals).mean()


def test_scene_reaches_beyond_90_degrees():
    data = scene()
    for _, _, uv, X in data:
        theta0 = torch.rad2deg(torch.atan2(X[:, :2].norm(dim=-1), X[:, 2]))
        assert theta0.max() > 100.0
        assert len(uv) > 100


def test_rays_match_camera_rays_and_round_trip():
    k = K_TRUE[None].float()
    ro, rd = camera_rays(torch.eye(4)[None], k, H, W, MODEL)
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    uv = torch.stack([x + 0.5, y + 0.5], dim=-1).reshape(-1, 2).float()
    d, ok = E.pixel_rays(k.expand(len(uv), 6), MODEL, uv)
    assert torch.allclose(d[ok], rd.reshape(-1, 3)[ok], atol=1e-5)
    # round trip on rays up to 120 degrees off axis
    th = torch.linspace(0.05, math.radians(120), 50, dtype=torch.float64)
    ph = torch.linspace(0, 2 * math.pi, 50, dtype=torch.float64)
    dirs = torch.stack([torch.sin(th) * torch.cos(ph), torch.sin(th) * torch.sin(ph), torch.cos(th)], -1)
    q, okq = E.project_points(dirs * 3.0, K_TRUE.expand(50, 6), MODEL)
    assert okq.all()
    back, okb = E.pixel_rays(K_TRUE.expand(50, 6), MODEL, q)
    assert okb.all() and torch.allclose(back, dirs, atol=1e-9)


@pytest.mark.parametrize("name", ["triple", "prd", "reprojection"])
def test_zero_at_truth_larger_when_wrong(name):
    data = scene()
    zero = term_value(name, K_TRUE, data)
    assert zero < 1e-6
    for i, f in ((0, 1.1), (4, None), (5, 1.5)):
        k = K_TRUE.clone()
        if i == 0:
            k[0] *= f
            k[1] *= f
        elif i == 4:
            k[4] = 0.7
        else:
            k[5] *= f
        assert term_value(name, k, data) > 100 * max(float(zero), 1e-9), (name, i)


@pytest.mark.parametrize("name", ["triple", "prd", "reprojection"])
@pytest.mark.parametrize("noise", [0.0, 1.0])
@pytest.mark.parametrize("which", ["f", "alpha", "beta"])
def test_gradient_points_to_truth(name, noise, which):
    data = scene(noise_px=noise)
    idx = {"f": [0, 1], "alpha": [4], "beta": [5]}[which]
    for factor in (0.85, 1.15):
        k = K_TRUE.clone()
        k[idx] = k[idx] * factor
        k.requires_grad_(True)
        term_value(name, k, data).backward()
        g = k.grad[idx].sum()
        # moving towards the truth lowers the loss: below the truth the gradient is negative
        assert (g < 0) if factor < 1 else (g > 0), (name, noise, which, factor, float(g))


def _fake_batch_and_result(k_pred, n_views=4):
    data = scene(n=64)
    uv = torch.zeros(1, 2, 64, 4)
    w = torch.zeros(1, 2, 64)
    for p, (_, _, u, _) in enumerate(data):
        uv[0, p, : len(u)] = u.float()
        w[0, p, : len(u)] = 1.0
    c2w = torch.stack(POSES + [POSES[0]] * (n_views - 3)).float()[None]
    fx = k_pred.float().clone()
    fx[:4] = fx[:4] / torch.tensor([W, H, W, H])
    fxfycxcy = fx[None].expand(n_views, 6).clone().requires_grad_(True)
    depth = torch.full((1, 2, 1, H, W), 3.0)
    _, rd = camera_rays(c2w[0, :2], K_TRUE[None].float().expand(2, 6), H, W, MODEL)
    xyz = (c2w[0, :2, None, None, :3, 3] + rd * 3.0).permute(0, 3, 1, 2)[None]
    result = edict(image=torch.zeros(1, n_views, 3, H, W), c2w=c2w, fxfycxcy=fxfycxcy,
                   input_idx=torch.tensor([[0, 1]]), input_xyz_map=xyz)
    batch = {"corr_uv": uv, "corr_w": w, "corr_pairs": torch.tensor([[[0, 1], [0, 2]]])}
    return result, batch


def test_entry_point_all_terms_finite_and_differentiable():
    k = K_TRUE.clone()
    k[0] *= 1.1
    result, batch = _fake_batch_and_result(k)
    cfg = {"triple": {"weight": 1.0}, "prd": {"weight": 0.02}, "reprojection": {"weight": 0.02}}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = E.epipolar_losses(result, batch, cfg, MODEL, step=5000)
    for key in ("triple", "prd", "reprojection", "total", "corr_count"):
        assert torch.isfinite(out[key]), key
    assert out["total"] > 0 and out["corr_count"] > 0
    out["total"].backward()
    assert torch.isfinite(result.fxfycxcy.grad).all() and result.fxfycxcy.grad.abs().sum() > 0


def test_ramp_and_default_off():
    result, batch = _fake_batch_and_result(K_TRUE)
    assert E.epipolar_losses(result, batch, None, MODEL, step=0) is None
    assert E.epipolar_losses(result, batch, {"triple": {"weight": 0.0}}, MODEL, step=0) is None
    out = E.epipolar_losses(result, batch, {"triple": {"weight": 1.0, "ramp": [10, 20]}}, MODEL, step=5)
    assert float(out["total"]) == 0.0
    assert E.ramp_factor([10, 20], 15) == 0.5


def test_compute_loss_unchanged_without_config():
    import train

    result, batch = _fake_batch_and_result(K_TRUE)
    torch.manual_seed(1)
    result.render = torch.rand(1, 2, 3, 32, 32)
    result.target_image = torch.rand(1, 2, 3, 32, 32)
    result.fxfycxcy_target = torch.tensor([[[0.5, 0.5, 0.5, 0.5, 0.6, 1.0]] * 2])
    batch["image"] = result.target_image
    cfg = edict(model=edict(camera_model="pinhole"), training=edict())
    base = train.compute_loss(result, batch, cfg, edict())
    cfg.training.epipolar = {"triple": {"weight": 0.0}}
    again = train.compute_loss(result, batch, cfg, edict(), step=100)
    assert torch.equal(base.loss, again.loss)
    assert not any(k.startswith("epi_") for k in base)
