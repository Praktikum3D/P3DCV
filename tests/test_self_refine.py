"""The fast refinement agrees with the truth on synthetic scenes, and its loss pulls the right way."""
import torch
from easydict import EasyDict as edict

from training.epipolar_losses import _to_cam, pixel_rays, project_points
from training.self_refine import _rotation_exp, ray_loss, refine_lm, relative_pose_loss, self_refine_loss

DT = torch.float64


def scenes(seed=0, V=8, N=64):
    torch.manual_seed(seed)
    k = torch.tensor([[105.0, 105, 128, 128, 0.2, 1.0], [75.0, 75, 128, 128, 0.6, 1.2]], dtype=DT)
    S = len(k)
    pairs = torch.tensor([(i, i + o) for o in (1, 2, 4) for i in range(V - o)])
    P = len(pairs)
    c = torch.eye(4, dtype=DT).repeat(S, V, 1, 1)
    c[..., :3, :3] = _rotation_exp(torch.randn(S, V, 3, dtype=DT) * 0.2)
    c[..., :3, 3] = torch.cumsum(torch.randn(S, V, 3, dtype=DT) * 0.15 + torch.tensor([0.15, 0, 0.1], dtype=DT), 1)
    kk = k[:, None, None].expand(S, P, N, 6)
    uv = torch.rand(S, P, N, 4, dtype=DT) * 230 + 13
    d, seen = pixel_rays(kk, "eucm", uv[..., :2])
    a, b = c[:, pairs[:, 0]], c[:, pairs[:, 1]]
    X = torch.einsum("spij,spnj->spni", a[..., :3, :3], d * (torch.rand(S, P, N, 1, dtype=DT) * 5 + 1.5)) + a[..., None, :3, 3]
    q, ok = project_points(_to_cam(b[:, :, None].expand(S, P, N, 4, 4), X), kk, "eucm")
    uv[..., 2:] = q
    w = (ok & seen & (q > 1).all(-1) & (q < 255).all(-1)).to(DT)
    wrong_k = k * torch.tensor([1.15, 1.15, 1, 1, 0.8, 0.9], dtype=DT)
    wrong_c = c.clone()
    wrong_c[..., :3, :3] = _rotation_exp(torch.randn(S, V, 3, dtype=DT) * 0.05) @ c[..., :3, :3]
    return k, c, wrong_k, wrong_c, torch.nan_to_num(uv), w, pairs


def test_recovers_camera_and_poses():
    k, c, k0, c0, uv, w, pairs = scenes()
    out = refine_lm(k0, c0, uv, w, pairs, iterations=25, prior_camera=0.0, prior_pose=0.0)
    assert (out["cost_after"] < 0.02 * out["cost_before"]).all()
    assert (ray_loss(out["k"][:, None], k, 256, 24) < 0.1 * ray_loss(k0[:, None], k, 256, 24)).all()
    assert (relative_pose_loss(out["c2w"], c) < 0.2 * relative_pose_loss(c0, c)).all()


def batch_of(k, c, uv, w, pairs):
    kn = torch.cat([k[..., :4] / 256, k[..., 4:]], dim=-1).float()
    S, V = c.shape[:2]
    result = edict(image=torch.zeros(S, V, 3, 256, 256))
    result.c2w = c.float()
    result.fxfycxcy = kn
    return result, {"corr_uv": uv.float(), "corr_w": w.float(), "corr_pairs": pairs[None].expand(S, -1, -1)}


def test_loss_gradient_points_to_the_true_camera_and_off_is_none():
    k, c, k0, c0, uv, w, pairs = scenes(1)
    kv = k0[:, None].expand(-1, c.shape[1], -1)
    result, batch = batch_of(kv, c0, uv, w, pairs)
    result.fxfycxcy = result.fxfycxcy.clone().requires_grad_()
    cfg = {"weight_camera": 1.0, "weight_pose": 1.0, "ramp": []}
    out = self_refine_loss(result, batch, cfg, "eucm", 0)
    assert float(out["used"]) == 1.0
    out["total"].backward()
    assert (result.fxfycxcy.grad[..., 0] > 0).all()      # f is 15 percent too long, descent shortens it
    assert self_refine_loss(result, batch, None, "eucm", 0) is None
    assert self_refine_loss(result, batch, {"weight_camera": 1.0, "ramp": [10, 20]}, "eucm", 5) is None


def test_scenes_without_matches_give_no_pull():
    k, c, k0, c0, uv, w, pairs = scenes(2)
    result, batch = batch_of(k0[:, None].expand(-1, c.shape[1], -1), c0, uv, w * 0, pairs)
    out = self_refine_loss(result, batch, {"weight_camera": 1.0, "ramp": []}, "eucm", 0)
    assert float(out["used"]) == 0.0 and float(out["total"]) == 0.0
