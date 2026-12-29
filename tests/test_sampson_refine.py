"""Refinement with the tangent Sampson error recovers the camera of a synthetic scene."""
import torch

from training.epipolar_losses import _to_cam, pixel_rays, project_points
from training.sampson_refine import RefineConfig, refine, rotation_exp

DT = torch.float64


def test_joint_refinement_recovers_focal_and_shape():
    torch.manual_seed(0)
    S, V, N = 2, 8, 48
    k = torch.tensor([[105.0, 105, 128, 128, 0.2, 1.0], [75.0, 75, 128, 128, 0.6, 1.2]], dtype=DT)
    pairs = torch.tensor([(i, i + o) for o in (1, 2, 4) for i in range(V - o)])
    P = len(pairs)
    c = torch.eye(4, dtype=DT).repeat(S, V, 1, 1)
    c[..., :3, :3] = rotation_exp(torch.randn(S, V, 3, dtype=DT) * 0.2)
    c[..., :3, 3] = torch.cumsum(torch.randn(S, V, 3, dtype=DT) * 0.15 + torch.tensor([0.15, 0, 0.1]), 1)
    kk = k[:, None, None].expand(S, P, N, 6)
    uv = torch.rand(S, P, N, 4, dtype=DT) * 230 + 13
    d, seen = pixel_rays(kk, "eucm", uv[..., :2])
    a, b = c[:, pairs[:, 0]], c[:, pairs[:, 1]]
    X = torch.einsum("spij,spnj->spni", a[..., :3, :3], d * (torch.rand(S, P, N, 1, dtype=DT) * 5 + 1.5)) + a[..., None, :3, 3]
    q, ok = project_points(_to_cam(b[:, :, None].expand(S, P, N, 4, 4), X), kk, "eucm")
    uv[..., 2:] = q
    w = (ok & seen & (q > 1).all(-1) & (q < 255).all(-1)).to(DT)
    k0 = k * torch.tensor([1.15, 1.15, 1, 1, 0.8, 0.9])
    c0 = c.clone()
    c0[..., :3, :3] = rotation_exp(torch.randn(S, V, 3, dtype=DT) * 0.05) @ c0[..., :3, :3]
    out = refine(k0, c0, torch.nan_to_num(uv), w, pairs, RefineConfig(steps=400))
    assert (out["cost_after"] < 0.05 * out["cost_before"]).all()
    # focal and shape trade off, so the angle at the image border is what has to be right
    edge = torch.tensor([[255.0, 128.0]], dtype=DT).expand(S, 2)
    angle = lambda x: torch.rad2deg(torch.acos(pixel_rays(x, "eucm", edge)[0][..., 2]))
    assert ((angle(out["k"]) - angle(k)).abs() < 1.0).all() and ((angle(k0) - angle(k)).abs() > 3.0).all()
