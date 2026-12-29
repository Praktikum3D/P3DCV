"""Refine the camera and the poses of scenes after inference with the tangent Sampson error.

No training and no ground truth: the prediction (f, alpha, beta, one pose per view) is moved so that
SIFT matches between the views satisfy the epipolar constraint, `epipolar_losses.sampson_residual`
in pixels. All scenes are optimised at once (their losses are independent, Adam works per entry).

A match that has no defined residual under the current camera (outside the image circle) costs the
full `max_px`. Dropping it instead would reward a camera that images fewer matches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from training.epipolar_losses import robust, sampson_residual


@dataclass
class RefineConfig:
    steps: int = 600
    lr: float = 0.005
    robust_c: float = 1.0
    max_px: float = 32.0
    camera: bool = True          # move f, alpha and beta
    poses: bool = True           # move the poses
    beta: bool = True            # with camera: also move beta
    # quadratic pull towards the prediction, in units of the robust error (px)
    prior_camera: float = 0.0    # on log f, logit alpha, log beta
    prior_pose: float = 0.0      # on the rotation vectors (rad) and shifts (in mean baselines)
    min_matches: int = 50        # scenes with fewer matches keep the prediction


def rotation_exp(w: torch.Tensor) -> torch.Tensor:
    """Rotation vectors [..., 3] -> matrices [..., 3, 3]."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.linalg.matrix_exp(torch.stack([o, -z, y, z, o, -x, -y, x, o], dim=-1).reshape(*w.shape[:-1], 3, 3))


def match_cost(k, c2w, uv, wts, pairs, cfg: RefineConfig) -> torch.Tensor:
    """Weighted robust mean per scene. k [S, 6] pixels, c2w [S, V, 4, 4], uv [S, P, N, 4], wts [S, P, N],
    pairs [P, 2] (the same view pairs for every scene). Returns [S]."""
    S, P, N, _ = uv.shape
    kk = k[:, None, None, :].expand(S, P, N, k.shape[-1])
    a = c2w[:, pairs[:, 0]][:, :, None].expand(S, P, N, 4, 4)
    b = c2w[:, pairs[:, 1]][:, :, None].expand(S, P, N, 4, 4)
    r, ok = sampson_residual(kk, kk, a, b, uv, "eucm", max_px=cfg.max_px)
    r = torch.where(ok, r, torch.full_like(r, cfg.max_px))
    return (robust(r, cfg.robust_c) * wts).sum((1, 2)) / wts.sum((1, 2)).clamp_min(1e-6)


def refine(k0, c2w0, uv, wts, pairs, cfg: RefineConfig) -> Dict[str, torch.Tensor]:
    """k0 [S, 6] (fx, fy, cx, cy in pixels, alpha, beta), c2w0 [S, V, 4, 4]. See `match_cost`.

    Returns k, c2w and the match cost before and after. Per scene the best iterate counts, so the
    objective never gets worse than at the prediction."""
    k0, c2w0, uv, wts = (t.detach().double() for t in (k0, c2w0, uv, wts))
    S, V = c2w0.shape[:2]
    alpha0 = k0[:, 4].clamp(1e-3, 1 - 1e-3)
    centres = c2w0[..., :3, 3]
    scale = (centres[:, 1:] - centres[:, :-1]).norm(dim=-1).mean(1).clamp_min(1e-6)[:, None, None]
    cam = torch.zeros(S, 3, dtype=k0.dtype, device=k0.device, requires_grad=cfg.camera)
    pose = torch.zeros(S, V, 6, dtype=k0.dtype, device=k0.device, requires_grad=cfg.poses)
    free = torch.ones(3, dtype=k0.dtype, device=k0.device)
    free[2] = float(cfg.beta)

    def current():
        c = cam * free
        f = torch.exp(c[:, :1])
        k = torch.cat([k0[:, :2] * f, k0[:, 2:4], torch.sigmoid(torch.logit(alpha0) + c[:, 1])[:, None],
                       (k0[:, 5] * torch.exp(c[:, 2]))[:, None]], dim=1)
        R = rotation_exp(pose[..., :3]) @ c2w0[..., :3, :3]
        t = centres + scale * pose[..., 3:]
        top = torch.cat([R, t[..., None]], dim=-1)
        return k, torch.cat([top, c2w0[..., 3:, :]], dim=-2)

    params = [p for p in (cam, pose) if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.steps, eta_min=cfg.lr * 0.01)
    enough = (wts > 0).sum((1, 2)) >= cfg.min_matches
    best = torch.full((S,), float("inf"), dtype=k0.dtype, device=k0.device)
    best_cam, best_pose, best_match, first = cam.detach().clone(), pose.detach().clone(), best.clone(), None
    for step in range(cfg.steps + 1):
        k, c2w = current()
        match = match_cost(k, c2w, uv, wts, pairs, cfg)
        total = match + cfg.prior_camera * (cam ** 2).sum(1) + cfg.prior_pose * (pose ** 2).sum((1, 2)) / V
        first = match.detach().clone() if first is None else first
        better = (total.detach() < best) & (enough | (step == 0))
        best = torch.where(better, total.detach(), best)
        best_match = torch.where(better, match.detach(), best_match)
        best_cam[better] = cam.detach()[better]
        best_pose[better] = pose.detach()[better]
        if step == cfg.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        total.sum().backward()
        for p in params:
            p.grad.nan_to_num_(0.0, 0.0, 0.0)
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        cam.copy_(best_cam)
        pose.copy_(best_pose)
        k, c2w = current()
    return {"k": k, "c2w": c2w, "cost_before": first, "cost_after": best_match, "used": enough}
