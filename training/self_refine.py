"""Self distillation of the per scene refinement: the network learns the camera and the relative
poses that its own prediction reaches after bundle adjustment on image matches.

`training/sampson_refine.py` shows that moving the predicted camera and poses until the SIFT matches
satisfy the tangent Sampson error removes most of the camera error, with no ground truth. It takes 600
Adam steps, too slow for a training step. `refine_lm` minimises the same objective with
Levenberg-Marquardt: each residual depends on 15 numbers (3 of the camera, 6 of each pose), so one
backward pass gives the whole Jacobian, and the normal equations of a scene are only 3 + 6 V wide.

`self_refine_loss` runs it on the detached prediction and pulls the prediction towards the result:
viewing rays towards viewing rays (f, alpha and beta trade off, the rays do not) and relative poses
towards relative poses (the matches fix neither the global frame nor the scale). Only scenes whose
refinement is trustworthy count. Switched on by `training.self_refine.weight_camera` or
`training.self_refine.weight_pose`, absent by default.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch

from training.epipolar_losses import EPS, pixel_rays, ramp_factor, robust, sampson_residual

DEFAULTS: Dict[str, Any] = {
    "weight_camera": 0.0,
    "weight_pose": 0.0,
    "ramp": [500, 1000],
    "iterations": 20,
    "robust_c": 1.0,
    "max_px": 32.0,
    "prior_camera": 0.02,
    "prior_pose": 0.2,
    # a refined scene is a label only with enough matches and a small remaining error
    "min_matches": 300,
    "max_cost": 1.0,
    "grid": 24,          # the ray loss samples grid x grid pixels
}


def self_refine_config(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    return {**DEFAULTS, **dict(config or {})}


def _skew(w: torch.Tensor) -> torch.Tensor:
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], dim=-1).reshape(*w.shape[:-1], 3, 3)


def _rotation_exp(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues, rotation vectors [..., 3] -> [..., 3, 3]."""
    angle = w.norm(dim=-1)[..., None, None].clamp_min(1e-9)
    K = _skew(w) / angle
    return torch.eye(3, dtype=w.dtype, device=w.device) + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)


def _move_camera(k, d):
    """f, alpha and beta moved by d [..., 3] in log, logit and log."""
    f = torch.exp(d[..., :1])
    return torch.cat([k[..., :2] * f, k[..., 2:4], torch.sigmoid(torch.logit(k[..., 4:5]) + d[..., 1:2]),
                      k[..., 5:6] * torch.exp(d[..., 2:3])], dim=-1)


def _with_pose(R, t):
    top = torch.cat([R, t[..., None]], dim=-1)
    last = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=R.dtype, device=R.device).expand(*R.shape[:-2], 1, 4)
    return torch.cat([top, last], dim=-2)


@torch.enable_grad()
def _linearize(k, c2w, uv, wts, pairs, scale, c, max_px):
    """Cost per scene [S] and the Gauss-Newton system H [S, D, D], g [S, D] of the robust objective."""
    S, P, N, _ = uv.shape
    V = c2w.shape[1]
    shape = (S, P, N)
    d = torch.zeros(*shape, 15, dtype=k.dtype, device=k.device, requires_grad=True)
    kk = _move_camera(k[:, None, None].expand(*shape, 6), d[..., :3])

    def pose(view, delta):
        p = c2w[:, view][:, :, None].expand(*shape, 4, 4)
        eye = torch.eye(3, dtype=k.dtype, device=k.device)
        return _with_pose((eye + _skew(delta[..., :3])) @ p[..., :3, :3], p[..., :3, 3] + scale * delta[..., 3:])

    r, ok = sampson_residual(kk, kk, pose(pairs[:, 0], d[..., 3:9]), pose(pairs[:, 1], d[..., 9:]), uv, "eucm", max_px=max_px)
    J = torch.autograd.grad(r.sum(), d)[0]
    with torch.no_grad():
        r = r.detach()
        good = ok & torch.isfinite(J).all(-1) & (r < max_px)
        J = torch.where(good[..., None], J, torch.zeros_like(J))
        rr = torch.where(ok, r, torch.full_like(r, max_px))
        total = wts.sum((1, 2)).clamp_min(1e-6)
        cost = (robust(rr, c) * wts).sum((1, 2)) / total
        w = wts / (c * (1 + (rr / c) ** 2)) / total[:, None, None]
        Hp = torch.einsum("spni,spn,spnj->spij", J, w, J)
        gp = torch.einsum("spni,spn->spi", J, w * rr)
        D = 3 + 6 * V
        steps = torch.arange(6, device=k.device)
        index = torch.cat([torch.arange(3, device=k.device).expand(P, 3), 3 + 6 * pairs[:, :1] + steps, 3 + 6 * pairs[:, 1:] + steps], dim=1)
        flat = (index[:, :, None] * D + index[:, None, :]).reshape(-1)
        H = torch.zeros(S, D * D, dtype=k.dtype, device=k.device).index_add_(1, flat, Hp.reshape(S, -1)).reshape(S, D, D)
        g = torch.zeros(S, D, dtype=k.dtype, device=k.device).index_add_(1, index.reshape(-1), gp.reshape(S, -1))
    return cost, H, g


def refine_lm(k0, c2w0, uv, wts, pairs, iterations=20, robust_c=1.0, max_px=32.0, prior_camera=0.02, prior_pose=0.2):
    """Same inputs as `sampson_refine.refine`: k0 [S, 6] in pixels, c2w0 [S, V, 4, 4], uv [S, P, N, 4],
    wts [S, P, N], pairs [P, 2]. Returns k, c2w and the match cost before and after per scene."""
    k0, c2w0, uv, wts = (x.detach().double() for x in (k0, c2w0, uv, wts))
    S, V = c2w0.shape[:2]
    k = torch.cat([k0[:, :4], k0[:, 4:5].clamp(1e-3, 1 - 1e-3), k0[:, 5:6].clamp_min(1e-3)], dim=1)
    c2w = c2w0.clone()
    centres = c2w0[..., :3, 3]
    scale = (centres[:, 1:] - centres[:, :-1]).norm(dim=-1).mean(1).clamp_min(1e-6)[:, None, None, None]
    x = torch.zeros(S, 3 + 6 * V, dtype=k.dtype, device=k.device)      # total movement, for the prior
    prior = torch.cat([x.new_full((3,), 2 * prior_camera), x.new_full((6 * V,), 2 * prior_pose / V)])
    penalty = lambda y: 0.5 * (prior * y * y).sum(1)
    cost, H, g = _linearize(k, c2w, uv, wts, pairs, scale, robust_c, max_px)
    first, lam = cost.clone(), torch.full_like(cost, 1e-2)
    for _ in range(iterations):
        diagonal = torch.diagonal(H, dim1=1, dim2=2)
        A = H + torch.diag_embed(prior + lam[:, None] * diagonal + 1e-6)
        step = -torch.linalg.solve(A, (g + prior * x)[..., None])[..., 0]
        step = torch.nan_to_num(step, 0.0, 0.0, 0.0).clamp(-0.3, 0.3)
        k_new = _move_camera(k, step[:, :3])
        k_new = torch.cat([k_new[:, :4], k_new[:, 4:5].clamp(1e-3, 1 - 1e-3), k_new[:, 5:6].clamp(1e-3, 1e3)], dim=1)
        p = step[:, 3:].reshape(S, V, 6)
        c_new = _with_pose(_rotation_exp(p[..., :3]) @ c2w[..., :3, :3], c2w[..., :3, 3] + scale[:, 0] * p[..., 3:])
        cost_new, H_new, g_new = _linearize(k_new, c_new, uv, wts, pairs, scale, robust_c, max_px)
        better = cost_new + penalty(x + step) < cost + penalty(x)
        pick = lambda new, old: torch.where(better.reshape(-1, *[1] * (old.dim() - 1)), new, old)
        k, c2w, x, cost, H, g = pick(k_new, k), pick(c_new, c2w), pick(x + step, x), pick(cost_new, cost), pick(H_new, H), pick(g_new, g)
        lam = torch.where(better, lam / 4, lam * 5).clamp(1e-7, 1e6)
    return {"k": k, "c2w": c2w, "cost_before": first, "cost_after": cost}


def ray_loss(k, k_target, size, grid, mask=None):
    """Mean angle (rad, as the chord) between the rays of two EUCM cameras per scene. k [S, V, 6],
    k_target [S, 6], both in pixels, mask [S, size, size] keeps the pixels that hold an image."""
    S, V = k.shape[:2]
    at = (torch.arange(grid, device=k.device, dtype=k.dtype) + 0.5) * size / grid
    v, u = torch.meshgrid(at, at, indexing="ij")
    uv = torch.stack([u, v], dim=-1).reshape(1, 1, -1, 2).expand(S, V, -1, 2)
    d, seen = pixel_rays(k[:, :, None].expand(S, V, grid * grid, 6), "eucm", uv)
    t, seen_t = pixel_rays(k_target[:, None, None].to(k.dtype).expand(S, V, grid * grid, 6), "eucm", uv)
    w = (seen & seen_t).to(k.dtype)
    if mask is not None:
        w = w * mask[:, v.long(), u.long()].reshape(S, 1, -1).to(k.dtype)
    chord = torch.sqrt(((d - t.detach()) ** 2).sum(-1) + EPS)
    return (chord * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1.0)


def relative_pose_loss(c2w, target):
    """Mean angle (rad, as the chord) of the relative rotations plus that of the relative translation
    directions over all pairs of views, per scene. c2w, target [S, V, 4, 4]."""
    V = c2w.shape[1]
    i, j = torch.triu_indices(V, V, 1, device=c2w.device)

    def relative(p):
        R, t = p[..., :3, :3], p[..., :3, 3]
        d = torch.einsum("spji,spj->spi", R[:, i], t[:, j] - t[:, i])
        return R[:, i].transpose(-1, -2) @ R[:, j], d / torch.sqrt((d * d).sum(-1, keepdim=True) + EPS)

    R, t = relative(c2w)
    R_t, t_t = relative(target.detach().to(c2w.dtype))
    turn = torch.sqrt(((R - R_t) ** 2).sum((-1, -2)) / 2 + EPS)
    move = torch.sqrt(((t - t_t) ** 2).sum(-1) + EPS)
    return (turn + move).mean(1)


def self_refine_loss(result, batch, config: Optional[Mapping[str, Any]], camera_model: str, step: int):
    """Weighted ``total`` plus statistics, or None when the term is off or the batch has no matches."""
    cfg = self_refine_config(config)
    weights = float(cfg["weight_camera"]), float(cfg["weight_pose"])
    ramp = ramp_factor(cfg["ramp"], step)
    if max(weights) <= 0 or ramp <= 0 or "corr_uv" not in batch:
        return None
    if camera_model != "eucm":
        raise ValueError("training.self_refine needs model.camera_model eucm")
    size = result.image.shape[-1]
    with torch.autocast(device_type=batch["corr_uv"].device.type, enabled=False):
        c2w = result.c2w.float()
        S, V = c2w.shape[:2]
        k = result.fxfycxcy.float().reshape(S, V, -1)
        k = torch.cat([k[..., :4] * size, k[..., 4:]], dim=-1)
        wts = batch["corr_w"].float()
        out = refine_lm(k.mean(1), c2w, batch["corr_uv"], wts, batch["corr_pairs"][0].long(), int(cfg["iterations"]),
                        float(cfg["robust_c"]), float(cfg["max_px"]), float(cfg["prior_camera"]), float(cfg["prior_pose"]))
        use = ((wts > 0).sum((1, 2)) >= int(cfg["min_matches"])) & (out["cost_after"] <= float(cfg["max_cost"]))
        use = use & torch.isfinite(out["k"]).all(1) & torch.isfinite(out["c2w"]).all((1, 2, 3))
        k_t, c_t = torch.nan_to_num(out["k"]).float(), torch.nan_to_num(out["c2w"]).float()
        mask = batch["data_mask"][:, 0, 0] if "data_mask" in batch else None
        camera, pose = ray_loss(k, k_t, size, int(cfg["grid"]), mask), relative_pose_loss(c2w, c_t)
        u = use.to(camera.dtype)
        # over the batch, not over the used scenes: a batch with one label gets half the pull
        camera_mean, pose_mean = (camera * u).mean(), (pose * u).mean()
        return {
            "total": ramp * (weights[0] * camera_mean + weights[1] * pose_mean),
            "camera": camera_mean, "pose": pose_mean, "used": u.mean(),
            "cost_before": out["cost_before"].mean(), "cost_after": out["cost_after"].mean(),
        }
