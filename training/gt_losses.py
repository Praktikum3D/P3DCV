"""[P3DCV-GT] Supervised losses on the ground truth of the TartanAir camera augmentation.

The group loader resamples every TartanAir fisheye frame to a random camera (fisheye, KB, UCM,
pinhole), so the true camera of every training sample is known exactly, and TartanAir has exact
poses. This module turns that ground truth into losses, used as a FIRST TRAINING STAGE: full
weight at the start, faded out by a schedule, after which training is self-supervised again
(photometric loss only), as in kb-group-full.

Terms (training.gt_losses.<name>.weight, all x the common schedule):
  * ``ray``: per-pixel camera ray error. Predicted and GT unit rays in the camera frame on a
    regular grid (``ray_grid`` x ``ray_grid`` pixels), chord |d_pred - d_gt| (= 2 sin(angle / 2),
    well-behaved gradient at 0), averaged over pixels the GT camera images. This is the full
    camera (FOV and distortion) in one term, for every camera model including UCM and pinhole.
  * ``fov``: |theta_e,pred - theta_e,gt| in radians (half the horizontal FOV), directly on the
    KB head's FOV parameter.
  * ``pose_rot``: relative rotation of every view pair, chord |R_pred,ij - R_gt,ij|_F / (2 sqrt 2).
  * ``pose_trans``: relative translation direction of every view pair in the first camera's
    frame, chord between unit vectors (scale free: E-RayZer's poses have their own scale).
    Pairs whose GT baseline is below ``min_baseline`` are skipped.

Only samples whose ``source`` is in ``sources`` get these losses (default: the TartanAir
sources, whose ground truth is exact; DL3DV poses come from COLMAP). Everything in float32.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
from easydict import EasyDict as edict

from erayzer_core.utils import camera_utils

DEFAULT_SOURCES = ("tartanair_fish", "tartanair_front")


def schedule_value(schedule: Optional[Sequence[Sequence[float]]], step: int) -> float:
    """Piecewise-linear multiplier from [[step, value], ...] (constant outside). None -> 1."""
    if not schedule:
        return 1.0
    pts = sorted((float(s), float(v)) for s, v in schedule)
    if step <= pts[0][0]:
        return pts[0][1]
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if step <= s1:
            return v0 + (v1 - v0) * (step - s0) / max(s1 - s0, 1e-9)
    return pts[-1][1]


def camera_rays(fxfycxcy: torch.Tensor, radial_coeffs: Optional[torch.Tensor], grid: int, width: int, height: int):
    """Unit rays in the camera frame on a grid x grid lattice of pixel centres.
    fxfycxcy [B, 4] normalised, radial_coeffs [B, 4] (KB) or None (pinhole).
    -> rays [B, grid*grid, 3], valid [B, grid*grid], uv [grid*grid, 2]."""
    device = fxfycxcy.device
    us = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) * (width / grid)
    vs = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) * (height / grid)
    vv, uu = torch.meshgrid(vs, us, indexing="ij")
    uv = torch.stack([uu.reshape(-1), vv.reshape(-1)], dim=-1)
    x = (uv[None, :, 0] - fxfycxcy[:, 2:3] * width) / (fxfycxcy[:, 0:1] * width)
    y = (uv[None, :, 1] - fxfycxcy[:, 3:4] * height) / (fxfycxcy[:, 1:2] * height)
    if radial_coeffs is None:
        d = torch.stack([x, y, torch.ones_like(x)], dim=-1)
        d = d / d.norm(dim=-1, keepdim=True)
        valid = torch.ones_like(x, dtype=torch.bool)
    else:
        d, valid = camera_utils.kb_unproject(torch.stack([x, y], dim=-1), radial_coeffs[:, None, :])
    return d, valid, uv


def _source_mask(batch: Mapping[str, Any], b: int, sources: Sequence[str], device) -> torch.Tensor:
    src = batch.get("source")
    if src is None:
        return torch.ones(b, device=device)
    if isinstance(src, str):
        src = [src] * b
    return torch.tensor([1.0 if str(s) in sources else 0.0 for s in src], device=device)


def gt_losses(result: edict, batch: Mapping[str, Any], cfg: Mapping[str, Any], width: int, height: int) -> Dict[str, torch.Tensor]:
    """{"ray", "fov", "pose_rot", "pose_trans", "n_samples"} float32 scalars (0 without GT)."""
    c2w = result.c2w.float()
    b, v = c2w.shape[:2]
    device = c2w.device
    zero = torch.zeros((), device=device)
    out = {"ray": zero, "fov": zero, "pose_rot": zero, "pose_trans": zero, "n_samples": zero}
    sel = _source_mask(batch, b, tuple(cfg.get("sources", DEFAULT_SOURCES)), device)
    if float(sel.sum()) == 0 or "fxfycxcy" not in batch:
        return out
    out["n_samples"] = sel.sum()
    nsel = sel.sum()

    # --- camera: rays on a grid (view 0; one camera per sequence) ----------------------------
    pred_f4 = result.fxfycxcy.float().reshape(b, v, 4)[:, 0]
    pred_rc = result.get("radial_coeffs")
    pred_rc = None if pred_rc is None else pred_rc.float().reshape(b, v, 4)[:, 0]
    gt_f4 = batch["fxfycxcy"].float().to(device)[:, 0]
    gt_rc = batch.get("gt_radial_coeffs")
    gt_rc = torch.zeros(b, 4, device=device) if gt_rc is None else gt_rc.float().to(device)[:, 0]
    family = batch.get("camera_family")
    family = torch.ones(b, dtype=torch.long, device=device) if family is None else family.reshape(b, -1)[:, 0].to(device)
    grid = int(cfg.get("ray_grid", 32))
    d_pred, ok_pred, uv = camera_rays(pred_f4, pred_rc, grid, width, height)
    d_kb, ok_kb, _ = camera_rays(gt_f4, gt_rc, grid, width, height)
    d_pin, ok_pin, _ = camera_rays(gt_f4, None, grid, width, height)
    is_kb = (family == 1)[:, None]
    d_gt = torch.where(is_kb[..., None], d_kb, d_pin)
    ok = torch.where(is_kb, ok_kb, ok_pin) & ok_pred
    mask = batch.get("data_mask")
    if torch.is_tensor(mask):
        m = mask.to(device)[:, 0, 0]                                     # [b, H, W]
        px = uv.long()
        ok = ok & (m[:, px[:, 1].clamp(0, height - 1), px[:, 0].clamp(0, width - 1)] > 0.5)
    chord = (d_pred - d_gt).norm(dim=-1)                                  # [b, n]
    w = ok.float() * sel[:, None]
    out["ray"] = (chord * w).sum() / w.sum().clamp_min(1.0)
    with torch.no_grad():
        ang = torch.rad2deg(2 * torch.asin((chord / 2).clamp(0, 1)))
        out["ray_err_deg"] = (ang * w).sum() / w.sum().clamp_min(1.0)

    # --- FOV: theta_e ------------------------------------------------------------------------
    theta = result.get("theta_e")
    fov = batch.get("camera_fov_deg")
    if theta is not None and torch.is_tensor(fov):
        theta_gt = torch.deg2rad(fov.float().to(device).reshape(-1)) / 2.0
        out["fov"] = ((theta.float().reshape(-1) - theta_gt).abs() * sel).sum() / nsel

    # --- poses: relative rotation and translation direction of every pair ---------------------
    if "c2w" in batch:
        gt = batch["c2w"].float().to(device)
        ii, jj = torch.triu_indices(v, v, offset=1, device=device)
        R_p, R_g = c2w[:, :, :3, :3], gt[:, :, :3, :3]
        rel_p = R_p[:, ii].transpose(-1, -2) @ R_p[:, jj]                   # [b, pairs, 3, 3]
        rel_g = R_g[:, ii].transpose(-1, -2) @ R_g[:, jj]
        rot = (rel_p - rel_g).flatten(-2).norm(dim=-1) / (2 * math.sqrt(2))
        out["pose_rot"] = (rot.mean(-1) * sel).sum() / nsel
        t_p = (R_p[:, ii].transpose(-1, -2) @ (c2w[:, jj, :3, 3] - c2w[:, ii, :3, 3])[..., None])[..., 0]
        t_g = (R_g[:, ii].transpose(-1, -2) @ (gt[:, jj, :3, 3] - gt[:, ii, :3, 3])[..., None])[..., 0]
        ok_t = (t_g.norm(dim=-1) > float(cfg.get("min_baseline", 1e-3))).float() * sel[:, None]
        tdir = (t_p / t_p.norm(dim=-1, keepdim=True).clamp_min(1e-8) - t_g / t_g.norm(dim=-1, keepdim=True).clamp_min(1e-8)).norm(dim=-1)
        out["pose_trans"] = (tdir * ok_t).sum() / ok_t.sum().clamp_min(1.0)
    return out
