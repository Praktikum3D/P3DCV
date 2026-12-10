"""The group's metrics: one definition of every number we compare, for every camera model.

Image (per target view, on the pixels the ground truth camera images, ``data_mask``):
    psnr, ssim                masked to the data mask (the black corners of a fisheye are not scored)
    psnr_full, ssim_full      on the whole frame
    lpips                     only if the ``lpips`` package is installed (it is not in the image)
    mask_fraction             share of pixels that were scored

Camera (per sample, the views share one camera):
    fov_gt_deg, fov_pred_deg, fov_err_deg   field of view across the width, |pred - gt|
    ray_err_deg, ray_err_median_deg         angle between the predicted and the true ray of a pixel,
                                            over pixels both cameras image (identity pose)
    pred_coverage                           share of the true camera's pixels the prediction images
    focal_rel_err                           |f_pred - f_gt| / f_gt (only meaningful for one model)

    The ray error compares the cameras as functions pixel -> ray, so it is meaningful between
    any two models (a pinhole prediction of a UCM camera is scored on the same scale as a UCM one).

Pose (per sample, over all view pairs, the E-RayZer protocol):
    RPA@5, RPA@15, RPA@30     share of pairs whose relative rotation AND translation direction are
                              within the threshold (erayzer_core/utils/camera_eval.py)
    rot_err_deg, trans_err_deg    mean over pairs
    AUC@30                    area under the accuracy curve of max(rot, trans) up to 30 degrees

SSIM is Wang et al. 2004 with an 11 x 11 Gaussian window, sigma 1.5, data range 1, reflection
padding, the same as erayzer_core/utils/image_metrics.py on alex-developer.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from erayzer_core.utils.camera_eval import (
    build_pair_index,
    closed_form_inverse_se3,
    rotation_angle_deg,
    translation_angle_deg,
)
from training.cameras import Camera, pixel_rays

# --- image ---------------------------------------------------------------------------------------


def _gaussian_window(window_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    line = torch.exp(-(coords**2) / (2.0 * sigma**2))
    line = line / line.sum()
    return line[:, None] * line[None, :]


def ssim_map(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0) -> torch.Tensor:
    """Per pixel SSIM of [n, c, h, w] batches, same shape as the inputs."""
    if pred.dtype not in (torch.float32, torch.float64):
        pred = pred.float()
    target = target.to(pred.dtype)
    channels = pred.shape[1]
    window = _gaussian_window(window_size, sigma, pred.device, pred.dtype)
    window = window.expand(channels, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    def blur(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), window, groups=channels)

    mu_p, mu_t = blur(pred), blur(target)
    var_p = blur(pred * pred) - mu_p * mu_p
    var_t = blur(target * target) - mu_t * mu_t
    cov = blur(pred * target) - mu_p * mu_t
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / ((mu_p * mu_p + mu_t * mu_t + c1) * (var_p + var_t + c2))


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x.flatten(1).mean(1)
    w = mask.to(x.dtype).expand_as(x)
    return (x * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1.0)


def psnr(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """PSNR per image [n] of [n, c, h, w] images in [0, 1]; mask [n, 1, h, w] restricts the MSE."""
    mse = _masked_mean((pred.float() - target.float()) ** 2, mask)
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def ssim(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _masked_mean(ssim_map(pred, target), mask)


_LPIPS = None


def _lpips_model(device):
    global _LPIPS
    if _LPIPS is None:
        try:
            import lpips  # type: ignore

            _LPIPS = lpips.LPIPS(net="vgg", verbose=False).eval()
        except Exception:
            _LPIPS = False
    if _LPIPS is False:
        return None
    return _LPIPS.to(device)


@torch.no_grad()
def image_metrics(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, with_lpips: bool = True) -> Dict[str, torch.Tensor]:
    """Per image metrics of [n, 3, h, w] renders against targets, each a tensor [n]."""
    pred = pred.float().clamp(0, 1)
    target = target.float()
    if mask is not None:
        mask = (mask.float() > 0.5).float()
        # The targets are black outside the data mask; a render is scored on the same pixels.
    out = {
        "psnr": psnr(pred, target, mask),
        "ssim": ssim(pred, target, mask),
        "psnr_full": psnr(pred, target),
        "ssim_full": ssim(pred, target),
        "mask_fraction": torch.ones(pred.shape[0], device=pred.device) if mask is None else mask.flatten(1).mean(1),
    }
    model = _lpips_model(pred.device) if with_lpips else None
    if model is not None:
        masked_pred = pred if mask is None else pred * mask + target * (1 - mask)
        out["lpips"] = model(masked_pred * 2 - 1, target * 2 - 1).flatten()
    return out


# --- camera --------------------------------------------------------------------------------------


@torch.no_grad()
def camera_metrics(gt: Camera, pred: Camera, grid: int = 128, pred_focal_norm: Optional[float] = None) -> Dict[str, float]:
    """Compare a predicted camera with the true one (see the module docstring).

    `pred_focal_norm` is the predicted focal length / width when it should be used as is rather
    than through `pred.fov_deg` (the two agree for cameras built with `Camera.from_focal`).
    """
    rays_gt, valid_gt = pixel_rays(gt, grid)
    rays_pred, valid_pred = pixel_rays(pred, grid, focal_norm=pred_focal_norm)
    both = valid_gt & valid_pred
    cos = (rays_gt * rays_pred).sum(-1).clamp(-1.0, 1.0)
    angles = torch.rad2deg(torch.acos(cos))[both]
    f_gt = gt.focal_norm
    f_pred = float(pred_focal_norm) if pred_focal_norm is not None else pred.focal_norm
    return {
        "fov_gt_deg": gt.fov_deg,
        "fov_pred_deg": pred.fov_deg,
        "fov_err_deg": abs(pred.fov_deg - gt.fov_deg),
        "ray_err_deg": float(angles.mean()) if angles.numel() else float("nan"),
        "ray_err_median_deg": float(angles.median()) if angles.numel() else float("nan"),
        "pred_coverage": float(both.sum()) / max(float(valid_gt.sum()), 1.0),
        "focal_rel_err": abs(f_pred - f_gt) / f_gt,
    }


# --- pose ----------------------------------------------------------------------------------------


@torch.no_grad()
def pose_metrics(gt_c2w: torch.Tensor, pred_c2w: torch.Tensor, thresholds=(5, 15, 30)) -> Dict[str, float]:
    """Relative pose errors over all view pairs of one sample, [v, 4, 4] each."""
    gt_c2w, pred_c2w = gt_c2w.double(), pred_c2w.double()
    i1, i2 = build_pair_index(gt_c2w.shape[0])
    gt_w2c, pred_w2c = torch.inverse(gt_c2w), torch.inverse(pred_c2w)
    rel_gt = torch.bmm(gt_w2c[i1], closed_form_inverse_se3(gt_w2c[i2]))
    rel_pred = torch.bmm(pred_w2c[i1], closed_form_inverse_se3(pred_w2c[i2]))
    r_err = rotation_angle_deg(rel_gt[:, :3, :3], rel_pred[:, :3, :3]).cpu().numpy()
    t_err = translation_angle_deg(rel_gt[:, :3, 3], rel_pred[:, :3, 3]).cpu().numpy()
    err = np.maximum(r_err, t_err)
    out = {f"RPA@{t}": float((err <= t).mean()) for t in thresholds}
    out["rot_err_deg"] = float(r_err.mean())
    out["trans_err_deg"] = float(t_err.mean())
    bins = np.arange(0, 31)
    out["AUC@30"] = float(np.mean([(err <= b).mean() for b in bins[1:]]))
    return out


def finite_mean(values) -> float:
    vals = [float(v) for v in values if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")
