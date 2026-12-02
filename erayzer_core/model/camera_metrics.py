"""[P3DCV-KB] Camera metrics for evaluate.py: ray-angle error and FOV error of
the predicted camera against the ground truth, per sample.

* Ray-angle error (degrees): mean angle between the unprojected predicted and
  GT rays in the camera frame (identity pose), over GT-valid pixels and inside
  result.target_mask when present. GT rays: pinhole family -> no radial
  coefficients, KB family -> gt_radial_coeffs.
* FOV error (degrees): |2 theta_e,pred - 2 theta_e,GT|, theta_e = incidence
  angle at the middle of the right image edge (normalised radius 0.5 / f).

The camera is shared by all views of a sequence; view 0 is evaluated.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
from easydict import EasyDict as edict
from einops import rearrange

from . import camera_head
from .erayzer import cam_info_to_plucker

CAMERA_FAMILY_NAMES = {0: "pinhole", 1: "kb"}
CAMERA_METRIC_KEYS = [
    "camera_family", "ray_err_deg", "fov_err_deg", "theta_e_deg", "theta_e_gt_deg", "f_px",
    "k_tilde1", "k_tilde2", "k_tilde3", "k_tilde4",
]


def _theta_e(f: torch.Tensor, radial_coeffs: Optional[torch.Tensor]) -> torch.Tensor:
    """Incidence angle at normalised radius 0.5 / f (pinhole if radial_coeffs is None)."""
    if radial_coeffs is None:
        return torch.atan(0.5 / f)
    return camera_head.kb_theta_at_radius(0.5 / f, radial_coeffs)


@torch.no_grad()
def camera_metrics(result: edict, batch: Dict[str, Any], target_image_info) -> List[Dict[str, float]]:
    """Per-sample camera metrics (see the module docstring). target_image_info has
    .height / .width (config.model.target_image)."""
    b = batch["image"].shape[0]
    width = int(target_image_info.width)
    device = result.fxfycxcy.device
    pred_f4 = rearrange(result.fxfycxcy.float(), "(b v) d -> b v d", b=b)[:, 0]          # [b, 4]
    pred_rc = result.get("radial_coeffs")
    if pred_rc is not None:
        pred_rc = rearrange(pred_rc.float(), "(b v) d -> b v d", b=b)[:, 0]               # [b, 4]
    gt_f4 = batch["fxfycxcy"].float().to(device)[:, 0]                                   # [b, 4]
    gt_rc = batch.get("gt_radial_coeffs")
    gt_rc = torch.zeros(b, 4, device=device) if gt_rc is None else gt_rc.float().to(device)[:, 0]
    family = batch.get("camera_family")
    family = torch.zeros(b, dtype=torch.long) if family is None else family.reshape(b, -1)[:, 0].cpu()
    mask = result.get("target_mask")
    eye = torch.eye(4, device=device)[None]

    rows = []
    for i in range(b):
        fam = int(family[i])
        gt_k = gt_rc[i : i + 1] if fam == 1 else None
        pred_k = None if pred_rc is None else pred_rc[i : i + 1]
        rays_pred, valid_pred = cam_info_to_plucker(
            eye, pred_f4[i : i + 1], target_image_info, normalized=True, return_moment=False,
            radial_coeffs=pred_k, return_valid_mask=True,
        )
        rays_gt, valid_gt = cam_info_to_plucker(
            eye, gt_f4[i : i + 1], target_image_info, normalized=True, return_moment=False,
            radial_coeffs=gt_k, return_valid_mask=True,
        )
        valid = valid_gt[0, 0]
        if mask is not None:
            valid = valid & mask[i, 0, 0].to(valid.device)
        cos = (rays_pred[0, 3:] * rays_gt[0, 3:]).sum(dim=0).clamp(-1.0, 1.0)
        angle = torch.rad2deg(torch.acos(cos))
        ray_err = float(angle[valid].mean()) if bool(valid.any()) else float("nan")

        theta_gt = float(_theta_e(gt_f4[i, 0:1], gt_k))
        if result.get("theta_e") is not None:
            theta_pred = float(result.theta_e[i])
            k_tilde = [float(x) for x in result.k_tilde[i]]
        else:
            theta_pred = float(_theta_e(pred_f4[i, 0:1], None))
            k_tilde = [float("nan")] * 4
        rows.append(
            {
                "camera_family": fam,
                "ray_err_deg": ray_err,
                "fov_err_deg": abs(2.0 * math.degrees(theta_pred) - 2.0 * math.degrees(theta_gt)),
                "theta_e_deg": math.degrees(theta_pred),
                "theta_e_gt_deg": math.degrees(theta_gt),
                "f_px": float(pred_f4[i, 0]) * width,
                **{f"k_tilde{j + 1}": k_tilde[j] for j in range(4)},
                # for the optional psi plot
                "_pred": (float(pred_f4[i, 0]), None if pred_k is None else pred_k[0].tolist()),
                "_gt": (float(gt_f4[i, 0]), None if gt_k is None else gt_k[0].tolist()),
            }
        )
    return rows


def save_psi_plot(row: Dict[str, Any], path: str) -> bool:
    """Plot the normalised image radius r(theta) = f psi(theta) of the predicted and
    the GT camera (pinhole: f tan(theta)). Returns False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    theta = torch.linspace(0.0, math.radians(110.0), 200)

    def curve(f, k):
        if k is None:
            t = theta.clamp(max=math.radians(85.0))
            return f * torch.tan(t), t
        return f * camera_head.camera_utils.kb_psi(theta, torch.tensor(k)), theta

    fig, ax = plt.subplots(figsize=(4, 3))
    for (f, k), label in [(row["_pred"], "predicted"), (row["_gt"], "ground truth")]:
        r, t = curve(f, k)
        ax.plot(torch.rad2deg(t).numpy(), r.numpy(), label=label)
    ax.axhline(0.5, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("theta (deg)")
    ax.set_ylabel("radius / image width")
    ax.set_ylim(0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


def family_averages(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Mean of the camera metrics per camera family name."""
    out: Dict[str, Dict[str, float]] = {}
    for fam in sorted({int(r["camera_family"]) for r in rows}):
        sel = [r for r in rows if int(r["camera_family"]) == fam]
        name = CAMERA_FAMILY_NAMES.get(fam, str(fam))
        out[name] = {
            key: float(torch.tensor([float(r[key]) for r in sel]).nanmean())
            for key in CAMERA_METRIC_KEYS
            if key != "camera_family"
        }
        out[name]["count"] = len(sel)
    return out
