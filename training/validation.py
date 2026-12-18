"""[P3DCV-CURRICULUM] Validation during training on held-out trajectories.

Called by train.py every `validation.every` steps (and at step 0 if
`validation.at_start`). One deterministic set of samples per level (see
training.datasets.build_validation_datasets), so the curves of different steps
and runs are comparable. Per level it reports, averaged over the samples:

* psnr, ssim, mse: target views, over the valid pixels (result.target_mask);
* loss: the training loss (compute_loss);
* RPA@5 / RPA@15 / RPA@30: relative pose accuracy of the predicted poses;
* ray_err_deg, fov_err_deg, theta_e_deg, theta_e_gt_deg: camera metrics
  (erayzer_core/model/camera_metrics.py, kb mode and pinhole mode).

[P3DCV-GROUP] With the group loader (dataset tartanair_cameras / dl3dv_cameras) the numbers come
from evaluation.group_test.score_batch, i.e. erayzer_core/utils/metrics.py, the same code as the
group test: psnr / ssim on data_mask, fov_err_deg, ray_err_deg, RPA, AUC@30, plus per true camera
model under val_by_model/<level>/<model>/<metric>. Older datasets keep the metrics below.

Runs on rank 0 only, on the unwrapped model, in eval mode, without gradients,
with the fixed (not random) input / target split.
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from erayzer_core.model.camera_metrics import camera_metrics
from evaluation.adapters import prediction_from_result  # [P3DCV-GROUP]
from evaluation.group_test import score_batch  # [P3DCV-GROUP]
from training.camera_dataset import CameraTartanAirDataset  # [P3DCV-GROUP]
from erayzer_core.utils.camera_eval import evaluate_camera_pose_metrics


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2.0
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]  # [1, 1, k, k]


def ssim_map(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """SSIM map (Wang et al. 2004, 11x11 Gaussian, images in [0, 1]) of
    [n, c, h, w] images, averaged over channels: [n, 1, h, w]."""
    c = pred.shape[1]
    win = _gaussian_window(device=pred.device).expand(c, 1, -1, -1)
    pad = win.shape[-1] // 2

    def filt(x):
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), win, groups=c)

    mu_x, mu_y = filt(pred), filt(target)
    sxx = filt(pred * pred) - mu_x**2
    syy = filt(target * target) - mu_y**2
    sxy = filt(pred * target) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s.mean(dim=1, keepdim=True)


def _image_metrics(result, batch) -> Dict[str, torch.Tensor]:
    """Per-sample mse / psnr / ssim over the valid pixels, each [b]."""
    pred = result.render.float().clamp(0.0, 1.0)
    target = result.get("target_image", batch["image"]).float()
    b, v = pred.shape[:2]
    if target.shape[-2:] != pred.shape[-2:]:
        target = F.interpolate(
            target.reshape(b * v, *target.shape[2:]), size=pred.shape[-2:], mode="bilinear", align_corners=False
        ).reshape(b, v, target.shape[2], *pred.shape[-2:])
    mask = result.get("target_mask")
    if mask is None:
        mask = torch.ones(b, v, 1, *pred.shape[-2:], dtype=torch.bool, device=pred.device)
    elif mask.shape[-2:] != pred.shape[-2:]:
        mask = F.interpolate(
            mask.reshape(b * v, 1, *mask.shape[-2:]).float(), size=pred.shape[-2:], mode="nearest"
        ).reshape(b, v, 1, *pred.shape[-2:]) > 0.5
    m = mask.float()
    count = m.flatten(2).sum(dim=2).clamp_min(1.0)  # [b, v]
    mse = ((pred - target).pow(2) * m).flatten(2).sum(dim=2) / (count * pred.shape[2])
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-10))
    ssim = ssim_map(pred.reshape(b * v, *pred.shape[2:]), target.reshape(b * v, *target.shape[2:]))
    ssim = (ssim.reshape(b, v, 1, *pred.shape[-2:]) * m).flatten(2).sum(dim=2) / count
    return {"mse": mse.mean(dim=1), "psnr": psnr.mean(dim=1), "ssim": ssim.mean(dim=1)}


def _bright_grid(result, batch) -> np.ndarray:
    """Targets (top) and renders (bottom) of sample 0, contrast-stretched."""
    render = result.render[0].detach().float().clamp(0, 1).cpu()
    target = result.get("target_image", batch["image"])[0].detach().float().cpu()
    if target.shape[-2:] != render.shape[-2:]:
        target = F.interpolate(target, size=render.shape[-2:], mode="bilinear", align_corners=False)
    grid = torch.cat([torch.cat(list(target), dim=-1), torch.cat(list(render), dim=-1)], dim=-2)
    lit = grid[grid > 0.01]
    if lit.numel() > 100:
        sample = lit[torch.randperm(lit.numel())[:200000]]
        lo, hi = torch.quantile(sample, 0.01), torch.quantile(sample, 0.99)
        grid = ((grid - lo) / (hi - lo).clamp_min(1e-3)).clamp(0, 1)
    # uint8: wandb.Image casts float arrays to uint8 without x255 (all black)
    return (grid.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    val_sets: Dict[str, Dataset],
    config,
    device: torch.device,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
    loss_fn: Optional[Callable] = None,
    step: int = 0,
) -> Dict[str, Any]:
    """Returns {"val/<level>/<metric>": value, ..., "_images": {level: grid}}."""
    validation = config.get("validation", None) or {}
    max_samples = int(validation.get("max_samples", 32))
    module = model.module if hasattr(model, "module") else model
    was_training = module.training
    old_random_index = getattr(module, "random_index", None)
    module.eval()
    if old_random_index is not None:
        module.random_index = False  # same input / target split for every validation
    out: Dict[str, Any] = {"_images": {}}
    start = time.time()
    try:
        for level, dataset in val_sets.items():
            n = min(len(dataset), max_samples)
            indices = list(range(n))
            if isinstance(dataset, CameraTartanAirDataset):
                # [P3DCV-GROUP] spread over the whole val split: its samples come trajectory by
                # trajectory, so the first n would all be from the first environment
                indices = sorted({int(round(x)) for x in np.linspace(0, len(dataset) - 1, n)})
            loader = DataLoader(
                Subset(dataset, indices),
                batch_size=int(validation.get("batch_size", 1)),
                shuffle=False,
                num_workers=int(validation.get("num_workers", 2)),
                pin_memory=torch.cuda.is_available(),
            )
            rows: List[Dict[str, float]] = []
            for batch_idx, batch in enumerate(loader):
                batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
                ctx = (
                    torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled)
                    if device.type == "cuda"
                    else nullcontext()
                )
                with ctx:
                    result = module(batch, iter=step)
                    loss = loss_fn(result, batch, step) if loss_fn is not None else None
                if "camera_model" in batch:
                    # [P3DCV-GROUP] group loader: the team's metrics, exactly as the group test
                    # computes them (masked psnr / ssim, fov / ray error, RPA, AUC@30)
                    group_rows = score_batch(
                        batch, prediction_from_result(result, batch, "pinhole"),
                        ray_grid=int(validation.get("ray_grid", 64)), with_lpips=False,
                    )
                    no_ray = no_ray_share(result, batch)
                    for i, row in enumerate(group_rows):
                        keep = {k: float(v) for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                        if loss is not None:
                            keep["loss"] = float(loss.loss)
                        if result.get("theta_e") is not None:
                            keep["theta_e_deg"] = math.degrees(float(result.theta_e[i]))
                        keep["no_ray"], keep["folded"] = no_ray[i], float(no_ray[i] > 1e-3)
                        keep["theta_e_gt_deg"] = float(row["fov_gt_deg"]) / 2.0
                        keep["_gt_model"] = row["gt_model"]
                        rows.append(keep)
                    if batch_idx == 0:
                        out["_images"][level] = _bright_grid(result, batch)
                    continue
                img = _image_metrics(result, batch)
                cams = camera_metrics(result, batch, config.model.target_image)
                for i in range(batch["image"].shape[0]):
                    row = {k: float(v[i]) for k, v in img.items()}
                    if loss is not None:
                        row["loss"] = float(loss.loss)
                    if result.get("c2w") is not None:
                        row.update(
                            {k: float(v) for k, v in evaluate_camera_pose_metrics(
                                batch["c2w"][i].float(), result.c2w[i].float()
                            ).items()}
                        )
                    for key in ("ray_err_deg", "fov_err_deg", "theta_e_deg", "theta_e_gt_deg"):
                        row[key] = float(cams[i][key])
                    rows.append(row)
                if batch_idx == 0:
                    out["_images"][level] = _bright_grid(result, batch)
            for key in sorted({k for r in rows for k in r if not k.startswith("_")}):
                values = [r[key] for r in rows if key in r and math.isfinite(r[key])]
                if values:
                    out[f"val/{level}/{key}"] = float(np.mean(values))
            out[f"val/{level}/num_samples"] = len(rows)
            # [P3DCV-GROUP] the same means per true camera model (W&B: val_by_model/<level>/<model>/...)
            for model in sorted({r["_gt_model"] for r in rows if "_gt_model" in r}):
                sel = [r for r in rows if r.get("_gt_model") == model]
                for key in ("psnr", "ssim", "fov_err_deg", "ray_err_deg", "RPA@5", "AUC@30"):
                    values = [r[key] for r in sel if key in r and math.isfinite(r[key])]
                    if values:
                        out[f"val_by_model/{level}/{model}/{key}"] = float(np.mean(values))
                out[f"val_by_model/{level}/{model}/num_samples"] = len(sel)
    finally:
        if old_random_index is not None:
            module.random_index = old_random_index
        module.train(was_training)
    out["val/time_s"] = time.time() - start
    return out


def no_ray_share(result, batch) -> List[float]:
    """[P3DCV-3DGEER] Per sample: share of the real target pixels for which the predicted KB camera has no ray (its
    curve folds inside the image). The renderers leave them white."""
    b = batch["image"].shape[0]
    mask = result.get("target_mask")
    if mask is None or batch.get("data_mask") is None:
        return [0.0] * b
    idx = result["target_idx"].reshape(b, -1).long()
    given = torch.stack([batch["data_mask"][i][idx[i]] > 0.5 for i in range(b)]).reshape(mask.shape)
    return [float(1 - (mask[i] & given[i]).sum() / given[i].sum().clamp_min(1)) for i in range(b)]


def format_validation(step: int, metrics: Dict[str, Any]) -> str:
    levels = sorted({k.split("/")[1] if k.count("/") == 2 else "/".join(k.split("/")[1:-1])
                     for k in metrics if k.startswith("val/") and k.count("/") >= 2})
    lines = [f"validation at step {step} ({metrics.get('val/time_s', 0.0):.0f}s):"]
    for level in levels:
        p = f"val/{level}/"
        parts = []
        for key, fmt in (("psnr", "{:.2f}"), ("ssim", "{:.3f}"), ("RPA@5", "{:.3f}"), ("RPA@15", "{:.3f}"),
                         ("ray_err_deg", "{:.2f}"), ("theta_e_deg", "{:.1f}"), ("theta_e_gt_deg", "{:.1f}"),
                         ("no_ray", "{:.3f}"), ("folded", "{:.2f}"),
                         ("num_samples", "{:.0f}")):
            if p + key in metrics:
                parts.append(f"{key}=" + fmt.format(metrics[p + key]))
        lines.append(f"  {level}: " + " ".join(parts))
    return "\n".join(lines)
