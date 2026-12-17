"""[P3DCV-WANDB] Optional Weights & Biases logging for train.py, rank 0 only.

Config block (see config/erayzer_train_kb_curriculum.yaml):
    training.wandb: {enabled, project, entity, run_name, image_every, tags, mode,
                     verbose, system_metrics}
The API key is never read from the config: wandb takes it from the
WANDB_API_KEY environment variable (set by the slurm/train_*.sh scripts from
~/.config/wandb/api_key). Without a key, or if wandb is missing, training goes
on with a warning. WANDB_MODE=disabled / offline also work.
"""

from __future__ import annotations

import math
import os
import uuid
from typing import Any, Dict

import torch
import torch.nn.functional as F
from easydict import EasyDict as edict


def _to_plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    return value


def init_wandb(config: edict, checkpoint_dir: str, rank: int):
    cfg = config.training.get("wandb", None) or {}
    if rank != 0 or not bool(cfg.get("enabled", False)):
        return None
    try:
        import wandb
    except ImportError:
        print("WARNING: training.wandb.enabled but wandb is not installed, not logging")
        return None
    mode = cfg.get("mode") or os.environ.get("WANDB_MODE") or "online"
    if mode == "online" and not os.environ.get("WANDB_API_KEY") and not os.path.exists(
        os.path.expanduser("~/.netrc")
    ):
        print("WARNING: no WANDB_API_KEY found, W&B logs offline into the checkpoint folder")
        mode = "offline"
    # Resume the same W&B run when the job continues in the same checkpoint folder.
    id_file = os.path.join(checkpoint_dir, "wandb_run_id.txt")
    if os.path.exists(id_file):
        with open(id_file, "r", encoding="utf-8") as handle:
            run_id = handle.read().strip()
    else:
        run_id = uuid.uuid4().hex[:8]
        with open(id_file, "w", encoding="utf-8") as handle:
            handle.write(run_id)
    try:
        run = wandb.init(
            project=cfg.get("project") or os.environ.get("WANDB_PROJECT") or "p3dcv-erayzer",
            entity=cfg.get("entity") or os.environ.get("WANDB_ENTITY") or None,
            name=cfg.get("run_name") or os.path.basename(os.path.normpath(checkpoint_dir)),
            id=run_id,
            resume="allow",
            dir=checkpoint_dir,
            mode=mode,
            tags=list(cfg.get("tags", []) or []),
            config=_to_plain(config),
            settings=_wandb_settings(wandb, cfg),
        )
    except Exception as exc:  # never kill a training job because of logging
        print(f"WARNING: wandb.init failed ({exc}), not logging")
        return None
    print(f"W&B run: {getattr(run, 'url', None) or run_id} (mode={mode})")
    return run


# Only these charts are sent to W&B unless training.wandb.verbose is true;
# validation keys val/<level>/.../<metric> are kept for the metrics in WANDB_KEEP_VAL.
WANDB_KEEP = {
    "train/loss", "train/psnr", "train/lr", "train/grad_norm",
    "train/curriculum_stage", "train/view_angle_max_deg",
    "camera/theta_e_deg", "camera/theta_e_gt_deg", "camera/theta_e_abs_err_deg",
    "camera/fisheye/theta_e_deg", "camera/fisheye/theta_e_abs_err_deg",
    "camera/pinhole/theta_e_deg", "camera/pinhole/theta_e_abs_err_deg",
    "images/target_top_render_bottom_bright",
    # [P3DCV-PLUCKER] / [P3DCV-GT]
    "loss/geo_plucker_reciprocal", "loss/geo_ray_distance", "loss/geo_corr_count",
    "loss/geo_reciprocal_deg_median", "loss/geo_line_distance", "loss/geo_reprojection", "loss/geo_reprojection_px_median", "loss/geo_line_distance_median", "loss/geo_line_distance_count", "loss/gt_ray", "loss/gt_pose_rot", "loss/gt_pose_trans",
    "loss/gt_fov", "loss/gt_weight", "loss/gt_ray_err_deg",
}
WANDB_KEEP_VAL = {"psnr", "ssim", "RPA@15", "fov_err_deg", "ray_err_deg"}  # [P3DCV-GROUP] + ray_err_deg


def wandb_filter(log: Dict[str, Any], config: edict) -> Dict[str, Any]:
    """[P3DCV-WANDB] Keep the important charts only (see WANDB_KEEP)."""
    if bool((config.training.get("wandb", None) or {}).get("verbose", False)):
        return log
    out = {}
    for key, value in log.items():
        if key in WANDB_KEEP or key.startswith("val_images/") or key.startswith("val/best_"):
            out[key] = value
        elif key.startswith(("val/", "val_by_model/")) and key.rsplit("/", 1)[-1] in WANDB_KEEP_VAL:
            out[key] = value
    return out


def _wandb_settings(wandb, cfg):
    """[P3DCV-WANDB] No GPU/CPU/disk/network charts and no machine metadata unless
    training.wandb.system_metrics is true (the setting name changed across versions)."""
    if bool(cfg.get("system_metrics", False)):
        return None
    for kwargs in ({"x_disable_stats": True, "x_disable_meta": True}, {"_disable_stats": True, "_disable_meta": True}):
        try:
            return wandb.Settings(**kwargs)
        except Exception:
            continue
    return None


def _to_uint8_image(chw: torch.Tensor):
    """[3, h, w] float in [0, 1] -> [h, w, 3] uint8. wandb.Image only casts float
    arrays to uint8 (no x255), so floats in [0, 1] would come out black."""
    return (chw.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()


def _gt_theta_e(batch: Dict[str, torch.Tensor]):
    """Ground-truth theta_e (radians) per sample from the dataset's fxfycxcy and
    camera_family: equidistant fisheye psi = theta -> 0.5 / fx; pinhole
    psi = tan(theta) -> atan(0.5 / fx). fx is normalised by the width."""
    fov = batch.get("camera_fov_deg")
    if torch.is_tensor(fov):  # [P3DCV-GROUP] the group loader knows the true field of view
        return torch.deg2rad(fov.float().reshape(-1)) / 2.0
    fxfycxcy, family = batch.get("fxfycxcy"), batch.get("camera_family")
    if not torch.is_tensor(fxfycxcy) or not torch.is_tensor(family):
        return None
    fx = fxfycxcy[:, 0, 0].float()
    family = family.reshape(family.shape[0], -1)[:, 0].to(fx.device)
    return torch.where(family == 1, 0.5 / fx, torch.atan(0.5 / fx))


def wandb_log_step(
    run, step: int, metrics: edict, result: edict, batch: Dict[str, torch.Tensor], lr: float,
    grad_norm: float, param_update_step: int, elapsed: float, config: edict, extra: Dict[str, Any] = None,
) -> None:
    if run is None:
        return
    log = {
        **(extra or {}),
        "train/loss": float(metrics.loss),
        "train/mse": float(metrics.mse),
        "train/l1": float(metrics.l1),
        "train/perceptual": float(metrics.perceptual),
        "train/psnr": float(metrics.psnr),
        # [P3DCV-PLUCKER] / [P3DCV-GT] extra loss terms: every metric named geo_* or gt_*
        **{f"loss/{k}": float(val) for k, val in metrics.items() if k.startswith(("geo_", "gt_"))},
        "train/lr": lr,
        "train/param_update_step": param_update_step,
        "time/elapsed_s": elapsed,
    }
    if math.isfinite(grad_norm):
        log["train/grad_norm"] = grad_norm
    if result.get("theta_e") is not None:  # [P3DCV-KB] predicted camera
        width = batch["image"].shape[-1]
        theta = result.theta_e.detach().float().reshape(-1)
        log["camera/theta_e_deg"] = math.degrees(float(theta.mean()))
        log["camera/f_px"] = float(result.camera_f.detach().float().mean()) * width
        for i, kt in enumerate(result.k_tilde.detach().float().reshape(-1, 4).mean(dim=0).tolist(), start=1):
            log[f"camera/k_tilde{i}"] = kt
        if "cam_mono" in metrics:
            log["camera/reg_mono"] = float(metrics.cam_mono)
            log["camera/reg_prior"] = float(metrics.cam_prior)
            log["camera/reg_prior_weight"] = float(metrics.cam_prior_weight)
        gt = _gt_theta_e(batch)
        if gt is not None and len(gt) == len(theta):
            gt = gt.to(theta.device)
            log["camera/theta_e_gt_deg"] = math.degrees(float(gt.mean()))
            log["camera/theta_e_abs_err_deg"] = math.degrees(float((theta - gt).abs().mean()))
            # [P3DCV-WANDB] per camera family: a batch mixes fisheye and pinhole
            # samples, so the overall mean jumps with the batch composition
            fam = batch.get("camera_family")
            if torch.is_tensor(fam):
                fam = fam.reshape(fam.shape[0], -1)[:, 0].to(theta.device)
                for value, label in ((1, "fisheye"), (0, "pinhole")):
                    sel = fam == value
                    if bool(sel.any()):
                        log[f"camera/{label}/theta_e_deg"] = math.degrees(float(theta[sel].mean()))
                        log[f"camera/{label}/theta_e_abs_err_deg"] = math.degrees(float((theta[sel] - gt[sel]).abs().mean()))
    image_every = int((config.training.get("wandb", None) or {}).get("image_every", 0) or 0)
    if image_every > 0 and (step == 1 or step % image_every == 0):
        try:
            import wandb

            render = result.render[0].detach().float().clamp(0, 1).cpu()  # [v, 3, h, w]
            target = result.get("target_image", batch["image"])[0].detach().float().cpu()
            if target.shape[-2:] != render.shape[-2:]:
                target = F.interpolate(target, size=render.shape[-2:], mode="bilinear", align_corners=False)
            grid = torch.cat([torch.cat(list(target), dim=-1), torch.cat(list(render), dim=-1)], dim=-2)
            log["images/target_top_render_bottom"] = wandb.Image(
                _to_uint8_image(grid), caption=f"step {step}: target (top), render (bottom)"
            )
            # Same grid, contrast-stretched (1st..99th percentile of the non-black
            # pixels, shared by target and render) so that dark scenes are visible.
            lit = grid[grid > 0.01]
            if lit.numel() > 100:
                sample = lit[torch.randperm(lit.numel())[:200000]]
                lo, hi = torch.quantile(sample, 0.01), torch.quantile(sample, 0.99)
                bright = ((grid - lo) / (hi - lo).clamp_min(1e-3)).clamp(0, 1)
                log["images/target_top_render_bottom_bright"] = wandb.Image(
                    _to_uint8_image(bright), caption=f"step {step}: brightened, target (top), render (bottom)"
                )
        except Exception as exc:
            print(f"WARNING: could not log images to W&B ({exc})")
    try:
        run.log(wandb_filter(log, config), step=step)
    except Exception as exc:
        print(f"WARNING: wandb log failed ({exc})")
