"""Benchmark fisheye-to-pinhole remapping and black-border masking with pretrained E-RayZer.

Evaluates pretrained E-RayZer (pinhole head) on the fisheye subsets of test_set_v1
using the team's 5-input / 5-target protocol (inputs [0, 2, 4, 6, 9], targets [1, 3, 5, 7, 8]).
Measures masked/unmasked PSNR & SSIM, relative pose accuracy (RPA@5/15/30),
and saves side-by-side renders for qualitative comparison.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from easydict import EasyDict as edict  # noqa: E402
from einops import rearrange  # noqa: E402
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import erayzer_core  # noqa: E402,F401
from erayzer_core.utils.camera_eval import (  # noqa: E402
    build_pair_index,
    calculate_rpa,
    closed_form_inverse_se3,
    rotation_angle_deg,
    translation_angle_deg,
)

METHODS = [
    ("raw_fisheye", "Raw Fisheye (195 deg)"),
    ("raw_fisheye_mask_gs", "Raw Fisheye + Corner GS Mask"),
    ("pinhole_90", "Single Pinhole (90 deg)"),
    ("pinhole_120", "Single Pinhole (120 deg)"),
    ("pinhole_140", "Single Pinhole (140 deg)"),
    ("partial_rect_150", "Partial Rect. (lam=0.75, 150 deg)"),
    ("stereographic_165", "Stereographic (lam=0.5, 165 deg)"),
    ("stereographic_165_mask_gs", "Stereographic + Corner GS Mask"),
    ("cylindrical_160", "Cylindrical (160 deg hFoV)"),
    ("multi_pinhole_3x90", "Multi-Pinhole (3x90 deg, +/-45 deg)"),
]

METRIC_KEYS = [
    "psnr_masked",
    "psnr_unmasked",
    "psnr_delta",
    "ssim_masked",
    "ssim_unmasked",
    "valid_px_pct",
    "RPA@5",
    "RPA@15",
    "RPA@30",
    "rot_err_med_deg",
    "trans_err_med_deg",
    "pred_fov_deg",
]


def _to_edict(value):
    if isinstance(value, dict):
        return edict({k: _to_edict(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_edict(v) for v in value]
    return value


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


# ------------------------------------------------------------------ remapping
def rays_to_fisheye_px(
    rays: np.ndarray, src_size: int, half_fov_rad: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = src_size / (2.0 * half_fov_rad)
    c = (src_size - 1) / 2.0
    theta = np.arctan2(np.hypot(rays[..., 0], rays[..., 1]), rays[..., 2])
    phi = np.arctan2(rays[..., 1], rays[..., 0])
    r = f * theta
    inside = theta <= half_fov_rad
    return c + r * np.cos(phi), c + r * np.sin(phi), inside


def make_pinhole_rays(fov_deg: float, size: int, r_cam_to_fish: np.ndarray | None = None):
    half = math.radians(fov_deg) / 2.0
    c = (size - 1) / 2.0
    f = (size / 2.0) / math.tan(half)
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    rays = np.stack([(u - c) / f, (v - c) / f, np.ones_like(u)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    if r_cam_to_fish is not None:
        rays = rays @ r_cam_to_fish.T
    return rays, np.ones((size, size), dtype=bool)


def make_partial_rect_rays(fov_deg: float, lam: float, size: int, fish_half_rad: float):
    half = math.radians(fov_deg) / 2.0
    c = (size - 1) / 2.0
    f = ((size / 2.0) / half) if lam <= 1e-6 else ((size / 2.0) * lam / math.tan(lam * half))
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    r = np.hypot(u - c, v - c)
    phi = np.arctan2(v - c, u - c)
    theta = (r / f) if lam <= 1e-6 else (np.arctan(lam * r / f) / lam)
    rays = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
        axis=-1,
    )
    valid = theta <= min(half * 1.45, fish_half_rad)
    return rays, valid


def make_cylindrical_rays(hfov_deg: float, size: int):
    half = math.radians(hfov_deg) / 2.0
    c = (size - 1) / 2.0
    f = (size / 2.0) / half
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    alpha = (u - c) / f
    tan_beta = (v - c) / f
    rays = np.stack([np.sin(alpha), tan_beta, np.cos(alpha)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays, np.ones((size, size), dtype=bool)


def fisheye_circle_mask(size: int) -> np.ndarray:
    c = (size - 1) / 2.0
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    return np.hypot(u - c, v - c) <= (size / 2.0)


def build_remap_lut(method: str, src_size: int, out_size: int, theta_e_gt_deg: float):
    """Precompute cv2.remap maps and valid mask for a given (method, src_size, theta_e)."""
    half_rad = math.radians(theta_e_gt_deg)
    if method in ("raw_fisheye", "raw_fisheye_mask_gs"):
        mask = fisheye_circle_mask(out_size)
        return None, None, mask

    if method == "pinhole_90":
        rays, valid = make_pinhole_rays(90.0, out_size)
    elif method == "pinhole_120":
        rays, valid = make_pinhole_rays(120.0, out_size)
    elif method == "pinhole_140":
        rays, valid = make_pinhole_rays(140.0, out_size)
    elif method == "partial_rect_150":
        rays, valid = make_partial_rect_rays(150.0, 0.75, out_size, half_rad)
    elif method in ("stereographic_165", "stereographic_165_mask_gs"):
        rays, valid = make_partial_rect_rays(165.0, 0.5, out_size, half_rad)
    elif method == "cylindrical_160":
        rays, valid = make_cylindrical_rays(160.0, out_size)
    else:
        raise ValueError(f"Unknown single-view method: {method}")

    map_x, map_y, inside = rays_to_fisheye_px(rays, src_size, half_rad)
    mask = valid & inside
    return map_x.astype(np.float32), map_y.astype(np.float32), mask


def apply_remap(img: np.ndarray, map_x, map_y, mask: np.ndarray, out_size: int) -> np.ndarray:
    if map_x is None:
        if img.shape[0] != out_size or img.shape[1] != out_size:
            out = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA)
        else:
            out = img.copy()
        return out
    interp = cv2.INTER_CUBIC if img.shape[0] <= out_size * 1.5 else cv2.INTER_LINEAR
    remapped = cv2.remap(
        img, map_x, map_y, interpolation=interp,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    remapped[~mask] = 0
    return remapped


def build_multi_pinhole_views(
    imgs: List[np.ndarray],
    c2w: np.ndarray,
    out_size: int,
    theta_e_gt_deg: float,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Build 10 views from 4 keyframes [0, 3, 6, 9] with 90-deg faces (-45, 0, +45 deg)."""
    half_rad = math.radians(theta_e_gt_deg)
    src_size = imgs[0].shape[0]
    schedule = [
        (0, -45.0), (0, 0.0), (0, 45.0),
        (3, -45.0), (3, 0.0), (3, 45.0),
        (6, -45.0), (6, 0.0), (6, 45.0),
        (9, 0.0),
    ]
    luts = {}
    for yaw in (-45.0, 0.0, 45.0):
        r_mat = rot_y(yaw)
        rays, valid = make_pinhole_rays(90.0, out_size, r_cam_to_fish=r_mat)
        mx, my, inside = rays_to_fisheye_px(rays, src_size, half_rad)
        luts[yaw] = (r_mat, mx.astype(np.float32), my.astype(np.float32), valid & inside)

    out_imgs = []
    out_c2w = []
    for frame_idx, yaw in schedule:
        r_mat, mx, my, mask = luts[yaw]
        out_imgs.append(apply_remap(imgs[frame_idx], mx, my, mask, out_size))
        pose = c2w[frame_idx].copy()
        pose[:3, :3] = pose[:3, :3] @ r_mat
        out_c2w.append(pose)
    return out_imgs, np.stack(out_c2w, axis=0), np.ones((out_size, out_size), dtype=bool)


# ------------------------------------------------------------------ metrics
def compute_ssim_map(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute per-pixel SSIM map for [N, 3, H, W] tensors in [0, 1]."""
    c = pred.shape[1]
    coords = torch.arange(window_size, device=pred.device, dtype=pred.dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).view(1, 1, window_size, window_size).repeat(c, 1, 1, 1)
    pad = window_size // 2

    mu1 = F.conv2d(pred, kernel, padding=pad, groups=c)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel, padding=pad, groups=c) - mu12

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu12 + c1) * (2 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return (num / den.clamp_min(1e-8)).mean(dim=1)  # [N, H, W]


def compute_image_metrics(pred: torch.Tensor, target: torch.Tensor, valid_mask: np.ndarray) -> Dict[str, float]:
    """pred, target: [V, 3, H, W] in [0, 1]; valid_mask: [H, W] bool."""
    pred = pred.float().clamp(0.0, 1.0)
    target = target.float().clamp(0.0, 1.0)
    sq_err = (pred - target) ** 2  # [V, 3, H, W]
    ssim_map = compute_ssim_map(pred, target)  # [V, H, W]

    mask_t = torch.from_numpy(valid_mask).to(pred.device)
    mask_3 = mask_t[None, None, :, :].expand_as(sq_err)
    mask_1 = mask_t[None, :, :].expand_as(ssim_map)

    mse_unmasked = float(sq_err.mean().item())
    mse_masked = float(sq_err[mask_3].mean().item()) if mask_t.any() else mse_unmasked
    psnr_unmasked = -10.0 * math.log10(max(mse_unmasked, 1e-10))
    psnr_masked = -10.0 * math.log10(max(mse_masked, 1e-10))
    ssim_unmasked = float(ssim_map.mean().item())
    ssim_masked = float(ssim_map[mask_1].mean().item()) if mask_t.any() else ssim_unmasked

    return {
        "psnr_masked": psnr_masked,
        "psnr_unmasked": psnr_unmasked,
        "psnr_delta": psnr_unmasked - psnr_masked,
        "ssim_masked": ssim_masked,
        "ssim_unmasked": ssim_unmasked,
        "valid_px_pct": float(valid_mask.mean() * 100.0),
    }


def compute_pose_metrics(gt_c2w: torch.Tensor, pred_c2w: torch.Tensor) -> Dict[str, float]:
    """Relative pose accuracy (RPA@5/15/30), ignoring zero-baseline pairs for translation angle."""
    n = gt_c2w.shape[0]
    i1, i2 = build_pair_index(n)
    gt_w2c = torch.inverse(gt_c2w)
    pred_w2c = torch.inverse(pred_c2w)
    rel_gt = torch.bmm(gt_w2c[i1], closed_form_inverse_se3(gt_w2c[i2]))
    rel_pred = torch.bmm(pred_w2c[i1], closed_form_inverse_se3(pred_w2c[i2]))

    r_err = rotation_angle_deg(rel_gt[:, :3, :3], rel_pred[:, :3, :3]).cpu().numpy()
    t_norms = rel_gt[:, :3, 3].norm(dim=1).cpu().numpy()
    non_zero = t_norms > 1e-4
    t_err_all = translation_angle_deg(rel_gt[:, :3, 3], rel_pred[:, :3, 3]).cpu().numpy()

    if non_zero.any():
        r_use = r_err[non_zero]
        t_use = t_err_all[non_zero]
        max_err = np.maximum(r_use, t_use)
    else:
        r_use = r_err
        t_use = t_err_all
        max_err = r_err

    rpas = calculate_rpa(max_err, thresholds=[5, 15, 30])
    out = {k: float(v) for k, v in rpas.items()}
    out["rot_err_med_deg"] = float(np.median(r_err))
    out["trans_err_med_deg"] = float(np.median(t_use))
    return out


# ------------------------------------------------------------------ corner Gaussian masking
@contextmanager
def corner_gaussian_masking(model, valid_mask: np.ndarray | None, device: torch.device):
    """Set opacity logit to -20 for Gaussians from invalid black-border pixels (aligned with mask-corners)."""
    if valid_mask is None or valid_mask.all():
        yield
        return

    orig_to_gs = model.upsampler.to_gs
    mask_t = torch.from_numpy(valid_mask).to(device)
    flat_mask = rearrange(
        mask_t,
        "(hh ph) (ww pw) -> (hh ww ph pw)",
        hh=model.hh, ww=model.ww, ph=model.ph, pw=model.pw,
    )

    def wrapped_to_gs(*args, **kwargs):
        xyz, features, scaling, rotation, opacity = orig_to_gs(*args, **kwargs)
        n_per_view = flat_mask.numel()
        v_in = opacity.shape[1] // n_per_view
        invalid = ~flat_mask.repeat(v_in)
        opacity = opacity.clone()
        opacity[:, invalid, :] = -20.0
        return xyz, features, scaling, rotation, opacity

    model.upsampler.to_gs = wrapped_to_gs
    try:
        yield
    finally:
        model.upsampler.to_gs = orig_to_gs


# ------------------------------------------------------------------ model & data
def build_erayzer(config_path: str, ckpt_path: str, device: torch.device):
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = _to_edict(yaml.safe_load(handle))
    cfg.inference = False
    cfg.evaluation = False
    cfg.training.random_split = False
    cfg.training.force_first_last_in_input = True
    cfg.training.num_views = 10
    cfg.training.num_input_views = 5
    cfg.training.num_target_views = 5

    module_name, class_name = cfg.model.class_name.rsplit(".", 1)
    model_cls = importlib.import_module(module_name).__dict__[class_name]
    model = model_cls(cfg).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    model.eval()
    model.random_index = False
    return model


def load_fisheye_samples(test_dir: str, max_per_set: int) -> List[Dict]:
    with open(os.path.join(test_dir, "index.csv"), encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    counts = defaultdict(int)
    selected = []
    for row in rows:
        if int(row["camera_family"]) != 1:
            continue
        if max_per_set and counts[row["set"]] >= max_per_set:
            continue
        counts[row["set"]] += 1
        selected.append(row)
    return selected


def load_raw_sample(test_dir: str, folder: str) -> Tuple[List[np.ndarray], np.ndarray]:
    path = os.path.join(test_dir, folder)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    files = sorted(f for f in os.listdir(path) if f.startswith("view_") and f.endswith(".png"))
    imgs = [np.asarray(Image.open(os.path.join(path, f)).convert("RGB")) for f in files]
    c2w = np.asarray(meta["c2w"], dtype=np.float32)
    return imgs, c2w


# ------------------------------------------------------------------ visuals & summaries
def save_scene_comparison(scene_name: str, vis_entries: List[Dict], out_dir: Path) -> None:
    """Save a publication-ready comparison grid across all remapping methods for one scene."""
    n_rows = len(vis_entries)
    fig, axes = plt.subplots(n_rows, 5, figsize=(14.5, 2.35 * n_rows), dpi=140)
    if n_rows == 1:
        axes = axes[None, :]
    col_titles = ["Held-out GT (v1)", "Rendered (v1)", "Held-out GT (v5)", "Rendered (v5)", "Abs Error x3 (v1)"]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=10, fontweight="bold", pad=6)

    for i, entry in enumerate(vis_entries):
        gt0, rd0 = entry["gt"][0], entry["render"][0]
        gt2, rd2 = entry["gt"][2], entry["render"][2]
        err0 = np.clip(np.abs(gt0.astype(np.float32) - rd0.astype(np.float32)) * 3.0, 0, 255).astype(np.uint8)
        panels = [gt0, rd0, gt2, rd2, err0]
        for j, img in enumerate(panels):
            axes[i, j].imshow(img)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_linewidth(0.5)
                spine.set_color("#cbd5e1")
        label = (
            f"{entry['label']}\n"
            f"PSNR(m): {entry['psnr_masked']:.2f} dB | RPA@15: {entry['RPA@15']*100:.1f}%"
        )
        axes[i, 0].set_ylabel(label, fontsize=8.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)

    plt.suptitle(f"E-RayZer (Zero-Shot) Remapping Comparison — {scene_name}", fontsize=12, fontweight="bold", y=0.998)
    plt.tight_layout(rect=[0.16, 0.0, 1.0, 0.985])
    fig.savefig(out_dir / f"grid_{scene_name}.png", bbox_inches="tight")
    plt.close(fig)


def save_masking_comparison(scene_name: str, by_method: Dict[str, Dict], out_dir: Path) -> None:
    """Dedicated visual comparison of unmasked vs corner-GS-masked renders on fisheye & stereographic."""
    pairs = [
        ("Raw Fisheye (195°)", "raw_fisheye", "raw_fisheye_mask_gs"),
        ("Stereographic (165°)", "stereographic_165", "stereographic_165_mask_gs"),
    ]
    valid_pairs = [p for p in pairs if p[1] in by_method and p[2] in by_method]
    if not valid_pairs:
        return

    fig, axes = plt.subplots(len(valid_pairs), 4, figsize=(13.0, 3.3 * len(valid_pairs)), dpi=150)
    if len(valid_pairs) == 1:
        axes = axes[None, :]
    titles = ["Held-out GT", "Render (No Corner Mask)", "Render (+ Corner GS Mask)", "|Diff| x5 (Mask Effect)"]
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=10, fontweight="bold", pad=6)

    for i, (title, m_base, m_mask) in enumerate(valid_pairs):
        e0, e1 = by_method[m_base], by_method[m_mask]
        gt = e0["gt"][0]
        r0 = e0["render"][0]
        r1 = e1["render"][0]
        diff = np.clip(np.abs(r0.astype(np.float32) - r1.astype(np.float32)) * 5.0, 0, 255).astype(np.uint8)
        for j, img in enumerate([gt, r0, r1, diff]):
            axes[i, j].imshow(img)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 1].set_xlabel(
            f"Unmasked PSNR: {e0['psnr_unmasked']:.2f} | Masked: {e0['psnr_masked']:.2f} dB",
            fontsize=8.5,
        )
        axes[i, 2].set_xlabel(
            f"Unmasked PSNR: {e1['psnr_unmasked']:.2f} | Masked: {e1['psnr_masked']:.2f} dB",
            fontsize=8.5,
        )
        axes[i, 0].set_ylabel(title, fontsize=9.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)

    plt.suptitle(f"Black-Border Masking Effect — {scene_name}", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0.13, 0.0, 1.0, 0.95])
    fig.savefig(out_dir / f"masking_{scene_name}.png", bbox_inches="tight")
    plt.close(fig)


def summarise(rows: List[Dict]) -> List[Dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["set"])].append(row)
        groups[(row["method"], "all_fisheye")].append(row)
    method_order = {m: idx for idx, (m, _) in enumerate(METHODS)}
    out = []
    for (method, set_name), items in sorted(
        groups.items(), key=lambda x: (x[0][1] != "all_fisheye", x[0][1], method_order.get(x[0][0], 99))
    ):
        entry = {"method": method, "label": items[0]["label"], "set": set_name, "n": len(items)}
        for key in METRIC_KEYS:
            vals = [r[key] for r in items if math.isfinite(r[key])]
            entry[key] = float(np.mean(vals)) if vals else float("nan")
        out.append(entry)
    return out


def write_outputs(rows: List[Dict], summary: List[Dict], out_dir: Path) -> None:
    if rows:
        keys = ["method", "label", "set", "scene", "folder"] + METRIC_KEYS
        with open(out_dir / "per_sample.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "label", "set", "n"] + METRIC_KEYS)
        writer.writeheader()
        writer.writerows(summary)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# Fisheye Remapping & Black-Border Masking Benchmark (Pretrained E-RayZer)",
        "",
        "Protocol: 10 views per sample -> inputs `[0, 2, 4, 6, 9]`, held-out renders `[1, 3, 5, 7, 8]`.",
        "",
    ]
    for set_name in sorted({s["set"] for s in summary}, key=lambda s: (s != "all_fisheye", s)):
        lines.append(f"## {set_name}")
        lines.append("")
        lines.append(
            "| Method | Valid px (%) | PSNR Masked (dB) | PSNR Unmasked (dB) | Delta | SSIM (m) | "
            "RPA@5 | RPA@15 | RPA@30 | Med Rot (°) | Med Trans (°) | Pred FoV (°) | n |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in summary:
            if s["set"] != set_name:
                continue
            lines.append(
                f"| {s['label']} | {s['valid_px_pct']:.1f} | {s['psnr_masked']:.2f} | "
                f"{s['psnr_unmasked']:.2f} | {s['psnr_delta']:+.2f} | {s['ssim_masked']:.3f} | "
                f"{s['RPA@5']*100:.1f}% | {s['RPA@15']*100:.1f}% | {s['RPA@30']*100:.1f}% | "
                f"{s['rot_err_med_deg']:.2f} | {s['trans_err_med_deg']:.2f} | {s['pred_fov_deg']:.1f} | {s['n']} |"
            )
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", required=True, help="Path to test_set_v1")
    parser.add_argument("--ckpt", required=True, help="Path to erayzer_multi.pt")
    parser.add_argument("--config", default=str(REPO_ROOT / "config" / "erayzer_eval_dl3dv.yaml"))
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--max-per-set", type=int, default=0, help="0 = all fisheye samples")
    parser.add_argument("--vis-scenes", type=int, default=3, help="Number of scenes to save comparison grids for")
    args = parser.parse_args()

    out_dir = Path(args.out)
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = load_fisheye_samples(args.test_dir, args.max_per_set)
    if not samples:
        raise SystemExit(f"No fisheye samples (camera_family==1) found in {args.test_dir}/index.csv")
    print(f"Found {len(samples)} fisheye test samples across sets: {sorted({s['set'] for s in samples})}")

    model = build_erayzer(args.config, args.ckpt, device)
    out_size = 256
    lut_cache: Dict[Tuple[str, int, float], Tuple] = {}

    # Pick representative scenes for visual comparison grids
    vis_folders = []
    seen_sets = set()
    for s in samples:
        if len(vis_folders) < args.vis_scenes and (s["set"] not in seen_sets or len(vis_folders) < args.vis_scenes):
            vis_folders.append(s["folder"])
            seen_sets.add(s["set"])
    vis_store: Dict[str, Dict[str, Dict]] = defaultdict(dict)

    all_rows: List[Dict] = []
    for method, label in METHODS:
        use_corner_mask = method.endswith("_mask_gs")
        print(f"\n=== Evaluating {method} ({label}) ===", flush=True)
        for idx, sample in enumerate(samples):
            imgs, c2w = load_raw_sample(args.test_dir, sample["folder"])
            theta_e = float(sample["theta_e_gt_deg"])
            src_size = imgs[0].shape[0]

            if method == "multi_pinhole_3x90":
                remapped_imgs, poses, valid_mask = build_multi_pinhole_views(imgs, c2w, out_size, theta_e)
            else:
                key = (method, src_size, round(theta_e, 3))
                if key not in lut_cache:
                    lut_cache[key] = build_remap_lut(method, src_size, out_size, theta_e)
                mx, my, valid_mask = lut_cache[key]
                remapped_imgs = [apply_remap(im, mx, my, valid_mask, out_size) for im in imgs]
                poses = c2w

            img_tensor = torch.stack(
                [torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1) for im in remapped_imgs]
            )[None].to(device)
            gt_c2w = torch.from_numpy(poses).to(device).float()

            batch = {"image": img_tensor, "num_real_views": len(remapped_imgs)}
            with corner_gaussian_masking(model, valid_mask if use_corner_mask else None, device):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    result = model(batch, iter=10**9)

            img_metrics = compute_image_metrics(result.render[0], result.target_image[0], valid_mask)
            pose_metrics = compute_pose_metrics(gt_c2w, result.c2w[0].float())
            fx_norm = float(result.fxfycxcy[:, 0].float().mean().item())
            pred_fov = math.degrees(2.0 * math.atan(0.5 / max(fx_norm, 1e-4)))

            row = {
                "method": method,
                "label": label,
                "set": sample["set"],
                "scene": sample["scene"],
                "folder": sample["folder"],
                "pred_fov_deg": pred_fov,
            }
            row.update(img_metrics)
            row.update(pose_metrics)
            all_rows.append(row)

            if sample["folder"] in vis_folders:
                gt_np = (result.target_image[0].float().clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
                rd_np = (result.render[0].float().clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
                vis_store[sample["folder"]][method] = {
                    "method": method,
                    "label": label,
                    "gt": gt_np,
                    "render": rd_np,
                    "psnr_masked": row["psnr_masked"],
                    "psnr_unmasked": row["psnr_unmasked"],
                    "RPA@15": row["RPA@15"],
                }

            if (idx + 1) % 25 == 0 or (idx + 1) == len(samples):
                print(f"  [{method}] {idx + 1}/{len(samples)}", flush=True)

        summary = summarise(all_rows)
        write_outputs(all_rows, summary, out_dir)

    for folder in vis_folders:
        scene_name = Path(folder).name
        ordered = [vis_store[folder][m] for m, _ in METHODS if m in vis_store[folder]]
        save_scene_comparison(scene_name, ordered, vis_dir)
        save_masking_comparison(scene_name, vis_store[folder], vis_dir)

    print("\n" + (out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
