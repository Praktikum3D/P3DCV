"""3D Geometry & Depth evaluation for fisheye remapping and black-border masking.

Evaluates pretrained E-RayZer (erayzer_multi.pt) on the 120 full-195 deg fisheye scenes
of test_set_v1 (easy/medium/hard), paired frame-for-frame with TartanAir-V2 GT depth
(depth_lcam_fish.zip). Computes:
  - Input & held-out rendered Depth metrics (scale-aligned): AbsRel, RMSE, delta < 1.10 / 1.25
  - 3D Point Cloud metrics (Sim(3)-aligned vs full-195 deg GT cloud):
    Accuracy, Completeness, Chamfer Distance, F-Score@10cm/25cm, Outlier>50cm (%)
  - Depth & top-down 3D point cloud comparison figures.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import re
import sys
import zipfile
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
import yaml  # noqa: E402
from easydict import EasyDict as edict  # noqa: E402
from einops import rearrange  # noqa: E402
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import erayzer_core  # noqa: E402,F401
from erayzer_core.model.gaussians_renderer import render_opencv_cam_gsplat  # noqa: E402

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
    "depth_absrel",
    "depth_rmse_m",
    "depth_d110",
    "depth_d125",
    "render_depth_absrel",
    "render_depth_d125",
    "acc_mean_m",
    "acc_med_m",
    "comp_mean_m",
    "comp_med_m",
    "chamfer_mean_m",
    "chamfer_med_m",
    "prec_25cm",
    "rec_25cm",
    "fscore_25cm",
    "fscore_10cm",
    "outlier_50cm_pct",
    "active_gs_pct",
]

INPUT_IDX = [0, 2, 4, 6, 9]
TARGET_IDX = [1, 3, 5, 7, 8]
DEPTH_MIN = 0.10
DEPTH_MAX = 50.0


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


# ------------------------------------------------------------------ camera & remapping
def make_fisheye_rays(size: int, half_fov_rad: float) -> Tuple[np.ndarray, np.ndarray]:
    f = size / (2.0 * half_fov_rad)
    c = (size - 1) / 2.0
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    r = np.hypot(u - c, v - c)
    theta = r / f
    phi = np.arctan2(v - c, u - c)
    rays = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
        axis=-1,
    )
    valid = theta <= half_fov_rad
    return rays, valid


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


def build_method_geometry(method: str, rgb_src_size: int, depth_src_size: int, out_size: int, theta_e_deg: float):
    """Build unit rays (in original fisheye camera frame), valid mask, and RGB/Depth remap LUTs."""
    half_rad = math.radians(theta_e_deg)
    if method in ("raw_fisheye", "raw_fisheye_mask_gs"):
        rays, valid = make_fisheye_rays(out_size, half_rad)
        dmx, dmy, d_in = rays_to_fisheye_px(rays, depth_src_size, half_rad)
        return {
            "rays": rays.astype(np.float32),
            "mask": valid & d_in,
            "rgb_mx": None,
            "rgb_my": None,
            "d_mx": dmx.astype(np.float32),
            "d_my": dmy.astype(np.float32),
        }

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

    rmx, rmy, r_in = rays_to_fisheye_px(rays, rgb_src_size, half_rad)
    dmx, dmy, d_in = rays_to_fisheye_px(rays, depth_src_size, half_rad)
    mask = valid & r_in & d_in
    return {
        "rays": rays.astype(np.float32),
        "mask": mask,
        "rgb_mx": rmx.astype(np.float32),
        "rgb_my": rmy.astype(np.float32),
        "d_mx": dmx.astype(np.float32),
        "d_my": dmy.astype(np.float32),
    }


def apply_rgb_remap(img: np.ndarray, mx, my, mask: np.ndarray, out_size: int) -> np.ndarray:
    if mx is None:
        return cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA) if img.shape[0] != out_size else img.copy()
    interp = cv2.INTER_CUBIC if img.shape[0] <= out_size * 1.5 else cv2.INTER_LINEAR
    out = cv2.remap(img, mx, my, interpolation=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[~mask] = 0
    return out


def apply_depth_remap(depth: np.ndarray, mx: np.ndarray, my: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = cv2.remap(depth.astype(np.float32), mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    out[~mask] = 0.0
    return out


def build_multi_pinhole_inputs(
    imgs: List[np.ndarray],
    depths: List[np.ndarray],
    c2w: np.ndarray,
    out_size: int,
    theta_e_deg: float,
):
    """Build 10 views from keyframes [0, 3, 6, 9] with 90-deg faces (-45, 0, +45 deg)."""
    half_rad = math.radians(theta_e_deg)
    rgb_src = imgs[0].shape[0]
    depth_src = depths[0].shape[0]
    schedule = [
        (0, -45.0), (0, 0.0), (0, 45.0),
        (3, -45.0), (3, 0.0), (3, 45.0),
        (6, -45.0), (6, 0.0), (6, 45.0),
        (9, 0.0),
    ]
    luts = {}
    for yaw in (-45.0, 0.0, 45.0):
        r_mat = rot_y(yaw)
        rays_fish, valid = make_pinhole_rays(90.0, out_size, r_cam_to_fish=r_mat)
        rays_local, _ = make_pinhole_rays(90.0, out_size, r_cam_to_fish=None)
        rmx, rmy, r_in = rays_to_fisheye_px(rays_fish, rgb_src, half_rad)
        dmx, dmy, d_in = rays_to_fisheye_px(rays_fish, depth_src, half_rad)
        luts[yaw] = (
            r_mat,
            rays_fish.astype(np.float32),
            rays_local.astype(np.float32),
            rmx.astype(np.float32),
            rmy.astype(np.float32),
            dmx.astype(np.float32),
            dmy.astype(np.float32),
            valid & r_in & d_in,
        )

    out_imgs, out_depths, out_c2w, out_rays_world_info = [], [], [], []
    for frame_idx, yaw in schedule:
        r_mat, rays_fish, rays_local, rmx, rmy, dmx, dmy, mask = luts[yaw]
        out_imgs.append(apply_rgb_remap(imgs[frame_idx], rmx, rmy, mask, out_size))
        out_depths.append(apply_depth_remap(depths[frame_idx], dmx, dmy, mask))
        pose = c2w[frame_idx].copy()
        pose[:3, :3] = pose[:3, :3] @ r_mat
        out_c2w.append(pose)
        # Store original fish c2w + rays_fish (exact world ray = c2w_fish[:3,:3] @ rays_fish)
        out_rays_world_info.append((c2w[frame_idx], rays_fish, rays_local[..., 2], mask))
    return out_imgs, out_depths, np.stack(out_c2w, axis=0), out_rays_world_info


# ------------------------------------------------------------------ TartanAir GT depth reader
class TartanAirDepthArchive:
    """Lazy indexed reader for <env>/Data_hard/depth_lcam_fish.zip."""

    def __init__(self, tartanair_root: Path):
        self.root = tartanair_root
        self._zips: Dict[str, zipfile.ZipFile] = {}
        self._index: Dict[str, Dict[Tuple[str, int], str]] = {}

    def _open_env(self, env: str) -> None:
        if env in self._zips:
            return
        zip_path = self.root / env / "Data_hard" / "depth_lcam_fish.zip"
        if not zip_path.is_file():
            raise FileNotFoundError(f"Missing GT depth archive: {zip_path}")
        zf = zipfile.ZipFile(zip_path, "r")
        idx: Dict[Tuple[str, int], str] = {}
        pat = re.compile(r"/(P\d+)/depth_lcam_fish/(\d+)_lcam_fish.*\.png$")
        for name in zf.namelist():
            m = pat.search("/" + name.lstrip("/"))
            if m:
                idx[(m.group(1), int(m.group(2)))] = name
        self._zips[env] = zf
        self._index[env] = idx
        print(f"Indexed {len(idx)} depth frames in {zip_path}")

    def read_depth(self, env: str, traj: str, frame_idx: int) -> np.ndarray:
        self._open_env(env)
        member = self._index[env].get((traj, frame_idx))
        if member is None:
            raise KeyError(f"Depth frame not found: {env}/{traj} frame {frame_idx}")
        raw = self._zips[env].read(member)
        rgba = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError(f"Unexpected depth PNG format for {member}: {None if rgba is None else rgba.shape}")
        depth = np.ascontiguousarray(rgba).view("<f4").squeeze(-1)
        return depth.astype(np.float32)

    def close(self):
        for zf in self._zips.values():
            zf.close()


# ------------------------------------------------------------------ 3D geometry & metrics
def build_gt_scene_cloud(
    depths_fish: List[np.ndarray],
    c2w: np.ndarray,
    theta_e_deg: float,
    stride: int = 8,
    voxel_m: float = 0.04,
) -> np.ndarray:
    """Unproject full 195-deg fisheye GT depth from input frames [0,2,4,6,9] into a uniform GT 3D cloud."""
    size = depths_fish[0].shape[0]
    half_rad = math.radians(theta_e_deg)
    rays, circle_valid = make_fisheye_rays(size, half_rad)
    rays_s = rays[::stride, ::stride].astype(np.float32)
    valid_s = circle_valid[::stride, ::stride]

    pts_list = []
    for idx in INPUT_IDX:
        d = depths_fish[idx][::stride, ::stride]
        ok = valid_s & np.isfinite(d) & (d > DEPTH_MIN) & (d < DEPTH_MAX)
        if not ok.any():
            continue
        p_cam = rays_s[ok] * d[ok, None]
        R = c2w[idx, :3, :3].astype(np.float32)
        t = c2w[idx, :3, 3].astype(np.float32)
        pts_list.append(p_cam @ R.T + t[None, :])

    pts = np.concatenate(pts_list, axis=0)
    # Fast voxel grid downsample for uniform 3D density
    keys = np.floor(pts / voxel_m).astype(np.int64)
    _, uniq_idx = np.unique(keys, axis=0, return_index=True)
    return pts[uniq_idx].astype(np.float32)


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Sim(3) (s, R, t) minimizing ||s * R @ src + t - dst||^2."""
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    var_s = float(np.mean(np.sum(xc ** 2, axis=1)))
    if var_s < 1e-12:
        return 1.0, np.eye(3), mu_d - mu_s
    cov = (yc.T @ xc) / len(src)
    u, sv, vt = np.linalg.svd(cov)
    d_sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d_sign[-1] = -1.0
    R = u @ np.diag(d_sign) @ vt
    s = float(np.sum(sv * d_sign) / var_s)
    s = max(s, 1e-6)
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def robust_sim3_align(src: np.ndarray, dst: np.ndarray, max_pts: int = 8000, trim_frac: float = 0.70):
    """2-pass trimmed Umeyama Sim(3) so outlier points do not skew 3D scene alignment."""
    n = len(src)
    if n > max_pts:
        step = n / max_pts
        idx = np.floor(np.arange(max_pts) * step).astype(np.int64)
        src, dst = src[idx], dst[idx]
    s, R, t = umeyama_sim3(src, dst)
    aligned = s * (src @ R.T) + t[None, :]
    err = np.linalg.norm(aligned - dst, axis=1)
    k = max(20, int(len(err) * trim_frac))
    keep = np.argpartition(err, k - 1)[:k]
    return umeyama_sim3(src[keep], dst[keep])


def compute_depth_metrics(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    """Scale-aligned (median scaling) depth metrics on valid pixels."""
    ok = valid_mask & np.isfinite(pred) & np.isfinite(gt) & (pred > 1e-4) & (gt > DEPTH_MIN) & (gt < DEPTH_MAX)
    if ok.sum() < 50:
        return {"absrel": float("nan"), "rmse_m": float("nan"), "d110": float("nan"), "d125": float("nan")}
    p = pred[ok].astype(np.float64)
    g = gt[ok].astype(np.float64)
    scale = float(np.median(g / p))
    p_s = np.clip(p * scale, 1e-4, 1e4)
    absrel = float(np.mean(np.abs(p_s - g) / g))
    rmse = float(np.sqrt(np.mean((p_s - g) ** 2)))
    ratio = np.maximum(p_s / g, g / p_s)
    d110 = float(np.mean(ratio < 1.10) * 100.0)
    d125 = float(np.mean(ratio < 1.25) * 100.0)
    return {"absrel": absrel, "rmse_m": rmse, "d110": d110, "d125": d125}


@torch.no_grad()
def chunked_nn_dist_gpu(src: np.ndarray, dst: np.ndarray, device: torch.device, chunk: int = 2048) -> np.ndarray:
    """Exact Euclidean nearest-neighbor distance from every point in src to dst on GPU."""
    src_t = torch.from_numpy(src.astype(np.float32)).to(device)
    dst_t = torch.from_numpy(dst.astype(np.float32)).to(device)
    mins = []
    for i in range(0, src_t.shape[0], chunk):
        dists = torch.cdist(src_t[i:i + chunk], dst_t)
        mins.append(dists.min(dim=1).values)
    return torch.cat(mins, dim=0).cpu().numpy()


def compute_3d_cloud_metrics(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    device: torch.device,
    max_eval_pts: int = 20000,
) -> Dict[str, float]:
    if len(pred_pts) < 50 or len(gt_pts) < 50:
        return {k: float("nan") for k in (
            "acc_mean_m", "acc_med_m", "comp_mean_m", "comp_med_m",
            "chamfer_mean_m", "chamfer_med_m", "prec_25cm", "rec_25cm",
            "fscore_25cm", "fscore_10cm", "outlier_50cm_pct",
        )}
    if len(pred_pts) > max_eval_pts:
        idx = np.linspace(0, len(pred_pts) - 1, max_eval_pts, dtype=np.int64)
        pred_sub = pred_pts[idx]
    else:
        pred_sub = pred_pts
    if len(gt_pts) > max_eval_pts:
        idx = np.linspace(0, len(gt_pts) - 1, max_eval_pts, dtype=np.int64)
        gt_sub = gt_pts[idx]
    else:
        gt_sub = gt_pts

    d_p2g = chunked_nn_dist_gpu(pred_sub, gt_sub, device)
    d_g2p = chunked_nn_dist_gpu(gt_sub, pred_sub, device)

    acc_mean, acc_med = float(np.mean(d_p2g)), float(np.median(d_p2g))
    comp_mean, comp_med = float(np.mean(d_g2p)), float(np.median(d_g2p))

    def fscore(tau: float) -> Tuple[float, float, float]:
        p = float(np.mean(d_p2g < tau) * 100.0)
        r = float(np.mean(d_g2p < tau) * 100.0)
        f = (2.0 * p * r / (p + r)) if (p + r) > 1e-6 else 0.0
        return p, r, f

    p25, r25, f25 = fscore(0.25)
    _, _, f10 = fscore(0.10)
    outlier_50 = float(np.mean(d_p2g > 0.50) * 100.0)

    return {
        "acc_mean_m": acc_mean,
        "acc_med_m": acc_med,
        "comp_mean_m": comp_mean,
        "comp_med_m": comp_med,
        "chamfer_mean_m": 0.5 * (acc_mean + comp_mean),
        "chamfer_med_m": 0.5 * (acc_med + comp_med),
        "prec_25cm": p25,
        "rec_25cm": r25,
        "fscore_25cm": f25,
        "fscore_10cm": f10,
        "outlier_50cm_pct": outlier_50,
    }


# ------------------------------------------------------------------ corner Gaussian masking
@contextmanager
def corner_gaussian_masking(model, valid_mask: np.ndarray | None, device: torch.device):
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


# ------------------------------------------------------------------ model & data loading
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


def load_full195_samples(test_dir: str, max_per_set: int) -> List[Dict]:
    """Load easy/medium/hard full-195 deg fisheye scenes from test_set_v1."""
    allowed = {"easy/tartanair_fish", "medium/tartanair_fish", "hard/tartanair_fish"}
    with open(os.path.join(test_dir, "index.csv"), encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    counts = defaultdict(int)
    selected = []
    for row in rows:
        if row["set"] not in allowed:
            continue
        if max_per_set and counts[row["set"]] >= max_per_set:
            continue
        counts[row["set"]] += 1
        selected.append(row)
    return selected


def load_sample_rgb_and_meta(test_dir: str, folder: str) -> Tuple[List[np.ndarray], Dict]:
    path = os.path.join(test_dir, folder)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    files = sorted(f for f in os.listdir(path) if f.startswith("view_") and f.endswith(".png"))
    imgs = [np.asarray(Image.open(os.path.join(path, f)).convert("RGB")) for f in files]
    return imgs, meta


# ------------------------------------------------------------------ visuals & summaries
def save_depth_and_cloud_visuals(scene_name: str, vis_pack: Dict[str, Dict], gt_cloud: np.ndarray, out_dir: Path) -> None:
    """Save (1) depth comparison grid and (2) top-down 3D point cloud comparison figure."""
    # 1. Depth comparison grid across 6 core methods
    show_depth = [
        ("raw_fisheye", "Raw Fisheye (195°)"),
        ("pinhole_90", "Single Pinhole (90°)"),
        ("pinhole_140", "Single Pinhole (140°)"),
        ("stereographic_165_mask_gs", "Stereographic (165°) + M"),
        ("cylindrical_160", "Cylindrical (160°)"),
        ("multi_pinhole_3x90", "Multi-Pinhole (3×90°)"),
    ]
    avail = [(m, lbl) for m, lbl in show_depth if m in vis_pack]
    if avail:
        fig, axes = plt.subplots(len(avail), 4, figsize=(12.2, 2.35 * len(avail)), dpi=150)
        if len(avail) == 1:
            axes = axes[None, :]
        for j, t in enumerate(["Input RGB (v0)", "GT Depth (m)", "Pred Depth (aligned)", "AbsRel Error (0–0.5)"]):
            axes[0, j].set_title(t, fontsize=9.5, fontweight="bold", pad=5)
        for i, (m, lbl) in enumerate(avail):
            e = vis_pack[m]
            gt_d, pr_d, mask = e["gt_depth"], e["pred_depth"], e["valid_mask"]
            vmax = float(np.percentile(gt_d[mask & (gt_d > 0.1)], 95)) if (mask & (gt_d > 0.1)).any() else 10.0
            vmax = max(vmax, 1.0)
            err = np.where(mask & (gt_d > 0.1), np.abs(pr_d - gt_d) / np.maximum(gt_d, 0.1), 0.0)
            axes[i, 0].imshow(e["rgb"])
            axes[i, 1].imshow(np.where(mask, gt_d, np.nan), cmap="turbo", vmin=0.0, vmax=vmax)
            axes[i, 2].imshow(np.where(mask, pr_d, np.nan), cmap="turbo", vmin=0.0, vmax=vmax)
            axes[i, 3].imshow(err, cmap="inferno", vmin=0.0, vmax=0.5)
            for j in range(4):
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
            axes[i, 0].set_ylabel(
                f"{lbl}\nAbsRel: {e['depth_absrel']:.3f} | δ1.25: {e['depth_d125']:.1f}%",
                fontsize=8.2, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8,
            )
        plt.suptitle(f"Depth Evaluation — {scene_name}", fontsize=11.5, fontweight="bold", y=0.998)
        plt.tight_layout(rect=[0.17, 0.0, 1.0, 0.985])
        fig.savefig(out_dir / f"depth_grid_{scene_name}.png", bbox_inches="tight")
        plt.close(fig)

    # 2. Top-down 3D Point Cloud figure (BEV in X-Z plane) comparing Masking & Remapping
    bev_methods = [
        ("raw_fisheye", "Raw Fisheye (No Mask)"),
        ("raw_fisheye_mask_gs", "Raw Fisheye (+ Corner Mask)"),
        ("pinhole_90", "Single Pinhole (90°)"),
        ("stereographic_165_mask_gs", "Stereographic (165° + Mask)"),
    ]
    avail_bev = [(m, lbl) for m, lbl in bev_methods if m in vis_pack]
    if avail_bev:
        # Compute stable bounding box around GT cloud (2nd..98th percentile in X and Z)
        gx, gz = gt_cloud[:, 0], gt_cloud[:, 2]
        xlo, xhi = np.percentile(gx, [2, 98])
        zlo, zhi = np.percentile(gz, [2, 98])
        pad_x = max(0.5, (xhi - xlo) * 0.20)
        pad_z = max(0.5, (zhi - zlo) * 0.20)

        fig, axes = plt.subplots(1, len(avail_bev), figsize=(4.2 * len(avail_bev), 4.2), dpi=170)
        if len(avail_bev) == 1:
            axes = [axes]
        gt_sub = gt_cloud[::max(1, len(gt_cloud) // 5000)]

        for ax, (m, lbl) in zip(axes, avail_bev):
            e = vis_pack[m]
            pred_c = e["pred_cloud"]
            pred_sub = pred_c[::max(1, len(pred_c) // 6000)]
            ax.scatter(gt_sub[:, 0], gt_sub[:, 2], s=1.2, c="#94A3B8", alpha=0.45, label="GT 195° Cloud")
            ax.scatter(pred_sub[:, 0], pred_sub[:, 2], s=1.4, c="#0065BD", alpha=0.55, label="Pred 3DGS")
            ax.set_xlim(xlo - pad_x, xhi + pad_x)
            ax.set_ylim(zlo - pad_z, zhi + pad_z)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(
                f"{lbl}\nAcc: {e['acc_med_m']:.2f}m | Comp: {e['comp_med_m']:.2f}m\nF@25cm: {e['fscore_25cm']:.1f}% | Out>50cm: {e['outlier_50cm_pct']:.1f}%",
                fontsize=8.3, fontweight="bold",
            )
            ax.set_xlabel("X (m)", fontsize=8)
            ax.set_ylabel("Z (m)", fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.3)
        axes[0].legend(loc="lower right", fontsize=7.5, markerscale=3)
        plt.suptitle(f"Top-Down 3D Gaussian Cloud vs. Full-195° GT — {scene_name}", fontsize=11, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_dir / f"cloud_bev_{scene_name}.png", bbox_inches="tight")
        plt.close(fig)


def summarise(rows: List[Dict]) -> List[Dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["set"])].append(row)
        groups[(row["method"], "all_full195")].append(row)
    method_order = {m: idx for idx, (m, _) in enumerate(METHODS)}
    out = []
    for (method, set_name), items in sorted(
        groups.items(), key=lambda x: (x[0][1] != "all_full195", x[0][1], method_order.get(x[0][0], 99))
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
        with open(out_dir / "per_sample_3d.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    with open(out_dir / "summary_3d.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "label", "set", "n"] + METRIC_KEYS)
        writer.writeheader()
        writer.writerows(summary)

    with open(out_dir / "summary_3d.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# 3D Geometry & Depth Evaluation — Fisheye Remapping & Black-Border Masking",
        "",
        "Protocol: 120 full-195 deg fisheye scenes from `test_set_v1` (`easy`/`medium`/`hard`) paired with TartanAir-V2 `depth_lcam_fish.zip`.",
        "Depth metrics: median-scaled per input view (`pixelalign_xyz`) & held-out rendered depth (`gsplat` RGB+ED).",
        "3D Cloud metrics: trimmed Umeyama `Sim(3)` aligned active Gaussians (`opacity > 0.05`) vs. full-195 deg GT 3D cloud.",
        "",
    ]
    for set_name in sorted({s["set"] for s in summary}, key=lambda s: (s != "all_full195", s)):
        lines.append(f"## {set_name}")
        lines.append("")
        lines.append(
            "| Method | Depth AbsRel ↓ | Depth RMSE (m) ↓ | δ<1.25 ↑ | RndDepth AbsRel ↓ | "
            "Acc Med (m) ↓ | Comp Med (m) ↓ | Chamfer Med (m) ↓ | Chamfer Mean (m) ↓ | "
            "F@10cm ↑ | F@25cm ↑ | Out>50cm ↓ | Active GS% | n |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in summary:
            if s["set"] != set_name:
                continue
            lines.append(
                f"| {s['label']} | {s['depth_absrel']:.3f} | {s['depth_rmse_m']:.2f} | "
                f"{s['depth_d125']:.1f}% | {s['render_depth_absrel']:.3f} | "
                f"{s['acc_med_m']:.3f} | {s['comp_med_m']:.3f} | {s['chamfer_med_m']:.3f} | "
                f"{s['chamfer_mean_m']:.3f} | {s['fscore_10cm']:.1f}% | {s['fscore_25cm']:.1f}% | "
                f"{s['outlier_50cm_pct']:.1f}% | {s['active_gs_pct']:.1f}% | {s['n']} |"
            )
        lines.append("")
    (out_dir / "summary_3d.md").write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", required=True, help="Path to test_set_v1")
    parser.add_argument("--tartanair-dir", required=True, help="Path to tartanair root containing <Env>/Data_hard/depth_lcam_fish.zip")
    parser.add_argument("--ckpt", required=True, help="Path to erayzer_multi.pt")
    parser.add_argument("--config", default=str(REPO_ROOT / "config" / "erayzer_eval_dl3dv.yaml"))
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--max-per-set", type=int, default=0, help="0 = all 120 full-195 deg scenes")
    parser.add_argument("--vis-scenes", type=int, default=2, help="Number of scenes to save depth & 3D visuals for")
    args = parser.parse_args()

    out_dir = Path(args.out)
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = load_full195_samples(args.test_dir, args.max_per_set)
    if not samples:
        raise SystemExit(f"No full-195 deg fisheye samples found in {args.test_dir}/index.csv")
    print(f"Found {len(samples)} full-195 deg fisheye test samples across sets: {sorted({s['set'] for s in samples})}")

    depth_reader = TartanAirDepthArchive(Path(args.tartanair_dir))
    model = build_erayzer(args.config, args.ckpt, device)
    out_size = 256
    geom_cache: Dict[Tuple[str, int, int, float], Dict] = {}

    # Sanity-check first GT depth frame (verify radial distance at theta > 90 deg!)
    _, meta0 = load_sample_rgb_and_meta(args.test_dir, samples[0]["folder"])
    env0, traj0 = meta0["scene"].rsplit("_", 1)
    d0 = depth_reader.read_depth(env0, traj0, int(meta0["frames"][0]))
    rays0, val0 = make_fisheye_rays(d0.shape[0], math.radians(float(samples[0]["theta_e_gt_deg"])))
    theta0 = np.degrees(np.arccos(np.clip(rays0[..., 2], -1.0, 1.0)))
    rim_ok = val0 & (theta0 > 91.0) & (theta0 < 96.5) & np.isfinite(d0) & (d0 > 0.05) & (d0 < 80.0)
    print(
        f"GT depth sanity ({env0}/{traj0} f={meta0['frames'][0]}): shape={d0.shape}, "
        f"med={np.median(d0[val0 & (d0 > 0.05) & (d0 < 80.0)]):.2f}m, "
        f"rim(91-96.5 deg) med={np.median(d0[rim_ok]) if rim_ok.any() else -1:.2f}m (positive => radial distance)",
        flush=True,
    )

    # Pick representative scenes for visuals (one AmericanDiner + one DesertGasStation)
    vis_folders = []
    seen_envs = set()
    for s in samples:
        env = s["scene"].rsplit("_", 1)[0]
        if env not in seen_envs and len(vis_folders) < args.vis_scenes:
            vis_folders.append(s["folder"])
            seen_envs.add(env)
    vis_store: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    gt_clouds_cache: Dict[str, np.ndarray] = {}

    # Pre-cache RGB + GT depths + GT 3D clouds? 120 samples * 10 * 1000x1000 float32 is ~4.8 GB RAM —
    # better: loop by sample in outer loop? No, looping by method lets us write partial summary_3d.md after each method,
    # and reading 10 PNGs from cached open ZipFile takes <0.1s per sample!
    all_rows: List[Dict] = []
    try:
        for method, label in METHODS:
            use_corner_mask = method.endswith("_mask_gs")
            print(f"\n=== Evaluating 3D & Depth: {method} ({label}) ===", flush=True)
            for idx, sample in enumerate(samples):
                imgs, meta = load_sample_rgb_and_meta(args.test_dir, sample["folder"])
                env, traj = meta["scene"].rsplit("_", 1)
                frames = [int(f) for f in meta["frames"]]
                c2w = np.asarray(meta["c2w"], dtype=np.float32)
                theta_e = float(sample["theta_e_gt_deg"])
                depths_fish = [depth_reader.read_depth(env, traj, f) for f in frames]

                if sample["folder"] not in gt_clouds_cache:
                    gt_clouds_cache[sample["folder"]] = build_gt_scene_cloud(depths_fish, c2w, theta_e)
                gt_cloud = gt_clouds_cache[sample["folder"]]

                if method == "multi_pinhole_3x90":
                    remapped_imgs, remapped_depths, _, ray_info = build_multi_pinhole_inputs(
                        imgs, depths_fish, c2w, out_size, theta_e
                    )
                    valid_mask_common = np.ones((out_size, out_size), dtype=bool)
                    # Build per-input-view GT 3D points (in GT world frame)
                    gt_in_pts_list = []
                    for v_i in INPUT_IDX:
                        c2w_f, rays_f, _, m_v = ray_info[v_i]
                        d_v = remapped_depths[v_i]
                        p_cam = rays_f * d_v[..., None]
                        p_w = p_cam @ c2w_f[:3, :3].T + c2w_f[:3, 3][None, None, :]
                        gt_in_pts_list.append((p_w.astype(np.float32), d_v, m_v))
                    tgt_cos_list = [ray_info[v_t][2] for v_t in TARGET_IDX]
                    tgt_mask_list = [ray_info[v_t][3] for v_t in TARGET_IDX]
                else:
                    key = (method, imgs[0].shape[0], depths_fish[0].shape[0], round(theta_e, 3))
                    if key not in geom_cache:
                        geom_cache[key] = build_method_geometry(
                            method, imgs[0].shape[0], depths_fish[0].shape[0], out_size, theta_e
                        )
                    g = geom_cache[key]
                    valid_mask_common = g["mask"]
                    remapped_imgs = [apply_rgb_remap(im, g["rgb_mx"], g["rgb_my"], g["mask"], out_size) for im in imgs]
                    remapped_depths = [apply_depth_remap(dp, g["d_mx"], g["d_my"], g["mask"]) for dp in depths_fish]
                    gt_in_pts_list = []
                    for v_i in INPUT_IDX:
                        d_v = remapped_depths[v_i]
                        p_cam = g["rays"] * d_v[..., None]
                        p_w = p_cam @ c2w[v_i, :3, :3].T + c2w[v_i, :3, 3][None, None, :]
                        gt_in_pts_list.append((p_w.astype(np.float32), d_v, g["mask"]))
                    cos_z = g["rays"][..., 2]
                    tgt_cos_list = [cos_z for _ in TARGET_IDX]
                    tgt_mask_list = [g["mask"] for _ in TARGET_IDX]

                img_tensor = torch.stack(
                    [torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1) for im in remapped_imgs]
                )[None].to(device)
                batch = {"image": img_tensor, "num_real_views": len(remapped_imgs)}

                with corner_gaussian_masking(model, valid_mask_common if use_corner_mask else None, device):
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        result = model(batch, iter=10**9)

                # 1. Input-view radial depth metrics (pixelalign_xyz vs remapped GT radial distance)
                pa_xyz = result.pixelalign_xyz[0].float().cpu().numpy()  # [5, 3, H, W]
                ray_o_in = result.c2w_input[0, :, :3, 3].float().cpu().numpy()  # [5, 3]
                pred_r_in = np.linalg.norm(pa_xyz - ray_o_in[:, :, None, None], axis=1)  # [5, H, W]

                d_metrics_views = []
                corr_pred_list, corr_gt_list = [], []
                for k_i in range(len(INPUT_IDX)):
                    p_gt_w, d_gt, m_v = gt_in_pts_list[k_i]
                    d_pr = pred_r_in[k_i]
                    d_metrics_views.append(compute_depth_metrics(d_pr, d_gt, m_v))
                    ok = m_v & np.isfinite(d_gt) & (d_gt > DEPTH_MIN) & (d_gt < DEPTH_MAX) & np.isfinite(d_pr) & (d_pr > 1e-4)
                    if ok.any():
                        corr_pred_list.append(pa_xyz[k_i].transpose(1, 2, 0)[ok])
                        corr_gt_list.append(p_gt_w[ok])

                # 2. Held-out rendered depth via gsplat (RGB+ED) — sensitive to corner GS masking too!
                gs = result.gaussians[0]
                rnd_out = render_opencv_cam_gsplat(
                    gs, out_size, out_size,
                    result.c2w_target[0].float(),
                    result.fxfycxcy_target[0].float(),
                    sh_degree=3, near_plane=0.2, render_depth=True,
                )
                rnd_depth = rnd_out["depth"][:, 0].float().cpu().numpy()  # [5, H, W]
                rnd_d_metrics = []
                for k_t, v_t in enumerate(TARGET_IDX):
                    cos_t = tgt_cos_list[k_t]
                    m_t = tgt_mask_list[k_t] & (cos_t > 0.15)
                    z_gt_t = remapped_depths[v_t] * np.clip(cos_t, 0.0, 1.0)
                    rnd_d_metrics.append(compute_depth_metrics(rnd_depth[k_t], z_gt_t, m_t))

                # 3. 3D Point Cloud metrics (active Gaussians opacity > 0.05, Sim(3)-aligned vs full 195-deg GT)
                xyz_all = gs.get_xyz.detach().float().cpu().numpy()
                opa_all = gs.get_opacity.detach().float().squeeze(-1).cpu().numpy()
                active_mask = opa_all > 0.05
                active_gs_pct = float(active_mask.mean() * 100.0)
                pred_active = xyz_all[active_mask]

                if corr_pred_list and len(pred_active) >= 50:
                    corr_pred = np.concatenate(corr_pred_list, axis=0)
                    corr_gt = np.concatenate(corr_gt_list, axis=0)
                    s_sim, R_sim, t_sim = robust_sim3_align(corr_pred, corr_gt)
                    pred_aligned = (s_sim * (pred_active @ R_sim.T) + t_sim[None, :]).astype(np.float32)
                    cloud_metrics = compute_3d_cloud_metrics(pred_aligned, gt_cloud, device)
                else:
                    pred_aligned = np.zeros((0, 3), dtype=np.float32)
                    cloud_metrics = compute_3d_cloud_metrics(pred_aligned, gt_cloud, device)

                row = {
                    "method": method,
                    "label": label,
                    "set": sample["set"],
                    "scene": sample["scene"],
                    "folder": sample["folder"],
                    "depth_absrel": float(np.nanmean([m["absrel"] for m in d_metrics_views])),
                    "depth_rmse_m": float(np.nanmean([m["rmse_m"] for m in d_metrics_views])),
                    "depth_d110": float(np.nanmean([m["d110"] for m in d_metrics_views])),
                    "depth_d125": float(np.nanmean([m["d125"] for m in d_metrics_views])),
                    "render_depth_absrel": float(np.nanmean([m["absrel"] for m in rnd_d_metrics])),
                    "render_depth_d125": float(np.nanmean([m["d125"] for m in rnd_d_metrics])),
                    "active_gs_pct": active_gs_pct,
                }
                row.update(cloud_metrics)
                all_rows.append(row)

                if sample["folder"] in vis_folders:
                    # Save aligned input view 0 depth & aligned 3D cloud for visual plots
                    _, d_gt0, m0 = gt_in_pts_list[0]
                    d_pr0 = pred_r_in[0]
                    ok0 = m0 & (d_gt0 > DEPTH_MIN) & (d_gt0 < DEPTH_MAX) & (d_pr0 > 1e-4)
                    sc0 = float(np.median(d_gt0[ok0] / d_pr0[ok0])) if ok0.any() else 1.0
                    vis_store[sample["folder"]][method] = {
                        "rgb": remapped_imgs[0],
                        "gt_depth": d_gt0,
                        "pred_depth": d_pr0 * sc0,
                        "valid_mask": m0,
                        "depth_absrel": row["depth_absrel"],
                        "depth_d125": row["depth_d125"],
                        "pred_cloud": pred_aligned,
                        "acc_med_m": row["acc_med_m"],
                        "comp_med_m": row["comp_med_m"],
                        "fscore_25cm": row["fscore_25cm"],
                        "outlier_50cm_pct": row["outlier_50cm_pct"],
                    }

                if (idx + 1) % 20 == 0 or (idx + 1) == len(samples):
                    print(f"  [{method}] {idx + 1}/{len(samples)}", flush=True)

            summary = summarise(all_rows)
            write_outputs(all_rows, summary, out_dir)

        for folder in vis_folders:
            scene_name = Path(folder).name
            save_depth_and_cloud_visuals(scene_name, vis_store[folder], gt_clouds_cache[folder], vis_dir)

        print("\n" + (out_dir / "summary_3d.md").read_text(encoding="utf-8"))
    finally:
        depth_reader.close()


if __name__ == "__main__":
    main()
