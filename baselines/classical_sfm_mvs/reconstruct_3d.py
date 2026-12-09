"""Multi-view 3D reconstruction from a set of TartanAir-V2 images on macOS (Apple Silicon).

Input : only the RGB images of one trajectory (no poses, no intrinsics, no depth).
Output: estimated cameras + intrinsics, a dense coloured point cloud, rendered novel
        views / videos and an interactive 3D viewer. Ground truth is used ONLY at the
        end for evaluation and for a side-by-side reference.

Pipeline
  1. Structure-from-Motion (COLMAP via pycolmap, CPU): SIFT features, sequential
     matching, incremental mapping + bundle adjustment -> camera poses, focal length,
     sparse 3D points.
  2. Multi-View Stereo (own plane-sweep implementation in PyTorch, runs on Apple MPS):
     per-view depth maps from photo-consistency (ZNCC) with covisible neighbour views.
  3. Depth-map fusion with a geometric consistency check -> dense point cloud.
  4. Evaluation against TartanAir ground truth (Sim(3) alignment, ATE, rotation error,
     focal error, depth error, point-cloud accuracy / completeness, held-out view PSNR).
  5. Rendering: novel views, fly-through and "dollhouse" videos, PLY files and an
     interactive three.js viewer.

    python3 reconstruct_3d.py                      # P000, every 2nd frame
    python3 reconstruct_3d.py --traj P003 --step 3 # another trajectory
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

# pycolmap and torch ship different OpenMP runtimes that abort when loaded into the same
# process. SfM therefore runs in a child process (--sfm-only) that never imports torch.
if "--sfm-only" in sys.argv:
    import pycolmap  # noqa: E402
else:
    import torch  # noqa: E402
    import torch.nn.functional as F  # noqa: E402

PROJECT_DIR = Path.home() / "Desktop" / "3DV_Praktikum"
DATA_ROOT = PROJECT_DIR / "data_tartanair_v2" / "ArchVizTinyHouseDay" / "Data_easy"

# TartanAir-V2 pinhole cameras (lcam_front): 640x640, 90 deg FoV.
GT_FOCAL, GT_C, IMG_SIZE = 320.0, 320.0, 640
# NED body axes (x forward, y right, z down) -> OpenCV camera axes (x right, y down, z forward).
R_CV_FROM_BODY = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def load_gt_c2w(traj_dir: Path) -> np.ndarray:
    """Ground-truth camera-to-world matrices: world = NED, camera axes = OpenCV."""
    poses = np.loadtxt(traj_dir / "pose_lcam_front.txt").reshape(-1, 7)
    c2w = np.tile(np.eye(4), (len(poses), 1, 1))
    for i, p in enumerate(poses):
        c2w[i, :3, :3] = Rotation.from_quat(p[3:7]).as_matrix() @ R_CV_FROM_BODY.T
        c2w[i, :3, 3] = p[:3]
    return c2w


def read_depth(path: Path) -> np.ndarray:
    rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return np.squeeze(rgba.view("<f4"), axis=-1).astype(np.float32)


def read_rgb(path: Path, size: int | None = None) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    if size is not None and img.shape[0] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def frame_of(name: str) -> int:
    return int(Path(name).stem.split("_")[0])


# ----------------------------------------------------------------------------- geometry
def align_sim3_poses(est_c2w: np.ndarray, gt_c2w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Find s, R, t aligning estimated c2w poses to ground-truth c2w poses.

    Uses camera orientations for R (SVD projection of sum(R_gt @ R_est.T) onto SO(3))
    so near-collinear trajectories never suffer roll ambiguity around the motion axis,
    then solves closed-form least-squares s and t from the camera centers.
    """
    M = sum(gt_c2w[i, :3, :3] @ est_c2w[i, :3, :3].T for i in range(len(est_c2w)))
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    src = (R @ est_c2w[:, :3, 3].T).T
    dst = gt_c2w[:, :3, 3]
    xs, xd = src - src.mean(0), dst - dst.mean(0)
    s = float(np.sum(xs * xd) / max(np.sum(xs * xs), 1e-12))
    t = dst.mean(0) - s * src.mean(0)
    return s, R, t


def backproject(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v, u = np.nonzero(mask)
    d = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    pts_cam = np.stack([x, y, d], 1)
    return pts_cam @ c2w[:3, :3].T + c2w[:3, 3]


def voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor(pts / voxel).astype(np.int64)
    keys -= keys.min(0)
    dims = keys.max(0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out_p = np.zeros((len(counts), 3))
    out_c = np.zeros((len(counts), 3))
    np.add.at(out_p, inv, pts)
    np.add.at(out_c, inv, cols.astype(np.float64))
    return (out_p / counts[:, None]).astype(np.float32), (out_c / counts[:, None]).astype(np.uint8)


def look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0.0, 0.0, -1.0])) -> np.ndarray:
    """OpenCV camera-to-world looking from eye to target in the NED world (up = -z)."""
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([r, d, f], 1)
    c2w[:3, 3] = eye
    return c2w


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# ----------------------------------------------------------------------------- 1. SfM
def run_sfm(image_dir: Path, work: Path, max_features: int, overlap: int):
    db = work / "database.db"
    sparse_dir = work / "sparse"
    if db.exists():
        db.unlink()
    shutil.rmtree(sparse_dir, ignore_errors=True)
    sparse_dir.mkdir(parents=True)

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_PINHOLE"  # one unknown focal length, refined by BA (self-calibration)
    # Default COLMAP prior is 1.2*W (telephoto), which breaks wide-angle 90-deg FoV initialization.
    # Use a generic wide-angle prior (0.6*W = 384 px != GT 320 px) so BA still self-calibrates f.
    reader.default_focal_length_factor = 0.6
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.max_num_features = max_features
    log("SfM 1/3: SIFT feature extraction")
    pycolmap.extract_features(db, image_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction,
                              device=pycolmap.Device.cpu)

    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = overlap
    pairing.loop_detection = False
    log(f"SfM 2/3: sequential matching (overlap {overlap}) + geometric verification")
    pycolmap.match_sequential(db, pairing_options=pairing, device=pycolmap.Device.cpu)

    log("SfM 3/3: incremental mapping + bundle adjustment")
    opts = pycolmap.IncrementalPipelineOptions()
    opts.random_seed = 42
    models = pycolmap.incremental_mapping(db, image_dir, sparse_dir, options=opts)
    if not models:
        raise SystemExit("SfM failed: no model reconstructed")
    best = max(models.values(), key=lambda r: r.num_reg_images())
    best.write(sparse_dir)
    return best


def _get(obj, attr):
    value = getattr(obj, attr)
    return value() if callable(value) else value


def sfm_stage(args, out: Path) -> None:
    """Child process: run COLMAP SfM and export everything needed as sfm.npz (no torch here)."""
    t0 = time.time()
    rec = run_sfm(out / "images", out, args.max_features, args.overlap)
    cam = next(iter(rec.cameras.values()))
    names, c2ws, image_ids = [], [], []
    for iid, img in rec.images.items():
        if not _get(img, "has_pose"):
            continue
        M = np.asarray(_get(img, "cam_from_world").matrix())
        c2w = np.eye(4)
        c2w[:3, :3] = M[:, :3].T
        c2w[:3, 3] = -M[:, :3].T @ M[:, 3]
        names.append(img.name)
        c2ws.append(c2w)
        image_ids.append(iid)
    pids = list(rec.points3D.keys())
    obs_img, obs_pt = [], []
    for k, pid in enumerate(pids):
        for el in rec.points3D[pid].track.elements:
            obs_img.append(el.image_id)
            obs_pt.append(k)
    np.savez(out / "sfm.npz",
             K=np.asarray(cam.calibration_matrix()), focal=float(cam.params[0]),
             names=np.array(names), c2w=np.stack(c2ws), image_ids=np.array(image_ids),
             xyz=np.array([rec.points3D[p].xyz for p in pids]),
             rgb=np.array([rec.points3D[p].color for p in pids], dtype=np.uint8),
             obs_img=np.array(obs_img), obs_pt=np.array(obs_pt),
             reproj_error=float(rec.compute_mean_reprojection_error()), runtime=time.time() - t0)


def load_sfm(path: Path) -> dict:
    z = np.load(path)
    views = {}
    for iid, name, c2w in zip(z["image_ids"], z["names"], z["c2w"]):
        views[int(iid)] = {"name": str(name), "frame": frame_of(str(name)), "c2w": c2w, "points": set()}
    for iid, k in zip(z["obs_img"], z["obs_pt"]):
        if int(iid) in views:
            views[int(iid)]["points"].add(int(k))
    return {"K": z["K"], "focal": float(z["focal"]), "views": views, "xyz": z["xyz"], "rgb": z["rgb"],
            "reproj_error": float(z["reproj_error"]), "runtime": float(z["runtime"])}


# ----------------------------------------------------------------------------- 2. MVS
class PlaneSweepMVS:
    """Fronto-parallel plane sweep with windowed ZNCC, best-k neighbour aggregation."""

    def __init__(self, K: np.ndarray, size: int, device: torch.device, n_planes: int, win: int):
        self.device, self.size, self.n_planes, self.win = device, size, n_planes, win
        self.K = torch.tensor(K, dtype=torch.float32, device=device)
        ys, xs = torch.meshgrid(torch.arange(size, device=device) + 0.5,
                                torch.arange(size, device=device) + 0.5, indexing="ij")
        pix = torch.stack([xs, ys, torch.ones_like(xs)]).reshape(3, -1)
        self.rays = torch.linalg.inv(self.K) @ pix  # [3, HW], z = 1

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, self.win, stride=1, padding=self.win // 2, count_include_pad=False)

    def depth_map(self, ref: np.ndarray, ref_c2w: np.ndarray, nbrs: list[np.ndarray],
                  nbr_c2w: list[np.ndarray], dmin: float, dmax: float):
        with torch.no_grad():
            return self._depth_map_impl(ref, ref_c2w, nbrs, nbr_c2w, dmin, dmax)

    def _depth_map_impl(self, ref: np.ndarray, ref_c2w: np.ndarray, nbrs: list[np.ndarray],
                        nbr_c2w: list[np.ndarray], dmin: float, dmax: float):
        dev, S = self.device, self.size
        ref_t = torch.tensor(ref, device=dev)[None, None]
        nb_t = torch.tensor(np.stack(nbrs), device=dev)[:, None]  # [N,1,S,S]
        n = len(nbrs)
        KR, Kt = [], []
        for c2w in nbr_c2w:
            T = np.linalg.inv(c2w) @ ref_c2w  # ref camera -> neighbour camera
            KR.append(self.K @ torch.tensor(T[:3, :3], dtype=torch.float32, device=dev) @ self.rays)
            Kt.append(self.K @ torch.tensor(T[:3, 3], dtype=torch.float32, device=dev)[:, None])
        KR, Kt = torch.stack(KR), torch.stack(Kt)  # [N,3,HW], [N,3,1]

        mu_r = self._pool(ref_t)
        var_r = (self._pool(ref_t ** 2) - mu_r ** 2).clamp_min(0)
        inv_d = torch.linspace(1.0 / dmin, 1.0 / dmax, self.n_planes, device=dev)
        cost = torch.empty(self.n_planes, S, S, device=dev)
        k = min(3, n)
        for i, idv in enumerate(inv_d):
            proj = KR / idv + Kt
            z = proj[:, 2].clamp_min(1e-6)
            u, v = proj[:, 0] / z, proj[:, 1] / z
            grid = torch.stack([u / S * 2 - 1, v / S * 2 - 1], -1).reshape(n, S, S, 2)
            warped = F.grid_sample(nb_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            valid = ((proj[:, 2] > 0) & (u >= 0) & (u < S) & (v >= 0) & (v < S)).reshape(n, 1, S, S)
            mu_w = self._pool(warped)
            var_w = (self._pool(warped ** 2) - mu_w ** 2).clamp_min(0)
            cov = self._pool(ref_t * warped) - mu_r * mu_w
            ncc = cov / torch.sqrt(var_r * var_w + 1e-6)
            c = torch.where(valid, 1.0 - ncc, torch.full_like(ncc, 2.0))[:, 0]
            cost[i] = torch.topk(c, k, dim=0, largest=False).values.mean(0)

        best_cost, idx = cost.min(0)
        # Sub-plane refinement (parabola through the 3 costs around the minimum, in inverse depth).
        i0 = idx.clamp(1, self.n_planes - 2)
        c_m = cost.gather(0, (i0 - 1)[None])[0]
        c_0 = cost.gather(0, i0[None])[0]
        c_p = cost.gather(0, (i0 + 1)[None])[0]
        denom = c_m - 2 * c_0 + c_p
        offset = torch.where(denom > 1e-6, 0.5 * (c_m - c_p) / denom, torch.zeros_like(denom)).clamp(-0.5, 0.5)
        step = inv_d[1] - inv_d[0]
        depth = 1.0 / (inv_d[i0] + offset * step)
        conf = (best_cost < 0.42) & (idx > 0) & (idx < self.n_planes - 1) & (var_r[0, 0] > 8e-5)
        return depth.cpu().numpy(), conf.cpu().numpy(), best_cost.cpu().numpy()


def geometric_filter(depths: dict, c2ws: dict, nbr_ids: dict, K: np.ndarray, size: int,
                     min_consistent: int = 2, px_thresh: float = 1.5, rel_thresh: float = 0.02) -> dict:
    """Keep depths that re-project consistently into >= min_consistent neighbour depth maps."""
    Kinv = np.linalg.inv(K)
    vv, uu = np.mgrid[0:size, 0:size]
    pix = np.stack([uu + 0.5, vv + 0.5, np.ones_like(uu, dtype=float)], 0).reshape(3, -1)
    out = {}
    for r, d_r in depths.items():
        X_r = Kinv @ pix * d_r.reshape(1, -1)
        count = np.zeros(size * size, dtype=np.int32)
        for j in nbr_ids[r]:
            d_j = depths[j]
            T_jr = np.linalg.inv(c2ws[j]) @ c2ws[r]
            X_j = T_jr[:3, :3] @ X_r + T_jr[:3, 3:4]
            z_j = X_j[2]
            u_j, v_j = K[0, 0] * X_j[0] / np.maximum(z_j, 1e-6) + K[0, 2], K[1, 1] * X_j[1] / np.maximum(z_j, 1e-6) + K[1, 2]
            ui, vi = np.floor(u_j).astype(int), np.floor(v_j).astype(int)
            inb = (z_j > 0) & (ui >= 0) & (ui < size) & (vi >= 0) & (vi < size)
            dj = np.zeros(size * size)
            dj[inb] = d_j[vi[inb], ui[inb]]
            ok = inb & (dj > 0)
            X_back = Kinv @ np.stack([u_j, v_j, np.ones_like(u_j)]) * dj
            T_rj = np.linalg.inv(T_jr)
            X_rr = T_rj[:3, :3] @ X_back + T_rj[:3, 3:4]
            z_rr = np.maximum(X_rr[2], 1e-6)
            u_rr, v_rr = K[0, 0] * X_rr[0] / z_rr + K[0, 2], K[1, 1] * X_rr[1] / z_rr + K[1, 2]
            err_px = np.hypot(u_rr - pix[0], v_rr - pix[1])
            err_rel = np.abs(z_rr - X_r[2]) / np.maximum(X_r[2], 1e-6)
            count += (ok & (err_px < px_thresh) & (err_rel < rel_thresh)).astype(np.int32)
        out[r] = (count >= min_consistent).reshape(size, size) & (d_r > 0)
    return out


# ----------------------------------------------------------------------------- 5. rendering
def render_points(pts: np.ndarray, cols: np.ndarray, c2w: np.ndarray, K: np.ndarray, size: int,
                  point_size: float = 0.02, max_radius: int = 3, bg=(24, 24, 28)):
    """Z-buffered point splatting with depth-adaptive splat size."""
    Xc = (pts - c2w[:3, 3]) @ c2w[:3, :3]
    m = Xc[:, 2] > 0.05
    Xc, col = Xc[m], cols[m]
    z = Xc[:, 2]
    u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
    rad = np.clip(np.round(0.5 * K[0, 0] * point_size / z), 0, max_radius).astype(int)
    ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    keep = (ui > -max_radius - 1) & (ui < size + max_radius) & (vi > -max_radius - 1) & (vi < size + max_radius)
    ui, vi, z, col, rad = ui[keep], vi[keep], z[keep], col[keep], rad[keep]
    P, D, C = [], [], []
    for r in range(max_radius + 1):
        s = rad == r
        if not s.any():
            continue
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                uu, vv = ui[s] + dx, vi[s] + dy
                ok = (uu >= 0) & (uu < size) & (vv >= 0) & (vv < size)
                P.append(vv[ok] * size + uu[ok])
                D.append(z[s][ok])
                C.append(col[s][ok])
    img = np.empty((size * size, 3), np.uint8)
    img[:] = bg
    depth = np.full(size * size, np.inf, np.float32)
    if P:
        P, D, C = np.concatenate(P), np.concatenate(D), np.concatenate(C)
        order = np.lexsort((D, P))
        Ps = P[order]
        first = np.ones(len(Ps), bool)
        first[1:] = Ps[1:] != Ps[:-1]
        sel = order[first]
        img[P[sel]] = C[sel]
        depth[P[sel]] = D[sel]
    return img.reshape(size, size, 3), depth.reshape(size, size)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    data = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    data["red"], data["green"], data["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(pts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(data.tobytes())


VIEWER_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D reconstruction - __TITLE__</title>
<style>
 body{margin:0;background:#18181c;color:#eee;font-family:-apple-system,Helvetica,sans-serif;overflow:hidden}
 #panel{position:absolute;top:10px;left:10px;background:rgba(0,0,0,.65);padding:12px 14px;border-radius:8px;font-size:13px;line-height:1.7;max-width:330px}
 #panel h3{margin:0 0 6px 0;font-size:15px} input[type=range]{width:180px}
</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="panel"><h3>__TITLE__</h3>
 <label><input type="checkbox" id="dense" checked> Dense MVS reconstruction (images only)</label><br>
 <label><input type="checkbox" id="sparse"> Sparse SfM points (images only)</label><br>
 <label><input type="checkbox" id="gt"> Ground-truth reference (GT depth + GT poses)</label><br>
 <label><input type="checkbox" id="cams" checked> Cameras: <span style="color:#ff5050">estimated</span> / <span style="color:#50c8ff">GT path</span></label><br>
 Ceiling cut: <input type="range" id="cut" min="0" max="1" step="0.005" value="__CUT__"><br>
 Point size: <input type="range" id="psize" min="1" max="8" step="0.5" value="2.5"><br>
 <small>Mouse: rotate (left), pan (right), zoom (wheel). Units: metres.</small>
</div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const DATA = __DATA__;
function f32(b){const s=atob(b);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Float32Array(u.buffer);}
function u8(b){const s=atob(b);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u;}
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(devicePixelRatio);renderer.setSize(innerWidth,innerHeight);
renderer.localClippingEnabled=true;document.body.appendChild(renderer.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color(0x18181c);
const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,0.01,200);
const controls=new OrbitControls(camera,renderer.domElement);
const [ymin,ymax]=DATA.yrange;const plane=new THREE.Plane(new THREE.Vector3(0,-1,0),ymax);
const materials=[];
function cloud(c){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(f32(c.pos),3));
 g.setAttribute('color',new THREE.BufferAttribute(u8(c.col),3,true));
 const m=new THREE.PointsMaterial({size:2.5,sizeAttenuation:false,vertexColors:true,clippingPlanes:[plane]});materials.push(m);
 const p=new THREE.Points(g,m);scene.add(p);return p;}
const layers={dense:cloud(DATA.dense),sparse:cloud(DATA.sparse),gt:cloud(DATA.gt)};
layers.sparse.visible=false;layers.gt.visible=false;
const camGroup=new THREE.Group();scene.add(camGroup);
const est=f32(DATA.cams_est);const s=0.08;
for(let i=0;i<est.length;i+=15){const c=new THREE.Vector3(est[i],est[i+1],est[i+2]);
 const pts=[];for(let k=0;k<4;k++){pts.push(c,new THREE.Vector3(est[i+3+3*k],est[i+4+3*k],est[i+5+3*k]));}
 for(let k=0;k<4;k++){pts.push(new THREE.Vector3(est[i+3+3*k],est[i+4+3*k],est[i+5+3*k]),new THREE.Vector3(est[i+3+3*((k+1)%4)],est[i+4+3*((k+1)%4)],est[i+5+3*((k+1)%4)]));}
 camGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:0xff5050})));}
const gtp=f32(DATA.cams_gt);const gpts=[];for(let i=0;i<gtp.length;i+=3)gpts.push(new THREE.Vector3(gtp[i],gtp[i+1],gtp[i+2]));
camGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(gpts),new THREE.LineBasicMaterial({color:0x50c8ff})));
const ctr=new THREE.Vector3(...DATA.center);controls.target.copy(ctr);
camera.position.set(ctr.x+DATA.radius*0.9,ctr.y+DATA.radius*1.1,ctr.z+DATA.radius*0.9);controls.update();
for(const k of ['dense','sparse','gt'])document.getElementById(k).onchange=e=>layers[k].visible=e.target.checked;
document.getElementById('cams').onchange=e=>camGroup.visible=e.target.checked;
const cut=document.getElementById('cut');const upd=()=>{plane.constant=ymin+(ymax-ymin)*parseFloat(cut.value);};cut.oninput=upd;upd();
document.getElementById('psize').oninput=e=>materials.forEach(m=>m.size=parseFloat(e.target.value));
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
(function loop(){requestAnimationFrame(loop);controls.update();renderer.render(scene,camera);})();
</script></body></html>
"""


def ned_to_three(p: np.ndarray) -> np.ndarray:
    """NED (x north, y east, z down) -> three.js (x east, y up, z south)."""
    return np.stack([p[:, 1], -p[:, 2], -p[:, 0]], 1).astype(np.float32)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def subsample(pts, cols, n_max, seed=0):
    if len(pts) <= n_max:
        return pts, cols
    idx = np.random.default_rng(seed).choice(len(pts), n_max, replace=False)
    return pts[idx], cols[idx]


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", default="P005")
    ap.add_argument("--step", type=int, default=2, help="use every n-th frame; the others are held out")
    ap.add_argument("--mvs-size", type=int, default=320, help="MVS resolution (images are 640x640)")
    ap.add_argument("--planes", type=int, default=128)
    ap.add_argument("--neighbors", type=int, default=6)
    ap.add_argument("--max-features", type=int, default=4096)
    ap.add_argument("--overlap", type=int, default=10)
    ap.add_argument("--voxel", type=float, default=0.01, help="voxel size in metres for the final clouds")
    ap.add_argument("--reuse-sfm", action="store_true", help="reuse an existing sparse model")
    ap.add_argument("--sfm-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    t_start = time.time()
    traj_dir = DATA_ROOT / args.traj
    out = PROJECT_DIR / "outputs" / f"recon_{args.traj}"
    image_dir = out / "images"
    out.mkdir(parents=True, exist_ok=True)
    if args.sfm_only:
        sfm_stage(args, out)
        return
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    all_files = sorted((traj_dir / "image_lcam_front").glob("*.png"))
    used_frames = list(range(0, len(all_files), args.step))
    held_out = [i for i in range(len(all_files)) if i % args.step != 0]
    gt_c2w = load_gt_c2w(traj_dir)
    log(f"{args.traj}: {len(all_files)} frames, {len(used_frames)} used as input, {len(held_out)} held out, device={device}")

    # ---- 1. SfM (separate process, see the import note at the top)
    sfm_file = out / "sfm.npz"
    if not (args.reuse_sfm and sfm_file.exists()):
        shutil.rmtree(image_dir, ignore_errors=True)
        image_dir.mkdir(parents=True)
        for i in used_frames:  # only the RGB files are given to the reconstruction
            shutil.copy(all_files[i], image_dir / all_files[i].name)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--sfm-only", "--traj", args.traj,
               "--max-features", str(args.max_features), "--overlap", str(args.overlap)]
        subprocess.run(cmd, check=True)
    else:
        log("SfM: reusing existing sfm.npz")
    sfm = load_sfm(sfm_file)
    t_sfm = sfm["runtime"]
    views = sfm["views"]
    log(f"SfM done in {t_sfm:.0f}s: {len(views)}/{len(used_frames)} images registered, "
        f"{len(sfm['xyz'])} sparse points, focal {sfm['focal']:.1f}px (GT {GT_FOCAL:.0f})")

    # ---- 2. MVS
    t0 = time.time()
    scale_px = args.mvs_size / IMG_SIZE
    K_mvs = sfm["K"].copy()
    K_mvs[:2] *= scale_px
    mvs = PlaneSweepMVS(K_mvs, args.mvs_size, device, args.planes, win=7)
    ids = sorted(views, key=lambda i: views[i]["frame"])
    gray, color = {}, {}
    for i in ids:
        rgb = read_rgb(image_dir / views[i]["name"], args.mvs_size)
        color[i] = rgb
        gray[i] = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0)
    centers = {i: views[i]["c2w"][:3, 3] for i in ids}

    nbr_ids, depths, confs, ranges = {}, {}, {}, {}
    for n_done, r in enumerate(ids):
        c2w_r = views[r]["c2w"]
        vis = np.array(sorted(views[r]["points"]), dtype=int)
        Xc = (sfm["xyz"][vis] - c2w_r[:3, 3]) @ c2w_r[:3, :3] if len(vis) else np.zeros((0, 3))
        zs = Xc[:, 2][Xc[:, 2] > 0] if len(Xc) else np.array([])
        if len(zs) < 20:
            zs = np.linalg.norm(sfm["xyz"] - c2w_r[:3, 3], axis=1)
        dmin, dmax = max(0.6 * np.percentile(zs, 2), 1e-3), 1.4 * np.percentile(zs, 98)
        med = np.median(zs)
        cands = []
        for j in ids:
            if j == r:
                continue
            shared = len(views[r]["points"] & views[j]["points"])
            baseline = np.linalg.norm(centers[r] - centers[j])
            if shared > 30 and baseline > 0.02 * med:
                cands.append((shared, j))
        cands.sort(reverse=True)
        nb = [j for _, j in cands[: args.neighbors]]
        if len(nb) < 2:
            continue
        d, c, _ = mvs.depth_map(gray[r], c2w_r, [gray[j] for j in nb], [views[j]["c2w"] for j in nb], dmin, dmax)
        nbr_ids[r], depths[r], confs[r], ranges[r] = nb, np.where(c, d, 0.0), c, (dmin, dmax)
        if n_done % 10 == 0:
            log(f"MVS {n_done + 1}/{len(ids)}: frame {views[r]['frame']}, {len(nb)} neighbours, "
                f"depth range [{dmin:.2f}, {dmax:.2f}], confident {c.mean() * 100:.0f}%")
    for r in nbr_ids:
        nbr_ids[r] = [j for j in nbr_ids[r] if j in depths]
    c2ws = {i: views[i]["c2w"] for i in depths}
    consistent = geometric_filter(depths, c2ws, nbr_ids, K_mvs, args.mvs_size)
    t_mvs = time.time() - t0

    dense_p, dense_c = [], []
    for r in depths:
        m = consistent[r]
        dense_p.append(backproject(depths[r], K_mvs, c2ws[r], m))
        dense_c.append(color[r][m])
    dense_p, dense_c = np.concatenate(dense_p), np.concatenate(dense_c)
    log(f"MVS + fusion done in {t_mvs:.0f}s: {len(dense_p):,} consistent depth samples")

    # ---- 4a. Sim(3) alignment of the reconstruction to the ground-truth world (evaluation only)
    frames = np.array([views[i]["frame"] for i in ids])
    est_c2w_arr = np.stack([views[i]["c2w"] for i in ids])
    s, R, t = align_sim3_poses(est_c2w_arr, gt_c2w[frames])
    to_gt = lambda p: (s * (R @ p.T)).T + t  # noqa: E731
    aligned_c2w = {}
    for i in ids:
        c2w = np.eye(4)
        c2w[:3, :3] = R @ views[i]["c2w"][:3, :3]
        c2w[:3, 3] = to_gt(views[i]["c2w"][:3, 3][None])[0]
        aligned_c2w[i] = c2w
    ate = np.linalg.norm(np.array([aligned_c2w[i][:3, 3] for i in ids]) - gt_c2w[frames, :3, 3], axis=1)
    rot_err = np.array([rot_angle_deg(gt_c2w[views[i]["frame"], :3, :3].T @ aligned_c2w[i][:3, :3]) for i in ids])

    dense_gt_frame = to_gt(dense_p)
    sparse_gt_frame = to_gt(sfm["xyz"])
    dense_v, dense_vc = voxel_downsample(dense_gt_frame, dense_c, args.voxel)

    # ---- 4b. ground-truth reference cloud (GT depth + GT poses of the same input frames)
    K_gt = np.array([[GT_FOCAL, 0, GT_C], [0, GT_FOCAL, GT_C], [0, 0, 1]]) * np.array([[scale_px], [scale_px], [1]])
    gt_p, gt_c = [], []
    gt_depth_cache = {}
    for i in ids:
        f = views[i]["frame"]
        dgt = cv2.resize(read_depth(traj_dir / "depth_lcam_front" / all_files[f].name.replace(".png", "_depth.png")),
                         (args.mvs_size, args.mvs_size), interpolation=cv2.INTER_NEAREST)
        gt_depth_cache[i] = dgt
        m = (dgt > 0) & (dgt < 12.0)
        gt_p.append(backproject(dgt, K_gt, gt_c2w[f], m))
        gt_c.append(color[i][m])
    gt_v, gt_vc = voxel_downsample(np.concatenate(gt_p), np.concatenate(gt_c), args.voxel)

    # ---- 4c. depth accuracy of MVS (metric after Sim(3) scale)
    abs_rel, d105, d110 = [], [], []
    for r in depths:
        m = consistent[r] & (gt_depth_cache[r] > 0) & (gt_depth_cache[r] < 12.0)
        if m.sum() == 0:
            continue
        pred, gt = depths[r][m] * s, gt_depth_cache[r][m]
        ratio = np.maximum(pred / gt, gt / pred)
        abs_rel.append(np.abs(pred - gt) / gt)
        d105.append(ratio < 1.05)
        d110.append(ratio < 1.10)
    abs_rel, d105, d110 = np.concatenate(abs_rel), np.concatenate(d105), np.concatenate(d110)

    # ---- 4d. point cloud accuracy / completeness against the GT reference
    tree_gt, tree_rec = cKDTree(gt_v), cKDTree(dense_v)
    acc = tree_gt.query(dense_v, k=1)[0]
    comp = tree_rec.query(gt_v, k=1)[0]

    # ---- 5. rendering: held-out novel views (frames never seen by the reconstruction)
    renders_dir = out / "renders"
    renders_dir.mkdir(exist_ok=True)
    psnr_rec, psnr_gt, cover_rec = [], [], []
    fly_frames = []
    for f in range(len(all_files)):
        real = read_rgb(all_files[f], args.mvs_size)
        img_rec, dep_rec = render_points(dense_v, dense_vc, gt_c2w[f], K_gt, args.mvs_size, point_size=0.015)
        img_gt, dep_gt = render_points(gt_v, gt_vc, gt_c2w[f], K_gt, args.mvs_size, point_size=0.015)
        if f in held_out:
            for img, dep, store in ((img_rec, dep_rec, psnr_rec), (img_gt, dep_gt, psnr_gt)):
                m = np.isfinite(dep)
                if m.mean() > 0.15:
                    mse = ((img[m].astype(np.float64) - real[m]) ** 2).mean() / 255.0 ** 2
                    store.append(10 * np.log10(1.0 / max(mse, 1e-10)))
            if np.isfinite(dep_rec).mean() > 0.15:
                cover_rec.append(np.isfinite(dep_rec).mean())
        tag = "HELD-OUT (novel view)" if f in held_out else "input view"
        fly_frames.append(np.concatenate([label(real, f"real frame {f}"),
                                          label(img_rec, f"ours: images only ({tag})"),
                                          label(img_gt, "GT depth+pose reference")], 1))
    write_video(fly_frames, out / "video_flythrough.mp4", fps=10)
    reg_frames_set = set(frames.tolist())
    covered_held_out = [f for f in held_out if (f - 1) in reg_frames_set or (f + 1) in reg_frames_set]
    pick_pool = covered_held_out if covered_held_out else held_out
    for f in pick_pool[:: max(1, len(pick_pool) // 4)][:4]:
        cv2.imwrite(str(renders_dir / f"novel_view_frame_{f:03d}.png"), cv2.cvtColor(fly_frames[f], cv2.COLOR_RGB2BGR))

    # ---- 5b. "dollhouse" orbit with the ceiling removed
    up_rec, up_gt = -dense_v[:, 2], -gt_v[:, 2]
    cam_up = -gt_c2w[:, 2, 3]
    cut_up = cam_up.max() + 0.15
    keep_rec, keep_gt = up_rec < cut_up, up_gt < cut_up
    center = np.median(gt_v[keep_gt], axis=0)
    extent = np.percentile(gt_v[keep_gt][:, :2], 95, axis=0) - np.percentile(gt_v[keep_gt][:, :2], 5, axis=0)
    radius = 0.95 * float(np.linalg.norm(extent))
    K_orbit = np.array([[300.0, 0, 240], [0, 300.0, 240], [0, 0, 1]])
    orbit_frames = []
    for a in np.linspace(0, 2 * np.pi, 144, endpoint=False):
        eye = center + np.array([radius * np.cos(a), radius * np.sin(a), -radius * 0.9])
        c2w = look_at(eye, center)
        img_rec, _ = render_points(dense_v[keep_rec], dense_vc[keep_rec], c2w, K_orbit, 480, point_size=0.03)
        img_gt, _ = render_points(gt_v[keep_gt], gt_vc[keep_gt], c2w, K_orbit, 480, point_size=0.03)
        orbit_frames.append(np.concatenate([label(img_rec, "Reconstruction from images only (SfM + MVS)"),
                                            label(img_gt, "Ground-truth reference (GT depth + GT poses)")], 1))
    write_video(orbit_frames, out / "video_dollhouse_orbit.mp4", fps=24)
    cv2.imwrite(str(renders_dir / "dollhouse_view.png"), cv2.cvtColor(orbit_frames[18], cv2.COLOR_RGB2BGR))

    # ---- 5c. files: PLY clouds + interactive viewer
    write_ply(out / "dense_reconstruction.ply", dense_v, dense_vc)
    write_ply(out / "sparse_sfm_points.ply", sparse_gt_frame.astype(np.float32), sfm["rgb"])
    write_ply(out / "gt_reference.ply", gt_v, gt_vc)

    frustums = []
    half = 0.08
    for i in ids:
        c2w = aligned_c2w[i]
        corners = [c2w[:3, :3] @ np.array([sx * half, sy * half, half * 1.2]) + c2w[:3, 3]
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        frustums.append(ned_to_three(np.stack([c2w[:3, 3], *corners])).reshape(-1))
    dp, dc = subsample(dense_v, dense_vc, 350_000)
    gp, gc = subsample(gt_v, gt_vc, 250_000)
    three_all = ned_to_three(gt_v)
    data = {
        "dense": {"pos": b64(ned_to_three(dp)), "col": b64(dc)},
        "sparse": {"pos": b64(ned_to_three(sparse_gt_frame)), "col": b64(sfm["rgb"])},
        "gt": {"pos": b64(ned_to_three(gp)), "col": b64(gc)},
        "cams_est": b64(np.concatenate(frustums).astype(np.float32)),
        "cams_gt": b64(ned_to_three(gt_c2w[:, :3, 3])),
        "center": ned_to_three(center[None])[0].tolist(),
        "radius": radius,
        "yrange": [float(np.percentile(three_all[:, 1], 0.5)), float(three_all[:, 1].max())],
    }
    y0, y1 = data["yrange"]
    html = (VIEWER_TEMPLATE.replace("__TITLE__", f"TartanAir-V2 ArchVizTinyHouseDay {args.traj}")
            .replace("__CUT__", f"{np.clip((cut_up - y0) / (y1 - y0), 0, 1):.3f}")
            .replace("__DATA__", json.dumps(data)))
    (out / "viewer_3d.html").write_text(html)

    # ---- figures: trajectory + depth examples
    fig = plt.figure(figsize=(13, 5.5))
    ax = fig.add_subplot(1, 2, 1)
    est_al = np.array([aligned_c2w[i][:3, 3] for i in ids])
    ax.plot(gt_c2w[:, :3, 3][:, 1], gt_c2w[:, :3, 3][:, 0], "-", c="tab:blue", label="ground truth (all frames)")
    ax.plot(est_al[:, 1], est_al[:, 0], "o", ms=3.5, c="tab:red", label="estimated by SfM (Sim(3)-aligned)")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"Top view: camera trajectory, ATE RMSE {np.sqrt((ate ** 2).mean()) * 100:.1f} cm")
    ax = fig.add_subplot(1, 2, 2)
    ax.plot(frames, ate * 100, "o-", ms=3, label="position error [cm]")
    ax.plot(frames, rot_err, "s-", ms=3, label="rotation error [deg]")
    ax.set_xlabel("frame")
    ax.legend()
    ax.set_title("Per-frame camera error after Sim(3) alignment")
    plt.tight_layout()
    fig.savefig(out / "fig_trajectory.png", dpi=140)
    plt.close(fig)

    ex = [r for r in list(depths)[:: max(1, len(depths) // 3)]][:3]
    fig, axes = plt.subplots(len(ex), 4, figsize=(14, 3.6 * len(ex)))
    for row, r in enumerate(ex):
        dgt = gt_depth_cache[r]
        dpr = np.where(consistent[r], depths[r] * s, np.nan)
        vmax = np.percentile(dgt[dgt < 12], 98)
        err = np.abs(dpr - dgt) / dgt
        for col, (im, title, kw) in enumerate((
                (color[r], f"input frame {views[r]['frame']}", {}),
                (dpr, "MVS depth (images only, filtered)", {"cmap": "turbo", "vmin": 0, "vmax": vmax}),
                (np.where(dgt < 12, dgt, np.nan), "GT depth", {"cmap": "turbo", "vmin": 0, "vmax": vmax}),
                (err, "relative error (0 - 10%)", {"cmap": "magma", "vmin": 0, "vmax": 0.1}))):
            axes[row, col].imshow(im, **kw)
            axes[row, col].set_title(title)
            axes[row, col].axis("off")
    plt.tight_layout()
    fig.savefig(out / "fig_mvs_depth.png", dpi=120)
    plt.close(fig)

    metrics = {
        "trajectory": args.traj,
        "frames_total": len(all_files),
        "frames_input": len(used_frames),
        "frames_held_out": len(held_out),
        "sfm": {
            "registered_images": len(views),
            "sparse_points": int(len(sfm["xyz"])),
            "mean_reprojection_error_px": round(sfm["reproj_error"], 3),
            "estimated_focal_px": round(sfm["focal"], 2),
            "gt_focal_px": GT_FOCAL,
            "focal_error_pct": round(abs(sfm["focal"] - GT_FOCAL) / GT_FOCAL * 100, 2),
            "sim3_scale_to_metres": round(s, 4),
            "ate_rmse_cm": round(float(np.sqrt((ate ** 2).mean())) * 100, 2),
            "ate_median_cm": round(float(np.median(ate)) * 100, 2),
            "rotation_error_median_deg": round(float(np.median(rot_err)), 3),
            "rotation_error_max_deg": round(float(rot_err.max()), 3),
            "runtime_s": round(t_sfm, 1),
        },
        "mvs": {
            "resolution": args.mvs_size,
            "planes": args.planes,
            "depth_maps": len(depths),
            "pixels_kept_after_consistency_pct": round(float(np.mean([consistent[r].mean() for r in depths])) * 100, 1),
            "depth_abs_rel_mean": round(float(abs_rel.mean()), 4),
            "depth_abs_rel_median": round(float(np.median(abs_rel)), 4),
            "depth_delta_1.05_pct": round(float(d105.mean()) * 100, 1),
            "depth_delta_1.10_pct": round(float(d110.mean()) * 100, 1),
            "runtime_s": round(t_mvs, 1),
        },
        "point_cloud": {
            "voxel_m": args.voxel,
            "dense_points": int(len(dense_v)),
            "gt_reference_points": int(len(gt_v)),
            "accuracy_median_cm": round(float(np.median(acc)) * 100, 2),
            "accuracy_within_5cm_pct": round(float((acc < 0.05).mean()) * 100, 1),
            "completeness_within_5cm_pct": round(float((comp < 0.05).mean()) * 100, 1),
        },
        "novel_views_held_out": {
            "num_views_evaluated": len(psnr_rec),
            "psnr_ours_db": round(float(np.mean(psnr_rec)), 2) if psnr_rec else None,
            "psnr_gt_reference_db": round(float(np.mean(psnr_gt)), 2) if psnr_gt else None,
            "coverage_ours_pct": round(float(np.mean(cover_rec)) * 100, 1) if cover_rec else None,
        },
        "total_runtime_s": round(time.time() - t_start, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    log(f"All outputs written to {out}")


if __name__ == "__main__":
    main()
