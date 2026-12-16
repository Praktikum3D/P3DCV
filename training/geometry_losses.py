"""[P3DCV-PLUCKER] Plücker ray losses on pixel correspondences (training/correspondences.py).

For a match (p in view a, q in view b) the predicted camera of the sequence (KB head) and the
predicted poses give two world rays L_a = (o_a, d_a) and L_b = (o_b, d_b), Plücker coordinates
(d, m = o x d). Two losses use them:

1. Plücker reciprocal constraint (``plucker_reciprocal``)
   Two lines meet exactly when their reciprocal product vanishes:
       d_a . m_b + d_b . m_a = (o_b - o_a) . (d_a x d_b) = 0.
   The product scales with the baseline, so it is divided by |o_b - o_a|:
       r_rec = |t . (d_a x d_b)|,  t = (o_b - o_a) / |o_b - o_a|,
   the sine of the angle between d_a and the epipolar plane of (t, d_b): in [0, 1], no depth
   needed, works for every view pair (input or target). It is the epipolar constraint written
   with rays, so it constrains the camera (the map pixel -> ray) and the relative rotation and
   baseline direction, but not the depth. Alex's correspondence-loss branch has the same term
   without a matcher behind it.

2. Ray distance (``ray_distance``)
   If view a is an input view, E-RayZer places a pixel-aligned Gaussian at X = o_a + t(p) d_a
   (predicted depth t). Its distance to the matched ray of view b, as an angle seen from o_b:
       r_dist = |(X - o_b) x d_b| / |X - o_b|   (sine of the reprojection angle),
   scale free and bounded. It ties depth, pose and camera together (gradient into all three).
   When b is the input view instead, the roles swap; when both are, both terms are used.

3. Line distance (``line_distance``, v2)
   Smallest distance between the two lines over the baseline, |t . (d_a x d_b)| / |d_a x d_b|.
   kb-plucker (v1, terms 1 and 2) showed that angular residuals reward a narrow camera: every
   angle between rays shrinks with the field of view, so the camera stayed at its prior. This
   term has no such factor. Pairs whose rays are closer than ``min_ray_angle_sin`` are dropped.

4. Reprojection in pixels (``reprojection``, v2, the recommended term): see the code. Match noise
   is in pixels, so only a pixel residual keeps its minimum at the true camera; the angular ones
   (1-3) are biased towards a narrow camera, and 3 is ill-conditioned for small parallax.

Residuals 1 and 2 are sines in [0, 1] and go through a robust function (Cauchy, scale c per term:
the epipolar sine is much smaller than the reprojection sine for the same camera error) so that
wrong SIFT matches stop pulling, and are weighted by the matcher confidence. Pairs with a tiny
baseline (no epipolar geometry) are dropped. Everything runs in float32 without autocast.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from easydict import EasyDict as edict

from erayzer_core.utils import camera_utils

MIN_BASELINE = 1e-4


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


def rays_at_pixels(
    c2w: torch.Tensor, fxfycxcy: torch.Tensor, radial_coeffs: Optional[torch.Tensor], uv: torch.Tensor,
    width: int, height: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """World rays at arbitrary pixel positions, same model as cam_info_to_plucker.

    c2w [B, 4, 4], fxfycxcy [B, 4] normalised, radial_coeffs [B, 4] (KB) or None (pinhole),
    uv [B, N, 2] pixels (centre convention j + 0.5). -> o [B, N, 3], d [B, N, 3] unit, valid [B, N].
    """
    fx = fxfycxcy[:, 0:1] * width
    fy = fxfycxcy[:, 1:2] * height
    cx = fxfycxcy[:, 2:3] * width
    cy = fxfycxcy[:, 3:4] * height
    x = (uv[..., 0] - cx) / fx
    y = (uv[..., 1] - cy) / fy
    if radial_coeffs is None:
        d = torch.stack([x, y, torch.ones_like(x)], dim=-1)
        valid = torch.ones_like(x, dtype=torch.bool)
    else:
        d, valid = camera_utils.kb_unproject(torch.stack([x, y], dim=-1), radial_coeffs[:, None, :])
    d = torch.einsum("bij,bnj->bni", c2w[:, :3, :3], d)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    o = c2w[:, None, :3, 3].expand_as(d)
    return o, d, valid


def project_to_pixels(
    X: torch.Tensor, c2w: torch.Tensor, fxfycxcy: torch.Tensor, radial_coeffs: Optional[torch.Tensor],
    width: int, height: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """World points X [B, N, 3] -> pixels [B, N, 2] with the same camera model as rays_at_pixels
    (KB: psi(theta) = theta (1 + k1 theta^2 + ...), pinhole: x / z), and a validity mask [B, N]
    (in front for pinhole, theta below ~pi for KB). Differentiable in X, pose and camera."""
    R = c2w[:, :3, :3]
    Xc = torch.einsum("bji,bnj->bni", R, X - c2w[:, None, :3, 3])        # R^T (X - o)
    x, y, z = Xc.unbind(-1)
    if radial_coeffs is None:
        valid = z > 1e-4
        zs = z.clamp_min(1e-4)
        mx, my = x / zs, y / zs
    else:
        r = torch.sqrt(x * x + y * y + 1e-12)
        theta = torch.atan2(r, z)
        th2 = theta * theta
        k = radial_coeffs[:, None, :]
        psi = theta * (1 + th2 * (k[..., 0] + th2 * (k[..., 1] + th2 * (k[..., 2] + th2 * k[..., 3]))))
        mx, my = psi * x / r, psi * y / r
        valid = theta < 0.98 * math.pi
    u = mx * fxfycxcy[:, 0:1] * width + fxfycxcy[:, 2:3] * width
    v = my * fxfycxcy[:, 1:2] * height + fxfycxcy[:, 3:4] * height
    return torch.stack([u, v], dim=-1), valid


def robust(r: torch.Tensor, c: float) -> torch.Tensor:
    """Cauchy, c / 2 * log(1 + (r / c)^2): ~ r^2 / (2c) for small r, only logarithmic growth for
    outliers (wrong matches). c <= 0: plain r."""
    if c <= 0:
        return r
    return 0.5 * c * torch.log1p((r / c) ** 2)


def _sample_map(values: torch.Tensor, uv: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """values [B, C, H, W], uv [B, N, 2] pixels -> [B, N, C] (bilinear)."""
    gx = uv[..., 0] / width * 2.0 - 1.0
    gy = uv[..., 1] / height * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1)[:, :, None, :]
    out = F.grid_sample(values, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out[..., 0].permute(0, 2, 1)


def plucker_losses(
    result: edict, batch: Mapping[str, Any], cfg: Mapping[str, Any], width: int, height: int,
) -> Dict[str, torch.Tensor]:
    """Returns {"plucker_reciprocal", "ray_distance", "corr_count", ...} (float32 scalars).

    result: model output (c2w [b, v, 4, 4], fxfycxcy [(b v), 4], radial_coeffs [(b v), 4] or
    absent, input_idx [b, v_in], input_xyz [b, v_in, 3, H, W]). batch: corr_pairs / corr_uv / corr_w.
    """
    c2w_all = result.c2w.float()
    b, v = c2w_all.shape[:2]
    device = c2w_all.device
    zero = torch.zeros((), device=device)
    out = {"plucker_reciprocal": zero, "ray_distance": zero, "line_distance": zero, "reprojection": zero, "corr_count": zero}
    if "corr_uv" not in batch:
        return out
    pairs = batch["corr_pairs"].to(device).long()        # [b, P, 2]
    uv = batch["corr_uv"].to(device).float()             # [b, P, N, 4]
    w = batch["corr_w"].to(device).float()               # [b, P, N]
    P, N = uv.shape[1], uv.shape[2]
    if P == 0 or not bool((w > 0).any()):
        return out

    f4 = result.fxfycxcy.float().reshape(b, v, 4)
    rc = result.get("radial_coeffs")
    rc = None if rc is None else rc.float().reshape(b, v, 4)
    if bool(cfg.get("detach_pose", False)):
        c2w_all = c2w_all.detach()
    if bool(cfg.get("detach_camera", False)):
        f4 = f4.detach()
        rc = None if rc is None else rc.detach()

    bi = torch.arange(b, device=device)[:, None].expand(b, P)
    ia, ib = pairs[..., 0], pairs[..., 1]                # [b, P]

    def rays(view_idx, pix):
        c = c2w_all[bi, view_idx].reshape(b * P, 4, 4)
        f = f4[bi, view_idx].reshape(b * P, 4)
        k = None if rc is None else rc[bi, view_idx].reshape(b * P, 4)
        o, d, ok = rays_at_pixels(c, f, k, pix.reshape(b * P, N, 2), width, height)
        return o.reshape(b, P, N, 3), d.reshape(b, P, N, 3), ok.reshape(b, P, N)

    o_a, d_a, ok_a = rays(ia, uv[..., :2])
    o_b, d_b, ok_b = rays(ib, uv[..., 2:])
    weight = w * ok_a.float() * ok_b.float()
    base = o_b - o_a
    base_len = base.norm(dim=-1, keepdim=True)
    weight = weight * (base_len[..., 0] > MIN_BASELINE).float()
    t = base / base_len.clamp_min(MIN_BASELINE)
    c_default = float(cfg.get("robust_c", 0.05))
    c_rec = float((cfg.get("plucker_reciprocal", None) or {}).get("robust_c", c_default))
    c_dist = float((cfg.get("ray_distance", None) or {}).get("robust_c", c_default))

    cross = torch.cross(d_a, d_b, dim=-1)
    # 1. reciprocal product / baseline = |t . (d_a x d_b)| (v1, shrinks with the FOV: see below)
    r_rec = (t * cross).sum(-1).abs()
    wsum = weight.sum().clamp_min(1e-6)
    out["plucker_reciprocal"] = (robust(r_rec, c_rec) * weight).sum() / wsum
    out["corr_count"] = (weight > 0).float().sum() / max(b, 1)
    out["reciprocal_deg_median"] = _weighted_median_deg(r_rec, weight)

    # 3. [v2] smallest distance between the two lines, over the baseline:
    #    d_min / |o_b - o_a| = |t . (d_a x d_b)| / |d_a x d_b| = |t . n|, n the unit normal of the
    #    plane of the two directions. The numerator is the Plücker reciprocal product; dividing by
    #    |d_a x d_b| removes the factor that made v1 smaller for a narrower camera, dividing by the
    #    baseline removes the pose scale. Near-parallel rays (no parallax) are dropped.
    sin_ab = cross.norm(dim=-1)
    min_sin = float((cfg.get("line_distance", None) or {}).get("min_ray_angle_sin", 0.01))
    w_ld = weight * (sin_ab > min_sin).float()
    r_ld = r_rec / sin_ab.clamp_min(min_sin)
    c_ld = float((cfg.get("line_distance", None) or {}).get("robust_c", c_default))
    out["line_distance"] = (robust(r_ld, c_ld) * w_ld).sum() / w_ld.sum().clamp_min(1e-6)
    out["line_distance_median"] = r_ld[w_ld > 0].median().detach() if bool((w_ld > 0).any()) else r_ld.new_tensor(float("nan"))
    out["line_distance_count"] = (w_ld > 0).float().sum() / max(b, 1)

    # 2. ray distance from the predicted Gaussian centre of the input view to the matched ray
    xyz = result.get("input_xyz")
    input_idx = result.get("input_idx")
    slot = None
    if xyz is not None and input_idx is not None:
        xyz = xyz.float()
        v_in = xyz.shape[1]
        slot = torch.full((b, v), -1, dtype=torch.long, device=device)
        slot.scatter_(1, input_idx.long().to(device), torch.arange(v_in, device=device)[None].expand(b, -1))
        terms, wts = [], []
        for src, dst, pix_src, o_d, d_d in ((ia, ib, uv[..., :2], o_b, d_b), (ib, ia, uv[..., 2:], o_a, d_a)):
            s = slot[bi, src]                            # [b, P]
            has = s >= 0
            if not bool(has.any()):
                continue
            maps = xyz[bi, s.clamp_min(0)].reshape(b * P, 3, height, width)
            X = _sample_map(maps, pix_src.reshape(b * P, N, 2), width, height).reshape(b, P, N, 3)
            rel = X - o_d
            r = torch.cross(rel, d_d, dim=-1).norm(dim=-1) / rel.norm(dim=-1).clamp_min(1e-6)
            terms.append(robust(r, c_dist))
            wts.append(weight * has[..., None].float())
        if terms:
            num = sum((tm * wt).sum() for tm, wt in zip(terms, wts))
            den = sum(wt.sum() for wt in wts).clamp_min(1e-6)
            out["ray_distance"] = num / den

    # 4. [v2] reprojection error in PIXELS. The matcher's noise lives in pixels, so this is the
    #    residual whose minimum does not move with the field of view (angular residuals 1-3 are
    #    scaled by the angular size of a pixel and reward a narrow camera under match noise).
    #    The 3D point of a match: the predicted Gaussian centre when the pixel is in an input
    #    view (depth, pose and camera all get a gradient), else the midpoint of the two rays'
    #    closest points (pose and camera). Projected into the other view (both views for the
    #    midpoint) with the predicted camera, error |q_hat - q| in pixels.
    rp_cfg = cfg.get("reprojection", None) or {}
    if float(rp_cfg.get("weight", 0.0)) > 0 or bool(cfg.get("always_compute", False)):
        c_px = float(rp_cfg.get("robust_c_px", 2.0))
        max_px = float(rp_cfg.get("max_px", 64.0))
        def cam(view_idx):
            cc = c2w_all[bi, view_idx].reshape(b * P, 4, 4)
            ff = f4[bi, view_idx].reshape(b * P, 4)
            kk = None if rc is None else rc[bi, view_idx].reshape(b * P, 4)
            return cc, ff, kk
        cam_a, cam_b = cam(ia), cam(ib)
        # midpoint of the closest points of the two lines
        w0 = o_a - o_b
        a_ = (d_a * d_b).sum(-1)
        dd = (d_a * w0).sum(-1)
        ee = (d_b * w0).sum(-1)
        den = (1 - a_ * a_).clamp_min(1e-6)
        s_a = (a_ * ee - dd) / den
        s_b = (ee - a_ * dd) / den
        X_mid = 0.5 * ((o_a + s_a[..., None] * d_a) + (o_b + s_b[..., None] * d_b))
        # near-parallel rays (no parallax) are dropped; a point behind either camera is NOT dropped
        # but counted at max_px, otherwise a wrong camera could escape by making every match invalid
        ok_mid = weight * (cross.norm(dim=-1) > float(rp_cfg.get("min_ray_angle_sin", 0.01))).float()
        front_mid = (s_a > 0) & (s_b > 0)
        num = torch.zeros((), device=device)
        den_w = torch.zeros((), device=device)
        px_all, w_all = [], []

        def add(X, cam_dst, q, w_, front=None):
            nonlocal num, den_w
            qh, ok = project_to_pixels(X.reshape(b * P, N, 3), *cam_dst, width, height)
            ok = ok.reshape(b, P, N)
            if front is not None:
                ok = ok & front
            err = (qh.reshape(b, P, N, 2) - q).norm(dim=-1).clamp_max(max_px)
            err = torch.where(ok, err, err.new_tensor(max_px))   # unprojectable: maximal error
            w2 = w_
            num = num + (robust(err, c_px) * w2).sum()
            den_w = den_w + w2.sum()
            px_all.append(err.detach()[w2 > 0])

        sources = []
        if xyz is not None and input_idx is not None:
            for src, cam_dst, pix_src, q_dst in ((ia, cam_b, uv[..., :2], uv[..., 2:]), (ib, cam_a, uv[..., 2:], uv[..., :2])):
                s_ = slot[bi, src]
                has = (s_ >= 0)
                if bool(has.any()):
                    maps = xyz[bi, s_.clamp_min(0)].reshape(b * P, 3, height, width)
                    X = _sample_map(maps, pix_src.reshape(b * P, N, 2), width, height).reshape(b, P, N, 3)
                    add(X, cam_dst, q_dst, weight * has[..., None].float())
                    sources.append(has)
        # pairs without an input view: the triangulated midpoint, into both views
        no_input = torch.ones(b, P, dtype=torch.bool, device=device)
        if xyz is not None and input_idx is not None:
            no_input = (slot[bi, ia] < 0) & (slot[bi, ib] < 0)
        # off by default: with match noise the midpoint is biased (minimum ~15% off the true focal
        # length in tests/test_plucker_losses.py), the depth-based reprojection is not
        if bool(rp_cfg.get("midpoint", False)) and bool(no_input.any()):
            wm = ok_mid * no_input[..., None].float()
            add(X_mid, cam_a, uv[..., :2], wm, front_mid)
            add(X_mid, cam_b, uv[..., 2:], wm, front_mid)
        out["reprojection"] = num / den_w.clamp_min(1e-6)
        allpx = torch.cat(px_all) if px_all else torch.zeros(0, device=device)
        out["reprojection_px_median"] = allpx.median() if allpx.numel() else torch.tensor(float("nan"), device=device)
    return out


@torch.no_grad()
def _weighted_median_deg(r: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    sel = r[weight > 0]
    if sel.numel() == 0:
        return r.new_tensor(float("nan"))
    return torch.rad2deg(torch.asin(sel.clamp(0, 1).median()))
