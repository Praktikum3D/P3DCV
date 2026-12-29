"""Epipolar losses on matched pixels under the PREDICTED (E)UCM camera, valid beyond 90 degrees.

The matches come from `training/correspondences.py` (batch fields corr_pairs, corr_uv, corr_w, all
views of the sample, pixel centres at j + 0.5). Every term works on unit viewing rays from
`camera_theta`, the camera model of the renderer, so nothing here divides by z and a ray at 120
degrees off axis is as good as one at 10 degrees. Four terms, each switched on by its own weight
under `training.epipolar.<name>` and absent by default (then the training loss is bit for bit the
one without this module):

* ``reprojection`` (Colin's v2 on colin-plucker-ray-distance): the predicted Gaussian centre of an
  INPUT view pixel projected into the other view of the match, error in pixels. Depth, pose and
  camera all get a gradient.
* ``triple`` (Alex's correspondence-loss): |d_a . (t x d_b)| with t the unit baseline, the sine of
  the angle between ray a and the epipolar plane. No depth; the pose is detached by default, so only
  the camera can lower it.
* ``prd`` (projected ray distance, after SCNeRF): the closest points of the two rays, each projected
  into the OTHER view, error in pixels. No depth. Points behind either camera and nearly parallel
  rays are dropped. Pose detached by default.
* ``sampson`` (tangent Sampson error, Terekhov and Larsson, ICCV 2023): the triple product divided by
  the length of its gradient with respect to the four pixel coordinates, which is the reprojection
  error in pixels to first order, for any central camera and any angle. No depth. A camera that
  squeezes all rays together makes the triple product small, but its gradient just as small, so
  unlike ``triple`` this term does not reward a narrow field of view.

The pixel terms use a Cauchy function (scale `robust_c` px) after capping at `max_px`. Everything is
evaluated in float32 with autocast switched off (see `train.plumbline_loss` for why that matters).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from erayzer_core.model.utils_gaussian import UCM_MODELS, _ucm_rho_squared, camera_theta

EPS = 1e-12

DEFAULTS: Dict[str, Dict[str, Any]] = {
    "reprojection": {"weight": 0.0, "robust_c": 2.0, "max_px": 64.0, "ramp": [500, 1000], "detach_pose": False},
    "triple": {"weight": 0.0, "robust_c": 0.0, "ramp": [500, 1000], "detach_pose": True},
    "prd": {"weight": 0.0, "robust_c": 2.0, "max_px": 64.0, "ramp": [500, 1000], "detach_pose": True,
            "min_ray_angle_sin": 0.01},
    "sampson": {"weight": 0.0, "robust_c": 2.0, "max_px": 64.0, "ramp": [500, 1000], "detach_pose": False},
}
TERMS = tuple(DEFAULTS)


def term_config(config_epipolar: Optional[Mapping[str, Any]], name: str) -> Dict[str, Any]:
    return {**DEFAULTS[name], **dict((config_epipolar or {}).get(name, None) or {})}


def enabled_terms(config_epipolar: Optional[Mapping[str, Any]]) -> Tuple[str, ...]:
    return tuple(n for n in TERMS if float(term_config(config_epipolar, n)["weight"]) > 0.0)


def ramp_factor(ramp: Optional[Sequence[float]], step: int) -> float:
    """0 before ramp[0], linear to 1 at ramp[1], 1 after. None or [] means always 1."""
    if not ramp:
        return 1.0
    s0, s1 = float(ramp[0]), float(ramp[1])
    if step <= s0:
        return 0.0
    if step >= s1:
        return 1.0
    return (step - s0) / max(s1 - s0, 1e-9)


def robust(r: torch.Tensor, c: float) -> torch.Tensor:
    """Cauchy, c / 2 * log(1 + (r / c)^2); c <= 0 is the plain r."""
    if c <= 0:
        return r
    return 0.5 * c * torch.log1p((r / c) ** 2)


# ----------------------------------------------------------------------------------------------
# camera model: rays and projection, both in pixels, any angle
# ----------------------------------------------------------------------------------------------

def _shape_params(k: torch.Tensor, camera_model: str):
    alpha = k[..., 4] if camera_model in UCM_MODELS else None
    beta = k[..., 5] if camera_model == "eucm" else None
    return alpha, beta


def pixel_rays(k: torch.Tensor, camera_model: str, uv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unit rays in CAMERA coordinates for pixels uv [..., 2], k [..., d] in pixels.

    Same math as `utils_gaussian.camera_rays`. Returns (d [..., 3], valid [...]); a pixel outside
    the (E)UCM image circle is invalid (camera_theta clamps its square root there).
    """
    x = (uv[..., 0] - k[..., 2]) / k[..., 0]
    y = (uv[..., 1] - k[..., 3]) / k[..., 1]
    valid = torch.ones_like(x, dtype=torch.bool)
    if camera_model == "pinhole":
        d = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    else:
        rho = torch.sqrt(x * x + y * y + EPS)
        alpha, beta = _shape_params(k, camera_model)
        theta = camera_theta(rho, camera_model, alpha, beta)
        s = torch.sin(theta) / rho
        d = torch.stack([x * s, y * s, torch.cos(theta)], dim=-1)
        if camera_model in UCM_MODELS:
            valid = (1 - (2 * alpha - 1) * _ucm_rho_squared(rho, beta)) >= 0
    return d / d.norm(dim=-1, keepdim=True).clamp_min(EPS), valid


def project_points(xc: torch.Tensor, k: torch.Tensor, camera_model: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Points in CAMERA coordinates xc [..., 3] -> pixels [..., 2] and a validity mask [...].

    The forward model of `camera_theta` / `camera_rho`, written out so that no division can reach
    zero in the branch `torch.where` discards (NaN gradients would leak through it otherwise):
    the radius comes from the angle theta = atan2(m, z), not from x / z, so points beyond 90 degrees
    project correctly. Invalid: behind a pinhole, theta above 0.98 pi for fisheye, and for (E)UCM a
    non positive denominator or a radius outside the image circle.
    """
    x, y, z = xc.unbind(-1)
    m = torch.sqrt(x * x + y * y + EPS)
    theta = torch.atan2(m, z)
    if camera_model == "pinhole":
        valid = z > 1e-4
        rho = m / torch.where(valid, z, torch.ones_like(z))
    elif camera_model == "fisheye":
        valid = theta < 0.98 * math.pi
        rho = theta
    else:
        alpha, beta = _shape_params(k, camera_model)
        s, c = torch.sin(theta), torch.cos(theta)
        d = torch.ones_like(s) if beta is None else torch.sqrt((1 + (beta - 1) * s * s).clamp_min(0))
        den = alpha * d + (1 - alpha) * c
        ok = den > 1e-6
        rho = s / torch.where(ok, den, torch.ones_like(den))
        # (1 - alpha) d + alpha z > 0 is the unprojection's branch condition (see camera_theta); for
        # alpha > 0.5 a ray past it lands back inside the image circle at the pixel of a smaller angle.
        unfolded = (1 - alpha) * d + alpha * c > 1e-6
        valid = ok & unfolded & ((1 - (2 * alpha - 1) * _ucm_rho_squared(rho, beta)) >= 0) & (theta < 0.98 * math.pi)
    u = k[..., 0] * rho * x / m + k[..., 2]
    v = k[..., 1] * rho * y / m + k[..., 3]
    return torch.stack([u, v], dim=-1), valid


# ----------------------------------------------------------------------------------------------
# the residuals, on flat match lists
# ----------------------------------------------------------------------------------------------

def _world(c2w: torch.Tensor, d_cam: torch.Tensor) -> torch.Tensor:
    d = torch.einsum("...ij,...j->...i", c2w[..., :3, :3], d_cam)
    return d / d.norm(dim=-1, keepdim=True).clamp_min(EPS)


def _to_cam(c2w: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ji,...j->...i", c2w[..., :3, :3], X - c2w[..., :3, 3])


def triple_residual(k_a, k_b, c2w_a, c2w_b, uv, camera_model):
    """|d_a . (t x d_b)| per match, and the mask of matches that count. uv [..., 4]."""
    da, va = pixel_rays(k_a, camera_model, uv[..., :2])
    db, vb = pixel_rays(k_b, camera_model, uv[..., 2:])
    da, db = _world(c2w_a, da), _world(c2w_b, db)
    base = c2w_b[..., :3, 3] - c2w_a[..., :3, 3]
    length = base.norm(dim=-1, keepdim=True)
    t = base / length.clamp_min(EPS)
    r = (da * torch.cross(t, db, dim=-1)).sum(-1).abs()
    ok = va & vb & (length.squeeze(-1).detach() > 1e-6)
    return torch.where(ok, r, torch.zeros_like(r)), ok


def _ray_jacobian(k, camera_model, uv, c2w, h=0.5):
    """d ray / d pixel in WORLD coordinates, [..., 3, 2], by central differences of h pixels, and
    whether all four neighbours are inside the image circle of the camera."""
    columns, valid = [], None
    for axis in range(2):
        step = torch.zeros(2, dtype=uv.dtype, device=uv.device)
        step[axis] = h
        plus, v1 = pixel_rays(k, camera_model, uv + step)
        minus, v2 = pixel_rays(k, camera_model, uv - step)
        columns.append(torch.einsum("...ij,...j->...i", c2w[..., :3, :3], (plus - minus) / (2 * h)))
        valid = v1 & v2 if valid is None else valid & v1 & v2
    return torch.stack(columns, dim=-1), valid


def sampson_residual(k_a, k_b, c2w_a, c2w_b, uv, camera_model, max_px=64.0):
    """Tangent Sampson error per match in pixels, and the mask of matches that count. uv [..., 4].

    r = |d_a . (t x d_b)| / |[J_a^T (t x d_b), J_b^T (d_a x t)]| with J = d ray / d pixel. The length
    of t cancels. Matches whose epipolar plane is undefined (no baseline, or both rays along it) are
    dropped."""
    da, va = pixel_rays(k_a, camera_model, uv[..., :2])
    db, vb = pixel_rays(k_b, camera_model, uv[..., 2:])
    Ja, ja = _ray_jacobian(k_a, camera_model, uv[..., :2], c2w_a)
    Jb, jb = _ray_jacobian(k_b, camera_model, uv[..., 2:], c2w_b)
    da, db = _world(c2w_a, da), _world(c2w_b, db)
    base = c2w_b[..., :3, 3] - c2w_a[..., :3, 3]
    length = base.norm(dim=-1, keepdim=True)
    t = base / length.clamp_min(EPS)
    na, nb = torch.cross(t, db, dim=-1), torch.cross(da, t, dim=-1)
    grad = torch.cat([torch.einsum("...ij,...i->...j", Ja, na), torch.einsum("...ij,...i->...j", Jb, nb)], dim=-1)
    size = torch.sqrt((grad * grad).sum(-1) + EPS)
    ok = va & vb & ja & jb & (length.squeeze(-1).detach() > 1e-6) & (size.detach() > 1e-5)
    r = ((da * na).sum(-1).abs() / torch.where(ok, size, torch.ones_like(size))).clamp_max(max_px)
    return torch.where(ok, r, torch.zeros_like(r)), ok


def prd_residual(k_a, k_b, c2w_a, c2w_b, uv, camera_model, min_sin=0.01, max_px=64.0):
    """Projected ray distance in pixels: the closest point on ray a projected into view b against the
    matched pixel there, and the closest point on ray b into view a against its pixel, averaged.
    Returns (r [...], ok [...]); behind either camera, near parallel or unprojectable is dropped."""
    da, va = pixel_rays(k_a, camera_model, uv[..., :2])
    db, vb = pixel_rays(k_b, camera_model, uv[..., 2:])
    da, db = _world(c2w_a, da), _world(c2w_b, db)
    oa, ob = c2w_a[..., :3, 3], c2w_b[..., :3, 3]
    # closest points o_a + s_a d_a and o_b + s_b d_b of the two lines (unit directions)
    w0 = oa - ob
    a_ = (da * db).sum(-1)
    dd = (da * w0).sum(-1)
    ee = (db * w0).sum(-1)
    sin = torch.cross(da, db, dim=-1).norm(dim=-1)
    parallel = sin <= min_sin
    den = torch.where(parallel, torch.ones_like(a_), 1 - a_ * a_)
    s_a = (a_ * ee - dd) / den
    s_b = (ee - a_ * dd) / den
    pa = oa + s_a[..., None] * da
    pb = ob + s_b[..., None] * db
    qa_in_b, ok_b = project_points(_to_cam(c2w_b, pa), k_b, camera_model)
    qb_in_a, ok_a = project_points(_to_cam(c2w_a, pb), k_a, camera_model)
    err = 0.5 * ((qa_in_b - uv[..., 2:]).norm(dim=-1).clamp_max(max_px)
                 + (qb_in_a - uv[..., :2]).norm(dim=-1).clamp_max(max_px))
    ok = va & vb & ~parallel & (s_a.detach() > 0) & (s_b.detach() > 0) & ok_a & ok_b
    return torch.where(ok, err, torch.zeros_like(err)), ok


def reprojection_residual(X, k_dst, c2w_dst, q_dst, camera_model, max_px=64.0):
    """3D points X [..., 3] projected into the destination view against its matched pixel, in px.
    An unprojectable point counts as max_px, so a wrong camera cannot escape by invalidating all."""
    q, ok = project_points(_to_cam(c2w_dst, X), k_dst, camera_model)
    err = (q - q_dst).norm(dim=-1).clamp_max(max_px)
    return torch.where(ok, err, torch.full_like(err, max_px)), ok


def _sample_map(maps: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """maps [n, C, H, W], uv [n, N, 2] pixels (centres at j + 0.5) -> [n, N, C], bilinear."""
    h, w = maps.shape[-2:]
    gx = uv[..., 0] / w * 2 - 1
    gy = uv[..., 1] / h * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[:, :, None, :]
    out = F.grid_sample(maps, grid, mode="bilinear", align_corners=False, padding_mode="border")
    return out[..., 0].transpose(1, 2)


# ----------------------------------------------------------------------------------------------
# entry point for train.compute_loss
# ----------------------------------------------------------------------------------------------

def epipolar_losses(result, batch, config_epipolar, camera_model: str, step: int) -> Optional[Dict[str, torch.Tensor]]:
    """Weighted total and per term statistics, or None when no term is on or the batch has no matches.

    Keys: ``total`` (already weighted and ramped), and per enabled term ``<name>`` (the unweighted
    robust mean) and ``<name>_px`` / ``<name>_median`` for logging, plus ``corr_count`` (valid matches
    per sample)."""
    terms = enabled_terms(config_epipolar)
    if not terms or "corr_uv" not in batch:
        return None
    uv = batch["corr_uv"]
    device = uv.device
    with torch.autocast(device_type=device.type, enabled=False):
        uv = uv.float()                                         # [b, P, N, 4]
        wts = batch["corr_w"].float()                           # [b, P, N]
        pairs = batch["corr_pairs"].long()                      # [b, P, 2]
        b, P, N, _ = uv.shape
        h, w = result.image.shape[-2:]
        v_all = result.c2w.shape[1]
        c2w = result.c2w.float()                                # [b, v_all, 4, 4]
        k = result.fxfycxcy.float().reshape(b, v_all, -1).clone()
        scale = torch.tensor([w, h, w, h], dtype=k.dtype, device=device)
        k = torch.cat([k[..., :4] * scale, k[..., 4:]], dim=-1)  # pixels, alpha / beta as they are
        bi = torch.arange(b, device=device)[:, None].expand(b, P)
        ia, ib = pairs[..., 0], pairs[..., 1]
        ka = k[bi, ia][:, :, None, :].expand(b, P, N, k.shape[-1])
        kb = k[bi, ib][:, :, None, :].expand(b, P, N, k.shape[-1])
        out: Dict[str, torch.Tensor] = {}
        total = torch.zeros((), device=device)
        out["corr_count"] = (wts > 0).float().sum() / max(b, 1)

        def pose(idx, detach):
            p = c2w[bi, idx]
            p = p.detach() if detach else p
            return p[:, :, None].expand(b, P, N, 4, 4)

        def reduce(r, wgt, c):
            # per sample weighted mean, then the mean over samples, so a sample with a bad camera
            # keeps its weight (see train.plumbline_loss on trimming across a batch)
            rr = robust(r, c) * wgt
            num = rr.reshape(b, -1).sum(-1)
            den = wgt.reshape(b, -1).sum(-1)
            has = den > 0
            per = torch.where(has, num / den.clamp_min(1e-6), torch.zeros_like(num))
            return per.sum() / has.sum().clamp_min(1)

        def median(r, wgt):
            sel = r.detach()[wgt > 0]
            return sel.median() if sel.numel() else torch.tensor(float("nan"), device=device)

        for name in terms:
            cfg = term_config(config_epipolar, name)
            if name == "triple":
                r, ok = triple_residual(ka, kb, pose(ia, cfg["detach_pose"]), pose(ib, cfg["detach_pose"]), uv, camera_model)
                wgt = wts * ok.float()
            elif name == "prd":
                r, ok = prd_residual(ka, kb, pose(ia, cfg["detach_pose"]), pose(ib, cfg["detach_pose"]), uv, camera_model,
                                     min_sin=float(cfg["min_ray_angle_sin"]), max_px=float(cfg["max_px"]))
                wgt = wts * ok.float()
            elif name == "sampson":
                r, ok = sampson_residual(ka, kb, pose(ia, cfg["detach_pose"]), pose(ib, cfg["detach_pose"]), uv,
                                         camera_model, max_px=float(cfg["max_px"]))
                wgt = wts * ok.float()
            else:  # reprojection, needs the Gaussian centres of the input views
                xyz = result.get("input_xyz_map")
                if xyz is None:
                    raise KeyError("training.epipolar.reprojection needs result.input_xyz_map from the model")
                xyz = xyz.float()                               # [b, v_in, 3, H, W]
                v_in = xyz.shape[1]
                if xyz.dim() != 5 or v_in != result.input_idx.shape[1]:
                    raise ValueError(f"input_xyz_map {tuple(xyz.shape)} does not match input_idx {tuple(result.input_idx.shape)}")
                slot = torch.full((b, v_all), -1, dtype=torch.long, device=device)
                slot[torch.arange(b, device=device)[:, None], result.input_idx] = torch.arange(v_in, device=device)[None].expand(b, -1)
                rs, ws = [], []
                for src, dst, pix_src, q_dst in ((ia, ib, uv[..., :2], uv[..., 2:]), (ib, ia, uv[..., 2:], uv[..., :2])):
                    s_ = slot[bi, src]                          # [b, P]
                    maps = xyz[bi, s_.clamp_min(0)].reshape(b * P, 3, xyz.shape[-2], xyz.shape[-1])
                    X = _sample_map(maps, pix_src.reshape(b * P, N, 2) * (xyz.shape[-1] / w)).reshape(b, P, N, 3)
                    k_dst = k[bi, dst][:, :, None, :].expand(b, P, N, k.shape[-1])
                    r_, _ = reprojection_residual(X, k_dst, pose(dst, cfg["detach_pose"]), q_dst, camera_model,
                                                  max_px=float(cfg["max_px"]))
                    rs.append(r_)
                    ws.append(wts * (s_ >= 0)[..., None].float())
                r, wgt = torch.stack(rs), torch.stack(ws)
                r = r.transpose(0, 1)
                wgt = wgt.transpose(0, 1)
            value = reduce(r, wgt, float(cfg["robust_c"]))
            out[name] = value
            out[f"{name}_median"] = median(r, wgt)
            out[f"{name}_count"] = (wgt > 0).float().sum() / max(b, 1)
            total = total + float(cfg["weight"]) * ramp_factor(cfg.get("ramp"), step) * value
        out["total"] = total
    return out
