"""[P3DCV-KB] Kannala-Brandt (KB) camera head for E-RayZer.

One camera per sequence, predicted from 5 raw network outputs (s, u1..u4):

    theta_e = theta_min + (theta_max - theta_min) * sigmoid(s)
              angle of the ray that lands at the middle of the right image edge
              (normalised radius 0.5, normalised by the image width);
              horizontal field of view = 2 theta_e
    k~_i    = B * tanh(u_i),  i = 1..4
              shape coefficients scaled to the edge: the relative change of the
              edge radius caused by term i
    k_i     = k~_i / theta_e^(2i)                 (gsplat's radial_coeffs)
    psi(theta_e) = theta_e (1 + k~1 + k~2 + k~3 + k~4)
    f       = 0.5 / psi(theta_e)                  (normalised by the width)
    fxfycxcy = [f, f W / H, 0.5, 0.5]             (fx / W, fy / H, cx / W, cy / H)

with the KB model psi(theta) = theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9
(erayzer_core/utils/camera_utils.py, the same as camera_model="kb" in our gsplat fork).

Everything here runs in float32 with autocast disabled: the theta^9 terms are
not safe in bfloat16.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from easydict import EasyDict as edict

from utils import camera_utils

# Order of the 5 raw outputs; also the names used by training.camera_schedule.
KB_OUTPUT_NAMES = ("theta_e", "k1", "k2", "k3", "k4")

# Defaults of config.model.camera (see docs/kb_camera_head.md).
CAMERA_DEFAULTS = dict(
    model="pinhole",
    theta_e_min_deg=15.0,
    theta_e_max_deg=110.0,
    k_tilde_bound=0.8,
    prior="pretrained_pinhole",
    pretrained_f=1.25,
    equidistant_theta_e_deg=50.0,
)

# Safety floor of psi(theta_e) relative to theta_e when deriving f = 0.5 / psi(theta_e).
# A monotone psi with psi' >= 0.01 on [0, theta_e] never reaches it (the monotone
# penalty keeps psi' >= mono_eps = 0.05); it only prevents f <= 0 / f = inf for
# non-monotone cameras early in training.
PSI_E_FLOOR = 1e-2


def camera_config(model_config) -> edict:
    """config.model.camera with defaults filled in."""
    cfg = dict(CAMERA_DEFAULTS)
    user = model_config.get("camera", None) if model_config is not None else None
    if user:
        cfg.update(dict(user))
    return edict(cfg)


@contextmanager
def float32_no_autocast(device_type: str):
    """Disable autocast (CPU or CUDA) inside the block."""
    with torch.autocast(device_type=device_type, enabled=False):
        yield


# ----------------------------------------------------------------------------- head


class KBIntrinsicsHead(nn.Module):
    """Linear(d, d) -> SiLU -> Linear(d, 5). Input [b, d] (pooled camera token),
    output raw [b, 5] = (s, u1, u2, u3, u4)."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d, bias=True), nn.SiLU(), nn.Linear(d, len(KB_OUTPUT_NAMES), bias=True))

    @property
    def first(self) -> nn.Linear:
        return self.net[0]

    @property
    def last(self) -> nn.Linear:
        return self.net[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------------------------------------------------------- activations


def kb_from_raw(
    raw: torch.Tensor,
    theta_min: float,
    theta_max: float,
    k_bound: float,
    aspect_wh=1.0,
) -> edict:
    """Camera from the raw outputs [b, 5] (float32, differentiable).

    theta_min / theta_max in radians. aspect_wh = W / H (float or [b] tensor).
    Returns theta_e [b], k_tilde [b, 4], radial_coeffs [b, 4], psi_e [b], f [b]
    (normalised by the width) and fxfycxcy [b, 4] (normalised as in E-RayZer).
    """
    with float32_no_autocast(raw.device.type):
        raw = raw.float()
        theta_e = theta_min + (theta_max - theta_min) * torch.sigmoid(raw[..., 0])
        k_tilde = k_bound * torch.tanh(raw[..., 1:5])
        powers = torch.arange(1, 5, device=raw.device, dtype=raw.dtype) * 2.0
        radial_coeffs = k_tilde / theta_e[..., None] ** powers
        psi_e = theta_e * (1.0 + k_tilde.sum(dim=-1))
        f = 0.5 / torch.maximum(psi_e, PSI_E_FLOOR * theta_e)
        aspect = torch.as_tensor(aspect_wh, dtype=raw.dtype, device=raw.device)
        fy = f * aspect
        half = torch.full_like(f, 0.5)
        fxfycxcy = torch.stack([f, fy, half, half], dim=-1)
    return edict(theta_e=theta_e, k_tilde=k_tilde, radial_coeffs=radial_coeffs, psi_e=psi_e, f=f, fxfycxcy=fxfycxcy)


def raw_from_kb(
    theta_e,
    k_tilde,
    theta_min: float,
    theta_max: float,
    k_bound: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Inverse of the activations of kb_from_raw (logit, atanh), clamped so that
    the result is finite. theta_e [...] (radians), k_tilde [..., 4] -> raw [..., 5]
    (float64 if the inputs are, else float32)."""
    theta_e = torch.as_tensor(theta_e, dtype=torch.float64)
    k_tilde = torch.as_tensor(k_tilde, dtype=torch.float64)
    p = ((theta_e - theta_min) / (theta_max - theta_min)).clamp(eps, 1.0 - eps)
    s = torch.log(p) - torch.log1p(-p)
    u = torch.atanh((k_tilde / k_bound).clamp(-1.0 + eps, 1.0 - eps))
    return torch.cat([s[..., None], u], dim=-1)


# ----------------------------------------------------------------------------- fitting / priors


def fit_kb_tilde(
    psi_fn: Callable[[torch.Tensor], torch.Tensor],
    theta_e: float,
    theta_fit_max: float,
    n: int = 200,
) -> torch.Tensor:
    """Least-squares k~ (float64, [4]) such that theta + sum_i k~_i theta (theta / theta_e)^(2i)
    approximates psi_fn(theta) on [0, theta_fit_max] (n samples)."""
    theta = torch.linspace(0.0, float(theta_fit_max), n, dtype=torch.float64)
    basis = torch.stack([theta * (theta / theta_e) ** (2 * i) for i in range(1, 5)], dim=-1)  # [n, 4]
    target = psi_fn(theta) - theta
    sol = torch.linalg.lstsq(basis, target[:, None], driver="gelsd").solution[:, 0]
    return sol


def prior_camera(cam_cfg) -> Tuple[float, torch.Tensor]:
    """Prior camera (theta_e0 in radians, k~0 float64 [4]) of config.model.camera.

    pretrained_pinhole: the old head's camera f = pretrained_f (normalised by the
        width), theta_e0 = atan(0.5 / f), k~0 fitted to tan up to the corner of a
        square image, atan(0.5 sqrt(2) / f).
    equidistant: theta_e0 = equidistant_theta_e_deg, k~0 = 0.
    """
    cam_cfg = edict({**CAMERA_DEFAULTS, **dict(cam_cfg or {})})
    prior = str(cam_cfg.prior)
    if prior == "pretrained_pinhole":
        f = float(cam_cfg.pretrained_f)
        theta_e0 = math.atan(0.5 / f)
        theta_fit = math.atan(0.5 * math.sqrt(2.0) / f)
        k_tilde0 = fit_kb_tilde(torch.tan, theta_e0, theta_fit)
    elif prior == "equidistant":
        theta_e0 = math.radians(float(cam_cfg.equidistant_theta_e_deg))
        k_tilde0 = torch.zeros(4, dtype=torch.float64)
    else:
        raise ValueError(f"Unknown model.camera.prior: {prior!r} (pretrained_pinhole | equidistant)")
    return theta_e0, k_tilde0


@torch.no_grad()
def init_head_to_prior(
    head: KBIntrinsicsHead,
    theta_e0: float,
    k_tilde0: torch.Tensor,
    theta_min: float,
    theta_max: float,
    k_bound: float,
) -> None:
    """Last layer weight = 0 and bias = raw_from_kb(prior): the head outputs
    exactly the prior for every input at step 0."""
    raw0 = raw_from_kb(theta_e0, k_tilde0, theta_min, theta_max, k_bound)
    head.last.weight.zero_()
    head.last.bias.copy_(raw0.to(head.last.bias))


# ----------------------------------------------------------------------------- geometry / regularisers


@torch.no_grad()
def kb_theta_at_radius(
    radius: torch.Tensor,
    radial_coeffs: torch.Tensor,
    max_theta: float = camera_utils.KB_DEFAULT_MAX_THETA,
    iters: int = 50,
) -> torch.Tensor:
    """Incidence angle theta with psi(theta) = radius (normalised radius), by
    bisection on [0, kb_theta_max(k)]. Returns the limit where psi never reaches
    the radius. radius [...], radial_coeffs [..., 4] -> [...] (no gradient)."""
    k = radial_coeffs.detach().float()
    r = torch.as_tensor(radius, dtype=torch.float32, device=k.device).detach()
    r, k = torch.broadcast_tensors(r[..., None], k)
    r = r[..., 0]
    hi_lim = camera_utils.kb_theta_max(k, max_theta)
    reachable = camera_utils.kb_psi(hi_lim, k) > r
    lo = torch.zeros_like(hi_lim)
    hi = hi_lim.clone()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = camera_utils.kb_psi(mid, k) < r
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return torch.where(reachable, 0.5 * (lo + hi), hi_lim)


@torch.no_grad()
def kb_theta_corner(f: torch.Tensor, radial_coeffs: torch.Tensor, aspect_wh=1.0) -> torch.Tensor:
    """Incidence angle at the image corner (no gradient).

    With fx = fy = f W pixels and the principal point at the centre, the corner
    (W / 2, H / 2) has normalised radius 0.5 sqrt(1 + (H / W)^2) / f.
    f [b] (normalised by the width), radial_coeffs [b, 4] -> [b].
    """
    f = f.detach().float()
    aspect = torch.as_tensor(aspect_wh, dtype=torch.float32, device=f.device)
    radius = 0.5 * torch.sqrt(1.0 + (1.0 / aspect) ** 2) / f
    return kb_theta_at_radius(radius, radial_coeffs)


@torch.no_grad()
def kb_penalty_theta_hi(theta_e: torch.Tensor, f: torch.Tensor, radial_coeffs: torch.Tensor, aspect_wh=1.0):
    """Upper end of the monotonicity check: max(corner angle, theta_e) (no gradient).

    For a valid camera the corner angle is >= theta_e. When psi(theta_e) <= 0 (a
    folded camera early in training) f sits at its safety floor and the corner
    angle collapses towards 0; taking theta_e as well keeps the penalty active
    on [0, theta_e] in that case.
    """
    f, theta_e = f.detach().float(), theta_e.detach().float()
    corner = kb_theta_corner(f, radial_coeffs, aspect_wh)
    # [P3DCV-3DGEER] psi folds inside the image: kb_theta_corner stops at the fold, where the penalty is
    # almost 0 however bad the fold is. Check up to the corner angle of an equidistant lens of the same theta_e.
    diag = torch.sqrt(1.0 + (1.0 / torch.as_tensor(aspect_wh, dtype=torch.float32, device=f.device)) ** 2)
    folded = camera_utils.kb_psi(corner, radial_coeffs.detach().float()) < 0.999 * 0.5 * diag / f
    beyond = (theta_e * diag).clamp(max=camera_utils.KB_DEFAULT_MAX_THETA)
    return torch.maximum(torch.where(folded, torch.maximum(beyond, corner), corner), theta_e)


def kb_monotone_penalty(
    radial_coeffs: torch.Tensor,
    theta_hi: torch.Tensor,
    eps: float = 0.05,
    n: int = 32,
) -> torch.Tensor:
    """Mean of relu(eps - psi'(theta)) over n angles in [0, theta_hi] (and over
    the batch). radial_coeffs [b, 4], theta_hi [b] (detached). Scalar, float32."""
    with float32_no_autocast(radial_coeffs.device.type):
        k = radial_coeffs.float()
        t = torch.linspace(0.0, 1.0, n, device=k.device, dtype=torch.float32)
        theta = theta_hi.detach().float()[..., None] * t  # [b, n]
        dpsi = camera_utils.kb_dpsi(theta, k[..., None, :])
        return torch.relu(eps - dpsi).mean()


# ----------------------------------------------------------------------------- schedule


def parse_camera_schedule(schedule) -> Optional[Sequence[Tuple[int, torch.Tensor]]]:
    """training.camera_schedule -> sorted [(from_step, learn mask [5] bool)], or None
    (all five outputs learned from step 0)."""
    if not schedule:
        return None
    stages = []
    for stage in schedule:
        learn = list(stage.get("learn", []) or [])
        unknown = [n for n in learn if n not in KB_OUTPUT_NAMES]
        if unknown:
            raise ValueError(f"training.camera_schedule: unknown outputs {unknown}; use {list(KB_OUTPUT_NAMES)}")
        mask = torch.tensor([n in learn for n in KB_OUTPUT_NAMES], dtype=torch.bool)
        stages.append((int(stage.get("from_step", 0)), mask))
    stages.sort(key=lambda s: s[0])
    return stages


def schedule_learn_mask(stages, step: int) -> Optional[torch.Tensor]:
    """Learn mask [5] of the stage active at `step`, or None if everything is learned."""
    if stages is None:
        return None
    active = None
    for from_step, mask in stages:
        if step >= from_step:
            active = mask
    if active is None:  # before the first stage: hold everything
        active = torch.zeros(len(KB_OUTPUT_NAMES), dtype=torch.bool)
    return None if bool(active.all()) else active
