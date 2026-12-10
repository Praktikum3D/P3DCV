"""Camera models shared by the whole group: one definition of every lens we train and test on.

Every camera here looks along +z and is radially symmetric around the image centre, so it is fully
described by its projection law, the normalised image radius rho = r / f as a function of the angle
theta between a ray and the optical axis:

    pinhole   rho = tan(theta)
    fisheye   rho = theta                                  (equidistant, TartanAir lcam_fish)
    kb        rho = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)   (Kannala-Brandt,
              the radial_coeffs convention of gsplat and of the KB camera head)
    ucm       rho = sin(theta) / (alpha + (1 - alpha) cos(theta))
    eucm      rho = sin(theta) / (alpha sqrt(1 + (beta - 1) sin^2 theta) + (1 - alpha) cos(theta))

The (E)UCM expressions are the ones of `camera_theta` / `camera_rho` on alex-developer, the KB one
is `kb_psi` on colin-tests, so a camera written down here means the same thing in every branch.

A camera is given by its model, its parameters and its field of view ACROSS THE IMAGE WIDTH in
degrees (the quantity both teams report). The focal length follows from it, f = (W / 2) / rho(fov / 2).
Pixel centres sit at x + 0.5 and the principal point at the image centre, the convention of
`cam_info_to_plucker`, so normalised intrinsics are (f / W, f / W, 0.5, 0.5).

Everything is plain torch / numpy, no CUDA and no extra package, so it runs in the data loader
workers and in CPU tests.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

MODEL_CODES: Dict[str, int] = {"pinhole": 0, "fisheye": 1, "ucm": 2, "eucm": 3, "kb": 4}
"""Integer code of every camera model so it survives the default collate. The first three are the
codes of `training/camera_augmentation.py` on alex-developer."""

MODEL_NAMES: Dict[int, str] = {code: name for name, code in MODEL_CODES.items()}

MODEL_ALIASES: Dict[str, str] = {"equidistant": "fisheye", "kannala_brandt": "kb", "perspective": "pinhole"}

NUM_EXTRA = 4
"""Length of the per camera parameter vector `camera_params`: (alpha, beta, 0, 0) for (E)UCM,
(k1, k2, k3, k4) for KB, zeros otherwise."""

TARTANAIR_FISHEYE_FOV_DEG = 195.0
"""Field of view of TartanAir V2 lcam_fish across the width (equidistant, f = W / rad(195))."""

TARTANAIR_PINHOLE_FOV_DEG = 90.0
"""Field of view of TartanAir V2 lcam_front across the width (fx = W / 2)."""


def canonical_model(model: str) -> str:
    name = str(model).lower()
    name = MODEL_ALIASES.get(name, name)
    if name not in MODEL_CODES:
        raise ValueError(f"unknown camera model {model!r}, expected one of {sorted(MODEL_CODES)}")
    return name


@dataclass(frozen=True)
class Camera:
    """One camera: model, horizontal field of view in degrees, and the model's own parameters."""

    model: str
    fov_deg: float
    alpha: Optional[float] = None
    beta: Optional[float] = None
    k: Tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", canonical_model(self.model))
        object.__setattr__(self, "fov_deg", float(self.fov_deg))
        if self.model in ("ucm", "eucm") and self.alpha is None:
            raise ValueError(f"a {self.model} camera needs alpha")
        if self.model == "eucm" and self.beta is None:
            raise ValueError("an eucm camera needs beta")
        if self.model == "kb":
            ks = tuple(float(x) for x in self.k) + (0.0,) * (4 - len(self.k))
            if len(ks) != 4:
                raise ValueError(f"kb takes at most four coefficients, got {self.k}")
            object.__setattr__(self, "k", ks)
        else:
            object.__setattr__(self, "k", tuple())
        if self.alpha is not None:
            object.__setattr__(self, "alpha", float(self.alpha))
        if self.beta is not None:
            object.__setattr__(self, "beta", float(self.beta))

    # --- identity -------------------------------------------------------------------------------

    @property
    def code(self) -> int:
        return MODEL_CODES[self.model]

    @property
    def camera_id(self) -> str:
        """Stable, file name safe name, e.g. ``ucm_fov160_a0.62`` or ``kb_fov150_k0.02_-0.01_0_0``."""
        name = f"{self.model}_fov{_fmt(self.fov_deg)}"
        if self.model in ("ucm", "eucm"):
            name += f"_a{_fmt(self.alpha)}"
        if self.model == "eucm":
            name += f"_b{_fmt(self.beta)}"
        if self.model == "kb":
            name += "_k" + "_".join(_fmt(x) for x in self.k)
        return name

    def params_vector(self) -> List[float]:
        if self.model == "ucm":
            return [float(self.alpha), 0.0, 0.0, 0.0]
        if self.model == "eucm":
            return [float(self.alpha), float(self.beta), 0.0, 0.0]
        if self.model == "kb":
            return list(self.k)
        return [0.0] * NUM_EXTRA

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"model": self.model, "fov_deg": self.fov_deg}
        if self.alpha is not None:
            out["alpha"] = self.alpha
        if self.beta is not None:
            out["beta"] = self.beta
        if self.k:
            out["k"] = list(self.k)
        return out

    # --- geometry -------------------------------------------------------------------------------

    @property
    def theta_max(self) -> float:
        """Largest angle to the axis the model images injectively, radians."""
        return _theta_max(self.model, self.alpha, self.beta, self.k)

    @property
    def focal_norm(self) -> float:
        """Focal length divided by the image width."""
        half = math.radians(self.fov_deg) / 2.0
        if half >= self.theta_max:
            raise ValueError(
                f"{self.camera_id}: half the field of view ({math.degrees(half):.2f} deg) is beyond what "
                f"the model images ({math.degrees(self.theta_max):.2f} deg)"
            )
        return 0.5 / float(rho_of_theta(torch.tensor(half, dtype=torch.float64), self))

    def is_valid(self) -> bool:
        try:
            return self.focal_norm > 0.0
        except ValueError:
            return False

    def fxfycxcy(self) -> torch.Tensor:
        """Normalised intrinsics [4] in the repository convention."""
        f = self.focal_norm
        return torch.tensor([f, f, 0.5, 0.5], dtype=torch.float32)

    @staticmethod
    def from_focal(
        model: str,
        focal_norm: float,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        k: Sequence[float] = (),
    ) -> "Camera":
        """The camera of a model with this focal length (normalised by the width), e.g. a prediction.

        The field of view is whatever the image edge 0.5 / f maps to. A focal length so short that the
        edge lies outside the model's image is clamped to the largest field of view the model reaches.
        """
        probe = Camera(model, 1.0, alpha=alpha, beta=beta, k=tuple(k))
        rho = torch.tensor(0.5 / max(float(focal_norm), 1e-9), dtype=torch.float64)
        theta, valid = theta_of_rho(rho, probe)
        half = float(theta) if bool(valid) else probe.theta_max * (1.0 - 1e-6)
        half = min(half, probe.theta_max * (1.0 - 1e-6))
        return Camera(model, math.degrees(2.0 * half), alpha=alpha, beta=beta, k=tuple(k))


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "none"
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


# --- projection laws --------------------------------------------------------------------------


def _ucm_denominator(theta: torch.Tensor, alpha: float, beta: Optional[float]) -> torch.Tensor:
    s, c = torch.sin(theta), torch.cos(theta)
    d = torch.ones_like(s) if beta is None else torch.sqrt((1.0 + (beta - 1.0) * s * s).clamp_min(0.0))
    return alpha * d + (1.0 - alpha) * c


def rho_of_theta(theta: torch.Tensor, camera: Camera) -> torch.Tensor:
    """Normalised image radius r / f of the angle theta (radians)."""
    if camera.model == "pinhole":
        return torch.tan(theta)
    if camera.model == "fisheye":
        return theta
    if camera.model == "kb":
        t2 = theta * theta
        k1, k2, k3, k4 = camera.k
        return theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    beta = camera.beta if camera.model == "eucm" else None
    return torch.sin(theta) / _ucm_denominator(theta, float(camera.alpha), beta)


def theta_of_rho(rho: torch.Tensor, camera: Camera) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `rho_of_theta` on [0, theta_max], plus a mask of the radii the camera images."""
    rho = torch.as_tensor(rho)
    theta_max = camera.theta_max
    if camera.model == "pinhole":
        return torch.atan(rho), torch.ones_like(rho, dtype=torch.bool)
    if camera.model == "fisheye":
        return rho, rho <= theta_max
    if camera.model in ("ucm", "eucm"):
        # Closed form of alex-developer's camera_theta (beta = 1 for the UCM).
        alpha = float(camera.alpha)
        beta = float(camera.beta) if camera.model == "eucm" else 1.0
        rho2 = beta * rho * rho
        disc = 1.0 - (2.0 * alpha - 1.0) * rho2
        mz = (1.0 - alpha * alpha * rho2) / (alpha * torch.sqrt(disc.clamp_min(0.0)) + 1.0 - alpha)
        theta = torch.atan2(rho, mz)
        return theta, (disc >= 0.0) & (theta <= theta_max + 1e-9)
    # KB: monotone on [0, theta_max], so bisection is exact to float precision and never diverges.
    rho_max = float(rho_of_theta(torch.tensor(theta_max, dtype=torch.float64), camera))
    work = rho.to(torch.float64)
    lo = torch.zeros_like(work)
    hi = torch.full_like(work, theta_max)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = rho_of_theta(mid, camera) < work
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    theta = (0.5 * (lo + hi)).to(rho.dtype if rho.is_floating_point() else torch.float64)
    return theta, rho <= rho_max


@lru_cache(maxsize=1024)
def _theta_max(model: str, alpha: Optional[float], beta: Optional[float], k: Tuple[float, ...]) -> float:
    """Largest theta in (0, pi] up to which rho(theta) is finite, positive and increasing."""
    if model == "pinhole":
        return math.pi / 2.0
    if model == "fisheye":
        return math.pi
    camera = Camera(model, 1.0, alpha=alpha, beta=beta, k=k)
    theta = torch.linspace(1e-6, math.pi, 200001, dtype=torch.float64)
    rho = rho_of_theta(theta, camera)
    ok = torch.isfinite(rho) & (rho > 0)
    if model in ("ucm", "eucm"):
        ok &= _ucm_denominator(theta, float(alpha), beta if model == "eucm" else None) > 0
    ok[1:] &= rho[1:] > rho[:-1]
    bad = torch.nonzero(~ok)
    if len(bad) == 0:
        return math.pi
    first = int(bad[0])
    return float(theta[max(first - 1, 0)])


def pixel_rays(camera: Camera, size: int, focal_norm: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unit rays in OpenCV camera axes for every pixel of a square image, [size, size, 3], and the
    mask [size, size] of pixels the camera images (float64). `focal_norm` overrides the focal length."""
    f = float(focal_norm if focal_norm is not None else camera.focal_norm) * size
    coords = (torch.arange(size, dtype=torch.float64) + 0.5 - size / 2.0) / f
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    rho = torch.sqrt(x * x + y * y)
    theta, valid = theta_of_rho(rho, camera)
    phi = torch.atan2(y, x)
    sin_t = torch.sin(theta)
    rays = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), torch.cos(theta)], dim=-1)
    return rays, valid


# --- fits for other camera heads (logging and compatibility only) -------------------------------


def _theta_grid(camera: Camera, samples: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """theta on (0, fov/2] and the radius normalised to 1 at the image edge."""
    half = min(math.radians(camera.fov_deg) / 2.0, camera.theta_max * (1 - 1e-6))
    theta = torch.linspace(half / samples, half, samples, dtype=torch.float64)
    rho = rho_of_theta(theta, camera)
    return theta, rho / rho[-1]


@lru_cache(maxsize=256)
def fit_kb(camera: Camera) -> Tuple[float, float, float, float]:
    """KB coefficients (k1..k4) closest to the camera over its field of view, least squares on the
    normalised radius (exact for kb and fisheye, zeros-like for a narrow pinhole)."""
    if camera.model == "kb":
        return tuple(camera.k)  # type: ignore[return-value]
    if camera.model == "fisheye":
        return (0.0, 0.0, 0.0, 0.0)
    theta, target = _theta_grid(camera)
    # rho_kb / rho_kb(half) = target, with rho_kb = c * theta * (1 + sum k_i theta^2i): linear in
    # (c, c k1, ..., c k4) as long as the edge scale c is solved for together.
    design = torch.stack([theta * theta ** (2 * i) for i in range(5)], dim=-1)
    solution = torch.linalg.lstsq(design, target[:, None]).solution[:, 0]
    c = float(solution[0])
    return tuple(float(x) / c for x in solution[1:])  # type: ignore[return-value]


@lru_cache(maxsize=256)
def fit_ucm_alpha(camera: Camera) -> float:
    """UCM alpha closest to the camera over its field of view (exact for pinhole and ucm)."""
    if camera.model == "pinhole":
        return 0.0
    if camera.model == "ucm":
        return float(camera.alpha)
    theta, target = _theta_grid(camera)
    best, best_cost = 0.5, float("inf")
    for alpha in np.linspace(0.0, 0.999, 1000):
        probe = Camera("ucm", 1.0, alpha=float(alpha))
        if float(theta[-1]) >= probe.theta_max:
            continue
        rho = rho_of_theta(theta, probe)
        cost = float(((rho / rho[-1] - target) ** 2).sum())
        if cost < best_cost:
            best, best_cost = float(alpha), cost
    return best


# --- parsing and sampling from a config -------------------------------------------------------


def camera_from_config(entry: Mapping[str, Any]) -> Camera:
    """A camera from a config entry such as ``{model: ucm, fov_deg: 160, alpha: 0.62}``."""
    entry = dict(entry)
    model = entry.pop("model")
    fov = entry.pop("fov_deg", entry.pop("fov", None))
    if fov is None:
        raise ValueError(f"camera entry {entry} needs fov_deg")
    k = entry.pop("k", None)
    if k is None:
        k = [entry.pop(f"k{i}", 0.0) for i in range(1, 5)]
    camera = Camera(model, float(fov), alpha=entry.pop("alpha", None), beta=entry.pop("beta", None), k=tuple(k))
    if entry:
        raise ValueError(f"unknown camera keys {sorted(entry)} in {camera.camera_id}")
    if not camera.is_valid():
        raise ValueError(f"camera {camera.camera_id} cannot image its own field of view")
    return camera


Range = Union[float, Sequence[float]]

DEFAULT_RANDOM_MODELS: Dict[str, Dict[str, Any]] = {
    "pinhole": {"weight": 0.25, "fov_deg": [60.0, 120.0]},
    "fisheye": {"weight": 0.25, "fov_deg": [120.0, 195.0]},
    "ucm": {"weight": 0.25, "fov_deg": [120.0, 195.0], "alpha": [0.3, 0.9]},
    "kb": {"weight": 0.25, "fov_deg": [120.0, 195.0], "k1": [-0.05, 0.05], "k2": [-0.01, 0.01]},
    "eucm": {"weight": 0.0, "fov_deg": [120.0, 195.0], "alpha": [0.3, 0.9], "beta": [0.5, 2.0]},
}
"""The random mix used when a config asks for random cameras without listing models. Matches the
ranges of alex-developer's sample_camera, plus KB and EUCM."""


def _draw(value: Range, rng: random.Random) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    values = list(value)
    if len(values) == 1:
        return float(values[0])
    if len(values) != 2:
        raise ValueError(f"a camera range is a number or [low, high], got {value}")
    return rng.uniform(float(values[0]), float(values[1]))


class CameraSampler:
    """Picks the camera of a sample from a config.

    ``spec`` is one of

    * ``"native"`` (or None): no resampling, the camera of the source images,
    * ``{mode: list | product, list: [{model: ..., fov_deg: ...}, ...]}``: a fixed list; ``list``
      cycles through it with the sample index, ``product`` evaluates every sample with every camera,
    * ``{mode: random, models: {ucm: {weight: 1, fov_deg: [120, 195], alpha: [0.3, 0.9]}, ...}}``:
      one random camera per sample, a fixed number or a [low, high] range for every parameter.

    In random mode a given (seed, index) always gives the same camera when ``deterministic`` is set,
    which validation and test use; training draws from the ``random`` module, which the data loader
    seeds per worker.
    """

    def __init__(self, spec: Union[None, str, Mapping[str, Any]], *, seed: int = 0, deterministic: bool = False):
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        if spec is None or (isinstance(spec, str) and spec == "native"):
            self.mode = "native"
            self.cameras: List[Camera] = []
            self.models: Dict[str, Dict[str, Any]] = {}
            return
        if isinstance(spec, str):
            raise ValueError(f"camera spec must be 'native' or a mapping, got {spec!r}")
        spec = dict(spec)
        self.mode = str(spec.get("mode", "list" if "list" in spec else "random"))
        if self.mode in ("list", "product"):
            self.cameras = [camera_from_config(c) for c in spec.get("list") or []]
            if not self.cameras:
                raise ValueError(f"camera mode {self.mode} needs a non empty list")
            self.models = {}
        elif self.mode == "random":
            raw = spec.get("models") or DEFAULT_RANDOM_MODELS
            self.models = {canonical_model(name): dict(entry or {}) for name, entry in dict(raw).items()}
            weights = [float(e.get("weight", 1.0)) for e in self.models.values()]
            if any(w < 0 for w in weights) or sum(weights) <= 0:
                raise ValueError(f"camera weights must be >= 0 with a positive sum: {weights}")
            self.cameras = []
        else:
            raise ValueError(f"unknown camera mode {self.mode!r}, expected native, list, product or random")

    @property
    def native(self) -> bool:
        return self.mode == "native"

    @property
    def multiplicity(self) -> int:
        """How many cameras each sample is evaluated with (product mode), else 1."""
        return len(self.cameras) if self.mode == "product" else 1

    def camera(self, index: int, variant: int = 0) -> Optional[Camera]:
        if self.mode == "native":
            return None
        if self.mode == "product":
            return self.cameras[variant]
        if self.mode == "list":
            return self.cameras[index % len(self.cameras)]
        rng = random.Random(self.seed * 1_000_003 + int(index)) if self.deterministic else random.Random(random.getrandbits(64))
        names = list(self.models)
        weights = [float(self.models[n].get("weight", 1.0)) for n in names]
        model = rng.choices(names, weights=weights, k=1)[0]
        entry = self.models[model]
        for _ in range(1000):
            k = entry.get("k")
            if k is None:
                k = [_draw(entry.get(f"k{i}", 0.0), rng) for i in range(1, 5)]
            else:
                k = [_draw(x, rng) for x in k]
            camera = Camera(
                model,
                _draw(entry.get("fov_deg", [60.0, 120.0] if model == "pinhole" else [120.0, 195.0]), rng),
                alpha=_draw(entry["alpha"], rng) if "alpha" in entry else (0.6 if model in ("ucm", "eucm") else None),
                beta=_draw(entry["beta"], rng) if "beta" in entry else (1.0 if model == "eucm" else None),
                k=tuple(k) if model == "kb" else (),
            )
            if camera.is_valid():
                return camera
        raise RuntimeError(f"could not draw a valid {model} camera from {entry}")


def camera_fields(camera: Camera, num_views: int) -> Dict[str, torch.Tensor]:
    """The ground truth camera of a sample as batch fields (all views share one camera).

    * ``fxfycxcy`` [v, 4] normalised, ``camera_model`` [] long (MODEL_CODES), ``camera_params`` [4],
      ``camera_fov_deg`` [] float,
    * for the KB head of colin-tests: ``gt_radial_coeffs`` [v, 4] (the KB fit, exact for kb and
      fisheye) and ``camera_family`` (0 pinhole, 1 KB).
    """
    intr = camera.fxfycxcy()[None].expand(num_views, -1).contiguous()
    kb = torch.tensor(fit_kb(camera) if camera.model != "pinhole" else (0.0,) * 4, dtype=torch.float32)
    return {
        "fxfycxcy": intr,
        "camera_model": torch.tensor(camera.code, dtype=torch.long),
        "camera_params": torch.tensor(camera.params_vector(), dtype=torch.float32),
        "camera_fov_deg": torch.tensor(camera.fov_deg, dtype=torch.float32),
        "gt_radial_coeffs": kb[None].expand(num_views, -1).contiguous(),
        "camera_family": torch.tensor(0 if camera.model == "pinhole" else 1, dtype=torch.long),
    }


def camera_from_fields(model_code: int, fov_deg: float, params: Iterable[float]) -> Camera:
    """Inverse of `camera_fields` for one sample."""
    model = MODEL_NAMES[int(model_code)]
    p = [float(x) for x in params]
    if model == "ucm":
        return Camera(model, fov_deg, alpha=p[0])
    if model == "eucm":
        return Camera(model, fov_deg, alpha=p[0], beta=p[1])
    if model == "kb":
        return Camera(model, fov_deg, k=tuple(p[:4]))
    return Camera(model, fov_deg)
