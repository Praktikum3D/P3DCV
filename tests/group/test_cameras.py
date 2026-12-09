from __future__ import annotations

import math
import random

import pytest
import torch

from training.cameras import (
    Camera,
    CameraSampler,
    camera_fields,
    camera_from_config,
    camera_from_fields,
    fit_kb,
    fit_ucm_alpha,
    pixel_rays,
    rho_of_theta,
    theta_of_rho,
)

CAMERAS = [
    Camera("pinhole", 90),
    Camera("fisheye", 195),
    Camera("ucm", 160, alpha=0.62),
    Camera("eucm", 170, alpha=0.6, beta=1.4),
    Camera("kb", 150, k=(0.05, -0.01)),
]


@pytest.mark.parametrize("camera", CAMERAS, ids=lambda c: c.camera_id)
def test_projection_round_trip(camera: Camera) -> None:
    theta = torch.linspace(0.0, math.radians(camera.fov_deg) / 2, 50, dtype=torch.float64)
    back, valid = theta_of_rho(rho_of_theta(theta, camera), camera)
    assert bool(valid.all())
    assert torch.allclose(back, theta, atol=1e-7)


@pytest.mark.parametrize("camera", CAMERAS, ids=lambda c: c.camera_id)
def test_image_edge_is_half_the_field_of_view(camera: Camera) -> None:
    rays, valid = pixel_rays(camera, 64)
    # The middle of the right edge (between the two centre rows) looks at fov / 2.
    f = camera.focal_norm
    theta, _ = theta_of_rho(torch.tensor(0.5 / f, dtype=torch.float64), camera)
    assert math.degrees(2 * float(theta)) == pytest.approx(camera.fov_deg, abs=1e-6)
    assert torch.allclose(rays.norm(dim=-1)[valid], torch.ones((), dtype=rays.dtype), atol=1e-9)


def test_known_focal_lengths() -> None:
    assert Camera("pinhole", 90).focal_norm == pytest.approx(0.5)
    assert Camera("fisheye", 195).focal_norm == pytest.approx(1.0 / math.radians(195))


def test_ucm_theta_max_matches_the_closed_form() -> None:
    for alpha in (0.3, 0.5, 0.62, 0.8):
        lo, hi = min(alpha, 1 - alpha), max(alpha, 1 - alpha)
        assert Camera("ucm", 90, alpha=alpha).theta_max == pytest.approx(math.acos(-lo / hi), abs=2e-4)


def test_special_cases_agree() -> None:
    theta = torch.linspace(0, 1.5, 40, dtype=torch.float64)
    assert torch.allclose(rho_of_theta(theta, Camera("eucm", 150, alpha=0.6, beta=1.0)), rho_of_theta(theta, Camera("ucm", 150, alpha=0.6)))
    assert torch.allclose(rho_of_theta(theta, Camera("kb", 150)), rho_of_theta(theta, Camera("fisheye", 150)))
    assert torch.allclose(rho_of_theta(theta[:-5], Camera("ucm", 90, alpha=0.0)), rho_of_theta(theta[:-5], Camera("pinhole", 90)))


def test_from_focal_inverts_focal_norm() -> None:
    for camera in CAMERAS:
        again = Camera.from_focal(camera.model, camera.focal_norm, alpha=camera.alpha, beta=camera.beta, k=camera.k)
        assert again.fov_deg == pytest.approx(camera.fov_deg, abs=1e-6)


def test_fits() -> None:
    assert fit_kb(Camera("kb", 150, k=(0.05, -0.01))) == pytest.approx((0.05, -0.01, 0.0, 0.0))
    assert fit_kb(Camera("fisheye", 195)) == (0.0, 0.0, 0.0, 0.0)
    assert fit_ucm_alpha(Camera("pinhole", 90)) == 0.0
    # An equidistant 195 degree camera is close to UCM alpha ~ 0.62 (alex-developer's fit).
    assert fit_ucm_alpha(Camera("fisheye", 195)) == pytest.approx(0.62, abs=0.03)
    # The KB fit of a UCM camera reproduces its radius curve closely.
    ucm = Camera("ucm", 160, alpha=0.62)
    kb = Camera("kb", 160, k=fit_kb(ucm))
    theta = torch.linspace(0.01, math.radians(80), 30, dtype=torch.float64)
    a = rho_of_theta(theta, ucm) / rho_of_theta(theta[-1:], ucm)
    b = rho_of_theta(theta, kb) / rho_of_theta(theta[-1:], kb)
    assert float((a - b).abs().max()) < 2e-3


def test_invalid_cameras_are_refused() -> None:
    with pytest.raises(ValueError):
        camera_from_config({"model": "pinhole", "fov_deg": 185})
    with pytest.raises(ValueError):
        camera_from_config({"model": "ucm", "fov_deg": 215, "alpha": 0.2})  # limit 209 deg
    with pytest.raises(ValueError):
        camera_from_config({"model": "ucm", "fov_deg": 120})


def test_sampler_modes() -> None:
    fixed = CameraSampler({"mode": "product", "list": [{"model": "pinhole", "fov_deg": 60}, {"model": "ucm", "fov_deg": 160, "alpha": 0.6}]})
    assert fixed.multiplicity == 2
    assert fixed.camera(7, 1).model == "ucm"
    cycle = CameraSampler({"list": [{"model": "pinhole", "fov_deg": 60}, {"model": "fisheye", "fov_deg": 150}]})
    assert [cycle.camera(i).model for i in range(4)] == ["pinhole", "fisheye", "pinhole", "fisheye"]

    det = CameraSampler({"mode": "random"}, seed=3, deterministic=True)
    first = [det.camera(i) for i in range(50)]
    assert first == [det.camera(i) for i in range(50)]
    assert {c.model for c in first} == {"pinhole", "fisheye", "ucm", "kb"}  # eucm has weight 0
    assert all(c.is_valid() for c in first)

    only = CameraSampler({"mode": "random", "models": {"eucm": {"fov_deg": [150, 180], "alpha": 0.6, "beta": [0.8, 1.2]}}})
    random.seed(0)
    for _ in range(10):
        cam = only.camera(0)
        assert cam.model == "eucm" and 150 <= cam.fov_deg <= 180 and 0.8 <= cam.beta <= 1.2
    assert CameraSampler("native").camera(0) is None


def test_fields_round_trip() -> None:
    for camera in CAMERAS:
        fields = camera_fields(camera, 3)
        assert fields["fxfycxcy"].shape == (3, 4)
        again = camera_from_fields(int(fields["camera_model"]), float(fields["camera_fov_deg"]), fields["camera_params"].tolist())
        assert again.camera_id == camera.camera_id
