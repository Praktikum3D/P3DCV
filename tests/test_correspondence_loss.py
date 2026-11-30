"""The epipolar term in the training loss: the second camera signal, the one that sees f.

`training/correspondence_geometry.py` derives the residual; what these tests are about is the term
`train.correspondence_loss` built on it and the four promises it is supposed to keep:

* it is INVISIBLE when it is off, bit for bit, whether it is off because the weight is zero or
  because the batch carries no matches,
* it vanishes at the camera that produced the correspondences and its gradient points back towards
  that camera from both sides, which is the whole of its usefulness,
* it is NOT blind to the focal length under a pinhole camera, where the plumb line residual is, and
  that claim is measured here against a reference plumb line residual on one and the same scene
  rather than asserted,
* a single wrong match does not run away with the number.

On top of that the two things that are easy to get wrong and impossible to see in a training curve:
the bf16 autocast guard, which decides whether the term teaches or injects noise with a flipped
sign, and the pose detach, which decides whether the model pays for the residual with its camera or
with its pose.

The reference plumb line residual in this file is a local fifteen line reimplementation of
`training/line_geometry.plumbline_residual`, which lives on the parallel line stack and not on this
branch. It is here only to measure the pinhole blindness the epipolar term exists to fix; the line
stack pins the real one.

Run from the repository root:
    pytest tests/test_correspondence_loss.py
"""

import inspect
import math
import os
import sys

import pytest
import torch
from easydict import EasyDict as edict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train  # noqa: E402
from erayzer_core.model.utils_gaussian import UCM_MODELS, camera_rays, camera_rho  # noqa: E402
from training.correspondence_geometry import (  # noqa: E402
    PAD_VALUE,
    epipolar_residual,
    epipolar_residual_mean,
    pixel_ray_directions,
    valid_match_mask,
)

H = W = 256
ALPHA = 0.6
F_PINHOLE = (W / 2) / math.tan(math.radians(60.0 / 2))  # a 60 degree pinhole, the narrow end
F_WIDE = (W / 2) / math.radians(195.0 / 2)              # the lcam_fish equidistant focal length


# --------------------------------------------------------------------------------------------
# a synthetic scene whose correspondences are exact under one known camera and one known pose
# --------------------------------------------------------------------------------------------

def _rotation(axis_angle):
    """Rodrigues, in float64, for building test poses."""
    a = torch.tensor(axis_angle, dtype=torch.float64)
    theta = float(a.norm())
    if theta < 1e-12:
        return torch.eye(4, dtype=torch.float64)
    k = a / theta
    cross = torch.tensor(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=torch.float64
    )
    out = torch.eye(4, dtype=torch.float64)
    out[:3, :3] = torch.eye(3, dtype=torch.float64) + math.sin(theta) * cross + (
        1.0 - math.cos(theta)
    ) * cross @ cross
    return out


# Three input views with a GENERAL motion between every pair: each baseline has a component inside
# the image plane and one along the optical axis, and the views are rotated against each other. Both
# degenerate motions of the module docstring (pure forward, pure sideways without rotation) would
# leave the focal length unobservable, so a test scene must avoid them on purpose.
POSES = [
    (( 0.00, 0.00, 0.00), (0.00, 0.00, 0.00)),
    (( 0.40, 0.10, 0.60), (0.05, 0.12, -0.03)),
    ((-0.30, 0.25, 0.45), (-0.08, 0.06, 0.10)),
]
PAIRS = [(0, 1), (0, 2), (1, 2)]


def poses(v=3):
    """Camera to world [v, 4, 4], float64."""
    out = []
    for translation, axis_angle in POSES[:v]:
        c2w = _rotation(axis_angle)
        c2w[:3, 3] = torch.tensor(translation, dtype=torch.float64)
        out.append(c2w)
    return torch.stack(out)


def intrinsics(camera_model, f=None, alpha=ALPHA, v=3):
    """fxfycxcy in PIXELS [v, d], float64, the same camera for every view unless a test says else."""
    if f is None:
        f = F_PINHOLE if camera_model == "pinhole" else F_WIDE
    k = torch.tensor([[f, f, W / 2, H / 2]], dtype=torch.float64).repeat(v, 1)
    if camera_model in UCM_MODELS:
        k = torch.cat([k, torch.full((v, 1), alpha, dtype=torch.float64)], dim=1)
    if camera_model == "eucm":
        k = torch.cat([k, torch.ones((v, 1), dtype=torch.float64)], dim=1)
    return k


def normalize_intrinsics(k):
    """Pixels to the fractions of the image side the camera head and `fxfycxcy_input` carry."""
    out = k.clone()
    out[..., 0] /= W
    out[..., 1] /= H
    out[..., 2] /= W
    out[..., 3] /= H
    return out


def project(k, camera_model, points):
    """Camera frame points [n, 3] to pixels [n, 2], the exact inverse of `pixel_ray_directions`."""
    m = points[..., :2].norm(dim=-1)
    theta = torch.atan2(m, points[..., 2])
    alpha = k[..., 4] if camera_model in UCM_MODELS else None
    beta = k[..., 5] if camera_model == "eucm" else None
    rho = torch.tan(theta) if camera_model == "pinhole" else camera_rho(theta, camera_model, alpha, beta)
    scale = rho / m.clamp_min(1e-12)
    return torch.stack(
        [k[..., 2] + k[..., 0] * points[..., 0] * scale,
         k[..., 3] + k[..., 1] * points[..., 1] * scale],
        dim=-1,
    )


def world_points(n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([
        (torch.rand(n, generator=g, dtype=torch.float64) - 0.5) * 4.0,
        (torch.rand(n, generator=g, dtype=torch.float64) - 0.5) * 4.0,
        2.0 + torch.rand(n, generator=g, dtype=torch.float64) * 6.0,
    ], dim=-1)


def scene(camera_model, f=None, alpha=ALPHA, v=3, n=60, seed=0, n_max=24):
    """A batch of one: exact correspondences between every pair of `v` views of one random cloud.

    Returned in the shapes `correspondence_loss` reads, intrinsics normalised and float32 as the
    camera head produces them, the pixels projected in float64 so the only error left in the
    residual is the float32 the term itself runs in.
    """
    k = intrinsics(camera_model, f, alpha, v)
    c2w = poses(v)
    points = world_points(n, seed)
    pixels, visible = [], []
    for view in range(v):
        local = (points - c2w[view, :3, 3]) @ c2w[view, :3, :3]
        px = project(k[view], camera_model, local)
        pixels.append(px)
        visible.append(
            (local[:, 2] > 0) & (px[:, 0] > 0) & (px[:, 0] < W) & (px[:, 1] > 0) & (px[:, 1] < H)
        )

    pairs = [p for p in PAIRS if p[0] < v and p[1] < v]
    matches = torch.full((len(pairs), n_max, 4), PAD_VALUE, dtype=torch.float64)
    for row, (a, b) in enumerate(pairs):
        keep = (visible[a] & visible[b]).nonzero().squeeze(-1)[:n_max]
        assert len(keep) >= 8, f"{camera_model}: only {len(keep)} matches for pair {(a, b)}"
        matches[row, : len(keep)] = torch.cat([pixels[a][keep], pixels[b][keep]], dim=-1)
    views = torch.tensor(pairs, dtype=torch.long)
    return edict(
        fxfycxcy_input=normalize_intrinsics(k).float()[None],
        c2w_input=c2w.float()[None],
        input_match_pixels=matches.float()[None],
        input_match_views=views[None],
    )


def loss_inputs(camera_model, **kwargs):
    """`scene` plus the render, target and target intrinsics `compute_loss` needs around it."""
    result = scene(camera_model, **kwargs)
    v = result.fxfycxcy_input.shape[1]
    g = torch.Generator().manual_seed(0)
    render = torch.rand(1, v, 3, 32, 32, generator=g)
    target = torch.rand(1, v, 3, 32, 32, generator=g)
    k_pixels = intrinsics(camera_model, kwargs.get("f"), kwargs.get("alpha", ALPHA), v).float()
    result.update(
        render=render,
        target_image=target,
        fxfycxcy_target=k_pixels[None],
        image=torch.rand(1, v, 3, H, W, generator=g),
    )
    return result, {"image": target}


def loss_config(camera_model="pinhole", match_loss_weight=None, **training):
    config = edict({
        "model": {"camera_model": camera_model, "renderer": "gsplat"},
        "dataset": {"camera_name": "lcam_fish"},
        "training": {"l2_loss_weight": 1.0, **training},
    })
    if match_loss_weight is not None:
        config.training.match_loss_weight = match_loss_weight
    return config


# --------------------------------------------------------------------------------------------
# the ray math itself
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("camera_model", ["pinhole", "fisheye", "ucm"])
def test_the_scattered_ray_directions_agree_with_the_grid_the_renderer_uses(camera_model):
    """`pixel_ray_directions` must be `camera_rays` with an identity pose, or the term scores a
    camera the renderer does not have."""
    k = intrinsics(camera_model, v=1).float()
    _, grid = camera_rays(torch.eye(4)[None], k, 16, 16, camera_model=camera_model)
    y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    pixels = torch.stack([x + 0.5, y + 0.5], dim=-1).float().reshape(-1, 2)
    got = pixel_ray_directions(k[0], camera_model, pixels)
    assert torch.allclose(got, grid.reshape(-1, 3), atol=1e-6)


@pytest.mark.parametrize("camera_model", ["pinhole", "fisheye", "ucm"])
def test_projecting_and_unprojecting_a_point_returns_its_own_ray(camera_model):
    """The test scene's `project` is the inverse of the ray map; otherwise every number below is
    measuring the test helper rather than the term."""
    k = intrinsics(camera_model, v=1)[0]
    points = world_points(40, seed=3)
    pixels = project(k, camera_model, points)
    got = pixel_ray_directions(k, camera_model, pixels)
    want = points / points.norm(dim=-1, keepdim=True)
    assert torch.allclose(got, want, atol=1e-9)


# --------------------------------------------------------------------------------------------
# off means off
# --------------------------------------------------------------------------------------------

def test_the_loss_is_untouched_without_a_weight():
    """No training.match_loss_weight at all is the state every existing run is in."""
    result, batch = loss_inputs("pinhole")
    baseline = train.compute_loss(result, batch, loss_config(), edict()).loss
    with_zero = train.compute_loss(result, batch, loss_config(match_loss_weight=0.0), edict()).loss
    assert baseline.item() == with_zero.item()
    assert torch.equal(baseline, with_zero)


def test_matches_in_the_batch_change_nothing_while_the_weight_is_zero():
    """The two switches are independent; either one off means off, and the metric is an honest 0."""
    result, batch = loss_inputs("pinhole")
    result.fxfycxcy_input = result.fxfycxcy_input * torch.tensor([1.3, 1.3, 1.0, 1.0])
    baseline = train.compute_loss(result, batch, loss_config(), edict()).loss.clone()
    metrics = train.compute_loss(result, batch, loss_config(match_loss_weight=0.0), edict())
    assert torch.equal(baseline, metrics.loss)
    assert float(metrics.match_residual) == 0.0


def test_a_weight_without_matches_changes_nothing():
    """A run that asks for the term but whose loader carries no matches must not crash or drift."""
    result, batch = loss_inputs("pinhole")
    del result["input_match_pixels"]
    baseline = train.compute_loss(result, batch, loss_config(), edict()).loss.clone()
    weighted = train.compute_loss(result, batch, loss_config(match_loss_weight=10.0), edict()).loss
    assert torch.equal(baseline, weighted)
    assert train.correspondence_loss(result, loss_config(match_loss_weight=10.0)) is None


def test_the_weight_scales_the_contribution_and_nothing_else():
    result, batch = loss_inputs("pinhole")
    result.fxfycxcy_input = result.fxfycxcy_input * torch.tensor([1.3, 1.3, 1.0, 1.0])
    base = train.compute_loss(result, batch, loss_config(), edict()).loss.item()
    metrics = train.compute_loss(result, batch, loss_config("pinhole", 1.0), edict())
    doubled = train.compute_loss(result, batch, loss_config("pinhole", 2.0), edict())
    residual = float(metrics.match_residual)
    assert residual > 0.0
    assert metrics.loss.item() == pytest.approx(base + residual, rel=1e-6)
    assert doubled.loss.item() == pytest.approx(base + 2.0 * residual, rel=1e-6)


# --------------------------------------------------------------------------------------------
# on means on, and in the right direction
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("camera_model", ["pinhole", "fisheye", "ucm"])
def test_the_true_camera_scores_about_zero(camera_model):
    """The correspondences were built by projecting one cloud with exactly this camera and pose, so
    the right answer is zero and anything above the float32 floor is the term being wrong."""
    result = scene(camera_model)
    result.image = torch.zeros(1, 1, 1, H, W)
    residual = train.correspondence_loss(result, loss_config(camera_model, 1.0))
    assert float(residual) < 1e-6, f"{camera_model}: {float(residual)}"


@pytest.mark.parametrize("camera_model", ["pinhole", "fisheye", "ucm"])
def test_a_wrong_camera_scores_more_and_the_gradient_points_back(camera_model):
    """The whole point of the term: a focal length that is off must cost, on both sides of the truth."""
    result = scene(camera_model)
    result.image = torch.zeros(1, 1, 1, H, W)
    truth = result.fxfycxcy_input.clone()
    config = loss_config(camera_model, 1.0)

    at_truth = float(train.correspondence_loss(result, config))
    for factor in (0.8, 1.25):
        result.fxfycxcy_input = truth.clone()
        result.fxfycxcy_input[..., :2] *= factor
        result.fxfycxcy_input.requires_grad_(True)
        residual = train.correspondence_loss(result, config)
        assert float(residual) > 100.0 * at_truth, f"{camera_model} x{factor}: residual did not grow"
        residual.backward()
        slope = float(result.fxfycxcy_input.grad[..., 0].sum())
        # Downhill in f has to be towards the true focal length: negative slope above it, positive
        # below it, which is the sign of -(factor - 1).
        assert slope * (factor - 1.0) > 0.0, f"{camera_model} x{factor}: gradient points away, {slope}"


def test_the_alpha_gradient_points_back_as_well():
    """f is not the only intrinsic the term constrains."""
    result = scene("ucm", alpha=0.6)
    result.image = torch.zeros(1, 1, 1, H, W)
    truth = result.fxfycxcy_input.clone()
    config = loss_config("ucm", 1.0)
    for alpha in (0.45, 0.75):
        result.fxfycxcy_input = truth.clone()
        result.fxfycxcy_input[..., 4] = alpha
        result.fxfycxcy_input.requires_grad_(True)
        residual = train.correspondence_loss(result, config)
        residual.backward()
        slope = float(result.fxfycxcy_input.grad[..., 4].sum())
        assert slope * (alpha - 0.6) > 0.0, f"alpha {alpha}: gradient points away, {slope}"


def test_the_focal_length_minimum_is_at_the_truth_over_a_wide_scan():
    """No degenerate minimum anywhere: the plumb line residual needed a careful normalisation to
    avoid one at f = infinity, and this records that the raw sine needs none. Scanned out to a
    hundred times the true focal length, which is as flat as the term ever gets."""
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    truth = result.fxfycxcy_input.clone()
    config = loss_config("pinhole", 1.0)
    scan = {}
    for factor in (0.5, 0.8, 0.95, 1.0, 1.05, 1.25, 2.0, 100.0):
        result.fxfycxcy_input = truth.clone()
        result.fxfycxcy_input[..., :2] *= factor
        scan[factor] = float(train.correspondence_loss(result, config))
    assert min(scan, key=scan.get) == 1.0, scan
    # monotone away from the truth on both sides, which is what makes it an optimisable term
    below = [scan[f] for f in (0.5, 0.8, 0.95, 1.0)]
    above = [scan[f] for f in (1.0, 1.05, 1.25, 2.0, 100.0)]
    assert below == sorted(below, reverse=True), scan
    assert above == sorted(above), scan


# --------------------------------------------------------------------------------------------
# the justification: the plumb line residual is blind to f under a pinhole camera, this one is not
# --------------------------------------------------------------------------------------------

def reference_plumbline_residual(k, camera_model, pixels):
    """`training/line_geometry.plumbline_residual`, reimplemented here for the comparison below.

    lambda_1 / (lambda_1 + lambda_2) of the scatter matrix of the rays, the squared ratio of how far
    the rays of one line stick out of their best fitting plane to how far they spread inside it.
    `pixels` [n, K, 2], returns [n].
    """
    directions = pixel_ray_directions(k, camera_model, pixels)
    scatter = torch.einsum("nki,nkj->nij", directions, directions)
    eigenvalues = torch.linalg.eigvalsh(scatter).clamp_min(0.0)
    return eigenvalues[:, 0] / (eigenvalues[:, 0] + eigenvalues[:, 1]).clamp_min(1e-12)


def straight_line_pixels(k, camera_model, n=12, points_per_line=10, seed=1):
    """Pixels of `n` straight 3D lines seen by one camera, [n, points_per_line, 2]."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    while len(rows) < n:
        start = torch.tensor([
            float(torch.rand(1, generator=g, dtype=torch.float64) - 0.5) * 2.0,
            float(torch.rand(1, generator=g, dtype=torch.float64) - 0.5) * 2.0,
            3.0 + float(torch.rand(1, generator=g, dtype=torch.float64)) * 3.0,
        ], dtype=torch.float64)
        direction = torch.randn(3, generator=g, dtype=torch.float64)
        direction = direction / direction.norm()
        steps = torch.linspace(-1.0, 1.0, points_per_line, dtype=torch.float64)[:, None]
        points = start[None] + steps * direction[None]
        if float(points[:, 2].min()) <= 0.5:
            continue
        pixels = project(k, camera_model, points)
        if pixels.min() <= 0 or pixels[:, 0].max() >= W or pixels[:, 1].max() >= H:
            continue
        rows.append(pixels)
    return torch.stack(rows)


def test_the_plumb_line_residual_is_blind_to_the_pinhole_focal_length_and_this_term_is_not():
    """The justification of the whole term, measured rather than asserted, on ONE pinhole scene.

    A straight 3D line images straight under every pinhole focal length, so its rays stay coplanar
    and the plumb line residual sits at its float32 floor whatever f is. The correspondences of the
    very same camera do move, by four orders of magnitude over the same range, which is the signal
    the narrow benchmark cameras have been missing.
    """
    k = intrinsics("pinhole", v=1)[0]
    lines = straight_line_pixels(k, "pinhole")
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    truth = result.fxfycxcy_input.clone()
    config = loss_config("pinhole", 1.0)

    line32, line64, match_scan = {}, {}, {}
    for factor in (0.8, 0.9, 1.0, 1.1, 1.25, 1.5):
        scaled = k.clone()
        scaled[:2] *= factor
        line64[factor] = float(reference_plumbline_residual(scaled, "pinhole", lines).mean())
        line32[factor] = float(
            reference_plumbline_residual(scaled.float(), "pinhole", lines.float()).mean()
        )
        result.fxfycxcy_input = truth.clone()
        result.fxfycxcy_input[..., :2] *= factor
        match_scan[factor] = float(train.correspondence_loss(result, config))

    # The plumb line term does not move at all: in float64, where there is nothing left to blame on
    # rounding, it is zero to fifteen digits at every focal length. That is the geometric statement,
    # a straight 3D line images straight under every pinhole camera.
    assert max(line64.values()) < 1e-12, line64
    # In the float32 the training step runs in it is the noise of the scatter matrix, and the spread
    # over the whole scan is smaller than the smallest epipolar signal rather than a trend in f.
    assert max(line32.values()) < 1e-5, line32
    assert max(line32.values()) - min(line32.values()) < 1e-5, line32
    # The epipolar term does move, on both sides, by orders of magnitude.
    assert match_scan[1.0] < 1e-6, match_scan
    for factor in (0.8, 0.9, 1.1, 1.25, 1.5):
        assert match_scan[factor] > 1e-3, (factor, match_scan)
        assert match_scan[factor] > 100.0 * max(line32.values()), (factor, match_scan, line32)


# --------------------------------------------------------------------------------------------
# autocast, which is the one thing that silently turns this term into noise
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_the_residual_survives_bf16_autocast(device):
    """`compute_loss` runs inside the training step's autocast, and autocast re-casts einsum inputs.

    Casting the arguments to float32 does not help, because autocast is a property of the operation
    and not of the tensor. The naive number is measured here as well, so this test cannot quietly
    become vacuous if a future torch stops casting einsum.
    """
    data = scene("pinhole")
    k = data.fxfycxcy_input[0, :, None, :].to(device)
    c2w = data.c2w_input[0, :, None].to(device)
    matches = data.input_match_pixels[0].to(device)
    views = data.input_match_views[0]
    args = (k[views[:, 0]], k[views[:, 1]], "pinhole", matches, c2w[views[:, 0]], c2w[views[:, 1]])

    clean = float(epipolar_residual_mean(*args, (H, W), normalized_intrinsics=True))
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        naive = float(epipolar_residual_mean(*args, (H, W), normalized_intrinsics=True))
        with torch.autocast(device_type=device, enabled=False):
            guarded = float(epipolar_residual_mean(*args, (H, W), normalized_intrinsics=True))
    assert naive > 100.0 * max(clean, 1e-12), "autocast no longer degrades the residual, rewrite this test"
    assert guarded == clean


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_the_unguarded_gradient_near_the_truth_is_wrong(device):
    """The other half of why the guard is not cosmetic, measured so the guard test is not vacuous.

    At f times 0.99 the float32 focal length gradient is -1.06e-2. Unguarded under bf16 autocast it
    comes out +1.58e-3 on the cpu, the sign reversed, and -4.1e-3 on cuda, the sign kept but sixty
    percent short. Only the second, device independent half is asserted; the sign reversal is
    recorded here rather than pinned because which way the noise falls is not portable.
    """
    data = scene("pinhole")
    views = data.input_match_views[0]
    matches = data.input_match_pixels[0].to(device)
    c2w = data.c2w_input[0, :, None].to(device)
    scaled = data.fxfycxcy_input[0, :, None, :] * torch.tensor([0.99, 0.99, 1.0, 1.0])

    grads = {}
    for name, context in (("float32", torch.autocast(device_type=device, enabled=False)),
                          ("bf16", torch.autocast(device_type=device, dtype=torch.bfloat16))):
        # cloned, because `.to` of a cpu tensor onto the cpu returns the tensor itself and the two
        # runs would then accumulate their gradients into one and the same leaf
        k = scaled.clone().to(device).requires_grad_(True)
        with context:
            epipolar_residual_mean(
                k[views[:, 0]], k[views[:, 1]], "pinhole", matches,
                c2w[views[:, 0]], c2w[views[:, 1]], (H, W), normalized_intrinsics=True,
            ).backward()
        grads[name] = float(k.grad[..., 0].sum())

    assert grads["float32"] < 0.0, grads  # below the truth, so downhill is up in f
    assert abs(grads["bf16"] - grads["float32"]) > 0.3 * abs(grads["float32"]), grads


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_the_loss_keeps_its_floor_and_its_sign_under_autocast(device):
    """The regression test for the blocker: `correspondence_loss` called exactly as training calls it.

    Two things have to hold inside bf16 autocast. The residual at the camera that produced the
    matches stays at its float32 floor of about 7e-9 rather than the 3.0e-4 the unguarded math
    gives. And the focal length gradient still points back towards the truth, including at f times
    0.99, where without the guard it comes out +1.58e-3 on the cpu instead of -1.06e-2, that is with
    the sign reversed. The near factors are in this list on purpose: far from the truth the signal
    is large enough that even bf16 keeps the sign, so a test that only probed x0.8 and x1.25 would
    pass with the guard removed.
    """
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    for key in ("fxfycxcy_input", "c2w_input", "input_match_pixels", "image"):
        result[key] = result[key].to(device)
    truth = result.fxfycxcy_input.clone()
    config = loss_config("pinhole", 1.0)

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        at_truth = float(train.correspondence_loss(result, config))
    assert at_truth < 1e-6, f"autocast noise floor is back: {at_truth}"

    for factor in (0.8, 0.99, 1.01, 1.25):
        result.fxfycxcy_input = (
            truth * torch.tensor([factor, factor, 1.0, 1.0], device=device)
        ).requires_grad_(True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            wrong = train.correspondence_loss(result, config)
        assert float(wrong) > 100.0 * at_truth, f"x{factor} must cost more, not less"
        # Outside the autocast block, which is where train.py takes its backward; the test below
        # pins that it still does.
        wrong.backward()
        slope = float(result.fxfycxcy_input.grad[..., 0].sum())
        assert slope * (factor - 1.0) > 0.0, f"x{factor}: gradient points away, {slope}"

        plain = (truth * torch.tensor([factor, factor, 1.0, 1.0], device=device)).requires_grad_(True)
        bare = edict({**result, "fxfycxcy_input": plain})
        train.correspondence_loss(bare, config).backward()
        assert torch.allclose(result.fxfycxcy_input.grad, plain.grad, rtol=1e-5, atol=1e-12), (
            f"x{factor}: autocast changed the gradient"
        )


def test_the_training_step_takes_its_backward_outside_autocast():
    """The half of the autocast question that cannot live inside `correspondence_loss`.

    Disabling autocast around the forward does not disable it around the backward: autograd replays
    the recorded nodes under whatever context is active when `backward` is called, so a backward
    taken inside an autocast block can run these einsums in bf16 after all. Measured for THIS term
    it is harmless, the focal length gradient moving by at most one percent on either device at
    x0.8, x0.99, x1.01 and x1.25, and the honest reading is that the forward guard above is doing
    all the work. It is pinned anyway: `train.main` already dedents the backward out of the `with
    autocast_ctx` block, the plumb line residual on the parallel line stack DID flip its sign on the
    cpu when the backward sat inside it, and a refactor that moved the block would be silent here
    and loud there.
    """
    source = inspect.getsource(train.main)
    expected = (
        "                with autocast_ctx:\n"
        "                    result = model(batch, iter=step)\n"
        "                    metrics = compute_loss(result, batch, config, loss_modules)\n"
        "                    loss = metrics.loss / grad_accum\n"
        "                scaler.scale(loss).backward()\n"
    )
    assert expected in source, "the backward moved relative to the autocast block"


def test_the_loss_runs_the_residual_outside_autocast():
    """Source level, so the guard cannot be removed by a refactor that still passes the numbers."""
    source = inspect.getsource(train.correspondence_loss)
    assert "torch.autocast(device_type=matches.device.type, enabled=False)" in source
    body = source[source.index('weight = float('):]
    assert body.index("torch.autocast") < body.index("epipolar_residual_mean")


# --------------------------------------------------------------------------------------------
# the pose, which must not be the cheap way out
# --------------------------------------------------------------------------------------------

def test_the_pose_is_detached_by_default():
    """The residual can be lowered by bending the pose instead of fixing the camera, and that is the
    cheaper route. By default no gradient at all may reach the pose."""
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    result.fxfycxcy_input = (result.fxfycxcy_input * torch.tensor([1.25, 1.25, 1.0, 1.0])
                             ).requires_grad_(True)
    result.c2w_input = result.c2w_input.clone().requires_grad_(True)
    train.correspondence_loss(result, loss_config("pinhole", 1.0)).backward()
    assert result.c2w_input.grad is None
    assert float(result.fxfycxcy_input.grad.abs().sum()) > 0.0


def test_the_pose_detach_can_be_switched_off_for_a_sieve_arm():
    """The not detached variant has to be reachable from the config and really has to pass gradient,
    or the sieve arm would silently be the same arm."""
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    result.fxfycxcy_input = (result.fxfycxcy_input * torch.tensor([1.25, 1.25, 1.0, 1.0])
                             ).requires_grad_(True)
    result.c2w_input = result.c2w_input.clone().requires_grad_(True)
    config = loss_config("pinhole", 1.0, match_loss_detach_pose=False)
    train.correspondence_loss(result, config).backward()
    assert result.c2w_input.grad is not None
    assert float(result.c2w_input.grad.abs().sum()) > 0.0


# --------------------------------------------------------------------------------------------
# robustness: one wrong match must not run away with the number
# --------------------------------------------------------------------------------------------

def test_one_outlier_does_not_dominate_the_term():
    """Matchers return outliers. A single wrong match among otherwise exact ones has to be trimmed
    away, and the untrimmed number is measured next to it so the test says what the trim bought.

    One wrong pixel out of 72 exact ones, measured here: untrimmed 1.4e-3, trimmed 7.0e-9. The
    untrimmed number is not a rounding detail, it is half the signal a focal length off by five
    percent carries (2.4e-3), so without the trim a handful of bad matches would simply outvote the
    camera. The trimmed number is the clean value to the last digit.
    """
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    config = loss_config("pinhole", 1.0)
    clean = float(train.correspondence_loss(result, config))

    # One match whose second pixel sits in a far corner of the other image, in one pair only.
    result.input_match_pixels[0, 0, 0, 2:] = torch.tensor([2.0, H - 2.0])
    trimmed = float(train.correspondence_loss(result, config))
    untrimmed = float(train.correspondence_loss(result, loss_config("pinhole", 1.0, match_loss_trim=0.0)))

    assert untrimmed > 1e-3, f"the outlier is too mild to prove anything: {untrimmed}"
    assert trimmed < 1e-6, f"the outlier survived the trim: {trimmed}"
    assert trimmed == pytest.approx(clean, abs=1e-9), "the trim moved the clean value"
    assert trimmed < 0.01 * untrimmed
    assert clean < 1e-6


def test_each_sample_is_trimmed_on_its_own():
    """A batch of two cameras, one right and one badly wrong, averaged with equal weight.

    `epipolar_residual_mean` trims over all its leading dimensions at once, so across a batch the
    worst matches of the WORST sample would go first and the sample that needs correcting is the one
    being silenced. The loss therefore trims each sample separately; this pins that the result is
    the plain mean of the two per sample numbers and not the global trimmed mean.
    """
    data = scene("pinhole")
    k_true = data.fxfycxcy_input[0]
    k_wrong = k_true * torch.tensor([1.3, 1.3, 1.0, 1.0])
    batched = edict(
        fxfycxcy_input=torch.stack([k_true, k_wrong]),
        c2w_input=data.c2w_input.repeat(2, 1, 1, 1),
        input_match_pixels=data.input_match_pixels.repeat(2, 1, 1, 1),
        input_match_views=data.input_match_views.repeat(2, 1, 1),
        image=torch.zeros(1, 1, 1, H, W),
    )
    got = float(train.correspondence_loss(batched, loss_config("pinhole", 1.0)))

    matches = data.input_match_pixels[0]
    c2w = data.c2w_input[0, :, None]
    views = data.input_match_views[0]
    per_sample = [
        float(epipolar_residual_mean(
            k[:, None, :][views[:, 0]], k[:, None, :][views[:, 1]], "pinhole", matches,
            c2w[views[:, 0]], c2w[views[:, 1]], (H, W), normalized_intrinsics=True,
        ))
        for k in (k_true, k_wrong)
    ]
    assert got == pytest.approx(sum(per_sample) / 2.0, rel=1e-6)

    k_batched = batched.fxfycxcy_input[:, :, None, :]
    c2w_batched = batched.c2w_input[:, :, None]
    index = batched.input_match_views
    global_trim = float(epipolar_residual_mean(
        torch.stack([k_batched[i][index[i, :, 0]] for i in range(2)]),
        torch.stack([k_batched[i][index[i, :, 1]] for i in range(2)]),
        "pinhole",
        batched.input_match_pixels,
        torch.stack([c2w_batched[i][index[i, :, 0]] for i in range(2)]),
        torch.stack([c2w_batched[i][index[i, :, 1]] for i in range(2)]),
        (H, W), normalized_intrinsics=True,
    ))
    # and the two really are different, or the test would prove nothing
    assert abs(got - global_trim) > 0.1 * got


def test_the_matcher_confidence_weights_the_average():
    """Optional weights have to reach the mean, so a future matcher's score is usable without a
    change here."""
    data = scene("pinhole")
    data.image = torch.zeros(1, 1, 1, H, W)
    data.fxfycxcy_input = data.fxfycxcy_input * torch.tensor([1.25, 1.25, 1.0, 1.0])
    config = loss_config("pinhole", 1.0, match_loss_trim=0.0)
    plain = float(train.correspondence_loss(data, config))
    data.input_match_weights = torch.ones_like(data.input_match_pixels[..., 0])
    assert float(train.correspondence_loss(data, config)) == pytest.approx(plain, rel=1e-6)
    # A match weighted to zero has to drop out of the average entirely.
    data.input_match_weights[0, :, 0] = 0.0
    assert float(train.correspondence_loss(data, config)) != pytest.approx(plain, rel=1e-6)


# --------------------------------------------------------------------------------------------
# degenerate batches
# --------------------------------------------------------------------------------------------

def test_a_batch_without_a_single_match_is_exactly_zero_and_finite():
    """The matcher finds nothing on a textureless pair now and then; a training step must survive it."""
    result, batch = loss_inputs("pinhole")
    result.input_match_pixels = torch.full_like(result.input_match_pixels, PAD_VALUE)
    result.fxfycxcy_input = result.fxfycxcy_input.clone().requires_grad_(True)
    residual = train.correspondence_loss(result, loss_config("pinhole", 5.0))
    assert float(residual) == 0.0
    residual.backward()
    assert torch.isfinite(result.fxfycxcy_input.grad).all()
    assert float(result.fxfycxcy_input.grad.abs().sum()) == 0.0
    metrics = train.compute_loss(result, batch, loss_config("pinhole", 5.0), edict())
    assert torch.isfinite(metrics.loss)


def test_a_batch_without_a_single_pair_is_exactly_zero_and_finite():
    """Not one padded pair but no pair at all, which is what an empty cache row produces."""
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    result.input_match_pixels = result.input_match_pixels[:, :0]
    result.input_match_views = result.input_match_views[:, :0]
    result.fxfycxcy_input = result.fxfycxcy_input.clone().requires_grad_(True)
    residual = train.correspondence_loss(result, loss_config("pinhole", 5.0))
    assert float(residual) == 0.0
    residual.backward()
    assert float(result.fxfycxcy_input.grad.abs().sum()) == 0.0


def test_a_pair_without_matches_does_not_drag_the_others_down():
    """Mixed batch: two pairs with matches, one empty. The empty one must simply not count."""
    full = scene("pinhole")
    full.image = torch.zeros(1, 1, 1, H, W)
    full.fxfycxcy_input = full.fxfycxcy_input * torch.tensor([1.25, 1.25, 1.0, 1.0])
    config = loss_config("pinhole", 1.0)

    two = edict({**full})
    two.input_match_pixels = full.input_match_pixels[:, :2]
    two.input_match_views = full.input_match_views[:, :2]
    mixed = edict({**full})
    empty = torch.full_like(full.input_match_pixels[:, 2:3], PAD_VALUE)
    mixed.input_match_pixels = torch.cat([two.input_match_pixels, empty], dim=1)
    assert float(train.correspondence_loss(mixed, config)) == pytest.approx(
        float(train.correspondence_loss(two, config)), abs=1e-12
    )


@pytest.mark.parametrize("offset", [0.0, 1e-7])
def test_a_pair_of_views_sitting_on_one_point_is_zero_rather_than_a_nan(offset):
    """A vanishing baseline carries no epipolar constraint and t is undefined; the term has to say
    zero and keep a finite gradient instead of normalising float noise.

    Both offsets matter. At exactly zero the normalisation clamp alone already gives a zero, so that
    case proves nothing about `DEGENERATE_BASELINE`. At 1e-7 the clamp does not bite, the direction
    comes out of a difference of two float32 numbers whose spacing at this magnitude is 2.4e-8, and
    only the explicit guard keeps a meaningless residual out of the loss.
    """
    result = scene("pinhole", v=2)
    result.image = torch.zeros(1, 1, 1, H, W)
    result.c2w_input = result.c2w_input.clone()
    result.c2w_input[0, 1, :3, 3] = result.c2w_input[0, 0, :3, 3]
    result.c2w_input[0, 1, 0, 3] += offset
    result.c2w_input[0, 1, :3, :3] = result.c2w_input[0, 0, :3, :3]
    result.fxfycxcy_input = (result.fxfycxcy_input * torch.tensor([1.3, 1.3, 1.0, 1.0])
                             ).requires_grad_(True)
    residual = train.correspondence_loss(result, loss_config("pinhole", 1.0))
    assert float(residual) == 0.0
    residual.backward()
    assert torch.isfinite(result.fxfycxcy_input.grad).all()
    assert float(result.fxfycxcy_input.grad.abs().sum()) == 0.0


def test_the_padding_is_found_by_the_sign_of_the_first_column():
    rows = torch.tensor([[10.0, 20.0, 30.0, 40.0], [PAD_VALUE] * 4])
    assert valid_match_mask(rows).tolist() == [True, False]


# --------------------------------------------------------------------------------------------
# the gather, which is the classic way to build a loss that teaches nothing
# --------------------------------------------------------------------------------------------

def test_view_indices_outside_the_input_views_are_refused():
    """The indices have to run over the INPUT view axis, mapped through `input_idx` exactly as
    `fxfycxcy_input` is. An index that is merely in range would be silently wrong, but one that is
    out of range is the loud half of the same mistake and must not be gathered anyway."""
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    result.input_match_views = result.input_match_views.clone()
    result.input_match_views[0, 0, 1] = 7
    with pytest.raises(ValueError, match="outside the 3 input views"):
        train.correspondence_loss(result, loss_config("pinhole", 1.0))


def test_the_term_reads_the_intrinsics_of_the_two_views_the_pair_names():
    """Per view intrinsics on this branch, so a pair must not be scored with one camera per scene.

    Only view 2 is given a wrong focal length. The pairs that touch it have to cost, the pair that
    does not must stay at zero; a term that averaged the views, or read view 0 for everything, would
    fail one of the two.
    """
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    config = loss_config("pinhole", 1.0)
    result.fxfycxcy_input = result.fxfycxcy_input.clone()
    result.fxfycxcy_input[0, 2, :2] *= 1.3

    per_pair = []
    all_views = result.input_match_views.clone()
    all_matches = result.input_match_pixels.clone()
    for row in range(all_views.shape[1]):
        result.input_match_views = all_views[:, row : row + 1]
        result.input_match_pixels = all_matches[:, row : row + 1]
        per_pair.append(float(train.correspondence_loss(result, config)))

    pairs = [tuple(v) for v in all_views[0].tolist()]
    for (a, b), value in zip(pairs, per_pair):
        if 2 in (a, b):
            assert value > 1e-3, f"pair {(a, b)} should see the wrong camera of view 2: {value}"
        else:
            assert value < 1e-6, f"pair {(a, b)} touches no wrong camera but scored {value}"


def test_a_swapped_pair_of_views_would_be_visible():
    """If the two halves of a match were read against the wrong views the residual would move, so
    the term is not accidentally symmetric in a way that hides a mis-gather."""
    result = scene("pinhole")
    result.image = torch.zeros(1, 1, 1, H, W)
    config = loss_config("pinhole", 1.0)
    straight = float(train.correspondence_loss(result, config))
    result.input_match_views = result.input_match_views.flip(-1)
    swapped = float(train.correspondence_loss(result, config))
    assert straight < 1e-6
    assert swapped > 1e-3, swapped


# --------------------------------------------------------------------------------------------
# the residual itself, outside the loss
# --------------------------------------------------------------------------------------------

def test_the_residual_is_the_sine_of_the_angle_off_the_epipolar_plane():
    """A ray tilted by a known angle out of the plane its match spans with the baseline has to score
    the sine of that angle, which is what makes the number readable and bounds it by one."""
    c2w_a = torch.eye(4, dtype=torch.float64)
    c2w_b = torch.eye(4, dtype=torch.float64)
    c2w_b[0, 3] = 1.0  # baseline along x
    k = torch.tensor([100.0, 100.0, 0.0, 0.0], dtype=torch.float64)
    for degrees in (0.0, 5.0, 30.0, 90.0):
        # Ray A is (0, tan(angle), 1) normalised, ray B is (0, 0, 1): with t along x the epipolar
        # plane of ray B is the x z plane, and ray A sits `degrees` out of it.
        pixels = torch.tensor([[0.0, 100.0 * math.tan(math.radians(degrees)), 0.0, 0.0]],
                              dtype=torch.float64)
        got = float(epipolar_residual(k, k, "pinhole", pixels, c2w_a, c2w_b))
        assert got == pytest.approx(math.sin(math.radians(degrees)), abs=1e-9), degrees
