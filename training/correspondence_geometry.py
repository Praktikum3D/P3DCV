"""The differentiable epipolar residual: how far two matched viewing rays are from one plane.

The geometry
------------
A point correspondence between two input views is a pair of pixels that image the same 3D point.
Each pixel gives a viewing ray through its own projection centre, and the two rays have to meet at
that point. Two lines in space meet exactly when they are coplanar, and the plane they span also
contains the baseline between the two centres, so with

    d_A   the unit viewing direction of the pixel in view A, in world coordinates,
    d_B   the unit viewing direction of the matched pixel in view B, in world coordinates,
    t     the unit baseline, (centre of B) minus (centre of A), normalised,

the condition is the vanishing of the scalar triple product

    r = | d_A . ( t x d_B ) |.

That is the epipolar constraint written with bearing vectors instead of an essential matrix. It is
the sine of the angle between d_A and the epipolar plane that t and d_B span, so it lies in [0, 1]
and no single bad match can run away with the batch, exactly like the plumb line residual.

Why this is a camera signal and not a pose signal
-------------------------------------------------
The pixels come from the matcher and never move. The pose enters only through the rotation that
turns the two camera frames into a common one and through the direction of the baseline; the
training loss detaches both, so the only thing left that can lower r is the map from pixels to rays,
which is fx, fy, cx, cy, alpha and beta. No depth, no 3D point, no ground truth camera, and the
gradient reaches the camera heads directly instead of through the rendering. Same shape of term as
the plumb line residual, which is also a coplanarity condition, and it is built to sit next to it.

What it buys over the plumb line residual, and where it does not
----------------------------------------------------------------
Under a PINHOLE camera the plumb line residual is identically zero for every focal length: a
straight 3D line images as a straight image line whatever f is, so its rays stay coplanar and the
term teaches nothing. That is the hole this residual fills, and `tests/test_correspondence_loss.py`
measures both terms on one and the same pinhole scene to show it.

It is not unconditional, and the condition is on the MOTION, not on the camera. Write the pinhole
rays in normalised coordinates, scale f by s, and the triple product for an unrotated pair becomes

    (1/s) [ x_A t_y - y_A t_x + t_x y_B - t_y x_B ]  +  (1/s^2) [ y_A x_B - x_A y_B ] t_z.

Two different powers of s, so the zero set moves with s and f is constrained. But if the motion is
a pure translation along the optical axis (t_x = t_y = 0, no rotation) only the second bracket
survives, and if it is a pure translation inside the image plane (t_z = 0, no rotation) only the
first does: in both cases r is a fixed function of the pixels times a power of s, its zero set does
not move, and f is unobservable. This is the known degeneracy of focal length estimation from two
views, and it is why the term is averaged over many pairs with a general motion between them rather
than trusted on a single pair. The residual stays correct in those configurations, it is simply
flat in f there and contributes no focal length gradient.

Scanned over the 72 synthetic pinhole correspondences of `tests/test_correspondence_loss.py`,
float32, three view pairs with a general motion, trimmed mean residual against the factor on the
true focal length, with the plumb line residual of straight 3D lines seen by the same camera beside
it for contrast:

    factor    x0.5     x0.8     x0.95     x1.00     x1.05    x1.25    x2.0     x100
    epipolar  4.9e-2   1.3e-2   2.8e-3    6.7e-9    2.6e-3   1.1e-2   2.8e-2   5.7e-2
    plumbline 5.5e-16  1.4e-15  1.9e-15   8.7e-16   1.5e-15  1.5e-15  7.9e-15  1.2e-11

The plumb line row is float64 so that nothing in it can be blamed on rounding: it is zero at every
focal length, which is the hole this residual exists to fill. The epipolar row has a sharp minimum
at the truth and is monotone on both sides out to a hundred times f. That second property is worth
saying because the plumb line residual needed a careful normalisation to get it: there the raw
eigenvalue quotient fell towards zero as f grew and preferred an infinite focal length. Here the
rays do not collapse onto each other as f grows, they collapse onto the two optical axes, and the
triple product of those two axes with the baseline is a generically nonzero constant. So the raw
sine needs no normalisation at all.

Degenerate inputs
-----------------
A pair of views with a vanishing baseline has no epipolar constraint, t is undefined, and the
normalisation would amplify float noise into an arbitrary direction. Such pairs are detected by
`DEGENERATE_BASELINE` and return a hard 0 with a zero gradient, the same way a line with no in plane
extent does. Padded rows (`PAD_VALUE`) are weighted out by `epipolar_residual_mean` before they can
contribute. Nothing here divides by anything that can reach zero without being clamped first, so no
NaN enters the backward pass.

The gradient
------------
Everything is elementwise arithmetic plus one rotation per ray, all of it differentiable in closed
form, so unlike the plumb line residual there is no eigendecomposition to work around. The one
thing that does matter is PRECISION: the triple product is a small difference of large nearly equal
numbers, and the rotation into world coordinates is a matmul, which `torch.autocast` re-casts to
bf16 no matter what dtype its inputs have. `train.correspondence_loss` therefore evaluates the whole
thing inside an explicit `torch.autocast(..., enabled=False)` block and the training step takes its
backward outside the autocast block; both are pinned by tests.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from erayzer_core.model.utils_gaussian import UCM_MODELS, camera_theta

RHO_EPS = 1e-12
"""Added inside the square root of the image radius, as in `utils_gaussian.camera_rays`, so that a
pixel sitting exactly on the principal point gives rho > 0 and sin(theta) / rho stays finite."""

PAD_VALUE = -1.0
"""Written into the unused rows of a padded match tensor. No real pixel has a negative coordinate,
so `valid_match_mask` finds the padding by the sign of the first column alone."""

DEGENERATE_BASELINE = 1e-6
"""Below this baseline length a view pair carries no epipolar constraint and the residual is a hard
zero. The predicted poses live in the roughly unit scene scale the pose head produces, so this sits
six orders below any real baseline between two input views and only catches a pair the model has
collapsed onto one point."""

DEFAULT_TRIM = 0.3
"""Fraction of the worst matches `epipolar_residual_mean` drops before averaging.

Same value and same reason as the plumb line trim: a matcher returns outliers, a wrong match is not
coplanar under any camera, its residual is large and barely moves when the camera does, and it
drowns the matches that do carry the signal. A plain trimmed mean costs one sort. Set trim = 0 for
the plain mean."""


def _as_leading(fxfycxcy: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Broadcast intrinsics [d], [1, d], ... to `shape` + [d] and flatten the leading dims."""
    if fxfycxcy.dim() == 1:
        fxfycxcy = fxfycxcy.reshape(*([1] * len(shape)), -1)
    if fxfycxcy.dim() != len(shape) + 1:
        raise ValueError(
            f"fxfycxcy with shape {tuple(fxfycxcy.shape)} does not broadcast to {tuple(shape)} + (d,)"
        )
    expanded = fxfycxcy.expand(*shape, fxfycxcy.shape[-1])
    return expanded.reshape(-1, fxfycxcy.shape[-1])


def _as_leading_pose(c2w: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Broadcast poses [4, 4], [1, 4, 4], ... to `shape` + [4, 4] and flatten the leading dims."""
    if c2w.shape[-2:] != (4, 4):
        raise ValueError(f"c2w must be [..., 4, 4], got {tuple(c2w.shape)}")
    if c2w.dim() == 2:
        c2w = c2w.reshape(*([1] * len(shape)), 4, 4)
    if c2w.dim() != len(shape) + 2:
        raise ValueError(
            f"c2w with shape {tuple(c2w.shape)} does not broadcast to {tuple(shape)} + (4, 4)"
        )
    return c2w.expand(*shape, 4, 4).reshape(-1, 4, 4)


def _denormalize(fxfycxcy: torch.Tensor, image_hw: Optional[Tuple[int, int]]) -> torch.Tensor:
    """Scale normalised intrinsics (fractions of the image side) back to pixels.

    The dataset and the camera head carry fx, fy, cx, cy divided by the image size; `erayzer.py`
    multiplies them back by width and height before rendering, and this does the same, leaving the
    alpha and beta columns alone because they are dimensionless.
    """
    if image_hw is None:
        raise ValueError("normalized_intrinsics needs image_hw to scale by")
    h, w = int(image_hw[0]), int(image_hw[1])
    scale = torch.tensor([w, h, w, h], dtype=fxfycxcy.dtype, device=fxfycxcy.device)
    if fxfycxcy.shape[-1] > 4:
        pad = torch.ones(fxfycxcy.shape[-1] - 4, dtype=fxfycxcy.dtype, device=fxfycxcy.device)
        scale = torch.cat([scale, pad])
    return fxfycxcy * scale


def pixel_ray_directions(
    fxfycxcy: torch.Tensor,
    camera_model: str,
    pixels: torch.Tensor,
) -> torch.Tensor:
    """Unit viewing directions in camera coordinates for arbitrary subpixel coordinates.

    * `fxfycxcy` [..., 4] in pixels, [..., 5] with alpha for "ucm", [..., 6] with beta for "eucm",
      broadcast against the leading dimensions of `pixels`,
    * `pixels` [..., 2], x and y in this repository's convention (centre of pixel (col, row) at
      (col + 0.5, row + 0.5)).

    Returns [..., 3]. This is the same math as `utils_gaussian.camera_rays` with an identity pose,
    and it calls the very same `camera_theta`, which is where the camera model lives. It exists
    separately only because `camera_rays` builds a full h x w pixel grid, while matched pixels are a
    scattered handful of subpixel positions. A test pins this function against `camera_rays` on a
    full grid, so the two cannot drift apart.
    """
    fx = fxfycxcy[..., 0]
    fy = fxfycxcy[..., 1]
    cx = fxfycxcy[..., 2]
    cy = fxfycxcy[..., 3]
    x = (pixels[..., 0] - cx) / fx
    y = (pixels[..., 1] - cy) / fy
    z = torch.ones_like(x)

    if camera_model != "pinhole":
        rho = torch.sqrt(x * x + y * y + RHO_EPS)
        alpha = fxfycxcy[..., 4] if camera_model in UCM_MODELS else None
        beta = fxfycxcy[..., 5] if camera_model == "eucm" else None
        theta = camera_theta(rho, camera_model, alpha, beta)
        sin_theta = torch.sin(theta)
        x, y, z = x * sin_theta / rho, y * sin_theta / rho, torch.cos(theta)

    direction = torch.stack([x, y, z], dim=-1)
    return direction / torch.norm(direction, dim=-1, keepdim=True).clamp_min(RHO_EPS)


def valid_match_mask(matches: torch.Tensor) -> torch.Tensor:
    """Which rows of a padded match tensor are real, [...] bool for `matches` [..., 4].

    Unused rows are filled with `PAD_VALUE`, which no real pixel coordinate can take, so a row is
    padding exactly when its first column is negative.
    """
    return matches[..., 0] >= 0


def epipolar_residual(
    fxfycxcy_a: torch.Tensor,
    fxfycxcy_b: torch.Tensor,
    camera_model: str,
    matches: torch.Tensor,
    c2w_a: torch.Tensor,
    c2w_b: torch.Tensor,
    image_hw: Optional[Tuple[int, int]] = None,
    *,
    normalized_intrinsics: bool = False,
) -> torch.Tensor:
    """How far each matched pair of viewing rays is from meeting, |d_A . (t x d_B)| in [0, 1].

    * `fxfycxcy_a`, `fxfycxcy_b` [..., d] for the two views of each match, d = 4 / 5 / 6 by camera
      model, broadcast against the leading dimensions of `matches`; with `normalized_intrinsics` the
      first four columns are fractions of the image side and `image_hw` scales them back. The two
      arguments are separate because on this branch every view has its own intrinsics.
    * `camera_model` "pinhole", "fisheye", "ucm" or "eucm", as everywhere else in the repository.
    * `matches` [..., 4], the columns being x_A, y_A, x_B, y_B.
    * `c2w_a`, `c2w_b` [..., 4, 4] camera to world of the two views, broadcast the same way.
      Detach them to keep the term from paying for the camera with the pose; `correspondence_loss`
      does that by default.
    * `image_hw` (h, w) of the images the pixels were found on, only needed for normalised
      intrinsics.

    Returns [...], differentiable with respect to every intrinsic, and with respect to the poses
    unless they arrive detached. A pair of views whose centres coincide gives 0 with a zero
    gradient. An empty input gives an empty result that still carries a gradient.
    """
    if matches.dim() < 1 or matches.shape[-1] != 4:
        raise ValueError(f"matches must be [..., 4], got {tuple(matches.shape)}")
    for name, k in (("fxfycxcy_a", fxfycxcy_a), ("fxfycxcy_b", fxfycxcy_b)):
        if not isinstance(k, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        needed = {"ucm": 5, "eucm": 6}.get(camera_model, 4)
        if k.shape[-1] < needed:
            raise ValueError(
                f"camera model {camera_model!r} needs {needed} intrinsics, got {k.shape[-1]}"
            )

    if normalized_intrinsics:
        fxfycxcy_a = _denormalize(fxfycxcy_a, image_hw)
        fxfycxcy_b = _denormalize(fxfycxcy_b, image_hw)

    leading = matches.shape[:-1]
    flat_matches = matches.reshape(-1, 4)
    flat_k_a = _as_leading(fxfycxcy_a, leading)
    flat_k_b = _as_leading(fxfycxcy_b, leading)
    flat_pose_a = _as_leading_pose(c2w_a, leading)
    flat_pose_b = _as_leading_pose(c2w_b, leading)
    if flat_matches.shape[0] == 0:
        # Still a node in the graph, so a batch that carries no match at all can be backwarded.
        zero = 0.0 * (flat_k_a.sum() + flat_k_b.sum() + flat_pose_a.sum() + flat_pose_b.sum())
        return matches.new_zeros(leading) + zero

    d_a = pixel_ray_directions(flat_k_a, camera_model, flat_matches[:, 0:2])  # [n, 3], camera A
    d_b = pixel_ray_directions(flat_k_b, camera_model, flat_matches[:, 2:4])  # [n, 3], camera B

    # Into the common world frame. A rotation keeps the length, but renormalising costs nothing and
    # survives a pose head that hands out a slightly non orthonormal matrix.
    d_a = torch.einsum("nij,nj->ni", flat_pose_a[:, :3, :3], d_a)
    d_b = torch.einsum("nij,nj->ni", flat_pose_b[:, :3, :3], d_b)
    d_a = d_a / torch.norm(d_a, dim=-1, keepdim=True).clamp_min(RHO_EPS)
    d_b = d_b / torch.norm(d_b, dim=-1, keepdim=True).clamp_min(RHO_EPS)

    baseline = flat_pose_b[:, :3, 3] - flat_pose_a[:, :3, 3]  # [n, 3]
    length = torch.norm(baseline, dim=-1, keepdim=True)
    t = baseline / length.clamp_min(RHO_EPS)

    # The einsums above come out in whatever dtype autocast chose for them, the baseline in the
    # dtype it was handed, and `torch.cross` refuses to mix the two. Under the autocast guard the
    # cast is a no-op; without it the term degrades into noise rather than raising, which is what
    # lets the test measure how bad the unguarded number really is.
    residual = torch.einsum("ni,ni->n", d_a, torch.cross(t.to(d_b.dtype), d_b, dim=-1)).abs()
    # A pair of views sitting on one point constrains nothing; the clamp above already made t
    # finite, so this `where` only replaces a meaningless value by an honest zero and cannot pull a
    # NaN in through its unused branch.
    degenerate = length.detach().squeeze(-1) <= DEGENERATE_BASELINE
    residual = torch.where(degenerate, torch.zeros_like(residual), residual)
    return residual.reshape(leading)


def epipolar_residual_mean(
    fxfycxcy_a: torch.Tensor,
    fxfycxcy_b: torch.Tensor,
    camera_model: str,
    matches: torch.Tensor,
    c2w_a: torch.Tensor,
    c2w_b: torch.Tensor,
    image_hw: Optional[Tuple[int, int]] = None,
    *,
    normalized_intrinsics: bool = False,
    trim: float = DEFAULT_TRIM,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """`epipolar_residual` averaged over the real rows of a padded tensor, a scalar.

    `matches` [..., n_max, 4] straight out of the batch, padding included: padded rows are found
    with `valid_match_mask`, evaluated anyway on a harmless substitute so no NaN can enter through
    them, and left out of the average. `weights` [..., n_max] optionally weights the real matches
    (the matcher's confidence, say). With no real match at all the result is a differentiable zero,
    which keeps a training step whose matcher returned nothing from crashing.

    `trim` drops that fraction of the worst matches before averaging, over all leading dimensions
    at once; see DEFAULT_TRIM. Call this once per SAMPLE, never across a batch, or the sample whose
    camera is furthest off is the one the trim silences.
    """
    valid = valid_match_mask(matches)
    safe_matches = torch.where(valid[..., None], matches, torch.zeros_like(matches))
    residual = epipolar_residual(
        fxfycxcy_a, fxfycxcy_b, camera_model, safe_matches, c2w_a, c2w_b, image_hw,
        normalized_intrinsics=normalized_intrinsics,
    )
    weight = valid.to(residual.dtype)
    if weights is not None:
        weight = weight * weights.to(residual.dtype)

    if trim > 0.0:
        # Which matches survive is decided on the detached values and then held fixed as a weight,
        # so the average stays a plain weighted mean and the gradient never runs through the sort.
        flat = residual.detach().reshape(-1)
        flat_weight = weight.reshape(-1)
        count = int(flat_weight.gt(0).sum())
        keep = max(1, int(round((1.0 - float(trim)) * count)))
        if 0 < keep < count:
            # Dropped matches go to the end of the order by being pushed past every real residual.
            order = torch.argsort(torch.where(flat_weight > 0, flat, torch.full_like(flat, float("inf"))))
            cut = torch.zeros_like(flat_weight)
            cut[order[:keep]] = 1.0
            weight = weight * cut.reshape(weight.shape)

    total = weight.sum()
    return (residual * weight).sum() / total.clamp_min(1e-6)
