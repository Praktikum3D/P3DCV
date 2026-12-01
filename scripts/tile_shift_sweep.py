#!/usr/bin/env python
"""What the four children of a tiled Gaussian owe their parent, derived and then measured.

`train.adapt_gaussian_head` widens a one Gaussian per pixel head onto u*u Gaussians per pixel. Each
child inherits its parent's depth, rotation, colour and opacity, sits on its own sub pixel ray, and
gets one u'th of its parent's size. The question this script exists for is whether the opacity
should really be inherited unchanged, and if not, by how much it should move; `model.tile_scale_log_shift`
and `model.tile_opacity_logit_shift` are the two knobs, and this measures them without needing a
checkpoint, a transformer or a cluster.

THE CALCULATION

Take a surface covered by pixel aligned Gaussians on a grid of spacing s, each with an isotropic
image footprint of width sigma and a peak alpha of a. The transmittance at a point x is the product
over the grid, so

    -log T(x) = - sum_i log(1 - a exp(-|x - x_i|^2 / 2 sigma^2))
              = sum_{k>=1} (a^k / k) sum_i exp(-k |x - x_i|^2 / 2 sigma^2)

and the inner lattice sum is, by Poisson summation, (1/s^2)(2 pi sigma^2 / k) up to ripple terms of
order exp(-2 pi^2 sigma^2 / k s^2). So the optical depth of the layer is

    tau = (2 pi sigma^2 / s^2) * Li2(a),        Li2(a) = a + a^2/4 + a^3/9 + ...

Now compare the two layers, measured in pixels of the FINE grid. The parent layer has spacing u and
width sigma; the child layer has spacing 1 and width sigma/u. Then

    tau_parent = (2 pi sigma^2 / u^2) Li2(a)
    tau_child  = (2 pi (sigma/u)^2 / 1) Li2(a') = (2 pi sigma^2 / u^2) Li2(a')

and the two are equal exactly when Li2(a') = Li2(a), that is when a' = a. The ripple terms carry
sigma/s, which is sigma/u for both layers, so they match too. The first order answer is therefore
that the opacity should be inherited UNCHANGED, which is what the code does, and the knob should sit
at 0. The intuition that four small kernels cover less than one big one is about the same alpha mass
spread over a NARROWER profile; here the mass per unit area is what is held fixed, and the profile
width is the same, because u^2 times as many kernels of 1/u the width tile the same surface.

The calculation assumes a flat surface, one layer, isotropic footprints, and sigma at least a pixel
or two. A real reconstruction breaks every one of those, and the step 0 gap says something is lost
that the calculation does not see. So the answer below is measured, not asserted. It does not come
out where the calculation says, and the measurement wins; the honest reading is that one of those
assumptions does not hold in a real scene, and which one is not settled here.

WHAT THE NUMBER BELOW IS, AND WHAT IT IS NOT

The measurement scores the tiled field against the PARENT'S OWN RENDERING, which is the right
target for one question only: how much does the rebuild cost at step 0, before any training. It is
the wrong target for the question the finer head exists for. The parent's rendering is blurry, so a
shift that reproduces it perfectly would score a perfect step 0 and give back every bit of the
sharpness the change was made for. The two knobs trade off against each other along a ridge, and
the ridge this measurement walks up is the one that matches the parent's BLUR, not the one that
matches its coverage.

So read a row as "this is how much of the step 0 gap this shift closes", never as "this is the
better model". A shift that closes the gap and a shift that trains to a better picture are two
different questions, and only the second one is answered by a training run.

THE MEASUREMENT

A field of pixel aligned Gaussians is built the way `ERayZer.forward` builds one: a depth per pixel
along the camera's own rays, scale and opacity through the same bias and clamp, children on the sub
pixel rays of the same camera at the same range. The coarse field is rendered at `--size`, the tiled
field at u times that and averaged back down with the box filter the evaluation uses, and the two
are compared. A shift that reproduces the parent's rendering is a shift that costs nothing at step 0.

    python scripts/tile_shift_sweep.py --size 128 --factor 2
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from easydict import EasyDict as edict

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from erayzer_core.model.erayzer import tangent_plane_depth_offset  # noqa: E402
from erayzer_core.model.utils_gaussian import Renderer, camera_rays  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=128, help="coarse render size in pixels")
    parser.add_argument("--factor", type=int, default=2, help="u, Gaussians per pixel and axis")
    parser.add_argument("--camera-model", default="eucm")
    parser.add_argument("--alpha", type=float, default=0.62, help="the (E)UCM alpha")
    parser.add_argument("--f-scale", type=float, default=0.26, help="focal length over image width")
    parser.add_argument("--scaling-bias", type=float, default=-3.0)
    parser.add_argument("--scaling-max", type=float, default=-2.0)
    parser.add_argument("--opacity-bias", type=float, default=-2.0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--scale-shifts",
        default="",
        help="comma separated scale shifts to sweep as well, default is only -log(u)",
    )
    parser.add_argument(
        "--opacity-shifts",
        default="-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3,0.4,0.6,0.8",
        help="comma separated opacity logit shifts to sweep",
    )
    parser.add_argument(
        "--tangent",
        action="store_true",
        help="put the children on the local tangent plane; READ THE WARNING THIS PRINTS",
    )
    return parser.parse_args()


def renderer_config(args: argparse.Namespace) -> edict:
    return edict(
        {
            "model": {
                "camera_model": args.camera_model,
                "renderer": "geer",
                "geer_tile_mode": "projection",
                "near_plane": 0.01,
                "use_gsplat": True,
                "use_deferred_rendering": False,
                "gaussians": {"sh_degree": 0},
            },
            "dataset": {"camera_name": "lcam_fish"},
            "training": {},
        }
    )


def intrinsics(args: argparse.Namespace, size: int, device) -> torch.Tensor:
    """fxfycxcy for one camera at this resolution, the same physical camera at any size."""
    f = args.f_scale * size
    row = [f, f, size / 2.0, size / 2.0]
    if args.camera_model in ("ucm", "eucm"):
        row.append(args.alpha)
    if args.camera_model == "eucm":
        row.append(1.0)
    return torch.tensor([row], dtype=torch.float32, device=device)


def smooth_depth(size: int, generator: torch.Generator) -> torch.Tensor:
    """A depth map that looks like a scene: a smooth surface with a step and a tilt in it.

    Not noise. Neighbouring Gaussians of a reconstruction sit on a surface, and whether the four
    children of a pixel cover what their parent covered is a question about surfaces; a field of
    independent depths would be a cloud and would answer a different question.
    """
    low = torch.randn(1, 1, 8, 8, generator=generator)
    field = F.interpolate(low, size=(size, size), mode="bicubic", align_corners=False)[0, 0]
    field = 3.0 + 1.2 * field / field.abs().max().clamp_min(1e-6)
    y = torch.arange(size, dtype=torch.float32)[:, None].expand(size, size)
    x = torch.arange(size, dtype=torch.float32)[None, :].expand(size, size)
    field = field + 0.6 * (x / size)                      # a tilt
    field = torch.where(y > 0.62 * size, field + 1.5, field)  # a depth discontinuity
    return field.clamp(0.5, 7.5)


def build_field(args: argparse.Namespace, size: int, device) -> Tuple[torch.Tensor, ...]:
    """The raw per pixel predictions of a head, before any bias or clamp. One set, shared by both arms.

    These are what a checkpoint's head emits and what tiling copies into the children unchanged, so
    the two arms differ only in where the Gaussians sit and in the two shifts under test.
    """
    generator = torch.Generator().manual_seed(args.seed)
    n = size * size
    depth = smooth_depth(size, generator).reshape(n)
    # the raw scaling, spread so that a good share of it sits against the cap, as a trained
    # checkpoint's does, and the rest below it
    raw_scaling = torch.randn(n, 1, generator=generator) * 0.8 + 0.6
    raw_scaling = raw_scaling.expand(n, 3).contiguous()
    raw_opacity = torch.randn(n, 1, generator=generator) * 1.2 + 2.0
    rotation = torch.randn(n, 4, generator=generator)
    colour = torch.rand(n, 1, 3, generator=generator) * 2.0 - 1.0
    return (
        depth.to(device),
        raw_scaling.to(device),
        raw_opacity.to(device),
        rotation.to(device),
        colour.to(device),
    )


def to_gs(raw_scaling, raw_opacity, bias, cap, opacity_bias):
    """The activation of GaussiansUpsampler.to_gs, the one both arms go through."""
    scaling = (raw_scaling + bias).clamp(max=cap).clamp(min=-10.0)
    opacity = (raw_opacity + opacity_bias).clamp(min=-10.0)
    return scaling, opacity


def render(config, args, size, xyz, colour, scaling, rotation, opacity, device):
    c2w = torch.eye(4, device=device)[None, None]
    return Renderer(config)(
        xyz[None], colour[None], scaling[None], rotation[None], opacity[None],
        size, size, C2W=c2w, fxfycxcy=intrinsics(args, size, device)[None],
    ).render[0, 0]


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this renders, so it needs a GPU")
    device = torch.device("cuda")
    u = args.factor
    config = renderer_config(args)
    coarse, fine = args.size, args.size * u

    depth, raw_scaling, raw_opacity, rotation, colour = build_field(args, coarse, device)

    # Where the Gaussians sit: one per coarse pixel on the coarse rays, and u*u per coarse pixel on
    # the fine rays, all at the same range, which is exactly what ERayZer.forward does.
    c2w = torch.eye(4, device=device)[None]
    ray_o_c, ray_d_c = camera_rays(c2w, intrinsics(args, coarse, device), coarse, coarse, args.camera_model)
    ray_o_f, ray_d_f = camera_rays(c2w, intrinsics(args, fine, device), fine, fine, args.camera_model)
    xyz_coarse = (ray_o_c + depth.reshape(1, coarse, coarse, 1) * ray_d_c).reshape(-1, 3)
    depth_fine = depth.reshape(coarse, coarse).repeat_interleave(u, 0).repeat_interleave(u, 1)
    if args.tangent:
        # The same function the model uses, fed the same way, so this measures the correction and
        # not a second implementation of it.
        depth_fine = depth_fine + tangent_plane_depth_offset(
            depth_fine[None, None, None],
            u,
            torch.tensor([[args.f_scale * fine]], device=device),
        )[0, 0, 0]
    xyz_fine = (ray_o_f + depth_fine[None, ..., None] * ray_d_f).reshape(-1, 3)

    def tile(values):
        """One parent value to its u*u children, in the 'b (v hh ww ph pw) c' order of the model."""
        channels = values.shape[-1]
        grid = values.reshape(coarse, coarse, channels)
        grid = grid.repeat_interleave(u, 0).repeat_interleave(u, 1)
        return grid.reshape(-1, channels)

    scaling_c, opacity_c = to_gs(raw_scaling, raw_opacity, args.scaling_bias, args.scaling_max, args.opacity_bias)
    reference = render(config, args, coarse, xyz_coarse, colour, scaling_c, rotation, opacity_c, device)
    assert reference.std().item() > 0.01, "a blank rendering would make this measurement vacuous"

    colour_f, rotation_f = tile(colour.reshape(-1, 3)).reshape(-1, 1, 3), tile(rotation)
    raw_scaling_f, raw_opacity_f = tile(raw_scaling), tile(raw_opacity)

    # The control, and the first number to read. The PARENT Gaussians, untouched, drawn at the fine
    # resolution and averaged back down. Nothing is tiled and nothing is shifted, so this is what
    # the resolution change alone does to this field, and it separates the cost of drawing at u
    # times the size from the cost of tiling.
    #
    # It is NOT a ceiling. A field of Gaussians well below a pixel is sampled badly at the coarse
    # size, and four smaller Gaussians per pixel can fill those holes and land closer to the coarse
    # rendering than the parent field itself does; at a small --size, where the focal length makes
    # every footprint sub pixel, the control is beaten by the tiled rows. Where the control is high,
    # the resolution change is cheap and the rows below are measuring the tiling.
    same_field_fine = render(
        config, args, fine, xyz_coarse, colour, scaling_c, rotation, opacity_c, device
    )
    control = F.avg_pool2d(same_field_fine.float()[None], u)[0]
    control_psnr = -10.0 * math.log10(
        max(F.mse_loss(control, reference.float()).item(), 1e-12)
    )
    print(f"control, the same Gaussians drawn at {fine} px and averaged down: {control_psnr:.2f} dB")
    print("  the resolution change with no tiling in it, a reference point and not a ceiling")
    print()

    scale_shifts = (
        [float(v) for v in args.scale_shifts.split(",") if v.strip()]
        if args.scale_shifts.strip()
        else [-math.log(u)]
    )
    opacity_shifts = [float(v) for v in args.opacity_shifts.split(",") if v.strip()]

    if args.tangent:
        # Said loudly, because the obvious reading of the number is the wrong one.
        print(
            "WARNING: --tangent cannot be judged by the column below. This measurement scores\n"
            "against the PARENT'S rendering, and the parent sits on the sphere by construction,\n"
            "one Gaussian per coarse pixel at one range. A correction whose whole purpose is to\n"
            "leave that sphere therefore scores WORSE here while being more correct. The number\n"
            "that decides it is the step 0 evaluation against the real frames.\n"
        )
    print(f"u = {u}, coarse {coarse} px, fine {fine} px, camera {args.camera_model}")
    print(f"scaling_bias {args.scaling_bias}, scaling_max {args.scaling_max}, opacity_bias {args.opacity_bias}")
    print(f"the calculation above predicts an opacity shift of 0.0 and a scale shift of {-math.log(u):.4f}")
    print()
    print(f"{'scale shift':>12} {'opacity shift':>14} {'psnr vs parent':>16}")
    best = None
    for scale_shift in scale_shifts:
        for opacity_shift in opacity_shifts:
            scaling_f, opacity_f = to_gs(
                raw_scaling_f,
                raw_opacity_f,
                args.scaling_bias + scale_shift,
                args.scaling_max + scale_shift,
                args.opacity_bias + opacity_shift,
            )
            drawn = render(config, args, fine, xyz_fine, colour_f, scaling_f, rotation_f, opacity_f, device)
            down = F.avg_pool2d(drawn.float()[None], u)[0]
            mse = F.mse_loss(down, reference.float()).item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            flag = ""
            if best is None or psnr > best[2]:
                best, flag = (scale_shift, opacity_shift, psnr), ""
            print(f"{scale_shift:12.4f} {opacity_shift:14.3f} {psnr:16.2f}{flag}")
    print()
    print(f"best: scale shift {best[0]:.4f}, opacity shift {best[1]:.3f}, {best[2]:.2f} dB against the parent")
    print(
        "\nread this as how much of the step 0 gap a shift closes, not as which model is better:\n"
        "the target here is the parent's own rendering, which is blurry, so a shift that reproduces\n"
        "it perfectly would also give back the sharpness the finer head exists for. Confirm any\n"
        "candidate on the real checkpoint against the real frames before believing it."
    )


if __name__ == "__main__":
    main()
