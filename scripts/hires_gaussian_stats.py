#!/usr/bin/env python
"""How big the Gaussians actually are, in PIXELS, in the middle of the image and at its edge.

A Gaussian's size is stored in world units, and world units say nothing about whether a
reconstruction can be sharp. What decides that is how many pixels the Gaussian covers, and on a 195
degree fisheye those are two very different questions in the middle of the image and at the rim: the
same world size lands on a very different number of pixels because the camera's angular resolution
is not constant. This sorts the Gaussians into rings by image radius and reports, per ring, the
median size in pixels, the share above 2, 4 and 10 pixels, and the median opacity.

Run it on both models. A head that predicts u*u Gaussians per pixel is supposed to make them a
factor u smaller, and whether it really did is the direct check on whether it is doing its job.

THE CONVERSION, AND ITS THREE APPROXIMATIONS

A Gaussian of world radius s at distance d along the ray subtends an angle, and that angle lands on
some number of pixels. Each step costs an assumption, and none of them is hidden:

1.  ISOTROPIC EQUIVALENT. A Gaussian has three axes and an orientation; its footprint depends on
    both. This takes the mean of the three axes as one radius and ignores the orientation. For the
    flat, surface aligned Gaussians a reconstruction learns, this UNDERSTATES the footprint, because
    the two large axes dominate what is seen and the small one is averaged into them.
2.  SMALL ANGLE. The subtended angle is taken as s / d, which is exact in the limit and good to
    better than a percent while a Gaussian is small against its own distance. It is reported, so a
    scene where it does not hold can be spotted: `max_angle_ratio` below is the largest s / d seen.
3.  AREA EQUIVALENT MAGNIFICATION. A camera with r = f rho(theta) magnifies differently along the
    radius and across it: m_r = dr/dtheta and m_t = r / sin(theta). On a 195 degree fisheye these
    differ by a lot at the rim, so a single number has to choose. This uses their geometric mean,
    which preserves AREA, and reports m_t / m_r per ring so the anisotropy it averaged over is
    visible rather than lost.

m_r comes from the project's own `camera_theta`, differentiated numerically along the radius, so it
follows whatever camera model the config names and is not a second derivation of the projection.

THE UNIT. Everything is reported in pixels of the TOKEN grid, the configured image size, for both
models. That is the only choice that makes them comparable: measured in each model's own render
pixels a finer head would come out the same size, because its Gaussians are half as big AND its
pixels are half as big. In token pixels, a model with u = 2 doing its job shows half the median.

    python scripts/hires_gaussian_stats.py \
        --checkpoint /mnt/.../runs/hires-long/last.pt \
        --config     /mnt/.../runs/hires-long/config.yaml \
        --data /mnt/.../image_lcam_fish.zip --out-dir ~/runs/diag/gstats
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from einops import rearrange

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402
import train  # noqa: E402
from erayzer_core.model.utils_gaussian import UCM_MODELS, camera_theta, pixel_angles  # noqa: E402

PIXEL_THRESHOLDS = (2.0, 4.0, 10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--rings", type=int, default=4, help="rings by image radius, centre first")
    parser.add_argument("--seed", type=int, default=evaluate.EVALUATION_SEED)
    parser.add_argument("-s", dest="overrides", nargs=2, action="append", metavar=("KEY", "VALUE"), default=[])
    return parser.parse_args()


def build_config(args: argparse.Namespace):
    overrides = list(args.overrides) + [
        ("dataset.eval_path", str(Path(args.data).expanduser())),
        ("training.resume_ckpt", "none"),
        ("training.batch_size_per_gpu", "1"),
        ("training.num_workers", "0"),
        ("training.perceptual_loss_weight", "0.0"),
        ("training.random_split", "false"),
        ("evaluation.seed", str(args.seed)),
    ]
    config = train.load_config(str(Path(args.config).expanduser()), overrides)
    config.inference = False
    config.data_repeat = 1
    config.evaluation = dict(
        config.get("evaluation", {}),
        checkpoint_path=str(Path(args.checkpoint).expanduser()),
        out_dir="",
        seed=args.seed,
    )
    return config


def radial_magnifications(fxfycxcy: torch.Tensor, camera_model: str, max_radius: float, steps: int = 4096):
    """m_r and m_t as functions of image radius, [steps] each, plus the radii they are sampled at.

    m_r = dr/dtheta is differentiated numerically off `camera_theta`, the project's own projection,
    so this follows whatever camera the config names. m_t = r / sin(theta) is the tangential
    magnification, which is a different number on a wide camera and the reason a single "size in
    pixels" has to say which one it means.
    """
    device = fxfycxcy.device
    radius = torch.linspace(1e-4, max_radius, steps, device=device, dtype=torch.float64)
    focal = fxfycxcy[0].double()
    rho = radius / focal
    alpha = fxfycxcy[4].double() if camera_model in UCM_MODELS else None
    beta = fxfycxcy[5].double() if camera_model == "eucm" else None
    theta = camera_theta(rho, camera_model, alpha, beta).double()

    # dr/dtheta by central differences on a monotone curve
    d_theta = torch.gradient(theta, spacing=(radius,))[0]
    m_r = 1.0 / d_theta.abs().clamp_min(1e-12)
    m_t = radius / torch.sin(theta).abs().clamp_min(1e-12)
    # at the very centre both tend to the focal length; the tangential form is 0/0 there
    m_t[0] = m_r[0] = focal
    return radius, m_r, m_t


def gaussian_sizes(model, result, config, factor: int):
    """Size in token pixels, opacity, image radius fraction and the anisotropy, per Gaussian.

    Everything is taken in the INPUT views, which is where the Gaussians are pixel aligned and so
    the one frame in which each Gaussian has a well defined home pixel, a well defined distance and
    a well defined place in the image.
    """
    camera_model = str(config.model.get("camera_model", "pinhole"))
    gaussians = result.gaussians[0]
    v_in = result.c2w_input.shape[1]
    hh, ww, gph, gpw = model.hh, model.ww, model.gph, model.gpw
    height, width = hh * gph, ww * gpw

    def to_image(values):
        return rearrange(
            values[None], "b (v hh ww ph pw) c -> b v c (hh ph) (ww pw)",
            v=v_in, hh=hh, ww=ww, ph=gph, pw=gpw,
        )[0]

    scale = to_image(gaussians.get_scaling).mean(dim=1)          # [v, H, W] isotropic equivalent
    opacity = to_image(gaussians.get_opacity)[:, 0]              # [v, H, W]
    depth = (result.pixelalign_xyz[0] - result.ray_o[0]).norm(dim=1)   # [v, H, W]

    # the input camera in pixels of the FINE grid, which is the grid the Gaussians live on
    camera = result.fxfycxcy_input[0].float().clone()
    camera[:, 0] *= width
    camera[:, 1] *= height
    camera[:, 2] *= width
    camera[:, 3] *= height
    _, _, radius, theta, valid = pixel_angles(camera, height, width, camera_model, exact=True)

    sizes, opacities, fractions, anisotropy = [], [], [], []
    angle_ratio = 0.0
    for view in range(v_in):
        grid, m_r, m_t = radial_magnifications(camera[view], camera_model, float(radius[view].max()) + 1.0)
        flat_radius = radius[view].reshape(-1).double()
        index = torch.searchsorted(grid, flat_radius.clamp(grid[0], grid[-1])).clamp(0, grid.numel() - 1)
        mr = m_r[index].reshape(radius[view].shape).float()
        mt = m_t[index].reshape(radius[view].shape).float()

        angle = scale[view] / depth[view].clamp_min(1e-6)        # the small angle step
        angle_ratio = max(angle_ratio, float(angle.max()))
        size_fine = angle * torch.sqrt((mr * mt).clamp_min(1e-12))
        keep = valid[view] & torch.isfinite(size_fine) & (depth[view] > 1e-4)

        sizes.append((size_fine[keep] / factor))                 # token pixels, the common unit
        opacities.append(opacity[view][keep])
        fractions.append(radius[view][keep] / (width / 2.0))
        anisotropy.append((mt / mr.clamp_min(1e-12))[keep])
    return (
        torch.cat(sizes),
        torch.cat(opacities),
        torch.cat(fractions),
        torch.cat(anisotropy),
        angle_ratio,
    )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this renders, so it needs a GPU")
    device = torch.device("cuda")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args)
    factor = int(config.model.get("gs_per_pixel_sqrt", 1))
    token_size = int(config.model.image_tokenizer.image_size)

    evaluate.seed_everything(args.seed)
    dataloader = evaluate.build_dataloader(config, rank=0, world_size=1)
    model = evaluate.build_model(config, device, rank=0).eval()

    sizes, opacities, fractions, anisotropy = [], [], [], []
    worst_angle = 0.0
    scenes = 0
    for index, batch in enumerate(dataloader):
        if index >= args.scenes:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        torch.manual_seed(args.seed + index)
        with torch.no_grad(), evaluate.autocast_context(config, device):
            result = model(batch)
        if not result.get("gaussians"):
            raise SystemExit("no Gaussian objects in the result; this needs the evaluation config")
        s, o, f, a, ratio = gaussian_sizes(model, result, config, factor)
        sizes.append(s.cpu())
        opacities.append(o.cpu())
        fractions.append(f.cpu())
        anisotropy.append(a.cpu())
        worst_angle = max(worst_angle, ratio)
        scenes += 1

    size = torch.cat(sizes)
    opacity = torch.cat(opacities)
    fraction = torch.cat(fractions)
    aniso = torch.cat(anisotropy)

    lines: List[str] = []

    def say(text: str) -> None:
        print(text)
        lines.append(text)

    say(f"gs_per_pixel_sqrt = {factor}, {size.numel()} Gaussians over {scenes} scenes")
    say(f"sizes in PIXELS OF THE {token_size} PIXEL TOKEN GRID, the same unit for both models,")
    say("so a head with u = 2 that is doing its job shows half the median of a head with u = 1.")
    say("")
    say("approximations, all three of them, see the module docstring:")
    say("  1 isotropic equivalent: the mean of the three axes, orientation ignored (understates)")
    say(f"  2 small angle: size / distance, largest seen here {worst_angle:.4f} (good while well under 1)")
    say("  3 area equivalent magnification: geometric mean of radial and tangential, ratio per ring below")
    say("")
    header = (
        f"{'ring (r / r_max)':<18} {'count':>9} {'median px':>10} {'median op':>10} "
        + " ".join(f"{'>' + str(t) + 'px':>8}" for t in PIXEL_THRESHOLDS)
        + f" {'m_t/m_r':>9}"
    )
    say(header)
    edges = torch.linspace(0.0, 1.0, args.rings + 1)
    for ring in range(args.rings):
        low, high = edges[ring].item(), edges[ring + 1].item()
        chosen = (fraction >= low) & (fraction < high if ring < args.rings - 1 else fraction <= high)
        if not bool(chosen.any()):
            continue
        part = size[chosen]
        shares = " ".join(f"{float((part > t).float().mean()) * 100:7.1f}%" for t in PIXEL_THRESHOLDS)
        say(
            f"{low:.2f}..{high:<12.2f} {int(chosen.sum()):9d} {float(part.median()):10.3f} "
            f"{float(opacity[chosen].median()):10.3f} {shares} {float(aniso[chosen].median()):9.2f}"
        )
    say("")
    say(f"{'all':<18} {size.numel():9d} {float(size.median()):10.3f} {float(opacity.median()):10.3f} "
        + " ".join(f"{float((size > t).float().mean()) * 100:7.1f}%" for t in PIXEL_THRESHOLDS))
    say("")
    say(
        "m_t/m_r is the anisotropy the single number averaged over: 1.0 means the camera magnifies\n"
        "the same way along the radius and across it, and a value far from 1 means a Gaussian in\n"
        "that ring is drawn as an ellipse whose size one number can only approximate."
    )

    with open(out_dir / "gaussian_stats.txt", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
