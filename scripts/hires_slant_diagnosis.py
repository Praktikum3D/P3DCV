#!/usr/bin/env python
"""Does the step 0 cost of tiling come from slanted surfaces? A test that can say no.

Widening a trained one Gaussian per pixel head onto four Gaussians per pixel costs 0.574 dB before
a single training step. `scripts/tile_shift_sweep.py` and a sweep on the real checkpoint between
them ruled out the two constants: minus log(u) on the size is a sharp interior optimum and the
opacity shift does nothing. So the cost is in the shape of the rebuild, and this script tests the
one concrete suspicion there is about that shape.

THE SUSPICION

`ERayZer.forward` gives every child the RANGE its parent predicted and puts it on its own sub pixel
ray. Four children of one pixel therefore lie on a sphere of radius d around the camera, not on the
local tangent plane of the surface. Where the surface faces the camera the two agree. Where it is
slanted they do not, and the child lands in front of or behind the surface by roughly

    delta_z  ~  (lateral offset) * tan(theta)

with theta the angle between the surface and the image plane. Written dimensionlessly, the offset
of a child is one sub pixel, so the error in units of a pixel footprint is just the slope of the
depth map in pixels, |grad d| * f / d, and that is what this script calls SLANT.

If the suspicion holds, the error of the rebuild rises with slant. If the error is flat across
slant, the suspicion is wrong and the cause is somewhere else, which is worth exactly as much to
know. The script is built so that the second answer is as visible as the first.

HOW THE TWO MAPS ARE MADE COMPARABLE

The error lives in a TARGET view: that is where the rebuild is scored and where parallax exposes a
depth error at all. Seen from the INPUT camera a child sits exactly on its own sub pixel whatever
its range is, so the whole effect is invisible there, and an error map taken in an input view would
be a map of nothing.

The slant, though, is a property of the input views: it comes from the depth map the model predicts
per input pixel. So the slant is attached to the Gaussians as a colour and RENDERED from the target
camera, through the same rasteriser, with the same occlusion and the same alpha weights as the
picture itself. The spherical harmonics are linear in that colour, so two calibration renders, one
with the value 0 everywhere and one with the value 1, invert the mapping exactly per pixel:

    slant_seen = (render(slant) - render(0)) / (render(1) - render(0))

which needs no knowledge of the SH constant and no assumption about coverage.

CONFOUNDERS, AND WHAT IS DONE ABOUT THEM

* A depth DISCONTINUITY also has a huge depth gradient and is not slant. Those pixels are found
  separately, reported as their own row, and kept out of the slant bins.
* The rebuild also changes the render resolution. A CONTROL repeats the whole measurement with the
  parent's own Gaussians drawn at the fine resolution and averaged down, which has the resolution
  change in it and no tiling. If the control rises with slant the same way, the slant dependence is
  not about tiling.

Output in `--out-dir`: `slant_diagnosis.txt` with the bins and the correlations, and
`slant_diagnosis.png` with the error map next to the slant map.

    python scripts/hires_slant_diagnosis.py \
        --checkpoint /mnt/.../runs/we-combo-aug-line/last.pt \
        --config     /mnt/.../runs/we-combo-aug-line/config.yaml \
        --data /mnt/projects/p3dcv/anycam/data/tartanair/HongKong/Data_hard/image_lcam_fish.zip \
        --out-dir ~/runs/diag/slant
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402
import train  # noqa: E402
from erayzer_core.model.erayzer import DEFAULT_TANGENT_MAX_STEP  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="the one Gaussian per pixel checkpoint")
    parser.add_argument("--config", required=True, help="config.yaml of the run it comes from")
    parser.add_argument("--data", required=True, help="zip archive, directory or manifest")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--factor", type=int, default=2, help="u, the head being tested")
    parser.add_argument("--scenes", type=int, default=4, help="how many batches to accumulate over")
    parser.add_argument("--bins", type=int, default=6, help="slant bins, by quantile")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--edge-threshold",
        type=float,
        # The same constant the correction uses to decide where it must not act, imported rather
        # than repeated, so "the same criterion" stays true when one of them is tuned.
        default=DEFAULT_TANGENT_MAX_STEP,
        help="relative depth jump above which a pixel counts as a discontinuity, not slant",
    )
    parser.add_argument("-s", dest="overrides", nargs=2, action="append", metavar=("KEY", "VALUE"), default=[])
    return parser.parse_args()


def build_config(args: argparse.Namespace, factor: int):
    overrides = list(args.overrides) + [
        ("dataset.eval_path", str(Path(args.data).expanduser())),
        ("training.resume_ckpt", "none"),
        ("training.batch_size_per_gpu", "1"),
        ("training.num_workers", "0"),
        ("training.perceptual_loss_weight", "0.0"),
        ("training.random_split", "false"),
        ("model.gs_per_pixel_sqrt", str(factor)),
    ]
    config = train.load_config(str(Path(args.config).expanduser()), overrides)
    config.inference = False
    # The Gaussian objects are what the slant render is built from, and this is the flag that keeps
    # them, see ERayZer.forward. It no longer pulls in the fly through video.
    config.evaluation = {"checkpoint_path": str(Path(args.checkpoint).expanduser()), "out_dir": ""}
    return config


def render_with_colour(model, result, value: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Render the scene of `result` from its target cameras with `value` as the only colour.

    `value` is [n] in the Gaussian order. It goes into the DC term of the spherical harmonics,
    which is linear in the rendered image, so the caller can calibrate the unknown constant away.
    The raw `_scaling`, `_rotation` and `_opacity` of the GaussianModel are handed back to the
    renderer rather than the activated ones put through their inverse, so the geometry is the same
    down to the bit as in the render this is being compared with.
    """
    gaussians = result.gaussians[0]
    features = torch.zeros_like(gaussians.get_features)
    features[:, 0, :] = value[:, None]
    rendered = model.renderer(
        gaussians.get_xyz[None],
        features[None],
        gaussians._scaling[None],
        gaussians._rotation[None],
        gaussians._opacity[None],
        height,
        width,
        C2W=result.c2w_target,
        fxfycxcy=result.fxfycxcy_target,
    ).render
    return rendered.mean(dim=2)                   # [b, v, h, w], the three channels are equal


def to_gaussian_order(image_map: torch.Tensor, ph: int, pw: int) -> torch.Tensor:
    """[b, v, h, w] in image layout to [b*v*h*w] in the Gaussian order of ERayZer.forward.

    The Gaussians are laid out 'b (v hh ww ph pw) c', patch by patch and then pixel within the
    patch, NOT row by row across the image. A plain flatten would pair every slant value with the
    wrong Gaussian and produce a correlation that means nothing, which is the one way this
    diagnosis could look like an answer while being noise.
    """
    b, v, h, w = image_map.shape
    hh, ww = h // ph, w // pw
    blocks = image_map.reshape(b, v, hh, ph, ww, pw)
    return blocks.permute(0, 1, 2, 4, 3, 5).reshape(-1)


def slant_per_pixel(result, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slant and relative depth step of every input pixel, both [b, v_in, h, w] in image layout.

    The depth is the range along the input ray, which is exactly what the model predicts and what
    the children inherit. The slant is |grad d| * f / d, the slope of the depth map measured in
    pixel footprints, which is the dimensionless form of tan(theta) for this camera.
    """
    xyz = result.pixelalign_xyz                                   # [b, v_in, 3, h, w]
    ray_o = result.ray_o                                          # [b, v_in, 3, h, w]
    depth = (xyz - ray_o).norm(dim=2)                             # [b, v_in, h, w]

    # central differences, replicate padded so the border keeps a value
    padded = F.pad(depth, (1, 1, 1, 1), mode="replicate")
    d_dx = 0.5 * (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2])
    d_dy = 0.5 * (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1])
    gradient = torch.sqrt(d_dx**2 + d_dy**2)

    focal = result.fxfycxcy_input[..., 0] * width                 # [b, v_in], normalised intrinsics
    slant = gradient * focal[..., None, None] / depth.clamp_min(1e-6)

    # A discontinuity is a jump, not a slope: a relative depth step far beyond what a surface does.
    relative_step = gradient / depth.clamp_min(1e-6)
    return slant, relative_step


def to_grey(array: np.ndarray, high: Optional[float] = None) -> np.ndarray:
    high = float(np.percentile(array, 99)) if high is None else high
    scaled = np.clip(array / max(high, 1e-9), 0.0, 1.0)
    return (scaled * 255.0).round().astype(np.uint8)


def save_panel(error: np.ndarray, slant: np.ndarray, control: np.ndarray, path: Path) -> None:
    """Error map, slant map and the control's error map side by side, labelled.

    The two error maps share one grey scale, so they can be compared to each other by eye; the
    slant has its own, because it is a different quantity and only its PATTERN is being compared.
    The caption says so, because three unlabelled grey squares are not a diagnosis.
    """
    error_high = float(np.percentile(error, 99))
    tiles = [
        (f"rebuild error, white = {error_high:.4f}", to_grey(error, high=error_high)),
        (f"slant, white = {float(np.percentile(slant, 99)):.2f}", to_grey(slant)),
        ("control error, same scale as the first", to_grey(control, high=error_high)),
    ]
    height, width = error.shape
    label, gap = 16, 6
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    text_width = max(
        int(probe.textlength(caption)) if hasattr(probe, "textlength")
        else int(probe.textbbox((0, 0), caption)[2])
        for caption, _ in tiles
    )
    # The column is as wide as the wider of the picture and its caption, so a caption is never
    # clipped: a label that reads "control er" says nothing.
    column = max(width, text_width + 4)
    panel = Image.new("L", (len(tiles) * (column + gap), height + label), 255)
    draw = ImageDraw.Draw(panel)
    for index, (caption, tile) in enumerate(tiles):
        x = index * (column + gap)
        panel.paste(Image.fromarray(tile), (x + (column - width) // 2, label))
        draw.text((x + 2, 3), caption, fill=0)
    panel.save(path)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this renders, so it needs a GPU")
    device = torch.device("cuda")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    u = args.factor

    coarse_config = build_config(args, 1)
    fine_config = build_config(args, u)

    torch.manual_seed(args.seed)
    dataloader = evaluate.build_dataloader(fine_config, rank=0, world_size=1)
    coarse_model = evaluate.build_model(coarse_config, device, rank=0).eval()
    fine_model = evaluate.build_model(fine_config, device, rank=0).eval()

    errors, controls, slants, steps = [], [], [], []
    panel_saved = False

    for index, batch in enumerate(dataloader):
        if index >= args.scenes:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        coarse_batch = {k: v for k, v in batch.items() if not k.endswith("_hr")}
        # result.gaussians[0] is the first batch element, so a larger batch would silently diagnose
        # one sample's Gaussians against another's pixels.
        assert batch["image"].shape[0] == 1, "this diagnosis runs one sample at a time"

        # The same precision the evaluation runs its forward pass in, out of the same function, so
        # these numbers and the numbers of a metric run are the same arithmetic. It is also not
        # optional: the attention of xformers has no float32 kernel on the cluster's cards, so a
        # forward pass outside this context raises rather than running slowly.
        torch.manual_seed(args.seed + index)
        with torch.no_grad(), evaluate.autocast_context(coarse_config, device):
            coarse = coarse_model(coarse_batch)
        torch.manual_seed(args.seed + index)
        with torch.no_grad(), evaluate.autocast_context(fine_config, device):
            fine = fine_model(batch)

        if not torch.equal(coarse.target_idx, fine.target_idx):
            print(f"scene {index}: the two models chose different target views, skipped")
            continue

        low = coarse.render.clamp(0, 1).float()                   # [b, v, 3, h, w]
        b, v, c, h, w = low.shape
        high = fine.render.clamp(0, 1).float()
        down = F.avg_pool2d(high.reshape(b * v, c, h * u, w * u), u).reshape(b, v, c, h, w)
        error = (down - low).abs().mean(dim=2)                    # [b, v, h, w]

        # The control: the PARENT Gaussians drawn at the fine resolution and averaged back down.
        # It carries the resolution change and no tiling, so a slant dependence that shows up here
        # too is not about tiling.
        with torch.no_grad():
            control_fine = coarse_model.renderer(
                coarse.gaussians[0].get_xyz[None],
                coarse.gaussians[0].get_features[None],
                coarse.gaussians[0]._scaling[None],
                coarse.gaussians[0]._rotation[None],
                coarse.gaussians[0]._opacity[None],
                h * u,
                w * u,
                C2W=coarse.c2w_target,
                fxfycxcy=coarse.fxfycxcy_target * torch.tensor(
                    [u, u, u, u] + [1] * (coarse.fxfycxcy_target.shape[-1] - 4), device=device
                ),
            ).render.clamp(0, 1).float()
        control_down = F.avg_pool2d(control_fine.reshape(b * v, c, h * u, w * u), u).reshape(b, v, c, h, w)
        control_error = (control_down - low).abs().mean(dim=2)

        # The slant of every Gaussian, carried into the target view by the rasteriser itself.
        slant_map, step_map = slant_per_pixel(coarse, w)
        patch = coarse_model.ph
        flat_slant = to_gaussian_order(slant_map, patch, patch)
        flat_step = to_gaussian_order(step_map, patch, patch)
        assert flat_slant.numel() == coarse.gaussians[0].get_xyz.shape[0], "one value per Gaussian"
        with torch.no_grad():
            zero = render_with_colour(coarse_model, coarse, torch.zeros_like(flat_slant), h, w)
            one = render_with_colour(coarse_model, coarse, torch.ones_like(flat_slant), h, w)
            seen_slant = render_with_colour(coarse_model, coarse, flat_slant, h, w)
            seen_step = render_with_colour(coarse_model, coarse, flat_step, h, w)
        span = one - zero
        covered = span.abs() > 1e-3                               # where anything was drawn at all
        slant_view = torch.where(covered, (seen_slant - zero) / span.where(covered, torch.ones_like(span)), torch.zeros_like(span))
        step_view = torch.where(covered, (seen_step - zero) / span.where(covered, torch.ones_like(span)), torch.zeros_like(span))

        errors.append(error[covered])
        controls.append(control_error[covered])
        slants.append(slant_view[covered])
        steps.append(step_view[covered])

        if not panel_saved:
            save_panel(
                error[0, 0].cpu().numpy(),
                slant_view[0, 0].cpu().numpy(),
                control_error[0, 0].cpu().numpy(),
                out_dir / "slant_diagnosis.png",
            )
            panel_saved = True

    if not errors:
        raise SystemExit("no scene produced a comparable pair")

    error = torch.cat(errors)
    control = torch.cat(controls)
    slant = torch.cat(slants)
    step = torch.cat(steps)

    is_edge = step > args.edge_threshold
    lines = []

    def say(text: str) -> None:
        print(text)
        lines.append(text)

    say(f"pixels: {error.numel()}, of which {int(is_edge.sum())} are depth discontinuities")
    say(f"mean absolute error of the rebuild : {error.mean().item():.6f}")
    say(f"mean absolute error of the control : {control.mean().item():.6f}")
    say("")
    say("the discontinuities, kept out of the bins below:")
    if bool(is_edge.any()):
        say(f"  rebuild {error[is_edge].mean().item():.6f}   control {control[is_edge].mean().item():.6f}")
    else:
        say("  none found")
    say("")

    keep = ~is_edge
    error, control, slant = error[keep], control[keep], slant[keep]
    quantiles = torch.linspace(0, 1, args.bins + 1, device=slant.device)
    edges = torch.quantile(slant.float(), quantiles)
    say(f"{'slant bin':>22} {'pixels':>10} {'rebuild':>12} {'control':>12} {'rebuild/control':>16}")
    for i in range(args.bins):
        low_edge, high_edge = edges[i].item(), edges[i + 1].item()
        chosen = (slant >= low_edge) & (slant <= high_edge if i == args.bins - 1 else slant < high_edge)
        if not bool(chosen.any()):
            continue
        rebuild_mean = error[chosen].mean().item()
        control_mean = control[chosen].mean().item()
        say(
            f"{low_edge:10.4f}..{high_edge:<10.4f} {int(chosen.sum()):10d} "
            f"{rebuild_mean:12.6f} {control_mean:12.6f} {rebuild_mean / max(control_mean, 1e-9):16.2f}"
        )

    def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
        a, b = a.float(), b.float()
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).mean() / (a.std(unbiased=False) * b.std(unbiased=False) + 1e-12))

    def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
        return pearson(a.argsort().argsort().float(), b.argsort().argsort().float())

    say("")
    say(f"pearson  error against slant: rebuild {pearson(error, slant):+.4f}   control {pearson(control, slant):+.4f}")
    say(f"spearman error against slant: rebuild {spearman(error, slant):+.4f}   control {spearman(control, slant):+.4f}")
    say("")
    say(
        "reading: the suspicion holds only if the rebuild column climbs across the bins AND climbs\n"
        "faster than the control, which carries the resolution change without any tiling. A flat\n"
        "rebuild column says slant is not the cause and the search goes elsewhere."
    )

    with open(out_dir / "slant_diagnosis.txt", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
