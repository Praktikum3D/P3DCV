#!/usr/bin/env python
"""How much of the finer head's gain is sharpness, and how much is just anti aliasing.

`psnr_lowres` draws at the fine resolution and averages down to the token resolution. That averaging
is a real advantage of the method: four samples per output pixel instead of one is anti aliasing,
and an anti aliased edge really is closer to the photograph. But it is NOT the sharpness the finer
head exists for, and a reader comparing psnr_lowres with an old number cannot tell the two apart.

This separates them, by scoring three renderings of the same checkpoint against the same target on
the same pixels:

    A  the coarse model, drawn at the token resolution          the old number
    B  the coarse model's OWN Gaussians, drawn at the fine
       resolution and averaged down                             A plus anti aliasing, nothing else
    C  the fine model, drawn fine and averaged down             the new number

B is the control that makes the split possible. It has the resolution change in it and no tiling at
all, the same scene, the same Gaussians, the same camera; only the sampling differs. So

    B - A   is the anti aliasing, available to any model without a finer head
    C - B   is what the finer head actually bought

If C - B is small and B - A carries the gain, the finer head is showing smoother edges rather than
more detail, and the honest headline is that the method anti aliases. If C - B carries it, the head
is resolving detail the coarse one could not, which is the claim worth making.

SSIM is reported next to psnr for all three, on the same masks, because the two answer different
questions and the finer head was expected to move SSIM more than psnr.

A note on what B is not: it is not a model anyone would train. Its Gaussians are the coarse ones, a
quarter as many and twice the size, so it cannot resolve anything the coarse model could not. That
is exactly why it isolates the sampling.

    python scripts/hires_antialias_split.py \
        --checkpoint /mnt/.../runs/we-combo-aug-line/last.pt \
        --config     /mnt/.../runs/we-combo-aug-line/config.yaml \
        --data /mnt/.../tartanair-holdout/Restaurant/Data_hard/image_lcam_fish.zip \
        --out-dir ~/runs/diag/antialias
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402
import train  # noqa: E402
from erayzer_core.model.utils_gaussian import loss_render_mask  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--scenes", type=int, default=0, help="0 means every scene in the data")
    parser.add_argument("--seed", type=int, default=20261201)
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
    config.data_repeat = 1
    config.evaluation = {"checkpoint_path": str(Path(args.checkpoint).expanduser()), "out_dir": ""}
    return config


def scale_camera(fxfycxcy: torch.Tensor, factor: float) -> torch.Tensor:
    """The same camera written in pixels of a `factor` times finer image."""
    scaled = fxfycxcy.clone()
    scaled[..., :4] *= factor
    return scaled


def score(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]) -> Dict[str, float]:
    """psnr and ssim of one rendering, through the evaluation's own functions and masks."""
    mse = evaluate.score_views(pred, target, mask)
    return {
        "psnr": float((-10.0 * torch.log10(mse.clamp_min(1e-8))).mean().item()),
        "ssim": float(evaluate.score_ssim(pred, target, mask).mean().item()),
    }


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

    rows: Dict[str, List[Dict[str, float]]] = {"A": [], "B": [], "C": []}
    camera_model = str(coarse_config.model.get("camera_model", "pinhole"))

    for index, batch in enumerate(dataloader):
        if args.scenes and index >= args.scenes:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        coarse_batch = {k: v for k, v in batch.items() if not k.endswith("_hr")}

        torch.manual_seed(args.seed + index)
        with torch.no_grad(), evaluate.autocast_context(coarse_config, device):
            coarse = coarse_model(coarse_batch)
        torch.manual_seed(args.seed + index)
        with torch.no_grad(), evaluate.autocast_context(fine_config, device):
            fine = fine_model(batch)

        if not torch.equal(coarse.target_idx, fine.target_idx):
            print(f"scene {index}: the two runs chose different target views, skipped")
            continue

        # The target: the real frame at the token resolution, the one the old numbers were taken
        # on. The coarse run's own target IS that frame, and on the plain path the fine run's
        # target_image_lowres is bit for bit the same tensor, which tests/test_hires_head.py pins.
        target = coarse.target_image.float().clamp(0, 1)
        low = coarse.render.clamp(0, 1).float()
        b, v, c, h, w = low.shape

        # The cameras of the two runs have to be the same camera written at two resolutions, or the
        # three renderings would not be of the same scene.
        coarse_camera = coarse.fxfycxcy_target.float()
        if not torch.allclose(scale_camera(coarse_camera, u), fine.fxfycxcy_target.float(), rtol=1e-4):
            print(f"scene {index}: the two runs predicted different cameras, skipped")
            continue

        mask = None
        if camera_model != "pinhole":
            mask = loss_render_mask(coarse_config, coarse_camera.reshape(b * v, -1), h, w)
            mask = mask.reshape(b, v, 1, h, w).to(low.dtype)

        # B: the coarse model's own Gaussians, drawn at the fine resolution and averaged down.
        # Nothing about the scene changes, only how densely it is sampled.
        with torch.no_grad():
            drawn = coarse_model.renderer(
                coarse.gaussians[0].get_xyz[None],
                coarse.gaussians[0].get_features[None],
                coarse.gaussians[0]._scaling[None],
                coarse.gaussians[0]._rotation[None],
                coarse.gaussians[0]._opacity[None],
                h * u,
                w * u,
                C2W=coarse.c2w_target,
                fxfycxcy=scale_camera(coarse_camera, u),
            ).render.clamp(0, 1).float()
        antialiased = F.avg_pool2d(drawn.reshape(b * v, c, h * u, w * u), u).reshape(b, v, c, h, w)

        high = fine.render.clamp(0, 1).float()
        fine_down = F.avg_pool2d(high.reshape(b * v, c, h * u, w * u), u).reshape(b, v, c, h, w)

        rows["A"].append(score(low, target, mask))
        rows["B"].append(score(antialiased, target, mask))
        rows["C"].append(score(fine_down, target, mask))

    if not rows["A"]:
        raise SystemExit("no scene produced a comparable triple")

    def mean(key: str, metric: str) -> float:
        return sum(row[metric] for row in rows[key]) / len(rows[key])

    lines: List[str] = []

    def say(text: str) -> None:
        print(text)
        lines.append(text)

    say(f"scenes: {len(rows['A'])}, factor u = {u}, camera {camera_model}")
    say("")
    say(f"{'':<46} {'psnr':>9} {'ssim':>9}")
    say(f"{'A  coarse model at the token resolution':<46} {mean('A','psnr'):9.4f} {mean('A','ssim'):9.4f}")
    say(f"{'B  coarse model drawn fine, averaged down':<46} {mean('B','psnr'):9.4f} {mean('B','ssim'):9.4f}")
    say(f"{'C  fine model drawn fine, averaged down':<46} {mean('C','psnr'):9.4f} {mean('C','ssim'):9.4f}")
    say("")
    say(f"{'B - A   anti aliasing, no finer head needed':<46} {mean('B','psnr')-mean('A','psnr'):+9.4f} {mean('B','ssim')-mean('A','ssim'):+9.4f}")
    say(f"{'C - B   what the finer head actually bought':<46} {mean('C','psnr')-mean('B','psnr'):+9.4f} {mean('C','ssim')-mean('B','ssim'):+9.4f}")
    say(f"{'C - A   the headline number':<46} {mean('C','psnr')-mean('A','psnr'):+9.4f} {mean('C','ssim')-mean('A','ssim'):+9.4f}")
    say("")
    total = mean("C", "psnr") - mean("A", "psnr")
    if abs(total) > 1e-6:
        share = 100.0 * (mean("B", "psnr") - mean("A", "psnr")) / total
        say(f"anti aliasing is {share:.0f} percent of the psnr headline, the finer head is the rest")
    say(
        "B is not a model anyone would train: its Gaussians are the coarse ones, a quarter as many\n"
        "and twice the size, so it can resolve nothing the coarse model could not. That is what\n"
        "makes it the control that separates the sampling from the head."
    )

    with open(out_dir / "antialias_split.txt", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
