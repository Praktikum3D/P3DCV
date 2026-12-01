#!/usr/bin/env python
"""Step 0 check for the finer Gaussian head: does the rebuilt model still draw the same picture.

`model.gs_per_pixel_sqrt = u` widens the last linear layer of E-RayZer so every token decodes a
(ph*u) by (pw*u) block of Gaussians instead of a ph by pw one, and `train.adapt_gaussian_head`
carries a trained one Gaussian per pixel checkpoint across by giving every pixel row of the old head
to its u*u children. The claim that initialisation rests on is that the four children, each on its
own sub pixel ray and each `log(u)` smaller, draw what their parent drew. The unit tests pin it on a
randomly initialised tiny model; this script is the same question asked of the real checkpoint on
real frames, which is the number worth having before a long run starts.

It runs the SAME batch through both models and reports

* `psnr_up`, the fine rendering against the coarse one upsampled to the fine resolution, which is
  the comparison in the resolution the run will be trained in,
* `psnr_down`, the fine rendering averaged back down against the coarse one, which asks the fairer
  question of whether the fine model lost anything the coarse one had,
* peak GPU memory and wall time per forward pass for each of the two, because the fine model holds
  u*u times as many Gaussians and renders u*u times as many pixels, and the long run has to fit.

The plan expects 30 dB or more; under 20 dB something is wrong with the rebuild rather than with the
resolution. Both numbers are computed inside the mask of the drawn camera when the loader provides
one, so the empty border of a wide angle frame cannot flatter them.

There is no training loop and no optimizer here, nothing is written except what is printed.

Example:

    python scripts/hires_init_check.py \
        --config config/erayzer_train_tartanair.yaml \
        --checkpoint /mnt/home/alexandercornett/checkpoints/runs/we-combo-aug-line/last.pt \
        --data /mnt/projects/p3dcv/anycam/data/tartanair/HongKong/Data_hard/image_lcam_fish.zip \
        -s model.camera_model eucm -s model.renderer geer
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402  (the repository root has to be on the path first)
import train  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "erayzer_train_tartanair.yaml")
    parser.add_argument("--checkpoint", required=True, help="the one Gaussian per pixel checkpoint to rebuild")
    parser.add_argument("--data", required=True, help="zip archive, directory or manifest the batch is drawn from")
    parser.add_argument("--factor", type=int, default=2, help="model.gs_per_pixel_sqrt of the rebuilt model")
    parser.add_argument("--batches", type=int, default=4, help="how many batches to average over")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "-s",
        dest="overrides",
        nargs=2,
        action="append",
        metavar=("KEY", "VALUE"),
        default=[],
        help="config override, the same spelling train.py takes",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace, factor: int):
    """One config per arm, differing only in model.gs_per_pixel_sqrt and what follows from it."""
    overrides = list(args.overrides) + [
        ("dataset.train_path", str(Path(args.data).expanduser())),
        ("dataset.camera_augmentation", "true"),
        ("training.resume_ckpt", str(Path(args.checkpoint).expanduser())),
        ("training.batch_size_per_gpu", str(args.batch_size)),
        ("training.num_workers", "0"),
        ("model.gs_per_pixel_sqrt", str(factor)),
        # nothing here trains, and the perceptual loss would only pull a VGG onto the GPU
        ("training.perceptual_loss_weight", "0.0"),
    ]
    config = train.load_config(str(args.config), overrides)
    config.inference = False
    return config


def masked_psnr(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]) -> float:
    """PSNR of two [b, v, c, h, w] renderings, over the valid pixels only."""
    error = (pred.float() - target.float()) ** 2
    if mask is not None:
        mask = mask.to(error)
        mse = (error * mask).sum() / (mask.expand_as(error).sum().clamp_min(1.0))
    else:
        mse = error.mean()
    return -10.0 * math.log10(max(mse.item(), 1e-12))


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def run_model(model, batch, device, config) -> Dict[str, object]:
    """One forward pass, with the peak memory and the wall time it took.

    Under the precision of `evaluate.autocast_context`, which is not optional and not a detail: the
    attention of xformers has no float32 kernel on the cluster's cards, so a forward pass outside
    it raises rather than running slowly, and the memory and the time measured here would belong to
    a different arithmetic than the one a real run uses.
    """
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad(), evaluate.autocast_context(config, device):
        result = model(batch)
    torch.cuda.synchronize(device)
    return {
        "result": result,
        "seconds": time.perf_counter() - start,
        "peak_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this check renders, so it needs a GPU")
    device = torch.device("cuda")

    coarse_config = build_config(args, 1)
    fine_config = build_config(args, args.factor)

    # The loader of the FINE arm delivers both resolutions of the same camera, image for the
    # tokenizer and image_hr for the rendering, so one loader feeds both models and the two arms
    # cannot differ in what they were shown.
    torch.manual_seed(args.seed)
    dataset, dataloader = train.build_dataloader(fine_config, rank=0, world_size=1)
    print(f"dataset: {len(dataset)} samples from {args.data}")

    coarse = train.build_model(coarse_config, device, rank=0).eval()
    fine = train.build_model(fine_config, device, rank=0).eval()
    old_rows = coarse.image_token_decoder[1].weight.shape[0]
    new_rows = fine.image_token_decoder[1].weight.shape[0]
    print(
        f"head: {old_rows} rows -> {new_rows} rows "
        f"(u = {fine.gs_per_pixel_sqrt}, {new_rows / max(old_rows, 1):.0f}x), "
        f"scaling_bias {coarse.upsampler.scaling_bias:.3f} -> {fine.upsampler.scaling_bias:.3f}, "
        f"scaling_max {coarse.upsampler.scaling_max:.3f} -> {fine.upsampler.scaling_max:.3f}"
    )

    totals = {"psnr_up": [], "psnr_down": [], "coarse_s": [], "fine_s": [], "coarse_gib": [], "fine_gib": []}
    warmed = False
    for index, batch in enumerate(dataloader):
        if index >= args.batches:
            break
        batch = to_device(batch, device)
        # the coarse model must not see the high resolution views, it has no use for them
        coarse_batch = {k: v for k, v in batch.items() if not k.endswith("_hr")}

        if not warmed:
            # The first call of either model pays for the CUDA context, the kernel loading and the
            # 3DGEER autotuning; timing that would say nothing about the steps of a long run.
            run_model(coarse, coarse_batch, device, coarse_config)
            run_model(fine, batch, device, fine_config)
            warmed = True

        low = run_model(coarse, coarse_batch, device, coarse_config)
        high = run_model(fine, batch, device, fine_config)

        coarse_render = low["result"].render.clamp(0, 1)
        fine_render = high["result"].render.clamp(0, 1)
        b, v, c, h, w = coarse_render.shape
        u = fine.gs_per_pixel_sqrt

        upsampled = F.interpolate(
            coarse_render.reshape(b * v, c, h, w).float(),
            scale_factor=u,
            mode="bilinear",
            align_corners=False,
        ).reshape(b, v, c, h * u, w * u)
        downsampled = F.avg_pool2d(fine_render.reshape(b * v, c, h * u, w * u).float(), u).reshape(
            b, v, c, h, w
        )

        fine_mask = high["result"].get("target_data_mask")
        coarse_mask = low["result"].get("target_data_mask")
        totals["psnr_up"].append(masked_psnr(fine_render, upsampled, fine_mask))
        totals["psnr_down"].append(masked_psnr(downsampled, coarse_render, coarse_mask))
        totals["coarse_s"].append(low["seconds"])
        totals["fine_s"].append(high["seconds"])
        totals["coarse_gib"].append(low["peak_gib"])
        totals["fine_gib"].append(high["peak_gib"])
        print(
            f"  batch {index}: psnr_up {totals['psnr_up'][-1]:6.2f} dB  "
            f"psnr_down {totals['psnr_down'][-1]:6.2f} dB  "
            f"coarse {low['seconds'] * 1e3:6.1f} ms / {low['peak_gib']:.2f} GiB  "
            f"fine {high['seconds'] * 1e3:6.1f} ms / {high['peak_gib']:.2f} GiB"
        )

    if not totals["psnr_up"]:
        raise SystemExit("the dataloader produced no batch")

    def mean(key):
        return sum(totals[key]) / len(totals[key])

    print()
    print(f"batches                          {len(totals['psnr_up'])}")
    print(f"psnr fine vs upsampled coarse    {mean('psnr_up'):.2f} dB")
    print(f"psnr downsampled fine vs coarse  {mean('psnr_down'):.2f} dB")
    print(f"forward, one Gaussian per pixel  {mean('coarse_s') * 1e3:.1f} ms, peak {mean('coarse_gib'):.2f} GiB")
    print(f"forward, u = {fine.gs_per_pixel_sqrt}                  {mean('fine_s') * 1e3:.1f} ms, peak {mean('fine_gib'):.2f} GiB")
    verdict = "ok" if mean("psnr_up") >= 30.0 else ("suspicious" if mean("psnr_up") >= 20.0 else "broken")
    print(f"verdict                          {verdict} (30 dB or more expected, under 20 dB is a wiring error)")


if __name__ == "__main__":
    main()
