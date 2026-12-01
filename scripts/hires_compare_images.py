#!/usr/bin/env python
"""Side by side pictures of what the finer Gaussian head changed, with a magnified detail.

A psnr column says whether a reconstruction got closer to the target; it does not say whether it got
SHARPER, and the two are not the same question. A head that predicts four Gaussians per input pixel
can only pay for itself in detail that the coarse head had no Gaussian to put anywhere, and detail
is a thing to look at. This writes one PNG per scene with four images in a row,

    source at the fine resolution | source at the token resolution | old model | new model

and, under each of them, the same crop of it blown up with nearest neighbour so a pixel stays a
pixel. The old model renders at the token resolution and the new one at the fine resolution; both
rows are drawn at the FINE resolution, the coarse ones scaled up with nearest neighbour, so that
every tile covers the same part of the world and the difference the eye sees is the difference in
the pictures and not a difference in how they were laid out.

Both models run on the same scene, the same views and the same frames. The view the panel shows is
a TARGET view, one the model did not see and had to reconstruct, which is the only kind of view
where sharpness means anything. Each model picks its own target views, because the split depends on
the config, so the panel names the frame it drew and the two models are given the same frames to
choose from rather than the same choice.

It takes two checkpoints and two configs, the coarse one and the fine one, so a run whose config
differs from the repository default (and every run does) is described by its own `config.yaml`. The
checkpoints may be mid training, a `last.pt` written at step 1500 as much as a finished one; nothing
here reads the step count or expects the optimizer state, only the model weights.

Example:

    python scripts/hires_compare_images.py \
        --old-checkpoint  /mnt/home/.../runs/we-combo-aug-line/last.pt \
        --old-config      /mnt/home/.../runs/we-combo-aug-line/config.yaml \
        --new-checkpoint  /mnt/home/.../runs/hires-long/last.pt \
        --new-config      /mnt/home/.../runs/hires-long/config.yaml \
        --data /mnt/projects/p3dcv/anycam/data/tartanair/HongKong/Data_hard/image_lcam_fish.zip \
        --out-dir ~/runs/compare/hires-long --scenes 4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402  (the repository root has to be on the path first)
import train  # noqa: E402
from erayzer_core.utils.panel import detail_box, draw_panel, upscale  # noqa: E402

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--old-checkpoint", required=True, help="the one Gaussian per pixel model")
    parser.add_argument("--new-checkpoint", required=True, help="the model with the finer head")
    parser.add_argument("--old-config", required=True, help="config.yaml of the old run")
    parser.add_argument("--new-config", required=True, help="config.yaml of the new run")
    parser.add_argument("--data", required=True, help="zip archive, directory or manifest")
    parser.add_argument("--out-dir", required=True, help="directory the PNGs are written to")
    parser.add_argument("--scenes", type=int, default=4, help="how many panels to write")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--crop", type=int, default=96, help="side of the detail crop, in fine resolution pixels"
    )
    parser.add_argument(
        "--zoom", type=int, default=3, help="how much the detail crop is magnified"
    )
    parser.add_argument(
        "-s",
        dest="overrides",
        nargs=2,
        action="append",
        metavar=("KEY", "VALUE"),
        default=[],
        help="config override applied to BOTH configs, the spelling train.py takes",
    )
    return parser.parse_args()


def build_config(path: str, args: argparse.Namespace, checkpoint: str):
    """One run's config, pointed at the data and the checkpoint this panel is about.

    `training.resume_ckpt` is deliberately cleared: the weights are loaded through
    `evaluate.build_model`, which is the one place that also rebuilds a widened head, and leaving a
    second checkpoint path in the config would make it ambiguous which one was actually used.
    """
    overrides = list(args.overrides) + [
        ("dataset.eval_path", str(Path(args.data).expanduser())),
        ("training.resume_ckpt", "none"),
        ("training.batch_size_per_gpu", "1"),
        ("training.num_workers", "0"),
        ("training.perceptual_loss_weight", "0.0"),
        # The view split is random unless it is told otherwise, and a panel has to show the two
        # models the same frames. Fixing the seed per scene is done at the call site; this keeps
        # the SELECTION of frames out of the loader's own random stream.
        ("training.random_split", "false"),
    ]
    config = train.load_config(str(Path(path).expanduser()), overrides)
    config.inference = False
    config.evaluation = {"checkpoint_path": str(Path(checkpoint).expanduser()), "out_dir": ""}
    return config


def run_one(model, batch, device, config, seed: int):
    """One forward pass with the view split pinned, so both models are asked the same question.

    The precision comes from `evaluate.autocast_context` and from each model's OWN config, so these
    pictures are drawn by the same arithmetic as the numbers in the evaluation, and a run whose
    config differs from the other's is still run under its own.
    """
    torch.manual_seed(int(seed))
    with torch.no_grad(), evaluate.autocast_context(config, device):
        return model(batch)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this script renders, so it needs a GPU")
    device = torch.device("cuda")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    old_config = build_config(args.old_config, args, args.old_checkpoint)
    new_config = build_config(args.new_config, args, args.new_checkpoint)
    old_factor = int(old_config.model.get("gs_per_pixel_sqrt", 1))
    new_factor = int(new_config.model.get("gs_per_pixel_sqrt", 1))
    if new_factor <= old_factor:
        print(
            f"warning: the new model has gs_per_pixel_sqrt {new_factor} and the old one "
            f"{old_factor}, so this panel compares two models at the same resolution"
        )

    # One loader, the FINE config's, so both models see the same frames and the same cameras. The
    # coarse model is handed the batch without the high resolution fields, which it has no use for.
    torch.manual_seed(args.seed)
    dataloader = evaluate.build_dataloader(new_config, rank=0, world_size=1)
    old_model = evaluate.build_model(old_config, device, rank=0).eval()
    new_model = evaluate.build_model(new_config, device, rank=0).eval()

    written = 0
    for scene_number, batch in enumerate(dataloader):
        if written >= args.scenes:
            break
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        coarse_batch = {k: v for k, v in batch.items() if not k.endswith("_hr")}
        seed = args.seed + scene_number

        old_result = run_one(old_model, coarse_batch, device, old_config, seed)
        new_result = run_one(new_model, batch, device, new_config, seed)

        # The view to show, and it has to be a view both models rendered. They pick their own target
        # views from the same seed and the same config family, so in practice the lists agree; where
        # they do not, the first view they share is used and the caption says which frame it is.
        old_views = old_result.target_idx[0].tolist()
        new_views = new_result.target_idx[0].tolist()
        shared = [view for view in new_views if view in old_views]
        if not shared:
            print(f"scene {scene_number}: the two models rendered no view in common, skipped")
            continue
        view = shared[0]
        old_slot, new_slot = old_views.index(view), new_views.index(view)

        fine = new_result.target_image[0, new_slot]                       # [3, size*u, size*u]
        coarse = batch["image"][0, view]                                  # [3, size, size]
        size = int(fine.shape[-1])
        mask = None
        if "target_data_mask" in new_result:
            mask = new_result.target_data_mask[0, new_slot]
        box = detail_box(mask, size, min(args.crop, size))

        old_render = old_result.render[0, old_slot].clamp(0, 1)
        new_render = new_result.render[0, new_slot].clamp(0, 1)
        tiles = [
            (f"source {size}", fine),
            (f"source {coarse.shape[-1]}", upscale(coarse, size)),
            (f"old {old_render.shape[-1]}", upscale(old_render, size)),
            (f"new {new_render.shape[-1]}", upscale(new_render, size)),
        ]
        scene_id = int(batch["index"][0, 0, 1].item())
        frame_id = int(batch["index"][0, view, 0].item())
        caption = [
            f"scene {scene_id:06d}, frame {frame_id:06d}, target view {view} of {new_views}   "
            f"old: {Path(args.old_checkpoint).parent.name} u={old_factor}   "
            f"new: {Path(args.new_checkpoint).parent.name} u={new_factor}",
            "every tile is drawn at the fine resolution, the coarser ones upscaled with nearest "
            "neighbour, so all four cover the same pixels and only sharpness differs",
        ]
        panel = draw_panel(tiles, size, min(args.crop, size), args.zoom, box, caption)
        path = out_dir / f"compare_{written:02d}_scene{scene_id:06d}_frame{frame_id:06d}.png"
        panel.save(path)
        print(f"wrote {path}")
        written += 1

    if written == 0:
        raise SystemExit("no panel was written; the dataloader produced nothing usable")
    print(f"{written} panels in {out_dir}")


if __name__ == "__main__":
    main()
