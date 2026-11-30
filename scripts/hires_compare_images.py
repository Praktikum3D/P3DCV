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

LABEL_HEIGHT = 18
"""Pixels of caption strip above each tile. PIL's default bitmap font is about 11 px tall."""

GAP = 8
"""Pixels between tiles, in the background colour, so two dark images do not run into each other."""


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


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """[3, h, w] float in [0, 1] to an h by w by 3 uint8 array."""
    array = image.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (array * 255.0).round().astype(np.uint8)


def upscale(image: torch.Tensor, size: int) -> torch.Tensor:
    """[3, h, w] to [3, size, size] with nearest neighbour, so a pixel stays a visible pixel.

    Nearest and not bilinear on purpose: this panel is about sharpness, and a smooth upscaler would
    give the coarse tiles an edge quality they do not have.
    """
    if image.shape[-1] == size:
        return image
    return F.interpolate(image[None].float(), size=(size, size), mode="nearest")[0]


def detail_box(mask: Optional[torch.Tensor], size: int, crop: int) -> Tuple[int, int]:
    """Top left corner of the crop to magnify, in pixels of the fine resolution.

    The centre of the image, moved just far enough to sit inside the valid region when there is
    one. A fixed box rather than the most textured one: the same part of the world in every panel of
    a run is what lets two panels be compared, and "where the detail is" is exactly the judgement
    this picture exists to let a person make themselves.
    """
    top = left = max(0, (size - crop) // 2)
    if mask is None:
        return top, left
    valid = mask[0] > 0.5 if mask.dim() == 3 else mask > 0.5
    if not bool(valid.any()):
        return top, left
    rows = torch.nonzero(valid.any(dim=1)).flatten()
    cols = torch.nonzero(valid.any(dim=0)).flatten()
    top = int(min(max(top, rows[0].item()), max(0, rows[-1].item() - crop + 1)))
    left = int(min(max(left, cols[0].item()), max(0, cols[-1].item() - crop + 1)))
    return top, left


def text_width(draw: ImageDraw.ImageDraw, text: str) -> int:
    """Width of a string in the default bitmap font, across Pillow versions."""
    if hasattr(draw, "textlength"):
        return int(draw.textlength(text))
    return int(draw.textbbox((0, 0), text)[2])


def draw_panel(
    tiles: List[Tuple[str, torch.Tensor]],
    size: int,
    crop: int,
    zoom: int,
    box: Tuple[int, int],
    caption: List[str],
) -> Image.Image:
    """The finished picture: a row of full views, a row of magnified details, the caption lines.

    Every tile arrives at the fine resolution already, so the layout is the same whatever each one
    was rendered at, and the red rectangle marks the same part of the world in all of them. The
    panel is widened if the caption needs it, because a caption that runs off the edge is the one
    part of this picture nobody can reconstruct from the picture itself.
    """
    top, left = box
    detail = crop * zoom
    column = max(size, detail)
    tiles_width = len(tiles) * column + (len(tiles) + 1) * GAP
    caption_height = LABEL_HEIGHT * len(caption)
    height = GAP + LABEL_HEIGHT + size + GAP + LABEL_HEIGHT + detail + GAP + caption_height

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    width = max(tiles_width, max(text_width(probe, line) for line in caption) + 2 * GAP)

    panel = Image.new("RGB", (width, height), (24, 24, 28))
    draw = ImageDraw.Draw(panel)
    for index, (label, image) in enumerate(tiles):
        x = GAP + index * (column + GAP) + max(0, (column - size) // 2)
        y = GAP + LABEL_HEIGHT
        panel.paste(Image.fromarray(to_uint8(image)), (x, y))
        draw.text((x, y - LABEL_HEIGHT + 4), label, fill=(235, 235, 235))
        draw.rectangle([x + left, y + top, x + left + crop, y + top + crop], outline=(230, 60, 60))

        piece = image[:, top : top + crop, left : left + crop]
        piece = F.interpolate(piece[None].float(), scale_factor=zoom, mode="nearest")[0]
        dx = GAP + index * (column + GAP) + max(0, (column - detail) // 2)
        dy = GAP + LABEL_HEIGHT + size + GAP + LABEL_HEIGHT
        panel.paste(Image.fromarray(to_uint8(piece)), (dx, dy))
        draw.text((dx, dy - LABEL_HEIGHT + 4), f"detail x{zoom}", fill=(235, 235, 235))

    for line_number, line in enumerate(caption):
        draw.text(
            (GAP, height - caption_height + line_number * LABEL_HEIGHT + 4),
            line,
            fill=(190, 190, 190),
        )
    return panel


def run_one(model, batch, device, amp_dtype, amp_enabled, seed: int):
    """One forward pass with the view split pinned, so both models are asked the same question."""
    from contextlib import nullcontext

    torch.manual_seed(int(seed))
    ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.no_grad(), ctx:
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

    amp_dtype = (
        torch.bfloat16
        if str(new_config.training.get("amp_dtype", "bf16")).lower() == "bf16"
        else torch.float16
    )
    amp_enabled = bool(new_config.training.get("use_amp", True))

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

        old_result = run_one(old_model, coarse_batch, device, amp_dtype, amp_enabled, seed)
        new_result = run_one(new_model, batch, device, amp_dtype, amp_enabled, seed)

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
