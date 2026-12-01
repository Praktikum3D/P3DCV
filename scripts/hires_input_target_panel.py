#!/usr/bin/env python
"""What the model does to a view it was SHOWN, next to a view it had to predict.

The input views are the ones the Gaussians are pixel aligned to, so rendering them asks whether the
model can reproduce what it saw. The target views ask whether it can produce what it did not. The
gap between those two numbers is the diagnosis of Teil 0, and this is the picture of it: the same
scene, the same model, an input view beside a target view, each with the same detail magnified.

Four tiles in a row:

    source 512 | source 256 | rendering of an INPUT view | rendering of a TARGET view

The two sources are the ceiling, at both resolutions, so the eye has the limit to judge against: if
the input rendering is already far below the 256 source, the blur is in the representation and the
target view cannot be the explanation. Every tile is drawn at the fine resolution, the coarser ones
upscaled with nearest neighbour so a pixel stays a pixel, and all four therefore cover the same
pixels with only sharpness differing between them.

WHAT THIS IS NOT. The input and target tiles are different VIEWS of one scene, not two renderings
of one view, which is the only way the comparison can be made at all: a target view that the model
was shown would not be a target view. So they differ in viewpoint as well as in difficulty, and the
caption names the frame of each. Read the pair for how much detail survives, not for a pixel by
pixel difference, and read the psnr in metrics.txt for the number.

The model needs model.render_input_views on, which is what produces the input rendering; the script
sets it.

    python scripts/hires_input_target_panel.py \
        --checkpoint /mnt/.../runs/hires-long/last.pt \
        --config     /mnt/.../runs/hires-long/config.yaml \
        --data /mnt/.../image_lcam_fish.zip --out-dir ~/renders/schaerfe
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402
import train  # noqa: E402
from erayzer_core.utils.panel import detail_box, draw_panel, upscale  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scenes", type=int, default=4)
    parser.add_argument("--crop", type=int, default=96, help="detail crop, in fine resolution pixels")
    parser.add_argument("--zoom", type=int, default=3)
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
        # the rendering of the input views is the whole point of this panel
        ("model.render_input_views", "true"),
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


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this renders, so it needs a GPU")
    device = torch.device("cuda")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args)
    factor = int(config.model.get("gs_per_pixel_sqrt", 1))

    evaluate.seed_everything(args.seed)
    dataloader = evaluate.build_dataloader(config, rank=0, world_size=1)
    model = evaluate.build_model(config, device, rank=0).eval()

    written = 0
    for scene_number, batch in enumerate(dataloader):
        if written >= args.scenes:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        torch.manual_seed(args.seed + scene_number)
        with torch.no_grad(), evaluate.autocast_context(config, device):
            result = model(batch)
        if result.get("render_input") is None:
            raise SystemExit("the model drew no input views; model.render_input_views did not take")

        input_render = result.render_input[0, 0].clamp(0, 1)
        target_render = result.render[0, 0].clamp(0, 1)
        fine_source = result.target_image[0, 0].float()
        size = int(fine_source.shape[-1])
        coarse_source = (
            result.target_image_lowres[0, 0].float()
            if result.get("target_image_lowres") is not None
            else fine_source
        )

        mask = None
        if result.get("target_data_mask") is not None:
            mask = result.target_data_mask[0, 0]
        box = detail_box(mask, size, min(args.crop, size))

        tiles = [
            (f"source {size}", fine_source),
            (f"source {coarse_source.shape[-1]}", upscale(coarse_source, size)),
            (f"input view {input_render.shape[-1]}", upscale(input_render, size)),
            (f"target view {target_render.shape[-1]}", upscale(target_render, size)),
        ]
        scene_id = int(batch["index"][0, 0, 1].item())
        input_view = int(result.input_idx[0, 0].item())
        target_view = int(result.target_idx[0, 0].item())
        caption = [
            f"scene {scene_id:06d}   input view {input_view} (frame "
            f"{int(batch['index'][0, min(input_view, batch['index'].shape[1] - 1), 0].item()):06d}), "
            f"target view {target_view} (frame "
            f"{int(batch['index'][0, min(target_view, batch['index'].shape[1] - 1), 0].item()):06d})"
            f"   u={factor}",
            "the two sources are the ceiling; the input view is one the Gaussians were built on and "
            "the target view is one they were not, so the pair shows how much detail survives the "
            "change of viewpoint, not a pixel by pixel difference",
        ]
        panel = draw_panel(tiles, size, min(args.crop, size), args.zoom, box, caption)
        path = out_dir / f"input_target_{written:02d}_scene{scene_id:06d}.png"
        panel.save(path)
        print(f"wrote {path}")
        written += 1

    if written == 0:
        raise SystemExit("no panel was written; the dataloader produced nothing usable")
    print(f"{written} panels in {out_dir}")


if __name__ == "__main__":
    main()
