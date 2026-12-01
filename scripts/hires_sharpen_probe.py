#!/usr/bin/env python
"""Does the loss itself reward softness? Sharpen a finished rendering and see what the metric says.

Under uncertainty the conditional MEAN minimises squared error, and the mean over the sharp images
that could have been there is blurry. If that is what is happening, then no amount of capacity can
produce a sharp reconstruction while the objective is L2, and the complaint that the output looks
washed out would be a property of the loss and not of the model.

That is testable without training anything. Take the renderings a trained model already produces,
sharpen them, and score them against the same targets on the same pixels:

    the sign of the change is the answer.

    psnr FALLS while the picture is visibly sharper  ->  the metric punishes what we want, and the
                                                         objective is the thing to change
    psnr RISES                                       ->  the softness was the model's mistake, not
                                                         the objective's, and capacity can fix it

SSIM is reported beside it because the two may disagree here, and a disagreement is itself the
finding: SSIM weighs local structure, psnr weighs the mean error, and a sharpened image is exactly
where those two come apart.

TWO THINGS THAT WOULD MAKE THE NUMBER WORTHLESS, AND WHAT IS DONE ABOUT THEM

Unsharp masking subtracts a blurred copy, and a blur reaches across the edge of the image circle of
a wide angle camera. Left alone it would pull background into the rim, ring it, and the score would
be measuring that halo rather than any sharpening.

1.  THE BLUR IS MASKED. It is a normalised convolution, blur(image * mask) / blur(mask), so no
    pixel outside the valid region contributes anything. The sharpening therefore invents nothing
    at the border: where there is no neighbour there is no contribution, rather than a zero.
2.  THE SCORE IS ERODED. Every pixel whose blur window touched the edge of the valid region is
    dropped from the scoring mask, for the sharpened AND the unsharpened image alike, so both are
    measured on exactly the same pixel set and no number can hang on a seam. How much of the mask
    that costs is reported, because an erosion that ate most of the image would be its own problem.

`--panel` writes the picture, which is the other half of the question: the strength with the best
number and the strength that looks best need not be the same one, and if they are not, that is the
answer rather than a complication.

    python scripts/hires_sharpen_probe.py \
        --checkpoint /mnt/.../runs/we-combo-aug-line/last.pt \
        --config     /mnt/.../runs/we-combo-aug-line/config.yaml \
        --data /mnt/.../image_lcam_fish.zip --out-dir ~/runs/diag/sharpen
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import evaluate  # noqa: E402
import train  # noqa: E402
from erayzer_core.losses import PerceptualLoss  # noqa: E402
from erayzer_core.model.utils_gaussian import loss_render_mask  # noqa: E402
from erayzer_core.utils.image_metrics import gaussian_window  # noqa: E402
from erayzer_core.utils.panel import detail_box, draw_panel  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument(
        "--amounts", default="0.25,0.5,1.0,2.0", help="unsharp strengths, comma separated"
    )
    parser.add_argument("--sigma", type=float, default=1.0, help="blur radius of the unsharp mask")
    parser.add_argument("--panel", action="store_true", help="also write the picture")
    parser.add_argument(
        "--no-perceptual",
        action="store_true",
        help="skip the VGG term; without it the probe says nothing about 80 percent of the loss",
    )
    parser.add_argument("--crop", type=int, default=96)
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
        # the perceptual weight is NOT overridden here: this probe reports the objective the
        # run was actually trained on, and zeroing the term that carries most of it would
        # leave a loss column that is only its own minority.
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


def masked_blur(image: torch.Tensor, mask: torch.Tensor, sigma: float) -> Tuple[torch.Tensor, int]:
    """Gaussian blur that reads no pixel outside `mask`, [n, c, h, w], plus the window size.

    A normalised convolution: the image is blurred with the mask applied, the mask is blurred by
    itself, and the two are divided. Where part of the window falls outside the valid region the
    remaining weights carry the whole result, so the border is not pulled towards whatever the
    renderer left there.
    """
    window_size = max(3, int(2 * round(3 * sigma) + 1))
    window = gaussian_window(window_size, sigma, image.device, image.dtype)
    pad = window_size // 2
    channels = image.shape[1]

    def convolve(values: torch.Tensor) -> torch.Tensor:
        kernel = window.expand(values.shape[1], 1, window_size, window_size).contiguous()
        padded = F.pad(values, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(padded, kernel, groups=values.shape[1])

    weight = convolve(mask).clamp_min(1e-6)
    blurred = convolve(image * mask) / weight
    return blurred, window_size


def erode(mask: torch.Tensor, window_size: int) -> torch.Tensor:
    """Drop every pixel whose window of this size touched the outside of `mask`.

    Min pooling, written as max pooling of the complement. This is what keeps the score off the
    seam: a pixel that was sharpened using a partly missing neighbourhood is not scored at all,
    for the sharpened and the unsharpened image alike.
    """
    pad = window_size // 2
    grown = F.max_pool2d(1.0 - mask, window_size, stride=1, padding=pad)
    return (1.0 - grown).clamp(0.0, 1.0)


def unsharp(image: torch.Tensor, mask: torch.Tensor, sigma: float, amount: float):
    """image + amount * (image - blurred), clamped, with the blur kept inside the mask."""
    blurred, window_size = masked_blur(image, mask, sigma)
    sharpened = (image + amount * (image - blurred)).clamp(0.0, 1.0)
    return sharpened, window_size


def score(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor],
    perceptual=None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """psnr, ssim, the VGG term and the training objective itself, on one pixel set.

    The VGG term is the training's own `PerceptualLoss`, applied the way `train.compute_loss`
    applies it: the mask is not passed to it, because a feature space loss has no per pixel mask.
    Instead the target is composited into the masked out region, `pred * mask + target * (1 - mask)`,
    so those pixels differ by nothing and contribute nothing, which is exactly what training does.
    Mirroring that expression is the point: a differently masked VGG number would not be the number
    the run was optimising.
    """
    mse_per_view = evaluate.score_views(pred, target, mask)
    out = {
        "psnr": float((-10.0 * torch.log10(mse_per_view.clamp_min(1e-8))).mean().item()),
        "ssim": float(evaluate.score_ssim(pred, target, mask).mean().item()),
    }
    if perceptual is None:
        return out

    b, v, c, h, w = pred.shape
    inside = 1.0
    composited = pred
    if mask is not None:
        composited = pred * mask + target * (1 - mask)
        inside = max(float(mask.mean()), 1e-3)
    mse = float(F.mse_loss(composited, target)) / inside
    vgg = float(
        perceptual(composited.reshape(b * v, c, h, w), target.reshape(b * v, c, h, w))
    )
    out["vgg"] = vgg
    out["mse"] = mse
    weights = weights or {}
    out["loss"] = weights.get("l2", 1.0) * mse + weights.get("perceptual", 0.0) * vgg
    out["l2_part"] = weights.get("l2", 1.0) * mse
    out["vgg_part"] = weights.get("perceptual", 0.0) * vgg
    return out


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this renders, so it needs a GPU")
    device = torch.device("cuda")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    amounts = [float(a) for a in args.amounts.split(",") if a.strip()]

    config = build_config(args)
    camera_model = str(config.model.get("camera_model", "pinhole"))

    evaluate.seed_everything(args.seed)
    dataloader = evaluate.build_dataloader(config, rank=0, world_size=1)
    model = evaluate.build_model(config, device, rank=0).eval()

    # The VGG term carries most of this objective, so leaving it out would answer a question
    # nobody asked. It needs its weight file, and a missing file is a loud failure rather than a
    # quietly dropped column: a table with two of the three measures looks complete.
    perceptual = None
    weights = {
        "l2": float(config.training.get("l2_loss_weight", 1.0)),
        "perceptual": float(config.training.get("perceptual_loss_weight", 0.0)),
    }
    if not args.no_perceptual:
        try:
            perceptual = PerceptualLoss(
                weight_path=config.training.get("perceptual_loss_weight_path")
            ).to(device).eval()
        except FileNotFoundError as error:
            raise SystemExit(
                f"the VGG weights are missing, so the term that carries most of this loss cannot "
                f"be measured: {error}\nPoint training.perceptual_loss_weight_path at "
                f"imagenet-vgg-verydeep-19.mat (it sits in PRETRAINED_DIR on the cluster), or pass "
                f"--no-perceptual and read the table knowing it covers only part of the objective."
            )
        if weights["perceptual"] <= 0.0:
            print(
                "note: training.perceptual_loss_weight is 0 in this config, so the vgg column is "
                "measured but contributes nothing to the loss column."
            )

    rows: Dict[str, List[Dict[str, float]]] = {"0.0": []}
    for amount in amounts:
        rows[f"{amount}"] = []
    kept_fraction: List[float] = []
    window_used = 0
    panel_done = False

    for index, batch in enumerate(dataloader):
        if index >= args.scenes:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        torch.manual_seed(args.seed + index)
        with torch.no_grad(), evaluate.autocast_context(config, device):
            result = model(batch)

        pred = result.render.clamp(0, 1).float()
        target = result.target_image.to(pred).clamp(0, 1)
        b, v, c, h, w = pred.shape

        mask = torch.ones(b, v, 1, h, w, device=device)
        if camera_model != "pinhole":
            camera = result.fxfycxcy_target.float().reshape(b * v, -1)
            mask = loss_render_mask(config, camera, h, w).reshape(b, v, 1, h, w).float()
        if result.get("target_data_mask") is not None:
            mask = mask * result.target_data_mask.to(mask)

        flat_pred = pred.reshape(b * v, c, h, w)
        flat_mask = mask.reshape(b * v, 1, h, w)

        sharpened = {}
        for amount in amounts:
            drawn, window_used = unsharp(flat_pred, flat_mask, args.sigma, amount)
            sharpened[amount] = drawn

        # Everything is scored on the ERODED mask, the plain rendering included, so the comparison
        # is on one pixel set and nothing in it was sharpened with a partly missing neighbourhood.
        scoring_mask = erode(flat_mask, window_used)
        kept_fraction.append(
            float(scoring_mask.sum() / flat_mask.sum().clamp_min(1.0))
        )
        scoring = scoring_mask.reshape(b, v, 1, h, w)

        rows["0.0"].append(score(pred, target, scoring, perceptual, weights))
        for amount in amounts:
            rows[f"{amount}"].append(
                score(sharpened[amount].reshape(b, v, c, h, w), target, scoring, perceptual, weights)
            )

        if args.panel and not panel_done:
            box = detail_box(scoring_mask[0], h, min(args.crop, h))
            tiles = [("target", target[0, 0]), ("rendering", pred[0, 0])]
            tiles += [
                (f"sharpened {amount}", sharpened[amount].reshape(b, v, c, h, w)[0, 0])
                for amount in amounts
            ]
            caption = [
                f"unsharp masking, sigma {args.sigma}, on the rendering of a trained model; "
                f"every tile scored on the same eroded mask",
                "the question is whether the number moves the same way the picture does",
            ]
            panel = draw_panel(tiles, h, min(args.crop, h), args.zoom, box, caption)
            panel.save(out_dir / "sharpen_probe.png")
            panel_done = True

    if not rows["0.0"]:
        raise SystemExit("no scene was scored")

    def mean(key: str, metric: str) -> float:
        return sum(row[metric] for row in rows[key]) / len(rows[key])

    lines: List[str] = []

    def say(text: str) -> None:
        print(text)
        lines.append(text)

    base_psnr, base_ssim = mean("0.0", "psnr"), mean("0.0", "ssim")
    say(f"scenes {len(rows['0.0'])}, unsharp sigma {args.sigma}, blur window {window_used} px")
    say(
        f"mask kept after erosion: {100 * sum(kept_fraction) / len(kept_fraction):.1f} percent "
        "of the valid pixels, and every row below is scored on that same set"
    )
    say("")
    has_vgg = "vgg" in rows["0.0"][0]
    # Direction is spelled out per column because two of these are qualities and two are losses,
    # and a reader scanning a row of deltas has no way to know which is which. Getting that
    # backwards is the one mistake a table like this hides perfectly.
    say("higher is better: psnr, ssim.  LOWER is better: vgg, loss.")
    if has_vgg:
        say(
            f"loss = {weights['l2']} * mse + {weights['perceptual']} * vgg, the objective this run "
            "was trained on"
        )
    say("")
    header = f"{'amount':>8} {'psnr':>9} {'d psnr':>9} {'ssim':>9} {'d ssim':>9}"
    if has_vgg:
        header += f" {'vgg':>9} {'d vgg':>9} {'loss':>9} {'d loss':>9}"
    say(header)
    first = f"{'0.0':>8} {base_psnr:9.4f} {'':>9} {base_ssim:9.4f} {'':>9}"
    if has_vgg:
        first += f" {mean('0.0','vgg'):9.4f} {'':>9} {mean('0.0','loss'):9.4f} {'':>9}"
    say(first)
    for amount in amounts:
        key = f"{amount}"
        line = (
            f"{amount:>8} {mean(key,'psnr'):9.4f} {mean(key,'psnr')-base_psnr:+9.4f} "
            f"{mean(key,'ssim'):9.4f} {mean(key,'ssim')-base_ssim:+9.4f}"
        )
        if has_vgg:
            line += (
                f" {mean(key,'vgg'):9.4f} {mean(key,'vgg')-mean('0.0','vgg'):+9.4f}"
                f" {mean(key,'loss'):9.4f} {mean(key,'loss')-mean('0.0','loss'):+9.4f}"
            )
        say(line)
    say("")

    if has_vgg:
        # The split the question turns on, reproduced here so it can be checked rather than quoted.
        l2_part, vgg_part = mean("0.0", "l2_part"), mean("0.0", "vgg_part")
        total = l2_part + vgg_part
        if total > 0:
            say(
                f"at amount 0 the objective is {100 * l2_part / total:.0f} percent L2 and "
                f"{100 * vgg_part / total:.0f} percent VGG "
                f"({weights['l2']} * {mean('0.0','mse'):.6f} + {weights['perceptual']} * "
                f"{mean('0.0','vgg'):.6f})"
            )
        # Verdict per measure, in words, so no reader has to work out which way a delta points.
        say("")
        say("what sharpening does to each term, at the smallest amount:")
        smallest = f"{amounts[0]}"
        for name, better_when_larger in (
            ("psnr", True), ("ssim", True), ("vgg", False), ("loss", False)
        ):
            delta = mean(smallest, name) - mean("0.0", name)
            improved = delta > 0 if better_when_larger else delta < 0
            say(f"  {name:<6} {delta:+10.6f}  ->  {'BETTER' if improved else 'worse'}")
        vgg_delta = mean(smallest, "vgg") - mean("0.0", "vgg")
        if vgg_delta < 0:
            say(
                "\nThe VGG term PREFERS the sharpened image while psnr and ssim do not. The two\n"
                "halves of the objective pull against each other, and the minority term is winning\n"
                "in the trained result, so what decides the outcome is not the weight but how\n"
                "strong each term's gradient is. That is a concrete thing to intervene on."
            )
        else:
            say(
                "\nThe VGG term judges the sharpened image worse too, so the whole objective\n"
                "prefers the softer picture and not only its L2 part. The conditional mean argument\n"
                "is then too narrow an explanation and the cause sits deeper than the loss weights."
            )
    say("")
    best_psnr = max(amounts + [0.0], key=lambda a: mean(f"{a}" if a else "0.0", "psnr"))
    best_ssim = max(amounts + [0.0], key=lambda a: mean(f"{a}" if a else "0.0", "ssim"))
    say(f"best psnr at amount {best_psnr}, best ssim at amount {best_ssim}")
    if mean(f"{amounts[0]}", "psnr") < base_psnr:
        say(
            "psnr FALLS as soon as the picture is sharpened: on this data the metric prefers the\n"
            "softer image, which is what the conditional mean argument predicts and what no amount\n"
            "of capacity can work around while the objective is L2."
        )
    else:
        say(
            "psnr RISES with sharpening: the softness was not what the objective wanted, so it is\n"
            "the model's to fix and capacity is a sensible thing to spend on it."
        )
    if best_psnr != best_ssim:
        say(
            "psnr and ssim disagree about the best amount, which is the finding and not a\n"
            "complication: they weigh different things, and a sharpened image is exactly where."
        )
    say("")
    say(
        "The number with the best score and the amount that LOOKS best need not be the same. Run\n"
        "with --panel and look at sharpen_probe.png before quoting any row of this table."
    )

    with open(out_dir / "sharpen_probe.txt", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
