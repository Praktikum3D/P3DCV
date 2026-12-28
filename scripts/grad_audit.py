"""[P3DCV-GRAD-AUDIT] Which loss term sends gradient into which block of the model.

Builds the model and the training data exactly as train.py does (same config and -s
overrides), runs the training forward on a few batches, and back-propagates every loss
term SEPARATELY (MSE, VGG, camera regularisers, reprojection, GT ray / FOV / rotation /
translation). For every term and block it prints the gradient norm (mean over batches)
and how many batches gave an exactly-zero / missing gradient. Changes no weights, saves
nothing.

  python scripts/grad_audit.py -c CONFIG -s training.resume_ckpt CKPT [--batches 6]
      [--step 10000] [--passes 1 2]   # --passes: fixed LoopMap pass counts to audit
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train  # noqa: E402

BLOCKS = [  # (name prefix, block)
    ("image_tokenizer", "tokenizer"), ("pe_embedder.", "tokenizer"), ("camera_token", "tokenizer"),
    ("register_token", "tokenizer"),
    ("transformer_encoder_geom", "geometry encoder"),
    ("transformer_encoder", "pose encoder"),
    ("pose_loop_mix", "loop mixer"),
    ("pose_predictor.kb_head", "KB camera head"),
    ("pose_predictor", "pose head"),
    ("input_pose_tokenizer", "Plucker tokenizer"), ("pe_embedder_plucker", "Plucker tokenizer"),
    ("mlp_fuse", "Gaussian decoder"), ("image_token_decoder", "Gaussian decoder"),
    ("upsampler", "Gaussian decoder"),
]
ORDER = ["tokenizer", "pose encoder", "loop mixer", "pose head", "KB camera head", "Plucker tokenizer",
         "geometry encoder", "Gaussian decoder"]


def block_of(name: str) -> str:
    for prefix, block in BLOCKS:
        if name.startswith(prefix):
            return block
    return "other:" + name.split(".")[0]


def term_configs(config):
    """{term: (config with only that term on, weight it had, geometry, supervised)}."""
    t = config.training
    base = copy.deepcopy(config)
    b = base.training
    b.l2_loss_weight = 0.0
    b.l1_loss_weight = 0.0
    b.perceptual_loss_weight = 0.0
    b.camera_reg.mono_weight = 0.0
    b.camera_reg.prior_weight_start = 0.0
    b.camera_reg.prior_weight_end = 0.0
    for name in ("plucker_reciprocal", "ray_distance", "line_distance", "reprojection"):
        if name in b.geometry_losses:
            b.geometry_losses[name].weight = 0.0
            b.geometry_losses[name].schedule = None
    for name in train.GT_TERMS:
        b.gt_losses[name].weight = 0.0
    b.gt_losses.schedule = None
    out = {}

    def make(term, edit, geometry=False, supervised=False):
        c = copy.deepcopy(base)
        edit(c.training)
        out[term] = (c, geometry, supervised)

    make("MSE", lambda x: x.__setitem__("l2_loss_weight", 1.0))
    make("VGG", lambda x: x.__setitem__("perceptual_loss_weight", 1.0))
    make("L_mono", lambda x: x.camera_reg.__setitem__("mono_weight", 1.0))
    make("L_prior", lambda x: (x.camera_reg.__setitem__("prior_weight_start", 1.0),
                               x.camera_reg.__setitem__("prior_weight_end", 1.0)))
    make("L_reproj", lambda x: x.geometry_losses.reprojection.__setitem__("weight", 1.0), geometry=True)
    for name in train.GT_TERMS:
        make("L_" + name, lambda x, n=name: x.gt_losses[n].__setitem__("weight", 1.0), supervised=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", "-c", required=True)
    p.add_argument("--set", "-s", action="append", nargs=2, default=[])
    p.add_argument("--batches", type=int, default=6)
    p.add_argument("--step", type=int, default=10000, help="step for the schedules / camera_schedule")
    p.add_argument("--passes", type=int, nargs="*", default=[], help="fixed LoopMap pass counts")
    args = p.parse_args()

    config = train.load_config(args.config, args.set)
    config.training.num_workers = 2
    device = torch.device("cuda")
    torch.manual_seed(0)
    _, loader = train.build_dataloader(config, 0, 1)
    model = train.build_model(config, device, 0)
    model.train()
    loss_modules = train.build_loss_modules(config, device)
    terms = term_configs(config)
    params = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    frozen = sorted({block_of(n) for n, q in model.named_parameters() if not q.requires_grad})
    print("trainable parameters per block:")
    count = defaultdict(int)
    for n, q in params:
        count[block_of(n)] += q.numel()
    for blk in ORDER + sorted(set(count) - set(ORDER)):
        if blk in count:
            print(f"  {blk:18s} {count[blk] / 1e6:8.2f} M")
    print("blocks with frozen parameters:", frozen or "none")

    loop_on = bool(getattr(model, "pose_loop_enabled", False))
    pass_list = args.passes if (loop_on and args.passes) else [None]
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= args.batches:
            break

    for K in pass_list:
        if K is not None:
            model.pose_loop_passes = (lambda k=K: k)
        norms = defaultdict(list)       # (term, block) -> [norm per batch]
        print("\n" + "=" * 100)
        print(f"LoopMap passes K = {K}" if K is not None else "no loop")
        for i, batch in enumerate(batches):
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            print(f"batch {i}: sources {batch.get('source')}")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                result = model(batch, iter=args.step)
                values = {}
                for term, (cfg, geo, sup) in terms.items():
                    values[term] = train.compute_loss(result, batch, cfg, loss_modules, step=args.step,
                                                      geometry=geo, supervised=sup).loss
            for j, (term, value) in enumerate(values.items()):
                last = j == len(values) - 1
                if not value.requires_grad:
                    for blk in count:
                        norms[(term, blk)].append(None)
                    print(f"  {term:12s} = {float(value):.5f} (no graph)")
                    continue
                grads = torch.autograd.grad(value, [q for _, q in params], retain_graph=not last, allow_unused=True)
                sq = defaultdict(float)
                seen = defaultdict(bool)
                for (n, _), g in zip(params, grads):
                    blk = block_of(n)
                    if g is not None:
                        seen[blk] = True
                        sq[blk] += float(g.float().pow(2).sum())
                for blk in count:
                    norms[(term, blk)].append(sq[blk] ** 0.5 if seen[blk] else None)
                print(f"  {term:12s} = {float(value):.5f}")
            del result, values
            torch.cuda.empty_cache()

        blocks = [b for b in ORDER if b in count] + sorted(set(count) - set(ORDER))
        print("\ngradient norm per term (rows) and block (columns), mean over batches;"
              " '0' = exactly zero in every batch, '-' = no gradient path (None), (z/n) = zero in z of n batches")
        print(f"{'term':12s} | " + " | ".join(f"{b[:16]:>16s}" for b in blocks))
        for term in terms:
            cells = []
            for blk in blocks:
                v = norms[(term, blk)]
                if all(x is None for x in v):
                    cells.append("-")
                    continue
                vals = [0.0 if x is None else x for x in v]
                z = sum(1 for x in vals if x == 0.0)
                if z == len(vals):
                    cells.append("0")
                else:
                    s = f"{sum(vals) / len(vals):.2e}"
                    cells.append(s + (f" ({z}/{len(vals)})" if z else ""))
            print(f"{term:12s} | " + " | ".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    main()
