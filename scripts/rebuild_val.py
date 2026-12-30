"""Build the VAL scenes again with the refined camera and poses, and score the images.

    python scripts/rebuild_val.py --run NAME CONFIG CKPT --refined DIR --dl3dv-manifest M --out DIR

Reads DIR/<run>.pt of scripts/refine_val.py, refines once more (it is deterministic up to rounding)
and hands camera and poses to the network in place of its own prediction, so the input rays, the
Gaussians and the target render all use them. The scored pixels depend on the data only.

Variants: `unchanged` (the prediction itself, has to give the known PSNR), `camera_only` (camera of
the joint refinement, predicted poses), `joint`, `joint_prior_weak`, and as an upper bound
`oracle_poses` (true poses, camera refined on them). Like the pose head of the network, the
refinement sees all views, so also the target images, but no true camera or pose except in `oracle_poses`.
"""
import argparse, csv, os, sys, time

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate  # noqa: E402
from evaluation.adapters import ERayZerPredictor  # noqa: E402
from evaluation.group_test import _collate, build_test_datasets, load_protocol, score_batch  # noqa: E402
from training.pose_gauge import match_gauge  # noqa: E402
from training.sampson_refine import RefineConfig, refine  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs=3, action="append", required=True)
    p.add_argument("--refined", required=True)
    p.add_argument("--dl3dv-manifest", required=True)
    p.add_argument("--protocol", default="config/group_test_v1.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--max-samples", type=int, default=114)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    protocol = load_protocol(args.protocol, [("sources.dl3dv.val_manifest", args.dl3dv_manifest)])
    for name, config, ckpt in args.run:
        data = torch.load(os.path.join(args.refined, name + ".pt"), map_location="cpu", weights_only=False)
        index = {ids["sample_id"]: i for i, ids in enumerate(data["ids"])}
        d = {key: data[key].double().to(device) for key in ("k", "c2w", "c2w_gt", "uv", "w")}
        pairs, n, middle = data["pairs"].to(device), len(index), data["c2w"].shape[1] // 2

        def run(start, **settings):
            out = [refine(d["k"][s], d[start][s], d["uv"][s], d["w"][s], pairs, RefineConfig(steps=args.steps, **settings))
                   for s in (slice(i, min(i + 32, n)) for i in range(0, n, 32))]
            return torch.cat([o["k"] for o in out]), torch.cat([o["c2w"] for o in out])

        t = time.time()
        joint, weak, oracle = run("c2w"), run("c2w", prior_camera=0.02, prior_pose=0.2), run("c2w_gt", poses=False)
        cameras = {"unchanged": (d["k"], d["c2w"]), "camera_only": (joint[0], d["c2w"])}
        for key, (k, c2w) in (("joint", joint), ("joint_prior_weak", weak), ("oracle_poses", oracle)):
            cameras[key] = (k, match_gauge(c2w, d["c2w"], middle))
        print(f"{name}: refined, {time.time() - t:.0f}s", flush=True)
        size = torch.tensor([data["size"]] * 4 + [1, 1], dtype=torch.float64, device=device)
        predictor = ERayZerPredictor(evaluate.load_config(config, []), ckpt, device, int(protocol.num_views), int(protocol.num_input_views))
        rows = []
        for dataset in build_test_datasets(protocol, "val").values():
            subset = Subset(dataset, range(min(len(dataset), args.max_samples)))
            for batch in DataLoader(subset, batch_size=1, num_workers=args.workers, collate_fn=_collate):
                batch = {key: v.to(device) if torch.is_tensor(v) else v for key, v in batch.items()}
                i, v = index[batch["sample_id"][0]], batch["image"].shape[1]
                for variant, (k, c2w) in {"network": (None, None), **cameras}.items():
                    if k is not None:
                        batch["fxfycxcy_override"] = (k[i] / size).float()[None, None].expand(1, v, -1)
                        batch["c2w_override"] = c2w[i].float()[None]
                    row = score_batch(batch, predictor(batch), with_lpips=False)[0]
                    rows.append({"variant": variant, "run": name, **row})
                batch.clear()
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with open(os.path.join(args.out, name + "-rebuilt.csv"), "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        for variant in dict.fromkeys(r["variant"] for r in rows):
            sel = [r for r in rows if r["variant"] == variant]
            mean = lambda key: sum(r[key] for r in sel) / len(sel)
            print(f"{name:14} {variant:18} n {len(sel)} psnr {mean('psnr'):.3f} ssim {mean('ssim'):.4f} fov {mean('fov_err_deg'):.2f} ray {mean('ray_err_deg'):.2f} RPA@15 {mean('RPA@15'):.3f}", flush=True)


if __name__ == "__main__":
    main()
