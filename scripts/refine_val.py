"""Refine the predicted camera and poses of the VAL samples with the tangent Sampson error, and score
camera and poses before and after against the truth (training/sampson_refine.py; no training).

    python scripts/refine_val.py --run NAME CONFIG CKPT --dl3dv-manifest M --out DIR [--max-samples N]

Writes DIR/<run>.pt (prediction and matches, so other settings need no GPU inference) and
DIR/<run>.csv, one row per sample and variant. The truth is used for the scores and for the `oracle`
rows and `cost_*` columns, which tell whether the objective prefers the true camera at all.
"""
import argparse, csv, os, sys, time

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate  # noqa: E402
from erayzer_core.utils.metrics import camera_metrics, pose_metrics  # noqa: E402
from evaluation.adapters import ERayZerPredictor  # noqa: E402
from evaluation.group_test import _collate, _gt_camera, _row_ids, build_test_datasets, load_protocol  # noqa: E402
from training.cameras import Camera  # noqa: E402
from training.correspondences import CorrespondenceBuilder  # noqa: E402
from training.sampson_refine import RefineConfig, match_cost, refine  # noqa: E402

VARIANTS = {
    "camera": dict(poses=False),
    "joint": dict(),
    "joint_prior_weak": dict(prior_camera=0.02, prior_pose=0.2),
    "joint_prior": dict(prior_camera=0.1, prior_pose=1.0),
    "joint_beta_fixed": dict(beta=False, prior_camera=0.02, prior_pose=0.2),
}


class WithMatches(Dataset):
    def __init__(self, base):
        self.base = base
        self.builder = CorrespondenceBuilder({"pair_offsets": [1, 2, 3, 4, 6], "max_matches": 128, "n_features": 2048})

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return self.builder(self.base[i])


def predict(args, name, config, ckpt, device):
    protocol = load_protocol(args.protocol, [("sources.dl3dv.val_manifest", args.dl3dv_manifest)])
    predictor = ERayZerPredictor(evaluate.load_config(config, []), ckpt, device, int(protocol.num_views), int(protocol.num_input_views))
    ids, k, kgt, c2w, gt, uv, w, pairs = [], [], [], [], [], [], [], None
    for dataset in build_test_datasets(protocol, "val").values():
        n = min(len(dataset), args.max_samples)
        subset = torch.utils.data.Subset(WithMatches(dataset), range(n))
        for batch in DataLoader(subset, batch_size=1, num_workers=args.workers, collate_fn=_collate):
            batch = {key: v.to(device) if torch.is_tensor(v) else v for key, v in batch.items()}
            out = predictor(batch)
            size = batch["image"].shape[-1]
            ids.append(_row_ids(batch, 0))
            k.append(torch.cat([out["fxfycxcy"][0].mean(0) * size, out["camera_params"][0, :2]]).cpu())
            c2w.append(out["c2w"][0].cpu()), gt.append(batch["c2w"][0].float().cpu())
            uv.append(batch["corr_uv"][0].cpu()), w.append(batch["corr_w"][0].cpu())
            pairs = batch["corr_pairs"][0].cpu()
            cam = _gt_camera(batch, 0)      # as EUCM where that is exact: pinhole, UCM, EUCM
            shape = {"pinhole": (1e-3, 1.0), "ucm": (cam.alpha, 1.0), "eucm": (cam.alpha, cam.beta)}.get(cam.model)
            f = cam.focal_norm * size
            kgt.append(torch.full((6,), float("nan")) if shape is None else torch.tensor([f, f, size / 2, size / 2, *shape], dtype=torch.float32))
    data = dict(run=name, ids=ids, size=size, pairs=pairs, **{key: torch.stack(v) for key, v in (("k", k), ("k_gt", kgt), ("c2w", c2w), ("c2w_gt", gt), ("uv", uv), ("w", w))})
    torch.save(data, os.path.join(args.out, name + ".pt"))
    return data


def score(data, variant, k, c2w, extra):
    rows = []
    for i, ids in enumerate(data["ids"]):
        f = float(k[i, 0]) / data["size"]
        pred = Camera.from_focal("eucm", f, alpha=float(k[i, 4]), beta=float(k[i, 5]))
        row = dict(run=data["run"], variant=variant, **{key: ids[key] for key in ("sample_id", "source", "trajectory", "camera_id", "gt_model")})
        row.update(camera_metrics(data["gt_cameras"][i], pred, pred_focal_norm=f))
        row.update(pose_metrics(data["c2w_gt"][i], c2w[i].float().cpu()))
        row.update(alpha=float(k[i, 4]), beta=float(k[i, 5]), matches=int((data["w"][i] > 0).sum()))
        row.update({key: float(v[i]) for key, v in extra.items()})
        rows.append(row)
    return rows


def gt_camera(ids):
    from training.cameras import canonical_model
    model, kwargs = canonical_model(ids["gt_model"]), {}
    if model in ("ucm", "eucm"):
        kwargs["alpha"] = ids["gt_alpha"]
    if model == "eucm":
        kwargs["beta"] = ids["gt_beta"]
    if model == "kb":
        kwargs["k"] = tuple(ids[f"gt_k{j}"] for j in range(1, 5))
    return Camera(model, ids["fov_gt_deg"], **kwargs)


def chunks(fn, n, size):
    parts = [fn(slice(i, min(i + size, n))) for i in range(0, n, size)]
    return {key: torch.cat([p[key].cpu() for p in parts]) for key in parts[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs=3, action="append", required=True, metavar=("NAME", "CONFIG", "CKPT"))
    p.add_argument("--dl3dv-manifest", required=True)
    p.add_argument("--protocol", default="config/group_test_v1.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--max-samples", type=int, default=114)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=32)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    for name, config, ckpt in args.run:
        t = time.time()
        data = predict(args, name, config, ckpt, device)
        torch.cuda.empty_cache()
        data["gt_cameras"] = [gt_camera(ids) for ids in data["ids"]]
        print(f"{name}: {len(data['ids'])} samples predicted, {time.time() - t:.0f}s", flush=True)
        d = {key: data[key].double().to(device) for key in ("k", "k_gt", "c2w", "c2w_gt", "uv", "w")}
        n, pairs, cfg = len(data["ids"]), data["pairs"].to(device), RefineConfig(steps=args.steps)
        with torch.no_grad():
            cost = lambda k, c: chunks(lambda s: {"x": match_cost(d[k][s], d[c][s], d["uv"][s], d["w"][s], pairs, cfg)}, n, args.chunk)["x"]
            costs = {"cost_pred": cost("k", "c2w"), "cost_true": cost("k_gt", "c2w_gt"), "cost_true_camera": cost("k_gt", "c2w"), "cost_true_poses": cost("k", "c2w_gt")}
        rows = score(data, "before", d["k"], d["c2w"], {"cost_after": costs["cost_pred"], **costs})
        for variant, settings in {**VARIANTS, "oracle_poses": dict(poses=False)}.items():
            t = time.time()
            start = "c2w_gt" if variant == "oracle_poses" else "c2w"
            o = chunks(lambda s: refine(d["k"][s], d[start][s], d["uv"][s], d["w"][s], pairs, RefineConfig(steps=args.steps, **settings)), n, args.chunk)
            rows += score(data, variant, o["k"], o["c2w"], {"cost_after": o["cost_after"], **costs})
            print(f"  {variant} {time.time() - t:.0f}s", flush=True)
            with open(os.path.join(args.out, name + ".csv"), "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for variant in dict.fromkeys(r["variant"] for r in rows):
            sel = [r for r in rows if r["variant"] == variant]
            mean = lambda key: torch.tensor([r[key] for r in sel]).double().nanmean().item()
            print(f"{name:14} {variant:18} fov {mean('fov_err_deg'):6.2f} ray {mean('ray_err_deg'):5.2f} RPA@15 {mean('RPA@15'):.3f} rot {mean('rot_err_deg'):5.1f} trans {mean('trans_err_deg'):5.1f} beta {mean('beta'):.2f} cost {mean('cost_after'):.3f}", flush=True)


if __name__ == "__main__":
    main()
