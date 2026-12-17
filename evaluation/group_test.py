"""The group test: score any model on the same samples, export one row per sample.

Python:

    from evaluation import build_test_datasets, run_test, load_protocol
    protocol = load_protocol("config/group_test_v1.yaml")
    datasets = build_test_datasets(protocol)                    # {"tartanair": ..., "dl3dv": ...}
    rows = run_test(my_predictor, datasets, out_dir="~/runs/test/my-model", run_name="my-model")

    from evaluation.results import filter_rows, group_summary
    group_summary(filter_rows(rows, gt_model="ucm"), by="camera_id")

Shell (an E-RayZer checkpoint of any branch, or any predictor with --predictor module:attr):

    python -m evaluation.group_test --protocol config/group_test_v1.yaml \\
        --model-config <run>/config.yaml --checkpoint <run>/last.pt --out-dir ~/runs/test/<run>

Output in ``out_dir``:

    samples.csv / samples.jsonl  one row per (sample, camera): ids (sample_id, source, environment,
                                 trajectory, frames, camera_id), the true camera (gt_model,
                                 fov_gt_deg, gt_alpha, gt_beta, gt_k1..4), the predicted camera
                                 (pred_model, fov_pred_deg, pred_*), and every metric of
                                 erayzer_core/utils/metrics.py
    summary.md / summary.json    means overall and per gt_model, camera_id, environment, source
    info.json                    protocol, split, predictor, a fingerprint of the sample list (two
                                 runs with the same fingerprint were scored on the same samples)
    images/                      target | render pairs of the first ``save_images`` samples
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from erayzer_core.utils.metrics import camera_metrics, image_metrics, pose_metrics
from evaluation.results import format_table, group_summary
from training.camera_dataset import CameraTartanAirDataset, DL3DVCameraDataset
from training.cameras import Camera, camera_from_fields, canonical_model

SUMMARY_GROUPS = (("gt_model",), ("camera_id",), ("environment",), ("source",))
STRING_FIELDS = ("sample_id", "source", "environment", "trajectory", "camera_id", "frames")


# --- protocol and data -------------------------------------------------------------------------


def load_protocol(path: str, overrides: Sequence[Sequence[str]] = ()) -> edict:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    data = data.get("benchmark", data)
    for key, value in overrides:  # e.g. ("sources.tartanair.data_path", "/tmp/tartanair")
        cursor = data
        parts = key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = yaml.safe_load(value)
    protocol = edict(data)
    protocol.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    return protocol


def build_test_datasets(protocol: Mapping[str, Any], split: Optional[str] = None) -> Dict[str, Dataset]:
    """One dataset per source of the protocol (a source whose data is missing is skipped)."""
    split = split or str(protocol.get("split", "test"))
    out: Dict[str, Dataset] = {}
    for name, source in dict(protocol.sources).items():
        source = dict(source)
        kind = str(source.pop("type", "tartanair"))
        if source.pop("enabled", True) is False:
            continue
        if kind == "tartanair":
            path = os.path.expanduser(str(source.pop("data_path")))
            if not os.path.exists(path):
                print(f"WARNING: skipping source {name}: {path} does not exist", flush=True)
                continue
            out[name] = CameraTartanAirDataset(
                path,
                split=split,
                split_file=protocol.get("split_file"),
                cameras=source.pop("cameras", "native"),
                supersample=int(source.pop("supersample", 2)),
                windows_per_trajectory=int(source.pop("windows_per_trajectory", protocol.get("windows_per_trajectory", 2))),
                eval_frame_dist=int(source.pop("frame_dist", protocol.get("frame_dist", 48))),
                seed=int(protocol.get("seed", 0)),
                source_name=name,
                image_size=int(protocol.image_size),
                patch_size=int(protocol.get("patch_size", 16)),
                num_views=int(protocol.num_views),
                num_input_views=int(protocol.num_input_views),
                camera_name=source.pop("camera_name", "lcam_fish"),
                center_crop=True,
            )
        elif kind == "dl3dv":
            from training.dl3dv_dataset import DL3DVDataset

            manifests = {s: str(source.pop(f"{s}_manifest", "") or "") for s in ("train", "val", "test")}
            manifest = os.path.expanduser(manifests.get(split, ""))
            selector = dict(source.pop("view_selector", {"type": "random"}))
            if not manifest or not os.path.exists(manifest):
                print(f"WARNING: skipping source {name}: no {split} manifest ({manifest or 'not set'})", flush=True)
                continue
            base = DL3DVDataset(
                manifest,
                image_size=int(protocol.image_size),
                patch_size=int(protocol.get("patch_size", 16)),
                num_views=int(protocol.num_views),
                num_input_views=int(protocol.num_input_views),
                view_selector=selector,
                center_crop=True,
                max_resample_tries=1,
                is_eval=True,
            )
            out[name] = DL3DVCameraDataset(base, source_name=name)
        elif kind == "scannetpp":
            # [P3DCV-SCANNETPP] real fisheye (ScanNet++ DSLR, mounted by slurm/mount_scannetpp.sh)
            from training.scannetpp_dataset import ScanNetppDSLRDataset

            path = os.path.expanduser(str(source.pop("data_path", "") or ""))
            splits_path = source.pop("splits_path", None)
            if not path or not os.path.exists(path):
                print(f"WARNING: skipping source {name}: {path or 'data_path not set'} does not exist", flush=True)
                continue
            out[name] = ScanNetppDSLRDataset(
                path,
                splits_path=splits_path,
                split=split,
                image_size=int(protocol.image_size),
                num_views=int(protocol.num_views),
                windows_per_trajectory=int(source.pop("windows_per_trajectory", protocol.get("windows_per_trajectory", 2))),
                eval_frame_dist=int(source.pop("frame_dist", 30)),
                val_scenes=int(source.pop("val_scenes", 20)),
                seed=int(protocol.get("seed", 0)),
                source_name=name,
                max_scenes=source.pop("max_scenes", None),
            )
        else:
            raise ValueError(f"unknown source type {kind!r} for {name}")
        if source:
            raise ValueError(f"unknown keys {sorted(source)} in source {name}")
    if not out:
        raise RuntimeError("no test source could be built, check the data paths of the protocol")
    return out


# --- scoring -----------------------------------------------------------------------------------


def _gt_camera(batch: Mapping[str, Any], i: int) -> Camera:
    return camera_from_fields(int(batch["camera_model"][i]), float(batch["camera_fov_deg"][i]), batch["camera_params"][i].tolist())


def _pred_camera(pred: Mapping[str, Any], i: int) -> Optional[tuple]:
    if pred.get("fxfycxcy") is None:
        return None
    model = pred.get("camera_model", "pinhole")
    model = canonical_model(model[i] if isinstance(model, (list, tuple)) else model)
    fx = pred["fxfycxcy"][i].float()
    # The views share one lens, so fx is averaged over them. The field of view is across the width,
    # so fx (not fy) defines it, as for the ground truth.
    f = float(fx.reshape(-1, fx.shape[-1])[:, 0].mean())
    params = pred.get("camera_params")
    p = [0.0] * 4 if params is None else [float(x) for x in params[i].reshape(-1)[:4]]
    kwargs: Dict[str, Any] = {}
    if model in ("ucm", "eucm"):
        kwargs["alpha"] = p[0]
    if model == "eucm":
        kwargs["beta"] = p[1]
    if model == "kb":
        kwargs["k"] = tuple(p)
    return Camera.from_focal(model, f, **kwargs), f, p


def _row_ids(batch: Mapping[str, Any], i: int) -> Dict[str, Any]:
    row = {key: str(batch[key][i]) for key in STRING_FIELDS if key in batch}
    gt = _gt_camera(batch, i)
    row.update(
        {
            "gt_model": gt.model,
            "fov_gt_deg": gt.fov_deg,
            "gt_alpha": gt.alpha,
            "gt_beta": gt.beta,
            **{f"gt_k{j + 1}": (gt.k[j] if gt.k else None) for j in range(4)},
        }
    )
    return row


def score_batch(batch: Mapping[str, Any], pred: Mapping[str, Any], *, ray_grid: int = 128, with_lpips: bool = True) -> List[Dict[str, Any]]:
    """Rows of one batch (see the module docstring)."""
    b = batch["image"].shape[0]
    rows = []
    render = pred.get("render")
    target_idx = pred.get("target_idx")
    if render is not None and target_idx is None:
        raise ValueError("a predictor that returns render must return target_idx")
    if target_idx is not None:
        target_idx = torch.as_tensor(target_idx, device=batch["image"].device).long()
        if target_idx.dim() == 1:
            target_idx = target_idx[None].expand(b, -1)
    for i in range(b):
        row = _row_ids(batch, i)
        gt = _gt_camera(batch, i)
        if render is not None:
            idx = target_idx[i]
            target = batch["image"][i, idx]
            mask = batch["data_mask"][i, idx] if "data_mask" in batch else None
            rend = render[i].float()
            if rend.shape[-2:] != target.shape[-2:]:
                rend = torch.nn.functional.interpolate(rend, size=target.shape[-2:], mode="bilinear", align_corners=False)
            metrics = image_metrics(rend, target, mask, with_lpips=with_lpips)
            for key, value in metrics.items():
                row[key] = float(value.mean())
            row["target_views"] = ",".join(str(int(x)) for x in idx)
        if pred.get("c2w") is not None:
            row.update(pose_metrics(batch["c2w"][i].float().cpu(), pred["c2w"][i].float().cpu()))
        predicted = _pred_camera(pred, i)
        if predicted is not None:
            camera, f, p = predicted
            row.update({"pred_model": camera.model, "pred_focal_norm": f, **{f"pred_p{j + 1}": p[j] for j in range(4)}})
            row.update(camera_metrics(gt, camera, grid=ray_grid, pred_focal_norm=f))
        rows.append(row)
    return rows


def _save_pair(path: str, target: torch.Tensor, render: torch.Tensor) -> None:
    pair = torch.cat([target, render], dim=-1).detach().float().cpu().clamp(0, 1)
    Image.fromarray((pair.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(path)


def _collate(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in samples[0]:
        values = [s[key] for s in samples]
        out[key] = torch.stack(values) if torch.is_tensor(values[0]) else values
    return out


def run_test(
    predictor,
    datasets: Union[Dataset, Mapping[str, Dataset]],
    out_dir: Optional[str] = None,
    *,
    run_name: str = "run",
    device: Optional[Union[str, torch.device]] = None,
    batch_size: int = 1,
    num_workers: int = 2,
    max_samples: Optional[int] = None,
    save_images: int = 0,
    ray_grid: int = 128,
    with_lpips: bool = True,
    info: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Score `predictor` on every sample of `datasets` and write the report (see the docstring)."""
    if isinstance(datasets, Dataset):
        datasets = {"data": datasets}
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = os.path.abspath(os.path.expanduser(out_dir)) if out_dir else None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        if save_images:
            os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)

    rows: List[Dict[str, Any]] = []
    saved = 0
    start = time.time()
    for name, dataset in datasets.items():
        n = len(dataset) if max_samples is None else min(len(dataset), int(max_samples))
        subset = torch.utils.data.Subset(dataset, range(n))
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate)
        for batch_idx, batch in enumerate(loader):
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            pred = predictor(batch)
            batch_rows = score_batch(batch, pred, ray_grid=ray_grid, with_lpips=with_lpips)
            for row in batch_rows:
                row["run"] = run_name
            rows.extend(batch_rows)
            if out_dir and saved < save_images and pred.get("render") is not None:
                tidx = torch.as_tensor(pred["target_idx"]).reshape(-1, pred["render"].shape[1])[0]
                safe = batch_rows[0]["sample_id"].replace("/", "__")
                _save_pair(os.path.join(out_dir, "images", f"{safe}.png"), batch["image"][0, int(tidx[0])], pred["render"][0, 0])
                saved += 1
            if (batch_idx + 1) % 20 == 0:
                print(f"[{name}] {batch_idx + 1}/{len(loader)} batches, {time.time() - start:.0f}s", flush=True)

    if out_dir:
        write_report(rows, out_dir, info={**dict(info or {}), "run": run_name, "seconds": round(time.time() - start, 1)})
    return rows


def fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    ids = sorted(f"{r.get('sample_id')}|{r.get('frames')}" for r in rows)
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()[:16]


def write_report(rows: Sequence[Mapping[str, Any]], out_dir: str, info: Optional[Mapping[str, Any]] = None) -> None:
    import csv

    columns: List[str] = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    with open(os.path.join(out_dir, "samples.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    with open(os.path.join(out_dir, "samples.jsonl"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=float) + "\n")

    summary = {"all": group_summary(rows)}
    for group in SUMMARY_GROUPS:
        if all(g in columns for g in group):
            summary["by_" + "_".join(group)] = group_summary(rows, group)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else x)
    info = {**dict(info or {}), "num_rows": len(rows), "fingerprint": fingerprint(rows)}
    with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, default=str)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(f"# {info.get('run', 'run')}\n\n{len(rows)} samples, fingerprint `{info['fingerprint']}`\n")
        for key, table in summary.items():
            handle.write(f"\n## {key}\n\n{format_table(table)}\n")
    print(f"Wrote {len(rows)} rows to {out_dir}", flush=True)
    print(format_table(summary.get("by_gt_model", summary["all"])), flush=True)


# --- command line ------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the group test on one model")
    parser.add_argument("--protocol", default="config/group_test_v1.yaml")
    parser.add_argument("--split", default=None, help="test (default of the protocol) or val")
    parser.add_argument("--model-config", help="config.yaml of the checkpoint (ERayZer predictor)")
    parser.add_argument("--checkpoint", help="checkpoint .pt (ERayZer predictor)")
    parser.add_argument("--predictor", help="module:attr of another predictor; 'ground_truth' checks the pipeline")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-images", type=int, default=16)
    parser.add_argument("--set", "-s", action="append", nargs=2, default=[], help="protocol override, e.g. -s split val")
    parser.add_argument("--model-set", action="append", nargs=2, default=[], help="model config override")
    args = parser.parse_args(argv)

    protocol = load_protocol(args.protocol, args.set)
    datasets = build_test_datasets(protocol, args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.predictor == "ground_truth":
        from evaluation.adapters import GroundTruthPredictor

        predictor = GroundTruthPredictor(int(protocol.num_input_views))
        name = args.run_name or "ground_truth"
    elif args.predictor:
        from evaluation.adapters import load_predictor

        predictor = load_predictor(args.predictor, protocol=protocol, device=device)
        name = args.run_name or args.predictor
    else:
        if not (args.model_config and args.checkpoint):
            parser.error("give --model-config and --checkpoint, or --predictor")
        import evaluate
        from evaluation.adapters import ERayZerPredictor

        config = evaluate.load_config(args.model_config, args.model_set)
        predictor = ERayZerPredictor(config, args.checkpoint, device, int(protocol.num_views), int(protocol.num_input_views))
        name = args.run_name or os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))

    run_test(
        predictor,
        datasets,
        args.out_dir,
        run_name=name,
        device=device,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        save_images=args.save_images,
        ray_grid=int(protocol.get("ray_grid", 128)),
        info={
            "protocol": dict(protocol),
            "split": args.split or protocol.get("split", "test"),
            "checkpoint": args.checkpoint,
            "model_config": args.model_config,
            "predictor": args.predictor or "erayzer",
        },
    )


if __name__ == "__main__":
    main()
