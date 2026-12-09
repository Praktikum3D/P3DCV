"""[P3DCV-TEST] Evaluate checkpoints on the fixed test set (scripts/export_test_scenes.py).

For every run and every test sample: the model gets all 10 views, predicts the
poses and the camera from all 10, builds the Gaussians from the inputs 0, 2,
4, 6, 9 and renders the held-out views 1, 3, 5, 7, 8 (E-RayZer's protocol, the
same split as notebooks/infer_unseen_views.ipynb). Metrics per sample:

* psnr, ssim, mse of the 5 held-out renders, valid pixels only;
* RPA@5 / @15 / @30 (relative pose accuracy, all 10 predicted poses);
* ray_err_deg, fov_err_deg, theta_e_deg, theta_e_gt_deg (camera).

Outputs in --out:
    per_sample.csv        one row per run and sample
    summary.csv           means per run and test set (+ "all_fisheye", "all_pinhole")
    summary.md            the same as Markdown tables, one per metric (runs as columns)
    images/<set>/<sample>/gt.png, <run>.png     targets / renders (first --images samples per set)

    python scripts/evaluate_test.py --test-dir /mnt/projects/p3dcv/anycam/data/test_set_v1 \
        --run kb-curriculum=/mnt/.../runs/kb-curriculum --run frozen=/mnt/.../runs/kb-frozen-dl3dv/last.pt \
        --baseline /mnt/.../pretrained/erayzer_multi.pt --out ~/runs/test_eval
A run is NAME=PATH, PATH a run folder (uses last.pt and config.yaml) or a .pt in
a run folder. --baseline adds bare E-RayZer (pinhole camera head) as "erayzer".
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import erayzer_core  # noqa: E402,F401
from evaluation.adapters import prediction_from_result  # noqa: E402  [P3DCV-GROUP]
from evaluation.group_test import score_batch  # noqa: E402  [P3DCV-GROUP]
from train import _to_edict, apply_freeze, build_model, load_config  # noqa: E402,F401
from training.camera_dataset import camera_data_mask  # noqa: E402  [P3DCV-GROUP]
from training.cameras import Camera, camera_fields  # noqa: E402  [P3DCV-GROUP]

# [P3DCV-GROUP] every number comes from erayzer_core/utils/metrics.py through
# evaluation.group_test.score_batch, as in the group test. For the group test split itself
# use `python -m evaluation.group_test` (slurm/group_test.sh); this script stays for the
# exported test_set_v1 and the notebook.
METRICS = ["psnr", "ssim", "psnr_full", "ssim_full", "RPA@5", "RPA@15", "RPA@30", "AUC@30",
           "ray_err_deg", "fov_err_deg", "theta_e_deg", "theta_e_gt_deg"]
TABLE_METRICS = [("psnr", "PSNR (dB, higher is better)", "{:.2f}"), ("ssim", "SSIM (higher is better)", "{:.3f}"),
                 ("RPA@15", "RPA@15 (higher is better)", "{:.3f}"),
                 ("fov_err_deg", "FOV error (deg, lower is better)", "{:.1f}"),
                 ("ray_err_deg", "Ray-angle error (deg, lower is better)", "{:.2f}"),
                 ("theta_e_deg", "Predicted theta_e (deg; GT in the last column)", "{:.1f}")]


def load_samples(test_dir: str, max_per_set: int) -> List[Dict]:
    with open(os.path.join(test_dir, "index.csv"), encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    count = defaultdict(int)
    out = []
    for row in rows:
        if max_per_set and count[row["set"]] >= max_per_set:
            continue
        count[row["set"]] += 1
        out.append(row)
    return out


def load_batch(test_dir: str, folder: str) -> Dict:
    path = os.path.join(test_dir, folder)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    files = sorted(f for f in os.listdir(path) if f.startswith("view_") and f.endswith(".png"))
    images = [torch.from_numpy(np.asarray(Image.open(os.path.join(path, f)).convert("RGB"), dtype=np.float32) / 255.0)
              .permute(2, 0, 1) for f in files]
    image = torch.stack(images)
    # [P3DCV-GROUP] the true camera as group batch fields: the test set's fisheye is the
    # equidistant lcam_fish (k = 0), its pinholes lcam_front and DL3DV
    fx = float(meta["fxfycxcy"][0][0])
    model = "fisheye" if int(meta["camera_family"]) == 1 else "pinhole"
    camera = Camera.from_focal(model, fx)
    fields = camera_fields(camera, image.shape[0])
    mask = camera_data_mask(camera, image.shape[-1], 195.0 if model == "fisheye" else None)
    return {
        "image": image[None],
        "fxfycxcy": torch.tensor(meta["fxfycxcy"], dtype=torch.float32)[None],
        "c2w": torch.tensor(meta["c2w"], dtype=torch.float32)[None],
        "gt_radial_coeffs": torch.tensor(meta["gt_radial_coeffs"], dtype=torch.float32)[None],
        "camera_family": torch.tensor([meta["camera_family"]]),
        "camera_model": fields["camera_model"][None],
        "camera_params": fields["camera_params"][None],
        "camera_fov_deg": fields["camera_fov_deg"][None],
        "data_mask": mask[None].expand(image.shape[0], -1, -1, -1)[None].contiguous(),
        "num_real_views": len(files),
    }


def run_config(name: str, path: str, baseline_config: str):
    """(config, checkpoint) of one run, switched to evaluation."""
    if os.path.isdir(path):
        ckpt, run_dir = os.path.join(path, "last.pt"), path
    else:
        ckpt, run_dir = path, os.path.dirname(path)
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"run {name}: no checkpoint {ckpt}")
    cfg_path = os.path.join(run_dir, "config.yaml")
    if name != "erayzer" and not os.path.exists(cfg_path):
        raise FileNotFoundError(f"run {name}: no config.yaml next to {ckpt} (needed for its camera model)")
    if name == "erayzer":  # bare E-RayZer: pinhole camera head
        config = load_config(baseline_config, [("model.camera.model", "pinhole")])
    else:
        with open(cfg_path, encoding="utf-8") as handle:
            config = _to_edict(yaml.safe_load(handle))
    config = copy.deepcopy(config)
    config.training.resume_ckpt = ckpt
    config.training.freeze = None
    config.training.wandb = None
    # inputs 0, 2, 4, 6, 9 and targets 1, 3, 5, 7, 8, as in the notebook
    config.training.force_first_last_in_input = True
    config.inference = False
    return config, ckpt


def to_uint8(images: torch.Tensor) -> np.ndarray:
    """[v, 3, h, w] in [0, 1] -> one row image, uint8."""
    row = torch.cat(list(images.float().clamp(0, 1).cpu()), dim=-1)
    return (row.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


@torch.no_grad()
def evaluate_run(name, config, samples, test_dir, out_dir, n_images, device, amp_dtype):
    model = build_model(config, device, 0)
    model.eval()
    if hasattr(model, "random_index"):
        model.random_index = False
    rows = []
    shown = defaultdict(int)
    for k, sample in enumerate(samples):
        batch = {key: v.to(device) if torch.is_tensor(v) else v for key, v in load_batch(test_dir, sample["folder"]).items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            result = model(batch, iter=10**9)
        row = {"run": name, "set": sample["set"], "folder": sample["folder"], "scene": sample["scene"],
               "camera_family": int(sample["camera_family"])}
        scored = score_batch(batch, prediction_from_result(result, batch, "pinhole"), ray_grid=128, with_lpips=False)[0]
        row.update({key: float(v) for key, v in scored.items() if key in METRICS or key == "lpips"})
        row["theta_e_gt_deg"] = float(scored["fov_gt_deg"]) / 2.0
        row["theta_e_deg"] = (math.degrees(float(result.theta_e[0])) if result.get("theta_e") is not None
                              else float(scored["fov_pred_deg"]) / 2.0)
        rows.append(row)
        if shown[sample["set"]] < n_images:
            shown[sample["set"]] += 1
            folder = os.path.join(out_dir, "images", sample["folder"])
            os.makedirs(folder, exist_ok=True)
            target = result.get("target_image", None)
            if target is not None and not os.path.exists(os.path.join(folder, "gt.png")):
                Image.fromarray(to_uint8(target[0])).save(os.path.join(folder, "gt.png"))
            Image.fromarray(to_uint8(result.render[0])).save(os.path.join(folder, f"{name}.png"))
            with open(os.path.join(folder, f"{name}.json"), "w", encoding="utf-8") as handle:
                json.dump({k: row[k] for k in row if k in METRICS}, handle)
        if (k + 1) % 50 == 0:
            print(f"  {name}: {k + 1}/{len(samples)}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def summarise(rows: List[Dict]) -> List[Dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["run"], row["set"])].append(row)
        groups[(row["run"], "all_fisheye" if row["camera_family"] == 1 else "all_pinhole")].append(row)
    out = []
    for (run, set_name), items in groups.items():
        entry = {"run": run, "set": set_name, "n": len(items)}
        for key in METRICS:
            values = [r[key] for r in items if key in r and math.isfinite(r[key])]
            entry[key] = float(np.mean(values)) if values else float("nan")
        out.append(entry)
    return out


def write_markdown(summary: List[Dict], runs: List[str], path: str) -> None:
    sets = sorted({s["set"] for s in summary}, key=lambda s: (s.startswith("all_"), s))
    by = {(s["run"], s["set"]): s for s in summary}
    lines = ["# Test set results", "",
             "Held-out views 1, 3, 5, 7, 8 rendered from inputs 0, 2, 4, 6, 9. Samples per set in the last column.", ""]
    for key, title, fmt in TABLE_METRICS:
        head = ["Test set"] + runs + (["GT"] if key == "theta_e_deg" else []) + ["n"]
        lines += [f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for set_name in sets:
            cells = [set_name]
            for run in runs:
                value = by.get((run, set_name), {}).get(key, float("nan"))
                cells.append(fmt.format(value) if math.isfinite(value) else "–")
            any_entry = next((by[(r, set_name)] for r in runs if (r, set_name) in by), {})
            if key == "theta_e_deg":
                cells.append(fmt.format(any_entry.get("theta_e_gt_deg", float("nan"))))
            cells.append(str(any_entry.get("n", "")))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--run", action="append", default=[], help="NAME=PATH (run folder or .pt)")
    parser.add_argument("--baseline", help="checkpoint of bare E-RayZer, e.g. pretrained/erayzer_multi.pt")
    parser.add_argument("--baseline-config", default="config/erayzer_train_kb_curriculum.yaml",
                        help="model config of the baseline (its camera head is switched to pinhole)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-per-set", type=int, default=0, help="0 = all samples")
    parser.add_argument("--images", type=int, default=4, help="render images saved per test set")
    args = parser.parse_args()

    runs = ([("erayzer", args.baseline)] if args.baseline else []) + [tuple(r.split("=", 1)) for r in args.run]
    if not runs:
        raise SystemExit("Nothing to evaluate: give --run NAME=PATH and/or --baseline CKPT")
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = load_samples(args.test_dir, args.max_per_set)
    print(f"{len(samples)} test samples from {args.test_dir}; runs: {[n for n, _ in runs]}")

    # check every run before spending GPU time on any of them
    configs = [(name,) + run_config(name, path, args.baseline_config) for name, path in runs]
    all_rows = []
    for name, config, ckpt in configs:
        print(f"== {name}: {ckpt} (camera {config.model.get('camera', {}).get('model', 'pinhole')})")
        all_rows += evaluate_run(name, config, samples, args.test_dir, args.out, args.images, device, torch.bfloat16)
        write_results(all_rows, [n for n, _ in runs if any(r["run"] == n for r in all_rows)], runs, args)  # after every run

    print(open(os.path.join(args.out, "summary.md"), encoding="utf-8").read())


def write_results(all_rows, run_names, runs, args) -> None:
    keys = ["run", "set", "folder", "scene", "camera_family"] + METRICS
    with open(os.path.join(args.out, "per_sample.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    summary = summarise(all_rows)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "set", "n"] + METRICS)
        writer.writeheader()
        writer.writerows(summary)
    write_markdown(summary, run_names, os.path.join(args.out, "summary.md"))
    with open(os.path.join(args.out, "runs.json"), "w", encoding="utf-8") as handle:
        json.dump({"test_dir": args.test_dir, "runs": dict(runs)}, handle, indent=1)


if __name__ == "__main__":
    main()
