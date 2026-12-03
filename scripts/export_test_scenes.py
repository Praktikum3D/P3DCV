"""[P3DCV-TEST] Write the fixed test set to plain folders, once.

The test set is the TEST split of a training config: the TartanAir
`test_trajectories` (never trained on, never validated on) at every
`validation.levels` level and camera, plus the DL3DV `test_manifest_path`
scenes. Each sample becomes one folder of 10 images, already cropped, zoomed
and resized to the model's input size, plus `meta.json` with the ground truth:

    <out>/<level>/<source>/<NNN>_<scene>/view_00.png ... view_09.png, meta.json
    <out>/dl3dv/<NNN>_<scene>/...
    <out>/index.csv          one line per sample folder

scripts/evaluate_test.py evaluates checkpoints on exactly these folders, and
notebooks/infer_unseen_views.ipynb opens any of them (TEST_SCENE), so the
numbers in the report and the notebook come from the same inputs.

    python scripts/export_test_scenes.py --config config/erayzer_train_kb_frozen_dl3dv.yaml \
        --out /mnt/projects/p3dcv/anycam/data/test_set_v1 [-s key value ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import erayzer_core  # noqa: E402,F401
from train import load_config  # noqa: E402
from training.datasets import build_validation_datasets  # noqa: E402


def scene_name(dataset, scene_index: int) -> str:
    if hasattr(dataset, "trajectories"):  # TartanAir: Env/Data_hard/image_lcam_fish/P000
        parts = dataset.trajectories[scene_index].name.split("/")
        return f"{parts[0]}_{parts[-1]}" if len(parts) > 1 else parts[0]
    if hasattr(dataset, "scene_paths"):  # DL3DV: scenes/<id>/scene_train.json
        return os.path.basename(os.path.dirname(dataset.scene_paths[scene_index]))
    return f"scene{scene_index}"


def theta_e_gt_deg(sample) -> float:
    """Half horizontal FOV of the ground-truth camera (same definition as the camera metrics)."""
    f = float(sample["fxfycxcy"][0, 0])
    r = 0.5 / f
    return math.degrees(r if int(sample["camera_family"]) == 1 else math.atan(r))  # equidistant / pinhole


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", "-s", action="append", nargs=2, default=[])
    parser.add_argument("--force", action="store_true", help="write into an existing test set folder")
    args = parser.parse_args()

    if os.path.exists(os.path.join(args.out, "index.csv")) and not args.force:
        raise SystemExit(f"{args.out} already holds a test set (index.csv). Keep it fixed, or pass --force.")
    config = load_config(args.config, args.set)
    sets = build_validation_datasets(config, split="test")
    rows = []
    for set_name, dataset in sets.items():
        zoom = getattr(dataset, "zoom", None)
        for i in range(len(dataset)):
            sample = dataset[i]
            frames = sample["index"][:, 0].tolist()
            scene = scene_name(dataset, int(sample["index"][0, 1]))
            rel = os.path.join(set_name, f"{i:03d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', scene)}")
            folder = os.path.join(args.out, rel)
            os.makedirs(folder, exist_ok=True)
            for v, image in enumerate(sample["image"]):
                array = (image.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(array).save(os.path.join(folder, f"view_{v:02d}.png"))
            c2w = sample["c2w"].numpy()
            rot = c2w[:, :3, :3]
            cos = (np.einsum("aji,bjk->abik", rot, rot).trace(axis1=2, axis2=3) - 1.0) * 0.5
            meta = {
                "set": set_name,
                "scene": scene,
                "frames": frames,
                "camera_family": int(sample["camera_family"]),  # 0 pinhole, 1 KB (fisheye)
                "fxfycxcy": sample["fxfycxcy"].tolist(),        # normalised by the image size
                "gt_radial_coeffs": sample["gt_radial_coeffs"].tolist(),
                "c2w": c2w.tolist(),
                "theta_e_gt_deg": theta_e_gt_deg(sample),
                "max_view_angle_deg": float(np.degrees(np.arccos(np.clip(cos, -1, 1))).max()),
                "zoom": list(zoom) if zoom else None,
            }
            with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as handle:
                json.dump(meta, handle)
            rows.append({"folder": rel, "set": set_name, "scene": scene, "camera_family": meta["camera_family"],
                         "theta_e_gt_deg": round(meta["theta_e_gt_deg"], 2),
                         "max_view_angle_deg": round(meta["max_view_angle_deg"], 2)})
        print(f"{set_name}: {len(dataset)} samples")
    with open(os.path.join(args.out, "index.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} test samples in {args.out}")


if __name__ == "__main__":
    main()
