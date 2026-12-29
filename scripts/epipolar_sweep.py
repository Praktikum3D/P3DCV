"""Where is the minimum of the epipolar terms on REAL matches when the camera is wrong?

Reads validation samples of the team data (true poses, SIFT matches of the training loader), scales the
true focal length and reports for each term the scale with the lowest robust cost. 1.0 is unbiased.
CPU only, no model:  python scripts/epipolar_sweep.py --samples 60
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import yaml
from easydict import EasyDict as edict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.correspondences import CorrespondenceBuilder  # noqa: E402
from training.datasets import build_dataset  # noqa: E402
from training.epipolar_losses import prd_residual, robust, sampson_residual, triple_residual  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=60)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = edict(yaml.safe_load(open("config/erayzer_train_team.yaml")))
    config.dataset = edict(config.dataset.mix.tartanair_fish)
    config.training.view_selector = edict(type="two_frame", min_frame_dist=20, max_frame_dist=20)
    models = {
        "fisheye": [{"model": "fisheye", "fov_deg": f} for f in (120, 150, 195)],
        "ucm": [{"model": "ucm", "fov_deg": f, "alpha": 0.62} for f in (130, 160, 190)],
        "pinhole": [{"model": "pinhole", "fov_deg": f} for f in (60, 90)],
    }
    builder = CorrespondenceBuilder({"matcher": "sift", "pair_offsets": [1, 2], "max_matches": 128, "ratio": 0.8,
                                     "mutual": True, "n_features": 512})
    scales = torch.linspace(0.6, 1.6, 41)
    print("model      fov  samples matches | best focal scale: triple  prd  sampson | sampson median px at truth")
    for name, cameras in models.items():
        for camera in cameras:
            config.dataset.cameras = edict(mode="list", list=[camera])
            dataset = build_dataset(config, split="val")
            count = max(1, args.samples // 8)
            picks = torch.linspace(0, len(dataset) - 1, min(count, len(dataset))).round().long().tolist()
            costs = {t: torch.zeros(len(scales)) for t in ("triple", "prd", "sampson")}
            total, at_truth = 0, []
            for index in picks:
                s = builder(dataset[index])
                size = s["image"].shape[-1]
                k = torch.cat([s["fxfycxcy"][0] * size, s["camera_params"][:1].float()])
                keep = s["corr_w"] > 0
                pair = s["corr_pairs"][:, None].expand(*keep.shape, 2)[keep]
                uv, n = s["corr_uv"][keep], int(keep.sum())
                if n < 30:
                    continue
                total += n
                a, b = s["c2w"][pair[:, 0]], s["c2w"][pair[:, 1]]
                for i, scale in enumerate(scales):
                    ks = k.clone()
                    ks[:2] *= scale
                    ks = ks.expand(n, -1)
                    for term, fn, c in (("triple", triple_residual, 0.0), ("prd", prd_residual, 2.0), ("sampson", sampson_residual, 2.0)):
                        r, ok = fn(ks, ks, a, b, uv, name)
                        costs[term][i] += robust(r[ok], c).mean() if ok.any() else 0.0
                        if term == "sampson" and abs(float(scale) - 1) < 1e-3:
                            at_truth.append(r[ok])
            best = {t: float(scales[int(v.argmin())]) for t, v in costs.items()}
            print(f"{name:9s} {camera['fov_deg']:4d} {len(picks):6d} {total:8d} |"
                  f"                   {best['triple']:6.3f} {best['prd']:6.3f} {best['sampson']:6.3f} |"
                  f" {float(torch.cat(at_truth).median()) if at_truth else math.nan:.2f}", flush=True)


if __name__ == "__main__":
    main()
