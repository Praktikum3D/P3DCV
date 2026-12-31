"""Check the fast refinement on the VAL predictions that scripts/refine_val.py saved: accuracy against
the truth, time per training batch, and which scenes give a trustworthy label.

    python scripts/self_refine_check.py DIR/<run>.pt [...]
"""
import os, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.refine_val import gt_camera, score  # noqa: E402
from training.self_refine import refine_lm  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SETTINGS = {
    "lm20 all pairs": dict(iterations=20),
    "lm10 pairs 1,2,4": dict(iterations=10, offsets=(1, 2, 4)),
    "lm20 pairs 1,2,4": dict(iterations=20, offsets=(1, 2, 4)),
    "lm40 pairs 1,2,4": dict(iterations=40, offsets=(1, 2, 4)),
    "lm20 pairs 1,2": dict(iterations=20, offsets=(1, 2)),
}
for path in sys.argv[1:]:
    data = torch.load(path)
    data["gt_cameras"] = [gt_camera(i) for i in data["ids"]]
    d = {key: data[key].double().to(device) for key in ("k", "c2w", "uv", "w")}
    n = len(data["ids"])
    mean = lambda rows, key: torch.tensor([r[key] for r in rows]).double().nanmean().item()
    before = score(data, "before", d["k"], d["c2w"], {})
    line = lambda name, rows: print(f"{data['run']:13} {name:18} n {len(rows):3} fov {mean(rows, 'fov_err_deg'):6.2f} ray {mean(rows, 'ray_err_deg'):5.2f} "
                                    f"RPA@15 {mean(rows, 'RPA@15'):.3f} rot {mean(rows, 'rot_err_deg'):5.1f} trans {mean(rows, 'trans_err_deg'):5.1f}", flush=True)
    line("before", before)
    for name, setting in SETTINGS.items():
        setting = dict(setting)
        gap = data["pairs"][:, 1] - data["pairs"][:, 0]
        keep = torch.isin(gap, torch.tensor(setting.pop("offsets", (1, 2, 3, 4, 6))))
        pairs, uv, w = data["pairs"][keep].to(device), d["uv"][:, keep], d["w"][:, keep]
        parts, t = [], time.time()
        for i in range(0, n, 2):       # batches of 2, as in training
            s = slice(i, min(i + 2, n))
            parts.append(refine_lm(d["k"][s], d["c2w"][s], uv[s], w[s], pairs, **setting))
        o = {key: torch.cat([p[key].cpu() for p in parts]) for key in parts[0]}
        seconds = (time.time() - t) / len(parts)
        rows = score(data, name, o["k"], o["c2w"], {"cost_after": o["cost_after"]})
        line(name, rows)
        matches = (w > 0).sum((1, 2)).cpu()
        print(f"   {seconds:.2f} s per batch, matches median {int(matches.median())}")
        if name == "lm20 pairs 1,2,4":
            for cap in (0.5, 0.75, 1.0, 1.5):
                for least in (100, 300, 600):
                    use = (o["cost_after"] <= cap) & (matches >= least)
                    sel = [i for i in range(n) if use[i]]
                    if sel:
                        a, b = [before[i] for i in sel], [rows[i] for i in sel]
                        print(f"   cost <= {cap:4} matches >= {least:3}: n {len(sel):3} fov {mean(a, 'fov_err_deg'):5.1f} -> {mean(b, 'fov_err_deg'):5.1f}  "
                              f"RPA@15 {mean(a, 'RPA@15'):.3f} -> {mean(b, 'RPA@15'):.3f}")
