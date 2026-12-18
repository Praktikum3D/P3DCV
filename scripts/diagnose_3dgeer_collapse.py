"""[P3DCV-3DGEER] Why do the renders of a 3DGEER-trained checkpoint go blank?

  --phase dump --ckpt NAME=ckpt.pt:config.yaml [...]   predict Gaussians + cameras of a few group-test samples
  --phase geer   render the dump with 3DGEER, count the Gaussians its tile assignment drops and why
  --phase kb     render the same dump with the gsplat KB fork
Each phase needs the matching gsplat build installed (dump: any). Read only, writes to --out.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "erayzer_core")]

CAMS = ["pinhole_fov60", "pinhole_fov90", "fisheye_fov120", "fisheye_fov150", "fisheye_fov195"]


def dump(args):
    import evaluate
    from easydict import EasyDict as edict
    from evaluation.adapters import ERayZerPredictor
    from evaluation.group_test import _collate, build_test_datasets, load_protocol

    protocol = load_protocol("config/group_test_v1.yaml")
    ds = build_test_datasets(protocol)["tartanair"]
    per_window = len(protocol.sources.tartanair.cameras.list)
    n_windows = len(ds) // per_window
    windows = [0, n_windows // 2]  # one window of each test environment
    picks = [i for w in windows for i in range(w * per_window, (w + 1) * per_window)]
    samples = [s for s in (ds[i] for i in picks) if s["camera_id"] in CAMS]
    print("samples", [s["sample_id"] for s in samples], flush=True)
    out = []
    for spec in args.ckpt:
        name, rest = spec.split("=", 1)
        ckpt, cfg = rest.split(":", 1)
        pred = ERayZerPredictor(evaluate.load_config(cfg, []), ckpt, torch.device("cuda"), 10, 5)
        model = getattr(pred.model, "module", pred.model)
        got = {}

        def fake(xyz, features, scaling, rotation, opacity, height, width, C2W, fxfycxcy, *a, **k):
            if got:  # the model renders a fly-through video afterwards; keep the target views
                return edict(render=torch.zeros(*C2W.shape[:2], 3, height, width, device=xyz.device), depth=None, alpha=None)
            got.update(xyz=xyz, features=features, scaling=scaling, rotation=rotation, opacity=opacity, C2W=C2W.clone(),
                       fxfycxcy=fxfycxcy.clone(), rc=k.get("radial_coeffs"))
            return edict(render=torch.zeros(*C2W.shape[:2], 3, height, width, device=xyz.device), depth=None, alpha=None)

        model.renderer.forward = fake
        for s in samples:
            batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in _collate([s]).items()}
            got.clear()
            r = pred(batch)
            idx = r["target_idx"].reshape(-1).long()
            d = {k: v[0].detach().float().cpu() for k, v in got.items()}
            d.update(ckpt=name, camera=s["camera_id"], env=s["environment"], target=s["image"][idx.cpu()],
                     mask=s["data_mask"][idx.cpu()])
            out.append(d)
        del pred, model
        torch.cuda.empty_cache()
    torch.save(out, args.out)


def pc_of(d):
    import torch.nn.functional as F
    return SimpleNamespace(get_xyz=d["xyz"], get_rotation=F.normalize(d["rotation"], dim=-1), get_scaling=d["scaling"].exp(),
                           get_opacity=d["opacity"].sigmoid(), get_features=d["features"])


def psnr(x, d):
    m = d["mask"].to(x)
    return float(-10 * torch.log10((((x.clamp(0, 1) - d["target"]) ** 2) * m).sum() / (m.sum() * 3)))


def quat2mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def cull_stats(d, near):
    """Fractions (mean over views) of the opaque-enough Gaussians, by the rules of IntersectGEERTile.cu."""
    pc = pc_of(d)
    R, S = quat2mat(pc.get_rotation), pc.get_scaling
    keep = pc.get_opacity[:, 0] >= 1 / 255
    rows = []
    for c2w in d["C2W"]:
        w2c = c2w.inverse()
        p = pc.get_xyz @ w2c[:3, :3].T + w2c[:3, 3]
        dist, z = p.norm(dim=-1), p[:, 2]
        M = (w2c[:3, :3] @ R) * S[:, None, :]
        cov = M @ M.transpose(1, 2)
        T = 9 * cov - p[:, :, None] * p[:, None, :]
        bad = ((T[:, 0, 2] ** 2 - T[:, 2, 2] * T[:, 0, 0]) < 0) | ((T[:, 1, 2] ** 2 - T[:, 2, 2] * T[:, 1, 1]) < 0)
        zc = z <= near
        rows.append(torch.stack([x[keep].float().mean() for x in (zc, zc & (dist > near), dist <= near, ~zc & bad, ~zc & ~bad)]))
        last = (dist, z)
    r = torch.stack(rows).mean(0).tolist()
    q = torch.tensor([.05, .5, .95], device=dist.device)
    fmt = lambda v: "/".join("%.3f" % x for x in torch.quantile(v[keep][::max(1, int(keep.sum()) // 200000)], q).tolist())  # noqa: E731
    return ("opacity>1/255 %.2f | z<=near %.3f (of which dist>near %.3f; dist<=near %.3f) | cone rule %.3f | kept %.3f | "
            "dist q5/50/95 %s | max scale %s" % (float(keep.float().mean()), r[0], r[1], r[2], r[3], r[4], fmt(last[0]), fmt(S.max(-1)[0])))


def radial_stats(x, d):
    """Camera of the first view, and per image-radius bin: ray angle, invalid rays, MSE, signed colour error, white pixels."""
    from utils import camera_utils as cu
    H, W = x.shape[-2:]
    v, u = torch.meshgrid(torch.arange(H, device=x.device) + .5, torch.arange(W, device=x.device) + .5, indexing="ij")
    f, k = d["fxfycxcy"][:, None, None], d["rc"][:, None, None].float()
    rays, ok = cu.kb_unproject(torch.stack([(u - f[..., 2]) / f[..., 0], (v - f[..., 3]) / f[..., 1]], -1), k)
    th = torch.rad2deg(torch.acos(rays[..., 2].clamp(-1, 1)))
    rad = (((u - W / 2) / (W / 2)) ** 2 + ((v - H / 2) / (H / 2)) ** 2).sqrt()
    m = d["mask"].to(x)[:, 0] > .5
    e = x.clamp(0, 1) - d["target"]
    print("     fxfycxcy %s k %s theta_max %.1f" % ([round(a, 1) for a in d["fxfycxcy"][0].tolist()], [round(a, 4) for a in d["rc"][0].tolist()],
                                                  math.degrees(float(cu.kb_theta_max(d["rc"][0].float(), cu.KB_DEFAULT_MAX_THETA)))))
    for lo, hi in ((0, .4), (.4, .7), (.7, .9), (.9, 1.0), (1.0, 1.15), (1.15, 1.5)):
        s = ((rad >= lo) & (rad < hi))[None] & m
        n = int(s.sum())
        if n:
            g, o = e.permute(0, 2, 3, 1)[s], s & ok
            print("     r %.2f-%.2f share %.2f | theta %5.1f | invalid ray %.3f | mse %.4f | mean err %+.3f | white %.3f" % (
                lo, hi, n / int(m.sum()), float(th[o].mean()) if bool(o.any()) else -1, 1 - int(o.sum()) / n, float((g ** 2).mean()),
                float(g.mean()), float((x.permute(0, 2, 3, 1)[s].min(-1).values > .98).float().mean())))


def render(args):
    import torchvision
    from erayzer_core.model import gaussians_renderer as gr
    data = torch.load(args.out)
    imgs = []
    for d in data:
        d = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in d.items()}
        H, W = d["target"].shape[-2:]
        deg = int(math.sqrt(d["features"].shape[1])) - 1
        line = "%-8s %-16s %-15s" % (d["ckpt"], d["env"], d["camera"])
        with torch.no_grad():
            for near in (0.2, 0.01):
                if args.phase == "geer":
                    r = gr.render_opencv_cam_geer_kb(pc_of(d), H, W, d["C2W"], d["fxfycxcy"], deg, near_plane=near, radial_coeffs=d["rc"])
                else:
                    r = gr.render_opencv_cam_gsplat(pc_of(d), H, W, d["C2W"], d["fxfycxcy"], deg, near_plane=near,
                                                    camera_model="kb", radial_coeffs=d["rc"])
                x = r["render"]
                line += " | near %.2f psnr %5.2f" % (near, psnr(x, d))
                imgs.append(torch.cat([d["target"][0], x[0].clamp(0, 1)], -1).cpu())
            print(line, flush=True)
            radial_stats(x, d)
            if args.phase == "geer":
                print("     near 0.20:", cull_stats(d, 0.2))
                print("     near 0.01:", cull_stats(d, 0.01), flush=True)
        if args.phase == "geer" and d["camera"] == "fisheye_fov195":  # training cost, with gradients
            import time
            leaf = {k: d[k].clone().requires_grad_(True) for k in ("xyz", "features", "scaling", "rotation", "opacity", "C2W")}
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
            x = gr.render_opencv_cam_geer_kb(pc_of({**d, **leaf}), H, W, leaf["C2W"], d["fxfycxcy"], deg, near_plane=0.2,
                                             radial_coeffs=d["rc"])["render"]
            ((x - d["target"]) ** 2).mean().backward()
            torch.cuda.synchronize()
            print("     render + backward %.2fs, peak %.1f GB; share of Gaussians with a position gradient %.3f" % (
                time.time() - t, torch.cuda.max_memory_allocated() / 2**30, float((leaf["xyz"].grad.abs().sum(-1) > 0).float().mean())), flush=True)
    torchvision.utils.save_image(torch.stack(imgs), args.out.replace(".pt", f"_{args.phase}.png"), nrow=4)


def camera_grad(args):
    """Render gradient of the masked MSE for the camera: (a) returned, (b) split by image radius, from the per-pixel ray
    gradient, (c) the actual loss change of a small camera step, (d) next to the gradients of pose and Gaussians."""
    from erayzer_core.model import gaussians_renderer as gr
    from utils import camera_utils as cu
    real = cu.kb_unproject
    for d in torch.load(args.out):
        d = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in d.items()}
        H, W = d["target"].shape[-2:]
        deg = int(math.sqrt(d["features"].shape[1])) - 1
        m = d["mask"].to(d["target"])
        theta_e = math.radians(60)  # k_i are scaled by theta_e^(2i), so that all five numbers compare
        unit = torch.tensor([1.0] + [theta_e ** (2 * i) for i in (1, 2, 3, 4)], device="cuda")
        rays = []

        def spy(*a, **k):
            r = real(*a, **k)
            if r[0].requires_grad:
                r[0].retain_grad()
                rays.append(r[0])
            return r

        def cam(q):
            f = d["fxfycxcy"].float()
            return torch.cat([f[:, :2] * torch.exp(q[0]), f[:, 2:]], 1), d["rc"].float() + q[1:] / unit[1:]

        def loss(q, g):
            f, k = cam(q)
            x = gr.render_opencv_cam_geer_kb(pc_of(g), H, W, g["C2W"], f, deg, near_plane=0.2, radial_coeffs=k)["render"]
            return (((x - d["target"]) ** 2) * m).sum() / (m.sum() * 3)

        q = torch.zeros(5, device="cuda", requires_grad=True)
        g = {**d, **{k: d[k].float().clone().requires_grad_(True) for k in ("xyz", "features", "scaling", "rotation", "opacity", "C2W")}}
        cu.kb_unproject = spy
        loss(q, g).backward()
        cu.kb_unproject = real
        e = torch.eye(5, device="cuda")
        fd = []
        with torch.no_grad():
            for i in range(5):
                fd.append(float(loss(0.01 * e[i], d) - loss(-0.01 * e[i], d)) / 0.02)
        txt = lambda v: " ".join("%+.2e" % float(a) for a in v)  # noqa: E731
        print("%-8s %-16s %-15s d loss / d (log f, k1..k4 scaled): returned %s | finite diff 1%% %s" % (d["ckpt"], d["env"], d["camera"], txt(q.grad), txt(fd)))
        print("     gradient norm: pose %.2e | xyz %.2e | scaling %.2e | opacity %.2e" % tuple(float(g[n].grad.norm()) for n in ("C2W", "xyz", "scaling", "opacity")))
        v, u = torch.meshgrid(torch.arange(H, device="cuda") + .5, torch.arange(W, device="cuda") + .5, indexing="ij")
        rad = (((u - W / 2) / (W / 2)) ** 2 + ((v - H / 2) / (H / 2)) ** 2).sqrt()
        per = torch.zeros(len(rays), H, W, 5, device="cuda")
        ok = torch.zeros(len(rays), H, W, dtype=torch.bool, device="cuda")
        for j, r in enumerate(rays):
            for i in range(5):
                with torch.no_grad():
                    D = []
                    for sg in (1, -1):
                        f, k = cam(sg * 1e-3 * e[i])
                        D.append(real(torch.stack([(u - f[j, 2]) / f[j, 0], (v - f[j, 3]) / f[j, 1]], -1), k[j]))
                    ok[j] = D[0][1] & D[1][1]
                    per[j, ..., i] = ((D[0][0] - D[1][0]) / 2e-3 * r.grad.reshape(H, W, 3)).sum(-1) * ok[j]
        mag = per[..., 0].abs().reshape(-1)
        print("     share of |d loss / d log f| in the top 0.1%% pixels %.2f, on masked pixels %.3f, not finite %d" % (
            float(mag.topk(mag.numel() // 1000).values.sum() / mag.sum().clamp_min(1e-20)),
            float((per[..., 0].abs() * (m[:, 0] < .5)).sum() / mag.sum().clamp_min(1e-20)), int((~torch.isfinite(per)).sum())))
        for lo, hi in ((0, .4), (.4, .7), (.7, .9), (.9, 1.0), (1.0, 1.15), (1.15, 1.5)):
            s = (rad >= lo) & (rad < hi)
            print("     r %.2f-%.2f  %s" % (lo, hi, txt(per[:, s].sum((0, 1)))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dump", "geer", "kb", "grad"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", nargs="*", default=[])
    a = ap.parse_args()
    {"dump": dump, "grad": camera_grad}.get(a.phase, render)(a)
